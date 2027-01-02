// Camera-aligned single scattering. Reproject sunlight, static lamps
// and mist. Add moving lights and spray at cell centres, then integrate
// front to back. Surface shading needs one trilinear sample (L, T).
import { bindings, tex2d, tex3d, texCube, uniform, shadowSlots, lightSlots } from './bindings.js';
import { gpu, texture, uniformBuffer, sampler, bindGroup, computePassPipeline, dispatch2D } from '../gpu/device.js';
import { WGSL_VIEW_RAY, halton, WGSL_SHARED } from './common.js';
import { WGSL_SHADOW_U, WGSL_SHADOW_TAP } from './shadows.js';
import { WGSL_ATMO, WGSL_SUN_AT, WGSL_SKY_RAD } from './atmosphere.js';
import { WGSL_FAR_U, WGSL_TERRAIN_SUN } from './farfield.js';
import { WGSL_LIGHTS_CORE } from './lights.js';
import { WGSL_PROJECTOR } from './headlights.js';
import { WGSL_CLOUD_U, WGSL_CLOUD_SHADOW, WGSL_HAZE_SIGMA } from './clouds.js';
import { REAR_LAMPS, WGSL_MEDIA } from './particles.js';

const WGSL_VOL_U = /* wgsl */`
struct VolU {
  grid: vec4f,      // x, y, z froxel counts, w enabled
  depth: vec4f,     // x near (m), y far, z log(far / near), w history weight of the new frame
  medium: vec4f,    // x haze scale (x the height fog), y mist density (1/m), z mist height (m), w sun anisotropy
  jitter: vec4f,    // xy centre & half-depth relative to geometric centre, z jitter, w reset
  noise: vec4f,     // xyz noise drift (m), w noise strength
  valley: vec4f,    // morning valley fog: x extinction in the bank (1/m), y valley floor (world y), z bank depth (m), w extinction of the falling rain (1/m)
}`;

// Lighting-pass lookup. Expects vu (VolU), volTex (texture_3d), lin. uv: un-jittered screen uv, z: view depth (m).
const WGSL_VOL_APPLY = /* wgsl */`
// the grid holds light pre-exposed, as the scene's own targets do: in nits, fog towards the sun passes what half floats hold
fn froxelLight(uvw: vec3f) -> vec4f { return textureSampleLevel(volTex, lin, uvw, 0.0) * vec4f(vec3f(1.0 / max(view.preExp.x, 1e-12)), 1.0); }
fn volumetricAt(uv: vec2f, z: f32) -> vec4f {
  if (vu.grid.w < 0.5) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let s = log(max(z, vu.depth.x) / vu.depth.x) / vu.depth.z;
  let w = sat(s - 0.5 / vu.grid.z);
  let v = froxelLight(vec3f(uv, w));
  // fade in over the first slice (the grid starts at the near distance)
  return mix(vec4f(0.0, 0.0, 0.0, 1.0), v, sat(s * vu.grid.z));
}`;

// The spray, smoke and dust the particles splat into their grid (particles.js, SPLAT_CS): what lights them beyond the
// haze's own lights, the rear lamps of the nearest cars (the red rain lights glowing in the plume behind each car)
const WGSL_SPRAY_U = /* wgsl */`
struct SprayU {
  info: vec4f,     // x rear lamps, y 1 when the grid holds puffs
  lamp: array<vec4f, ${REAR_LAMPS * 3}>,   // per lamp: position, colour (cd), axis
}`;

const INJECT_CS = /* wgsl */`
${WGSL_SHARED}
${WGSL_ATMO}
${WGSL_VOL_U}
${WGSL_CLOUD_U}
${WGSL_SHADOW_U}
${WGSL_SPRAY_U}
${bindings({
  view: uniform('View'), vu: uniform('VolU'), ...shadowSlots, ff: uniform('FarU'),
  horizonTex: tex2d, farPyr: tex2d, lin: 'sampler', ...lightSlots, noise3: tex3d, rep: 'sampler',
  histTex: tex3d, outTex: 'texture_storage_3d<rgba16float, write>', cu: uniform('CloudU'),
  cloudShadowTex: tex2d, au: uniform('AtmoU'), transTex: tex2d, irrCube: texCube, skyTex: tex2d,
  sprayTex: tex3d, mediumOut: 'texture_storage_3d<rgba16float, write>',
  su: uniform('SprayU'), beamDepth: 'texture_depth_2d_array',
})}
${WGSL_VIEW_RAY}
${WGSL_SHADOW_TAP}
${WGSL_FAR_U}
${WGSL_TERRAIN_SUN}
${WGSL_SUN_AT}
${WGSL_SKY_RAD}
${WGSL_LIGHTS_CORE}
${WGSL_PROJECTOR}
${WGSL_CLOUD_SHADOW}
${WGSL_HAZE_SIGMA}
fn sliceZ(s: f32) -> f32 { return vu.depth.x * exp(s / vu.grid.z * vu.depth.z); }
// one hardware-filtered tap per froxel; the depth jitter and the history do the rest of the filtering
fn volSun(p: vec3f) -> f32 {
  let ts = terrainSun(p);
  if (view.sunDir.w < 0.5 || ts.y < 0.002) { return ts.x; }
  let st = shadowTap(p, vec3f(0.0, 0.0, 1.5));
  return select(ts.x, ts.y * st.x, st.y > 0.5);
}
fn hgFast(c: f32, g: f32) -> f32 {
  let g2 = g * g;
  let x = max(1.0 + g2 - 2.0 * g * c, 1e-4);
  return (1.0 - g2) / (4.0 * PI * x * sqrt(x));
}
fn lampPhase(c: f32) -> f32 {
  let x1 = max(1.3025 - 1.1 * c, 1e-4);
  let x2 = max(1.0225 + 0.3 * c, 1e-4);
  return 0.6 * (0.6975 / (4.0 * PI)) / (x1 * sqrt(x1)) + 0.4 * (0.9775 / (4.0 * PI)) / (x2 * sqrt(x2));
}
// Average a fixed flood or point light along the camera ray through the cell.
// Within two slice widths use four equiangular strata (Kulla & Fajardo 2012,
// eqs. 5–7). D includes the same 1 m source bound as the air irradiance.
// Moving projectors have a separate beam profile and visibility test below.
fn airLamp(l: Light, p: vec3f, rd: vec3f, halfDepth: f32) -> vec3f {
  let delta = l.pos.xyz - p;
  let d2 = dot(delta, delta);
  let near = d2 < 16.0 * halfDepth * halfDepth;
  let r2 = l.pos.w * l.pos.w;
  if (d2 >= r2 && !near) { return vec3f(0.0); }
  let t = dot(delta, rd);
  let side = delta - rd * t;
  let k = dot(side, side);
  let ax = dot(l.dir.xyz, rd); let edge = dot(l.dir.xyz, side);
  var a = 0.0; var D = 1.0; var step = 0.0; var area = 1.0;
  if (near) {
    D = sqrt(k + 1.0);
    a = atan((-t - halfDepth) / D);
    step = 0.25 * (atan((halfDepth - t) / D) - a);
    area = step / (2.0 * halfDepth * D);
  }
  var sum = 0.0;
  for (var i = 0u; i < select(1u, 4u, near); i++) {
    var x = -t; var weight = 1.0;
    if (near) {
      x = D * tan(a + step * (f32(i) + 0.5));
      weight = area * (D * D + x * x);
    }
    let dd = max(1e-8, k + x * x);
    let inv = inverseSqrt(dd);
    let cd = (x * ax - edge) * inv;
    let u = select(1.0, sat((cd - l.dir.w) * l.prm.x), l.color.w > 0.5);
    let I = u * u * (3.0 - 2.0 * u);
    if (I <= 0.0005 || dd >= r2) { continue; }
    let win = 1.0 - sq(dd / r2);
    sum += lampPhase(-x * inv) * weight * I * win * win / max(dd, 1.0);
  }
  return l.color.rgb * sum;
}
// Extinction (m⁻¹) for spray, tyre smoke, pale dust and soil. Mist (40 µm) and roostertail (250 µm) have g ≈
// 0.85 and a backscatter lobe near 1/18 sr⁻¹, consistent with water cloud lidar.
fn phWater(c: f32) -> f32 { return 0.8 * hgFast(c, 0.8) + 0.2 * hgFast(c, -0.2); }
${WGSL_MEDIA('hgFast', 'su')}
fn sprayScatter(m: vec4f, c: f32) -> vec3f {
  return ALB * (m * vec4f(phaseOf(0u, c), phaseOf(1u, c), vec2f(phaseOf(2u, c))));
}
// March five widening intervals toward the lamp in clip space, sampling at midpoints. Stop at the grid boundary
// to avoid extending the last cell to the emitter.
fn plumeTransmissionO(origin: vec4f, dir: vec3f, distanceToLight: f32) -> f32 {
  let ray = view.viewProjNJ * vec4f(dir, 0.0);
  let extent = min(distanceToLight, 12.0);
  var tau = 0.0;
  var start = 0.0;
  for (var j = 1; j <= 5; j++) {
    let end = extent * (f32(j * j) * 0.04);
    let q = origin + ray * (0.5 * (start + end));
    if (q.w < vu.depth.x || q.w > vu.depth.y || any(abs(q.xy) > vec2f(q.w))) { break; }
    let uvw = vec3f(ndcToUv(q.xy / q.w), log(q.w / vu.depth.x) / vu.depth.z);
    let ext = textureSampleLevel(sprayTex, lin, uvw, 0.0);
    tau += dot(ext, vec4f(1.0)) * (end - start);
    if (tau > 5.0) { break; }
    start = end;
  }
  return exp(-tau);
}
// The moving lamps illuminate both air and spray. Trace each beam
// once at the cell centre. Neither effect belongs in world history.
fn transient(relative: vec3f, m: vec4f, fog: f32, sky: vec3f, bounce: vec3f) -> vec4f {
  let sigma = dot(m, vec4f(1.0));
  let plume = sigma > 1e-5;
  let p = view.camPos.xyz + relative;
  var candidates = dynamicMask(p);
  if (!plume && candidates == 0u) { return vec4f(0.0); }
  let rd = normalize(relative);
  let origin = projectLocal(view.viewProjNJ, relative);
  var L = vec3f(0.0);
  if (plume) {
    if (cu.extra.z != 1.0 || p.y >= cu.layer.y) {
      let sunE = sunAtAlt(p.y);
      if (hasSun(sunE, view.pad.y)) {
        let vis = volSun(p) * cloudShadow(p);
        if (vis > 0.0) { L += sunE * vis * plumeTransmissionO(origin, view.sunDir.xyz, 12.0) * sprayScatter(m, dot(rd, view.sunDir.xyz)); }
      }
    }
    // The probe holds E/π. Trackside clutter hides about 40% of the
    // sky, and wet asphalt returns less than open ground.
    let up = sky + vec3f(0.86, 0.92, 1.0) * (view.prevDt.z / PI);
    // Occlusion inside an overcast plume still matters when no direct sun reaches it.
    // Keep the diffuse return from neighbouring droplets as the core thickens.
    var skyShare = 1.0;
    if (m.x > 0.001) { skyShare = 0.66 + 0.34 * plumeTransmissionO(origin, vec3f(0.0, 1.0, 0.0), 3.2); }
    let amb = 0.5 * (0.6 * up * skyShare + min(bounce, 0.12 * up));
    L += amb * (ALB * m);
    let cb = lampCell(p);
    for (var slots = cb.y & 0xffu; slots != 0u; slots &= slots - 1u) {
      let lid = firstLamp(cb.x, slots);
      let lv = staticLampLevel(lid);
      let d3 = staticLights[lid].pos.xyz - p;
      let d2 = dot(d3, d3);
      let e = lightIrradiance(staticLights[lid], d3, d2, 0.3) * lv;
      if (any(e > vec3f(0.0))) {
        let ld = d3 * inverseSqrt(max(d2, 1e-12));
        L += e * plumeTransmissionO(origin, ld, sqrt(d2)) * sprayScatter(m, dot(ld, rd));
      }
    }
  }
  var beam = vec3f(0.0);
  var moving = vec3f(0.0);
  var backscatter = 0.0;
  var rear = vec3f(0.0);
  while (candidates != 0u) {
    let i = i32(countTrailingZeros(candidates));
    candidates &= candidates - 1u;
    let l = lightU.dyn[i];
    let d3 = l.pos.xyz - p;
    let d2 = dot(d3, d3);
    let e = movingIrradiance(i, l, d3, d2, select(0.6, 4.0, l.color.w > 1.5));
    if (all(e <= vec3f(0.0))) { continue; }
    let ld = d3 * inverseSqrt(max(d2, 1e-8));
    let cosine = dot(ld, rd);
    var veil = 0.0;
    var vis = 1.0;
    if (i < i32(lightU.head2.w)) {
      vis = beamVisibility(i, p, vec3f(0.0), false);
      if (vis <= 0.0) { continue; }
      veil = beamVeil(l.pos.xyz, view.camPos.xyz, cosine);
      backscatter = max(backscatter, veil);
    }
    if (plume) {
      vis *= plumeTransmissionO(origin, ld, sqrt(d2));
      let source = e * vis * sprayScatter(m, cosine);
      if (l.color.w > 0.5 && l.color.w < 1.5) { rear += source; }
      else { moving += source; }
    }
    let power = e * (vis * lampPhase(dot(ld, rd)) * (1.0 - veil * (0.76 + 0.13 * view.misc.z)));
    let peak = max(power.r, max(power.g, power.b));
    beam += power / (1.0 + peak * view.sunColor.w * (0.0018 + 0.011 * view.misc.z));
  }
  L += beam * (max(0.0, fog) + hazeSigma(p.y));
  if (!plume) { return vec4f(L, 0.0); }
  for (var i = 0; i < i32(su.info.x); i++) {
    let l = rearLamp(i, p, 0.6);
    if (l.w > 0.0) {
      let e = su.lamp[i * 3 + 1].rgb * (l.w * plumeTransmissionO(origin, l.xyz, distance(p, su.lamp[i * 3].xyz)));
      rear += e * sprayScatter(m, dot(l.xyz, rd));
    }
  }
  // Sub-cell lamps can put their entire forward peak into a single grid sample.
  // Roll off the unresolved source radiance before integrating it over a large cell.
  // Apply one factor across RGB. Extinction and the visible safety LED stay intact.
  let peak = max(moving.r, max(moving.g, moving.b)) / max(sigma, 1e-5);
  let shoulder = mix(0.62, 0.091, backscatter) / max(view.sunColor.w, 1e-6);
  L += moving * (shoulder / (shoulder + peak));
  // The tiny tail emitters face the chase camera. Their narrow forward
  // peak occupies only part of a froxel. Give that unresolved component
  // its own shoulder so it cannot flatten the white beams in the same cell.
  let tailPeak = max(rear.r, max(rear.g, rear.b)) / max(sigma, 1e-5);
  let tailShoulder = 0.024 / max(view.sunColor.w, 1e-6);
  L += rear * (tailShoulder / (tailShoulder + tailPeak));
  return vec4f(L, sigma);
}
// Keep each group on one depth slice. Nearby rays tend to see the
// same volumes, lamp lists and shadow cascades.
@compute @workgroup_size(8, 8, 1) fn inject(@builtin(global_invocation_id) id: vec3u) {
  let g = vu.grid.xyz;
  if (f32(id.x) >= g.x || f32(id.y) >= g.y || f32(id.z) >= g.z) { return; }
  let sp = ign(vec2f(id.xy), view.camUp.w);
  let jxy = (vec2f(sp, fract(sp * 1.618034)) - 0.5) * 0.85;
  let fuv = (vec2f(id.xy) + 0.5 + jxy) / g.xy;
  let zv = sliceZ(f32(id.z) + fract(vu.jitter.z + sp));
  let rayU = viewRayUV(fuv, vec2f(0.0));
  let p = view.camPos.xyz + rayU * zv;
  let rd = normalize(rayU);
  // The sky LUT and applyFog already integrate sunlit haze. Subtract the shadowed share here so shafts use the
  // same medium (Hillaire 2015, Bauer 2019). Adding it twice exaggerates the solar aureole relative to CIE S
  // 011. Add excess night haze (medium.x − 1) and ground mist in full.
  let ground = textureSampleLevel(farPyr, lin, (p.xz - ff.origin) * ff.invSize, 1.5).r;
  let sigA = hazeSigma(p.y);     // (applyFog's medium)
  var sig = sigA * max(vu.medium.x - 1.0, 0.0) + vu.medium.y * exp(-max(p.y - ground, 0.0) / vu.medium.z);
  let n = textureSampleLevel(noise3, rep, (p + vu.noise.xyz) / 70.0, 0.0);
  sig *= mix(1.0, sat(n.r * 1.7 - 0.25) * 1.6, vu.noise.w);
  // Radiation fog pools up to the inversion at a constant altitude (Whiteman, Mountain Meteorology, 2000).
  // Undulate its top and blend into the analytic far fog at the grid edge.
  var sigV = 0.0;
  if (vu.valley.x > 0.0) {
    let top = vu.valley.z * (0.75 + 0.5 * n.g);
    sigV = vu.valley.x * (1.0 - smoothstep(0.55 * top, top, p.y - vu.valley.y)) * mix(0.7, 1.3, n.r)
         * (1.0 - smoothstep(0.6 * vu.depth.y, vu.depth.y, zv));
  }
  // ---- rain falls in curtains: applyFog holds its mean, evenly spread, and here is what the denser showers in it add.
  // They hang from the cloud, slanted by the wind they fall through (at some 7 m/s), and cross the land with it.
  if (vu.valley.w > 0.0) {
    let foot = p.xz - view.wind.xy * (6.0 * (view.wind.w - view.wind.z * (p.y / 7.0)));
    let shower = textureSampleLevel(noise3, rep, vec3f(foot.x, 0.12 * p.y, foot.y) / 190.0, 0.0).r;
    sigV += vu.valley.w * 4.0 * smoothstep(0.42, 0.78, shower);
  }
  // ---- light
  var Lin = vec3f(0.0); var Lst = vec3f(0.0);
  var shade = vec3f(0.0);
  let L = view.sunDir.xyz;
  if (cu.extra.z != 1.0 || p.y >= cu.layer.y) {
    let sunE = sunAtAlt(p.y);
    if (hasSun(sunE, view.pad.y)) {
      let c = dot(rd, L);
      // (droplets and the larger haze particles: a strong forward peak and a weaker broad lobe)
      let ph = 0.7 * hgFast(c, vu.medium.w) + 0.3 * hgFast(c, 0.2);
      let vis = volSun(p);
      Lin += sunE * (vis * cloudShadow(p) * ph);
      // the clear haze's light that this froxel, in shadow, does not scatter: applyFog's mist colour and its sun's
      // share (the same expressions; the clouds' shadow it already takes itself, from the crepuscular-ray term), none
      // of it under a closed deck, which leaves no beam
      if (cu.extra.z != 1.0) {
        let hd = normalize(vec3f(rd.x, max(rd.y, 0.0) * 0.4 + 0.012, rd.z));
        let toward = smoothstep(0.0, 1.0, c);
        shade = skyRad(hd) * ((0.55 + 0.35 * toward) * (1.0 - vis) * (1.0 - cu.extra.z) * sigA);
      }
    }
  }
  let centerOffset = viewRayUV((vec2f(id.xy) + 0.5) / g.xy, vec2f(0.0)) * sliceZ(f32(id.z) + 0.5);
  let center = view.camPos.xyz + centerOffset * vu.jitter.x;
  let cb = lampCell(center);
  for (var slots = cb.y & 0xffu; slots != 0u; slots &= slots - 1u) {
    let lid = firstLamp(cb.x, slots);
    let lv = staticLampLevel(lid);
    Lst += lv * airLamp(staticLights[lid], center, normalize(centerOffset), length(centerOffset) * vu.jitter.y);
  }
  let sky = textureSampleLevel(irrCube, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
  let groundLight = textureSampleLevel(irrCube, lin, vec3f(0.0, -1.0, 0.0), 0.0).rgb;
  let amb = 0.5 * (sky + groundLight);
  let sigT = sig + sigV;
  // (the lamps light the clear haze as well: neither the sky model nor applyFog holds their light)
  var cur = vec4f(Lin * sigT + Lst * (sigT + sigA) + amb * sigT - shade, sigT);
  // Integrate jittered scattering and extinction in world space
  // (Hillaire, SIGGRAPH 2015). Moving emitters are evaluated below.
  let prev = previousClip(centerOffset);
  if (prev.w > 0.0 && vu.jitter.w < 0.5) {
    let puv = ndcToUv(prev.xy / prev.w);
    let pz = log(max(prev.w, 1e-3) / vu.depth.x) / vu.depth.z;
    if (all(puv > vec2f(0.0)) && all(puv < vec2f(1.0)) && pz > 0.0 && pz < 1.0) {
      let h = textureSampleLevel(histTex, lin, vec3f(puv, pz), 0.0);
      let pan = length((puv - (vec2f(id.xy) + 0.5) / g.xy) * g.xy);
      let alpha = max(vu.depth.w, sat((pan - 1.0) / 5.0) * 0.35);
      cur = mix(h, cur, alpha);
    }
  }
  cur = min(finite4(cur, vec4f(0.0)), vec4f(6.0e4));
  textureStore(outTex, id, cur);
  var m = vec4f(0.0);
  if (su.info.y > 0.5) {
    m = textureLoad(sprayTex, vec3i(id), 0);
    if (any(m > vec4f(0.0))) {
      let clear = chaseWater(centerOffset, view.follow);
      // (a burn-out keeps its body: no tunnel through smoke one could not see through)
      m *= vec4f(clear, vec3f(mix(clear, 1.0, smoothstep(0.12, 0.5, m.y + m.z + m.w))));
    }
  }
  let extra = transient(centerOffset, m, cur.w, sky, groundLight);
  let mixed = cur + finite4(extra, vec4f(0.0));
  textureStore(mediumOut, id, clamp(mixed, vec4f(-6.0e4), vec4f(6.0e4)));
}`;

// Resolve the last slice once at three samples per cell. Integrating the
// bilinear tent over a one-cell box gives a quadratic B-spline. Each half
// of the kernel fits a hardware bilinear fetch (Sigg & Hadwiger, GPU Gems 2).
const SKY_SCALE = 3;
const SKY_CS = /* wgsl */`
@group(0) @binding(0) var integrated: texture_3d<f32>;
@group(0) @binding(1) var lin: sampler;
@group(0) @binding(2) var sky: texture_storage_2d<rgba16float, write>;
fn farTap(uv: vec2f) -> vec4f { return textureSampleLevel(integrated, lin, vec3f(uv, 1.0), 0.0); }
@compute @workgroup_size(8,8) fn resolve(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(sky);
  if (any(id.xy >= size)) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(size);
  let grid = vec2f(textureDimensions(integrated).xy);
  let f = fract(uv * grid) - 0.5;
  let d = (0.25 + f * f) / grid;
  let l = uv - d; let h = uv + d;
  let v = farTap(l) + farTap(h) + farTap(vec2f(l.x, h.y)) + farTap(vec2f(h.x, l.y));
  textureStore(sky, id.xy, 0.25 * v);
}`;

const INTEGRATE_CS = /* wgsl */`
${WGSL_SHARED}
${WGSL_VOL_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> vu: VolU;
@group(0) @binding(2) var scatTex: texture_3d<f32>;
@group(0) @binding(3) var outTex: texture_storage_3d<rgba16float, write>;
${WGSL_VIEW_RAY}
var<workgroup> gSliceZ: array<f32, 96>;
@compute @workgroup_size(8, 8) fn integrate(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  let g = vu.grid.xyz;
  let nz = i32(g.z);
  for (var k = i32(lane); k < nz; k += 64) { gSliceZ[k] = vu.depth.x * exp(f32(k + 1) / g.z * vu.depth.z); }
  workgroupBarrier();
  if (f32(id.x) >= g.x || f32(id.y) >= g.y) { return; }
  let rayLen = length(viewRayUV((vec2f(id.xy) + 0.5) / g.xy, vec2f(0.0)));
  var acc = vec3f(0.0); var T = 1.0;
  var z0 = vu.depth.x;
  for (var z = 0; z < nz; z++) {
    let z1 = gSliceZ[z];
    let s = textureLoad(scatTex, vec3i(vec2i(id.xy), z), 0);
    let ds = (z1 - z0) * rayLen;
    let tr = exp(-s.a * ds);
    // (in clear air, where the grid holds only the shade of the haze and no medium of its own, the step's source
    // integrates over its length: (1 - tr) / sigma loses all its digits as sigma goes to zero)
    acc += T * s.rgb * select((1.0 - tr) / max(s.a, 1e-9), ds, s.a * ds < 1e-3);
    T *= tr;
    textureStore(outTex, vec3i(vec2i(id.xy), z), vec4f(hdr3(acc * view.preExp.x), T));
    z0 = z1;
  }
}`;

// Keep the logarithmic depth resolution for headlight shafts and tyre
// spray. The broad lateral gradients can be reconstructed across a few
// more pixels on High, including at Auto's smaller scene resolutions.
const GRIDS = { medium: [96, 54, 48], high: [128, 72, 64], ultra: [160, 90, 96] };

// Rain rates (mm/h) between which the valley fog thins to nothing (Volumetrics.setWeather).
const FOG_RAIN = [0.05, 1];

class Volumetrics {
  constructor() {
    this.quality = 'high';
    this.near = 0.8; this.far = 600;
    // the haze as a multiple of the clear day's (applyFog's medium; the grid adds only the excess, see INJECT_CS):
    // by day the clear haze itself, whose shafts are its shadows; under the floodlights a damper night air, for
    // visible cones without greying out the sky
    this.haze = 1.0;
    this.hazeNight = 1.6;
    // the clear air's share of the haze (main.js applySky): the rest is the falling rain's, which the night does not
    // thicken, and which the lamps light once (applyFog lights it with the sky only)
    this.clearShare = 1;
    this.mistDay = 0.0001; this.mistNight = 0.0002; this.mistHeight = 28;   // (a clear night: a veil, not a fog bank)
    this.anisotropy = 0.85;
    this.noise = 0.6;
    // morning valley fog (see INJECT_CS): how developed it is (0..1, from setClock / setWeather), the altitude of the
    // valley floor it fills (world y: the lake's surface), its extinction (1/m: visibility 3 / 6e-3 = 500 m) and depth
    this.rainExt = 0;                    // extinction of the falling rain (1/m, main.js applySky)
    this.valleyFog = 0; this.valleyFloor = 0; this.valleyDensity = 6e-3; this.valleyDepth = 45;
    this._clock = 0; this._rain = 0;
    this.frame = 0;
    this.data = new Float32Array(24);
    this.drift = [0, 0, 0];
    this.version = 0;
  }

  get enabled() { return this.quality !== 'low'; }

  // Below −2, evening stores solar hours minus 24. Radiation fog peaks near dawn and has lifted before a morning race (07:00). Rainfall
  // (mm/h) mixes the air, with a gradual transition through drizzle (Whiteman 2000).
  setClock(t) { this._clock = t; this._valley(); }
  setWeather(rate) { this._rain = rate > 0 ? rate : 0; this._valley(); }
  _valley() {
    const h = this._clock < -2 ? this._clock + 24 : -1;
    const s = (a, b, x) => { const k = Math.min(Math.max((x - a) / (b - a), 0), 1); return k * k * (3 - 2 * k); };
    this.valleyFog = h < 0 ? 0 : s(2, 5, h) * (1 - s(5, 6.75, h)) * (1 - s(FOG_RAIN[0], FOG_RAIN[1], this._rain));
  }

  async init() {
    this.ubo = uniformBuffer('volumetrics', this.data.byteLength);
    this.emptyView = texture('vol-dummy', 'rgba16float', 1, 1, { layers: 1, dimension: '3d', usage: GPUTextureUsage.TEXTURE_BINDING }).createView({ dimension: '3d' });
    this._sprayDummyU = uniformBuffer('vol-spray-dummy', 16 + REAR_LAMPS * 48);
    [this.pInject, this.pIntegrate, this.pSky] = await Promise.all([
      computePassPipeline('vol-inject', INJECT_CS, 'inject'),
      computePassPipeline('vol-integrate', INTEGRATE_CS, 'integrate'),
      computePassPipeline('vol-sky', SKY_CS, 'resolve'),
    ]);
    this._alloc();
  }

  // the froxel grid of the current quality, null when off
  get _gridSize() { return GRIDS[this.quality] || null; }

  setQuality(q) {
    const old = this._gridSize;
    this.quality = q;
    if (this._gridSize !== old) this._alloc();
  }

  _alloc() {
    for (const t of this.volumes || []) t.destroy();
    this.sky?.destroy();
    this.sky = this.skyView = null;
    this.volumes = this.scatterViews = this.groups = null;
    this.grid = this._gridSize || [1, 1, 1];
    this.reset = true;
    this.version++;
    if (!this.enabled) { this.mediumView = this.emptyView; return; }
    const [width, height, layers] = this.grid;
    const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
    this.volumes = ['vol-scatter', 'vol-history', 'vol-medium'].map(label =>
      texture(label, 'rgba16float', width, height, { layers, dimension: '3d', usage }));
    this.sky = texture('vol-sky', 'rgba16float', width * SKY_SCALE, height * SKY_SCALE, { usage });
    this.skyView = this.sky.createView();
    const [current, previous, medium] = this.volumes.map(t => t.createView());
    this.scatterViews = [current, previous];
    this.mediumView = medium;
    if (this.res) this.bind(this.res);
  }

  // Injection finishes reading last frame's history before integration
  // starts. Reuse that volume until next frame, keeping the new history
  // and the medium sampled by reflections intact.
  integratedView(latest) { return this.scatterViews?.[1 - latest] ?? this.emptyView; }

  // The particles' grid of spray, smoke and dust (particles.js volume): { view, ubo }, null for none
  setSpray(sp) {
    this.spray = sp;
    if (this.res) this.bind(this.res);
  }

  // res: { viewUbo, shadows, farfield, lights, clouds, atmosphere }
  bind(res) {
    this.res = res;
    if (!this.scatterViews) return;
    const lin = sampler('linear'), Ff = res.farfield, Li = res.lights, C = res.clouds, A = res.atmosphere;
    const views = this.scatterViews;
    this.groups = views.map((out, i) => ({
      inject: bindGroup(this.pInject, 0, [
        res.viewUbo, this.ubo, res.shadows.ubo, res.shadows.arrayView, sampler('shadow'),
        Ff.ubo, Ff.horizonView, Ff.pyrView, lin, Li.ubo, Li.staticBuf, Li.cellBuf,
        C.detailView, sampler('linearRepeat'), views[1 - i], out,
        C.ubo, C.shadowView, A.ubo, A.transTex, A.irrView, A.skyTex,
        this.spray?.view || this.emptyView, this.mediumView, this.spray?.ubo || this._sprayDummyU, Li.projectors.depthView,
      ]),
      sky: bindGroup(this.pSky, 0, [this.integratedView(i), lin, this.skyView]),
      integrate: bindGroup(this.pIntegrate, 0, [res.viewUbo, this.ubo, this.mediumView, this.integratedView(i)]),
    }));
  }

  // night: 0 by day .. 1 when the floodlights are full on
  prepare(night, dt, reset) {
    this.frame++;
    if (reset) this.reset = true;
    const g = this.grid, u = this.data;
    const i = (this.frame % 16) + 1;
    this.drift[0] += 0.82 * 1.6 * dt; this.drift[1] += 0.35 * dt; this.drift[2] += 0.57 * 1.6 * dt;
    const mist = this.mistDay + (this.mistNight - this.mistDay) * night;
    u[0] = g[0]; u[1] = g[1]; u[2] = g[2]; u[3] = this.enabled ? 1 : 0;
    u[4] = this.near; u[5] = this.far; u[6] = Math.log(this.far / this.near); u[7] = 0.12;
    const M = this.haze + (this.hazeNight - this.haze) * night, cs = this.clearShare;
    u[8] = 1 + (M - 1) * cs + night * (1 - cs); u[9] = mist; u[10] = this.mistHeight; u[11] = this.anisotropy;
    const half = u[6] / (2 * g[2]);
    u[12] = Math.cosh(half); u[13] = Math.sinh(half); u[14] = halton(i, 2); u[15] = this.reset ? 1 : 0;
    u[16] = this.drift[0]; u[17] = this.drift[1]; u[18] = this.drift[2]; u[19] = this.noise;
    // (as it burns off, the bank thins and its top lifts a little)
    const vf = this.valleyFog;
    u[20] = this.valleyDensity * vf; u[21] = this.valleyFloor; u[22] = this.valleyDepth * (1 + 0.4 * (1 - vf)); u[23] = this.rainExt;
    gpu.device.queue.writeBuffer(this.ubo, 0, u);
  }

  run(enc, latest) {
    if (!this.enabled || !this.groups) return;
    const group = this.groups[latest];
    const [gx, gy, gz] = this.grid;
    let c = enc.beginComputePass({ label: 'vol-inject' });
    c.setPipeline(this.pInject); c.setBindGroup(0, group.inject); c.dispatchWorkgroups(Math.ceil(gx / 8), Math.ceil(gy / 8), gz);
    c.end();
    c = enc.beginComputePass({ label: 'vol-integrate' });
    dispatch2D(c, this.pIntegrate, group.integrate, gx, gy);
    dispatch2D(c, this.pSky, group.sky, gx * SKY_SCALE, gy * SKY_SCALE);
    c.end();
    this.reset = false;
  }
}

export { WGSL_VOL_U, WGSL_VOL_APPLY, Volumetrics };
