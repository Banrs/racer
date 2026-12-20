// Volumetric light: single scattering through the evening haze and ground mist, in a camera-aligned froxel grid.
// A compute pass fills each froxel with in-scattered sun light (shadowed by the cascades, the terrain horizon map and
// the cloud-shadow map) and with the floodlights and headlamps, blends it with the reprojected previous frame
// (jittered in depth, so the history integrates the slice), then a second pass integrates the grid front to back.
// The lighting pass reads the result with one trilinear tap: radiance added in rgb, transmittance in a.
import { gpu, texture, uniformBuffer, sampler, bindGroup, computePassPipeline, dispatch2D } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_VIEW_RAY, halton } from './common.js';
import { WGSL_SHADOW_U, WGSL_SHADOW_TAP } from './shadows.js';
import { WGSL_ATMO, WGSL_SUN_AT, WGSL_SKY_RAD } from './atmosphere.js';
import { WGSL_FAR_U, WGSL_TERRAIN_SUN } from './farfield.js';
import { WGSL_LIGHTS_CORE } from './lights.js';
import { WGSL_PROJECTOR } from './headlights.js';
import { WGSL_CLOUD_U, WGSL_CLOUD_SHADOW, WGSL_HAZE_SIGMA } from './clouds.js';
import { FogLights, WGSL_FOG_LIGHTS } from './fogLights.js';
import { REAR_LAMPS } from './particles.js';

const WGSL_VOL_U = /* wgsl */`
struct VolU {
  grid: vec4f,      // x, y, z froxel counts, w enabled
  depth: vec4f,     // x near (m), y far, z log(far / near), w history weight of the new frame
  medium: vec4f,    // x haze scale (x the height fog), y mist density (1/m), z mist height (m), w sun anisotropy
  jitter: vec4f,    // xy unused, z depth jitter (0..1), w reset
  noise: vec4f,     // xyz noise drift (m), w noise strength
  valley: vec4f,    // morning valley fog: x extinction in the bank (1/m), y valley floor (world y), z bank depth (m)
}`;

// Lighting-pass lookup. Expects vu (VolU), volTex (texture_3d), lin. uv: un-jittered screen uv, z: view depth (m).
const WGSL_VOL_APPLY = /* wgsl */`
fn volumetricAt(uv: vec2f, z: f32) -> vec4f {
  if (vu.grid.w < 0.5) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let s = log(max(z, vu.depth.x) / vu.depth.x) / vu.depth.z;
  let w = sat(s - 0.5 / vu.grid.z);
  let v = textureSampleLevel(volTex, lin, vec3f(uv, w), 0.0);
  // fade in over the first slice (the grid starts at the near distance)
  return mix(vec4f(0.0, 0.0, 0.0, 1.0), v, sat(s * vu.grid.z));
}`;

// The spray, smoke and dust the particles splat into their grid (particles.js, SPLAT_CS): what lights them beyond the
// haze's own lights, the rear lamps of the nearest cars (the red rain lights glowing in the plume behind each car)
const WGSL_SPRAY_U = /* wgsl */`
struct SprayU {
  info: vec4f,     // x rear lamps, y 1 when the grid holds puffs, zw wind displacement (m)
  lamp: array<vec4f, ${REAR_LAMPS * 3}>,   // per lamp: position, colour (cd), axis
}`;

const INJECT_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_ATMO}
${WGSL_VOL_U}
${WGSL_CLOUD_U}
${WGSL_SHADOW_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> vu: VolU;
@group(0) @binding(2) var<uniform> shadowU: ShadowU;
@group(0) @binding(3) var shadowTex: texture_depth_2d_array;
@group(0) @binding(4) var shadowCmp: sampler_comparison;
@group(0) @binding(5) var<uniform> ff: FarU;
@group(0) @binding(6) var horizonTex: texture_2d<f32>;
@group(0) @binding(7) var farPyr: texture_2d<f32>;
@group(0) @binding(8) var lin: sampler;
@group(0) @binding(9) var<uniform> lightU: LightU;
@group(0) @binding(10) var<storage, read> staticLights: array<Light>;
@group(0) @binding(11) var<storage, read> lightCells: array<vec4u>;
@group(0) @binding(12) var noise3: texture_3d<f32>;
@group(0) @binding(13) var rep: sampler;
@group(0) @binding(14) var histTex: texture_3d<f32>;
@group(0) @binding(15) var outTex: texture_storage_3d<rgba16float, write>;
@group(0) @binding(16) var<uniform> cu: CloudU;
@group(0) @binding(17) var cloudShadowTex: texture_2d<f32>;
@group(0) @binding(18) var<uniform> au: AtmoU;
@group(0) @binding(19) var transTex: texture_2d<f32>;
@group(0) @binding(20) var irrCube: texture_cube<f32>;
@group(0) @binding(21) var skyTex: texture_2d<f32>;
${WGSL_SPRAY_U}
@group(0) @binding(22) var sprayTex: texture_3d<f32>;
@group(0) @binding(23) var mediumOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(24) var<uniform> su: SprayU;
${WGSL_VIEW_RAY}
${WGSL_SHADOW_TAP}
${WGSL_FAR_U}
${WGSL_TERRAIN_SUN}
${WGSL_SUN_AT}
${WGSL_SKY_RAD}
@group(0) @binding(25) var beamDepth: texture_depth_2d_array;
${WGSL_FOG_LIGHTS}
@group(0) @binding(26) var<uniform> fogU: FogLights;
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
fn lampPhase(Ld: vec3f, rd: vec3f) -> f32 {
  let c = dot(Ld, rd);
  let x1 = max(1.3025 - 1.1 * c, 1e-4);
  let x2 = max(1.0225 + 0.3 * c, 1e-4);
  return 0.6 * (0.6975 / (4.0 * PI)) / (x1 * sqrt(x1)) + 0.4 * (0.9775 / (4.0 * PI)) / (x2 * sqrt(x2));
}
fn addLamp(l: Light, p: vec3f, rd: vec3f, scale: f32) -> vec3f {
  let d3 = l.pos.xyz - p;
  let d2 = dot(d3, d3);
  // Bound the power a single jittered air cell can pick up next to a projector.
  let e = lightIrradiance(l, d3, d2, select(1.0, 4.0, l.color.w > 1.5));
  if (all(e <= vec3f(0.0))) { return vec3f(0.0); }
  return e * (scale * lampPhase(d3 * inverseSqrt(d2), rd));
}
// ---- the spray, smoke and dust: extinction per species in m (rgba: water, tyre smoke, light dust, dark soil dust).
// Water drops scatter forward (the mist's 40 um and the roostertail's 250 um: g about 0.85) with a broad backward
// lobe, about the 1 / 18 per steradian of extinction that lidars measure off water clouds, which is what makes a
// headlamp's beam stand white in the spray ahead; smoke and dust as their sprites have it (particles.js)
fn phSprayW(c: f32) -> f32 { return 0.8 * hgFast(c, 0.8) + 0.2 * hgFast(c, -0.2); }
// (with as much again scattered on through a plume's dense core, which has lost its direction: particles.js phSmoke)
fn phSprayS(c: f32) -> f32 { return mix((hgFast(c, 0.55) + 0.5 * hgFast(c, 0.25)) / 1.5, 0.0796, 0.4); }
fn phSprayD(c: f32) -> f32 { return mix((hgFast(c, 0.68) + 0.5 * hgFast(c, 0.32)) / 1.5, 0.0796, 0.4); }
fn sprayScatter(m: vec4f, c: f32) -> vec3f {
  return vec3f(0.99) * (m.x * phSprayW(c)) + vec3f(0.86, 0.87, 0.89) * (m.y * phSprayS(c))
       + (vec3f(0.64, 0.57, 0.45) * m.z + vec3f(0.38, 0.32, 0.22) * m.w) * phSprayD(c);
}
// Integrate extinction towards a light, independently of the camera path integrated below.
// Midpoints of five widening segments concentrate samples at the scattering site. March
// in clip space to avoid multiplying by the projection at every tap. Outside the grid
// the density is unknown, so stop instead of stretching the last cell up to the lamp.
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
// In-scattered light (per metre) and extinction of the puffs at p, seen along rd
fn sprayLight(p: vec3f, rd: vec3f, m: vec4f, lights: u32) -> vec4f {
  var L = vec3f(0.0);
  let origin = view.viewProjNJ * vec4f(p, 1.0);
  if (cu.extra.z != 1.0 || p.y >= cu.layer.y) {
    let sunE = sunAtAlt(p.y);
    if (hasSun(sunE, view.pad.y)) {
      let vis = volSun(p) * cloudShadow(p);
      if (vis > 0.0) { L += sunE * vis * plumeTransmissionO(origin, view.sunDir.xyz, 12.0) * sprayScatter(m, dot(rd, view.sunDir.xyz)); }
    }
  }
  // The sky and the road, scattered evenly over the sphere: the probe holds E / pi of each open hemisphere, and a
  // puff at road level sees some 60 per cent of that sky past the barriers, trees and cars, and below it wet asphalt,
  // far darker than the land the probe's lower half holds. (Lit by the probe as it was, the spray under an overcast
  // stood at three times the sky around it.)
  let up = textureSampleLevel(irrCube, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
  // Occlusion inside an overcast plume still matters when no direct sun reaches it.
  // Keep the diffuse return from neighbouring droplets as the core thickens.
  var skyShare = 1.0;
  if (m.x > 0.001) { skyShare = 0.66 + 0.34 * plumeTransmissionO(origin, vec3f(0.0, 1.0, 0.0), 3.2); }
  let amb = 0.5 * (0.6 * up * skyShare + min(textureSampleLevel(irrCube, lin, vec3f(0.0, -1.0, 0.0), 0.0).rgb, 0.12 * up));
  L += amb * (vec3f(0.99) * m.x + vec3f(0.86, 0.87, 0.89) * m.y + vec3f(0.64, 0.57, 0.45) * m.z + vec3f(0.38, 0.32, 0.22) * m.w);
  let cb = lampCell(p);
  var slots = cb.y & 0xffu;
  while (slots != 0u) {
    let k = countTrailingZeros(slots);
    slots &= slots - 1u;
    let lid = cellLamp(cb.x, k);
    let lv = staticLampLevel(lid);
    let d3 = staticLights[lid].pos.xyz - p;
    let d2 = dot(d3, d3);
    let e = lightIrradiance(staticLights[lid], d3, d2, 0.3) * lv;
    if (any(e > vec3f(0.0))) {
      let ld = d3 * inverseSqrt(max(d2, 1e-12));
      L += e * plumeTransmissionO(origin, ld, sqrt(d2)) * sprayScatter(m, dot(ld, rd));
    }
  }
  var moving = vec3f(0.0);
  var backscatter = 0.0;
  var rear = vec3f(0.0);
  var candidates = lights;
  while (candidates != 0u) {
    let i = i32(countTrailingZeros(candidates));
    candidates &= candidates - 1u;
    let d3 = lightU.dyn[i].pos.xyz - p;
    let l = lightU.dyn[i];
    let d2 = dot(d3, d3);
    let e = movingIrradiance(i, l, d3, d2, select(0.6, 4.0, l.color.w > 1.5));
    if (any(e > vec3f(0.0))) {
      var vis = 1.0;
      if (i < i32(lightU.head2.w)) { vis = beamVisibility(i, p, vec3f(0.0), false); }
      if (vis > 0.0) {
        let ld = d3 * inverseSqrt(max(d2, 1e-6));
        vis *= plumeTransmissionO(origin, ld, sqrt(d2));
        let cosine = dot(ld, rd);
        let source = e * vis * sprayScatter(m, cosine);
        if (i < i32(lightU.head2.w)) { backscatter = max(backscatter, beamVeil(l.pos.xyz, view.camPos.xyz, cosine)); }
        if (l.color.w > 0.5 && l.color.w < 1.5) { rear += source; }
        else { moving += source; }
      }
    }
  }
  let nr = i32(su.info.x);
  for (var i = 0; i < nr; i++) {
    let d3 = su.lamp[i * 3].xyz - p;
    let d2 = dot(d3, d3);
    if (d2 > 256.0) { continue; }
    let Ld = d3 * inverseSqrt(max(d2, 1e-6));
    let ax = sat(dot(-Ld, su.lamp[i * 3 + 2].xyz));
    let win = 1.0 - d2 * d2 / 65536.0;
    if (ax > 0.0) {
      let vis = plumeTransmissionO(origin, Ld, sqrt(d2));
      rear += su.lamp[i * 3 + 1].rgb * (vis * ax * ax * win * win / max(d2, 0.6)) * sprayScatter(m, dot(Ld, rd));
    }
  }
  // Sub-cell lamps can put their entire forward peak into a single grid sample.
  // Roll off the unresolved source radiance before integrating it over a large cell.
  // Apply one factor across RGB. Extinction and the visible safety LED stay intact.
  let sigma = dot(m, vec4f(1.0));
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
@compute @workgroup_size(4, 4, 4) fn inject(@builtin(global_invocation_id) id: vec3u) {
  let g = vu.grid.xyz;
  if (f32(id.x) >= g.x || f32(id.y) >= g.y || f32(id.z) >= g.z) { return; }
  let sp = ign(vec2f(id.xy), view.camUp.w);
  let jxy = (vec2f(sp, fract(sp * 1.618034)) - 0.5) * 0.85;
  let fuv = (vec2f(id.xy) + 0.5 + jxy) / g.xy;
  let zv = sliceZ(f32(id.z) + fract(vu.jitter.z + sp));
  let rayU = viewRayUV(fuv, vec2f(0.0));
  let p = view.camPos.xyz + rayU * zv;
  let rd = normalize(rayU);
  // ---- medium. The haze is already in the picture twice over: the sky-view LUT integrates it for the sky and the
  // lighting pass's applyFog for every surface, both as if all of it stood in sunlight. So the grid does not add the
  // haze again (at twenty times its density it did: an aureole three to five times the clear sky's around the sun, a
  // grey disc 20 degrees across, where the sky model alone follows the indicatrix of the CIE standard clear sky of
  // low turbidity, Kittler, Perez & Darula 1998 / CIE S 011, to within 20 per cent from 5 to 45 degrees off the sun:
  // measured at a sun 66 degrees up, 4.9 / 3.6 / 1.9 / 1.3 times the radiance 45 degrees off at 5 / 10 / 20 / 30
  // degrees, against the indicatrix's 4.4 / 3.5 / 2.3 / 1.6; with the grid's haze added, 11 times at 10). What the grid
  // holds of it is what those two cannot know: its shadows. A froxel of haze that the terrain, the cascades or the
  // venue shade does not scatter the sun's share of the light applyFog gave it, so that share is taken back here
  // (a negative in-scatter), and the shafts are the haze's own, as bright as the aerial perspective around them
  // (the same participating medium for the sky, the fog and the shafts: Hillaire 2015; Bauer 2019).
  // On top of it: the excess of the haze over the clear day's where the floodlights' cones need it at night
  // (medium.x - 1), and mist pooling over the ground, which neither model has, in full.
  let ground = textureSampleLevel(farPyr, lin, (p.xz - ff.origin) * ff.invSize, 1.5).r;
  let sigA = hazeSigma(p.y);     // (applyFog's medium)
  var sig = sigA * max(vu.medium.x - 1.0, 0.0) + vu.medium.y * exp(-max(p.y - ground, 0.0) / vu.medium.z);
  let n = textureSampleLevel(noise3, rep, (p + vu.noise.xyz) / 70.0, 0.0);
  sig *= mix(1.0, sat(n.r * 1.7 - 0.25) * 1.6, vu.noise.w);
  // ---- morning valley fog: after a clear, calm night the ground radiates its heat away, the air above it cools to
  // its dew point and drains downhill, and a bank of radiation fog fills the valley floor up to the inversion a few
  // tens of metres up, flat-topped at a fixed altitude rather than following the ground (Whiteman, "Mountain
  // Meteorology", 2000). Inside it the visibility is a few hundred metres (fog: under 1 km, WMO). Its top undulates
  // with the noise; the grid fades it out over its last 40 per cent so the bank has no edge where the grid ends (the
  // distance fog of the lighting pass does not carry it beyond).
  var sigV = 0.0;
  if (vu.valley.x > 0.0) {
    let top = vu.valley.z * (0.75 + 0.5 * n.g);
    sigV = vu.valley.x * (1.0 - smoothstep(0.55 * top, top, p.y - vu.valley.y)) * mix(0.7, 1.3, n.r)
         * (1.0 - smoothstep(0.6 * vu.depth.y, vu.depth.y, zv));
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
  let cb = lampCell(p);
  var slots = cb.y & 0xffu;
  while (slots != 0u) {
    let k = countTrailingZeros(slots);
    slots &= slots - 1u;
    let lid = cellLamp(cb.x, k);
    let lv = staticLampLevel(lid);
    Lst += addLamp(staticLights[lid], p, rd, lv);
  }
  var Ldyn = vec3f(0.0);
  // History rejection depends on lamp proximity, including the unlit side of a beam.
  var nearest2 = 75.0 * 75.0;
  let lights = fogLights(id);
  let candMask = lights.x;
  let nearMask = lights.y;
  var allMask = candMask | nearMask;
  while (allMask != 0u) {
    let i = countTrailingZeros(allMask);
    let bit = 1u << i;
    allMask &= allMask - 1u;
    let l = lightU.dyn[i];
    let d3 = l.pos.xyz - p;
    let d2 = dot(d3, d3);
    if ((nearMask & bit) != 0u) { nearest2 = min(nearest2, d2); }
    if ((candMask & bit) != 0u) {
      let ii = i32(i);
      if (ii < i32(lightU.head2.w)) {
        // projector beam: one beamCoords/lampFrame evaluation for the profile and the depth lookup
        let r2 = l.pos.w * l.pos.w;
        if (d2 < r2 && d2 >= 1e-8) {
          let Ld = d3 * inverseSqrt(d2);
          let cd = dot(-Ld, l.dir.xyz);
          if (cd >= inverseSqrt(1.0 + l.prm.y * l.prm.y)) {
            let q = beamCoords(l, -d3);
            let f = sat(1.0 - sq(d2 / r2));
            let e = l.color.rgb * beamProfile(q.xy) * (f * f / max(0.67 + d2, 4.0));
            if (!all(e <= vec3f(0.0))) {
              var vis = 1.0;
              if (q.z > LAMP_NEAR) {
                let z = 1.0 - LAMP_NEAR / q.z - (0.0000024 + 0.0000036) - 0.001 / q.z;
                vis = textureSampleCompareLevel(beamDepth, shadowCmp, ndcToUv(q.xy), ii, z);
              }
              let veil = beamVeil(l.pos.xyz, view.camPos.xyz, dot(Ld, rd));
              let power = e * (lampPhase(Ld, rd) * vis) * (1.0 - veil * (0.76 + 0.13 * view.misc.z));
              let peak = max(power.r, max(power.g, power.b));
              Ldyn += power / (1.0 + peak * view.sunColor.w * (0.0018 + 0.011 * view.misc.z));
            }
          }
        }
      } else {
        let e = movingIrradiance(ii, l, d3, d2, select(1.0, 4.0, l.color.w > 1.5));
        if (!all(e <= vec3f(0.0))) {
          let power = e * (1.0 * lampPhase(normalize(d3), rd));
          // The moving beam can cross a whole cell before the next frame. Limit its
          // unresolved near-field peak, especially in rain, before temporal accumulation.
          let peak = max(power.r, max(power.g, power.b));
          Ldyn += power / (1.0 + peak * view.sunColor.w * (0.0018 + 0.011 * view.misc.z));
        }
      }
    }
  }
  let dynNear = 1.0 - smoothstep(18.0, 75.0, sqrt(nearest2));
  // the fog bank also scatters the light of the sky and of the ground below it (the irradiance probe holds E / pi,
  // the mean radiance over each hemisphere; isotropic scattering of both halves of the sphere)
  var amb = vec3f(0.0);
  if (sigV > 0.0) {
    amb = 0.5 * (textureSampleLevel(irrCube, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb + textureSampleLevel(irrCube, lin, vec3f(0.0, -1.0, 0.0), 0.0).rgb);
  }
  let sigT = sig + sigV;
  // (the lamps light the clear haze as well: neither the sky model nor applyFog holds their light)
  var cur = vec4f(Lin * sigT + (Lst + Ldyn) * (sigT + sigA) + amb * sigV - shade, sigT);
  // ---- temporal: reproject the froxel centre into last frame's grid. The history converges the depth jitter; where
  // the light of a moving car's lamps dominates, the history holds its last position, so the new frame weighs more
  // there (Hillaire, "Physically Based and Unified Volumetric Rendering in Frostbite", SIGGRAPH 2015: temporal
  // reprojection leaks moving lights). At 80 m/s the lit cone then trails by about one frame instead of eight. Where
  // the history is far brighter than the new frame (a lamp has moved on: more than the depth jitter's own spread),
  // it is let go as fast.
  let pc = view.camPos.xyz + viewRayUV((vec2f(id.xy) + 0.5) / g.xy, vec2f(0.0)) * sliceZ(f32(id.z) + 0.5);
  let prev = view.prevViewProjNJ * vec4f(pc, 1.0);
  if (prev.w > 0.0 && vu.jitter.w < 0.5) {
    let puv = ndcToUv(prev.xy / prev.w);
    let pz = log(max(prev.w, 1e-3) / vu.depth.x) / vu.depth.z;
    if (all(puv > vec2f(0.0)) && all(puv < vec2f(1.0)) && pz > 0.0 && pz < 1.0) {
      let h = textureSampleLevel(histTex, lin, vec3f(puv, pz), 0.0);
      let dynShare = luma(Ldyn) / max(luma(Lin + Lst + Ldyn), 1e-12);
      // Release stale history rapidly when a moving headlamp cone sweeps off a froxel (both dusk and night, out to
      // 75 m) or during fast camera pans, while keeping smooth temporal integration for steady sun shafts and floodlights.
      let left = select(0.0, smoothstep(0.45, 0.85, 1.0 - luma(cur.rgb) / max(luma(h.rgb), 1e-12)) * dynNear, dynNear > 0.01);
      let pan = length((puv - (vec2f(id.xy) + 0.5) / g.xy) * g.xy);
      let panW = sat((pan - 1.0) / 5.0) * 0.35;
      let alpha = max(max(mix(vu.depth.w, 0.78, dynShare), 0.78 * left), panW);
      cur = mix(h, cur, alpha);
    }
  }
  textureStore(outTex, id, min(finite4(cur, vec4f(0.0)), vec4f(6.0e4)));
  // The puffs, at the froxel's centre and from this frame alone: they move with the cars, and a history reprojected
  // as if they stood still trailed each plume by a car's length
  var spr = vec4f(0.0);
  if (su.info.y > 0.5) {
    let m = textureSampleLevel(sprayTex, lin, vec3f((vec2f(id.xy) + 0.5) / g.xy, (f32(id.z) + 0.5) / g.z), 0.0);
    if (m.x + m.y + m.z + m.w > 1e-5) {
      // Break up the smooth splats with two bands of the existing Worley tile. Both
      // have the same mean. Follow the wind in world space and fade below grid resolution.
      let coord = (pc - vec3f(su.info.z, 0.0, su.info.w)) / 9.5;
      let detail = textureSampleLevel(noise3, rep, coord, 0.0).rg;
      let delta = pc - view.camPos.xyz;
      // Lose detail bands as the light grid stops resolving them. Large fluctuations
      // in extinction read as holes, particularly when the lamps hit the droplets.
      let scale = (detail.r - detail.g) * (1.0 - smoothstep(5.0, 20.0, length(delta)));
      let gain = 1.0 + clamp(scale * 0.78, -0.25, 0.25);
      let water = chaseWater(delta, view.follow);
      spr = sprayLight(pc, normalize(delta), vec4f(m.x * water, m.yzw) * gain, lights.x);
    }
  }
  // Only the stable medium is fed back into history. Both the primary
  // and reflected rays see these same local coefficients this frame.
  let mixed = finite4(cur, vec4f(0.0)) + finite4(spr, vec4f(0.0));
  textureStore(mediumOut, id, clamp(mixed, vec4f(-6.0e4), vec4f(6.0e4)));
}`;

const INTEGRATE_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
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
    textureStore(outTex, vec3i(vec2i(id.xy), z), vec4f(acc, T));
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
    this.hazeNight = 6.0;
    // the clear air's share of the haze (main.js applySky): the rest is the falling rain's, which the night does not
    // thicken, and which the lamps light once (applyFog lights it with the sky only)
    this.clearShare = 1;
    this.mistDay = 0.0001; this.mistNight = 0.0002; this.mistHeight = 28;   // (a clear night: a veil, not a fog bank)
    this.anisotropy = 0.85;
    this.noise = 0.6;
    // morning valley fog (see INJECT_CS): how developed it is (0..1, from setClock / setWeather), the altitude of the
    // valley floor it fills (world y: the lake's surface), its extinction (1/m: visibility 3 / 6e-3 = 500 m) and depth
    this.valleyFog = 0; this.valleyFloor = 0; this.valleyDensity = 6e-3; this.valleyDepth = 45;
    this._clock = 0; this._rain = 0;
    this.frame = 0;
    this.data = new Float32Array(24);
    this.drift = [0, 0, 0];
    this.version = 0;
  }

  get enabled() { return this.quality !== 'low'; }

  // The race's time (the evening scale of main.js setEvening; below -2 the clock, solar hours - 24) and the weather
  // set how far the valley fog has developed. Radiation fog forms in the small hours under a clear sky, is densest
  // around sunrise and burns off as the sun warms the ground, thinning from about 07:30 and gone by about 10:00
  // (Whiteman 2000); rain mixes the air and leaves none, while the clear, still night after rain (wet ground) is
  // the classic case. The rain takes it by its rate (mm/h): a drizzle (under FOG_RAIN[0]) leaves the fog, and it
  // thins from there to nothing at FOG_RAIN[1], so a shower that sets in or eases off fades it rather than
  // switching it.
  setClock(t) { this._clock = t; this._valley(); }
  setWeather(rate) { this._rain = rate > 0 ? rate : 0; this._valley(); }
  _valley() {
    const h = this._clock < -2 ? this._clock + 24 : -1;
    const s = (a, b, x) => { const k = Math.min(Math.max((x - a) / (b - a), 0), 1); return k * k * (3 - 2 * k); };
    this.valleyFog = h < 0 ? 0 : s(2, 5, h) * (1 - s(7.5, 10, h)) * (1 - s(FOG_RAIN[0], FOG_RAIN[1], this._rain));
  }

  async init() {
    this.ubo = uniformBuffer('volumetrics', this.data.byteLength);
    this.fogLights = new FogLights();
    this.lightUbo = uniformBuffer('vol-lights', this.fogLights.masks.byteLength);
    this._dummyView = texture('vol-dummy', 'rgba16float', 1, 1, { layers: 1, dimension: '3d', usage: GPUTextureUsage.TEXTURE_BINDING }).createView({ dimension: '3d' });
    this._sprayDummyU = uniformBuffer('vol-spray-dummy', 16 + REAR_LAMPS * 48);
    [this.pInject, this.pIntegrate] = await Promise.all([
      computePassPipeline('vol-inject', INJECT_CS, 'inject'),
      computePassPipeline('vol-integrate', INTEGRATE_CS, 'integrate'),
    ]);
    this._alloc();
  }

  // the froxel grid of the current quality, null when off
  get _gridSize() { return this.enabled ? GRIDS[this.quality] || GRIDS.high : null; }

  setQuality(q) {
    const old = this._gridSize;
    this.quality = q === 'auto' ? 'high' : q;
    if (this._gridSize !== old) this._alloc();
  }

  _alloc() {
    if (this.scat) {
      for (const t of [this.scat, this.hist, this.integ, this.mediumTex]) t.destroy();
      this.scat = this.hist = this.integ = this.mediumTex = null;
      this.scatterViews = this.groups = null;
    }
    if (!this.enabled) {
      this.grid = [1, 1, 1];
      this.integView = this.mediumView = this._dummyView;
      this.reset = true;
      this.version++;
      return;
    }
    const [gx, gy, gz] = this.grid = this._gridSize;
    const U = GPUTextureUsage;
    const mk = (label, usage) => texture(label, 'rgba16float', gx, gy, { layers: gz, dimension: '3d', usage });
    this.scat = mk('vol-scatter', U.STORAGE_BINDING | U.TEXTURE_BINDING);
    this.hist = mk('vol-history', U.STORAGE_BINDING | U.TEXTURE_BINDING);
    this.scatterViews = [this.scat.createView(), this.hist.createView()];
    this.writeIndex = 0;
    this.integ = mk('vol-integrated', U.STORAGE_BINDING | U.TEXTURE_BINDING);
    this.integView = this.integ.createView({ dimension: '3d' });
    this.mediumTex = mk('vol-medium', U.STORAGE_BINDING | U.TEXTURE_BINDING);
    this.mediumView = this.mediumTex.createView({ dimension: '3d' });
    this.reset = true;
    this.version++;
    if (this.res) this.bind(this.res);
  }

  // The particles' grid of spray, smoke and dust (particles.js volume): { view, ubo }, null for none
  setSpray(sp) {
    this.spray = sp;
    if (this.res) this.bind(this.res);
  }

  // res: { viewUbo, shadows, farfield, lights, clouds, atmosphere }
  bind(res) {
    this.res = res;
    if (!this.scat) return;
    const lin = sampler('linear'), Ff = res.farfield, Li = res.lights, C = res.clouds, A = res.atmosphere;
    const views = this.scatterViews;
    this.groups = views.map((out, i) => ({
      inject: bindGroup(this.pInject, 0, [
        res.viewUbo, this.ubo, res.shadows.ubo, res.shadows.arrayView, sampler('shadow'),
        Ff.ubo, Ff.horizonView, Ff.pyrView, lin, Li.ubo, Li.staticBuf, Li.cellBuf,
        C.detailView, sampler('linearRepeat'), views[1 - i], out,
        C.ubo, C.shadowView, A.ubo, A.transTex, A.irrView, A.skyTex,
        this.spray?.view || this._dummyView, this.mediumView, this.spray?.ubo || this._sprayDummyU, Li.projectors.depthView, this.lightUbo,
      ]),
      integrate: bindGroup(this.pIntegrate, 0, [res.viewUbo, this.ubo, this.mediumView, this.integView]),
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
    u[12] = 0; u[13] = 0; u[14] = halton(i, 2); u[15] = this.reset ? 1 : 0;
    u[16] = this.drift[0]; u[17] = this.drift[1]; u[18] = this.drift[2]; u[19] = this.noise;
    // (as it burns off, the bank thins and its top lifts a little)
    const vf = this.valleyFog;
    u[20] = this.valleyDensity * vf; u[21] = this.valleyFloor; u[22] = this.valleyDepth * (1 + 0.4 * (1 - vf)); u[23] = 0;
    gpu.device.queue.writeBuffer(this.ubo, 0, u);
  }

  run(enc, view) {
    if (!this.enabled || !this.groups) return;
    const words = this.fogLights.build(view.data, this.res.lights.data, this.data);
    gpu.device.queue.writeBuffer(this.lightUbo, 0, this.fogLights.masks, 0, words);
    const group = this.groups[this.writeIndex];
    const [gx, gy, gz] = this.grid;
    let c = enc.beginComputePass({ label: 'vol-inject' });
    c.setPipeline(this.pInject); c.setBindGroup(0, group.inject); c.dispatchWorkgroups(Math.ceil(gx / 4), Math.ceil(gy / 4), Math.ceil(gz / 4));
    c.end();
    c = enc.beginComputePass({ label: 'vol-integrate' });
    dispatch2D(c, this.pIntegrate, group.integrate, gx, gy);
    c.end();
    this.writeIndex = 1 - this.writeIndex;
    this.reset = false;
  }
}

export { WGSL_VOL_U, WGSL_VOL_APPLY, Volumetrics };
