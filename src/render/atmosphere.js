// Physically based sky (after S. Hillaire, "A Scalable and Production Ready Sky and Atmosphere Rendering Technique"):
// transmittance and multiple-scattering LUTs, a per-frame sky-view LUT, and an environment probe
// (radiance cube with GGX-prefiltered mips + diffuse irradiance cube) built from it.
// Distances inside the atmosphere model are kilometres. LUT radiance is per unit of top-of-atmosphere
// illuminance; multiply by SUN_ILLUMINANCE for nits.
import { bindings, tex2d, texCube, uniform } from './bindings.js';
import { gpu, layerView, texture, uniformBuffer, fullscreenPipeline, bindGroup, drawFullscreen, sampler, WGSL_DOWN_COLOR } from '../gpu/device.js';
import { WGSL_COMMON } from './common.js';
import { WGSL_FARFIELD, FAR_BYTES } from './farfield.js';
import { clamp } from '../core/math.js';

// The sun and the air in linear sRGB. A sky computed at three wavelengths and shown as red, green and blue comes out too
// deep and too green by day and magenta after sunset, because the primaries are not single wavelengths. So these are the
// values with which this model's sun and sky meet a spectral one (15 wavelengths, 400-680 nm, the solar spectrum and ozone
// cross-section of Bruneton 2017, CIE 1931 observer) within some 2 % at suns from 61 degrees up to 3.5 below the horizon.
const SUN_ILLUMINANCE = [145900, 128800, 128400];   // lux above the atmosphere (132,500 in all)
const RAY_S = [7.11e-3, 14.24e-3, 33.05e-3], OZO_A = [2.51e-3, 1.749e-3, 0.08e-3];       // Rayleigh scattering and ozone absorption per km
// The full moon as the light source: about 0.32 lux above the atmosphere (0.27 at the ground with the moon high), a
// little redder than sunlight (the lunar soil's albedo rises toward the red). The moonlit sky is the daylit sky
// scattered from this source, so the same model renders it.
const MOONLIGHT = [2.45e-6, 2.38e-6, 2.18e-6];
const SKY_VIEW_SIZE = [192, 108];
const TRANS_SIZE = [256, 64];
const MS_SIZE = 32;
const PROBE_SIZE = 128;
const PROBE_MIPS = 5;
const IRR_SIZE = 16;

const RG = 6360, RT = 6460;
// Mie (aerosol) coefficients per km at sea-level density, as Hillaire 2020 and UE's SkyAtmosphere give them:
// scattering 3.996e-3 and extinction 4.440e-3, so absorption 0.444e-3 and a single-scattering albedo of 0.9, that of
// continental aerosol (OPAC, Hess et al. 1998).
const MIE_S = 3.996e-3, MIE_A = 0.444e-3;
const PRE_COUNT = 40, IRR_SQ = 10;
const FILTERED = PROBE_MIPS - 1, PRE_SAMPLES = FILTERED * PRE_COUNT;

const WGSL_ATMO = /* wgsl */`
const RG = 6360.0;
const RT = 6460.0;
const RAY_S = vec3f(${RAY_S});
const MIE_S = ${MIE_S};
const MIE_A = ${MIE_A};
const OZO_A = vec3f(${OZO_A});
struct AtmoU {
  sunDir: vec4f,     // xyz light direction, w night skyglow
  p0: vec4f,         // x = camera altitude (km above sea level), y = haze amount, z = haze scale height (km), w = haze base altitude (km)
  p1: vec4f,         // x = ground albedo, y = mie anisotropy
  sunE: vec4f,       // rgb = sun illuminance above the atmosphere
  skyA: vec4f,       // x = horizon dip beta (rad), yz = normalized sun azimuth on xz
}
struct Medium { rayS: vec3f, mieS: f32, ext: vec3f }
fn mediumAt(h: f32, au: AtmoU) -> Medium {
  let hh = max(h, 0.0);
  let dR = exp(-hh / 8.0);
  let dM = exp(-hh / 1.2) + au.p0.y * exp(-max(hh - au.p0.w, 0.0) / au.p0.z);
  let dO = max(0.0, 1.0 - abs(hh - 25.0) / 15.0);
  var m: Medium;
  m.rayS = RAY_S * dR; m.mieS = MIE_S * dM;
  m.ext = m.rayS + vec3f((MIE_S + MIE_A) * dM) + OZO_A * dO;
  return m;
}
fn phaseR(c: f32) -> f32 { return 3.0 / (16.0 * PI) * (1.0 + c * c); }
fn phaseM(c: f32, g: f32) -> f32 {
  let g2 = g * g;
  return 3.0 / (8.0 * PI) * ((1.0 - g2) * (1.0 + c * c)) / ((2.0 + g2) * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}
// nearest positive hit of a ray with a sphere centred at the origin, or -1
fn raySphere(ro: vec3f, rd: vec3f, rad: f32) -> f32 {
  let b = dot(ro, rd); let c = dot(ro, ro) - rad * rad;
  let disc = b * b - c;
  if (disc < 0.0) { return -1.0; }
  let sq = sqrt(disc);
  let t0 = -b - sq; let t1 = -b + sq;
  if (t0 > 0.0) { return t0; }
  if (t1 > 0.0) { return t1; }
  return -1.0;
}
fn transUV(r: f32, mu: f32) -> vec2f {
  let H = sqrt(RT * RT - RG * RG);
  let rho = sqrt(max(r * r - RG * RG, 0.0));
  let disc = r * r * (mu * mu - 1.0) + RT * RT;
  let d = max(-r * mu + sqrt(max(disc, 0.0)), 0.0);
  let dmin = RT - r; let dmax = rho + H;
  return vec2f((d - dmin) / (dmax - dmin), rho / H);
}
fn transLut(t: texture_2d<f32>, s: sampler, r: f32, mu: f32) -> vec3f {
  return textureSampleLevel(t, s, transUV(r, mu), 0.0).rgb;
}
// sky-view LUT mapping: v = elevation (horizon at 0.5, squared for resolution there), u = azimuth from the sun
fn skyViewUVParams(dir: vec3f, beta: f32, b: vec2f) -> vec2f {
  let el = asin(clamp(dir.y, -1.0, 1.0));
  var v: f32;
  if (el >= -beta) { v = 0.5 * (1.0 - sqrt(sat((el + beta) / (0.5 * PI + beta)))); v = min(v, 0.5 - 0.5 / ${SKY_VIEW_SIZE[1]}.0); }
  else { v = 0.5 * (1.0 + sqrt(sat((-beta - el) / (0.5 * PI - beta)))); v = max(v, 0.5 + 0.5 / ${SKY_VIEW_SIZE[1]}.0); }
  let a = normalize(vec2f(dir.x, dir.z) + vec2f(1e-6, 0.0));
  let phi = acos(clamp(dot(a, b), -1.0, 1.0));
  return vec2f(sqrt(phi / PI), v);
}`;

// Shared sun transmittance & sky-view lookups (expect au: AtmoU, transTex / skyTex, lin: sampler).
const WGSL_SUN_AT = /* wgsl */`
fn sunAtAlt(h: f32) -> vec3f {
  let r = RG + au.p0.w + max(h, -100.0) * 0.001;
  let mu = au.sunDir.y;
  let limb = -sqrt(max(1.0 - (RG * RG) / (r * r), 0.0));
  return au.sunE.rgb * transLut(transTex, lin, r, mu) * smoothstep(limb - 0.0046, limb + 0.0046, mu);
}`;
const WGSL_SKY_RAD = /* wgsl */`
fn skyRad(dir: vec3f) -> vec3f { return textureSampleLevel(skyTex, lin, skyViewUVParams(dir, au.skyA.x, au.skyA.yz), 0.0).rgb * au.sunE.rgb; }`;

// Cloud panorama mapping (upper hemisphere): u = azimuth, v = sqrt(elevation / 90 deg) for resolution at the horizon.
const WGSL_DOME_UV = /* wgsl */`
fn domeUV(d: vec3f) -> vec2f {
  let u = atan2(d.z, d.x) / TAU + 0.5;
  let v = sqrt(asin(clamp(d.y, 0.0, 1.0)) / (0.5 * PI));
  return vec2f(u, clamp(v, 0.004, 0.996));
}
fn domeDir(uv: vec2f) -> vec3f {
  let az = (uv.x - 0.5) * TAU; let el = uv.y * uv.y * 0.5 * PI;
  return vec3f(cos(el) * cos(az), sin(el), cos(el) * sin(az));
}`;

const TRANS_FS = /* wgsl */`
${WGSL_COMMON}
${WGSL_ATMO}
@group(0) @binding(0) var<uniform> au: AtmoU;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let H = sqrt(RT * RT - RG * RG);
  let rho = H * in.uv.y;
  let r = sqrt(rho * rho + RG * RG);
  let dmin = RT - r; let dmax = rho + H;
  let d = dmin + in.uv.x * (dmax - dmin);
  var mu = 1.0;
  if (d > 0.0) { mu = clamp((H * H - rho * rho - d * d) / (2.0 * r * d), -1.0, 1.0); }
  // optical depth to the top of the atmosphere
  let N = 48;
  var od = vec3f(0.0);
  for (var i = 0; i < N; i++) {
    let x = (f32(i) + 0.5) / f32(N);
    let t = d * x * x;                         // denser near the start, where the haze layer is
    let dt = d * 2.0 * x / f32(N);
    let h = sqrt(r * r + t * t + 2.0 * r * t * mu) - RG;
    od += mediumAt(h, au).ext * dt;
  }
  return vec4f(exp(-od), 1.0);
}`;

const MS_FS = /* wgsl */`
${WGSL_COMMON}
${WGSL_ATMO}
@group(0) @binding(0) var<uniform> au: AtmoU;
@group(0) @binding(1) var transTex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let muS = in.uv.x * 2.0 - 1.0;
  let r = RG + 0.01 + in.uv.y * (RT - RG - 0.02);
  let sun = vec3f(sqrt(max(1.0 - muS * muS, 0.0)), muS, 0.0);
  let pos = vec3f(0.0, r, 0.0);
  var L2 = vec3f(0.0); var fms = vec3f(0.0);
  let SQ = 8;
  for (var i = 0; i < SQ; i++) { for (var j = 0; j < SQ; j++) {
    let u = (f32(i) + 0.5) / f32(SQ); let v = (f32(j) + 0.5) / f32(SQ);
    let ct = 1.0 - 2.0 * u; let st = sqrt(max(1.0 - ct * ct, 0.0)); let ph = TAU * v;
    let dir = vec3f(st * cos(ph), ct, st * sin(ph));
    let tg = raySphere(pos, dir, RG); let ta = raySphere(pos, dir, RT);
    let tmax = select(ta, tg, tg > 0.0);
    var T = vec3f(1.0); var Lp = vec3f(0.0); var Lf = vec3f(0.0);
    let N = 20;
    let dt = tmax / f32(N);
    for (var k = 0; k < N; k++) {
      let p = pos + dir * (f32(k) + 0.3) * dt;
      let pr = length(p);
      let m = mediumAt(pr - RG, au);
      let sc = m.rayS + vec3f(m.mieS);
      let muP = dot(p, sun) / pr;
      var Ts = transLut(transTex, samp, pr, muP);
      if (raySphere(p, sun, RG) > 0.0) { Ts = vec3f(0.0); }
      let stepT = exp(-m.ext * dt);
      let integ = (vec3f(1.0) - stepT) / max(m.ext, vec3f(1e-7));
      Lp += T * sc * Ts * (1.0 / (4.0 * PI)) * integ;
      Lf += T * sc * integ;
      T *= stepT;
    }
    if (tg > 0.0) {
      let p = pos + dir * tg; let pr = length(p);
      let muP = dot(p, sun) / pr;
      Lp += T * transLut(transTex, samp, pr, muP) * sat(muP) * au.p1.x / PI;
    }
    L2 += Lp; fms += Lf;
  } }
  let n = f32(SQ * SQ);
  L2 /= n; fms /= n;
  return vec4f(L2 / (vec3f(1.0) - fms), 1.0);
}`;

const SKYVIEW_FS = /* wgsl */`
${WGSL_COMMON}
${WGSL_ATMO}
${bindings({ au: uniform('AtmoU'), transTex: tex2d, msTex: tex2d, samp: 'sampler' })}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let r = RG + au.p0.x;
  let beta = au.skyA.x;
  var el: f32;
  if (in.uv.y < 0.5) { let t = 1.0 - 2.0 * in.uv.y; el = -beta + (0.5 * PI + beta) * t * t; }
  else { let t = 2.0 * in.uv.y - 1.0; el = -beta - (0.5 * PI - beta) * t * t; }
  let phi = PI * in.uv.x * in.uv.x;
  let dir = vec3f(cos(el) * cos(phi), sin(el), cos(el) * sin(phi));
  let sEl = asin(clamp(au.sunDir.y, -1.0, 1.0));
  let sun = vec3f(cos(sEl), sin(sEl), 0.0);
  let pos = vec3f(0.0, r, 0.0);
  let tg = raySphere(pos, dir, RG); let ta = raySphere(pos, dir, RT);
  let tmax = select(ta, tg, tg > 0.0);
  let cosT = dot(dir, sun);
  let sinEl = sun.y;
  let rr = r * r;
  let H = sqrt(RT * RT - RG * RG);
  let pR = phaseR(cosT); let pM = phaseM(cosT, au.p1.y);
  var T = vec3f(1.0); var L = vec3f(0.0);
  let N = 40;
  for (var k = 0; k < N; k++) {
    let x0 = f32(k) / f32(N); let x1 = f32(k + 1) / f32(N);
    let t0 = tmax * x0 * x0; let t1 = tmax * x1 * x1;
    let dt = t1 - t0;
    let ts = t0 + 0.4 * dt;
    let pr2 = rr + 2.0 * r * dir.y * ts + ts * ts;
    let pr = sqrt(max(pr2, 1e-12));
    let m = mediumAt(pr - RG, au);
    let proj = r * sinEl + cosT * ts;
    let muP = proj / pr;
    let c = pr2 - RG * RG;
    let rho = sqrt(max(c, 0.0));
    let disc = proj * proj - pr2 + RT * RT;
    let d = max(-proj + sqrt(max(disc, 0.0)), 0.0);
    let dmin = RT - pr;
    let TsUV = vec2f((d - dmin) / (rho + H - dmin), rho / H);
    var Ts = textureSampleLevel(transTex, samp, TsUV, 0.0).rgb;
    let bb = proj;
    let hdisc = bb * bb - c;
    if (hdisc >= 0.0 && (bb < 0.0 || c < 0.0)) { Ts = vec3f(0.0); }
    let ms = textureSampleLevel(msTex, samp, vec2f(muP * 0.5 + 0.5, sat((pr - RG) / (RT - RG))), 0.0).rgb;
    let S = (m.rayS * pR + vec3f(m.mieS * pM)) * Ts + (m.rayS + vec3f(m.mieS)) * ms;
    let stepT = exp(-m.ext * dt);
    L += T * S * (vec3f(1.0) - stepT) / max(m.ext, vec3f(1e-7));
    T *= stepT;
  }
  // Broad spill from the race grounds and surrounding towns, strongest on
  // long paths through the lower atmosphere. Put it in the radiance LUT so
  // paint, wet tarmac, fog and sky all see the same low, cool horizon.
  if (au.sunDir.w > 0.0) {
    let low = exp(-max(0.0, dir.y) * 4.6);
    let glow = mix(vec3f(0.042, 0.075, 0.126), vec3f(0.243, 0.315, 0.418), low);
    let halo = vec3f(0.14, 0.17, 0.225) * pow(sat(cosT), 24.0);
    L += (glow + halo) * au.sunDir.w / max(au.sunE.rgb, vec3f(0.01));
  }
  return vec4f(L, luma(T));
}`;

// Cube face from the sky-view LUT; below the horizon a hazy ground stands in for the landscape.
const CUBE_WGSL = /* wgsl */`
// One direct draw per face. Its first instance selects the face and either
// the clear-sky seed or the roughness level. No per-face buffer uploads.
struct CubeIn { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) slot: u32 }
@vertex fn vs_cube(@builtin(vertex_index) i: u32, @builtin(instance_index) slot: u32) -> CubeIn {
  let v = fullscreenVertex(i);
  return CubeIn(v.pos, v.uv, slot);
}
fn cubeDir(in: CubeIn) -> vec3f {
  let face = i32(in.slot % 6u);
  let uv = in.uv;
  let a = uv.x * 2.0 - 1.0; let b = 1.0 - uv.y * 2.0;
  switch (face) {
    case 0 { return normalize(vec3f(1.0, b, -a)); }
    case 1 { return normalize(vec3f(-1.0, b, a)); }
    case 2 { return normalize(vec3f(a, 1.0, -b)); }
    case 3 { return normalize(vec3f(a, -1.0, b)); }
    case 4 { return normalize(vec3f(a, b, 1.0)); }
    default { return normalize(vec3f(-a, b, -1.0)); }
  }
}`;
const ROAD_BELOW = '0.8';      // metres from the probe down to the road, as from the middle of a car's side
const PROBE_FACE_FS = /* wgsl */`
${WGSL_COMMON}
${WGSL_ATMO}
${CUBE_WGSL}
${WGSL_DOME_UV}
${bindings({
  au: uniform('AtmoU'), skyTex: tex2d, transTex: tex2d, samp: 'sampler', domeTex: tex2d,
  domeSamp: 'sampler',
})}
// the land around the camera: mountains and forest from the far-field height pyramid, so reflections and the
// ambient light see real ridges instead of a flat hazy ground
${bindings({
  ff: uniform('FarU'), farPyr: tex2d, farNormal: tex2d, forestMask: tex2d, horizonTex: tex2d,
  lin: 'sampler',
}, 0, 1)}
struct ProbeAt {
  cam: vec4f,        // xyz = probe position (world, m), w = 1 to trace the land
  road: vec4f,       // the track beside it: xy = direction to its left (world xz), z = the probe's distance left of the centre line, w = half its width (0: none)
  beam: vec4f,       // x = the share of the sun's beam that the clouds let through (0 under a closed rain deck)
}
@group(1) @binding(6) var<uniform> probe: ProbeAt;
${WGSL_FARFIELD}
@fragment fn fs_main(in: CubeIn) -> @location(0) vec4f {
  let dir = cubeDir(in);
  let sun = au.sunDir.xyz;
  var sky = textureSampleLevel(skyTex, samp, skyViewUVParams(dir, au.skyA.x, au.skyA.yz), 0.0).rgb * au.sunE.rgb;
  // The seed for cloud lighting must see the clear sky.
  if (in.slot < 6u) {
    let cl = mix(vec4f(0.0, 0.0, 0.0, 1.0), textureSampleLevel(domeTex, domeSamp, domeUV(dir), 0.0), smoothstep(-0.01, 0.01, dir.y));
    sky = sky * cl.a + cl.rgb;
  }
  let landTrace = probe.cam.w > 0.5 && dir.y < 0.4;
  var E = vec3f(0.0);
  var up = vec3f(0.0); var hz = vec3f(0.0);
  if (dir.y < 0.0 || landTrace) {
    up = textureSampleLevel(skyTex, samp, skyViewUVParams(vec3f(0.0, 1.0, 0.0), au.skyA.x, au.skyA.yz), 0.0).rgb * au.sunE.rgb;
    hz = textureSampleLevel(skyTex, samp, skyViewUVParams(normalize(vec3f(dir.x, max(dir.y, 0.0) * 0.5 + 0.02, dir.z)), au.skyA.x, au.skyA.yz), 0.0).rgb * au.sunE.rgb;
    // (under a closed deck the light on the ground, and the haze over it, are the clouds')
    if (in.slot < 6u && probe.beam.x < 1.0) {
      let over = textureSampleLevel(domeTex, domeSamp, domeUV(vec3f(0.0, 1.0, 0.0)), 0.0);
      let rim = textureSampleLevel(domeTex, domeSamp, domeUV(normalize(vec3f(dir.x, 0.05, dir.z))), 0.0);
      up = mix(up * over.a + over.rgb, up, probe.beam.x); hz = mix(hz * rim.a + rim.rgb, hz, probe.beam.x);
    }
  }
  if (dir.y < 0.0) {
    // ground stand-in: lit by sun and sky, fading into the horizon haze
    let r = RG + au.p0.x;
    let Ts = transLut(transTex, samp, r, sun.y) * step(-0.02, sun.y);
    E = au.sunE.rgb * Ts * max(sun.y, 0.0) * probe.beam.x + up * PI * 0.8;
    let ground = vec3f(0.055, 0.075, 0.04) * E / PI;
    sky = mix(ground, hz, exp(dir.y * 9.0));
  }
  if (landTrace) {
    let ro = probe.cam.xyz + vec3f(0.0, 1.5, 0.0);
    let t = traceFar(ro, dir, 30.0, 40, 4200.0);
    if (t > 0.0) {
      let hit = ro + dir * t;
      let rh = RG + au.p0.w + max(hit.y, -100.0) * 0.001;
      let sunE = au.sunE.rgb * transLut(transTex, samp, rh, sun.y) * smoothstep(-0.01, 0.0, sun.y) * probe.beam.x;
      let land = shadeFar(hit, sunE, sun, up * 0.8);
      // aerial perspective toward the horizon haze of that azimuth
      sky = mix(hz, land, exp(-t * 0.00011));
    }
  }
  // The track the camera stands by, a straight strip of asphalt under a car's flank: without it whatever stands on
  // the road mirrored the meadow in its lower half. A bend leaves the strip some way off, so it ends there.
  if (dir.y < 0.0 && probe.road.w > 0.0) {
    let t = ${ROAD_BELOW} / max(-dir.y, 1e-3);
    let off = abs(probe.road.z + dot(dir.xz, probe.road.xy) * t);
    let cover = (1.0 - smoothstep(probe.road.w - 0.5, probe.road.w + 0.5 + 0.02 * t, off)) * (1.0 - smoothstep(50.0, 160.0, t));
    // (in the rain it carries a film of water, which mirrors the deck at a glancing angle)
    let film = (1.0 - probe.beam.x) * 0.7 * (0.02 + 0.98 * pow(1.0 + dir.y, 5.0));
    sky = mix(sky, vec3f(0.075, 0.075, 0.078) * E / PI + hz * film, cover);
  }
  return vec4f(hdr3(sky), 1.0);
}`;

// Rotate the precomputed GGX and cosine hemisphere directions into the tangent frame.
// The local z component is N.L. The raw pyramid starts one level below the mirror image.
const FILTER_FS = /* wgsl */`
${WGSL_COMMON}
${CUBE_WGSL}
struct PreU { pre: array<vec4f, ${PRE_SAMPLES}>, irr: array<vec4f, ${IRR_SQ * IRR_SQ}> }
${bindings({ src: texCube, samp: 'sampler', pre: uniform('PreU') })}
@fragment fn prefilter(in: CubeIn) -> @location(0) vec4f {
  let B = orthoBasis(cubeDir(in));
  let base = (in.slot / 6u) * ${PRE_COUNT}u;
  var sum = vec3f(0.0); var wsum = 0.0;
  for (var i = 0u; i < ${PRE_COUNT}u; i++) {
    let e = pre.pre[base + i];
    if (e.z <= 0.0) { continue; }
    sum += textureSampleLevel(src, samp, B * e.xyz, e.w).rgb * e.z;
    wsum += e.z;
  }
  return vec4f(sum / wsum, 1.0);
}
struct IrrOut { @location(0) all: vec4f, @location(1) sky: vec4f }
@fragment fn irradiance(in: CubeIn) -> IrrOut {
  let N = cubeDir(in);
  let B = orthoBasis(N);
  var sum = vec3f(0.0); var sumSky = vec3f(0.0);
  let SQ = ${IRR_SQ};
  for (var i = 0u; i < ${IRR_SQ * IRR_SQ}u; i++) {
    // cosine-weighted hemisphere: the estimator of E / pi is the plain average of radiance
    let e = pre.irr[i].xyz;
    let d = B * e;
    let c = textureSampleLevel(src, samp, d, 2.0).rgb;
    // (the sky-only target leaves the lower hemisphere to the ground-bounce pass)
    sum += c; sumSky += c * smoothstep(-0.04, 0.02, d.y);
  }
  // (a room, alpha 2, has no such pass: what the rays meet there is lit by all of it, and in full: rtscene.js openAmbient
  // leaves 0.15 of a sky to the landscape's own shade)
  if (textureSampleLevel(src, samp, N, 0.0).a > 1.5) { sumSky = sum / 0.85; }
  return IrrOut(vec4f(sum / f32(SQ * SQ), 1.0), vec4f(sumSky / f32(SQ * SQ), 1.0));
}`;

// Hammersley sequence. With V=N, GGX importance sampling gives D/4 as
// the reflected direction's PDF. The roughest lobe stops at the horizon.
function buildProbeTables() {
  const out = new Float32Array((PRE_SAMPLES + IRR_SQ * IRR_SQ) * 4);
  const solidAngle = 4 * Math.PI / (6 * PROBE_SIZE ** 2);
  let k = 0;
  for (let m = 1; m <= FILTERED; m++) {
    const a2 = (m / FILTERED) ** 4;
    for (let i = 0; i < PRE_COUNT; i++) {
      let y = 0;
      for (let j = i, bit = 0.5; j; j >>>= 1, bit *= 0.5) y += (j & 1) * bit;
      const phi = 2 * Math.PI * i / PRE_COUNT;
      const cos2 = (1 - y) / (1 + (a2 - 1) * y);
      const r = 2 * Math.sqrt(cos2 * (1 - cos2));
      const pdf = a2 / (4 * Math.PI * (1 + (a2 - 1) * cos2) ** 2);
      const lod = -0.5 * Math.log2((PRE_COUNT * pdf + 1e-4) * solidAngle);
      out.set([r * Math.cos(phi), r * Math.sin(phi), 2 * cos2 - 1, lod], k);
      k += 4;
    }
  }
  for (let i = 0; i < IRR_SQ; i++) for (let j = 0; j < IRR_SQ; j++) {
    const u = (i + 0.5) / IRR_SQ, phi = 2 * Math.PI * (j + 0.5) / IRR_SQ;
    out.set([Math.sqrt(u) * Math.cos(phi), Math.sqrt(u) * Math.sin(phi), Math.sqrt(1 - u)], k);
    k += 4;
  }
  return out;
}

class Atmosphere {
  constructor() {
    this.sunDir = [0, 1, 0];
    this.camAltKm = 1.1;
    // Strength of the valley haze layer (multiplies clean-air Mie density). At the valley floor it gives a Mie
    // extinction of 0.052 / km, and with the air's 0.012 a meteorological range (Koschmieder, V = 3.912 / extinction)
    // of about 60 km, within the 40-80 km of a clear summer day in the Alps.
    this.setAir();
    // It fills the boundary layer, on a summer day a kilometre or two deep: with the circuits' surface values that makes an
    // aerosol optical depth of 0.08 to 0.17, as AERONET measures over western Europe. A shallow layer leaves the air of a
    // high summit above it: a dark, deep blue sky, and shade that is lit by nothing else.
    this.hazeScale = 1.5;    // km
    this.groundAlbedo = 0.25;
    this.mieG = 0.78;
    this.sunColor = [0, 0, 0];
    this._transOut = [0, 0, 0];
    this._srcOut = [0, 0, 0];
    this._zeroCam = [0, 0, 0];
    this._lutHaze = NaN;
    this._lutScale = NaN;
    this._lutBase = NaN;
    this._lutAlbedo = NaN;
    this._irrSeeded = false;
    this.overcast = 0;                // 0 .. 1 (clouds.js)
    this._probeDirty = true;
    this._probeFace = 0;
    this._probeSun = [0, 0, 0];
    this._hasProbeSun = false;
    this._probeAlt = NaN;
    this._skyBeta = 0; this._skyAzX = 1; this._skyAzZ = 0;
    this._skyReady = false; this._skyAlt = NaN; this._skySunY = NaN; this._skyMieG = NaN;
  }

  // The circuit's air: the haze (see the constructor) and the altitude (km above sea level) of world y = 0, above which
  // it thins out. The defaults are the alpine valley floor's. update() redraws the tables when they change.
  setAir(haze = 11.3, base = 1.1) {
    this.haze = haze;
    this.hazeBase = base;
  }

  async init() {
    const d = gpu.device;
    this.room = null; this._roomDirty = false;
    this.transTex = texture('atmo-trans', 'rgba16float', TRANS_SIZE[0], TRANS_SIZE[1]);
    this.msTex = texture('atmo-ms', 'rgba16float', MS_SIZE, MS_SIZE);
    this.skyTex = texture('atmo-skyview', 'rgba16float', SKY_VIEW_SIZE[0], SKY_VIEW_SIZE[1]);
    this.transView = this.transTex.createView();
    this.msView = this.msTex.createView();
    this.skyView = this.skyTex.createView();
    // Roughness zero is the unfiltered radiance itself. Store it directly in
    // the final cube. Only the lower-resolution box-filtered levels need scratch.
    const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
    this.cube = texture('probe', 'rgba16float', PROBE_SIZE, PROBE_SIZE, { usage, layers: 6, mips: PROBE_MIPS });
    this.rawCube = texture('probe-raw', 'rgba16float', PROBE_SIZE / 2, PROBE_SIZE / 2, { layers: 6, mips: FILTERED });
    this.irr = texture('probe-irr', 'rgba16float', IRR_SIZE, IRR_SIZE, { layers: 6 });
    this.cubeView = this.cube.createView({ dimension: 'cube' });
    this.irrView = this.irr.createView({ dimension: 'cube' });
    // sky-only irradiance (no stand-in ground below the horizon) for surfaces that get a real ground bounce
    this.irrSky = texture('probe-irr-sky', 'rgba16float', IRR_SIZE, IRR_SIZE, { layers: 6 });
    this.irrSkyView = this.irrSky.createView({ dimension: 'cube' });
    const fmt = [{ format: 'rgba16float' }];
    [this.pTrans, this.pMs, this.pSky, this.pFace, this.pPre, this.pIrr, this.pDown] = await Promise.all([
      fullscreenPipeline('atmo-trans', TRANS_FS, fmt), fullscreenPipeline('atmo-ms', MS_FS, fmt),
      fullscreenPipeline('atmo-sky', SKYVIEW_FS, fmt), fullscreenPipeline('probe-face', PROBE_FACE_FS, fmt, 'fs_main', 'vs_cube'),
      fullscreenPipeline('probe-prefilter', FILTER_FS, fmt, 'prefilter', 'vs_cube'),
      fullscreenPipeline('probe-irr', FILTER_FS, [...fmt, ...fmt], 'irradiance', 'vs_cube'),
      fullscreenPipeline('probe-down', WGSL_DOWN_COLOR, fmt),
    ]);
    const lin = sampler('linear');
    this.ubo = uniformBuffer('atmo', 80);
    this.uData = new Float32Array(20);
    this.probeData = new Float32Array(12);
    this._at = { i: -1 };
    const tables = buildProbeTables(), preUbo = uniformBuffer('atmo-pre', tables.byteLength);
    d.queue.writeBuffer(preUbo, 0, tables);
    const filters = [this.rawCube.createView({ dimension: 'cube' }), lin, preUbo];
    this.gPre = bindGroup(this.pPre, 0, filters);
    this.gIrr = bindGroup(this.pIrr, 0, filters);
    this.gTrans = bindGroup(this.pTrans, 0, [this.ubo]);
    this.gMs = bindGroup(this.pMs, 0, [this.ubo, this.transView, lin]);
    this.gSky = bindGroup(this.pSky, 0, [this.ubo, this.transView, this.msView, lin]);
    // no far field yet: the probe faces skip the land (probe.cam.w = 0) and bind 1 x 1 stand-ins
    this.probeUbo = uniformBuffer('probe-cam', 48);
    const nl = d.createTexture({ size: [1, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING }).createView();
    this.noLandGroup = bindGroup(this.pFace, 1, [uniformBuffer('probe-noland', FAR_BYTES), nl, nl, nl, nl, lin, this.probeUbo]);
    this.landGroup = null;
    this.faces = Array.from({ length: 6 }, (_, f) => {
      const image = Array.from({ length: PROBE_MIPS }, (_, m) => layerView(this.cube, f, m));
      const raw = Array.from({ length: FILTERED }, (_, m) => layerView(this.rawCube, f, m));
      const down = raw.map((_, m) => bindGroup(this.pDown, 0, [lin, m ? raw[m - 1] : image[0]]));
      return { image, raw, down, irr: [layerView(this.irr, f), layerView(this.irrSky, f)] };
    });
  }

  // Tells the probe which strip of road lies beside it (track: world/track/track.js, or null for none).
  standBy(track, pos) {
    const o = this._at, pd = this.probeData;
    if (o.track !== track) { o.track = track; o.i = -1; }
    if (!track) { pd[7] = 0; return; }
    track.locate(pos[0], pos[2], o.i, o);
    pd[4] = track.lx[o.i]; pd[5] = track.lz[o.i]; pd[6] = o.d; pd[7] = track.hw[o.i] + 0.6;
  }

  // Far-field terrain for the probe faces (a new world brings a new far field). Call with null to drop it.
  setFarfield(ff, terrain) {
    this.landGroup = ff ? bindGroup(this.pFace, 1, [ff.ubo, ff.pyrView, terrain.normalFar.createView(), terrain.forest.createView(), ff.horizonView, sampler('linear'), this.probeUbo]) : null;
    this._probeDirty = true;
  }

  setCloudDome(view) {
    this.gFace = bindGroup(this.pFace, 0, [this.ubo, this.skyView, this.transView, sampler('linear'), view, sampler('linearRepeat')]);
  }

  // CPU mirror of the medium, for the direct sun colour at the camera.
  _transmittanceToSun(altKm, mu) {
    const out = this._transOut;
    const r = RG + altKm;
    const b = r * mu, c = r * r - RG * RG;
    if (mu < 0 && b * b - c >= 0) { out[0] = 0; out[1] = 0; out[2] = 0; return out; }           // the planet is in the way
    const disc = r * r * (mu * mu - 1) + RT * RT;
    const d = Math.max(-r * mu + Math.sqrt(Math.max(disc, 0)), 0);
    const N = 64;
    let od0 = 0, od1 = 0, od2 = 0;
    for (let i = 0; i < N; i++) {
      const x = (i + 0.5) / N, t = d * x * x, dt = d * 2 * x / N;
      const h = Math.max(Math.sqrt(r * r + t * t + 2 * r * t * mu) - RG, 0);
      const dR = Math.exp(-h / 8), dM = Math.exp(-h / 1.2) + this.haze * Math.exp(-Math.max(h - this.hazeBase, 0) / this.hazeScale);
      const dO = Math.max(0, 1 - Math.abs(h - 25) / 15);
      const mie = (MIE_S + MIE_A) * dM;
      od0 += (RAY_S[0] * dR + mie + OZO_A[0] * dO) * dt;
      od1 += (RAY_S[1] * dR + mie + OZO_A[1] * dO) * dt;
      od2 += (RAY_S[2] * dR + mie + OZO_A[2] * dO) * dt;
    }
    out[0] = Math.exp(-od0); out[1] = Math.exp(-od1); out[2] = Math.exp(-od2);
    return out;
  }

  // illuminance of the light source above the atmosphere: the sun, or the moon once night has fallen (moon = true)
  source() {
    if (!this.moon) return SUN_ILLUMINANCE;
    const o = this._srcOut;
    o[0] = SUN_ILLUMINANCE[0] * MOONLIGHT[0];
    o[1] = SUN_ILLUMINANCE[1] * MOONLIGHT[1];
    o[2] = SUN_ILLUMINANCE[2] * MOONLIGHT[2];
    return o;
  }

  _uploadSky() {
    const d = this.uData;
    d.set(this.sunDir, 0); d[3] = this.skyglow || 0;
    d[4] = this.camAltKm; d[5] = this.haze; d[6] = this.hazeScale; d[7] = this.hazeBase;
    d[8] = this.groundAlbedo; d[9] = this.mieG;
    if (this.room) d.fill(0, 12, 15);
    else d.set(this.source(), 12);
    d[16] = this._skyBeta; d[17] = this._skyAzX; d[18] = this._skyAzZ;
    gpu.device.queue.writeBuffer(this.ubo, 0, d);
  }

  // Finish every requested face of the pyramid before sampling across seams.
  // The seed needs just the 16x16 level and diffuse irradiance.
  _probe(encoder, all, seed = false) {
    const first = all ? 0 : this._probeFace, end = all ? 6 : first + 1;
    const pass = (pipe, views, groups, label, slot) => drawFullscreen(encoder, pipe, views, groups, label, [0, 0, 0, 0], slot);
    if (!this.room) for (let f = first; f < end; f++) {
      pass(this.pFace, [this.faces[f].image[0]], [this.gFace, this.landGroup || this.noLandGroup], 'probe-face', f + (seed ? 6 : 0));
    }
    for (let f = first; f < end; f++) {
      const { raw, down } = this.faces[f];
      for (let m = 0; m < (seed ? 3 : FILTERED); m++) pass(this.pDown, [raw[m]], [down[m]], 'probe-down', 0);
    }
    for (let f = first; f < end; f++) {
      const { image, irr } = this.faces[f];
      if (!seed) for (let m = 0; m < FILTERED; m++) pass(this.pPre, [image[m + 1]], [this.gPre], 'probe-prefilter', f + m * 6);
      pass(this.pIrr, irr, [this.gIrr], 'probe-irr', f);
    }
  }

  // A closed room in place of the sky (the garage: studioroom.js roomCube): six faces of PROBE_SIZE, RGBA half floats in
  // nits (alpha 2), or null for the sky again. It is filtered once; there is no sun in it.
  setRoom(faces) {
    this.room = faces; this._roomDirty = !!faces;
    if (!faces) { this._probeDirty = true; this._irrSeeded = false; this._skyReady = false; }
  }
  // The same room in another light: new faces of the same size.
  relightRoom(faces) { if (this.room) { this.room = faces; this._roomDirty = true; } }
  _updateRoom(encoder) {
    this.sunColor.fill(0);
    if (!this._roomDirty) return;
    this._roomDirty = false;
    this._uploadSky();
    this.room.forEach((data, f) => gpu.device.queue.writeTexture({ texture: this.cube, origin: [0, 0, f] }, data, { bytesPerRow: PROBE_SIZE * 8 }, [PROBE_SIZE, PROBE_SIZE]));
    this._probe(encoder, true);
  }

  // Encodes the per-frame sky work. camY in metres (world), sunDir world-space unit vector, reset forces a full 6-face probe rebuild.
  update(encoder, sunDir, camY, reset = false, probeInterval = 1) {
    if (this.room) { this._updateRoom(encoder); return; }
    this.sunDir = sunDir;
    this.camAltKm = clamp(this.hazeBase + camY / 1000, 0.02, 20);
    {
      const r = RG + this.camAltKm;
      this._skyBeta = Math.asin(clamp(Math.sqrt(Math.max(r * r - RG * RG, 0)) / r, 0, 1));
      const sx = sunDir[0] + 1e-6, sz = sunDir[2], sl = Math.hypot(sx, sz);
      this._skyAzX = sx / sl; this._skyAzZ = sz / sl;
    }
    const T = this._transmittanceToSun(this.camAltKm, sunDir[1]);
    // fade through the last half-degree as the disc crosses the geometric horizon
    const horizon = -Math.asin(Math.sqrt(Math.max(1 - (RG * RG) / ((RG + this.camAltKm) ** 2), 0)));
    const disc = clamp((Math.asin(sunDir[1]) - horizon + 0.0046) / 0.0092, 0, 1);
    const E = this.source();
    for (let k = 0; k < 3; k++) this.sunColor[k] = E[k] * T[k] * disc;
    this._uploadSky();
    const lutChanged = this.haze !== this._lutHaze || this.hazeScale !== this._lutScale || this.hazeBase !== this._lutBase || this.groundAlbedo !== this._lutAlbedo;
    const pass = (pipe, view, groups, label) => drawFullscreen(encoder, pipe, [view], groups, label, [0, 0, 0, 0]);
    if (lutChanged) {
      this._lutHaze = this.haze; this._lutScale = this.hazeScale; this._lutBase = this.hazeBase; this._lutAlbedo = this.groundAlbedo;
      pass(this.pTrans, this.transView, [this.gTrans], 'atmo-trans');
      pass(this.pMs, this.msView, [this.gMs], 'atmo-ms');
    }
    // Recompute when the solar elevation, altitude, haze or night lighting changes.
    if (lutChanged || reset || !this._skyReady || Math.abs(this.skyglow - this._skyglow) > 0.005 || Math.abs(this.camAltKm - this._skyAlt) > 0.00075 || Math.abs(sunDir[1] - this._skySunY) > 0.000015 || this.mieG !== this._skyMieG) {
      pass(this.pSky, this.skyView, [this.gSky], 'atmo-sky');
      this._skyReady = true; this._skyglow = this.skyglow; this._skyAlt = this.camAltKm; this._skySunY = sunDir[1]; this._skyMieG = this.mieG;
    }
    // probe uniforms are shared by the sky-only irradiance seed (if needed) and the main probe passes
    const pc = this.probeCam || this._zeroCam, pd = this.probeData;
    pd[0] = pc[0]; pd[1] = pc[1]; pd[2] = pc[2]; pd[3] = this.landGroup ? 1 : 0; pd[8] = 1 - this.overcast;
    gpu.device.queue.writeBuffer(this.probeUbo, 0, pd);
    const prevSun = this._probeSun;
    const sunDot = this._hasProbeSun ? prevSun[0] * sunDir[0] + prevSun[1] * sunDir[1] + prevSun[2] * sunDir[2] : -1;
    const sunJump = sunDot < 0.999;
    const altJump = !Number.isFinite(this._probeAlt) || Math.abs(this.camAltKm - this._probeAlt) > 0.05;
    const needSeed = !this._irrSeeded || lutChanged || sunDot < 0.95;
    const fullBake = !this._irrSeeded || this._probeDirty || reset || lutChanged || sunJump || altJump;
    // The screen sky and the cloud shadow map advance every frame. Their
    // low-frequency convolution for indirect lighting can advance more
    // slowly on a stable sky. Always catch up at a cut or a change of light.
    if (!fullBake && !needSeed && sunDot > 0.99999 && this._probeDelay > 0 && probeInterval > 1) {
      this._probeDelay--;
      if (this.onSky) this.onSky(encoder);
      return;
    }
    this._probeDelay = fullBake ? 0 : probeInterval - 1;
    // Seed diffuse sky light before the cloud panorama reads it.
    if (needSeed) { this._probe(encoder, true, true); this._irrSeeded = true; }
    this.onSky?.(encoder);
    this._probe(encoder, fullBake);
    this._probeFace = fullBake ? 0 : (this._probeFace + 1) % 6;
    this._probeDirty = false;
    prevSun[0] = sunDir[0]; prevSun[1] = sunDir[1]; prevSun[2] = sunDir[2];
    this._hasProbeSun = true;
    this._probeAlt = this.camAltKm;
  }
}

export { PROBE_SIZE, PROBE_MIPS, WGSL_ATMO, WGSL_DOME_UV, WGSL_SUN_AT, WGSL_SKY_RAD, Atmosphere };
