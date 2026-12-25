// Deferred lighting: physically based sun + image-based sky lighting over the G-buffer, terrain-scale sun shadows
// (the valley loses the sun while the peaks still glow), local lights for dusk, the lake surface, and the sky itself.
// Output is HDR radiance in nits.
import { fullscreenPipeline, sampler, entryBindGroup, storageBuffer } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_BRDF, WGSL_VIEW_RAY, WGSL_BLUE_NOISE, blueNoiseView, HDR_FORMAT, MODEL, RELIEF_SHADE } from './common.js';
import { WGSL_SHADOWS } from './shadows.js';
import { WGSL_ATMO, WGSL_DOME_UV, WGSL_SUN_AT, WGSL_SKY_RAD, PROBE_MIPS } from './atmosphere.js';
import { WGSL_CLOUD_U, WGSL_CLOUD_SHADOW, HAZE2_K, HAZE2_H } from './clouds.js';
import { WGSL_VOL_U, WGSL_VOL_APPLY } from './volumetrics.js';
import { WGSL_FAR_U, WGSL_TERRAIN_SUN, wgslFarTrace } from './farfield.js';
import { WGSL_LIGHTS_CORE } from './lights.js';
import { integrateGGX, WGSL_REFLECTANCE } from './reflectance.js';
import { WGSL_CAR_SHADE } from './carshade.js';
import { WGSL_CAR_PROFILE, WGSL_CAR_INDEX, SUN_REACH } from './carProfile.js';
import { WGSL_PROJECTOR, WGSL_BEAM_BOUNCE } from './headlights.js';
import { WGSL_SURROUNDINGS } from './surroundings.js';

// The morning valley fog beyond the froxel grid (volumetrics.js INJECT_CS holds it out to vu.depth.y, fading it out
// over its last 40 per cent): the same bank, analytic. A radiation-fog bank is flat-topped at the inversion and
// close to uniform inside (Whiteman, "Mountain Meteorology", 2000), so along a ray it is one slab, y below the valley
// floor + the bank's depth, of the grid's mean extinction; it fades in over the depths where the grid's fades out, so
// the two add up to the whole bank, and the optical depth is the integral of that ramp over the ray's stretch inside
// the slab (the integral of smoothstep is u^3 - u^4/2). Its light is the grid's: the sky's and the land's
// (the irradiance probe's mean over the upper and lower hemispheres, E / pi; the lower one, which the sky-only probe
// here leaves out, as the probe's own stand-in ground lit by the sun and the sky), and the sun through its forward
// lobe where the terrain and the clouds let it reach the bank.
const WGSL_FOG_VALLEY = (irrVar) => /* wgsl */`
fn smoothInt(t: f32, a: f32, b: f32) -> f32 {
  let w = max(b - a, 1e-3);
  let u = sat((t - a) / w);
  return w * (u * u * u - 0.5 * u * u * u * u) + max(t - b, 0.0);
}
fn valleyFog(c: vec3f, y0w: f32, ray: vec3f, dist: f32) -> vec3f {
  if (vu.valley.x <= 0.0) { return c; }
  let top = vu.valley.y + vu.valley.z;
  var ta = 0.0; var tb = dist;
  if (abs(ray.y) < 1e-5) { if (y0w >= top) { return c; } }
  else if (ray.y < 0.0) { ta = max((top - y0w) / ray.y, 0.0); }
  else { tb = min(tb, (top - y0w) / ray.y); }
  if (tb <= ta) { return c; }
  // (the grid's fade, in view depth, as ray distance)
  let cf = max(dot(ray, view.camFwd.xyz), 0.05);
  var a = 0.0; var b = 0.0;
  // (a secondary view, a mirror's (mirrors.js), has no froxel grid: the whole bank is analytic there)
  if (vu.grid.w > 0.5 && view.pad.z < 0.5) { a = 0.6 * vu.depth.y / cf; b = vu.depth.y / cf; }
  let tau = vu.valley.x * (smoothInt(tb, a, b) - smoothInt(ta, a, b));
  if (tau <= 1e-5) { return c; }
  let pm = view.camPos.xyz + ray * (0.5 * (max(ta, a) + tb));
  let L = view.sunDir.xyz;
  let up = textureSampleLevel(${irrVar}, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
  var sunE = vec3f(0.0); var vis = 0.0;
  if (cu.extra.z != 1.0 || pm.y >= cu.layer.y) {
    sunE = sunAtAlt(pm.y);
    vis = terrainSun(pm).y * cloudShadow(pm);
  }
  let down = vec3f(0.055, 0.075, 0.04) * (sunE * (max(L.y, 0.0) * vis) / PI + up * 0.8);
  let cs = dot(ray, L);
  let S = 0.5 * (up + down) + sunE * (vis * (0.7 * hg(cs, vu.medium.w) + 0.3 * hg(cs, 0.2)));
  let T = exp(-tau);
  return c * T + S * (1.0 - T);
}`;
// Shared aerial perspective (used by lighting.js and ssr.js; expects view, skyRad, lin, irrVar).
const wgslFog = (irrVar, deckExpr) => /* wgsl */`
fn fogLayer(y0: f32, dy: f32, dist: f32, invH: f32) -> f32 {
  let k = dy * invH;
  var integ = exp(-max(y0, -200.0) * invH);
  if (abs(k) > 1e-3) { integ *= (1.0 - exp(-k)) / k; }
  return integ * dist;
}
// sunVis: the share of the haze along the ray that stands in sunlight rather than in cloud shadow (crepuscular rays,
// clouds.js shaftVis); it takes down the sun's part of the in-scattered light: most of the haze's toward the sun,
// where forward scattering of the sunlight dominates, less of the air's.
fn applyFog(c: vec3f, y0w: f32, ray: vec3f, dist: f32, sunVis: f32) -> vec3f {
  let y0 = y0w - view.fog.z;
  let dy = ray.y * dist;
  let Tm = exp(-view.fog.x * (fogLayer(y0, dy, dist, 1.0 / view.fog.y) + ${HAZE2_K} * fogLayer(y0, dy, dist, ${(1 / Number(HAZE2_H)).toFixed(15)})));   // (clouds.js hazeSigma)
  let Tr = exp(-RAY_S * (0.001 * fogLayer(y0, dy, dist, 0.000125)));
  let deckK = ${deckExpr};
  var mistC = vec3f(0.0); var airC = vec3f(0.0);
  // (a closed deck, deckK == 1, replaces both sky lookups outright: the CIE overcast distribution under the deck,
  // L = Lz(1 + 2 sin el)/3, whose upward irradiance over pi is 7Lz/9, puts the mist's sky at the horizon at about
  // 0.44 of the deck term and the air's about 23 deg up at about 0.76, matching the horizon the clouds draw under
  // the same deck (clouds.js deckAir))
  if (deckK == 1.0) {
    let deck = textureSampleLevel(${irrVar}, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
    mistC = deck * 0.44; airC = deck * vec3f(0.7, 0.76, 0.85);
  } else {
    let up = max(ray.y, 0.0) * 0.4;
    let hdir = normalize(vec3f(ray.x, up + 0.012, ray.z));
    let bdir = normalize(vec3f(ray.x, up + 0.42, ray.z));
    mistC = skyRad(hdir); airC = skyRad(bdir);
    if (deckK > 0.0) {
      let deck = textureSampleLevel(${irrVar}, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
      mistC = mix(mistC, deck * 0.44, deckK); airC = mix(airC, deck * vec3f(0.7, 0.76, 0.85), deckK);
    }
  }
  if (sunVis == 1.0) {
    // (full sun along the ray: both visibility factors are exactly 1; also the lake/SSR callers)
    return c * Tm * Tr + mistC * (1.0 - Tm) + airC * (vec3f(1.0) - Tr) * Tm;
  }
  let toward = smoothstep(0.0, 1.0, dot(ray, view.sunDir.xyz));
  let vM = mix(1.0, sunVis, 0.55 + 0.35 * toward); let vR = mix(1.0, sunVis, 0.4);
  return c * Tm * Tr + mistC * ((1.0 - Tm) * vM) + airC * (vec3f(1.0) - Tr) * (Tm * vR);
}`;

// Wave trains of the lake's wind sea: the bearing offsets, wavenumbers, dispersion and phases are constants, and
// the wind's bearing comes from view.wind.xy without trig, so the per-pixel loop only evaluates the cosines.
const WATER_TRAINS = (() => {
  const num = (x) => { const s = x.toFixed(9); return x < 0 ? `(${s})` : s; };
  let lam = 7.3, out = '';
  for (let i = 0; i < 7; i++) {
    const delta = (((i * 0.618 + 0.25) % 1) - 0.5) * 1.8;
    const cd = Math.cos(delta), sd = Math.sin(delta);
    const k = (2 * Math.PI) / lam, omega = Math.sqrt(9.81 * k);
    const coeff = 0.022 + 0.008 * i + 0.014 * ((i * 0.37 + 0.1) % 1);
    const a0 = 0.3 + (0.05 - 0.3) * (i / 6);
    const sel = (i & 1) ? 'm2.r' : 'm1.r';
    const grp = i > 2 ? ' * (1.4 * m2.a + 0.3)' : '';
    out += `  {
    let d = vec2f(cw * ${num(cd)} - sw * ${num(sd)}, sw * ${num(cd)} + cw * ${num(sd)});
    let grp = 0.4 + 1.3 * ${sel}${grp};
    let st = ${num(coeff)} * grp * (${num(a0)} + ${num(1 - a0)} * gust);
    let ph = dot(d, xw) * ${num(k)} - ${num(omega)} * t + ${num(i * 1.9)};
    let res = smoothstep(1.5, 4.0, ${num(lam)} * invFoot);
    sl += d * (st * cos(ph) * res);
    v += st * st * 0.5 * (1.0 - res * res);
  }
`;
    lam *= 0.61;
  }
  return out;
})();
const WATER_LOG = {
  gust1: Math.log2(1500).toFixed(9), gust2: Math.log2(420).toFixed(9),
  m1: Math.log2(131).toFixed(9), m2: Math.log2(57).toFixed(9),
  rip: Math.log2(6.144).toFixed(9),
};

const LIGHT_FS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_ATMO}
${WGSL_BRDF}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var gAlbedo: texture_2d<f32>;
@group(0) @binding(2) var gNormal: texture_2d<f32>;
@group(0) @binding(3) var gMaterial: texture_2d<f32>;
@group(0) @binding(4) var gDepth: texture_depth_2d;
@group(0) @binding(5) var<uniform> shadowU: ShadowU;
@group(0) @binding(6) var shadowTex: texture_depth_2d_array;
@group(0) @binding(7) var shadowCmp: sampler_comparison;
@group(0) @binding(8) var envCube: texture_cube<f32>;
@group(0) @binding(9) var irrCube: texture_cube<f32>;
@group(0) @binding(10) var lin: sampler;
@group(0) @binding(11) var skyTex: texture_2d<f32>;
@group(0) @binding(12) var<uniform> au: AtmoU;
@group(0) @binding(13) var transTex: texture_2d<f32>;
@group(0) @binding(14) var<uniform> ff: FarU;
@group(0) @binding(15) var farPyr: texture_2d<f32>;
@group(0) @binding(16) var farNormal: texture_2d<f32>;
@group(0) @binding(17) var horizonTex: texture_2d<f32>;
@group(0) @binding(18) var<uniform> lightU: LightU;
@group(0) @binding(19) var<storage, read> staticLights: array<Light>;
@group(0) @binding(20) var<storage, read> lightCells: array<vec4u>;
@group(0) @binding(21) var noiseTex: texture_2d<f32>;
@group(0) @binding(22) var rep: sampler;
@group(0) @binding(23) var aoTex: texture_2d<f32>;
${WGSL_CLOUD_U}
@group(0) @binding(24) var<uniform> cu: CloudU;
@group(0) @binding(25) var cloudTex: texture_2d<f32>;
@group(0) @binding(26) var cloudDepth: texture_2d<f32>;
@group(0) @binding(27) var domeTex: texture_2d<f32>;
@group(0) @binding(28) var cloudShadowTex: texture_2d<f32>;
${WGSL_VOL_U}
@group(0) @binding(29) var<uniform> vu: VolU;
@group(0) @binding(30) var volTex: texture_3d<f32>;
@group(0) @binding(31) var ssrTex: texture_2d<f32>;
@group(0) @binding(32) var<uniform> carU: CarU;
@group(0) @binding(33) var giTex: texture_2d<f32>;
@group(0) @binding(34) var litTex: texture_2d<f32>;      // the atmosphere pass's input: lit surfaces before the lake and fog
// (specVisTex: 1 on High, whose reflection rays go on into the world)
@group(0) @binding(35) var specVisTex: texture_2d<f32>;  // Low and Medium: sky visibility along the mirror direction (gi.js)
@group(0) @binding(36) var blueNoiseTex: texture_2d<f32>; // 64x64 tileable blue noise (fs_main only, keeps <= 16 textures)
@group(0) @binding(37) var beamDepth: texture_depth_2d_array;
@group(0) @binding(38) var<storage, read> bounceGrid: array<Moment>;
@group(0) @binding(39) var<storage, read> ggxTable: array<vec2f>;
@group(0) @binding(41) var<storage, read> carShades: array<vec2f>;          // carshade.js
@group(0) @binding(42) var<storage, read> around: array<vec4f>;             // what stands around each car (surroundings.js)
${WGSL_REFLECTANCE}
${WGSL_BLUE_NOISE}
${WGSL_VIEW_RAY}
${WGSL_VOL_APPLY}
${WGSL_DOME_UV}
${WGSL_SUN_AT}
${WGSL_SKY_RAD}
${WGSL_CLOUD_SHADOW}
${WGSL_SHADOWS}
${WGSL_FAR_U}
${WGSL_TERRAIN_SUN}
${wgslFarTrace(false)}
${WGSL_LIGHTS_CORE}
${WGSL_PROJECTOR}
${WGSL_BEAM_BOUNCE}

// Half-resolution ambient occlusion, upsampled with depth-aware bilinear weights. z: view depth of this pixel (m).
// xyz = bent normal (world), w = visibility.
fn ssaoAt(fragPos: vec2f, z: f32, withBent: bool) -> vec4f {
  let f = (fragPos - 0.5) * 0.5;
  let i0 = vec2i(floor(f)); let w = fract(f);
  let dim = vec2i(textureDimensions(aoTex)) - vec2i(1);
  let z001 = 0.01 * z;
  let wx0 = w.x == 0.0; let wy0 = w.y == 0.0;
  var sum = 0.0; var wsum = 0.0; var bent = vec3f(0.0);
  for (var j = 0; j < 2; j++) { for (var i = 0; i < 2; i++) {
    if ((i == 1 && wx0) || (j == 1 && wy0)) { continue; }
    let t = textureLoad(aoTex, clamp(i0 + vec2i(i, j), vec2i(0), dim), 0);
    let bw = mix(1.0 - w.x, w.x, f32(i)) * mix(1.0 - w.y, w.y, f32(j));
    // (the common z numerator of the depth weights cancels in the visibility ratio and the normalise)
    let dw = 1.0 / (z001 + abs(t.g - z) * 14.0);
    sum += t.r * bw * dw; wsum += bw * dw;
    if (withBent) { bent += octDecode(t.ba) * bw * dw; }
  } }
  if (withBent) { bent = normalize(bent + vec3f(0.0, 1e-5, 0.0)); }
  return vec4f(bent, sum / max(wsum, 1e-6));
}
// The GI pass's diffuse light (half resolution, pre-exposed rgb = E/pi * view.preExp.x), upsampled with normal- and
// exponential-depth-aware bilateral weights so dark walls/undersides never bleed across kerbs, barriers, or car creases.
// Returns raw nits in rgb; a: 1 where traced light answered (the cars), 2 where the probes did (negative depth), 0 analytic.
fn groundBounce(fragPos: vec2f, z: f32, N: vec3f) -> vec4f {
  let f = (fragPos - 0.5) * 0.5;
  let i0 = vec2i(floor(f)); let w = fract(f);
  let dim = min(vec2i(textureDimensions(giTex)) - vec2i(1), (vec2i(view.size.xy) + 1) / 2 - 1);
  let full = vec2i(view.size.xy) - 1;
  let invZ = 1.0 / (max(z, 0.1) * 0.06);
  var sum = vec3f(0.0); var wsum = 0.0; var fbSum = vec3f(0.0); var fbW = 0.0;
  var probes = 0.0;
  let wx0 = w.x == 0.0; let wy0 = w.y == 0.0;
  for (var j = 0; j < 2; j++) { for (var i = 0; i < 2; i++) {
    if ((i == 1 && wx0) || (j == 1 && wy0)) { continue; }      // (bilinear weight exactly 0)
    let q = clamp(i0 + vec2i(i, j), vec2i(0), dim);
    let t = textureLoad(giTex, q, 0);
    if (t.a == 0.0) { continue; }
    let bw = mix(1.0 - w.x, w.x, f32(i)) * mix(1.0 - w.y, w.y, f32(j));
    let tz = abs(t.a);
    let dz = exp(-abs(tz - z) * invZ);
    let nk = octDecode(textureLoad(gNormal, min(q * 2, full), 0).xy);
    let nd = sat(dot(nk, N)); let nd2 = nd * nd;
    let wn = (nd2 * nd2) * (nd2 * nd2);
    let wt = bw * dz * wn;
    let wf = bw * dz;
    sum += t.rgb * wt; wsum += wt; fbSum += t.rgb * wf; fbW += wf;
    if (wf > 1e-4) { probes = max(probes, step(t.a, -0.001)); }
  } }
  if (wsum > 1e-5) {
    let val = sum / max(wsum, 1e-6) / max(view.preExp.x, 1e-12);
    return vec4f(val, 1.0 + probes);
  }
  if (fbW > 1e-5) {
    // (no texel faces the same way: the depth weights alone)
    let val = fbSum / max(fbW, 1e-6) / max(view.preExp.x, 1e-12);
    return vec4f(val, 1.0 + probes);
  }
  let skyUp = textureSampleLevel(irrCube, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
  let analytic = vec3f(0.11, 0.115, 0.09) * (view.sunColor.rgb * max(view.sunDir.y, 0.0) * view.sunDir.w / PI + skyUp) * sat(-N.y * 0.5 + 0.5) * 0.85;
  return vec4f(analytic, 0.0);
}
// Depth-aware bilateral upsample of half-res specVisTex (avoids 2x2 blocky specular edges on Medium/Low).
fn specVisAt(fragPos: vec2f, z: f32) -> f32 {
  let dim = min(vec2i(textureDimensions(specVisTex)) - vec2i(1), (vec2i(view.size.xy) + 1) / 2 - 1);
  if (dim.x <= 0 && dim.y <= 0) { return textureLoad(specVisTex, vec2i(0), 0).r; }
  let f = (fragPos - 0.5) * 0.5;
  let i0 = vec2i(floor(f)); let w = fract(f);
  let giDim = min(vec2i(textureDimensions(giTex)) - vec2i(1), (vec2i(view.size.xy) + 1) / 2 - 1);
  let invZ = 1.0 / (max(z, 0.1) * 0.06);
  var sum = 0.0; var wsum = 0.0;
  let wx0 = w.x == 0.0; let wy0 = w.y == 0.0;
  for (var j = 0; j < 2; j++) { for (var i = 0; i < 2; i++) {
    if ((i == 1 && wx0) || (j == 1 && wy0)) { continue; }
    let q = clamp(i0 + vec2i(i, j), vec2i(0), dim);
    let tz = abs(textureLoad(giTex, min(q, giDim), 0).a);
    let bw = mix(1.0 - w.x, w.x, f32(i)) * mix(1.0 - w.y, w.y, f32(j));
    let wt = bw * select(0.1, exp(-abs(tz - z) * invZ), tz > 0.0);
    sum += textureLoad(specVisTex, q, 0).r * wt; wsum += wt;
  } }
  return sum / max(wsum, 1e-6);
}
// Multiple-bounce approximation for ambient occlusion (Jimenez et al. 2016): light bounced inside the occluded
// region brightens bright materials' crevices. The albedo coefficients are shared by every evaluation.
struct AOMB { a: vec3f, b: vec3f, c: vec3f }
fn aoMBInit(albedo: vec3f) -> AOMB {
  return AOMB(2.0404 * albedo - 0.3324, -4.7951 * albedo + 0.6417, 2.7552 * albedo + 0.6903);
}
fn aoMBEval(m: AOMB, v: f32) -> vec3f { return max(vec3f(v), ((v * m.a + m.b) * v + m.c) * v); }
// ---- the cars' own occlusion of the sky, which neither the screen nor the probes hold: on the road each model's baked field
// (carshade.js), on what stands beside it (walls, other cars) an ellipsoid hugging the body: cosine-weighted sphere occlusion
// (Quilez) in ellipsoid space.
${WGSL_CAR_INDEX}
${WGSL_CAR_SHADE}
fn sphereOcc(q: vec3f, n: vec3f) -> f32 {
  let l = length(q);
  if (l <= 1.0) { return 1.0; }
  let nl = dot(n, -q / l);
  let h2 = l * l;
  let k2 = 1.0 - h2 * nl * nl;
  var res = max(0.0, nl) / h2;
  if (k2 > 0.001) {
    let s = clamp(-nl * sqrt((h2 - 1.0) / max(1.0 - nl * nl, 1e-5)), -1.0, 1.0);
    res = nl * acos(s) - sqrt(k2 * (h2 - 1.0));
    res = (res / h2 + atan(sqrt(k2 / (h2 - 1.0)))) / PI;
  }
  return sat(res);
}
// Candidates for overhead lamps, headlights and distant sunlight. Apply
// the exact distance/height tests only when a light reaches this surface.
var<private> gCarMasks: vec3u;
var<private> gOwnCar: i32 = -1;      // the car this point lies on: its place in CarU
// x: sky visibility, y: contact term for lamps without a depth map. Keep it out of the projected beams.
fn carOcclusion(p: vec3f, N: vec3f) -> vec2f {
  var vis = 1.0; var under = 1.0;
  let bands = occludersAt(p);
  gCarMasks = bands.yzw;
  var mask = bands.x;
  while (mask != 0u) {
    let i = i32(countTrailingZeros(mask));
    mask &= mask - 1u;
    let c0 = carU.cars[i * 4];
    let d = p - c0.xyz;
    let d2 = dot(d, d);
    if (d2 > 49.0) { continue; }
    let c1 = carU.cars[i * 4 + 1]; let c2 = carU.cars[i * 4 + 2]; let c3 = carU.cars[i * 4 + 3];
    let hx = c0.w; let ht = c1.w; let hz = c2.w;
    let rad = vec3f(hx * 1.04, ht * 0.47, hz * 0.98);
    let X = c1.xyz; let Y = c2.xyz; let Z = c3.xyz;
    let l = vec3f(dot(d, X), dot(d, Y), dot(d, Z));
    // the car's own surfaces are left to the screen-space pass
    if (abs(l.x) < hx + 0.05 && l.y > 0.07 && abs(l.z) < hz + 0.05) { gOwnCar = i; gShadowSwept = true; gShadowSweep = Z * carTravel(c3.w); continue; }
    let level = smoothstep(0.75, 0.95, dot(N, Y)) * (1.0 - smoothstep(0.35, 0.6, abs(l.y)));
    let q = (l - vec3f(0.0, ht * 0.45, 0.0)) / rad;
    let nl = normalize(vec3f(dot(N, X), dot(N, Y), dot(N, Z)) * rad);
    var open = 1.0;
    if (level < 1.0) { open = 1.0 - sphereOcc(q, nl) * 0.92; }
    if (level > 0.0) { open = mix(open, carShade(carModel(c3.w), l), level); }
    vis *= open;
    let edge = length(l.xz / vec2f(hx, hz));
    under *= 1.0 - 0.85 * (1.0 - smoothstep(0.67, 1.14, edge)) * (1.0 - smoothstep(0.05, 0.3, l.y));
  }
  return vec2f(vis, under);
}
${WGSL_CAR_PROFILE}
// ---- cars in the light of the lamps: bitmask-filtered so distant/elevated surfaces test zero cars.
// dist/rd: the receiver-to-source distance and unit direction (the sunlight path is fixed, the lamp's is per pixel).
fn carMaskShadow(p: vec3f, mask0: u32, height: f32, range2: f32, dist: f32, rd: vec3f, prmW: f32) -> f32 {
  var mask = mask0;
  if (mask == 0u) { return 1.0; }
  var vis = 1.0;
  while (mask != 0u) {
    let i = i32(countTrailingZeros(mask));
    mask &= mask - 1u;
    let c0 = carU.cars[i * 4];
    let dp = p - c0.xyz;
    if (dp.y >= height || dot(dp, dp) >= range2) { continue; }
    let c1 = carU.cars[i * 4 + 1]; let c2 = carU.cars[i * 4 + 2]; let c3 = carU.cars[i * 4 + 3];
    let hx = c0.w; let hy = c1.w * 0.5; let hz = c2.w;
    let bound = length(vec3f(hx, hy, hz)) + 0.3;
    let Y = c2.xyz;
    let oc = c0.xyz + Y * hy - p;
    let t = dot(oc, rd);
    if (t <= -bound || t >= dist + bound || dot(oc, oc) - t * t > bound * bound) { continue; }
    let X = c1.xyz; let Z = c3.xyz;
    let a = vec3f(-dot(oc, X), -dot(oc, Y), -dot(oc, Z));
    if (abs(a.x) < hx + 0.05 && a.y > 0.07 - hy && abs(a.z) < hz + 0.05) { continue; }
    let b = vec3f(dot(rd, X), dot(rd, Y), dot(rd, Z));
    if (all(abs(a + b * dist) < vec3f(hx, hy, hz) + 0.3)) { continue; }
    let hit = carProfile(a + vec3f(0.0, hy, 0.0), b, dist, vec3f(hx, 2.0 * hy, hz));
    let w = clamp(prmW * hit.y / (max(dist - hit.y, 0.5) * hx), 0.07, 0.45);
    vis *= smoothstep(1.0 - w, 1.0 + 0.5 * w, sqrt(hit.x));
    if (vis < 0.004) { return 0.0; }
  }
  return vis;
}
// How far along the sun's ray from p, a point off every car, the last car's box ends (0: it meets none). The boxes are
// taken a hand's breadth over: a penumbra reaches past the box's own shadow.
fn carsAcross(p: vec3f, L: vec3f) -> f32 {
  var end = 0.0;
  var mask = gCarMasks.z;
  while (mask != 0u) {
    let i = i32(countTrailingZeros(mask));
    mask &= mask - 1u;
    let c0 = carU.cars[i * 4]; let c1 = carU.cars[i * 4 + 1]; let c2 = carU.cars[i * 4 + 2]; let c3 = carU.cars[i * 4 + 3];
    let X = c1.xyz; let Y = c2.xyz; let Z = c3.xyz;
    let h = vec3f(c0.w, c1.w * 0.5, c2.w);
    let oc = p - c0.xyz - Y * h.y;
    let a = vec3f(dot(oc, X), dot(oc, Y), dot(oc, Z)); let d = vec3f(dot(L, X), dot(L, Y), dot(L, Z));
    if (abs(a.x) < h.x + 0.05 && a.y > 0.07 - h.y && abs(a.z) < h.z + 0.05) { continue; }
    let b = select(vec3f(1e-5), d, abs(d) > vec3f(1e-5));
    let k = (h + 0.12) / abs(b); let n = a / b;
    let t0 = -n - k; let t1 = k - n;
    let out = min(t1.x, min(t1.y, t1.z));
    if (max(max(t0.x, t0.y), max(t0.z, 0.0)) < out) { end = max(end, out); }
  }
  return end;
}
fn lampShadowMask(l: Light, p: vec3f, mask0: u32, height: f32, range2: f32) -> f32 {
  if (mask0 == 0u) { return 1.0; }
  let d3 = l.pos.xyz - p;
  let dist = length(d3);
  return carMaskShadow(p, mask0, height, range2, dist, d3 / dist, l.prm.w);
}
// ---- lacquer in the light of the sun and the lamps
// GGX with 1 - (N.H)^2 taken from the cross product: D_GGX's guard against a zero outweighs the peak of a lobe this
// narrow, which took nearly all of the sun's glint off the paint.
fn coatLobe(N: vec3f, H: vec3f, a2: f32) -> f32 {
  let c = cross(N, H); let nh = dot(N, H);
  let d = a2 * nh * nh + dot(c, c);
  return a2 / max(PI * d * d, 1e-12);   // (H is zero where the view runs straight into the light)
}
// Its alpha squared: lacquer's own waviness (wider than the sun's disc) and the panel's curvature across a pixel, as
// common.js specAA does for the layer below, so that far away a glint dims instead of flickering. The flatter side of
// each axis counts, which leaves out the edge of a panel. (Stays under the 0.16 that marks a road's layer.)
fn coatAlpha2(pix: vec2i, N: vec3f) -> f32 {
  let last = vec2i(view.size.xy) - 1;
  let l = octDecode(textureLoad(gNormal, clamp(pix - vec2i(1, 0), vec2i(0), last), 0).xy) - N;
  let r = octDecode(textureLoad(gNormal, clamp(pix + vec2i(1, 0), vec2i(0), last), 0).xy) - N;
  let u = octDecode(textureLoad(gNormal, clamp(pix - vec2i(0, 1), vec2i(0), last), 0).xy) - N;
  let d = octDecode(textureLoad(gNormal, clamp(pix + vec2i(0, 1), vec2i(0), last), 0).xy) - N;
  let variance = max(min(dot(l, l), dot(r, r)), min(dot(u, u), dot(d, d)));
  return sq(0.094 * 0.094) + min(0.099 * variance, 0.016);
}
// The light that reaches the base through the lacquer and leaves it again, each way less what the surface mirrors at that
// angle. 1 - F(0) is in the base's colour already.
fn coatPass(nl: f32, nv: f32, coat: f32) -> f32 {
  return (1.0 - coat * F_Schlick1(0.04, nl)) * (1.0 - coat * F_Schlick1(0.04, nv)) / (1.0 - 0.04 * coat);
}
// ---- local lamps. Each lamp is loaded once, the range and cone tests run before the surface BRDF terms, projectors
// read the frame packed on the CPU, and the per-pixel BRDF (aBase, road aggregate terms) is shared across all lamps.
fn evalLamp(l: Light, index: i32, p: vec3f, N: vec3f, Vv: vec3f, diffC: vec3f, f0: vec3f, nv: f32, wrap: f32, layer: vec2f, aBase: f32, aggK: vec2f) -> vec3f {
  let delta = l.pos.xyz - p;
  let d2 = dot(delta, delta);
  let r2 = l.pos.w * l.pos.w;
  if (d2 >= r2 || d2 < 1e-8) { return vec3f(0.0); }
  let invD = inverseSqrt(d2);
  let Ld = delta * invD;
  var I = 1.0;
  if (l.color.w > 0.5 && l.color.w < 1.5) {
    let cd = dot(-Ld, l.dir.xyz);
    if (cd <= l.dir.w) { return vec3f(0.0); }
    I = sat((cd - l.dir.w) * l.prm.x);
    I = I * I * (3.0 - 2.0 * I);
    if (I <= 0.0005) { return vec3f(0.0); }
  }
  let nl = dot(N, Ld);
  let radius = min(0.5, l.prm.w * invD);
  if (nl <= -max(wrap, radius)) { return vec3f(0.0); }
  var E = vec3f(0.0);
  if (l.color.w >= 1.5) {
    let cd = dot(-Ld, l.dir.xyz);
    var uv: vec2f;
    if (index >= 0) {
      if (cd < lightU.frames[2 * index + 1].w) { return vec3f(0.0); }
      uv = beamUV(index, -Ld, cd);
    } else {
      if (cd < inverseSqrt(1.0 + l.prm.y * l.prm.y)) { return vec3f(0.0); }
      uv = beamCoords(l, -Ld).xy;
    }
    let falloff = sat(1.0 - sq(d2 / r2));
    E = l.color.rgb * beamProfile(uv) * (falloff * falloff / max(0.67 + d2, 0.3));
  } else {
    let win = sat(1.0 - (d2 * d2) / (r2 * r2));
    E = l.color.rgb * (I * win * win / max(d2, 0.3));
  }
  if (all(E <= vec3f(0.0))) { return vec3f(0.0); }
  let cosine = max(0.0, nl) + 0.25 * sq(max(radius - abs(nl), 0.0)) / max(radius, 0.0001);
  var diff = cosine;
  if (wrap != 0.0) { diff = max(cosine, sat((nl + wrap) / (1.0 + wrap))); }
  if (cosine <= 0.0) { return diffC * (diff / PI) * E; }
  let hv = Ld + Vv;
  let H = hv * inverseSqrt(max(dot(hv, hv), 1e-8));
  let nh = sat(dot(N, H)); let vh = sat(dot(Vv, H));
  let F = F_Schlick(f0, vh);
  let a = min(1.0, aBase + 0.5 * radius);
  var diffReturn = 1.0;
  if (layer.y >= 0.16) {
    let back = sat((dot(Vv, Ld) - nv * cosine) / max(0.1, max(cosine, nv)));
    diffReturn = 1.0 + back * aggK.x - aggK.y;
  }
  var brdf = diffC * (vec3f(1.0) - F) * (diff * diffReturn / PI)
           + F * (D_GGX(nh, a) * V_Smith(nv, cosine, a) * cosine * min(1.0 + layer.x, 1.0));
  if (layer.x != 0.0) {
    let ac = min(1.0, layer.y + 0.5 * radius);
    let Fc = abs(layer.x) * F_Schlick1(0.04, vh);
    // (no mirror image is brighter than the lamp itself)
    let image = min(coatLobe(N, H, ac * ac) * V_Smith(nv, cosine, ac) * cosine, 1.0 / (PI * (radius * radius + 1e-4)));
    let through = select(select(coatPass(cosine, nv, layer.x), 1.0 - Fc, layer.y >= 0.16), 1.0, layer.x < 0.0);
    brdf = brdf * through + vec3f(Fc * image);
  }
  return brdf * E;
}
// A lamp's light e at p, shadowed by the cars that its sector table (fixed: the static lamps') lists. Light too dim
// to see skips the shadow test.
fn carShadowed(e: vec3f, l: Light, p: vec3f, id: u32, fixed: bool) -> vec3f {
  let beam = l.color.w > 1.5;
  let cm = select(gCarMasks.x, gCarMasks.y, beam);
  if (cm == 0u || max(e.r, max(e.g, e.b)) * view.preExp.x <= 0.0004) { return e; }
  var casters: u32;
  if (fixed) { casters = fixedCasters(id, p.xz - l.pos.xz); } else { casters = shadowCasters(i32(id), p.xz - l.pos.xz); }
  return e * lampShadowMask(l, p, cm & casters, select(3.5, 6.0, beam), select(484.0, 3025.0, beam));
}
fn localLightsShadowed(p: vec3f, N: vec3f, Vv: vec3f, diffC: vec3f, f0: vec3f, rough: f32, nv: f32, wrap: f32, layer: vec2f, under: f32, cb: vec2u, moving: u32, reflector: bool) -> vec3f {
  var sum = vec3f(0.0);
  let aBase = max(0.094 * 0.094, rough * rough);
  var aggK = vec2f(0.0);
  if (layer.y >= 0.16) {
    let sigma2 = sq(0.88 * rough * rough);
    aggK = vec2f(0.45 * sigma2 / (sigma2 + 0.09), 0.5 * sigma2 / (sigma2 + 0.33));
  }
  var slots = cb.y;
  while (slots != 0u) {
    let k = countTrailingZeros(slots);
    slots &= slots - 1u;
    let id = cellLamp(cb.x, k);
    let l = staticLights[id];
    let lv = select(lightU.head2.y, 1.0, l.pos.w < 0.0);
    if (lv == 0.0) { continue; }
    sum += carShadowed(evalLamp(l, -1, p, N, Vv, diffC, f0, nv, wrap, layer, aBase, aggK) * lv * under, l, p, id, true);
  }
  var candidates = moving;
  let projN = i32(lightU.head2.w);
  while (candidates != 0u) {
    let i = i32(countTrailingZeros(candidates));
    candidates &= candidates - 1u;
    let l = lightU.dyn[i];
    var diffuse = diffC;
    if (reflector && l.color.w > 1.5) {
      // Narrow return cone around the light, fading for spectators
      // off the car axis. No emission when the headlights sweep away.
      let align = dot(Vv, normalize(l.pos.xyz - p));
      diffuse *= 1.0 + 38.0 * sq(smoothstep(0.982, 0.999, align));
    }
    if (i < projN) {
      let e = evalLamp(l, i, p, N, Vv, diffuse, f0, nv, wrap, layer, aBase, aggK);
      if (max(e.r, max(e.g, e.b)) * view.preExp.x <= 0.0004) { sum += e; } else { sum += e * beamVisibility(i, p, N, true); }
      continue;
    }
    sum += carShadowed(evalLamp(l, i, p, N, Vv, diffuse, f0, nv, wrap, layer, aBase, aggK) * under, l, p, u32(i), false);
  }
  return sum;
}
${WGSL_SURROUNDINGS}
// What the flakes or the carbon beneath a car's lacquer mirror: the light that stands about the car (surroundings.js) where the panel
// lets it in, and where the car hides it, the car's own panels, which send on about what arrives here from everywhere
// (gb: the traced diffuse light, irradiance / pi). ao: the middle of the open part of the sky and its share (ssao.js): a floor
// under a sidepod shines away from the car, not into it. a: 0 where there is no map (a mirror's view, the lower tiers).
fn flakeLight(p: vec3f, N: vec3f, R: vec3f, nv: f32, rough: f32, gb: vec3f, ao: vec4f) -> vec4f {
  let car = u32(gOwnCar);
  let origin = carU.cars[car * 4u].xyz; let up = carU.cars[car * 4u + 2u].xyz;
  // (no light arrives from below the panel: at a glancing angle the lobe that is left leans away from it)
  let lobe = normalize(R + N * max(2.0 * rough * rough - dot(R, N), 0.0));
  let s = aroundLobe(car, aroundFrom(p, lobe, origin, up));
  if (s.a < 0.5) { return vec4f(0.0); }
  let open = sat(luma(gb) / max(luma(aroundLight(car, aroundFrom(p, N, origin, up))), 1e-6));
  let free = sat(1.0 + 1.2 * (dot(lobe, ao.xyz) - sqrt(1.0 - ao.w)));
  return vec4f(mix(gb, s.rgb, open * free * specOcclusion(nv, ao.w, rough)), 1.0);
}
// Traced reflections (rgb premultiplied by confidence a):
//   - rs == 1 (Ultra full-res): direct 1-tap lookup (already denoised by ssr-resolve; saves 6-32 loads/px!).
//   - rs == 2 (Medium/High half-res): 2x2 depth-, normal- and roughness-aware bilateral upsample.
var<private> gSsrDyn: f32 = 0.0;
fn ssrAt(fragPos: vec2f, z: f32, depth: f32, N: vec3f, rough: f32, coated: bool) -> vec4f {
  gSsrDyn = 0.0;
  let rs = i32(view.misc2.y);
  if (view.pad.z > 0.5 || rs < 1) { return vec4f(0.0); }             // (a mirror's view, or no reflections)
  let invPre = 1.0 / max(view.preExp.x, 1e-12);
  if (coated) { let t = textureLoad(ssrTex, vec2i(fragPos), 0); return vec4f(t.rgb * invPre, t.a); }
  let lod = rs - 1;
  let dim = vec2i(textureDimensions(ssrTex, lod)) - vec2i(1);
  if (rs <= 1) {
    var t = textureLoad(ssrTex, clamp(vec2i(fragPos), vec2i(0), dim), 0);
    let fl = step(1.5, t.a);
    t.a = max(t.a - 2.0 * fl, 0.0);
    gSsrDyn = fl;
    return vec4f(t.rgb * invPre, t.a);
  }
  let invRs = 1.0 / f32(rs);
  let f = (fragPos - 0.5) * invRs;
  let i0 = vec2i(floor(f)); let w = fract(f);
  let full = vec2i(view.size.xy) - 1;
  var sum = vec4f(0.0); var wsum = 0.0; var dsum = 0.0; var fbW = 0.0;
  let wx0 = w.x == 0.0; let wy0 = w.y == 0.0;
  for (var j = 0; j < 2; j++) { for (var i = 0; i < 2; i++) {
    if ((i == 1 && wx0) || (j == 1 && wy0)) { continue; }      // (bilinear weight exactly 0)
    let q = clamp(i0 + vec2i(i, j), vec2i(0), dim);
    var t = textureLoad(ssrTex, q, lod);
    let fl = step(1.5, t.a);
    t.a = max(t.a - 2.0 * fl, 0.0);
    let pq = min(q * rs, full);
    if (coatedMat(textureLoad(gMaterial, pq, 0))) { continue; }      // (that texel holds what the lacquer mirrors)
    let dq = max(textureLoad(gDepth, pq, 0), 1e-7);
    let nrq = textureLoad(gNormal, pq, 0);
    let bw = mix(1.0 - w.x, w.x, f32(i)) * mix(1.0 - w.y, w.y, f32(j));
    // (view depth difference relative to z = near/depth is |depth - dq| / dq)
    let dw = dq / (0.01 * dq + abs(depth - dq) * 30.0);
    let nd = sat(dot(octDecode(nrq.xy), N)); let nd2 = nd * nd;
    let nw = nd2 * nd2 * nd2;
    let rw = 1.0 / (0.08 + abs(nrq.z - rough) * 4.0);
    let wt = bw * dw * nw * rw;
    sum += t * wt; wsum += wt; dsum += fl * wt;
    fbW += bw * dw;
  } }
  if (wsum > 1e-5) { gSsrDyn = dsum / wsum; let out = sum / wsum; return vec4f(out.rgb * invPre, out.a); }
  gSsrDyn = 0.0;
  if (fbW <= 0.0) { return vec4f(0.0); }
  // Rare fallback (all four normal/depth weights vanished): the depth-only bilateral average, recomputed from the
  // same taps without keeping its accumulator through the common path.
  var fbSum = vec4f(0.0);
  for (var j = 0; j < 2; j++) { for (var i = 0; i < 2; i++) {
    if ((i == 1 && wx0) || (j == 1 && wy0)) { continue; }
    let q = clamp(i0 + vec2i(i, j), vec2i(0), dim);
    var t = textureLoad(ssrTex, q, lod);
    t.a = max(t.a - 2.0 * step(1.5, t.a), 0.0);
    let dq = max(textureLoad(gDepth, min(q * rs, full), 0), 1e-7);
    let bw = mix(1.0 - w.x, w.x, f32(i)) * mix(1.0 - w.y, w.y, f32(j));
    fbSum += t * (bw * (dq / (0.01 * dq + abs(depth - dq) * 30.0)));
  } }
  let fb = fbSum / max(fbW, 1e-6);
  return vec4f(fb.rgb * invPre, fb.a);
}
// Lake reflections: verify shifted taps lie on lake pixels (world y < ff.lake) rather than matching sloping bed depth.
fn lakeSsrAt(fragPos: vec2f) -> vec4f {
  let rs = i32(view.misc2.y);
  if (view.pad.z > 0.5 || rs < 1) { return vec4f(0.0); }             // (a mirror's view, or no reflections)
  let lod = rs - 1;
  let dim = vec2i(textureDimensions(ssrTex, lod)) - vec2i(1);
  let f = (fragPos - 0.5) * (1.0 / f32(rs));
  let i0 = vec2i(floor(f)); let w = fract(f);
  let full = vec2i(view.size.xy) - 1;
  var sum = vec4f(0.0); var wsum = 0.0;
  let wx0 = w.x == 0.0; let wy0 = w.y == 0.0;
  for (var j = 0; j < 2; j++) { for (var i = 0; i < 2; i++) {
    if ((i == 1 && wx0) || (j == 1 && wy0)) { continue; }
    let q = clamp(i0 + vec2i(i, j), vec2i(0), dim);
    let pq = min(q * rs, full);
    let dq = textureLoad(gDepth, pq, 0);
    if (dq <= 0.0) { continue; }
    let ndc = uvToNdc((vec2f(pq) + 0.5) * view.size.zw) - view.jitter.xy;
    let ry = view.camRight.y * ndc.x * view.misc.x + view.camUp.y * ndc.y * view.misc.y + view.camFwd.y;
    let wy = view.camPos.y + ry * (view.camRight.w / dq);
    if (wy >= ff.lake - 0.02) { continue; }
    var t = textureLoad(ssrTex, q, lod);
    t.a = max(t.a - 2.0 * step(1.5, t.a), 0.0);
    let bw = mix(1.0 - w.x, w.x, f32(i)) * mix(1.0 - w.y, w.y, f32(j));
    sum += t * bw; wsum += bw;
  } }
  let out = sum / max(wsum, 1e-6);
  return vec4f(out.rgb / max(view.preExp.x, 1e-12), out.a);
}
${wgslFog('irrCube', 'cu.extra.z')}
${WGSL_FOG_VALLEY('irrCube')}
// Beyond the solar depth cascades, use the two-part profile of cars above the receiver. The sun path is the
// fixed length SUN_REACH along the unit L.
fn carSunShadow(p: vec3f, L: vec3f) -> f32 {
  return carMaskShadow(p, gCarMasks.z, 3.5, 1e30, ${SUN_REACH}.0, L, 0.28);
}
// The share of the sun that the cars alone hide from p: what the cascades hold between p and the end of the last car on
// the sun's ray (carsAcross). What stands beyond them, a tree or a stand, is recorded farther off and is not counted.
fn carsHide(p: vec3f, past: f32, noise: f32) -> f32 {
  if (past <= 0.0) { return 0.0; }
  let turn = vec2f(cos(noise * TAU), sin(noise * TAU));
  for (var i = 0; i < 4; i++) {
    let s = shadowU.sphere[i];
    if (distance(p, s.xyz) >= s.w * 0.94) { continue; }
    let info = shadowU.info[i]; let res = shadowU.params.x;
    let c = shadowU.vp[i] * vec4f(p, 1.0);
    let at = (c.xy * vec2f(0.5, -0.5) + 0.5) * res; let mx = vec2i(i32(res) - 1);
    let wide = clamp(shadowU.params.w * past * 0.5 / info.x, 1.5, 10.0);
    var n = 0.0;
    for (var k = 0; k < 6; k++) {
      let o = OVERLAP_DISK[k] * wide;
      let gap = (c.z - textureLoad(shadowTex, clamp(vec2i(at + vec2f(o.x * turn.x - o.y * turn.y, o.x * turn.y + o.y * turn.x)), vec2i(0), mx), i, 0)) * info.y;
      n += f32(gap > 0.02 + 2.0 * info.x && gap < past);
    }
    return n / 6.0;
  }
  return 0.0;
}
// Sun visibility: distant terrain from the horizon map, everything close from the cascades.
fn sunVisibilityFrom(p: vec3f, N: vec3f, L: vec3f, noise: f32, ts: vec2f) -> f32 {
  if (view.sunDir.w < 0.5 || ts.y < 0.002) { return ts.x; }
  let cs = sunShadowW(p, N, L, noise);
  return mix(ts.x, ts.y * cs.x, cs.y);
}
fn sunVisibility(p: vec3f, N: vec3f, L: vec3f, noise: f32) -> f32 {
  return sunVisibilityFrom(p, N, L, noise, terrainSun(p));
}
// Whether what the depth buffer shows at a pixel reaches a number of pixels on along an axis, one way or the other,
// still nearer than viewZ.
fn reaches(sq: vec2i, step: vec2f, dims: vec2i, viewZ: f32) -> bool {
  let o = vec2i(round(step));
  let a = textureLoad(gDepth, clamp(sq + o, vec2i(0), dims), 0);
  let b = textureLoad(gDepth, clamp(sq - o, vec2i(0), dims), 0);
  return max(a, b) * viewZ > view.camRight.w;
}
// Screen-space contact shadow with soft thickness fade and grazing-angle taper (no self-occlusion edge stipple).
fn contactShadow(p: vec3f, L: vec3f, dist: f32, ndl: f32, noise: f32) -> f32 {
  let fade = (1.0 - smoothstep(40.0, 60.0, dist)) * smoothstep(0.02, 0.12, ndl);
  if (cu.march.w < 0.5 || dist > 60.0 || fade <= 0.001) { return 1.0; }   // (traced cloud tiers only: not Low)
  let len = clamp(dist * 0.025, 0.2, 1.2);
  let dims = vec2i(view.size.xy) - 1;
  // The clip position along the ray is affine in t: transform its origin and direction once.
  let c0 = view.viewProj * vec4f(p, 1.0);
  let cL = view.viewProj * vec4f(L, 0.0);
  // Pixels to a metre at a view depth of one.
  let focal = 0.5 * view.size.y * length(vec3f(view.viewProj[0].y, view.viewProj[1].y, view.viewProj[2].y));
  var vis = 1.0;
  for (var i = 0; i < 10; i++) {
    let t = (f32(i) + 0.25 + 0.75 * noise) / 10.0 * len;
    let c = c0 + cL * t;
    if (c.w <= view.camRight.w) { break; }
    let uv = ndcToUv(c.xy / c.w);
    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { break; }
    let sq = clamp(vec2i(uv * view.size.xy), vec2i(0), dims);
    let d = textureLoad(gDepth, sq, 0);
    if (d <= 0.0) { continue; }
    let dz = c.w - view.camRight.w / d;
    let lo = 0.02 + c.w * 0.003;
    let hi = 0.35 + t;
    if (dz > lo && dz < hi) {
      // (grass blades cast no contact shadow: a blade a pixel wide in the depth buffer blacked out whole pixels of
      // the soil seen between the blades, a different set of them every frame, which peppered every sunlit verge)
      if (i32(textureLoad(gMaterial, sq, 0).r * 255.0 + 0.5) == ${MODEL.GRASS}) { continue; }
      // Taken to be as thick as it is wide: well behind a stay, a wire or a wiper the ray is in the open again.
      let wide = 0.5 * dz * focal / c.w;
      let near = c.w - 0.45 * dz;
      if (wide > 1.5 && !(reaches(sq, vec2f(wide, 0.0), dims, near) && reaches(sq, vec2f(0.0, wide), dims, near))) { continue; }
      // (fading out along the ray: with a hard end, what stood just within reach of one pixel's samples and not of its
      // neighbour's lay on the road behind a car as a row of ticks)
      let occ = smoothstep(lo, lo + 0.04, dz) * (1.0 - smoothstep(hi - 0.08, hi, dz)) * (1.0 - smoothstep(0.35, 1.0, t / len));
      vis = min(vis, 1.0 - occ * fade);
      if (vis < 0.02) { return vis; }
    }
  }
  return vis;
}
// Clouds from the low-resolution panorama (reflections, and the whole sky on Low). rgb premultiplied, a transmittance.
fn domeClouds(dir: vec3f) -> vec4f {
  let c = textureSampleLevel(domeTex, rep, domeUV(dir), 0.0);
  return mix(vec4f(0.0, 0.0, 0.0, 1.0), c, smoothstep(-0.01, 0.01, dir.y));
}
// Un-jittered screen uv: the cloud and froxel buffers are traced without the TAA offset.
fn stableUV(uv: vec2f) -> vec2f { return uv - view.jitter.xy * vec2f(0.5, -0.5); }
// The traced cloud buffer at a screen position. On Medium the four pixels of a tile are traced in turn, and along a
// cloud's edge they settle on four slightly different values: four taps a pixel apart average that pattern away.
fn tracedClouds(uv: vec2f) -> vec4f {
  if (cu.extra.x < 4.0) { return textureSampleLevel(cloudTex, lin, uv, 0.0); }
  let h = 0.5 / vec2f(textureDimensions(cloudTex));
  return 0.25 * (textureSampleLevel(cloudTex, lin, uv + h, 0.0) + textureSampleLevel(cloudTex, lin, uv - h, 0.0)
    + textureSampleLevel(cloudTex, lin, uv + vec2f(h.x, -h.y), 0.0) + textureSampleLevel(cloudTex, lin, uv + vec2f(-h.x, h.y), 0.0));
}
// Clouds for a screen pixel: the traced buffer when the layer is ray-marched, else the panorama.
fn screenClouds(uv: vec2f, ray: vec3f) -> vec4f {
  if (cu.march.w > 0.5 && view.pad.z < 0.5) { return tracedClouds(stableUV(uv)); }
  if (view.pad.z > 0.5 || ray.y < 0.0) { return domeClouds(ray); }
  // Panorama-only sky. Move the fine wisps with the cloud base. Rebuild
  // the smooth density and radiance with a cubic B-spline (four bilinear
  // taps) so a 512-wide hemisphere never shows its rectangular cells.
  let toBase = clamp((cu.layer.x - cu.cam.y) / max(ray.y, 0.065), 200.0, 12500.0);
  let base = cu.cam.xz + ray.xz * toBase + cu.wind.xy;
  let eddy = textureSampleLevel(noiseTex, rep, base / 2190.0, 2.2).rg - vec2f(0.5, 0.395);
  let dim = vec2f(textureDimensions(domeTex));
  let p = domeUV(ray) * dim - 0.5 + eddy * smoothstep(0.065, 0.36, ray.y) * 1.45;
  let f = fract(p); let m = 1.0 - f;
  let a = m * m * m / 6.0;
  let b = f * f * f / 6.0;
  let k = a + (4.0 + f * f * (3.0 * f - 6.0)) / 6.0;
  var l = (floor(p) + 0.5 - a / k) / dim;
  var h = (floor(p) + 1.5 + b / (1.0 - k)) / dim;
  l.y = clamp(l.y, 0.5 / dim.y, 1.0 - 0.5 / dim.y);
  h.y = clamp(h.y, 0.5 / dim.y, 1.0 - 0.5 / dim.y);
  let c0 = mix(textureSampleLevel(domeTex, rep, vec2f(h.x, l.y), 0.0), textureSampleLevel(domeTex, rep, l, 0.0), k.x);
  let c1 = mix(textureSampleLevel(domeTex, rep, h, 0.0), textureSampleLevel(domeTex, rep, vec2f(l.x, h.y), 0.0), k.x);
  return mix(vec4f(0.0, 0.0, 0.0, 1.0), mix(c1, c0, k.y), smoothstep(-0.01, 0.01, ray.y));
}
// Crepuscular-ray term for a screen pixel (1 where the clouds are not traced)
fn shaftAt(uv: vec2f) -> f32 {
  if (cu.march.w < 0.5 || view.pad.z > 0.5) { return 1.0; }
  // (a closed deck below its top leaves no direct beam and clouds.js skips shaftVis, writing 1 into the trace depth)
  if (cu.extra.z == 1.0 && cu.shadow.w <= 0.0) { return 1.0; }
  return textureSampleLevel(cloudDepth, lin, stableUV(uv), 0.0).g;
}
fn stars(dir: vec3f) -> f32 {
  let a = abs(dir);
  var uv: vec2f; var face = 1.0;
  if (a.y >= a.x && a.y >= a.z) { uv = dir.xz / a.y; }
  else if (a.x >= a.z) { uv = dir.zy / a.x; face = 2.0 + step(0.0, dir.x); }
  else { uv = dir.xy / a.z; face = 4.0 + step(0.0, dir.z); }
  let g = uv * 70.0;
  let cell = floor(g);
  let h = hash22(cell + face * 37.0);
  let d = length(fract(g) - (0.2 + 0.6 * h));
  // (each magnitude fainter holds about three times as many; a camera set for a lit road keeps only the brightest)
  return smoothstep(0.1, 0.02, d) * pow(hash21(cell * 1.31 + face * 11.0), 22.0);
}

// ---- lake
// The wind sea of a small lake. Gusts roughen the water in drifting patches (cat's paws) and leave slicks between
// them; the waves are a handful of travelling trains (analytic, so nothing tiles) carrying ripples from the noise
// texture. Waves smaller than a pixel are not dropped: their slopes go into a variance that widens the glitter,
// lowers the grazing reflectance and lifts the mirrored sky, which is how water looks from a distance.
// (A cat's paw is the footprint of one gust on the water, some tens to a few hundred metres across with soft,
// lobed edges: Dorman & Mollo-Christensen 1973, "Observation of the structure on moving gust patterns over a water
// surface". The gust field takes only the noise's broad octaves, patches of a hundred metres and more with soft
// edges: read at full detail it held metre-scale octaves, and a narrow threshold turned them into a speckle of dark
// blotches in the sun's glitter seen from above.
// foot: metres per pixel, which blurs the field further where even that is finer than a pixel.)
// fl: log2(max(foot, 1e-3) * 1024), shared with waterSlope and the ripple LOD.
fn waterGust(xz: vec2f, fl: f32) -> f32 {
  let t = ff.time; let w = view.wind.xy;
  let g = textureSampleLevel(noiseTex, rep, xz / 1500.0 - w * t * 0.0017, max(4.0, fl - ${WATER_LOG.gust1})).r * 0.65
        + textureSampleLevel(noiseTex, rep, xz / 420.0 - w * t * 0.006 + vec2f(0.41, 0.13), max(3.5, fl - ${WATER_LOG.gust2})).r * 0.35;
  return smoothstep(0.32, 0.68, g);
}
// xy: surface slope (dh/dx, dh/dz) of the waves a pixel can resolve; z: slope variance of the rest.
// foot: metres covered by a pixel on the water; fl: shared LOD; gust: 0 slick .. 1 ruffled.
fn waterSlope(xz: vec2f, foot: f32, fl: f32, gust: f32) -> vec3f {
  let t = ff.time; let w = view.wind.xy;
  // real crests wander and come in groups: warp the plane the trains run over and vary each train's height
  // (only the broad octaves of the noise: a finer warp curls the crests into marbling)
  // (read no finer than the pixel's footprint: the group heights set the variance of the waves a distant pixel
  // cannot resolve, and an aliased group field shows from altitude as a speckle of dark and glinting blotches)
  let m1 = textureSampleLevel(noiseTex, rep, xz / 131.0 + w * t * 0.003, max(5.0, fl - ${WATER_LOG.m1}));
  let m2 = textureSampleLevel(noiseTex, rep, xz.yx / 57.0 - w.yx * t * 0.005 + vec2f(0.17, 0.55), max(4.5, fl - ${WATER_LOG.m2}));
  let xw = xz + (m1.ra - 0.45) * 3.4 + (m2.ra - 0.45) * 0.9;
  // The wind's bearing: cos/sin of atan2(wind.y, wind.x), and the spread trains are constants (WATER_TRAINS).
  let wl = length(w);
  let invWl = 1.0 / max(wl, 1e-8);
  let cw = select(1.0, w.x * invWl, wl > 1e-8);
  let sw = select(0.0, w.y * invWl, wl > 1e-8);
  let invFoot = 1.0 / max(foot, 1e-6);
  var sl = vec2f(0.0); var v = 0.0;
${WATER_TRAINS}  // capillary ripples: two drifting noise layers read as a slope field
  let lod = max(0.0, fl - ${WATER_LOG.rip});
  let rk = sat(1.0 - (lod - 2.0) / 5.0);
  let ra = 0.085 * mix(0.03, 1.0, gust);
  if (rk > 0.0) {
    let r1 = textureSampleLevel(noiseTex, rep, xz / 6.1 + w * t * 0.05, lod).rb - 0.5;
    let r2 = textureSampleLevel(noiseTex, rep, xz.yx / 2.3 - w.yx * t * 0.08 + vec2f(0.37, 0.61), lod + 1.4).rb - 0.5;
    sl += (r1 * 2.6 + r2 * 2.0) * ra * rk;
  }
  v += ra * ra * 0.5 * (1.0 - rk * rk);
  return vec3f(sl, v);
}
// What the lake mirrors from pw along R (the traced reflection goes over it in water()): sky and clouds from the
// panorama, the land by marching the far height field. Radiance in nits with aerial perspective applied.
// up: sky irradiance / pi on a level surface.
fn lakeReflection(pw: vec3f, R: vec3f, L: vec3f, up: vec3f) -> vec3f {
  let rc = domeClouds(R);
  var refl = skyRad(R) * rc.a + rc.rgb;
  let th = traceFar(pw + vec3f(0.0, 0.4, 0.0), R, 16.0, 42, 4200.0);
  if (th > 0.0) {
    let hit = pw + R * th;
    refl = applyFog(shadeFar(hit, sunAtAlt(hit.y), L, up), pw.y, R, th, 1.0);
  }
  return refl;
}
// bed: lit lake floor seen at this pixel; tw: distance to the surface; depthW: path below it; frag: this pixel
fn water(bed: vec3f, ray: vec3f, tw: f32, depthW: f32, L: vec3f, noise: f32, frag: vec2f) -> vec3f {
  let pw = view.camPos.xyz + ray * tw;
  let across = tw * view.misc.y * 2.0 / view.size.y;                        // metres across a pixel
  let foot = across / sqrt(max(-ray.y, 0.02));                              // geometric mean of its footprint on the water
  let fl = log2(max(foot, 1e-3) * 1024.0);
  let gust = waterGust(pw.xz, fl);
  let ws = waterSlope(pw.xz, foot, fl, gust);
  let Nw = normalize(vec3f(-ws.x, 1.0, -ws.y));
  let sig = sqrt(ws.z);
  let Vw = -ray;
  let nvw = clamp(dot(Nw, Vw), 0.001, 1.0);
  // mean Fresnel reflectance over the unresolved slopes (after Bruneton et al. 2010)
  let F = 0.02 + 0.98 * pow(1.0 - nvw, 5.0 * exp(-2.69 * sig)) / (1.0 + 22.7 * (sig * sqrt(sig)));
  // ---- below the surface: the semi-analytic shallow-water model of Lee et al. 1998/1999 ("Hyperspectral remote
  // sensing for shallow waters", Applied Optics 37, 38). Light reaches the bed down the refracted sun path and comes
  // back up the refracted view, each attenuated by Beer-Lambert in the water's absorption a and backscatter b_b; the
  // water column itself scatters back the deep-water reflectance r = (0.084 + 0.17 u) u, u = b_b / (a + b_b), of
  // which a column of depth H holds the share 1 - exp(-(Kd + Kc) H) and passes the bed's light times
  // exp(-(Kd + Kb) H). a: pure water (Pope & Fry 1997, at 650 / 550 / 450 nm 0.34, 0.057, 0.015 /m) with the little
  // dissolved organic matter of a clear oligotrophic alpine lake (a_g(440) about 0.03 /m, slope 0.015 /nm) and some
  // 0.03 /m of particles (algae, glacial flour); b_b: pure water's (Morel 1974) plus about 0.008 /m of fine mineral
  // particles. That puts Kd(green) near 0.1 /m and the Secchi depth (about 1.7 / Kd, Poole & Atkins 1929) near
  // 17 m, as in the clear lakes of the Alps (10 to 20 m): the bed fades out over the first twenty metres or so.
  // Leaving the water, radiance loses n^2 and the surface transmission: the 0.52 / (1 - 1.7 r) of Lee et al. (the
  // bed as lit above the water takes the same factor).
  var sunW = vec3f(0.0);
  if (cu.extra.z != 1.0 || pw.y >= cu.layer.y) { sunW = sunAtAlt(pw.y); }
  var vis = 0.0;
  if (hasSun(sunW, view.pad.y)) { vis = sunVisibility(pw, vec3f(0.0, 1.0, 0.0), L, noise) * cloudShadow(pw); }
  let dv = depthW * max(-ray.y, 0.0);                                       // depth of the bed under this point
  let cosT = sqrt(1.0 - (1.0 - ray.y * ray.y) / 1.77);                      // the view refracted into the water
  let cosS = sqrt(1.0 - (1.0 - L.y * L.y) / 1.77);                          // and the sun
  let aW = vec3f(0.37, 0.092, 0.08);
  let bbW = vec3f(0.0071, 0.0089, 0.0122);
  let kW = aW + bbW;
  let uW = bbW / kW;
  let rDeep = (0.084 + 0.17 * uW) * uW;
  let Kd = kW / max(cosS, 0.3);
  let Kc = 1.03 * sqrt(1.0 + 2.4 * uW) * kW / cosT;
  let Kb = 1.04 * sqrt(1.0 + 5.4 * uW) * kW / cosT;
  let up = textureSampleLevel(irrCube, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
  let Ed = (up * PI + sunW * vis * max(L.y, 0.0)) * 0.97;                   // irradiance just under the surface
  let leave = 0.52 / (1.0 - 1.7 * rDeep);
  let under = (Ed * rDeep * (1.0 - exp(-(Kd + Kc) * dv)) + bed * exp(-(Kd + Kb) * dv)) * leave;
  // ---- reflection. Unresolved facets seen at a grazing angle are the ones leaning toward the eye: they mirror
  // sky from higher up than the flat surface would.
  var R = reflect(ray, Nw);
  R.y += sig * 1.3;
  if (R.y < 0.015) { R.y = 0.03 - R.y; }
  var refl = lakeReflection(pw, normalize(R), L, up);
  // what stands by the water (trees, stands, cars, the mountains as drawn): the reflection pass traced a ray from
  // the level surface at every pixel of the lake; the waves shift where that mirror image is read. Rough water
  // far out keeps the analytic sky, which knows about the facets leaning toward the eye.
  let trK = sat(1.4 - sig * 6.0);
  if (trK > 0.0) {
    let sl = vec3f(Nw.x, 0.0, Nw.z);
    let off = clamp(vec2f(dot(sl, view.camRight.xyz), -2.0 * dot(sl, view.camFwd.xyz)) * view.size.y * 0.22, vec2f(-60.0), vec2f(60.0));
    let tr = lakeSsrAt(frag + off) * trK;
    refl = refl * (1.0 - tr.a) + tr.rgb;
  }
  // ---- sun glitter: GGX over the slope distribution
  let aw = clamp(1.41 * sig, 0.03, 0.5);
  let hvw = L + Vw;
  let H = hvw * inverseSqrt(max(dot(hvw, hvw), 1e-8));
  let nl = sat(dot(Nw, L));
  let spec = min(D_GGX(sat(dot(Nw, H)), aw) * V_Smith(nvw, max(nl, 1e-3), aw), 120.0) * F_Schlick1(0.02, sat(dot(Vw, H))) * nl;
  // the waterline: a film of water over the wet shore, not a cut edge
  return mix(bed, mix(under, refl, F) + sunW * vis * spec, smoothstep(0.0, 0.035, dv));
}

// FSR's transparency & composition mask (fsr3.js) for the light of a reflection of something moving: such a
// reflection does not follow the surface's motion vectors, so the history there holds another image of it. Its weight
// is that light's share of the pixel, as FSR's own reactive-mask generation weighs a transparent by how much it
// changes the colour (AMD FidelityFX FSR 3.1, ffxFsr3UpscalerContextGenerateReactiveMask): a wet road at a grazing
// angle, where the reflection is most of what the eye gets, keeps a full mask, while lacquer seen face on (Fresnel
// 0.04) reflects a few percent and keeps the upscaler's history (the ray's confidence alone would flag the whole
// of every car, so the cars would keep almost none of it and stay aliased).
var<private> gDynShare: f32 = 0.0;
var<private> gNewPicture: f32 = 0.0;      // a lit screen whose picture has just changed (cars.js ZONE.DISPLAY)
// How far a car shades this point of the ground, by its shadow in the sun and by the dark under its floor, 0 to 1. Both
// travel with the car, not with the ground they fall on: the motion blur streaks the ground within its own shade
// (post.js MB_GATHER).
var<private> gCarShade: f32 = 0.0;
struct LitOut { @location(0) color: vec4f, @location(1) masks: vec4f }
@fragment fn fs_main(in: FsOut) -> LitOut {
  gDynShare = 0.0; gCarShade = 0.0; gNewPicture = 0.0;
  let c = shadeLit(in);
  // Calibrated FSR reactive mask (.r) only where moving reflections contribute meaningfully (resets accumulation
  // without hurting AA on steady static surfaces or low-Fresnel car paint).
  let react = smoothstep(0.08, 0.65, gDynShare) * 0.65;
  return LitOut(c, vec4f(react, gDynShare, gCarShade, gNewPicture));
}
@diagnostic(off, derivative_uniformity)
fn shadeLit(in: FsOut) -> vec4f {
  let pix = vec2i(in.pos.xy);
  let depth = textureLoad(gDepth, pix, 0);
  // the sky is drawn by the atmosphere pass
  if (depth <= 0.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let rayU = viewRay(in.uv);
  let ray = normalize(rayU);
  let L = view.sunDir.xyz;
  let albedo = textureLoad(gAlbedo, pix, 0).rgb;
  let nr = textureLoad(gNormal, pix, 0);
  let mat = textureLoad(gMaterial, pix, 0);
  let N = octDecode(nr.xy);
  // G-buffer roughness (nr.z) already includes packG's Tokuyoshi-Kaplanyan specAA; avoid doubling it.
  let r0 = max(nr.z, 0.04);
  let rough = r0; let metal = max(nr.w, 0.0);
  let model = i32(mat.r * 255.0 + 0.5);
  let param = mat.g;
  let viewZ = view.camRight.w / depth;
  // The GI upsampling decides whether the bent ambient-occlusion normal is read at all (the analytic fallback); on
  // the probe/traced tiers only AO's visibility is used.
  let gb = groundBounce(in.pos.xy, viewZ, N);
  let probes = gb.a > 1.5;
  let rtgi = gb.a > 0.5 && !probes;                    // (a car: gi.js)
  let fullGI = rtgi || probes;
  var aoS = vec4f(N, 1.0);
  if (view.pad.z < 0.5) { aoS = ssaoAt(in.pos.xy, viewZ, !probes); }
  let dist = viewZ * length(rayU);
  let p = view.camPos.xyz + ray * dist;
  let carVis = carOcclusion(p, N);
  let ao = mat.b * mix(1.0, aoS.w, select(0.95, 0.22, model == ${MODEL.GRASS})) * carVis.x;
  let Vv = -ray;

  // (blue noise: sun-shadow rotation and the contact march's offset; only needed when the sun branch runs)
  var noise = 0.0; var noiseY = 0.0;
  let nv = max(dot(N, Vv), 1e-3);
  let ndl = dot(N, L);
  // A wet road is open water by this share of the pixel, and wet stone by the rest (roadmesh.js wetBed); -1 when it is dry.
  let roadWater = select(-1.0, (param * 255.0 - 32.0) / 223.0, model == ${MODEL.ROAD} && param * 255.0 > 31.5);
  // (air to water: about 2 % at normal incidence)
  var f0 = mix(vec3f(select(0.04, 0.0204, roadWater > 0.0)), albedo, metal);
  // Under lacquer the light meets the base from a medium of index 1.5, not from air (Filament 4.9.3): a pigment's binder has
  // the same index and mirrors nothing there, a metal flake a little less. (A smooth base under a full coat is a pane of
  // glass: its second face does mirror.)
  if (model == ${MODEL.CLEARCOAT}) {
    let root = sqrt(clamp(f0, vec3f(0.0), vec3f(1.0)));
    let under = (vec3f(1.0) - 5.0 * root) / (vec3f(5.0) - root);
    f0 = mix(f0, under * under, param * smoothstep(0.1, 0.25, rough));
  }
  let diffC = albedo * (1.0 - metal);
  let foliage = model == ${MODEL.FOLIAGE} || model == ${MODEL.GRASS};
  // A crown or a sward glints from leaf to leaf, each at its own angle. Once a pixel holds several, their one mean
  // normal would mirror the sun like a varnished sheet (against the light whole treetops and verges went white), so the
  // lobe takes in the spread of the leaves. (A wet leaf keeps the narrow lobe of its film of water.)
  var a = rough * rough;
  if (foliage) { a = mix(a, max(a, mix(select(0.42, 0.65, model == ${MODEL.GRASS}), 0.85, smoothstep(4.0, 40.0, dist))), smoothstep(0.25, 0.45, rough)); }

  // the sun's colour is taken at the pixel's altitude: high ground still catches red light after the valley has lost it
  // (below the top of a closed deck no direct sun reaches the surface: sunE is only multiplied by shadow/openF, zero
  // there, so the transmittance lookup is skipped)
  var sunE = vec3f(0.0);
  if (cu.extra.z != 1.0 || p.y >= cu.layer.y) { sunE = sunAtAlt(p.y); }
  let sunUp = hasSun(sunE, view.pad.y);
  var shadow = 0.0;
  var tsSun = vec2f(0.0); var cloudV = 0.0;
  if (sunUp && (ndl > 0.0 || foliage)) {
    gShadowLift = select(1.0, 0.0, model == ${MODEL.FOLIAGE});
    // Under a closed deck (cloudShadow == 0) no direct sun reaches the surface: the terrain horizon and cascade
    // shadow searches would only be multiplied by zero, so they are skipped.
    cloudV = cloudShadow(p);
    if (cloudV > 0.0) {
      let bn = blueNoise2(pix, view.camUp.w);
      noise = bn.x; noiseY = bn.y;
      tsSun = terrainSun(p);
      shadow = sunVisibilityFrom(p, N, L, noise, tsSun);
      // (beyond the two fine cascades; nearer, the cascades and the contact march draw the car's true outline)
      // (a mirror's view looks back, where the cascades, fitted ahead of the main view, are coarse or absent: the
      // cars' box shadows at every range there)
      let farCar = select(smoothstep(28.0, 44.0, dist), 1.0, view.pad.z > 0.5);
      if (farCar > 0.0 && shadow > 0.01 && gCarMasks.z != 0u) { shadow = min(shadow, mix(1.0, carSunShadow(p, L), farCar)); }
      shadow *= cloudV;
    }
  }
  if (shadow > 0.01 && ndl > 0.02 && model != ${MODEL.GRASS}) { shadow *= contactShadow(p + N * (0.012 + dist * 0.0005 + 0.015 * (1.0 - sat(ndl))), L, dist, ndl, noiseY); }
  // (stones, leaves and crumbs in each other's shade: common.js layDeep)
  if (model == ${MODEL.LIT} && param < 0.45 && mat.a < 0.002) { shadow *= 1.0 - param / ${RELIEF_SHADE}; }

  // ---- direct sun (no direct light under a closed deck: sunE is zero there, skip the BRDF)
  let directOn = luma(sunE) > 0.0;
  let nl = sat(ndl);
  var nh = 0.0; var vh = 0.0; var F = vec3f(0.0); var spec = vec3f(0.0); var direct = vec3f(0.0);
  if (directOn) {
    let hlv = L + Vv;
    let Hh = hlv * inverseSqrt(max(dot(hlv, hlv), 1e-8));
    nh = sat(dot(N, Hh)); vh = sat(dot(Vv, Hh));
    F = F_Schlick(f0, vh);
    // (the matt ground, turf and thatch and earth, is deep in stalks and crumbs that hide its glancing reflection)
    let matt = select(1.0, 1.0 - 0.85 * smoothstep(0.84, 0.92, rough), model == ${MODEL.LIT});
    spec = F * (D_GGX(nh, a) * V_Smith(nv, nl, a)) * matt;
    let grain = select(1.0, roughDiffuse(dot(Vv, L), nv, nl, rough), model == ${MODEL.LIT});
    direct = (diffC / PI * (vec3f(1.0) - F) * grain + spec) * nl;
  }
  // ---- ambient
  // sky from the probe (upper hemisphere), plus light bounced off the ground below
  let bounce = select(gb.rgb, vec3f(0.0), fullGI);
  var irr = vec3f(0.0);
  if (!fullGI) {
    let nb = normalize(mix(N, aoS.xyz, select(0.75, 0.2, model == ${MODEL.GRASS} || model == ${MODEL.FOLIAGE}) * (1.0 - aoS.w * 0.5)));
    irr = textureSampleLevel(irrCube, lin, nb, 0.0).rgb;
  }
  let R = reflect(ray, N);
  // Where no ray was traced (a mirror's view, the lower tiers, a ray the tracer gave up on) the environment cube
  // stands in. Its mips are filtered over the whole GGX lobe around the lookup direction, and for a surface that
  // faces up and is seen at a grazing angle half of that lobe lies below the surface's own plane, where the cube
  // holds the ground: a wet road came out olive toward the horizon, and in every mirror. No light arrives from
  // below a surface, so the lookup is lifted until its lobe (about three alpha wide in the half vector, twice that
  // in the reflected direction) clears the plane: a wet road then shows the sky, as it does under an overcast. The
  // lobe is the coarser of the two mips the lookup blends (the cube's mips step a quarter in roughness).
  // (the environment lookup direction is only needed when the cube is sampled or a clear coat reads Re)
  var Re = N; var Rr = N;
  if (!fullGI || rough < 0.75 || model == ${MODEL.CLEARCOAT}) {
    let rUp = ceil(rough * ${(PROBE_MIPS - 1).toFixed(1)}) / ${(PROBE_MIPS - 1).toFixed(1)};
    let lobe = min(0.05 + 5.0 * rUp * rUp, 0.8) * smoothstep(0.3, 0.8, N.y);
    Re = normalize(R + N * max(lobe - dot(R, N), 0.0));
    Rr = normalize(mix(Re, N, a * a));
  }
  let horizon = sat(1.0 + dot(R, N));
  let coated = coatedMat(mat);
  let traceRough = select(rough, COAT_ROUGH, coated);
  var ssr = vec4f(0.0);
  if (traceRough < view.venue.z && model != ${MODEL.GRASS} && model != ${MODEL.FOLIAGE}) {
    ssr = ssrAt(in.pos.xy, viewZ, depth, N, traceRough, coated);
  }
  // (under lacquer, only a base about as smooth as the lacquer itself, a visor or a pane, mirrors along the same ray)
  var ssrBase = ssr;
  if (coated || (model == ${MODEL.CLEARCOAT} && gOwnCar >= 0)) { ssrBase *= 1.0 - smoothstep(0.12, 0.3, rough); }
  let aoP = mix(1.0, aoS.w, select(0.95, 0.22, model == ${MODEL.GRASS})) * carVis.x;
  // Under GI a rough surface (smoothstep == 1 from 0.75) takes the probe's light alone, so neither envVis (the
  // specular sky visibility, 4 bilinear taps) nor the environment cube sample is read for it. Road polish,
  // lacquer and lightning still use envVis.
  let envNeeded = rough < 0.75 || model == ${MODEL.ROAD} || model == ${MODEL.CLEARCOAT} || view.prevDt.z > 0.0;
  var envVis = 1.0;
  if (fullGI && envNeeded) { envVis = sat(luma(gb.rgb) / max(luma(textureSampleLevel(irrCube, lin, N, 0.0).rgb), 1e-6)); }
  // GI owns the visibility map. Its availability is independent of the volumetric fog grid.
  let specVisOne = textureDimensions(specVisTex).x <= 1u;
  if (probes && envNeeded && !specVisOne) { envVis = min(envVis, specVisAt(in.pos.xy, viewZ)); }
  if (rtgi && envNeeded) { envVis *= carVis.x; }
  var aoSpec = select(select(ao, aoP, probes && !foliage), aoS.w, rtgi);
  // (what the screen cannot see, the shade a matt material has in itself, hides the sky too: wet turf and litter would
  // otherwise wear one even grey sheen from the tips of the blades down to the ground)
  if (model == ${MODEL.LIT}) { aoSpec = min(aoSpec, mat.b); }
  var env = vec3f(0.0);
  if (!fullGI) {
    env = textureSampleLevel(envCube, lin, Rr, rough * ${(PROBE_MIPS - 1).toFixed(1)}).rgb;
  } else if (rough < 0.75) {
    env = mix(textureSampleLevel(envCube, lin, Rr, rough * ${(PROBE_MIPS - 1).toFixed(1)}).rgb * envVis, gb.rgb, smoothstep(0.35, 0.75, rough));
  } else {
    env = gb.rgb;
  }
  let returnE = envBRDF(f0, rough, nv);
  env *= specOcclusion(nv, aoSpec, rough) * horizon * horizon;
  if (model == ${MODEL.CLEARCOAT} && rtgi && gOwnCar >= 0 && ssrBase.a < 0.999) {
    let flakes = flakeLight(p, N, R, nv, rough, gb.rgb, aoS);
    env = mix(env, flakes.rgb, flakes.a);
  }
  var envSpec = (env * (1.0 - ssrBase.a) + ssrBase.rgb) * returnE;
  var dynRefl = ssrBase.rgb * returnE * gSsrDyn;
  // the bounce comes from the very surfaces that occlude the sky: it keeps most of its light where the occlusion
  // passes darken (they already took that sky away), but not under a car (carVis), which the bounce cannot see
  let aom = aoMBInit(albedo);
  let aoMB = aoMBEval(aom, ao);
  var ambient = vec3f(0.0);
  if (!fullGI) {
    ambient = diffC * (irr * aoMB + bounce * mix(aoMB, vec3f(carVis.x), 0.7));
  } else if (rtgi) {
    // (a car's rays meet the car itself, its rivals, the venue and the land, so all their occlusion is in the light they
    // bring. Of the screen-space occlusion only a part stays: the creases a half-resolution grid of rays cannot resolve.)
    ambient = diffC * gb.rgb * mix(vec3f(1.0), aoMBEval(aom, aoS.w), 0.35) * carVis.x;
  } else {
    // (probes 1.5 m apart and more cannot see the creases and contacts the screen-space pass finds within its metre or
    // so, nor the cars, which are not in their scene: those keep their full occlusion (a probe field resolves nothing
    // finer than its spacing, so DDGI is paired with ambient occlusion for that scale). The baked occlusion of the
    // venue's meshes, the floor for the tiers without traced sky light, would count the venue twice.)
    ambient = diffC * gb.rgb * aoMBEval(aom, aoP);
  }
  // The same material cannot reflect its entire incident energy as both diffuse and specular.
  ambient *= 1.0 - returnE;
  var transSun = vec3f(0.0);

  var layer = vec2f(0.0);
  if (foliage) {
    let openF = tsSun.x * cloudV;
    if (directOn) {
      // thin leaves: wrapped diffuse plus light transmitted from behind
      let wrap = sat((ndl + 0.3) / 1.3);
      let bk = sat(dot(ray, L)); let bk2 = bk * bk;
      let back = sat(-ndl) * 0.9 + (bk2 * bk2 * bk2) * 0.6;
      let trans = albedo * vec3f(1.08, 1.25, 0.6) * back * param;      // (greener than what it reflects, not redder)
      direct = diffC / PI * wrap + spec * nl * 0.5;
      // transmitted sun: a needle or blade on the far side of a crown (or a tuft) lies in the shadow of the foliage in
      // front of it, but thin foliage passes the light on: what gets through falls with the depth of foliage the
      // cascades put between it and the sun (about a fifth through a metre of spruce), so backlit crowns glow at their
      // edges and stay dark at the core, and nothing glows in the shadow of a stand or another tree's trunk
      var through = shadow;
      if (sunUp && view.sunDir.w > 0.5 && luma(trans) > 1e-4 && shadow < 0.98 && openF > 0.0) {
        through = max(shadow, openF * exp(-sunThickness(p, noise) * 1.6));
      }
      transSun = trans / PI * sunE * through;
    }
    let irrBack = textureSampleLevel(irrCube, lin, -N, 0.0).rgb;
    // (a leaf passes on nearly as much light as it reflects, about a tenth each way in the green, more in the near
    // infrared: Gates et al., "Spectral properties of plants", Appl. Opt. 4, 1965. Sky light on its far face counts
    // for half of what falls on the near one. With the far face at 0.28 and the two summing to one, the shaded side
    // of a crown stood near black beside the sunlit side, where in the open it is a third to a quarter as bright.)
    ambient = diffC * ((irr * 0.85 + irrBack * 0.5) * ao + bounce * mix(ao, 1.0, 0.5));
    if (probes) { ambient = diffC * (gb.rgb * 0.85 * aoMB + irrBack * 0.5 * ao); }
    // (most of a leaf's reflection lobe sees the leaves around it, not the sky; a narrower lobe, as the water film on
    // a wet leaf gives (common.js wetSurface), is occluded less, as in the cone model of specular occlusion)
    envSpec *= mix(0.65, 0.4, smoothstep(0.2, 0.4, rough));
    dynRefl *= mix(0.65, 0.4, smoothstep(0.2, 0.4, rough));
    // Soft illumination scattered from the surrounding leaves also reaches
    // a crown under cloud. The baked accessibility gates the return in the
    // interior. Leave the specular reflection from the wet cuticle alone.
    if (model == ${MODEL.FOLIAGE}) {
      let openSky = textureSampleLevel(irrCube, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
      let canopy = cu.extra.z * mat.b * (0.45 + 0.55 * ao);
      ambient += diffC * openSky * vec3f(0.24, 0.54, 0.21) * canopy;
    }
    // a crown in the sun is not black on its shaded side: needles pass the light on to one another. The share that
    // reaches a shaded needle falls with how deep it sits (the baked occlusion), and none of it exists where the
    // whole tree stands in the shadow of a mountain or under cloud.
    if (model == ${MODEL.FOLIAGE} && sunUp && openF > 0.0) {
      ambient += diffC / PI * vec3f(0.98, 1.06, 0.76) * sunE * (0.24 * mat.b * mat.b * openF * (1.0 - shadow));
    }
  } else if (model == ${MODEL.ROAD}) {
    let dxN = dpdx(N); let dyN = dpdy(N);
    let roadVar = min(0.5 * (dot(dxN, dxN) + dot(dyN, dyN)), 0.18);
    let ra = 0.26 * 0.26 + roadVar * 0.25;
    // The second lobe: a dry road's polished stones, lying over the rest of it, or a wet one's stones beside its water, each in
    // a skin of it. Stones face every way, so theirs is the light of much of the sky and no image of anything.
    let wetRoad = roadWater >= 0.0;
    let polish = select(param * (255.0 / 62.0), 1.0 - roadWater, wetRoad);
    let r2 = select(0.35, 0.5, wetRoad);
    // A local source stretches over the stones. Use the wider, patch-averaged reflection
    // for the lamp highlight so the dry road never reads as a second mirror.
    layer = vec2f(select(polish, -polish, wetRoad), max(0.16, ra));
    if (directOn) {
      let F2 = F_Schlick1(0.045, vh);
      let base = diffC / PI * (vec3f(1.0) - F) * aggregateDiffuse(dot(Vv, L), nv, nl, rough);
      let spec2 = F2 * D_GGX(nh, ra) * V_Smith(nv, nl, ra);
      direct = select((base + spec) * (1.0 - polish * F2) + spec2 * polish, base + mix(spec, vec3f(spec2), polish), wetRoad) * nl;
    }
    if (polish > 0.0) {
      let env2 = textureSampleLevel(envCube, lin, normalize(mix(normalize(R + N * max(0.8 * smoothstep(0.3, 0.8, N.y) - dot(R, N), 0.0)), N, ra)), r2 * ${(PROBE_MIPS - 1).toFixed(1)}).rgb * horizon * envVis;
      // Apply specOcclusion only to env2 (traced ssr carries its own occlusion).
      let polishedReturn = envBRDF(vec3f(0.045), r2, nv);
      let seen = select(ssr, vec4f(0.0), wetRoad);
      let share = select(0.6 * polish, polish, wetRoad);
      envSpec = mix(envSpec, (env2 * specOcclusion(nv, aoSpec, r2) * (1.0 - seen.a) + seen.rgb) * polishedReturn, share);
      dynRefl = mix(dynRefl, seen.rgb * gSsrDyn * polishedReturn, share);
    }
  } else if (model == ${MODEL.CLEARCOAT}) {
    // lacquer over the base layer: fixed F0 0.04, smooth
    let cr = 0.045;
    let ca2 = coatAlpha2(pix, N); let ca = sqrt(ca2);
    layer = vec2f(param, ca);
    if (directOn) {
      let hc = L + Vv;
      let Hc = hc * inverseSqrt(max(dot(hc, hc), 1e-8));
      // (no brighter than the sun's own disc, 1.04e-4 sr)
      let image = min(coatLobe(N, Hc, ca2) * V_Smith(nv, nl, ca) * nl, 9.6e3);
      direct = direct * coatPass(nl, nv, param) + vec3f(F_Schlick1(0.04, vh) * param * image);
    }
    let Fe = envBRDF(vec3f(0.04), cr, nv).x * param;
    // (a thin lacquer, as on bare carbon, is not traced as a mirror: it shows what the layer below does, which knows
    // at least that the hollow of a duct or the road is there, where the cube alone would shine sky into it)
    var envC = env * (1.0 - ssrBase.a) + ssrBase.rgb;
    if (coated) { envC = textureSampleLevel(envCube, lin, Re, 0.35).rgb * (envVis * specOcclusion(nv, aoSpec, 0.045) * horizon * (1.0 - ssr.a)) + ssr.rgb; }
    envSpec = envSpec * (1.0 - Fe) + envC * Fe;
    dynRefl = dynRefl * (1.0 - Fe) + ssr.rgb * gSsrDyn * Fe;
    ambient *= (1.0 - Fe);
  }
  var color = direct * sunE * shadow + transSun + ambient + envSpec;
  // lightning: the cloud deck lit from within for some hundredths of a second, a dome brightest toward the strike,
  // occluded as the sky's own light is (lightning.js); on a wet road its reflection is the flash you see
  if (view.prevDt.z > 0.0) {
    let fd = flashDir();
    let Ef = FLASH_TINT * (view.prevDt.z / PI);
    let fVis = select(1.0, envVis, fullGI);
    color += diffC * Ef * (0.55 + 0.45 * N.y + 0.5 * sat(dot(N, fd))) * select(aoMB, vec3f(fVis), fullGI);
    color += Ef * flashLobe(R, fd) * returnE * (specOcclusion(nv, aoSpec, rough) * horizon * horizon * fVis * (1.0 - 0.6 * ssrBase.a));
  }
  // Cars carry lights across the circuit. The five wet-surface normal samples
  // are useful only inside a cell that has at least one potential highlight.
  let cell = lampCell(p);
  let moving = dynamicMask(p);
  if ((cell.y | moving) != 0u) {
    let isLeaf = model == ${MODEL.FOLIAGE};
    let isBark = model == ${MODEL.LIT} && param > 0.5;
    let crownLamp = select(1.0, mat.b * mat.b, isLeaf || isBark);
    // 5-tap cross Toksvig normal variance on wet smooth surfaces while lamps burn (56% fewer loads than 3x3).
    var roughL = rough;
    if (!foliage && r0 < 0.35 && view.misc.w > 0.05) {
      let mx = vec2i(view.size.xy) - 1;
      var ns = N; var cnt = 1.0;
      var offs = array<vec2i, 4>(vec2i(-1, 0), vec2i(1, 0), vec2i(0, -1), vec2i(0, 1));
      for (var k = 0; k < 4; k++) {
        let q = clamp(pix + offs[k], vec2i(0), mx);
        if (abs(textureLoad(gDepth, q, 0) - depth) < depth * 0.03) { ns += octDecode(textureLoad(gNormal, q, 0).xy); cnt += 1.0; }
      }
      let ml = length(ns) / cnt;
      let tv = (1.0 - ml) / max(ml, 1e-3);
      roughL = sqrt(sqrt(min(r0 * r0 * r0 * r0 + min(2.0 * tv, 0.18), 1.0)));
    }
    color += localLightsShadowed(p, N, Vv, diffC, f0, roughL, nv, select(0.0, select(0.5, 0.25, isLeaf), foliage), layer, carVis.y, cell, moving, model == ${MODEL.REFLECTOR}) * crownLamp;
  }
  if (lightU.head2.w > 0.5 && !foliage) {
    // Conservative world-space sphere bound of the bounce grid: with q = ((p - c)/SPACING + n/2) * frame + OFFSET
    // and an orthonormal frame, edge > 0 needs |p - c| < SPACING * (|max(OFFSET, GRID - 1 - OFFSET)| + 0.5).
    let bd = p - gridCentre();
    let bExt = max(OFFSET, vec3f(GRID) - 1.0 - OFFSET);
    let bR = SPACING * (length(bExt) + 0.5);
    if (dot(bd, bd) < bR * bR) {
      color += beamBounce(p, N) * (diffC / PI) * aoMB * (1.0 - max(layer.x, 0.0) * F_Schlick1(0.04, nv));
    }
  }
  // Diffuse spill from the driver's LCD and shift strip. Integrate the
  // projected solid angle of an equal-area disk, bounded at the surface.
  // Screen output follows the dimmer in cars.js. Keep it local to the seat.
  if (carU.panel.w > 0.0 && mat.a < 0.002 && view.fog.w < 0.08) {
    let toScreen = carU.panel.xyz - p;
    let d2 = dot(toScreen, toScreen);
    if (d2 < 0.36) {
      let wi = toScreen * inverseSqrt(max(1e-6, d2));
      let extent = carU.panel.w / (carU.panel.w + PI * d2);
      let front = sat(dot(-wi, carU.panelNormal.xyz) + 0.18);
      // Bezel LEDs radiate across the face. A broad, dim component
      // represents their return from trim, with the greatest reach on
      // the driver's side of the display and a short falloff behind it.
      let face = dot(N, wi);
      let spill = (0.21 + 0.15 * face) * smoothstep(-0.13, -0.02, dot(-toScreen, carU.panelNormal.xyz));
      let transfer = (front * sat(face + 0.09) + spill) * (1.0 - smoothstep(0.14, 0.36, d2));
      let rpm = carU.panelNormal.w;
      let led = vec3f(0.023, 0.005, 0.002) * smoothstep(0.87, 0.94, rpm)
              + vec3f(0.003, 0.018, 0.005) * smoothstep(0.815, 0.87, rpm)
              + vec3f(0.004, 0.008, 0.028) * smoothstep(0.94, 0.99, rpm);
      let panelLight = (vec3f(0.093, 0.112, 0.146) + led) / view.sunColor.w;
      let night = 1.0 - smoothstep(-0.14, 0.08, view.fog.w);
      color += diffC * panelLight * (night * extent * transfer) * mix(aoMB, vec3f(1.0), 0.34);
    }
  }
  color += albedo * emissiveDecode(mat.a);
  if (model == ${MODEL.LIT} && mat.a > 0.002 && param < 0.45) { gNewPicture = sat(param * 2.5); }
  if (!gShadowSwept && (carVis.x < 0.995 || gCarMasks.z != 0u)) {
    var open = carVis.x * mix(1.0, aoS.w, sat(4.0 * (1.0 - carVis.x)));
    if (directOn) { open *= 1.0 - carsHide(p, carsAcross(p, L), noise); }
    gCarShade = 1.0 - open;
  }
  // Lacquer is left out: what a curved panel mirrors shrinks and slides over it so fast that at speed the mask covered most
  // of every car, in speckles, and the upscaler threw away the very history that calms it.
  let dynL = select(luma(dynRefl), 0.0, coated);
  gDynShare = 0.0;
  if (dynL > 0.0) { gDynShare = sat(dynL / max(luma(color), 1e-6)); }

  return vec4f(hdr3(color * view.preExp.x), 1.0);
}
// Lightning (View.prevDt.zw, lightning.js): toward the strike, a little above the horizon where the cloud base lies;
// the radiance of the lit cloud dome in a direction (its irradiance on level ground about prevDt.z)
const FLASH_TINT = vec3f(0.86, 0.92, 1.0);
fn flashDir() -> vec3f { let a = view.prevDt.w; return normalize(vec3f(cos(a) * 0.9, 0.42, sin(a) * 0.9)); }
fn flashLobe(d: vec3f, fd: vec3f) -> f32 { let c = sat(dot(d, fd)); let c2 = c * c; return smoothstep(-0.05, 0.2, d.y) * (0.6 + 1.6 * (c2 * c2)); }
// the sky in a flash: the cloud's underside lit in lumps, brightest about the strike; through gaps (clear) less of it
fn flashSky(ray: vec3f, clear: f32) -> vec3f {
  let E = view.prevDt.z;
  if (E <= 0.0 || ray.y < -0.06) { return vec3f(0.0); }
  let fd = flashDir();
  let q = ray.xz / max(ray.y + 0.08, 0.06);
  let lumps = 0.5 + vnoise2(q * 1.7 + vec2f(view.prevDt.w * 7.0, 3.0)) * 0.7 + vnoise2(q * 5.3) * 0.3;
  let g = sat(dot(ray, fd)); let g2 = g * g; let glow = 0.35 + 3.2 * (g2 * g2 * g) * lumps;
  return FLASH_TINT * (E / PI) * glow * (1.0 - 0.75 * clear) * smoothstep(-0.06, 0.12, ray.y);
}
// and the rain-laden air between the eye and a surface d metres off, which scatters it
fn flashAir(ray: vec3f, d: f32) -> vec3f {
  let E = view.prevDt.z;
  if (E <= 0.0) { return vec3f(0.0); }
  let k = (0.15 + view.misc.z) / 2500.0;
  return FLASH_TINT * (E / PI) * (0.35 + 0.5 * flashLobe(ray, flashDir())) * (1.0 - exp(-d * k));
}
// Atmosphere pass (after lighting): the sky with its clouds, the lake surface over whatever lies under it, aerial
// perspective, high ground behind the cloud layer and the froxel light, over the lit surfaces in litTex. (A separate
// pass so neither stage samples more than 16 textures, the WebGPU baseline that Safari and phones hold to.)
@fragment fn fs_atmo(in: FsOut) -> @location(0) vec4f {
  let pix = vec2i(in.pos.xy);
  let depth = textureLoad(gDepth, pix, 0);
  let rayU = viewRay(in.uv);
  let ray = normalize(rayU);
  let L = view.sunDir.xyz;

  if (depth <= 0.0) {
    let sc = screenClouds(in.uv, ray);
    let clear = sc.a;
    var sky = sc.rgb;
    // (an opaque cloud leaves no sky behind it to look up; its transmittance is exactly 0 there)
    if (clear > 0.0) {
      // the sky's light scattered below the cloud base is shaded by the clouds as the haze is
      sky += skyRad(ray) * clear * mix(1.0, shaftAt(in.uv), shaftShare(ray, L));
    }
    // sun disc: its radiance is the illuminance it puts on the ground over the solid angle of the disc as drawn,
    // 2 pi (1 - cos) with the edge ramp counted at half weight, 1.04e-4 sr (about 1e9 nits at noon; the pre-exposed
    // targets hold it, so its glare and ghosts carry its real energy)
    let sunE = view.sunColor.rgb;
    let peak = max(sunE.r, max(sunE.g, sunE.b));
    if (peak > 1.0 && clear > 0.0) {
      let disc = smoothstep(0.999977, 0.999990, dot(ray, L));
      sky += sunE * (disc / 1.037e-4) * clear * clear;
    }
    // first stars and the evening star once the sun is down (by the sun's own elevation: at night L is the moon)
    let sunY = view.fog.w;
    let night = smoothstep(-0.015, -0.105, sunY);
    if (night > 0.0 && ray.y > 0.0 && clear > 0.0) {
      sky += vec3f(0.9, 0.95, 1.0) * stars(ray) * night * 1.8 * smoothstep(0.0, 0.25, ray.y) * clear;
      let planet = normalize(vec3f(-0.727, 0.208, -0.654));
      sky += vec3f(1.0, 0.96, 0.88) * smoothstep(0.9999925, 0.9999975, dot(ray, planet)) * 46.0 * smoothstep(0.0, -0.03, sunY) * clear;
      // the natural glow of the night sky (airglow and starlight, about 0.0002 nits, faintly green near the horizon)
      sky += vec3f(1.6e-4, 2.2e-4, 2.0e-4) * night * (1.0 + 1.5 * (1.0 - ray.y)) * clear;
    }
    // the moon: a disc of about 2500 nits (the full moon's luminance), its maria darker, in the colour of the light
    // that crosses the air to it
    if (view.pad.y > 0.5) {
      let cm = dot(ray, L);
      let md = smoothstep(0.9999876, 0.9999906, cm);
      if (md > 0.0) {
        let t0 = normalize(cross(L, vec3f(0.0, 1.0, 0.0))); let t1 = cross(t0, L);
        let q = vec2f(dot(ray, t0), dot(ray, t1)) / 0.00452;               // -1..1 across the disc
        let mar = smoothstep(0.45, 0.75, vnoise2(q * 2.2 + vec2f(3.1, 1.7)) * 0.7 + vnoise2(q * 5.0) * 0.3);
        let tint = sunE / max(max(sunE.r, max(sunE.g, sunE.b)), 1e-12);
        sky += tint * 2500.0 * (1.0 - 0.38 * mar) * md * clear;
      }
    }
    // (the froxel grid is the main view's: none in a mirror's)
    sky += flashSky(ray, clear);
    var fvs = vec4f(0.0, 0.0, 0.0, 1.0);
    if (view.pad.z < 0.5 && vu.grid.w > 0.5) {
      if (vu.depth.y < 100000.0) {
        // (1e6 m lies far beyond the froxel grid: s exceeds 1 + half a slice, so w saturates at 1 and the near fade is 1)
        fvs = froxelLight(vec3f(stableUV(in.uv), 1.0));
      } else {
        fvs = volumetricAt(stableUV(in.uv), 1e6);
      }
    }
    return vec4f(hdr3((sky * fvs.a + fvs.rgb) * view.preExp.x), 1.0);
  }
  let lit = textureLoad(litTex, pix, 0).rgb;
  var color = lit / view.preExp.x;
  let dist = view.camRight.w / depth * length(rayU);
  let p = view.camPos.xyz + ray * dist;

  var fogDist = dist;
  if (p.y < ff.lake - 0.03 && ray.y < -0.0005 && view.camPos.y > ff.lake) {
    let tw = (view.camPos.y - ff.lake) / -ray.y;
    if (tw < dist) { color = water(color, ray, tw, dist - tw, L, ign(in.pos.xy, view.camUp.w), in.pos.xy); fogDist = tw; }
  }
  // (the valley's fog bank lies at the end of the ray, under the haze; only on the view's own rays, from the camera,
  // which the froxel grid it continues covers)
  color = applyFog(valleyFog(color, view.camPos.y, ray, fogDist), view.camPos.y, ray, fogDist, shaftAt(in.uv));
  color += flashAir(ray, fogDist);
  // high ground seen through or behind the cloud layer
  if (cu.march.w > 0.5 && view.pad.z < 0.5 && ray.y > 0.0 && p.y > cu.layer.x - 400.0) {
    let suv = stableUV(in.uv);
    let front = textureLoad(cloudDepth, clamp(vec2i(suv * cu.dims.xy), vec2i(0), vec2i(cu.dims.xy) - 1), 0).r * 1000.0;
    // (the trace ended its march at this surface, so the cloud here is only what stands in front of it: a slope that
    // enters the layer fades into the cloud as the cloud thickens in front of it. The front test keeps a cloud that
    // lies behind a ridge from bleeding onto it through the half-resolution upsample.)
    if (fogDist > front) { let cl = tracedClouds(suv); color = mix(color, color * cl.a + cl.rgb, smoothstep(0.0, 40.0, fogDist - front)); }
  }
  // sun shafts, lamp cones and mist from the froxel grid
  if (view.pad.z < 0.5) {
    let fv = volumetricAt(stableUV(in.uv), fogDist * dot(ray, view.camFwd.xyz));
    color = color * fv.a + fv.rgb;
  }
  return vec4f(hdr3(color * view.preExp.x), 1.0);
}`;

async function createLighting() {
  const ggx = storageBuffer('integrated-ggx', integrateGGX()), noShade = storageBuffer('no-car-shades', new Float32Array([1, 1]));
  const [pipeline, atmoPipeline] = await Promise.all([
    // (the second target: FSR's reactive and composition masks, and what the cars darken: renderer.js)
    fullscreenPipeline('lighting', LIGHT_FS, [{ format: HDR_FORMAT }, { format: 'rgba8unorm' }], 'fs_main'),
    fullscreenPipeline('atmosphere', LIGHT_FS, [{ format: HDR_FORMAT }], 'fs_atmo'),
  ]);
  return {
    pipeline, atmoPipeline,
    // res: { viewUbo, g0, g1, g2, depth, lit, shadows, atmosphere, farfield, lights, terrain (generateTerrain result), noise }
    // Returns { lit, atmo }: one bind group per pass, each holding only the bindings that pass reads.
    bind(res) {
      const A = res.atmosphere, Ff = res.farfield, Li = res.lights;
      const all = [
        res.viewUbo, res.g0, res.g1, res.g2, res.depth,
        res.shadows.ubo, res.shadows.arrayView, sampler('shadow'),
        A.cubeView, A.irrSkyView, sampler('linear'), A.skyTex, A.ubo, A.transTex,
        Ff.ubo, Ff.pyrView, res.terrain.normalFar, Ff.horizonView,
        Li.ubo, Li.staticBuf, Li.cellBuf, res.noise, sampler('linearRepeat'), res.ao,
        res.clouds.ubo, res.clouds.outView, res.clouds.outDView, res.clouds.domeView, res.clouds.shadowView,
        res.vol.ubo, res.vol.integView, res.ssr, res.carUbo, res.gi, res.lit, res.giSpec, blueNoiseView(), Li.projectors.depthView, Li.projectors.field, ggx, Li.shadowUbo, res.carShades || noShade, res.around,
      ];
      return { lit: entryBindGroup(pipeline, LIGHT_FS, 'fs_main', all, 'lighting'), atmo: entryBindGroup(atmoPipeline, LIGHT_FS, 'fs_atmo', all, 'atmosphere') };
    },
  };
}

export { wgslFog, createLighting };
