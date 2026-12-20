// Deferred lighting: physically based sun + image-based sky lighting over the G-buffer, terrain-scale sun shadows
// (the valley loses the sun while the peaks still glow), local lights for dusk, the lake surface, and the sky itself.
// Output is HDR radiance in nits.
import { fullscreenPipeline, sampler, entryBindGroup, storageBuffer } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_BRDF, WGSL_VIEW_RAY, WGSL_BLUE_NOISE, blueNoiseView, HDR_FORMAT, MODEL } from './common.js';
import { WGSL_SHADOWS } from './shadows.js';
import { WGSL_ATMO, WGSL_DOME_UV, WGSL_SUN_AT, WGSL_SKY_RAD, PROBE_MIPS } from './atmosphere.js';
import { WGSL_CLOUD_U, WGSL_CLOUD_SHADOW, HAZE2_K, HAZE2_H } from './clouds.js';
import { WGSL_VOL_U, WGSL_VOL_APPLY } from './volumetrics.js';
import { WGSL_FAR_U, WGSL_TERRAIN_SUN, wgslFarTrace } from './farfield.js';
import { WGSL_LIGHTS_CORE } from './lights.js';
import { integrateGGX, WGSL_REFLECTANCE } from './reflectance.js';
import { WGSL_CAR_PROFILE, WGSL_CAR_INDEX, SUN_REACH } from './carProfile.js';
import { WGSL_PROJECTOR, WGSL_BEAM_BOUNCE } from './headlights.js';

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
  let Tr = exp(-vec3f(5.8e-6, 13.5e-6, 33.1e-6) * (2.2 * fogLayer(y0, dy, dist, 0.000125)));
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
  var sum = 0.0; var wsum = 0.0;
  if (!withBent) {
    for (var j = 0; j < 2; j++) { for (var i = 0; i < 2; i++) {
      if ((i == 1 && wx0) || (j == 1 && wy0)) { continue; }
      let t = textureLoad(aoTex, clamp(i0 + vec2i(i, j), vec2i(0), dim), 0);
      let bw = mix(1.0 - w.x, w.x, f32(i)) * mix(1.0 - w.y, w.y, f32(j));
      // (the common z numerator of the depth weights cancels in the visibility ratio and the normalise)
      let dw = 1.0 / (z001 + abs(t.g - z) * 14.0);
      sum += t.r * bw * dw; wsum += bw * dw;
    } }
    return vec4f(0.0, 0.0, 0.0, sum / max(wsum, 1e-6));
  }
  var bent = vec3f(0.0);
  for (var j = 0; j < 2; j++) { for (var i = 0; i < 2; i++) {
    if ((i == 1 && wx0) || (j == 1 && wy0)) { continue; }
    let t = textureLoad(aoTex, clamp(i0 + vec2i(i, j), vec2i(0), dim), 0);
    let bw = mix(1.0 - w.x, w.x, f32(i)) * mix(1.0 - w.y, w.y, f32(j));
    let dw = 1.0 / (z001 + abs(t.g - z) * 14.0);
    sum += t.r * bw * dw; wsum += bw * dw;
    bent += octDecode(t.ba) * bw * dw;
  } }
  return vec4f(normalize(bent + vec3f(0.0, 1e-5, 0.0)), sum / max(wsum, 1e-6));
}
// The GI pass's diffuse light (half resolution, pre-exposed rgb = E/pi * view.preExp.x), upsampled with normal- and
// exponential-depth-aware bilateral weights so dark walls/undersides never bleed across kerbs, barriers, or car creases.
// Returns raw nits in rgb; a: 1 where traced RTGI answered, 2 where DDGI probes answered (negative depth), 0 analytic.
fn groundBounce(fragPos: vec2f, z: f32, N: vec3f) -> vec4f {
  let f = (fragPos - 0.5) * 0.5;
  let i0 = vec2i(floor(f)); let w = fract(f);
  let dim = min(vec2i(textureDimensions(giTex)) - vec2i(1), (vec2i(view.size.xy) + 1) / 2 - 1);
  let full = vec2i(view.size.xy) - 1;
  let invZ = 1.0 / (max(z, 0.1) * 0.06);
  var sum = vec3f(0.0); var wsum = 0.0; var fbW = 0.0;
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
    sum += t.rgb * wt; wsum += wt; fbW += wf;
    if (wf > 1e-4) { probes = max(probes, step(t.a, -0.001)); }
  } }
  if (wsum > 1e-5) {
    let val = sum / max(wsum, 1e-6) / max(view.preExp.x, 1e-12);
    return vec4f(val, 1.0 + probes);
  }
  if (fbW > 1e-5) {
    var fbSum = vec3f(0.0);
    for (var j = 0; j < 2; j++) { for (var i = 0; i < 2; i++) {
      if ((i == 1 && wx0) || (j == 1 && wy0)) { continue; }
      let q = clamp(i0 + vec2i(i, j), vec2i(0), dim);
      let t = textureLoad(giTex, q, 0);
      if (t.a == 0.0) { continue; }
      let bw = mix(1.0 - w.x, w.x, f32(i)) * mix(1.0 - w.y, w.y, f32(j));
      let dz = exp(-abs(abs(t.a) - z) * invZ);
      fbSum += t.rgb * (bw * dz);
    } }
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
// ---- cars as analytic occluders: an ellipsoid hugging each body darkens the ground beneath and around it
// (screen-space occlusion cannot see under a car). Cosine-weighted sphere occlusion (Quilez) in ellipsoid space.
${WGSL_CAR_INDEX}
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
    if (abs(l.x) < hx + 0.05 && l.y > 0.07 && abs(l.z) < hz + 0.05) { continue; }
    let q = (l - vec3f(0.0, ht * 0.45, 0.0)) / rad;
    let nl = normalize(vec3f(dot(N, X), dot(N, Y), dot(N, Z)) * rad);
    vis *= 1.0 - sphereOcc(q, nl) * 0.92;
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
    let bound = c3.w;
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
fn lampShadowMask(l: Light, p: vec3f, mask0: u32, height: f32, range2: f32) -> f32 {
  if (mask0 == 0u) { return 1.0; }
  let d3 = l.pos.xyz - p;
  let dist = length(d3);
  return carMaskShadow(p, mask0, height, range2, dist, d3 / dist, l.prm.w);
}
// ---- local lamps (the lighting model of lights.js WGSL_LIGHTS_SHADOWED). Each lamp is loaded once, the range and
// cone tests run before the surface BRDF terms, the projector frame is built once for its beam profile and its
// depth-map filter, and the per-pixel BRDF (aBase, road aggregate terms) is shared across all lamps.
fn beamProfileL(q: vec2f) -> vec3f {
  let xx = q.x * q.x; let yy = q.y * q.y;
  let r2 = xx + yy;
  if (r2 >= 1.0) { return vec3f(0.0); }
  let shutter = 1.0 - 0.90 * smoothstep(-0.02, 0.071, q.y) - 0.07 * smoothstep(0.085, 0.36, q.y);
  let core = exp2(-15.0 * xx - 112.0 * yy);
  let taper = inverseSqrt(1.0 + 22.0 * yy);
  let field = 0.33 * exp2(-3.7 * xx) * taper * taper * taper;
  var rim = 0.0;
  if (abs(r2 - 0.46) < 0.09) { rim = 0.009 * (1.0 - smoothstep(0.0, 0.09, abs(r2 - 0.46))) * exp2(-48.0 * yy); }
  return (core + field + rim) * (shutter * (1.0 - smoothstep(0.34, 1.0, r2)) / 1.33)
    * mix(vec3f(1.0), vec3f(0.83, 0.94, 1.03), smoothstep(0.04, 0.58, r2));
}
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
    E = l.color.rgb * beamProfileL(uv) * (falloff * falloff / max(0.67 + d2, 0.3));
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
           + F * (D_GGX(nh, a) * V_Smith(nv, cosine, a) * cosine);
  if (layer.x > 0.0) {
    let ac = min(1.0, layer.y + 0.5 * radius);
    let Fc = layer.x * F_Schlick1(0.04, vh);
    brdf = brdf * (1.0 - Fc) + vec3f(Fc * D_GGX(nh, ac) * V_Smith(nv, cosine, ac) * cosine);
  }
  return brdf * E;
}
// Moving follow-car projectors: evaluation and the fused 5-tap beam-depth visibility share the lamp's frame.
fn evalProjectorShadow(l: Light, index: i32, p: vec3f, N: vec3f, Vv: vec3f, diffC: vec3f, f0: vec3f, nv: f32, wrap: f32, layer: vec2f, aBase: f32, aggK: vec2f) -> vec3f {
  let delta = l.pos.xyz - p;
  let d2 = dot(delta, delta);
  let r2 = l.pos.w * l.pos.w;
  if (d2 >= r2 || d2 < 1e-8) { return vec3f(0.0); }
  let invD = inverseSqrt(d2);
  let Ld = delta * invD;
  let nl = dot(N, Ld);
  let radius = min(0.5, l.prm.w * invD);
  if (nl <= -max(wrap, radius)) { return vec3f(0.0); }
  let cd = dot(-Ld, l.dir.xyz);
  if (cd < inverseSqrt(1.0 + l.prm.y * l.prm.y)) { return vec3f(0.0); }
  let uve = beamUV(index, -Ld, cd);
  let falloff = sat(1.0 - sq(d2 / r2));
  let E = l.color.rgb * beamProfileL(uve) * (falloff * falloff / max(0.67 + d2, 0.3));
  if (all(E <= vec3f(0.0))) { return vec3f(0.0); }
  let cosine = max(0.0, nl) + 0.25 * sq(max(radius - abs(nl), 0.0)) / max(radius, 0.0001);
  var diff = cosine;
  if (wrap != 0.0) { diff = max(cosine, sat((nl + wrap) / (1.0 + wrap))); }
  var e = vec3f(0.0);
  if (cosine <= 0.0) {
    e = diffC * (diff / PI) * E;
  } else {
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
             + F * (D_GGX(nh, a) * V_Smith(nv, cosine, a) * cosine);
    if (layer.x > 0.0) {
      let ac = min(1.0, layer.y + 0.5 * radius);
      let Fc = layer.x * F_Schlick1(0.04, vh);
      brdf = brdf * (1.0 - Fc) + vec3f(Fc * D_GGX(nh, ac) * V_Smith(nv, cosine, ac) * cosine);
    }
    e = brdf * E;
  }
  if (max(e.r, max(e.g, e.b)) * view.preExp.x <= 0.0004) { return e; }
  let toPoint = p - l.pos.xyz;
  let d = length(toPoint);
  let biased = toPoint + N * (0.0015 + 0.00062 * d);
  let frame = mat3x3f(lightU.frames[index * 2].xyz * l.prm.y, lightU.frames[index * 2 + 1].xyz * l.prm.z, l.dir.xyz);
  let pb = biased * frame;
  let q = vec3f(pb.xy / (max(pb.z, 0.001) * l.prm.yz), pb.z);
  if (q.z <= LAMP_NEAR) { return e; }
  let uv = ndcToUv(q.xy);
  let grazing = 1.0 - sat(dot(N, -toPoint) / max(d, 0.01));
  let z = 1.0 - LAMP_NEAR / q.z - (0.0000024 + 0.0000036 * grazing) - 0.001 / q.z;
  let centre = textureSampleCompareLevel(beamDepth, shadowCmp, uv, index, z);
  let size = vec2f(textureDimensions(beamDepth));
  let pixel = vec2i(clamp(uv * size, vec2f(0.0), size - 1.0));
  let invBlocker = (1.0 - textureLoad(beamDepth, pixel, index, 0)) / LAMP_NEAR;
  let spread = (0.5 * l.prm.w / l.prm.yz) * max(0.0, invBlocker - 1.0 / q.z);
  let texel = clamp(spread * size, vec2f(0.74), vec2f(4.0)) / size;
  let u = vec2f(0.83, -0.56) * texel;
  let v = vec2f(0.56, 0.83) * texel;
  let axisN = (N * frame).xy;
  let incidence = max(-dot(N, biased), max(0.012 * d, 0.02));
  let grad = 2.0 * LAMP_NEAR * l.prm.yz * vec2f(1.0, -1.0) * axisN / incidence;
  let limit = 0.16 * LAMP_NEAR / q.z;
  let du = clamp(dot(grad, u), -limit, limit);
  let dv = clamp(dot(grad, v), -limit, limit);
  let ring = textureSampleCompareLevel(beamDepth, shadowCmp, uv + u, index, z + du)
           + textureSampleCompareLevel(beamDepth, shadowCmp, uv - u, index, z - du)
           + textureSampleCompareLevel(beamDepth, shadowCmp, uv + v, index, z + dv)
           + textureSampleCompareLevel(beamDepth, shadowCmp, uv - v, index, z - dv);
  return e * (centre * 0.24 + ring * 0.19);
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
    let e = evalLamp(l, -1, p, N, Vv, diffC, f0, nv, wrap, layer, aBase, aggK) * lv * under;
    if (max(e.r, max(e.g, e.b)) * view.preExp.x > 0.0004) {
      let beam = l.color.w > 1.5;
      let cm = select(gCarMasks.x, gCarMasks.y, beam);
      var vis = 1.0;
      if (cm != 0u) {
        let mask = cm & fixedCasters(id, p.xz - l.pos.xz);
        vis = lampShadowMask(l, p, mask, select(3.5, 6.0, beam), select(484.0, 3025.0, beam));
      }
      sum += e * vis;
    } else { sum += e; }
  }
  var candidates = moving;
  let projN = i32(lightU.head2.w);
  while (candidates != 0u) {
    let i = i32(countTrailingZeros(candidates));
    candidates &= candidates - 1u;
    let l = lightU.dyn[i];
    var diffuse = diffC;
    if (reflector && (i < projN || l.color.w > 1.5)) {
      // Narrow return cone around the light, fading for spectators
      // off the car axis. No emission when the headlights sweep away.
      let align = dot(Vv, normalize(l.pos.xyz - p));
      diffuse *= 1.0 + 38.0 * sq(smoothstep(0.982, 0.999, align));
    }
    if (i < projN) {
      sum += evalProjectorShadow(l, i, p, N, Vv, diffuse, f0, nv, wrap, layer, aBase, aggK);
      continue;
    }
    let e = evalLamp(l, i, p, N, Vv, diffuse, f0, nv, wrap, layer, aBase, aggK) * under;
    if (max(e.r, max(e.g, e.b)) * view.preExp.x > 0.0004) {
      let beam = l.color.w > 1.5;
      let cm = select(gCarMasks.x, gCarMasks.y, beam);
      var vis = 1.0;
      if (cm != 0u) {
        let mask = cm & shadowCasters(i, p.xz - l.pos.xz);
        vis = lampShadowMask(l, p, mask, select(3.5, 6.0, beam), select(484.0, 3025.0, beam));
      }
      sum += e * vis;
    } else { sum += e; }
  }
  return sum;
}
// Traced reflections (rgb premultiplied by confidence a):
//   - rs == 1 (Ultra full-res): direct 1-tap lookup (already denoised by ssr-resolve; saves 6-32 loads/px!).
//   - rs == 2 (Medium/High half-res): 2x2 depth-, normal- and roughness-aware bilateral upsample.
var<private> gSsrDyn: f32 = 0.0;
fn ssrAt(fragPos: vec2f, z: f32, depth: f32, N: vec3f, rough: f32) -> vec4f {
  if (view.pad.z > 0.5) { gSsrDyn = 0.0; return vec4f(0.0); }
  let ssrDim = vec2i(textureDimensions(ssrTex));
  if (ssrDim.x <= 1) { gSsrDyn = 0.0; return vec4f(0.0); }          // (the 1x1 dummy: SSR off)
  let dim = ssrDim - vec2i(1);
  let rs = i32(round(view.size.x / f32(ssrDim.x)));
  let invPre = 1.0 / max(view.preExp.x, 1e-12);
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
    var t = textureLoad(ssrTex, q, 0);
    let fl = step(1.5, t.a);
    t.a = max(t.a - 2.0 * fl, 0.0);
    let pq = min(q * rs, full);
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
    var t = textureLoad(ssrTex, q, 0);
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
  if (view.pad.z > 0.5) { return vec4f(0.0); }
  let ssrDim = vec2i(textureDimensions(ssrTex));
  if (ssrDim.x <= 1) { return vec4f(0.0); }                          // (the 1x1 dummy: SSR off)
  let dim = ssrDim - vec2i(1);
  let rs = i32(round(view.size.x / f32(ssrDim.x)));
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
    var t = textureLoad(ssrTex, q, 0);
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
// Sun visibility: distant terrain from the horizon map, everything close from the cascades.
fn sunVisibilityFrom(p: vec3f, N: vec3f, L: vec3f, noise: f32, ts: vec2f) -> f32 {
  if (view.sunDir.w < 0.5 || ts.y < 0.002) { return ts.x; }
  let cs = sunShadowW(p, N, L, noise);
  return mix(ts.x, ts.y * cs.x, cs.y);
}
fn sunVisibility(p: vec3f, N: vec3f, L: vec3f, noise: f32) -> f32 {
  return sunVisibilityFrom(p, N, L, noise, terrainSun(p));
}
// Screen-space contact shadow with soft thickness fade and grazing-angle taper (no self-occlusion edge stipple).
fn contactShadow(p: vec3f, L: vec3f, dist: f32, ndl: f32, noise: f32) -> f32 {
  let fade = (1.0 - smoothstep(40.0, 60.0, dist)) * smoothstep(0.02, 0.12, ndl);
  if (cu.extra.y < 0.5 || dist > 60.0 || fade <= 0.001) { return 1.0; }
  let len = clamp(dist * 0.025, 0.2, 1.2);
  let dims = vec2i(view.size.xy) - 1;
  // The clip position along the ray is affine in t: transform its origin and direction once.
  let c0 = view.viewProj * vec4f(p, 1.0);
  let cL = view.viewProj * vec4f(L, 0.0);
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
      let occ = smoothstep(lo, lo + 0.04, dz) * (1.0 - smoothstep(hi - 0.08, hi, dz));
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
// Clouds for a screen pixel: the traced buffer when the layer is ray-marched, else the panorama.
fn screenClouds(uv: vec2f, ray: vec3f) -> vec4f {
  if (cu.march.w > 0.5 && view.pad.z < 0.5) { return textureSampleLevel(cloudTex, lin, stableUV(uv), 0.0); }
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
  let hs = hash21(cell * 1.31 + face * 11.0); let hs2 = hs * hs; let hs4 = hs2 * hs2;
  return smoothstep(0.1, 0.02, d) * (hs4 * hs4 * hs);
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
  let th = traceFar(pw + vec3f(0.0, 0.4, 0.0), R, 16.0, 42);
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
struct LitOut { @location(0) color: vec4f, @location(1) masks: vec4f }
@fragment fn fs_main(in: FsOut) -> LitOut {
  gDynShare = 0.0;
  let c = shadeLit(in);
  // Calibrated FSR reactive mask (.r) only where moving reflections contribute meaningfully (resets accumulation
  // without hurting AA on steady static surfaces or low-Fresnel car paint).
  let react = smoothstep(0.08, 0.65, gDynShare) * 0.65;
  return LitOut(c, vec4f(react, gDynShare, 0.0, 0.0));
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
  // The GI upsampling decides whether the bent ambient-occlusion normal is read at all (analytic fallback and the
  // bent-normal debug view); on the probe/traced tiers only AO's visibility is used.
  let gb = groundBounce(in.pos.xy, viewZ, N);
  let probes = gb.a > 1.5;
  let rtgi = cu.extra.w > 0.5 && gb.a > 0.5 && !probes;
  let fullGI = rtgi || probes;
  let dbg = i32(view.misc2.y);
  var aoS = vec4f(N, 1.0);
  if (view.pad.z < 0.5) { aoS = ssaoAt(in.pos.xy, viewZ, !fullGI || dbg == 14); }
  let dist = viewZ * length(rayU);
  let p = view.camPos.xyz + ray * dist;
  let carVis = carOcclusion(p, N);
  let ao = mat.b * mix(1.0, aoS.w, select(0.95, 0.22, model == ${MODEL.GRASS})) * carVis.x;
  let Vv = -ray;

  var dbgScale = 0.0;
  if (dbg != 0) {
    dbgScale = 0.5 / max(view.sunColor.w, 1e-12) * view.preExp.x;
    if (dbg == 1) { return vec4f(hdr3(albedo * dbgScale), 1.0); }
    if (dbg == 2) { return vec4f(hdr3((N * 0.5 + 0.5) * dbgScale), 1.0); }
    if (dbg == 3) { return vec4f(hdr3(vec3f(rough) * dbgScale), 1.0); }
    if (dbg == 4) { return vec4f(hdr3(vec3f(ao) * dbgScale), 1.0); }
    if (dbg == 13) { return vec4f(hdr3(vec3f(carVis.x, aoS.w, carU.head.x / 20.0) * dbgScale), 1.0); }
    if (dbg == 14) {
      let nb = normalize(mix(N, aoS.xyz, select(0.75, 0.2, model == ${MODEL.GRASS} || model == ${MODEL.FOLIAGE}) * (1.0 - aoS.w * 0.5)));
      return vec4f(hdr3((nb * 0.5 + 0.5) * dbgScale), 1.0);
    }
    if (dbg == 7) { return vec4f(hdr3(vec3f(terrainSun(p), 0.0) * dbgScale), 1.0); }
  }

  // (blue noise: sun-shadow rotation and the contact march's offset; only needed when the sun branch runs)
  var noise = 0.0; var noiseY = 0.0;
  let nv = max(dot(N, Vv), 1e-3);
  let ndl = dot(N, L);
  // Air/water Fresnel at normal incidence is ~2%. Keep the road's wet
  // area separate from its remaining polished stone (roadmesh.js).
  let roadLayer = u32(round(param * 255.0));
  let film = select(0.0, f32(roadLayer >> 4u) / 15.0, model == ${MODEL.ROAD});
  let f0 = mix(vec3f(mix(0.04, 0.0204, film)), albedo, metal);
  let diffC = albedo * (1.0 - metal);
  let a = rough * rough;
  let foliage = model == ${MODEL.FOLIAGE} || model == ${MODEL.GRASS};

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
  if (dbg == 6) { return vec4f(hdr3(vec3f(shadow) * dbgScale), 1.0); }

  // ---- direct sun (no direct light under a closed deck: sunE is zero there, skip the BRDF)
  let directOn = luma(sunE) > 0.0;
  let nl = sat(ndl);
  var nh = 0.0; var vh = 0.0; var F = vec3f(0.0); var spec = vec3f(0.0); var direct = vec3f(0.0);
  if (directOn) {
    let hlv = L + Vv;
    let Hh = hlv * inverseSqrt(max(dot(hlv, hlv), 1e-8));
    nh = sat(dot(N, Hh)); vh = sat(dot(Vv, Hh));
    F = F_Schlick(f0, vh);
    spec = F * (D_GGX(nh, a) * V_Smith(nv, nl, a));
    direct = (diffC / PI * (vec3f(1.0) - F) + spec) * nl;
  }
  // ---- ambient
  // sky from the probe (upper hemisphere), plus light bounced off the ground below
  let bounce = select(gb.rgb, vec3f(0.0), fullGI);
  if (dbg == 16) { return vec4f(hdr3(gb.rgb * view.preExp.x), 1.0); }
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
  if (!fullGI || rough < 0.75 || model == ${MODEL.CLEARCOAT} || dbg == 11) {
    let rUp = ceil(rough * ${(PROBE_MIPS - 1).toFixed(1)}) / ${(PROBE_MIPS - 1).toFixed(1)};
    let lobe = min(0.05 + 5.0 * rUp * rUp, 0.8) * smoothstep(0.3, 0.8, N.y);
    Re = normalize(R + N * max(lobe - dot(R, N), 0.0));
    Rr = normalize(mix(Re, N, a * a));
  }
  let horizon = sat(1.0 + dot(R, N));
  let coated = model == ${MODEL.CLEARCOAT} && param > 0.3;
  let traceRough = select(rough, 0.045, coated);
  var ssr = vec4f(0.0);
  if (traceRough < view.venue.z && model != ${MODEL.GRASS} && model != ${MODEL.FOLIAGE}) {
    ssr = ssrAt(in.pos.xy, viewZ, depth, N, traceRough);
  }
  let ssrBase = select(ssr, vec4f(0.0), coated);
  if (dbg == 11) {
    let e0 = textureSampleLevel(envCube, lin, Rr, rough * ${(PROBE_MIPS - 1).toFixed(1)}).rgb;
    return vec4f(hdr3((ssr.rgb + e0 * (1.0 - ssr.a) * 0.15) * view.preExp.x), 1.0);
  }
  if (dbg == 12) { return vec4f(hdr3(vec3f(ssr.a, 0.0, 0.0) * dbgScale), 1.0); }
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
  let aoSpec = select(select(ao, aoP, probes && !foliage), aoS.w, rtgi && !foliage);
  var env = vec3f(0.0);
  if (!fullGI) {
    env = textureSampleLevel(envCube, lin, Rr, rough * ${(PROBE_MIPS - 1).toFixed(1)}).rgb;
  } else if (rough < 0.75) {
    env = mix(textureSampleLevel(envCube, lin, Rr, rough * ${(PROBE_MIPS - 1).toFixed(1)}).rgb * envVis, gb.rgb, smoothstep(0.35, 0.75, rough));
  } else {
    env = gb.rgb;
  }
  let returnE = envBRDF(f0, rough, nv);
  var envSpec = (env * specOcclusion(nv, aoSpec, rough) * horizon * horizon * (1.0 - ssrBase.a) + ssrBase.rgb) * returnE;
  var dynRefl = ssrBase.rgb * returnE * gSsrDyn;
  // the bounce comes from the very surfaces that occlude the sky: it keeps most of its light where the occlusion
  // passes darken (they already took that sky away), but not under a car (carVis), which the bounce cannot see
  let aom = aoMBInit(albedo);
  let aoMB = aoMBEval(aom, ao);
  // (the traced rays know the venue, the cars and the land, so their occlusion is already in the traced light: the
  // baked occlusion of the venue's meshes, a floor for the tiers without traced sky light, and the cars' ellipsoids
  // would count it twice. Only the screen-space occlusion's finest scale stays: creases and contact a half-resolution
  // ray grid cannot resolve. Foliage keeps its baked occlusion, the depth of a needle in its crown, which the rays
  // do not see: trees are not in the traced scene.)
  var rtAO = vec3f(1.0);
  if (rtgi) { rtAO = mix(vec3f(1.0), select(aoMBEval(aom, aoS.w), aoMB, foliage), 0.35); }
  var ambient = vec3f(0.0);
  if (!fullGI) {
    ambient = diffC * (irr * aoMB + bounce * mix(aoMB, vec3f(carVis.x), 0.7));
  } else if (rtgi) {
    // (the traced light of the standing world leaves the cars out, ssr.js gi(): their occlusion is the ellipsoids')
    ambient = diffC * gb.rgb * rtAO * carVis.x;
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
      let wrap = sat((ndl + 0.45) / 1.45);
      let bk = sat(dot(ray, L)); let bk2 = bk * bk;
      let back = sat(-ndl) * 0.9 + (bk2 * bk2 * bk2) * 0.6;
      let trans = albedo * vec3f(1.35, 1.25, 0.55) * back * param;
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
    if (rtgi) { ambient = diffC * (gb.rgb * 0.85 * rtAO * carVis.x + irrBack * 0.5 * ao); }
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
      ambient += diffC / PI * vec3f(1.12, 1.06, 0.62) * sunE * (0.4 * mat.b * mat.b * openF * (1.0 - shadow));
    }
  } else if (model == ${MODEL.ROAD}) {
    let dxN = dpdx(N); let dyN = dpdy(N);
    let roadVar = min(0.5 * (dot(dxN, dxN) + dot(dyN, dyN)), 0.18);
    let ra = 0.26 * 0.26 + roadVar * 0.25;
    let polish = f32(roadLayer & 15u) / 30.0 * (1.0 - metal);
    // A local source stretches over the stones. Use the wider, patch-averaged reflection
    // for the lamp highlight so the dry road never reads as a second mirror.
    layer = vec2f(polish, max(0.16, ra));
    if (directOn) {
      let F2 = F_Schlick1(0.045, vh);
      direct = (diffC / PI * (vec3f(1.0) - F) * aggregateDiffuse(dot(Vv, L), nv, nl, rough) + spec) * nl;
      let spec2 = F2 * D_GGX(nh, ra) * V_Smith(nv, nl, ra) * nl;
      direct = direct * (1.0 - polish * F2) + vec3f(spec2 * polish);
    }
    if (polish > 0.0) {
      let env2 = textureSampleLevel(envCube, lin, normalize(mix(normalize(R + N * max(0.8 * smoothstep(0.3, 0.8, N.y) - dot(R, N), 0.0)), N, ra)), 0.35 * ${(PROBE_MIPS - 1).toFixed(1)}).rgb * horizon * envVis;
      // Apply specOcclusion only to env2 (traced ssr carries its own occlusion).
      let polishedReturn = envBRDF(vec3f(0.045), 0.35, nv);
      envSpec = mix(envSpec, (env2 * specOcclusion(nv, aoSpec, 0.35) * (1.0 - ssr.a) + ssr.rgb) * polishedReturn, polish * 0.6);
      dynRefl = mix(dynRefl, ssr.rgb * gSsrDyn * polishedReturn, polish * 0.6);
    }
  } else if (model == ${MODEL.CLEARCOAT}) {
    // lacquer over the base layer: fixed F0 0.04, smooth
    let cr = 0.045; let ca = cr * cr;
    layer = vec2f(param, 0.094 * 0.094);
    if (directOn) {
      let Fc = F_Schlick1(0.04, vh) * param;
      let coat = Fc * D_GGX(nh, ca) * V_Smith(nv, nl, ca) * nl;
      direct = direct * (1.0 - Fc) + vec3f(coat);
    }
    let Fe = envBRDF(vec3f(0.04), cr, nv).x * param;
    let ssrC = select(vec4f(0.0), ssr, coated);
    let envC = textureSampleLevel(envCube, lin, Re, 0.35).rgb * (envVis * specOcclusion(nv, aoSpec, 0.045) * horizon * (1.0 - ssrC.a)) + ssrC.rgb;
    envSpec = envSpec * (1.0 - Fe) + envC * Fe;
    dynRefl = dynRefl * (1.0 - Fe) + ssrC.rgb * gSsrDyn * Fe;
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
      color += beamBounce(p, N) * (diffC / PI) * aoMB * (1.0 - layer.x * F_Schlick1(0.04, nv));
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
  if (mat.a > 0.002) { color += albedo * exp2(mat.a * 20.0 - 2.0); }
  let dynL = luma(dynRefl);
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
      sky += vec3f(0.9, 0.95, 1.0) * stars(ray) * night * 2.6 * smoothstep(0.0, 0.25, ray.y) * clear;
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
        fvs = textureSampleLevel(volTex, lin, vec3f(stableUV(in.uv), 1.0), 0.0);
      } else {
        fvs = volumetricAt(stableUV(in.uv), 1e6);
      }
    }
    return vec4f(hdr3((sky * fvs.a + fvs.rgb) * view.preExp.x), 1.0);
  }
  // (lighting already pre-exposed its own debug views; only bypass atmosphere for lighting-owned debug IDs so FSR/TAA debug modes receive the real scene)
  let lit = textureLoad(litTex, pix, 0).rgb;
  let dbg = i32(view.misc2.y);
  // (lighting-owned debug IDs 1,2,3,4,6,7,11,12,13,14,16)
  if (dbg > 0 && dbg < 32 && (((96478u >> u32(dbg)) & 1u) != 0u)) { return vec4f(lit, 1.0); }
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
    if (fogDist > front) { let cl = textureSampleLevel(cloudTex, lin, suv, 0.0); color = mix(color, color * cl.a + cl.rgb, smoothstep(0.0, 40.0, fogDist - front)); }
  }
  // sun shafts, lamp cones and mist from the froxel grid
  if (view.pad.z < 0.5) {
    let fv = volumetricAt(stableUV(in.uv), fogDist * dot(ray, view.camFwd.xyz));
    color = color * fv.a + fv.rgb;
  }
  return vec4f(hdr3(color * view.preExp.x), 1.0);
}`;

async function createLighting() {
  const ggx = storageBuffer('integrated-ggx', integrateGGX());
  const [pipeline, atmoPipeline] = await Promise.all([
    // (the second target: FSR's reactive and composition masks, rg8unorm, renderer.js)
    fullscreenPipeline('lighting', LIGHT_FS, [{ format: HDR_FORMAT }, { format: 'rg8unorm' }], 'fs_main'),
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
        res.vol.ubo, res.vol.integView, res.ssr, res.carUbo, res.gi, res.lit, res.giSpec, blueNoiseView(), Li.projectors.depthView, Li.projectors.field, ggx, Li.shadowUbo,
      ];
      return { lit: entryBindGroup(pipeline, LIGHT_FS, 'fs_main', all, 'lighting'), atmo: entryBindGroup(atmoPipeline, LIGHT_FS, 'fs_atmo', all, 'atmosphere') };
    },
  };
}

export { wgslFog, createLighting };
