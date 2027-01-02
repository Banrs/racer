// Deferred lighting: physically based sun + image-based sky lighting over the G-buffer, terrain-scale sun shadows
// (the valley loses the sun while the peaks still glow), local lights for dusk, the lake surface, and the sky itself.
// Output is HDR radiance in nits.
import { bindings, tex2d, tex3d, depth2d, texCube, uniform, read, shadowSlots, lightSlots } from './bindings.js';
import { fullscreenPipeline, sampler, entryBindGroup, storageBuffer } from '../gpu/device.js';
import { WGSL_BRDF, WGSL_RAIN_RINGS, WGSL_VIEW_RAY, WGSL_BLUE_NOISE, lightTableView, HDR_FORMAT, MODEL, RELIEF_SHADE, WGSL_SHARED } from './common.js';
import { WGSL_SHADOWS } from './shadows.js';
import { WGSL_ATMO, WGSL_DOME_UV, WGSL_SUN_AT, WGSL_SKY_RAD, PROBE_MIPS } from './atmosphere.js';
import { WGSL_CLOUD_U, WGSL_CLOUD_SHADOW, HAZE2_K, HAZE2_H } from './clouds.js';
import { WGSL_VOL_U, WGSL_VOL_APPLY } from './volumetrics.js';
import { WGSL_FAR_U, WGSL_TERRAIN_SUN, wgslFarTrace } from './farfield.js';
import { WGSL_LIGHTS_CORE } from './lights.js';
import { WGSL_REFLECTANCE } from './reflectance.js';
import { BODY_LIGHT } from './bodyShadows.js';
import { WGSL_INSTRUMENTS } from './carsurface.js';
import { WGSL_CAR_SHADE, HALF_X, HALF_Z } from './carshade.js';
import { WGSL_CAR_PROFILE, WGSL_CAR_INDEX, SUN_REACH } from './carProfile.js';
import { WGSL_PROJECTOR, WGSL_BEAM_BOUNCE } from './headlights.js';
import { WGSL_SURROUNDINGS } from './surroundings.js';

// Radiation fog forms a near-uniform layer below the inversion (Whiteman, Mountain Meteorology, 2000).
// Integrate that slab beyond the froxel grid using the same extinction, hemispheric irradiance and
// shadowed forward lobe. Over the last 40% of the grid use the complement of its fade. The integral
// of smoothstep is u³ − u⁴/2.
const WGSL_FOG_VALLEY = /* wgsl */`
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
  let up = fogUp;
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
// Shared aerial perspective (used by lighting.js and ssr.js; upLight is diffuse irradiance / π).
const wgslFog = (upLight, deckExpr) => /* wgsl */`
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
  // Match clouds.js deckAir with the CIE overcast sky Lz(1 + 2 sin el)/3, E/π = 7Lz/9.
  // At the horizon and 23° elevation this gives 0.44 and 0.76 times the deck term.
  if (deckK == 1.0) {
    let deck = ${upLight};
    mistC = deck * 0.44; airC = deck * vec3f(0.7, 0.76, 0.85);
  } else {
    let up = max(ray.y, 0.0) * 0.4;
    let hdir = normalize(vec3f(ray.x, up + 0.012, ray.z));
    let bdir = normalize(vec3f(ray.x, up + 0.42, ray.z));
    mistC = skyRad(hdir); airC = skyRad(bdir);
    if (deckK > 0.0) {
      let deck = ${upLight};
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
function waterTrains(focus) {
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
    let grp = 0.3 + 1.5 * ${sel}${grp};
    let st = ${num(0.92 * coeff)} * grp * (${num(a0)} + ${num(1 - a0)} * gust);
    let ph = dot(d, xw) * ${num(k)} - ${num(omega)} * t + ${num(i * 1.9)} + phase[${i % 4}] * ${num(i < 4 ? 1 : -0.7)};
    let cycles = vec2f(dot(d, dx), dot(d, dy)) * ${num(1 / lam)};
    let res = 1.0 - smoothstep(0.0625, 0.25, dot(cycles, cycles));
    ${focus ? `let curvature = -st * sin(ph) * res * ${num(k)} / (1.0 + ${num(k * k * 0.0121)} * depth * depth);
    hessian += vec3f(d.x * d, d.y * d.y) * curvature;` : `sl += d * (st * cos(ph) * res);
    let along = dot(az, d);
    variance += vec2f(1.0, along * along) * (st * st * 0.5 * (1.0 - res * res));`}
  }
`;
    lam *= 0.61;
  }
  return out;
}
const WATER_LOG = {
  gust1: Math.log2(1500).toFixed(9), gust2: Math.log2(420).toFixed(9),
  m1: Math.log2(131).toFixed(9), m2: Math.log2(57).toFixed(9),
  chop: Math.log2(18.9).toFixed(9), rip: Math.log2(6.144).toFixed(9),
};

const WAVE_FIELD = /* wgsl */`
  let t = ff.time; let w = view.wind.xy;
  // Warp the wave trains and vary their amplitude over broad, footprint-filtered patches.
  // This keeps unresolved slope variance stable and avoids marbling in the crests.
  let m1 = textureSampleLevel(noiseTex, rep, xz / 131.0 - w * t * 0.003, max(5.0, fl - ${WATER_LOG.m1}));
  let m2 = textureSampleLevel(noiseTex, rep, xz.yx / 57.0 - w.yx * t * 0.005 + vec2f(0.17, 0.55), max(4.5, fl - ${WATER_LOG.m2}));
  // Short waves lose phase coherence over a few metres. Advect a separate packet field under the
  // long swell so that the same rolls don't carry all the way across the lake in parallel.
  let m3 = textureSampleLevel(noiseTex, rep, xz / 18.9 - w * t * 0.028, max(3.0, fl - ${WATER_LOG.chop}));
  let packet = m3.raga + m3.grar * vec4f(0.3, 0.28, 0.65, -0.91) - vec4f(0.63, 0.81, 0.78, 0.3);
  let xw = xz + (m1.ra - 0.5) * 4.3 + (m2.ar - 0.5) * 1.9;
  let phase = packet * 9.6 + (m1.raga + m2.grar - vec4f(1.0)) * 4.1;
  // Rotate the precomputed wave directions into the local wind.
  let wl = length(w);
  let invWl = 1.0 / max(wl, 1e-8);
  let cw = select(1.0, w.x * invWl, wl > 1e-8);
  let sw = select(0.0, w.y * invWl, wl > 1e-8);
`;

// A finite source in half-vector space. xy are squared offsets of the
// half vector from the normal and of the source from the mirror ray.
// zw are the squared radii of the linearised footprint on the tangent plane.
const WGSL_DISK = /* wgsl */`
fn diskShape(N: vec3f, hv: vec3f, nv: f32, r2: f32) -> vec4f {
  let vh2 = max(dot(hv, hv) * 0.25, 1e-8);
  let side = cross(N, hv);
  let mirror = nv * N - 0.5 * hv;
  return vec4f(dot(side, side) * (0.25 / vh2), dot(mirror, mirror), 0.25 * r2, 0.25 * r2 / vh2);
}
// The projected circular emitter stretches perpendicular to the view
// plane by 1 / V.H in half-vector space. Match that ellipse's centre
// and radial falloff with a disk, then integrate GGX over that disk.
// K is the geometric mean of the squared widths. Rationalising
// (1-q/t)/(2 pi R²) keeps the point-light limit and the tails finite.
fn diskLobe(shape: vec4f, alpha: f32) -> f32 {
  let shift = shape.xy; let width = shape.zw;
  let A = sq(alpha);
  let B = (1.0 - A) * width;
  if (B.y < 0.006 * (A + shift.x)) { return (1.0 / PI) * A / sq(A + (1.0 - A) * shift.x); }
  let K2 = (A + B.x) * (A + B.y);
  let invK = inverseSqrt(K2);
  let s = (1.0 - A) * dot(vec2f(A, B.y), shift) * invK;
  let x = s - K2 * invK;
  let t = sqrt(x * x + 4.0 * A * s);
  return (2.0 / PI) * A / (t * (max(t + x, 0.0) + 2.0 * A));
}
// Once the source covers the lobe, its mirror direction dominates the
// angle for Fresnel and foreshortening. Blend over 1/16 radian, then
// bound the reflected radiance by that of the source. Returns V.H and D·V·N.L.
fn lampImage(shape: vec4f, center: f32, nv: f32, nl: f32, radius: f32, alpha: f32) -> vec2f {
  let vh = mix(center, nv, sat(16.0 * (radius - 2.0 * alpha)));
  let disk = vec4f(shape.xyz, shape.z / max(1e-8, vh * vh));
  let reflected = diskLobe(disk, alpha) * V_Smith(nv, nl, alpha) * nl;
  return vec2f(vh, min(reflected, 1.0 / (PI * max(radius * radius, 1e-8))));
}`;

const LIGHT_FS = /* wgsl */`
${WGSL_SHARED}
${WGSL_ATMO}
${WGSL_BRDF}
${WGSL_DISK}
${WGSL_INSTRUMENTS}
${WGSL_CLOUD_U}
${WGSL_VOL_U}
${bindings({
  view: uniform('View'), gAlbedo: tex2d, gNormal: tex2d, gMaterial: tex2d, gDepth: depth2d,
  ...shadowSlots, envCube: texCube, irrCube: texCube, lin: 'sampler', skyTex: tex2d,
  au: uniform('AtmoU'), transTex: tex2d, ff: uniform('FarU'), farPyr: tex2d, farNormal: tex2d,
  horizonTex: tex2d, ...lightSlots, noiseTex: tex2d, rep: 'sampler', aoTex: tex2d,
  cu: uniform('CloudU'), cloudTex: tex2d, cloudDepth: tex2d, domeTex: tex2d,
  cloudShadowTex: tex2d,
  vu: uniform('VolU'), volTex: tex3d, ssrTex: tex2d, carU: uniform('CarU'), giTex: tex2d,
  litTex: tex2d,  // the atmosphere pass's input: lit surfaces before the lake and fog
  specVisTex: tex2d, // sky visibility along the mirror direction (1 for world rays)
  lightTable: tex2d, beamDepth: 'texture_depth_2d_array', bounceGrid: read('array<Moment>'),
  carShades: read('array<vec2f>'), fixedShadows: null,  // binding 40 supplied by carProfile.js
  around: read('array<vec4f>'), skyHaze: tex2d,
})}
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

// Half-res taps sit on the even full-resolution pixels. A component of
// the bilinear fraction is always either zero or one half, so every
// surviving tap has the same spatial weight. Only AO uses bent normals.
fn ssaoAt(p: vec2i, z: f32, withBent: bool) -> vec4f {
  // At the four texels' shared corner .wzxy gives row order. The
  // default clamp sampler repeats the final sample on odd image sizes.
  let uv = vec2f(p / 2 + 1) / vec2f(textureDimensions(aoTex));
  let parity = vec2f(p & vec2i(1));
  let activeTaps = vec4f(1.0, parity, parity.x * parity.y);
  let ao = textureGather(0, aoTex, lin, uv).wzxy;
  let oz = textureGather(1, aoTex, lin, uv).wzxy;
  let w = activeTaps / (0.01 * z + abs(oz - z) * 14.0);
  var bent = vec3f(0.0);
  if (withBent) {
    let bx = textureGather(2, aoTex, lin, uv).wzxy;
    let by = textureGather(3, aoTex, lin, uv).wzxy;
    for (var i = 0; i < 4; i++) { bent += octDecode(vec2f(bx[i], by[i])) * w[i]; }
    bent = normalize(bent + vec3f(0.0, 1e-5 * dot(activeTaps, vec4f(1.0)), 0.0));
  }
  return vec4f(bent, dot(w, ao) / max(dot(w, vec4f(1.0)), 1e-6));
}
// Diffuse light and reflected sky visibility share one bilateral gather
// and one exponential per tap. Only diffuse light needs the normal
// rejection at creases. alpha: 2 = probes, 1 = traced, 0 = analytic.
struct Bounce { light: vec4f, visibility: f32 }
fn groundBounce(p: vec2i, z: f32, N: vec3f, env: bool) -> Bounce {
  let full = vec2i(view.size.xy) - 1;
  let dim = min(vec2i(textureDimensions(giTex)) - 1, full / 2);
  let last = p & vec2i(1);
  let bw = 1.0 / f32((last.x+1)*(last.y+1));
  let invZ = 1.0 / (max(z, 0.1) * 0.06);
  let spec = env && textureDimensions(specVisTex).x > 1u;
  var sum = vec4f(0.0); var fallback = vec4f(0.0); var sky = vec2f(0.0);
  var probes = false;
  // Keep a fixed trip count across the quad. Mirrors shade a crop of
  // the allocation, so the last valid sample is view-dependent.
  for (var k = 0; k < 4; k++) {
    let tap = vec2i(k & 1, k / 2);
    if (any(tap > last)) { continue; }
    let q = min(p / 2 + tap, dim);
    let t = textureLoad(giTex, q, 0);
    let dz = exp(-abs(abs(t.a) - z) * invZ);
    if (spec) { sky += vec2f(textureLoad(specVisTex, q, 0).r, 1.0) * (bw * select(0.1, dz, t.a != 0.0)); }
    if (t.a == 0.0) { continue; }
    let nk = surfaceNormal(textureLoad(gNormal, q * 2, 0));
    let nd = sat(dot(nk, N)); let nd4 = sq(nd * nd);
    let v = vec4f(t.rgb, 1.0); let w = bw * dz;
    sum += v * (w * (nd4 * nd4)); fallback += v * w;
    probes = probes || (w > 1e-4 && t.a <= -0.001);
  }
  if (sum.a <= 1e-5) { sum = fallback; }
  if (sum.a > 1e-5) {
    let val = sum.rgb / sum.a / max(view.preExp.x, 1e-12);
    let vis = select(1.0, sky.x / max(sky.y, 1e-6), spec && probes);
    return Bounce(vec4f(val, select(1.0, 2.0, probes)), vis);
  }
  let skyUp = textureSampleLevel(irrCube, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
  let analytic = vec3f(0.11, 0.115, 0.09) * (view.sunColor.rgb * max(view.sunDir.y, 0.0) * view.sunDir.w / PI + skyUp) * sat(-N.y * 0.5 + 0.5) * 0.85;
  return Bounce(vec4f(analytic, 0.0), 1.0);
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
fn carOcclusion(p: vec3f, N: vec3f, own: i32) -> vec2f {
  var vis = 1.0; var under = 1.0;
  let bands = occludersAt(p);
  gCarMasks = bands.yzw;
  for (var mask = bands.x; mask != 0u; mask &= mask - 1u) {
    let i = i32(countTrailingZeros(mask));
    let c = carU.cars[i];
    let d = p - c.origin;
    if (dot(d, d) > 49.0) { continue; }
    if (i == own) {
      gOwnCar = i; gShadowSwept = true; gShadowSweep = c.back * carTravel(c);
      continue;
    }
    let l = d * carAxes(c);
    let level = smoothstep(0.75, 0.95, dot(N, c.up)) * (1.0 - smoothstep(0.35, 0.6, abs(l.y)));
    // Beyond the field carShade is 1 and the tyre contact term is zero.
    if (level == 1.0 && (abs(l.x) >= ${HALF_X.toFixed(1)} || abs(l.z) >= ${HALF_Z})) { continue; }
    var open = 1.0;
    if (level < 1.0) {
      let rad = vec3f(c.hx * 1.04, c.height * 0.47, c.hz * 0.98);
      let q = (l - vec3f(0.0, c.height * 0.45, 0.0)) / rad;
      let nl = normalize((N * carAxes(c)) * rad);
      open -= sphereOcc(q, nl) * 0.92;
    }
    if (level > 0.0) { open = mix(open, carShade(carModel(c), l), level); }
    vis *= open;
    let edge = length(l.xz / vec2f(c.hx, c.hz));
    under *= 1.0 - 0.85 * (1.0 - smoothstep(0.67, 1.14, edge)) * (1.0 - smoothstep(0.05, 0.3, l.y));
  }
  return vec2f(vis, under);
}
${WGSL_CAR_PROFILE}
// ---- cars in the light of the lamps: bitmask-filtered so distant/elevated surfaces test zero cars.
// dist/rd: the receiver-to-source distance and unit direction (the sunlight path is fixed, the lamp's is per pixel).
fn carMaskShadow(p: vec3f, mask0: u32, height: f32, range2: f32, dist: f32, rd: vec3f, prmW: f32) -> f32 {
  var vis = 1.0;
  for (var mask = mask0; mask != 0u; mask &= mask - 1u) {
    let c = carU.cars[countTrailingZeros(mask)];
    let dp = p - c.origin;
    if (dp.y >= height || dot(dp, dp) >= range2) { continue; }
    let h = carHalfSize(c);
    let bound = length(h) + 0.3;
    let oc = c.origin + c.up * h.y - p;
    let t = dot(oc, rd);
    if (t <= -bound || t >= dist + bound || dot(oc, oc) - t * t > bound * bound) { continue; }
    let a = -oc * carAxes(c);
    if (abs(a.x) < h.x + 0.05 && a.y > 0.07 - h.y && abs(a.z) < h.z + 0.05) { continue; }
    let b = rd * carAxes(c);
    if (all(abs(a + b * dist) < h + 0.3)) { continue; }
    let hit = carProfile(a + vec3f(0.0, h.y, 0.0), b, dist, vec3f(c.hx, c.height, c.hz));
    let w = clamp(prmW * hit.y / (max(dist - hit.y, 0.5) * c.hx), 0.07, 0.45);
    vis *= smoothstep(1.0 - w, 1.0 + 0.5 * w, sqrt(hit.x));
    if (vis < 0.004) { return 0.0; }
  }
  return vis;
}
// How far along the sun's ray from p, a point off every car, the last car's box ends (0: it meets none). The boxes are
// taken a hand's breadth over: a penumbra reaches past the box's own shadow.
fn carsAcross(p: vec3f, L: vec3f) -> f32 {
  var end = 0.0;
  for (var mask = gCarMasks.z; mask != 0u; mask &= mask - 1u) {
    let c = carU.cars[countTrailingZeros(mask)];
    let h = carHalfSize(c);
    let oc = p - c.origin - c.up * h.y;
    let t = dot(oc, L);
    let bound = h + 0.12;
    if (dot(oc, oc) - t*t > dot(bound, bound) + 0.03) { continue; }
    let a = oc * carAxes(c); let d = L * carAxes(c);
    if (abs(a.x) < h.x + 0.05 && a.y > 0.07 - h.y && abs(a.z) < h.z + 0.05) { continue; }
    let b = select(vec3f(1e-5), d, abs(d) > vec3f(1e-5));
    let inv = 1.0 / b; let k = bound * abs(inv); let n = a * inv;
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
// The sun disc drawn below has this projected solid angle.
const SUN_AREA = 1.037e-4;
// Lacquer alpha squared: lacquer's own waviness (wider than the sun's disc) and the panel's curvature across a pixel, as
// common.js specAA does for the layer below, so that far away a glint dims instead of flickering. The flatter side of
// each axis counts, which leaves out the edge of a panel. (Stays under the 0.16 that marks a road's layer.)
fn coatAlpha2(pix: vec2i, N: vec3f) -> f32 {
  let last = vec2i(view.size.xy) - 1;
  let l = surfaceNormal(textureLoad(gNormal, clamp(pix - vec2i(1, 0), vec2i(0), last), 0)) - N;
  let r = surfaceNormal(textureLoad(gNormal, clamp(pix + vec2i(1, 0), vec2i(0), last), 0)) - N;
  let u = surfaceNormal(textureLoad(gNormal, clamp(pix - vec2i(0, 1), vec2i(0), last), 0)) - N;
  let d = surfaceNormal(textureLoad(gNormal, clamp(pix + vec2i(0, 1), vec2i(0), last), 0)) - N;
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
// How much of this pixel's base layer lies under lacquer. Light bends on its way in, so however flat it arrives it never
// meets the base flatter than 42 degrees: without this, every panel seen along its length wore a pale veil, the base's own
// grazing mirror, over its colour.
var<private> gSunk = 0.0;
fn underLacquer(c: f32) -> f32 { return mix(c, sqrt(1.0 - (1.0 - c * c) / 2.25), gSunk); }
fn evalLamp(l: Light, index: i32, p: vec3f, N: vec3f, Vv: vec3f, diffC: vec3f, f0: vec3f, nv: f32, wrap: f32, layer: vec2f, aBase: f32, aggK: vec2f, reflector: bool) -> vec3f {
  let delta = l.pos.xyz - p;
  let d2 = dot(delta, delta);
  let r2 = l.pos.w * l.pos.w;
  if (d2 >= r2 || d2 < 1e-8) { return vec3f(0.0); }
  let invD = inverseSqrt(d2);
  let Ld = delta * invD;
  let nl = dot(N, Ld);
  let radius = min(0.5, l.prm.w * invD);
  if (nl <= -max(wrap, radius)) { return vec3f(0.0); }
  let E = lightIrradianceDir(index, l, Ld, d2, r2, 0.3);
  if (all(E <= vec3f(0.0))) { return vec3f(0.0); }
  let cosine = max(0.0, nl) + 0.25 * sq(max(radius - abs(nl), 0.0)) / max(radius, 0.0001);
  var diff = cosine;
  if (wrap != 0.0) { diff = max(cosine, sat((nl + wrap) / (1.0 + wrap))); }
  if (cosine <= 0.0) { return diffC * (diff / PI) * E; }
  let hv = Ld + Vv;
  let center = sat(0.5 * length(hv));
  let shape = diskShape(N, hv, nv, radius * radius);
  let base = lampImage(shape, center, nv, cosine, radius, aBase);
  let F = F_Schlick(f0, underLacquer(base.x));
  var diffReturn = 1.0;
  if (reflector && l.color.w > 1.5) {
    // C4 sheeting, 49 CFR 571.108 Table XVI-c. Fit the return at
    // 0.2° and 0.5°. A nearby lens broadens it at constant energy.
    let deltaDir = Vv - Ld;
    let spread = 1.0 + 18044.0 * radius * radius;
    let front = smoothstep(0.59, 0.9, cosine);
    diffReturn += 823.0 * front * spread / sq(spread + 18044.0 * dot(deltaDir, deltaDir));
  } else if (layer.y >= 0.16) {
    let back = sat((dot(Vv, Ld) - nv * cosine) / max(0.1, max(cosine, nv)));
    diffReturn = 1.0 + back * aggK.x - aggK.y;
  }
  var brdf = diffC * (vec3f(1.0) - F) * (diff * diffReturn / PI)
           + F * (base.y * min(1.0 + layer.x, 1.0));
  if (layer.x != 0.0) {
    let coat = lampImage(shape, center, nv, cosine, radius, layer.y);
    let Fc = abs(layer.x) * F_Schlick1(0.04, coat.x);
    let through = select(select(coatPass(cosine, nv, layer.x), 1.0 - Fc, layer.y >= 0.16), 1.0, layer.x < 0.0);
    brdf = brdf * through + vec3f(Fc * coat.y);
  }
  return brdf * E;
}
${BODY_LIGHT}
// Test the receiving car against its own mesh, then use lamp sectors for other vehicles.
fn carShadowed(e: vec3f, l: Light, p: vec3f, id: u32, fixed: bool) -> vec3f {
  let beam = l.color.w > 1.5;
  let cm = select(gCarMasks.x, gCarMasks.y, beam);
  if (max(e.r, max(e.g, e.b)) * view.preExp.x <= 0.0004) { return e; }
  var lit = e;
  if (gOwnCar >= 0 && (fixed || !beam)) {
    lit *= bodyOpen(l.pos.xyz - p);
    if (all(lit == vec3f(0.0))) { return lit; }
  }
  if (cm == 0u) { return lit; }
  var casters: u32;
  if (fixed) { casters = fixedCasters(id, p.xz - l.pos.xz); } else { casters = shadowCasters(i32(id), p.xz - l.pos.xz); }
  return lit * lampShadowMask(l, p, cm & casters, select(3.5, 6.0, beam), select(484.0, 3025.0, beam));
}
fn localLightsShadowed(p: vec3f, N: vec3f, Vv: vec3f, diffC: vec3f, f0: vec3f, rough: f32, nv: f32, wrap: f32, layer: vec2f, under: f32, cb: vec2u, moving: u32, staticVis: f32, reflector: bool) -> vec3f {
  var sum = vec3f(0.0);
  if (gOwnCar >= 0) { prepareBody(p, N); }
  let aBase = max(0.094 * 0.094, rough * rough);
  var aggK = vec2f(0.0);
  if (layer.y >= 0.16) {
    let sigma2 = sq(0.88 * rough * rough);
    aggK = vec2f(0.45 * sigma2 / (sigma2 + 0.09), 0.5 * sigma2 / (sigma2 + 0.33));
  }
  for (var slots = cb.y; slots != 0u; slots &= slots - 1u) {
    let id = firstLamp(cb.x, slots);
    let l = staticLights[id];
    let lv = staticLampLevel(id);
    if (lv == 0.0) { continue; }
    sum += carShadowed(evalLamp(l, -1, p, N, Vv, diffC, f0, nv, wrap, layer, aBase, aggK, false) * lv * under, l, p, id, true);
  }
  sum *= staticVis;
  let projN = i32(lightU.head2.w);
  for (var candidates = moving; candidates != 0u; candidates &= candidates - 1u) {
    let i = i32(countTrailingZeros(candidates));
    let l = lightU.dyn[i];
    // Even dim beams add up inside a cockpit. Reject the receiving
    // body's shadow before evaluating the beam or applying the cutoff.
    var open = 1.0;
    if (gOwnCar >= 0 && i >= projN && l.color.w > 1.5) {
      let delta = l.pos.xyz - p;
      let d2 = dot(delta, delta);
      if (d2 < 1e-8 || d2 >= l.pos.w * l.pos.w || (wrap == 0.0 && dot(delta, N) < -l.prm.w - 0.0001)) { continue; }
      open = bodyOpen(delta);
      if (open == 0.0) { continue; }
    }
    let e = open * evalLamp(l, i, p, N, Vv, diffC, f0, nv, wrap, layer, aBase, aggK, reflector);
    if (i < projN) {
      if (max(e.r, max(e.g, e.b)) * view.preExp.x <= 0.0004) { sum += e; } else { sum += e * beamVisibility(i, p, N, true); }
      continue;
    }
    sum += carShadowed(e * under, l, p, u32(i), false);
  }
  return sum;
}
${WGSL_SURROUNDINGS}
// Flakes see local reflections where the panel is open, traced diffuse light (gb, E/π) elsewhere.
// Steer the lobe into the visible sky cone (ao). Alpha zero means the surroundings map is unavailable.
fn flakeLight(p: vec3f, N: vec3f, R: vec3f, nv: f32, rough: f32, gb: vec3f, ao: vec4f) -> vec4f {
  let car = u32(gOwnCar);
  let origin = carU.cars[car].origin; let up = carU.cars[car].up;
  // (no light arrives from below the panel: at a glancing angle the lobe that is left leans away from it)
  let lobe = normalize(R + N * max(2.0 * rough * rough - dot(R, N), 0.0));
  let s = aroundLobe(car, aroundFrom(p, lobe, origin, up));
  if (s.a < 0.5) { return vec4f(0.0); }
  let open = sat(luma(gb) / max(luma(aroundLight(car, aroundFrom(p, N, origin, up))), 1e-6));
  let free = sat(1.0 + 1.2 * (dot(lobe, ao.xyz) - sqrt(1.0 - ao.w)));
  return vec4f(mix(gb, s.rgb, open * free * specOcclusion(nv, ao.w, rough)), 1.0);
}
// Reflected radiance is premultiplied by confidence. A moving hit adds 2 to alpha.
// Lacquer is always full size. The remaining pixels use one or two samples per axis
// at half size, with equal bilinear weights because the rays lie on even pixels.
var<private> gSsrDyn: f32 = 0.0;
fn ssrAt(pix: vec2i, depth: f32, N: vec3f, rough: f32, coated: bool) -> vec4f {
  let rs = i32(view.misc2.y);
  if (view.pad.z > 0.5 || rs < 1) { return vec4f(0.0); }
  let scale = vec4f(vec3f(1.0 / max(view.preExp.x, 1e-12)), 1.0);
  if (coated || rs == 1) {
    var t = textureLoad(ssrTex, pix, 0);
    gSsrDyn = select(step(1.5, t.a), 0.0, coated);
    t.a = max(t.a - 2.0 * gSsrDyn, 0.0);
    return t * scale;
  }
  let base = pix >> vec2u(1u);
  let last = vec2i(textureDimensions(ssrTex, 1)) - 1;
  let mask = pix & vec2i(1);
  let n = (1 + mask.x) * (1 + mask.y);
  var sum = vec4f(0.0); var wsum = 0.0; var dsum = 0.0;
  var fb = vec4f(0.0); var fbW = 0.0;
  for (var k = 0; k < 4; k++) {
    let o = vec2i(k & 1, k >> 1);
    if (any(o > mask)) { continue; }
    let q = min(base + o, last);
    var t = textureLoad(ssrTex, q, 1);
    if (t.a < 0.0) { continue; }   // Lacquer marker from resolve in ssr.js
    let p = q * 2;
    let fl = step(1.5, t.a);
    t.a = max(t.a - 2.0 * fl, 0.0);
    let dq = max(textureLoad(gDepth, p, 0), 1e-7);
    let nr = textureLoad(gNormal, p, 0);
    let dw = dq / (0.01 * dq + abs(depth - dq) * 30.0);
    let nd = sat(dot(surfaceNormal(nr), N)); let nd2 = nd * nd;
    let nw = nd2 * nd2 * nd2;
    let rw = 1.0 / (0.08 + abs(nr.z - rough) * 4.0);
    let wt = dw * nw * rw;
    sum += t * wt; wsum += wt; dsum += fl * wt;
    fb += t * dw; fbW += dw;
  }
  if (wsum > 1e-5 * f32(n)) { gSsrDyn = dsum / wsum; return (sum / wsum) * scale; }
  return (fb / max(fbW, 1e-6 * f32(n))) * scale;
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
    if (wy >= ff.lake) { continue; }
    var t = textureLoad(ssrTex, q, lod);
    t.a = max(t.a - 2.0 * step(1.5, t.a), 0.0);
    let bw = mix(1.0 - w.x, w.x, f32(i)) * mix(1.0 - w.y, w.y, f32(j));
    sum += t * bw; wsum += bw;
  } }
  let out = sum / max(wsum, 1e-6);
  return vec4f(out.rgb / max(view.preExp.x, 1e-12), out.a);
}
// Aerial perspective, valley mist and water use the same zenith irradiance. Sample
// once per triangle vertex to leave the 16th fragment texture for integrated haze.
struct AirVertex { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) up: vec3f }
@vertex fn vs_air(@builtin(vertex_index) i: u32) -> AirVertex {
  let v = fullscreenVertex(i);
  return AirVertex(v.pos, v.uv, textureSampleLevel(irrCube, lin, vec3f(0, 1, 0), 0.0).rgb);
}
var<private> fogUp: vec3f;
${wgslFog('fogUp', 'cu.extra.z')}
${WGSL_FOG_VALLEY}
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
      if (surfaceModel(textureLoad(gMaterial, sq, 0)) == ${MODEL.GRASS}) { continue; }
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

${WGSL_RAIN_RINGS}
// Drifting gust patches follow Dorman & Mollo-Christensen (1973), “Observation of the structure on
// moving gust patterns over a water surface”. Sample only broad octaves to avoid speckling at altitude.
// The travelling waves carry smaller ripples. Subpixel slopes broaden glitter and change the grazing
// response. foot is metres per pixel and fl = log2(max(foot, 1e-3) * 1024) also sets ripple LOD.
fn waterGust(xz: vec2f, fl: f32) -> f32 {
  let t = view.wind.w; let w = view.wind.xy;
  let g = textureSampleLevel(noiseTex, rep, xz / 1500.0 - w * t * 0.0017, max(4.0, fl - ${WATER_LOG.gust1})).r * 0.65
        + textureSampleLevel(noiseTex, rep, xz / 420.0 - w * t * 0.006 + vec2f(0.41, 0.13), max(3.5, fl - ${WATER_LOG.gust2})).r * 0.35;
  return mix(smoothstep(0.32, 0.68, g), 1.0, 0.45 * view.misc.z);
}
// xy = resolved slope. zw = total and view-direction variance of the unresolved slopes (Bruneton et al., eq. 25).
// Filter each train along its wave vector. At grazing incidence a pixel can
// span many full waves along one bearing and only part of a crest across it.
fn waterSlope(xz: vec2f, dx: vec2f, dy: vec2f, foot: f32, fl: f32, gust: f32) -> vec4f {
${WAVE_FIELD}  let horiz = xz - view.camPos.xz;
  let az = horiz * inverseSqrt(max(1e-8, dot(horiz, horiz)));
  var sl = vec2f(0.0); var variance = vec2f(0.0);
${waterTrains(false)}  // capillary ripples: two drifting noise layers read as a slope field
  let lod = max(0.0, fl - ${WATER_LOG.rip});
  let rk = sat(1.0 - (lod - 2.0) / 5.0);
  let ra = 0.085 * mix(0.03, 1.0, gust);
  if (rk > 0.0) {
    let r1 = textureSampleLevel(noiseTex, rep, xz / 6.1 - w * t * 0.05, lod).rb - 0.5;
    let r2 = textureSampleLevel(noiseTex, rep, xz.yx / 2.3 - w.yx * t * 0.08 + vec2f(0.37, 0.61), lod + 1.4).rb - 0.5;
    sl += (r1 * 2.6 + r2 * 2.0) * ra * rk;
  }
  let fine = 1.0 - smoothstep(0.2, 2.3, foot);
  let chop = 0.26 * mix(0.12, 1.0, gust);
  sl += packet.xy * (fine * chop);
  let lost = ra * ra * 0.5 * (1.0 - rk * rk) + 0.032 * chop * chop * (1.0 - fine * fine);
  variance += vec2f(1.0, 0.5) * lost;
  // The dispersion relation sets wave speed. Wind pumps energy into
  // the slopes. Falling drops also roughen the sheltered water.
  sl *= view.wind.z;
  variance *= view.wind.z * view.wind.z;
  if (view.misc.z > 0.0) {
    sl += view.misc.z * rainRings(xz, foot, 1.0, dx, dy);
    let dr = 0.00075 * view.misc.z * smoothstep(0.003, 0.025, foot);
    variance += vec2f(1.0, 0.5) * dr;
  }
  return vec4f(sl, variance);
}
// Small-slope refraction shifts the sun footprint in proportion to slope. Use its 2×2 Jacobian
// determinant to focus the beam and attenuate fine structure with depth.
fn bedFocus(xz: vec2f, dx: vec2f, dy: vec2f, fl: f32, depth: f32, gain: f32) -> f32 {
  let gust = waterGust(xz, fl);
${WAVE_FIELD}  var hessian = vec3f(0.0);
${waterTrains(true)}  let j = vec3f(1.0, 0.0, 1.0) + hessian * (depth * gain * view.wind.z);
  let area = j.x * j.z - j.y * j.y;
  // Limit contrast near a focus, where the finite solar disc matters.
  return clamp((1.0 - area) / max(area, 0.7), -0.55, 0.85);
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
// Intersect the refracted ray with the visible bed. One secant correction
// suffices on a bank. Reject land and sky at both taps and fade at screen edges.
fn refractedBed(pw: vec3f, T: vec3f, bed: vec3f, depth: f32) -> vec4f {
  let fallback = vec4f(bed, depth);
  if (depth < 0.001 || depth > 35.0 || T.y >= -0.2) { return fallback; }
  let eye = view.camPos.y - ff.lake;
  var h = depth;
  var weight = 1.0;
  var q = vec2i(0);
  for (var i = 0; i < 2; i++) {
    let clip = view.viewProj * vec4f(pw - T * (h / T.y), 1.0);
    let pt = ndcToUv(clip.xy / max(0.001, clip.w)) * view.size.xy;
    let edge = min(pt, view.size.xy - pt);
    if (clip.w <= 0.0 || any(edge <= vec2f(0.0))) { return fallback; }
    q = vec2i(pt);
    let z = textureLoad(gDepth, q, 0);
    let bottom = (eye + h) * view.camRight.w / max(1e-8, z * clip.w) - eye;
    if (z <= 0.0 || bottom <= 0.0) { return fallback; }
    weight = min(weight, sat(min(edge.x, edge.y) * 0.12) * sat(bottom * 12.0));
    if (i == 0) { h = depth / clamp(2.0 - bottom / depth, 0.5, 4.0); }
    else { weight *= 1.0 - smoothstep(0.15, 0.6, abs(bottom - h) / (h + 0.25)); h = bottom; }
  }
  let color = textureLoad(litTex, q, 0).rgb / view.preExp.x;
  return mix(fallback, vec4f(color, h), weight);
}

// bed: lit lake floor seen at this pixel; tw: distance to the surface; depthW: path below it; frag: this pixel
fn water(bed: vec3f, ray: vec3f, tw: f32, depthW: f32, L: vec3f, noise: f32, frag: vec2f) -> vec3f {
  let pw = view.camPos.xyz + ray * tw;
  // Differentiate cam + ray * (level - cam.y) / ray.y on the water plane.
  let across = tw * dot(ray, view.camFwd.xyz) * (view.misc.y * 2.0 * view.size.w);
  let slope = ray.xz / ray.y;
  let dx = across * (view.camRight.xz - slope * view.camRight.y);
  let dy = across * (view.camUp.xz - slope * view.camUp.y);
  let foot = sqrt(abs(dx.x * dy.y - dx.y * dy.x));   // geometric mean for the isotropic noise
  let fl = log2(max(foot, 1e-3) * 1024.0);
  let gust = waterGust(pw.xz, fl);
  let ws = waterSlope(pw.xz, dx, dy, foot, fl, gust);
  let Nw = normalize(vec3f(-ws.x, 1.0, -ws.y));
  let sig = sqrt(ws.w);
  let Vw = -ray;
  let nvw = clamp(dot(Nw, Vw), 0.001, 1.0);
  // mean Fresnel reflectance over the unresolved slopes (after Bruneton et al. 2010)
  let F = 0.02 + 0.98 * pow(1.0 - nvw, 5.0 * exp(-2.69 * sig)) / (1.0 + 22.7 * (sig * sqrt(sig)));
  // Lee et al., “Hyperspectral remote sensing for shallow waters”, Applied Optics 37–38 (1998–99).
  // Beer–Lambert attenuation along the refracted sun and view paths weights the bed return and
  // water-column backscatter separately. Apply surface transmission and the refractive index correction once.
  // Pure water absorption at 650/550/450 nm follows Pope & Fry (1997), backscatter follows Morel (1974).
  // Add dissolved matter (0.03/m at 440 nm, slope 0.015/nm), particle absorption 0.03/m and mineral
  // backscatter 0.008/m. Kd(green) ≈ 0.1/m gives a Secchi depth of 17 m (Poole & Atkins, 1929).
  var sunW = vec3f(0.0);
  if (cu.extra.z != 1.0 || pw.y >= cu.layer.y) { sunW = sunAtAlt(pw.y); }
  var vis = 0.0;
  if (hasSun(sunW, view.pad.y)) { vis = sunVisibility(pw, vec3f(0.0, 1.0, 0.0), L, noise) * cloudShadow(pw); }
  let T = refract(ray, Nw, 0.75);
  let head = depthW * -ray.y;
  let hit = refractedBed(pw, T, bed, head);
  let dv = hit.a;
  let cosT = max(0.3, -T.y);
  let cosS = sqrt(1.0 - (1.0 - L.y * L.y) / 1.77);                          // and the sun
  let aW = vec3f(0.37, 0.092, 0.08);
  let bbW = vec3f(0.0071, 0.0089, 0.0122);
  let kW = aW + bbW;
  let uW = bbW / kW;
  let rDeep = (0.084 + 0.17 * uW) * uW;
  let Kd = kW / max(cosS, 0.3);
  let Kc = 1.03 * sqrt(1.0 + 2.4 * uW) * kW / cosT;
  let Kb = 1.04 * sqrt(1.0 + 5.4 * uW) * kW / cosT;
  let up = fogUp;
  let Ed = (up * PI + sunW * vis * max(L.y, 0.0)) * 0.97;                   // irradiance just under the surface
  let leave = 0.52 / (1.0 - 1.7 * rDeep);
  var bottom = hit.rgb;
  let beam = vis * sunW.y * max(L.y, 0.0) / max(Ed.y, 0.001);
  if (beam > 0.02 && dv < 9.0 && foot < 0.55 && T.y < -0.2) {
    let entry = pw.xz + (T.xz / -T.y + 0.75 * L.xz / cosS) * dv;
    let focus = bedFocus(entry, dx, dy, fl, dv, 1.0 - 0.75 * L.y / cosS);
    bottom *= 1.0 + focus * beam * (1.0 - smoothstep(3.0, 9.0, dv)) * (1.0 - smoothstep(0.16, 0.55, foot));
  }
  let under = (Ed * rDeep * (1.0 - exp(-(Kd + Kc) * dv)) + bottom * exp(-(Kd + Kb) * dv)) * leave;
  // ---- reflection. Unresolved facets seen at a grazing angle are the ones leaning toward the eye: they mirror
  // sky from higher up than the flat surface would.
  let mirror = reflect(ray, Nw);
  var R = mirror;
  R.y += sig * 1.3;
  if (R.y < 0.015) { R.y = 0.03 - R.y; }
  var tr = vec4f(0.0);
  // what stands by the water (trees, stands, cars, the mountains as drawn): the reflection pass traced a ray from
  // the level surface at every pixel of the lake; the waves shift where that mirror image is read. Rough water
  // far out keeps the analytic sky, which knows about the facets leaning toward the eye.
  let trK = sat(1.4 - sig * 6.0);
  if (trK > 0.0) {
    // Reproject through the horizontal mirror in which SSR traced the scene. A tilted facet shifts
    // reflections differently along and across the view, including as the car banks and the lens zooms.
    let direction = mirror * vec3f(1.0, -1.0, 1.0);
    let dir = direction / max(0.01, dot(direction, view.camFwd.xyz));
    let ndc = vec2f(dot(dir, view.camRight.xyz), dot(dir, view.camUp.xyz)) / view.misc.xy;
    let delta = (ndc + view.jitter.xy - uvToNdc(frag * view.size.zw)) * vec2f(0.5, -0.5);
    let sampleAt = frag + delta * view.size.xy / (1.0 + 7.0 * length(delta));
    let edge = min(sampleAt, view.size.xy - sampleAt);
    tr = lakeSsrAt(sampleAt) * (trK * sat(min(edge.x, edge.y) * 0.1));
  }
  // A confident reflected ray already contains the distant terrain.
  var refl = tr.rgb;
  if (tr.a < 1.0) { refl += (1.0 - tr.a) * lakeReflection(pw, normalize(R), L, up); }
  // ---- sun glitter: GGX over the slope distribution
  let aw = clamp(1.41 * sqrt(ws.z), 0.03, 0.5);
  let hvw = L + Vw;
  let shape = diskShape(Nw, hvw, nvw, SUN_AREA / PI);
  let nl = sat(dot(Nw, L));
  let spec = min(diskLobe(shape, aw) * V_Smith(nvw, max(nl, 1e-3), aw), 120.0) * F_Schlick1(0.02, sat(length(hvw) * 0.5)) * nl;
  // the waterline: a film of water over the wet shore, not a cut edge
  return mix(bed, mix(under, refl, F) + sunW * vis * spec, smoothstep(0.0, 0.065, head));
}

// Moving reflections violate surface motion vectors. Weight FSR's composition mask by their share
// of pixel radiance, preserving history on face-on lacquer while rejecting it on bright wet asphalt.
// See AMD FidelityFX FSR 3.1, ffxFsr3UpscalerContextGenerateReactiveMask.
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
  let base = textureLoad(gAlbedo, pix, 0);
  let nr = textureLoad(gNormal, pix, 0);
  var mat = textureLoad(gMaterial, pix, 0);
  let fine = select(1.0 - mat.a, 1.0, mat.r >= 0.25);
  mat.a = select(0.0, mat.a, mat.r >= 0.25 && mat.r < 0.5);
  let N = surfaceNormal(nr);
  // G-buffer roughness (nr.z) already includes packG's Tokuyoshi-Kaplanyan specAA; avoid doubling it.
  let r0 = max(nr.z, 0.04);
  let rough = r0; let metal = metalness(base.a);
  let model = surfaceModel(mat);
  let param = mat.g;
  // Emissive LIT with a nonzero change channel is a powered display. Its glass
  // reflects the scene independently of the pixel the driver sees underneath.
  let lcd = model == ${MODEL.LIT} && mat.a > 0.002 && param > 0.02 && param < 0.45;
  let albedo = select(base.rgb, vec3f(0.007), lcd);
  let viewZ = view.camRight.w / depth;
  // Submerged silt and stones receive light through the interface. Trace
  // the sun out through it, with the projected area conserved by Snell's law.
  // water() accounts for attenuation on both paths through the medium.
  let dist = viewZ * length(rayU);
  let p = view.camPos.xyz + ray * dist;
  if (p.y < ff.lake && ray.y < -0.0005 && view.camPos.y > ff.lake) {
    let zenith = vec3f(0.0, 1.0, 0.0);
    var light = textureSampleLevel(irrCube, lin, zenith, 0.0).rgb;
    if (L.y > 0.0 && (cu.extra.z != 1.0 || ff.lake >= cu.layer.y)) {
      let sun = sunAtAlt(ff.lake);
      if (hasSun(sun, view.pad.y)) {
        let wi = -refract(-L, zenith, 0.75);
        let entry = p + wi * ((ff.lake - p.y) / wi.y);
        let vis = sunVisibility(entry, zenith, L, ign(in.pos.xy, view.camUp.w)) * cloudShadow(entry);
        light += sun * (vis * max(dot(wi, N), 0.0) * (L.y / wi.y) / PI);
      }
    }
    return vec4f(hdr3(light * albedo * (mat.b * fine * 0.97 * view.preExp.x)), 1.0);
  }
  // Establish the receiver before testing shadows. Finish the indirect terms before
  // computing the solar BRDF so its half-vector and lobe need no registers during tracing.
  let carVis = carOcclusion(p, N, carSlot(surfaceCar(mat)));
  let Vv = -ray;

  // (blue noise: sun-shadow rotation and the contact march's offset; only needed when the sun branch runs)
  var noise = 0.0; var noiseY = 0.0;
  let nv = max(dot(N, Vv), 1e-3);
  let ndl = dot(N, L);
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

  // The GI upsampling decides whether the bent ambient-occlusion normal is read at all (the analytic fallback); on
  // the probe/traced tiers only AO's visibility is used.
  let envNeeded = rough < 0.75 || model == ${MODEL.ROAD} || model == ${MODEL.CLEARCOAT} || view.prevDt.z > 0.0;
  let indirect = groundBounce(pix, viewZ, N, envNeeded);
  let gb = indirect.light;
  let probes = gb.a > 1.5;
  let rtgi = gb.a > 0.5 && !probes;                    // (a car: gi.js)
  let fullGI = rtgi || probes;
  var aoS = vec4f(N, 1.0);
  if (view.pad.z < 0.5) { aoS = ssaoAt(pix, viewZ, !probes && (!rtgi || model == ${MODEL.CLEARCOAT})); }
  let aoP = mix(1.0, aoS.w, select(0.95, 0.22, model == ${MODEL.GRASS})) * carVis.x;
  let localAO = aoP * fine;
  let ao = mat.b * localAO;

  let R = reflect(ray, N);
  // At grazing angles the prefiltered cube can leak ground colour into a wet road. Lift the reflection
  // until the coarser GGX lobe clears the surface (about 3α in the half vector, 6α after reflection).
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
    ssr = ssrAt(pix, depth, N, traceRough, coated);
  }
  // (under lacquer, only a base about as smooth as the lacquer itself, a visor or a pane, mirrors along the same ray)
  var ssrBase = ssr;
  if (coated || (model == ${MODEL.CLEARCOAT} && gOwnCar >= 0)) { ssrBase *= 1.0 - smoothstep(0.12, 0.3, rough); }
  // Under GI a rough surface (smoothstep == 1 from 0.75) takes the probe's light alone, so neither envVis (the
  // specular sky visibility, 4 bilinear taps) nor the environment cube sample is read for it. Road polish,
  // lacquer and lightning still use envVis.
  var envVis = 1.0;
  if (fullGI && envNeeded) { envVis = sat(luma(gb.rgb) / max(luma(textureSampleLevel(irrCube, lin, N, 0.0).rgb), 1e-6)); }
  envVis = min(envVis, indirect.visibility);
  if (rtgi && envNeeded) { envVis *= carVis.x; }
  var aoSpec = select(select(ao, localAO, probes && !foliage), aoS.w * fine, rtgi);
  // (what the screen cannot see, the shade a matt material has in itself, hides the sky too: wet turf and litter would
  // otherwise wear one even grey sheen from the tips of the blades down to the ground)
  if (model == ${MODEL.LIT}) { aoSpec = min(aoSpec, mat.b * fine); }
  var env = vec3f(0.0);
  if (!fullGI) {
    env = textureSampleLevel(envCube, lin, Rr, rough * ${(PROBE_MIPS - 1).toFixed(1)}).rgb;
  } else if (rough < 0.75) {
    env = mix(textureSampleLevel(envCube, lin, Rr, rough * ${(PROBE_MIPS - 1).toFixed(1)}).rgb * envVis, gb.rgb, smoothstep(0.35, 0.75, rough));
  } else {
    env = gb.rgb;
  }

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
    gSunk = param * smoothstep(0.1, 0.25, rough);
    f0 = mix(f0, under * under, gSunk);
  }
  let diffC = albedo * (1.0 - metal);
  let returnE = envBRDF(f0, rough, underLacquer(nv));
  env *= specOcclusion(nv, aoSpec, rough) * horizon * horizon;
  if (model == ${MODEL.CLEARCOAT} && rtgi && gOwnCar >= 0 && ssrBase.a < 0.999) {
    let flakes = flakeLight(p, N, R, nv, rough, gb.rgb, aoS);
    env = mix(env, flakes.rgb, flakes.a);
  }
  var envSpec = (env * (1.0 - ssrBase.a) + ssrBase.rgb) * returnE;
  var dynRefl = ssrBase.rgb * returnE * gSsrDyn;

  // ---- ambient
  // sky from the probe (upper hemisphere), plus light bounced off the ground below
  let bounce = select(gb.rgb, vec3f(0.0), fullGI);
  var irr = vec3f(0.0);
  if (!fullGI) {
    let nb = normalize(mix(N, aoS.xyz, select(0.75, 0.2, model == ${MODEL.GRASS} || model == ${MODEL.FOLIAGE}) * (1.0 - aoS.w * 0.5)));
    irr = textureSampleLevel(irrCube, lin, nb, 0.0).rgb;
  }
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
    ambient = diffC * gb.rgb * aoMBEval(aom, fine * mix(1.0, aoS.w, 0.35)) * carVis.x;
  } else {
    // DDGI misses cars and detail below the probe spacing. Keep contact AO there.
    // Baked venue occlusion would count the same obstruction twice under traced skylight.
    ambient = diffC * gb.rgb * aoMBEval(aom, localAO);
  }
  // The same material cannot reflect its entire incident energy as both diffuse and specular.
  ambient *= 1.0 - returnE;

  // ---- direct sun (no direct light under a closed deck: sunE is zero there, skip the BRDF)
  let directOn = luma(sunE) > 0.0;
  let nl = sat(ndl);
  var sunShape: vec4f; var vh = 0.0; var F = vec3f(0.0); var spec = vec3f(0.0); var direct = vec3f(0.0);
  if (directOn) {
    let hlv = L + Vv;
    sunShape = diskShape(N, hlv, nv, SUN_AREA / PI);
    vh = sat(0.5 * length(hlv));
    F = F_Schlick(f0, underLacquer(vh));
    // (the matt ground, turf and thatch and earth, is deep in stalks and crumbs that hide its glancing reflection)
    let matt = select(1.0, 1.0 - 0.85 * smoothstep(0.84, 0.92, rough), model == ${MODEL.LIT});
    spec = F * (diskLobe(sunShape, a) * V_Smith(nv, nl, a)) * matt;
    let grain = select(1.0, roughDiffuse(dot(Vv, L), nv, nl, rough), model == ${MODEL.LIT});
    direct = (diffC / PI * (vec3f(1.0) - F) * grain + spec) * nl;
  }
  var transSun = vec3f(0.0);

  var layer = vec2f(0.0);
  if (foliage) {
    let openF = tsSun.x * cloudV;
    // What of the sun gets through the crown to this leaf (leafParam in common.js). The shadow maps know the boughs near
    // the camera; the crown's own depth shades the rest, out to the last tree that is drawn.
    let byte = floor(param * 255.0 + 0.5);
    let leaf = model == ${MODEL.FOLIAGE};
    let passes = select(param, floor(byte / 16.0) / 15.0, leaf);
    let crownSun = select(1.0, (byte % 16.0) / 15.0, leaf);
    let unmapped = smoothstep(40.0, 150.0, dist);          // (where a shadow texel spans whole boughs)
    if (directOn) {
      // thin leaves: wrapped diffuse plus light transmitted from behind
      let wrap = sat((ndl + 0.3) / 1.3);
      let bk = sat(dot(ray, L)); let bk2 = bk * bk;
      let back = sat(-ndl) * 0.9 + (bk2 * bk2 * bk2) * 0.6;
      let trans = albedo * vec3f(1.08, 1.25, 0.6) * back * passes;      // (greener than what it reflects, not redder)
      direct = diffC / PI * wrap + spec * nl * 0.5;
      // Transmit roughly a fifth per metre of spruce. Preserve opaque blockers so only foliage glows.
      var through = shadow;
      if (sunUp && view.sunDir.w > 0.5 && luma(trans) > 1e-4 && shadow < 0.98 && openF > 0.0) {
        through = max(shadow, openF * exp(-sunThickness(p, noise) * 1.6));
      }
      transSun = trans / PI * sunE * min(through, max(shadow * (1.0 - unmapped), openF * sqrt(crownSun)));
      direct *= mix(1.0, crownSun, 0.85 * unmapped);
    }
    let irrBack = textureSampleLevel(irrCube, lin, -N, 0.0).rgb;
    // Foliage transmits about as much green light as it reflects (Gates et al., Applied Optics 4, 1965): the sky behind a
    // leaf comes through it, greener than what its face returns.
    ambient = diffC * ((irr * 0.85 + irrBack * 0.5) * ao + bounce * mix(ao, 1.0, 0.5));
    if (probes) { ambient = diffC * (gb.rgb * 0.85 * aoMB + irrBack * 0.5 * ao); }
    if (leaf) { ambient += diffC * vec3f(1.08, 1.25, 0.6) * (irrBack + 0.35 * irr) * (1.1 * passes * ao * mat.b); }
    // (most of a leaf's reflection lobe sees the leaves around it, not the sky; a narrower lobe, as the water film on
    // a wet leaf gives (common.js wetSurface), is occluded less, as in the cone model of specular occlusion)
    envSpec *= mix(0.65, 0.4, smoothstep(0.2, 0.4, rough));
    dynRefl *= mix(0.65, 0.4, smoothstep(0.2, 0.4, rough));
    // Leaves pass light on to one another. Scattered light goes deeper than the beam it came from (its extinction is that of
    // absorption alone), and comes out yellower at every leaf. Where the whole tree stands in a mountain's shadow or under
    // cloud there is none.
    if (leaf && sunUp && openF > 0.0) {
      ambient += diffC / PI * vec3f(0.98, 1.06, 0.76) * sunE * (0.3 * pow(crownSun, 0.35) * mat.b * mat.b * openF * (1.0 - shadow));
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
      let spec2 = F2 * diskLobe(sunShape, ra) * V_Smith(nv, nl, ra);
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
      let image = min(diskLobe(sunShape, ca) * V_Smith(nv, nl, ca) * nl, 1.0 / SUN_AREA);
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
        if (abs(textureLoad(gDepth, q, 0) - depth) < depth * 0.03) { ns += surfaceNormal(textureLoad(gNormal, q, 0)); cnt += 1.0; }
      }
      let ml = length(ns) / cnt;
      let tv = (1.0 - ml) / max(ml, 1e-3);
      roughL = sqrt(sqrt(min(r0 * r0 * r0 * r0 + min(2.0 * tv, 0.18), 1.0)));
    }
    color += localLightsShadowed(p, N, Vv, diffC, f0, roughL, nv, select(0.0, select(0.5, 0.25, isLeaf), foliage), layer, carVis.y, cell, moving, select(1.0, param, model == ${MODEL.FLOOR}), model == ${MODEL.REFLECTOR}) * crownLamp;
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
  // Combine the LCD and shift strip over the screen's projected solid angle.
  // The mean of the linear-light dashboard is 9–10% of white. About 130 mm²
  // of LED lenses, a third of each colour, share the same dimmer and clock.
  if (carU.panel.w > 0.0 && mat.a < 0.002 && view.fog.w < 0.08) {
    let delta = carU.panel.xyz - p;
    let d2 = dot(delta, delta);
    if (d2 < 0.36) {
      let wi = delta * inverseSqrt(max(1e-6, d2));
      let area = carU.panel.w / PI;
      let projected = area * sat(dot(-wi, carU.panelNormal.xyz));
      let extent = projected / max(projected + d2, 1e-6);
      let strip = carU.panelNormal.w;
      let banks = 3.0 * shiftBar(select(strip, strip - 2.0, strip >= 2.0), view.camPos.w);
      var led = LED_GREEN * sat(banks) + LED_RED * sat(banks - 1.0) + LED_BLUE * sat(banks - 2.0);
      if (strip >= 2.0) {
        led = select(LED_GREEN * sat(banks) + LED_YELLOW * sat(banks - 1.0) + LED_RED * sat(banks - 2.0), 3.0 * LED_RED, strip > 3.5);
      }
      let screen = screenNits() * vec3f(0.081, 0.099, 0.094) + led * (shiftNits() * 0.00013 / (3.0 * carU.panel.w));
      let fade = (1.0 - smoothstep(0.14, 0.36, d2)) * (1.0 - smoothstep(-0.14, 0.08, view.fog.w));
      let facing = sat(dot(N, wi));
      let bounce = 0.08 * area / (area + d2) * smoothstep(-0.10, -0.01, dot(-delta, carU.panelNormal.xyz));
      var response = diffC * bounce;
      if (facing * extent > 0.0) {
        let hv = wi + Vv;
        let fr = F_Schlick(f0, sat(0.5 * length(hv)));
        let image = diskLobe(diskShape(N, hv, nv, extent), a) * V_Smith(nv, facing, a);
        response += diffC * (1.0 - fr) * (facing * extent) + fr * sat(PI * facing * extent * image);
      }
      color += response * screen * fade;
      if (gOwnCar >= 0) {
        // A hooded instrument lamp illuminates the driver-facing controls.
        // Anchor the axis to the car so steering, bumps and head motion
        // change incidence without making the lamp follow the camera.
        let axis = carU.panelNormal.xyz * 0.215 + carU.cars[gOwnCar].up * 0.245;
        let pivot = carU.controls.xyz - p;
        let offset = pivot + axis;
        let r2 = max(dot(offset, offset), 0.0001);
        let rayToLamp = offset * inverseSqrt(r2);
        let cone = smoothstep(0.50, 0.92, dot(rayToLamp, normalize(axis)));
        let aperture = smoothstep(-0.065, -0.004, dot(-pivot, carU.panelNormal.xyz));
        let power = min(1.5, 0.0360 / view.sunColor.w);
        let lux = power * aperture * cone * sat(dot(N, rayToLamp)) / (r2 + 0.0004);
        color += diffC * vec3f(0.84, 0.94, 1.0) * (lux * fade / PI) * mix(aoMB, vec3f(1.0), 0.6);
      }
    }
  }
  color += base.rgb * emissiveDecode(mat.a);
  if (lcd) { gNewPicture = sat((param - 0.04) / 0.36); }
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
@fragment fn fs_atmo(in: AirVertex) -> @location(0) vec4f {
  fogUp = in.up;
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
      sky += sunE * (disc / SUN_AREA) * clear * clear;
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
      fvs = textureSampleLevel(skyHaze, lin, stableUV(in.uv), 0.0);
    }
    return vec4f(hdr3(sky * (view.preExp.x * fvs.a) + fvs.rgb), 1.0);
  }
  let lit = textureLoad(litTex, pix, 0).rgb;
  var color = lit / view.preExp.x;
  let dist = view.camRight.w / depth * length(rayU);
  let p = view.camPos.xyz + ray * dist;

  var fogDist = dist;
  if (p.y < ff.lake && ray.y < -0.0005 && view.camPos.y > ff.lake) {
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
  const noShade = storageBuffer('no-car-shades', new Float32Array([1, 1]));
  const [pipeline, atmoPipeline] = await Promise.all([
    // (the second target: FSR's reactive and composition masks, and what the cars darken: renderer.js)
    fullscreenPipeline('lighting', LIGHT_FS, [{ format: HDR_FORMAT }, { format: 'rgba8unorm' }], 'fs_main'),
    fullscreenPipeline('atmosphere', LIGHT_FS, [{ format: HDR_FORMAT }], 'fs_atmo', 'vs_air'),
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
        res.vol.ubo, res.fog, res.ssr, res.carUbo, res.gi, res.lit, res.giSpec, lightTableView(), Li.projectors.depthView, Li.projectors.field, res.carShades || noShade, Li.shadowUbo, res.around, res.vol.skyView || A.skyTex,
      ];
      return { lit: entryBindGroup(pipeline, all, 'lighting'), atmo: entryBindGroup(atmoPipeline, all, 'atmosphere') };
    },
  };
}

export { wgslFog, WGSL_DISK, createLighting };
