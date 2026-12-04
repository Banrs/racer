// Deferred lighting: physically based sun + image-based sky lighting over the G-buffer, terrain-scale sun shadows
// (the valley loses the sun while the peaks still glow), local lights for dusk, the lake surface, and the sky itself.
// Output is HDR radiance in nits.
import { fullscreenPipeline, sampler, entryBindGroup } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_BRDF, WGSL_VIEW_RAY, HDR_FORMAT, MODEL } from './common.js';
import { WGSL_SHADOWS } from './shadows.js';
import { WGSL_ATMO, WGSL_DOME_UV, WGSL_SUN_AT, WGSL_SKY_RAD, PROBE_MIPS } from './atmosphere.js';
import { WGSL_CLOUD_U, WGSL_CLOUD_SHADOW } from './clouds.js';
import { WGSL_VOL_U, WGSL_VOL_APPLY } from './volumetrics.js';
import { WGSL_FAR_U, WGSL_TERRAIN_SUN, wgslFarTrace } from './farfield.js';
import { WGSL_LIGHTS_CORE, wgslLightsLoop } from './lights.js';

const MAX_CAR_OCC = 20;

// Shared aerial perspective (used by lighting.js and ssr.js; expects view, skyRad, lin, irrVar).
const wgslFog = (irrVar, deckExpr) => /* wgsl */`
fn fogLayer(y0: f32, dy: f32, dist: f32, H: f32) -> f32 {
  let k = dy / H;
  var integ = exp(-max(y0, -200.0) / H);
  if (abs(k) > 1e-3) { integ *= (1.0 - exp(-k)) / k; }
  return integ * dist;
}
// sunVis: the share of the haze along the ray that stands in sunlight rather than in cloud shadow (crepuscular rays,
// clouds.js shaftVis); it takes down the sun's part of the in-scattered light: most of the haze's toward the sun,
// where forward scattering of the sunlight dominates, less of the air's.
fn applyFog(c: vec3f, y0w: f32, ray: vec3f, dist: f32, sunVis: f32) -> vec3f {
  let y0 = y0w - view.fog.z;
  let dy = ray.y * dist;
  let Tm = exp(-view.fog.x * (fogLayer(y0, dy, dist, view.fog.y) + 1.5 * fogLayer(y0, dy, dist, 1500.0)));
  let Tr = exp(-vec3f(5.8e-6, 13.5e-6, 33.1e-6) * (2.2 * fogLayer(y0, dy, dist, 8000.0)));
  let up = max(ray.y, 0.0) * 0.4;
  let hdir = normalize(vec3f(ray.x, up + 0.012, ray.z));
  let bdir = normalize(vec3f(ray.x, up + 0.42, ray.z));
  var mistC = skyRad(hdir); var airC = skyRad(bdir);
  let deckK = ${deckExpr};
  if (deckK > 0.0) {
    let deck = textureSampleLevel(${irrVar}, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
    mistC = mix(mistC, deck * 0.9, deckK); airC = mix(airC, deck * vec3f(0.8, 0.9, 1.05), deckK);
  }
  let toward = smoothstep(0.0, 1.0, dot(ray, view.sunDir.xyz));
  let vM = mix(1.0, sunVis, 0.55 + 0.35 * toward); let vR = mix(1.0, sunVis, 0.4);
  return c * Tm * Tr + mistC * ((1.0 - Tm) * vM) + airC * (vec3f(1.0) - Tr) * (Tm * vR);
}`;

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

fn depthWeight(tz: f32, z: f32, k: f32) -> f32 { return 1.0 / (0.01 + abs(tz - z) / z * k); }

// Half-resolution ambient occlusion, upsampled with depth-aware bilinear weights. z: view depth of this pixel (m).
// xyz = bent normal (world), w = visibility.
fn ssaoAt(fragPos: vec2f, z: f32) -> vec4f {
  let f = (fragPos - 0.5) * 0.5;
  let i0 = vec2i(floor(f)); let w = fract(f);
  let dim = vec2i(textureDimensions(aoTex)) - vec2i(1);
  var sum = 0.0; var wsum = 0.0; var bent = vec3f(0.0);
  for (var j = 0; j < 2; j++) { for (var i = 0; i < 2; i++) {
    let t = textureLoad(aoTex, clamp(i0 + vec2i(i, j), vec2i(0), dim), 0);
    let bw = mix(1.0 - w.x, w.x, f32(i)) * mix(1.0 - w.y, w.y, f32(j));
    let dw = depthWeight(t.g, z, 14.0);
    sum += t.r * bw * dw; wsum += bw * dw; bent += octDecode(t.ba) * bw * dw;
  } }
  return vec4f(normalize(bent + vec3f(0.0, 1e-5, 0.0)), sum / max(wsum, 1e-6));
}
// Ground bounce (half resolution, rgb = E / pi from the lower hemisphere), depth-aware upsample. Where it was not
// computed (a = 0: tier off, sky, or a ground point), an analytic stand-in: the ground plane's share of the view.
// rgb: the bounce (or, with ray-traced diffuse light, all the diffuse light arriving), a: 1 where the GI pass
// answered this pixel, 0 where the analytic stand-in fills in
fn groundBounce(fragPos: vec2f, z: f32, N: vec3f) -> vec4f {
  let f = (fragPos - 0.5) * 0.5;
  let i0 = vec2i(floor(f)); let w = fract(f);
  let dim = vec2i(textureDimensions(giTex)) - vec2i(1);
  var sum = vec3f(0.0); var wsum = 0.0; var valid = 0.0;
  for (var j = 0; j < 2; j++) { for (var i = 0; i < 2; i++) {
    let t = textureLoad(giTex, clamp(i0 + vec2i(i, j), vec2i(0), dim), 0);
    let bw = mix(1.0 - w.x, w.x, f32(i)) * mix(1.0 - w.y, w.y, f32(j));
    let dw = select(0.0, depthWeight(t.a, z, 14.0), t.a > 0.0);
    sum += t.rgb * bw * dw; wsum += bw * dw; valid = max(valid, step(0.001, t.a));
  } }
  let skyUp = textureSampleLevel(irrCube, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
  let analytic = vec3f(0.11, 0.115, 0.09) * (view.sunColor.rgb * max(view.sunDir.y, 0.0) * view.sunDir.w / PI + skyUp) * sat(-N.y * 0.5 + 0.5) * 0.85;
  let ok = valid > 0.5 && wsum > 1e-5;
  return select(vec4f(analytic, 0.0), vec4f(sum / max(wsum, 1e-6), 1.0), ok);
}
// Multiple-bounce approximation for ambient occlusion (Jimenez et al. 2016): light bounced inside the occluded
// region brightens bright materials' crevices.
fn aoMultiBounce(v: f32, albedo: vec3f) -> vec3f {
  let a = 2.0404 * albedo - 0.3324; let b = -4.7951 * albedo + 0.6417; let c = 2.7552 * albedo + 0.6903;
  return max(vec3f(v), ((v * a + b) * v + c) * v);
}
// ---- cars as analytic occluders: an ellipsoid hugging each body darkens the ground beneath and around it
// (screen-space occlusion cannot see under a car). Cosine-weighted sphere occlusion (Quilez) in ellipsoid space.
struct CarU { head: vec4f, cars: array<vec4f, ${MAX_CAR_OCC * 4}> }   // head: count, half width, height, half length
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
// x: sky visibility, y: light reaching the ground under a body from lamps above (the local lights carry no shadows)
fn carOcclusion(p: vec3f, N: vec3f) -> vec2f {
  var vis = 1.0; var under = 1.0;
  for (var i = 0; i < i32(carU.head.x); i++) {
    let c0 = carU.cars[i * 4];
    let d = p - c0.xyz;
    if (dot(d, d) > 49.0) { continue; }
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
    let edge = max(abs(l.x) - hx * 0.9, abs(l.z) - hz * 0.92);
    under *= 1.0 - 0.85 * (1.0 - smoothstep(-0.15, 0.35, edge)) * (1.0 - smoothstep(0.05, 0.3, l.y));
  }
  return vec2f(vis, under);
}
// ---- cars in the light of the lamps: how much of a floodlight or headlamp reaches p past the cars near the camera
// (the same list as above). Each car is a rounded box around its body; the ray from p to the lamp is measured against
// it where it passes closest, with a soft edge that widens with the size of the lamp and the reach of the shadow.
// A lamp does not shadow the car that carries it, and a car's own surfaces are left to their facing.
fn lampShadow(l: Light, p: vec3f) -> f32 {
  let n = i32(carU.head.x);
  if (n == 0) { return 1.0; }
  let d3 = l.pos.xyz - p;
  let dist = length(d3); let rd = d3 / dist;
  var vis = 1.0;
  for (var i = 0; i < n; i++) {
    let c0 = carU.cars[i * 4]; let c1 = carU.cars[i * 4 + 1]; let c2 = carU.cars[i * 4 + 2];
    let hx = c0.w; let hy = c1.w * 0.5; let hz = c2.w;
    let rad = vec3f(hx, hy, hz) * 0.97;
    let bound = length(rad) + 0.3;
    let Y = c2.xyz;
    let oc = c0.xyz + Y * hy - p;
    let t = dot(oc, rd);
    if (t <= -bound || t >= dist + bound || dot(oc, oc) - t * t > bound * bound) { continue; }
    let X = c1.xyz; let Z = carU.cars[i * 4 + 3].xyz;
    let a = vec3f(-dot(oc, X), -dot(oc, Y), -dot(oc, Z));
    if (abs(a.x) < hx + 0.05 && a.y > 0.07 - hy && abs(a.z) < hz + 0.05) { continue; }
    let b = vec3f(dot(rd, X), dot(rd, Y), dot(rd, Z));
    if (all(abs(a + b * dist) < vec3f(hx, hy, hz) + 0.3)) { continue; }
    let sa = a / rad; let sb = b / rad;
    let bb = dot(sb, sb);
    let s0 = clamp(-dot(sa, sb) / bb, 0.0, dist);
    let ds = 0.4 * inverseSqrt(bb);
    var m = 1e9;
    for (var k = -1; k <= 1; k++) {
      let q = sa + sb * clamp(s0 + f32(k) * ds, 0.0, dist);
      let q2 = q * q;
      m = min(m, dot(q2, q2));
    }
    let w = clamp(l.prm.w * s0 / (max(dist - s0, 0.5) * hx), 0.07, 0.45);
    vis *= smoothstep(1.0 - w, 1.0 + 0.5 * w, sqrt(sqrt(m)));
    if (vis < 0.004) { return 0.0; }
  }
  return vis;
}
${wgslLightsLoop(true)}
// Traced reflections (rgb premultiplied by confidence a) at half or full resolution, gathered with depth-aware
// weights; rough surfaces take a wider footprint, which doubles as the spatial denoiser.
fn ssrAt(fragPos: vec2f, z: f32, rough: f32) -> vec4f {
  let rs = i32(round(view.size.x / f32(textureDimensions(ssrTex).x)));          // scene pixels per reflection pixel
  let f = (fragPos - 0.5) / f32(rs);
  let i0 = vec2i(floor(f)); let w = fract(f);
  let dim = vec2i(textureDimensions(ssrTex)) - vec2i(1);
  let full = vec2i(view.size.xy) - 1;
  let r = select(0, 1, rough > 0.2);
  var sum = vec4f(0.0); var wsum = 0.0;
  for (var j = -r; j <= 1 + r; j++) { for (var i = -r; i <= 1 + r; i++) {
    let q = clamp(i0 + vec2i(i, j), vec2i(0), dim);
    var t = textureLoad(ssrTex, q, 0);
    t.a -= 2.0 * step(1.5, t.a);                 // alpha + 2 flags a reflection of something moving (ssr.js)
    let dq = textureLoad(gDepth, min(q * rs, full), 0);
    let zq = view.camRight.w / max(dq, 1e-7);
    let dx = abs(f32(i) - w.x); let dy = abs(f32(j) - w.y);
    let bw = max(1.0 - dx / f32(r + 1), 0.0) * max(1.0 - dy / f32(r + 1), 0.0);
    let dw = depthWeight(zq, z, 30.0);
    sum += t * bw * dw; wsum += bw * dw;
  } }
  return sum / max(wsum, 1e-6);
}
${wgslFog('irrCube', 'cu.extra.z')}
// The sun's shadow of the cars as boxes (the lamp shadow's test with the sun as a far lamp of its angular size).
// The far cascades cannot hold a car: a texel there is 0.4 to 0.8 m and the receiver's offset more than a car is
// tall, so past 150 m a car cast nothing and its shadow arrived as it came close. This one is the same at any range.
fn carSunShadow(p: vec3f, L: vec3f) -> f32 {
  var sun: Light;
  sun.pos = vec4f(p + L * 60.0, 0.0); sun.prm = vec4f(0.0, 0.0, 0.0, 0.28);
  return lampShadow(sun, p);
}
// Sun visibility: distant terrain from the horizon map, everything close from the cascades.
fn sunVisibility(p: vec3f, N: vec3f, L: vec3f, noise: f32) -> f32 {
  let ts = terrainSun(p);
  if (view.sunDir.w < 0.5 || ts.y < 0.002) { return ts.x; }
  let cs = sunShadowW(p, N, L, noise);
  return mix(ts.x, ts.y * cs.x, cs.y);
}
// Screen-space contact shadow: a short march toward the sun through the depth buffer catches the small contact
// shadows the cascades are too coarse for (cars on the road, kerbs, posts). 1 = lit.
fn contactShadow(p: vec3f, L: vec3f, dist: f32, noise: f32) -> f32 {
  if (cu.extra.y < 0.5 || dist > 60.0) { return 1.0; }
  let len = clamp(dist * 0.025, 0.2, 1.2);
  let dims = vec2i(view.size.xy) - 1;
  for (var i = 0; i < 10; i++) {
    let t = (f32(i) + noise) / 10.0 * len;
    let q = p + L * t;
    let c = view.viewProj * vec4f(q, 1.0);
    if (c.w <= view.camRight.w) { break; }
    let uv = ndcToUv(c.xy / c.w);
    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { break; }
    let d = textureLoad(gDepth, clamp(vec2i(uv * view.size.xy), vec2i(0), dims), 0);
    if (d <= 0.0) { continue; }
    let dz = c.w - view.camRight.w / d;
    if (dz > 0.02 + c.w * 0.003 && dz < 0.35 + t) { return smoothstep(40.0, 60.0, dist); }
  }
  return 1.0;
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
  if (cu.march.w > 0.5) { return textureSampleLevel(cloudTex, lin, stableUV(uv), 0.0); }
  return domeClouds(ray);
}
// Crepuscular-ray term for a screen pixel (1 where the clouds are not traced)
fn shaftAt(uv: vec2f) -> f32 {
  if (cu.march.w < 0.5) { return 1.0; }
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
  return smoothstep(0.1, 0.02, d) * pow(hash21(cell * 1.31 + face * 11.0), 9.0);
}

// ---- lake
// The wind sea of a small lake. Gusts roughen the water in drifting patches (cat's paws) and leave slicks between
// them; the waves are a handful of travelling trains (analytic, so nothing tiles) carrying ripples from the noise
// texture. Waves smaller than a pixel are not dropped: their slopes go into a variance that widens the glitter,
// lowers the grazing reflectance and lifts the mirrored sky, which is how water looks from a distance.
fn waterGust(xz: vec2f) -> f32 {
  let t = ff.time; let w = view.wind.xy;
  let g = textureSampleLevel(noiseTex, rep, xz / 730.0 - w * t * 0.0035, 0.0).r * 0.62
        + textureSampleLevel(noiseTex, rep, xz / 190.0 - w * t * 0.011 + vec2f(0.41, 0.13), 1.0).r * 0.38;
  return smoothstep(0.40, 0.58, g);
}
// xy: surface slope (dh/dx, dh/dz) of the waves a pixel can resolve; z: slope variance of the rest.
// foot: metres covered by a pixel on the water; gust: 0 slick .. 1 ruffled.
fn waterSlope(xz: vec2f, foot: f32, gust: f32) -> vec3f {
  let t = ff.time; let w = view.wind.xy;
  let wa = atan2(view.wind.y, view.wind.x);
  // real crests wander and come in groups: warp the plane the trains run over and vary each train's height
  // (only the broad octaves of the noise: a finer warp curls the crests into marbling)
  let m1 = textureSampleLevel(noiseTex, rep, xz / 131.0 + w * t * 0.003, 5.0);
  let m2 = textureSampleLevel(noiseTex, rep, xz.yx / 57.0 - w.yx * t * 0.005 + vec2f(0.17, 0.55), 4.5);
  let xw = xz + (m1.ra - 0.45) * 3.4 + (m2.ra - 0.45) * 0.9;
  var sl = vec2f(0.0); var v = 0.0;
  var lam = 7.3;
  for (var i = 0; i < 7; i++) {
    let fi = f32(i);
    let a = wa + (fract(fi * 0.618 + 0.25) - 0.5) * 1.8;                 // trains spread about the wind
    let d = vec2f(cos(a), sin(a));
    let k = TAU / lam;
    let grp = 0.4 + 1.3 * select(m1.r, m2.r, (i & 1) == 1) * select(1.0, 1.4 * m2.a + 0.3, i > 2);
    // the long waves outlast a lull, the short ones die with the wind
    let st = (0.022 + 0.008 * fi + 0.014 * fract(fi * 0.37 + 0.1)) * grp * mix(mix(0.3, 0.05, fi / 6.0), 1.0, gust);
    let ph = dot(d, xw) * k - sqrt(9.81 * k) * t + fi * 1.9;
    let res = smoothstep(1.5, 4.0, lam / foot);
    sl += d * (st * cos(ph) * res);
    v += st * st * 0.5 * (1.0 - res * res);
    lam *= 0.61;
  }
  // capillary ripples: two drifting noise layers read as a slope field
  let lod = log2(max(foot / 0.006, 1.0));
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
// bed: lit lake floor seen at this pixel; tw: distance to the surface; depthW: path below it
// frag, zb: this pixel and the view depth of the bed under it (where the traced reflection of the surface is kept)
fn water(bed: vec3f, ray: vec3f, tw: f32, depthW: f32, L: vec3f, noise: f32, frag: vec2f, zb: f32) -> vec3f {
  let pw = view.camPos.xyz + ray * tw;
  let across = tw * view.misc.y * 2.0 / view.size.y;                        // metres across a pixel
  let foot = across / sqrt(max(-ray.y, 0.02));                              // geometric mean of its footprint on the water
  let gust = waterGust(pw.xz);
  let ws = waterSlope(pw.xz, foot, gust);
  let Nw = normalize(vec3f(-ws.x, 1.0, -ws.y));
  let sig = sqrt(ws.z);
  let Vw = -ray;
  let nvw = clamp(dot(Nw, Vw), 0.001, 1.0);
  // mean Fresnel reflectance over the unresolved slopes (after Bruneton et al. 2010)
  let F = 0.02 + 0.98 * pow(1.0 - nvw, 5.0 * exp(-2.69 * sig)) / (1.0 + 22.7 * pow(sig, 1.5));
  // ---- below the surface: the bed through absorbing water (down to it and back up the refracted view), plus
  // light scattered back by the water itself
  let sunW = sunAtAlt(pw.y);
  var vis = 0.0;
  if (luma(sunW) > 0.5) { vis = sunVisibility(pw, vec3f(0.0, 1.0, 0.0), L, noise) * cloudShadow(pw); }
  let dv = depthW * max(-ray.y, 0.0);                                       // depth of the bed under this point
  let cosT = sqrt(1.0 - (1.0 - ray.y * ray.y) / 1.77);
  let absorb = exp(-(dv + dv / cosT) * vec3f(0.30, 0.066, 0.04));
  let up = textureSampleLevel(irrCube, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
  let scatter = vec3f(0.007, 0.024, 0.028) * (up + sunW * vis * max(L.y, 0.0) / PI);
  let under = bed * absorb + scatter * (1.0 - absorb.g);
  // ---- reflection. Unresolved facets seen at a grazing angle are the ones leaning toward the eye: they mirror
  // sky from higher up than the flat surface would.
  var R = reflect(ray, Nw);
  R.y += sig * 1.3;
  if (R.y < 0.015) { R.y = 0.03 - R.y; }
  var refl = lakeReflection(pw, normalize(R), L, up);
  // what stands by the water (trees, stands, cars, the mountains as drawn): the reflection pass traced a ray from
  // the level surface at every pixel of the lake; the waves shift where that mirror image is read. Rough water
  // far out keeps the analytic sky, which knows about the facets leaning toward the eye.
  let sl = vec3f(Nw.x, 0.0, Nw.z);
  let off = clamp(vec2f(dot(sl, view.camRight.xyz), -2.0 * dot(sl, view.camFwd.xyz)) * view.size.y * 0.22, vec2f(-60.0), vec2f(60.0));
  let tr = ssrAt(frag + off, zb, 0.05) * sat(1.4 - sig * 6.0);
  refl = refl * (1.0 - tr.a) + tr.rgb;
  // ---- sun glitter: GGX over the slope distribution
  let aw = clamp(1.41 * sig, 0.03, 0.5);
  let hvw = L + Vw;
  let H = hvw * inverseSqrt(max(dot(hvw, hvw), 1e-8));
  let nl = sat(dot(Nw, L));
  let spec = min(D_GGX(sat(dot(Nw, H)), aw) * V_Smith(nvw, max(nl, 1e-3), aw), 120.0) * F_Schlick1(0.02, sat(dot(Vw, H))) * nl;
  // the waterline: a film of water over the wet shore, not a cut edge
  return mix(bed, mix(under, refl, F) + sunW * vis * spec, smoothstep(0.0, 0.035, dv));
}

@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let pix = vec2i(in.pos.xy);
  let depth = textureLoad(gDepth, pix, 0);
  let rayU = viewRay(in.uv);
  let ray = normalize(rayU);
  let L = view.sunDir.xyz;

  // the sky is drawn by the atmosphere pass
  if (depth <= 0.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let albedo = textureLoad(gAlbedo, pix, 0).rgb;
  let nr = textureLoad(gNormal, pix, 0);
  let mat = textureLoad(gMaterial, pix, 0);
  let N = octDecode(nr.xy);
  // specular anti-aliasing (after Tokuyoshi & Kaplanyan): the normal's change to the next pixel right and down, on
  // the same surface, widens the lobe so sub-pixel highlights do not sparkle or crawl
  var nvar = 0.0;
  {
    let mx = vec2i(view.size.xy) - 1;
    let pr = min(pix + vec2i(1, 0), mx); let pd = min(pix + vec2i(0, 1), mx);
    let zr = textureLoad(gDepth, pr, 0); let zd = textureLoad(gDepth, pd, 0);
    if (abs(zr - depth) < depth * 0.03) { let dn = octDecode(textureLoad(gNormal, pr, 0).xy) - N; nvar += dot(dn, dn); }
    if (abs(zd - depth) < depth * 0.03) { let dn = octDecode(textureLoad(gNormal, pd, 0).xy) - N; nvar += dot(dn, dn); }
  }
  let r0 = max(nr.z, 0.04);
  let rough = sqrt(sqrt(min(r0 * r0 * r0 * r0 + min(0.5 * nvar, 0.18), 1.0))); let metal = nr.w;
  let model = i32(mat.r * 255.0 + 0.5);
  let param = mat.g;
  // blades of grass crowd each other at the scale the occlusion pass works at; they keep only a little of it
  let aoS = ssaoAt(in.pos.xy, view.camRight.w / depth);
  let dist = view.camRight.w / depth * length(rayU);
  let p = view.camPos.xyz + ray * dist;
  let carVis = carOcclusion(p, N);
  let ao = mat.b * mix(1.0, aoS.w, select(0.95, 0.22, model == ${MODEL.GRASS})) * carVis.x;
  // sky light arrives mostly from the open part of the hemisphere: look the irradiance up along the bent normal
  let Nb = normalize(mix(N, aoS.xyz, select(0.75, 0.2, model == ${MODEL.GRASS} || model == ${MODEL.FOLIAGE}) * (1.0 - aoS.w * 0.5)));
  let Vv = -ray;

  let dbg = i32(view.misc2.y);
  if (dbg == 1) { return vec4f(albedo * 9000.0, 1.0); }
  if (dbg == 2) { return vec4f((N * 0.5 + 0.5) * 9000.0, 1.0); }
  if (dbg == 3) { return vec4f(vec3f(rough) * 9000.0, 1.0); }
  if (dbg == 4) { return vec4f(vec3f(ao) * 0.5 / view.sunColor.w, 1.0); }
  if (dbg == 13) { return vec4f(vec3f(carVis.x, aoS.w, carU.head.x / 20.0) * 0.5 / view.sunColor.w, 1.0); }
  if (dbg == 14) { return vec4f((Nb * 0.5 + 0.5) * 0.5 / view.sunColor.w, 1.0); }
  if (dbg == 7) { return vec4f(vec3f(terrainSun(p), 0.0) * 9000.0, 1.0); }

  let noise = ign(in.pos.xy, view.camUp.w);
  let nv = max(dot(N, Vv), 1e-3);
  let ndl = dot(N, L);
  let f0 = mix(vec3f(0.04), albedo, metal);
  let diffC = albedo * (1.0 - metal);
  let a = rough * rough;
  let foliage = model == ${MODEL.FOLIAGE} || model == ${MODEL.GRASS};

  // the sun's colour is taken at the pixel's altitude: high ground still catches red light after the valley has lost it
  let sunE = sunAtAlt(p.y);
  var shadow = 0.0;
  if (luma(sunE) > 0.5 && (ndl > 0.0 || foliage)) {
    shadow = sunVisibility(p, N, L, noise);
    // (beyond the two fine cascades; nearer, the cascades and the contact march draw the car's true outline)
    let farCar = smoothstep(28.0, 44.0, dist);
    if (farCar > 0.0 && shadow > 0.01) { shadow = min(shadow, mix(1.0, carSunShadow(p, L), farCar)); }
    shadow *= cloudShadow(p);
  }
  if (shadow > 0.01 && model != ${MODEL.GRASS}) { shadow *= contactShadow(p + N * 0.01, L, dist, noise); }
  if (dbg == 6) { return vec4f(vec3f(shadow) * 9000.0, 1.0); }

  // ---- direct sun
  let hlv = L + Vv;
  let Hh = hlv * inverseSqrt(max(dot(hlv, hlv), 1e-8));
  let nh = sat(dot(N, Hh)); let vh = sat(dot(Vv, Hh)); let nl = sat(ndl);
  let F = F_Schlick(f0, vh);
  let spec = F * (D_GGX(nh, a) * V_Smith(nv, nl, a));
  var direct = (diffC / PI * (vec3f(1.0) - F) + spec) * nl;
  // ---- ambient
  // sky from the probe (upper hemisphere), plus light bounced off the ground below
  let gb = groundBounce(in.pos.xy, view.camRight.w / depth, N);
  // ray-traced diffuse light (Ultra): the GI pass traced the whole sphere, sky and occlusion included
  let rtgi = cu.extra.w > 0.5 && gb.a > 0.5;
  let bounce = select(gb.rgb, vec3f(0.0), rtgi);
  if (dbg == 16) { return vec4f(bounce * 4.0, 1.0); }
  let irr = textureSampleLevel(irrCube, lin, Nb, 0.0).rgb;
  let R = reflect(ray, N);
  let Rr = normalize(mix(R, N, a * a));
  var env = textureSampleLevel(envCube, lin, Rr, rough * ${(PROBE_MIPS - 1).toFixed(1)}).rgb;
  let horizon = sat(1.0 + dot(R, N));
  // screen-space reflections replace the environment where their rays found something (they carry their own
  // occlusion, so specular occlusion only dims the environment part)
  let coated = model == ${MODEL.CLEARCOAT} && param > 0.3;
  let ssr = ssrAt(in.pos.xy, view.camRight.w / depth, select(rough, 0.045, coated));
  let ssrBase = select(ssr, vec4f(0.0), coated);
  if (dbg == 11) { return vec4f(ssr.rgb + env * (1.0 - ssr.a) * 0.15, 1.0); }
  if (dbg == 12) { return vec4f(vec3f(ssr.a, 0.0, 0.0) * 0.5 / view.sunColor.w, 1.0); }
  var envSpec = (env * specOcclusion(nv, ao, rough) * horizon * horizon * (1.0 - ssrBase.a) + ssrBase.rgb) * envBRDF(f0, rough, nv);
  // the bounce comes from the very surfaces that occlude the sky: it keeps most of its light where the occlusion
  // passes darken (they already took that sky away), but not under a car (carVis), which the bounce cannot see
  let aoMB = aoMultiBounce(ao, albedo);
  var ambient = diffC * (irr * aoMB + bounce * mix(aoMB, vec3f(carVis.x), 0.7));
  // (the traced rays know the venue, the cars and the land; the screen-space occlusion keeps only its finest scale:
  // creases and contact a half-resolution ray grid cannot resolve)
  let rtAO = mix(vec3f(1.0), aoMB, 0.35);
  if (rtgi) { ambient = diffC * gb.rgb * rtAO; }
  var transSun = vec3f(0.0);

  if (foliage) {
    // thin leaves: wrapped diffuse plus light transmitted from behind
    let wrap = sat((ndl + 0.45) / 1.45);
    let back = sat(-ndl) * 0.9 + pow(sat(dot(ray, L)), 6.0) * 0.6;
    let trans = albedo * vec3f(1.35, 1.25, 0.55) * back * param;
    direct = diffC / PI * wrap + spec * nl * 0.5;
    // transmitted sun: a needle or blade on the far side of a crown (or a tuft) lies in the shadow of the foliage in
    // front of it, but thin foliage passes the light on: what gets through falls with the depth of foliage the
    // cascades put between it and the sun (about a fifth through a metre of spruce), so backlit crowns glow at their
    // edges and stay dark at the core, and nothing glows in the shadow of a stand or another tree's trunk
    var through = shadow;
    if (luma(sunE) > 0.5 && view.sunDir.w > 0.5 && luma(trans) > 1e-4 && shadow < 0.98) {
      let open = terrainSun(p).x * cloudShadow(p);
      through = max(shadow, open * exp(-sunThickness(p, noise) * 1.6));
    }
    transSun = trans / PI * sunE * through;
    let irrBack = textureSampleLevel(irrCube, lin, -N, 0.0).rgb;
    ambient = diffC * ((irr * 0.72 + irrBack * 0.28) * ao + bounce * mix(ao, 1.0, 0.5));
    if (rtgi) { ambient = diffC * (gb.rgb * 0.72 * rtAO + irrBack * 0.28 * ao); }
    envSpec *= 0.4;
    // a crown in the sun is not black on its shaded side: needles pass the light on to one another. The share that
    // reaches a shaded needle falls with how deep it sits (the baked occlusion), and none of it exists where the
    // whole tree stands in the shadow of a mountain or under cloud.
    if (model == ${MODEL.FOLIAGE} && luma(sunE) > 0.5) {
      let open = terrainSun(p).x * cloudShadow(p);
      ambient += diffC / PI * vec3f(1.12, 1.06, 0.62) * sunE * (0.26 * mat.b * mat.b * open * (1.0 - shadow));
    }
  } else if (model == ${MODEL.ROAD}) {
    // asphalt: the tops of the stones, polished by the tyres, are a second, much smoother facet population over a
    // share (param) of the surface. Their lobe is what makes a road glare toward a low sun and take on the sky's
    // sheen toward the horizon; the rough binder around them keeps the base lobe.
    let ra = 0.26 * 0.26 + min(0.5 * nvar, 0.18) * 0.25;
    let F2 = F_Schlick1(0.045, vh);
    let polish = sat(param) * (1.0 - metal);
    let spec2 = F2 * D_GGX(nh, ra) * V_Smith(nv, nl, ra) * nl;
    direct = direct * (1.0 - polish * F2) + vec3f(spec2 * polish);
    let env2 = textureSampleLevel(envCube, lin, normalize(mix(R, N, ra)), 0.35 * ${(PROBE_MIPS - 1).toFixed(1)}).rgb * horizon;
    envSpec = mix(envSpec, (env2 * (1.0 - ssr.a) + ssr.rgb) * specOcclusion(nv, ao, 0.35) * envBRDF(vec3f(0.045), 0.35, nv), polish * 0.6);
  } else if (model == ${MODEL.CLEARCOAT}) {
    // lacquer over the base layer: fixed F0 0.04, smooth
    let cr = 0.045; let ca = cr * cr;
    let Fc = F_Schlick1(0.04, vh) * param;
    let coat = Fc * D_GGX(nh, ca) * V_Smith(nv, nl, ca) * nl;
    direct = direct * (1.0 - Fc) + vec3f(coat);
    let Fe = F_Schlick1(0.04, nv) * param;
    let ssrC = select(vec4f(0.0), ssr, coated);
    let envC = textureSampleLevel(envCube, lin, R, 0.35).rgb * horizon * (1.0 - ssrC.a) + ssrC.rgb;
    envSpec = envSpec * (1.0 - Fe) + envC * Fe;
    ambient *= (1.0 - Fe);
  }
  var color = direct * sunE * shadow + transSun + ambient + envSpec;
  color += localLightsShadowed(p, N, Vv, diffC, f0, rough, nv, select(0.0, 0.5, foliage)) * carVis.y;
  color += albedo * emissiveDecode(mat.a);

  return vec4f(hdr3(color), 1.0);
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
    // the sky's light scattered below the cloud base is shaded by the clouds as the haze is: about a fifth of the
    // air's light above the valley, but most of the haze's, which is what the sky toward the sun is made of
    let tw = max(dot(ray, L), 0.0);
    let share = mix(0.18, 0.55, tw * tw) * (1.0 - 0.5 * max(ray.y, 0.0));
    var sky = skyRad(ray) * sc.a * mix(1.0, shaftAt(in.uv), share) + sc.rgb;
    let clear = sc.a;
    // sun disc: keeps the hue of the transmitted light, clipped to a displayable peak
    let sunE = view.sunColor.rgb;
    let disc = smoothstep(0.999977, 0.999990, dot(ray, L));
    let peak = max(sunE.r, max(sunE.g, sunE.b));
    if (peak > 1.0) { sky += sunE / peak * 52000.0 * disc * clear * clear; }
    // first stars and the evening star once the sun is down
    let night = smoothstep(-0.015, -0.105, L.y);
    if (night > 0.0 && ray.y > 0.0) {
      sky += vec3f(0.9, 0.95, 1.0) * stars(ray) * night * 2.6 * smoothstep(0.0, 0.25, ray.y) * clear;
      let planet = normalize(vec3f(-0.727, 0.208, -0.654));
      sky += vec3f(1.0, 0.96, 0.88) * smoothstep(0.9999925, 0.9999975, dot(ray, planet)) * 46.0 * smoothstep(0.0, -0.03, L.y) * clear;
    }
    let fvs = volumetricAt(stableUV(in.uv), 1e6);
    return vec4f(hdr3(sky * fvs.a + fvs.rgb), 1.0);
  }
  var color = textureLoad(litTex, pix, 0).rgb;
  // (debug views of the lighting pass are shown as they are)
  if (i32(view.misc2.y) != 0) { return vec4f(color, 1.0); }
  let dist = view.camRight.w / depth * length(rayU);
  let p = view.camPos.xyz + ray * dist;
  let noise = ign(in.pos.xy, view.camUp.w);

  var fogDist = dist;
  if (p.y < ff.lake - 0.03 && ray.y < -0.0005 && view.camPos.y > ff.lake) {
    let tw = (view.camPos.y - ff.lake) / -ray.y;
    if (tw < dist) { color = water(color, ray, tw, dist - tw, L, noise, in.pos.xy, view.camRight.w / depth); fogDist = tw; }
  }
  color = applyFog(color, view.camPos.y, ray, fogDist, shaftAt(in.uv));
  // high ground seen through or behind the cloud layer
  if (cu.march.w > 0.5 && ray.y > 0.0 && p.y > cu.layer.x - 400.0) {
    let suv = stableUV(in.uv);
    let front = textureLoad(cloudDepth, clamp(vec2i(suv * cu.dims.xy), vec2i(0), vec2i(cu.dims.xy) - 1), 0).r * 1000.0;
    // (the cloud thickens over the first few hundred metres inside it: slopes fade into a ragged base, not a cut line)
    if (fogDist > front) { let cl = textureSampleLevel(cloudTex, lin, suv, 0.0); color = mix(color, color * cl.a + cl.rgb, smoothstep(0.0, 320.0, fogDist - front)); }
  }
  // sun shafts, lamp cones and mist from the froxel grid
  let fv = volumetricAt(stableUV(in.uv), fogDist * dot(ray, view.camFwd.xyz));
  color = color * fv.a + fv.rgb;
  return vec4f(hdr3(color), 1.0);
}`;

async function createLighting() {
  const [pipeline, atmoPipeline] = await Promise.all([
    fullscreenPipeline('lighting', LIGHT_FS, [{ format: HDR_FORMAT }], 'fs_main'),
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
        res.vol.ubo, res.vol.integView, res.ssr, res.carUbo, res.gi, res.lit,
      ];
      return { lit: entryBindGroup(pipeline, LIGHT_FS, 'fs_main', all, 'lighting'), atmo: entryBindGroup(atmoPipeline, LIGHT_FS, 'fs_atmo', all, 'atmosphere') };
    },
  };
}

export { MAX_CAR_OCC, wgslFog, createLighting };
