// Clouds by altitude, as they occur: a ray-marched low layer (cumulus heaps and, by region, stratocumulus sheets; a
// closed nimbostratus deck in rain) shaped by tileable Perlin-Worley / Worley volumes built on the GPU at load, a
// mid-level sheet (altocumulus patches, altostratus veils) and a high one (cirrus, cirrocumulus, cirrostratus with
// its 22-degree halo). Lit by the sun at the cloud's own altitude (from the atmosphere's transmittance LUT,
// so the layer keeps its red light after the valley has lost the sun), with Beer-Lambert extinction, a powder term,
// an octave approximation of multiple scattering and a mixed Henyey-Greenstein phase. Ambient comes from the sky's
// irradiance probe, aerial perspective from the sky-view LUT.
//
// Screen clouds resolve into a half-resolution buffer with reprojected history. High marches a checkerboard of
// samples, Medium one pixel of each 2x2 block, Ultra every sample. A cheap panorama of the same layer feeds the
// environment probe and the lake's reflection, and is the whole sky on Low. A projected transmittance map gives
// cloud shadows on the ground.
import { gpu, texture, uniformBuffer, bindGroup, sampler, computePassPipeline, dispatch2D, fullscreenPipeline, drawFullscreen } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_VIEW_RAY, wgslCatmull5, WGSL_BLUE_NOISE, blueNoiseView } from './common.js';
import { WGSL_ATMO, WGSL_DOME_UV, WGSL_SUN_AT, WGSL_SKY_RAD } from './atmosphere.js';
import { saturate } from '../core/math.js';
import { isSpot, lampOuter, lampAim } from './lights.js';

const DOME_SIZE = [512, 128];
const WEATHER_TILE_M = 38000;
const SHAPE_RES = 128, DETAIL_RES = 128, WEATHER_RES = 1024, SHADOW_RES = 256, NOISE_RES = 1024, TERR_RES = 512;   // (NOISE_RES: the baked 2D noise)
// Multiple scattering as octaves (Wrenninge 2013): count, energy kept (a) and optical depth seen (b) per order, the
// anisotropy left in each order (OCT_K: the first orders keep the forward lobe that makes the silver lining, the
// deep ones, the light diffused through a thick cloud, are nearly isotropic), and MS_GAIN, the energy of the orders
// beyond the last (the tail of the series a^o: 1 + a^5 / (1 - a) / (a + a^2 + a^3 + a^4)). The octaves fall off
// exponentially with depth, but light diffusing through a thick cloud falls off as 1 / depth: DIFFUSE_K = 3/4 (1 - g)
// of the two-stream (Eddington) diffuse transmission 1 / (1 + 3/4 (1 - g) tau), 0.09 with g = 0.88 the mean cosine of
// the droplet phase below. It keeps the deep body and the base of a cumulus lit by the light that crossed it, and a
// sunlit face about as bright as a white card (a thick cloud's albedo is near 1). It is set above that value, by eye:
// at 0.09 the base of a deep cumulus was as white as its top, where a real one is grey.
const OCTAVES = 5, OCT_A = '0.7', OCT_B = '0.5', OCT_K = '1.0, 0.75, 0.4, 0.18, 0.06', MS_GAIN = '1.3', DIFFUSE_K = '0.16';
const STORE = () => GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;

// Uniforms shared by every cloud shader and by the lighting pass.
const WGSL_CLOUD_U = /* wgsl */`
struct CloudU {
  layer: vec4f,     // x base altitude (m, world y), y top, z extinction per unit density (1/m), w coverage
  march: vec4f,     // x primary steps, y light steps, z unused, w mode (0 panorama only, 1 traced)
  frame: vec4f,     // xy pixel of each 2x2 block traced this frame, z history weight of a fresh sample, w reset
  dims: vec4f,      // half-resolution buffer size, trace buffer size
  shadow: vec4f,    // xy centre of the cloud-shadow map (world xz at the cloud base), z its size (m), w strength (0 = off)
  wind: vec4f,      // xy drift of the layer (m), z unused, w detail drift
  cam: vec4f,       // camera position, w = jitter
  misc: vec4f,      // xyz unused, w cirrus amount
  extra: vec4f,     // x half-res pixels per trace (1, 2 or 4),
                    // z overcast: 0 broken cloud lit by the sun, 1 a closed rain deck lit only from within,
  genus: vec4f,     // how much of each genus the weather holds: x stratocumulus share of the low layer,
                    // y altocumulus, z altostratus, w cirrostratus (cirrus and cirrocumulus: misc.w)
  alts: vec4f,      // world y of the mid sheet (x) and the high one (y)
  terr: vec4f,      // the cloud-terrain map (see Clouds.setTerrain): xy origin (world xz), z size (m), w 1 when present
  amort: vec4f,     // the panorama and the shadow map are refreshed a quarter at a time (Clouds.encodeDome): xy centre
                    // of the shadow map being built, z this frame's quarter (0..3), w 1 to refresh all of both at once
  lamp: vec4f,      // the floodlit venue as a source of light from below (Clouds.lamps): xyz the centre of its lit
                    // ground (world), w its radius (m)
  lampF: vec4f,     // rgb the luminous flux the venue sends upward (lm), w 1 when its lamps are on
}`;

// The cloud-shadow map seen from height y over xz toward the sun L: x its transmittance, y its weight (fading out
// toward the map's edge). Expects cu (CloudU), cloudShadowTex and lin (clamp sampler).
const WGSL_CLOUD_MAP = /* wgsl */`
fn cloudMap(xz: vec2f, y: f32, L: vec3f) -> vec2f {
  let q = xz + L.xz / max(L.y, 0.035) * max(cu.layer.x - y, 0.0);   // (inside the deck: the map right above)
  let uv = (q - cu.shadow.xy) / cu.shadow.z + 0.5;
  let e = max(abs(uv.x - 0.5), abs(uv.y - 0.5));
  let w = 1.0 - smoothstep(0.42, 0.5, e);
  if (w <= 0.0) { return vec2f(1.0, 0.0); }
  return vec2f(textureSampleLevel(cloudShadowTex, lin, uv, 0.0).r, w);
}`;

// Lighting-pass helpers. Expect: cu (CloudU), cloudShadowTex, lin (clamp sampler), view (View).
const WGSL_CLOUD_SHADOW = /* wgsl */`
${WGSL_CLOUD_MAP}
fn cloudShadow(p: vec3f) -> f32 {
  let over = 1.0 - cu.extra.z;
  if (p.y >= cu.layer.y) { return 1.0; }                  // above the deck's top: nothing between it and the sun
  if (over == 0.0) { return 0.0; }                        // closed deck: the beam never arrives below it
  if (cu.shadow.w <= 0.0) { return over; }
  let m = cloudMap(p.xz, p.y, view.sunDir.xyz);
  // (through a closed rain deck, cu.extra.z, nothing of the beam of the sun arrives anywhere below it)
  return mix(1.0, m.x, cu.shadow.w * m.y) * over;
}
// The share of the sky's light along a view ray that the shadow of a cloud can take away: the sun's single scattering
// in the air below the layer. About a fifth of the air's light above the valley, but most of the haze's, which is
// what the sky toward the sun is made of; less looking up, through thinner air.
fn shaftShare(ray: vec3f, L: vec3f) -> f32 {
  let tw = max(dot(ray, L), 0.0);
  return mix(0.18, 0.55, tw * tw) * (1.0 - 0.5 * max(ray.y, 0.0));
}`;

// The haze of the aerial perspective (lighting.js applyFog): the height fog of view.fog (x its density at the base,
// y its scale height, z the base) and a thinner layer above it, HAZE2_K times as dense at the base and HAZE2_H m deep.
const HAZE2_K = '1.5', HAZE2_H = '1500.0';                // (WGSL f32 literals)
// Its extinction (1/m) at height y, for the shaders that sample it point by point. Expects view (View).
const WGSL_HAZE_SIGMA = /* wgsl */`
fn hazeSigma(y: f32) -> f32 {
  let y0 = max(y - view.fog.z, -200.0);
  return view.fog.x * (exp(-y0 / view.fog.y) + ${HAZE2_K} * exp(-y0 / ${HAZE2_H}));
}`;

// The noise library of the generators below.
const NOISE_FNS = /* wgsl */`
${WGSL_COMMON}
fn pcg3(v0: vec3u) -> vec3u {
  var v = v0 * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v = v ^ (v >> vec3u(16u));
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return v;
}
fn rnd3(c: vec3i, seed: u32) -> vec3f { return vec3f(pcg3(bitcast<vec3u>(c) + vec3u(seed, seed * 7u, seed * 13u))) * (1.0 / 4294967295.0); }
fn wrapc(c: vec3i, per: i32) -> vec3i { return ((c % per) + per) % per; }
// cellular noise, periodic over per cells; 1 at feature points
fn worley(p: vec3f, per: i32, seed: u32) -> f32 {
  let c = vec3i(floor(p)); let f = fract(p);
  var dm = 1e9;
  for (var z = -1; z <= 1; z++) { for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let o = vec3i(x, y, z);
    let d = vec3f(o) + rnd3(wrapc(c + o, per), seed) - f;
    dm = min(dm, dot(d, d));
  } } }
  return 1.0 - sat(sqrt(dm));
}
fn gdot(c: vec3i, o: vec3i, f: vec3f, per: i32, seed: u32) -> f32 {
  return dot(rnd3(wrapc(c + o, per), seed) * 2.0 - 1.0, f - vec3f(o));
}
fn perlin(p: vec3f, per: i32, seed: u32) -> f32 {
  let c = vec3i(floor(p)); let f = fract(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let a = mix(mix(gdot(c, vec3i(0, 0, 0), f, per, seed), gdot(c, vec3i(1, 0, 0), f, per, seed), u.x),
              mix(gdot(c, vec3i(0, 1, 0), f, per, seed), gdot(c, vec3i(1, 1, 0), f, per, seed), u.x), u.y);
  let b = mix(mix(gdot(c, vec3i(0, 0, 1), f, per, seed), gdot(c, vec3i(1, 0, 1), f, per, seed), u.x),
              mix(gdot(c, vec3i(0, 1, 1), f, per, seed), gdot(c, vec3i(1, 1, 1), f, per, seed), u.x), u.y);
  return mix(a, b, u.z);
}
fn perlinFbm(p: vec3f, per0: i32, oct: i32, seed: u32) -> f32 {
  var s = 0.0; var a = 1.0; var n = 0.0; var per = per0;
  for (var i = 0; i < oct; i++) { s += perlin(p * f32(per), per, seed + u32(i)) * a; n += a; a *= 0.5; per *= 2; }
  return sat(s / n * 1.1 + 0.5);
}
fn worleyFbm(p: vec3f, per: i32, seed: u32) -> f32 {
  return worley(p * f32(per), per, seed) * 0.625 + worley(p * f32(per * 2), per * 2, seed + 1u) * 0.25 + worley(p * f32(per * 4), per * 4, seed + 2u) * 0.125;
}`;

const SHAPE_GEN = /* wgsl */`
@group(0) @binding(0) var outShape: texture_storage_3d<rgba8unorm, write>;
@compute @workgroup_size(4, 4, 4) fn genShape(@builtin(global_invocation_id) id: vec3u) {
  let p = (vec3f(id) + 0.5) / ${SHAPE_RES}.0;
  let pf = perlinFbm(p, 3, 4, 11u);
  let w1 = worleyFbm(p, 3, 20u); let w2 = worleyFbm(p, 6, 30u); let w3 = worleyFbm(p, 12, 40u);
  let pw = remap(pf, w1 - 1.0, 1.0, 0.0, 1.0);
  textureStore(outShape, id, vec4f(pw, w1, w2, w3));
}`;

// Erosion volume (Schneider 2015 / Nubis 2022): three Worley fbm bands from about 200 m down to 50 m cells over the
// detail tile, and a Perlin fbm whose gradient swirls the erosion (a curl-like distortion).
const DETAIL_GEN = /* wgsl */`
@group(0) @binding(0) var outDetail: texture_storage_3d<rgba8unorm, write>;
@compute @workgroup_size(4, 4, 4) fn genDetail(@builtin(global_invocation_id) id: vec3u) {
  let p = (vec3f(id) + 0.5) / ${DETAIL_RES}.0;
  let a = worley(p * 8.0, 8, 50u) * 0.625 + worley(p * 16.0, 16, 51u) * 0.25 + worley(p * 32.0, 32, 52u) * 0.125;
  let b = worley(p * 16.0, 16, 60u) * 0.625 + worley(p * 32.0, 32, 61u) * 0.375;
  let c = worley(p * 4.0, 4, 70u) * 0.6 + worley(p * 8.0, 8, 71u) * 0.4;
  textureStore(outDetail, id, vec4f(a, b, c, perlinFbm(p, 4, 3, 75u)));
}`;

const WEATHER_GEN = /* wgsl */`
@group(0) @binding(0) var outWeather: texture_storage_2d<rgba16float, write>;
// The cloud field, as the atmosphere makes it: one continuous fractal field thresholded by the day's cover, and no
// placed clouds. A scale-free field cut at a level has by itself the statistics of real cloud fields, a power-law
// size distribution and outlines of fractal dimension about 1.35 (Lovejoy 1982; Cahalan & Joseph 1989): many small
// clouds, few big ones, merging and parting. Its spectrum: Kolmogorov's -5/3 below the mesoscale (the amplitude falls
// by 2^(-1/3) = 0.79 per octave), and flat above a break of about 2 km, the scale of the boundary layer's own eddies,
// beyond which the cloud fields have no more variance per octave (Cahalan & Joseph 1989 find the break in the size
// distribution near 1 km; Neggers, Jonker & Siebesma 2003 the same in simulated cumulus fields). Larger scales only
// gather the cells into groups and streets (clustering), so most clouds are a few hundred metres to two kilometres
// across, as over land on a fair day, not slabs of ten.
// The same weather map as Nubis (Schneider 2015, 2017) and Horizon Zero Dawn, built from fractal Perlin noise (billowy
// at the fine scales, where the heaps are rounded), warped a little, plus a slow modulation that gathers the clouds
// into groups and streets along the wind (the rolls of the boundary layer, a few km apart) and leaves clear tracts.
// Stored per texel (the tile is 38 km):
//   r: the field F; b: the field of its octaves down to 1.2 km alone (the bodies of the clouds, not the lumps on
//   them), which sets the height of a cloud's dome, and g: that field's |grad| (per km), from which weather() finds
//   how far a point lies inside its cloud;
//   a: the regime of the boundary layer, from stratiform (low) to deep convection (high), over ~19 km regions.
const TILE = ${WEATHER_TILE_M}.0;
fn clustering(q: vec2f) -> f32 {
  let groups = perlinFbm(vec3f(q, 0.37), 3, 4, 80u);                                    // ~13 km: cloudy and clear tracts
  let warp = perlinFbm(vec3f(q, 0.53), 2, 3, 81u) - 0.5;
  let street = 0.5 + 0.5 * cos(6.2831853 * (12.0 * q.y + 3.0 * warp));                  // rolls along the wind, ~3 km apart
  let streets = smoothstep(0.45, 0.75, perlinFbm(vec3f(q, 0.81), 2, 3, 82u));           // where the rolls organise the field
  return sat(groups * 1.9 - 0.45) * mix(0.8, 0.25 + 1.1 * street, streets);
}
// amplitude of octave k (period 9.5 km / 2^k): flat to the 2.4 km octave's level above it, -5/3 below it
fn octAmp(k: i32) -> f32 { return select(pow(0.79, f32(k - 2)), select(0.6, 0.3, k == 0), k < 2); }
// the field at uv0 (0..1 over the tile) from its first n octaves; normalised by the sum over all seven
fn field(uv0: vec2f, n: i32) -> f32 {
  // domain warp: outlines that wander and fold on the scale of a kilometre
  let wp = vec3f(uv0 * 6.0, 0.5);
  let uv = uv0 + 0.02 * vec2f(perlin(wp, 6, 301u), perlin(wp + vec3f(0.0, 0.0, 1.0), 6, 302u));
  var sum = 0.0; var nrm = 0.0;
  for (var k = 0; k < 7; k++) {
    let a = octAmp(k);
    nrm += a;
    if (k >= n) { continue; }
    let per = 4 << u32(k);                                       // 9.5 km down to 150 m
    let p = perlin(vec3f(uv * f32(per), 0.37 * f32(k)), per, 320u + u32(k));
    let b = mix(p, 0.5 - 2.0 * abs(p), select(0.0, 0.55, k >= 2));     // (billows: rounded heaps at the small scales)
    sum += a * b;
  }
  // (the billowed octaves are not centred, 0.5 - 2|p| averages about +0.1: the offset takes their mean out and the gain
  // keeps the field's spread, so a day's cover cuts the same share of the sky as before the spectrum changed)
  return 0.436 + 1.37 * sum / nrm + 0.3 * (clustering(fract(uv0)) - 0.35);
}
@compute @workgroup_size(8, 8) fn genWeather(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.xy;
  let uv0 = (vec2f(id) + 0.5) / ${WEATHER_RES}.0;
  let regime = perlinFbm(vec3f(uv0, 0.31), 2, 3, 95u);
  let F = sat(field(uv0, 7));
  // the cloud bodies' field (no finer than 1.2 km) around this point, four texels (148 m) each way
  let h = 4.0 / ${WEATHER_RES}.0;
  let hk = h * TILE * 0.001;
  let c0 = field(uv0, 4);
  let fx0 = field(uv0 - vec2f(h, 0.0), 4); let fx1 = field(uv0 + vec2f(h, 0.0), 4);
  let fz0 = field(uv0 - vec2f(0.0, h), 4); let fz1 = field(uv0 + vec2f(0.0, h), 4);
  let grad = vec2f(fx1 - fx0, fz1 - fz0) / (2.0 * hk);
  textureStore(outWeather, id, vec4f(F, length(grad), c0, regime));
}`;

// ---- density ----------------------------------------------------------------------------------------------
// Needs: cu, shapeTex, weatherTex, noiseTex, terrTex, rep.
const DENSITY_BASE = /* wgsl */`
const RP = 6360000.0;
// What weather() found at the point it last looked at, for baseDensity() and the lighting:
// gH: the depth (m) the clouds reach in the region: their billows scale with it (a regional value, smooth over
// kilometres: the shape noise is sampled at a scale set by it, and one that varied from cloud to cloud would shear the
// noise into vertical streaks);
var<private> gH: f32 = 1500.0;
// gX, gXb, gG: the
// field's excess over the cut, its smooth part's, and their gradient (per km) there; gT: the height of the cloud's dome over this point (m); gA: the
// amplitude of its billows (m);
var<private> gX: f32 = 0.0;
var<private> gG: f32 = 1.0;
var<private> gXb: f32 = 0.0;
// the height of the cloud over the point at the height domeDist() last looked at (the fine lobes of the base count)
var<private> gTz: f32 = 0.0;
// and the horizontal distance in from that slice's outline (m)
var<private> gAh: f32 = 0.0;
var<private> gT: f32 = 0.0;
var<private> gA: f32 = 100.0;
var<private> gHr: f32 = 1500.0;
// the height of the cloud over the point (m), at least 100 m (its height fraction gZ is taken over it)
var<private> gC: f32 = 1000.0;
// stratocumulus: its share here, the distance in from the seam of its cell (m) and the sheet's thickness there (m)
var<private> gSc: f32 = 0.0;
var<private> gScD: f32 = 0.0;
var<private> gScT: f32 = 300.0;
// What baseDensity() found: gE, the envelope's signed distance (m, > 0 inside; billows not counted); gS, the same with
// the billows, how deep inside the cloud's surface the point lies; gZ, its height in its cloud (0 base, 1 dome top).
var<private> gE: f32 = -1e4;
var<private> gS: f32 = -1e4;
var<private> gZ: f32 = 0.0;
// gRe: how far (m) erode() moves the surface about its mean
var<private> gRe: f32 = 120.0;
// The land under the clouds: x its height, y the altitude below which it hides the sun (the shadow of the peaks at a
// low sun), z how strongly the relief here lifts air into cloud (0 over the valley, 1 over the high ridges).
fn terrAt(xz: vec2f) -> vec3f {
  let uv = (xz - cu.terr.xy) / cu.terr.z;
  if (cu.terr.w <= 0.0 || any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return vec3f(-1e4, -1e4, 0.0); }
  // (fading out toward the map's edge: a step in the lift there would cut every cloud across it with a straight wall)
  let t = textureSampleLevel(terrTex, rep, uv, 0.0).xyz;
  return vec3f(t.xy, t.z * (1.0 - smoothstep(0.7, 1.0, max(abs(uv.x - 0.5), abs(uv.y - 0.5)) * 2.0)));
}
// the field's excess over the cut at which a cumulus reaches the full depth of its regime
const CORE_E = 0.15;
const SHAPE_TILE = 3000.0;
const DETAIL_TILE = 1600.0;
const WEATHER_TILE = ${WEATHER_TILE_M}.0;
// The cloud cell over xz, as a solid (Nubis Cubed, Schneider 2022/2023: a cloud is modelled as a 3D volume with a
// signed distance to its surface, not as a 2D coverage map extruded upward and nibbled by noise; extruded, every cloud
// had vertical, ribbed walls, flat shards and hanging teeth). The weather map gives the cloud's footprint and, from
// the field's smooth part, the height of its dome; weather() sets the globals above, from which domeDist() gives the
// distance to the dome and baseDensity() lets billows grow out of it in 3D. Returns x: 0..1 in from the footprint's edge (0 at it, 1 200 m in), y: the highest
// height, as a fraction of the layer, the cloud and its billows reach here.
// Two genera share the low layer by region, by the regime of the boundary layer: stratocumulus where a strong
// inversion caps it and spreads the convection into a sheet, cumulus elsewhere, deeper where the air is less stable
// (low cloud follows the lower troposphere's stability: Klein & Hartmann 1993; Wood 2012).
fn weather(xz: vec2f) -> vec2f {
  let uv = (xz + cu.wind.xy) / WEATHER_TILE;
  let w = textureSampleLevel(weatherTex, rep, uv, 0.0);
  // Orographic lift: on a fair day the slopes heat first and push air up the ridges, so cumulus forms over the
  // mountains and the valley floor between them stays clearer. (It moves the threshold smoothly, so a cloud swells
  // or thins across the slope and is never cut.)
  let cov = cu.layer.w + 0.3 * terrAt(xz).z - 0.08;
  // The cover cuts the fractal field: e, how far the field is above the cut, is zero at a cloud's edge; eb, the same
  // for the field's smooth part (its octaves down to 1.2 km, the bodies of the clouds, not the lumps on them).
  let cut = mix(0.81, 0.40, sat(cov));
  let e = w.r - cut;
  let eb = w.b - cut;
  let g = max(w.g, 0.05);
  // How far in from its edge this point lies (m, negative outside): Newton's step to the level e = 0.
  let dIn = clamp(1000.0 * e / g, -3000.0, 3000.0);
  // A cumulus rises highest over the core of its cell: its dome is the smooth field's level sets at cuts rising with
  // height (the coverage remapped by the height gradient, Schneider 2015, 2017), so each slice is the outline of the
  // field at a higher level, smaller and rounder toward the top. The height over a point: Hr q (2 - q), q = eb / E0,
  // up to the depth Hr the regime lets convection reach (humilis to congestus), which only the strongest cores
  // climb to. (Small and medium cumulus end about as deep as they are wide, Plank 1969, J. Appl. Meteor. 8.) The
  // field's fine octaves, the fractal outline of the footprint, are a property of the base, where the cloud condenses
  // out of the eddies of the boundary layer below it; raised with the dome they made every 150 m lobe a tower the full
  // depth of the cloud, and every edge a row of teeth. They fade over the lowest few hundred metres (domeDist).
  let Hr = mix(420.0, 2180.0, smoothstep(0.33, 0.9, w.a));
  let q = sat(eb / CORE_E);
  gH = Hr; gHr = Hr; gX = e; gXb = eb; gG = g;
  gT = Hr * q * (2.0 - q);
  gC = max(gT, 250.0);
  // The billows scale with the cloud (a cauliflower is lumps within lumps, the first about a third of the cloud
  // across: Schneider 2017 builds the cumulus top from Worley billows), from its height over this point; a small cloud
  // (a lobe of the base's fine octaves) is a heap of a few billows, not a sheet with ripples on it.
  gA = clamp(0.3 * max(gT, 350.0), 40.0, 450.0);
  gSc = 0.0;
  let depth = max(cu.layer.y - cu.layer.x, 1.0);
  var c = vec2f(smoothstep(0.0, 200.0, dIn), min((max(gT, 300.0) + gA + 95.0) / depth, 1.0));   // (95: the most erode() grows it)
  // Stratocumulus: closed mesoscale cells (Wood & Hartmann 2006, J. Climate 19), each a lump of cloud thickest in its
  // middle and thinning toward the seams between cells, which open into gaps where the cover is low (from below:
  // darker centres, brighter seams). Cells of about 2 km with smaller ones among them (over land, where the
  // boundary layer is shallower than at sea, the cells are smaller than the marine 10-30 km), their outlines lumpy
  // with the 300 m elements a cell is built of; a layer 200-450 m deep.
  let sc = smoothstep(0.66 - 0.4 * cu.genus.x, 0.76 - 0.4 * cu.genus.x, 1.0 - w.a);
  if (sc > 0.0) {
    let q = xz + cu.wind.xy;
    let cell = 1.0 - 0.6 * textureSampleLevel(noiseTex, rep, q / 48000.0 + vec2f(0.37, 0.61), 0.0).g - 0.25 * textureSampleLevel(noiseTex, rep, q / 19200.0 + vec2f(0.82, 0.24), 0.0).g
      - 0.15 * textureSampleLevel(noiseTex, rep, q / 6900.0 + vec2f(0.15, 0.93), 0.0).g;
    let gr = textureSampleLevel(noiseTex, rep, q / 61000.0 + vec2f(0.13, 0.29), 0.0).r;
    let seam = 0.62 - 0.22 * sat(cov) - 0.15 * (gr - 0.5);
    gSc = sc;
    // (in from the seam: the cell's field rises from the seam to its middle over about half a cell, ~1 km)
    gScD = 1000.0 * (cell - seam) / max(0.9 - seam, 0.05);
    gScT = (200.0 + 250.0 * gr) * (0.35 + 0.65 * smoothstep(seam, 0.9, cell));
    gA = mix(gA, 0.3 * gScT, sc);
    gC = mix(gC, gScT, sc);
    gH = mix(gH, 700.0, sc);
    c = mix(c, vec2f(smoothstep(seam, seam + 0.06, cell), (gScT + gA + 95.0) / depth), sc);
  }
  return c;
}
// Vertical profile under a top at the height fraction top (the rain deck's sheet).
fn heightProfile(hf: f32, top: f32) -> f32 {
  let x = hf / max(top, 1e-3);
  return smoothstep(0.0, 0.05, hf) * sat(1.0 - x * x);
}
// The water a cloud holds grows with height above its base: air rising from the condensation level condenses about
// 2 g/m^3 of liquid per km (the adiabatic rate; cumulus and stratocumulus hold a large fraction of it, Wood 2012,
// Mon. Wea. Rev. 140), with the droplets' number set at the base, so the extinction, which goes as the liquid water
// to the 2/3 power at a fixed number of droplets (Brenguier et al. 2000, J. Atmos. Sci. 57), climbs from nothing at
// the base as (z / z1)^(2/3). In continental air, a few hundred to a thousand droplets per cm^3 (Squires 1958,
// Tellus 10), the 0.25 g/m^3 of z1 = 120 m above the base make the density's nominal extinction, 0.08 /m
// (beta = 2 pi N r^2 for ~600 per cm^3); it is held at 1.4 times that above 190 m (entrainment keeps cores well below
// adiabatic: a cumulus of 1 km gets an optical depth of about 100 at full density, a stratocumulus sheet of 300 m
// about 30, as measured, Wood 2012). The lowest tens of metres are a translucent fringe, not a wall cut flat at the
// condensation level. Toward a cloud's margin, where it mixes with the dry air around it (the evaporating shell of a
// cumulus, Heus & Jonker 2008, J. Atmos. Sci. 65), its water is diluted and the visible base rises (here by up to
// 100 m at the edge, over the outer part of the margin), so from below a cloud's underside curves up into its edges
// instead of meeting vertical sides at a corner. A factor on the extinction, applied after the erosion. (Not in a
// closed rain deck: its base is the precipitating, ragged underside of a deep layer.)
// A small cumulus is nearly all margin: a few hundred metres deep it holds a fifth to a third of the adiabatic water, one
// of a kilometre and more keeps its core. So the small ones are thin, soft and see-through at the edge, not little
// copies of the big ones in white plaster.
fn stout() -> f32 { return max(smoothstep(250.0, 1300.0, gC), gSc); }
fn adiabatic(h: f32, wx: vec2f) -> f32 {
  let m = 1.0 - wx.x;
  let zb = h - cu.layer.x - 100.0 * m * m;
  return mix(pow(clamp(zb / 120.0, 0.0, 1.6), 0.6667) * mix(0.3, 1.0, stout()), 1.0, cu.extra.z);
}
// The cloud's envelope without its billows, a signed distance (m, > 0 inside) at height z above the base. The slice
// at z is where the field's excess passes ez, the cut whose dome reaches z (the inverse of Hr q (2 - q)): a, the
// horizontal distance to that outline (Newton's step on the field), b, the vertical one to the dome over this point;
// inside, the distance to a sloping surface whose horizontal and vertical offsets are a and b, ab / sqrt(a^2 + b^2).
// A stratocumulus cell is a sheet gScT thick, thinning to its seams. The base is not part of it (baseDensity cuts the
// base flat after the billows).
fn domeDist(z: f32) -> f32 {
  // (the fine octaves fade out over the lowest 450 m: lobes and bays of the base about as tall as they are wide)
  let ef = mix(gXb + 0.7 * (gX - gXb), gXb, smoothstep(0.0, 450.0, z));
  let qf = sat(ef / CORE_E);
  gTz = gHr * qf * (2.0 - qf);
  let ez = CORE_E * (1.0 - sqrt(1.0 - sat(z / gHr)));
  let a = clamp((ef - ez) * 1000.0 / gG, -3000.0, 3000.0);
  let b = gTz - z;
  gAh = mix(a, gScD, gSc);
  // (outside: the nearer of the two, the vertical one only over a column that holds cloud)
  var s = a;
  if (a > 0.0 && b > 0.0) { s = a * b * inverseSqrt(a * a + b * b); } else if (ef > 0.0) { s = max(a, b); }
  if (gSc > 0.0) { s = mix(s, min(gScD, gScT - z), gSc); }
  return s;
}
// Density 0..1 at altitude h (hf: 0 at the layer's base, 1 at its top), after weather() at xz.
// Cumulus (Schneider 2017; Nubis Cubed, Schneider 2022): the dome is the cloud's low-frequency form, and billows grow
// out of it as a displacement of its surface by the Perlin-Worley shape volume, in metres and in 3D, so the outline
// of every slice is its own (no extrusion) and the surface is round lumps on lumps: the Worley bands, whose value
// falls off with the distance to a feature point, are unions of spheres when cut at a level. The billows are full
// height on the dome's crown and flanks, the cauliflower of a growing cumulus, and fade toward the base, which is flat
// and level: the cumulus of a field all condense at the one lifting condensation level, the height where air lifted
// from the ground reaches saturation (about 125 m per degree of dew-point depression, Espy), so their bases lie within
// some tens of metres of one plane (Stull, Meteorology for Scientists and Engineers, ch. 5; Wallace & Hobbs 2006).
// The density then rises over the outer ~100 m of the surface, which the detail erosion frays (erode()).
fn deckSheet(s: vec4f, hf: f32) -> f32 {
  let fbm = s.g * 0.45 + s.b * 0.35 + s.a * 0.2;
  return heightProfile(hf - 0.11 * s.g, 0.86) * (0.035 + 0.5 * sat(fbm * 1.6 - 0.35));
}
fn baseDensity(xz: vec2f, h: f32, hf: f32, wx: vec2f) -> f32 {
  let over = cu.extra.z;
  if (over == 1.0) {
    // closed deck: the cumulus heaps vanish and only the uneven sheet remains, whose density needs no weather field
    // or dome (its callers skip weather() and adiabatic() too)
    let q = vec3f(xz.x + cu.wind.x, h, xz.y + cu.wind.y) / SHAPE_TILE;
    return deckSheet(textureSampleLevel(shapeTex, rep, q.xzy, 0.0), hf);
  }
  let z = h - cu.layer.x;
  let dome = domeDist(z);
  gE = min(dome, z);
  gS = gE;
  gZ = sat(z / gC);
  gRe = clamp(gC * 0.34, 90.0, 210.0);
  let grow = 0.45 * gRe;
  if (over <= 0.0 && gE < -gA - grow) { return 0.0; }
  let fs = mix(clamp(1500.0 / max(gH, 150.0), 1.0, 4.0), 1.0, over);
  let q = vec3f(xz.x + cu.wind.x, h, xz.y + cu.wind.y) * fs / SHAPE_TILE;
  let s = textureSampleLevel(shapeTex, rep, q.xzy, 0.0);
  // billows of ~1 km, 500 m and 250 m (at fs = 1) on the large Perlin-Worley swell; little at the base
  let B = s.r * 0.15 + s.g * 0.3 + s.b * 0.35 + s.a * 0.2;
  let n = clamp(remap(B, 0.37, 0.61, -1.0, 1.0), -1.0, 1.0);
  let amp = gA * mix(0.6, 1.0, smoothstep(0.0, 0.4, gZ));
  // Pockets of drier air lift the condensation level. A gradual
  // transition in density keeps a single long step through the fringe
  // translucent, especially when looking almost along the cloud base.
  let lift = (s.r - 0.38) * 135.0 + (s.a - 0.5) * 61.0;
  gS = min(dome + amp * n + grow, z - lift);
  let shell = sat(gS / clamp(gC * 0.36, 130.0, 300.0));
  let lumps = shell * (0.4 + 0.6 * shell);
  if (over <= 0.0) { return lumps; }
  // A rain deck is not a slab. It is a continuous sheet of uneven thickness (thin, bright places and heavy, dark
  // ones) whose base rises and falls by a few hundred metres, with the heavier lumps hanging down from it.
  // Under a closed deck the fair-weather heaps are gone, not showing through it: rain cools the air below the cloud
  // to saturation and the ground no longer heats it, so the boundary layer is stable and no cumulus rise from it (the
  // deck is the stratiform cloud of a widespread, slow ascent, Houze, "Cloud Dynamics", 2014, ch. 6).
  return max(lumps * (1.0 - over), over * deckSheet(s, hf));
}`;
// Needs: cu, noiseTex, rep. The mid sheet's optical depth (also shades the ground through the shadow map).
const SHEET_TAU = /* wgsl */`
// a level of the noise texture's mip chain that matches a pixel's footprint at distance t on a pattern of texel tx (m)
fn sheetLod(t: f32, tx: f32) -> f32 { return log2(max(t * 0.0012 / tx, 1.0)); }
// Optical depth of the mid sheet at xz: altocumulus (rounded cells a few hundred metres across, in rows across the
// shear, in patches) and altostratus (a grey veil of slowly varying thickness), each in its own regions of the sky.
fn midTau(xz: vec2f, lv: f32) -> f32 {
  if (cu.genus.y <= 0.0 && cu.genus.z <= 0.0) { return 0.0; }
  let wp = xz + cu.wind.xy * 0.7;
  let reg = textureSampleLevel(noiseTex, rep, wp / 95000.0 + vec2f(0.41, 0.17), 0.0).r;
  var tau = 0.0;
  let ac = smoothstep(0.78 - 0.3 * cu.genus.y, 0.9 - 0.3 * cu.genus.y, reg) * sat(cu.genus.y * 4.0);   // (a patch of altocumulus is uncommon on a fair-weather day)
  if (ac > 0.0) {
    let q = vec2f(dot(wp, vec2f(0.8, 0.6)) * 0.8, dot(wp, vec2f(-0.6, 0.8)) * 1.2) / 9000.0;
    // (two sizes of cell, so the field is not a mosaic of equal chips: floccus tufts of a few hundred metres beside
    // the larger rounded cells)
    let cell = 1.0 - 0.65 * textureSampleLevel(noiseTex, rep, q + vec2f(0.21, 0.83), lv).g - 0.35 * textureSampleLevel(noiseTex, rep, q * 2.3 + vec2f(0.57, 0.11), lv + 1.2).g;
    let thin = textureSampleLevel(noiseTex, rep, wp / 21000.0 + vec2f(0.7, 0.2), 0.0).r;
    // (the cells shrink and part toward the patch's edge)
    tau += pow(smoothstep(0.0, 1.0, cell - (1.0 - ac) * 0.6 + (thin - 0.5) * 0.3), 1.5) * 4.5;
  }
  let asv = smoothstep(0.78 - 0.3 * cu.genus.z, 0.88 - 0.3 * cu.genus.z, 1.0 - reg) * sat(cu.genus.z * 4.0);
  if (asv > 0.0) {
    // an even veil, faintly banded along the wind
    let v = textureSampleLevel(noiseTex, rep, wp / 70000.0 + vec2f(0.13, 0.57), 0.0).r;
    let band = textureSampleLevel(noiseTex, rep, vec2f(dot(wp, vec2f(0.8, 0.6)) / 40000.0, dot(wp, vec2f(-0.6, 0.8)) / 6000.0), lv).r;
    tau += asv * (3.0 + 4.0 * v + 2.0 * (band - 0.5));
  }
  return tau;
}`;
// Needs DENSITY_BASE and detailTex.
const DENSITY_DETAIL = /* wgsl */`
// High-frequency erosion (Schneider 2015, 2017): Worley fbm eats into the edges of the base shape, wispy (Worley) at
// the base where the air is rising into the cloud and billowing (inverted Worley) toward the cauliflower top, by the
// height in the cloud's own depth (gZ, from baseDensity: Nubis inverts the detail over the cloud's height gradient,
// not the layer's); a Perlin gradient swirls it. Thin edges go, dense cores stay. Faded out with distance, where a
// pixel covers more.
fn erode(b: f32, xz: vec2f, h: f32, hf: f32, dist: f32) -> f32 {
  let q = vec3f(xz.x + cu.wind.x * 1.3, h - cu.wind.w, xz.y + cu.wind.y * 1.3) / DETAIL_TILE;
  let sw = textureSampleLevel(detailTex, rep, q.xzy * 0.37, 0.0).a;
  let dn = textureSampleLevel(detailTex, rep, q.xzy + (sw - 0.5) * vec3f(0.17, -0.09, 0.12), 0.0).rgb;
  var v = dn.r * 0.49 + dn.g * 0.36 + dn.b * 0.15 - 0.5;
  // Close by, an octave finer still (lumps of 15 to 50 m, swirled by the same gradient): a cloud a kilometre overhead
  // spans half the sky, and without it its edge is as smooth as a snow patch.
  let close = 1.0 - smoothstep(3500.0, 9000.0, dist);
  if (close > 0.0) {
    let fine = textureSampleLevel(detailTex, rep, q.xzy * 3.7 + (sw - 0.5) * vec3f(0.5, 0.4, -0.3), 0.0).rg;
    v += close * 0.6 * (fine.r * 0.6 + fine.g * 0.4 - 0.5);
  }
  let f = sat(0.5 + 2.35 * v);
  var zc = hf * 4.0;
  if (cu.extra.z != 1.0) { zc = mix(gZ, hf * 4.0, cu.extra.z); }
  let dm = mix(f, 1.0 - f, smoothstep(0.1, 0.5, zc));
  // (a closed rain deck is amorphous: its thin, even sheet would be eaten through to the sky by the erosion that
  // gives a cumulus its edges, so under it only the ragged base keeps a little)
  let e = 0.92 * (1.0 + 0.3 * sat(1.0 - zc * 4.0)) * (1.0 - smoothstep(0.5, 0.95, b)) * dm * (1.0 - smoothstep(30000.0, 60000.0, dist)) * (1.0 - 0.85 * cu.extra.z * sat(1.0 - hf * 3.0) - 0.97 * cu.extra.z * sat(hf * 3.0));
  let deck = sat(remap(b, e, 1.0, 0.0, 1.0));
  if (cu.extra.z >= 1.0) { return deck; }
  // A heap's surface is displaced by the detail, in metres, over a reach that scales with the cloud (gRe; the dome was
  // grown by its mean in baseDensity, so the cloud keeps its size), and is dense within tens of metres of that
  // surface where the cloud is stout, over the whole of a small one's margin. (Eaten out of a density that ramps over
  // hundreds of metres, the same detail barely moves the outline of a big one.)
  let far = smoothstep(20000.0, 45000.0, dist);
  let d1 = sat((gS - gRe * mix(dm, 0.45, far)) / (mix(170.0, 45.0, stout()) + 0.004 * dist));
  return mix(d1 * (0.45 + 0.55 * b), deck, cu.extra.z);
}`;

// ---- marching ----------------------------------------------------------------------------------------------
// Needs: cu, au, transTex, skyTex, irrCube, noiseTex, cloudShadowTex, terrTex, lin, rep + density chunks and
// WGSL_CLOUD_MAP.
const MARCH = /* wgsl */`
// distance along a ray from altitude h0 (direction cosine mu) to the shell at altitude hs over a curved planet, or -1
fn shellT(h0: f32, mu: f32, hs: f32) -> f32 {
  let dh = hs - h0;
  let disc = mu * mu + 2.0 * dh / RP;
  if (disc < 0.0) { return -1.0; }
  let s = sqrt(disc);
  if (dh > 0.0) { return select(RP * (s - mu), 2.0 * dh / (mu + s), mu > 0.0); }
  if (mu >= 0.0) { return -1.0; }
  return RP * (-mu - s);
}
// Water-droplet phase function: Jendersie & d'Eon's 2023 fit of Mie scattering for 20 um droplets, a Henyey-Greenstein
// spike (the diffraction peak that makes the silver lining) blended with a Draine lobe (the broad body and the glory
// toward the antisolar point). k < 1 flattens both lobes for the higher scattering orders (Wrenninge 2013).
fn draine(c: f32, g: f32, a: f32) -> f32 {
  let g2 = g * g;
  let x = max(1.0 + g2 - 2.0 * g * c, 1e-4);
  return (1.0 - g2) * (1.0 + a * c * c) / (4.0 * PI * (1.0 + a * (1.0 + 2.0 * g2) / 3.0) * x * sqrt(x));
}
fn cloudPhase(c: f32, k: f32) -> f32 { return mix(hg(c, 0.9946 * k), draine(c, 0.5938 * k, 27.11), 0.4982); }
${WGSL_SUN_AT}
${WGSL_SKY_RAD}
// Frame constants shared by every pixel in a workgroup: these depend only on the frame's sun, camera altitude,
// probe and layer heights, never on the pixel's ray.
var<workgroup> wFC: array<vec4f, 6>;
fn initFrameConsts(lane: u32) {
  if (lane == 0u) {
    let Ls = au.sunDir.xyz;
    let ambUp = textureSampleLevel(irrCube, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
    let hzd = normalize(vec3f(Ls.x, 0.0, Ls.z) + vec3f(1e-4, 0.0, 0.0));
    let side = (textureSampleLevel(irrCube, lin, hzd, 0.0).rgb + textureSampleLevel(irrCube, lin, -hzd, 0.0).rgb) * 0.25;
    let sunT = sunAtAlt(cu.layer.y);
    let sunB = sunAtAlt(cu.layer.x);
    let skyUp = skyRad(vec3f(0.0, 1.0, 0.0));
    let gnd = vec3f(0.11) * (sunB * max(Ls.y, 0.0) / PI + ambUp);
    let topE = sunT * max(Ls.y, 0.0) + skyUp * PI;
    // (6500-6800 K from below, the middle of the measured range of overcast skies: Lee & Hernandez-Andres 2005, Appl. Opt. 44)
    let glow = mix(vec3f(luma(topE)), topE, 0.12) * vec3f(0.975, 1.0, 1.04) / PI;
    wFC[0] = vec4f(ambUp, 0.0); wFC[1] = vec4f(side, 0.0); wFC[2] = vec4f(gnd, 0.0);
    wFC[3] = vec4f(sunT, 0.0); wFC[4] = vec4f(sunB, 0.0);
    // The low rain deck returns some of the upward spill beyond the immediate
    // pool of floodlights. The varying depth of the deck still modulates it.
    wFC[5] = vec4f(glow + vec3f(0.45, 0.615, 0.89) * au.sunDir.w, 0.0);
  }
  workgroupBarrier();
}
// Optical depth toward the sun: short steps first (self-shadowing of the cauliflower), then growing ones out to a few
// kilometres (the shadow of the cloud's bulk and of its neighbours).
// fine: through the eroded density the eye sees (dist: of the point from the camera). Through the base shape alone,
// the surface of a cloud lies inside a shell of cloud the eye never sees, and no face of it is ever sunlit.
// A long step reads the cloud prefiltered over its own length: the envelope with a ramp as wide as the step, the
// billows averaged out (Schneider 2015 reads only the low-frequency shape for the long-distance sample; Hillaire 2016
// marches the light through coarser data as its steps grow). A point sample of the full density on a step of several
// hundred metres is all or nothing, and the temporal average of the transmittance exp(-od) over such samples is
// biased toward light (Jensen's inequality: the mean of exp(-od) exceeds exp(-mean od)): a step that half the time
// landed in the cloud's top and half the time above it let half the sun through the whole cloud, and the bases of
// thick cumulus glowed as if they were thin.
fn lightOD(p: vec3f, L: vec3f, n: i32, fine: bool, dist: f32, jit: f32) -> f32 {
  var od = 0.0; var t = 0.0; var seg = 18.0;
  let grow = pow(222.0, 1.0 / f32(n));          // (n steps reach about 4 km)
  for (var i = 0; i < n; i++) {
    let q = p + L * (t + seg * (0.15 + 0.7 * jit));
    if (q.y > cu.layer.y || q.y < cu.layer.x) { break; }
    let hf = (q.y - cu.layer.x) / (cu.layer.y - cu.layer.x);
    var wq = vec2f(0.0);
    if (cu.extra.z < 1.0) { wq = weather(q.xz); }   // (a closed deck has no weather field)
    var d = 0.0;
    if (seg < 240.0 || cu.extra.z > 0.0) {
      d = baseDensity(q.xz, q.y, hf, wq);
      // (the erosion only where it can shade: the lumps of the surface within ~250 m; beyond, the body's bulk)
      if (fine && d > 0.0 && t < 250.0) { d = erode(d, q.xz, q.y, hf, dist); }
    } else {
      let z = q.y - cu.layer.x;
      d = sat(0.5 + min(domeDist(z), z) / (0.7 * seg));
    }
    if (cu.extra.z < 1.0) { d *= adiabatic(q.y, wq); }
    od += d * seg;
    t += seg; seg *= grow;
  }
  return od;
}
// The mid sheet, seen from below and lit through itself: the droplets' forward lobe through its thin parts and the
// diffuse transmission of its thick ones (two-stream, 1 / (1 + 0.1 tau)), each dimmed where more cloud lies toward
// the sun (the sunward side of each altocumulus cell is lit, the far side shaded), and the sky's light. Premultiplied
// radiance in rgb, coverage in a.
fn midSheet(rd: vec3f, ambUp: vec3f, ambX: vec3f) -> vec4f {
  if (rd.y <= 0.0 || cu.genus.y + cu.genus.z <= 0.0 || cu.cam.y >= cu.alts.x) { return vec4f(0.0); }
  let t = shellT(cu.cam.y, rd.y, cu.alts.x);
  let xz = cu.cam.xz + rd.xz * t;
  let lv = sheetLod(t, 7000.0 / ${NOISE_RES}.0);
  let tau = midTau(xz, lv);
  if (tau <= 0.01) { return vec4f(0.0); }
  let L = au.sunDir.xyz;
  let lh = L.xz / max(length(L.xz), 1e-3) * min(150.0 / max(L.y, 0.12), 900.0);
  let tauS = midTau(xz + lh, lv);
  let c = dot(rd, L);
  let sun = sunAtAlt(cu.alts.x);
  let a = 1.0 - exp(-tau);
  let mu0 = max(L.y, 0.0) * 0.8 + 0.2;              // (a low sun still lights the lumps' sides)
  let td = 1.0 / (1.0 + 0.1 * tau);
  var col = sun * (cloudPhase(c, 0.8) * exp(-0.6 * tauS) + mu0 / PI * td * exp(-0.15 * tauS)) * a;
  col += (ambUp * 0.5 * td + ambX) * a;
  let fade = exp(-t / 90000.0) * smoothstep(0.0, 0.04, rd.y);
  return vec4f(col, a) * fade;
}
// The high sheet, ice: cirrus (fibrous streaks in drifting patches), cirrocumulus (fine grains in patches beside them)
// and cirrostratus (a thin veil, with the 22-degree halo of its hexagonal crystals around the sun), lit at their own
// altitude (a forward lobe and the sky). Premultiplied radiance in rgb, coverage in a.
fn highSheet(rd: vec3f, ambUp: vec3f, ambX: vec3f) -> vec4f {
  if (rd.y <= 0.0 || cu.misc.w + cu.genus.w <= 0.0) { return vec4f(0.0); }
  let t = shellT(cu.cam.y, rd.y, cu.alts.y);
  let wp = cu.cam.xz + rd.xz * t + cu.wind.xy * 0.4;
  let pm = textureSampleLevel(noiseTex, rep, wp / 210000.0 + vec2f(0.13, 0.71), 0.0);
  // cirrus: the streaks run along a direction that wanders over the sky (Perlin fbm stretched across it, at a level
  // of the mip chain that matches the footprint of a pixel so the far sheet does not shimmer)
  var aci = 0.0;
  let cover = smoothstep(0.385, 0.67, pm.r) * cu.misc.w;
  if (cover > 0.001) {
    let ang = 0.6 + (pm.r - 0.5) * 0.52;
    let w = vec2f(cos(ang), sin(ang));
    let q = wp / 26000.0;
    let p = vec2f(dot(q, w), dot(q, vec2f(-w.y, w.x)) * 3.6 + 0.084 * pm.a);
    let lv = log2(max(t * 0.0018 / 25.0, 1.0));
    let a = textureSampleLevel(noiseTex, rep, p, lv).r;
    let b = textureSampleLevel(noiseTex, rep, p * vec2f(2.3, 1.7) + vec2f(0.31, 0.77), lv + 0.5).r;
    aci = smoothstep(0.44, 0.73, a * 0.65 + b * 0.35) * cover * 0.49;
  }
  // cirrocumulus: rippled grains a few tens of metres across where the cirrus patches thin out (at a distance, where a
  // pixel covers many grains, their mean)
  var acc = 0.0;
  let ccReg = smoothstep(0.38, 0.41, pm.r) * (1.0 - smoothstep(0.43, 0.46, pm.r)) * smoothstep(0.45, 0.65, pm.b) * cu.misc.w;
  if (ccReg > 0.001) {
    let lvc = sheetLod(t, 700.0 / ${NOISE_RES}.0);
    let g = 1.0 - textureSampleLevel(noiseTex, rep, wp / 700.0 + vec2f(0.55, 0.15), lvc).g;
    let f = textureSampleLevel(noiseTex, rep, wp / 9000.0 + vec2f(0.2, 0.9), 0.0).r;
    // (grains of ~1 to 3 degrees, soft-edged and translucent: the sheet is a few tens of metres thick)
    acc = mix(smoothstep(0.3, 0.9, g), 0.25, sat(lvc / 4.0)) * smoothstep(0.3, 0.7, f) * ccReg * 0.5;
  }
  let acs = cu.genus.w * (0.08 + 0.2 * smoothstep(0.3, 0.7, pm.g));
  var alpha = 1.0 - (1.0 - aci) * (1.0 - acc) * (1.0 - acs);
  if (alpha <= 0.001) { return vec4f(0.0); }
  let L = au.sunDir.xyz;
  let c = dot(rd, L);
  let sun = sunAtAlt(cu.alts.y);
  var col = sun * (0.03 + 0.5 * hg(c, 0.75)) * mix(1.0, 0.7, alpha) + ambUp * 0.6 + ambX;
  // 22-degree halo: a sharp, faintly red inner edge and a diffuse outer skirt, in the veil only
  let th = acos(clamp(c, -1.0, 1.0));
  let halo = exp(-sq((th - 0.384) / 0.007)) * vec3f(1.0, 0.9, 0.8) + 0.35 * exp(-sq((th - 0.405) / 0.03));
  col += sun * 0.12 * halo * (acs / alpha);
  alpha *= exp(-t / 160000.0) * smoothstep(0.0, 0.05, rd.y);
  return vec4f(col * alpha, alpha);
}
// The sun's share of the light on the land under xz: the clouds' shadow map at the ground there (the transmittance
// toward the sun from the cloud base above it). The land a cloud's base sees is mostly the ground under the cloud,
// which is in the cloud's own shadow (offset by the sun's slant): lit as if in full sun, its reflection lit the base
// of every cumulus like a sunny meadow.
fn gndSun(xz: vec2f) -> f32 {
  if (cu.shadow.w <= 0.0) { return 1.0; }
  let gy = terrAt(xz).x;
  let gh = select(min(cu.cam.y, cu.layer.x - 1000.0), gy, gy > -1e3);
  let m = cloudMap(xz, gh, au.sunDir.xyz);
  return mix(1.0, m.x, m.y);
}
// Illuminance (lux) at p from the floodlit venue below: its lamps light the ground and the ground reflects about a
// fifth of that upward (with the few percent the floodlights spill above the horizontal), a Lambertian disc of the
// lit area's radius. On the beam from the disc toward p: E = F h / (pi (d^2 + r^2)^(3/2)), F the flux sent up, h the
// height above the disc, d the distance to its centre. This is what makes a cloud base or the haze over a lit
// venue glow at night (Kocifaj 2007, Applied Optics 46; overcast skies amplify skyglow up to tenfold, Kyba et al. 2011).
fn lampE(p: vec3f) -> vec3f {
  let d = p - cu.lamp.xyz;
  let q = dot(d, d) + cu.lamp.w * cu.lamp.w;
  return cu.lampF.rgb * (max(d.y, 0.0) / (PI * q * sqrt(q)));
}
// The mean of exp(-h / H) along a straight path between the heights a and b (km).
fn expMean(a: f32, b: f32, H: f32) -> f32 {
  let k = (b - a) / H;
  let e = exp(-a / H);
  if (abs(k) < 1e-2) { return e * (1.0 - 0.5 * k); }
  return e * (1.0 - exp(-k)) / k;
}
// Transmittance of the air between the camera and a cloud t metres along rd: the sky model's own medium (mediumAt), so
// a far cloud loses its blue before its red and melts into the sky drawn behind it. Two chords follow the curved
// planet, which keeps a ray near the horizon longer in the low haze than one chord would.
fn airTrans(rd: vec3f, t: f32) -> vec3f {
  let bR = exp(-au.p0.w / 8.0); let bM = exp(-au.p0.w / 1.2);
  var od = vec3f(0.0);
  var a = max(cu.cam.y * 0.001, 0.0);
  for (var i = 1; i <= 2; i++) {
    let s = t * 0.5 * f32(i);
    let b = max((cu.cam.y + rd.y * s + s * s / (2.0 * RP)) * 0.001, 0.0);
    let dM = bM * expMean(a, b, 1.2) + au.p0.y * expMean(a, b, au.p0.z);
    od += RAY_S * (bR * expMean(a, b, 8.0)) + vec3f((MIE_S + MIE_A) * dM);
    a = b;
  }
  return exp(-od * (t * 0.0005));
}
// col: premultiplied radiance and transmittance; front: where the cloud starts; ap: the sky's light added in front
// of the cloud by the air (aerial perspective), which a cloud's shadow on that air can take away
struct CloudHit { col: vec4f, front: f32, ap: vec3f }
// rd: unit view ray; n: primary steps; ls: light steps; jit: 0..1 start offset; ljit: 0..1 offset of the light
// march's samples within their steps (a sequence of its own: see trace)
// tMax: where the ray meets the land (a mountain reaching into the layer hides what lies behind it)
fn marchClouds(rd: vec3f, n: i32, ls: i32, jit: f32, ljit: f32, tMax: f32) -> CloudHit {
  var hit: CloudHit; hit.col = vec4f(0.0, 0.0, 0.0, 1.0); hit.front = 1e9; hit.ap = vec3f(0.0);
  let h0 = cu.cam.y; let mu = rd.y;
  let hb = cu.layer.x; let ht = cu.layer.y;
  let over = cu.extra.z;
  let ambUp = wFC[0].xyz;
  // the sky around the horizon, seen from the sides (after sunset the glowing west is what lights a cloud), and the
  // land below, lit by the sun and the sky
  let Ls = au.sunDir.xyz;
  let side = wFC[1].xyz;
  let gnd = wFC[2].xyz;
  let sunT = wFC[3].xyz;
  let sunB = wFC[4].xyz;
  // the sheets above the layer, the mid one in front of the high one
  var ms = vec4f(0.0); var hs = vec4f(0.0);
  if (tMax > 1e8) {
    if (cu.genus.y + cu.genus.z > 0.0) { ms = midSheet(rd, ambUp, side + gnd * 0.5); }
    if (cu.misc.w + cu.genus.w > 0.0) { hs = highSheet(rd, ambUp, side * 0.5); }
  }   // (above any land)
  // A sheet hides only the sky's light from beyond it: the air in front of it (below its altitude: about half of the
  // molecules for the mid sheet, two thirds for the high one, and nearly all of the haze) still scatters toward the eye.
  if (ms.a + hs.a > 0.0) {
    let sk = skyRad(rd);
    ms = vec4f(ms.rgb + sk * ms.a * (1.0 - 0.9 * exp(-cu.alts.x / 8000.0)), ms.a);
    hs = vec4f(hs.rgb + sk * hs.a * (1.0 - 0.9 * exp(-cu.alts.y / 8000.0)), hs.a);
  }
  let ci = vec4f(ms.rgb + (1.0 - ms.a) * hs.rgb, 1.0 - (1.0 - ms.a) * (1.0 - hs.a));
  let L = au.sunDir.xyz;
  // A closed deck (rain): what reaches its base has been scattered many times on the way down. It keeps the colour of
  // the light falling on the TOP of the layer (the sun up there and the sky above it, not the low sun reddened by
  // the air below) with most of its hue washed out, and arrives as an even glow: about a quarter of what fell on
  // the top comes out underneath. No beam of the sun survives, so the sun term loses its colour and its lobe too.
  var glow = vec3f(0.0); var deckAir = vec3f(0.0);
  if (over > 0.0) {
    glow = wFC[5].xyz;
    // The air under the deck is lit by the deck alone, so the sky toward the horizon is that air and not the clear
    // sky: under a uniform overcast the horizon has about a third of the zenith's luminance (the CIE standard
    // overcast sky, L = Lz (1 + 2 sin(elevation)) / 3; Moon & Spencer 1942). Lz from the irradiance probe, which holds
    // the deck as the camera sees it: under that distribution E / pi = 7 Lz / 9. (The lighting pass fogs the land
    // under the deck from the same probe and the same distribution, applyFog, so a slope that reaches into the deck
    // far off and the air in front of the deck beside it meet at one radiance. An Lz of its own here, from the deck's
    // optical depth over the camera, put the two a quarter apart, and every ridge inside the deck showed as a pale
    // patch near the horizon.)
    deckAir = ambUp * (9.0 / 7.0) * over * ((1.0 + 2.0 * max(mu, 0.0)) / 3.0);
  }
  // (rays that never reach the layer: the sky beyond, or under a deck the air below it)
  let miss = vec4f(mix(ci.rgb, deckAir, over), (1.0 - ci.a) * (1.0 - over));
  if (mu < 0.0 && shellT(h0, mu, 0.0) > 0.0) { if (tMax > 1e8) { hit.col = miss; } return hit; }
  var t0 = 0.0;
  if (h0 < hb) { t0 = shellT(h0, mu, hb); }
  var t1 = shellT(h0, mu, ht);
  if (t0 < 0.0 || t1 < 0.0 || t0 > 150000.0) { hit.col = select(vec4f(ci.rgb, 1.0 - ci.a), miss, tMax > 1e8); return hit; }
  t1 = min(min(t1, t0 + 60000.0), tMax);
  if (t1 <= t0) { hit.col = vec4f(ci.rgb, 1.0 - ci.a); return hit; }
  let cosT = dot(rd, L);
  // scattering orders as octaves (Wrenninge 2013): each keeps a share of the energy (a), sees a thinner cloud toward
  // the sun (b) and scatters more evenly (k). The first is the single scattering with the full droplet lobe.
  var ph: array<f32, ${OCTAVES}>;
  if (over < 0.999) {
    let ok = array<f32, ${OCTAVES}>(${OCT_K});
    for (var o = 0; o < ${OCTAVES}; o++) { ph[o] = cloudPhase(cosT, ok[o]) * pow(${OCT_A}, f32(o)); }
  }
  // Ambient: in-scattered light of the sky above (isotropic: half the radiance of the hemisphere it fills) toward the
  // tops, and of the sunlit land below toward the base.
  // (the land's light: the sun's part, shaded under the cloud, gndSun below, and the sky's)
  let gndS = vec3f(0.11) * sunB * max(Ls.y, 0.0) / PI * 0.5;
  var gshade = -1.0;
  var ambT = ambUp * 0.5; var ambB = vec3f(0.11) * ambUp * 0.5;
  var ambS = side;
  let keep = 1.0 - over;
  ambB *= keep; ambT *= keep; ambS *= keep;
  // the dark, sugar-like edges of a cloud seen with the sun behind the viewer (in-scatter probability, below)
  let powderK = sat(0.5 - 0.75 * cosT);
  // steps grow with distance (a pixel covers more cloud far away) and stretch over empty air
  let stepK = 64.0 / f32(n);
  var T = 1.0; var acc = vec3f(0.0); var apSum = 0.0; var apW = 0.0;
  // Each step's sample lies at the jittered point of its own interval, t + jit dt (stratified sampling), so the
  // estimate is unbiased whatever the steps' lengths: with only the start jittered, a step that doubled over clear
  // air carried an offset spanning half of it, the samples' phase at a cloud's boundary was no longer uniform, and
  // the image the history converged to kept the step lattice as bands across the lit lobes (the ripples).
  var t = t0; var stretch = 1.0;
  for (var i = 0; i < n * 2; i++) {
    if (t >= t1) { break; }
    // (a closed deck has no edges to resolve, only its slow variations of a few hundred metres: longer steps)
    var dt = min(clamp(30.0 + t * 0.008, 30.0, 520.0) * stepK * (1.0 + 1.5 * over) * stretch, t1 - t);
    stretch = 1.0;
    let ts = t + dt * jit;
    let h = h0 + mu * ts + ts * ts / (2.0 * RP);
    let hf = (h - hb) / (ht - hb);
    let xz = cu.cam.xz + rd.xz * ts;
    // Ragged bases: seen from below, a cloud's outline is the field's cross-section at its base, smooth on a map of
    // 37 m texels. Near the base the field is read through a warp of about 100 m (Schneider 2017 distorts the cloud
    // base with curl noise), so the outline frays into tufts and bays as real cumulus bases do. A warp must not fold
    // the field over itself: its displacement has to change by less than the distance it is read over (a Jacobian
    // well under 1), or the outline tears along the noise's texel grid into square holes and slabs, and a warp that
    // grows quickly with height shears the flanks into vertical strings. So it is ~150 m read over ~100 m texels,
    // fading out over the lowest 600 m. (The cloud's own fringe, the adiabatic gradient in baseDensity, frays it too.)
    var dens = 0.0; var lod = 0.0;
    // (what baseDensity found here, before lightOD's own calls overwrite it)
    var sIn = 0.0; var zIn = 0.0; var topIn = 0.0; var hIn = 0.0;
    gE = -1e4;
    // (a closed deck: sheet density only, no weather field, base warp or dome)
    var wx = vec2f(0.0);
    if (over < 1.0) {
      var wxz = xz;
      if (h > hb && h < hb + 600.0) {
        let wq = (xz + cu.wind.xy * 1.15) / 12000.0;
        let wn = vec2f(textureSampleLevel(noiseTex, rep, wq + vec2f(0.31, 0.47), 3.0).r, textureSampleLevel(noiseTex, rep, wq.yx + vec2f(0.73, 0.19), 3.0).r) - 0.5;
        wxz += wn * 300.0 * (1.0 - (h - hb) / 600.0);
      }
      wx = weather(wxz);
    }
    if (hf > 0.0 && hf < 1.0 && (hf <= wx.y || over > 0.0)) {
      lod = baseDensity(xz, h, hf, wx);
      dens = lod;
      sIn = gS; zIn = gZ; topIn = mix(gTz, gScT, gSc); hIn = gAh;
      if (dens > 0.0) { dens = erode(dens, xz, h, hf, ts); }
      if (over < 1.0) { dens *= adiabatic(h, wx); }
    }
    if (dens > 0.0) {
      let sig = dens * cu.layer.z;
      // X: in-scattered radiance per unit extinction. Integrated over the step as X (1 - e^(-sig dt)), never as
      // (S - S tr) / sig: a density so small that sig flushes to zero made that 0 / 0 on GPUs that keep denormals
      // in the comparison above (Apple, SwiftShader), and the NaN then lived on through the sky probe.
      var S = vec3f(0.0);
      if (over < 0.999) {
        let od = lightOD(vec3f(xz.x, h, xz.y), L, ls, true, ts, ljit) * cu.layer.z;
        // Light energy = direct (the transmitted single scattering, plus the multiple scattering) + ambient (Nubis
        // 2022). Light scattered more than once needs a cloud around the point to have scattered in, so those orders
        // are weighted by the dimensional profile, how far into a cloud the point lies (0 on its outskirts): a thin
        // edge keeps only its single scattering, bright with the sun behind it (the silver lining) and dim beside it,
        // instead of every cloud wearing a glowing outline.
        let msV = sat(0.12 + sIn / 200.0);
        var msHi = 0.0;
        for (var o = 1; o < ${OCTAVES}; o++) { msHi += ph[o] * exp(-pow(${OCT_B}, f32(o)) * od); }
        let diffuse = 1.0 / (PI * (1.0 + ${DIFFUSE_K} * od));
        let direct = ph[0] * exp(-od) + msV * max(msHi * ${MS_GAIN}, diffuse * 0.85);
        // in-scatter probability (Schneider 2017): light scattered toward the eye needs cloud around the point to
        // come from, so the thin edges and the very base are darker than the body (seen from the sunny side)
        let depthP = 0.05 + pow(lod, remap(zIn, 0.3, 0.85, 0.5, 2.0));
        let vertP = 0.26 + 0.74 * smoothstep(0.0, 0.34, zIn);
        let inP = mix(1.0, sat(depthP * vertP * 1.6), powderK);
        let sunC = mix(sunB, sunT, hf) * (1.0 - over);
        // Ambient: the sky's and the land's light, multiply scattered. A cloud scatters without absorbing, so in a
        // uniform field of light it takes on that radiance throughout; between a bright sky above and a dark land
        // below its radiance runs from the one to the other with depth. The conservative two-stream solution for a
        // slab lit from above by L (Meador & Weaver 1980, J. Atmos. Sci. 37): the source a point sees is
        // (L / 2) (1 + 2 k tau_below) / (1 + k tau), k = 3/4 (1 - g), tau = tau_above + tau_below; L / 2 at the
        // top of a thin cloud, nearly L at the top of a thick one (the light it reflects from the cloud below, which
        // single scattering of the sky alone, L / 2 everywhere, leaves out: twilight clouds went black under their
        // tops), L / (2 (1 + k tau)) at its base, the sky's light diffused through it. The land's light enters from
        // below the same way. The column above and below the point is taken from the cloud's height profile at
        // about half the core's density (as the sun's diffuse term), and the horizon sky's light from the sides
        // diffuses in from the cloud's margin as 1 / (1 + k d), d its distance in from the edge.
        let above = max(topIn - (h - hb), 0.0);
        let kz = ${DIFFUSE_K} * cu.layer.z * 0.5;
        let kA = kz * above; let kB = kz * max(h - hb, 0.0);
        if (gshade < 0.0) { gshade = gndSun(xz); }
        let ambG = ambB + gndS * gshade * keep;
        let amb2 = (ambT * (1.0 + 2.0 * kB) + ambG * (1.0 + 2.0 * kA)) / (1.0 + kA + kB);
        // The horizon's light enters through the cloud's sides and diffuses in from them as 1 / (1 + k d), d the
        // horizontal distance in from the side (at a base, the base's own surface faces the land, not the horizon). Each
        // of the three terms is the in-scattered light of a hemisphere (L / 2 of a uniform one), so where the sides are
        // open, they stand in for half of the upper and lower hemispheres' light rather than adding a third: the
        // ambient of a cloud's margin is one sphere's worth, not one and a half.
        let wL = 1.0 / (1.0 + kz * max(hIn, 0.0));
        // the peaks' shadow: below the shadow line of the ridges toward a low sun, a cloud gets no beam (the base
        // of a cloud against the mountain goes grey while its top still glows)
        let tsh = terrAt(xz).y;
        let sunV = smoothstep(tsh - 80.0, tsh + 80.0, h);
        // (no texture multiplies this light: the radiance of a cloud's base varies with the optical depth of the cloud
        // above each point, which lightOD already follows through the eroded density, not with a noise of its own)
        S = sunC * direct * inP * sunV + amb2 * (1.0 - 0.5 * wL) + ambS * wL;
      }
      if (over > 0.0) {
        // the light falling on the top of the deck, diffused down through whatever cloud is above this point (two-
        // stream transmission, 1 / (1 + 0.75 tau (1 - g))): the thin places glow, the heavy ones are dark
        let up = lightOD(vec3f(xz.x, h, xz.y), vec3f(0.0, 1.0, 0.0), 3, false, ts, ljit) * cu.layer.z;   // (3 steps: a diffuse glow; the deck, without the heaps in it, is marched further)
        S += glow * (over / (1.0 + 0.27 * up));
      }
      if (cu.lampF.w > 0.0) {
        // the venue's light from below, in-scattered as the land's is (half the radiance of a hemisphere of
        // irradiance E, E / 2 pi), and diffused up into the cloud from its base (two-stream, as ambBase above)
        S += lampE(vec3f(xz.x, h, xz.y)) * (0.5 / PI) / (1.0 + ${DIFFUSE_K} * cu.layer.z * 0.5 * max(h - hb, 0.0));
      }
      let tr = exp(-sig * dt);
      acc += T * S * (1.0 - tr);
      let a = T * (1.0 - tr);
      apSum += ts * a; apW += a;
      T *= tr;
      if (T < 0.93 && hit.front > 1e8) { hit.front = ts; }
      // (the last few per cent: the cloud beyond is taken as bright as here and closes the pixel, rather than marched
      // on through a thin rain deck for a light it can barely change)
      if (T < 0.03) { acc += T * S; apSum += ts * T; apW += T; T = 0.0; break; }
    } else if (gE < -gA - 0.45 * gRe - 2.0 * dt || over > 0.0) {
      // (the next step is doubled over clear air, well outside every cloud's envelope and its billows, or in a closed
      // deck, which has no edges; its sample is jittered over its whole length like any other's)
      stretch = 2.0;
    }
    t += dt;
  }
  if (apW > 0.0) {
    let dist = apSum / apW;
    let grey = exp(-dist / 19900.0);              // (the thick air under a closed deck)
    var fade = vec3f(grey);
    hit.ap = deckAir * ((1.0 - T) * (1.0 - grey));
    if (over < 1.0) {
      let air = airTrans(rd, dist);
      // The sky's radiance is the light of all the air along the ray, so the air in front of the cloud gives its share
      // of the whole path's scattering. With the sun at the horizon that air stands in the dusk while the air above
      // still glows, and only its own opacity counts.
      let whole = vec3f(1.0) - transLut(transTex, lin, RG + au.p0.x, mu);
      let part = (vec3f(1.0) - air) / max(whole, vec3f(1e-3));
      let share = mix(vec3f(1.0) - air, min(part, vec3f(1.0)), smoothstep(0.0, 0.15, Ls.y));
      fade = mix(air, fade, over);
      hit.ap = mix(skyRad(rd) * share * (1.0 - T), hit.ap, over);
    }
    acc = acc * fade + hit.ap;
  }
  acc += T * ci.rgb; T *= 1.0 - ci.a;
  hit.col = vec4f(acc, T);
  return hit;
}`;

const BINDS_MARCH = (first) => /* wgsl */`
@group(0) @binding(${first}) var<uniform> au: AtmoU;
@group(0) @binding(${first + 1}) var transTex: texture_2d<f32>;
@group(0) @binding(${first + 2}) var skyTex: texture_2d<f32>;
@group(0) @binding(${first + 3}) var irrCube: texture_cube<f32>;
@group(0) @binding(${first + 4}) var shapeTex: texture_3d<f32>;
@group(0) @binding(${first + 5}) var detailTex: texture_3d<f32>;
@group(0) @binding(${first + 6}) var weatherTex: texture_2d<f32>;
@group(0) @binding(${first + 7}) var noiseTex: texture_2d<f32>;
@group(0) @binding(${first + 8}) var lin: sampler;
@group(0) @binding(${first + 9}) var rep: sampler;
`;

// One coordinate mapping for the trace and its temporal reconstruction.
// On High, adjacent rows use opposite phases to put a fresh sample above,
// below and to either side of a skipped pixel. Replicate the last sample
// when the half-resolution target has an odd width or height.
const CLOUD_PATTERN = /* wgsl */`
fn traceStep() -> vec2u {
  let d = u32(cu.extra.x);
  return vec2u(min(d, 2u), max(1u, d / 2u));
}
fn tracePixel(tile: vec2u) -> vec2u {
  var phase = vec2u(cu.frame.xy);
  if (cu.extra.x == 2.0) { phase.x ^= tile.y & 1u; }
  return min(tile * traceStep() + phase, vec2u(cu.dims.xy) - 1u);
}`;

const TRACE_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_ATMO}
${WGSL_CLOUD_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> cu: CloudU;
${BINDS_MARCH(2)}
@group(0) @binding(12) var outColor: texture_storage_2d<rgba16float, write>;
@group(0) @binding(13) var outDepth: texture_storage_2d<rgba16float, write>;
@group(0) @binding(14) var sceneDepth: texture_depth_2d;
@group(0) @binding(15) var cloudShadowTex: texture_2d<f32>;
@group(0) @binding(16) var terrTex: texture_2d<f32>;
@group(0) @binding(17) var blueNoiseTex: texture_2d<f32>;
${WGSL_BLUE_NOISE}
${DENSITY_BASE}
${SHEET_TAU}
${DENSITY_DETAIL}
${WGSL_VIEW_RAY}
${CLOUD_PATTERN}
${WGSL_CLOUD_SHADOW}
${WGSL_HAZE_SIGMA}
${MARCH}
// Crepuscular rays: how much of the haze along the view ray, up to the scene or the cloud base, stands in the sun
// rather than in the shadow of a cloud (weighted by the haze's density, which falls off with height). The lighting
// pass takes the sun's share of the aerial perspective (and of the sky's light from below the clouds) down by it,
// so beams of light and shadow fan out from the gaps in the layer, as in a unified participating-media model
// (Bauer 2019): the same cloud field lights the clouds, shades the ground and shades the air.
// The ridges shade the air as well: with a low sun the valley's haze lies in their shadow while the haze above still
// glows. The froxel grid takes that shade back over its own depth, 600 m (volumetrics.js, shade), and this the rest.
// The term fades out while a deck closes, whose own light then fills the air.
const SHAFT_DECK = 0.3;
fn shaftVis(rd: vec3f, tEnd: f32, jit: f32) -> f32 {
  if (cu.shadow.w <= 0.0 || cu.extra.z >= SHAFT_DECK || tEnd <= 1.0) { return 1.0; }
  let low = sat((view.sunDir.y + 0.01) * 25.0);     // (as the clouds' own shadow comes on: Clouds.prepare)
  let vz = dot(rd, view.camFwd.xyz);
  var sv = 0.0; var sw = 0.0; var tp = 0.0;
  for (var i = 0; i < 20; i++) {
    let f = (f32(i) + jit) / 20.0;
    let t = tEnd * f * f;
    let p = cu.cam.xyz + rd * t;
    let w = exp(-max(p.y - view.fog.z, 0.0) / ${HAZE2_H}) * (t - tp);
    var lit = cloudShadow(p);
    if (vz * t > 600.0) {
      let line = terrAt(p.xz).y;                    // (a little under it still counts as lit: the map is coarse)
      lit *= mix(1.0, smoothstep(line - 90.0, line - 10.0, p.y), low);
    }
    sv += lit * w; sw += w; tp = t;
  }
  let open = 1.0 - cu.extra.z;                      // (cloudShadow() dims all of it by this)
  return mix(min(sv / max(sw * open, 1e-6), 1.0), 1.0, smoothstep(0.0, SHAFT_DECK, cu.extra.z));
}
// The haze over a floodlit venue at night: the light the venue sends up, scattered toward the eye by the same mist
// the lighting pass fogs the land with (applyFog's medium), with the haze's own phase function, out to 6 km.
fn lampHaze(rd: vec3f, tEnd: f32, jit: f32) -> vec3f {
  if (cu.lampF.w <= 0.0 || tEnd <= 1.0) { return vec3f(0.0); }
  let ld = cu.lamp.w * cu.lamp.w;
  var L = vec3f(0.0); var tp = 0.0;
  for (var i = 0; i < 8; i++) {
    let f = (f32(i) + jit) / 8.0;
    let t = tEnd * f * f;
    let p = cu.cam.xyz + rd * t;
    let dv = cu.lamp.xyz - p;
    let ph = hg(dot(dv * inverseSqrt(dot(dv, dv)), rd), au.p1.y);
    let dl = p - cu.lamp.xyz;
    let q = dot(dl, dl) + ld;
    let le = max(dl.y, 0.0) / (PI * q * sqrt(q));
    L += cu.lampF.rgb * (hazeSigma(p.y) * ph * le * (t - tp));
    tp = t;
  }
  return L;
}
@compute @workgroup_size(8, 8) fn trace(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  initFrameConsts(lane);
  if (f32(id.x) >= cu.dims.z || f32(id.y) >= cu.dims.w) { return; }
  // each frame a different point of the half-resolution pixel (R2 sequence), so the resolve's history integrates the
  // pixel's footprint: anti-aliased cloud edges, where a fixed centre ray left stair-steps after the upsample
  let sub = fract(vec2f(0.7548777, 0.5698403) * (view.camUp.w % 4096.0)) - 0.5;
  let hp = vec2f(tracePixel(id.xy));
  let uv = (hp + 0.5 + sub) / cu.dims.xy;
  let rd = normalize(viewRayUV(uv, vec2f(0.0)));
  // At quarter resolution an interleaved gradient's lattice is visible in
  // smooth strata for several frames. Use the same blue noise as lighting
  // with a separate sequence for the march and its shadow samples.
  let rn = blueNoise2(vec2i(id.xy), view.camUp.w);
  let jit = rn.x;
  let ljit = rn.y;
  // the surface the ray meets: the march ends there (a mountain inside the layer hides the cloud behind it). Read
  // at the pixel's centre, not at its jittered point: on a silhouette the jittered point fell on the ridge one frame
  // and on the sky the next, and the sample flipped between the sky's clouds and the land's, a shimmering rim along
  // every ridge and tree line (the lighting pass draws the silhouette itself at full resolution).
  let cuv = (hp + 0.5) / cu.dims.xy;
  let dpx = vec2i(clamp(cuv * view.size.xy, vec2f(0.0), view.size.xy - 1.0));
  let d = textureLoad(sceneDepth, dpx, 0);
  var tSurf = 1e9;
  if (d > 0.0) { tSurf = view.camRight.w / d * length(viewRayUV(cuv, vec2f(0.0))); }
  // What this sample is, for the resolve: 1 the sky; 0.5 a surface the lighting pass blends this cloud over (high
  // ground at or above the layer); 0 a surface below the layer, which hides the sky and whose cloud value nothing reads.
  var kind = 1.0;
  if (tSurf < 1e8) { kind = select(0.0, 0.5, rd.y > 0.0 && cu.cam.y + rd.y * tSurf > cu.layer.x - 400.0); }
  // Early-out for surfaces below the cloud layer: lighting.js never reads cloud colour here (only shaftVis in applyFog
  // for distant ridges), so skip marchClouds & lampHaze completely, and skip shaftVis too within 250 m.
  if (kind < 0.25) {
    var vis0 = 1.0;
    if (cu.extra.z < SHAFT_DECK && cu.shadow.w > 0.0 && tSurf >= 250.0) {
      var tEnd0 = min(tSurf, 40000.0);
      if (cu.cam.y < cu.layer.x && rd.y > 0.0) { tEnd0 = min(tEnd0, max(shellT(cu.cam.y, rd.y, cu.layer.x), 0.0)); }
      vis0 = shaftVis(rd, tEnd0, fract(jit + 0.5));
    }
    textureStore(outColor, id.xy, vec4f(0.0, 0.0, 0.0, 1.0));
    textureStore(outDepth, id.xy, vec4f(60000.0, vis0, 0.0, 1.0));
    return;
  }
  let h = marchClouds(rd, i32(cu.march.x), i32(cu.march.y), jit, ljit, tSurf);
  // the air the ray crosses below the layer: to the surface it meets, else to the cloud base (or the horizon)
  var tEnd = min(tSurf, 40000.0);
  if (cu.cam.y < cu.layer.x && rd.y > 0.0) { tEnd = min(tEnd, max(shellT(cu.cam.y, rd.y, cu.layer.x), 0.0)); }
  var vis = 1.0;
  if (cu.extra.z < SHAFT_DECK && cu.shadow.w > 0.0) { vis = shaftVis(rd, min(tEnd, 40000.0), fract(jit + 0.5)); }
  // the air between the eye and a cloud stands in that cloud's shadow when the sun is behind it: no glow of the
  // sun's forward lobe over the dark side of a cloud
  let col = vec4f(h.col.rgb - h.ap * (1.0 - vis) * shaftShare(rd, au.sunDir.xyz) + lampHaze(rd, min(tEnd, 6000.0), jit), h.col.a);
  textureStore(outColor, id.xy, half4(col, vec4f(0.0, 0.0, 0.0, 1.0)));
  textureStore(outDepth, id.xy, vec4f(min(h.front * 0.001, 60000.0), vis, kind, 1.0));
}`;

const RESOLVE_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_CLOUD_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> cu: CloudU;
@group(0) @binding(2) var traceColor: texture_2d<f32>;
@group(0) @binding(3) var traceDepth: texture_2d<f32>;
@group(0) @binding(4) var histColor: texture_2d<f32>;
@group(0) @binding(5) var histDepth: texture_2d<f32>;
@group(0) @binding(6) var lin: sampler;
@group(0) @binding(7) var outColor: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var outDepth: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var domeTex: texture_2d<f32>;
${WGSL_VIEW_RAY}
${CLOUD_PATTERN}
${WGSL_DOME_UV}
// Behind ground and trees nothing is traced, but the gaps in a crown, finer than this buffer, look through here: the panorama's
// clouds, or a closed deck would show specks of blue between the needles.
fn behind(dir: vec3f) -> vec4f {
  if (dir.y <= 0.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  return textureSampleLevel(domeTex, lin, domeUV(normalize(dir)), 0.0);
}
${wgslCatmull5('histCR', 'vec4f', (uv) => `textureSampleLevel(histColor, lin, ${uv}, 0.0)`)}
@compute @workgroup_size(8, 8) fn resolve(@builtin(global_invocation_id) id: vec3u) {
  let dims = cu.dims.xy;
  if (f32(id.x) >= dims.x || f32(id.y) >= dims.y) { return; }
  let uv = (vec2f(id.xy) + 0.5) / dims;
  let dir = viewRayUV(uv, vec2f(0.0));
  let tmax = vec2i(cu.dims.zw) - 1;
  let tile = id.xy / traceStep();
  let tp = vec2i(tile);
  let isNew = all(tracePixel(tile) == id.xy);
  // The traced neighbourhood: every sample (the box the history is clamped to), the sky's samples alone, and the
  // range of the shaft term (captures center cd/cur once without redundant textureLoads).
  var mn = vec4f(1e9); var mx = vec4f(-1e9);
  var smn = vec4f(1e9); var smx = vec4f(-1e9); var ssum = vec4f(0.0); var sw = 0.0;
  var vmn = 1.0; var vmx = 0.0;
  var m1 = vec4f(0.0); var m2 = vec4f(0.0); var s1 = vec4f(0.0); var s2 = vec4f(0.0); var sn = 0.0;
  var cd = vec4f(0.0); var cur = vec4f(0.0);
  for (var j = -1; j <= 1; j++) { for (var i = -1; i <= 1; i++) {
    let q = clamp(tp + vec2i(i, j), vec2i(0), tmax);
    let c = textureLoad(traceColor, q, 0);
    let k = textureLoad(traceDepth, q, 0);
    if (i == 0 && j == 0) { cur = c; cd = k; }
    mn = min(mn, c); mx = max(mx, c); m1 += c; m2 += c * c;
    vmn = min(vmn, k.g); vmx = max(vmx, k.g);
    if (k.b > 0.75) { let w = 1.0 / f32(1 + i * i + j * j); smn = min(smn, c); smx = max(smx, c); ssum += c * w; sw += w; s1 += c; s2 += c * c; sn += 1.0; }
  } }
  // A 3x3 footprint containing only solid ground, without any shaft
  // shadow, never reads sky colour. Leave no stale history for disocclusion.
  if (cd.b == 0.0 && sn == 0.0 && vmn == 1.0 && mx.a == mn.a && all(mx.rgb == vec3f(0.0))) {
    textureStore(outColor, id.xy, behind(dir));
    textureStore(outDepth, id.xy, vec4f(60000.0, 1.0, 0.0, 1.0));
    return;
  }
  // Reprojection: a cloud from where it stands (its front, traced: km), the sky beyond it from infinity.
  let fr = cd.r;
  var pc = view.prevViewProjNJ * vec4f(dir, 0.0);
  if (fr < 1000.0) { pc = view.prevViewProjNJ * vec4f(view.camPos.xyz + normalize(dir) * fr * 1000.0, 1.0); }
  let puv = ndcToUv(pc.xy / pc.w);
  let valid = pc.w > 0.0 && all(puv > vec2f(0.0)) && all(puv < vec2f(1.0)) && cu.frame.w < 0.5;
  // Silhouettes (Schneider 2017; Hillaire 2016): reconstruct occluded sky samples from sky neighbours only.
  let skyLike = cd.b > 0.75 || (cd.b < 0.25 && sw > 0.0);
  if (cd.b < 0.25 && sw > 0.0) { cur = ssum / sw; }
  if (skyLike) { mn = smn; mx = smx; }
  var oc: vec4f; var od: f32; var ov: f32; var on = 1.0;
  if (valid) {
    var mu = m1 / 9.0; var sd = sqrt(max(m2 / 9.0 - mu * mu, vec4f(0.0)));
    if (skyLike && sn > 0.0) { mu = s1 / sn; sd = sqrt(max(s2 / sn - mu * mu, vec4f(0.0))); }
    let sigma = select(2.2, 1.25, isNew);
    let lo = max(mn, mu - sigma * sd); let hi = min(mx, mu + sigma * sd);
    let pad = (hi - lo) * 0.1 + vec4f(vec3f(0.01), 0.005) * vec4f(vec3f(max(hi.r + hi.g + hi.b, 1.0)), 1.0);
    let raw = histCR(puv, vec2f(textureDimensions(histColor)));
    let hist = clamp(raw, lo - pad, hi + pad);
    let hN = textureLoad(histDepth, clamp(vec2i(puv * dims), vec2i(0), vec2i(dims) - 1), 0);
    let hd = hN.r;
    let hv = textureSampleLevel(histDepth, lin, puv, 0.0).gb;
    let hn = max(hN.a, 1.0);
    // A fresh sample is one draw of the march's jitter (its start along the ray and its point within the pixel):
    // the history must average many of them to be still, so it is weighted by a third of the quality's weight where
    // the history agrees with the traced neighbourhood, and by the full weight where the clamp had to move it (the
    // cloud has changed under it, or the history is stale): an exponential average of ~25 draws on a steady cloud, at
    // 0.2 a frame (5 draws) the march's sampling noise came through as grain.
    let lr = max(luma(raw.rgb), 1e-4);
    let moved = abs(luma(hist.rgb) - lr) / lr + abs(hist.a - raw.a) * 4.0;
    let panPx = length((puv - uv) * dims);
    let panBoost = sat((panPx - 2.0) / 10.0);
    let rej = sat(moved * 6.0);
    var w = select(0.0, mix(cu.frame.z * 0.35, max(cu.frame.z, 0.45), max(rej, panBoost * 0.45)), isNew);
    // (a, the number of draws the history holds: after a reset, rejection or fast pan, shorten history so moving
    // silhouettes clear quickly without smearing while steady cumulus undersides still converge over 25-64 draws)
    let maxN = mix(64.0, 4.0, max(rej * rej, panBoost * 0.65));
    on = select(hn, min(hn + 1.0, maxN), isNew);
    w = select(w, max(w, 1.0 / on), isNew);
    // Drop non-sky history and tighten blend where bilinear reprojection touches a tree/mountain silhouette (hv.y < 1).
    if (skyLike && hv.y < 0.95) { w = max(w, 1.0 - hv.y); }
    if (skyLike && hN.b < 0.5) { w = 1.0; on = 1.0; }
    oc = mix(hist, cur, w);
    od = select(hd, cd.r, isNew);
    // (the shaft term is noisy per trace: it keeps a long history, clamped to the traced neighbourhood)
    ov = mix(clamp(hv.x, vmn - 0.05, vmx + 0.05), cd.g, select(0.0, 0.15, isNew));
  } else {
    let suv = min(uv * cu.dims.zw, cu.dims.zw - 0.5) / vec2f(textureDimensions(traceColor));
    oc = select(textureSampleLevel(traceColor, lin, suv, 0.0), cur, skyLike);
    od = cd.r; ov = cd.g;
  }
  if (!skyLike && cd.b < 0.25) { oc = behind(dir); }
  textureStore(outColor, id.xy, half4(oc, vec4f(0.0, 0.0, 0.0, 1.0)));
  // (b: 1 where this holds the sky's clouds; a: the draws in its history)
  textureStore(outDepth, id.xy, finite4(vec4f(od, ov, select(0.0, 1.0, skyLike), on), vec4f(60.0, 1.0, 0.0, 1.0)));
}`;

const DOME_CS = /* wgsl */`
${WGSL_COMMON}
${WGSL_ATMO}
${WGSL_DOME_UV}
${WGSL_CLOUD_U}
@group(0) @binding(0) var<uniform> cu: CloudU;
${BINDS_MARCH(1)}
@group(0) @binding(11) var domeHist: texture_2d<f32>;
@group(0) @binding(12) var domeOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(13) var terrTex: texture_2d<f32>;
@group(0) @binding(14) var cloudShadowTex: texture_2d<f32>;
${DENSITY_BASE}
${SHEET_TAU}
${DENSITY_DETAIL}
${WGSL_CLOUD_MAP}
${MARCH}
@compute @workgroup_size(8, 8) fn dome(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lane: u32) {
  initFrameConsts(lane);
  // one texel of each 2x2 block per frame (all of them on a refresh), so each is re-marched every fourth frame
  let full = cu.amort.w > 0.5;
  let q = u32(cu.amort.z);
  let o = vec2u(select(0u, 1u, q == 1u || q == 2u), select(0u, 1u, q == 1u || q == 3u));
  let id = select(gid.xy * 2u + o, gid.xy, full);
  let size = vec2u(${DOME_SIZE[0]}u, ${DOME_SIZE[1]}u);
  if (id.x >= size.x || id.y >= size.y) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(size);
  let rd = domeDir(uv);
  let jit = fract(ign(vec2f(id.xy), cu.cam.w * 64.0) + 0.5);
  let h = marchClouds(rd, 26, 3, jit, fract(jit * 0.7548777 + 0.37), 1e9);
  var c = h.col;
  if (cu.frame.w < 0.5) { c = mix(textureLoad(domeHist, id.xy, 0), c, select(0.5, 0.25, full)); }
  textureStore(domeOut, id.xy, half4(c, vec4f(0.0, 0.0, 0.0, 1.0)));
}`;

const SHADOW_CS = /* wgsl */`
${WGSL_COMMON}
${WGSL_ATMO}
${WGSL_CLOUD_U}
@group(0) @binding(0) var<uniform> cu: CloudU;
@group(0) @binding(1) var<uniform> au: AtmoU;
@group(0) @binding(2) var shapeTex: texture_3d<f32>;
@group(0) @binding(3) var weatherTex: texture_2d<f32>;
@group(0) @binding(4) var rep: sampler;
@group(0) @binding(5) var outShadow: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var noiseTex: texture_2d<f32>;
@group(0) @binding(7) var terrTex: texture_2d<f32>;
${DENSITY_BASE}
${SHEET_TAU}
// Transmittance toward the sun from points on the cloud base, over the same path length the clouds shade themselves with.
// (every fourth row per frame, all of them on a refresh, into the map being built around amort.xy)
@compute @workgroup_size(8, 8) fn shadowMap(@builtin(global_invocation_id) gid: vec3u) {
  let id = select(vec2u(gid.x, gid.y * 4u + u32(cu.amort.z)), gid.xy, cu.amort.w > 0.5);
  if (id.x >= ${SHADOW_RES}u || id.y >= ${SHADOW_RES}u) { return; }
  let uv = (vec2f(id.xy) + 0.5) / ${SHADOW_RES}.0;
  let q = cu.amort.xy + (uv - 0.5) * cu.shadow.z;
  let L = au.sunDir.xyz;
  let Ly = max(L.y, 0.035);
  let len = min((cu.layer.y - cu.layer.x) / Ly, 4000.0);
  let N = 10;
  let ds = len / f32(N);
  var od = 0.0;
  for (var i = 0; i < N; i++) {
    let s = (f32(i) + 0.5) * ds;
    let h = cu.layer.x + Ly * s;
    let xz = q + L.xz / max(length(L.xz), 1e-4) * sqrt(max(1.0 - Ly * Ly, 0.0)) * s;
    var wq = vec2f(0.0);
    if (cu.extra.z < 1.0) { wq = weather(xz); }
    var d = baseDensity(xz, h, (h - cu.layer.x) / (cu.layer.y - cu.layer.x), wq);
    if (cu.extra.z < 1.0) { d *= adiabatic(h, wq); }
    od += d * ds;
  }
  // and the mid sheet, where the sun's ray from this point crosses it (most of its light scattered out of the beam)
  let tm = midTau(q + L.xz / Ly * (cu.alts.x - cu.layer.x), 0.0);
  textureStore(outShadow, id.xy, vec4f(exp(-od * cu.layer.z - 0.75 * tm), 0.0, 0.0, 1.0));
}`;

// The cloud-terrain map, from the far height pyramid (24 m texels at its base): x the land's height; y the altitude
// below which the land hides the sun (the highest of h(p + d t) - t tan(elevation) along the sun's azimuth d); z the
// relief's lift, from the land's height averaged over a few kilometres (the ridges, not single crags).
const TERR_FS = /* wgsl */`
struct TU { origin: vec2f, size: f32, sunTan: f32, sunXZ: vec2f, pad: vec2f }
@group(0) @binding(0) var<uniform> tu: TU;
@group(0) @binding(1) var farPyr: texture_2d<f32>;
@group(0) @binding(2) var lin: sampler;
fn hAt(uv: vec2f, lv: f32) -> f32 { return textureSampleLevel(farPyr, lin, uv, lv).r; }
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let h0 = hAt(in.uv, 1.0);
  let uv0 = in.uv;
  let duv = tu.sunXZ / tu.size;
  var sh = h0;
  if (tu.sunTan <= -0.02) { sh = 60000.0; }
  else {
    var t = 40.0;
    for (var i = 0; i < 96; i++) {
      let uv = uv0 + duv * t;
      if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { break; }
      let st = t * 0.05 + 24.0;
      sh = max(sh, hAt(uv, max(log2(st * 0.041666666666666664), 0.0)) - t * tu.sunTan);
      t += st;
    }
  }
  let hb = 0.5 * (hAt(in.uv, 6.0) + hAt(in.uv, 7.0));
  return vec4f(h0, min(sh, 60000.0), smoothstep(450.0, 1700.0, hb), 1.0);
}`;

const QUALITY = {
  // steps, light steps, history weight of a fresh sample, half-res pixels per trace
  medium: [40, 4, 0.4, 4],
  high: [64, 6, 0.24, 2],
  ultra: [80, 6, 0.14, 1],
};
const BAYER2 = [[0, 0], [1, 1], [1, 0], [0, 1]];
const BAYER1 = [0, 0];

class Clouds {
  constructor() {
    this.base = 1950; this.top = 4550; this.mid = 4250; this.high = 9050;   // (world y; main.js sets them per circuit)
    this.coverage = 0.55;
    this.cirrus = 0.55;
    this.genus = [0.35, 0.5, 0.15, 0.2];   // stratocumulus share, altocumulus, altostratus, cirrostratus (see CloudU.genus)
    this.mode = 'high';            // 'low' (panorama only), 'medium', 'high', 'ultra'
    this.shadowStrength = 0.82;
    this.overcast = 0;             // 0 broken cloud lit by the sun .. 1 a closed rain deck (see CloudU.extra.z)
    this.wind = [0, 0];
    this.frame = 0;
    this.quarter = 0;
    this.parity = 0;
    this.version = 0;
    this.data = new Float32Array(60);
    this.dims = [1, 1, 1, 1];
    this._sunWas = [0, 0, 0];
    this._shBuild = [0, 0];
    this._shDone = [0, 0];
    this._hasShDone = false;
    this._lampOut = new Float32Array(8);
    this.terrOn = false;
    this.lamps = null;             // the venue's Lights: their light from below on the cloud base and the haze at night
  }

  // atmo: Atmosphere (its init() may still be running), noise: the baked 2D noise texture
  // atmoReady: resolves once atmo.init() has finished (the pipelines here compile meanwhile)
  async init(atmo, noise, atmoReady) {
    const d = gpu.device;
    this.ubo = uniformBuffer('clouds', this.data.byteLength);
    this.shape = texture('cloud-shape', 'rgba8unorm', SHAPE_RES, SHAPE_RES, { layers: SHAPE_RES, dimension: '3d', usage: STORE() });
    this.detailTex = texture('cloud-detail', 'rgba8unorm', DETAIL_RES, DETAIL_RES, { layers: DETAIL_RES, dimension: '3d', usage: STORE() });
    this.weather = texture('cloud-weather', 'rgba16float', WEATHER_RES, WEATHER_RES, { usage: STORE() });
    const C = GPUTextureUsage;
    this.domeA = texture('cloud-dome', 'rgba16float', DOME_SIZE[0], DOME_SIZE[1], { usage: C.STORAGE_BINDING | C.TEXTURE_BINDING | C.COPY_SRC });
    this.domeB = texture('cloud-dome-hist', 'rgba16float', DOME_SIZE[0], DOME_SIZE[1], { usage: C.TEXTURE_BINDING | C.COPY_DST });
    this.shadowTex = texture('cloud-shadow', 'rgba16float', SHADOW_RES, SHADOW_RES, { usage: C.TEXTURE_BINDING | C.COPY_DST });
    this.shadowWork = texture('cloud-shadow-build', 'rgba16float', SHADOW_RES, SHADOW_RES, { usage: C.STORAGE_BINDING | C.COPY_SRC });
    this.terrTex = texture('cloud-terrain', 'rgba16float', TERR_RES, TERR_RES, { usage: C.RENDER_ATTACHMENT | C.TEXTURE_BINDING });
    this.terrView = this.terrTex.createView();
    this._dummyView = texture('cloud-dummy', 'rgba16float', 1, 1, { usage: C.TEXTURE_BINDING }).createView();
    this.outView = this._dummyView; this.outDView = this._dummyView;
    this.outViews = [this._dummyView, this._dummyView];
    this.outDViews = [this._dummyView, this._dummyView];
    this.shapeView = this.shape.createView({ dimension: '3d' });
    this.detailView = this.detailTex.createView({ dimension: '3d' });
    this.weatherView = this.weather.createView();
    this.domeView = this.domeA.createView();
    this.shadowView = this.shadowTex.createView();

    const [gShape, gDetail, gWeather, pTrace, pResolve, pDome, pShadow, pTerr] = await Promise.all([
      computePassPipeline('cloud-gen-shape', NOISE_FNS + SHAPE_GEN, 'genShape'), computePassPipeline('cloud-gen-detail', NOISE_FNS + DETAIL_GEN, 'genDetail'),
      computePassPipeline('cloud-gen-weather', NOISE_FNS + WEATHER_GEN, 'genWeather'),
      computePassPipeline('cloud-trace', TRACE_CS, 'trace'), computePassPipeline('cloud-resolve', RESOLVE_CS, 'resolve'),
      computePassPipeline('cloud-dome', DOME_CS, 'dome'), computePassPipeline('cloud-shadow', SHADOW_CS, 'shadowMap'),
      fullscreenPipeline('cloud-terrain', TERR_FS, [{ format: 'rgba16float' }]),
    ]);
    Object.assign(this, { pTrace, pResolve, pDome, pShadow, pTerr });
    // bake the noise volumes once
    const enc = d.createCommandEncoder();
    const run = (p, g, x, y, z) => { const c = enc.beginComputePass(); c.setPipeline(p); c.setBindGroup(0, g); c.dispatchWorkgroups(x, y, z); c.end(); };
    run(gShape, bindGroup(gShape, 0, [this.shapeView]), SHAPE_RES / 4, SHAPE_RES / 4, SHAPE_RES / 4);
    run(gDetail, bindGroup(gDetail, 0, [this.detailView]), DETAIL_RES / 4, DETAIL_RES / 4, DETAIL_RES / 4);
    run(gWeather, bindGroup(gWeather, 0, [this.weatherView]), WEATHER_RES / 8, WEATHER_RES / 8, 1);
    d.queue.submit([enc.finish()]);

    await atmoReady;
    const lin = sampler('linear'), rep = sampler('linearRepeat');
    this.marchRes = [atmo.ubo, atmo.transTex.createView(), atmo.skyTex.createView(), atmo.irrView, this.shapeView, this.detailView, this.weatherView, noise.createView(), lin, rep];
    this.gDome = bindGroup(pDome, 0, [this.ubo, ...this.marchRes, this.domeB.createView(), this.domeView, this.terrView, this.shadowView]);
    this.gShadow = bindGroup(pShadow, 0, [this.ubo, atmo.ubo, this.shapeView, this.weatherView, rep, this.shadowWork.createView(), noise.createView(), this.terrView]);
    this.terrU = uniformBuffer('cloud-terrain-u', 32);
  }

  // ff: the FarField (its height pyramid). The clouds then meet the land: the relief lifts cumulus over the ridges,
  // and the peaks shade the cloud below their shadow line at a low sun. Re-marched as the sun moves (encodeDome).
  setTerrain(ff, T) {
    this.terrOn = !!ff;
    if (!ff) return;
    this.terrGroup = bindGroup(this.pTerr, 0, [this.terrU, ff.pyrView, sampler('linear')]);
    this.terrArea = [T.farOrigin[0], T.farOrigin[1], T.farSize];
    this._terrSun = null;
  }
  _updateTerrain(enc, sunDir) {
    if (!this.terrOn) return;
    const hx = Math.hypot(sunDir[0], sunDir[2]) || 1e-4, tan = sunDir[1] / hx, az = Math.atan2(sunDir[2], sunDir[0]);
    const o = this._terrSun;
    if (o && Math.abs(o[0] - az) < 0.002 && Math.abs(o[1] - tan) < 0.002) return;
    this._terrSun = [az, tan];
    const [ox, oz, size] = this.terrArea;
    gpu.device.queue.writeBuffer(this.terrU, 0, new Float32Array([ox, oz, size, tan, sunDir[0] / hx, sunDir[2] / hx, 0, 0]));
    drawFullscreen(enc, this.pTerr, [this.terrView], [this.terrGroup], 'cloud-terrain', [0, 0, 0, 0]);
  }

  _freeScreen() {
    if (!this.out) return;
    for (const t of [this.traceC, this.traceD, this.out[0], this.out[1], this.outD[0], this.outD[1]]) t.destroy();
    this.traceC = this.traceD = this.out = this.outD = null;
    this.gTrace = this.gResolve = null;
    this.outView = this._dummyView; this.outDView = this._dummyView;
    this.outViews = [this._dummyView, this._dummyView];
    this.outDViews = [this._dummyView, this._dummyView];
  }

  setMode(mode) {
    const wasTraced = this.traced;
    this.mode = mode;
    this.reset = true;
    if (this.traced !== wasTraced && this._resizeArgs) {
      this.resize(...this._resizeArgs);
      this.version++;
    }
  }

  // w, h: scene render size; depthView: the scene depth (the crepuscular-ray march ends at the surface). Allocates
  // the half-resolution buffers only when traced clouds are active.
  resize(w, h, viewUbo, depthView) {
    this._resizeArgs = [w, h, viewUbo, depthView];
    const cw = Math.ceil(w / 2), ch = Math.ceil(h / 2);
    this.size = [cw, ch];
    this._freeScreen();
    if (!this.traced) { this.reset = true; return; }
    const C = GPUTextureUsage, S = C.STORAGE_BINDING | C.TEXTURE_BINDING;
    this.traceC = texture('cloud-trace', 'rgba16float', cw, ch, { usage: S });
    this.traceD = texture('cloud-trace-depth', 'rgba16float', cw, ch, { usage: S });
    this.out = [texture('clouds0', 'rgba16float', cw, ch, { usage: S }), texture('clouds1', 'rgba16float', cw, ch, { usage: S })];
    this.outD = [texture('clouds-depth0', 'rgba16float', cw, ch, { usage: S }), texture('clouds-depth1', 'rgba16float', cw, ch, { usage: S })];
    this.outViews = [this.out[0].createView(), this.out[1].createView()];
    this.outDViews = [this.outD[0].createView(), this.outD[1].createView()];
    this.outView = this.outViews[0]; this.outDView = this.outDViews[0];
    this.parity = 0;
    const tcV = this.traceC.createView(), tdV = this.traceD.createView(), lin = sampler('linear');
    this.gTrace = bindGroup(this.pTrace, 0, [viewUbo, this.ubo, ...this.marchRes, tcV, tdV, depthView, this.shadowView, this.terrView, blueNoiseView()]);
    this.gResolve = [0, 1].map((p) => bindGroup(this.pResolve, 0, [viewUbo, this.ubo, tcV, tdV, this.outViews[1 - p], this.outDViews[1 - p], lin, this.outViews[p], this.outDViews[p], this.domeView]));
    this.reset = true;
  }

  get traced() { return this.mode !== 'low'; }

  // Per frame, before the atmosphere update: uniforms. camPos: world camera position, sunDir, dt (s), reset: drop history.
  prepare(camPos, sunDir, dt, time, reset, refreshDome = reset) {
    this.frame++;
    const q = QUALITY[this.mode] || QUALITY.high;
    this.wind[0] += 0.82 * 7 * dt; this.wind[1] += 0.57 * 7 * dt;   // (7 m/s)
    // A cut has no history. Fill every High sample on the first frame.
    const u = this.data, st = q[3] === 2 && (reset || this.reset) ? 1 : q[3];
    const bayer = st === 4 ? BAYER2[this.frame & 3] : BAYER1;
    const cw = this.size ? this.size[0] : 1, ch = this.size ? this.size[1] : 1;
    const dims = this.dims;
    dims[0] = cw; dims[1] = ch; dims[2] = st >= 2 ? Math.ceil(cw / 2) : cw; dims[3] = st === 4 ? Math.ceil(ch / 2) : ch;
    u[0] = this.base; u[1] = this.top; u[2] = 0.08 * (0.33 + 0.67 * this.overcast); u[3] = this.coverage;
    u[4] = q[0]; u[5] = q[1]; u[7] = this.traced ? 1 : 0;
    u[8] = st === 2 ? this.frame & 1 : bayer[0]; u[9] = bayer[1]; u[10] = q[2]; u[11] = reset || this.reset ? 1 : 0;
    u[12] = dims[0]; u[13] = dims[1]; u[14] = dims[2]; u[15] = dims[3];
    // shadow map: centred where the sun ray from the camera crosses the cloud base, snapped to its texels
    const size = 26000, Ly = Math.max(sunDir[1], 0.035), off = (this.base - camPos[1]) / Ly, texel = size / SHADOW_RES;
    const sx = Math.round((camPos[0] + sunDir[0] * off) / texel) * texel, sz = Math.round((camPos[2] + sunDir[2] * off) / texel) * texel;
    // (a closed deck leaves no direct beam below it and cloudShadow() returns 0 before reading the map; the map
    // is not needed at all at overcast == 1. Low keeps the map: its panorama shows the same clouds over the ground)
    const strength = this.overcast !== 1 ? this.shadowStrength * saturate((sunDir[1] + 0.01) / 0.04) : 0;
    u[18] = size; u[19] = strength;
    u[20] = this.wind[0]; u[21] = this.wind[1]; u[23] = time * 2.2;
    u[24] = camPos[0]; u[25] = camPos[1]; u[26] = camPos[2]; u[27] = (this.frame * 0.618034) % 1;
    u[31] = this.cirrus; u[32] = st; u[34] = this.overcast;
    const g = this.genus;
    u[36] = g[0]; u[37] = g[1]; u[38] = g[2]; u[39] = g[3];
    u[40] = this.mid; u[41] = this.high; u[42] = 0; u[43] = 0;
    if (this.terrOn) { const ta = this.terrArea; u[44] = ta[0]; u[45] = ta[1]; u[46] = ta[2]; u[47] = 1; } else u[47] = 0;
    // The panorama and the shadow map are refreshed a quarter at a time, so each texel every fourth frame (the layer
    // drifts by 2 m in that time, the map's texels are 100 m): all at once after a reset, a jump of the sun (over
    // about 0.4 degrees in a frame) or when the shadow comes back on. The shadow map is built row by row around a centre
    // held for the four frames, and copied over the one in use on the last of them, so the lighting always samples a
    // whole map around the centre it was built for.
    const ps = this._sunWas, shadowOn = strength > 0;
    const full = refreshDome || ps[0] * sunDir[0] + ps[1] * sunDir[1] + ps[2] * sunDir[2] < 0.99998 || (shadowOn && !this.shadowOn);
    ps[0] = sunDir[0]; ps[1] = sunDir[1]; ps[2] = sunDir[2];
    this.quarter = full ? 3 : (this.quarter + 1) & 3;
    this.fullRefresh = full;
    if (full || this.quarter === 0) { this._shBuild[0] = sx; this._shBuild[1] = sz; }
    if (full || this.quarter === 3 || !this._hasShDone) { this._shDone[0] = this._shBuild[0]; this._shDone[1] = this._shBuild[1]; this._hasShDone = true; }
    u[16] = this._shDone[0]; u[17] = this._shDone[1];
    u[48] = this._shBuild[0]; u[49] = this._shBuild[1]; u[50] = this.quarter; u[51] = full ? 1 : 0;
    const lamp = this._lampSource();
    if (lamp) {
      u[52] = lamp[0]; u[53] = lamp[1]; u[54] = lamp[2]; u[55] = lamp[3];
      u[56] = lamp[4]; u[57] = lamp[5]; u[58] = lamp[6]; u[59] = lamp[7];
    } else u[59] = 0;
    this._sunDir = sunDir;
    gpu.device.queue.writeBuffer(this.ubo, 0, u);
    this.reset = false;
    this.shadowOn = shadowOn;
  }

  // The floodlit venue as one source of light from below (see lampE), from the static lamps of this.lamps (a Lights,
  // or null): the centre and radius of the ground they light, by flux, and the flux sent upward at their level. A
  // lamp's flux: its axial candela over its cone (about 0.6 of it on average across the beam), 4 pi cd for a bare one.
  // Most of it lands on the lit ground, which reflects about a fifth (asphalt, grass and concrete; skyglow models
  // take 0.15-0.2: Kocifaj 2007), and a few percent escape above the horizontal directly.
  _lampSource() {
    const Ls = this.lamps;
    if (!Ls || Ls.level <= 0 || !Ls.statics.length) return null;
    if (this._lampKey !== Ls.version + ':' + Ls.statics.length) {
      this._lampKey = Ls.version + ':' + Ls.statics.length;
      let F = 0; const c = [0, 0, 0], col = [0, 0, 0];
      const flux = Ls.statics.map((L) => (isSpot(L) ? L.cd * 2 * Math.PI * (1 - Math.cos(lampOuter(L) * Math.PI / 180)) * 0.6 : L.cd * 4 * Math.PI));
      // (where the light lands: a floodlight's aim point, or the ground below a bare lamp)
      const at = Ls.statics.map(lampAim);
      Ls.statics.forEach((L, i) => { F += flux[i]; for (let k = 0; k < 3; k++) { c[k] += at[i][k] * flux[i]; col[k] += L.color[k] * flux[i]; } });
      for (let k = 0; k < 3; k++) { c[k] /= F; col[k] /= F; }
      let r2 = 0;
      at.forEach((a, i) => { r2 += flux[i] * ((a[0] - c[0]) ** 2 + (a[2] - c[2]) ** 2); });
      this._lamp = [c[0], c[1], c[2], Math.max(Math.sqrt(r2 / F), 200), col[0] * F * 0.23, col[1] * F * 0.23, col[2] * F * 0.23];
    }
    const s = this._lamp, lv = Ls.level, o = this._lampOut;
    o[0] = s[0]; o[1] = s[1]; o[2] = s[2]; o[3] = s[3];
    o[4] = s[4] * lv; o[5] = s[5] * lv; o[6] = s[6] * lv; o[7] = 1;
    return o;
  }

  // Encoded between the sky-view LUT and the environment probe (the probe composites the panorama).
  encodeDome(enc) {
    if (this._sunDir) this._updateTerrain(enc, this._sunDir);
    const k = this.fullRefresh ? 1 : 2;
    if (this.shadowOn) {   // (first: the dome's ground shade reads the map around this frame's centre)
      const s = enc.beginComputePass({ label: 'cloud-shadow' });
      dispatch2D(s, this.pShadow, this.gShadow, SHADOW_RES, SHADOW_RES / (k * k)); s.end();
      if (this.quarter === 3) enc.copyTextureToTexture({ texture: this.shadowWork }, { texture: this.shadowTex }, [SHADOW_RES, SHADOW_RES]);
    }
    const c = enc.beginComputePass({ label: 'cloud-dome' });
    dispatch2D(c, this.pDome, this.gDome, DOME_SIZE[0] / k, DOME_SIZE[1] / k); c.end();
    enc.copyTextureToTexture({ texture: this.domeA }, { texture: this.domeB }, DOME_SIZE);
  }

  // Screen clouds: trace, then the half-resolution temporal resolve (ping-ponged, zero copies).
  run(enc) {
    if (!this.traced || !this.out) return;
    const dims = this.dims, cw = dims[0], ch = dims[1], tw = dims[2], th = dims[3];
    const p = this.parity = 1 - this.parity;
    const c = enc.beginComputePass({ label: 'clouds' });
    dispatch2D(c, this.pTrace, this.gTrace, tw, th);
    dispatch2D(c, this.pResolve, this.gResolve[p], cw, ch);
    c.end();
  }
}

export { WGSL_CLOUD_U, WGSL_CLOUD_SHADOW, HAZE2_K, HAZE2_H, WGSL_HAZE_SIGMA, Clouds };
