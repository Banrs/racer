// Volumetric clouds: a ray-marched cumulus layer shaped by tileable Perlin-Worley / Worley volumes built on the GPU at
// load, plus a high cirrus sheet. Lit by the sun at the cloud's own altitude (from the atmosphere's transmittance LUT,
// so the layer keeps its red light after the valley has lost the sun), with Beer-Lambert extinction, a powder term,
// an octave approximation of multiple scattering and a mixed Henyey-Greenstein phase. Ambient comes from the sky's
// irradiance probe, aerial perspective from the sky-view LUT.
//
// Screen clouds are traced at quarter resolution (one pixel of every 2x2 block of a half-resolution buffer per frame)
// and resolved into the half-resolution buffer with reprojected history. A cheap panorama of the same layer feeds the
// environment probe and the lake's reflection, and is the whole sky on Low. A projected transmittance map gives
// cloud shadows on the ground.
import { gpu, texture, uniformBuffer, bindGroup, sampler, computePassPipeline, dispatch2D } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_VIEW_RAY } from './common.js';
import { WGSL_ATMO, WGSL_DOME_UV, WGSL_SUN_AT, WGSL_SKY_RAD } from './atmosphere.js';
import { saturate } from '../core/math.js';

const DOME_SIZE = [512, 128];
const SHAPE_RES = 128, DETAIL_RES = 128, WEATHER_RES = 512, SHADOW_RES = 256;
// Multiple scattering as octaves (Wrenninge 2013): count, energy kept (a) and optical depth seen (b) per order, the
// anisotropy left in each order (OCT_K: the first orders keep the forward lobe that makes the silver lining, the
// deep ones, the light diffused through a thick cloud, are nearly isotropic), and the share of the energy of the
// orders beyond them (Hillaire 2016's scattering luminance scale), set so a sunlit cumulus face reaches about 60 %
// of a white card's radiance and its shaded base a tenth of that.
const OCTAVES = 5, OCT_A = '0.7', OCT_B = '0.5', OCT_K = '1.0, 0.75, 0.4, 0.18, 0.06', MS_GAIN = '4.0';
const STORE = () => GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;

// Uniforms shared by every cloud shader and by the lighting pass.
const WGSL_CLOUD_U = /* wgsl */`
struct CloudU {
  layer: vec4f,     // x base altitude (m, world y), y top, z extinction per unit density (1/m), w coverage
  march: vec4f,     // x primary steps, y light steps, z max path through the layer (m), w mode (0 panorama only, 1 traced)
  frame: vec4f,     // xy pixel of each 2x2 block traced this frame, z history weight of a fresh sample, w reset
  dims: vec4f,      // half-resolution buffer size, trace buffer size
  shadow: vec4f,    // xy centre of the cloud-shadow map (world xz at the cloud base), z its size (m), w strength (0 = off)
  wind: vec4f,      // xy drift of the layer (m), z time (s), w detail drift
  cam: vec4f,       // camera position, w = jitter
  misc: vec4f,      // x aerial-perspective distance (m), y detail erosion, z ambient scale, w cirrus amount
  extra: vec4f,     // x trace step (1: every half-resolution pixel each frame, 2: one of each 2x2 block),
                    // y screen-space contact shadows in the lighting pass (tier flag carried here),
                    // z overcast: 0 broken cloud lit by the sun, 1 a closed rain deck lit only from within,
                    // w ray-traced diffuse light in the GI texture (another tier flag for the lighting pass)
}`;

// Lighting-pass helpers. Expect: cu (CloudU), cloudShadowTex, lin (clamp sampler), view (View).
const WGSL_CLOUD_SHADOW = /* wgsl */`
fn cloudShadow(p: vec3f) -> f32 {
  let over = 1.0 - cu.extra.z;
  if (p.y >= cu.layer.y) { return 1.0; }                  // above the deck's top: nothing between it and the sun
  if (cu.shadow.w <= 0.0) { return over; }
  let L = view.sunDir.xyz;
  let q = p.xz + L.xz / max(L.y, 0.035) * max(cu.layer.x - p.y, 0.0);   // (inside the deck: the map right above)
  let uv = (q - cu.shadow.xy) / cu.shadow.z + 0.5;
  let s = textureSampleLevel(cloudShadowTex, lin, uv, 0.0).r;
  let e = max(abs(uv.x - 0.5), abs(uv.y - 0.5));
  // (through a closed rain deck, cu.extra.z, nothing of the beam of the sun arrives anywhere below it)
  return mix(1.0, s, cu.shadow.w * (1.0 - smoothstep(0.42, 0.5, e))) * over;
}`;

const NOISE_WGSL = /* wgsl */`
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
}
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
@group(0) @binding(0) var outWeather: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8, 8) fn genWeather(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.xy;
  let uv = (vec2f(id) + 0.5) / ${WEATHER_RES}.0;
  let p = vec3f(uv, 0.37);
  let groups = perlinFbm(p, 3, 5, 80u);                       // fields of cloud and clear sky, ~10 km
  let cells = worley(p * 12.0, 12, 90u) * 0.7 + worley(p * 24.0, 24, 91u) * 0.3;   // individual cumulus, ~2 km
  let kind = perlinFbm(p + vec3f(0.0, 0.0, 0.31), 2, 3, 95u); // flat ... towering
  textureStore(outWeather, id, vec4f(groups, cells, kind, 1.0));
}`;

// ---- density ----------------------------------------------------------------------------------------------
// Needs: cu, shapeTex, weatherTex, rep.
const DENSITY_BASE = /* wgsl */`
const RP = 6360000.0;
const SHAPE_TILE = 9000.0;
const DETAIL_TILE = 1600.0;
const WEATHER_TILE = 38000.0;
// x: local coverage 0..1, y: cloud type (0 flat .. 1 towering)
fn weather(xz: vec2f) -> vec2f {
  let w = textureSampleLevel(weatherTex, rep, (xz + cu.wind.xy) / WEATHER_TILE, 0.0);
  let c = cu.layer.w;
  let v = w.r * 0.8 + w.g * 0.3 - 0.13;
  return vec2f(smoothstep(0.82 - c, 1.12 - c, v), w.b);
}
// Vertical profile of a cloud of the given type: a flat, sharply cut base (condensation level) and a rounded top
// whose height rises with the type.
fn heightProfile(hf: f32, kind: f32) -> f32 {
  let top = mix(0.38, 1.0, kind);
  return smoothstep(0.0, 0.05, hf) * (1.0 - smoothstep(top * 0.35, top, hf));
}
// Low-frequency cloud (Nubis): the dimensional profile (vertical profile x coverage) carves the Perlin-Worley shape
// volume, density = saturate(noise - (1 - profile)), so a cloud thickens from its edges to a dense core instead of
// being a uniform slab. h: altitude (m), hf: 0 at the base, 1 at the top. Returns density 0..1.
fn baseDensity(xz: vec2f, h: f32, hf: f32, wx: vec2f) -> f32 {
  let over = cu.extra.z;
  let prof = heightProfile(hf, wx.y) * wx.x;
  if (over <= 0.0 && prof <= 0.002) { return 0.0; }
  let q = vec3f(xz.x + cu.wind.x, h, xz.y + cu.wind.y) / SHAPE_TILE;
  let s = textureSampleLevel(shapeTex, rep, q.xzy, 0.0);
  let fbm = s.g * 0.45 + s.b * 0.35 + s.a * 0.2;
  let noise = remap(s.r * 0.45 + fbm * 0.55, 0.3, 0.8, 0.0, 1.0);
  let lumps = sat((noise - (1.0 - prof)) * 3.0);
  if (over <= 0.0) { return lumps; }
  // A rain deck is not a slab. It is a continuous sheet of uneven thickness (thin, bright places and heavy, dark
  // ones) whose base rises and falls by a few hundred metres, with the heavier lumps hanging down from it.
  let sheet = heightProfile(hf - 0.11 * s.g, max(wx.y, 0.8)) * (0.035 + 0.5 * sat(fbm * 1.6 - 0.35));
  return max(lumps, over * sheet);
}`;
// Needs DENSITY_BASE and detailTex.
const DENSITY_DETAIL = /* wgsl */`
// High-frequency erosion (Schneider 2015): Worley fbm eats into the edges of the base shape, wispy (Worley) at the
// base where the air is rising into the cloud and billowing (inverted Worley) toward the cauliflower top; a
// Perlin gradient swirls it. Thin edges go, dense cores stay. Faded out with distance, where a pixel covers more.
fn erode(b: f32, xz: vec2f, h: f32, hf: f32, dist: f32) -> f32 {
  let q = vec3f(xz.x + cu.wind.x * 1.3, h - cu.wind.w, xz.y + cu.wind.y * 1.3) / DETAIL_TILE;
  let sw = textureSampleLevel(detailTex, rep, q.xzy * 0.37, 0.0).a;
  let dn = textureSampleLevel(detailTex, rep, q.xzy + (sw - 0.5) * vec3f(0.11, 0.05, 0.11), 0.0).rgb;
  let f = dn.r * 0.6 + dn.g * 0.25 + dn.b * 0.15;
  let dm = mix(f, 1.0 - f, sat(hf * 4.0));
  let e = cu.misc.y * dm * (1.0 - smoothstep(30000.0, 60000.0, dist));
  return sat(remap(b, e, 1.0, 0.0, 1.0));
}`;

// ---- marching ----------------------------------------------------------------------------------------------
// Needs: cu, au, transTex, skyTex, irrCube, noiseTex, lin, rep + density chunks.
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
  return (1.0 - g2) * (1.0 + a * c * c) / (4.0 * PI * (1.0 + a * (1.0 + 2.0 * g2) / 3.0) * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}
fn cloudPhase(c: f32, k: f32) -> f32 { return mix(hg(c, 0.9946 * k), draine(c, 0.5938 * k, 27.11), 0.4982); }
${WGSL_SUN_AT}
${WGSL_SKY_RAD}
// Optical depth toward the sun through the base shape: short steps first (self-shadowing of the cauliflower), then
// growing ones out to a few kilometres (the shadow of the cloud's bulk and of its neighbours).
// fine: erode the first steps too (dist: of the point from the camera), so the billows shadow one another.
fn lightOD(p: vec3f, L: vec3f, n: i32, fine: bool, dist: f32) -> f32 {
  var od = 0.0; var t = 0.0; var seg = 18.0;
  let grow = pow(222.0, 1.0 / f32(n));          // (n steps reach about 4 km)
  for (var i = 0; i < n; i++) {
    let q = p + L * (t + seg * 0.5);
    if (q.y > cu.layer.y || q.y < cu.layer.x) { break; }
    let hf = (q.y - cu.layer.x) / (cu.layer.y - cu.layer.x);
    var d = baseDensity(q.xz, q.y, hf, weather(q.xz));
    if (fine && i < 3 && d > 0.0) { d = erode(d, q.xz, q.y, hf, dist); }
    od += d * seg;
    t += seg; seg *= grow;
  }
  return od;
}
// High cirrus: fibrous ice streaks on a shell, in drifting patches rather than an even sheet, lit at their own
// altitude (ice: a forward lobe and the sky). Premultiplied radiance in rgb, coverage in a.
fn cirrus(rd: vec3f, ambUp: vec3f) -> vec4f {
  if (rd.y <= 0.0 || cu.misc.w <= 0.0) { return vec4f(0.0); }
  let alt = 8600.0;
  let t = shellT(cu.cam.y, rd.y, alt);
  let wp = cu.cam.xz + rd.xz * t + cu.wind.xy * 0.4;
  let pm = textureSampleLevel(noiseTex, rep, wp / 210000.0 + vec2f(0.13, 0.71), 0.0);
  let cover = smoothstep(0.45, 0.7, pm.r);
  if (cover <= 0.001) { return vec4f(0.0); }
  // the streaks run along a direction that wanders over the sky (Perlin fbm stretched across it, at a level of the
  // mip chain that matches the footprint of a pixel so the far sheet does not shimmer)
  let ang = 0.6 + (pm.r - 0.5) * 2.0;
  let w = vec2f(cos(ang), sin(ang));
  let q = wp / 26000.0;
  let p = vec2f(dot(q, w), dot(q, vec2f(-w.y, w.x)) * 4.0);
  let lv = log2(max(t * 0.0018 / 25.0, 1.0));
  let a = textureSampleLevel(noiseTex, rep, p, lv).r;
  let b = textureSampleLevel(noiseTex, rep, p * vec2f(2.3, 1.7) + vec2f(0.31, 0.77), lv + 0.5).r;
  var alpha = smoothstep(0.56, 0.8, a * 0.65 + b * 0.35) * cover;
  if (alpha <= 0.001) { return vec4f(0.0); }
  let L = au.sunDir.xyz;
  let c = dot(rd, L);
  let col = sunAtAlt(alt) * (0.03 + 0.5 * hg(c, 0.75)) * mix(1.0, 0.7, alpha) + ambUp * 0.6;
  alpha *= exp(-t / 160000.0) * smoothstep(0.0, 0.05, rd.y) * 0.55 * cu.misc.w;
  return vec4f(col * alpha, alpha);
}
struct CloudHit { col: vec4f, front: f32 }
// rd: unit view ray; n: primary steps; ls: light steps; jit: 0..1 start offset; full: use detail erosion
fn marchClouds(rd: vec3f, n: i32, ls: i32, jit: f32, full: bool) -> CloudHit {
  var hit: CloudHit; hit.col = vec4f(0.0, 0.0, 0.0, 1.0); hit.front = 1e9;
  let h0 = cu.cam.y; let mu = rd.y;
  let hb = cu.layer.x; let ht = cu.layer.y;
  let ambUp = textureSampleLevel(irrCube, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
  let ci = cirrus(rd, ambUp);
  if (mu < 0.0 && shellT(h0, mu, 0.0) > 0.0) { return hit; }
  var t0 = 0.0;
  if (h0 < hb) { t0 = shellT(h0, mu, hb); }
  var t1 = shellT(h0, mu, ht);
  if (t0 < 0.0 || t1 < 0.0 || t0 > 150000.0) { hit.col = vec4f(ci.rgb, 1.0 - ci.a); return hit; }
  t1 = min(t1, t0 + cu.march.z);
  let L = au.sunDir.xyz;
  let cosT = dot(rd, L);
  // scattering orders as octaves (Wrenninge 2013): each keeps a share of the energy (a), sees a thinner cloud toward
  // the sun (b) and scatters more evenly (k). The first is the single scattering with the full droplet lobe.
  var ph: array<f32, ${OCTAVES}>;
  let ok = array<f32, ${OCTAVES}>(${OCT_K});
  for (var o = 0; o < ${OCTAVES}; o++) { ph[o] = cloudPhase(cosT, ok[o]) * pow(${OCT_A}, f32(o)); }
  let sunB = sunAtAlt(hb); let sunT = sunAtAlt(ht);
  // Ambient: in-scattered light of the sky above (isotropic: half the radiance of the hemisphere it fills) toward the
  // tops, and of the sunlit land below toward the base.
  let gnd = vec3f(0.11) * (sunB * max(L.y, 0.0) / PI + ambUp);
  var ambT = ambUp * 0.5 * cu.misc.z; var ambB = gnd * 0.5 * cu.misc.z;
  // A closed deck (rain): what reaches its base has been scattered many times on the way down. It keeps the colour of
  // the light falling on the TOP of the layer (the sun up there and the sky above it, not the low sun reddened by
  // the air below) with most of its hue washed out, and arrives as an even glow: about a quarter of what fell on
  // the top comes out underneath. No beam of the sun survives, so the sun term loses its colour and its lobe too.
  let over = cu.extra.z;
  var glow = vec3f(0.0);
  if (over > 0.0) {
    let topE = sunT * max(L.y, 0.0) + skyRad(vec3f(0.0, 1.0, 0.0)) * PI;
    glow = mix(vec3f(luma(topE)), topE, 0.12) * vec3f(0.94, 0.99, 1.07) / PI;              // (water cloud is faintly blue-grey from below)
    ambB *= 1.0 - over; ambT *= 1.0 - over;
  }
  // the dark, sugar-like edges of a cloud seen with the sun behind the viewer (in-scatter probability, below)
  let powderK = sat(0.5 - 0.75 * cosT);
  // steps grow with distance (a pixel covers more cloud far away) and stretch over empty air
  let stepK = 64.0 / f32(n);
  var T = 1.0; var acc = vec3f(0.0); var apSum = 0.0; var apW = 0.0;
  var t = t0 + clamp(30.0 + t0 * 0.008, 30.0, 520.0) * stepK * jit;
  for (var i = 0; i < n * 2; i++) {
    if (t >= t1) { break; }
    var dt = clamp(30.0 + t * 0.008, 30.0, 520.0) * stepK;
    let h = h0 + mu * t + t * t / (2.0 * RP);
    let hf = (h - hb) / (ht - hb);
    let xz = cu.cam.xz + rd.xz * t;
    let wx = weather(xz);
    var dens = 0.0; var lod = 0.0;
    if ((wx.x > 0.002 || cu.extra.z > 0.0) && hf > 0.0 && hf < 1.0) {
      lod = baseDensity(xz, h, hf, wx);
      dens = lod;
      if (full && dens > 0.0) { dens = erode(dens, xz, h, hf, t); }
    }
    if (dens > 0.0) {
      let sig = dens * cu.layer.z;
      // X: in-scattered radiance per unit extinction. Integrated over the step as X (1 - e^(-sig dt)), never as
      // (S - S tr) / sig: a density so small that sig flushes to zero made that 0 / 0 on GPUs that keep denormals
      // in the comparison above (Apple, SwiftShader), and the NaN then lived on through the sky probe.
      var S = vec3f(0.0);
      if (over < 0.999) {
        let od = lightOD(vec3f(xz.x, h, xz.y), L, ls, full, t) * cu.layer.z;
        var ms = 0.0;
        for (var o = 0; o < ${OCTAVES}; o++) { ms += ph[o] * exp(-pow(${OCT_B}, f32(o)) * od); }
        // in-scatter probability (Schneider 2017): light scattered toward the eye needs cloud around the point to
        // come from, so the thin edges and the very base are darker than the body (seen from the sunny side)
        let depthP = 0.05 + pow(lod, remap(hf, 0.3, 0.85, 0.5, 2.0));
        let vertP = pow(remap(hf, 0.07, 0.14, 0.1, 1.0), 0.8);
        let inP = mix(1.0, sat(depthP * vertP * 1.6), powderK);
        let sunC = mix(sunB, sunT, hf) * (1.0 - over);
        // ambient: the sky's share falls into the cloud from its top (an estimate of the cloud above this point)
        let ambOD = sig * (ht - h) * 0.12;
        S = sunC * ms * inP * ${MS_GAIN} + mix(ambB, ambT * exp(-min(ambOD, 8.0)), pow(hf, 0.6));
      }
      if (over > 0.0) {
        // the light falling on the top of the deck, diffused down through whatever cloud is above this point (two-
        // stream transmission, 1 / (1 + 0.75 tau (1 - g))): the thin places glow, the heavy ones are dark
        let up = lightOD(vec3f(xz.x, h, xz.y), vec3f(0.0, 1.0, 0.0), 5, false, t) * cu.layer.z;
        S += glow * (over / (1.0 + 0.27 * up));
      }
      let tr = exp(-sig * dt);
      acc += T * S * (1.0 - tr);
      let a = T * (1.0 - tr);
      apSum += t * a; apW += a;
      T *= tr;
      if (T < 0.93 && hit.front > 1e8) { hit.front = t; }
      if (T < 0.01) { break; }
    } else { dt *= 2.0; }
    t += dt;
  }
  if (apW > 0.0) {
    let fade = exp(-(apSum / apW) / cu.misc.x);
    acc = acc * fade + skyRad(rd) * (1.0 - T) * (1.0 - fade);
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
${DENSITY_BASE}
${DENSITY_DETAIL}
${WGSL_VIEW_RAY}
${WGSL_CLOUD_SHADOW}
${MARCH}
// Crepuscular rays: how much of the haze along the view ray, up to the scene or the cloud base, stands in the sun
// rather than in the shadow of a cloud (weighted by the haze's density, which falls off with height). The lighting
// pass takes the sun's share of the aerial perspective (and of the sky's light from below the clouds) down by it,
// so beams of light and shadow fan out from the gaps in the layer, as in a unified participating-media model
// (Bauer 2019): the same cloud field lights the clouds, shades the ground and shades the air.
fn shaftVis(rd: vec3f, tEnd: f32, jit: f32) -> f32 {
  if (cu.shadow.w <= 0.0 || cu.extra.z > 0.0 || tEnd <= 1.0) { return 1.0; }
  var sv = 0.0; var sw = 0.0; var tp = 0.0;
  for (var i = 0; i < 20; i++) {
    let f = (f32(i) + jit) / 20.0;
    let t = tEnd * f * f;
    let p = cu.cam.xyz + rd * t;
    let w = exp(-max(p.y - view.fog.z, 0.0) / 1500.0) * (t - tp);
    sv += cloudShadow(p) * w; sw += w; tp = t;
  }
  return sv / max(sw, 1e-6);
}
@compute @workgroup_size(8, 8) fn trace(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= cu.dims.z || f32(id.y) >= cu.dims.w) { return; }
  let hp = vec2f(id.xy) * cu.extra.x + cu.frame.xy;
  let uv = (hp + 0.5) / cu.dims.xy;
  let rd = normalize(viewRayUV(uv, vec2f(0.0)));
  let jit = fract(ign(vec2f(id.xy), view.camUp.w) + cu.cam.w);
  let h = marchClouds(rd, i32(cu.march.x), i32(cu.march.y), jit, true);
  // the air the ray crosses below the layer: to the surface it meets, else to the cloud base (or the horizon)
  let dpx = vec2i(clamp(uv * view.size.xy, vec2f(0.0), view.size.xy - 1.0));
  let d = textureLoad(sceneDepth, dpx, 0);
  var tEnd = 40000.0;
  if (d > 0.0) { tEnd = view.camRight.w / d * length(viewRayUV(uv, vec2f(0.0))); }
  if (cu.cam.y < cu.layer.x && rd.y > 0.0) { tEnd = min(tEnd, max(shellT(cu.cam.y, rd.y, cu.layer.x), 0.0)); }
  let vis = shaftVis(rd, min(tEnd, 40000.0), fract(jit + 0.5));
  textureStore(outColor, id.xy, finite4(h.col, vec4f(0.0, 0.0, 0.0, 1.0)));
  textureStore(outDepth, id.xy, vec4f(min(h.front * 0.001, 60000.0), vis, 0.0, 1.0));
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
${WGSL_VIEW_RAY}
@compute @workgroup_size(8, 8) fn resolve(@builtin(global_invocation_id) id: vec3u) {
  let dims = cu.dims.xy;
  if (f32(id.x) >= dims.x || f32(id.y) >= dims.y) { return; }
  let uv = (vec2f(id.xy) + 0.5) / dims;
  let dir = viewRayUV(uv, vec2f(0.0));
  let pc = view.prevViewProjNJ * vec4f(dir, 0.0);
  let puv = ndcToUv(pc.xy / pc.w);
  let valid = pc.w > 0.0 && all(puv > vec2f(0.0)) && all(puv < vec2f(1.0)) && cu.frame.w < 0.5;
  let tmax = vec2i(cu.dims.zw) - 1;
  let step = u32(cu.extra.x);
  let tp = min(vec2i(id.xy / step), tmax);
  let isNew = all(vec2f(id.xy % step) == cu.frame.xy);
  var mn = vec4f(1e9); var mx = vec4f(-1e9);
  for (var j = -1; j <= 1; j++) { for (var i = -1; i <= 1; i++) {
    let c = textureLoad(traceColor, clamp(tp + vec2i(i, j), vec2i(0), tmax), 0);
    mn = min(mn, c); mx = max(mx, c);
  } }
  let cur = textureLoad(traceColor, tp, 0);
  var oc: vec4f; var od: f32; var ov: f32;
  if (valid) {
    let pad = (mx - mn) * 0.15 + vec4f(vec3f(0.02), 0.01) * vec4f(vec3f(max(mx.r + mx.g + mx.b, 1.0)), 1.0);
    let hist = clamp(textureSampleLevel(histColor, lin, puv, 0.0), mn - pad, mx + pad);
    let hd = textureLoad(histDepth, clamp(vec2i(puv * dims), vec2i(0), vec2i(dims) - 1), 0).r;
    let hv = textureSampleLevel(histDepth, lin, puv, 0.0).g;
    let cd = textureLoad(traceDepth, tp, 0);
    if (isNew) { oc = mix(hist, cur, cu.frame.z); od = cd.r; } else { oc = hist; od = hd; }
    // (the shaft term is noisy per trace: it keeps a long history, clamped to the traced neighbourhood)
    var vmn = 1.0; var vmx = 0.0;
    for (var j = -1; j <= 1; j++) { for (var i = -1; i <= 1; i++) {
      let v = textureLoad(traceDepth, clamp(tp + vec2i(i, j), vec2i(0), tmax), 0).g;
      vmn = min(vmn, v); vmx = max(vmx, v);
    } }
    ov = mix(clamp(hv, vmn - 0.05, vmx + 0.05), cd.g, select(0.0, 0.15, isNew));
  } else {
    let suv = min(uv * cu.dims.zw, cu.dims.zw - 0.5) / vec2f(textureDimensions(traceColor));
    oc = textureSampleLevel(traceColor, lin, suv, 0.0);
    let cd = textureLoad(traceDepth, tp, 0);
    od = cd.r; ov = cd.g;
  }
  textureStore(outColor, id.xy, finite4(oc, vec4f(0.0, 0.0, 0.0, 1.0)));
  textureStore(outDepth, id.xy, finite4(vec4f(od, ov, 0.0, 1.0), vec4f(60.0, 1.0, 0.0, 1.0)));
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
${DENSITY_BASE}
${DENSITY_DETAIL}
${MARCH}
@compute @workgroup_size(8, 8) fn dome(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2u(${DOME_SIZE[0]}u, ${DOME_SIZE[1]}u);
  if (id.x >= size.x || id.y >= size.y) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(size);
  let rd = domeDir(uv);
  let jit = fract(ign(vec2f(id.xy), cu.cam.w * 64.0) + 0.5);
  let h = marchClouds(rd, 26, 3, jit, true);
  var c = h.col;
  if (cu.frame.w < 0.5) { c = mix(textureLoad(domeHist, id.xy, 0), c, 0.25); }
  textureStore(domeOut, id.xy, finite4(c, vec4f(0.0, 0.0, 0.0, 1.0)));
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
${DENSITY_BASE}
// Transmittance toward the sun from points on the cloud base, over the same path length the clouds shade themselves with.
@compute @workgroup_size(8, 8) fn shadowMap(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${SHADOW_RES}u || id.y >= ${SHADOW_RES}u) { return; }
  let uv = (vec2f(id.xy) + 0.5) / ${SHADOW_RES}.0;
  let q = cu.shadow.xy + (uv - 0.5) * cu.shadow.z;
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
    od += baseDensity(xz, h, (h - cu.layer.x) / (cu.layer.y - cu.layer.x), weather(xz)) * ds;
  }
  textureStore(outShadow, id.xy, vec4f(exp(-od * cu.layer.z), 0.0, 0.0, 1.0));
}`;

const QUALITY = {
  // steps, light steps, history weight of a fresh sample, trace step (2: a quarter of the pixels per frame)
  medium: [40, 4, 0.4, 2],
  high: [64, 6, 0.2, 1],
  ultra: [160, 10, 0.12, 1],
};

class Clouds {
  constructor() {
    this.base = 2600; this.top = 5300;
    this.extinction = 0.08;
    this.coverage = 0.6;
    this.apDistance = 30000;
    this.detail = 0.6;
    this.ambient = 1.0;
    this.cirrus = 0.55;
    this.windSpeed = 7;            // m/s drift of the layer
    this.mode = 'high';            // 'low' (panorama only), 'medium', 'high', 'ultra'
    this.shadows = true;
    this.shadowStrength = 0.82;
    this.overcast = 0;             // 0 broken cloud lit by the sun .. 1 a closed rain deck (see CloudU.extra.z)
    this.contactShadows = true;    // lighting-pass screen-space contact shadows (off on Low)
    this.wind = [0, 0];
    this.frame = 0;
    this.version = 0;
    this.data = new Float32Array(36);
  }

  // atmo: Atmosphere (its init() may still be running), noise: the baked 2D noise texture
  // atmoReady: resolves once atmo.init() has finished (the pipelines here compile meanwhile)
  async init(atmo, noise, atmoReady) {
    const d = gpu.device;
    this.ubo = uniformBuffer('clouds', this.data.byteLength);
    this.shape = texture('cloud-shape', 'rgba8unorm', SHAPE_RES, SHAPE_RES, { layers: SHAPE_RES, dimension: '3d', usage: STORE() });
    this.detailTex = texture('cloud-detail', 'rgba8unorm', DETAIL_RES, DETAIL_RES, { layers: DETAIL_RES, dimension: '3d', usage: STORE() });
    this.weather = texture('cloud-weather', 'rgba8unorm', WEATHER_RES, WEATHER_RES, { usage: STORE() });
    const C = GPUTextureUsage;
    this.domeA = texture('cloud-dome', 'rgba16float', DOME_SIZE[0], DOME_SIZE[1], { usage: C.STORAGE_BINDING | C.TEXTURE_BINDING | C.COPY_SRC });
    this.domeB = texture('cloud-dome-hist', 'rgba16float', DOME_SIZE[0], DOME_SIZE[1], { usage: C.TEXTURE_BINDING | C.COPY_DST });
    this.shadowTex = texture('cloud-shadow', 'rgba16float', SHADOW_RES, SHADOW_RES, { usage: STORE() });
    this._dummyView = texture('cloud-dummy', 'rgba16float', 1, 1, { usage: C.TEXTURE_BINDING }).createView();
    this.outView = this._dummyView; this.outDView = this._dummyView;
    this.shapeView = this.shape.createView({ dimension: '3d' });
    this.detailView = this.detailTex.createView({ dimension: '3d' });
    this.weatherView = this.weather.createView();
    this.domeView = this.domeA.createView();
    this.shadowView = this.shadowTex.createView();

    const noiseFns = NOISE_WGSL.split('@group(0)')[0];
    const [gShape, gDetail, gWeather, pTrace, pResolve, pDome, pShadow] = await Promise.all([
      computePassPipeline('cloud-gen-shape', NOISE_WGSL, 'genShape'), computePassPipeline('cloud-gen-detail', noiseFns + DETAIL_GEN, 'genDetail'),
      computePassPipeline('cloud-gen-weather', noiseFns + WEATHER_GEN, 'genWeather'),
      computePassPipeline('cloud-trace', TRACE_CS, 'trace'), computePassPipeline('cloud-resolve', RESOLVE_CS, 'resolve'),
      computePassPipeline('cloud-dome', DOME_CS, 'dome'), computePassPipeline('cloud-shadow', SHADOW_CS, 'shadowMap'),
    ]);
    Object.assign(this, { pTrace, pResolve, pDome, pShadow });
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
    this.gDome = bindGroup(pDome, 0, [this.ubo, ...this.marchRes, this.domeB.createView(), this.domeView]);
    this.gShadow = bindGroup(pShadow, 0, [this.ubo, atmo.ubo, this.shapeView, this.weatherView, rep, this.shadowView]);
  }

  _freeScreen() {
    if (!this.out) return;
    for (const t of [this.traceC, this.traceD, this.out, this.outD, this.hist, this.histD]) t.destroy();
    this.traceC = this.traceD = this.out = this.outD = this.hist = this.histD = null;
    this.gTrace = this.gResolve = null;
    this.outView = this._dummyView; this.outDView = this._dummyView;
  }

  setMode(mode) {
    mode = mode === 'auto' ? 'high' : mode;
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
    this.out = texture('clouds', 'rgba16float', cw, ch, { usage: S | C.COPY_SRC });
    this.outD = texture('clouds-depth', 'rgba16float', cw, ch, { usage: S | C.COPY_SRC });
    this.hist = texture('clouds-hist', 'rgba16float', cw, ch, { usage: C.TEXTURE_BINDING | C.COPY_DST });
    this.histD = texture('clouds-hist-depth', 'rgba16float', cw, ch, { usage: C.TEXTURE_BINDING | C.COPY_DST });
    this.outView = this.out.createView(); this.outDView = this.outD.createView();
    this.gTrace = bindGroup(this.pTrace, 0, [viewUbo, this.ubo, ...this.marchRes, this.traceC.createView(), this.traceD.createView(), depthView, this.shadowView]);
    this.gResolve = bindGroup(this.pResolve, 0, [viewUbo, this.ubo, this.traceC.createView(), this.traceD.createView(), this.hist.createView(), this.histD.createView(), sampler('linear'), this.outView, this.outDView]);
    this.reset = true;
  }

  get traced() { return this.mode !== 'low'; }

  // Per frame, before the atmosphere update: uniforms. camPos: world camera position, sunDir, dt (s), reset: drop history.
  prepare(camPos, sunDir, dt, time, reset) {
    this.frame++;
    const q = QUALITY[this.mode] || QUALITY.high;
    this.wind[0] += 0.82 * this.windSpeed * dt; this.wind[1] += 0.57 * this.windSpeed * dt;
    const u = this.data, st = q[3], bayer = st === 2 ? [[0, 0], [1, 1], [1, 0], [0, 1]][this.frame & 3] : [0, 0];
    const [cw, ch] = this.size || [1, 1];
    this.dims = [cw, ch, Math.ceil(cw / st), Math.ceil(ch / st)];
    u.set([this.base, this.top, this.extinction, this.coverage], 0);
    u.set([q[0], q[1], 60000, this.traced ? 1 : 0], 4);
    u.set([bayer[0], bayer[1], q[2], reset || this.reset ? 1 : 0], 8);
    u.set(this.dims, 12);
    // shadow map: centred where the sun ray from the camera crosses the cloud base, snapped to its texels
    const size = 26000, Ly = Math.max(sunDir[1], 0.035), off = (this.base - camPos[1]) / Ly, texel = size / SHADOW_RES;
    const sx = Math.round((camPos[0] + sunDir[0] * off) / texel) * texel, sz = Math.round((camPos[2] + sunDir[2] * off) / texel) * texel;
    const strength = this.shadows && this.traced ? this.shadowStrength * saturate((sunDir[1] + 0.01) / 0.04) : 0;
    u.set([sx, sz, size, strength], 16);
    u.set([this.wind[0], this.wind[1], time, time * 2.2], 20);
    u.set([camPos[0], camPos[1], camPos[2], ((this.frame * 0.618034) % 1)], 24);
    u.set([this.apDistance, this.detail, this.ambient, this.cirrus], 28);
    u.set([st, this.traced && this.contactShadows ? 1 : 0, this.overcast, this.rtgi ? 1 : 0], 32);
    gpu.device.queue.writeBuffer(this.ubo, 0, u);
    this.reset = false;
    this.shadowOn = strength > 0;
  }

  // Encoded between the sky-view LUT and the environment probe (the probe composites the panorama).
  encodeDome(enc) {
    const c = enc.beginComputePass({ label: 'cloud-dome' });
    dispatch2D(c, this.pDome, this.gDome, DOME_SIZE[0], DOME_SIZE[1]);
    if (this.shadowOn) dispatch2D(c, this.pShadow, this.gShadow, SHADOW_RES, SHADOW_RES);
    c.end();
    enc.copyTextureToTexture({ texture: this.domeA }, { texture: this.domeB }, DOME_SIZE);
  }

  // Screen clouds: quarter-resolution trace, then the half-resolution temporal resolve.
  run(enc) {
    if (!this.traced || !this.out) return;
    const [cw, ch, tw, th] = this.dims;
    const c = enc.beginComputePass({ label: 'clouds' });
    dispatch2D(c, this.pTrace, this.gTrace, tw, th);
    dispatch2D(c, this.pResolve, this.gResolve, cw, ch);
    c.end();
    enc.copyTextureToTexture({ texture: this.out }, { texture: this.hist }, [cw, ch]);
    enc.copyTextureToTexture({ texture: this.outD }, { texture: this.histD }, [cw, ch]);
  }
}

export { WGSL_CLOUD_U, WGSL_CLOUD_SHADOW, Clouds };
