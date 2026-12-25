// WGSL for the forest: the mesh LODs (G-buffer, shadow, impostor bake), the view-dependent impostors (hemi-octahedral,
// lit by the deferred pipeline from baked albedo, normal and depth) and the per-frame GPU culling pass that sorts
// every plant into per-view, per-type, per-LOD lists for indirect draws.
import { WGSL_VIEW, WGSL_COMMON, WGSL_GBUFFER, WGSL_FRAME_BINDINGS, WGSL_WET, WGSL_LAYERS, MODEL } from '../../render/common.js';
import { MAT } from '../../render/textures.js';
import { FOLIAGE, LEAF_ROUGH } from './foliagetex.js';

const IMP = { F: 7, FW: 96, FH: 192, ROWS: 5 };  // frames per side, frame size in texels, rows of the impostor hull
const MAX_TYPES = 18;
const VIEWS = 5;                                 // main view + four shadow cascades

// Instance: a = base xyz, yaw; b = scale, type, seed, tint.
// Type: lod = full->reduced, reduced->far (m; one distance for a type with an impostor), fade widths; imp = crown radius, y0, y1, impostor layer (-1 none);
//       look = bark tint, translucency; misc = list offset, last shadow cascade, foliage roughness, mesh flags (1 = undergrowth);
//       prof0, prof1.xy: the crown's half-width (share of the impostor's) at the hull's six rows in a side view;
//       leaf.x: the share of the translucency the mesh's leaves keep on average for their thickness (LEAF_THIN)
const LEAF_THIN = [0.55, 1.1];                  // share of a type's translucency from the thickest to the thinnest texel
// How far a leaf's colour is drawn toward grey. The atlas has the hue of single leaves scanned flat; photographs of beech,
// birch and mixed woods beside Spa and the Nordschleife have crowns of blue 0.60-0.77 of green (sRGB), where those leaves
// have 0.51-0.54: their cuticles mirror the sky at every angle.
const LEAF_GREY = 0.18;
const WGSL_VEG_TYPES = /* wgsl */`
struct Inst { a: vec4f, b: vec4f }
struct TypeI { lod: vec4f, imp: vec4f, look: vec4f, misc: vec4f, prof0: vec4f, prof1: vec4f, leaf: vec4f }
// No two trees of a stand are as broad for their height: the plant's scale across and up
fn stature(I: Inst) -> vec3f { let w = I.b.x * mix(0.8, 1.2, fract(I.b.z * 5.31)); return vec3f(w, I.b.x, w); }
fn standAO(stand: vec2f, lh: f32) -> f32 { return 1.0 - stand.x * 0.6 * (1.0 - sat(lh / max(stand.y * 0.8, 1.0))); }`;

// Wind, in three levels (Sousa, "Vegetation Procedural Animation and Shading in Crysis", GPU Gems 3 ch. 16, 2007;
// Zioma, "GPU-Generated Procedural Wind Animations for Trees", GPU Gems 3 ch. 6, 2007):
//  - main bending: the whole plant leans downwind and sways about the lean, bent along its height by Sousa's smooth
//    bend factor ((1 + x)^4 - (1 + x)^2, normalised) with the vertex's distance from the base kept (no stretching),
//    at the stem's natural frequency: f ~ DBH / H^2 (Moore & Maguire, "Natural sway frequencies and damping ratios of
//    trees", Trees 18, 2004), some 0.2-0.5 Hz for conifers of 15-25 m; here 0.25 Hz at 25 m, as 1 / H;
//  - branch bending: every branch (its own phase, vertex colour b) bobs up and down and swings downwind, weighted by
//    how far out it is (flex, colour g), with Sousa's summed smoothed triangle waves at incommensurate rates;
//  - leaf flutter: card edges flutter along the crown normal at a few hertz; poplars far more (their laterally
//    flattened petioles twist easily: Niklas, "The elastic moduli and mechanics of Populus tremuloides petioles in
//    bending and torsion", American Journal of Botany 78, 1991).
// Gusts are not uniform: they travel downwind across the forest as coherent waves over the canopy (Finnigan,
// "Turbulence in plant canopies", Annual Review of Fluid Mechanics 32, 2000), here at 5 m/s, so a gust is seen to roll
// over a hillside. Everything is a function of time, evaluated at this frame's time and the last's for the motion
// vectors FSR needs on every moving pixel. The impostors take the main bending at their hull's vertices.
const WGSL_WIND = /* wgsl */`
fn smoothTri4(x: vec4f) -> vec4f { let t = abs(fract(x + 0.5) * 2.0 - 1.0); return t * t * (3.0 - 2.0 * t); }
fn gustAt(base: vec3f, t: f32) -> f32 {
  let dir = view.wind.xy;
  let x = dot(base.xz, dir) - 5.0 * t; let y = dot(base.xz, vec2f(-dir.y, dir.x));
  let g = 0.6 * sin(x * 0.045 + 0.8 * sin(y * 0.013)) + 0.4 * sin(x * 0.11 + y * 0.03 + 1.3);
  return 0.62 + 0.38 * g;
}
// displacement of a point at height h (m) over the base of a plant of height H
fn mainSwayG(h: f32, H: f32, seed: f32, dir: vec3f, t: f32, g: f32) -> vec3f {
  let str = view.wind.z;
  let f = clamp(6.25 / max(H, 2.0), 0.2, 1.2);
  let ph = seed * 40.0;
  let x = sat(h / max(H, 1.0)) + 1.0;
  let x2 = x * x;
  let bf = (x2 * x2 - x2) / 12.0;
  let amp = str * (0.012 * H + 0.03);
  let along = amp * (0.6 * g + (0.25 + 0.2 * g) * sin(TAU * f * t + ph));
  let across = amp * 0.22 * g * sin(TAU * f * 1.31 * t + ph * 1.7);
  return (dir * along + vec3f(-dir.z, 0.0, dir.x) * across) * bf;
}
fn mainSway(h: f32, H: f32, seed: f32, base: vec3f, t: f32) -> vec3f {
  return mainSwayG(h, H, seed, vec3f(view.wind.x, 0.0, view.wind.y), t, gustAt(base, t));
}
// Sousa's length preservation: the displaced point keeps its distance from the base
fn bendKeep(lp: vec3f, d: vec3f) -> vec3f { let l = length(lp); return select(lp + d, normalize(lp + d) * l, l > 1e-3); }
// detail: branch bending and leaf flutter (in world space), for a mesh vertex
fn detailWind(col: vec4f, edge: f32, flutterK: f32, N: vec3f, seed: f32, base: vec3f, t: f32, g: f32) -> vec3f {
  let str = view.wind.z;
  let dir = vec3f(view.wind.x, 0.0, view.wind.y);
  let bph = col.b * 37.0 + seed * 11.0 + dot(base, vec3f(0.031, 0.0, 0.017));
  let w = smoothTri4(vec4f(t * 0.975 + bph, t * 0.393 + bph * 1.3, t * 3.75 + col.a * 13.0 + bph, t * 1.93 + col.a * 7.0)) * 2.0 - 1.0;
  let fl = col.g * col.g * str * (0.35 + 0.65 * g);
  var d = vec3f(0.0, (w.x + w.y) * 0.045, 0.0) * fl + dir * ((w.y * 0.5 + 0.5) * 0.05 * fl);
  // leaf flutter: the card's outer edge and tip, along the crown normal
  d += N * ((w.z + w.w * 0.5) * 0.014 * edge * flutterK * str * (0.4 + 0.6 * g));
  return d;
}`;

const GROUP1 = /* wgsl */`
struct DrawU { base: u32, lod: u32, view: u32, _pad: u32 }
@group(1) @binding(0) var<uniform> du: DrawU;
@group(1) @binding(2) var<storage, read> inst: array<Inst>;
@group(1) @binding(3) var<storage, read> vis: array<u32>;
@group(1) @binding(4) var<uniform> types: array<TypeI, ${MAX_TYPES}>;
@group(1) @binding(5) var sprayA: texture_2d_array<f32>;
@group(1) @binding(6) var sprayN: texture_2d_array<f32>;
@group(1) @binding(7) var impA: texture_2d_array<f32>;
@group(1) @binding(8) var impN: texture_2d_array<f32>;
@group(1) @binding(9) var vsamp: sampler;
// The first word per plant in vis holds the cutoffs used to emit its lists: x the full mesh's share of the pixels, y
// the full and reduced meshes' together (the rest is the impostor's), z the full mesh's share in the second cascade.
// Every view, the main one and the shadow cascades, draws a plant at the same LOD with the same dither (carlod.js
// LodFades, common.js lodFadeKeep; research: UE's shadow depth passes follow the main view's LOD), except that the
// shadow maps take the reduced mesh (the same layout thinned) in place of the full one where their texels are coarse:
// the two cached cascades, and the second cascade for trees beyond the receivers it serves (CULL_WGSL).
fn lodInterval(id: u32) -> vec2f {
  let cuts = unpack4x8unorm(vis[id]);
  let full = select(cuts.x, cuts.z, du.view == 2u);
  if (du.lod == 0u) { return vec2f(0.0, full); }
  if (du.lod == 1u) { return vec2f(select(full, 0.0, du.view >= 3u), cuts.y); }
  return vec2f(cuts.y, 1.0);
}
fn outsideLod(pixel: vec2f, interval: vec2f) -> bool {
  if (interval.x == 0.0 && interval.y == 1.0) { return false; }
  // The mesh and impostor need complementary tests. A fixed 4x4
  // threshold leaves checkerboards in the sky through thin branches.
  // A per-pixel permutation avoids the long diagonal runs that appear
  // when an interleaved gradient is magnified by the temporal upscaler.
  let pos = vec2u(pixel);
  var h = (pos.x + 8191u * pos.y) * 747796405u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  let phase = select(0.0, fract((view.camUp.w % 4096.0) * 0.618034), du.view == 0u);
  let noise = fract(f32((h >> 22u) ^ h) * 2.3283064e-10 + phase);
  return noise < interval.x || noise >= interval.y;
}
fn rotY(p: vec3f, c: f32, s: f32) -> vec3f { return vec3f(c * p.x + s * p.z, p.y, -s * p.x + c * p.z); }
fn unrotY(p: vec3f, c: f32, s: f32) -> vec3f { return vec3f(c * p.x - s * p.z, p.y, s * p.x + c * p.z); }
// Instance tint: from tree to tree a stand differs by a quarter in brightness and a little in hue, one in twenty-five
// more: it leafed out or is turning before the rest
fn treeTint(t: f32) -> vec3f { return mix(vec3f(0.78, 0.83, 0.92), vec3f(1.18, 1.14, 0.95), t) * mix(vec3f(1.0), vec3f(1.12, 1.0, 0.86), smoothstep(0.96, 1.0, t)); }
`;

const VEG_WGSL = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_GBUFFER}
${WGSL_FRAME_BINDINGS}
${WGSL_WET}
${WGSL_LAYERS}
${WGSL_VEG_TYPES}
${GROUP1}
${WGSL_WIND}
struct BakeU { r: vec4f, u: vec4f, d: vec4f, ext: vec4f, look: vec4f }   // frame basis; ext: half width, half height, centre y, depth radius; bark tint, translucency
@group(2) @binding(0) var<uniform> bk: BakeU;

struct VIn { @location(0) pos: vec3f, @location(1) normal: vec4f, @location(2) uv: vec2f, @location(3) col: vec4f }
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f,
  @location(1) nrm: vec3f,
  @location(2) uv: vec2f,
  @location(3) col: vec4f,                                    // ao, flex, phase, card random
  @location(4) @interpolate(flat) code: u32,
  @location(5) @interpolate(flat) fade: vec2f,
  @location(6) @interpolate(flat) look: vec4f,                // tree tint rgb, translucency
  @location(7) @interpolate(flat) bark: vec3f,                // bark tint
  @location(8) prev: vec3f,
  @location(9) lh: f32,                                      // height over the plant's base (m)
  @location(10) @interpolate(flat) stand: vec2f,              // how deep in a stand (0..1), plant height (m)
  @location(11) bough: f32,                                   // the tone of the bough it is on (0..1)
}

// A crown's boughs differ: masses a metre or two across, this one in fresh leaf, that one older and duller. In the
// plant's own coordinates, so the impostor is baked with the same ones.
fn boughTone(p: vec3f) -> f32 {
  return 0.5 + 0.5 * sin(p.x * 1.9 + sin(p.y * 1.3) * 1.6) * sin(p.z * 2.2 + sin(p.x * 1.1 + p.y * 0.8) * 1.7);
}

fn codeOf(v: VIn) -> u32 { return u32(round(v.normal.w * 32767.0 / 512.0)); }
// leaf-card edge weight for the flutter (outer edge and tip move, the twig at the base does not), poplar x3
fn flutterEdge(v: VIn) -> f32 { return select(0.0, abs(v.uv.x - 0.5) * 1.2 + (1.0 - v.uv.y) * 0.6, codeOf(v) >= 8u); }
fn flutterK(code: u32) -> f32 { return select(1.0, 3.0, code == ${8 + FOLIAGE.POPLAR}u); }
// world position of a vertex at time t: yaw, main bending, then branch and leaf motion
fn windPos(v: VIn, I: Inst, H: f32, t: f32) -> vec3f {
  let c = cos(I.a.w); let s = sin(I.a.w);
  let lp = rotY(v.pos * stature(I), c, s);
  let seed = fract(I.b.z);
  let g = gustAt(I.a.xyz, t);
  let dir = vec3f(view.wind.x, 0.0, view.wind.y);
  let bent = bendKeep(lp, mainSwayG(lp.y, H, seed, dir, t, g));
  let Nw = rotY(v.normal.xyz, c, s);
  return I.a.xyz + bent + detailWind(v.col, flutterEdge(v), flutterK(codeOf(v)), Nw, seed, I.a.xyz, t, g);
}

@vertex fn vs(v: VIn, @builtin(instance_index) ii: u32) -> VOut {
  var o: VOut;
  let id = vis[du.base + ii];
  let I = inst[id];
  let T = types[u32(I.b.y)];
  let c = cos(I.a.w); let s = sin(I.a.w);
  let sc = I.b.x; let seed = fract(I.b.z);
  let H = T.imp.z * sc;
  let t = view.camPos.w;
  let wp = windPos(v, I, H, t);
  let wpPrev = windPos(v, I, H, t - view.camFwd.w);
  o.world = wp;
  o.nrm = rotY(v.normal.xyz, c, s);
  o.uv = v.uv; o.col = v.col;
  o.code = codeOf(v);
  o.fade = lodInterval(id);
  o.look = vec4f(treeTint(I.b.w), T.look.w);
  o.bark = T.look.rgb * (0.85 + 0.3 * fract(seed * 7.13));
  o.lh = v.pos.y * sc; o.bough = boughTone(v.pos);
  o.stand = vec2f(floor(I.b.z) / 7.0, T.imp.z * sc);
  o.pos = view.viewProj * vec4f(wp, 1.0);
  o.prev = (view.prevViewProjNJ * vec4f(wpPrev, 1.0)).xyw;
  return o;
}

struct ShadowOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) @interpolate(flat) code: u32,
  @location(2) @interpolate(flat) fade: vec2f,
}
@vertex fn vs_shadow(v: VIn, @builtin(instance_index) ii: u32) -> ShadowOut {
  let id = vis[du.base + ii];
  let I = inst[id];
  let ty = types[u32(I.b.y)];
  let code = codeOf(v);
  // (the finest cascade takes trunks and undergrowth only: the crowns' leaf cards go to the next, render/shadows.js)
  if (view.pad.w > 0.5 && code >= 8u && ty.misc.w < 0.5) { return ShadowOut(vec4f(0.0, 0.0, 2.0, 1.0), v.uv, code, vec2f(0.0, 1.0)); }
  let wp = windPos(v, I, ty.imp.z * I.b.x, view.camPos.w);
  return ShadowOut(view.viewProj * vec4f(wp, 1.0), v.uv, code, lodInterval(id));
}

// Bake: the full mesh of one type into one impostor frame (orthographic along -bk.d), no wind.
@vertex fn vs_bake(v: VIn) -> VOut {
  var o: VOut;
  let q = v.pos - vec3f(0.0, bk.ext.z, 0.0);
  o.pos = vec4f(dot(q, bk.r.xyz) / bk.ext.x, dot(q, bk.u.xyz) / bk.ext.y, 0.5 + 0.5 * dot(q, bk.d.xyz) / bk.ext.w, 1.0);
  o.world = v.pos; o.nrm = v.normal.xyz; o.uv = v.uv; o.col = v.col;
  o.code = codeOf(v);
  o.fade = vec2f(0.0, 1.0); o.look = vec4f(1.0, 1.0, 1.0, bk.look.w); o.bark = bk.look.rgb;
  o.lh = v.pos.y; o.bough = boughTone(v.pos);
  o.stand = vec2f(0.0, 10.0);
  o.prev = o.pos.xyw;
  return o;
}

// The coverage a leaf card's pixel must reach. Close up that is a half: the drawn outline. As the texture minifies the
// coverage left in it is a fraction that no fixed cut keeps (a half leaves nothing of an open spray, less fills it in),
// so the cut turns into a random number, fixed to the card and about a pixel in size, and the share of pixels that pass
// is the coverage itself (Wyman & McGuire, "Hashed Alpha Testing", I3D 2017). p: texels, lvl: mip level.
fn alphaCut(p: vec2f, lvl: f32, card: f32) -> f32 {
  let l0 = floor(lvl); let f = lvl - l0; let q = p + floor(card * 251.0) * vec2f(37.0, 91.0);
  let x = mix(hash21(floor(q * exp2(-l0)) + 0.5), hash21(floor(q * exp2(-l0 - 1.0)) + 0.5), f);
  let a = max(min(f, 1.0 - f), 1e-3); let k = 2.0 * a * (1.0 - a);
  let u = select(1.0 - (1.0 - x) * (1.0 - x) / k, select((x - 0.5 * a) / (1.0 - a), x * x / k, x < a), x < 1.0 - a);
  return mix(0.5, clamp(u, 0.04, 0.96), smoothstep(0.5, 2.5, lvl));
}
struct VegS { albedo: vec3f, N: vec3f, alpha: f32, cut: f32, rough: f32, ao: f32, param: f32, model: f32 }
struct VegGrad { px: vec3f, py: vec3f, ux: vec2f, uy: vec2f }
fn vegGrad(in: VOut) -> VegGrad {
  return VegGrad(dpdx(in.world), dpdy(in.world), dpdx(in.uv), dpdy(in.uv));
}
// Foliage: per-leaf normals and the two sides of a leaf.
// The atlas stores each blade's (or needle's) own orientation in the card's tangent frame (foliagetex.js). Here it
// is turned into world space with the card's frame, so every leaf takes the light at its own angle and a crown reads
// as thousands of leaves rather than one shaded blob; it is blended toward the crown's volume normal (the crown seen
// as a whole: SpeedTree's and most foliage pipelines' "normal blending toward a sphere"), more so with distance,
// where single leaves are below a pixel and their spread is better carried by the lighting's wrap than by
// per-pixel noise (and where the impostor, baked with the far blend, takes over).
// Thin leaves are two-sided: the front face of a card is the leaves' upper (adaxial) side, the back face their
// underside, whose normal is the opposite one. The underside is paler and duller: the spongy mesophyll scatters more
// than the palisade layer, and it lacks the glossy cuticle (abaxial reflectance some 25-35 % higher in the visible,
// LOPEX93; Jacquemoud & Ustin, "Leaf Optical Properties", 2019, ch. 4); silver fir needles show two white stomatal
// bands beneath (Farjon 2010). Light from behind passes through (the lighting's foliage model: transmission through
// the thin leaf, Jimenez et al. 2010, attenuated by the depth of crown the shadow map puts in front).
// Specular: the waxy cuticle gives broad leaves a narrower lobe than a needle shoot's (Bousquet et al., "Leaf BRDF
// measurements and model for specular and diffuse components differentiation", Remote Sensing of Environment 98, 2005).
// The atlas holds one plane per blade half, so the curvature and waviness of a real blade, which spread its glint over
// part of the leaf, are folded into a wider lobe (as Toksvig folds a normal map's spread into roughness): at 0.48 whole
// leaves lit up white against the sun like blossom.
const LEAF_ROUGH = array<f32, ${LEAF_ROUGH.length}>(${LEAF_ROUGH});
// toEye: unit vector from the surface toward the viewer
fn vegSurface(in: VOut, toEye: vec3f, dist: f32, grad: VegGrad, front: bool) -> VegS {
  let dpx = grad.px; let dpy = grad.py;
  let dux = grad.ux; let duy = grad.uy;
  let Nv = normalize(in.nrm);
  let cp = cross(dpx, dpy);
  let cpl = length(cp);
  var Ng = select(Nv, cp / cpl, cpl > 1e-10);
  if (dot(Ng, toEye) < 0.0) { Ng = -Ng; }
  var o: VegS;
  o.alpha = 1.0; o.cut = 0.5; o.rough = 0.8; o.ao = 1.0; o.param = 0.0; o.model = ${MODEL.LIT}.0;
  let code = in.code;
  // tangent frame from derivatives around the vertex normal (bark) or the card plane (foliage)
  let Nf = select(Nv, Ng, code >= ${8}u);
  let d2p = cross(dpy, Nf); let d1p = cross(Nf, dpx);
  let Tt = d2p * dux.x + d1p * duy.x; let Bt = d2p * dux.y + d1p * duy.y;
  let im = inverseSqrt(max(max(dot(Tt, Tt), dot(Bt, Bt)), 1e-20));
  let Tn = Tt * im; let Bn = Bt * im;
  if (code >= ${8}u) {
    let layer = i32(code) - 8;
    let sz = vec2f(textureDimensions(sprayA));
    let lvl = max(0.0, 0.5 * log2(max(dot(dux * sz, dux * sz), dot(duy * sz, duy * sz))));
    let ta = textureSampleGrad(sprayA, vsamp, in.uv, layer, dux, duy);
    o.alpha = ta.a; o.cut = alphaCut(in.uv * sz, lvl, in.col.a);
    let tn = textureSampleGrad(sprayN, vsamp, in.uv, layer, dux, duy);
    let nt = (tn.xy * 2.0 - 1.0) * 1.0526;                     // (the bake keeps |xy| <= 0.95)
    let nz = sqrt(max(1.0 - dot(nt, nt), 0.0));
    let up = select(-Ng, Ng, front);                            // the card's upper (adaxial) side
    let leafN = normalize(Tn * nt.x - Bn * nt.y + up * nz);
    let Nl = select(-leafN, leafN, front);                      // the surface seen: the underside's is the opposite
    let conifer = layer <= ${FOLIAGE.PINE};
    let wc = mix(select(0.3, 0.5, conifer), select(0.6, 0.72, conifer), smoothstep(12.0, 60.0, dist));
    // (the crown normal is folded into the visible side of the leaf first: blending a down-facing underside with an
    // up-facing crown normal gave a sideways normal that caught the sun's specular through the leaf as white specks;
    // a leaf lit from behind its visible face transmits, it does not reflect)
    let Nc = Nv + Nl * (2.0 * max(-dot(Nv, Nl), 0.0));
    o.N = normalize(Nl * (1.0 - wc) + Nc * wc);
    var col = mix(ta.rgb, vec3f(luma(ta.rgb)), ${LEAF_GREY}) * in.look.rgb;
    // sprays differ: some darker and bluer, some brighter
    let r = in.col.a;
    col *= mix(vec3f(0.74, 0.8, 0.9), vec3f(1.25, 1.18, 1.0), r);
    col *= mix(vec3f(0.82, 0.85, 0.9), vec3f(1.16, 1.12, 0.96), in.bough);
    var rough = LEAF_ROUGH[layer];
    if (!front && layer >= ${FOLIAGE.OAK} && layer != ${FOLIAGE.DEAD}) {
      col = mix(col * 1.3, vec3f(luma(col) * 1.3), 0.18);
      rough = min(rough + 0.18, 0.85);
    }
    if (!front && layer == ${FOLIAGE.FIR}) { col = mix(col, vec3f(0.16, 0.2, 0.19), 0.3); }
    o.albedo = col;
    // (tn.w is the height of a texel within the branchlet: the twigs under the needles sit in their shade)
    // (the baked access falls off quickly behind the outer shoots: the gaps between a crown's masses are dark)
    o.ao = pow(in.col.r, 0.85) * mix(0.5, 1.0, smoothstep(0.62, 0.84, tn.w));
    o.rough = rough;
    o.param = in.look.w * mix(${LEAF_THIN[0]}, ${LEAF_THIN[1]}, tn.z) * select(1.0, 0.3, layer == ${FOLIAGE.DEAD});
    o.model = ${MODEL.FOLIAGE}.0;
  } else {
    var mat = ${MAT.BARK};
    var uv = in.uv;
    if (code == ${2}u) { mat = ${MAT.ROCK}; }
    if (code == ${3}u) { mat = ${MAT.WOOD}; }
    let b = lay(mat, uv, dux, duy);
    var col = b.c;
    if (code <= ${1}u) {
      col = b.c * in.bark;
      // older, darker bark low on the stem
      if (code == ${0}u) { col *= mix(0.62, 1.0, sat(in.lh / 5.0)); }
      // thin twigs greyer; moss and damp near the ground on the upper side
      if (code == ${1}u) { col = mix(col, vec3f(luma(col)) * vec3f(0.9, 0.85, 0.78), 0.55) * 0.8; }
      let moss = sat(1.0 - in.lh / 1.4) * sat(Nv.y * 1.5 + 0.35) * 0.7;
      col = mix(col, vec3f(0.06, 0.085, 0.03), moss);
    } else if (code == ${2}u) {
      let moss = sat(Nv.y * 1.6 - 0.35) * 0.75;
      col = mix(b.c * vec3f(0.95, 0.95, 0.92), vec3f(0.07, 0.09, 0.035), moss);
    } else {
      // sawn end: pale wood with dark rings
      let rr = length(uv - 0.5) * 2.0;
      col = vec3f(0.42, 0.33, 0.22) * (0.75 + 0.25 * sin(rr * 40.0)) * mix(1.0, 0.55, rr * rr);
    }
    o.albedo = col;
    o.rough = b.r;
    o.ao = b.ao * in.col.r;
    o.N = normalize(Nv + (Tn * b.n.x + Bn * b.n.y) * 0.9);
    // stems and branches are marked (param 1 on the plain lit model, which reads no param otherwise) so the lamps
    // reach them through the crown as they reach the needles around them (lighting.js)
    if (code <= ${1}u) { o.param = 1.0; }
  }
  // inside a stand the canopy hides the sky from the lower stems and branches
  o.ao *= standAO(in.stand, in.lh);
  return o;
}

@fragment fn fs_gbuffer(in: VOut, @builtin(front_facing) front: bool) -> GOut {
  let grad = vegGrad(in); // derivatives in uniform control flow before the LOD discard
  if (outsideLod(in.pos.xy, in.fade)) { discard; }
  let toEye = view.camPos.xyz - in.world;
  let dist = length(toEye);
  let S = vegSurface(in, toEye / dist, dist, grad, front);
  if (S.alpha < S.cut) { discard; }
  var s = surfaceDefault();
  s.albedo = S.albedo; s.N = S.N; s.roughness = S.rough; s.ao = S.ao; s.model = S.model; s.param = S.param;
  return packG(wetten(s, in.world, false), pixelVelocity(in.pos, in.prev));
}

@fragment fn fs_shadow(in: ShadowOut) {
  if (outsideLod(in.pos.xy, in.fade)) { discard; }
  if (in.code >= ${8}u) {
    let a = textureSampleLevel(sprayA, vsamp, in.uv, i32(in.code) - 8, 2.0).a;
    if (a * 1.35 < 0.5) { discard; }
  }
}

struct BakeOut { @location(0) a: vec4f, @location(1) n: vec4f, @builtin(sample_mask) mask: u32 }
@fragment fn fs_bake(in: VOut, @builtin(front_facing) front: bool) -> BakeOut {
  let S = vegSurface(in, bk.d.xyz, 200.0, vegGrad(in), front);
  var o: BakeOut;
  // depth of the surface along the frame direction, -1..1 of the bounding radius
  let z = dot(in.world - vec3f(0.0, bk.ext.z, 0.0), bk.d.xyz) / bk.ext.w;
  // A pixel here is wider than a leaf. Each card covers as many of the pixel's samples as its coverage says, picked at
  // random card by card, so that the layers of a crown fill in behind one another as real ones do.
  o.a = vec4f(S.albedo, 1.0); o.mask = 0u;
  for (var k = 0u; k < 4u; k++) {
    if (S.alpha > hash21(in.pos.xy + vec2f(17.0 * f32(k), 53.0 * in.col.a + 31.0 * in.col.b))) { o.mask |= 1u << k; }
  }
  o.n = vec4f(octEncode(S.N) * 0.5 + 0.5, z * 0.5 + 0.5, S.ao);
  return o;
}
`;

// ---- impostors ---------------------------------------------------------------------------------------------------
const IMP_WGSL = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_GBUFFER}
${WGSL_FRAME_BINDINGS}
${WGSL_WET}
${WGSL_VEG_TYPES}
${GROUP1}
${WGSL_WIND}
const F = ${IMP.F}.0;
fn hemiEnc(d: vec3f) -> vec2f {
  let p = d.xz / (abs(d.x) + abs(d.y) + abs(d.z));
  return vec2f(p.x + p.y, p.x - p.y) * 0.5 + 0.5;
}
fn hemiDec(uv: vec2f) -> vec3f {
  let t = uv * 2.0 - 1.0;
  let p = vec2f(t.x + t.y, t.x - t.y) * 0.5;
  return normalize(vec3f(p.x, max(1.0 - abs(p.x) - abs(p.y), 0.0), p.y));
}
// frame basis: right, up for a direction d; half extents of the crown cylinder seen along d
fn frameRight(d: vec3f) -> vec3f { let r = vec3f(d.z, 0.0, -d.x); let l = length(r); return select(vec3f(1.0, 0.0, 0.0), r / l, l > 1e-4); }
fn halfH(T: TypeI, d: vec3f) -> f32 { let sy = d.y; let cy = sqrt(max(1.0 - sy * sy, 0.0)); return 0.5 * ((T.imp.z - T.imp.y) * cy + 2.0 * T.imp.x * sy) * 1.03 + 0.05; }

fn projectFrame(T: TypeI, frame: vec2f, q: vec3f, hx: f32) -> vec2f {
  let d = hemiDec(frame / (F - 1.0));
  let r = frameRight(d); let u = cross(d, r);
  return vec2f(0.5 + 0.5 * dot(q, r) / hx, 0.5 - 0.5 * dot(q, u) / halfH(T, d));
}
fn rowWidth(T: TypeI, row: u32) -> f32 {
  let p = array<f32, 6>(T.prof0.x, T.prof0.y, T.prof0.z, T.prof0.w, T.prof1.x, T.prof1.y);
  return p[min(row, 5u)];
}
// The crown's own half-width at a row. The outline above holds the widest reach within a row either way (treegen.js),
// so the narrower of the rows beside it is the width here; past the ends there is nothing.
fn rowRadius(T: TypeI, row: u32) -> f32 {
  let below = select(rowWidth(T, row - 1u), 0.0, row == 0u);
  let above = select(rowWidth(T, row + 1u), 0.0, row >= ${IMP.ROWS}u);
  return min(rowWidth(T, row), min(below, above));
}

struct IOut {
  @builtin(position) pos: vec4f,
  @location(0) uv0: vec2f, @location(1) uv1: vec2f, @location(2) uv2: vec2f,
  @location(3) @interpolate(flat) fr: vec3f,
  @location(4) @interpolate(flat) w: vec3f,
  @location(5) world: vec3f,
  @location(6) @interpolate(flat) rot: vec4f,                  // cos, sin of yaw, mip level, layer
  @location(7) @interpolate(flat) look: vec4f,
  @location(8) @interpolate(flat) fade: vec2f,
  @location(9) @interpolate(flat) stand: vec4f,                // depth in the stand, plant height, base height, roughness
  @location(10) @interpolate(flat) dz: vec4f,                  // shadow: direction toward the light; w: depth radius (m)
  @location(11) dsw: vec3f,                                    // this frame's sway minus last frame's (motion vectors)
  @location(12) bul: vec3f,                                    // the hull's bulge toward the viewer here (world m)
}
// The G-buffer with the impostor's own depth: each pixel sits on the baked crown surface rather than on the hull.
struct GOutD {
  @location(0) albedo: vec4f, @location(1) normal: vec4f, @location(2) material: vec4f, @location(3) velocity: vec2f,
  @builtin(frag_depth) depth: f32,
}

// The impostor is drawn on a hull rather than a flat card: a grid of three columns by IMP.ROWS rows whose outer
// columns follow the crown's outline (in views from the side: a cone's billboard is half empty, and every empty
// texel still costs a shaded fragment) and whose centre column bulges toward the viewer to the crown's front
// surface. Within the shadow cascades each pixel still moves to the crown surface baked in its frame (the
// pixel-depth-offset of octahedral impostors, Brucks, "Octahedral Impostors", 2018), since the shadow test needs the
// needles' own depth (with the hull's approximate depth the LOD error in motion rises from 3.1 to 3.3);
// beyond them (fs_imp_far) the hull's depth stands, and the early depth test rejects the hidden fragments
// of the crowns behind (a written fragment depth disables it). The hull's vertices take the wind's main bending, as
// the mesh does.
@vertex fn vs_imp(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> IOut {
  var o: IOut;
  let id = vis[du.base + ii];
  let I = inst[id];
  let T = types[u32(I.b.y)];
  let c = cos(I.a.w); let s = sin(I.a.w);
  let sc = I.b.x; let size = stature(I);
  let cy = (T.imp.y + T.imp.z) * 0.5;
  let ctr = I.a.xyz + vec3f(0.0, cy * sc, 0.0);
  let shadow = du.view > 0u;
  var eyeW = -view.camFwd.xyz;
  if (!shadow) { eyeW = normalize(view.camPos.xyz - ctr); }
  // (in the baked tree's own space, where this one's stature is taken out: a line of sight stays one)
  var el = unrotY(eyeW, c, s) / size;
  let squash = 1.0 / length(el);                               // metres here to a metre there, along the line of sight
  el = normalize(vec3f(el.x, max(el.y, 0.0), el.z) + vec3f(0.0, 1e-4, 0.0));
  let g = clamp(hemiEnc(el) * (F - 1.0), vec2f(0.0), vec2f(F - 1.0 - 1e-3));
  let rV = frameRight(el); let uV = cross(el, rV);
  // (the far list, beyond the shadow cascades, draws a plain quad: there a tree is a few pixels tall and the hull's
  // twenty triangles would cost more in rasterisation than the empty texels they save)
  // (and a tree under some 48 pixels tall folds its hull into the same quad: the hull's other triangles collapse to
  // nothing and are dropped before rasterisation; small triangles cost more than the empty texels they would save)
  let quad = du._pad == 1u;
  let depthC = max(dot(ctr - view.camPos.xyz, view.camFwd.xyz), 1.0);
  let small = !shadow && (T.imp.z - T.imp.y) * sc * view.size.y < 96.0 * view.misc.y * depthC;
  var col = select(vi % 3u, (vi & 1u) * 2u, quad); var row = select(vi / 3u, (vi >> 1u) * ${IMP.ROWS}u, quad);
  if (small && !quad) { col = select(col, 0u, col == 1u); row = select(0u, ${IMP.ROWS}u, row > ${Math.floor(IMP.ROWS / 2)}u); }
  let hx = T.imp.x * 1.03 + 0.05;
  let hy = halfH(T, el);
  let side = 1.0 - sat(el.y * 2.5);
  let wr = select(mix(1.0, rowWidth(T, row), side), 1.0, quad || small);
  let corner = vec2f((f32(col) - 1.0) * wr, f32(row) / ${IMP.ROWS}.0 * 2.0 - 1.0);
  // The three baked frames must sample the stem at its own depth.
  // Projecting the trunk onto the front of the much wider crown shifts
  // each image sideways, cutting holes as the mesh hands off to it.
  let height = f32(row) / ${IMP.ROWS}.0;
  let stem = dot(T.prof1.zw, el.xz) * max(0.0, cy + corner.y * hy);
  // The bulge closes over the crown's top: held out at the outline's width there, it stood nearer the eye than the
  // branches it shows, and from the road below a treetop rose a tenth of its height as the mesh handed over.
  let front = mix(stem, 0.7 * mix(1.0, rowRadius(T, row), side) * hx, smoothstep(0.18, 0.46, height));
  let bulge = select(0.0, front, col == 1u && !shadow);
  let q = rV * (corner.x * hx) + uV * (corner.y * hy) + el * bulge;
  // world position with the wind's main bending (about the plant's base, as on the mesh)
  let lp = rotY(q * size, c, s) + vec3f(0.0, cy * sc, 0.0);
  let H = T.imp.z * sc; let seed = fract(I.b.z); let t = view.camPos.w;
  let p = I.a.xyz + bendKeep(lp, mainSway(lp.y, H, seed, I.a.xyz, t));
  let pPrev = I.a.xyz + bendKeep(lp, mainSway(lp.y, H, seed, I.a.xyz, t - view.camFwd.w));
  o.dsw = p - pPrev;
  o.bul = rotY(el * size * bulge, c, s);
  var f0 = round(g); // shadow silhouette from the nearest grid frame along the light direction
  if (!shadow) {
    let cell = floor(g); let f = g - cell;
    f0 = cell;
    let f1 = cell + vec2f(1.0, 0.0); let f2 = cell + vec2f(0.0, 1.0);
    var w = vec3f(1.0 - f.x - f.y, f.x, f.y);
    if (f.x + f.y > 1.0) { f0 += vec2f(1.0); w = vec3f(f.x + f.y - 1.0, 1.0 - f.y, 1.0 - f.x); }
    o.uv1 = projectFrame(T, f1, q, hx);
    o.uv2 = projectFrame(T, f2, q, hx);
    o.fr.y = f1.x + f1.y * F; o.fr.z = f2.x + f2.y * F;
    // Halfway between two frames a bough is seen twice, half a metre apart, and the crown's outline blurs: the nearest
    // frame rules, and the change to the next is kept short.
    w = max(w * w * w / dot(w * w, w) - 0.02, vec3f(0.0));
    o.w = w / (w.x + w.y + w.z);
  }
  o.uv0 = projectFrame(T, f0, q, hx);
  o.fr.x = f0.x + f0.y * F;
  o.world = p;
  // World metres per pixel at the billboard centre. A shadow cascade is orthographic.
  let texel = 2.0 * hx * size.x / ${IMP.FW}.0;
  var pix = 2.0 * view.misc.y * view.size.w;
  if (!shadow) { pix *= dot(ctr - view.camPos.xyz, view.camFwd.xyz); }
  let lvl = clamp(log2(max(pix / texel, 1.0)), 0.0, select(4.0, 2.0, shadow));
  o.rot = vec4f(c, s, lvl, T.imp.w);
  o.look = vec4f(treeTint(I.b.w), T.look.w * T.leaf.x);
  o.stand = vec4f(floor(I.b.z) / 7.0, T.imp.z * sc, I.a.y, T.misc.z);
  o.fade = lodInterval(id);
  // the bake's depth radius (trees.js: hypot(crown radius, half height)), for the shadow caster's depth offset
  o.dz = vec4f(eyeW, length(vec2f(T.imp.x, (T.imp.z - T.imp.y) * 0.5)) * squash);
  o.pos = view.viewProj * vec4f(p, 1.0);
  return o;
}

fn impUV(fr: f32, uv: vec2f, lvl: f32) -> vec2f {
  let m = vec2f(0.5 / ${IMP.FW}.0, 0.5 / ${IMP.FH}.0) * exp2(ceil(lvl));
  return (vec2f(fr % F, floor(fr / F)) + clamp(uv, m, vec2f(1.0) - m)) / F;
}
fn impSample(fr: f32, uv: vec2f, layer: i32, lvl: f32) -> vec4f {
  let inside = all(uv > vec2f(0.0)) && all(uv < vec2f(1.0));
  let a = textureSampleLevel(impA, vsamp, impUV(fr, uv, lvl), layer, lvl);
  return select(vec4f(a.rgb, 0.0), a, inside);
}
fn impNormal(fr: f32, uv: vec2f, layer: i32, lvl: f32) -> vec4f {
  return textureSampleLevel(impN, vsamp, impUV(fr, uv, lvl), layer, lvl);
}

// Deterministic barycentric frame blend: 3-way on near/mid impostors (offset == true), the two heaviest frames on far
// impostors (offset == false). Avoids stochastic frame-pick stipple and animated alpha-dither shimmer.
fn impShade(in: IOut, offset: bool) -> GOutD {
  if (outsideLod(in.pos.xy, in.fade)) { discard; }
  let layer = i32(in.rot.w); let lvl = in.rot.z;
  var w = in.w;
  if (!offset) {
    if (w.z <= min(w.x, w.y)) { w.z = 0.0; } else if (w.x <= w.y) { w.x = 0.0; } else { w.y = 0.0; }
    w /= max(w.x + w.y + w.z, 1e-4);
  }
  // A frame's uv outside the baked square contributes no coverage (impSample returns alpha 0)
  // and its normal weight is zero, so skip both fetches for empty hull texels and zero weights.
  let use0 = w.x > 0.0 && all(in.uv0 > vec2f(0.0)) && all(in.uv0 < vec2f(1.0));
  let use1 = w.y > 0.0 && all(in.uv1 > vec2f(0.0)) && all(in.uv1 < vec2f(1.0));
  let use2 = w.z > 0.0 && all(in.uv2 > vec2f(0.0)) && all(in.uv2 < vec2f(1.0));
  if (!(use0 || use1 || use2)) { discard; }
  var a0 = vec4f(0.0); var a1 = vec4f(0.0); var a2 = vec4f(0.0);
  if (use0) { a0 = impSample(in.fr.x, in.uv0, layer, lvl); }
  if (use1) { a1 = impSample(in.fr.y, in.uv1, layer, lvl); }
  if (use2) { a2 = impSample(in.fr.z, in.uv2, layer, lvl); }
  let cov = a0.a * w.x + a1.a * w.y + a2.a * w.z;
  // The outline of a crown is made of sprays with daylight between them: there the baked coverage is a fraction, and a
  // random cut fixed to the crown (as alphaCut in VEG_WGSL) lets that share of the pixels stand. The cut runs over the
  // whole range: any narrower one fills the gaps in, and a spruce of ragged boughs turns to a clipped cypress far off.
  let q = in.uv0 * vec2f(${IMP.FW}.0, ${IMP.FH}.0) * 2.6 / exp2(floor(lvl));
  if (cov < clamp(hash21(floor(q) + floor(in.stand.yz * 7.0)), 0.04, 0.96)) { discard; }
  let cw0 = w.x * a0.a; let cw1 = w.y * a1.a; let cw2 = w.z * a2.a;
  let inv = 1.0 / max(cw0 + cw1 + cw2, 1e-4);
  let b0 = cw0 * inv; let b1 = cw1 * inv; let b2 = cw2 * inv;
  let col = a0.rgb * b0 + a1.rgb * b1 + a2.rgb * b2;
  var s0 = vec3f(0.0); var s1 = vec3f(0.0); var s2 = vec3f(0.0);
  var z0 = 0.0; var z1 = 0.0; var z2 = 0.0;
  var o0 = 0.0; var o1 = 0.0; var o2 = 0.0;
  if (cw0 > 0.0) { let n0 = impNormal(in.fr.x, in.uv0, layer, lvl); s0 = octDecode(n0.xy * 2.0 - 1.0) * b0; z0 = n0.z * b0; o0 = n0.w * b0; }
  if (cw1 > 0.0) { let n1 = impNormal(in.fr.y, in.uv1, layer, lvl); s1 = octDecode(n1.xy * 2.0 - 1.0) * b1; z1 = n1.z * b1; o1 = n1.w * b1; }
  if (cw2 > 0.0) { let n2 = impNormal(in.fr.z, in.uv2, layer, lvl); s2 = octDecode(n2.xy * 2.0 - 1.0) * b2; z2 = n2.z * b2; o2 = n2.w * b2; }
  let Nl = normalize(s0 + s1 + s2 + vec3f(0.0, 1e-4, 0.0));
  let depthZ = z0 + z1 + z2;
  let ao = o0 + o1 + o2;
  var s = surfaceDefault();
  s.albedo = col * in.look.rgb;
  s.N = rotY(Nl, in.rot.x, in.rot.y);
  // depth: the baked crown surface (in units of the depth radius along the frame's direction, measured from the
  // plane through the crown's centre: the hull's bulge taken out), or the hull's own
  let ps = select(in.world, in.world - in.bul + normalize(view.camPos.xyz - in.world) * ((depthZ * 2.0 - 1.0) * in.dz.w), offset);
  // the mesh's own foliage roughness and translucency (types misc.z, look.w * leaf.x; see vegSurface)
  s.roughness = in.stand.w; s.ao = ao * standAO(in.stand.xy, ps.y - in.stand.z); s.model = ${MODEL.FOLIAGE}.0; s.param = in.look.w;
  let g = packG(wetten(s, ps, false), velocityFrom(view.viewProjNJ * vec4f(ps, 1.0), view.prevViewProjNJ * vec4f(ps - in.dsw, 1.0)));
  let c = view.viewProj * vec4f(ps, 1.0);
  return GOutD(g.albedo, g.normal, g.material, g.velocity, sat(c.z / c.w));
}
@fragment fn fs_imp(in: IOut) -> GOutD { return impShade(in, true); }
// Resolve the winning crown's depth once, after the fixed-function visibility
// test. Leaves are dielectrics. Their unused metalness and albedo alpha carry
// the high and low mantissa bits through the half + unorm8 attachments.
@fragment fn fs_imp_visible(in: IOut) -> GOut {
  let g = impShade(in, true);
  var o = GOut(g.albedo, g.normal, g.material, g.velocity);
  let bits = bitcast<u32>(max(g.depth, 1e-7) * 1024.0) + 16u;
  o.normal.w = -bitcast<f32>(bits & 0xffffe000u);
  o.albedo.w = f32((bits >> 5u) & 255u) * (1.0 / 255.0);
  return o;
}
@fragment fn fs_imp_far(in: IOut) -> GOut { let g = impShade(in, false); return GOut(g.albedo, g.normal, g.material, g.velocity); }
// shadow casters: the frame nearest the light, coverage and baked depth, so the crown casts from its sunward surface
// as the mesh does (the per-pixel depth offset of Brucks 2018). Written depth gets no rasterizer bias: the caster is
// pushed back from the light by a texel and a half of the cascade (orthographic: viewProj[0][0] = 1 / half width).
// (Shadow views draw the hull without its bulge: the baked depth is measured from the frame's plane through the centre.)
@fragment fn fs_imp_shadow(in: IOut) -> @builtin(frag_depth) f32 {
  if (outsideLod(in.pos.xy, in.fade)) { discard; }
  let layer = i32(in.rot.w);
  // Fine cascades resolve branches. On coarser mips, dither fractional coverage to keep thin crown tips.
  if (!(all(in.uv0 > vec2f(0.0)) && all(in.uv0 < vec2f(1.0)))) { discard; }
  let cover = impSample(in.fr.x, in.uv0, layer, in.rot.z).a * (1.15 + 0.125 * in.rot.z);
  if (cover < mix(0.5, clamp(ign(in.pos.yx, 3.0), 0.06, 0.94), sat(in.rot.z * 1.5))) { discard; }
  let z = impNormal(in.fr.x, in.uv0, layer, in.rot.z).z * 2.0 - 1.0;
  let scaleX = length(vec3f(view.viewProj[0][0], view.viewProj[1][0], view.viewProj[2][0]));
  let texel = 2.0 / (max(scaleX, 1e-6) * view.size.x);
  let ps = in.world + in.dz.xyz * (z * in.dz.w - 1.5 * texel);
  let c = view.viewProj * vec4f(ps, 1.0);
  return sat(c.z / c.w);
}
`;

// ---- culling -------------------------------------------------------------------------------------------------------
const CULL_WGSL = /* wgsl */`
${WGSL_COMMON}
${WGSL_VEG_TYPES}
struct CullU { cam: vec4f, k: vec4f, n: vec4u, planes: array<vec4f, 30>, pvp: mat4x4f, occ: vec4f, ext: vec4f }   // occ: proj x, y scale, enabled, margin; ext: second cascade far split, first tall cascade, shutter displacement xz
@group(0) @binding(0) var<uniform> cu: CullU;
@group(0) @binding(1) var<storage, read> inst: array<Inst>;
@group(0) @binding(2) var<storage, read_write> vis: array<u32>;
@group(0) @binding(3) var<storage, read_write> args: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> types: array<TypeI, ${MAX_TYPES}>;
@group(0) @binding(5) var hiz: texture_2d<f32>;
// Is a sphere hidden behind last frame's depth? (reversed Z: the pyramid keeps the farthest depth of each region)
fn occluded(ctr: vec3f, rad0: f32) -> bool {
  if (cu.occ.z < 0.5) { return false; }
  let rad = rad0 + cu.occ.w;
  let c = cu.pvp * vec4f(ctr, 1.0);
  let wn = c.w - rad;
  if (wn < 2.0) { return false; }
  let ndc = c.xy / c.w;
  let ext = (cu.occ.xy + abs(ndc)) * rad / wn;
  let lo = clamp(vec2f(ndc.x - ext.x, -(ndc.y + ext.y)) * 0.5 + 0.5, vec2f(0.0), vec2f(1.0));
  let hi = clamp(vec2f(ndc.x + ext.x, -(ndc.y - ext.y)) * 0.5 + 0.5, vec2f(0.0), vec2f(1.0));
  if (any(hi <= lo)) { return false; }
  let sz = (hi - lo) * vec2f(textureDimensions(hiz, 0));
  let li = i32(clamp(ceil(log2(max(max(sz.x, sz.y), 1.0))), 0.0, f32(textureNumLevels(hiz) - 1u)));
  let ls = vec2i(textureDimensions(hiz, li));
  let a = clamp(vec2i(floor(lo * vec2f(ls))), vec2i(0), ls - 1);
  let b = clamp(vec2i(floor(hi * vec2f(ls))), vec2i(0), ls - 1);
  let m = min(min(textureLoad(hiz, a, li).r, textureLoad(hiz, vec2i(b.x, a.y), li).r), min(textureLoad(hiz, vec2i(a.x, b.y), li).r, textureLoad(hiz, b, li).r));
  return c.z / wn < m;
}
// main-view impostors beyond the shadow cascades (cu.cam.w): their own slots after every view's, and the last block
// of vis (trees.js farBlock)
const FAR_BLOCK = ${1 + 3 * VIEWS}u;
fn emitFar(t: u32, i: u32, off: u32) {
  let slot = (${VIEWS}u * cu.n.z + t) * 3u;
  let k = atomicAdd(&args[slot * 5u + 1u], 1u);
  vis[FAR_BLOCK * cu.n.x + off + k] = i;
}
fn emit(v: u32, t: u32, l: u32, i: u32, off: u32) {
  let slot = (v * cu.n.z + t) * 3u + l;
  let k = atomicAdd(&args[slot * 5u + 1u], 1u);
  // Block 0 holds cutoffs, then three lists (full, reduced, impostor) per view: the main one and each cascade.
  vis[(1u + 3u * v + l) * cu.n.x + off + k] = i;
}
fn remaining(dist: f32, centre: f32, width: f32, scale: f32) -> f32 {
  return sat(0.5 + (centre * scale - dist) / max(width * scale, 1.0));
}
fn lodCutoffs(T: TypeI, dist: f32, size: f32, hasImp: bool, lateral: f32) -> u32 {
  // Authored bands and widths are in metres. Quality and plant size are independent of render resolution.
  var scale = cu.k.y;
  // A crown rushing across the edge of the lens cannot resolve individual
  // sprays. Keep full trees straight ahead, undergrowth density and the
  // outer forest unchanged. Fade across the same interval for all passes.
  if (hasImp) {
    let sweep = smoothstep(0.035, 0.23, lateral);
    scale = cu.k.x * clamp(size, 0.8, 1.35) * (1.0 - 0.18 * sweep);
  }
  // full mesh, then the reduced one (the same layout thinned, treegen.js), then the impostor or nothing; the shadow
  // casters follow the same cutoffs (GROUP1 lodInterval)
  let full = remaining(dist, T.lod.x, T.lod.z, scale);
  let reduced = max(full, remaining(dist, T.lod.y, T.lod.w, scale));
  // the second cascade serves receivers out to its far split (cu.ext.x); a tree past 0.4 of that casts there as the
  // reduced mesh, faded over a band as wide as the view's switch (the full mesh's dappled self-shadowing matters on
  // the nearest crowns; full meshes in the whole cascade tripled its cost; switching at 0.6 instead of 0.4 cost 0.05 ms
  // more at 1080p for a forest LOD error of 2.86 against 2.91)
  let c1 = select(full, min(full, remaining(dist, cu.ext.x * 0.4, T.lod.z, 1.0)), hasImp);
  return pack4x8unorm(vec4f(full, reduced, c1, 0.0));
}
@compute @workgroup_size(64) fn cull(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= cu.n.x) { return; }
  let I = inst[i];
  let t = u32(I.b.y);
  let T = types[t];
  if (T.misc.w > 0.5 && fract(I.b.z) > cu.k.z) { return; }
  let sc = I.b.x;
  let rel = I.a.xyz - cu.cam.xyz;
  let dist = length(rel);
  let lateral = abs(rel.x * cu.ext.w - rel.z * cu.ext.z) / max(dist, 1.0);
  let hasImp = T.imp.w >= 0.0;
  let packed = lodCutoffs(T, dist, sc, hasImp, lateral);
  let cuts = unpack4x8unorm(packed);
  let m0 = cuts.x > 0.0;
  let m1 = cuts.x < cuts.y;
  let m2 = hasImp && cuts.y < 1.0;
  if (!(m0 || m1 || m2)) { return; }
  vis[i] = packed;
  let ctr = I.a.xyz + vec3f(0.0, (T.imp.y + T.imp.z) * 0.5 * sc, 0.0);
  let span = vec2f(T.imp.x, (T.imp.z - T.imp.y) * 0.5) * stature(I).xy;
  let rad = length(span) + 0.8;
  let off = u32(T.misc.x);
  for (var v = 0u; v < cu.n.y; v++) {
    if (v > 0u) {
      if (f32(v) - 1.0 > T.misc.y + 0.5 || dist > 950.0) { break; }
      if ((cu.n.w & (1u << (v - 1u))) == 0u) { continue; }
    }
    var inside = true;
    for (var p = 0u; p < 6u; p++) {
      let pl = cu.planes[v * 6u + p];
      // A sphere the height of a pine admits a large row of whole meshes
      // beyond the left and right edges of the screen. Project the actual
      // cylinder on each plane instead, with the same wind allowance.
      let radius = dot(span, vec2f(length(pl.xz), abs(pl.y))) + 0.8;
      if (dot(pl.xyz, ctr) + pl.w < -radius) { inside = false; break; }
    }
    if (!inside) { continue; }
    if (v == 0u) {
      if (occluded(ctr, rad)) { continue; }
      if (m0) { emit(v, t, 0u, i, off); }
      if (m1) { emit(v, t, 1u, i, off); }
      if (m2) { if (cu.cam.w > 0.0 && dist > cu.cam.w) { emitFar(t, i, off); } else { emit(v, t, 2u, i, off); atomicStore(&args[${(VIEWS + 1) * 15}u * cu.n.z + 1u], 1u); } }
    } else {
      // the two coarse cascades draw the reduced mesh where the view has the full one (lodInterval widens its band)
      let fullV = select(cuts.x, cuts.z, v == 2u);
      if (v < 3u) {
        if (fullV > 0.0) { emit(v, t, 0u, i, off); }
        if (fullV < cuts.y) { emit(v, t, 1u, i, off); }
      } else if (cuts.y > 0.0) { emit(v, t, 1u, i, off); }
      if (m2 && f32(v - 1u) >= cu.ext.y) { emit(v, t, 2u, i, off); }
    }
  }
}`;

const CROWN_DEPTH = /* wgsl */`
@group(0) @binding(0) var gNormal: texture_2d<f32>;
@group(0) @binding(1) var gColor: texture_2d<f32>;
@fragment fn fs_depth(in: FsOut) -> @builtin(frag_depth) f32 {
  let q = vec2i(in.pos.xy);
  let hi = textureLoad(gNormal, q, 0).w;
  if (hi >= 0.0) { discard; }
  let lo = u32(round(textureLoad(gColor, q, 0).w * 255.0));
  return bitcast<f32>(bitcast<u32>(-hi) | (lo << 5u)) * (1.0 / 1024.0);
}`;

export { IMP, LEAF_THIN, MAX_TYPES, VIEWS, VEG_WGSL, IMP_WGSL, CULL_WGSL, CROWN_DEPTH };
