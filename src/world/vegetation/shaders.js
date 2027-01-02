// WGSL for the forest: the mesh LODs (G-buffer, shadow, impostor bake), the view-dependent impostors (hemi-octahedral,
// lit by the deferred pipeline from baked albedo, normal and depth) and the per-frame GPU culling pass that sorts
// every plant into per-view, per-type, per-LOD lists for indirect draws.
import { bindings, tex2d, read, readWrite, uniform } from '../../render/bindings.js';
import { WGSL_COMMON, WGSL_VIEW, WGSL_WET, WGSL_LAYERS, MODEL, WGSL_GEOMETRY, WGSL_VERTEX } from '../../render/common.js';
import { WGSL_FARTHEST } from '../../render/fardepth.js';
import { MAT } from '../../render/textures.js';
import { FOLIAGE, LEAF_ROUGH } from './foliagetex.js';

const IMP = { F: 7, FW: 96, FH: 192, ROWS: 5 };  // frames per side, frame size in texels, rows of the impostor hull
const MAX_TYPES = 18;
// Cameras use full, reduced, hull, depth quad and distant quad. The two
// outer cascades have no full trees, so fifteen lists hold either the
// main view with four cascades or three independent mirrors.
const LOD_BASE = [0, 5, 8, 10, 12];  // add the LOD (starts at 1 for cascades 3 and 4)
const VIEWS = LOD_BASE.length, BLOCKS = LOD_BASE[VIEWS - 1] + 3, MESH_LIMIT = 256;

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
struct Sway { now: vec3f, id: u32, prev: vec3f, cuts: u32 }
struct TypeI { lod: vec4f, imp: vec4f, look: vec4f, misc: vec4f, prof0: vec4f, prof1: vec4f, leaf: vec4f }
// No two trees of a stand are as broad for their height: the plant's scale across and up
fn stature(I: Inst) -> vec3f { let w = I.b.x * mix(0.8, 1.2, fract(I.b.z * 5.31)); return vec3f(w, I.b.x, w); }
// How much of a light from direction L gets to a leaf through its own crown, and through the neighbours' where the tree
// stands among others. The crown is taken as a unit ball of foliage: the leaf lies towards nc from its middle, as deep as
// the baked access to the sky says, and the light thins along the path (Beer and Lambert).
fn throughCrown(nc: vec3f, access: f32, L: vec3f, stand: f32, rise: f32) -> f32 {
  let q = nc * (1.0 - 0.4 * (1.0 - sat(access)));
  let b = dot(q, L);
  let path = sqrt(max(b * b + 1.0 - dot(q, q), 0.0)) - b;
  // (the outermost shoots stand clear, and the face a stand turns to the light is open to it)
  let among = stand * (1.0 - rise) * (1.0 - 0.85 * smoothstep(0.0, 0.6, b));
  return exp(-2.4 * max(path - 0.12, 0.0) - 1.4 * among / max(L.y, 0.25));
}
fn standAO(stand: vec2f, lh: f32) -> f32 { return 1.0 - stand.x * 0.6 * (1.0 - sat(lh / max(stand.y * 0.8, 1.0))); }`;

// Wind follows Sousa and Zioma (GPU Gems 3, ch. 16 and 6). Main bending preserves radius and approximates stem
// frequency as 6.25/H Hz (Moore & Maguire, Trees 18, 2004). Branch colour encodes phase (b) and flex (g). Leaf
// flutter is strongest for poplar's twisting petioles (Niklas, AJB 78, 1991). The shared gust field carries
// coherent canopy waves (Finnigan, ARFM 32, 2000). Evaluate both frame times for motion vectors. Impostors only
// need the main bend.
const WGSL_SWAY = /* wgsl */`
fn gustAt(base: vec3f, t: f32) -> f32 {
  let g = windFront(windAxes(base.xz, view.wind, view.camPos.w - t));
  return 0.62 + 0.38 * g;
}
// Displacement of the top of a stem of height H and the local gust.
fn sway(H: f32, seed: f32, base: vec3f, t: f32) -> vec3f {
  let g = gustAt(base, t);
  let dir = view.wind.xy;
  let str = view.wind.z;
  let f = clamp(6.25 / max(H, 2.0), 0.2, 1.2);
  let ph = seed * 40.0;
  let amp = str * (0.012 * H + 0.03);
  let along = amp * (0.6 * g + (0.25 + 0.2 * g) * sin(TAU * f * t + ph));
  let across = amp * 0.22 * g * sin(TAU * f * 1.31 * t + ph * 1.7);
  return vec3f(dir * along + vec2f(-dir.y, dir.x) * across, g);
}`;

const WGSL_WIND = /* wgsl */`
fn smoothTri4(x: vec4f) -> vec4f { let t = abs(fract(x + 0.5) * 2.0 - 1.0); return t * t * (3.0 - 2.0 * t); }
fn mainSway(h: f32, H: f32, bend: vec3f) -> vec3f {
  let x = sat(h / max(H, 1.0)) + 1.0;
  let x2 = x * x;
  return vec3f(bend.x, 0.0, bend.y) * ((x2 * x2 - x2) / 12.0);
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
struct DrawU { base: u32, lod: u32, view: u32, outline: u32 }
${bindings({
  du: uniform('DrawU'), sways: read('array<Sway>'), inst: read('array<Inst>'), vis: read('array<u32>'),
  types: uniform(`array<TypeI, ${MAX_TYPES}>`), sprayA: 'texture_2d_array<f32>', sprayN: 'texture_2d_array<f32>',
  impA: 'texture_2d_array<f32>', impN: 'texture_2d_array<f32>', vsamp: 'sampler',
}, 0, 1)}
// x and y are the full and combined mesh fractions. z narrows the full
// band in the second cascade. The outer maps use the sun-facing crown.
// A mirror list carries its own fade edge and which side to keep. The two
// mesh transitions never overlap. Shadow meshes can have two active edges.
fn lodInterval(id: u32, packed: u32) -> vec2f {
  if (view.pad.z > 0.5) {
    let edge = f32(id >> 24u) / 255.0;
    return select(vec2f(0.0, edge), vec2f(edge, 1.0), (id & 0x800000u) != 0u);
  }
  let cuts = unpack4x8unorm(packed);
  if (du.view >= 3u) { return vec2f(0.0, cuts.y); } // saplings have no atlas
  let full = select(cuts.x, cuts.z, du.view == 2u);
  if (du.lod == 0u) { return vec2f(0.0, full); }
  if (du.lod == 1u) { return vec2f(full, cuts.y); }
  return vec2f(cuts.y, 1.0);
}
fn outsideLod(pixel: vec2f, interval: vec2f) -> bool {
  if (interval.x == 0.0 && interval.y == 1.0) { return false; }
  // Complementary per-pixel permutations avoid visible LOD checkerboards and long upscaled diagonals.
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
${WGSL_GEOMETRY}
${WGSL_WET}
${WGSL_LAYERS}
${WGSL_VEG_TYPES}
${GROUP1}
${WGSL_WIND}
struct BakeU { r: vec4f, u: vec4f, d: vec4f, ext: vec4f, look: vec4f }   // frame basis; ext: half width, half height, centre y, depth radius; bark tint, translucency
@group(2) @binding(0) var<uniform> bk: BakeU;

${WGSL_VERTEX}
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
fn windPos(v: VIn, I: Inst, H: f32, t: f32, bend: vec3f) -> vec3f {
  let c = cos(I.a.w); let s = sin(I.a.w);
  let lp = rotY(v.pos * stature(I), c, s);
  let seed = fract(I.b.z);
  let bent = bendKeep(lp, mainSway(lp.y, H, bend));
  let Nw = rotY(v.normal.xyz, c, s);
  return I.a.xyz + bent + detailWind(v.color, flutterEdge(v), flutterK(codeOf(v)), Nw, seed, I.a.xyz, t, bend.z);
}

@vertex fn vs(v: VIn, @builtin(instance_index) ii: u32) -> VOut {
  var o: VOut;
  let id = vis[du.base + ii];
  let motion = sways[id & 0x7fffffu];
  let I = inst[motion.id];
  let T = types[u32(I.b.y)];
  let c = cos(I.a.w); let s = sin(I.a.w);
  let sc = I.b.x; let seed = fract(I.b.z);
  let H = T.imp.z * sc;
  let t = view.camPos.w;
  let wp = windPos(v, I, H, t, motion.now);
  let wpPrev = windPos(v, I, H, t - view.camFwd.w, motion.prev);
  o.world = wp;
  o.nrm = rotY(v.normal.xyz, c, s);
  o.uv = v.uv; o.col = v.color;
  o.code = codeOf(v);
  o.fade = lodInterval(id, motion.cuts);
  o.look = vec4f(treeTint(I.b.w), T.look.w);
  o.bark = T.look.rgb * (0.85 + 0.3 * fract(seed * 7.13));
  o.lh = v.pos.y * sc; o.bough = boughTone(v.pos);
  o.stand = vec2f(floor(I.b.z) / 7.0, T.imp.z * sc);
  o.pos = worldClip(wp);
  o.prev = lastClip(wpPrev);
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
  let motion = sways[id & 0x7fffffu];
  let I = inst[motion.id];
  let ty = types[u32(I.b.y)];
  let code = codeOf(v);
  let wp = windPos(v, I, ty.imp.z * I.b.x, view.camPos.w, motion.now);
  return ShadowOut(view.viewProj * vec4f(wp, 1.0), v.uv, code, lodInterval(id, motion.cuts));
}

// Bake: the full mesh of one type into one impostor frame (orthographic along -bk.d), no wind.
@vertex fn vs_bake(v: VIn) -> VOut {
  var o: VOut;
  let q = v.pos - vec3f(0.0, bk.ext.z, 0.0);
  o.pos = vec4f(dot(q, bk.r.xyz) / bk.ext.x, dot(q, bk.u.xyz) / bk.ext.y, 0.5 + 0.5 * dot(q, bk.d.xyz) / bk.ext.w, 1.0);
  o.world = v.pos; o.nrm = v.normal.xyz; o.uv = v.uv; o.col = v.color;
  o.code = codeOf(v);
  o.fade = vec2f(0.0, 1.0); o.look = vec4f(1.0, 1.0, 1.0, bk.look.w); o.bark = bk.look.rgb;
  o.lh = v.pos.y; o.bough = boughTone(v.pos);
  o.stand = vec2f(0.0, 10.0);
  o.prev = o.pos.xyw;
  return o;
}

// Keep the 0.5 silhouette up close. At smaller scales use a card-stable threshold to preserve coverage (Wyman &
// McGuire, Hashed Alpha Testing, I3D 2017). p is in texels, lvl in mips.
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
// Transform each blade normal to world space and blend toward the crown normal with distance to match baked
// impostors. Undersides are duller and 25–35% brighter (LOPEX93, Jacquemoud & Ustin 2019 ch. 4). Silver fir has
// pale stomatal bands below (Farjon 2010). Deferred lighting handles transmission through the crown (Jimenez et
// al. 2010). Broad leaves have a narrower lobe than needles (Bousquet et al., RSE 98, 2005). Allow for
// unresolved blade curvature to avoid white glints across an entire leaf.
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
    let wc = mix(select(0.22, 0.34, conifer), select(0.5, 0.62, conifer), smoothstep(12.0, 70.0, dist));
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
    o.ao = pow(in.col.r, 1.15) * mix(0.5, 1.0, smoothstep(0.62, 0.84, tn.w));
    o.rough = rough;
    let rise = sat(in.lh / max(in.stand.y, 1.0));
    o.param = leafParam(in.look.w * mix(${LEAF_THIN[0]}, ${LEAF_THIN[1]}, tn.z) * select(1.0, 0.3, layer == ${FOLIAGE.DEAD}),
      throughCrown(Nv, in.col.r, view.sunDir.xyz, in.stand.x, rise), bayer4(in.pos.xy));
    // (most of the sky's light comes from overhead: the underside of a crown has the whole of it above)
    o.ao *= mix(0.62, 1.0, throughCrown(Nv, in.col.r, vec3f(0.0, 1.0, 0.0), 0.0, 1.0));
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
  o.a = vec4f(S.albedo, S.ao); o.mask = 0u;
  for (var k = 0u; k < 4u; k++) {
    if (S.alpha > hash21(in.pos.xy + vec2f(17.0 * f32(k), 53.0 * in.col.a + 31.0 * in.col.b))) { o.mask |= 1u << k; }
  }
  o.n = vec4f(octEncode(S.N) * 0.5 + 0.5, z * 0.5 + 0.5, 1.0);
  return o;
}
`;

// Each silhouette row includes both adjacent strips and the filter footprint. Mip 1 retains MSAA coverage and
// two cells cover mip 2.
const OUTLINE = /* wgsl */`
@group(0) @binding(0) var crowns: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read_write> edges: array<u32>;
var<workgroup> left: atomic<u32>;
var<workgroup> right: atomic<u32>;
@compute @workgroup_size(${IMP.FW / 2}) fn trim(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) x: u32) {
  let w = ${IMP.FW / 2}u; let h = ${IMP.FH / 2}; let rows = ${IMP.ROWS};
  let y = rows - i32(id.y);
  let frame = vec2u(id.x % ${IMP.F}u, id.x / ${IMP.F}u);
  let first = max(0, (y - 1) * h / rows - 2);
  let last = min(h, ((y + 1) * h + rows - 1) / rows + 2);
  var alpha = 0.0;
  for (var j = first; j < last; j++) {
    let p = frame * vec2u(w, u32(h)) + vec2u(x, u32(j));
    alpha = max(alpha, textureLoad(crowns, p, id.z, 1).a);
  }
  if (alpha > 0.0) { atomicMax(&left, w - x); atomicMax(&right, x + 1u); }
  workgroupBarrier();
  if (x == 0u) {
    let hi = atomicLoad(&right);
    let span = vec2f(vec2u(w - atomicLoad(&left), hi)) / f32(w);
    let offset = (id.z * ${IMP.F * IMP.F}u + id.x) * ${IMP.ROWS + 1}u + id.y;
    edges[offset] = pack2x16unorm(select(vec2f(0.5), span, hi > 0u));
  }
}`;

const IMP_WGSL = /* wgsl */`
${WGSL_GEOMETRY}
${WGSL_WET}
${WGSL_VEG_TYPES}
${GROUP1}
${WGSL_SWAY}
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
  @location(10) @interpolate(flat) dz: vec4f,                  // eye and depth radius (m), or shadow depth scale and bias
  @location(11) dsw: vec3f,                                    // this frame's sway minus last frame's (motion vectors)
  @location(12) bul: vec3f,                                    // the hull's bulge toward the viewer here (world m)
}
// The G-buffer with the impostor's own depth: each pixel sits on the baked crown surface rather than on the hull.
struct GOutD {
  @location(0) albedo: vec4f, @location(1) normal: vec4f, @location(2) material: vec4f, @location(3) velocity: vec2f,
  @builtin(frag_depth) depth: f32,
}

// Fit a three-column hull to each crown, bulge its centre toward the viewer and apply main sway. Near impostors
// use baked depth for shadow tests (Brucks, Octahedral Impostors, 2018). The far path keeps hull depth for
// early rejection.
@vertex fn vs_imp(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> IOut {
  var o: IOut;
  let id = vis[du.base + ii];
  let I = inst[id & 0x7fffffu];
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
  let quad = du.outline == 1u || shadow;
  let col = select(vi % 3u, (vi & 1u) * 2u, quad);
  let row = select(vi / 3u, (vi >> 1u) * ${IMP.ROWS}u, quad);
  let hx = T.imp.x * 1.03 + 0.05;
  let hy = halfH(T, el);
  let side = 1.0 - sat(el.y * 2.5);
  let wr = select(mix(1.0, rowWidth(T, row), side), 1.0, quad);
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
  var q = rV * (corner.x * hx) + uV * (corner.y * hy) + el * bulge;
  if (shadow && vi >= 4u) {
    // Lift the nearest frame's outline onto the sun-facing plane. Its
    // projection back into the bake is exactly the selected silhouette.
    let fr = round(g); let axis = hemiDec(fr / (F - 1.0)); let right = frameRight(axis);
    let band = (vi - 4u) >> 1u;
    let ends = unpack2x16unorm(vis[du.outline + u32(fr.y * F + fr.x) * ${IMP.ROWS + 1}u + band]);
    let x = sat(ends[vi & 1u] + select(-4.0, 4.0, (vi & 1u) != 0u) / ${IMP.FW}.0);
    let y = f32(band) / ${IMP.ROWS}.0;
    let sheet = right * ((2.0 * x - 1.0) * hx) + cross(axis, right) * ((2.0 * y - 1.0) * halfH(T, axis));
    q = sheet - axis * (dot(sheet, el) / dot(axis, el));
  }
  // world position with the wind's main bending (about the plant's base, as on the mesh)
  let lp = rotY(q * size, c, s) + vec3f(0.0, cy * sc, 0.0);
  let H = T.imp.z * sc; let seed = fract(I.b.z); let t = view.camPos.w;
  let p = I.a.xyz + bendKeep(lp, mainSway(lp.y, H, sway(H, seed, I.a.xyz, t)));
  let pPrev = I.a.xyz + bendKeep(lp, mainSway(lp.y, H, sway(H, seed, I.a.xyz, t - view.camFwd.w)));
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
  o.fade = vec2f(f32(id >> 24u) / 255.0, 1.0);
  // the bake's depth radius (trees.js: hypot(crown radius, half height)), for the shadow caster's depth offset
  o.dz = vec4f(eyeW, length(vec2f(T.imp.x, (T.imp.z - T.imp.y) * 0.5)) * squash);
  if (shadow) {
    // Orthographic clip depth is affine in metres along the light ray.
    let k = (view.viewProj * vec4f(eyeW, 0.0)).z;
    o.dz = vec4f(k * o.dz.w, -1.5 * k * pix, 0.0, 0.0);
  }
  o.pos = view.viewProj * vec4f(p, 1.0);
  return o;
}

fn impUV(fr: f32, uv: vec2f, lvl: f32) -> vec2f {
  let m = vec2f(0.5 / ${IMP.FW}.0, 0.5 / ${IMP.FH}.0) * exp2(ceil(lvl));
  return (vec2f(fr % F, floor(fr / F)) + clamp(uv, m, vec2f(1.0) - m)) / F;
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
  // Normal, depth and coverage stay uncompressed. Fetch colour and
  // ambient occlusion only for the surviving fragments.
  let u0 = impUV(in.fr.x, in.uv0, lvl);
  let u1 = impUV(in.fr.y, in.uv1, lvl);
  let u2 = impUV(in.fr.z, in.uv2, lvl);
  var n0 = vec4f(0.0); var n1 = vec4f(0.0); var n2 = vec4f(0.0);
  if (w.x > 0.0 && all(in.uv0 > vec2f(0.0)) && all(in.uv0 < vec2f(1.0))) { n0 = textureSampleLevel(impN, vsamp, u0, layer, lvl); }
  if (w.y > 0.0 && all(in.uv1 > vec2f(0.0)) && all(in.uv1 < vec2f(1.0))) { n1 = textureSampleLevel(impN, vsamp, u1, layer, lvl); }
  if (w.z > 0.0 && all(in.uv2 > vec2f(0.0)) && all(in.uv2 < vec2f(1.0))) { n2 = textureSampleLevel(impN, vsamp, u2, layer, lvl); }
  let weight = w * vec3f(n0.a, n1.a, n2.a);
  let cov = weight.x + weight.y + weight.z;
  // The outline of a crown is made of sprays with daylight between them: there the baked coverage is a fraction, and a
  // random cut fixed to the crown (as alphaCut in VEG_WGSL) lets that share of the pixels stand. The cut runs over the
  // whole range: any narrower one fills the gaps in, and a spruce of ragged boughs turns to a clipped cypress far off.
  let q = in.uv0 * vec2f(${IMP.FW}.0, ${IMP.FH}.0) * 2.6 / exp2(floor(lvl));
  if (cov < clamp(hash21(floor(q) + floor(in.stand.yz * 7.0)), 0.04, 0.96)) { discard; }
  let b = weight / cov;
  var albedo = vec4f(0.0);
  if (b.x > 0.0) { albedo += textureSampleLevel(impA, vsamp, u0, layer, lvl) * b.x; }
  if (b.y > 0.0) { albedo += textureSampleLevel(impA, vsamp, u1, layer, lvl) * b.y; }
  if (b.z > 0.0) { albedo += textureSampleLevel(impA, vsamp, u2, layer, lvl) * b.z; }
  let Nl = normalize(octDecode(n0.xy * 2.0 - 1.0) * b.x + octDecode(n1.xy * 2.0 - 1.0) * b.y
    + octDecode(n2.xy * 2.0 - 1.0) * b.z + vec3f(0.0, 1e-4, 0.0));
  let depthZ = dot(b, vec3f(n0.z, n1.z, n2.z));
  var s = surfaceDefault();
  s.albedo = albedo.rgb * in.look.rgb;
  s.N = rotY(Nl, in.rot.x, in.rot.y);
  // depth: the baked crown surface (in units of the depth radius along the frame's direction, measured from the
  // plane through the crown's centre: the hull's bulge taken out), or the hull's own
  let ps = select(in.world, in.world - in.bul + normalize(view.camPos.xyz - in.world) * ((depthZ * 2.0 - 1.0) * in.dz.w), offset);
  // the mesh's own foliage roughness and translucency (types misc.z, look.w * leaf.x; see vegSurface)
  s.roughness = in.stand.w; s.ao = albedo.a * standAO(in.stand.xy, ps.y - in.stand.z); s.model = ${MODEL.FOLIAGE}.0;
  s.param = leafParam(in.look.w, throughCrown(s.N, 1.35 * albedo.a, view.sunDir.xyz, in.stand.x, sat((ps.y - in.stand.z) / max(in.stand.y, 1.0))), bayer4(in.pos.xy));
  let g = packG(wetten(s, ps, false), velocityFrom(view.viewProjNJ * vec4f(ps, 1.0), view.prevViewProjNJ * vec4f(ps - in.dsw, 1.0)));
  let c = view.viewProj * vec4f(ps, 1.0);
  return GOutD(g.albedo, g.normal, g.material, g.velocity, sat(c.z / c.w));
}
@fragment fn fs_imp(in: IOut) -> GOutD { return impShade(in, true); }
// Store 22 reverse depth bits in metal, emission and material tags. High tag bits distinguish depth from lit
// materials and lamps.
@fragment fn fs_imp_visible(in: IOut) -> GOut {
  let g = impShade(in, true);
  var o = GOut(g.albedo, g.normal, g.material, g.velocity);
  let bits = (bitcast<u32>(max(g.depth, 1e-7)) + 32u) >> 6u;
  o.material.r = f32(128u | (bits & 127u)) / 255.0;
  o.material.w = f32((bits >> 7u) & 255u) / 255.0;
  o.albedo.w = f32(128u | ((bits >> 15u) & 127u)) / 255.0;
  return o;
}
@fragment fn fs_imp_far(in: IOut) -> GOut { let g = impShade(in, false); return GOut(g.albedo, g.normal, g.material, g.velocity); }
// Sample the frame nearest the sun on a flat hull. Apply depth bias explicitly because fragment depth bypasses
// raster bias (Brucks 2018).
@fragment fn fs_imp_shadow(in: IOut) -> @builtin(frag_depth) f32 {
  if (outsideLod(in.pos.xy, in.fade)) { discard; }
  let layer = i32(in.rot.w);
  // Fine cascades resolve branches. On coarser mips, dither fractional coverage to keep thin crown tips.
  if (!(all(in.uv0 > vec2f(0.0)) && all(in.uv0 < vec2f(1.0)))) { discard; }
  let crown = textureSampleLevel(impN, vsamp, impUV(in.fr.x, in.uv0, in.rot.z), layer, in.rot.z);
  let cover = crown.a * (1.15 + 0.125 * in.rot.z);
  if (cover < mix(0.5, clamp(ign(in.pos.yx, 3.0), 0.06, 0.94), sat(in.rot.z * 1.5))) { discard; }
  let z = crown.z * 2.0 - 1.0;
  return sat(in.pos.z + z * in.dz.x + in.dz.y);
}
`;

// ---- culling -------------------------------------------------------------------------------------------------------
const CULL_WGSL = /* wgsl */`
${WGSL_COMMON}
${WGSL_VIEW}
${WGSL_SWAY}
${WGSL_VEG_TYPES}
override mirrors: bool;
struct CullU { cam: vec4f, k: vec4f, n: vec4u, planes: array<vec4f, 30>, pvp: mat4x4f, occ: vec4f, ext: vec4f, pixel: array<vec4f, 3>, lod: vec4f }   // occ: proj x, y scale, enabled, margin; ext: second cascade far split, first tall cascade, shutter displacement xz
${bindings({
  cu: uniform('CullU'), inst: read('array<Inst>'), vis: readWrite('array<u32>'),
  args: readWrite('array<atomic<u32>>'), types: uniform(`array<TypeI, ${MAX_TYPES}>`),
  hiz: tex2d, bends: readWrite('array<Sway>'), view: uniform('View'),
})}
${WGSL_FARTHEST}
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
  return c.z < wn * farthest(hiz, lo, hi);
}
fn emit(block: u32, t: u32, i: u32, off: u32) {
  let slot = block * cu.n.z + t;
  let k = atomicAdd(&args[slot * 5u + 1u], 1u);
  vis[block * cu.n.x + off + k] = i;
}
fn remaining(dist: f32, centre: f32, width: f32, scale: f32) -> f32 {
  return sat(0.5 + (centre * scale - dist) / max(width * scale, 1.0));
}
fn lodCutoffs(T: TypeI, dist: f32, size: f32, hasImp: bool, lateral: f32, zoom: f32) -> u32 {
  // Authored bands and widths are in metres. Quality and plant size are independent of render resolution.
  var scale = cu.k.y;
  // A crown rushing across the edge of the lens cannot resolve individual
  // sprays. Keep full trees straight ahead, undergrowth density and the
  // outer forest unchanged. Fade across the same interval for all passes.
  if (hasImp) {
    let sweep = smoothstep(0.035, 0.23, lateral);
    scale = cu.k.x * clamp(size, 0.8, 1.35) * (1.0 - 0.18 * sweep);
  }
  scale *= zoom;
  let full = remaining(dist, T.lod.x, T.lod.z, scale);
  let reduced = max(full, remaining(dist, T.lod.y, T.lod.w, scale));
  // Keep branch silhouettes through the second cascade. Large crowns can
  // still shade the foreground well beyond the nominal receiver split.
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
  var packed = 0u;
  if (dist < ${MESH_LIMIT}.0) { packed = lodCutoffs(T, dist, sc, hasImp, lateral, 1.0); }
  let cuts = unpack4x8unorm(packed);
  let m0 = cuts.x > 0.0;
  let m1 = cuts.x < cuts.y;
  let m2 = hasImp && cuts.y < 1.0;
  if (!(m0 || m1 || m2)) { return; }

  let ctr = I.a.xyz + vec3f(0.0, (T.imp.y + T.imp.z) * 0.5 * sc, 0.0);
  let span = vec2f(T.imp.x, (T.imp.z - T.imp.y) * 0.5) * stature(I).xy;
  let rad = length(span) + 0.8;
  let off = u32(T.misc.x);
  // Test each actual mirror frustum. Keep a separate list for each in one dispatch.
  // One gust and stem displacement per nearby plant per frame time.
  // All meshes share this pose. The distant atlas needs no motion storage.
  var pose = 0u;
  if (m0 || m1) {
    pose = atomicAdd(&args[${BLOCKS * 5}u * cu.n.z], 1u);
    let h = T.imp.z * sc; let seed = fract(I.b.z); let now = view.camPos.w;
    bends[pose] = Sway(sway(h, seed, I.a.xyz, now), i, sway(h, seed, I.a.xyz, now - view.camFwd.w), packed);
  }
  for (var v = 0u; v < cu.n.y; v++) {
    if (v > 0u && !mirrors) {
      if (f32(v) - 1.0 > T.misc.y + 0.5 || dist > 950.0) { break; }
      if ((cu.n.w & (1u << (v - 1u))) == 0u) { continue; }
      // Receivers occupy a sphere inside this orthographic square.
      // Keep a full radius for cascade blends and the filter footprint.
      let pl = v * 6u;
      let r = 0.5 * (cu.planes[pl].w + cu.planes[pl + 1u].w);
      let centre = vec4f(ctr, 1.0);
      let xy = vec2f(dot(centre, cu.planes[pl]), dot(centre, cu.planes[pl + 2u])) - r;
      let reach = 1.02 * r + rad * 1.15;
      if (dot(xy, xy) > reach * reach) { continue; }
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
    if (v == 0u || mirrors) {
      if (occluded(ctr, rad)) { continue; }
      let base = 5u * v;
      var bits = packed;
      if (mirrors && packed != 0u && cu.lod[v] < 1.0) { bits = lodCutoffs(T, dist, sc, hasImp, lateral, cu.lod[v]); }
      let f = bits & 255u; let r = (bits >> 8u) & 255u;
      let low = select(pose, pose | (f << 24u), mirrors);
      let high = r << 24u;
      let side = select(0u, 0x800000u, mirrors);
      if (f > 0u) { emit(base, t, low, off); }
      if (f < r) { emit(base + 1u, t, select(pose | high, low | side, f > 0u || !mirrors), off); }
      if (hasImp && r < 255u) {
        if (cu.cam.w > 0.0 && dist > cu.cam.w) {
          emit(base + 4u, t, i | high, off);
        } else {
          // Submit only four vertices below 48 px. Keep the same baked
          // crown depth here, including during the hand-off from mesh.
          let limit = dot(cu.pixel[v], vec4f(ctr - cu.cam.xyz, 1.0));
          emit(base + select(2u, 3u, (T.imp.z - T.imp.y) * sc < limit), t, i | high, off);
          if (!mirrors) { atomicStore(&args[${BLOCKS * 5}u * cu.n.z + 2u], 1u); }
        }
      }
    } else {
      let base = array<u32, ${VIEWS}>(${LOD_BASE.map(b => b + 'u').join(', ')})[v];
      let full = select(cuts.x, cuts.z, v == 2u);
      if (v < 3u) {
        if (full > 0.0) { emit(base, t, pose, off); }
        if (full < cuts.y) { emit(base + 1u, t, pose, off); }
      } else if (!hasImp && cuts.y > 0.0) { emit(base + 1u, t, pose, off); }
      if (hasImp && (v >= 3u || cuts.y < 1.0) && f32(v - 1u) >= cu.ext.y) {
        emit(base + 2u, t, i | select((packed & 0xff00u) << 16u, 0u, v >= 3u), off);
      }
    }
  }
}`;

const CROWN_DEPTH = /* wgsl */`
@group(0) @binding(0) var gMat: texture_2d<f32>;
@group(0) @binding(1) var gColor: texture_2d<f32>;
@fragment fn fs_depth(in: FsOut) -> @builtin(frag_depth) f32 {
  let q = vec2i(in.pos.xy);
  let m = textureLoad(gMat, q, 0);
  if (m.r <= 0.5) { discard; }
  let b = vec3u(vec3f(m.r, m.w, textureLoad(gColor, q, 0).w) * 255.0 + 0.5);
  return bitcast<f32>(0x30000000u | ((b.x & 127u) << 6u) | (b.y << 13u) | ((b.z & 127u) << 21u));
}`;

export { IMP, OUTLINE, LEAF_THIN, MAX_TYPES, VIEWS, LOD_BASE, BLOCKS, MESH_LIMIT, VEG_WGSL, IMP_WGSL, CULL_WGSL, CROWN_DEPTH };
