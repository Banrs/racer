// WGSL for the forest: the mesh LODs (G-buffer, shadow, impostor bake), the view-dependent impostors (hemi-octahedral,
// lit by the deferred pipeline from baked albedo, normal and depth) and the per-frame GPU culling pass that sorts
// every plant into per-view, per-type, per-LOD lists for indirect draws.
import { WGSL_WET, WGSL_VIEW, WGSL_COMMON, WGSL_GBUFFER, WGSL_FRAME_BINDINGS, WGSL_LAYERS, MODEL } from '../../render/common.js';
import { MAT } from '../../render/textures.js';

const IMP = { F: 7, FW: 96, FH: 192 };          // frames per side, frame size in texels
const MAX_TYPES = 16;
const VEG_VIEWS = 5;                             // main view + four shadow cascades

// Instance: a = base xyz, yaw; b = scale, type, seed, tint.
// Type: lod = full->reduced, reduced->far (m), fade widths; imp = crown radius, y0, y1, impostor layer (-1 none);
//       look = bark tint, translucency; misc = list offset, last shadow cascade, foliage roughness, mesh flags (1 = undergrowth)
const WGSL_VEG_TYPES = /* wgsl */`
struct Inst { a: vec4f, b: vec4f }
struct TypeI { lod: vec4f, imp: vec4f, look: vec4f, misc: vec4f }
fn standAO(stand: vec2f, lh: f32) -> f32 { return 1.0 - stand.x * 0.6 * (1.0 - sat(lh / max(stand.y * 0.8, 1.0))); }`;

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
// The first word per plant in vis holds the cutoffs used to emit its lists.
fn lodInterval(id: u32) -> vec2f {
  let cuts = unpack4x8unorm(vis[id]);
  let edges = select(cuts.xy, vec2f(0.0, cuts.z), du.view > 0u);
  if (du.lod == 0u) { return vec2f(0.0, edges.x); }
  if (du.lod == 1u) { return edges; }
  return vec2f(edges.y, 1.0);
}
fn outsideLod(pixel: vec2f, frame: f32, interval: vec2f) -> bool {
  if (interval.x == 0.0 && interval.y == 1.0) { return false; }
  let noise = ign(pixel, frame);
  return noise < interval.x || noise >= interval.y;
}
fn rotY(p: vec3f, c: f32, s: f32) -> vec3f { return vec3f(c * p.x + s * p.z, p.y, -s * p.x + c * p.z); }
fn unrotY(p: vec3f, c: f32, s: f32) -> vec3f { return vec3f(c * p.x - s * p.z, p.y, s * p.x + c * p.z); }
// instance tint: per tree a shift between darker blue-green and lighter yellow-green
fn treeTint(t: f32) -> vec3f { return mix(vec3f(0.76, 0.86, 0.95), vec3f(1.04, 1.03, 0.9), t); }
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
  @location(8) cur: vec4f,
  @location(9) prev: vec4f,
  @location(10) lh: f32,                                      // height over the plant's base (m)
  @location(11) @interpolate(flat) stand: vec2f,              // how deep in a stand (0..1), plant height (m)
}

fn windAt(lp: vec3f, H: f32, col: vec4f, seed: f32, base: vec3f, t: f32, gph: f32) -> vec3f {
  let dir = vec3f(view.wind.x, 0.0, view.wind.y);
  let str = view.wind.z;
  let gust = 0.55 + 0.45 * sin(t * 0.43 + dot(base.xz, vec2f(0.021, 0.017)) + gph * 3.0);
  let h = sat(lp.y / max(H, 1.0));
  // the stem bends with height squared; tall stems sway slower
  let f = 1.6 / sqrt(H + 3.0);
  let sw = h * h * str * gust * (0.01 * H + 0.03) * (0.75 + 0.35 * sin(t * f * 2.0 + seed * 40.0));
  var d = dir * sw + vec3f(-dir.z, 0.0, dir.x) * (sw * 0.3 * sin(t * f * 1.3 + seed * 17.0));
  // branches and sprays flutter
  let ph = col.b * 37.0 + seed * 11.0;
  let fl = col.g * col.g * str * (0.45 + 0.55 * gust);
  d += vec3f(0.0, sin(t * 2.3 + ph) * 0.06 + sin(t * 6.3 + ph * 1.9) * 0.015, 0.0) * fl;
  d += dir * (sin(t * 1.7 + ph * 0.7) * 0.05 + 0.04) * fl + vec3f(-dir.z, 0.0, dir.x) * (sin(t * 3.1 + ph) * 0.025 * fl);
  return d;
}

@vertex fn vs(v: VIn, @builtin(instance_index) ii: u32) -> VOut {
  var o: VOut;
  let id = vis[du.base + ii];
  let I = inst[id];
  let T = types[u32(I.b.y)];
  let c = cos(I.a.w); let s = sin(I.a.w);
  let sc = I.b.x; let seed = fract(I.b.z);
  let base = I.a.xyz;
  let lp = v.pos * sc;
  let H = T.imp.z * sc;
  let t = view.camPos.w;
  let wp = base + rotY(lp, c, s) + windAt(lp, H, v.col, seed, base, t, view.wind.w);
  let wpPrev = base + rotY(lp, c, s) + windAt(lp, H, v.col, seed, base, t - view.camFwd.w, view.wind.w - 0.21 * view.camFwd.w);
  o.world = wp;
  o.nrm = rotY(v.normal.xyz, c, s);
  o.uv = v.uv; o.col = v.col;
  o.code = u32(round(v.normal.w * 32767.0 / 512.0));
  o.fade = lodInterval(id);
  o.look = vec4f(treeTint(I.b.w), T.look.w);
  o.bark = T.look.rgb * (0.85 + 0.3 * fract(seed * 7.13));
  o.lh = lp.y;
  o.stand = vec2f(floor(I.b.z) / 7.0, T.imp.z * sc);
  o.pos = view.viewProj * vec4f(wp, 1.0);
  o.cur = view.viewProjNJ * vec4f(wp, 1.0);
  o.prev = view.prevViewProjNJ * vec4f(wpPrev, 1.0);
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
  let lp = v.pos * I.b.x;
  let H = types[u32(I.b.y)].imp.z * I.b.x;
  let still = I.a.xyz + rotY(lp, cos(I.a.w), sin(I.a.w));
  let wp = still + windAt(lp, H, v.col, fract(I.b.z), I.a.xyz, view.camPos.w, view.wind.w);
  return ShadowOut(view.viewProj * vec4f(wp, 1.0), v.uv, u32(round(v.normal.w * 32767.0 / 512.0)), lodInterval(id));
}

// Bake: the full mesh of one type into one impostor frame (orthographic along -bk.d), no wind.
@vertex fn vs_bake(v: VIn) -> VOut {
  var o: VOut;
  let q = v.pos - vec3f(0.0, bk.ext.z, 0.0);
  o.pos = vec4f(dot(q, bk.r.xyz) / bk.ext.x, dot(q, bk.u.xyz) / bk.ext.y, 0.5 + 0.5 * dot(q, bk.d.xyz) / bk.ext.w, 1.0);
  o.world = v.pos; o.nrm = v.normal.xyz; o.uv = v.uv; o.col = v.col;
  o.code = u32(round(v.normal.w * 32767.0 / 512.0));
  o.fade = vec2f(0.0, 1.0); o.look = vec4f(1.0, 1.0, 1.0, bk.look.w); o.bark = bk.look.rgb;
  o.lh = v.pos.y;
  o.stand = vec2f(0.0, 10.0);
  o.cur = o.pos; o.prev = o.pos;
  return o;
}

struct VegS { albedo: vec3f, N: vec3f, alpha: f32, rough: f32, ao: f32, param: f32, model: f32, fuzz: f32 }
struct VegGrad { px: vec3f, py: vec3f, ux: vec2f, uy: vec2f }
fn vegGrad(in: VOut) -> VegGrad {
  return VegGrad(dpdx(in.world), dpdy(in.world), dpdx(in.uv), dpdy(in.uv));
}
// toEye: unit vector from the surface toward the viewer
fn vegSurface(in: VOut, toEye: vec3f, dist: f32, grad: VegGrad) -> VegS {
  let dpx = grad.px; let dpy = grad.py;
  let dux = grad.ux; let duy = grad.uy;
  let Nv = normalize(in.nrm);
  let cp = cross(dpx, dpy);
  let cpl = length(cp);
  var Ng = select(Nv, cp / cpl, cpl > 1e-10);
  if (dot(Ng, toEye) < 0.0) { Ng = -Ng; }
  var o: VegS;
  o.alpha = 1.0; o.rough = 0.8; o.ao = 1.0; o.param = 0.0; o.model = ${MODEL.LIT}.0; o.fuzz = 0.0;
  let code = in.code;
  // tangent frame from derivatives around the vertex normal (bark) or the card plane (foliage)
  let Nf = select(Nv, Ng, code >= ${8}u);
  let d2p = cross(dpy, Nf); let d1p = cross(Nf, dpx);
  let Tt = d2p * dux.x + d1p * duy.x; let Bt = d2p * dux.y + d1p * duy.y;
  let im = inverseSqrt(max(max(dot(Tt, Tt), dot(Bt, Bt)), 1e-20));
  let Tn = Tt * im; let Bn = Bt * im;
  if (code >= ${8}u) {
    let layer = i32(code) - 8;
    let sz = vec2f(512.0, 1024.0);
    let lvl = max(0.0, 0.5 * log2(max(dot(dux * sz, dux * sz), dot(duy * sz, duy * sz))));
    let ta = textureSampleGrad(sprayA, vsamp, in.uv, layer, dux, duy);
    let tn = textureSampleGrad(sprayN, vsamp, in.uv, layer, dux, duy);
    // coverage keeps its weight as the texture minifies (alpha-tested mips otherwise thin out). Once the needles
    // are smaller than a pixel the outline of a spray is no longer a line but a fringe of partial coverage: the
    // test against a fixed level (crisp needles close up) becomes a dithered one (fuzz) that the temporal filter
    // resolves into a soft fringe, so a crown reads as needles rather than a stack of solid green fronds.
    o.fuzz = smoothstep(1.2, 3.2, lvl);
    o.alpha = ta.a * (1.0 + lvl * 0.42);
    let nt = tn.xy * 2.0 - 1.0;
    // the crown normal gives the volume, the needles the detail (fading with distance). The card's own plane is
    // kept to a trace: a spray is thousands of needles at every angle, not a flat leaf, and shading by the plane
    // lit every card as one facet with a hard edge, a low-polygon look.
    let det = mix(0.7, 0.3, sat(dist / 60.0));
    o.N = normalize(Nv * 0.85 + Ng * 0.12 + (Tn * nt.x - Bn * nt.y) * det);
    var col = ta.rgb * in.look.rgb;
    // sprays differ: some darker and bluer, some brighter
    let r = in.col.a;
    col *= mix(vec3f(0.78, 0.84, 0.9), vec3f(1.08, 1.06, 0.98), r);
    o.albedo = mix(col, vec3f(luma(col)), 0.14);
    // (tn.w is the height of a texel within the branchlet: the twigs under the needles sit in their shade)
    o.ao = in.col.r * mix(0.55, 1.0, smoothstep(0.62, 0.84, tn.w));
    // a needle is a waxy cylinder: its glint is spread around the needle's axis (as on a fibre, Kajiya & Kay 1989),
    // and a shoot holds them at every angle, so a conifer spray's sheen is a broad lobe; a flat leaf blade keeps a
    // narrower one. (A narrow lobe over the needle normals lit single texels of the tips as white specks.)
    o.rough = select(select(0.5, 0.72, layer <= ${3}), 0.62, layer == ${9});
    o.param = in.look.w * mix(0.55, 1.1, tn.z) * select(1.0, 0.3, layer == ${9});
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

@fragment fn fs_gbuffer(in: VOut) -> GOut {
  let grad = vegGrad(in); // derivatives in uniform control flow before the LOD discard
  if (outsideLod(in.pos.xy, view.camUp.w, in.fade)) { discard; }
  let toEye = view.camPos.xyz - in.world;
  let dist = length(toEye);
  let S = vegSurface(in, toEye / dist, dist, grad);
  let alphaNoise = ign(in.pos.yx, view.camUp.w);
  if (S.alpha < mix(0.5 + (alphaNoise - 0.5) * 0.3, alphaNoise * 0.9 + 0.05, S.fuzz)) { discard; }
  var s = surfaceDefault();
  s.albedo = S.albedo; s.N = S.N; s.roughness = S.rough; s.ao = S.ao; s.model = S.model; s.param = S.param;
  return packG(wetten(s, in.world, false), velocityFrom(in.cur, in.prev));
}

@fragment fn fs_shadow(in: ShadowOut) {
  if (outsideLod(in.pos.xy, 0.0, in.fade)) { discard; }
  if (in.code >= ${8}u) {
    let a = textureSampleLevel(sprayA, vsamp, in.uv, i32(in.code) - 8, 2.0).a;
    if (a * 1.35 < 0.5) { discard; }
  }
}

struct BakeOut { @location(0) a: vec4f, @location(1) n: vec4f }
@fragment fn fs_bake(in: VOut) -> BakeOut {
  let S = vegSurface(in, bk.d.xyz, 200.0, vegGrad(in));
  var o: BakeOut;
  // depth of the surface along the frame direction, -1..1 of the bounding radius
  let z = dot(in.world - vec3f(0.0, bk.ext.z, 0.0), bk.d.xyz) / bk.ext.w;
  o.a = vec4f(S.albedo, sat((S.alpha - 0.5) / max(fwidth(S.alpha), 1e-3) + 0.5));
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
}
// The G-buffer with the impostor's own depth: each pixel sits on the baked crown surface rather than on the card.
struct GOutD {
  @location(0) albedo: vec4f, @location(1) normal: vec4f, @location(2) material: vec4f, @location(3) velocity: vec2f,
  @builtin(frag_depth) depth: f32,
}

@vertex fn vs_imp(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> IOut {
  var o: IOut;
  let id = vis[du.base + ii];
  let I = inst[id];
  let T = types[u32(I.b.y)];
  let c = cos(I.a.w); let s = sin(I.a.w);
  let sc = I.b.x;
  let cy = (T.imp.y + T.imp.z) * 0.5;
  let ctr = I.a.xyz + vec3f(0.0, cy * sc, 0.0);
  let shadow = du.view > 0u;
  var eyeW = -view.camFwd.xyz;
  if (!shadow) { eyeW = normalize(view.camPos.xyz - ctr); }
  var el = unrotY(eyeW, c, s);
  el = normalize(vec3f(el.x, max(el.y, 0.0), el.z) + vec3f(0.0, 1e-4, 0.0));
  let g = clamp(hemiEnc(el) * (F - 1.0), vec2f(0.0), vec2f(F - 1.0 - 1e-3));
  // billboard in the plane facing the viewer, sized to the crown cylinder
  let rV = frameRight(el); let uV = cross(el, rV);
  let corner = vec2f(f32(vi & 1u), f32(vi >> 1u)) * 2.0 - 1.0;
  let hx = T.imp.x * 1.03 + 0.05;
  let q = rV * (corner.x * hx) + uV * (corner.y * halfH(T, el));
  let p = ctr + rotY(q * sc, c, s);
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
    o.w = w;
  }
  o.uv0 = projectFrame(T, f0, q, hx);
  o.fr.x = f0.x + f0.y * F;
  o.world = p;
  // World metres per pixel at the billboard centre. A shadow cascade is orthographic.
  let texel = 2.0 * hx * sc / ${IMP.FW}.0;
  var pix = 2.0 * view.misc.y * view.size.w;
  if (!shadow) { pix *= dot(ctr - view.camPos.xyz, view.camFwd.xyz); }
  let lvl = clamp(log2(max(pix / texel, 1.0)), 0.0, select(4.0, 2.0, shadow));
  o.rot = vec4f(c, s, lvl, T.imp.w);
  o.look = vec4f(treeTint(I.b.w), T.look.w);
  o.stand = vec4f(floor(I.b.z) / 7.0, T.imp.z * sc, I.a.y, T.misc.z);
  o.fade = lodInterval(id);
  // the bake's depth radius (trees.js: hypot(crown radius, half height)), for the per-pixel depth offset
  o.dz = vec4f(eyeW, length(vec2f(T.imp.x, (T.imp.z - T.imp.y) * 0.5)) * sc);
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

// One of the three nearest frames per pixel, chosen with probability equal to its weight; the temporal filter
// blends them. Two texture reads per pixel.
// Depth: each pixel is moved off the card to the crown surface baked in its frame (normal.z, along the frame's
// direction, in units of the depth radius): the pixel-depth-offset of octahedral impostors (Brucks, "Octahedral
// Impostors", shaderbits.com 2018). The deferred passes then shade and shadow the impostor where the mesh's needles
// were: with a flat card the sun's shadow map (casters on their own plane) cut every crown into a lit and a dark half
// along the line where the two planes cross, so a tree changed brightness when it swapped LOD (research.md, sec. 4).
// Beyond the last shadow cascade (fs_imp_far) no shadow map reaches the impostor and the card's own depth is kept: a
// written depth turns off early depth testing, which cost ~0.6 ms at native 4K over a forested hillside.
fn impShade(in: IOut, offset: bool) -> GOutD {
  if (outsideLod(in.pos.xy, view.camUp.w, in.fade)) { discard; }
  let pick = ign(vec2f(-in.pos.y, in.pos.x), view.camUp.w + 7.0);
  var fr = in.fr.x; var uv = in.uv0;
  if (pick >= in.w.x) { if (pick < in.w.x + in.w.y) { fr = in.fr.y; uv = in.uv1; } else { fr = in.fr.z; uv = in.uv2; } }
  let layer = i32(in.rot.w); let lvl = in.rot.z;
  let a = impSample(fr, uv, layer, lvl);
  let alphaNoise = ign(in.pos.yx, view.camUp.w);
  if (a.a * (1.0 + lvl * 0.3) < 0.5 + (alphaNoise - 0.5) * 0.3) { discard; }
  let n = impNormal(fr, uv, layer, lvl);
  var s = surfaceDefault();
  s.albedo = a.rgb * in.look.rgb;
  s.N = rotY(octDecode(n.xy * 2.0 - 1.0), in.rot.x, in.rot.y);
  let ps = in.world + normalize(view.camPos.xyz - in.world) * select(0.0, (n.z * 2.0 - 1.0) * in.dz.w, offset);
  // the mesh's own foliage roughness and translucency (types misc.z, look.w; see vegSurface)
  s.roughness = in.stand.w; s.ao = n.w * standAO(in.stand.xy, ps.y - in.stand.z); s.model = ${MODEL.FOLIAGE}.0; s.param = in.look.w;
  let g = packG(wetten(s, ps, false), velocityFrom(view.viewProjNJ * vec4f(ps, 1.0), view.prevViewProjNJ * vec4f(ps, 1.0)));
  let c = view.viewProj * vec4f(ps, 1.0);
  return GOutD(g.albedo, g.normal, g.material, g.velocity, sat(c.z / c.w));
}
@fragment fn fs_imp(in: IOut) -> GOutD { return impShade(in, true); }
@fragment fn fs_imp_far(in: IOut) -> GOut { let g = impShade(in, false); return GOut(g.albedo, g.normal, g.material, g.velocity); }
// shadow casters: the frame nearest the light, coverage and baked depth, so the crown casts from its sunward surface
// as the mesh does (same pixel-depth-offset as fs_imp). Written depth gets no rasterizer bias: the caster is pushed
// back from the light by a texel and a half of the cascade (orthographic: viewProj[0][0] = 1 / half width).
@fragment fn fs_imp_shadow(in: IOut) -> @builtin(frag_depth) f32 {
  if (outsideLod(in.pos.xy, 0.0, in.fade)) { discard; }
  let layer = i32(in.rot.w);
  // Fine cascades resolve branches. On coarser mips, dither fractional coverage to keep thin crown tips.
  let cover = impSample(in.fr.x, in.uv0, layer, in.rot.z).a * (1.15 + 0.125 * in.rot.z);
  if (cover < mix(0.5, clamp(ign(in.pos.yx, 3.0), 0.06, 0.94), sat(in.rot.z * 1.5))) { discard; }
  let z = impNormal(in.fr.x, in.uv0, layer, in.rot.z).z * 2.0 - 1.0;
  let texel = 2.0 / (view.viewProj[0][0] * view.size.x);
  let ps = in.world + in.dz.xyz * (z * in.dz.w - 1.5 * texel);
  let c = view.viewProj * vec4f(ps, 1.0);
  return sat(c.z / c.w);
}
`;

// ---- culling -------------------------------------------------------------------------------------------------------
const CULL_WGSL = /* wgsl */`
${WGSL_COMMON}
${WGSL_VEG_TYPES}
struct CullU { cam: vec4f, k: vec4f, n: vec4u, planes: array<vec4f, 30>, pvp: mat4x4f, occ: vec4f }   // occ: proj x, y scale, enabled, margin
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
// main-view impostors beyond the shadow cascades (cu.cam.w): the slot of view 1 / LOD 0, unused by the cascades,
// and the last block of vis (trees.js farBlock)
const FAR_BLOCK = ${1 + 3 + 2 * (VEG_VIEWS - 1)}u;
fn emitFar(t: u32, i: u32, off: u32) {
  let slot = (cu.n.z + t) * 3u;
  let k = atomicAdd(&args[slot * 5u + 1u], 1u);
  vis[FAR_BLOCK * cu.n.x + off + k] = i;
}
fn emit(v: u32, t: u32, l: u32, i: u32, off: u32) {
  let slot = (v * cu.n.z + t) * 3u + l;
  let k = atomicAdd(&args[slot * 5u + 1u], 1u);
  // Block 0 holds cutoffs, 1..3 main LODs, then two caster lists per cascade.
  vis[(1u + 2u * v + l) * cu.n.x + off + k] = i;
}
fn remaining(dist: f32, centre: f32, width: f32, scale: f32) -> f32 {
  return sat(0.5 + (centre * scale - dist) / max(width * scale, 1.0));
}
fn lodCutoffs(T: TypeI, dist: f32, size: f32, hasImp: bool) -> u32 {
  // Authored bands and widths are in metres. Quality and plant size are independent of render resolution.
  var scales = vec2f(cu.k.z);
  if (hasImp) { scales = cu.k.xy * clamp(size, 0.8, 1.35); }
  let full = remaining(dist, T.lod.x, T.lod.z, scales.x);
  // lod.y < lod.x: full mesh straight to the impostor in the main view (trees.js), no reduced band between them;
  // lod.y is then where the shadow caster changes from the reduced mesh to the impostor
  let direct = T.lod.y < T.lod.x;
  let second = remaining(dist, T.lod.y, T.lod.w, select(scales.y, scales.x, direct));
  let reduced = select(second, full, direct);
  // Trees with an impostor cast reduced-mesh shadows near, impostor shadows beyond (with the same dither as the view).
  let caster = select(reduced, select(full, second, direct), hasImp);
  return pack4x8unorm(vec4f(full, reduced, caster, 0.0));
}
@compute @workgroup_size(64) fn cull(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= cu.n.x) { return; }
  let I = inst[i];
  let t = u32(I.b.y);
  let T = types[t];
  if (T.misc.w > 0.5 && fract(I.b.z) > cu.k.w) { return; }
  let sc = I.b.x;
  let dist = distance(I.a.xyz, cu.cam.xyz);
  let hasImp = T.imp.w >= 0.0;
  let packed = lodCutoffs(T, dist, sc, hasImp);
  let cuts = unpack4x8unorm(packed);
  let m0 = cuts.x > 0.0;
  let m1 = cuts.x < cuts.y;
  let m2 = hasImp && cuts.y < 1.0;
  if (!(m0 || m1 || m2)) { return; }
  vis[i] = packed;
  let ctr = I.a.xyz + vec3f(0.0, (T.imp.y + T.imp.z) * 0.5 * sc, 0.0);
  let rad = length(vec2f(T.imp.x, (T.imp.z - T.imp.y) * 0.5)) * sc + 0.8;
  let off = u32(T.misc.x);
  for (var v = 0u; v < cu.n.y; v++) {
    if (v > 0u) {
      if (f32(v) - 1.0 > T.misc.y + 0.5 || dist > 950.0) { break; }
      if ((cu.n.w & (1u << (v - 1u))) == 0u) { continue; }
    }
    var inside = true;
    for (var p = 0u; p < 6u; p++) {
      let pl = cu.planes[v * 6u + p];
      if (dot(pl.xyz, ctr) + pl.w < -rad) { inside = false; break; }
    }
    if (!inside) { continue; }
    if (v == 0u) {
      if (occluded(ctr, rad)) { continue; }
      if (m0) { emit(v, t, 0u, i, off); }
      if (m1) { emit(v, t, 1u, i, off); }
      if (m2) { if (cu.cam.w > 0.0 && dist > cu.cam.w) { emitFar(t, i, off); } else { emit(v, t, 2u, i, off); } }
    } else {
      if (cuts.z > 0.0) { emit(v, t, 1u, i, off); }
      if (hasImp && cuts.z < 1.0) { emit(v, t, 2u, i, off); }
    }
  }
}`;

// Depth pyramid for occlusion culling: level 0 (a fixed 512 x 256) takes the farthest depth over the screen pixels
// it covers; each further level the farthest of four.
const HIZ0_WGSL = /* wgsl */`
@group(0) @binding(0) var src: texture_depth_2d;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let ds = textureDimensions(dst); let ss = vec2i(textureDimensions(src));
  if (g.x >= ds.x || g.y >= ds.y) { return; }
  let k = vec2f(ss) / vec2f(ds);
  let a = vec2i(floor(vec2f(g.xy) * k)); let b = min(vec2i(ceil(vec2f(g.xy + 1u) * k)), ss);
  var m = 1.0;
  for (var y = a.y; y < b.y; y++) { for (var x = a.x; x < b.x; x++) { m = min(m, textureLoad(src, vec2i(x, y), 0)); } }
  textureStore(dst, vec2i(g.xy), vec4f(m, 0.0, 0.0, 0.0));
}`;
const HIZ_DOWN_WGSL = /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let ds = textureDimensions(dst);
  if (g.x >= ds.x || g.y >= ds.y) { return; }
  let p = vec2i(g.xy) * 2; let sm = vec2i(textureDimensions(src)) - 1;
  let m = min(min(textureLoad(src, min(p, sm), 0).r, textureLoad(src, min(p + vec2i(1, 0), sm), 0).r), min(textureLoad(src, min(p + vec2i(0, 1), sm), 0).r, textureLoad(src, min(p + vec2i(1, 1), sm), 0).r));
  textureStore(dst, vec2i(g.xy), vec4f(m, 0.0, 0.0, 0.0));
}`;

export { IMP, MAX_TYPES, VEG_VIEWS, VEG_WGSL, IMP_WGSL, CULL_WGSL, HIZ0_WGSL, HIZ_DOWN_WGSL };
