// WGSL for the forest: the mesh LODs (G-buffer, shadow, impostor bake), the view-dependent impostors (hemi-octahedral,
// lit by the deferred pipeline from baked albedo, normal and depth) and the per-frame GPU culling pass that sorts
// every plant into per-view, per-type, per-LOD lists for indirect draws.
import { WGSL_VIEW, WGSL_COMMON, WGSL_GBUFFER, WGSL_FRAME_BINDINGS, WGSL_LAYERS, MODEL } from '../../render/common.js';
import { MAT } from '../../render/textures.js';

const IMP = { F: 7, FW: 96, FH: 192 };          // frames per side, frame size in texels
const MAX_TYPES = 16;

// Instance: a = base xyz, yaw; b = scale, type, seed, tint.
// Type: lod = full->reduced, reduced->far (m), fade widths; imp = crown radius, y0, y1, impostor layer (-1 none);
//       look = bark tint, translucency; misc = list offset, last shadow cascade, -, mesh flags (1 = undergrowth)
const WGSL_VEG_TYPES = /* wgsl */`
struct Inst { a: vec4f, b: vec4f }
struct TypeI { lod: vec4f, imp: vec4f, look: vec4f, misc: vec4f }
struct VegU { cam: vec4f, k: vec4f }   // cam: main camera, lod scale; k: full, reduced, undergrowth distance scales, undergrowth density
// distances of this type at this frame: x full->reduced, y reduced->far, z/w fade widths
fn lodRange(T: TypeI, ls: f32, k: vec4f) -> vec4f {
  let small = T.misc.w > 0.5;
  let s0 = select(k.x, k.z, small) * ls; let s1 = select(k.y, k.z, small) * ls;
  return vec4f(T.lod.x * s0, T.lod.y * s1, max(T.lod.z * s0, 1.0), max(T.lod.w * s1, 1.0));
}
// fade in / fade out of a LOD at a distance. Shadow casters: the reduced mesh inside the full-mesh range, the
// impostor beyond (plants without an impostor cast with the reduced mesh as far as they are drawn)
fn lodFade(R: vec4f, lod: u32, dist: f32, shadow: bool, imp: bool) -> vec2f {
  if (shadow && imp) {
    if (lod == 2u) { return vec2f(sat((dist - (R.x - R.z * 0.5)) / R.z), 1.0); }
    return vec2f(1.0, sat((R.x + R.z * 0.5 - dist) / R.z));
  }
  if (lod == 0u) { return vec2f(1.0, sat((R.x + R.z * 0.5 - dist) / R.z)); }
  if (lod == 1u) { return vec2f(select(sat((dist - (R.x - R.z * 0.5)) / R.z), 1.0, shadow), sat((R.y + R.w * 0.5 - dist) / R.w)); }
  return vec2f(sat((dist - (R.y - R.w * 0.5)) / R.w), 1.0);
}
fn standAO(stand: vec2f, lh: f32) -> f32 { return 1.0 - stand.x * 0.6 * (1.0 - sat(lh / max(stand.y * 0.8, 1.0))); }`;

const GROUP1 = /* wgsl */`
struct DrawU { base: u32, lod: u32, view: u32, _pad: u32 }
@group(1) @binding(0) var<uniform> du: DrawU;
@group(1) @binding(1) var<uniform> vu: VegU;
@group(1) @binding(2) var<storage, read> inst: array<Inst>;
@group(1) @binding(3) var<storage, read> vis: array<u32>;
@group(1) @binding(4) var<uniform> types: array<TypeI, ${MAX_TYPES}>;
@group(1) @binding(5) var sprayA: texture_2d_array<f32>;
@group(1) @binding(6) var sprayN: texture_2d_array<f32>;
@group(1) @binding(7) var impA: texture_2d_array<f32>;
@group(1) @binding(8) var impN: texture_2d_array<f32>;
@group(1) @binding(9) var vsamp: sampler;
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
  let dist = distance(base, vu.cam.xyz);
  o.fade = lodFade(lodRange(T, vu.cam.w, vu.k), du.lod, dist, du.view > 0u, T.imp.w >= 0.0);
  o.look = vec4f(treeTint(I.b.w), T.look.w);
  o.bark = T.look.rgb * (0.85 + 0.3 * fract(seed * 7.13));
  o.lh = lp.y;
  o.stand = vec2f(floor(I.b.z) / 7.0, T.imp.z * sc);
  o.pos = view.viewProj * vec4f(wp, 1.0);
  o.cur = view.viewProjNJ * vec4f(wp, 1.0);
  o.prev = view.prevViewProjNJ * vec4f(wpPrev, 1.0);
  return o;
}

// Bake: the full mesh of one type into one impostor frame (orthographic along -bk.d), no wind.
@vertex fn vs_bake(v: VIn) -> VOut {
  var o: VOut;
  let q = v.pos - vec3f(0.0, bk.ext.z, 0.0);
  o.pos = vec4f(dot(q, bk.r.xyz) / bk.ext.x, dot(q, bk.u.xyz) / bk.ext.y, 0.5 + 0.5 * dot(q, bk.d.xyz) / bk.ext.w, 1.0);
  o.world = v.pos; o.nrm = v.normal.xyz; o.uv = v.uv; o.col = v.col;
  o.code = u32(round(v.normal.w * 32767.0 / 512.0));
  o.fade = vec2f(1.0); o.look = vec4f(1.0, 1.0, 1.0, bk.look.w); o.bark = bk.look.rgb;
  o.lh = v.pos.y;
  o.stand = vec2f(0.0, 10.0);
  o.cur = o.pos; o.prev = o.pos;
  return o;
}

struct VegS { albedo: vec3f, N: vec3f, alpha: f32, rough: f32, ao: f32, param: f32, model: f32 }
// toEye: unit vector from the surface toward the viewer
fn vegSurface(in: VOut, toEye: vec3f, dist: f32) -> VegS {
  // derivatives first, in uniform control flow
  let dpx = dpdx(in.world); let dpy = dpdy(in.world);
  let dux = dpdx(in.uv); let duy = dpdy(in.uv);
  let Nv = normalize(in.nrm);
  let cp = cross(dpx, dpy);
  let cpl = length(cp);
  var Ng = select(Nv, cp / cpl, cpl > 1e-10);
  if (dot(Ng, toEye) < 0.0) { Ng = -Ng; }
  var o: VegS;
  o.alpha = 1.0; o.rough = 0.8; o.ao = 1.0; o.param = 0.0; o.model = ${MODEL.LIT}.0;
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
    // coverage keeps its weight as the texture minifies (alpha-tested mips otherwise thin out)
    o.alpha = ta.a * (1.0 + lvl * 0.42);
    let nt = tn.xy * 2.0 - 1.0;
    // the crown normal gives the volume, the card and needles the detail; detail fades with distance
    let det = mix(0.85, 0.35, sat(dist / 60.0));
    o.N = normalize(Nv * 0.65 + Ng * 0.35 + (Tn * nt.x - Bn * nt.y) * det);
    var col = ta.rgb * in.look.rgb;
    // sprays differ: some darker and bluer, some brighter
    let r = in.col.a;
    col *= mix(vec3f(0.78, 0.84, 0.9), vec3f(1.08, 1.06, 0.98), r);
    o.albedo = mix(col, vec3f(luma(col)), 0.14);
    // (tn.w is the height of a texel within the branchlet: the twigs under the needles sit in their shade)
    o.ao = in.col.r * mix(0.55, 1.0, smoothstep(0.62, 0.84, tn.w));
    o.rough = select(0.5, 0.62, layer == ${9});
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
  }
  // inside a stand the canopy hides the sky from the lower stems and branches
  o.ao *= standAO(in.stand, in.lh);
  return o;
}

@fragment fn fs_gbuffer(in: VOut) -> GOut {
  let toEye = view.camPos.xyz - in.world;
  let dist = length(toEye);
  let S = vegSurface(in, toEye / dist, dist);
  let noise = ign(in.pos.xy, view.camUp.w);
  // complementary dither between neighbouring LODs
  if (noise >= in.fade.y || noise < 1.0 - in.fade.x) { discard; }
  if (S.alpha < 0.5 + (noise - 0.5) * 0.3) { discard; }
  var s = surfaceDefault();
  s.albedo = S.albedo; s.N = S.N; s.roughness = S.rough; s.ao = S.ao; s.model = S.model; s.param = S.param;
  return packG(s, velocityFrom(in.cur, in.prev));
}

@fragment fn fs_shadow(in: VOut) {
  let noise = ign(in.pos.xy, 0.0);
  if (noise >= in.fade.y || noise < 1.0 - in.fade.x) { discard; }
  if (in.code >= ${8}u) {
    let a = textureSampleLevel(sprayA, vsamp, in.uv, i32(in.code) - 8, 2.0).a;
    if (a * 1.35 < 0.5) { discard; }
  }
}

struct BakeOut { @location(0) a: vec4f, @location(1) n: vec4f }
@fragment fn fs_bake(in: VOut) -> BakeOut {
  let S = vegSurface(in, bk.d.xyz, 200.0);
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

struct IOut {
  @builtin(position) pos: vec4f,
  @location(0) uv0: vec2f, @location(1) uv1: vec2f, @location(2) uv2: vec2f,
  @location(3) @interpolate(flat) fr: vec3f,
  @location(4) @interpolate(flat) w: vec3f,
  @location(5) world: vec3f,
  @location(6) @interpolate(flat) rot: vec4f,                  // cos, sin of yaw, mip level, layer
  @location(7) @interpolate(flat) look: vec4f,
  @location(8) @interpolate(flat) fade: vec2f,
  @location(9) @interpolate(flat) stand: vec3f,                // depth in the stand, plant height, base height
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
  var eyeW = normalize(view.camPos.xyz - ctr);
  if (shadow) { eyeW = -view.camFwd.xyz; }
  var el = unrotY(eyeW, c, s);
  el = normalize(vec3f(el.x, max(el.y, 0.0), el.z) + vec3f(0.0, 1e-4, 0.0));
  // three nearest frames on the hemi-octahedral grid
  let g = clamp(hemiEnc(el) * (F - 1.0), vec2f(0.0), vec2f(F - 1.0 - 1e-3));
  let cell = floor(g); let f = g - cell;
  var f0 = cell; var f1 = cell + vec2f(1.0, 0.0); var f2 = cell + vec2f(0.0, 1.0);
  var w = vec3f(1.0 - f.x - f.y, f.x, f.y);
  if (f.x + f.y > 1.0) { f0 = cell + vec2f(1.0, 1.0); w = vec3f(f.x + f.y - 1.0, 1.0 - f.y, 1.0 - f.x); }
  // billboard in the plane facing the viewer, sized to the crown cylinder
  let rV = frameRight(el); let uV = cross(el, rV);
  let corner = vec2f(f32(vi & 1u), f32(vi >> 1u)) * 2.0 - 1.0;
  let hx = T.imp.x * 1.03 + 0.05;
  let q = rV * (corner.x * hx) + uV * (corner.y * halfH(T, el));
  let p = ctr + rotY(q * sc, c, s);
  // uv of this corner in each frame (orthographic projection along the frame's direction)
  var uvs: array<vec2f, 3>;
  var frs = array<vec2f, 3>(f0, f1, f2);
  for (var k = 0; k < 3; k++) {
    let d = hemiDec(frs[k] / (F - 1.0));
    let r = frameRight(d); let u = cross(d, r);
    uvs[k] = vec2f(0.5 + 0.5 * dot(q, r) / hx, 0.5 - 0.5 * dot(q, u) / halfH(T, d));
  }
  o.uv0 = uvs[0]; o.uv1 = uvs[1]; o.uv2 = uvs[2];
  o.fr = vec3f(f0.x + f0.y * F, f1.x + f1.y * F, f2.x + f2.y * F);
  o.w = w;
  // shadow casters use the nearest frame only
  if (shadow) {
    if (w.y > w.x && w.y >= w.z) { o.fr.x = o.fr.y; o.uv0 = o.uv1; } else if (w.z > w.x) { o.fr.x = o.fr.z; o.uv0 = o.uv2; }
  }
  o.world = p;
  let dist = distance(I.a.xyz, vu.cam.xyz);
  // texels of the frame per screen pixel
  let texel = 2.0 * hx * sc / ${IMP.FW}.0;
  let pix = distance(p, view.camPos.xyz) * 2.0 * view.misc.y * view.size.w;
  // (shadow casters: the full frame near the camera, where the cascades can hold the outline of a branch)
  let lvl = select(clamp(log2(max(pix / texel, 1.0)), 0.0, 4.0), clamp(log2(max(dist / 60.0, 1.0)), 0.0, 2.0), shadow);
  o.rot = vec4f(c, s, lvl, T.imp.w);
  o.look = vec4f(treeTint(I.b.w), T.look.w);
  o.stand = vec3f(floor(I.b.z) / 7.0, T.imp.z * sc, I.a.y);
  o.fade = lodFade(lodRange(T, vu.cam.w, vu.k), 2u, dist, shadow, true);
  o.pos = view.viewProj * vec4f(p, 1.0);
  return o;
}

fn impUV(fr: f32, uv: vec2f, lvl: f32) -> vec2f {
  let m = vec2f(0.5 / ${IMP.FW}.0, 0.5 / ${IMP.FH}.0) * exp2(lvl);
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
// blends them. Two texture reads per pixel, and no depth output, so early depth testing stays on.
@fragment fn fs_imp(in: IOut) -> GOut {
  let noise = ign(in.pos.xy, view.camUp.w);
  if (noise >= in.fade.y || noise < 1.0 - in.fade.x) { discard; }
  let pick = ign(in.pos.xy + vec2f(17.0, 41.0), view.camUp.w + 7.0);
  var fr = in.fr.x; var uv = in.uv0;
  if (pick >= in.w.x) { if (pick < in.w.x + in.w.y) { fr = in.fr.y; uv = in.uv1; } else { fr = in.fr.z; uv = in.uv2; } }
  let layer = i32(in.rot.w); let lvl = in.rot.z;
  let a = impSample(fr, uv, layer, lvl);
  if (a.a * (1.0 + lvl * 0.3) < 0.5 + (noise - 0.5) * 0.3) { discard; }
  let n = impNormal(fr, uv, layer, lvl);
  var s = surfaceDefault();
  s.albedo = a.rgb * in.look.rgb;
  s.N = rotY(octDecode(n.xy * 2.0 - 1.0), in.rot.x, in.rot.y);
  s.roughness = 0.58; s.ao = n.w * standAO(in.stand.xy, in.world.y - in.stand.z); s.model = ${MODEL.FOLIAGE}.0; s.param = in.look.w;
  return packG(s, velocityFrom(view.viewProjNJ * vec4f(in.world, 1.0), view.prevViewProjNJ * vec4f(in.world, 1.0)));
}
// shadow casters: one frame, coverage only, flat at the crown's centre plane (keeps early depth testing)
@fragment fn fs_imp_shadow(in: IOut) {
  let noise = ign(in.pos.xy, 0.0);
  if (noise >= in.fade.y || noise < 1.0 - in.fade.x) { discard; }
  // Near the camera a hard cut keeps the outline of the branches. Further off the frame is read at a coarser level,
  // where a thin crown top averages to less than half and a hard cut dropped it whole: the far cascades drew every
  // tree's shadow short, and it grew to its full length as the car came close. There the coverage is kept in
  // proportion instead (a dither the shadow filter blends), so a shadow is as long 500 m away as under the tree.
  let cover = impSample(in.fr.x, in.uv0, i32(in.rot.w), in.rot.z).a * (1.15 + 0.125 * in.rot.z);
  if (cover < mix(0.5, clamp(ign(in.pos.xy, 3.0), 0.06, 0.94), sat(in.rot.z * 1.5))) { discard; }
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
fn emit(v: u32, t: u32, l: u32, i: u32, off: u32) {
  let slot = (v * cu.n.z + t) * 3u + l;
  let k = atomicAdd(&args[slot * 5u + 1u], 1u);
  vis[(v * 3u + l) * cu.n.x + off + k] = i;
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
  let R = lodRange(T, cu.cam.w, cu.k);
  let hasImp = T.imp.w >= 0.0;
  let m0 = R.x > 0.5 && dist < R.x + R.z * 0.5;
  let m1 = dist > R.x - R.z * 0.5 && dist < R.y + R.w * 0.5;
  let m2 = hasImp && dist > R.y - R.w * 0.5;
  if (!(m0 || m1 || m2)) { return; }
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
      if (dot(pl.xyz, ctr) + pl.w < -rad) { inside = false; }
    }
    if (!inside) { continue; }
    if (v == 0u) {
      if (occluded(ctr, rad)) { continue; }
      if (m0) { emit(v, t, 0u, i, off); }
      if (m1) { emit(v, t, 1u, i, off); }
      if (m2) { emit(v, t, 2u, i, off); }
    } else if (hasImp) {
      if (dist < R.x + R.z * 0.5) { emit(v, t, 1u, i, off); }
      if (dist > R.x - R.z * 0.5) { emit(v, t, 2u, i, off); }
    } else if (m0 || m1) { emit(v, t, 1u, i, off); }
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

export { IMP, MAX_TYPES, VEG_WGSL, IMP_WGSL, CULL_WGSL, HIZ0_WGSL, HIZ_DOWN_WGSL };
