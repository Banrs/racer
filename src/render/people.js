// The drivers: up to 20 skinned figures (world/people/figure.js) on the grid, sprinting to their cars at a Le Mans start,
// climbing in and driving. Each wears its team's overall, gloves and boots, and a helmet painted for the driver.
import { gpu, shader, renderPipeline, buffer, computePassPipeline, bindGroup } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_GBUFFER, WGSL_FRAME_BINDINGS, frameBindGroupLayout, gbufferTargets, DEPTH_MAIN, depthShadow, shadowPrimitive, MODEL } from './common.js';
import { PZONE } from '../world/people/assets.js';
import { BADGES, createBadges } from '../world/people/badges.js';
import { FLEX_AT, PALETTE_FLOATS } from '../world/people/skeleton.js';
import { sphereInFrustum, clamp } from '../core/math.js';
import { WGSL_COVER } from './coverage.js';
import { simplifyCarMesh } from './carlod.js';

// Per driver: c0 suit (w: its cut), c1 accent (w: the helmet's design), c2 helmet (w: build), flags (x: how far the belts are on, y: drawn, z: team, w: driver)
const META_FLOATS = 16, META_ROWS = META_FLOATS / 4;
const BONE_FLOATS = PALETTE_FLOATS, PALETTE_ROWS = BONE_FLOATS / 4, FLEX_ROW = FLEX_AT / 4;
const MAX_DIST = 165;
const NONE = [];
const COVER_SLOTS = 20, COVER_GROUP = 64;
const NEAR_PIXELS = 300;               // a figure taller than this on the screen is drawn whole, with its near mesh
const DISTANT_PIXELS = 84;            // and one shorter than this (most of a field) with the distant one

// A vertex: 15 words. Quantized ranges in metres.
const STRIDE = 60, BUILD_RANGE = 0.04, SEAT_RANGE = 0.25, PATTERN_RANGE = 4;

// How a vertex is unpacked and posed: the build's morph, then the overall's shape between standing and seated by how far
// the joints it creases with are bent, then the skinning.
const WGSL_FIGURE = /* wgsl */`
fn bent(base: u32, flex: vec4f, side: f32) -> f32 {
  let t = side * 0.5 + 0.5;
  return dot(flex, mix(bones[base + ${FLEX_ROW}u], bones[base + ${FLEX_ROW + 1}u], t));
}`;

// Single-sample pixel-centre coverage filter for the smaller figures (coverage.js covers, with wider margins than the car
// shells'): only triangles whose projected bounds can touch a pixel centre go into the per-driver indirect list.
const COVER_WGSL = /* wgsl */`
${WGSL_VIEW}
struct CoverU { drivers: array<u32, ${COVER_SLOTS}>, maxIdx: u32, count: u32, first: u32, belts: u32 }
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> vb: array<u32>;
@group(0) @binding(2) var<storage, read> source: array<u32>;
@group(0) @binding(3) var<storage, read> drivers: array<vec4f>;
@group(0) @binding(4) var<storage, read> bones: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> dest: array<u32>;
@group(0) @binding(6) var<storage, read_write> args: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> cu: CoverU;
${WGSL_COVER}
${WGSL_FIGURE}
fn posed(boneBase: u32, v: u32, build: f32) -> vec3f {
  let o = v * ${STRIDE / 4}u;
  let b = unpack2x16snorm(vb[o + 4u]);
  let morph = vec3f(unpack2x16snorm(vb[o + 3u]), b.x) * ${BUILD_RANGE};
  let seat = vec3f(unpack2x16snorm(vb[o + 5u]), unpack2x16snorm(vb[o + 6u]).x) * ${SEAT_RANGE};
  let p = bitcast<vec3f>(vec3u(vb[o], vb[o + 1u], vb[o + 2u])) + morph * build + seat * bent(boneBase, unpack4x8unorm(vb[o + 14u]), b.y);
  let joints = vb[o + 11u];
  let w = unpack4x8unorm(vb[o + 12u]);
  var r = vec3f(0.0);
  for (var k = 0u; k < 4u; k++) {
    if (w[k] <= 0.0) { continue; }
    let j = boneBase + ((joints >> (8u * k)) & 255u) * 3u;
    r += w[k] * vec3f(dot(bones[j].xyz, p) + bones[j].w, dot(bones[j + 1u].xyz, p) + bones[j + 1u].w, dot(bones[j + 2u].xyz, p) + bones[j + 2u].w);
  }
  return r;
}
var<workgroup> wgCount: atomic<u32>;
var<workgroup> wgBase: u32;
@compute @workgroup_size(${COVER_GROUP}) fn coverVerts(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lid: u32) {
  let slot = gid.y;
  let j = cu.first + gid.x * 3u;
  if (lid == 0u) { atomicStore(&wgCount, 0u); }
  workgroupBarrier();
  var keep = false;
  var off = 0u;
  var ia = 0u; var ib = 0u; var ic = 0u;
  if (slot < cu.count && gid.x * 3u + 2u < cu.maxIdx && (gid.x * 3u >= cu.belts || drivers[cu.drivers[slot] * ${META_ROWS}u + 3u].x > 0.0)) {
    ia = source[j]; ib = source[j + 1u]; ic = source[j + 2u];
    if (!(ia == ib || ib == ic || ia == ic)) {
      let driver = cu.drivers[slot];
      let build = drivers[driver * ${META_ROWS}u + 2u].w;
      let boneBase = driver * ${PALETTE_ROWS}u;
      let pa = view.viewProj * vec4f(posed(boneBase, ia, build), 1.0);
      let pb = view.viewProj * vec4f(posed(boneBase, ib, build), 1.0);
      let pc = view.viewProj * vec4f(posed(boneBase, ic, build), 1.0);
      keep = covers(pa, pb, pc, 0.54, 0.46, 0.03);
      if (keep) { off = atomicAdd(&wgCount, 3u); }
    }
  }
  workgroupBarrier();
  if (lid == 0u) {
    let n = atomicLoad(&wgCount);
    if (n != 0u) { wgBase = atomicAdd(&args[slot * 5u], n); }
  }
  workgroupBarrier();
  if (keep) {
    let o = slot * cu.maxIdx + wgBase + off;
    dest[o] = ia; dest[o + 1u] = ib; dest[o + 2u] = ic;
  }
}`;

const DRIVER_WGSL = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_GBUFFER}
${WGSL_FRAME_BINDINGS}

struct DriverMeta { c0: vec4f, c1: vec4f, c2: vec4f, flags: vec4f }
@group(1) @binding(0) var<storage, read> drivers: array<DriverMeta>;
@group(1) @binding(1) var<storage, read> bones: array<vec4f>;
@group(1) @binding(2) var<storage, read> prevBones: array<vec4f>;
@group(1) @binding(3) var badges: texture_2d<f32>;
${WGSL_FIGURE}

struct VIn {
  @builtin(instance_index) inst: u32,
  @location(0) pos: vec3f,
  @location(1) build: vec4f,      // xyz the build's morph, w the side of the body
  @location(2) seat: vec4f,
  @location(3) normal: vec2f,     // octahedral: standing, seated
  @location(4) seatNormal: vec2f,
  @location(5) pattern: vec4f,
  @location(6) joints: vec4u,
  @location(7) weights: vec4f,
  @location(8) kind: vec4f,       // zone, how deep in a fold it lies standing and seated
  @location(9) flex: vec4f,
}
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) pattern: vec3f,    // the cloth's own place: rest-pose metres (the kit's: see gear.js, helmet.js)
  @location(1) normal: vec3f,
  @location(2) @interpolate(flat) zone: u32,
  @location(3) hollow: f32,
  @location(4) cur: vec4f,
  @location(5) prev: vec4f,
  @location(6) @interpolate(flat) drv: u32,
}

fn unoct(e: vec2f) -> vec3f {
  var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0); n.y += select(t, -t, n.y >= 0.0);
  return normalize(n);
}
// The blended matrix's three rows.
fn skin(base: u32, j: vec4u, w: vec4f) -> mat3x4f {
  var m = mat3x4f();
  for (var k = 0u; k < 4u; k++) {
    if (w[k] <= 0.0) { continue; }
    let o = base + j[k] * 3u;
    m += mat3x4f(bones[o] * w[k], bones[o + 1u] * w[k], bones[o + 2u] * w[k]);
  }
  return m;
}
fn skinBefore(base: u32, j: vec4u, w: vec4f) -> mat3x4f {
  var m = mat3x4f();
  for (var k = 0u; k < 4u; k++) {
    if (w[k] <= 0.0) { continue; }
    let o = base + j[k] * 3u;
    m += mat3x4f(prevBones[o] * w[k], prevBones[o + 1u] * w[k], prevBones[o + 2u] * w[k]);
  }
  return m;
}
const NOWHERE = vec4f(2.0, 2.0, 0.0, 1.0);

@vertex fn vs(v: VIn) -> VOut {
  var o: VOut;
  let d = drivers[v.inst];
  o.drv = v.inst;
  if (d.flags.y < 0.5) { o.pos = NOWHERE; o.cur = NOWHERE; o.prev = NOWHERE; o.normal = vec3f(0.0, 1.0, 0.0); return o; }
  let base = v.inst * ${PALETTE_ROWS}u;
  let f = bent(base, v.flex, v.build.w);
  let t = v.build.w * 0.5 + 0.5;
  let before = dot(v.flex, mix(prevBones[base + ${FLEX_ROW}u], prevBones[base + ${FLEX_ROW + 1}u], t));
  let p = v.pos + v.build.xyz * (${BUILD_RANGE} * d.c2.w);
  let m = skin(base, v.joints, v.weights);
  let world = vec4f(p + v.seat.xyz * (${SEAT_RANGE} * f), 1.0) * m;
  let last = vec4f(p + v.seat.xyz * (${SEAT_RANGE} * before), 1.0) * skinBefore(base, v.joints, v.weights);
  o.normal = vec4f(mix(unoct(v.normal), unoct(v.seatNormal), sat(f)), 0.0) * m;
  o.pattern = v.pattern.xyz * ${PATTERN_RANGE}.0;
  o.zone = u32(v.kind.x * 255.0 + 0.5);
  o.hollow = mix(v.kind.y, v.kind.z, sat(f));
  o.pos = view.viewProj * vec4f(world, 1.0);
  o.cur = view.viewProjNJ * vec4f(world, 1.0);
  o.prev = view.prevViewProjNJ * vec4f(last, 1.0);
  return o;
}

@vertex fn vs_shadow(v: VIn) -> @builtin(position) vec4f {
  let d = drivers[v.inst];
  if (d.flags.y < 0.5) { return NOWHERE; }
  let base = v.inst * ${PALETTE_ROWS}u;
  let p = v.pos + v.build.xyz * (${BUILD_RANGE} * d.c2.w) + v.seat.xyz * (${SEAT_RANGE} * bent(base, v.flex, v.build.w));
  return view.viewProj * vec4f(vec4f(p, 1.0) * skin(base, v.joints, v.weights), 1.0);
}

// ---- drawing on the cloth. Distances in metres of the pattern; w is a pixel there, so every edge is one pixel soft.
fn within(d: f32, w: f32) -> f32 { return smoothstep(-w, w, d); }                    // 1 where d > 0
fn line(d: f32, half: f32, w: f32) -> f32 { return within(half - abs(d), w) * min(1.0, half / w); }
fn box(p: vec2f, half: vec2f) -> f32 { let q = half - abs(p); return min(q.x, q.y); }    // > 0 inside
// The shading normal over a height field h (metres), from its screen derivatives (Mikkelsen).
@diagnostic(off, derivative_uniformity)
fn relief(N: vec3f, p: vec3f, h: f32) -> vec3f {
  let px = dpdx(p); let py = dpdy(p);
  let r1 = cross(py, N); let r2 = cross(N, px);
  let det = dot(px, r1);
  return normalize(abs(det) * N - sign(det) * (dpdx(h) * r1 + dpdy(h) * r2));
}
// A cell of the lettering (badges.js): at, 0..1 across it and down it.
@diagnostic(off, derivative_uniformity)
fn badge(row: vec3f, id: f32, at: vec2f) -> f32 {
  let i = select(id, id - 8.0 * floor(id / 8.0), row.x == 0.0);      // (eight sponsors, taken in turn)
  let cell = vec2f(${BADGES.width}.0 / row.y, row.z);
  let col = i - row.y * floor(i / row.y);
  let uv = (vec2f(col, floor(i / row.y)) + clamp(at, vec2f(0.01), vec2f(0.99))) * cell + vec2f(0.0, row.x);
  let size = vec2f(${BADGES.width}.0, ${BADGES.height}.0);
  let ink = textureSampleGrad(badges, sampClamp, uv / size, dpdx(at) * cell / size, dpdy(at) * cell / size).r;
  return ink * step(abs(at.x - 0.5), 0.5) * step(abs(at.y - 0.5), 0.5);
}
const SPONSOR = vec3f(${BADGES.sponsor.map((v) => v.toFixed(1)).join(', ')});
const TEAM = vec3f(${BADGES.team.map((v) => v.toFixed(1)).join(', ')});
const NAME = vec3f(${BADGES.driver.map((v) => v.toFixed(1)).join(', ')});
fn contrast(c: vec3f) -> vec3f { return select(vec3f(0.72, 0.72, 0.70), vec3f(0.012, 0.014, 0.019), luma(c) > 0.24); }

// ---- the overall
struct Cloth { col: vec3f, height: f32, rough: f32, ink: f32 }
// The body in the pattern, folded about its middle: across it, up it, and round the trunk or a limb.
fn overall(p: vec3f, d: DriverMeta, w: f32) -> Cloth {
  let x = p.x - 0.0019; let ax = abs(x); let y = p.y; let front = p.z < 0.058;
  let arm = 0.93 * ax + 0.37 * y - 0.7095;              // the armhole: > 0 on the sleeve
  let upper = dot(vec3f(ax - 0.214, y - 1.419, p.z - 0.060), vec3f(0.166, -0.193, 0.003)) / 0.0648;
  let fore = dot(vec3f(ax - 0.380, y - 1.226, p.z - 0.063), vec3f(0.138, -0.131, -0.196)) / 0.0746;
  let sleeve = select(upper, 1.0 + fore, fore > 0.0);  // 0 the shoulder, 1 the elbow, 2 the wrist
  let onArm = arm > 0.0;
  let round = atan2(ax, 0.058 - p.z);                   // 0 ahead .. pi behind
  let legX = mix(0.109, 0.202, sat((0.95 - y) / 0.87));
  let leg = atan2(ax - legX, 0.060 - p.z);              // 0 ahead, + outside
  let main = d.c0.rgb; let accent = d.c1.rgb; let plain = contrast(main);
  let second = select(accent, mix(main, plain, 0.85), length(accent - main) < 0.12);
  var col = main;
  var ink = 0.0;
  let cut = i32(d.c0.w + 0.5);
  let pin = 0.0042;                                     // the piping between two colours
  if (cut == 0) {
    // a yoke that comes to a point on the chest, and dark forearms
    let edge = y - (1.285 + 0.80 * ax + 0.10 * f32(!front));
    let k = select(within(edge, w), within(1.62 - sleeve, w * 5.0), onArm);
    col = mix(col, second, k);
    col = mix(col, plain, line(edge + 0.012, pin, w) * f32(!onArm));
    col = mix(col, second, within(0.300 - y, w) * within(ax - 0.05, w));
  } else if (cut == 1) {
    // panels down the sides, from under the arms to the knee, and along the sleeves
    let side = min(round - 1.02, 2.10 - round) * 0.145;
    let low = min(leg - 0.72, 2.45 - leg) * 0.075 - 0.11 * sat((0.62 - y) / 0.25) * 0.4;
    let e = select(side, low, y < 0.90);
    let along = 0.030 - abs(p.z - 0.055 + 0.30 * max(fore, 0.0) * 0.40);
    let k = select(within(e, w), within(along, w) * f32(upper > -0.2), onArm);
    col = mix(col, second, k);
    col = mix(col, plain, line(select(e, along, onArm) + 0.010, pin, w));
  } else if (cut == 2) {
    // one colour above, the other below, a band across the chest
    let split = 1.02 - 0.12 * cos(round) - y;
    col = mix(col, second, within(split, w) * f32(!onArm) * f32(y < 1.2));
    col = mix(col, plain, line(split + 0.014, pin, w) * f32(!onArm) * f32(y < 1.2));
    let band = 0.044 - abs(y - 1.338 - 0.10 * (ax - 0.1) * f32(!front));
    col = mix(col, plain, within(band, w) * f32(!onArm));
    col = mix(col, second, line(band + 0.010, pin, w) * f32(!onArm));
    col = mix(col, second, within(sleeve - 1.30, w * 5.0) * f32(onArm));
  } else {
    // a sash over one shoulder into that arm, the same hip and knee answering it
    let e = 0.085 - abs((y - 1.235) - 1.05 * x * select(-1.0, 1.0, front));
    let k = select(within(e, w) * f32(y > 1.10), f32(x > 0.0), onArm);
    col = mix(col, second, k);
    col = mix(col, plain, line(e + 0.010, pin, w) * f32(!onArm) * f32(y > 1.10));
    let thigh = 0.085 - abs(y - 0.66 + 0.55 * (ax - 0.15));
    col = mix(col, second, within(thigh, w) * f32(x < 0.0) * f32(y < 0.90));
  }
  // ---- stretch knit let in at the small of the back, behind the shoulders and the knees
  let knit = max(max(
    within(min(box(vec2f(x, y - 1.155), vec2f(0.125, 0.036)), p.z - 0.09), w),
    within(min(min(-arm - 0.010, arm + 0.040), min(p.z - 0.105, y - 1.23)), w)),
    within(min(box(vec2f(ax - legX, y - 0.515), vec2f(0.060, 0.050)), p.z - 0.085), w));
  col = mix(col, col * 0.66 + vec3f(0.004), knit);
  let ribs = 1.0 - smoothstep(0.0006, 0.0016, w);
  var h = 0.0007 * knit * sin(y * 1750.0) * ribs;

  // ---- seams: how far from the nearest, sewn flat, a line of stitches either side
  var seam = abs(arm);
  seam = min(seam, select(abs(p.z - 0.058) + 0.02 * f32(y < 0.93), 1.0, onArm || y > 1.36));
  seam = min(seam, select(abs(p.z - 0.056) * 1.2, 1.0, !(y < 0.93)));                                        // the trouser's side seams
  seam = min(seam, select(1.0, min(abs(y - 0.612), abs(y - 0.428)), p.z < 0.05 && y < 0.7));                 // the knee's panel
  seam = min(seam, select(1.0, abs(fore), onArm && fore > -0.05));
  let zip = select(1.0, abs(ax - 0.0165), front && y > 1.108 && y < 1.50);
  let fine = 1.0 - smoothstep(0.0007, 0.0026, w);
  let stitch = (0.5 + 0.5 * sin((p.x + p.y + p.z) * 2100.0)) * line(min(seam, zip) - 0.0034, 0.0006, w) * fine;
  h -= 0.0011 * (1.0 - smoothstep(0.0, 0.0022, seam)) * fine;
  h += 0.0009 * within(0.0165 - ax, w) * f32(front && y > 1.108 && y < 1.50);
  h -= 0.0006 * stitch;
  col = mix(col, col * 0.62, line(seam, 0.0007, w) * 0.8);
  col = mix(col, mix(col, plain, 0.55), stitch * 0.65);
  // the shoulder straps a marshal can pull the driver out by
  let strap = box(vec2f(ax - 0.158, p.z - 0.055), vec2f(0.050, 0.0215)) - 100.0 * f32(y < 1.40 || (onArm && upper > 0.35));
  col = mix(col, mix(second, plain, f32(cut == 0) * 0.9), within(strap, w));
  h += 0.0019 * smoothstep(0.0, 0.0022, strap);
  h -= 0.0007 * line(strap - 0.0042, 0.0006, w) * fine;

  // ---- lettering: the team across the chest and back, sponsors on the breast, sleeve and thigh, the driver at the belt
  let facing = select(1.0, -1.0, front);
  if (!onArm && y > 1.0) {
    // (below the yoke where there is one; else across the chest, under the restraint's legs)
    let high = select(select(1.338, 1.215, cut == 0), 1.352, !front);
    ink = badge(TEAM, d.flags.z, vec2f(0.5 + facing * x / 0.270, 0.5 - (y - high) / 0.0253));
    let small = select(vec2f(0.150, high - select(0.046, 0.082, cut == 2)), vec2f(0.210, select(1.268, 1.238, cut == 2)), !front);
    ink = max(ink, badge(SPONSOR, d.flags.z + select(3.0, 1.0, front), vec2f(0.5 + facing * x / small.x, 0.5 - (y - small.y) / (0.25 * small.x))));
    ink = max(ink, badge(NAME, d.flags.w, vec2f(0.5 + facing * (x + 0.080) / 0.088, 0.5 - (y - 1.135) / 0.0139)) * f32(front));
  } else if (!onArm && y > 0.62) {
    // down the outside of the thigh
    let q = leg - 0.95;
    ink = badge(SPONSOR, d.flags.z + 5.0, vec2f((0.905 - y) / 0.210, 0.5 + q * 0.078 / 0.0525 * select(-1.0, 1.0, x > 0.0)));
  } else if (onArm && upper > 0.15 && fore < 0.0) {
    ink = badge(SPONSOR, d.flags.z + 2.0, vec2f((upper - 0.28) / 0.60, 0.5 + (p.z - 0.055) / 0.038 * select(-1.0, 1.0, x > 0.0))) * step(0.0, ax - 0.214);
  }
  ink *= 1.0 - knit;
  return Cloth(col, h, mix(0.84, 0.92, knit), ink);
}

// ---- the helmet's paint: q = the angle round the head and the height (helmet.js)
fn paint(q: vec2f, d: DriverMeta, w: f32) -> vec3f {
  let t = select(q.x, q.x - 6.2831853, q.x > 3.1415927);
  let at = abs(t); let y = q.y;
  let base = d.c2.rgb; let main = d.c0.rgb; let accent = d.c1.rgb; let dark = contrast(base);
  let reach = 0.130 * sqrt(max(0.0, 1.0 - sq(max(0.0, y - 0.012) / 0.114)));      // the shell's radius at this height
  let x = sin(t) * reach; let z = -cos(t) * reach;
  let kind = i32(d.c1.w + 0.5);
  var col = base;
  if (kind == 0) {
    // two broad bands over the crown, dark below the jaw line
    let s = abs(x) - 0.030;
    col = mix(col, accent, line(s, 0.0165, w)); col = mix(col, main, line(s, 0.0070, w));
    col = mix(col, dark, within(-0.070 + 0.030 * smoothstep(0.6, 2.4, at) - y, w));
    col = mix(col, accent, line(y + 0.066 - 0.030 * smoothstep(0.6, 2.4, at), 0.0018, w));
  } else if (kind == 1) {
    // a sweep that starts under the visor and climbs to the back of the crown
    let e = y - (-0.055 + 0.115 * smoothstep(0.5, 2.9, at));
    col = mix(col, main, within(-e, w)); col = mix(col, accent, line(e - 0.010, 0.0085, w));
    col = mix(col, dark, line(e + 0.007, 0.0014, w)); col = mix(col, dark, line(e - 0.0245, 0.0010, w));
    col = mix(col, accent, within(0.036 - length(vec2f(x, z - 0.012)), w) * step(0.05, y));
  } else if (kind == 2) {
    // rings round the crown
    let r = length(vec2f(x, z - 0.010));
    col = mix(col, main, within(0.094 - r, w)); col = mix(col, base, within(0.081 - r, w)); col = mix(col, accent, within(0.071 - r, w)); col = mix(col, dark, within(0.022 - r, w));
    col = mix(col, accent, within(-0.062 - 0.020 * cos(t) - y, w));
  } else if (kind == 3) {
    // darts running back from the brow
    let k = at * 2.35 - 1.7 * (y - 0.045) / 0.08;
    let dart = abs(fract(k) - 0.5) - 0.30 * smoothstep(2.9, 0.6, at);
    col = mix(col, main, within(-dart * 0.05, w) * within(y - 0.028 + 0.022 * smoothstep(1.0, 2.6, at), w));
    col = mix(col, accent, within(-0.030 + 0.012 * at - y, w)); col = mix(col, dark, line(y + 0.027 - 0.012 * at, 0.0016, w));
  } else {
    // halves, split down the middle, a band between
    col = mix(col, main, within(x + 0.35 * (z - 0.02), w)); col = mix(col, accent, line(x + 0.35 * (z - 0.02), 0.0095, w)); col = mix(col, dark, line(abs(x + 0.35 * (z - 0.02)) - 0.0130, 0.0012, w));
  }
  // the driver's name either side behind the visor, the team's along the jaw
  let turn = (at - 2.30) * 0.128 * sign(t);
  let name = badge(NAME, d.flags.w, vec2f(0.5 - turn / 0.082, 0.5 - (y + 0.006) / 0.0130));
  col = mix(col, contrast(col), name);
  let jaw = badge(SPONSOR, d.flags.z + 4.0, vec2f(0.5 - ((at - 1.14) * sign(t)) * 0.13 / 0.072, 0.5 - (y + 0.099) / 0.0180));
  return mix(col, contrast(col), jaw);
}

@fragment @diagnostic(off, derivative_uniformity) fn fs_gbuffer(in: VOut, @builtin(front_facing) front: bool) -> GOut {
  var s = surfaceDefault();
  let zone = i32(in.zone);
  let d = drivers[in.drv];
  let lp = in.pattern;
  s.N = normalize(in.normal) * select(-1.0, 1.0, front);      // (a cuff's or a deep fold's inside)
  // where the surface is from the eye, with sub-millimetre precision, and how much of the pattern a pixel spans
  let eye = view.camFwd.xyz * in.cur.w + view.camRight.xyz * (in.cur.x * view.misc.x) + view.camUp.xyz * (in.cur.y * view.misc.y);
  let pixel = max(0.00008, max(length(dpdx(lp)), length(dpdy(lp))));
  let threads = 1.0 - smoothstep(0.00031, 0.00136, pixel);
  let wv = sin((lp.x + lp.y) * 2580.0) * sin((lp.z - lp.y) * 2020.0) * threads;
  let valley = smoothstep(0.52, 0.95, in.hollow); let ridge = smoothstep(0.46, 0.12, in.hollow);

  // The wrist midpoint, forearm and palm normal come from the driver's two rest hand frames. Reflect both hands into
  // the same pattern.
  let q = vec3f(abs(lp.x - 0.001905), lp.yz) - vec3f(0.517805, 1.09491, -0.13367);
  let along = dot(q, vec3f(0.427, -0.475, -0.770));
  let across = dot(q, vec3f(-0.514, 0.571, -0.640));
  let height = dot(q, vec3f(0.74859, 0.663, 0.00679));
  let frame = cotangentFrame(s.N, eye, vec2f(along, across));

  if (zone == ${PZONE.SUIT} || zone == ${PZONE.TRIM}) {
    var c = Cloth(contrast(d.c0.rgb), 0.0, 0.74, 0.0);
    if (zone == ${PZONE.SUIT}) { c = overall(lp, d, min(0.02, 0.6 * pixel)); }
    else if (lp.y > 1.4) { c.col = d.c1.rgb; }
    else {
      // the belt: webbing, its tab fastened over at the front
      let x = lp.x - 0.021; let tab = box(vec2f(x, lp.y - 1.0935), vec2f(0.029, 0.014)) - 10.0 * step(0.0, lp.z);
      c.col = mix(c.col, d.c1.rgb, within(tab, 0.6 * pixel));
      c.height = 0.0012 * smoothstep(0.0, 0.0015, tab) + 0.00025 * sin(lp.y * 2400.0) * threads;
    }
    s.albedo = mix(c.col, contrast(c.col), c.ink * 0.92);
    // worn along the ridges of its folds, a little darker in them; the weave's own light
    s.albedo *= (1.0 + 0.05 * wv) * (1.0 - 0.20 * valley) * (1.0 + 0.06 * ridge);
    s.N = relief(s.N, eye, c.height + 0.00006 * wv);
    s.roughness = clamp(c.rough - 0.16 * c.ink - 0.03 * wv, 0.55, 0.95);
    s.ao = 1.0 - 0.55 * valley;
  } else if (zone == ${PZONE.GLOVE}) {
    // The driver sees the thumb edge and the palm-facing return of
    // each cuff. Wrap the back panel over that edge in the rest frame.
    let backing = smoothstep(-0.024, 0.006, height + across * 0.94 + along * 0.135);
    let fold = sat(in.hollow * 3.44 - 1.72);
    let suede = vec3f(0.027, 0.028, 0.032);
    let knit = mix(vec3f(0.030), d.c0.rgb, 0.80);
    let ink = mix(vec3f(0.060), d.c1.rgb, 0.85);
    let thread = mix(vec3f(0.51, 0.51, 0.46), d.c1.rgb, 0.22);
    let aw = max(0.00042, pixel * 0.62);
    let cuff = along + 0.012 + 0.16 * across;
    let strap = 1.0 - smoothstep(0.009 - aw, 0.009 + aw, abs(cuff));
    let piping = 1.0 - smoothstep(0.0014 - aw, 0.0014 + aw, abs(abs(cuff) - 0.012));
    let edge = abs(across - 0.025) - (0.014 + 0.084 * along);
    let tab = (1.0 - smoothstep(-aw, aw, edge + 0.004)) * strap;
    let panel = (1.0 - smoothstep(-aw, aw, edge)) * backing * smoothstep(0.0, 0.006, cuff);
    let seam = 1.0 - smoothstep(0.001 - aw, 0.001 + aw, abs(edge));
    let stitch = (0.5 + 0.5 * cos(along * 1240.0)) * (1.0 - smoothstep(0.001, 0.003, pixel));
    let knuckle = along - 0.071 + 6.0 * sq(across);
    let rib = (0.5 + 0.5 * cos(knuckle * 780.0)) * (1.0 - smoothstep(0.009, 0.018, abs(knuckle))) * panel;
    var fabric = mix(suede, knit, backing * 0.78 + 0.22 * panel);
    let inset = panel * (1.0 - smoothstep(0.033, 0.041, abs(along - 0.035)));
    fabric = mix(fabric, ink, 0.58 * inset);
    fabric = mix(fabric, suede, strap);
    fabric = mix(fabric, thread, piping * 0.70 + tab * 0.59);
    fabric = mix(fabric, vec3f(0.019, 0.022, 0.026), backing * seam * smoothstep(0.0, 0.012, cuff));
    fabric += thread * (0.61 * seam * stitch * backing);
    // Twin flash on a wrap-around suede insert. The print and raised
    // stitching follow the skin in the rest frame, even under full lock.
    let a = across - 0.023 + 0.046 * along;
    let stripe = along - 0.044 + 0.62 * abs(a);
    let flash = max(0.0, min(0.013 - abs(a), 0.0021 - abs(abs(stripe) - 0.00385)));
    let badge = smoothstep(0.0, aw * 1.8, flash) * panel;
    let gusset = smoothstep(-aw, aw, edge - 0.003) * backing;
    let turnout = (1.0 - smoothstep(0.0005, 0.0015, abs(edge - 0.003))) * backing;
    let dash = (0.5 + 0.5 * cos(along * 1380.0)) * (1.0 - smoothstep(0.001, 0.0023, pixel));
    let grain = (hash21(floor(vec2f(along, across + height * 0.35) * 1420.0)) - 0.5) * threads;
    fabric = mix(fabric, suede, 0.51 * gusset);
    fabric += (turnout * dash * 0.38 + badge * 0.71) * thread;
    let relief = (rib + 0.2 * panel) * sin(knuckle * 780.0) * 0.19;
    let pipingN = 0.13 * piping * sign(cuff) * sign(abs(cuff) - 0.012);
    let ridge = 0.14 * seam * sign(edge) * sign(across - 0.025);
    let fine = 1.0 - smoothstep(0.0011, 0.0037, pixel);
    s.N = normalize(s.N + fine * (frame[0] * (pipingN + relief + grain * 0.14) + frame[1] * (ridge + wv * 0.073)));
    s.albedo = fabric * (1.0 + 0.10 * wv + 0.29 * grain - 0.29 * rib) * (1.0 - 0.52 * fold);
    s.roughness = clamp(0.86 - 0.18 * panel - 0.13 * piping - 0.085 * wv, 0.48, 0.98);
    s.metallic = 0.0;
    s.ao = (1.0 - 0.45 * fold) * (1.0 - 0.14 * rib);
  } else if (zone == ${PZONE.BOOT}) {
    // u round the foot from the instep, v from the toe to the ankle, z the height
    let u = min(lp.x, 1.0 - lp.x); let v = lp.y; let w = min(0.03, 0.7 * max(fwidth(lp.y), 0.5 * fwidth(u)));
    let main = d.c0.rgb; let second = d.c1.rgb; let plain = contrast(main);
    var col = mix(plain, main, 0.06);
    let laces = min(0.105 + 0.02 * v - u, min(v - 0.30, 0.66 - v)) ;
    let toe = 0.185 - v + 0.10 * u; let heel = min(u - 0.335, v - 0.40);
    let swoosh = 0.028 - abs(u - 0.30 + 0.34 * (v - 0.42));
    let strap = 0.030 - abs(v - 0.715 - 0.12 * u);
    col = mix(col, main, within(max(toe, heel), w));
    col = mix(col, second, within(min(swoosh, 0.62 - v), w));
    col = mix(col, vec3f(0.016), within(laces, w));
    col = mix(col, second, within(strap, w));
    let lace = abs(fract(v * 30.0) - 0.5) - 0.13;
    let near = 1.0 - smoothstep(0.004, 0.012, w);
    col = mix(col, vec3f(0.17), within(-lace * 0.03, w) * within(laces - 0.018, w) * near);
    var h = 0.0011 * smoothstep(0.0, 0.010, strap) + 0.0008 * smoothstep(0.0, 0.010, max(toe, heel)) - 0.0008 * smoothstep(0.0, 0.008, laces) + 0.0012 * smoothstep(0.05, -0.12, lace) * within(laces - 0.018, w) * near;
    h -= 0.0004 * (line(swoosh, 0.004, w) + line(toe, 0.004, w));
    s.albedo = col; s.roughness = 0.58; s.N = relief(s.N, eye, h);
    s.ao = smoothstep(0.0, 0.03, lp.z) * 0.4 + 0.6;
  } else if (zone == ${PZONE.SOLE}) {
    s.albedo = mix(vec3f(0.022, 0.023, 0.026), d.c1.rgb * 0.5, step(0.3, lp.y) * step(lp.y, 1.1) * 0.35); s.roughness = 0.80; s.ao = 0.9;
  } else if (zone == ${PZONE.SHELL}) {
    s.albedo = paint(lp.xy, d, min(0.02, 0.75 * max(fwidth(lp.y), 0.13 * fwidth(lp.x))));
    s.roughness = 0.30; s.model = ${MODEL.CLEARCOAT}.0; s.param = 1.0;
  } else if (zone == ${PZONE.VISOR}) {
    // smoked, silvered to the driver's taste; a strip across the top against the sun carries the sponsor
    let tone = fract(d.flags.w * 0.37 + 0.1);
    var tint = vec3f(0.050, 0.055, 0.062);
    if (tone > 0.80) { tint = vec3f(0.42, 0.20, 0.035); } else if (tone > 0.58) { tint = vec3f(0.045, 0.13, 0.36); } else if (tone > 0.40) { tint = vec3f(0.30, 0.31, 0.33); }
    s.albedo = tint; s.metallic = 0.75; s.roughness = 0.045;
    let w = max(0.004, 0.8 * fwidth(lp.y)); let strip = within(lp.y - 0.765 + 0.10 * smoothstep(0.7, 1.5, abs(lp.x)), w);
    let words = badge(SPONSOR, d.flags.z, vec2f(0.5 - lp.x * 0.133 / 0.090, 0.5 - (lp.y - 0.885) * 0.092 / 0.0205));
    let band = mix(d.c1.rgb, contrast(d.c1.rgb), words);
    s.albedo = mix(s.albedo, band, strip); s.metallic *= 1.0 - strip; s.roughness = mix(s.roughness, 0.28, strip);
    let rim = 1.0 - smoothstep(0.02, 0.05, lp.y); s.albedo = mix(s.albedo, vec3f(0.008), rim); s.metallic *= 1.0 - rim;
    s.model = ${MODEL.CLEARCOAT}.0; s.param = 1.0;
  } else if (zone == ${PZONE.CARBON}) {
    // twill: 2 mm tows, each half in the light by turns
    let cell = vec2f(lp.x * 0.86, lp.y * 0.028) / 0.0021; let near = 1.0 - smoothstep(0.25, 0.9, max(length(dpdx(cell)), length(dpdy(cell))));
    let over = step(0.5, fract((floor(cell.x) + floor(cell.y)) * 0.25));
    s.albedo = vec3f(mix(0.021, mix(0.012, 0.034, over), near)); s.roughness = 0.38;
    s.model = ${MODEL.CLEARCOAT}.0; s.param = 0.7;
  } else if (zone == ${PZONE.BELT}) {
    // webbing 48 mm wide: ribs along it, a tighter band at each edge; it pays out from the shoulders to the lock
    if (lp.z < 1.0 - d.flags.x) { discard; }
    let ribs = lp.x / 0.0032; let near = 1.0 - smoothstep(0.25, 0.7, fwidth(ribs)); let edge = smoothstep(0.0195, 0.0200, abs(lp.x));
    s.albedo = mix(d.c1.rgb, vec3f(0.02), select(0.0, 0.5, dot(d.c1.rgb, vec3f(0.33)) > 0.35)) * (0.80 + 0.12 * near * sin(ribs * 6.2832)) * mix(1.0, 0.72, edge);
    s.roughness = 0.62;
  } else if (zone == ${PZONE.LOCK}) {
    s.albedo = vec3f(0.42, 0.03, 0.025); s.roughness = 0.34; s.metallic = 0.6;
  } else if (zone == ${PZONE.STRAP}) {
    s.albedo = mix(vec3f(0.02), d.c1.rgb, 0.5 * step(0.6, lp.x)); s.roughness = 0.85;
  } else if (zone == ${PZONE.METAL}) {
    s.albedo = vec3f(0.50, 0.50, 0.52); s.roughness = 0.32; s.metallic = 1.0;
  } else if (zone == ${PZONE.TAB}) {
    s.albedo = vec3f(0.62, 0.64, 0.66); s.roughness = 0.25;
  } else if (zone == ${PZONE.RUBBER}) {
    s.albedo = vec3f(0.018, 0.019, 0.021); s.roughness = 0.55;
  } else if (zone == ${PZONE.VENT}) {
    s.albedo = vec3f(0.006); s.roughness = 0.85; s.ao = 0.4;
  } else {
    // the hood and the helmet's lining: knitted, nearly black
    s.albedo = vec3f(0.024, 0.025, 0.028) * (1.0 + 0.06 * wv); s.roughness = 0.92; s.ao = select(0.85, 0.5, zone == ${PZONE.PAD});
  }
  return packG(s, velocityFrom(in.cur, in.prev));
}
`;

const DRIVER_LAYOUT = [{
  arrayStride: STRIDE,
  attributes: [
    { shaderLocation: 0, offset: 0, format: 'float32x3' },
    { shaderLocation: 1, offset: 12, format: 'snorm16x4' },
    { shaderLocation: 2, offset: 20, format: 'snorm16x4' },
    { shaderLocation: 3, offset: 28, format: 'snorm16x2' },
    { shaderLocation: 4, offset: 32, format: 'snorm16x2' },
    { shaderLocation: 5, offset: 36, format: 'snorm16x4' },
    { shaderLocation: 6, offset: 44, format: 'uint8x4' },
    { shaderLocation: 7, offset: 48, format: 'unorm8x4' },
    { shaderLocation: 8, offset: 52, format: 'unorm8x4' },
    { shaderLocation: 9, offset: 56, format: 'unorm8x4' },
  ],
}];

// A third index list for drivers a few dozen pixels tall, most of a field: the far mesh with the edges of its overall,
// gloves, hood and shell collapsed onto vertices they already have (so few triangles: at most), belts first as in the
// others. Boots, visor and fittings are small, and stay. (Zones moved clear of the car's, whose lamps it spares.)
const DISTANT = new Map([[PZONE.SUIT, 1900], [PZONE.GLOVE, 640], [PZONE.BALACLAVA, 160], [PZONE.SHELL, 1100]]);
function distantFigure(M) {
  const { indices, belts } = M.far, zones = M.zones.map((z) => z + 128), kept = [], thinned = new Map([...DISTANT.keys()].map((z) => [z, []]));
  for (let t = belts; t < indices.length; t += 3) (thinned.get(M.zones[indices[t]]) || kept).push(indices[t], indices[t + 1], indices[t + 2]);
  const out = [...indices.subarray(0, belts), ...kept];
  for (const [zone, list] of thinned) for (const v of simplifyCarMesh({ positions: M.positions, normals: M.normals, zones, indices: Uint32Array.from(list) }, DISTANT.get(zone)).indices) out.push(v);
  return { indices: Uint32Array.from(out), belts };
}
// The figure in one vertex and one index buffer: the near mesh's triangles, the far one's, then the distant one's.
function uploadFigure(M) {
  const bytes = new ArrayBuffer(M.count * STRIDE), f32 = new Float32Array(bytes), i16 = new Int16Array(bytes), u8 = new Uint8Array(bytes);
  const q = (v) => Math.round(clamp(v, -1, 1) * 32767);
  const oct = (o, N, v) => {
    let x = N[v], y = N[v + 1];
    const z = N[v + 2], l = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1;
    x /= l; y /= l;
    i16[o] = q(z >= 0 ? x : (1 - Math.abs(y)) * (x >= 0 ? 1 : -1));
    i16[o + 1] = q(z >= 0 ? y : (1 - Math.abs(x)) * (y >= 0 ? 1 : -1));
  };
  for (let i = 0; i < M.count; i++) {
    const f = i * STRIDE / 4, h = f * 2, b = f * 4, v = i * 3;
    for (let k = 0; k < 3; k++) {
      f32[f + k] = M.positions[v + k];
      i16[h + 6 + k] = q(M.build[v + k] / BUILD_RANGE); i16[h + 10 + k] = q(M.seat[v + k] / SEAT_RANGE); i16[h + 18 + k] = q(M.pattern[v + k] / PATTERN_RANGE);
    }
    i16[h + 9] = q(M.side[i] / 127);
    oct(h + 14, M.normals, v); oct(h + 16, M.seatNormals, v);
    for (let k = 0; k < 4; k++) { u8[b + 44 + k] = M.joints[i * 4 + k]; u8[b + 48 + k] = M.weights[i * 4 + k]; u8[b + 56 + k] = M.flex[i * 4 + k]; }
    u8[b + 52] = M.zones[i]; u8[b + 53] = Math.round(M.hollow[i] * 255); u8[b + 54] = Math.round(M.seatHollow[i] * 255);
  }
  const { near, far } = M, distant = distantFigure(M), indices = new Uint32Array(near.indices.length + far.indices.length + distant.indices.length);
  indices.set(near.indices); indices.set(far.indices, near.indices.length); indices.set(distant.indices, near.indices.length + far.indices.length);
  return {
    vb: buffer('driver-vb', bytes, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE),
    ib: buffer('driver-ib', indices, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE),
    near: near.indices.length, own: near.own, belts: near.belts, far: far.indices.length, farBelts: far.belts, distant: distant.indices.length, distantBelts: distant.belts,
  };
}

class People {
  constructor(figure, count) {
    this.figure = figure;
    this.count = count;
    this.visible = 0;
    this.meta = new Float32Array(count * META_FLOATS);
    this.curBones = new Float32Array(count * BONE_FLOATS);
    this.prevBones = new Float32Array(count * BONE_FLOATS);
    this.roots = new Float32Array(count * 3);
    this.fresh = new Uint8Array(count).fill(1);
    this.dist = new Float32Array(count);
    this.level = new Uint8Array(count);
    this.mirrored = [];                         // per mirror view: a driver's index, their level of detail, and so on
    this.own = new Uint8Array(count);           // seen through this driver's own eyes
    this.dirty = true;
    this.metaDirty = true;
    this.dynamicShadow = true;
    this._views = [];
    this._cover = [];
    this.coverOk = false;
    this._cuScratch = new Uint32Array(24);
    this._argScratch = new Uint32Array(COVER_SLOTS * 5);
    for (let i = 0; i < count; i++) {
      this.setStyle(i, [0.65, 0.10, 0.08], [0.90, 0.72, 0.14], [0.92, 0.92, 0.94], 0, 0, 0, 0, i);
    }
  }

  async init() {
    const d = gpu.device;
    this.mesh = uploadFigure(this.figure);
    this.badges = await createBadges();
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    this.metaBuf = buffer('people-meta', this.meta.byteLength, S);
    this.curBoneBuf = buffer('people-bones-cur', this.curBones.byteLength, S);
    this.prevBoneBuf = buffer('people-bones-prev', this.prevBones.byteLength, S);

    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    const bgl = d.createBindGroupLayout({
      label: 'people-data',
      entries: [
        { binding: 0, visibility: VF, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: {} },
      ],
    });
    this.bindGroup = d.createBindGroup({
      label: 'people-data',
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: this.metaBuf } },
        { binding: 1, resource: { buffer: this.curBoneBuf } },
        { binding: 2, resource: { buffer: this.prevBoneBuf } },
        { binding: 3, resource: this.badges.createView() },
      ],
    });

    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameBindGroupLayout(), bgl] });
    const module = shader('people', DRIVER_WGSL);
    this.coverOk = gpu.features.has('indirect-first-instance');
    [this.pipeG, this.pipeS, this.coverPipe] = await Promise.all([
      renderPipeline({
        label: 'people-gbuffer', layout,
        vertex: { module, entryPoint: 'vs', buffers: DRIVER_LAYOUT },
        fragment: { module, entryPoint: 'fs_gbuffer', targets: gbufferTargets() },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: DEPTH_MAIN,
      }),
      renderPipeline({
        label: 'people-shadow', layout,
        vertex: { module, entryPoint: 'vs_shadow', buffers: DRIVER_LAYOUT },
        primitive: shadowPrimitive(),
        depthStencil: depthShadow(),
      }),
      this.coverOk ? computePassPipeline('people-cover', COVER_WGSL, 'coverVerts') : null,
    ]);
  }

  // A driver's colours (linear rgb), the cut of the suit and the helmet's design, build (-1..1), team and own number.
  setStyle(i, primary, accent, helmetColor, suitPat, helmetPat, build, team, driver) {
    const m = this.meta, o = i * META_FLOATS;
    m.set([...primary, suitPat, ...accent, helmetPat, ...helmetColor, clamp(build, -1, 1)], o);
    m[o + 14] = team; m[o + 15] = driver;
    this.metaDirty = true;
  }

  resetMotion(i) { this.fresh[i] = 1; }

  // Take one driver's posed palette and visibility flags. cockpitHide: seen through the driver's own eyes, without what they
  // cannot see (figure.js). belts: 0 off .. 1 done up.
  setPose(i, pose, visible, cockpitHide, belts = 1) {
    const mo = i * META_FLOATS, bo = i * BONE_FLOATS;
    const m = this.meta;
    const bv = visible ? 1 : 0;
    this.own[i] = cockpitHide ? 1 : 0;
    if (m[mo + 12] !== belts || m[mo + 13] !== bv) {
      m[mo + 12] = belts; m[mo + 13] = bv;
      this.metaDirty = true;
    }
    if (!bv) {
      this.fresh[i] = 1;
      return;
    }
    // On the first visible frame, the previous pose is the new pose. A hidden
    // driver can have travelled a long way since it last contributed a pixel.
    this.prevBones.set(this.fresh[i] ? pose.bones : this.curBones.subarray(bo, bo + BONE_FLOATS), bo);
    this.curBones.set(pose.bones, bo);
    this.roots.set(pose.root, i * 3);
    this.fresh[i] = 0;
    this.dirty = true;
  }

  // Bounding spheres (x, y, z, r) of visible drawn figures for near cached shadow cascades only (people skip v > 2).
  shadowSpheres(out, cascade = 0) {
    if (cascade >= 2) return;
    for (let i = 0; i < this.visible; i++) {
      if (this.meta[i * META_FLOATS + 13] > 0.5) out.push(this.roots[i * 3], this.roots[i * 3 + 1] + 0.85, this.roots[i * 3 + 2], 1.5);
    }
  }

  _coverState(v, views) {
    if (this._cover[v]) return this._cover[v];
    const mesh = this.mesh;
    const dest = buffer(`people-cover-${v}-ib`, this.count * mesh.far * 4, GPUBufferUsage.INDEX | GPUBufferUsage.STORAGE);
    const args = buffer(`people-cover-${v}-args`, this.count * 20, GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const cu = buffer(`people-cover-${v}-u`, 96, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const group = bindGroup(this.coverPipe, 0, [views[v].ubo, mesh.vb, mesh.ib, this.metaBuf, this.curBoneBuf, dest, args, cu], 'people-cover-' + v);
    return (this._cover[v] = { dest, args, cu, group });
  }

  _encodeCoverage(enc, views) {
    const arg = this._argScratch, cuD = this._cuScratch, maxIdx = this.mesh.far;
    let pass = null;
    for (let v = 0; v < 3 && v < views.length; v++) {
      const active = this.covered[v];
      if (!active.length) continue;
      const st = this._coverState(v, views);
      cuD.fill(0);
      for (let k = 0; k < active.length; k++) {
        const o = k * 5;
        arg[o] = 0; arg[o + 1] = 1; arg[o + 2] = k * maxIdx; arg[o + 3] = 0; arg[o + 4] = active[k];
        cuD[k] = active[k];
      }
      cuD[20] = maxIdx; cuD[21] = active.length; cuD[22] = this.mesh.near; cuD[23] = this.mesh.farBelts;
      gpu.device.queue.writeBuffer(st.args, 0, arg, 0, active.length * 5);
      gpu.device.queue.writeBuffer(st.cu, 0, cuD);
      if (!pass) { pass = enc.beginComputePass({ label: 'people-cover' }); pass.setPipeline(this.coverPipe); }
      pass.setBindGroup(0, st.group);
      pass.dispatchWorkgroups(Math.ceil(maxIdx / (3 * COVER_GROUP)), active.length);
    }
    pass?.end();
  }

  prepare(renderer, view, enc) {
    const n = this.visible;
    if (!n || !this.mesh) return;
    const q = gpu.device.queue;
    if (this.metaDirty) { q.writeBuffer(this.metaBuf, 0, this.meta, 0, n * META_FLOATS); this.metaDirty = false; }
    if (this.dirty) {
      q.writeBuffer(this.curBoneBuf, 0, this.curBones, 0, n * BONE_FLOATS);
      q.writeBuffer(this.prevBoneBuf, 0, this.prevBones, 0, n * BONE_FLOATS);
      this.dirty = false;
    }
    // Frustum + distance culling per view (main + shadow cascades)
    const svs = renderer.shadows.views, views = this._views;
    views.length = 1 + svs.length;
    views[0] = view;
    for (let k = 0; k < svs.length; k++) views[1 + k] = svs[k];
    if (!this.whole) {
      this.whole = views.map(() => []);           // drivers drawn with a whole index list
      this.covered = views.map(() => []);         // and with the coverage pass's
    }
    const cx = view.pos[0], cy = view.pos[1], cz = view.pos[2], focal = view.height * 0.5 * Math.abs(view.proj[5]);
    // one level of detail (2 near, 1 far, 0 distant) for a driver in every view, so that one mesh never stands in
    // another's shadow
    for (let i = 0; i < n; i++) {
      const rx = this.roots[i * 3], ry = this.roots[i * 3 + 1] + 0.85, rz = this.roots[i * 3 + 2];
      this.dist[i] = Math.hypot(rx - cx, ry - cy, rz - cz);
      const tall = focal * 1.8 / Math.max(this.dist[i], 0.01);
      this.level[i] = this.own[i] || tall > NEAR_PIXELS ? 2 : tall > DISTANT_PIXELS ? 1 : 0;
    }
    for (let v = 0; v < views.length; v++) {
      const V = views[v], pl = V.planes, pc = V.planeCount;
      const whole = this.whole[v], covered = this.covered[v];
      whole.length = 0; covered.length = 0;
      // Skip distant shadow cascades (> cascade 1) to save shadow pass bandwidth
      if (v > 2) continue;
      for (let i = 0; i < n; i++) {
        if (this.meta[i * META_FLOATS + 13] < 0.5 || this.dist[i] > MAX_DIST) continue;
        if (!sphereInFrustum(pl, pc, this.roots[i * 3], this.roots[i * 3 + 1] + 0.85, this.roots[i * 3 + 2], 1.45)) continue;
        (this.coverOk && this.level[i] === 1 ? covered : whole).push(i);
      }
    }
    if (enc && this.coverOk) this._encodeCoverage(enc, views);
  }

  // A mirror's own list (render/mirrors.js: v counts the views, px its pixels per radian): the drivers it holds, but the
  // one who looks into it, by their size there. They take no coverage pass.
  cullView(view, v, px) {
    const list = this.mirrored[v] ||= [];
    list.length = 0;
    for (let i = 0; i < this.visible; i++) {
      const x = this.roots[i * 3], y = this.roots[i * 3 + 1] + 0.85, z = this.roots[i * 3 + 2], d = Math.hypot(x - view.pos[0], y - view.pos[1], z - view.pos[2]);
      if (this.own[i] || this.meta[i * META_FLOATS + 13] < 0.5 || d > MAX_DIST || !sphereInFrustum(view.planes, view.planeCount, x, y, z, 1.45)) continue;
      list.push(i, px * 1.8 / Math.max(d, 0.01) > DISTANT_PIXELS ? 1 : 0);
    }
  }

  // Figure i whole, at level l, without the belts (first in each list) unless they are worn.
  _drawWhole(pass, i, l) {
    const mesh = this.mesh, bare = this.meta[i * META_FLOATS + 12] > 0 ? 0 : l === 2 ? mesh.belts : l ? mesh.farBelts : mesh.distantBelts;
    const first = l === 2 ? 0 : l ? mesh.near : mesh.near + mesh.far, count = l === 2 ? (this.own[i] ? mesh.own : mesh.near) : l ? mesh.far : mesh.distant;
    pass.drawIndexed(count - bare, 1, first + bare, 0, i);
  }

  draw(pass, kind, viewIndex = 0) {
    if (!this.visible || !this.whole) return;
    const mirror = this.mirrored[viewIndex], whole = mirror || this.whole[viewIndex], covered = mirror ? NONE : this.covered[viewIndex], mesh = this.mesh;
    if (!whole.length && !covered.length) return;
    pass.setPipeline(kind === 'shadow' ? this.pipeS : this.pipeG);
    pass.setBindGroup(1, this.bindGroup);
    pass.setVertexBuffer(0, mesh.vb);
    if (whole.length) pass.setIndexBuffer(mesh.ib, 'uint32');
    if (mirror) for (let k = 0; k < mirror.length; k += 2) this._drawWhole(pass, mirror[k], mirror[k + 1]);
    else for (const i of whole) this._drawWhole(pass, i, this.level[i]);
    if (!covered.length) return;
    const st = this._cover[viewIndex];
    pass.setIndexBuffer(st.dest, 'uint32');
    for (let k = 0; k < covered.length; k++) pass.drawIndexedIndirect(st.args, k * 20);
  }
}

export { People, distantFigure };
