// The drivers: up to 20 skinned figures (world/people/figure.js) on the grid, sprinting to their cars at a Le Mans start,
// climbing in and driving. Each wears its team's overall, gloves and boots, and a helmet painted for the driver.
import { bindings, uniform, read, readWrite } from './bindings.js';
import { layoutGroup, gpu, shader, renderPipeline, buffer, computePassPipeline, bindGroup, bindLayout, pipelineLayout } from '../gpu/device.js';
import { V, WGSL_VIEW, frameBindGroupLayout, gbufferPipeline, depthShadow, shadowPrimitive, MODEL, WGSL_GEOMETRY } from './common.js';
import { PZONE, STRIDE, BUILD_RANGE, SEAT_RANGE, PATTERN_RANGE } from '../world/people/assets.js';
import { BADGES, createBadges } from '../world/people/badges.js';
import { FLEX_AT, PALETTE_FLOATS } from '../world/people/skeleton.js';
import { sphereInFrustum, clamp } from '../core/math.js';
import { WGSL_COVER, WGSL_EMIT } from './coverage.js';

// Per driver: c0 suit (w: its cut), c1 accent (w: the helmet's design), c2 helmet (w: build), flags (x: how far the belts are on, y: drawn, z: team, w: driver)
const META_FLOATS = 16, META_ROWS = META_FLOATS / 4;
const BONE_FLOATS = PALETTE_FLOATS, PALETTE_ROWS = BONE_FLOATS / 4, FLEX_ROW = FLEX_AT / 4;
// The final row after the two flex vectors holds the world origin of the palette.
const ROOT_ROW = FLEX_ROW + 2;
const MAX_DIST = 165;

// One 128-lane group per cluster. Each lane can hold one input vertex
// and one triangle. The two lists are padded independently with zero.
const GROUP = 128, WORDS = 7, MAX_INDICES = 6 * 1024 * 1024; // at most 24 MiB of indices across all views
function driverClusters({ indices, count, near, far, distant, belts, farBelts, distantBelts }) {
  const levels = [], local = new Int32Array(count).fill(-1);
  // Even with every seam split a full cluster consumes at least GROUP - 2 indices.
  const out = new Uint32Array(2 * GROUP * (Math.ceil(indices.length / (GROUP - 2)) + 3));
  let base = 0, vertices;
  function index(i) {
    if (local[i] < base) {
      local[i] = base + vertices++;
      out[local[i] * 2] = i + 1;
    }
    return local[i] - base;
  }
  for (const [first, n, straps] of [[near + far, distant, distantBelts], [near, far, farBelts], [0, near, belts]]) {
    const start = base / GROUP;
    vertices = 0;
    let triangles = 0;
    for (let i = first; i < first + n; i += 3) {
      const a = indices[i], b = indices[i + 1], c = indices[i + 2];
      const add = (local[a] < base) + (local[b] < base) + (local[c] < base);
      if (triangles === GROUP || vertices + add > GROUP) {
        base += GROUP;
        triangles = vertices = 0;
      }
      out[2 * (base + triangles++) + 1] = index(a) | index(b) << 8 | index(c) << 16 | (i < first + straps) << 24;
    }
    base += GROUP;
    levels.push({ start, end: base / GROUP, n });
  }
  return { levels, data: out.subarray(0, 2 * base) };
}

const NEAR_PIXELS = 300;               // a figure taller than this on the screen is drawn whole, with its near mesh
const DISTANT_PIXELS = 84;            // and one shorter than this (most of a field) with the distant one

// How a vertex is unpacked and posed: the build's morph, then the overall's shape between standing and seated by how far
// the joints it creases with are bent, then the skinning.
const figureSkin = (source, suffix) => /* wgsl */`
fn bent${suffix}(base: u32, flex: vec4f, side: f32) -> f32 {
  let t = side * 0.5 + 0.5;
  return dot(flex, mix(${source}[base + ${FLEX_ROW}u], ${source}[base + ${FLEX_ROW + 1}u], t));
}
// The blended matrix's three rows.
fn skin${suffix}(base: u32, j: vec4u, w: vec4f) -> mat3x4f {
  var m = mat3x4f();
  for (var k = 0u; k < 4u; k++) {
    if (w[k] <= 0.0) { continue; }
    let o = base + j[k] * 3u;
    m += mat3x4f(${source}[o] * w[k], ${source}[o + 1u] * w[k], ${source}[o + 2u] * w[k]);
  }
  return m;
}
`;
const WGSL_FIGURE = figureSkin('bones', '');

// Pose each shared vertex once per cluster. A side mirror and the main
// camera use eye-relative coordinates. The sun's projection is affine,
// with w = 1, and expects the same world point as vs_shadow.
const COVER_WGSL = /* wgsl */`
${WGSL_VIEW}
struct Draw { indices: atomic<u32>, instances: u32, start: u32, base: i32, first: u32, origin: u32, end: u32 }
${bindings({
  view: uniform('View'), vb: read('array<u32>'), clusters: read('array<vec2u>'),
  drivers: read('array<vec4f>'), bones: read('array<vec4f>'), dest: readWrite('array<u32>'),
  draws: readWrite('array<Draw>'),
})}
${WGSL_COVER}
${WGSL_FIGURE}
${WGSL_EMIT}
fn posed(base: u32, v: u32, build: f32) -> vec4f {
  let o = v * ${STRIDE / 4}u;
  let b = unpack2x16snorm(vb[o + 4u]);
  let morph = vec3f(unpack2x16snorm(vb[o + 3u]), b.x);
  let seat = vec3f(unpack2x16snorm(vb[o + 5u]), unpack2x16snorm(vb[o + 6u]).x);
  let flex = bent(base, unpack4x8unorm(vb[o + 14u]), b.y);
  let p = bitcast<vec3f>(vec3u(vb[o], vb[o + 1u], vb[o + 2u])) + morph * (${BUILD_RANGE} * build) + seat * (${SEAT_RANGE} * flex);
  let joints = (vec4u(vb[o + 11u]) >> vec4u(0, 8, 16, 24)) & vec4u(255u);
  let local = vec4f(p, 1.0) * skin(base, joints, unpack4x8unorm(vb[o + 12u]));
  let root = bones[base + ${ROOT_ROW}u].xyz;
  if (view.viewProj[3].w == 1.0) { return view.viewProj * vec4f(root + local, 1.0); }
  return projectLocal(view.viewProj, (root - view.camPos.xyz) - view.eyeLo.xyz + local);
}
var<workgroup> coords: array<vec4f, ${GROUP}>;
var<workgroup> labels: array<u32, ${GROUP}>;
@compute @workgroup_size(${GROUP}) fn coverVerts(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lid: u32) {
  var slot = 0u;
  while (group.x >= draws[slot].end) { slot++; }
  let driver = draws[slot].first;
  let k = group.x + draws[slot].origin;
  let pair = clusters[k * ${GROUP}u + lid];
  if (pair.x != 0u) {
    labels[lid] = pair.x - 1u;
    coords[lid] = posed(driver * ${PALETTE_ROWS}u, pair.x - 1u, drivers[driver * ${META_ROWS}u + 2u].w);
  }
  workgroupBarrier();
  let a = pair.y & 255u;
  let b = (pair.y >> 8u) & 255u;
  let c = (pair.y >> 16u) & 255u;
  let keep = pair.y != 0u && (pair.y < 16777216u || drivers[driver * ${META_ROWS}u + 3u].x > 0.0)
    && covers(coords[a], coords[b], coords[c], 0.54, 0.46, 0.03, 0u);
  emit(keep, vec3u(labels[a], labels[b], labels[c]), lid, slot);
}`;

const DRIVER_WGSL = /* wgsl */`
${WGSL_GEOMETRY}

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

${figureSkin('prevBones', 'Before')}
const NOWHERE = vec4f(2.0, 2.0, 0.0, 1.0);

@vertex fn vs(v: VIn) -> VOut {
  var o: VOut;
  let d = drivers[v.inst];
  o.drv = v.inst;
  if (d.flags.y < 0.5) { o.pos = NOWHERE; o.cur = NOWHERE; o.prev = NOWHERE; o.normal = vec3f(0.0, 1.0, 0.0); return o; }
  let base = v.inst * ${PALETTE_ROWS}u;
  let f = bent(base, v.flex, v.build.w);
  let before = bentBefore(base, v.flex, v.build.w);
  let p = v.pos + v.build.xyz * (${BUILD_RANGE} * d.c2.w);
  let m = skin(base, v.joints, v.weights);
  let local = vec4f(p + v.seat.xyz * (${SEAT_RANGE} * f), 1.0) * m;
  let last = vec4f(p + v.seat.xyz * (${SEAT_RANGE} * before), 1.0) * skinBefore(base, v.joints, v.weights);
  o.normal = vec4f(mix(octDecode(v.normal), octDecode(v.seatNormal), sat(f)).xzy, 0.0) * m;
  o.pattern = v.pattern.xyz * ${PATTERN_RANGE}.0;
  o.zone = u32(v.kind.x * 255.0 + 0.5);
  o.hollow = mix(v.kind.y, v.kind.z, sat(f));
  let origin = base + ${ROOT_ROW}u;
  let rp = (bones[origin].xyz - view.camPos.xyz) - view.eyeLo.xyz + local;
  let pp = (prevBones[origin].xyz - view.prevEye.xyz) - view.prevEyeLo.xyz + last;
  o.pos = projectLocal(view.viewProj, rp);
  o.cur = projectLocal(view.viewProjNJ, rp);
  o.prev = projectLocal(view.prevViewProjNJ, pp);
  return o;
}

@vertex fn vs_shadow(v: VIn) -> @builtin(position) vec4f {
  let d = drivers[v.inst];
  if (d.flags.y < 0.5) { return NOWHERE; }
  let base = v.inst * ${PALETTE_ROWS}u;
  let p = v.pos + v.build.xyz * (${BUILD_RANGE} * d.c2.w) + v.seat.xyz * (${SEAT_RANGE} * bent(base, v.flex, v.build.w));
  return view.viewProj * vec4f(bones[base + ${ROOT_ROW}u].xyz + vec4f(p, 1.0) * skin(base, v.joints, v.weights), 1.0);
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
  let valley = smoothstep(0.52, 0.95, in.hollow);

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
    // a little darker in its folds; the weave's own light
    s.albedo *= (1.0 + 0.05 * wv) * (1.0 - 0.20 * valley);
    s.N = relief(s.N, eye, c.height + 0.00006 * wv);
    s.roughness = clamp(c.rough - 0.16 * c.ink - 0.03 * wv, 0.55, 0.95);
    s.fine = 1.0 - 0.55 * valley;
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
    s.fine = (1.0 - 0.45 * fold) * (1.0 - 0.14 * rib);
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
    s.fine = smoothstep(0.0, 0.03, lp.z) * 0.4 + 0.6;
  } else if (zone == ${PZONE.SOLE}) {
    s.albedo = mix(vec3f(0.022, 0.023, 0.026), d.c1.rgb * 0.5, step(0.3, lp.y) * step(lp.y, 1.1) * 0.35); s.roughness = 0.80; s.fine = 0.9;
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
    s.albedo = vec3f(0.006); s.roughness = 0.85; s.fine = 0.4;
  } else {
    // the hood and the helmet's lining: knitted, nearly black
    s.albedo = vec3f(0.024, 0.025, 0.028) * (1.0 + 0.06 * wv); s.roughness = 0.92; s.fine = select(0.85, 0.5, zone == ${PZONE.PAD});
  }
  // The belted driver moves with this car. Runners still belong to the world.
  return packSurface(s, velocityFrom(in.cur, in.prev), select(-1, i32(in.drv), d.flags.x > 0.0));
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

class People {
  constructor(figure, count) {
    this.figure = figure;                       // (loadFigure: world/people/assets.js)
    this.count = count;
    this.visible = 0;
    this.meta = new Float32Array(count * META_FLOATS);
    this.curBones = new Float32Array(count * BONE_FLOATS);
    this.prevBones = new Float32Array(count * BONE_FLOATS);
    this.roots = new Float32Array(count * 3);
    this.fresh = new Uint8Array(count).fill(1);
    this.dist = new Float32Array(count);
    this.level = new Uint8Array(count);
    this.own = new Uint8Array(count);           // seen through this driver's own eyes
    this.dirty = true;
    this.metaDirty = true;
    this.dynamicShadow = true;
    this.batches = [];
    for (let i = 0; i < count; i++) {
      this.setStyle(i, [0.65, 0.10, 0.08], [0.90, 0.72, 0.14], [0.92, 0.92, 0.94], 0, 0, 0, 0, i);
    }
  }

  async init() {
    const { vertices, indices, ...ranges } = this.figure;
    this.mesh = {
      ...ranges,
      vb: buffer('driver-vb', vertices, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE),
      ib: buffer('driver-ib', indices, GPUBufferUsage.INDEX),
    };
    const coverOk = gpu.features.has('indirect-first-instance');
    if (coverOk) {
      const { levels, data } = driverClusters(this.figure);
      this.clusters = levels;
      this.cib = buffer('people-clusters', data, GPUBufferUsage.STORAGE);
    }
    this.figure = null;
    this.badges = await createBadges();
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    this.metaBuf = buffer('people-meta', this.meta.byteLength, S);
    this.curBoneBuf = buffer('people-bones-cur', this.curBones.byteLength, S);
    this.prevBoneBuf = buffer('people-bones-prev', this.prevBones.byteLength, S);

    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    const bgl = bindLayout({
      label: 'people-data',
      entries: [
        { binding: 0, visibility: VF, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: {} },
      ],
    });
    this.bindGroup = layoutGroup(bgl, [this.metaBuf, this.curBoneBuf, this.prevBoneBuf, this.badges], 'people-data');
    const layout = pipelineLayout(frameBindGroupLayout(), bgl);
    const module = shader('people', DRIVER_WGSL);
    [this.pipeG, this.pipeS, this.coverPipe] = await Promise.all([
      gbufferPipeline('people-gbuffer', layout, module, { buffers: DRIVER_LAYOUT }),
      renderPipeline({
        label: 'people-shadow', layout,
        vertex: { module, entryPoint: 'vs_shadow', buffers: DRIVER_LAYOUT },
        primitive: shadowPrimitive(),
        depthStencil: depthShadow(),
      }),
      coverOk ? computePassPipeline('people-cover', COVER_WGSL, 'coverVerts') : null,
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
    // Blend bones around the driver's root. Narrow the translations to f32
    // only after removing the kilometre-scale world coordinates.
    const current = this.curBones.subarray(bo, bo + BONE_FLOATS);
    if (!this.fresh[i]) this.prevBones.set(current, bo);
    current.set(pose.bones);
    for (let j = 3; j < FLEX_AT; j += 12) {
      current[j] = pose.bones[j] - pose.root[0];
      current[j + 4] = pose.bones[j + 4] - pose.root[1];
      current[j + 8] = pose.bones[j + 8] - pose.root[2];
    }
    current.set(pose.root, ROOT_ROW * 4);
    if (this.fresh[i]) this.prevBones.set(current, bo);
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

  // The main view and the two nearest sun cascades share an index buffer.
  // Each mirror runs after them and can reuse the full buffer on its own.
  _select(view, v, first, limit, mirrorPx) {
    const b = this.batches[v] ??= { direct: [], data: new Uint32Array(this.count * WORDS) };
    b.direct.length = b.groups = b.count = 0;
    const { planes, planeCount, pos } = view;
    const arg = b.data;
    for (let i = 0; i < this.visible; i++) {
      if (this.meta[i * META_FLOATS + 13] < 0.5 || (mirrorPx && this.own[i])) continue;
      const x = this.roots[i * 3], y = this.roots[i * 3 + 1] + 0.85, z = this.roots[i * 3 + 2];
      if (!sphereInFrustum(planes, planeCount, x, y, z, 1.45)) continue;
      const d = mirrorPx ? Math.hypot(x - pos[0], y - pos[1], z - pos[2]) : this.dist[i];
      if (d > MAX_DIST) continue;
      const level = mirrorPx ? +(mirrorPx * 1.8 > DISTANT_PIXELS * d) : this.level[i];
      const span = this.clusters?.[level];
      if (!span || first + span.n > limit || (!v && this.own[i])) {
        b.direct.push(i, level);
        continue;
      }
      // One contiguous dispatch. The last two fields convert the workgroup
      // index to the cluster's number and mark where the next driver starts.
      const o = b.count++ * WORDS;
      arg[o + 1] = 1;
      arg[o + 2] = first;
      arg[o + 4] = i;
      arg[o + 5] = span.start - b.groups;
      arg[o + 6] = b.groups += span.end - span.start;
      first += span.n;
    }
    return first;
  }

  cover(enc, view, v) {
    const b = this.batches[v];
    if (!b?.count || !this.visible) return;
    b.args ??= buffer('people-draw', b.data.byteLength, GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    if (b.ib !== this.ib || b.ubo !== view.ubo) {
      b.ib = this.ib;
      b.ubo = view.ubo;
      b.group = bindGroup(this.coverPipe, 0, [view.ubo, this.mesh.vb, this.cib, this.metaBuf, this.curBoneBuf, b.ib, b.args], 'people-cover');
    }
    gpu.device.queue.writeBuffer(b.args, 0, b.data, 0, b.count * WORDS);
    const pass = enc.beginComputePass({ label: 'people-cover' });
    pass.setPipeline(this.coverPipe);
    pass.setBindGroup(0, b.group);
    pass.dispatchWorkgroups(b.groups);
    pass.end();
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
    // Keep the same silhouette in the main view and its shadows.
    const [cx, cy, cz] = view.pos, focal = view.height * 0.5 * Math.abs(view.proj[5]);
    for (let i = 0; i < n; i++) {
      this.dist[i] = Math.hypot(this.roots[i * 3] - cx, this.roots[i * 3 + 1] + 0.85 - cy, this.roots[i * 3 + 2] - cz);
      const tall = focal * 1.8 / Math.max(this.dist[i], 0.01);
      this.level[i] = this.own[i] || tall > NEAR_PIXELS ? 2 : tall > DISTANT_PIXELS ? 1 : 0;
    }
    const sun = renderer.shadows.views, cascades = view.data[V.sunDir + 3] ? Math.min(2, sun.length) : 0;
    const limit = enc ? MAX_INDICES : 0;
    let end = this._select(view, 0, 0, limit);
    for (let k = 0; k < cascades; k++) end = this._select(sun[k], k + 1, end, limit);
    if (!end) return;
    if (!this.ib || this.ib.size < end * 4) {
      this.ib?.destroy();
      const bytes = Math.min(MAX_INDICES * 4, 2 ** Math.ceil(Math.log2(end * 4)));
      this.ib = buffer('people-visible', bytes, GPUBufferUsage.INDEX | GPUBufferUsage.STORAGE);
    }
    this.cover(enc, view, 0);
    for (let k = 0; k < cascades; k++) this.cover(enc, sun[k], k + 1);
  }

  cullView(view, v, px) {
    this._select(view, v, 0, this.ib ? this.ib.size / 4 : 0, px);
  }

  draw(pass, kind, v = 0) {
    const b = this.batches[v], mesh = this.mesh;
    if (!this.visible || !b || (!b.direct.length && !b.count)) return;
    pass.setPipeline(kind === 'shadow' ? this.pipeS : this.pipeG);
    pass.setBindGroup(1, this.bindGroup);
    pass.setVertexBuffer(0, mesh.vb);
    if (b.direct.length) pass.setIndexBuffer(mesh.ib, 'uint32');
    for (let k = 0; k < b.direct.length; k += 2) {
      const i = b.direct[k], l = b.direct[k + 1];
      const bare = this.meta[i * META_FLOATS + 12] > 0 ? 0 : l === 2 ? mesh.belts : l ? mesh.farBelts : mesh.distantBelts;
      const first = l === 2 ? 0 : l ? mesh.near : mesh.near + mesh.far;
      const count = l === 2 ? (!v && this.own[i] ? mesh.own : mesh.near) : l ? mesh.far : mesh.distant;
      pass.drawIndexed(count - bare, 1, first + bare, 0, i);
    }
    if (!b.count) return;
    pass.setIndexBuffer(this.ib, 'uint32');
    for (let k = 0; k < b.count; k++) pass.drawIndexedIndirect(b.args, k * WORDS * 4);
  }
}

export { People, driverClusters };
