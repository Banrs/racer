// Skinned driver & helmet renderer: draws up to 20 racing drivers (MakeHuman CC0 FIA 8856-2018 suit/gloves/boots +
// VTX F1 helmet) for the Le Mans start sprint, cockpit entry, and live driving in both LMH and F1 cockpits.
import { gpu, shader, renderPipeline, buffer, computePassPipeline, bindGroup } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_GBUFFER, WGSL_FRAME_BINDINGS, frameBindGroupLayout, gbufferTargets, DEPTH_MAIN, depthShadow, shadowPrimitive, MODEL } from './common.js';
import { PZONE } from '../world/people/assets.js';
import { BONE_COUNT, BONE } from '../world/people/rig.js';
import { sphereInFrustum, clamp } from '../core/math.js';

const META_FLOATS = 16;             // 4 vec4f per driver: c0 (primary, suitPat), c1 (accent, helmPat), c2 (helmCol, build), flags
const BONE_FLOATS = BONE_COUNT * 12; // 22 x 3x4 row-major skinning matrices per driver
const HELMET_FLOATS = 12;            // 3x4 row-major rigid world transform per helmet
const BODY_MAX_DIST = 165;
const HELMET_MAX_DIST = 145;
const COVER_SLOTS = 20, COVER_GROUP = 64;

// Single-sample pixel-centre coverage filter for skinned bodies and rigid helmets (same conservative
// test as render/coverage.js for car shells): only triangles whose projected bounds can touch a pixel
// centre are compacted into the per-driver indirect list.
const coverWgsl = (body) => /* wgsl */`
${WGSL_VIEW}
struct CoverU { drivers: array<u32, ${COVER_SLOTS}>, maxIdx: u32, count: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> vb: array<${body ? 'vec4u' : 'u32'}>;

@group(0) @binding(2) var<storage, read> source: array<u32>;
${body ? `@group(0) @binding(3) var<storage, read> drivers: array<vec4f>;
@group(0) @binding(4) var<storage, read> bones: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> dest: array<u32>;
@group(0) @binding(6) var<storage, read_write> args: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> cu: CoverU;` : `@group(0) @binding(3) var<storage, read> mats: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> dest: array<u32>;
@group(0) @binding(5) var<storage, read_write> args: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> cu: CoverU;`}
fn keeps(a: vec4f, b: vec4f, c: vec4f) -> bool {
  let near = view.camRight.w;
  if (max(a.w, max(b.w, c.w)) < near - 0.002) { return false; }
  if (min(a.w, min(b.w, c.w)) < near) { return true; }
  let x = a.xy / a.w; let y = b.xy / b.w; let z = c.xy / c.w;
  let scale = 0.5 * view.size.xy;
  let lo = (min(x, min(y, z)) + 1.0) * scale;
  let hi = (max(x, max(y, z)) + 1.0) * scale;
  let first = max(ceil(lo - 0.54), vec2f(0.0));
  let last = min(floor(hi - 0.46), view.size.xy - 1.0);
  if (any(first > last)) { return false; }
  let mid = (first + last + 1.0) * 0.5;
  let halfBox = (last - first) * 0.5 + 0.03;
  let u = (x + 1.0) * scale - mid;
  let v = (y + 1.0) * scale - mid;
  let w = (z + 1.0) * scale - mid;
  let xs = vec3f(u.x, v.x, w.x);
  let ys = vec3f(u.y, v.y, w.y);
  let edge = xs * ys.yzx - ys * xs.yzx;
  let pad = abs(ys - ys.yzx) * halfBox.x + abs(xs - xs.yzx) * halfBox.y;
  return all(edge >= -pad) || all(edge <= pad);
}
${body ? `
fn srcIdx(j: u32) -> u32 { let w = source[j >> 1u]; return (w >> ((j & 1u) << 4u)) & 0xffffu; }
struct BV { p: vec3f, d: vec3f, j: vec4u, w: vec4f }
fn loadV(v: u32) -> BV {
  let o = v * 2u;
  let a = vb[o]; let b = vb[o + 1u];
  let p = vec3f(bitcast<f32>(a.x), bitcast<f32>(a.y), bitcast<f32>(a.z));
  let d = vec3f(bitcast<f32>(a.w), bitcast<f32>(b.x), bitcast<f32>(b.y));
  let jw = b.z; let ww = b.w;
  let j = vec4u(jw & 255u, (jw >> 8u) & 255u, (jw >> 16u) & 255u, (jw >> 24u) & 255u);
  let w = vec4f(f32(ww & 255u), f32((ww >> 8u) & 255u), f32((ww >> 16u) & 255u), f32((ww >> 24u) & 255u)) / 255.0;
  return BV(p, d, j, w);
}
fn skin(boneBase: u32, v: BV, build: f32) -> vec3f {
  let mp = v.p + v.d * build;
  var r = vec3f(0.0);
  for (var k = 0u; k < 4u; k++) {
    let wk = v.w[k];
    if (wk <= 0.0) { continue; }
    let o = boneBase + v.j[k] * 3u;
    let r0 = bones[o]; let r1 = bones[o + 1u]; let r2 = bones[o + 2u];
    r += wk * vec3f(dot(r0.xyz, mp) + r0.w, dot(r1.xyz, mp) + r1.w, dot(r2.xyz, mp) + r2.w);
  }
  return r;
}` : `
fn loadV(v: u32) -> vec3f { let o = v * 3u; return vec3f(bitcast<f32>(vb[o]), bitcast<f32>(vb[o + 1u]), bitcast<f32>(vb[o + 2u])); }
fn rigid(base: u32, p: vec3f) -> vec3f {
  let r0 = mats[base]; let r1 = mats[base + 1u]; let r2 = mats[base + 2u];
  return vec3f(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}`}
${body ? `
var<workgroup> wgCount: atomic<u32>;
var<workgroup> wgBase: u32;
@compute @workgroup_size(${COVER_GROUP}) fn coverVerts(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lid: u32) {
  let slot = gid.y;
  let j = gid.x * 3u;
  if (lid == 0u) { atomicStore(&wgCount, 0u); }
  workgroupBarrier();
  var keep = false;
  var off = 0u;
  var ia = 0u; var ib = 0u; var ic = 0u;
  if (slot < cu.count && j + 2u < cu.maxIdx) {
    ia = srcIdx(j); ib = srcIdx(j + 1u); ic = srcIdx(j + 2u);
    if (!(ia == ib || ib == ic || ia == ic)) {
      let driver = cu.drivers[slot];
      let build = drivers[driver * 4u + 2u].w;
      let boneBase = driver * ${BONE_COUNT * 3}u;
      let pa = view.viewProj * vec4f(skin(boneBase, loadV(ia), build), 1.0);
      let pb = view.viewProj * vec4f(skin(boneBase, loadV(ib), build), 1.0);
      let pc = view.viewProj * vec4f(skin(boneBase, loadV(ic), build), 1.0);
      keep = keeps(pa, pb, pc);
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
}` : `
@compute @workgroup_size(${COVER_GROUP}) fn coverVerts(@builtin(global_invocation_id) gid: vec3u) {
  let slot = gid.y;
  if (slot >= cu.count) { return; }
  let j = gid.x * 3u;
  if (j + 2u >= cu.maxIdx) { return; }
  let driver = cu.drivers[slot];
  let ia = source[j]; let ib = source[j + 1u]; let ic = source[j + 2u];
  if (ia == ib || ib == ic || ia == ic) { return; }
  let base = driver * 3u;
  let pa = view.viewProj * vec4f(rigid(base, loadV(ia)), 1.0);
  let pb = view.viewProj * vec4f(rigid(base, loadV(ib)), 1.0);
  let pc = view.viewProj * vec4f(rigid(base, loadV(ic)), 1.0);
  if (!keeps(pa, pb, pc)) { return; }
  let o = atomicAdd(&args[slot * 5u], 3u) + slot * cu.maxIdx;
  dest[o] = ia; dest[o + 1u] = ib; dest[o + 2u] = ic;
}`}`;

// The drivers' styles and switches (META_FLOATS each: setStyle, setPose), shared by the body and helmet shaders.
const WGSL_DRIVER_META = /* wgsl */`
struct DriverMeta {
  c0: vec4f,      // suit primary linear rgb, w = suit pattern id
  c1: vec4f,      // suit accent linear rgb, w = helmet pattern id
  c2: vec4f,      // helmet primary linear rgb, w = MakeHuman build morph (-1..1)
  flags: vec4f,   // x = hide head/collar in cockpit, y = body visible, z = helmet visible, w = seed
}
@group(1) @binding(0) var<storage, read> drivers: array<DriverMeta>;
`;

const BODY_WGSL = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_GBUFFER}
${WGSL_FRAME_BINDINGS}

${WGSL_DRIVER_META}
@group(1) @binding(1) var<storage, read> curBones: array<vec4f>;
@group(1) @binding(2) var<storage, read> prevBones: array<vec4f>;

struct VIn {
  @builtin(instance_index) inst: u32,
  @location(0) pos: vec3f,
  @location(1) normal: vec3f,
  @location(2) delta: vec3f,
  @location(3) joints: vec4u,
  @location(4) weights: vec4f,
  @location(5) vmeta: vec4f,   // x = zone/255, y = fold, z = cockpitHide, w = ao
}
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) local: vec3f,
  @location(1) normal: vec3f,
  @location(2) @interpolate(flat) zone: f32,
  @location(3) fold: f32,
  @location(4) cur: vec4f,
  @location(5) prev: vec4f,
  @location(6) @interpolate(flat) drv: u32,
  @location(7) ao: f32,
  @location(8) hide: f32,
}

fn skinPos(base: u32, j: vec4u, w: vec4f, p: vec3f, prev: bool) -> vec3f {
  var r = vec3f(0.0);
  for (var k = 0u; k < 4u; k++) {
    let wk = w[k];
    if (wk <= 0.0) { continue; }
    let o = base + j[k] * 3u;
    var r0: vec4f; var r1: vec4f; var r2: vec4f;
    if (prev) { r0 = prevBones[o]; r1 = prevBones[o + 1u]; r2 = prevBones[o + 2u]; }
    else { r0 = curBones[o]; r1 = curBones[o + 1u]; r2 = curBones[o + 2u]; }
    r += wk * vec3f(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
  }
  return r;
}

fn skinNrm(base: u32, j: vec4u, w: vec4f, n: vec3f) -> vec3f {
  var r = vec3f(0.0);
  for (var k = 0u; k < 4u; k++) {
    let wk = w[k];
    if (wk <= 0.0) { continue; }
    let o = base + j[k] * 3u;
    let r0 = curBones[o]; let r1 = curBones[o + 1u]; let r2 = curBones[o + 2u];
    r += wk * vec3f(dot(r0.xyz, n), dot(r1.xyz, n), dot(r2.xyz, n));
  }
  return r;
}

@vertex fn vs(v: VIn) -> VOut {
  var o: VOut;
  let d = drivers[v.inst];
  if (d.flags.y < 0.5) {
    o.pos = vec4f(2.0, 2.0, 0.0, 1.0);
    o.local = v.pos; o.normal = vec3f(0.0, 1.0, 0.0); o.zone = 0.0; o.fold = 0.0;
    o.cur = o.pos; o.prev = o.pos; o.drv = v.inst; o.ao = 1.0; o.hide = 1.0;
    return o;
  }
  let base = v.inst * ${BONE_COUNT * 3}u;
  let mp = v.pos + v.delta * d.c2.w;
  let wp = skinPos(base, v.joints, v.weights, mp, false);
  let pp = skinPos(base, v.joints, v.weights, mp, true);
  o.normal = skinNrm(base, v.joints, v.weights, v.normal);
  o.local = v.pos;
  o.zone = v.vmeta.x * 255.0;
  o.fold = v.vmeta.y;
  o.ao = v.vmeta.w;
  o.hide = select(0.0, v.vmeta.z, d.flags.x > 0.5);
  o.pos = view.viewProj * vec4f(wp, 1.0);
  o.cur = view.viewProjNJ * vec4f(wp, 1.0);
  o.prev = view.prevViewProjNJ * vec4f(pp, 1.0);
  o.drv = v.inst;
  return o;
}

@vertex fn vs_shadow(v: VIn) -> @builtin(position) vec4f {
  let d = drivers[v.inst];
  if (d.flags.y < 0.5) { return vec4f(2.0, 2.0, 0.0, 1.0); }
  let base = v.inst * ${BONE_COUNT * 3}u;
  let mp = v.pos + v.delta * d.c2.w;
  let wp = skinPos(base, v.joints, v.weights, mp, false);
  return view.viewProj * vec4f(wp, 1.0);
}
@fragment fn fs_shadow() {}

fn suitAccent(lp: vec3f, pat: i32) -> f32 {
  // Clean FIA motorsport suit striping (chest band, side panels, shoulder yoke) in rest coordinates
  let chestBand = smoothstep(1.27, 1.29, lp.y) * (1.0 - smoothstep(1.37, 1.39, lp.y));
  let sideStripe = smoothstep(0.11, 0.14, abs(lp.x)) * (1.0 - smoothstep(0.24, 0.27, abs(lp.x))) * smoothstep(0.42, 0.48, lp.y) * (1.0 - smoothstep(1.42, 1.46, lp.y));
  let yoke = smoothstep(1.39, 1.42, lp.y) * (1.0 - smoothstep(1.50, 1.53, lp.y));
  if (pat == 1) { return max(chestBand, sideStripe * 0.85); }
  if (pat == 2) { return max(yoke, sideStripe * 0.65); }
  if (pat == 3) { return chestBand; }
  return sideStripe * 0.75;
}

@fragment fn fs_gbuffer(in: VOut) -> GOut {
  if (in.hide > 0.05) { discard; }
  var s = surfaceDefault();
  let zone = i32(in.zone + 0.5);
  let d = drivers[in.drv];
  let lp = in.local;
  s.N = normalize(in.normal);
  // Filter the fabric at the projected weave period. All patterns and
  // seams stay in the bind pose, including when the hands cross over.
  let pixel = max(0.00008, max(length(dpdx(lp)), length(dpdy(lp))));
  let threads = 1.0 - smoothstep(0.00031, 0.00136, pixel);
  let wv = sin((lp.x + lp.y) * 2580.0) * sin((lp.z - lp.y) * 2020.0) * threads;
  let crease = 1.0 - 0.16 * in.fold;

  // The wrist midpoint, forearm and palm normal come from the driver's
  // two rest hand frames. Reflect both hands into the same pattern.
  let q = vec3f(abs(lp.x - 0.001905), lp.yz) - vec3f(0.517805, 1.09491, -0.13367);
  let along = dot(q, vec3f(0.427, -0.475, -0.770));
  let across = dot(q, vec3f(-0.514, 0.571, -0.640));
  let height = dot(q, vec3f(0.74859, 0.663, 0.00679));
  // Derive the tangent frame from the perspective-correct clip
  // position. Use eye-relative metres to retain sub-mm precision.
  let eye = view.camFwd.xyz * in.cur.w + view.camRight.xyz * (in.cur.x * view.misc.x)
          + view.camUp.xyz * (in.cur.y * view.misc.y);
  let frame = cotangentFrame(s.N, eye, vec2f(along, across));

  if (zone == ${PZONE.SUIT}) {
    let k = suitAccent(lp, i32(d.c0.w + 0.5));
    let col = mix(d.c0.rgb, d.c1.rgb, k * 0.88);
    s.albedo = col * (0.96 + 0.04 * wv) * crease;
    s.roughness = clamp(0.76 + 0.06 * in.fold - 0.03 * wv, 0.62, 0.92);
    s.metallic = 0.0;
    s.ao = in.ao * (1.0 - 0.12 * in.fold);
  } else if (zone == ${PZONE.TRIM}) {
    // FIA suit belt, epaulettes, collar piping, zip placket, boot ankle strap
    let isBoot = lp.y < 0.25;
    s.albedo = select(mix(d.c1.rgb, d.c0.rgb, 0.12), mix(vec3f(0.035, 0.036, 0.04), d.c1.rgb, 0.35), isBoot);
    s.roughness = select(0.64, 0.52, isBoot);
    s.metallic = 0.0;
    s.ao = in.ao;
  } else if (zone == ${PZONE.GLOVE}) {
    // The driver sees the thumb edge and the palm-facing return of
    // each cuff. Wrap the back panel over that edge in the rest frame.
    let backing = smoothstep(-0.024, 0.006, height + across * 0.94 + along * 0.135);
    let fold = sat(in.fold * 1.72);
    let suede = vec3f(0.027, 0.028, 0.032);
    let knit = mix(vec3f(0.053, 0.065, 0.082), d.c0.rgb, 0.52);
    let ink = mix(vec3f(0.186, 0.208, 0.231), d.c1.rgb, 0.58);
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
    s.ao = in.ao * (1.0 - 0.45 * fold) * (1.0 - 0.14 * rib);
  } else if (zone == ${PZONE.BOOT}) {
    // High-top FIA microfiber motorsport boot
    s.albedo = mix(vec3f(0.048, 0.050, 0.056), d.c0.rgb * 0.28 + vec3f(0.03), 0.22);
    s.roughness = 0.50;
    s.metallic = 0.02;
    s.ao = in.ao;
  } else if (zone == ${PZONE.SOLE}) {
    // Thin flat vulcanized motorsport rubber sole
    s.albedo = vec3f(0.022, 0.023, 0.026);
    s.roughness = 0.78;
    s.metallic = 0.0;
    s.ao = in.ao * 0.9;
  } else {
    // BALACLAVA: dark knitted fireproof Nomex hood
    s.albedo = vec3f(0.032, 0.034, 0.038) * (0.95 + 0.05 * wv);
    s.roughness = 0.88;
    s.metallic = 0.0;
    s.ao = in.ao * 0.92;
  }
  return packG(s, velocityFrom(in.cur, in.prev));
}
`;

const HELMET_WGSL = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_GBUFFER}
${WGSL_FRAME_BINDINGS}

${WGSL_DRIVER_META}
@group(1) @binding(3) var<storage, read> curHelmets: array<vec4f>;
@group(1) @binding(4) var<storage, read> prevHelmets: array<vec4f>;

struct VIn {
  @builtin(instance_index) inst: u32,
  @location(0) pos: vec3f,
  @location(1) normal: vec3f,
  @location(2) vmeta: vec4f,   // x = zone/255
}
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) local: vec3f,
  @location(1) normal: vec3f,
  @location(2) @interpolate(flat) zone: f32,
  @location(3) cur: vec4f,
  @location(4) prev: vec4f,
  @location(5) @interpolate(flat) drv: u32,
}

fn xf(base: u32, p: vec3f, prev: bool) -> vec3f {
  var r0: vec4f; var r1: vec4f; var r2: vec4f;
  if (prev) { r0 = prevHelmets[base]; r1 = prevHelmets[base + 1u]; r2 = prevHelmets[base + 2u]; }
  else { r0 = curHelmets[base]; r1 = curHelmets[base + 1u]; r2 = curHelmets[base + 2u]; }
  return vec3f(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}

@vertex fn vs(v: VIn) -> VOut {
  var o: VOut;
  let d = drivers[v.inst];
  if (d.flags.z < 0.5 || d.flags.x > 0.5) {
    o.pos = vec4f(2.0, 2.0, 0.0, 1.0);
    o.local = v.pos; o.normal = vec3f(0.0, 1.0, 0.0); o.zone = 5.0;
    o.cur = o.pos; o.prev = o.pos; o.drv = v.inst;
    return o;
  }
  let base = v.inst * 3u;
  let wp = xf(base, v.pos, false);
  let pp = xf(base, v.pos, true);
  let r0 = curHelmets[base]; let r1 = curHelmets[base + 1u]; let r2 = curHelmets[base + 2u];
  o.normal = vec3f(dot(r0.xyz, v.normal), dot(r1.xyz, v.normal), dot(r2.xyz, v.normal));
  o.local = v.pos;
  o.zone = v.vmeta.x * 255.0;
  o.pos = view.viewProj * vec4f(wp, 1.0);
  o.cur = view.viewProjNJ * vec4f(wp, 1.0);
  o.prev = view.prevViewProjNJ * vec4f(pp, 1.0);
  o.drv = v.inst;
  return o;
}

@vertex fn vs_shadow(v: VIn) -> @builtin(position) vec4f {
  let d = drivers[v.inst];
  if (d.flags.z < 0.5 || d.flags.x > 0.5) { return vec4f(2.0, 2.0, 0.0, 1.0); }
  let wp = xf(v.inst * 3u, v.pos, false);
  return view.viewProj * vec4f(wp, 1.0);
}
@fragment fn fs_shadow() {}

fn helmetStripe(lp: vec3f, pat: i32) -> f32 {
  // Crisp FIA helmet graphics: crown stripe, side sweep, chin accent
  let crown = 1.0 - smoothstep(0.022, 0.028, abs(lp.x));
  let sideSweep = smoothstep(-0.02, 0.0, lp.y - lp.z * 0.35 + 0.015) * (1.0 - smoothstep(0.025, 0.04, lp.y - lp.z * 0.35 + 0.015));
  let haloRing = smoothstep(0.055, 0.068, lp.y) * (1.0 - smoothstep(0.088, 0.10, lp.y));
  if (pat == 1) { return max(crown, sideSweep); }
  if (pat == 2) { return max(haloRing, crown * 0.85); }
  if (pat == 3) { return sideSweep; }
  if (pat == 4) { return max(haloRing, sideSweep * 0.8); }
  return crown;
}

@fragment fn fs_gbuffer(in: VOut) -> GOut {
  var s = surfaceDefault();
  let zone = i32(in.zone + 0.5);
  let d = drivers[in.drv];
  s.N = normalize(in.normal);
  s.ao = 1.0;

  if (zone == ${PZONE.SHELL}) {
    let k = helmetStripe(in.local, i32(d.c1.w + 0.5));
    s.albedo = mix(d.c2.rgb, d.c1.rgb, k);
    s.roughness = 0.32;
    s.metallic = 0.06;
    s.model = ${MODEL.CLEARCOAT}.0;
    s.param = 1.0;
  } else if (zone == ${PZONE.VISOR}) {
    // Dark tinted mirrored iridium visor
    s.albedo = vec3f(0.014, 0.024, 0.042);
    s.roughness = 0.06;
    s.metallic = 0.38;
    s.model = ${MODEL.CLEARCOAT}.0;
    s.param = 1.0;
  } else if (zone == ${PZONE.TRIM}) {
    // Rubber visor gasket, bottom rim trim, visor pivot screws
    s.albedo = vec3f(0.028, 0.030, 0.034);
    s.roughness = 0.52;
    s.metallic = 0.04;
  } else if (zone == ${PZONE.PAD}) {
    // Interior Nomex padding & neck roll
    s.albedo = vec3f(0.020, 0.021, 0.024);
    s.roughness = 0.92;
    s.metallic = 0.0;
  } else {
    // VENT: dark recessed air intakes
    s.albedo = vec3f(0.012, 0.012, 0.014);
    s.roughness = 0.65;
    s.metallic = 0.05;
  }
  return packG(s, velocityFrom(in.cur, in.prev));
}
`;

const BODY_LAYOUT = [{
  arrayStride: 48,
  attributes: [
    { shaderLocation: 0, offset: 0,  format: 'float32x3' },
    { shaderLocation: 1, offset: 12, format: 'float32x3' },
    { shaderLocation: 2, offset: 24, format: 'float32x3' },
    { shaderLocation: 3, offset: 36, format: 'uint8x4' },
    { shaderLocation: 4, offset: 40, format: 'unorm8x4' },
    { shaderLocation: 5, offset: 44, format: 'unorm8x4' },
  ],
}];

const HELMET_LAYOUT = [{
  arrayStride: 28,
  attributes: [
    { shaderLocation: 0, offset: 0,  format: 'float32x3' },
    { shaderLocation: 1, offset: 12, format: 'float32x3' },
    { shaderLocation: 2, offset: 24, format: 'unorm8x4' },
  ],
}];

function peopleVertexBuffer(label, data) {
  return buffer(label, data, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE);
}
function peopleIndexBuffer(label, indices, vertexCount) {
  const narrow = vertexCount <= 65536;
  const data = narrow ? new Uint16Array(indices) : indices;
  return {
    ib: buffer(label, data, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE),
    indexCount: indices.length, indexFormat: narrow ? 'uint16' : 'uint32',
  };
}

function uploadBodyMesh(body) {
  const n = body.zones.length;
  const ab = new ArrayBuffer(n * 48);
  const f32 = new Float32Array(ab), u8 = new Uint8Array(ab);
  const pos = body.positions, nrm = body.normals, del = body.buildDelta;
  const jnt = body.joints, wgt = body.weights, zon = body.zones, fld = body.fold;
  for (let i = 0; i < n; i++) {
    const fo = i * 12, bo = i * 48;
    const py = pos[i * 3 + 1];
    f32[fo] = pos[i * 3]; f32[fo + 1] = py; f32[fo + 2] = pos[i * 3 + 2];
    f32[fo + 3] = nrm[i * 3]; f32[fo + 4] = nrm[i * 3 + 1]; f32[fo + 5] = nrm[i * 3 + 2];
    f32[fo + 6] = del ? del[i * 3] : 0; f32[fo + 7] = del ? del[i * 3 + 1] : 0; f32[fo + 8] = del ? del[i * 3 + 2] : 0;
    let neckHeadW = 0;
    for (let k = 0; k < 4; k++) {
      const j = jnt[i * 4 + k], w = wgt[i * 4 + k];
      u8[bo + 36 + k] = j;
      u8[bo + 40 + k] = w;
      if (j === BONE.neck || j === BONE.head) neckHeadW += w;
    }
    // Tag head, neck, balaclava, and mandarin collar so cockpit cam hides them cleanly with zero view obstruction
    const cockpitHide = (zon[i] === PZONE.BALACLAVA || py > 1.465 || neckHeadW > 50) ? 255 : 0;
    u8[bo + 44] = zon[i];
    u8[bo + 45] = fld ? fld[i] : 0;
    u8[bo + 46] = cockpitHide;
    u8[bo + 47] = 255;
  }
  const u32 = new Uint32Array(ab);
  const packed = new Uint32Array(n * 8);
  for (let i = 0; i < n; i++) {
    const s = i * 12, d = i * 8;
    packed[d] = u32[s]; packed[d + 1] = u32[s + 1]; packed[d + 2] = u32[s + 2]; packed[d + 3] = u32[s + 6];
    packed[d + 4] = u32[s + 7]; packed[d + 5] = u32[s + 8]; packed[d + 6] = u32[s + 9]; packed[d + 7] = u32[s + 10];
  }
  return {
    vb: peopleVertexBuffer('driver-body-vb', ab),
    coverVb: buffer('driver-body-cover-vb', packed, GPUBufferUsage.STORAGE),
    ...peopleIndexBuffer('driver-body-ib', body.indices, n),
  };
}

function uploadHelmetMesh(helmet) {
  const n = helmet.zones.length;
  const ab = new ArrayBuffer(n * 28);
  const f32 = new Float32Array(ab), u8 = new Uint8Array(ab);
  const pos = helmet.positions, nrm = helmet.normals, zon = helmet.zones;
  for (let i = 0; i < n; i++) {
    const fo = i * 7, bo = i * 28;
    f32[fo] = pos[i * 3]; f32[fo + 1] = pos[i * 3 + 1]; f32[fo + 2] = pos[i * 3 + 2];
    f32[fo + 3] = nrm[i * 3]; f32[fo + 4] = nrm[i * 3 + 1]; f32[fo + 5] = nrm[i * 3 + 2];
    u8[bo + 24] = zon[i];
    u8[bo + 25] = 0; u8[bo + 26] = 0; u8[bo + 27] = 255;
  }
  const u32 = new Uint32Array(ab);
  const packed = new Uint32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const s = i * 7, d = i * 3;
    packed[d] = u32[s]; packed[d + 1] = u32[s + 1]; packed[d + 2] = u32[s + 2];
  }
  return {
    vb: peopleVertexBuffer('driver-helmet-vb', ab),
    coverVb: buffer('driver-helmet-cover-vb', packed, GPUBufferUsage.STORAGE),
    ...peopleIndexBuffer('driver-helmet-ib', helmet.indices, n),
  };
}

class People {
  constructor(bodyMesh, helmetMesh, count = 20) {
    this.bodyAsset = bodyMesh;
    this.helmetAsset = helmetMesh;
    this.count = count;
    this.visible = 0;
    this.meta = new Float32Array(count * META_FLOATS);
    this.curBones = new Float32Array(count * BONE_FLOATS);
    this.prevBones = new Float32Array(count * BONE_FLOATS);
    this.curHelmets = new Float32Array(count * HELMET_FLOATS);
    this.prevHelmets = new Float32Array(count * HELMET_FLOATS);
    this.roots = new Float32Array(count * 3);
    this.fresh = new Uint8Array(count).fill(1);
    this.dirty = true;
    this.metaDirty = true;
    this.skipMirror = true;
    this._views = [];
    this._cover = [];
    this.coverOk = false;
    this._cuScratch = new Uint32Array(24);
    this._argScratch = new Uint32Array(COVER_SLOTS * 5);
    for (let i = 0; i < count; i++) {
      this.setStyle(i, [0.65, 0.10, 0.08], [0.90, 0.72, 0.14], [0.92, 0.92, 0.94], 0, 0, 0, 0);
    }
  }

  async init() {
    const d = gpu.device;
    this.bodyMesh = uploadBodyMesh(this.bodyAsset);
    this.helmetMesh = uploadHelmetMesh(this.helmetAsset);
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    this.metaBuf = buffer('people-meta', this.meta.byteLength, S);
    this.curBoneBuf = buffer('people-bones-cur', this.curBones.byteLength, S);
    this.prevBoneBuf = buffer('people-bones-prev', this.prevBones.byteLength, S);
    this.curHelmBuf = buffer('people-helmets-cur', this.curHelmets.byteLength, S);
    this.prevHelmBuf = buffer('people-helmets-prev', this.prevHelmets.byteLength, S);

    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    const bgl = d.createBindGroupLayout({
      label: 'people-data',
      entries: [
        { binding: 0, visibility: VF, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.bindGroup = d.createBindGroup({
      label: 'people-data',
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: this.metaBuf } },
        { binding: 1, resource: { buffer: this.curBoneBuf } },
        { binding: 2, resource: { buffer: this.prevBoneBuf } },
        { binding: 3, resource: { buffer: this.curHelmBuf } },
        { binding: 4, resource: { buffer: this.prevHelmBuf } },
      ],
    });

    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameBindGroupLayout(), bgl] });
    const bodyMod = shader('people-body', BODY_WGSL);
    const helmMod = shader('people-helmet', HELMET_WGSL);
    const coverOk = gpu.features.has('indirect-first-instance');
    const [bG, bS, hG, hS, cB, cH] = await Promise.all([
      renderPipeline({
        label: 'people-body-gbuffer', layout,
        vertex: { module: bodyMod, entryPoint: 'vs', buffers: BODY_LAYOUT },
        fragment: { module: bodyMod, entryPoint: 'fs_gbuffer', targets: gbufferTargets() },
        primitive: { topology: 'triangle-list', cullMode: 'back' },
        depthStencil: DEPTH_MAIN,
      }),
      renderPipeline({
        label: 'people-body-shadow', layout,
        vertex: { module: bodyMod, entryPoint: 'vs_shadow', buffers: BODY_LAYOUT },
        fragment: { module: bodyMod, entryPoint: 'fs_shadow', targets: [] },
        primitive: shadowPrimitive(),
        depthStencil: depthShadow(),
      }),
      renderPipeline({
        label: 'people-helmet-gbuffer', layout,
        vertex: { module: helmMod, entryPoint: 'vs', buffers: HELMET_LAYOUT },
        fragment: { module: helmMod, entryPoint: 'fs_gbuffer', targets: gbufferTargets() },
        primitive: { topology: 'triangle-list', cullMode: 'back' },
        depthStencil: DEPTH_MAIN,
      }),
      renderPipeline({
        label: 'people-helmet-shadow', layout,
        vertex: { module: helmMod, entryPoint: 'vs_shadow', buffers: HELMET_LAYOUT },
        fragment: { module: helmMod, entryPoint: 'fs_shadow', targets: [] },
        primitive: shadowPrimitive(),
        depthStencil: depthShadow(),
      }),
      coverOk ? computePassPipeline('people-cover-body', coverWgsl(true), 'coverVerts') : null,
      coverOk ? computePassPipeline('people-cover-helm', coverWgsl(false), 'coverVerts') : null,
    ]);
    this.bodyPipeG = bG; this.bodyPipeS = bS;
    this.helmPipeG = hG; this.helmPipeS = hS;
    this.coverPipeBody = cB; this.coverPipeHelm = cH;
    this.coverOk = coverOk;
  }

  // Set per-driver team colours, helmet base colour, patterns, and MakeHuman CC0 build morph weight
  setStyle(i, primary, accent, helmetColor, suitPat, helmetPat, build, seed) {
    const o = i * META_FLOATS, m = this.meta;
    m[o]     = primary[0];     m[o + 1] = primary[1];     m[o + 2]  = primary[2];     m[o + 3]  = suitPat;
    m[o + 4] = accent[0];      m[o + 5] = accent[1];      m[o + 6]  = accent[2];      m[o + 7]  = helmetPat;
    m[o + 8] = helmetColor[0]; m[o + 9] = helmetColor[1]; m[o + 10] = helmetColor[2]; m[o + 11] = clamp(build, -1, 1);
    m[o + 15] = seed;
    this.metaDirty = true;
  }

  resetMotion(i) { this.fresh[i] = 1; }

  // Upload one driver's posed skinning palette + helmet matrix + visibility flags
  setPose(i, pose, bodyVisible, helmetVisible, cockpitHide) {
    const mo = i * META_FLOATS, bo = i * BONE_FLOATS, ho = i * HELMET_FLOATS;
    const m = this.meta;
    const ch = cockpitHide ? 1 : 0, bv = bodyVisible ? 1 : 0, hv = helmetVisible ? 1 : 0;
    if (m[mo + 12] !== ch || m[mo + 13] !== bv || m[mo + 14] !== hv) {
      m[mo + 12] = ch; m[mo + 13] = bv; m[mo + 14] = hv;
      this.metaDirty = true;
    }
    if (!bv && !hv) {
      this.fresh[i] = 1;
      return;
    }
    // On the first visible frame, the previous pose is the new pose. A hidden
    // driver can have travelled a long way since it last contributed a pixel.
    const fresh = this.fresh[i];
    this.prevBones.set(fresh ? pose.bones : this.curBones.subarray(bo, bo + BONE_FLOATS), bo);
    this.prevHelmets.set(fresh ? pose.helmet : this.curHelmets.subarray(ho, ho + HELMET_FLOATS), ho);
    this.curBones.set(pose.bones, bo);
    this.curHelmets.set(pose.helmet, ho);
    this.roots.set(pose.root, i * 3);
    this.fresh[i] = 0;
    this.dirty = true;
  }

  get dynamicShadow() { return true; }
  // Bounding spheres (x, y, z, r) of visible drawn figures for near cached shadow cascades only (people skip v > 2).
  shadowSpheres(out, cascade = 0) {
    if (cascade >= 2) return;
    for (let i = 0; i < this.visible; i++) {
      const mo = i * META_FLOATS;
      const bv = this.meta[mo + 13] > 0.5, hv = this.meta[mo + 14] > 0.5 && this.meta[mo + 12] < 0.5;
      if (bv || hv) out.push(this.roots[i * 3], this.roots[i * 3 + 1] + 0.85, this.roots[i * 3 + 2], 1.5);
    }
  }

  _coverState(v, part, views) {
    const cv = this._cover[v] ??= {};
    if (cv[part]) return cv[part];
    const body = part === 'body';
    const mesh = body ? this.bodyMesh : this.helmetMesh;
    const cap = Math.min(COVER_SLOTS, Math.max(1, this.count));
    const tag = `${part}-${v}`;
    const dest = buffer('people-cover-' + tag + '-ib', cap * mesh.indexCount * 4, GPUBufferUsage.INDEX | GPUBufferUsage.STORAGE);
    const args = buffer('people-cover-' + tag + '-args', cap * 20, GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const cu = buffer('people-cover-' + tag + '-u', 96, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const pipe = body ? this.coverPipeBody : this.coverPipeHelm;
    const res = body
      ? [views[v].ubo, mesh.coverVb, mesh.ib, this.metaBuf, this.curBoneBuf, dest, args, cu]
      : [views[v].ubo, mesh.coverVb, mesh.ib, this.curHelmBuf, dest, args, cu];
    const group = bindGroup(pipe, 0, res, 'people-cover-' + tag);
    return (cv[part] = { dest, args, cu, group, pipe, active: [], cap, maxIdx: mesh.indexCount });
  }

  _encodeCoverage(enc, views) {
    if (this._cover) for (const cv of this._cover) if (cv) for (const part of ['body', 'helm']) if (cv[part]) cv[part].active.length = 0;
    const arg = this._argScratch, cuD = this._cuScratch;
    let pass = null;
    for (let v = 0; v < 3 && v < views.length; v++) {
      for (const part of ['body', 'helm']) {
        const cand = (part === 'body' ? this.covBody : this.covHelm)[v];
        if (!cand || !cand.length) continue;
        const active = cand;
        if (active.length > COVER_SLOTS) continue;
        const st = this._coverState(v, part, views);
        for (let k = 0; k < active.length; k++) {
          const o = k * 5;
          arg[o] = 0; arg[o + 1] = 1; arg[o + 2] = k * st.maxIdx; arg[o + 3] = 0; arg[o + 4] = active[k];
        }
        gpu.device.queue.writeBuffer(st.args, 0, arg, 0, active.length * 5);
        cuD.fill(0, 0, 24);
        for (let k = 0; k < active.length; k++) cuD[k] = active[k];
        cuD[20] = st.maxIdx; cuD[21] = active.length;
        gpu.device.queue.writeBuffer(st.cu, 0, cuD, 0, 24);
        st.active = active.slice();
        if (!pass) pass = enc.beginComputePass({ label: 'people-cover' });
        pass.setPipeline(st.pipe);
        pass.setBindGroup(0, st.group);
        pass.dispatchWorkgroups(Math.ceil(st.maxIdx / (3 * COVER_GROUP)), active.length);
      }
    }
    pass?.end();
  }

  prepare(renderer, view, enc) {
    const n = this.visible;
    if (!n || !this.bodyMesh) return;
    const q = gpu.device.queue;
    if (this.metaDirty) { q.writeBuffer(this.metaBuf, 0, this.meta, 0, n * META_FLOATS); this.metaDirty = false; }
    if (this.dirty) {
      q.writeBuffer(this.curBoneBuf, 0, this.curBones, 0, n * BONE_FLOATS);
      q.writeBuffer(this.prevBoneBuf, 0, this.prevBones, 0, n * BONE_FLOATS);
      q.writeBuffer(this.curHelmBuf, 0, this.curHelmets, 0, n * HELMET_FLOATS);
      q.writeBuffer(this.prevHelmBuf, 0, this.prevHelmets, 0, n * HELMET_FLOATS);
      this.dirty = false;
    }
    // Frustum + distance culling per view (main + shadow cascades)
    const svs = renderer.shadows.views, views = this._views;
    views.length = 1 + svs.length;
    views[0] = view;
    for (let k = 0; k < svs.length; k++) views[1 + k] = svs[k];
    if (!this.runsBody) {
      this.runsBody = views.map(() => []);
      this.runsHelm = views.map(() => []);
      this.covBody = views.map(() => []);
      this.covHelm = views.map(() => []);
    }
    const cx = view.pos[0], cy = view.pos[1], cz = view.pos[2];
    const H = this.curHelmets;
    for (let v = 0; v < views.length; v++) {
      const V = views[v], pl = V.planes, pc = V.planeCount;
      const rb = this.runsBody[v], rh = this.runsHelm[v];
      const cb = this.covBody[v], ch = this.covHelm[v];
      rb.length = 0; rh.length = 0; cb.length = 0; ch.length = 0;
      // Skip distant shadow cascades (> cascade 1) to save shadow pass bandwidth
      if (v > 2) continue;
      // Coverage filtering pays most on small figures; large close-ups stay on their ordinary instanced run.
      const focal = V.height * 0.5 * Math.abs(V.proj[5]);
      for (let i = 0; i < this.visible; i++) {
        const mo = i * META_FLOATS;
        const bv = this.meta[mo + 13] > 0.5, hv = this.meta[mo + 14] > 0.5 && this.meta[mo + 12] < 0.5;
        if (!bv && !hv) continue;
        const rx = this.roots[i * 3], ry = this.roots[i * 3 + 1] + 0.85, rz = this.roots[i * 3 + 2];
        const dx = rx - cx, dy = ry - cy, dz = rz - cz;
        const dist = Math.hypot(dx, dy, dz);
        if (dist > BODY_MAX_DIST) continue;
        if (!sphereInFrustum(pl, pc, rx, ry, rz, 1.45)) continue;
        if (bv) {
          const rpx = focal * 1.1 * (v === 0 ? 1 / Math.max(dist, 0.01) : 1);
          if (this.coverOk && rpx <= 140) cb.push(i);
          else { const L = rb.length; if (L && rb[L - 2] + rb[L - 1] === i) rb[L - 1]++; else rb.push(i, 1); }
        }
        if (hv && dist <= HELMET_MAX_DIST) {
          const ho = i * HELMET_FLOATS;
          const hdx = H[ho + 3] - cx, hdy = H[ho + 7] - cy, hdz = H[ho + 11] - cz;
          const hd = v === 0 ? Math.hypot(hdx, hdy, hdz) : 1;
          const rpx = focal * 0.21 * (v === 0 ? 1 / Math.max(hd, 0.01) : 1);
          if (this.coverOk && rpx <= 84) ch.push(i);
          else { const L = rh.length; if (L && rh[L - 2] + rh[L - 1] === i) rh[L - 1]++; else rh.push(i, 1); }
        }
      }
    }
    if (enc && this.coverOk) this._encodeCoverage(enc, views);
  }

  draw(pass, kind, viewIndex = 0) {
    if (!this.visible || !this.bodyMesh || !this.runsBody) return;
    const rb = this.runsBody[viewIndex], rh = this.runsHelm[viewIndex];
    const shadow = kind === 'shadow';
    const cv = this._cover?.[viewIndex];
    const bState = cv?.body, hState = cv?.helm;
    if (rb && rb.length) {
      pass.setPipeline(shadow ? this.bodyPipeS : this.bodyPipeG);
      pass.setBindGroup(1, this.bindGroup);
      pass.setVertexBuffer(0, this.bodyMesh.vb);
      pass.setIndexBuffer(this.bodyMesh.ib, this.bodyMesh.indexFormat);
      for (let r = 0; r < rb.length; r += 2) {
        pass.drawIndexed(this.bodyMesh.indexCount, rb[r + 1], 0, 0, rb[r]);
      }
    }
    if (bState && bState.active.length) {
      pass.setPipeline(shadow ? this.bodyPipeS : this.bodyPipeG);
      pass.setBindGroup(1, this.bindGroup);
      pass.setVertexBuffer(0, this.bodyMesh.vb);
      pass.setIndexBuffer(bState.dest, 'uint32');
      for (let k = 0; k < bState.active.length; k++) pass.drawIndexedIndirect(bState.args, k * 20);
    }
    if (rh && rh.length) {
      pass.setPipeline(shadow ? this.helmPipeS : this.helmPipeG);
      pass.setBindGroup(1, this.bindGroup);
      pass.setVertexBuffer(0, this.helmetMesh.vb);
      pass.setIndexBuffer(this.helmetMesh.ib, this.helmetMesh.indexFormat);
      for (let r = 0; r < rh.length; r += 2) {
        pass.drawIndexed(this.helmetMesh.indexCount, rh[r + 1], 0, 0, rh[r]);
      }
    }
    if (hState && hState.active.length) {
      pass.setPipeline(shadow ? this.helmPipeS : this.helmPipeG);
      pass.setBindGroup(1, this.bindGroup);
      pass.setVertexBuffer(0, this.helmetMesh.vb);
      pass.setIndexBuffer(hState.dest, 'uint32');
      for (let k = 0; k < hState.active.length; k++) pass.drawIndexedIndirect(hState.args, k * 20);
    }
  }
}

export { People };
