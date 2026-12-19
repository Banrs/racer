// Skinned driver & helmet renderer: draws up to 20 racing drivers (MakeHuman CC0 FIA 8856-2018 suit/gloves/boots +
// VTX F1 helmet) for the Le Mans start sprint, cockpit entry, and live driving in both LMH and F1 cockpits.
import { gpu, shader, renderPipeline, buffer, vertexBuffer } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_GBUFFER, WGSL_FRAME_BINDINGS, frameBindGroupLayout, gbufferTargets, DEPTH_MAIN, depthShadow, shadowPrimitive, MODEL, uploadIndices } from './common.js';
import { PZONE } from '../world/people/assets.js';
import { BONE_COUNT, BONE } from '../world/people/rig.js';
import { sphereInFrustum, clamp } from '../core/math.js';

const META_FLOATS = 16;             // 4 vec4f per driver: c0 (primary, suitPat), c1 (accent, helmPat), c2 (helmCol, build), flags
const BONE_FLOATS = BONE_COUNT * 12; // 22 x 3x4 row-major skinning matrices per driver
const HELMET_FLOATS = 12;            // 3x4 row-major rigid world transform per helmet
const BODY_MAX_DIST = 165;
const HELMET_MAX_DIST = 145;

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
    // The wrist midpoint, forearm and palm normal come from the driver's
    // two rest hand frames. Reflect both hands into the same pattern.
    let q = vec3f(abs(lp.x - 0.001905), lp.yz) - vec3f(0.517805, 1.09491, -0.13367);
    let along = dot(q, vec3f(0.427, -0.475, -0.770));
    let across = dot(q, vec3f(-0.514, 0.571, -0.640));
    let height = dot(q, vec3f(0.74859, 0.663, 0.00679));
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
    s.albedo = fabric * (1.0 + 0.17 * wv - 0.29 * rib) * (1.0 - 0.52 * fold);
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
  return { vb: vertexBuffer('driver-body-vb', ab), ...uploadIndices('driver-body-ib', body.indices, n) };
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
  return { vb: vertexBuffer('driver-helmet-vb', ab), ...uploadIndices('driver-helmet-ib', helmet.indices, n) };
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
    const [bG, bS, hG, hS] = await Promise.all([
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
    ]);
    this.bodyPipeG = bG; this.bodyPipeS = bS;
    this.helmPipeG = hG; this.helmPipeS = hS;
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

  prepare(renderer, view) {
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
    }
    const cx = view.pos[0], cy = view.pos[1], cz = view.pos[2];
    for (let v = 0; v < views.length; v++) {
      const V = views[v], pl = V.planes, pc = V.planeCount;
      const rb = this.runsBody[v], rh = this.runsHelm[v];
      rb.length = 0; rh.length = 0;
      // Skip distant shadow cascades (> cascade 1) to save shadow pass bandwidth
      if (v > 2) continue;
      for (let i = 0; i < this.visible; i++) {
        const mo = i * META_FLOATS;
        const bv = this.meta[mo + 13] > 0.5, hv = this.meta[mo + 14] > 0.5 && this.meta[mo + 12] < 0.5;
        if (!bv && !hv) continue;
        const rx = this.roots[i * 3], ry = this.roots[i * 3 + 1] + 0.85, rz = this.roots[i * 3 + 2];
        const dist = Math.hypot(rx - cx, ry - cy, rz - cz);
        if (dist > BODY_MAX_DIST) continue;
        if (!sphereInFrustum(pl, pc, rx, ry, rz, 1.45)) continue;
        if (bv) {
          const L = rb.length;
          if (L && rb[L - 2] + rb[L - 1] === i) rb[L - 1]++; else rb.push(i, 1);
        }
        if (hv && dist <= HELMET_MAX_DIST) {
          const L = rh.length;
          if (L && rh[L - 2] + rh[L - 1] === i) rh[L - 1]++; else rh.push(i, 1);
        }
      }
    }
  }

  draw(pass, kind, viewIndex = 0) {
    if (!this.visible || !this.bodyMesh || !this.runsBody) return;
    const rb = this.runsBody[viewIndex], rh = this.runsHelm[viewIndex];
    const shadow = kind === 'shadow';
    if (rb && rb.length) {
      pass.setPipeline(shadow ? this.bodyPipeS : this.bodyPipeG);
      pass.setBindGroup(1, this.bindGroup);
      pass.setVertexBuffer(0, this.bodyMesh.vb);
      pass.setIndexBuffer(this.bodyMesh.ib, this.bodyMesh.indexFormat);
      for (let r = 0; r < rb.length; r += 2) {
        pass.drawIndexed(this.bodyMesh.indexCount, rb[r + 1], 0, 0, rb[r]);
      }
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
  }
}

export { People };
