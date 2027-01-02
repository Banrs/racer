// Heitz (2018) visible-normal GGX rays traverse reversed-Z Hi-Z. Visible hits use last frame's lighting,
// preserved across automatic resizes. Misses can trace venue and car BVHs, wheels, trees, terrain and sky in
// WGSL (rtscene.js).
// Reproject by surface or direction, clamp history and filter rough tiles. Lacquer traces at full resolution,
// flakes use per-car maps (surroundings.js). Return premultiplied radiance and confidence, with the environment
// cube filling deficits.
import { depthLevels } from './fardepth.js';
import { bindings, tex2d, tex3d, depth2d, texCube, out16, uniform, read, shadowSlots, lightSlots } from './bindings.js';
import { gpu, unscoped, buffer, texture, uniformBuffer, storageBuffer, sampler, bindGroup, entryBindGroup, computePassPipeline, fullscreenPipeline, drawFullscreen, dispatch2D, clearTextures } from '../gpu/device.js';
import { WGSL_COMMON, WGSL_BRDF, WGSL_VIEW_RAY, WGSL_TEMPORAL, WGSL_BLUE_NOISE, lightTableView, MODEL, HDR_FORMAT, WGSL_SHARED } from './common.js';
import { WGSL_SHADOW_U, WGSL_SHADOW_TAP } from './shadows.js';
import { WGSL_ATMO, WGSL_DOME_UV, WGSL_SKY_RAD } from './atmosphere.js';
import { WGSL_FARFIELD, topOf } from './farfield.js';
import { WGSL_LIGHTS_DIFFUSE } from './lights.js';
import { wgslFog } from './lighting.js';
import { WGSL_VOL_U } from './volumetrics.js';
import { WGSL_CAR_MATERIAL, WGSL_CAR_PATTERN } from './cars.js';
import { MAX_CAR_OCC } from './carProfile.js';
import { WINGS, PANEL_REACH, PANEL_JOBS, LAMP_ZONES, WGSL_CAR_BOX, WGSL_RT_COMMON, WGSL_RT_TREES, WGSL_WORLD, rtTraceWgsl } from './rtscene.js';
import { WGSL_DDGI_U, WGSL_DDGI_FAST } from './ddgi.js';
import { tileBuffer, tileWriter, tileEntry } from './tiles.js';
import { WGSL_GI_OFFSET } from './gi.js';
import { Surroundings, RAYS, EYE } from './surroundings.js';
import { rearLampScale, tailLampCd } from './particles.js';
import { ZONE } from '../world/carslot.js';

// REACH: how far a world ray looks for the ground, cars and the venue (m).
const HIZ_LEVELS = 9, NEAR_ORIGIN = 256, REACH = 700;
// Per-frame broad phase, after the 12 header words: one CarBox per car, its world AABB (the mid-LOD body and its
// wheels) and one bounding sphere per wheel (centre xyz, radius^2), so wheel misses skip the instance fetch and frame.
// hi.w indexes the cars whose surroundings are traced this frame. lo.w
// counts the hinges to test separately (zero leaves the rest pose intact).
const CAR_WORDS = 24, BINS = 64, BINS_AT = 12 + MAX_CAR_OCC * CAR_WORDS;
const WING_AT = BINS_AT + BINS * 8, WING_WORDS = 12;

// The GPU only needs the inverse ray transform after the ray crosses a
// moving part's box. Compute that box, sin and cos once per car and frame.
function poseWings(u, at, wings, body, o, bounds) {
  let pose = 0;
  u.swept.set(bounds);
  for (let i = 0; i < wings.length; i++) {
    const { turns, pivot: [, y, z], bounds: box, root } = wings[i], p = at + WING_WORDS * i;
    u[p + 3] = root || 0;
    if (!root) continue;
    let angle = 0;
    for (const { channel, from, to } of turns) {
      const x = body[o + 32 + channel];
      const delta = Math.fround(from * (1 - x) + to * x);
      if (!delta) continue;
      angle += delta;
      // Zero means rest. Set a bit for each channel at its nonzero limit.
      // Between limits, sample directly instead of sharing a different pose.
      if ((!from || !to) && delta === Math.fround(from || to)) pose |= 1 << channel;
      else pose = -1;
    }
    const c = Math.cos(angle), s = Math.sin(angle);
    const dy = y * (1 - c) + s * z, dz = z * (1 - c) - s * y;
    u[p + 8] = c; u[p + 9] = s; u[p + 10] = dy; u[p + 11] = dz;
    const cy = (box[1] + box[4]) * 0.5, cz = (box[2] + box[5]) * 0.5;
    const ey = (box[4] - box[1]) * 0.5, ez = (box[5] - box[2]) * 0.5;
    const my = c * cy - s * cz + dy, mz = c * cz + s * cy + dz;
    const hy = Math.abs(c) * ey + Math.abs(s) * ez, hz = Math.abs(c) * ez + Math.abs(s) * ey;
    // Leave a tenth of a millimetre for the float transform.
    u[p] = box[0]; u[p + 1] = my - hy - 0.0001; u[p + 2] = mz - hz - 0.0001;
    u[p + 4] = box[3]; u[p + 5] = my + hy + 0.0001; u[p + 6] = mz + hz + 0.0001;
    for (let k = 0; k < 3; k++) {
      u.swept[k] = Math.min(u.swept[k], u[p + k]);
      u.swept[k + 3] = Math.max(u.swept[k + 3], u[p + k + 4]);
    }
  }
  u[at + 7] = pose;
  return pose !== 0;
}

// Sweep the car boxes on each axis. A segment [a,b] overlaps exactly
// the boxes starting before b AND ending after a, up to bin rounding.
// Clamp in both directions so even rays outside the grid are covered.
function indexBoxes(u, n, centre) {
  const masks = u.masks;
  masks.fill(0);
  for (let a = 0; a < 3; a++) {
    const scale = a === 1 ? 4 : 0.25, eye = centre[a];
    const bin = x => Math.min(BINS - 1, Math.max(0, Math.floor((x - eye) * scale + BINS / 2)));
    for (let i = 0; i < n; i++) {
      const j = 12 + i * CAR_WORDS + a;
      masks[8 * bin(u[j] - 0.0625) + a] |= 1 << i;
      masks[8 * bin(u[j + 4] + 0.0625) + a + 4] |= 1 << i;
    }
    for (let k = 8 + a; k < masks.length; k += 8) masks[k] |= masks[k - 8];
    for (let k = masks.length - 12 + a; k >= 0; k -= 8) masks[k] |= masks[k + 8];
  }
}
function packCars(u, C, modelBounds, centre, around) {
  const n = Math.min(C?.visible ?? 0, MAX_CAR_OCC);
  u[9] = centre ? 0 : (1 << n) - 1;
  if (!n) return 12;
  const B = C.body, W = C.wheels, MI = C.modelIndex, count = C.count;
  let end = 0;
  const stride = B.length / count, wstride = W ? W.length / (4 * count) : 0;
  for (let i = 0; i < n; i++) {
    const o = i * stride, bx = 12 + i * CAR_WORDS;
    const r = B[o + 25];
    if (centre) {
      // The eye inside a car's bounding sphere is the cockpit view: its traced rays start on that car, so they try
      // the cars before the land.
      const ex = centre[0] - (B[o + 3] + B[o + 1] * 0.55), ey = centre[1] - (B[o + 7] + B[o + 5] * 0.55), ez = centre[2] - (B[o + 11] + B[o + 9] * 0.55);
      const d2 = ex * ex + ey * ey + ez * ez;
      if (d2 <= r * r) u[10] = 1;
      // The outer bins saturate. Keep a tighter cap for nearby ray origins.
      if (d2 <= (NEAR_ORIGIN + REACH + Math.abs(r) + 1.3) ** 2) u[9] |= 1 << i;
    }
    const model = MI?.[i], wings = C.blas?.wings?.[model];
    let mb = modelBounds?.[model];
    u[bx + 3] = 0;
    if (!mb) continue;
    if (wings?.length) {
      const at = WING_AT + i * WINGS * WING_WORDS;
      if (poseWings(u, at, wings, B, o, mb)) {
        mb = u.swept;
        u[bx + 3] = wings.length;
        end = at + wings.length * WING_WORDS;
      }
    }
    const r00 = B[o], r01 = B[o + 1], r02 = B[o + 2], tx = B[o + 3];
    const r10 = B[o + 4], r11 = B[o + 5], r12 = B[o + 6], ty = B[o + 7];
    const r20 = B[o + 8], r21 = B[o + 9], r22 = B[o + 10], tz = B[o + 11];
    const cx = (mb[0] + mb[3]) * 0.5, cy = (mb[1] + mb[4]) * 0.5, cz = (mb[2] + mb[5]) * 0.5;
    const hx = (mb[3] - mb[0]) * 0.5, hy = (mb[4] - mb[1]) * 0.5, hz = (mb[5] - mb[2]) * 0.5;
    const px = r00 * cx + r01 * cy + r02 * cz + tx;
    const py = r10 * cx + r11 * cy + r12 * cz + ty;
    const pz = r20 * cx + r21 * cy + r22 * cz + tz;
    const ex = Math.abs(r00) * hx + Math.abs(r01) * hy + Math.abs(r02) * hz;
    const ey = Math.abs(r10) * hx + Math.abs(r11) * hy + Math.abs(r12) * hz;
    const ez = Math.abs(r20) * hx + Math.abs(r21) * hy + Math.abs(r22) * hz;
    let x0 = px - ex, y0 = py - ey, z0 = pz - ez, x1 = px + ex, y1 = py + ey, z1 = pz + ez;
    for (let k = 0; k < 4 && wstride >= 48; k++) {
      const wo = ((k >> 1) * count + i) * 2 * wstride + (k & 1) * wstride;
      const cwx = W[wo + 3], cwy = W[wo + 7], cwz = W[wo + 11];
      const R = W[wo + 24], Wd = W[wo + 25], rr = Math.sqrt(R * R + Wd * Wd) + 0.04;
      const wi = bx + 8 + k * 4;
      u[wi] = cwx; u[wi + 1] = cwy; u[wi + 2] = cwz; u[wi + 3] = rr * rr;
      if (cwx - rr < x0) x0 = cwx - rr; if (cwy - rr < y0) y0 = cwy - rr; if (cwz - rr < z0) z0 = cwz - rr;
      if (cwx + rr > x1) x1 = cwx + rr; if (cwy + rr > y1) y1 = cwy + rr; if (cwz + rr > z1) z1 = cwz + rr;
    }
    const m = 0.05;
    u[bx] = x0 - m; u[bx + 1] = y0 - m; u[bx + 2] = z0 - m;
    u[bx + 4] = x1 + m; u[bx + 5] = y1 + m; u[bx + 6] = z1 + m;
  }
  if (n > 2) {
    if (centre) indexBoxes(u, n, centre);
    else u.masks.fill(u[9]);
  }
  for (let k = 0; k < around.length; k++) u[19 + CAR_WORDS * k] = around[k];
  return end || (n > 2 ? WING_AT : 12 + n * CAR_WORDS);
}

// Reuse the AO and occlusion downsampler on 8-aligned grids with direct Z.
const GATHER_Z = /* wgsl */`
@group(0) @binding(0) var src: texture_depth_2d;
@group(0) @binding(1) var point: sampler;
fn depthAt(p: vec2u) -> f32 {
  let z = textureGather(src, point, vec2f(2u * p + 1u) / vec2f(textureDimensions(src)));
  return reduce(z.x, z.y, z.z, z.w);
}`;

// Fold odd edges into each mip's last cell. Read level zero from depth if a texture slot is free, otherwise
// copy it in the first reduction.
const hizCode = (first, copy = false) => /* wgsl */`
@group(0) @binding(0) var src: ${first ? 'texture_depth_2d' : 'texture_2d<f32>'};
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
${copy ? '@group(0) @binding(2) var exact: texture_storage_2d<r32float, write>;' : ''}
fn loadZ(p: vec2u) -> f32 {
  let z = textureLoad(src, p, 0)${first ? '' : '.r'};
  ${copy ? 'textureStore(exact, p, vec4f(z));' : ''}
  return z;
}
@compute @workgroup_size(16,16) fn down(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= textureDimensions(dst))) { return; }
  let p = id.xy * 2u;
  let end = textureDimensions(src) - 1u;
  let q = min(p + 1u, end);
  var z = max(max(loadZ(p), loadZ(vec2u(q.x,p.y))), max(loadZ(vec2u(p.x,q.y)), loadZ(q)));
  let extra = p + 2u == end;
  if (extra.x) { z = max(z, max(loadZ(vec2u(end.x,p.y)), loadZ(vec2u(end.x,q.y)))); }
  if (extra.y) { z = max(z, max(loadZ(vec2u(p.x,end.y)), loadZ(vec2u(q.x,end.y)))); }
  if (all(extra)) { z = max(z, loadZ(end)); }
  textureStore(dst, id.xy, vec4f(z));
}`;

const WGSL_SSR_U = /* wgsl */`
struct SsrU {
  p0: vec4f,     // x = max roughness traced, y = roughness where the fade starts, z = max iterations, w = thickness (m)
  p1: vec4f,     // x = temporal blend, y = 1: no history (the temporal pass starts again), z = top Hi-Z level,
                 // w = scene pixels per reflection pixel (1 or 2)
  p2: vec4f,     // x = roughness from which a 2 x 2 quad shares one ray (0: every pixel its own), y = this frame's
                 // pixel of the quad that traces it (0..3), z = lake water level (m)
  p3: vec4f,     // zw = broad-lobe pair threshold and parity (z = 0 disables), y = grazing roughness extension. x = 1: last frame's lit surfaces are lost (a camera cut): the rays take nothing from the screen
  p4: vec4f,     // tail, brake and rain lamp cd, then rows per ray batch
}
// The view ray (y component rayY) meets the lake before the surface at view depth z.
fn lakePixel(rayY: f32, z: f32) -> bool { return view.camPos.y > su.p2.z && rayY < -0.0005 && view.camPos.y + rayY * z < su.p2.z; }`;

// prevVel: test prevColor against its own motion vectors (one more sampled texture than WebGPU's base limit of 16)
const PREV_SAME = /* wgsl */`
fn prevSame(puv: vec2f, v: vec2f) -> bool {
  let ps = vec2i(textureDimensions(velPrevTex));
  let vp = textureLoad(velPrevTex, clamp(vec2i(puv * vec2f(ps)), vec2i(0), ps - 1), 0).xy * clamp(view.camFwd.w / max(view.prevDt.x, 1e-4), 0.25, 4.0);
  return prevVelSame(vp, v, view.size.xy);
}
`;
// One local scattering and extinction tap per segment avoids differencing opaque half floats. Phase follows the
// camera direction.
const FROXEL_SEGMENT = /* wgsl */`
fn froxelSegment(c: vec3f, p: vec3f, R: vec3f, L: f32) -> vec3f {
  let froxOn = view.misc.z > 0.01 || view.fog.x > 0.00008 || lightU.head2.y > 0.01 || vu.valley.x > 0.0 || lightU.head2.w > 0.0;
  if (vu.grid.w < 0.5 || L <= 0.12 || !froxOn) { return c; }
  // Eight intervals exponential in distance from the reflector. Even
  // a sky ray across the 600 m grid samples its first metre of spray.
  let k = 0.35;
  let ratio = exp(log(1.0 + min(L, vu.depth.y) / k) * 0.125);
  let origin = view.viewProjNJ * vec4f(p, 1.0);
  let step = view.viewProjNJ * vec4f(R, 0.0);
  var acc = vec3f(0.0); var T = 1.0; var t0 = 0.0;
  for (var i = 0; i < 8; i++) {
    let t1 = (t0 + k) * ratio - k;
    let q = origin + step * (0.5 * (t0 + t1));
    if (q.w <= vu.depth.x || q.w > vu.depth.y || T < 0.002) { break; }
    let ndc = q.xy / q.w;
    // Outside the view the local plume is unknown. Do not extrude the
    // last lit voxel on the edge of the screen to the horizon.
    let edge = max(abs(ndc.x), abs(ndc.y));
    if (edge >= 1.04) { break; }
    let uvw = vec3f(ndcToUv(ndc), log(q.w / vu.depth.x) / vu.depth.z);
    let m = textureSampleLevel(volTex, lin, uvw, 0.0);
    let ds = (t1 - t0) * (1.0 - smoothstep(0.97, 1.04, edge));
    let tr = exp(-m.a * ds);
    acc += T * m.rgb * select((1.0 - tr) / max(m.a, 1e-9), ds, m.a * ds < 1e-3);
    T *= tr; t0 = t1;
  }
  return max(vec3f(0.0), c * T + acc);
}`;
// One list per row batch. The first four words keep indirect XYZ and
// total rays for the frame. The other four hold the row, sealed count,
// producer count and padding. One 24-byte record per reflection pixel.
const RAY_BYTES = 24, HEADER = 32;
function rayRows(w, h) {
  const L = gpu.device.limits;
  const bytes = Math.min(48 << 20, L.maxStorageBufferBindingSize);
  const capacity = Math.min(Math.floor((bytes - HEADER) / RAY_BYTES), 64 * L.maxComputeWorkgroupsPerDimension);
  if (w * h <= capacity) return h;
  // Maximise space for the blade culler. Align to the larger quad tile.
  return Math.floor(capacity / (w * 16)) * 16;
}
const WGSL_QUEUE = /* wgsl */`
struct WorldRay {
  key: u32, z: f32, dir: u32, distFade: u32, rg: u32, bc: u32,
}
struct OutputQueue { groups: vec3u, total: u32, row: u32, emitted: u32, count: atomic<u32>, pad: u32, items: array<WorldRay> }
struct InputQueue { groups: vec3u, total: u32, row: u32, emitted: u32, count: u32, pad: u32, items: array<WorldRay> }
@group(0) @binding(12) var<storage, read_write> pending: OutputQueue;
@group(0) @binding(13) var<storage, read> rays: InputQueue;
var<private> nextRay: WorldRay;
var<private> missed: bool;
var<workgroup> bucket: atomic<u32>;
var<workgroup> baseRay: u32;

fn flushRays(lane: u32) {
  var slot = 0u;
  if (missed) { slot = atomicAdd(&bucket, 1u); }
  workgroupBarrier();
  if (lane == 0u) {
    let n = atomicExchange(&bucket, 0u);
    if (n > 0u) { baseRay = atomicAdd(&pending.count, n); }
  }
  workgroupBarrier();
  if (missed) {
    pending.items[baseRay + slot] = nextRay;
    missed = false;
  }
}

@compute @workgroup_size(1) fn rayDispatch() {
  let n = atomicExchange(&pending.count, 0u);
  pending.groups = vec3u((n + 63u) / 64u, 1u, 1u);
  pending.total += n;
  pending.emitted = n;
  pending.row += u32(su.p4.w);
}

@compute @workgroup_size(64) fn world(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= rays.emitted) { return; }
  let ray = rays.items[id.x];
  let t = vec2u(ray.key & 16383u, (ray.key >> 14u) & 16383u);
  let hitDyn = (ray.key & (1u << 28u)) != 0u;
  let lake = (ray.key & (1u << 29u)) != 0u;
  let pix = min(vec2i(t) * i32(su.p1.w), vec2i(view.size.xy) - 1);
  let nr = textureLoad(gNormal, pix, 0);
  let N = select(surfaceNormal(nr), vec3f(0.0, 1.0, 0.0), lake);
  let rough = select(max(nr.z, 0.04), 0.04, lake);
  let p = view.camPos.xyz + viewRay((vec2f(pix) + 0.5) / view.size.xy) * ray.z;
  worldCarFirst = ru.ext.z > 0.5 || (ray.key & (1u << 30u)) != 0u;
  let R = octDecode(unpack2x16snorm(ray.dir));
  let wc = traceWorld(p + N * (0.02 + ray.z * 0.002), R, false);
  let screen = vec4f(unpack2x16float(ray.rg), unpack2x16float(ray.bc));
  let df = unpack2x16float(ray.distFade);
  storeRay(t, p, R, rough, df.y, hitDyn, screen.rgb / view.preExp.x, screen.a, df.x, wc, 1.0 - screen.a);
}`;

const UNSEEN = `ownCar & ((carBlas[b].w & 0xffu) == ${ZONE.GLASS}u)`;
const CLEAR = [ZONE.GLASS, ...LAMP_ZONES].map((zone) => `((carBlas[b].w & 0xffu) == ${zone}u)`).join(' | ');
// The cache key packs the endpoint pose, triangle, subtriangle, glass mode and side.
// The odd multiplier permutes 32-bit keys. The high 18 bits index the table, the
// other 14 identify the exact patch. A collision may cost rays, never false lighting.
const PANEL_ACCESS = /* wgsl */`
struct PanelSlot { state: atomic<u32>, samples: u32 }
struct PanelJobs { count: atomic<u32>, jobs: array<vec2u, ${PANEL_JOBS}>, slots: array<PanelSlot> }
@group(1) @binding(27) var<storage, read_write> panels: PanelJobs;
fn panelHash(key: u32) -> u32 { return key * 2654435761u; }

// A miss returns -1 for direct sampling. Count visits before making a request so
// one-off glimpses in distant paint cost no extra traces. Keep live entries for
// at least 16 frames, staggering timestamp refreshes across the table.
fn cachedPanel(key: u32, car: u32, uv: vec2f) -> f32 {
  let h = panelHash(key);
  let i = h >> 14u;
  let v = atomicLoad(&panels.slots[i].state);
  let n = v & 15u;
  let same = (v >> 18u) == (h & 16383u);
  let now = ((u32(view.camUp.w) + i) >> 4u) & 16383u;
  let age = (now - (v >> 4u)) & 16383u;
  let stamp = (h << 18u) | (now << 4u);
  if (same && n == 9u) {
    if (age != 0u) { atomicCompareExchangeWeak(&panels.slots[i].state, v, stamp | 9u); }
    let a = unpack4x8unorm(panels.slots[i].samples);
    let w = vec3f(1.0 - uv.x - uv.y, uv);
    let centre = a.w - dot(a.xyz, vec3f(1.0 / 3.0));
    return sat(dot(w, a.xyz) + 0.35 * centre * (27.0 * w.x * w.y * w.z));
  }
  if (n == 8u || (!same && n != 0u && age < 2u) || atomicLoad(&panels.count) >= ${PANEL_JOBS}u) { return -1.0; }
  let visits = select(1u, n + 1u, same);
  if (atomicCompareExchangeWeak(&panels.slots[i].state, v, stamp | visits).exchanged && visits == 8u) {
    let j = atomicAdd(&panels.count, 1u);
    if (j < ${PANEL_JOBS}u) { panels.jobs[j] = vec2u(key, car); }
    else { atomicStore(&panels.slots[i].state, stamp | 7u); }
  }
  return -1.0;
}
// Only the raster-to-mesh ray needs a tolerance for LOD mismatch. Launch
// secondary rays 0.1 mm above the actual triangle and keep thin occluders.
struct PanelPoint { ro: vec3f, n: vec3f, face: vec3f }
fn panelPoint(key: u32, tb: u32, uv: vec2f, car: u32) -> PanelPoint {
  ownCar = (key & 2u) != 0u;
  let a = bodyData(tb + 1u); let b = bodyData(tb + 2u);
  let face = normalize(cross(a.xyz, b.xyz)) * select(-1.0, 1.0, (key & 1u) != 0u);
  let n = normalize(panelNormal(a, b, tb, uv, face) + face * 1e-5);
  let p = (a.xyz * uv.x + b.xyz * uv.y) + bodyData(tb).xyz;
  let w = wingTurn(car, tb);
  return PanelPoint(spinWing(p + face * 0.0001, w.xy) + vec3f(0.0, w.zw), spinWing(n, w.xy), spinWing(face, w.xy));
}
fn panelRay(pt: PanelPoint, rd: vec3f, car: u32) -> f32 {
  if (dot(rd, pt.face) <= 0.0) { return 0.0; }
  return smoothstep(0.0, ${PANEL_REACH}, traceCarBody(pt.ro, rd, ${PANEL_REACH}, u32(carInst[car].c0.x), car, 0.0).t);
}
fn panelAccess(ch: CarHit, ci: CarInst) -> f32 {
  let tri = u32(ch.part);
  let tb = u32(ru.head.y) + tri * 4u;
  let grid = bodyData(tb + 3u).w;
  let p = ch.uvSide.xy * grid;
  let x = min(floor(p.x), grid - 1.0);
  let y = min(floor(p.y), grid - 1.0 - x);
  let uv = p - vec2f(x, y);
  let flip = uv.x + uv.y > 1.0 && x + y < grid - 1.0;
  let key = (tri << 8u) + 8u * u32(y * 6.0 + x) + 4u * u32(flip) + 2u * u32(ci.rig0.z > 0.5) + u32(ch.uvSide.z > 0.0);
  let car = u32(ch.car);
  var pose = 0.0;
  if (ru.cars[car].lo.w > 0.0 && (carBlas[tb].w & 256u) != 0u) { pose = ru.wings[car * ${WINGS}u].hi.w; }
  if (pose >= 0.0) {
    let v = cachedPanel(key | (u32(pose) << 28u), car, select(uv, 1.0 - uv, flip));
    if (v >= 0.0) { return v; }
  }
  let pt = panelPoint(key, tb, ch.uvSide.xy, car);
  let onb = orthoBasis(pt.n);
  let side = vec2f(1.0, closeTurn) * 0.4545;
  var sum = 0.0;
  for (var k = 0; k < 2; k++) { sum += panelRay(pt, onb * vec3f(select(side, -side, k == 0), 0.766), car); }
  return 0.5 * sum;
}
// Cosine-weighted Fibonacci spirals at the centroid and towards each corner.
// The centroid correction vanishes on every edge. Only repeatable poses reach this pass.
var<workgroup> openness: array<f32, 64>;
@compute @workgroup_size(64) fn samplePanels(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) lane: u32) {
  let valid = g.x < atomicLoad(&panels.count);
  if (valid) {
    let job = panels.jobs[g.x];
    let tb = u32(ru.head.y) + ((job.x >> 8u) & 0xfffffu) * 4u;
    let cell = (job.x >> 3u) & 31u;
    let k = lane & 3u;
    let v = vec2f(f32(k == 1u), f32(k == 2u));
    let st = mix(vec2f(1.0 / 3.0), v, select(0.65, 0.0, k == 3u));
    let uv = (vec2f(f32(cell % 6u), f32(cell / 6u)) + select(st, 1.0 - st, (job.x & 4u) != 0u)) / bodyData(tb + 3u).w;
    let pt = panelPoint(job.x, tb, uv, job.y);
    let i = f32(lane >> 2u);
    let rd = sampleCosHemisphere(orthoBasis(pt.n), (i + 0.5) / 16.0, (i * 2.39996323 + f32(k) * 1.447) / TAU);
    openness[lane] = panelRay(pt, rd, job.y);
  }
  workgroupBarrier();
  if (valid && lane == 0u) {
    var sum = vec4f(0.0);
    for (var i = 0u; i < 64u; i += 4u) {
      sum += vec4f(openness[i], openness[i+1u], openness[i+2u], openness[i+3u]);
    }
    let slot = panelHash(panels.jobs[g.x].x) >> 14u;
    panels.slots[slot].samples = pack4x8unorm(sum / 16.0);
    atomicAdd(&panels.slots[slot].state, 1u);  // 8 pending -> 9 ready for the next dispatch
  }
}`;
const COAT_TILES = /* wgsl */`
${WGSL_COMMON}
${tileWriter(1)}
@group(0) @binding(0) var mat: texture_2d<f32>;
@compute @workgroup_size(8, 8) fn classify(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  queueTile(id.xy, lane, all(id.xy < textureDimensions(mat)) && coatedMat(textureLoad(mat, id.xy, 0)));
}`;
// Sort a pixel's diffuse rays by azimuth at shader generation. Up to eight
// three-bit indices fit exactly in a float. The shader rotates this order
// for the pixel's random offset so adjacent rays visit similar boxes.
function orbit(n, x, y, step) {
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => a * step % 1 - b * step % 1);
  return `vec4f(${x}, ${y}, ${step}, ${order.reduce((v, j, i) => v | (j << (3 * i)), 0)}.0)`;
}

const traceCs = ({prevVel, volFog, useBN, ddgiBounce, directZ}, coat = false) => /* wgsl */`
${WGSL_SHARED}
${WGSL_ATMO}
${WGSL_BRDF}
${WGSL_SSR_U}
${ddgiBounce ? WGSL_DDGI_U : ''}
struct CarBox { lo: vec4f, hi: vec4f, wheel: array<vec4f, 4> }   // packCars
struct Sweep { starts: vec4u, ends: vec4u }
struct Wing { lo: vec4f, hi: vec4f, turn: vec4f }    // lo.w root, first hi.w endpoint key, turn: cos, sin, offset.yz
struct RtU {
  head: vec4f,     // x = cars drawn, y = car BLAS triangle base (vec4s), z = car capacity, w = trace into the world
  opt: vec4f,      // x = near terrain top bound (m), y = the trees' grid in rtScene (0: none), z = GI rays per pixel, w = 1 when DDGI multi-bounce is live
  ext: vec4f,      // x = first venue triangle in rtScene, y = mask for nearby ray origins, z = eye inside a car sphere,
                   // w = upper bound of far terrain + canopy height (m)
  cars: array<CarBox, ${MAX_CAR_OCC}>,
  bins: array<Sweep, ${BINS}>,
  wings: array<Wing, ${WINGS * MAX_CAR_OCC}>,
}
struct CarInst { m0: vec4f, m1: vec4f, m2: vec4f, q0: vec4f, q1: vec4f, q2: vec4f, c0: vec4f, c1: vec4f, aero: vec4f, rig0: vec4f, rig1: vec4f, rig2: vec4f }
${WGSL_SHADOW_U}
${bindings({
  view: uniform('View'), su: uniform('SsrU'), hiz: tex2d, gNormal: tex2d, gMaterial: tex2d,
  prevColor: tex2d, // previous lit surfaces, before fog and transparents
  lin: 'sampler', outTex: out16, velTex: tex2d, velPrevTex: prevVel ? tex2d : null,
  giOut: out16, lightTable: useBN ? tex2d : null, pending: null, rays: null,
  rayTable: uniform(`array<vec4f, ${RAYS}>`), tiles: null, sceneDepth: directZ ? depth2d : null,
})}
fn rawZ(p: vec2i) -> f32 { return ${directZ ? 'textureLoad(sceneDepth,p,0)' : 'textureLoad(hiz,p,0).r'}; }
fn hiDepth(p: vec2i, level: i32) -> f32 {
  ${directZ ? 'if (level == 0) { return rawZ(p); }' : ''}
  return textureLoad(hiz, p, ${directZ ? 'level - 1' : 'level'}).r;
}
${volFog ? WGSL_VOL_U : ''}
${bindings({
  ru: uniform('RtU'), rtScene: read('array<vec4f>'), signTex: tex2d, carBlas: read('array<vec4u>'),
  liveries: coat ? uniform(`array<CarLivery, ${MAX_CAR_OCC}>`) : read('array<CarLivery>'),
  carInst: read('array<CarInst>'), skip6: null, heightNear: tex2d, nearInfo: tex2d,
  ff: uniform('FarU'), farPyr: tex2d, farNormal: tex2d, forestMask: tex2d, horizonTex: tex2d,
  ...shadowSlots, irrSky: texCube, au: uniform('AtmoU'), skyTex: tex2d, domeTex: tex2d,
  rep: 'sampler', ...lightSlots, volTex: volFog ? tex3d : null, vu: volFog ? uniform('VolU') : null,
}, 0, 1)}
${ddgiBounce ? bindings({ ddU: uniform('DdgiU'), ddIrr: 'texture_2d_array<f32>', ddMeta: read('array<vec4f>') }, 0, 2) : ''}
${ddgiBounce ? WGSL_DDGI_FAST : ''}
${useBN ? WGSL_BLUE_NOISE : ''}
fn sampleNoise2(pix: vec2i, frame: f32) -> vec2f { return ${useBN ? 'blueNoise2(pix, frame)' : 'ldNoise2(vec2f(pix), frame)'}; }
${WGSL_VIEW_RAY}
${WGSL_SHADOW_TAP}
${WGSL_DOME_UV}
${WGSL_SKY_RAD}
${WGSL_FARFIELD}
${WGSL_LIGHTS_DIFFUSE}
${WGSL_CAR_MATERIAL}
${WGSL_CAR_PATTERN}
${WGSL_RT_COMMON}
${WGSL_CAR_BOX}
${rtTraceWgsl('traceVenue', 'rtScene')}
// What the driver's seat does not show does not stop the light either: the glass of the car one sits in (panes that belong
// to the body mesh, as the 499P's do, sealed its cabin from the sky) and the helmet round the camera.
var<private> ownCar = false;
${rtTraceWgsl('traceCarBody', 'carBlas', false, UNSEEN)}
${rtTraceWgsl('occCarBody', 'carBlas', true, CLEAR)}
// set by traceWorld when its ray ends on a car: something that moves under the reflecting surface
var<private> worldDyn = false;
// set by traceWorld: distance to what the ray met (1e9 when it escaped to the sky or the far land)
var<private> worldT = 1e9;
// set by traceWorld: the ray left the venue for the sky or the far land (what the sky irradiance probe holds)
var<private> worldEnv = false;
// set by the caller: the angle between the rays of two neighbouring pixels (lacquer: a curved panel spreads them)
var<private> rayCone = 0.0;
// set by the caller: the ray starts on a car, so traceWorld tries the cars before the ground. Most such rays end on
// the same car within a metre, and whatever is found first shortens the search for the rest: with the land's height
// field marched first, every ray from the cockpit's own panels paid for a full march before meeting the car.
var<private> worldCarFirst = false;
var<private> originCar: u32;    // bit of the surface emitting this diffuse ray
// set by the caller: a car the ray passes through (around: the one it leaves from)
var<private> unseenCar = -1;
// set by the caller: the light belongs to the place alone, whatever the camera sees of it, and holds no lamp's own face
// (the lamps reach the paint through the lamp list)
var<private> placeOnly = false;
// set by the caller: the ray does not count the cars' lamps it meets, whose light the caller adds itself (gi: lensLight)
var<private> lampless = false;
var<private> seenGlow = false;     // set by seen for such a ray: something there gives light of its own
var<private> closeTurn = 1.0;      // +1 or -1: which pair of rays asks
var<private> hitOpen = 1.0;
var<private> giDraw = vec2f(-1.0);   // set by gi: two random numbers, for how much sky the panel its ray meets can see

// GGX visible-normal sample around the +Z axis (Heitz 2018), returned in tangent space
fn sampleVNDF(Ve: vec3f, a: f32, u: vec2f) -> vec3f {
  let Vh = normalize(vec3f(a * Ve.x, a * Ve.y, Ve.z));
  let lensq = Vh.x * Vh.x + Vh.y * Vh.y;
  let T1 = select(vec3f(1.0, 0.0, 0.0), vec3f(-Vh.y, Vh.x, 0.0) / sqrt(lensq), lensq > 1e-8);
  let T2 = cross(Vh, T1);
  let r = sqrt(u.x); let phi = TAU * u.y;
  let t1 = r * cos(phi); var t2 = r * sin(phi);
  let s = 0.5 * (1.0 + Vh.z);
  t2 = (1.0 - s) * sqrt(max(1.0 - t1 * t1, 0.0)) + s * t2;
  let Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
  return normalize(vec3f(a * Nh.x, a * Nh.y, max(0.0, Nh.z)));
}
// screen position: uv and reversed-Z depth (both linear along a screen-space segment)
fn toScreen(p: vec3f) -> vec3f {
  let c = view.viewProj * vec4f(p, 1.0);
  return vec3f(ndcToUv(c.xy / c.w), c.z / c.w);
}
// The screen-space extent of a ray from p (view depth zv; o: where its trace starts on screen) along dir, at most maxLen
// long: kept in front of the camera and clipped to the screen.
fn screenSegment(o: vec3f, p: vec3f, dir: vec3f, zv: f32, maxLen: f32) -> vec3f {
  let fz = dot(dir, view.camFwd.xyz);
  var len = maxLen;
  if (fz < 0.0) { len = min(len, max((zv - view.camRight.w * 2.0) / -fz, 0.0)); }
  let dv = toScreen(p + dir * len) - o;
  var tMax = 1.0;
  if (dv.x > 1e-6) { tMax = min(tMax, (1.0 - o.x) / dv.x); } else if (dv.x < -1e-6) { tMax = min(tMax, -o.x / dv.x); }
  if (dv.y > 1e-6) { tMax = min(tMax, (1.0 - o.y) / dv.y); } else if (dv.y < -1e-6) { tMax = min(tMax, -o.y / dv.y); }
  return dv * (max(tMax, 0.0) * 0.999);
}
// o2, d2: segment start and extent with xy in full-resolution pixels; cs: cell size (pixels) of the level.
// stp, sgn and safe are the direction's step, border offset and nonzero-axis mask, hoisted out of the walk.
fn cellExit(o2: vec2f, invD: vec2f, cell: vec2f, cs: f32, stp: vec2f, sgn: vec2f, safe: vec2<bool>) -> f32 {
  let b = (cell + stp) * cs + sgn;
  let tt = (b - o2) * invD;
  return min(select(1e9, tt.x, safe.x), select(1e9, tt.y, safe.y));
}
// x = t of the hit along the segment, y = 1 when hit, z = how far behind the surface the ray already was there (m)
fn traceHiZ(o: vec3f, dv: vec3f, maxIt: i32, topLevel: i32) -> vec3f {
  var level = 0;
  var cs = 1.0;
  var invCs = 1.0;
  let near = view.camRight.w;
  let o2 = o.xy; let d2 = dv.xy;
  let stp = step(vec2f(0.0), d2);
  let sgn = sign(d2) * 0.01;
  let safe = abs(d2) > vec2f(1e-9);
  let invD = 1.0 / select(vec2f(1.0), d2, safe);
  let od = vec2u(view.size.xy);
  var t = cellExit(o2, invD, floor(o2), 1.0, stp, sgn, safe);
  for (var i = 0; i < maxIt; i++) {
    if (t >= 1.0) { break; }
    let p = o + dv * t;
    let lv = u32(level);
    let dims = vec2i(max(vec2u(od.x >> lv, od.y >> lv), vec2u(1u)));
    let cell = floor(p.xy * invCs);
    let zc = hiDepth(clamp(vec2i(cell), vec2i(0), dims - 1), level);
    let tExit = min(cellExit(o2, invD, cell, cs, stp, sgn, safe), 1.0);
    let dExit = o.z + dv.z * tExit;
    if (min(p.z, dExit) > zc) {
      t = tExit;
      if (level < topLevel) { level += 1; cs *= 2.0; invCs *= 0.5; }
    } else if (level > 0) {
      if (p.z > zc && dv.z < 0.0) { t = max(t, (zc - o.z) / dv.z); }
      level -= 1; cs *= 0.5; invCs *= 2.0;
    } else {
      var tc = t;
      if (p.z > zc && dv.z < 0.0) { tc = min((zc - o.z) / dv.z, tExit); }
      let rd = o.z + dv.z * tc;
      // Reject back-to-front piercing when moving toward the camera (dv.z > 0 and ray starts behind zc and exits in front).
      let pierceBack = dv.z > 0.0 && p.z < zc && dExit > zc;
      if (!pierceBack && zc > 0.0) {
        let zr = near / max(rd, 1e-7); let zs = near / max(zc, 1e-7);
        if (zr - zs < su.p0.w + zs * 0.012) { return vec3f(tc, 1.0, zr - zs); }
      }
      t = tExit;
    }
  }
  return vec3f(t, 0.0, 0.0);
}

// ---------------- the world behind the screen ----------------
// Cars: each one is an instance of the body hierarchy (the ray is taken into the car frame) plus four wheel cylinders.
struct CarHit { t: f32, car: i32, part: i32, kind: i32, lp: vec3f, n: vec3f, uvSide: vec3f }      // kind 1 body (part = triangle), 2 wheel
// Instance rows are the world axes, so its columns are the axes of the car/wheel in the world.
fn instBasis(ci: CarInst) -> mat3x3f {
  return mat3x3f(vec3f(ci.m0.x, ci.m1.x, ci.m2.x), vec3f(ci.m0.y, ci.m1.y, ci.m2.y), vec3f(ci.m0.z, ci.m1.z, ci.m2.z));
}
fn instOrigin(ci: CarInst) -> vec3f { return vec3f(ci.m0.w, ci.m1.w, ci.m2.w); }
fn wheelIndex(car: i32, wheel: i32) -> i32 { return (1 + (wheel & 2)) * i32(ru.head.z) + 2 * car + (wheel & 1); }
fn carBin(p: vec3f) -> vec3u {
  let k = (p - view.camPos.xyz) * vec3f(0.25, 4.0, 0.25) + ${BINS / 2}.0;
  return vec3u(clamp(k, vec3f(0.0), vec3f(${BINS - 1}.0)));
}
fn carMask(a: vec3f, b: vec3f) -> u32 {
  let delta = a - view.camPos.xyz;
  let mask = select((1u << u32(ru.head.x)) - 1u, u32(ru.ext.y), dot(delta, delta) <= ${NEAR_ORIGIN ** 2}.0);
  if (ru.head.x <= 2.0) { return mask; }
  let lo = carBin(min(a, b)); let hi = carBin(max(a, b));
  return mask & ru.bins[lo.x].ends.x & ru.bins[lo.y].ends.y & ru.bins[lo.z].ends.z &
         ru.bins[hi.x].starts.x & ru.bins[hi.y].starts.y & ru.bins[hi.z].starts.z;
}
fn panelNormal(a: vec4f, b: vec4f, tb: u32, uv: vec2f, face: vec3f) -> vec3f {
  let sn = octDecode(unpack2x16snorm(bitcast<u32>(a.w))) * (1.0 - uv.x - uv.y) + octDecode(unpack2x16snorm(bitcast<u32>(b.w))) * uv.x
         + octDecode(unpack2x16snorm(carBlas[tb + 3u].x)) * uv.y;
  return sn * select(1.0, -1.0, dot(sn, face) < 0.0);
}
${coat ? PANEL_ACCESS : ''}
fn traceCars(ro: vec3f, rd: vec3f, tMax: f32, isGI: bool) -> CarHit {
  var best = CarHit(tMax, -1, -1, 0, vec3f(0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0));
  let invR = rtInv(rd);
  // A near hit (often the same car) shortens the segment. Intersect
  // the remaining mask with its new bounds before walking other cars.
  var mask = carMask(ro, ro + rd * tMax);
  var first = mask & originCar;
  while (mask != 0u) {
    let i = i32(countTrailingZeros(select(mask, first, first != 0u)));
    mask &= ~(1u << u32(i));
    first = 0u;
    if (i == unseenCar) { continue; }
    let cb = ru.cars[i];
    let tNear = rtBox(ro, invR, cb.lo.xyz, cb.hi.xyz, best.t);
    if (tNear >= 1e30) { continue; }
    let ci = carInst[i];
    let o = instOrigin(ci);
    let bm = instBasis(ci); let bt = transpose(bm);
    let lo = bt * (ro - o); let ld = bt * rd;
    let triBase = u32(ru.head.y);
    ownCar = ci.rig0.z > 0.5;
    // A first hit can lie behind another surface in an overlapping branch.
    // Both diffuse and glossy rays need the nearest panel and its material.
    let h = traceCarBody(lo, ld, best.t, u32(ci.c0.x), u32(i), 0.3);
    if (h.tri >= 0) {
      let tb = triBase + u32(h.tri) * 4u;
      let e1 = bodyData(tb + 1u); let e2 = bodyData(tb + 2u);
      let turn = wingTurn(u32(i), tb);
      let inv = vec2f(turn.x, -turn.y);
      let d = spinWing(ld, inv);
      var ln = normalize(cross(e1.xyz, e2.xyz));
      let side = select(1.0, -1.0, dot(ln, d) > 0.0);
      if (!isGI) {
        // the panel's curve, on the side the ray comes from: single triangles would show as facets
        ln *= side;
        let turned = panelNormal(e1, e2, tb, vec2f(h.u, h.v), ln);
        ln = normalize(turned - d * max(dot(turned, d) + 0.02, 0.0) + ln * 1e-3);
      }
      let point = spinWing(lo + ld * h.t - vec3f(0.0, turn.zw), inv);
      best = CarHit(h.t, i, h.tri, 1, point, bm * spinWing(ln, turn.xy), vec3f(h.u, h.v, side));
    }
    // Skip wheel cylinder tests for distant diffuse GI rays where wheel silhouettes are negligible.
    if (isGI && tNear > 28.0) { continue; }
    for (var k = 0; k < 4; k++) {
      let ws = cb.wheel[k];
      let hoc = ro - ws.xyz;
      let hb = dot(hoc, rd); let hc = dot(hoc, hoc) - ws.w;
      if (hc > 0.0 && (hb > 0.0 || hb * hb < hc)) { continue; }
      let wi = carInst[wheelIndex(i, k)];
      let R = wi.c0.x; let W = wi.c0.y;
      let woc = ro - instOrigin(wi);
      let wm = instBasis(wi); let wt = transpose(wm);
      let q = wt * woc; let e = wt * rd;
      var tw = -1.0; var nw = vec3f(1.0, 0.0, 0.0);
      // tread: the cylinder about the axle (local x)
      let A = dot(e.yz, e.yz); let B = dot(q.yz, e.yz); let C = dot(q.yz, q.yz) - R * R;
      let disc = B * B - A * C;
      if (A > 1e-8 && disc > 0.0) {
        let t0 = (-B - sqrt(disc)) / A;
        let hx = q + e * t0;
        if (t0 > 1e-3 && abs(hx.x) <= W) { tw = t0; nw = vec3f(0.0, hx.y, hx.z) / R; }
      }
      // the side wall facing the ray
      if (abs(e.x) > 1e-6) {
        let sx = select(W, -W, e.x > 0.0);
        let t1 = (sx - q.x) / e.x;
        let hx = q + e * t1;
        if (t1 > 1e-3 && dot(hx.yz, hx.yz) <= R * R && (tw < 0.0 || t1 < tw)) { tw = t1; nw = vec3f(sign(sx), 0.0, 0.0); }
      }
      if (tw > 0.0 && tw < best.t) { best = CarHit(tw, i, k, 2, q + e * tw, wm * nw, vec3f(0.0)); }
    }
    if (mask != 0u && best.car == i) { mask &= carMask(ro, ro + rd * best.t); }
  }
  return best;
}
${WGSL_WORLD}
${WGSL_RT_TREES}
${wgslFog('textureSampleLevel(irrSky, lin, vec3f(0, 1, 0), 0.0).rgb', 'sat(view.misc.z)')}
${volFog ? FROXEL_SEGMENT : 'fn froxelSegment(c: vec3f, p: vec3f, R: vec3f, L: f32) -> vec3f { return c; }'}
// Whether the last resolved frame showed the same surface at puv: its motion there then matches the motion v now.
// (A barrier a car has just uncovered is visible this frame, but prevColor still holds the car at that spot, and a
// reflection that reads it trails the car's image along the road behind it.)
${prevVel ? PREV_SAME : 'fn prevSame(puv: vec2f, v: vec2f) -> bool { return true; }'}
// Sample the previous opaque colour with its jitter, before fog, rain or glazing (Wright et al., SIGGRAPH
// 2022). Motion vectors lead to the unjittered UV.
fn prevLight(puv: vec2f) -> vec3f {
  // (stored pre-exposed by last frame's exposure: back to nits)
  return textureSampleLevel(prevColor, lin, puv + vec2f(view.jitter.z, -view.jitter.w) * 0.5, 0.0).rgb * view.preExp.w;
}
// Reject mismatched motion. Where a moving car just uncovered the road, the same screen pixel may still give a
// valid hit. Negative X signals neither sample fits.
fn lastPlace(uv: vec2f, v: vec2f) -> vec2f {
  if (su.p3.x >= 0.5) { return vec2f(-1.0); }
  let own = uv - v;
  if (all(own > vec2f(0.0)) && all(own < vec2f(1.0)) && prevSame(own, v)) { return own; }
  return select(vec2f(-1.0), uv, prevSame(uv, v));
}
// Whether a surface with light of its own is in the picture at uv, or next to it, where the filter still finds it.
fn glows(uv: vec2f) -> bool {
  let tags = textureGather(0, gMaterial, lin, uv);
  return any((tags > vec4f(0.25)) & (tags < vec4f(0.5)));
}
// A world point as the screen already shows it: last frame's light there, if the point is the visible surface there.
fn seen(hp: vec3f) -> vec4f {
  let c = view.viewProj * vec4f(hp, 1.0);
  if (c.w <= view.camRight.w * 1.5) { return vec4f(0.0); }
  let uv = ndcToUv(c.xy / c.w);
  if (any(uv < vec2f(0.004)) || any(uv > vec2f(0.996))) { return vec4f(0.0); }
  let pix = clamp(vec2i(uv * view.size.xy), vec2i(0), vec2i(view.size.xy) - 1);
  let d = rawZ(pix);
  if (d <= 0.0) { return vec4f(0.0); }
  let zs = view.camRight.w / d;
  if (abs(zs - c.w) > 0.06 + c.w * 0.012) { return vec4f(0.0); }
  let puv = lastPlace(uv, textureLoad(velTex, pix, 0).xy);
  if (puv.x < 0.0) { return vec4f(0.0); }
  if (lampless) { seenGlow = glows(uv); }
  return vec4f(prevLight(puv), 1.0);
}
// Sun reaching a point: one comparison tap in the finest cascade that holds it, the terrain horizon beyond them.
fn sunTap(q: vec3f) -> f32 {
  let ts = terrainSun(q);
  if (view.sunDir.w < 0.5) { return ts.x; }
  let st = shadowTap(q, vec3f(1.5, 0.0, 0.0));
  return select(ts.x, ts.y * st.x, st.y > 0.5);
}
// Off-screen diffuse includes sun, single-probe DDGI if available, and local lights. A negative f0 widens the
// sky lobe to avoid sharp glints from the reduced car mesh.
fn shadeHit(p: vec3f, N: vec3f, alb: vec3f, emis: vec3f, f0: f32, rd: vec3f) -> vec3f {
  let L = view.sunDir.xyz;
  let ndl = max(dot(N, L), 0.0);
  var sun = vec3f(0.0);
  if (ndl > 0.0 && hasSun(view.sunColor.rgb, view.pad.y)) { sun = view.sunColor.rgb * (ndl * sunTap(p + N * 0.06)); }
  var skyUp = vec3f(0.0);
  var skyUpReady = false;
  var ind = vec4f(0.0);
${ddgiBounce ? '  if (ru.opt.w > 0.5) { ind = ddgiBounceAt(p, N); }' : ''}
  if (ind.a < 0.5) {
    skyUp = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
    skyUpReady = true;
    let sky = textureSampleLevel(irrSky, lin, N, 0.0).rgb;
    ind = vec4f(openAmbient(sky, skyUp, N), 1.0);
  }
  var c = alb * (sun / PI + ind.rgb * hitOpen) + emis;
  c += localLightsDiffuse(p, N, alb);
  if (f0 != 0.0) {
    if (!skyUpReady) { skyUp = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb; }
    let nv = max(dot(N, -rd), 0.05);
    let F = F_Schlick1(abs(f0), nv);
    let R = reflect(rd, N);
    if (f0 < 0.0) { return c * (1.0 - F) + openAmbient(textureSampleLevel(irrSky, lin, R, 0.0).rgb, skyUp, R) * (F * hitOpen); }
    c = c * (1.0 - F) + mix(skyUp * 0.35, skyAt(R), smoothstep(-0.05, 0.1, R.y)) * F;
  }
  return c;
}
// What the face of a car's lamp shows (nits); black for any other zone.
fn lampFace(zone: i32, ci: CarInst) -> vec3f {
  let lamps = lampLevel(ci.c1.w);
  switch zone {
    case ${ZONE.HEADLIGHT}: { return vec3f(0.86, 0.93, 1.0) * headlampNits(lamps) * 0.77; }   // the matrix's mean cell fill
    case ${ZONE.DRL}: { return vec3f(0.67, 0.83, 1.0) * runningLightNits(lamps, view.sunColor.w); }
    case ${ZONE.TAILLIGHT}: { return vec3f(1.0, 0.03, 0.015) * mix(tailNits(lamps), BRAKE_NITS, ci.c0.w); }
    case ${ZONE.RAINLIGHT}: { return vec3f(1.0, 0.007, 0.004) * rainLed(ci.rig0.w, view.camPos.w) * safetyLedNits(view.sunColor.w); }
    case ${ZONE.MIRRORLIGHT}: { return vec3f(1.0, 0.32, 0.015) * mirrorLed(ci.rig2.z, view.camPos.w) * safetyLedNits(view.sunColor.w) * 0.65; }
    case ${ZONE.STATUSLED}: { return marshalLed(ci.rig0.z, view.camPos.w) * safetyLedNits(view.sunColor.w) * 0.55; }
    default: { return vec3f(0.0); }
  }
}
// The light a car sends back along a ray that met it at hp, from its material there.
fn bodyMaterial(ch: CarHit, rd: vec3f, hp: vec3f) -> VenueMat {
  let ci = carInst[ch.car];
  var ca = vec3f(0.02); var ce = vec3f(0.0); var cf = 0.0; var mirrors = false;
  if (ch.kind == 1) {
    let zone = i32(carBlas[u32(ru.head.y) + u32(ch.part) * 4u].w & 0xffu);
    mirrors = zone == ${ZONE.CHROME} || zone == ${ZONE.MIRROR} || zone == ${ZONE.GLASS};
    let palette = liveries[ch.car];
    if (!lampless) { ce = lampFace(zone, ci); }
    if (zone == ${ZONE.PAINT}) {
      let pattern = liveryPattern(ci.c1.w);
      ca = mix(palette.c0.rgb, palette.c1.rgb, livery(ch.lp, pattern)); cf = 0.04;
      let w = unpack4x8unorm(carBlas[u32(ru.head.y) + u32(ch.part) * 4u + 3u].y); let total = dot(w, vec4f(1.0));
      if (total > 1e-3) { ca = (w.x * palette.c0.rgb + w.y * palette.c1.rgb + w.z * palette.c2.rgb + w.w * palette.c3.rgb) / total; }
      if (pattern == FACTORY_METAL) { cf = luma(ca); ca *= 0.1; }
    }
    else if (zone == ${ZONE.ACCENT}) { ca = palette.c1.rgb; cf = 0.04; }
    else if (zone == ${ZONE.MARKER}) { ca = vec3f(0.42); cf = 0.04; }
    else if (zone == ${ZONE.TOWSTRAP}) { ca = vec3f(0.46, 0.013, 0.009); }
    else if (zone == ${ZONE.MACHINED}) { ca = vec3f(0.72, 0.74, 0.76); cf = 0.70; }
    else if (zone == ${ZONE.CAGE}) { ca = vec3f(0.34); cf = 0.04; }
    else if (zone == ${ZONE.TEX}) {
      cf = 0.04;
      let own = unpack4x8unorm(carBlas[u32(ru.head.y) + u32(ch.part) * 4u + 3u].z);
      ca = select(vec3f(0.23), pow(own.rgb, vec3f(2.2)), own.a > 0.0);
    }
    else if (zone == ${ZONE.TEXMETAL}) { ca = vec3f(0.22); cf = 0.6; }
    else if (zone == ${ZONE.CHROME}) { ca = vec3f(0.7); cf = 0.94; }
    else if (zone == ${ZONE.MIRROR}) { ca = vec3f(0.02); cf = 0.86; }        // silvered glass (mirrors.js)
    else if (zone == ${ZONE.GLASS}) { ca = vec3f(0.006); cf = 0.04; }
    else if (zone == ${ZONE.GRILLE}) { ca = vec3f(0.015); cf = 0.02; }
    else if (zone == ${ZONE.CARBON}) { ca = vec3f(0.017); cf = 0.08; }         // (carsurface.js laminate)
    else if (zone == ${ZONE.HEADLIGHT}) { ca = vec3f(0.5); }
    else if (zone == ${ZONE.DRL}) { ca = vec3f(0.15); }
    else if (zone == ${ZONE.TAILLIGHT}) { ca = vec3f(0.3, 0.01, 0.005); }
    else if (zone == ${ZONE.RAINLIGHT} || zone == ${ZONE.MIRRORLIGHT} || zone == ${ZONE.STATUSLED}) { ca = vec3f(0.02); }
    else if (zone == ${ZONE.RIM} || zone == ${ZONE.ALLOY}) { ca = vec3f(0.14); cf = 0.5; }
    else if (zone == ${ZONE.DISC}) { ca = vec3f(0.04); }
    else { ca = vec3f(0.03); }
  } else {
    let dims = carInst[wheelIndex(ch.car, ch.part)].c0.xy;
    if (length(ch.lp.yz) < dims.x * 0.66 && abs(ch.lp.x) > dims.y * 0.9) { ca = vec3f(0.11); cf = 0.5; }
  }
  // (only chrome and glass are smooth enough to mirror; the rest of a car has the roughness of satin, cars.js)
  if (!mirrors) { cf = -cf; }
  var cn = ch.n;
  if (dot(cn, rd) > 0.0) { cn = -cn; }
  ${coat ? 'if (ch.kind == 1) { hitOpen = 0.15 + 0.85 * panelAccess(ch, ci); }' : `// Inside a cabin or under a wing the sky does not reach every panel: one ray from the panel, drawn as its light falls,
  // tells. What the car itself covers keeps what the dark lining returns.
  if (ch.kind == 1 && giDraw.x >= 0.0) {
    let w = sampleCosHemisphere(orthoBasis(cn), giDraw.x, giDraw.y);
    let bt = transpose(instBasis(ci));
    ownCar = ci.rig0.z > 0.5;
    let at = bt * (hp + cn * 0.012 - instOrigin(ci));
    hitOpen = select(1.0, 0.06, occCarBody(at, bt * w, 2.6, u32(ci.c0.x), u32(ch.car), 0.3).tri >= 0);
  }`}
  return VenueMat(ca, ce, cf, cn);
}
// What a ray meets in the world and the radiance it sends back: the trees it passes through, over the nearest solid thing.
fn traceWorld(ro: vec3f, rd: vec3f, isGI: bool) -> vec3f {
  let back = traceSolid(ro, rd, isGI);
  if (isGI) { return back; }
  let trees = traceTrees(ro, rd, min(worldT, ${REACH.toFixed(1)}), u32(ru.opt.y), textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb);
  if (trees.a > 0.996) { return back; }
  // (each through its own length of air; storeRay then adds none)
  let cover = 1.0 - trees.a;
  let front = applyFog(trees.rgb / cover, ro.y, rd, treeT, 1.0) * cover;
  var c = back;
  if (!worldEnv) { c = applyFog(back, ro.y, rd, worldT, 1.0); }
  worldEnv = true; worldDyn = worldDyn && cover < 0.5;
  worldT = min(treeT, worldT);
  return c * trees.a + front;
}
// set by a caller that has traced the cars already: what the ray met of them
var<private> carsTraced = false;
var<private> carsHit: CarHit;
// The road's light c with the sky mirrored in its film of water, by Schlick's Fresnel (f0 0.02, its rise held down by the
// roughness of wet asphalt). Without it a wet road turned dark in a car's flanks wherever the screen did not show it.
// (The wide sky, not the point in line with the ray: stands and trees hide most of the horizon.)
fn wetRoad(c: vec3f, hp: vec3f, rd: vec3f) -> vec3f {
  let dims = vec2f(textureDimensions(nearInfo));
  let info = textureLoad(nearInfo, clamp(vec2i(nearUV(hp.xz) * dims), vec2i(0), vec2i(dims) - 1), 0).x;
  let film = sat(view.misc.w) * (1.0 - smoothstep(-0.2, 0.4, info));       // (the road's edge as in groundAlbedo)
  if (film <= 0.0) { return c; }
  let m = sat(1.0 + rd.y);
  let F = film * (0.02 + 0.73 * (m * m * m * m * m));
  let R = vec3f(rd.x, abs(rd.y), rd.z);
  let up = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
  return c * (1.0 - F) + openAmbient(textureSampleLevel(irrSky, lin, R, 0.0).rgb, up, R) * F;
}
fn traceSolid(ro: vec3f, rd: vec3f, isGI: bool) -> vec3f {
  var tMax = ${REACH.toFixed(1)};
  var kind = 0;
  worldEnv = false;
  var ch = CarHit(tMax, -1, -1, 0, vec3f(0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0));
  if (worldCarFirst) {
    if (carsTraced) { ch = carsHit; } else { ch = traceCars(ro, rd, tMax, isGI); }
    if (ch.car >= 0) { tMax = ch.t; kind = 2; }
  }
  let tg = traceGround(ro, rd, tMax, ru.opt.x, groundHFast(ro.xz));
  if (tg > 0.0) { tMax = tg; kind = 1; }
  if (!worldCarFirst) {
    ch = traceCars(ro, rd, tMax, isGI);
    if (ch.car >= 0) { tMax = ch.t; kind = 2; }
  }
  let vh = traceVenue(ro, rd, tMax, 0u, u32(ru.ext.x));
  if (vh.tri >= 0) { tMax = vh.t; kind = 3; }
  if (kind == 0) {
    var tf = -1.0;
    worldT = 1e9;
    worldEnv = true;
    if (rd.y < 0.5) { tf = traceFar(ro, rd, ${REACH.toFixed(1)}, 40, ru.ext.w); }
    if (tf <= 0.0) { return skyAt(rd); }
    worldT = tf;
    let fp = ro + rd * tf;
    var land = vec4f(0.0);
    if (!placeOnly) { land = seen(fp); }
    if (land.a <= 0.5) {
      let up = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
      land = vec4f(shadeFar(fp, view.sunColor.rgb, view.sunDir.xyz, up * 0.8), 1.0);
    }
    return applyFog(land.rgb, ro.y, rd, tf, 1.0);
  }
  let hp = ro + rd * tMax;
  worldT = tMax;
  worldDyn = kind == 2;
  if (!placeOnly) {
    let s = seen(hp);
    // (the picture shows a lamp's face right by the panel the ray met: that is not the panel's light. A lit screen's or a hot
    // disc's glow is.)
    var lamp = false;
    if (lampless && seenGlow && kind == 2 && ch.kind == 1) {
      let zone = carBlas[u32(ru.head.y) + u32(ch.part) * 4u].w & 0xffu;
      lamp = zone != ${ZONE.DISPLAY}u && zone != ${ZONE.SHIFTLED}u && zone != ${ZONE.DISC}u;
    }
    if (s.a > 0.5 && !lamp) { return s.rgb; }
  }
  // Rejoin before the sun, probe and local-light lookups.
  var vm: VenueMat;
  if (kind == 1) {
    if (hp.y < ff.lake) { return lakeRad(rd, textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb); }
    vm = VenueMat(groundAlbedo(hp), vec3f(0.0), 0.0, vec3f(0.0, 1.0, 0.0));
  } else if (kind == 2) {
    vm = bodyMaterial(ch, rd, hp);
  } else {
    vm = venueMaterial(u32(ru.ext.x), vh, rd, !placeOnly);
  }
  let light = shadeHit(hp, vm.n, vm.alb, vm.emis, vm.f0, rd);
  hitOpen = 1.0;
  if (kind == 1 && !isGI && view.misc.w > 0.01) { return wetRoad(light, hp, rd); }
  return light;
}

// The light of a ray from p along R (what the screen gave, by its confidence, and what the world gave for the rest),
// through the air between, held to what the filters can bear and pre-exposed; a: the confidence of both.
fn rayLight(p: vec3f, R: vec3f, rough: f32, scCol: vec3f, conf: f32, scDist: f32, wc: vec3f, wconf: f32) -> vec4f {
  let totConf = conf + wconf;
  if (totConf <= 1e-4) { return vec4f(0.0); }
  var c = wc;
  if (wconf > 0.0 && !worldEnv) { c = applyFog(wc, p.y, R, worldT, 1.0); }
  c = (scCol * conf + c * wconf) / totConf;
  c = froxelSegment(c, p, R, (scDist * conf + min(worldT, 1e4) * wconf) / totConf);
  let expM = max(view.preExp.x * 8.0, 1e-12);
  let capL = mix(32.0, 3.2, smoothstep(0.05, 0.28, rough));
  c *= min(1.0, capL / max(luma(c) * expM, 1e-6));
  return vec4f(hdr3(max(c, vec3f(0.0)) * totConf * view.preExp.x), finite4(vec4f(totConf), vec4f(0.0)).a);
}
// Screen-only rays and queued world hits are stored alike: faded by roughness, and with 2 added to the confidence where
// the ray met something that moves. The temporal and blur passes read that mark and take it off again.
fn storeRay(t: vec2u, p: vec3f, R: vec3f, rough: f32, fadeR: f32, hitDyn: bool,
            scCol: vec3f, conf: f32, scDist: f32, wc: vec3f, wconf: f32) {
  var res = rayLight(p, R, rough, scCol, conf, scDist, wc, wconf) * fadeR;
  if ((hitDyn || (worldDyn && wconf > 0.15)) && res.a > 0.02) { res.a += 2.0; }
  textureStore(outTex, vec2i(t), res);
}

// The ray through the screen from the surface at p (view depth zv, its own motion vel): last frame's light where it lands
// and how far the answer is to be trusted.
const BESIDE = 6.0;
struct ScreenHit { c: vec3f, conf: f32, dist: f32, dyn: bool }
fn screenRay(p: vec3f, N: vec3f, R: vec3f, zv: f32, vel: vec2f, car: bool, coat: bool) -> ScreenHit {
  var s: ScreenHit;
  let full = vec2i(view.size.xy);
  let o = toScreen(p + N * (0.015 + zv * 0.002));
  let dv = screenSegment(o, p, R, zv, 300.0);
  let S = vec3f(view.size.xy, 1.0);
  if (length(dv.xy * view.size.xy) <= 1.0) { return s; }
  let h = traceHiZ(o * S, dv * S, i32(su.p0.z), i32(su.p1.z));
  if (h.y <= 0.5) { return s; }
  let q = o + dv * h.x;
  let hp = clamp(vec2i(q.xy * view.size.xy), vec2i(0), full - 1);
  let Nh = surfaceNormal(textureLoad(gNormal, hp, 0));
  let edge = min(min(q.x, 1.0 - q.x), min(q.y, 1.0 - q.y));
  let conf = sat(-dot(Nh, R) * 4.0 + 0.25) * smoothstep(0.0, 0.06, edge);
  if (conf <= 0.0) { return s; }
  let hvel = textureLoad(velTex, hp, 0).xy;
  let puv = lastPlace(q.xy, hvel);
  if (puv.x < 0.0) { return s; }
  let zh = view.camRight.w / max(rawZ(hp), 1e-7);
  s.dist = distance(view.camPos.xyz + viewRay((vec2f(hp) + 0.5) / view.size.xy) * zh, p);
  // A screen ray can slip behind the helmet and stretch its bright
  // rim across the roof. Leave these near misses to the mesh. Lacquer
  // already tested the mesh, so ignore all its close screen hits.
  if (s.dist < BESIDE && (coat || (car && ru.head.w > 0.5 && h.z > 0.03))
      && surfaceCar(textureLoad(gMaterial, hp, 0)) >= 0) { return s; }
  // what a curved panel shrinks into one pixel is averaged over that pixel's share of the picture
  let wide = min(s.dist * rayCone / zh * view.size.y / (2.0 * view.misc.y), 24.0);
  var c = prevLight(puv);
  if (wide > 1.5) {
    let r = 0.33 * wide * view.size.zw;
    c = 0.2 * (c + prevLight(puv + r * vec2f(1.0, 0.4)) + prevLight(puv + r * vec2f(-0.4, 1.0)) + prevLight(puv + r * vec2f(-1.0, -0.4)) + prevLight(puv + r * vec2f(0.4, -1.0)));
  }
  s.c = applyFog(c, p.y, R, s.dist, 1.0);
  s.conf = conf;
  s.dyn = conf > 0.08 && length((hvel - vel) * view.size.xy) > 1.5;
  return s;
}
// Each clear-coated pixel gets a full-resolution ray. Intersect nearby car meshes first to catch opposite faces
// of thin panels, even on screen-only tiers. Skip those cars in the screen walk.
${tileEntry('lacquer', 15)}
  if (any(pix >= vec2i(view.size.xy)) || !coatedMat(textureLoad(gMaterial, pix, 0))) { return; }
  let depth = rawZ(pix);
  if (depth <= 0.0) { return; }
  let ray = viewRay((vec2f(pix) + 0.5) / view.size.xy);
  let zv = view.camRight.w / depth;
  let N = surfaceNormal(textureLoad(gNormal, pix, 0));
  let p = view.camPos.xyz + ray * zv;
  // (a normal turned past the edge of the panel would send the ray into it)
  var R = reflect(normalize(ray), N);
  R = normalize(R + N * max(0.02 - dot(R, N), 0.0));
  rayCone = 0.0;
  for (var k = 0; k < 2; k++) {
    let q = min(pix + vec2i(1 - k, k), vec2i(view.size.xy) - 1);
    if (coatedMat(textureLoad(gMaterial, q, 0)) && abs(rawZ(q) - depth) < 0.02 * depth) {
      rayCone = max(rayCone, min(2.0 * distance(surfaceNormal(textureLoad(gNormal, q, 0)), N), 0.2));
    }
  }
  let ro = p + N * (0.02 + zv * 0.002);
  carsHit = traceCars(ro, R, ${REACH.toFixed(1)}, false); carsTraced = true;
  var s: ScreenHit;
  if (carsHit.car < 0 || carsHit.t > BESIDE) {
    s = screenRay(p, N, R, zv, textureLoad(velTex, pix, 0).xy, true, true);
  }
  var wc = vec3f(0.0); var wconf = 0.0;
  if (s.conf < 0.98) {
    worldCarFirst = true;
    closeTurn = f32((pix.x + pix.y + i32(view.camUp.w)) & 1) * 2.0 - 1.0;
    wc = traceWorld(ro, R, false);
    wconf = 1.0 - s.conf;
  }
  // (no mark of motion here: storeRay's 2 would stay in the confidence, which nothing on the lacquer's way takes off)
  textureStore(outTex, pix, rayLight(p, R, COAT_ROUGH, s.c, s.conf, s.dist, wc, wconf));
}
// What stands around each car (surroundings.js): one row of rays a car, from its middle, through its own body.
@compute @workgroup_size(64) fn around(@builtin(global_invocation_id) id: vec3u) {
  let car = i32(ru.cars[id.y].hi.w);
  let ci = carInst[car];
  let up = vec3f(ci.m0.y, ci.m1.y, ci.m2.y);
  let ro = instOrigin(ci) + up * ${EYE}; let rd = rayTable[id.x].xyz;
  unseenCar = car; placeOnly = true; rayCone = ${Math.sqrt(4 * Math.PI / RAYS).toFixed(3)};
  let light = traceWorld(ro, rd, false);
  textureStore(giOut, vec2i(id.xy), rayLight(ro, rd, 1.0, vec3f(0.0), 0.0, 0.0, light, 1.0));
}

${WGSL_QUEUE}
// True when this pixel took the quad's shared ray.
fn reflectAt(t: vec2u, allowSkipRough: bool, pair: bool, queued: bool) -> bool {
  worldDyn = false;
  let full = vec2i(view.size.xy);
  let sc = i32(su.p1.w);
  let pix = min(vec2i(t) * sc, full - 1);
  let depth = rawZ(pix);
  if (depth <= 0.0) {
    textureStore(outTex, vec2i(t), vec4f(0.0, 0.0, 0.0, -2.0));
    return false;
  }
  let rayU = viewRay((vec2f(pix) + 0.5) / view.size.xy);
  var zv = view.camRight.w / max(depth, 1e-7);
  let lake = lakePixel(rayU.y, zv);
  if (lake) { zv = (view.camPos.y - su.p2.z) / -rayU.y; }
  var rough = 0.04;
  var N = vec3f(0.0, 1.0, 0.0);
  var car = false;
  if (!lake) {
    let mat = textureLoad(gMaterial, pix, 0);
    car = surfaceCar(mat) >= 0;
    let model = surfaceModel(mat);
    if (model == ${MODEL.FOLIAGE} || model == ${MODEL.GRASS}) {
      textureStore(outTex, vec2i(t), vec4f(0.0, 0.0, 0.0, -2.0));
      return false;
    }
    let nr = textureLoad(gNormal, pix, 0);
    rough = max(nr.z, 0.04);
    // (lacquer has its own pass; the rough base under it, or under the thin skin of bare carbon, takes the light of surroundings.js)
    let coated = coatedMat(mat);
    if (coated || rough >= su.p0.x + su.p3.y || (model == ${MODEL.CLEARCOAT} && rough > 0.3)) {
      // Distinguish lacquer from a miss so the upsample can exclude it without fetching the material again.
      textureStore(outTex, vec2i(t), vec4f(0.0, 0.0, 0.0, select(-2.0, -3.0, coated && sc == 2)));
      return false;
    }
    N = surfaceNormal(nr);
    // Alternate the broad lobe on continuous surfaces, like wet asphalt.
    // Require a real sample on the other half of the pair. Keep both
    // in the cockpit, at depth steps, and along specular silhouettes.
    if (pair && zv > 1.8 && rough >= su.p3.z && rough < su.p0.x) {
      let adj = vec2i(i32(t.x ^ 1u) * sc, pix.y);
      if (adj.x < full.x) {
        let dn = rawZ(adj);
        let nn = textureLoad(gNormal, adj, 0);
        let mn = textureLoad(gMaterial, adj, 0);
        if (abs(dn - depth) < depth * 0.045 && nn.z >= 0.095 && nn.z < su.p0.x &&
            abs(nn.z - rough) < 0.15 && dot(surfaceNormal(nn), N) > 0.91 &&
            mat.r == mn.r && !coatedMat(mn)) {
          textureStore(outTex, vec2i(t), vec4f(0.0, 0.0, 0.0, -1.0));
          return false;
        }
      }
    }
  }
  let Vv = -normalize(rayU);
  let grazing = 1.0 - smoothstep(0.08, 0.3, dot(N, Vv));
  let maxR = su.p0.x + su.p3.y * grazing;
  var didRough = false;
  if (lake || rough < maxR) {
    if (allowSkipRough && !lake && rough >= su.p2.x) {
      textureStore(outTex, vec2i(t), vec4f(0.0, 0.0, 0.0, -1.0));
      return false;
    }
    didRough = su.p2.x > 0.0 && !lake && rough >= su.p2.x;
    let p = view.camPos.xyz + rayU * zv;
    let a = rough * rough;
    var R = reflect(-Vv, N);
    if (a > 0.003) {
      let onb = orthoBasis(N);
      let Ve = transpose(onb) * Vv;
      // Sample blue noise on the contiguous quad grid when 2x2 quad-sharing is active to preserve spatial spectrum & R2 sequence.
      let u = sampleNoise2(select(vec2i(t), vec2i(t >> vec2u(1u)), didRough), view.camUp.w);
      let trim = mix(0.92, 0.72, smoothstep(0.08, 0.35, rough));
      let H = onb * sampleVNDF(Ve, a, u * vec2f(trim, 1.0));
      let Rs = reflect(-Vv, H);
      R = select(R, Rs, dot(Rs, N) > 0.02);
    }
    let fadeR = 1.0 - smoothstep(su.p0.y + su.p3.y * grazing, maxR, rough);
    let hit = screenRay(p, N, R, zv, textureLoad(velTex, pix, 0).xy, queued && car, false);
    if (queued) {
      if (hit.conf < 0.98 && fadeR > 0.02) {
        // Two 14-bit coordinates, three flags and a signed octahedral normal.
        let key = t.x | (t.y << 14u) | select(0u, 1u << 28u, hit.dyn) | select(0u, 1u << 29u, lake)
                  | select(0u, 1u << 30u, car);
        let lit = hdr3(hit.c * view.preExp.x);
        nextRay = WorldRay(key, zv, pack2x16snorm(octEncode(R)), pack2x16float(vec2f(min(hit.dist, 1e4), fadeR)),
                           pack2x16float(lit.rg), pack2x16float(vec2f(lit.b, hit.conf)));
        missed = true;
        return didRough;
      }
    }
    storeRay(t, p, R, rough, fadeR, hit.dyn, hit.c, hit.conf, hit.dist, vec3f(0), 0.0);
  } else {
    // Keep matte pixels distinct from a traced miss. They have no history or neighbourhood to reconstruct.
    textureStore(outTex, vec2i(t), vec4f(0.0, 0.0, 0.0, -2.0));
  }
  return didRough;
}

// Keep the two parities in separate groups of 32 adjacent lanes.
fn tracePixel(id: vec2u, lane: u32, queued: bool) {
  var t = id;
  let pair = su.p3.z > 0.0;
  if (pair) {
    let y = (lane >> 2u) & 7u;
    let x = (lane & 3u) * 2u + ((y ^ (lane >> 5u) ^ u32(su.p3.w)) & 1u);
    t = (t & vec2u(0xfffffff8u)) + vec2u(x, y);
  }
  if (all(t < textureDimensions(outTex))) { _ = reflectAt(t, false, pair && lane >= 32u, queued); }
}
@compute @workgroup_size(8, 8) fn trace(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  tracePixel(id.xy, lane, false);
}
@compute @workgroup_size(8, 8) fn enqueueRows(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  let base = vec2u(0u, pending.row);
  if (su.p2.x <= 0.0) {
    tracePixel(base + id.xy, lane, true);
    flushRays(lane);
    return;
  }
  // Rotate the first rough ray in the quad. If that lane hits sky or
  // foliage, another reflective lane still samples the silhouette.
  let sel = u32(su.p2.y);
  var gotRough = false;
  for (var st = 0u; st < 4u; st++) {
    let k = (sel + st) & 3u;
    let t = base + id.xy * 2u + vec2u(k & 1u, k >> 1u);
    if (all(t < textureDimensions(outTex))) {
      if (reflectAt(t, gotRough, false, true)) { gotRough = true; }
    }
    flushRays(lane);
  }
}

// ---------------- the cars' ray-traced diffuse light (Medium, High, Ultra) ----------------
// One texel per 2 x 2 block of the half-resolution grid per frame (quarter resolution), cycling over 4 frames.
// Writes pre-exposed radiance (times view.preExp.x) so night GI stays well above FP16 subnormals.
${WGSL_GI_OFFSET}
// Sum lens patches analytically (irradiance / pi) and test one importance-sampled ray for visibility. Uniform
// rays rarely hit a lens and cause red fireflies. Subtract the lamp list's contribution to this car.
fn lensLight(p: vec3f, N: vec3f, car: i32, pick: f32) -> vec3f {
  let ci = carInst[car];
  let bt = transpose(instBasis(ci));
  let lp = bt * (p - instOrigin(ci)); let ln = bt * N;
  let root = u32(ci.c0.x);
  let count = u32(bodyData(root - 1u).x);
  var sum = vec3f(0.0); var total = 0.0; var u = pick; var to = vec3f(0.0);
  for (var k = 0u; k < count; k++) {
    let mid = bodyData(root - 3u - 2u * k); let face = bodyData(root - 2u - 2u * k);
    let d = mid.xyz - lp;
    let near = dot(ln, d); let turned = -dot(face.xyz, d);
    if (near <= 0.0 || turned <= 0.0) { continue; }
    let d2 = dot(d, d); let zone = i32(mid.w);
    var c = vec3f(0.0);
    if (zone == ${ZONE.TAILLIGHT} || zone == ${ZONE.RAINLIGHT}) {
      var cd = su.p4.x * lampLevel(ci.c1.w) + su.p4.y * ci.c0.w;
      if (zone == ${ZONE.RAINLIGHT}) { cd = su.p4.z * rainLed(ci.rig0.w, view.camPos.w); }
      // (the lamp list's cone: game.js _rearLights. The optics throw most of the light back into it: seen from the side or
      // from above, a lens is some 0.4 times as bright)
      let listed = smoothstep(${Math.cos(65 * Math.PI / 180).toFixed(4)}, ${Math.cos(20 * Math.PI / 180).toFixed(4)}, dot(d, vec3f(0.0, 0.0797, -0.9968)) * inverseSqrt(d2));
      c = vec3f(1.0, 0.025, 0.012) * (0.4 * cd * face.w * (1.0 - listed));
    } else {
      // (a headlamp's optics send its light down the road: next to none leaves the lens sideways)
      c = lampFace(zone, ci) * select(1.0, 0.0015, zone == ${ZONE.HEADLIGHT});
    }
    c *= near * turned / (d2 * (d2 + length(face.xyz) / PI));
    let w = c.r + c.g + c.b;
    if (w <= 0.0) { continue; }
    sum += c; total += w;
    // (one draw serves the whole walk: what is left of it is as even as it was)
    let share = w / total;
    if (u < share) { to = mid.xyz; u /= share; } else { u = (u - share) / (1.0 - share); }
  }
  if (total * view.preExp.x < 0.0005) { return vec3f(0.0); }
  let start = lp + ln * 0.03; let ray = to - start; let len = length(ray);
  // Any blocker suffices for a lamp. Its glass and other emitters transmit the light.
  let hidden = len > 0.05 && occCarBody(start, ray / len, len - 0.04, root, u32(car), 0.3).tri >= 0;
  return select(sum / PI, vec3f(0.0), hidden);
}
@compute @workgroup_size(8, 8) fn gi(@builtin(global_invocation_id) id: vec3u) {
  let od = textureDimensions(giOut);
  if (id.x >= od.x || id.y >= od.y) { return; }
  let hq = id.xy * 2u + vec2u(giOffset());
  let full = vec2i(view.size.xy);
  let pix = min(vec2i(hq) * 2, full - 1);
  let car = surfaceCar(textureLoad(gMaterial, pix, 0));
  if (car < 0 || car >= i32(ru.head.x)) { textureStore(giOut, vec2i(id.xy), vec4f(0.0)); return; }
  let zv = view.camRight.w / max(rawZ(pix), 1e-12);
  if (zv > 420.0) { textureStore(giOut, vec2i(id.xy), vec4f(0.0)); return; }
  let rayU = viewRay((vec2f(pix) + 0.5) / view.size.xy);
  let p = view.camPos.xyz + rayU * zv;
  let N = surfaceNormal(textureLoad(gNormal, pix, 0));
  let ro = p + N * (0.03 + zv * 0.002);
  let S = vec3f(view.size.xy, 1.0);
  worldCarFirst = true; lampless = true; originCar = 1u << u32(car);
  let n = max(i32(ru.opt.z), 1);
  // Angle step and temporal shift form one lattice. Each quarter-res
  // point returns every fourth frame. Avoid repeating the same spokes
  // within a frame or on that four-frame stride.
  let frame = f32(u32(view.camUp.w) & 4095u);
  var orbit = ${orbit(3, 0.7548776662, 0.5698402910, 0.7548777)};
  if (n == 5) { orbit = ${orbit(5, 0.062092, 0.287038, 0.4)}; }
  if (n == 6) { orbit = ${orbit(6, 0.991310, 0.447284, 0.30142)}; }
  if (n == 8) { orbit = ${orbit(8, 0.711181, 0.018098, 0.375)}; }
  let r = fract(sampleNoise2(vec2i(id.xy), 0.0) + frame * orbit.xy);
  let shift = 3u * u32(r.y * f32(n));
  // Reference renders can request more samples than fit in the permutation.
  let order = select(0u, u32(orbit.w), n == 3 || n == 5 || n == 6 || n == 8);
  var seq = (order << shift) | (order >> (3u * u32(n) - shift));
  let basis = orthoBasis(N);
  let o = toScreen(ro);
  var sum = vec3f(0.0);
  for (var j = 0; j < n; j++) {
    let i = select(f32(j), f32(seq & 7u), order != 0u); seq >>= 3u;
    let w = sampleCosHemisphere(basis, fract(r.x + i / f32(n)), fract(r.y + i * orbit.z));
    var L = vec3f(0.0);
    var done = false;
    let dv = screenSegment(o, ro, w, zv, 120.0);
    if (length(dv.xy * view.size.xy) > 1.0) {
      let h = traceHiZ(o * S, dv * S, min(i32(su.p0.z) / 2, 24), i32(su.p1.z));
      if (h.y > 0.5) {
        let q = o + dv * h.x;
        let hp = clamp(vec2i(q.xy * view.size.xy), vec2i(0), full - 1);
        let Nh = surfaceNormal(textureLoad(gNormal, hp, 0));
        let hvel = textureLoad(velTex, hp, 0).xy;
        let puv = lastPlace(q.xy, hvel);
        let take = dot(Nh, w) < 0.2 && puv.x >= 0.0;
        if (take) {
          // (something that gives light of its own, or is several times brighter than white: the ray asks the world, which
          // knows a car's lamp from the rest and leaves it out)
          L = prevLight(puv); done = luma(L) * view.preExp.x < 4.0 && !glows(q.xy);
        }
      }
    }
    if (!done) {
      giDraw = fract(r.yx * vec2f(7.0, 11.0) + i * vec2f(0.7549, 0.5698) + frame * vec2f(0.6180, 0.4142));
      L = traceWorld(ro, w, true);
      let T = canopyPass(ro, w, worldT);
      if (T < 1.0) {
        let up = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
        L = L * T + canopyRad(up) * (1.0 - T);
      }
    }
    let expM = max(view.preExp.x * 8.0, 1e-12);
    L *= min(1.0, 4.0 / max(luma(L) * expM, 1e-6));
    sum += L;
  }
  textureStore(giOut, vec2i(id.xy), vec4f(hdr3((sum / f32(n) + lensLight(p, N, car, fract(r.x + r.y * 7.0 + 0.5))) * view.preExp.x), zv));
}`;

const TEMPORAL_CS = /* wgsl */`
${WGSL_SHARED}
${WGSL_SSR_U}
${bindings({
  view: uniform('View'), su: uniform('SsrU'), cur: tex2d, hist: tex2d, velTex: tex2d,
  gDepth: depth2d, outTex: out16,
  velPrevTex: tex2d,  // the last resolved frame's motion vectors
  gNormal: tex2d,  // octahedral normal (xy) and roughness (z)
})}
${WGSL_VIEW_RAY}
${WGSL_TEMPORAL}
// SSR textures store pre-exposed radiance (nits * view.preExp.x), so multiplying by 8.0 puts values in exposure units [0, 1).
const EXP_SCALE = 8.0;
// Normalized tone compression in exposure units [0, 1) — invariant from midnight to noon and safe from itmc blow-up.
fn rayWeight(c: vec3f) -> f32 { return 1.0 / (1.0 + luma(max(c, vec3f(0.0))) * EXP_SCALE); }
fn tmc(c: vec3f) -> vec3f { let ce = max(c, vec3f(0.0)) * EXP_SCALE; return ce / (1.0 + luma(ce)); }
fn itmc(c: vec3f) -> vec3f {
  let l = luma(max(c, vec3f(0.0)));
  let cc = max(c, vec3f(0.0)) * min(1.0, 0.985 / max(l, 1e-6));
  return cc / (max(1.0 - luma(cc), 0.015) * EXP_SCALE);
}
fn tml(c: vec3f) -> f32 { let l = luma(max(c, vec3f(0.0))) * EXP_SCALE; return l / (1.0 + l); }
fn capRay(c: vec4f, cap: f32) -> vec4f {
  let l = tml(c.rgb);
  if (l <= cap) { return c; }
  let k = (cap / max(1.0 - cap, 0.015)) / max(l / max(1.0 - l, 0.015), 1e-6);
  return vec4f(c.rgb * k, c.a);
}
fn quadRay(q: vec2i) -> vec2i {
  if (su.p2.x <= 0.0) { return q; }
  let s = i32(su.p2.y);
  return (q & vec2i(-2)) + vec2i(s & 1, s >> 1);
}
// Manual bilinear tap of hist: strips the +2.0 dynamic flag BEFORE interpolating confidence alpha, avoiding alpha leaks.
struct HistSSR { val: vec4f, dyn: f32 }
fn sampleHist(puv: vec2f, od: vec2i, sc: i32) -> HistSSR {
  let fc = histCoord(puv, sc);
  let i0 = vec2i(floor(fc)); let fw = fc - floor(fc);
  var acc = vec4f(0.0); var wsum = 0.0; var dMax = 0.0;
  for (var k = 0; k < 4; k++) {
    let o = vec2i(k & 1, k >> 1);
    let p = clamp(i0 + o, vec2i(0), od - 1);
    var h = textureLoad(hist, p, 0);
    h = vec4f(hdr3(max(h.rgb, vec3f(0.0)) * view.preExp.z), h.a);
    let fl = step(1.5, h.a);
    h.a = max(h.a - 2.0 * fl, 0.0);
    let w = select(1.0 - fw.x, fw.x, o.x == 1) * select(1.0 - fw.y, fw.y, o.y == 1);
    acc += h * w; wsum += w;
    if (w > 0.2) { dMax = max(dMax, fl); }
  }
  return HistSSR(acc / max(wsum, 1e-6), dMax);
}
fn fits(p: vec2i, z: f32, n: vec3f, r: f32, tolerance: f32) -> bool {
  let pix = min(p * i32(su.p1.w), vec2i(view.size.xy) - 1);
  let d = textureLoad(gDepth, pix, 0);
  if (d <= 0.0 || abs(view.camRight.w / max(d, 1e-7) - z) >= z * tolerance) { return false; }
  let nr = textureLoad(gNormal, pix, 0);
  return abs(nr.z - r) <= 0.18 && dot(surfaceNormal(nr), n) > 0.85;
}
fn wideAvg(base: vec2i, z0: f32, n0: vec3f, r0: f32, cap: f32) -> vec4f {
  var s = vec4f(0.0); var ws = 0.0;
  let last = vec2i(textureDimensions(cur)) - 1;
  let missing = su.p2.x <= 0.0 && textureLoad(cur, min(base, last), 0).a < -0.5;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let dx = select(x * 2, x, missing);
    let dy = select(y * 2, y, missing && x == 0);
    let ti = clamp(base + vec2i(dx, dy), vec2i(0), last);
    var c = textureLoad(cur, ti, 0);
    if (c.a < -0.5 || !fits(ti, z0, n0, r0, 0.08)) { continue; }
    c.a -= 2.0 * step(1.5, c.a);
    c = capRay(c, cap);
    let w = rayWeight(c.rgb);
    s += c * w; ws += w;
  } }
  return s / max(ws, 1e-6);
}
@compute @workgroup_size(8, 8) fn resolve(@builtin(global_invocation_id) id: vec3u) {
  let od = vec2i(textureDimensions(outTex));
  let last = od - 1;
  let sc = i32(su.p1.w);
  let q = vec2i(id.xy);
  if (any(q >= od)) { return; }
  let ownRaw = textureLoad(cur, q, 0);
  // -1 is a shared sample in the trace and a lacquer marker after resolve. The blur
  // copies it through unchanged. Both blur and history sampling clamp confidence to zero.
  if (ownRaw.a < -1.5) { textureStore(outTex, q, vec4f(0.0, 0.0, 0.0, ownRaw.a + 2.0)); return; }
  let p0 = min(q * sc, vec2i(view.size.xy) - 1);
  let z0 = view.camRight.w / max(textureLoad(gDepth, p0, 0), 1e-7);
  let nr0 = textureLoad(gNormal, p0, 0);
  let n0 = surfaceNormal(nr0);
  let rayU = viewRay((vec2f(p0) + 0.5) * view.size.zw);
  let rough = select(nr0.z, 0.04, lakePixel(rayU.y, z0));
  let quad = quadRay(q);
  let isShared = su.p2.x > 0.0 && rough >= su.p2.x;
  let base = select(q, quad, isShared);
  let stride = select(1, 2, isShared);
  var centre = min(select(base, q, ownRaw.a >= -0.5), last);
  // At silhouettes the shared phase can land on the sky.
  if (isShared && ownRaw.a < -0.5 && textureLoad(cur, centre, 0).a < -0.5) {
    let first = q & vec2i(-2);
    for (var k = 0; k < 4; k++) {
      let t = min(first + vec2i(k & 1, k >> 1), last);
      if (textureLoad(cur, t, 0).a >= -0.5) { centre = t; break; }
    }
  }
  var l1 = 0.0; var l2 = 0.0; var nv = 0.0;
  var dynSelf = 0.0;
  let roughW = smoothstep(0.08, 0.24, rough);
  let sEdge = mix(0.5, 0.85, roughW);
  let sCorn = mix(0.25, 0.65, roughW);
  var m1 = vec4f(0.0); var m2 = vec4f(0.0); var mn = 0.0;
  var c0 = vec4f(0.0); var wsum = 0.0;
  var fb = vec4f(0.0); var fbw = 0.0;
  var peak = vec4f(0.0); var ps = 0.0; var fitsPeak = false;
  for (var i = 0; i < 9; i++) {
    let x = i % 3 - 1; let y = i / 3 - 1;
    let ti = select(clamp(base + vec2i(x, y)*stride, vec2i(0), last), centre, i == 4);
    var c = textureLoad(cur, ti, 0);
    if (c.a < -0.5) { continue; }
    let ok = i == 4 || fits(ti, z0, n0, nr0.z, 0.06);
    let fl = step(1.5, c.a);
    c.a -= 2.0 * fl;
    if (ok && (i == 4 || (su.p2.x <= 0.0 && ownRaw.a < -0.5))) { dynSelf = max(dynSelf, fl); }
    let sw = select(select(sEdge, sCorn, x != 0 && y != 0), 1.0, i == 4);
    nv += 1.0;
    let rw = rayWeight(c.rgb);
    let l = 1.0 - rw;
    if (l > l1) { peak = c; ps = sw; fitsPeak = ok; l2 = l1; l1 = l; } else { l2 = max(l2, l); }
    fb += c * (sw * rw); fbw += sw * rw;
    if (!ok) { continue; }
    let ct = vec4f(max(c.rgb, vec3f(0.0)) * (EXP_SCALE * rw), c.a);
    m1 += ct; m2 += ct * ct; mn += 1.0;
    c0 += c * (sw * rw); wsum += sw * rw;
  }
  // Only the brightest ray can exceed the limit. Adjust moments once, without a second gather. Alternating
  // pixels have fewer samples.
  let checker = su.p2.x <= 0.0 && su.p3.z > 0.0 && nv >= 4.0 && nv <= 5.0 && z0 > 1.8;
  let limit = mix(l2, l1, select(0.0, 0.38, checker));
  let cap = select(1.0, mix(1.0, limit, smoothstep(0.06, 0.14, rough)), nv >= 3.0);
  if (l1 > cap) {
    let c = capRay(peak, cap);
    let a = rayWeight(peak.rgb); let b = rayWeight(c.rgb);
    let add = (c * b - peak * a) * ps;
    let dw = (b - a) * ps;
    if (fitsPeak) {
      let before = vec4f(peak.rgb * (EXP_SCALE * a), peak.a);
      let afterCap = vec4f(c.rgb * (EXP_SCALE * b), c.a);
      m1 += afterCap - before; m2 += afterCap * afterCap - before * before;
      c0 += add; wsum += dw;
    }
    fb += add; fbw += dw;
  }
  if (wsum <= 1e-6) {
    c0 = fb; wsum = fbw;
    let cf = fb / max(fbw, 1e-6);
    m1 = vec4f(tmc(cf.rgb), cf.a); m2 = m1 * m1; mn = 1.0;
  }
  let mean = m1 / max(mn, 1.0);
  let sig = sqrt(max(m2 / max(mn, 1.0) - mean * mean, vec4f(0.0)));
  var curc = c0 / max(wsum, 1e-6);
  // A shared pixel has already gathered nine rays at stride two.
  let wideK = select(smoothstep(0.28, 0.44, rough), 0.0, isShared);
  var wide = curc; var wideReady = isShared;
  if (wideK > 0.01) {
    wide = wideAvg(quad, z0, n0, nr0.z, cap); wideReady = true;
    curc = mix(curc, wide, wideK);
  }
  var outc = curc;
  let rp = reprojectPixel(q, od, sc);
  // On a wet road the surface can move hundreds of pixels while its reflection stays still. Keep whichever
  // history agrees best with the new rays, surface motion or view direction.
  let uv0 = (vec2f(p0) + 0.5) * view.size.zw;
  let pcI = previousClip(rayU * 4.0e4);
  var puvI = uv0;
  var validI = pcI.w > 0.0 && rough < 0.5;
  if (validI) {
    puvI = ndcToUv(pcI.xy / pcI.w) + view.jitter.xy * vec2f(0.5, -0.5);
    let fI = histCoord(puvI, sc);
    validI = all(puvI > vec2f(0.0)) && all(puvI < vec2f(1.0)) && all(fI >= vec2f(-0.5)) && all(fI < vec2f(od) - 0.5);
  }
  if (su.p1.y < 0.5 && (rp.valid || validI)) {
    // (a wide lobe's rays differ by what they met, sky or tree line, not by error: clamping the history to 1.15
    // sigma of nine such rays let each frame's noise through. A rough reflection has no sharp image for a wider
    // band to smear.)
    let cSig = mix(1.35, 2.4, smoothstep(0.08, 0.25, rough));
    let lo = mean - sig * cSig - vec4f(0.002); let hi = mean + sig * cSig + vec4f(0.002);
    var hs: HistSSR; var h0t: vec4f; var ht: vec4f; var errS = 1e9;
    if (rp.valid) {
      hs = sampleHist(rp.puv, od, sc);
      h0t = vec4f(tmc(hs.val.rgb), hs.val.a);
      ht = clamp(h0t, lo, hi);
      errS = length(h0t.rgb - ht.rgb);
    }
    var still = false;
    if (validI) {
      let hsI = sampleHist(puvI, od, sc);
      let hI = vec4f(tmc(hsI.val.rgb), hsI.val.a);
      let hIc = clamp(hI, lo, hi);
      // (unless it is plainly the worse of the two: where both fit, as in the speckle of a fence mirrored in the
      // road, choosing by a hair between them took the surface's history half the time and kept that speckle alive)
      if (length(hI.rgb - hIc.rgb) <= errS + 0.03) { still = true; hs = hsI; h0t = hI; ht = hIc; }
    }
    var h = vec4f(itmc(ht.rgb), sat(ht.a));
    let hDyn = hs.dyn;
    let roughT = smoothstep(0.10, 0.30, rough);
    let spS = sat(rp.speed * dtScale60() / 40.0);
    var a = mix(mix(su.p1.x, 0.09, roughT), mix(0.45, 0.15, roughT), spS);
    var occ = 0.0;
    var rej = max(dynSelf, hDyn);
    if (still) {
      // (the image has moved by the camera's turning alone; under it the surface, whose roughness and tilt shape
      // the lobe, has been changed for another, so a seventh of the new frame is still let in at speed)
      let spI = sat(length((uv0 - puvI) * view.size.xy) * dtScale60() / 40.0);
      a = max(mix(mix(su.p1.x, 0.09, roughT), mix(0.45, 0.15, roughT), spI), mix(0.16, 0.1, roughT) * spS);
      // a car mirrored here a frame ago and a car mirrored here now: the one the camera follows, and its image is
      // history like any other (it was dropped each frame, and its reflection redrawn from single rays)
      rej = max(0.45 * abs(dynSelf - hDyn), 0.15 * min(dynSelf, hDyn));
    } else {
      let v = rp.vel;
      let ps = vec2i(textureDimensions(velPrevTex));
      let vp = textureLoad(velPrevTex, clamp(vec2i(rp.puv * vec2f(ps)), vec2i(0), ps - 1), 0).xy * prevDtScale();
      let dv = length((vp - v) * view.size.xy);
      occ = sat((dv - 2.0) / 2.0) * sat((dv / max(max(length(v * view.size.xy), length(vp * view.size.xy)), 1.0) - 0.45) / 0.25);
      rej = max(rej, occ);
    }
    let lJump = smoothstep(0.05, 0.22, length(h0t.rgb - ht.rgb));
    let aDyn = select(0.85, 0.96, hDyn > 0.5 && dynSelf < 0.5);
    let jumpK = select(0.72, 0.4, still);
    a = max(max(a, rej * aDyn), lJump * jumpK);
    let fresh = max(occ, hDyn * (1.0 - dynSelf));
    let meanLin = vec4f(itmc(mean.rgb), sat(mean.a));
    var start = mix(curc, meanLin, 0.6 * rej * (1.0 - wideK));
    if (fresh > 0.05) {
      if (!wideReady) { wide = wideAvg(quad, z0, n0, nr0.z, cap); }
      start = mix(start, wide, fresh);
    }
    outc = mix(h, start, a);
  }
  let cleanOut = finite4(outc, vec4f(0.0));
  textureStore(outTex, q, vec4f(hdr3(max(cleanOut.rgb, vec3f(0.0))), clamp(cleanOut.a, 0.0, 1.0) + 2.0 * dynSelf));
}`;

// Strides 1, 3, 7 collect the moving treeline. Reject by shading plane since depth fails at grazing angles.
// Pass one also copies centres to history to keep unqueued tiles identical across boundaries.
const blurCs = (stride) => /* wgsl */`
${WGSL_SHARED}
${WGSL_SSR_U}
${bindings({
  view: uniform('View'), su: uniform('SsrU'), src: tex2d, gDepth: depth2d, gNormal: tex2d,
  outTex: out16,
})}
${stride === 1 ? '@group(0) @binding(6) var histOut: texture_storage_2d<rgba16float, write>;' : ''}
${WGSL_VIEW_RAY}
fn rayWeight(c: vec3f) -> f32 { return 1.0 / (1.0 + luma(max(c, vec3f(0.0))) * 8.0); }
${stride === 1 ? `
${tileWriter(7)}
@compute @workgroup_size(8, 8) fn blur(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  let pix = vec2i(id.xy);` : tileEntry('blur', 6)}
  let od = vec2i(textureDimensions(outTex));
  let valid = all(pix < od);
  let q = min(pix, od - 1);
  let sc = i32(su.p1.w);
  let full = vec2i(view.size.xy) - 1;
  let c0 = textureLoad(src, q, 0);
  let dyn0 = step(1.5, c0.a);
  let a0 = max(c0.a - 2.0 * dyn0, 0.0);
  let p0 = min(q * sc, full);
  let nr0 = textureLoad(gNormal, p0, 0);
  let rough = nr0.z;
${stride === 1 ? `  queueTile(id.xy, lane, valid && a0 > 1e-4 && rough >= 0.09);
  if (!valid) { return; }
  textureStore(histOut, q, c0);` : '  if (!valid) { return; }'}
  let d0 = textureLoad(gDepth, p0, 0);
  let z0 = view.camRight.w / max(d0, 1e-12);
  let rayU = viewRay((vec2f(p0) + 0.5) * view.size.zw);
  let wet = sat(view.misc.w * 5.0);
  let blurK = ${stride === 1 ? 'smoothstep(0.09, 0.22, rough)' : 'smoothstep(mix(0.22, 0.1, wet), mix(0.36, 0.2, wet), rough)'};
  if (a0 <= 1e-4 || blurK <= 0.0 || d0 <= 0.0 || lakePixel(rayU.y, z0)) {
    textureStore(outTex, q, c0);
    return;
  }
  let n0 = surfaceNormal(nr0);
  let w0 = view.camPos.xyz + rayU * z0;
${stride === 1 ? '' : `  // Grazing incidence narrows the lobe across the reflection plane.
  let toEye = -normalize(rayU);
  let facing = clamp(dot(n0, toEye), 0.0, 1.0);
  let inPlane = n0 - toEye * facing;
  let tilt = vec2f(dot(inPlane, view.camRight.xyz), -dot(inPlane, view.camUp.xyz));
  let along = select(vec2f(0.0, 1.0), normalize(tilt), dot(tilt, tilt) > 1e-6);
  let across = vec2f(-along.y, along.x);
  let narrow = max(facing, 0.12);`}
  let zTerm = 0.015 * max(z0, 0.1);
  let rw0 = rayWeight(c0.rgb);
  var sum = vec4f(c0.rgb, a0) * rw0;
  var wsum = rw0;
  let crossWeight = mix(0.15, 1.0, smoothstep(0.1, 0.18, rough));
  // 8-tap hybrid axial + knight's-move kernel at full-res (spans across 2x2 quads with zero parity holes),
  // compact 3x3 at half-res.
  var offsFull = array<vec2i, 8>(
    vec2i(-1, 0), vec2i(1, 0), vec2i(0, -1), vec2i(0, 1),
    vec2i(-2, -1), vec2i(2, 1), vec2i(-1, 2), vec2i(1, -2));
  var offsHalf = array<vec2i, 8>(
    vec2i(-1, 0), vec2i(1, 0), vec2i(0, -1), vec2i(0, 1),
    vec2i(-1, -1), vec2i(1, 1), vec2i(-1, 1), vec2i(1, -1));
  for (var i = 0; i < 8; i++) {
    let off = select(offsHalf[i], offsFull[i], sc <= 1);
${stride === 1 ? '    let k = clamp(q + off, vec2i(0), od - 1);' : `    let o = vec2f(off) * ${stride}.0;
    let k = clamp(q + vec2i(round(along * dot(o, along) + across * (dot(o, across) * narrow))), vec2i(0), od - 1);
    if (all(k == q)) { continue; }`}
    let ck = textureLoad(src, k, 0);
    let dynK = step(1.5, ck.a);
    let ak = max(ck.a - 2.0 * dynK, 0.0);
    if (ak <= 1e-4) { continue; }
    let pk = min(k * sc, full);
    let dk = textureLoad(gDepth, pk, 0);
    if (dk <= 0.0) { continue; }
    let nrk = textureLoad(gNormal, pk, 0);
    let dw = view.camPos.xyz + viewRay((vec2f(pk) + 0.5) * view.size.zw) * (view.camRight.w / dk) - w0;
    let nk = surfaceNormal(nrk); let rk = nrk.z;
    let e = abs(dot(n0, dw)) / (zTerm + 0.35 * length(dw)) + abs(rk - rough) * ${stride === 1 ? '10.0' : '2.0'};
    let dn = sat(dot(nk, n0));
    ${stride === 1 ? 'let dn2 = dn * dn; let dn4 = dn2 * dn2; let wn = (dn4 * dn4) * dn4;' : 'let wn = dn * dn * dn;'}
    // (a smooth surface shows a passing car's edge; the lobe of a wet road spans it: rays that met the car and rays that
    // met the sky beside it are samples of one and the same reflection there)
    let wd = select(1.0, crossWeight, abs(dynK - dyn0) > 0.5);
    let kw = select(0.55, 0.80, i < 4) * blurK;
    let w = kw * exp(-e) * wn * wd * rayWeight(ck.rgb);
    sum += vec4f(ck.rgb, ak) * w;
    wsum += w;
  }
  let fin = finite4(sum / max(wsum, 1e-6), vec4f(c0.rgb, a0));
  textureStore(outTex, q, vec4f(hdr3(max(fin.rgb, vec3f(0.0))), clamp(fin.a, 0.0, 1.0) + 2.0 * dyn0));
}`;
// The lacquer's own two or three frames of history: the panel stands still under the eye while what it mirrors streams
// past, so the mean of the last frames is what a shutter would have seen of it. Held to the spread of this frame's
// rays around the pixel, or a dark thing just gone by would trail.
const SETTLE_CS = /* wgsl */`
${WGSL_SHARED}
${bindings({
  view: uniform('View'), raw: tex2d, hist: tex2d, velTex: tex2d, gMaterial: tex2d,
  lin: 'sampler', outTex: out16,
})}
fn squash(c: vec4f) -> vec4f { return vec4f(c.rgb / (1.0 + 8.0 * luma(c.rgb)), c.a); }
${tileEntry('settle', 7)}
  let full = vec2i(view.size.xy);
  if (any(pix >= full) || !coatedMat(textureLoad(gMaterial, pix, 0))) { return; }
  var m1 = vec4f(0.0); var m2 = vec4f(0.0); var n = 0.0; var c = vec4f(0.0);
  for (var i = 0; i < 9; i++) {
    let q = clamp(pix + vec2i(i % 3 - 1, i / 3 - 1), vec2i(0), full - 1);
    if (i != 4 && !coatedMat(textureLoad(gMaterial, q, 0))) { continue; }
    let s = squash(textureLoad(raw, q, 0));
    if (i == 4) { c = s; }
    m1 += s; m2 += s * s; n += 1.0;
  }
  m1 /= n;
  let sd = sqrt(max(m2 / n - m1 * m1, vec4f(0.0))) * 1.25 + 0.002;
  let puv = (vec2f(pix) + 0.5) * view.size.zw - textureLoad(velTex, pix, 0).xy;
  if (view.misc2.z == 0.0 && all(puv > vec2f(0.0)) && all(puv < vec2f(1.0))) {
    // (stored pre-exposed by last frame's exposure; the picture may be a pixel wider than the view)
    var h = textureSampleLevel(hist, lin, puv * view.size.xy / vec2f(textureDimensions(hist)), 0.0);
    h = squash(vec4f(hdr3(max(h.rgb, vec3f(0.0)) * view.preExp.z), h.a));
    if (h.a > 0.01) { c = mix(clamp(h, m1 - sd, m1 + sd), c, 0.36); }
  }
  textureStore(outTex, pix, vec4f(c.rgb / max(1.0 - 8.0 * luma(c.rgb), 0.004), c.a));
}`;
// Last frame's lit surfaces, from the lit target of the old render size into the new one (carryLit).
const CARRY_FS = /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var lin: sampler;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f { return textureSampleLevel(src, lin, in.uv, 0.0); }`;


class SSR {
  constructor() {
    this.enabled = true; this.maxRough = 0.46; this.grazing = 0.12; this.iterations = 56; this.textures = [];
    this.world = true;          // rays the screen cannot answer go on into the world (needs bindWorld)
    this.div = 2;               // scene pixels per reflection pixel: 2 = half resolution, 1 = full
    this.giRays = 1;            // ray-traced diffuse light: rays per quarter-res pixel (runGI)
    this.shareRough = 0;        // full resolution: roughness from which a 2 x 2 quad shares one ray per frame (0: off)
    this.phase = 0;             // which texel of each quad traces the shared ray this frame
    this._uboData = new Float32Array(20);
    this._rtData = new Float32Array(WING_AT + WINGS * MAX_CAR_OCC * WING_WORDS);
    this._rtData.masks = new Uint32Array(this._rtData.buffer, BINS_AT * 4, BINS * 8);
    this._rtData.swept = new Float32Array(6);
    this._farTop = 4200; this._rtData[11] = 4200;
    this._nearTop = 1e9; this._modelBounds = null; this.treeBase = 0;
    this.surroundings = new Surroundings();
    this.places = [];           // the cars the lighting pass knows, by their index in the car list (carProfile.js)
    this._carry = null;         // the old lit target to resample into the new one at the next run (carryLit)
    this._carried = null;       // the one the last run read, released at the next (that frame has been submitted)
  }
  async init() {
    const maxTex = gpu.device.limits.maxSampledTexturesPerShaderStage;
    this.prevVel = maxTex >= 17;
    this.volFog = maxTex >= 18;
    this.useBN = maxTex >= 19;
    this.ddgiBounce = maxTex >= 20;
    this.directZ = maxTex >= 21;
    const traceCode = traceCs(this), coatCode = traceCs(this, true);
    [this.pTiled, this.pCopy, this.pDown, this.pTrace, this.pTemporal, this.pBlur, this.pBlur3, this.pBlur7, this.pGI,
      this.pCarry, this.pLacquer, this.pSettle, this.pAround, this.pPanels,
      this.pScreen, this.pArgs, this.pWorld, this.pTiles] = await Promise.all([
      this.directZ && depthLevels('hiz-tiled', GATHER_Z, 'max(max(a,b),max(c,d))', 3, 2),
      computePassPipeline('hiz-first', hizCode(true, !this.directZ), 'down'),
      computePassPipeline('hiz-down', hizCode(false), 'down'),
      computePassPipeline('ssr-trace', traceCode, 'trace'),
      computePassPipeline('ssr-temporal', TEMPORAL_CS, 'resolve'),
      computePassPipeline('ssr-blur', blurCs(1), 'blur'),
      computePassPipeline('ssr-blur-3', blurCs(3), 'blur'),
      computePassPipeline('ssr-blur-7', blurCs(7), 'blur'),
      computePassPipeline('ssr-gi', traceCode, 'gi'),
      fullscreenPipeline('lit-carry', CARRY_FS, [{ format: HDR_FORMAT }]),
      computePassPipeline('lacquer', coatCode, 'lacquer'),
      computePassPipeline('lacquer-settle', SETTLE_CS, 'settle'),
      computePassPipeline('car-surrounding-rays', traceCode, 'around'),
      computePassPipeline('panel-access', coatCode, 'samplePanels'),
      computePassPipeline('ssr-screen', traceCode, 'enqueueRows'),
      computePassPipeline('ssr-dispatch', traceCode, 'rayDispatch'),
      computePassPipeline('ssr-world', traceCode, 'world'),
      computePassPipeline('coat-tiles', COAT_TILES, 'classify'),
      this.surroundings.init(),
    ]);
    this.ubo = uniformBuffer('ssr', 80);
    this.rtUbo = uniformBuffer('ssr-rt', this._rtData.byteLength);
    this._dummyView = texture('ssr-dummy', 'rgba16float', 1, 1, { usage: GPUTextureUsage.TEXTURE_BINDING }).createView();
    this.views = [this._dummyView, this._dummyView];
  }
  _freeQueue() {
    this.rayQueue?.destroy();
    this.rayQueue = this.gScreen = this.gArgs = this.gRays = null;
  }
  // Transient storage up to the start of run(), which clears the header.
  scratch() {
    if (!this.enabled || !this.world || !this.out || !this.gWorld) return null;
    if (!this.rayQueue) this._makeQueue();
    return this.rayQueue;
  }
  _makeQueue() {
    this.rows = rayRows(this.hw, this.hh);
    const bytes = HEADER + this.hw * this.rows * RAY_BYTES;
    const U = GPUBufferUsage;
    this.rayQueue = buffer('reflection-rays', bytes, U.STORAGE | U.INDIRECT | U.COPY_DST);
    const lists = this._giRes.map(r => r.with(12, this.rayQueue).with(13, this.rayQueue));
    this.gScreen = lists.map(r => entryBindGroup(this.pScreen, r, 'screen-reflections'));
    this.gArgs = entryBindGroup(this.pArgs, lists[0], 'ray-dispatch');
    this.gRays = lists.map(r => entryBindGroup(this.pWorld, r, 'world-reflections'));
  }
  _free() {
    this._freeQueue();
    this.tileJobs?.destroy();
    this.gTiles = this.coatTiles = this.tileJobs = null;
    for (const t of this.textures) t.destroy();
    this.textures = [];
    this.hiz = this.out = this.hist = null;
    this.depthPasses = this.gTrace = this.gTemporal = this.gBlur = this.gBlur3 = this.gBlur7 = this.gLacquer = this.gSettle = this.gAround = this.gGI = this._giRes = this._giTarget = null;
    this.views = [this._dummyView, this._dummyView];
  }
  resize(w, h, viewUbo, depthView, normalView, materialView, velView, litView, prevVelocity, hdrView) {
    this.resizePending = false;
    this._size = [w, h, viewUbo, depthView, normalView, materialView, velView, litView, prevVelocity, hdrView];
    this._free();
    this.w = w; this.h = h;
    this.hw = Math.max(1, Math.ceil(w / this.div)); this.hh = Math.max(1, Math.ceil(h / this.div));
    this.cleared = false;
    this.fresh = true;
    if (!this.enabled) return;
    const U = GPUTextureUsage;
    const levels = Math.min(HIZ_LEVELS, 1 + Math.floor(Math.log2(Math.max(w, h))));
    const first = this.directZ ? 1 : 0;
    this.hiz = texture('hiz', 'r32float', w >> first, h >> first, { mips: levels - first, usage: U.TEXTURE_BINDING | U.STORAGE_BINDING });
    this.levels = levels;
    // Two finished surfaces alternate with the velocity history. The previous
    // surface is the lacquer history, the current one's rough mip doubles as
    // scratch for the trace and spatial filter. No copies after either pass.
    const usage = U.TEXTURE_BINDING | U.STORAGE_BINDING | U.RENDER_ATTACHMENT;
    const mk = (label, w = this.hw, h = this.hh, mips = 1) => texture(label, 'rgba16float', w, h, { usage, mips });
    this.out = mk('ssr-out'); this.hist = mk('ssr-hist');
    const refl = [0, 1].map(i => mk('reflections-' + i, this.hw * this.div, this.hh * this.div, this.div));
    this.views = refl.map(t => t.createView());
    const mip = (m) => refl.map(t => t.createView({ baseMipLevel: m, mipLevelCount: 1 }));
    const coat = mip(0), rays = this.div === 1 ? coat : mip(1);
    // Settle reads only freshly traced coated pixels. Borrow the scene HDR
    // target until atmosphere clears it when the rough filters run at half size.
    const raw = this.div === 1 ? this.out.createView() : hdrView;
    this.textures = [this.hiz, this.out, this.hist, ...refl];
    const mipView = (m) => this.hiz.createView({ baseMipLevel: m - first, mipLevelCount: 1 });
    this.depthPasses = [];
    const add = (pipe, m, resources) => this.depthPasses.push({
      pipe, group: bindGroup(pipe, 0, resources), w: Math.max(1, w >> m), h: Math.max(1, h >> m),
    });
    const tiled = this.directZ && ((w | h) & 7) === 0;
    if (tiled) {
      add(this.pTiled, 1, [depthView, sampler('nearest'), mipView(1), mipView(2), mipView(3)]);
    } else {
      add(this.pCopy, 1, this.directZ ? [depthView, mipView(1)] : [depthView, mipView(1), mipView(0)]);
    }
    for (let m = tiled ? 4 : 2; m < levels; m++) add(this.pDown, m, [mipView(m - 1), mipView(m)]);
    this.tileJobs = tileBuffer('reflection-tiles', w, h);
    this.coatTiles = this.tileJobs;
    this.gTiles = bindGroup(this.pTiles, 0, [materialView, this.coatTiles]);
    const lin = sampler('linear'), hizAll = this.hiz.createView(), bn = this.useBN ? lightTableView() : null;
    this._giRes = rays.map((ray) => [viewUbo, this.ubo, hizAll, normalView, materialView, litView, lin, ray, velView, this.prevVel ? prevVelocity : null, null, bn, null, null, this.surroundings.table, this.coatTiles, depthView]);
    this.gTrace = this._giRes.map((r) => entryBindGroup(this.pTrace, r, 'ssr-trace'));
    this.gLacquer = entryBindGroup(this.pLacquer, this._giRes[0].with(7, raw), 'lacquer');
    this.gSettle = coat.map((dst, i) => bindGroup(this.pSettle, 0, [viewUbo, raw, coat[1 - i], velView, materialView, lin, dst, this.coatTiles]));
    this.surroundings.bind(viewUbo);
    this.gAround = entryBindGroup(this.pAround, this._giRes[0].with(10, this.surroundings.raysView), 'car-surrounding-rays');
    this.gGI = null; this._giTarget = null;
    this.gTemporal = rays.map(trace => bindGroup(this.pTemporal, 0, [viewUbo, this.ubo, trace, this.hist, velView, depthView, this.out, prevVelocity, normalView]));
    this.gBlur = rays.map(t => bindGroup(this.pBlur, 0, [viewUbo, this.ubo, this.out, depthView, normalView, t, this.hist, this.tileJobs], 'ssr-blur'));
    this.gBlur3 = rays.map(t => bindGroup(this.pBlur3, 0, [viewUbo, this.ubo, t, depthView, normalView, this.out, this.tileJobs], 'ssr-blur-3'));
    this.gBlur7 = rays.map(t => bindGroup(this.pBlur7, 0, [viewUbo, this.ubo, this.out, depthView, normalView, t, this.tileJobs], 'ssr-blur-7'));
  }
  // A new render size at the same display size (renderer.resize, after resize here): tex, the old lit target, holds
  // last frame's lit surfaces, which the next run resamples into the new one before the rays read it. Taken over: it is
  // destroyed once used. (A second resize before that frame: the pending one is the one rendered into, tex is not.)
  carryLit(tex) {
    if (this._carry || !this.enabled || !this.pCarry) { tex.destroy(); return; }
    this._carry = { tex, group: bindGroup(this.pCarry, 0, [tex, sampler('linear')], 'lit-carry') };
  }
  setQuality(enabled, div, defer = false) {
    enabled = !!enabled;
    const changed = enabled !== this.enabled || (enabled && div !== this.div);
    this.enabled = enabled;
    this.div = div;
    if (!this.world && this.rayQueue) this._freeQueue();
    this.resizePending ||= changed;
    if (!defer && this.resizePending && this._size) this.resize(...this._size);
    return changed;
  }
  _ddgiDummy() {
    if (!this._ddDummy) {
      this._ddDummy = unscoped(() => [uniformBuffer('ssr-ddgi-u', 128),
        texture('ssr-ddgi-dummy', 'rgba16float', 1, 1, { layers: 1, usage: GPUTextureUsage.TEXTURE_BINDING }).createView({ dimension: '2d-array' }),
        storageBuffer('ssr-ddgi-meta', 32)]);
    }
    return this._ddDummy;
  }
  // res: { rt, cars, terrain, farfield, shadows, atmosphere, clouds, lights, signTex, ddgi, vol }
  bindWorld(res) {
    const C = res.cars;
    this.cars = C;
    // 17 m canopy + rounding on far land, 30 cm trace bias + rounding nearby.
    this._farTop = topOf(res.farfield?.tex?.cpu?.farH || res.terrain?.cpu?.farH, 24.0, 4200);
    this._nearTop = topOf(res.terrain?.cpu?.nearH, 1.3, 1e9);
    this._modelBounds = C?.blas?.bounds || null;
    if (!res.rt || !res.rt.scene || !C || !C.blas || !res.signTex) { this.gWorld = null; return; }
    const T = res.terrain, F = res.farfield, A = res.atmosphere, L = res.lights, D = res.ddgi;
    this._lakeY = F?.data?.[7] ?? -1e6;
    this.gWorldGI = null;
    this.venueBase = res.rt.triBase; this.treeBase = res.rt.treeBase || 0;
    this._worldList = [
      this.rtUbo, res.rt.scene, res.signTex, C.blas.data, C.liveryBuf, C.bodyBuf, null,
      T.heightNear, T.nearInfo, F.ubo, F.pyrView, T.normalFar, T.forest, F.horizonView,
      res.shadows.ubo, res.shadows.arrayView, sampler('shadow'), A.irrSkyView, A.ubo, A.skyTex,
      res.clouds.domeView, sampler('linearRepeat'), L.ubo, L.staticBuf, L.cellBuf,
      ...(this.volFog ? [res.vol.mediumView, res.vol.ubo] : []),
    ];
    this.gWorld = entryBindGroup(this.pTrace, this._worldList, 'ssr-world', 1);
    this.gAroundWorld = entryBindGroup(this.pAround, this._worldList, 'surroundings-world', 1);
    this._worldList[27] = C.blas.panels;
    this.gPanelEmpty = bindGroup(this.pPanels, 0, []);
    this.gPanels = entryBindGroup(this.pPanels, this._worldList, 'panel-access', 1);
    this.gLacquerWorld = entryBindGroup(this.pLacquer, this._worldList, 'lacquer-world', 1);
    this.gScreenWorld = entryBindGroup(this.pScreen, this._worldList, 'screen-params', 1);
    this.gRaysWorld = entryBindGroup(this.pWorld, this._worldList, 'world-params', 1);
    this._ddgiReady = !!(this.ddgiBounce && D && D.ready);
    if (this.ddgiBounce) {
      const ddList = this._ddgiReady ? [D.ubo, D.irrView, D.tex.meta] : this._ddgiDummy();
      this.gLacquerGI = bindGroup(this.pLacquer, 2, ddList, 'lacquer-ddgi');
      this.gAroundGI = bindGroup(this.pAround, 2, ddList, 'surroundings-ddgi');
      this.gRaysGI = bindGroup(this.pWorld, 2, ddList, 'world-ddgi');
      this.gDDGIGI = bindGroup(this.pGI, 2, ddList, 'ssr-gi-ddgi');
    }
  }
  // reset: the temporal pass starts again; cut: last frame's view is not this one's (a camera cut), so the rays take
  // nothing from the screen. A reset that is no cut keeps the screen only where last frame's lit surfaces were carried
  // into a new target (carryLit): otherwise that target is new and empty.
  run(enc, latest, reset, cut = reset, centre, sunSin = 1) {
    if (this._carried) { this._carried.destroy(); this._carried = null; }
    const carried = !!this._carry;
    if (carried) {
      const { tex, group } = this._carry;
      this._carry = null; this._carried = tex;
      drawFullscreen(enc, this.pCarry, [this._size[7]], [group], 'lit-carry', [0, 0, 0, 1]);
    }
    if (!this.enabled || !this.out) return;
    const d = gpu.device, C = this.cars;
    const queued = this.scratch();
    const share = queued && this.div === 1 ? this.shareRough * Math.sqrt(Math.min(1, 1080 / this.h)) : 0;
    this.phase = (this.phase + 1) & 3;
    const iters = this.div === 1 ? Math.min(this.iterations, 64) : this.iterations;
    const u = this._uboData;
    u[0] = this.maxRough; u[1] = this.maxRough * 0.72; u[2] = iters; u[3] = 0.25;
    u[4] = 0.14; u[5] = reset || this.fresh ? 1 : 0; u[6] = this.levels - 1; u[7] = this.div;
    u[8] = share; u[9] = [0, 3, 1, 2][this.phase]; u[10] = this._lakeY ?? -1e6;
    u[12] = cut || (reset && !carried) ? 1 : 0; u[13] = this.grazing;
    // Keep the first frame, small targets and sharp puddles fully sampled.
    u[14] = this.div === 2 && !u[5] && !u[12] && this.h >= 600
      ? Math.max(0.11, 0.11 * Math.sqrt(1080 / this.h)) : 0;
    u[15] = this.phase & 1;
    const dim = rearLampScale(sunSin);
    u[16] = tailLampCd(1, 0, dim); u[17] = tailLampCd(0, 1, dim); u[18] = 300 * dim;
    u[19] = queued ? this.rows : 0;
    d.queue.writeBuffer(this.ubo, 0, u);
    const ru = this._rtData;
    ru[0] = Math.min(C?.visible ?? 0, MAX_CAR_OCC); ru[1] = C?.blas?.triBase ?? 0; ru[2] = C?.count ?? 0; ru[3] = this.world ? 1 : 0;
    ru[4] = this._nearTop; ru[5] = this.treeBase; ru[6] = this.giRays; ru[7] = this._ddgiReady ? 1 : 0;
    ru[8] = this.venueBase ?? 0; ru[9] = 0; ru[10] = 0; ru[11] = this._farTop;
    const around = this.gWorld && this.places.length ? this.surroundings.plan(this.places, C.body, C.body.length / C.count, centre ?? [0, 0, 0], u[5] > 0) : [];
    d.queue.writeBuffer(this.rtUbo, 0, ru, 0, packCars(ru, C, this._modelBounds, centre, around));
    if (!this.gWorld) {
      if (!this.cleared) { clearTextures(enc, 'ssr-clear', this.textures.slice(1)); this.surroundings.clear(enc); this.cleared = true; }
      return;
    }
    this.cleared = false;
    this.fresh = false;
    const tile = share > 0 ? 16 : 8;
    if (queued) enc.clearBuffer(this.rayQueue, 0, HEADER);
    enc.clearBuffer(this.tileJobs, 0, 16);
    let c = enc.beginComputePass({ label: 'ssr' });
    for (const p of this.depthPasses) dispatch2D(c, p.pipe, p.group, p.w, p.h, 16, 16);
    if (queued) {
      // Dispatch boundaries order the shared list and its indirect arguments.
      // A new row batch may overwrite the list once the previous rays finish.
      for (let y = 0; y < this.hh; y += this.rows) {
        c.setPipeline(this.pScreen); c.setBindGroup(0, this.gScreen[latest]); c.setBindGroup(1, this.gScreenWorld);
        c.dispatchWorkgroups(Math.ceil(this.hw / tile), Math.ceil(Math.min(this.rows, this.hh - y) / tile));
        c.setPipeline(this.pArgs); c.setBindGroup(0, this.gArgs); c.dispatchWorkgroups(1);
        c.setPipeline(this.pWorld); c.setBindGroup(0, this.gRays[latest]); c.setBindGroup(1, this.gRaysWorld);
        if (this.ddgiBounce) c.setBindGroup(2, this.gRaysGI);
        c.dispatchWorkgroupsIndirect(this.rayQueue, 0);
      }
    } else {
      c.setPipeline(this.pTrace); c.setBindGroup(0, this.gTrace[latest]); c.setBindGroup(1, this.gWorld);
      c.dispatchWorkgroups(Math.ceil(this.hw / 8), Math.ceil(this.hh / 8));
    }
    dispatch2D(c, this.pTemporal, this.gTemporal[latest], this.hw, this.hh);
    dispatch2D(c, this.pBlur, this.gBlur[latest], this.hw, this.hh);
    // Outside the queued tiles both textures still hold the same unfiltered values.
    c.setPipeline(this.pBlur3); c.setBindGroup(0, this.gBlur3[latest]); c.dispatchWorkgroupsIndirect(this.tileJobs, 0);
    c.setPipeline(this.pBlur7); c.setBindGroup(0, this.gBlur7[latest]); c.dispatchWorkgroupsIndirect(this.tileJobs, 0);
    // The clear coat reuses the blur list. Only this hand-off needs
    // another pass to reset its indirect count.
    c.end();
    enc.clearBuffer(this.coatTiles, 0, 16);
    if (this.gPanels) enc.clearBuffer(C.blas.panels, 0, 4);
    c = enc.beginComputePass({ label: 'lacquer' });
    dispatch2D(c, this.pTiles, this.gTiles, this.w, this.h);
    c.setPipeline(this.pLacquer); c.setBindGroup(0, this.gLacquer); c.setBindGroup(1, this.gLacquerWorld);
    if (this.ddgiBounce) c.setBindGroup(2, this.gLacquerGI);
    for (let i = 0; i < 2; i++) {
      if (i) { c.setPipeline(this.pSettle); c.setBindGroup(0, this.gSettle[latest]); }
      c.dispatchWorkgroupsIndirect(this.coatTiles, 0);
    }
    if (this.gPanels) {
      c.setPipeline(this.pPanels); c.setBindGroup(0, this.gPanelEmpty); c.setBindGroup(1, this.gPanels);
      c.dispatchWorkgroups(PANEL_JOBS);
    }
    if (around.length) {
      c.setPipeline(this.pAround); c.setBindGroup(0, this.gAround); c.setBindGroup(1, this.gAroundWorld);
      if (this.ddgiBounce) c.setBindGroup(2, this.gAroundGI);
      c.dispatchWorkgroups(RAYS / 64, around.length);
      this.surroundings.filter(c, around.length);
    }
    c.end();
  }
  runGI(enc, target) {
    if (!this.enabled || !this.out || !this.gWorld || !this._giRes) return false;
    if (this._giTarget !== target) {
      this._giTarget = target;
      this.gGI = entryBindGroup(this.pGI, this._giRes[0].with(10, target.createView()), 'ssr-gi');
    }
    if (!this.gWorldGI) this.gWorldGI = entryBindGroup(this.pGI, this._worldList, 'ssr-gi-world', 1);
    const c = enc.beginComputePass({ label: 'rtgi' });
    c.setPipeline(this.pGI); c.setBindGroup(0, this.gGI); c.setBindGroup(1, this.gWorldGI);
    if (this.ddgiBounce) c.setBindGroup(2, this.gDDGIGI);
    c.dispatchWorkgroups(Math.ceil(target.width / 8), Math.ceil(target.height / 8));
    c.end();
    return true;
  }
}

export { SSR };
