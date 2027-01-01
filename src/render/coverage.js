// Single-sample car rasterization. In both the primary view and the mirrors,
// discard triangles whose projected bounds contain no pixel centre.
// Shadow maps and ray tracing have different sampling domains.
import { bindings, uniform, read, readWrite } from './bindings.js';
import { gpu, buffer, bindGroup, entryBindGroup, computePassPipeline } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_SCAN } from './common.js';
import { LOD_COUNT, PACK_LOD } from './carlod.js';
import { WGSL_TYRE } from './tyreshape.js';

const ORDERED = ['mark', 'scan', 'scatter'];
const MIN_ORDERED = 360000; // rigid indices. Small bodies cost less to draw directly.
const MAX_SCRATCH = 64 * 1024 * 1024, GROUP = 64, MIN_WHEEL = 4096;
// Whether a triangle (clip-space corners a, b, c) can cover a pixel centre. lm and hm (0.5 plus and minus a margin)
// pad the subpixel raster rounding of its bounds on both sides (clipping at the viewport also removes the roof, floor
// and rear in an onboard camera); pad pads the box of the centres inside them. Needs the View as view.
const WGSL_COVER = /* wgsl */`
fn covers(a: vec4f, b: vec4f, c: vec4f, lm: f32, hm: f32, pad: f32, skip: u32) -> bool {
  if (max(a.w, max(b.w, c.w)) < view.camRight.w - 0.002) { return false; }
  if (min(a.w, min(b.w, c.w)) < view.camRight.w) { return true; }
  let x = a.xy / a.w; let y = b.xy / b.w; let z = c.xy / c.w;
  let scale = 0.5 * view.size.xy;
  let lo = (min(x, min(y, z)) + 1.0) * scale;
  let hi = (max(x, max(y, z)) + 1.0) * scale;
  let first = max(ceil(lo - lm), vec2f(0.0));
  let last = min(floor(hi - hm), view.size.xy - 1.0);
  if (any(first > last)) { return false; }
  if (skip != 0u) {
    // Intersect the repeated 4x4 sample tile with the integer bounds.
    // Clip Y points up, fragment Y down. Every row/column repeats after
    // four pixels. Shift a second copy into the first to cover wraparound.
    let span = min(vec2u(last - first), vec2u(3u));
    let x = u32(first.x) & 3u;
    let y = u32(view.size.y - 1.0 - last.y) & 3u;
    let cols = ((((2u << span.x) - 1u) * 0x11111111u) << x) >> 4u;
    let rows = (((0xffffu >> (12u - 4u * span.y)) * 0x10001u) << (4u * y)) >> 16u;
    if ((rows & cols & ~skip) == 0u) { return false; }
  }
  // The pixel centres inside the AABB form a second, usually much
  // smaller rectangle. Test its support on all three edge normals.
  // Pad it by a subpixel margin too. Rounding each vertex can move
  // any convex combination by at most that margin.
  let mid = (first + last + 1.0) * 0.5;
  let halfBox = (last - first) * 0.5 + pad;
  let u = (x + 1.0) * scale - mid;
  let v = (y + 1.0) * scale - mid;
  let w = (z + 1.0) * scale - mid;
  let xs = vec3f(u.x, v.x, w.x);
  let ys = vec3f(u.y, v.y, w.y);
  let edge = xs * ys.yzx - ys * xs.yzx;
  let pads = abs(ys - ys.yzx) * halfBox.x + abs(xs - xs.yzx) * halfBox.y;
  return all(edge >= -pads) || all(edge <= pads);
}`;

const WGSL_EMIT = /* wgsl */`var<workgroup> count: atomic<u32>;
var<workgroup> base: u32;
// Appends the kept triangles to dest with one reservation per workgroup (called from uniform control flow).
fn emit(keep: bool, tri: vec3u, lid: u32, i: u32) {
  var offset = 0u;
  if (keep) { offset = atomicAdd(&count, 3u); }
  workgroupBarrier();
  if (lid == 0u) {
    let n = atomicLoad(&count);
    if (n != 0u) { base = draws[i].start + atomicAdd(&draws[i].indices, n); }
  }
  workgroupBarrier();
  if (keep) {
    let t = base + offset;
    dest[t] = tri.x; dest[t + 1u] = tri.y; dest[t + 2u] = tri.z;
  }
}
`;

// Car bodies (filterMain: the car's pose rows in rows) and wheels (filterWheel: each wheel's matrix and its tyre's load
// in rows after the bodies), compacted into one indirect draw each.
const FILTER = /* wgsl */`
${WGSL_VIEW}
${WGSL_COVER}
struct Draw { indices: atomic<u32>, instances: u32, start: u32, base: i32, first: u32, pose: u32 }
${bindings({
  view: uniform('View'), vertex: read('array<vec4f>'), // two vec4s per vertex, position.xyz first
  source: read('array<u32>'), rows: read('array<vec4f>'),
  dest: readWrite('array<u32>'), draws: readWrite('array<Draw>'), marks: readWrite('array<vec2u>'),
})}

fn clip(x: vec4f, y: vec4f, z: vec4f, p: vec3f) -> vec4f {
  return projectLocal(view.viewProj, localPoint(x, y, z, p, view.camPos.xyz, view.eyeLo.xyz));
}
${WGSL_TYRE}
${WGSL_EMIT}
fn triangle(j: u32) -> vec3u { return vec3u(source[j], source[j + 1u], source[j + 2u]); }
fn rigidVisible(tri: vec3u, packed: u32) -> bool {
  let m = packed & 65535u;
  let x = rows[m]; let y = rows[m + 1u]; let z = rows[m + 2u];
  return covers(clip(x, y, z, vertex[tri.x * 2u].xyz), clip(x, y, z, vertex[tri.y * 2u].xyz),
                clip(x, y, z, vertex[tri.z * 2u].xyz), 0.52, 0.48, 0.02, packed >> 16u);
}
@compute @workgroup_size(${GROUP})
fn filterMain(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lid: u32) {
  let j = gid.x * 3u;
  var keep = false; var tri = vec3u(0);
  if (j < arrayLength(&source)) { tri = triangle(j); keep = rigidVisible(tri, draws[gid.y].pose); }
  emit(keep, tri, lid, gid.y);
}
// The camera car needs stable index order at tied depths. Mark one
// bit per triangle, scan the population counts, then scatter by rank.
var<workgroup> selected: array<atomic<u32>, ${GROUP/32}>;
@compute @workgroup_size(${GROUP})
fn mark(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lid: u32) {
  let j = gid.x * 3u;
  if (j < arrayLength(&source) && rigidVisible(triangle(j), draws[0].pose)) { atomicOr(&selected[lid >> 5u], 1u << (lid & 31u)); }
  workgroupBarrier();
  if ((lid & 31u) == 0u && j < arrayLength(&source)) { marks[gid.x >> 5u].x = atomicLoad(&selected[lid >> 5u]); }
}
// One strip per lane, up to ~67 words for the largest car.
${WGSL_SCAN}
@compute @workgroup_size(256)
fn scan(@builtin(local_invocation_index) lid: u32) {
  let n = (arrayLength(&source) + 95u) / 96u;
  let batch = (n + 255u) / 256u;
  let i0 = batch * lid; let i1 = min(i0 + batch, n);
  var t = 0u;
  for (var i = i0; i < i1; i++) { t += countOneBits(marks[i].x); }
  var start = exclusive256(t, lid);
  if (lid == 255u) { atomicStore(&draws[0].indices, (start + t) * 3u); }
  for (var i = i0; i < i1; i++) { marks[i].y = start; start += countOneBits(marks[i].x); }
}
@compute @workgroup_size(128)
fn scatter(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x * 3u;
  if (i >= arrayLength(&source)) { return; }
  let block = marks[g.x >> 5u];
  let bit = 1u << (g.x & 31u);
  if ((block.x & bit) == 0u) { return; }
  let p = draws[0].start + 3u * (block.y + countOneBits(block.x & (bit - 1u)));
  dest[p] = source[i]; dest[p + 1u] = source[i + 1u]; dest[p + 2u] = source[i + 2u];
}
@compute @workgroup_size(${GROUP})
fn filterWheel(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lid: u32) {
  let j = gid.x * 3u;
  var keep = false; var tri = vec3u(0);
  let packed = draws[gid.y].pose; let m = packed & 65535u;
  let r0 = rows[m]; let r1 = rows[m + 1u]; let r2 = rows[m + 2u]; let load = rows[m + 8u]; let plane = rows[m + 10u];
  if (j + 2u < arrayLength(&source)) {
    tri = triangle(j);
    let a = tyreShape(vertex[tri.x * 2u].xyz, plane, load);
    let b = tyreShape(vertex[tri.y * 2u].xyz, plane, load);
    let c = tyreShape(vertex[tri.z * 2u].xyz, plane, load);
    keep = covers(clip(r0, r1, r2, a), clip(r0, r1, r2, b), clip(r0, r1, r2, c), 0.52, 0.48, 0.02, packed >> 16u);
  }
  emit(keep, tri, lid, gid.y);
}`;

// Make the decision once, before creating either storage binding. Lower
// LODs, glass and wheels keep the ordinary index/vertex-only buffers.
function canFilterBody(model, part, vertexBytes, limits) {
  if (!model || !limits || part.zones.length <= 65536 || !(part.indices instanceof Uint32Array)) return false;
  const n = part.indices.length;
  // Split normals and UV seams can make a model vertex-heavy even before
  // 200k triangles (the open-wheel body has over 150k input vertices).
  const dense = n >= 600000 || (n >= 360000 && vertexBytes >= 4 * 1024 * 1024);
  return dense && n % 3 === 0 && n * 4 <= MAX_SCRATCH
    && Math.max(n * 4, vertexBytes) <= limits.maxStorageBufferBindingSize
    && Math.ceil(n / (3 * GROUP)) <= limits.maxComputeWorkgroupsPerDimension
    && !model.articulations?.some(a => a.part === 0) && model.wiper?.arm !== 0 && model.wiper?.blade !== 0;
}

// Stable partition of the uploaded index list only. Mixing a single moving
// corner into a triangle is sufficient to keep it on the full rig path.
function partitionBody({ indices, parts }) {
  if (!parts) return { indices, rigidCount: indices.length };
  let rigidCount = 0;
  for (let i = 0; i < indices.length; i += 3) {
    if (!(parts[indices[i]] | parts[indices[i + 1]] | parts[indices[i + 2]])) rigidCount += 3;
  }
  if (rigidCount === 0 || rigidCount === indices.length) return { indices, rigidCount };
  const out = new Uint32Array(indices.length);
  let fixed = 0, moving = rigidCount;
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i], b = indices[i + 1], c = indices[i + 2];
    const rigged = parts[a] | parts[b] | parts[c];
    const j = rigged ? moving : fixed;
    out[j] = a; out[j + 1] = b; out[j + 2] = c;
    if (rigged) moving += 3;
    else fixed += 3;
  }
  return { indices: out, rigidCount };
}

// The seat rarely leaves this cone. Discard a rigid triangle only if
// all corners lie beyond the same plane. Keep the full mesh for other
// views, moving parts, and every shadow and reflection.
const TAN_X = 3.1, TAN_Y = 1.40, REAR = 0.105, TILT = 0.10;
function cabinIndices(eye, p, indices, n) {
  if (!eye || !n) return null;
  const [x, y, z] = eye, flags = new Uint8Array(p.length / 3);
  for (let i = 0; i < p.length; i += 3) {
    const t = z + REAR - p[i + 2], u = p[i] - x, v = p[i + 1] - y + TILT * t;
    flags[i / 3] = (u < -TAN_X * t) | (u > TAN_X * t) << 1 | (v < -TAN_Y * t) << 2 | (v > TAN_Y * t) << 3 | (t < 0) << 4;
  }
  const kept = new Uint32Array(n);
  let size = 0;
  for (let i = 0; i < n; i += 3) {
    const a = indices[i], b = indices[i + 1], c = indices[i + 2];
    if (flags[a] & flags[b] & flags[c]) continue;
    kept[size++] = a; kept[size++] = b; kept[size++] = c;
  }
  // Keep runs of 32 triangles together for vertex reuse. Bin near to
  // far for early Z, stable within 5 cm bands. Keep more distant panels in
  // source order to preserve the original winner of coplanar depth ties.
  const cluster = 32 * 3, bins = new Uint32Array(19), rank = new Uint8Array(Math.ceil(size / cluster));
  for (let i = 0; i < size; i += cluster) {
    const end = Math.min(i + cluster, size);
    let sum = 0;
    for (let j = i; j < end; j++) {
      const t = 3 * kept[j], u = p[t] - x, v = p[t + 1] - y, w = p[t + 2] - z;
      sum += Math.sqrt(u * u + v * v + w * w);
    }
    const k = Math.min(bins.length - 1, Math.round(20 * sum / (end - i)));
    rank[i / cluster] = k;
    bins[k] += end - i;
  }
  const out = new Uint32Array(size);
  for (let i = 1; i < bins.length; i++) bins[i] += bins[i - 1];
  for (let j = rank.length - 1; j >= 0; j--) {
    const i = j * cluster, len = Math.min(size - i, cluster);
    const offset = bins[rank[j]] -= len;
    for (let k = 0; k < len; k++) out[offset + k] = kept[i + k];
  }
  return out;
}

// The visible frustum is inside the cone if both the camera and
// the four corner rays are inside. Include jitter and a 2 mm margin.
function cabinFits(eye, view, b, o) {
  const m = view.world, proj = view.proj;
  if (!eye || !m || !proj || proj[11] !== -1) return false;
  for (let i = 0; i <= 4; i++) {
    const sx = ((i & 1 ? 1 : -1) + proj[8]) / proj[0], sy = ((i & 2 ? 1 : -1) + proj[9]) / proj[5];
    const x = i < 4 ? m[0] * sx + m[4] * sy - m[8] : view.pos[0] - b[o + 3];
    const y = i < 4 ? m[1] * sx + m[5] * sy - m[9] : view.pos[1] - b[o + 7];
    const z = i < 4 ? m[2] * sx + m[6] * sy - m[10] : view.pos[2] - b[o + 11];
    const t = (i < 4 ? 0 : eye[2] + REAR) - (x * b[o + 2] + y * b[o + 6] + z * b[o + 10]);
    const u = x * b[o] + y * b[o + 4] + z * b[o + 8] - (i < 4 ? 0 : eye[0]);
    const v = x * b[o + 1] + y * b[o + 5] + z * b[o + 9] - (i < 4 ? 0 : eye[1]) + TILT * t;
    if (!(Math.abs(u) + 0.002 < TAN_X * t && Math.abs(v) + 0.002 < TAN_Y * t)) return false;
  }
  return true;
}

// Instances of a mesh: each one with a filtered index list by itself, those between them together.
function drawFiltered(pass, mesh, start, count, filtered) {
  const end = start + count;
  for (let i = start; i < end; i++) {
    const target = filtered[i];
    if (!target) {
      // The subject can sit between two filtered opponents of the same model.
      const first = i;
      while (i + 1 < end && !filtered[i + 1]) i++;
      pass.setIndexBuffer(mesh.ib, mesh.indexFormat);
      pass.drawIndexed(mesh.rigidCount ?? mesh.indexCount, i + 1 - first, 0, 0, first);
      continue;
    }
    if (i === start || !filtered[i - 1]) pass.setIndexBuffer(target.batch.ib, 'uint32');
    pass.drawIndexedIndirect(target.draw, target.offset);
  }
}

// Rows of bayer4 in common.js, bit 0 at top left. Store the rejected
// pixels in the upper half of the pose offset. Zero is the ordinary draw.
const TILES = new Uint16Array(17);
for (let i = 0; i < 16; i++) {
  const y = i >> 2, x = (i & 3) ^ y;
  TILES[((x & 1) << 3 | (y & 1) << 2 | x & 2 | y >> 1) + 1] = 1 << i;
}
for (let i = 1; i <= 16; i++) TILES[i] |= TILES[i - 1];

// A batch contains the instances of one mesh from one camera. The first
// five words of each record are drawIndexedIndirect. The sixth locates
// the pose (front and rear axles use different ranges of the same buffer).
const WORDS = 6, BODY = 0, WHEEL = 1, SUBJECT = 2;
class CarCoverage {
  static async create(cars) {
    if (!gpu.features.has('indirect-first-instance')) return null;
    const meshes = cars.slots.map(({ lods }) => lods[0][0].coverageSource ? lods[0][0] : null);
    const wheels = cars.slots.some(s => s.lods[0][1]?.coverable);
    if (!wheels && !meshes.some(Boolean)) return null;
    const ordered = meshes.some(mesh => mesh?.rigidCount >= MIN_ORDERED);
    const entries = [meshes.some(Boolean) && 'filterMain', wheels && 'filterWheel', ...(ordered ? ORDERED : [])];
    const pipes = await Promise.all(entries.map(e => e && computePassPipeline('car-' + e, FILTER, e)));
    return new CarCoverage(cars, meshes, pipes);
  }

  constructor(cars, meshes, pipes) {
    this.cars = cars;
    this.meshes = meshes;
    this.pipes = pipes;
    this.cache = new Map();
    this.active = [];
    this.frame = new Array(cars.count);
    this.outgoing = new Array(cars.count);
    const axles = () => [new Array(cars.count * 2), new Array(cars.count * 2)];
    this.wheels = axles();
    this.outWheels = axles();
    const max = Math.max(...meshes.map(m => m?.rigidCount || 0));
    this.maskBytes = pipes[SUBJECT] ? Math.ceil(max / 96) * 8 : 0;
    this.maximum = MAX_SCRATCH - this.maskBytes;
    this.size = 0;
  }

  _add(mesh, kind, list, i, pose, skip) {
    const n = mesh.rigidCount ?? mesh.indexCount;
    if (!n || this.used + n > this.limit) return;
    const bins = this.groups[kind];
    let b = bins.get(mesh);
    if (!b) {
      const data = new Uint32Array(WORDS * (kind === WHEEL ? 4 : 2) * this.cars.count);
      const draw = buffer('car-draw', data.byteLength, GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
      b = { mesh, kind, n, data, draw, targets: [], count: 0 };
      bins.set(mesh, b);
    }
    if (!b.count) this.active.push(b);
    const j = b.count++, o = j * WORDS;
    b.data[o + 1] = 1;
    b.data[o + 2] = this.used;
    b.data[o + 4] = i;
    b.data[o + 5] = pose * 12 | (skip << 16);
    list[i] = b.targets[j] ??= { draw: b.draw, offset: o * 4, batch: b };
    this.used += n;
  }

  prepare(enc, view, main, fading = []) {
    this.frame.fill(null); this.outgoing.fill(null);
    for (const axle of this.wheels) axle.fill(null);
    for (const axle of this.outWheels) axle.fill(null);
    if (!main?.length) return;
    const c = this.cars;
    this.groups = this.cache.get(view.ubo);
    if (!this.groups) this.cache.set(view.ubo, this.groups = [new Map(), new Map(), new Map()]);
    this.used = 0;
    // Main and mirror commands are separate submissions. Mirrors write
    // distinct indirect buffers, then reuse the same index range after
    // the preceding render pass. Never grow it between sibling mirrors.
    this.limit = (view.isMirror && this.size ? this.size : this.maximum) / 4;
    // Give the closest levels first claim on storage. A list that
    // cannot fit still draws directly from the original mesh.
    for (let tier = 0; tier < 3; tier++) {
      for (let j = 0; j < main.length + fading.length; j += 3) {
        const incoming = j < main.length;
        const runs = incoming ? main : fading, r = incoming ? j : j - main.length;
        const mi = Math.floor(runs[r] / LOD_COUNT), lod = runs[r] % LOD_COUNT;
        if ((lod === 0 ? 0 : lod === PACK_LOD ? 1 : 2) !== tier) continue;
        const lm = c.slots[mi].lods[lod];
        if (!lm) continue;
        const mesh = lm[0];
        for (let i = runs[r + 1]; i < runs[r + 1] + runs[r + 2]; i++) {
          const subject = i === c.cabinCar;
          if (subject && (!incoming || (!view.isMirror && i === c.interior))) continue;
          const samples = fading.length && c.fades ? c.fades.samples(i) : 16;
          const skip = samples > 0 && samples < 16 ? TILES[samples] ^ (incoming ? 65535 : 0) : 0;
          if (mesh?.coverageSource && this.meshes[mi] && (!subject || (this.pipes[SUBJECT] && mesh.rigidCount >= MIN_ORDERED))) {
            this._add(mesh, subject ? SUBJECT : BODY, incoming ? this.frame : this.outgoing, i, i, skip);
          }
          if (subject && !view.isMirror) continue;
          const wheels = incoming ? this.wheels : this.outWheels;
          for (let axle = 0; axle < 2; axle++) {
            const wheel = lm[1 + axle];
            if (!wheel?.coverable || wheel.indexCount < MIN_WHEEL) continue;
            // Both dither copies have the same tyre load, plane and pose.
            // If only the body changes, the wheels draw once at full opacity.
            if (!incoming && wheel === c.slots[mi].lods[c.lod[i * 2]][1 + axle]) continue;
            const pose = c.count + (i + axle * c.count) * 2;
            const shared = incoming && skip && wheel === c.slots[mi].lods[c.fades.prev[i]][1 + axle];
            for (let side = 0; side < 2; side++) this._add(wheel, WHEEL, wheels[axle], i * 2 + side, pose + side, shared ? 0 : skip);
          }
        }
      }
    }
    if (!this.active.length) return;
    if (this.size < this.used * 4) {
      this.size = Math.min(this.maximum, 2 ** Math.ceil(Math.log2(this.used * 4)));
      this.ib?.destroy();
      this.ib = buffer('car-visible', this.size, GPUBufferUsage.STORAGE | GPUBufferUsage.INDEX);
    }
    const pass = enc.beginComputePass({ label: 'car-coverage' });
    for (const b of this.active) {
      const { kind, mesh, n, count } = b;
      gpu.device.queue.writeBuffer(b.draw, 0, b.data, 0, count * WORDS);
      if (b.ib !== this.ib) {
        b.ib = this.ib;
        const res = [view.ubo, mesh.vb, { buffer: mesh.ib, size: n * 4 }, c.bodyBuf, b.ib, b.draw];
        if (kind === SUBJECT) {
          this.marks ??= buffer('car-ranks', this.maskBytes, GPUBufferUsage.STORAGE);
          res.push(this.marks);
          b.groups = this.pipes.slice(SUBJECT).map(p => entryBindGroup(p, res, 'car-ranks'));
        } else b.groups = [bindGroup(this.pipes[kind], 0, res, 'car-coverage')];
      }
      for (let k = 0; k < b.groups.length; k++) {
        pass.setPipeline(this.pipes[kind + k]);
        pass.setBindGroup(0, b.groups[k]);
        pass.dispatchWorkgroups(k === 1 ? 1 : Math.ceil(n / (3 * (k ? 128 : GROUP))), count);
      }
      b.count = 0;
    }
    this.active.length = 0;
    pass.end();
  }

  draw(pass, mesh, start, count, outgoing = false) {
    drawFiltered(pass, mesh, start, count, outgoing ? this.outgoing : this.frame);
  }
}

export { WGSL_COVER, WGSL_EMIT, drawFiltered, CarCoverage, canFilterBody, partitionBody, cabinIndices, cabinFits };
