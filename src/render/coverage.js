// Single-sample primary rasterization of dense cars. Keep original triangles, materials and
// normals, but skip triangles whose projected bounds contain no fragment centre. Mirrors,
// depth maps, reflections and the coarse meshes have different sampling domains.
import { gpu, buffer, bindGroup, computePassPipeline } from '../gpu/device.js';
import { WGSL_VIEW } from './common.js';
import { LOD_COUNT, PACK_LOD } from './carlod.js';

// Scratch indices are only useful for the nearest full-resolution bodies.
// Bound the extra allocation regardless of car asset size or field mix.
const LIMIT = 6, MAX_SCRATCH = 64 * 1024 * 1024, GROUP = 64;
const FILTER = /* wgsl */`
${WGSL_VIEW}
struct Draw { indices: atomic<u32>, instances: u32, start: u32, base: i32, first: u32 }
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> vertex: array<vec4f>;   // 32-byte vertices: first vec4 holds position.xyz
@group(0) @binding(2) var<storage, read> source: array<u32>;
@group(0) @binding(3) var<storage, read> pose: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> dest: array<u32>;
@group(0) @binding(5) var<storage, read_write> draw: Draw;

fn clip(x: vec4f, y: vec4f, z: vec4f, p: vec3f) -> vec4f {
  let world = vec3f(dot(x.xyz, p) + x.w, dot(y.xyz, p) + y.w, dot(z.xyz, p) + z.w);
  return view.viewProj * vec4f(world, 1.0);
}
fn contributes(indices: vec3u) -> bool {
  let a = vertex[indices.x * 2u].xyz; let b = vertex[indices.y * 2u].xyz; let c = vertex[indices.z * 2u].xyz;
  let m = draw.first * 12u;
  let xr = pose[m]; let yr = pose[m + 1u]; let zr = pose[m + 2u];
  let p = clip(xr, yr, zr, a); let q = clip(xr, yr, zr, b); let r = clip(xr, yr, zr, c);
  if (max(p.w, max(q.w, r.w)) < view.camRight.w - 0.002) { return false; }
  if (min(p.w, min(q.w, r.w)) < view.camRight.w) { return true; }
  let x = p.xy / p.w; let y = q.xy / q.w; let z = r.xy / r.w;
  let scale = 0.5 * view.size.xy;
  let lo = (min(x, min(y, z)) + 1.0) * scale;
  let hi = (max(x, max(y, z)) + 1.0) * scale;
  // Pad subpixel raster rounding on both sides. Clipping at the viewport also
  // removes the roof, floor and rear in an onboard camera.
  let first = max(ceil(lo - 0.52), vec2f(0.0));
  let last = min(floor(hi - 0.48), view.size.xy - 1.0);
  if (any(first > last)) { return false; }
  // The pixel centres inside the AABB form a second, usually much
  // smaller rectangle. Test its support on all three edge normals.
  // Pad it by the same subpixel margin as above. Rounding each vertex
  // can move any convex combination by at most that margin.
  let mid = (first + last + 1.0) * 0.5;
  let halfBox = (last - first) * 0.5 + 0.02;
  let u = (x + 1.0) * scale - mid;
  let v = (y + 1.0) * scale - mid;
  let w = (z + 1.0) * scale - mid;
  let xs = vec3f(u.x, v.x, w.x);
  let ys = vec3f(u.y, v.y, w.y);
  let edge = xs * ys.yzx - ys * xs.yzx;
  let pad = abs(ys - ys.yzx) * halfBox.x + abs(xs - xs.yzx) * halfBox.y;
  return all(edge >= -pad) || all(edge <= pad);
}
var<workgroup> count: atomic<u32>;
var<workgroup> base: u32;
@compute @workgroup_size(${GROUP})
fn filterMain(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lid: u32) {
  let j = gid.x * 3u;
  var keep = false; var tri = vec3u(0); var offset = 0u;
  if (j + 2u < arrayLength(&source)) {
    tri = vec3u(source[j], source[j + 1u], source[j + 2u]);
    keep = contributes(tri);
    if (keep) { offset = atomicAdd(&count, 3u); }
  }
  workgroupBarrier();
  if (lid == 0u) {
    let n = atomicLoad(&count);
    if (n != 0u) { base = atomicAdd(&draw.indices, n); }
  }
  workgroupBarrier();
  if (keep) {
    let t = base + offset;
    dest[t] = tri.x; dest[t + 1u] = tri.y; dest[t + 2u] = tri.z;
  }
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
    && !model.articulations?.some(a => a.part === 0) && model.wiper?.arm !== 0 && model.wiper?.blade !== 0
    && !(model.class === 'f1' && model.headPart === 0);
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

class CarCoverage {
  static async create(cars) {
    if (!gpu.features.has('indirect-first-instance')) return null;
    const meshes = cars.slots.map(({ lods }) => lods[0][0].coverageSource ? lods[0][0] : null);
    if (!meshes.some(Boolean)) return null;
    const pipe = await computePassPipeline('car-coverage', FILTER, 'filterMain');
    return new CarCoverage(cars, meshes, pipe);
  }

  constructor(cars, meshes, pipe) {
    this.cars = cars;
    this.meshes = meshes;
    this.pipe = pipe;
    let max = 0;
    for (const m of meshes) max = Math.max(max, m?.rigidCount ?? m?.indexCount ?? 0);
    for (const slot of cars.slots ?? []) for (const lm of slot.lods ?? []) max = Math.max(max, lm[0]?.rigidCount ?? lm[0]?.indexCount ?? 0);
    this.size = 4 * max;
    this.slots = new Array(Math.min(cars.count, LIMIT, Math.floor(MAX_SCRATCH / this.size)));
    this.frame = new Array(cars.count);
    this.outgoing = new Array(cars.count);
    this.args = new Uint32Array([0, 1, 0, 0, 0]);
  }

  prepare(enc, view, main, fading = []) {
    this.frame.fill(null);
    this.outgoing.fill(null);
    let slot = 0, pass;
    // Filter both halves of a transition from the same pose. Only the
    // dither share differs between the instance buffers. Prioritise the
    // dense bodies so a fading one cannot fall back to a million vertices.
    for (let tier = 0; tier < 3 && slot < this.slots.length; tier++) {
      for (let j = 0; j < main.length + fading.length && slot < this.slots.length; j += 3) {
        const incoming = j < main.length;
        const runs = incoming ? main : fading, r = incoming ? j : j - main.length;
        const mi = Math.floor(runs[r] / LOD_COUNT), lod = runs[r] % LOD_COUNT;
        if ((lod === 0 ? 0 : lod === PACK_LOD ? 1 : 2) !== tier || !this.meshes[mi]) continue;
        const slotMesh = this.cars.slots?.[mi]?.lods?.[lod]?.[0];
        const mesh = slotMesh ?? (lod === 0 ? this.meshes[mi] : null);
        if (!mesh || (slotMesh && !mesh.coverageSource)) continue;
        for (let i = runs[r + 1]; i < runs[r + 1] + runs[r + 2] && slot < this.slots.length; i++) {
          // Submit the subject's entire index list in its original order, even for subpixel details.
          if (i === this.cars.cabinCar) continue;
          // Retain only the high-water mark. A solo race needs one slot,
          // and a view without dense bodies never allocates scratch indices.
          const target = this.slots[slot++] ??= {
            ib: buffer('car-visible', this.size, GPUBufferUsage.STORAGE | GPUBufferUsage.INDEX),
            draw: buffer('car-draw', 20, GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
            groups: new Map(),
          };
          this.args[4] = i;
          gpu.device.queue.writeBuffer(target.draw, 0, this.args);
          if (!pass) {
            pass = enc.beginComputePass({ label: 'car-coverage' });
            pass.setPipeline(this.pipe);
          }
          if (!target.groups.has(mesh)) {
            target.groups.set(mesh, bindGroup(this.pipe, 0,
              [view.ubo, mesh.vb, { buffer: mesh.ib, size: (mesh.rigidCount ?? mesh.indexCount) * 4 },
                this.cars.bodyBuf, target.ib, target.draw], 'car-coverage'));
          }
          pass.setBindGroup(0, target.groups.get(mesh));
          pass.dispatchWorkgroups(Math.ceil((mesh.rigidCount ?? mesh.indexCount) / (3 * GROUP)));
          (incoming ? this.frame : this.outgoing)[i] = target;
        }
      }
    }
    pass?.end();
  }

  draw(pass, mesh, start, count, outgoing = false) {
    const end = start + count, filtered = outgoing ? this.outgoing : this.frame;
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
      pass.setIndexBuffer(target.ib, 'uint32');
      pass.drawIndexedIndirect(target.draw, 0);
    }
  }
}

// Wheel meshes are rigid per wheel instance (wheel matrix + contact patch in wheelBuf); the same pixel-centre
// filter removes their subpixel triangles (most of a 47k-triangle RB17 wheel at distance).
const WHEEL_LIMIT = 48, WHEEL_MIN_INDEX = 30000;
const WHEEL_FILTER = /* wgsl */`
${WGSL_VIEW}
struct Draw { indices: atomic<u32>, instances: u32, start: u32, base: i32, first: u32 }
struct WheelU { base: u32, tyre: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> vertex: array<vec4f>;
@group(0) @binding(2) var<storage, read> source: array<u32>;
@group(0) @binding(3) var<storage, read> wheels: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> dest: array<u32>;
@group(0) @binding(5) var<storage, read_write> draw: Draw;
@group(0) @binding(6) var<uniform> wu: WheelU;

fn clipWheel(r0: vec4f, r1: vec4f, r2: vec4f, p: vec3f) -> vec4f {
  let world = vec3f(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
  return view.viewProj * vec4f(world, 1.0);
}
fn tyrePos(p: vec3f, plane: vec4f, tyre: bool) -> vec3f {
  if (!tyre) { return p; }
  let up = plane.xyz;
  let h = dot(p, up) + plane.w;
  if (h >= 0.002) { return p; }
  let t = max(0.0, (h + 0.002) * 250.0);
  return p + up * (0.002 * t * t - h);
}
fn contributes(indices: vec3u, r0: vec4f, r1: vec4f, r2: vec4f, plane: vec4f, tyre: bool) -> bool {
  let a = tyrePos(vertex[indices.x * 2u].xyz, plane, tyre);
  let b = tyrePos(vertex[indices.y * 2u].xyz, plane, tyre);
  let c = tyrePos(vertex[indices.z * 2u].xyz, plane, tyre);
  let p = clipWheel(r0, r1, r2, a); let q = clipWheel(r0, r1, r2, b); let r = clipWheel(r0, r1, r2, c);
  if (max(p.w, max(q.w, r.w)) < view.camRight.w - 0.002) { return false; }
  if (min(p.w, min(q.w, r.w)) < view.camRight.w) { return true; }
  let x = p.xy / p.w; let y = q.xy / q.w; let z = r.xy / r.w;
  let scale = 0.5 * view.size.xy;
  let lo = (min(x, min(y, z)) + 1.0) * scale;
  let hi = (max(x, max(y, z)) + 1.0) * scale;
  let first = max(ceil(lo - 0.52), vec2f(0.0));
  let last = min(floor(hi - 0.48), view.size.xy - 1.0);
  if (any(first > last)) { return false; }
  let mid = (first + last + 1.0) * 0.5;
  let halfBox = (last - first) * 0.5 + 0.02;
  let u = (x + 1.0) * scale - mid;
  let v = (y + 1.0) * scale - mid;
  let w = (z + 1.0) * scale - mid;
  let xs = vec3f(u.x, v.x, w.x);
  let ys = vec3f(u.y, v.y, w.y);
  let edge = xs * ys.yzx - ys * xs.yzx;
  let pad = abs(ys - ys.yzx) * halfBox.x + abs(xs - xs.yzx) * halfBox.y;
  return all(edge >= -pad) || all(edge <= pad);
}
var<workgroup> count: atomic<u32>;
var<workgroup> base: u32;
@compute @workgroup_size(${GROUP})
fn filterWheel(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lid: u32) {
  let j = gid.x * 3u;
  var keep = false; var tri = vec3u(0); var offset = 0u;
  let m = (wu.base + draw.first) * 12u;
  let r0 = wheels[m]; let r1 = wheels[m + 1u]; let r2 = wheels[m + 2u]; let plane = wheels[m + 10u];
  if (j + 2u < arrayLength(&source)) {
    tri = vec3u(source[j], source[j + 1u], source[j + 2u]);
    keep = contributes(tri, r0, r1, r2, plane, wu.tyre > 0u);
    if (keep) { offset = atomicAdd(&count, 3u); }
  }
  workgroupBarrier();
  if (lid == 0u) {
    let n = atomicLoad(&count);
    if (n != 0u) { base = atomicAdd(&draw.indices, n); }
  }
  workgroupBarrier();
  if (keep) {
    let t = base + offset;
    dest[t] = tri.x; dest[t + 1u] = tri.y; dest[t + 2u] = tri.z;
  }
}`;

class WheelCoverage {
  static async create(cars) {
    if (!gpu.features.has('indirect-first-instance')) return null;
    let maxIdx = 0;
    for (const s of cars.slots) for (const lm of s.lods) for (const part of [1, 2]) {
      const m = lm[part];
      if (m?.coverable && m.indexCount > maxIdx) maxIdx = m.indexCount;
    }
    if (!maxIdx) return null;
    const pipe = await computePassPipeline('wheel-coverage', WHEEL_FILTER, 'filterWheel');
    return new WheelCoverage(cars, pipe, maxIdx);
  }
  constructor(cars, pipe, maxIdx) {
    this.cars = cars; this.pipe = pipe; this.maxIdx = maxIdx;
    this.slots = [];
    this.frame = new Array(cars.count * 4).fill(null);
    this.args = new Uint32Array([0, 1, 0, 0, 0]);
    this.uni = new Uint32Array(4);
  }
  prepare(enc, view, runs, wheelBuf, count) {
    this.frame.fill(null);
    if (!runs?.length) return;
    let slot = 0, pass;
    for (let r = 0; r < runs.length && slot < WHEEL_LIMIT; r += 3) {
      const key = runs[r], mi = Math.floor(key / LOD_COUNT), lod = key % LOD_COUNT;
      const info = this.cars.slots[mi], lm = info?.lods?.[lod];
      if (!lm) continue;
      for (let part = 1; part <= 2; part++) {
        const mesh = lm[part];
        if (!mesh?.coverable || mesh.indexCount < WHEEL_MIN_INDEX) continue;
        const axle = part === 2 ? 1 : 0;
        const tyre = this.cars.models[mi]?.dims?.tyreContact ? 1 : 0;
        for (let i = runs[r + 1]; i < runs[r + 1] + runs[r + 2] && slot < WHEEL_LIMIT; i++) {
          if (i === this.cars.cabinCar) continue;
          for (let side = 0; side < 2 && slot < WHEEL_LIMIT; side++) {
            const target = this.slots[slot] ??= {
              ib: buffer('wheel-visible', this.maxIdx * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.INDEX),
              draw: buffer('wheel-draw', 20, GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
              wu: buffer('wheel-u', 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST),
              mesh: null, group: null, key: -1,
            };
            this.frame[i * 4 + (part - 1) * 2 + side] = target;
            this.args[4] = i * 2 + side;
            gpu.device.queue.writeBuffer(target.draw, 0, this.args);
            const key = axle * 2 + tyre;
            if (target.key !== key) {
              target.key = key;
              this.uni[0] = axle * 2 * count; this.uni[1] = tyre; this.uni[2] = 0; this.uni[3] = 0;
              gpu.device.queue.writeBuffer(target.wu, 0, this.uni);
            }
            if (target.mesh !== mesh) {
              target.mesh = mesh;
              target.group = bindGroup(this.pipe, 0, [view.ubo, mesh.vb, mesh.ib, wheelBuf, target.ib, target.draw, target.wu], 'wheel-coverage');
            }
            if (!pass) {
              pass = enc.beginComputePass({ label: 'wheel-coverage' });
              pass.setPipeline(this.pipe);
            }
            pass.setBindGroup(0, target.group);
            pass.dispatchWorkgroups(Math.ceil(mesh.indexCount / (3 * GROUP)));
            slot++;
          }
        }
      }
    }
    pass?.end();
  }
}

export { CarCoverage, WheelCoverage, canFilterBody, partitionBody };
