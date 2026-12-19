// Single-sample primary rasterization of dense cars. Keep original triangles, materials and
// normals, but skip triangles whose projected bounds contain no fragment centre. Mirrors,
// depth maps, reflections and the coarse meshes have different sampling domains.
import { gpu, buffer, bindGroup, computePassPipeline } from '../gpu/device.js';
import { WGSL_VIEW } from './common.js';

// Scratch indices are only useful for the nearest full-resolution bodies.
// Bound the extra allocation regardless of car asset size or field mix.
const LIMIT = 6, MAX_SCRATCH = 64 * 1024 * 1024, GROUP = 64;
const FILTER = /* wgsl */`
${WGSL_VIEW}
struct Vertex { p: vec3f, n: u32, data: vec3u, rgba: u32 }
struct Draw { indices: atomic<u32>, instances: u32, start: u32, base: i32, first: u32 }
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> vertex: array<Vertex>;
@group(0) @binding(2) var<storage, read> source: array<u32>;
@group(0) @binding(3) var<storage, read> pose: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> dest: array<u32>;
@group(0) @binding(5) var<storage, read_write> draw: Draw;

fn clip(p: vec3f, m: u32) -> vec4f {
  let x = pose[m]; let y = pose[m + 1u]; let z = pose[m + 2u];
  let world = vec3f(dot(x.xyz, p) + x.w, dot(y.xyz, p) + y.w, dot(z.xyz, p) + z.w);
  return view.viewProj * vec4f(world, 1.0);
}
fn contributes(indices: vec3u) -> bool {
  let a = vertex[indices.x]; let b = vertex[indices.y]; let c = vertex[indices.z];
  let m = draw.first * 12u;
  let p = clip(a.p, m); let q = clip(b.p, m); let r = clip(c.p, m);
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
  return n >= 600000 && n % 3 === 0 && n * 4 <= MAX_SCRATCH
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
    this.size = 4 * Math.max(...meshes.map(m => m?.rigidCount ?? m?.indexCount ?? 0));
    this.slots = new Array(Math.min(cars.count, LIMIT, Math.floor(MAX_SCRATCH / this.size)));
    this.frame = new Array(cars.count);
    this.args = new Uint32Array([0, 1, 0, 0, 0]);
  }

  prepare(enc, view, runs) {
    this.frame.fill(null);
    let slot = 0, pass;
    for (let r = 0; r < runs.length && slot < this.slots.length; r += 3) {
      if (runs[r] % 3) continue;
      const mesh = this.meshes[runs[r] / 3];
      if (!mesh) continue;
      for (let i = runs[r + 1]; i < runs[r + 1] + runs[r + 2] && slot < this.slots.length; i++) {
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
        this.frame[i] = target;
      }
    }
    pass?.end();
  }

  draw(pass, mesh, start, count) {
    const end = start + count;
    for (let i = start; i < end; i++) {
      const target = this.frame[i];
      if (!target) {
        // prepare() assigns the first eligible instances in run order. The
        // remainder can share the original instanced draw without filtering.
        pass.setIndexBuffer(mesh.ib, mesh.indexFormat);
        pass.drawIndexed(mesh.rigidCount ?? mesh.indexCount, end - i, 0, 0, i);
        break;
      }
      pass.setIndexBuffer(target.ib, 'uint32');
      pass.drawIndexedIndirect(target.draw, 0);
    }
  }
}

export { CarCoverage, canFilterBody, partitionBody };
