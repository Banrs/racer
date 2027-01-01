// Verge roots come from the circuit, meadow roots from a world-space lattice. Compact both into
// the same eight kinds of draw before expanding any of them into blades.
import { gpu, buffer, uniformBuffer, bindGroup, sampler } from '../../gpu/device.js';
import { WGSL_FARTHEST } from '../../render/fardepth.js';

const CLOSE_RINGS = 6, MAX_CLOSE = 6000;
const ringBlades = (ring, own, most) => Math.min(most, Math.ceil(most - (most - own) * ring / CLOSE_RINGS + 0.01));

// Stereographic coordinates n.xz/(1+n.y) fit a 60° bank in ±0.58.
// Bit 31 triples precision on the common gentle grades. Match meadow.js.
function packRootNormal(x, y, z) {
  const fine = Math.max(Math.abs(x), Math.abs(z)) <= 0.2 * (1 + y);
  const k = (fine ? 75 : 25) / (1 + y);
  return ((Math.round(x * k) + 16) << 21) | ((Math.round(z * k) + 16) << 26) | (fine << 31);
}

const WGSL_ROOT = /* wgsl */`
fn tuftNormal(word: u32) -> vec3f {
  let n = vec2f(vec2u((word >> 21u) & 31u, (word >> 26u) & 31u)) - 16.0;
  let v = n * select(1.0 / 25.0, 1.0 / 75.0, (word >> 31u) != 0u);
  let d = dot(v, v);
  return vec3f(2.0 * v.x, 1.0 - d, 2.0 * v.y) / (1.0 + d);
}
fn tuftHeight(word: u32) -> f32 { return 0.02 + f32((word >> 8u) & 63u) * (0.5 / 63.0); }

// At grazing incidence each square metre covers fewer pixels in proportion to cos(theta).
// Use the same effective distance for the draw budget and each blade's continuous fade.
fn tuftDetail(delta: vec3f, d: f32, n: vec3f, px: f32, mown: f32) -> f32 {
  let tilt = abs(dot(delta, n)) / max(0.01, d);
  let scale = sqrt(0.55 / clamp(tilt, 0.09, 0.55)) * clamp(1000.0 * px / max(0.01, d), 0.65, 1.25);
  // Only the mown verge is sown at 24 tufts per square metre. Rough ground
  // has seven, with longer, thinner blades and much less overlap.
  return d + max(0.0, d - 4.0) * (scale - 1.0) * mix(0.12, 1.0, mown);
}
`;

const WGSL_TUFTS = /* wgsl */`
${WGSL_ROOT}
${WGSL_FARTHEST}
struct Cull {
  lod: vec4f, close: vec4f,    // same first 32 bytes as the vertex uniform
  cam: vec4f, travel: vec4f,   // camera xyz, focal length in pixels; shutter travel xyz, length squared
  vp: mat4x4f,
  counts: vec4u,              // full and simple capacities, candidate count, (compact bands << 1) | meadow
}
@group(0) @binding(0) var<uniform> cu: Cull;
@group(0) @binding(1) var<storage, read_write> tufts: array<vec4u>;
@group(0) @binding(2) var<storage, read_write> count: array<atomic<u32>>;
@group(0) @binding(3) var hiz: texture_2d<f32>;

// Project a box enclosing the whole tuft, including stems bowed to their full length by a car.
// The scattered roots follow the local tangent plane. Their vertical span grows on steep banks.
// Use the current opaque depth, so a moving car or camera cannot leave holes for a frame.
fn hidden(p: vec3f, h: f32, ny: f32, spread: f32, width: f32) -> bool {
  let size = 1.57 * h;
  let rise = spread * sqrt(max(0.0, 1.0 - ny * ny));
  let r = spread + size + width;
  let c = cu.vp * vec4f(p.x, p.y + size * 0.5, p.z, 1.0);
  let e = sqrt(cu.vp[0] * cu.vp[0] + cu.vp[2] * cu.vp[2]) * r + abs(cu.vp[1]) * (rise + 0.5 * size);
  return coveredByDepth(hiz, c, e);
}

fn emit(root: vec4u, dist: f32, simple: bool) {
  var slot = select(0u, 1u, simple);
  var offset = cu.counts.x * slot;
  var capacity = cu.counts[slot];
  if (dist < cu.close.y) {
    let band = max(0.0, dist - cu.close.x) / (cu.close.y - cu.close.x);
    let ring = min(u32(band * ${CLOSE_RINGS}.0), ${CLOSE_RINGS - 1}u);
    slot = 2u + ring;
    offset = cu.counts.x + cu.counts.y + ring * ${MAX_CLOSE}u;
    capacity = ${MAX_CLOSE}u;
  }
  let id = 5u * slot + 1u;
  let i = atomicAdd(&count[id], 1u);
  if (i >= capacity) { atomicSub(&count[id], 1u); return; }
  tufts[offset + i] = root;
  if (slot < (cu.counts.w >> 1u) && i % 128u == 0u) {
    atomicAdd(&count[40], atomicLoad(&count[id - 1u]) / select(9u, 3u, simple && slot == 1u));
  }
}
`;

// Reserve five sixteenths of the reflection queue for the verge. This
// leaves space for the full Ultra meadow at 1080p. Storage offsets must
// be aligned, including for odd render sizes.
const bladeSplit = bytes => Math.floor(bytes * 5 / 4096) * 256;

// A root enters just one band. Spend the candidates on the densest first.
// The buffer holds four tint words per root slot and one id per blade.
// Separately, each band rounds its dispatch up to a block of 128 roots.
function bladeBands([full, simple, n], args, space) {
  const fine = args[0] / 9, coarse = args[5] / 3;
  let used = 0, left = n, padding = fine + coarse, end = 0;
  for (let k = 2; k <= CLOSE_RINGS + 2; k++) {
    const count = used + Math.min(left, full) * fine + Math.min(simple, Math.max(0, left - full)) * coarse;
    if (4 * (full + simple + (k - 2) * MAX_CLOSE) + count > space || count + 127 * padding > 65535 * 128) break;
    end = k;
    if (k === CLOSE_RINGS + 2) break;
    const take = Math.min(left, MAX_CLOSE), per = args[k * 5] / 9;
    used += take * per; left -= take; padding += per;
  }
  return end;
}

class TuftBatch {
  constructor(grass, compute, pipeline, depth, meadow = false) {
    this.compute = compute; this.pipeline = pipeline; this.index = grass.index;
    this.depth = depth;
    this.screen = grass.screen; this.visible = grass.visible;
    this.args = new Uint32Array((CLOSE_RINGS + 2) * 5 + 3);
    this.args[41] = this.args[42] = 1;
    this.header = new Uint32Array([grass.simpleIndex, 0, 0, 0, 0, grass.simpleIndex / 3, 0, grass.simpleIndex, 0, 0, 0, 0]);
    this.args[7] = grass.simpleIndex;
    this.u = new Float32Array(36); this.counts = new Uint32Array(this.u.buffer, 128);
    this.counts[3] = +meadow;
    this.uniform = uniformBuffer('tuft-cull', this.u.byteLength);
    this.draws = buffer('tuft-draws', this.args.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST);
    const gusts = [this.uniform, grass.air.ubo, grass.air.gustView];
    this.group = bindGroup(pipeline, 1, gusts);
    if (this.screen) this.air = bindGroup(this.screen, 1, gusts);
  }

  reserve(full, simple, inputs) {
    this.counts[0] = full; this.counts[1] = simple;
    this.roots?.destroy(); this.checked = null;
    this.roots = buffer('visible-tufts', (full + simple + CLOSE_RINGS * MAX_CLOSE) * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX);
    this.sources = bindGroup(this.compute, 0, [this.uniform, this.roots, this.draws, this.depth, ...inputs]);
  }

  prepare(view, grass, n, most, full, simple, travel, scale = 1) {
    const { u, args } = this, c = grass.close;
    u.set([grass.near * scale, grass.far * scale, grass.density, grass.blades, c.near, c.far, most, full]);
    u.set(view.pos, 8); u[11] = view.height * view.projNJ[5] * 0.5;
    if (travel) { u.set(travel, 12); u[15] = travel[0] ** 2 + travel[1] ** 2 + travel[2] ** 2; }
    else u.fill(0, 12, 16);
    u.set(view.viewProj, 16); this.counts[2] = n;
    args[0] = full * 9; args[5] = simple * 3;
    for (let i = 0; i < CLOSE_RINGS; i++) args[10 + i * 5] = ringBlades(i, full, most) * 9;
  }

  cull(pass, renderer, queue) {
    const meadow = this.counts[3] & 1;
    const split = queue ? bladeSplit(queue.size) : 0;
    const size = meadow && queue ? queue.size - split : split;
    const end = queue ? bladeBands(this.counts, this.args, (size - this.header.byteLength) / 4) : 0;
    this.end = end;
    this.counts[3] = end * 2 + meadow;
    gpu.device.queue.writeBuffer(this.uniform, 0, this.u);
    gpu.device.queue.writeBuffer(this.draws, 0, this.args);
    pass.setPipeline(this.compute); pass.setBindGroup(0, this.sources);
    pass.dispatchWorkgroups(Math.ceil(this.counts[2] / 64));
    if (!end) return;
    if (!this.checked || this.kept !== queue || this.z !== renderer.depthView) {
      this.kept = queue;
      this.offset = meadow ? split : 0;
      const region = { buffer: queue, offset: this.offset, size };
      this.z = renderer.depthView;
      const tex = renderer.textures;
      this.frame = bindGroup(this.screen, 0, [renderer.main.ubo, sampler('aniso'), sampler('linear'),
        tex.noiseView, tex.albedoArrayView, null, tex.tracksView]);
      this.checked = bindGroup(this.screen, 2, [this.roots, null, this.z, region, this.draws]);
      this.list = bindGroup(this.visible, 2, [this.roots, region]);
    }
    gpu.device.queue.writeBuffer(queue, this.offset, this.header);
    pass.setPipeline(this.screen);
    pass.setBindGroup(0, this.frame); pass.setBindGroup(1, this.air); pass.setBindGroup(2, this.checked);
    pass.dispatchWorkgroupsIndirect(this.draws, 160);
  }

  draw(pass) {
    pass.setBindGroup(1, this.group); pass.setIndexBuffer(this.index, 'uint16');
    if (this.end) {
      pass.setPipeline(this.visible); pass.setBindGroup(2, this.list);
      pass.drawIndexedIndirect(this.kept, this.offset);
      pass.drawIndexedIndirect(this.kept, this.offset + 20);
    }
    const first = this.end;
    if (first >= CLOSE_RINGS + 2) return;
    pass.setPipeline(this.pipeline);
    let start = first ? this.counts[0] + this.counts[1] + (first - 2) * MAX_CLOSE : 0;
    for (let i = first; i < CLOSE_RINGS + 2; i++) {
      pass.setVertexBuffer(0, this.roots, start * 16);
      pass.drawIndexedIndirect(this.draws, i * 20);
      start += i < 2 ? this.counts[i] : MAX_CLOSE;
    }
  }
}

export { packRootNormal, WGSL_ROOT, WGSL_TUFTS, TuftBatch, CLOSE_RINGS, MAX_CLOSE, ringBlades, bladeBands, bladeSplit };
