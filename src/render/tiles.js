// Compact active 8x8 groups into indirect dispatches. A width of 32 fits
// up to 8192² pixels within WebGPU's workgroup limit on each axis.
// Clear the 16-byte header before dispatch. Every lane must call queueTile.
import { buffer } from '../gpu/device.js';

function tileBuffer(label, w, h) {
  const b = GPUBufferUsage;
  return buffer(label, 16 + 4 * Math.ceil(w / 8) * Math.ceil(h / 8), b.STORAGE | b.INDIRECT | b.COPY_DST);
}

const tileWriter = slot => /* wgsl */`
struct TileJobs { x: u32, y: atomic<u32>, z: u32, count: atomic<u32>, tiles: array<u32> }
@group(0) @binding(${slot}) var<storage, read_write> jobs: TileJobs;
var<workgroup> marked: atomic<u32>;
fn queueTile(id: vec2u, lane: u32, usePixel: bool) {
  if (usePixel) { atomicStore(&marked, 1u); }
  workgroupBarrier();
  if (lane != 0u) { return; }
  if (all(id == vec2u(0))) { jobs.x = 32u; jobs.z = 1u; }
  if (atomicLoad(&marked) == 0u) { return; }
  let i = atomicAdd(&jobs.count, 1u);
  if ((i & 31u) == 0u) { atomicAdd(&jobs.y, 1u); }
  jobs.tiles[i] = id.x | (id.y << 16u);
}`;

const tileEntry = (name, slot) => /* wgsl */`
${slot ? `@group(0) @binding(${slot}) var<storage, read> tiles: array<u32>;` : ''}
@compute @workgroup_size(8, 8) fn ${name}(@builtin(global_invocation_id) id: vec3u) {
  ${slot ? `let item = (id.y >> 3u) * 32u + (id.x >> 3u);
  if (item >= tiles[3]) { return; }
  let xy = tiles[4u + item];
  let pix = vec2i(vec2u(xy & 65535u, xy >> 16u) + (id.xy & vec2u(7u)));` : 'let pix = vec2i(id.xy);'}`;

export { tileBuffer, tileWriter, tileEntry };
