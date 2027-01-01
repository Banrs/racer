// Build up to four mips in one dispatch, within WebGPU's four storage
// textures. Like FidelityFX SPD, a tile owns all its reductions. No global
// counter or device-wide barrier. Each lane writes a 2x2 square and its
// minimum or second smallest value. Only the surviving lanes then touch shared
// memory after each barrier, and each result replaces its top-left input.
// For power-of-two grids and floor-halved maps (AO). A conservative Hi-Z
// uses this for the aligned levels and switches to edge folds in ssr.js when needed.
import { texture, sampler, computePassPipeline, bindGroup, dispatch2D } from '../gpu/device.js';

function depthLevels(label, input, combine, count, first = 1) {
  let outputs = '', stages = '';
  for (let i = 0; i < count; i++) {
    outputs += `@group(0) @binding(${first+i}) var dst${i}: texture_storage_2d<r32float, write>;\n`;
    if (i < 2) continue;
    const s = 1 << (i - 2);
    stages += /* wgsl */`
  workgroupBarrier();
  if (all((p & vec2u(${2*s-1})) == vec2u(0))) {
    let q = p >> vec2u(${i-1});
    let x = select(0u, ${s}u, size.x >= ${s*2}u);
    let y = select(0u, ${s*8}u, size.y >= ${s*2}u);
    let z = reduce(tile[k], tile[k+x], tile[k+y], tile[k+x+y]);
    tile[k] = z;
    if (all(q < textureDimensions(dst${i}))) { textureStore(dst${i}, q, vec4f(z)); }
  }`;
  }
  return computePassPipeline(label, /* wgsl */`
${outputs}
${input}
fn reduce(a: f32, b: f32, c: f32, d: f32) -> f32 { return ${combine}; }
fn put(p: vec2u, end: vec2u) -> f32 {
  let inside = min(p, end);
  let z = depthAt(inside);
  if (all(p == inside)) { textureStore(dst0, p, vec4f(z)); }
  return z;
}
var<workgroup> tile: array<f32,64>;
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) k: u32) {
  let p = id.xy;
  let end = textureDimensions(dst0) - 1u;
  let size = textureDimensions(dst1);
  let a = 2u * p;
  let z = reduce(put(a, end), put(a + vec2u(1,0), end), put(a + vec2u(0,1), end), put(a + 1u, end));
  tile[k] = z;
  if (all(p < size)) { textureStore(dst1, p, vec4f(z)); }
  ${stages}
}`, 'main');
}

// Tufts, parked cars and rain test the opaque scene in this frame. Trees test the last frame, also across mirrors.
// Both axes are powers of two, so at the chosen mip a rectangle covers at most two texels per axis.
// Shift the base dimensions explicitly. Some drivers query the same mip size across a SIMD group
// even when the mip varies per invocation, causing reads at the wrong coordinates.
const WGSL_FARTHEST = /* wgsl */`
fn farthest(pyramid: texture_2d<f32>, lo: vec2f, hi: vec2f) -> f32 {
  let size = textureDimensions(pyramid);
  let span = (hi - lo) * vec2f(size);
  let level = min(u32(ceil(log2(max(1.0, max(span.x, span.y))))), textureNumLevels(pyramid) - 1u);
  let n = max(vec2u(1u), size >> vec2u(level));
  let a = min(vec2u(lo * vec2f(n)), n - 1u);
  let b = min(vec2u(hi * vec2f(n)), n - 1u);
  return min(min(textureLoad(pyramid, a, level).r, textureLoad(pyramid, b, level).r),
             min(textureLoad(pyramid, vec2u(a.x,b.y), level).r, textureLoad(pyramid, vec2u(b.x,a.y), level).r));
}

// Project the bounding box using its nearest possible depth. The box
// includes any motion or tilt. A single gap prevents rejection.
fn coveredByDepth(hiz: texture_2d<f32>, c: vec4f, e: vec4f) -> bool {
  if (any(abs(c.xy) - e.xy > vec2f(c.w + e.w))) { return true; }
  let z = c.w - e.w;
  if (z <= 0.5) { return false; }
  let ndc = c.xy / c.w;
  let ext = (e.xy + abs(ndc) * e.w) * (0.5 / z);
  let ctr = ndc * vec2f(0.5, -0.5) + 0.5;
  let lo = max(ctr - ext, vec2f(0.0));
  let hi = min(ctr + ext, vec2f(1.0));
  if (any(hi <= lo)) { return true; }
  return c.z * 1.0001 < z * farthest(hiz, lo, hi);
}
`;

const W = 512, H = 256, MIPS = 10;
const SCREEN = /* wgsl */`
@group(0) @binding(0) var src: texture_depth_2d;
@group(0) @binding(1) var nearest: sampler;
fn depthAt(p: vec2u) -> f32 {
  let k = vec2f(textureDimensions(src)) / vec2f(textureDimensions(dst0));
  let a = vec2u(floor(vec2f(p) * k)); let b = vec2u(ceil(vec2f(p + 1u) * k));
  var m = 1.0;
  if (any(b - a < vec2u(2))) {
    for (var y = a.y; y < b.y; y++) { for (var x = a.x; x < b.x; x++) {
      m = min(m, textureLoad(src, vec2u(x,y), 0));
    } }
  } else {
    // Address the intersection of four texels. For an odd extent
    // the final block overlaps one texel, staying inside [a,b).
    let step = 1.0 / vec2f(textureDimensions(src));
    for (var y = a.y; y < b.y; y += 2u) { for (var x = a.x; x < b.x; x += 2u) {
      let uv = vec2f(min(vec2u(x,y) + 1u, b - 1u)) * step;
      let taps = textureGather(src, nearest, uv);
      m = min(m, reduce(taps.x, taps.y, taps.z, taps.w));
      if (m == 0.0) { return m; }
    } }
  }
  return m;
}`;
const DOWN = /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
fn depthAt(p: vec2u) -> f32 {
  let q = p * 2u;
  return reduce(textureLoad(src,q,0).r, textureLoad(src,q+vec2u(1,0),0).r,
                textureLoad(src,q+vec2u(0,1),0).r, textureLoad(src,q+1u,0).r);
}`;
const MIN = 'min(min(a,b),min(c,d))';

class FarDepth {
  async init() {
    const tex = texture('far-depth', 'r32float', W, H, { mips: MIPS, usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
    this.view = tex.createView();
    this.levels = Array.from({ length: MIPS }, (_, m) => tex.createView({ baseMipLevel: m, mipLevelCount: 1 }));
    this.pipes = await Promise.all([depthLevels('far-depth', SCREEN, MIN, 4, 2),
      depthLevels('far-depth-down', DOWN, MIN, 4), depthLevels('far-depth-last', DOWN, MIN, 2)]);
    this.groups = [null, bindGroup(this.pipes[1], 0, this.levels.slice(3, 8)), bindGroup(this.pipes[2], 0, this.levels.slice(7))];
  }
  resize(depthView) { this.groups[0] = bindGroup(this.pipes[0], 0, [depthView, sampler('nearest'), ...this.levels.slice(0, 4)]); }
  run(enc) {
    const pass = enc.beginComputePass({ label: 'far-depth' });
    for (let i = 0; i < 3; i++) dispatch2D(pass, this.pipes[i], this.groups[i], W >> (i*4), H >> (i*4), 16, 16);
    pass.end();
  }
}

export { FarDepth, depthLevels, WGSL_FARTHEST };
