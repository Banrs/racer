// The frame's depth pyramid. Level 0 (a fixed 512 x 256) takes the farthest depth over the screen pixels it covers;
// each further level the farthest of four. The rain tests against this frame. Vegetation culls against the last one
// and keeps the same pyramid until the next frame, including across mirror renders.
import { texture, computePassPipeline, bindGroup, dispatch2D } from '../gpu/device.js';

const W = 512, H = 256, MIPS = 10;

const SCREEN_WGSL = /* wgsl */`
@group(0) @binding(0) var src: texture_depth_2d;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let ds = textureDimensions(dst); let ss = vec2i(textureDimensions(src));
  if (g.x >= ds.x || g.y >= ds.y) { return; }
  let k = vec2f(ss) / vec2f(ds);
  let a = vec2i(floor(vec2f(g.xy) * k)); let b = min(vec2i(ceil(vec2f(g.xy + 1u) * k)), ss);
  var m = 1.0;
  for (var y = a.y; y < b.y; y++) { for (var x = a.x; x < b.x; x++) { m = min(m, textureLoad(src, vec2i(x, y), 0)); } }
  textureStore(dst, vec2i(g.xy), vec4f(m, 0.0, 0.0, 0.0));
}`;
const DOWN_WGSL = /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let ds = textureDimensions(dst);
  if (g.x >= ds.x || g.y >= ds.y) { return; }
  let p = vec2i(g.xy) * 2; let sm = vec2i(textureDimensions(src)) - 1;
  let m = min(min(textureLoad(src, min(p, sm), 0).r, textureLoad(src, min(p + vec2i(1, 0), sm), 0).r), min(textureLoad(src, min(p + vec2i(0, 1), sm), 0).r, textureLoad(src, min(p + vec2i(1, 1), sm), 0).r));
  textureStore(dst, vec2i(g.xy), vec4f(m, 0.0, 0.0, 0.0));
}`;

class FarDepth {
  async init() {
    const tex = texture('far-depth', 'r32float', W, H, { mips: MIPS, usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
    this.view = tex.createView();
    this.levels = Array.from({ length: MIPS }, (_, m) => tex.createView({ baseMipLevel: m, mipLevelCount: 1 }));
    [this.screenPipe, this.downPipe] = await Promise.all([
      computePassPipeline('far-depth', SCREEN_WGSL, 'main'), computePassPipeline('far-depth-down', DOWN_WGSL, 'main'),
    ]);
    this.down = this.levels.slice(1).map((view, m) => bindGroup(this.downPipe, 0, [this.levels[m], view]));
  }
  resize(depthView) { this.screen = bindGroup(this.screenPipe, 0, [depthView, this.levels[0]]); }
  run(enc) {
    const pass = enc.beginComputePass({ label: 'far-depth' });
    dispatch2D(pass, this.screenPipe, this.screen, W, H);
    for (let m = 1; m < MIPS; m++) dispatch2D(pass, this.downPipe, this.down[m - 1], W >> m, Math.max(1, H >> m));
    pass.end();
  }
}

export { FarDepth };
