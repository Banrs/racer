// Local exposure: the tone of a region is compressed, its contrast is not. A camera (or an eye, scanning) that exposes for
// a sunlit road loses either the clouds above it or the underside of the car; a photograph is dodged and burned for
// that. As in Unreal Engine, the region's own level comes from a bilateral grid (Chen, Paris and Durand, "Real-time
// edge-aware image processing with the bilateral grid", 2007): coarse tiles across the picture, and within each tile the
// log luminance sorted into slices. A pixel reads the slice of its own brightness, so the dark car and the bright sky
// behind it each find their own level and no halo grows along the edge between them.
import { texture, bindGroup, computePassPipeline, sampler } from '../gpu/device.js';
import { WGSL_COMMON, HDR_FORMAT } from './common.js';

const ROWS = 17, SLICES = 32, SAMPLES = 1024;       // the samples of a tile are stratified over it
const LOG_MIN = -11, LOG_RANGE = 17;                // exposed log2 luminance the slices span

const GRID_RANGE = /* wgsl */`
const LOG_MIN = ${LOG_MIN}.0;
const LOG_RANGE = ${LOG_RANGE}.0;`;

// src: the first level of the bloom pyramid, already exposed.
const BUILD_CS = /* wgsl */`
${WGSL_COMMON}
${GRID_RANGE}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var lin: sampler;
@group(0) @binding(2) var grid: texture_storage_3d<rgba16float, write>;
var<workgroup> sums: array<atomic<u32>, ${SLICES}>;
var<workgroup> weights: array<atomic<u32>, ${SLICES}>;
@compute @workgroup_size(16, 16) fn build(@builtin(workgroup_id) tile: vec3u, @builtin(local_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  let tiles = vec2f(textureDimensions(grid).xy);
  for (var i = 0u; i < 4u; i++) {
    let cell = vec2f(id.xy * 2u + vec2u(i & 1u, i >> 1u)) + 0.5;
    let c = textureSampleLevel(src, lin, (vec2f(tile.xy) + cell / 32.0) / tiles, 0.0).rgb;
    let l = clamp((log2(max(luma(finite3(c)), 1e-5)) - LOG_MIN) / LOG_RANGE, 0.0, 1.0);
    let z = l * ${SLICES - 1}.0; let k = u32(z); let f = z - f32(k);
    let w1 = u32(f * 255.0 + 0.5); let w0 = 255u - w1; let v = u32(l * 255.0 + 0.5);
    atomicAdd(&weights[k], w0); atomicAdd(&sums[k], w0 * v);
    if (w1 > 0u) { let n = min(k + 1u, ${SLICES - 1}u); atomicAdd(&weights[n], w1); atomicAdd(&sums[n], w1 * v); }
  }
  workgroupBarrier();
  if (lane < ${SLICES}u) {
    let w = f32(atomicLoad(&weights[lane])) / 255.0;
    textureStore(grid, vec3u(tile.xy, lane), vec4f(f32(atomicLoad(&sums[lane])) / (255.0 * 255.0), w, 0.0, 0.0) / ${SAMPLES}.0);
  }
}`;

const BLUR_CS = /* wgsl */`
@group(0) @binding(0) var src: texture_3d<f32>;
@group(0) @binding(1) var grid: texture_storage_3d<rgba16float, write>;
@compute @workgroup_size(4, 4, 4) fn blur(@builtin(global_invocation_id) id: vec3u) {
  let size = vec3i(textureDimensions(src)); let p = vec3i(id);
  if (any(p >= size)) { return; }
  var sum = vec2f(0.0);
  for (var z = -1; z <= 1; z++) { for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) {
    let w = exp(-0.42 * f32(x * x + y * y) - 0.7 * f32(z * z));
    sum += textureLoad(src, clamp(p + vec3i(x, y, z), vec3i(0), size - 1), 0).xy * w;
  } } }
  textureStore(grid, p, vec4f(sum, 0.0, 0.0));
}`;

// For the final pass: localGain(colour, broad) is the factor that moves the region of an exposed colour toward middle
// grey. broad: the exposed luminance of the wide neighbourhood (the coarsest halo), which steadies thin slices.
const wgslLocalExposure = (binding) => /* wgsl */`
${GRID_RANGE}
@group(0) @binding(${binding}) var toneGrid: texture_3d<f32>;
fn localGain(rgb: vec3f, broad: f32, uv: vec2f) -> f32 {
  let l = log2(max(luma(rgb), 1e-5));
  let z = clamp((l - LOG_MIN) / LOG_RANGE, 0.0, 1.0) * ${SLICES - 1}.0;
  let g = textureSampleLevel(toneGrid, lin, vec3f(uv, (z + 0.5) / ${SLICES}.0), 0.0).xy;
  let wide = log2(max(broad, 1e-5));
  let own = select(wide, g.x / max(g.y, 1e-7) * LOG_RANGE + LOG_MIN, g.y > 1e-6);
  // stops above (sky, clouds, a white wall in the sun) or below (under a car, a cabin) the exposure's middle grey
  let d = clamp(mix(own, wide, 0.3) - log2(0.18), -6.0, 6.0);
  // (by day a cabin and the shade of a wood are seen, not guessed at; after dusk the dark is the picture)
  return exp2(d * select(-mix(0.1, 0.2, smoothstep(-0.09, 0.08, view.fog.w)), -0.24, d > 0.0));
}`;

class LocalExposure {
  async init() {
    [this.pBuild, this.pBlur] = await Promise.all([
      computePassPipeline('tone-grid', BUILD_CS, 'build'), computePassPipeline('tone-grid-blur', BLUR_CS, 'blur'),
    ]);
  }

  // Makes the grids for a picture of this shape.
  resize(w, h, srcView) {
    const cols = Math.max(4, Math.round(ROWS * w / Math.max(h, 1)));
    if (this.cols !== cols) {
      this.raw?.destroy(); this.grid?.destroy();
      const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
      [this.raw, this.grid] = ['tone-grid-raw', 'tone-grid'].map((label) => texture(label, HDR_FORMAT, cols, ROWS, { layers: SLICES, dimension: '3d', usage }));
      this.view = this.grid.createView();
      this.cols = cols;
      this.gBlur = bindGroup(this.pBlur, 0, [this.raw.createView(), this.view]);
    }
    this.gBuild = bindGroup(this.pBuild, 0, [srcView, sampler('linear'), this.raw.createView()]);
  }

  run(enc) {
    const pass = enc.beginComputePass({ label: 'tone-grid' });
    pass.setPipeline(this.pBuild); pass.setBindGroup(0, this.gBuild); pass.dispatchWorkgroups(this.cols, ROWS);
    pass.setPipeline(this.pBlur); pass.setBindGroup(0, this.gBlur); pass.dispatchWorkgroups(Math.ceil(this.cols / 4), Math.ceil(ROWS / 4), SLICES / 4);
    pass.end();
  }
}

export { wgslLocalExposure, LocalExposure };
