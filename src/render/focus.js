// Lens focus for the title camera. A 38 degree lens a few metres from a car, wide open, holds the car sharp and lets the
// circuit behind it and anything passing close by fall out of focus. The driving views have none: a camera that small
// and that far from its subject keeps everything sharp, and so does the driver's eye on the road.
//
// Half resolution. The resolved image is split by its signed blur radius into what lies behind the subject and what
// lies in front of it, each gathered over a disc, and laid back over the image: the far layer where the full-size depth
// says the pixel itself is out of focus (so the car's outline stays crisp), the near layer wherever it has spread.
import { gpu, texture, fullscreenPipeline, bindGroup, drawFullscreen, sampler, uniformBuffer } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, HDR_FORMAT } from './common.js';

const PUPIL = 0.045;           // entrance pupil (m)
const HALF_DEPTH = 2.7;        // the car's half length: stopped down just enough to hold all of it (m)
const SPREAD = 0.007;          // widest blur radius, share of the picture's height
const TAPS = 32;

const WGSL_FOCUS_U = /* wgsl */`
struct FocusU { near: f32, far: f32, scale: f32, cap: f32 }     // limits of the sharp range (m); radii in display pixels`;
const FOCUS_WGSL = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_FOCUS_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> fu: FocusU;
// Blur radius in display pixels at a depth-buffer value: negative in front of the sharp range.
fn blurRadius(d: f32) -> f32 {
  let inv = d / view.camRight.w;                                 // 1 / distance; 0 for the sky
  return max(fu.scale * max(1.0 - fu.far * inv, 0.0) - fu.scale * max(fu.near * inv - 1.0, 0.0), -fu.cap);
}`;

const SPLIT_FS = /* wgsl */`
${FOCUS_WGSL}
@group(0) @binding(2) var src: texture_2d<f32>;
@group(0) @binding(3) var depthTex: texture_depth_2d;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let q = vec2i(in.pos.xy) * 2;
  let edge = vec2i(view.outSize.xy) - 1; let depthEdge = vec2i(view.size.xy) - 1;
  let shift = vec2f(view.jitter.x, -view.jitter.y) * 0.5 * view.size.xy;
  var sum = vec3f(0.0); var weight = 0.0; var lo = 0.0; var hi = 0.0;
  for (var i = 0; i < 4; i++) {
    let p = min(q + vec2i(i & 1, i >> 1), edge);
    let at = (vec2f(p) + 0.5) * view.outSize.zw * view.size.xy + shift;
    let r = blurRadius(textureLoad(depthTex, clamp(vec2i(at), vec2i(0), depthEdge), 0));
    // a sharp pixel gives (almost) nothing, so the subject's edge does not smear into the blur beside it
    let w = 0.001 + min(abs(r), 1.0);
    sum += max(textureLoad(src, p, 0).rgb, vec3f(0.0)) * w; weight += w;
    lo = min(lo, r); hi = max(hi, r);
  }
  return vec4f(sum / weight, 0.5 * select(hi, lo, lo < -0.5));
}`;

// Scatter as gather: a sample counts where its own disc reaches this pixel. A blurred background may not reach further
// than this pixel's own blur, or it would creep over the ground in front of it; next to a sharp pixel it may, so that the
// layer continues a little way under the subject's edge and the upsampling finds no hole there.
const GATHER_FS = /* wgsl */`
${WGSL_COMMON}
${WGSL_FOCUS_U}
@group(0) @binding(0) var<uniform> fu: FocusU;
@group(0) @binding(1) var split: texture_2d<f32>;
@group(0) @binding(2) var lin: sampler;
struct Layers { @location(0) far: vec4f, @location(1) near: vec4f }
@fragment fn fs_main(in: FsOut) -> Layers {
  let px = 1.0 / vec2f(textureDimensions(split));
  let reach = max(0.5 * fu.cap, 1.0);
  let own = textureSampleLevel(split, lin, in.uv, 0.0).a;
  let limit = select(own, reach, own < 0.25);
  var far = vec4f(0.0); var near = vec4f(0.0); var cover = 0.0;
  for (var i = 0; i < ${TAPS}; i++) {
    let r = reach * sqrt((f32(i) + 0.5) / ${TAPS}.0);
    let a = 2.39996323 * f32(i);
    let s = textureSampleLevel(split, lin, in.uv + vec2f(cos(a), sin(a)) * r * px, 0.0);
    let wf = sat(min(s.a, limit) - r + 1.0) * step(0.25, s.a);
    far += vec4f(s.rgb, 1.0) * wf;
    // (a near disc's light is spread over its own area)
    let wn = sat(-s.a - r + 1.0) * step(0.25, -s.a);
    near += vec4f(s.rgb, 1.0) * wn;
    cover += wn * sq(reach / max(-s.a, 1.0));
  }
  var o: Layers;
  o.far = vec4f(far.rgb / max(far.a, 1e-4), sat(far.a));
  let alpha = sat(cover / ${TAPS}.0);
  o.near = vec4f(near.rgb / max(near.a, 1e-4) * alpha, alpha);
  return o;
}`;

const LAY_FS = /* wgsl */`
${FOCUS_WGSL}
@group(0) @binding(2) var farTex: texture_2d<f32>;
@group(0) @binding(3) var nearTex: texture_2d<f32>;
@group(0) @binding(4) var depthTex: texture_depth_2d;
@group(0) @binding(5) var lin: sampler;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  // The depth is this frame's jittered one. Undo the jitter and filter the decision, not the depth, or the outline of
  // the subject would shimmer between sharp and blurred.
  let at = in.uv * view.size.xy + vec2f(view.jitter.x, -view.jitter.y) * 0.5 * view.size.xy - 0.5;
  let i = floor(at); let f = at - i;
  let edge = vec2i(view.size.xy) - 1;
  var share = 0.0;
  for (var k = 0; k < 4; k++) {
    let c = vec2i(k & 1, k >> 1);
    let r = blurRadius(textureLoad(depthTex, clamp(vec2i(i) + c, vec2i(0), edge), 0));
    let w = mix(1.0 - f, f, vec2f(c));
    share += smoothstep(0.35, 1.5, r) * w.x * w.y;
  }
  let far = textureSampleLevel(farTex, lin, in.uv, 0.0);
  let near = textureSampleLevel(nearTex, lin, in.uv, 0.0);
  let behind = share * far.a * (1.0 - near.a);
  return vec4f(far.rgb * behind + near.rgb, near.a + behind);
}`;

class LensFocus {
  async init() {
    const over = { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'zero', dstFactor: 'one' } };
    [this.pSplit, this.pGather, this.pLay] = await Promise.all([
      fullscreenPipeline('focus-split', SPLIT_FS, [{ format: HDR_FORMAT }]),
      fullscreenPipeline('focus-gather', GATHER_FS, [{ format: HDR_FORMAT }, { format: HDR_FORMAT }]),
      fullscreenPipeline('focus-lay', LAY_FS, [{ format: HDR_FORMAT, blend: over }]),
    ]);
    this.ubo = uniformBuffer('focus-u', 16);
    this._u = new Float32Array(4);
    this.distance = 0;
    this.textures = [];
  }

  // distance: metres to the subject, 0 for a view with everything in focus; fovY in radians.
  set(distance, fovY = 1) { this.distance = distance; this.fovY = fovY; }

  // The scene's depth and the display's size; the targets themselves are made when a view first needs them.
  bind(w, h, viewUbo, srcViews, depthView) {
    const same = this.w === w && this.h === h && this.viewUbo === viewUbo && this.srcViews === srcViews && this.depthView === depthView;
    if (same) return;
    this.release();
    Object.assign(this, { w, h, viewUbo, srcViews, depthView });
  }

  release() {
    for (const t of this.textures) t.destroy();
    this.textures = []; this.groups = null;
  }

  _allocate() {
    const lin = sampler('linear'), w = Math.max(2, Math.ceil(this.w / 2)), h = Math.max(2, Math.ceil(this.h / 2));
    this.textures = ['focus-split', 'focus-far', 'focus-near'].map((label) => texture(label, HDR_FORMAT, w, h));
    const [split, far, near] = this.views = this.textures.map((t) => t.createView());
    this.groups = {
      split: this.srcViews.map((v) => bindGroup(this.pSplit, 0, [this.viewUbo, this.ubo, v, this.depthView])),
      gather: bindGroup(this.pGather, 0, [this.ubo, split, lin]),
      lay: bindGroup(this.pLay, 0, [this.viewUbo, this.ubo, far, near, this.depthView, lin]),
    };
  }

  // Refocuses srcViews[src] in place.
  run(enc, src) {
    if (!(this.distance > 0)) { if (this.textures.length) this.release(); return; }
    if (!this.groups) this._allocate();
    const d = this.distance, u = this._u;
    u[0] = Math.max(0.5, d - HALF_DEPTH); u[1] = d + HALF_DEPTH;
    // thin lens: a point far behind the subject spreads over the pupil's width at the subject's distance
    u[2] = PUPIL * this.h / (4 * d * Math.tan(this.fovY * 0.5));
    u[3] = SPREAD * this.h;
    u[2] = Math.min(u[2], u[3]);
    gpu.device.queue.writeBuffer(this.ubo, 0, u);
    const [split, far, near] = this.views, G = this.groups, clear = [0, 0, 0, 0];
    drawFullscreen(enc, this.pSplit, [split], [G.split[src]], 'focus-split', clear);
    drawFullscreen(enc, this.pGather, [far, near], [G.gather], 'focus-gather', clear);
    drawFullscreen(enc, this.pLay, [this.srcViews[src]], [G.lay], 'focus-lay');
  }
}

export { LensFocus };
