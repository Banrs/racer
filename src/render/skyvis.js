// Sky occlusion from the built venue, per pixel at half resolution.
//
// The screen-space occlusion pass only knows what is on screen and within a metre or two; the sky irradiance probe
// knows nothing of roofs. So the floor under a grandstand roof, a pit garage, the lane under the pit building's
// overhang or the foot of a wall would all take the full light of the open sky. Here every pixel shoots a few
// cosine-distributed rays into the upper part of its hemisphere and walks them through the venue's ray-tracing
// scene (rtscene.js: stands, buildings, barriers, boards). The share that gets out is the share of the sky the
// point sees. A temporal/spatial filter makes it stable, and the result is folded into the occlusion texture the
// lighting pass already reads, so nothing downstream changes.
// Output `view` (half resolution, the layout of ssao.js): r = visibility 0..1, g = view depth, ba = bent normal.
import { gpu, texture, uniformBuffer, bindGroup, computePassPipeline, dispatch2D } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_VIEW_RAY, WGSL_TEMPORAL } from './common.js';
import { WGSL_RT_COMMON, rtTraceWgsl } from './rtscene.js';

const WGSL_SV_U = /* wgsl */`
struct SvU { p0: vec4f }     // x = rays per pixel, y = ray length (m), z = temporal blend (1 = none), w = strength
`;

const TRACE_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_SV_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> su: SvU;
@group(0) @binding(2) var gDepth: texture_depth_2d;
@group(0) @binding(3) var gNormal: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> rtNodes: array<vec4f>;
@group(0) @binding(5) var<storage, read> rtTris: array<vec4f>;
@group(0) @binding(6) var outTex: texture_storage_2d<rgba16float, write>;
${WGSL_VIEW_RAY}
${WGSL_RT_COMMON}
${rtTraceWgsl('traceVenue', 'rtNodes', 'rtTris', false, true)}

@compute @workgroup_size(8, 8) fn trace(@builtin(global_invocation_id) id: vec3u) {
  let od = vec2i(textureDimensions(outTex));
  let q0 = vec2i(id.xy);
  if (q0.x >= od.x || q0.y >= od.y) { return; }
  let full = vec2i(view.size.xy);
  let pix = min(q0 * 2, full - 1);
  let depth = textureLoad(gDepth, pix, 0);
  if (depth <= 0.0) { textureStore(outTex, q0, vec4f(-1.0, 0.0, 0.0, 0.0)); return; }
  let zv = view.camRight.w / depth;
  // (far from the camera the venue is a few pixels: nothing to gain there)
  if (zv > 450.0) { textureStore(outTex, q0, vec4f(1.0, zv, 0.0, 0.0)); return; }
  let rayU = viewRay((vec2f(pix) + 0.5) / view.size.xy);
  let p = view.camPos.xyz + rayU * zv;
  let N = octDecode(textureLoad(gNormal, pix, 0).xy);
  // a surface facing the ground (a soffit, the underside of a beam) takes no light from the sky to begin with
  if (N.y < -0.4) { textureStore(outTex, q0, vec4f(1.0, zv, 0.0, 0.0)); return; }
  let onb = orthoBasis(N);
  let n = i32(su.p0.x);
  let r0 = ign(vec2f(q0), view.camUp.w + 19.0);
  let r1 = hash21(vec2f(q0) * 1.71 + fract(view.camUp.w * 0.618034) * 97.0);
  var open = 0.0; var cnt = 0.0;
  for (var i = 0; i < n; i++) {
    let u = fract((f32(i) + r0) / f32(n));
    let v = fract(r1 + f32(i) * 0.618034);
    let w = sampleCosHemisphere(onb, u, v);
    if (w.y < 0.03) { continue; }                                   // below the horizon: the ground bounce's share
    cnt += 1.0;
    // (the first stretch is the screen-space pass's: starting past it, the two do not count a contact twice)
    let h = traceVenue(p + N * 0.06 + w * 0.3, w, su.p0.y);
    if (h.tri < 0) { open += 1.0; }
  }
  // no ray above the horizon this frame (the lower half of a wall's hemisphere): nothing measured
  textureStore(outTex, q0, vec4f(select(-1.0, open / max(cnt, 1.0), cnt > 0.0), zv, 0.0, 0.0));
}`;

const DENOISE_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_SV_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> su: SvU;
@group(0) @binding(2) var cur: texture_2d<f32>;
@group(0) @binding(3) var hist: texture_2d<f32>;
@group(0) @binding(4) var velTex: texture_2d<f32>;
@group(0) @binding(5) var aoTex: texture_2d<f32>;
@group(0) @binding(6) var outAcc: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var outAo: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var gNormal: texture_2d<f32>;
${WGSL_TEMPORAL}
@compute @workgroup_size(8, 8) fn denoise(@builtin(global_invocation_id) id: vec3u) {
  let od = vec2i(textureDimensions(outAcc));
  let q = vec2i(id.xy);
  if (q.x >= od.x || q.y >= od.y) { return; }
  let c0 = textureLoad(cur, q, 0);
  let ao = textureLoad(aoTex, q, 0);
  let z = c0.g;
  if (z <= 0.0) { textureStore(outAcc, q, vec4f(1.0, 0.0, 0.0, 0.0)); textureStore(outAo, q, ao); return; }
  // neighbours on the same surface only: about the same depth and facing the same way (a wall and the floor at
  // its foot see different skies)
  let full = vec2i(view.size.xy);
  let Nc = octDecode(textureLoad(gNormal, min(q * 2, full - 1), 0).xy);
  var sum = 0.0; var wsum = 0.0;
  for (var y = -3; y <= 3; y++) { for (var x = -3; x <= 3; x++) {
    let qn = clamp(q + vec2i(x, y), vec2i(0), od - 1);
    let t = textureLoad(cur, qn, 0);
    if (t.r < 0.0 || t.g <= 0.0) { continue; }
    let nd = max(dot(Nc, octDecode(textureLoad(gNormal, min(qn * 2, full - 1), 0).xy)), 0.0);
    let w = exp(-0.16 * f32(x * x + y * y)) / (0.02 + abs(t.g - z) / z * 40.0) * nd * nd * nd * nd;
    sum += t.r * w; wsum += w;
  } }
  var have = wsum > 1e-5;
  var v = select(1.0, sum / max(wsum, 1e-6), have);
  if (su.p0.z < 0.999) {
    let rp = reprojectPixel(q, od, 2);
    if (rp.valid) {
      let h = textureLoad(hist, rp.pq, 0);
      let pz = prevDepth(q, od, z, 2);
      if (h.g > 0.0 && abs(h.g - pz) < pz * 0.04) {
        let a = mix(su.p0.z, 0.4, sat(rp.speed * dtScale60() / 30.0));
        v = select(h.r, mix(h.r, v, a), have);
        have = true;
      }
    }
  }
  textureStore(outAcc, q, vec4f(v, select(0.0, z, have), 0.0, 0.0));
  textureStore(outAo, q, vec4f(ao.r * mix(1.0, v, su.p0.w), ao.gba));
}`;

class SkyVis {
  constructor() { this.enabled = true; this.rays = 1; this.maxDist = 45; this.strength = 0.82; this.textures = []; this.rt = null; }
  async init() {
    [this.pTrace, this.pDenoise] = await Promise.all([
      computePassPipeline('skyvis-trace', TRACE_CS, 'trace'),
      computePassPipeline('skyvis-denoise', DENOISE_CS, 'denoise'),
    ]);
    this.ubo = uniformBuffer('skyvis', 16);
    this._dummyView = texture('skyvis-dummy', 'rgba16float', 1, 1, { usage: GPUTextureUsage.TEXTURE_BINDING }).createView();
    this.view = this._dummyView;
  }
  _free() {
    for (const t of this.textures) t.destroy();
    this.textures = [];
    this.raw = this.acc = this.hist = this.out = null;
    this.gTrace = this.gDenoise = null;
    this.view = this._dummyView;
  }
  setEnabled(enabled) {
    enabled = !!enabled;
    if (enabled === this.enabled) return false;
    this.enabled = enabled;
    if (this._size) this.resize(...this._size);
    return true;
  }
  // aoTex: the screen-space occlusion texture (ssao.tex), the same size as this pass's targets
  resize(w, h, viewUbo, depthView, normalView, velView, aoTex) {
    this._size = [w, h, viewUbo, depthView, normalView, velView, aoTex];
    this._free();
    this.hw = Math.max(1, w >> 1); this.hh = Math.max(1, h >> 1);
    this._res = { viewUbo, depthView, normalView };
    this.fresh = true;
    if (!this.enabled) return;
    const U = GPUTextureUsage;
    const mk = (label, usage) => texture(label, 'rgba16float', this.hw, this.hh, { usage });
    this.raw = mk('skyvis-raw', U.TEXTURE_BINDING | U.STORAGE_BINDING);
    this.acc = mk('skyvis-acc', U.TEXTURE_BINDING | U.STORAGE_BINDING | U.COPY_SRC);
    this.hist = mk('skyvis-hist', U.TEXTURE_BINDING | U.COPY_DST);
    this.out = mk('skyvis-ao', U.TEXTURE_BINDING | U.STORAGE_BINDING);
    this.textures = [this.raw, this.acc, this.hist, this.out];
    this.view = this.out.createView();
    this.gDenoise = bindGroup(this.pDenoise, 0, [viewUbo, this.ubo, this.raw, this.hist, velView, aoTex, this.acc, this.out, normalView]);
    this._bindTrace();
  }
  // rt: the built RtScene of the current world, or null while there is none
  setScene(rt) {
    if (rt === this.rt) return;
    this.rt = rt; this._bindTrace(); this.fresh = true;
  }
  _bindTrace() {
    const R = this._res, rt = this.rt;
    this.gTrace = this.enabled && this.raw && R && rt && rt.tris ? bindGroup(this.pTrace, 0, [R.viewUbo, this.ubo, R.depthView, R.normalView, rt.nodes, rt.tris, this.raw]) : null;
  }
  // true when this frame's lighting should read `view` in place of the screen-space occlusion texture
  get active() { return this.enabled && !!this.gTrace; }
  run(enc, reset) {
    if (!this.active) return;
    // after a restart (a camera cut, a change of resolution) the history is a running mean until it is as long as
    // the steady blend keeps: the shading under roofs and stands is there within a few frames, not half a second
    this.age = reset || this.fresh ? 0 : (this.age || 0) + 1;
    gpu.device.queue.writeBuffer(this.ubo, 0, new Float32Array([this.rays, this.maxDist, Math.max(0.07, 1 / (this.age + 1)), this.strength]));
    this.fresh = false;
    const c = enc.beginComputePass({ label: 'skyvis' });
    dispatch2D(c, this.pTrace, this.gTrace, this.hw, this.hh);
    dispatch2D(c, this.pDenoise, this.gDenoise, this.hw, this.hh);
    c.end();
    enc.copyTextureToTexture({ texture: this.acc }, { texture: this.hist }, [this.hw, this.hh]);
  }
}

export { SkyVis };
