// Screen-space ambient occlusion (horizon-based, after Jimenez et al. "Practical Real-Time Strategies for Accurate
// Indirect Occlusion"), at half resolution, with a 4-mip linear view-Z pyramid for cache-coherent far taps, blue-noise
// slice rotation, bent normals, and a depth+normal-aware temporal denoiser.
// Trace output (rgba16float): r = visibility 0..1, g = view depth (m), ba = octahedral bent normal (world).
import { gpu, texture, fullscreenPipeline, uniformBuffer, bindGroup, computePassPipeline, dispatch2D, drawFullscreen } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_TEMPORAL, WGSL_BLUE_NOISE, blueNoiseView } from './common.js';

const Z_MIPS = 4;

// Half-res linear view-Z mip 0 from full-res reversed-Z gDepth (6e4 for sky).
const ZPYR_COPY_CS = /* wgsl */`
${WGSL_VIEW}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var gDepth: texture_depth_2d;
@group(0) @binding(2) var dst: texture_storage_2d<r32float, write>;
@compute @workgroup_size(8, 8) fn copy(@builtin(global_invocation_id) id: vec3u) {
  let od = textureDimensions(dst);
  if (id.x >= od.x || id.y >= od.y) { return; }
  let full = vec2i(view.size.xy) - 1;
  let d = textureLoad(gDepth, min(vec2i(id.xy) * 2, full), 0);
  let z = select(6.0e4, view.camRight.w / d, d > 0.0);
  textureStore(dst, vec2i(id.xy), vec4f(z, 0.0, 0.0, 0.0));
}`;

// Robust 2x2 downsample: 2nd-smallest of the 4 view depths (rejects isolated sky/background outliers without pure-min bias).
const ZPYR_DOWN_CS = /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
@compute @workgroup_size(8, 8) fn down(@builtin(global_invocation_id) id: vec3u) {
  let od = textureDimensions(dst);
  if (id.x >= od.x || id.y >= od.y) { return; }
  let sd = vec2i(textureDimensions(src)) - 1;
  let p = vec2i(id.xy) * 2;
  let a = textureLoad(src, min(p, sd), 0).r;
  let b = textureLoad(src, min(p + vec2i(1, 0), sd), 0).r;
  let c = textureLoad(src, min(p + vec2i(0, 1), sd), 0).r;
  let d = textureLoad(src, min(p + vec2i(1, 1), sd), 0).r;
  let lo0 = min(a, b); let hi0 = max(a, b);
  let lo1 = min(c, d); let hi1 = max(c, d);
  let z2 = min(max(lo0, lo1), min(hi0, hi1));
  textureStore(dst, vec2i(id.xy), vec4f(z2, 0.0, 0.0, 0.0));
}`;

const AO_FS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var zPyr: texture_2d<f32>;
@group(0) @binding(2) var gNormal: texture_2d<f32>;
@group(0) @binding(3) var<uniform> aoU: vec4f;        // x = slices, y = steps, z = radius scale, w = max z-mip
@group(0) @binding(4) var blueNoiseTex: texture_2d<f32>;
${WGSL_BLUE_NOISE}
fn viewPosZ(uv: vec2f, z: f32) -> vec3f {
  let ndc = uvToNdc(uv) - view.jitter.xy;
  return vec3f(ndc.x * view.misc.x * z, ndc.y * view.misc.y * z, -z);
}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let full = view.size.xy;
  let q = vec2i(in.pos.xy);
  let z0 = textureLoad(zPyr, q, 0).r;
  if (z0 >= 5.5e4) { return vec4f(1.0, 6.0e4, 0.0, 0.0); }
  let maxP = vec2i(full) - vec2i(1);
  let pix = min(q * 2, maxP);
  let P = viewPosZ((vec2f(pix) + 0.5) / full, z0);
  let Nw = octDecode(textureLoad(gNormal, pix, 0).xy);
  let N = vec3f(dot(Nw, view.camRight.xyz), dot(Nw, view.camUp.xyz), -dot(Nw, view.camFwd.xyz));
  let V = normalize(-P);
  let dist = -P.z;
  let radius = clamp(1.1 + dist * 0.014, 1.1, 7.0) * aoU.z;
  let rpx = min(radius * full.y * 0.5 / (view.misc.y * dist), 170.0);
  if (rpx < 3.0) { return vec4f(1.0, dist, octEncode(Nw)); }
  let nn = blueNoise2(q, view.camUp.w);
  let n1 = nn.x; let n2 = nn.y;
  let maxMip = i32(aoU.w);
  var vis = 0.0;
  var bent = vec3f(0.0);
  let SLICES = i32(aoU.x); let STEPS = i32(aoU.y);
  for (var s = 0; s < SLICES; s++) {
    let phi = (f32(s) + n1) * PI / f32(SLICES);
    let dir = vec2f(cos(phi), sin(phi));
    let dirV = vec3f(dir.x, -dir.y, 0.0);
    let ortho = dirV - V * dot(dirV, V);
    let axis = normalize(cross(dirV, V));
    let projN = N - axis * dot(N, axis);
    let projLen = length(projN);
    let cosN = clamp(dot(projN / max(projLen, 1e-4), V), -1.0, 1.0);
    let n = sign(dot(ortho, projN)) * acos(cosN);
    var hc = vec2f(-1.0);
    for (var k = 0; k < STEPS; k++) {
      let t = (f32(k) + n2) / f32(STEPS);
      let stepPx = t * t * rpx + 1.5;
      let mip = clamp(i32(log2(max(stepPx * 0.25, 1.0))), 0, maxMip);
      let mdim = vec2i(textureDimensions(zPyr, mip));
      let mScale = exp2(f32(mip + 1));
      let off = dir * stepPx;
      for (var side = 0; side < 2; side++) {
        let spf = vec2f(pix) + off * (f32(side) * 2.0 - 1.0);
        if (spf.x < 0.0 || spf.y < 0.0 || spf.x >= full.x || spf.y >= full.y) { continue; }
        let mp = clamp(vec2i(spf / mScale), vec2i(0), mdim - 1);
        let zs = textureLoad(zPyr, mp, mip).r;
        if (zs >= 5.5e4) { continue; }
        let uvS = ((vec2f(mp) + 0.5) * mScale) / full;
        let dv = viewPosZ(uvS, zs) - P;
        let dl = length(dv);
        let c = dot(dv / max(dl, 1e-4), V);
        let fall = sat(1.0 - (dl * dl) / (radius * radius * 3.2));
        hc[side] = max(hc[side], mix(-1.0, c, fall));
      }
    }
    let h0 = n + max(-acos(clamp(hc.x, -1.0, 1.0)) - n, -0.5 * PI);
    let h1 = n + min(acos(clamp(hc.y, -1.0, 1.0)) - n, 0.5 * PI);
    let sn = sin(n);
    vis += projLen * ((cosN + 2.0 * h0 * sn - cos(2.0 * h0 - n)) + (cosN + 2.0 * h1 * sn - cos(2.0 * h1 - n))) * 0.25;
    let ob = ortho / max(length(ortho), 1e-5);
    let ba = (h0 + h1) * 0.5;
    bent += (V * cos(ba) + ob * sin(ba)) * projLen;
  }
  let bv = normalize(bent + N * 0.15);
  let bw = normalize(view.camRight.xyz * bv.x + view.camUp.xyz * bv.y - view.camFwd.xyz * bv.z);
  return vec4f(sat(vis / f32(SLICES)), dist, octEncode(bw));
}`;

// Denoiser: depth- and normal-aware 3x3 blur of this frame, then depth-aware bilinear temporal blend.
const DENOISE_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var cur: texture_2d<f32>;
@group(0) @binding(2) var hist: texture_2d<f32>;
@group(0) @binding(3) var velTex: texture_2d<f32>;
@group(0) @binding(4) var outTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var<uniform> aoU: vec4f;         // w = temporal blend (1 = none)
@group(0) @binding(6) var gNormal: texture_2d<f32>;
${WGSL_TEMPORAL}
@compute @workgroup_size(8, 8) fn denoise(@builtin(global_invocation_id) id: vec3u) {
  let od = vec2i(textureDimensions(outTex));
  let q = vec2i(id.xy);
  if (q.x >= od.x || q.y >= od.y) { return; }
  let c0 = textureLoad(cur, q, 0);
  let z = c0.g;
  if (z >= 5.5e4) { textureStore(outTex, q, vec4f(1.0, 6.0e4, 0.0, 0.0)); return; }
  let full = vec2i(view.size.xy) - 1;
  let pix = min(q * 2, full);
  let n0 = octDecode(textureLoad(gNormal, pix, 0).xy);
  var sum = 0.0; var wsum = 0.0; var bsum = vec3f(0.0);
  var mn = 1.0; var mx = 0.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let k = clamp(q + vec2i(x, y), vec2i(0), od - 1);
    let t = textureLoad(cur, k, 0);
    if (t.g >= 5.5e4) { continue; }
    let nk = octDecode(textureLoad(gNormal, min(k * 2, full), 0).xy);
    let wn = pow(sat(dot(nk, n0)), 8.0);
    let w = select(0.6, 1.0, x == 0 && y == 0) * wn / (0.02 + abs(t.g - z) / max(z, 1e-3) * 40.0);
    sum += t.r * w; wsum += w; bsum += octDecode(t.ba) * w;
    if (abs(t.g - z) < z * 0.05 && dot(nk, n0) > 0.8) { mn = min(mn, t.r); mx = max(mx, t.r); }
  } }
  var v = select(c0.r, sum / max(wsum, 1e-6), wsum > 1e-6);
  var b = select(octDecode(c0.ba), normalize(bsum + vec3f(0.0, 1e-4, 0.0)), wsum > 1e-6);
  if (aoU.w < 0.999) {
    let vel = textureLoad(velTex, pix, 0).xy;
    let puv = (vec2f(pix) + 0.5) * view.size.zw - vel;
    if (all(puv > vec2f(0.0)) && all(puv < vec2f(1.0))) {
      let pz = prevDepthVel(pix, z, vel);
      let fc = histCoord(puv, 2);
      let i0 = vec2i(floor(fc)); let fw = fc - floor(fc);
      var hr = 0.0; var hb = vec3f(0.0); var hw = 0.0;
      for (var k = 0; k < 4; k++) {
        let o = vec2i(k & 1, k >> 1);
        let p = i0 + o;
        if (any(p < vec2i(0)) || any(p >= od)) { continue; }
        let h = textureLoad(hist, p, 0);
        if (h.g >= 5.5e4 || abs(h.g - pz) >= pz * 0.035) { continue; }
        let hbn = octDecode(h.ba);
        if (dot(hbn, n0) < 0.1) { continue; }
        let w = select(1.0 - fw.x, fw.x, o.x == 1) * select(1.0 - fw.y, fw.y, o.y == 1);
        hr += h.r * w; hb += hbn * w; hw += w;
      }
      if (hw > 0.05) {
        let hRaw = hr / hw;
        let hv = clamp(hRaw, mn - 0.025, mx + 0.025);
        let speed = length(vel * view.size.xy);
        let aoJump = smoothstep(0.10, 0.28, abs(hRaw - v));
        let a = max(mix(aoU.w, 0.35, sat(speed * dtScale60() / 30.0)), aoJump * 0.85);
        v = mix(hv, v, a);
        b = normalize(mix(normalize(hb + vec3f(0.0, 1e-4, 0.0)), b, a));
      }
    }
  }
  textureStore(outTex, q, finite4(vec4f(v, z, octEncode(b)), vec4f(1.0, z, 0.0, 0.0)));
}`;

class SSAO {
  constructor() {
    this.slices = 3; this.steps = 5; this.radius = 1; this.temporal = true;
    this._aoData = new Float32Array(4);
    this._denData = new Float32Array(4);
  }
  async init() {
    [this.pZCopy, this.pZDown, this.pipeline, this.pDenoise] = await Promise.all([
      computePassPipeline('ssao-zcopy', ZPYR_COPY_CS, 'copy'),
      computePassPipeline('ssao-zdown', ZPYR_DOWN_CS, 'down'),
      fullscreenPipeline('ssao', AO_FS, [{ format: 'rgba16float' }]),
      computePassPipeline('ssao-denoise', DENOISE_CS, 'denoise'),
    ]);
    this.ubo = uniformBuffer('ssao', 16);
    this.denUbo = uniformBuffer('ssao-den', 16);
  }
  // w, h: scene resolution. Views of the G-buffer depth, normal and velocity targets.
  resize(w, h, viewUbo, depthView, normalView, velView) {
    for (const t of [this.zPyr, this.raw, this.tex, this.hist]) if (t) t.destroy();
    const hw = Math.max(1, w >> 1), hh = Math.max(1, h >> 1), U = GPUTextureUsage;
    const mips = Math.min(Z_MIPS, 1 + Math.floor(Math.log2(Math.max(hw, hh))));
    this.zMips = mips;
    this.zPyr = texture('ssao-zpyr', 'r32float', hw, hh, { mips, usage: U.TEXTURE_BINDING | U.STORAGE_BINDING });
    this.raw = texture('ssao-raw', 'rgba16float', hw, hh);
    this.tex = texture('ssao', 'rgba16float', hw, hh, { usage: U.TEXTURE_BINDING | U.STORAGE_BINDING | U.COPY_SRC });
    this.hist = texture('ssao-hist', 'rgba16float', hw, hh, { usage: U.TEXTURE_BINDING | U.COPY_DST });
    this.hw = hw; this.hh = hh;
    this.rawView = this.raw.createView();
    this.view = this.tex.createView();
    const zMip = (m) => this.zPyr.createView({ baseMipLevel: m, mipLevelCount: 1 });
    this.gZCopy = bindGroup(this.pZCopy, 0, [viewUbo, depthView, zMip(0)]);
    this.gZDown = [];
    for (let m = 1; m < mips; m++) this.gZDown.push(bindGroup(this.pZDown, 0, [zMip(m - 1), zMip(m)]));
    this.group = bindGroup(this.pipeline, 0, [viewUbo, this.zPyr.createView(), normalView, this.ubo, blueNoiseView()]);
    this.gDenoise = bindGroup(this.pDenoise, 0, [viewUbo, this.rawView, this.hist, velView, this.tex, this.denUbo, normalView]);
  }
  run(enc, reset) {
    const a = this._aoData, d = this._denData;
    a[0] = this.slices; a[1] = this.steps; a[2] = this.radius; a[3] = this.zMips - 1;
    d[0] = this.slices; d[1] = this.steps; d[2] = this.radius; d[3] = this.temporal && !reset ? 0.12 : 1;
    gpu.device.queue.writeBuffer(this.ubo, 0, a);
    gpu.device.queue.writeBuffer(this.denUbo, 0, d);
    let c = enc.beginComputePass({ label: 'ssao-zpyr' });
    dispatch2D(c, this.pZCopy, this.gZCopy, this.hw, this.hh);
    for (let m = 1; m < this.zMips; m++) dispatch2D(c, this.pZDown, this.gZDown[m - 1], Math.max(1, this.hw >> m), Math.max(1, this.hh >> m));
    c.end();
    drawFullscreen(enc, this.pipeline, [this.rawView], [this.group], 'ssao', [1, 6e4, 0, 0]);
    c = enc.beginComputePass({ label: 'ssao-denoise' });
    dispatch2D(c, this.pDenoise, this.gDenoise, this.hw, this.hh);
    c.end();
    enc.copyTextureToTexture({ texture: this.tex }, { texture: this.hist }, [this.hw, this.hh]);
  }
}

export { SSAO };
