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
  var z = 6.0e4;
  if (d > 0.0) { z = view.camRight.w / d; }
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
@group(0) @binding(3) var<uniform> aoU: vec4f;        // x = slices, y = steps, z = max z-mip, w = the denoiser's temporal blend
@group(0) @binding(4) var blueNoiseTex: texture_2d<f32>;
${WGSL_BLUE_NOISE}
// One horizon tap. Returns -1 when the tap is outside the target, sky or beyond the occlusion reach: the max in the
// caller starts at -1, so those taps leave it unchanged (the same as skipping).
fn aoTap(spf: vec2f, mip: i32, mScale: f32, invMScale: f32, mdim: vec2i,
         center: vec4f, z0: f32, Pxy: vec2f, r3sq: f32, invR3: f32, V: vec3f) -> f32 {
  let full = view.size.xy;
  if (spf.x < 0.0 || spf.y < 0.0 || spf.x >= full.x || spf.y >= full.y) { return -1.0; }
  // A texel holds the depth of its first pixel, or in the levels above of one near its middle: half a pixel short of that
  // middle on average. So the nearest texel is taken from there, and its depth put back there. Taken for the middle itself,
  // taps to the right and below met the pixel's own depth or a neighbour's in the wrong place, and every ceiling and
  // every wall on the left stood a third darker than a wall on the right, and grainy.
  let mp = clamp(vec2i((spf + 1.0) * invMScale), vec2i(0), mdim - 1);
  let zs = textureLoad(zPyr, mp, mip).r;
  if (zs >= 5.5e4) { return -1.0; }
  let dz = z0 - zs;
  let dz2 = dz * dz;
  if (dz2 >= r3sq) { return -1.0; }
  let dx = ((f32(mp.x) + 0.5) * mScale - 0.5 - center.x) * center.z * zs - Pxy.x;
  let dy = (center.y - (f32(mp.y) + 0.5) * mScale + 0.5) * center.w * zs - Pxy.y;
  let dl2 = dx * dx + dy * dy + dz2;
  if (dl2 >= r3sq) { return -1.0; }
  let c = (dx * V.x + dy * V.y + dz * V.z) * inverseSqrt(max(dl2, 1e-8));
  let fall = sat(1.0 - dl2 * invR3);
  return mix(-1.0, c, fall);
}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let full = view.size.xy;
  let q = vec2i(in.pos.xy);
  let z0 = textureLoad(zPyr, q, 0).r;
  if (z0 >= 5.5e4) { return vec4f(1.0, 6.0e4, 0.0, 0.0); }
  let maxP = vec2i(full) - vec2i(1);
  let pix = min(q * 2, maxP);
  // Camera-local positions in pixel space: ndc.x = (x - cx) * kx, ndc.y = (cy - y) * ky.
  let center = vec4f(0.5 * full.x * (1.0 + view.jitter.x), 0.5 * full.y * (1.0 - view.jitter.y),
                     2.0 * view.misc.x / full.x, 2.0 * view.misc.y / full.y);
  let pixf = vec2f(pix);
  let Pxy = vec2f((pixf.x + 0.5 - center.x) * center.z * z0, (center.y - (pixf.y + 0.5)) * center.w * z0);
  let Nw = octDecode(textureLoad(gNormal, pix, 0).xy);
  let N = vec3f(dot(Nw, view.camRight.xyz), dot(Nw, view.camUp.xyz), -dot(Nw, view.camFwd.xyz));
  let invPlen = inverseSqrt(max(Pxy.x * Pxy.x + Pxy.y * Pxy.y + z0 * z0, 1e-30));
  let V = vec3f(-Pxy.x * invPlen, -Pxy.y * invPlen, z0 * invPlen);
  let dist = z0;
  let radius = clamp(1.1 + dist * 0.014, 1.1, 7.0);
  let rpx = min(radius * full.y * 0.5 / (view.misc.y * dist), 170.0);
  if (rpx < 3.0) { return vec4f(1.0, dist, octEncode(Nw)); }
  let nn = blueNoise2(q, view.camUp.w);
  let n1 = nn.x; let n2 = nn.y;
  let maxMip = i32(aoU.z);
  let r3sq = radius * radius * 3.2;
  let invR3 = 1.0 / r3sq;
  let baseDim = vec2i(max(1, i32(view.size.x) >> 1), max(1, i32(view.size.y) >> 1));
  var vis = 0.0;
  var bent = vec3f(0.0);
  // Far horizons span just a few texels. Avoid reloading the same
  // depth for successive samples in a slice as its footprint contracts.
  let SLICES = i32(aoU.x);
  let STEPS = min(i32(aoU.y), select(3, select(4, 5, rpx > 22.0), rpx > 11.0));
  for (var s = 0; s < SLICES; s++) {
    let phi = (f32(s) + n1) * PI / f32(SLICES);
    let dir = vec2f(cos(phi), sin(phi));
    let dirV = vec3f(dir.x, -dir.y, 0.0);
    let ortho = dirV - V * dot(dirV, V);
    let axis = normalize(cross(dirV, V));
    let projN = N - axis * dot(N, axis);
    let projLen = length(projN);
    let cosN = clamp(dot(projN, V) / max(projLen, 1e-4), -1.0, 1.0);
    let n = sign(dot(ortho, projN)) * acos(cosN);
    var hc0 = -1.0; var hc1 = -1.0;
    for (var k = 0; k < STEPS; k++) {
      let t = (f32(k) + n2) / f32(STEPS);
      let stepPx = t * t * rpx + 1.5;
      // mip = clamp(floor(log2(stepPx * 0.25)), 0, maxMip): exact for the threshold powers of two.
      var mip = 0;
      if (stepPx >= 8.0) { mip = 1; }
      if (stepPx >= 16.0) { mip = 2; }
      if (stepPx >= 32.0) { mip = 3; }
      mip = min(mip, maxMip);
      let mScale = bitcast<f32>((u32(mip) + 128u) << 23u);
      let invMScale = bitcast<f32>((126u - u32(mip)) << 23u);
      let sh = u32(mip);
      let mdim = max(vec2i(baseDim.x >> sh, baseDim.y >> sh), vec2i(1));
      let off = dir * stepPx;
      hc0 = max(hc0, aoTap(pixf - off, mip, mScale, invMScale, mdim, center, z0, Pxy, r3sq, invR3, V));
      hc1 = max(hc1, aoTap(pixf + off, mip, mScale, invMScale, mdim, center, z0, Pxy, r3sq, invR3, V));
    }
    let h0 = n + max(-acos(clamp(hc0, -1.0, 1.0)) - n, -0.5 * PI);
    let h1 = n + min(acos(clamp(hc1, -1.0, 1.0)) - n, 0.5 * PI);
    let sn = sin(n);
    vis += projLen * ((cosN + 2.0 * h0 * sn - cos(2.0 * h0 - n)) + (cosN + 2.0 * h1 * sn - cos(2.0 * h1 - n))) * 0.25;
    let ob = ortho * inverseSqrt(max(dot(ortho, ortho), 1e-10));
    let ba = (h0 + h1) * 0.5;
    bent += (V * cos(ba) + ob * sin(ba)) * projLen;
  }
  let bv = normalize(bent + N * 0.15);
  let bw = normalize(view.camRight.xyz * bv.x + view.camUp.xyz * bv.y - view.camFwd.xyz * bv.z);
  return vec4f(sat(vis / f32(SLICES)), dist, octEncode(bw));
}`;

// Denoiser: depth- and normal-aware 3x3 blur of this frame, then depth-aware bilinear temporal blend.
// The 3x3 window is staged per 8x8 workgroup through a 10x10 shared tile (cur, decoded normal and bent normal), so
// each neighbour is fetched/decoded once instead of nine times per pixel.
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
var<workgroup> aoR: array<f32, 100>;
var<workgroup> aoZ: array<f32, 100>;
var<workgroup> aoN: array<vec3f, 100>;
var<workgroup> aoB: array<vec3f, 100>;
@compute @workgroup_size(8, 8) fn denoise(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let od = vec2i(textureDimensions(outTex));
  let q = vec2i(id.xy);
  let full = vec2i(view.size.xy) - 1;
  let lim = od - vec2i(1);
  let org = q - vec2i(lid.xy) - vec2i(1);
  let li = lid.x + lid.y * 8u;
  for (var k = li; k < 100u; k += 64u) {
    let g = clamp(org + vec2i(i32(k % 10u), i32(k / 10u)), vec2i(0), lim);
    let c = textureLoad(cur, g, 0);
    aoR[k] = c.r; aoZ[k] = c.g;
    if (c.g < 5.5e4) {
      aoN[k] = octDecode(textureLoad(gNormal, min(g * 2, full), 0).xy);
      aoB[k] = octDecode(c.ba);
    } else {
      aoN[k] = vec3f(0.0); aoB[k] = vec3f(0.0);
    }
  }
  workgroupBarrier();
  if (q.x >= od.x || q.y >= od.y) { return; }
  let ci = (i32(lid.y) + 1) * 10 + (i32(lid.x) + 1);
  let z = aoZ[ci];
  if (z >= 5.5e4) { textureStore(outTex, q, vec4f(1.0, 6.0e4, 0.0, 0.0)); return; }
  let n0 = aoN[ci];
  let depthScale = 40.0 / max(z, 1e-3);
  var sum = 0.0; var wsum = 0.0; var bsum = vec3f(0.0);
  var mn = 1.0; var mx = 0.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let k = ci + x + y * 10;
    let zk = aoZ[k];
    if (zk >= 5.5e4) { continue; }
    let nk = aoN[k];
    let rk = aoR[k];
    let nd = dot(nk, n0);
    let d = sat(nd);
    let d2 = d * d; let d4 = d2 * d2;
    let wn = d4 * d4;
    let az = abs(zk - z);
    let w = select(0.6, 1.0, x == 0 && y == 0) * wn / (0.02 + az * depthScale);
    sum += rk * w; wsum += w; bsum += aoB[k] * w;
    if (az < z * 0.05 && nd > 0.8) { mn = min(mn, rk); mx = max(mx, rk); }
  } }
  var v = select(aoR[ci], sum / max(wsum, 1e-6), wsum > 1e-6);
  var b = select(aoB[ci], normalize(bsum + vec3f(0.0, 1e-4, 0.0)), wsum > 1e-6);
  if (aoU.w < 0.999) {
    let pix = min(q * 2, full);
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
    this.slices = 3; this.steps = 5;
    this._aoData = new Float32Array(4);
  }
  async init() {
    [this.pZCopy, this.pZDown, this.pipeline, this.pDenoise] = await Promise.all([
      computePassPipeline('ssao-zcopy', ZPYR_COPY_CS, 'copy'),
      computePassPipeline('ssao-zdown', ZPYR_DOWN_CS, 'down'),
      fullscreenPipeline('ssao', AO_FS, [{ format: 'rgba16float' }]),
      computePassPipeline('ssao-denoise', DENOISE_CS, 'denoise'),
    ]);
    this.ubo = uniformBuffer('ssao', 16);
  }
  // w, h: scene resolution. Views of the G-buffer depth, normal and velocity targets.
  resize(w, h, viewUbo, depthView, normalView, velView) {
    for (const t of [this.zPyr, this.raw, ...(this.buffers || [])]) if (t) t.destroy();
    const hw = Math.max(1, w >> 1), hh = Math.max(1, h >> 1), U = GPUTextureUsage;
    const mips = Math.min(Z_MIPS, 1 + Math.floor(Math.log2(Math.max(hw, hh))));
    this.zMips = mips;
    this.zPyr = texture('ssao-zpyr', 'r32float', hw, hh, { mips, usage: U.TEXTURE_BINDING | U.STORAGE_BINDING });
    this.raw = texture('ssao-raw', 'rgba16float', hw, hh);
    // Alternate the denoised targets. Deferred lighting reads the current
    // one directly, leaving it in place for reprojection on the next frame.
    this.buffers = [0, 1].map((i) => texture('ssao-' + i, 'rgba16float', hw, hh, { usage: U.TEXTURE_BINDING | U.STORAGE_BINDING }));
    this.views = this.buffers.map((t) => t.createView());
    this.current = 1;
    this.hw = hw; this.hh = hh;
    this.rawView = this.raw.createView();
    const zMip = (m) => this.zPyr.createView({ baseMipLevel: m, mipLevelCount: 1 });
    this.gZCopy = bindGroup(this.pZCopy, 0, [viewUbo, depthView, zMip(0)]);
    this.gZDown = [];
    for (let m = 1; m < mips; m++) this.gZDown.push(bindGroup(this.pZDown, 0, [zMip(m - 1), zMip(m)]));
    this.group = bindGroup(this.pipeline, 0, [viewUbo, this.zPyr.createView(), normalView, this.ubo, blueNoiseView()]);
    this.gDenoise = this.views.map((dst, i) => bindGroup(this.pDenoise, 0,
      [viewUbo, this.rawView, this.views[1 - i], velView, dst, this.ubo, normalView]));
  }
  run(enc, reset) {
    const a = this._aoData;
    a[0] = this.slices; a[1] = this.steps; a[2] = this.zMips - 1; a[3] = reset ? 1 : 0.12;
    gpu.device.queue.writeBuffer(this.ubo, 0, a);
    let c = enc.beginComputePass({ label: 'ssao-zpyr' });
    dispatch2D(c, this.pZCopy, this.gZCopy, this.hw, this.hh);
    for (let m = 1; m < this.zMips; m++) dispatch2D(c, this.pZDown, this.gZDown[m - 1], Math.max(1, this.hw >> m), Math.max(1, this.hh >> m));
    c.end();
    drawFullscreen(enc, this.pipeline, [this.rawView], [this.group], 'ssao', [1, 6e4, 0, 0]);
    c = enc.beginComputePass({ label: 'ssao-denoise' });
    this.current = 1 - this.current;
    dispatch2D(c, this.pDenoise, this.gDenoise[this.current], this.hw, this.hh);
    c.end();
  }
}

export { SSAO };
