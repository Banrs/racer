// Post chain: temporal anti-aliasing (FSR 3.1 / legacy TAA), motion blur, pre-bloom curved-glass & visor/lens
// water compositing, bloom, fast bloom-chain lens ghosts, metered exposure, and AgX/Lottes display transform.
import { gpu, texture, fullscreenPipeline, bindGroup, drawFullscreen, sampler, shader, computePipeline, uniformBuffer, storageBuffer } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_VIEW_RAY, WGSL_TEMPORAL, WGSL_BRDF, HDR_FORMAT } from './common.js';
import { saturate } from '../core/math.js';
import { Windscreen, LensWater, WGSL_GLASS, LENS_TX, LENS_TY, LENS_MAX_TILE, LENS_TW, LENS_TH } from './windscreen.js';
import { Fsr3 } from './fsr3.js';

const BLOOM_LEVELS = 6;
const VEL_FORMAT = 'rg16float';
const CLEAR_BLACK = [0, 0, 0, 1];
const CLEAR_ZERO = [0, 0, 0, 0];

const TAA_FS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var curTex: texture_2d<f32>;
@group(0) @binding(2) var histTex: texture_2d<f32>;
@group(0) @binding(3) var velTex: texture_2d<f32>;
@group(0) @binding(4) var depthTex: texture_depth_2d;
@group(0) @binding(5) var lin: sampler;
${WGSL_VIEW_RAY}
${WGSL_TEMPORAL}
struct ExpoState { e: f32, avg: f32, goal: f32, ev: f32 }
@group(0) @binding(7) var<storage, read> expo: ExpoState;
fn expoT() -> f32 { return select(view.sunColor.w, expo.e, expo.e > 0.0) / view.preExp.x; }
fn histTap(uv: vec2f) -> vec3f { return tm(baseOf(textureSampleLevel(histTex, lin, uv, 0.0).rgb * view.preExp.z)); }
fn tm(c: vec3f) -> vec3f { let e = c * expoT(); return e / (1.0 + luma(e)); }
fn itm(c: vec3f) -> vec3f {
  let e = max(c, vec3f(0.0));
  return e / max(1.0 - min(luma(e), 0.995), 5e-3) / expoT();
}
const TAA_KNEE = 199.0;
fn baseOf(c: vec3f) -> vec3f { return c * min(1.0, TAA_KNEE / max(luma(c) * expoT(), 1e-9)); }
fn toY(c: vec3f) -> vec3f { return vec3f(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b); }
fn fromY(c: vec3f) -> vec3f { return vec3f(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }
fn histCatmull(uv: vec2f, size: vec2f) -> vec3f {
  let sp = uv * size; let p1 = floor(sp - 0.5) + 0.5; let f = sp - p1;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f)); let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f)); let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2; let o12 = w2 / w12;
  let t0 = (p1 - 1.0) / size; let t3 = (p1 + 2.0) / size; let t12 = (p1 + o12) / size;
  var r = vec3f(0.0);
  r += histTap(vec2f(t12.x, t0.y)) * (w12.x * w0.y);
  r += histTap(vec2f(t0.x, t12.y)) * (w0.x * w12.y);
  r += histTap(vec2f(t12.x, t12.y)) * (w12.x * w12.y);
  r += histTap(vec2f(t3.x, t12.y)) * (w3.x * w12.y);
  r += histTap(vec2f(t12.x, t3.y)) * (w12.x * w3.y);
  let wsum = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
  return max(r / wsum, vec3f(0.0));
}
struct TaaOut { @location(0) color: vec4f, @location(1) vel: vec4f }
@group(0) @binding(6) var velPrev: texture_2d<f32>;
@fragment fn fs_main(in: FsOut) -> TaaOut {
  let osize = view.outSize.xy;
  let rsize = view.size.xy;
  let maxP = vec2i(rsize) - 1;
  let k = min(osize.x * view.size.z, 2.0);
  let kc = 0.5 + 0.5 * k;
  let jpx = vec2f(view.jitter.x * 0.5 * rsize.x, -view.jitter.y * 0.5 * rsize.y);
  let rp = in.uv * rsize;
  let q0 = vec2i(floor(rp));
  var m1 = vec3f(0.0); var m2 = vec3f(0.0);
  var nmin = vec3f(1e9); var nmax = vec3f(-1e9);
  var cf = vec3f(0.0); var wf = 0.0; var wmax = 0.0;
  var xf = vec3f(0.0); var xmax = vec3f(0.0);
  var best = -1.0; var bestP = clamp(q0, vec2i(0), maxP);
  var vlo = vec2f(1e9); var vhi = vec2f(-1e9);
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let qq = q0 + vec2i(x, y);
    let q = clamp(qq, vec2i(0), maxP);
    let cl = hdr3(textureLoad(curTex, q, 0).rgb);
    let cb = baseOf(cl);
    let c = toY(tm(cb));
    m1 += c; m2 += c * c; nmin = min(nmin, c); nmax = max(nmax, c);
    let d = vec2f(qq) + 0.5 - jpx - rp;
    let w = exp(-2.29 * dot(d, d) * kc * kc);
    cf += c * w; wf += w; wmax = max(wmax, exp(-2.29 * dot(d, d) * k * k));
    xf += (cl - cb) * w; xmax = max(xmax, cl - cb);
    let dz = textureLoad(depthTex, q, 0);
    if (dz > best) { best = dz; bestP = q; }
    let vq = textureLoad(velTex, q, 0).xy;
    vlo = min(vlo, vq); vhi = max(vhi, vq);
  } }
  let cur = cf / max(wf, 1e-6);
  var vel = textureLoad(velTex, bestP, 0).xy;
  if (best <= 0.0) {
    let dir = viewRayUV(in.uv, vec2f(0.0));
    let pc = view.prevViewProjNJ * vec4f(dir, 0.0);
    let pu = ndcToUv(pc.xy / max(pc.w, 1e-4));
    vel = in.uv - pu;
  }
  vel = finite4(vec4f(vel, 0.0, 0.0), vec4f(0.0)).xy;
  let prevUV = in.uv - vel;
  let speed = length(vel * osize);
  let speedN = speed * dtScale60();
  let edge = sat((length((vhi - vlo) * osize) - 1.5) / 6.0);
  let hs = finite4(textureSampleLevel(histTex, lin, prevUV, 0.0), vec4f(0.0));
  var hist = toY(histCatmull(prevUV, osize));
  let pp = clamp(vec2i(prevUV * osize), vec2i(0), vec2i(osize) - 1);
  let vp = textureLoad(velPrev, pp, 0).xy * prevDtScale();
  let dvel = length((vp - vel) * osize);
  let rel = dvel / max(max(speed, length(vp * osize)), 1.0);
  let disocc = sat((dvel - 1.0) / 2.0) * sat((rel - 0.45) / 0.25);
  let mean = m1 / 9.0;
  let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3f(0.0)));
  let gamma = mix(1.25, 0.78, sat(speedN / 4.0)) * mix(1.0, 0.80, edge);
  let mv = max(sat(speedN / 2.0), edge);
  let lo = mix(mean - gamma * sigma, max(nmin, mean - gamma * sigma), mv);
  let hi = mix(mean + gamma * sigma, min(nmax, mean + gamma * sigma), mv);
  let ctr = 0.5 * (hi + lo); let ext = 0.5 * abs(hi - lo) + 1e-5;
  let dv = hist - ctr;
  let units = abs(dv / ext);
  let mu = max(units.x, max(units.y, units.z));
  if (mu > 1.0) { hist = ctr + dv / mu; }
  // Rapidly reset history on strong lighting-change / disocclusion divergence (clears moving-car/wiper trails in 1-2 frames)
  let cap = mix(10.0, 4.0, sat(speedN / 20.0)) * mix(1.0, 0.60, edge);
  var H = finite4(vec4f(min(hs.a, cap) * (1.0 - disocc) * mix(1.0, 0.15, sat((mu - 1.0) * 1.5))), vec4f(0.0)).x;
  if (prevUV.x < 0.0 || prevUV.x > 1.0 || prevUV.y < 0.0 || prevUV.y > 1.0 || view.misc2.z > 0.5) { H = 0.0; }
  let wc = max(wmax, 0.03);
  let alpha = wc / (H + wc);
  let outc = fromY(mix(hist, cur, alpha));
  let hl = hs.rgb * view.preExp.z;
  let xp = hl - baseOf(hl);
  let xh = min(xp, max(2.0 * xmax, 0.75 * xp));
  let xo = mix(xh, xf / max(wf, 1e-6), alpha);
  var o: TaaOut;
  o.color = vec4f(hdr3(itm(max(outc, vec3f(0.0))) + max(xo, vec3f(0.0))), H + wc);
  let dbg = i32(view.misc2.y + 0.5);
  if (dbg == 9) { o.color = vec4f(itm(vec3f(max(disocc, edge * 0.5), sat(alpha * 3.0), sat(mu - 1.0)) * 0.7), 1.0); }
  if (dbg == 10) { o.color = vec4f(itm(vec3f(min(abs(vel * osize) / 16.0, vec2f(1.0)), 0.0) * 0.7), 1.0); }
  o.vel = vec4f(vel, 0.0, 0.0);
  return o;
}`;

// ---- motion blur: per-pixel reconstruction filter ---------------------------------------------------------------
const WGSL_MB = /* wgsl */`
struct MbU { k: f32, cap: f32, ssrOn: f32, pad1: f32 }
fn mbScale() -> f32 { return view.pad.x * 0.5 * (1.0 / 60.0) / max(view.camFwd.w, 1.0 / 400.0); }
fn capLen(v: vec2f, cap: f32) -> vec2f { let l = length(v); return select(v, v * (cap / l), l > cap); }`;

const MB_TILE_X = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> mb: MbU;
@group(0) @binding(2) var velTex: texture_2d<f32>;
${WGSL_MB}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let t = vec2i(in.pos.xy);
  let K = i32(mb.k);
  let size = vec2i(view.outSize.xy);
  let s = view.outSize.xy * mbScale();
  var best = vec2f(0.0); var bl = -1.0;
  for (var x = 0; x < K; x++) {
    let q = vec2i(min(t.x * K + x, size.x - 1), t.y);
    let v = textureLoad(velTex, q, 0).xy * s;
    let l = dot(v, v);
    if (l > bl) { bl = l; best = v; }
  }
  return vec4f(capLen(best, mb.cap), 0.0, 1.0);
}`;
const MB_TILE_Y = /* wgsl */`
struct MbU { k: f32, cap: f32, ssrOn: f32, pad1: f32 }
@group(0) @binding(0) var<uniform> mb: MbU;
@group(0) @binding(1) var src: texture_2d<f32>;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let t = vec2i(in.pos.xy);
  let K = i32(mb.k);
  let h = i32(textureDimensions(src).y);
  var best = vec2f(0.0); var bl = -1.0;
  for (var y = 0; y < K; y++) {
    let v = textureLoad(src, vec2i(t.x, min(t.y * K + y, h - 1)), 0).xy;
    let l = dot(v, v);
    if (l > bl) { bl = l; best = v; }
  }
  return vec4f(best, 0.0, 1.0);
}`;
const MB_NEIGHBOUR = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var src: texture_2d<f32>;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let t = vec2i(in.pos.xy);
  let mx = vec2i(textureDimensions(src)) - 1;
  var best = vec2f(0.0); var bl = -1.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let v = textureLoad(src, clamp(t + vec2i(x, y), vec2i(0), mx), 0).xy;
    let l = dot(v, v);
    let diag = x != 0 && y != 0;
    let toward = dot(v, -vec2f(f32(x), f32(y))) > 0.0;
    if (l > bl && (!diag || toward)) { bl = l; best = v; }
  } }
  return vec4f(best, 0.0, 1.0);
}`;
const MB_GATHER = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> mb: MbU;
@group(0) @binding(2) var src: texture_2d<f32>;
@group(0) @binding(3) var velTex: texture_2d<f32>;
@group(0) @binding(4) var depthTex: texture_depth_2d;
@group(0) @binding(5) var nbrTex: texture_2d<f32>;
@group(0) @binding(6) var lin: sampler;
@group(0) @binding(7) var ssrTex: texture_2d<f32>;
${WGSL_MB}
fn cone(d: f32, l: f32) -> f32 { return sat(1.0 - d / l); }
fn reflMoving(p: vec2i) -> f32 {
  if (mb.ssrOn < 0.5) { return 0.0; }
  let d = vec2i(textureDimensions(ssrTex));
  if (d.x <= 1) { return 0.0; }
  let a = textureLoad(ssrTex, min(vec2i(vec2f(p) * vec2f(d) * view.outSize.zw), d - 1), 0).a;
  return select(0.0, sat(a - 2.0), a >= 1.5);
}
fn cyl(d: f32, l: f32) -> f32 { return 1.0 - smoothstep(0.95 * l, 1.05 * l, d); }
fn linZ(p: vec2i) -> f32 {
  let r = min(vec2i(vec2f(p) * view.size.xy * view.outSize.zw), vec2i(view.size.xy) - 1);
  return view.camRight.w / max(textureLoad(depthTex, r, 0), 1e-7);
}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let pix = vec2i(in.pos.xy);
  let size = view.outSize.xy;
  let maxP = vec2i(size) - 1;
  let c0 = textureLoad(src, pix, 0).rgb;
  // Gentle 2x2 ordered jitter hides tile seams without injecting post-AA white-noise stipple
  let b2 = vec2f(f32(pix.x & 1), f32(pix.y & 1)) - 0.5;
  let tdim = vec2i(textureDimensions(nbrTex)) - 1;
  let tp = clamp(vec2i((in.pos.xy + b2 * mb.k * 0.25) / mb.k), vec2i(0), tdim);
  let vN = textureLoad(nbrTex, tp, 0).xy;
  let lenN = length(vN);
  if (lenN < 0.5) { return vec4f(c0, 1.0); }
  let s = size * mbScale();
  let mX = reflMoving(pix);
  let vX = capLen(textureLoad(velTex, pix, 0).xy * s, mb.cap) * (1.0 - mX);
  let lenX = max(length(vX), 0.5);
  let zX = linZ(pix);
  // Smooth 4x4 Bayer ordered offset (eliminates diagonal IGN hatching/stipple in strongly blurred asphalt)
  let bx = u32(pix.x) & 3u; let by = u32(pix.y) & 3u;
  let b4 = f32(((bx & 1u) << 3u) | (((bx ^ by) & 1u) << 2u) | ((bx & 2u)) | (((bx ^ by) & 2u) >> 1u)) * (1.0 / 16.0);
  let j = (b4 - 0.5) * 0.35;
  var sum = c0 / lenX; var wsum = 1.0 / lenX;
  const PAIRS = 6;
  let ownDir = lenX > 1.0 && lenX < lenN * 0.7;
  for (var i = 0; i < PAIRS; i++) {
    let useOwn = ownDir && (i & 1) == 1;
    let dv = select(vN, vX, useOwn);
    let dvLen = max(length(dv), 1e-4);
    let dvDir = dv / dvLen;
    let t = (f32(i) + 0.5 + j) / f32(PAIRS);
    let dist = t * select(lenN, lenX, useOwn);
    let alignX = sat(abs(dot(vX, dvDir)) / max(lenX, 0.5));
    for (var sd = -1.0; sd <= 1.0; sd += 2.0) {
      let q = in.pos.xy + dv * (t * sd);
      let qi = clamp(vec2i(q), vec2i(0), maxP);
      let mY = reflMoving(qi);
      let vY = capLen(textureLoad(velTex, qi, 0).xy * s, mb.cap) * (1.0 - mY);
      let lenY = max(length(vY), 0.5);
      let zY = linZ(qi);
      let ext = 0.025 * min(zX, zY) + 0.04;
      // Directional velocity alignment (Jimenez 2014): prevents moving foreground cars/wipers from smearing along orthogonal road vectors
      let alignY = sat(abs(dot(vY, dvDir)) / max(lenY, 0.5));
      let fg = sat(1.0 - (zY - zX) / ext) * (1.0 - mX * (1.0 - mY)) * alignY;
      let bg = sat(1.0 - (zX - zY) / ext) * (1.0 - mY * (1.0 - mX)) * alignX;
      let a = fg * cone(dist, lenY) + bg * cone(dist, lenX) + 2.0 * cyl(dist, lenY) * cyl(dist, lenX) * alignY * alignX;
      sum += textureSampleLevel(src, lin, q / size, 0.0).rgb * a; wsum += a;
    }
  }
  return vec4f(mix(c0, sum / wsum, sat(lenN - 0.5)), 1.0);
}`;

// ---- bloom passes (fixed KARIS_KNEE to suppress single-pixel specular fireflies!) -------------------------------
const WGSL_BLOOM_IO = /* wgsl */`
struct P { texel: vec2f, first: f32, pad: f32 }
@group(0) @binding(0) var<uniform> prm: P;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var lin: sampler;
fn s(uv: vec2f, o: vec2f) -> vec3f { return textureSampleLevel(src, lin, uv + o * prm.texel, 0.0).rgb; }`;
const BLOOM_DOWN_FS = /* wgsl */`
${WGSL_COMMON}
${WGSL_BLOOM_IO}
// Soft firefly knee at 32x display white: suppresses single-pixel specular aliasing while preserving floodlights & sun
const KARIS_KNEE = 32.0;
fn kw(c: vec3f) -> f32 { return 1.0 / (1.0 + luma(c) * prm.pad / KARIS_KNEE); }
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let uv = in.uv;
  let a = s(uv, vec2f(-2.0, -2.0)); let b = s(uv, vec2f(0.0, -2.0)); let c = s(uv, vec2f(2.0, -2.0));
  let d = s(uv, vec2f(-2.0, 0.0)); let e = s(uv, vec2f(0.0, 0.0)); let f = s(uv, vec2f(2.0, 0.0));
  let g = s(uv, vec2f(-2.0, 2.0)); let h = s(uv, vec2f(0.0, 2.0)); let i = s(uv, vec2f(2.0, 2.0));
  let j = s(uv, vec2f(-1.0, -1.0)); let k = s(uv, vec2f(1.0, -1.0)); let l = s(uv, vec2f(-1.0, 1.0)); let m = s(uv, vec2f(1.0, 1.0));
  var r: vec3f;
  if (prm.first > 0.5) {
    let g0 = (j + k + l + m) * 0.25; let g1 = (a + b + d + e) * 0.25; let g2 = (b + c + e + f) * 0.25;
    let g3 = (d + e + g + h) * 0.25; let g4 = (e + f + h + i) * 0.25;
    let w0 = kw(g0) * 0.5; let w1 = kw(g1) * 0.125; let w2 = kw(g2) * 0.125; let w3 = kw(g3) * 0.125; let w4 = kw(g4) * 0.125;
    r = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / (w0 + w1 + w2 + w3 + w4);
  } else {
    r = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
  }
  return vec4f(r, 1.0);
}`;

const BLOOM_UP_FS = /* wgsl */`
${WGSL_BLOOM_IO}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let uv = in.uv;
  var r = s(uv, vec2f(0.0)) * 4.0;
  r += (s(uv, vec2f(-1.0, 0.0)) + s(uv, vec2f(1.0, 0.0)) + s(uv, vec2f(0.0, -1.0)) + s(uv, vec2f(0.0, 1.0))) * 2.0;
  r += s(uv, vec2f(-1.0, -1.0)) + s(uv, vec2f(1.0, -1.0)) + s(uv, vec2f(-1.0, 1.0)) + s(uv, vec2f(1.0, 1.0));
  return vec4f(r / 16.0, prm.first);
}`;

// ---- exposure histogram -----------------------------------------------------------------------------------------
const EXPO_BINS = 128;
const WGSL_EXPO_U = /* wgsl */`
struct ExpoU {
  range: vec4f,
  adapt: vec4f,
  key: vec4f,
  clampG: vec4f,
}
struct ExpoState { e: f32, avg: f32, goal: f32, ev: f32 }`;
const EXPO_CS = /* wgsl */`
${WGSL_EXPO_U}
@group(0) @binding(0) var<uniform> eu: ExpoU;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> bins: array<atomic<u32>, ${EXPO_BINS}>;
@group(0) @binding(3) var<storage, read_write> state: ExpoState;
@group(0) @binding(4) var veil: texture_2d<f32>;
@group(0) @binding(5) var lin: sampler;
var<workgroup> local: array<atomic<u32>, ${EXPO_BINS}>;
@compute @workgroup_size(16, 16) fn hist(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li < ${EXPO_BINS}u) { atomicStore(&local[li], 0u); }
  workgroupBarrier();
  let fd = vec2f(textureDimensions(src));
  let dims = max(vec2u(textureDimensions(src)) / 4u, vec2u(1u));
  if (gid.x < dims.x && gid.y < dims.y) {
    let uv = (vec2f(gid.xy) + 0.5) / vec2f(dims);
    var f = vec3f(0.0);
    for (var k = 0; k < 4; k++) { f += textureSampleLevel(src, lin, uv + (vec2f(f32(k & 1), f32(k >> 1)) * 2.0 - 1.0) / fd, 0.0).rgb; }
    let c = mix(f * 0.25, textureSampleLevel(veil, lin, uv, 0.0).rgb, eu.clampG.w) * eu.clampG.z;
    let l = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    let w = (1.0 - 0.7 * distance(uv, vec2f(0.5, 0.56))) * mix(0.5, 1.0, smoothstep(0.2, 0.6, uv.y));
    let b = u32(clamp((log2(max(l, 1e-6)) - eu.range.x) / eu.range.y * ${EXPO_BINS}.0, 0.0, ${EXPO_BINS - 1}.0));
    atomicAdd(&local[b], u32(max(w, 0.05) * 16.0 + 0.5));
  }
  workgroupBarrier();
  if (li < ${EXPO_BINS}u) { let n = atomicLoad(&local[li]); if (n > 0u) { atomicAdd(&bins[li], n); } }
}
@compute @workgroup_size(1) fn average() {
  var total = 0.0;
  for (var i = 0u; i < ${EXPO_BINS}u; i++) { total += f32(atomicLoad(&bins[i])); }
  let lo = total * eu.range.z; let hi = total * eu.range.w;
  var acc = 0.0; var sum = 0.0; var wsum = 0.0;
  for (var i = 0u; i < ${EXPO_BINS}u; i++) {
    let n = f32(atomicLoad(&bins[i]));
    let take = max(min(acc + n, hi) - max(acc, lo), 0.0);
    sum += take * (eu.range.x + (f32(i) + 0.5) / ${EXPO_BINS}.0 * eu.range.y);
    wsum += take; acc += n;
    atomicStore(&bins[i], 0u);
  }
  let avg = exp2(select(log2(0.18 / eu.key.w), sum / max(wsum, 1e-6), wsum > 0.0));
  let key = eu.key.x * pow(clamp(avg / 3000.0, 1e-5, 4.0), eu.key.y);
  let guide = eu.key.w;
  let goal = clamp(key / max(avg, 1e-6) * exp2(eu.key.z), guide * eu.clampG.x, guide * eu.clampG.y);
  let goalEv = log2(goal);
  var ev = goalEv;
  if (eu.adapt.w < 0.5 && state.e > 0.0) {
    let rate = select(eu.adapt.y, eu.adapt.x, goalEv > state.ev);
    ev = state.ev + (goalEv - state.ev) * (1.0 - exp(-eu.adapt.z * rate));
  }
  state.e = exp2(ev); state.avg = avg; state.goal = goal; state.ev = ev;
}`;

const POST_U = /* wgsl */`
struct PostU {
  curve: vec4f,       // Lottes a, d, b, c
  look: vec4f,        // x = peak, y = saturation, z = purkinje, w = bloom mix
  wb: vec4f,          // white balance rgb, w = vignette
  lo: vec4f,          // shadow tint rgb, w = grain
  hi: vec4f,          // highlight tint rgb, w = sharpen
  lens: vec4f,        // x = ghost reflectance, y = chromatic aberration, z = ghost threshold, w = 1 if FSR RCAS active
  sun: vec4f,         // xy = sun uv, z = in frame, w = ghost blend
  drops: vec4f,       // x = lens/visor water active, y = lens flow, z = windscreen water active, w = unused
}`;

// ---- Photorealistic Visor (SF-26) & Chase-Cam Lens Water (Half-Res, Analytical Bokeh, Zero Black Blobs!) -------
const DROPS_FS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_BRDF}
${POST_U}
${WGSL_GLASS}
${WGSL_VIEW_RAY}
const LENS_TX = ${LENS_TX}u;
const LENS_TY = ${LENS_TY}u;
const LENS_MAX_TILE = ${LENS_MAX_TILE}u;

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> pu: PostU;
@group(0) @binding(2) var<uniform> U: GlassSimU;
@group(0) @binding(3) var<storage, read> drops: array<WDrop>;
@group(0) @binding(4) var<storage, read> tileCount: array<u32>;
@group(0) @binding(5) var<storage, read> tileIdx: array<u32>;
@group(0) @binding(6) var trailTex: texture_2d<f32>;
@group(0) @binding(7) var sceneTex: texture_2d<f32>;
@group(0) @binding(8) var fineTex: texture_2d<f32>;
@group(0) @binding(9) var coarseTex: texture_2d<f32>;
@group(0) @binding(10) var lin: sampler;
@group(0) @binding(11) var skyTex: texture_cube<f32>;

@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  if (pu.drops.x <= 0.0) { return vec4f(0.0); }
  let visor = U.env.w < 1.5;
  // Screen UV (y flipped so v=0 is bottom, v=1 is top — matches gravity & airflow!)
  let uvG = vec2f(in.uv.x, 1.0 - in.uv.y);
  let tx = u32(clamp(i32(uvG.x * f32(LENS_TX)), 0, i32(LENS_TX) - 1));
  let ty = u32(clamp(i32(uvG.y * f32(LENS_TY)), 0, i32(LENS_TY) - 1));
  let tid = ty * LENS_TX + tx;
  let cnt = min(tileCount[tid], LENS_MAX_TILE);

  var bestH = 0.0;
  var dropSlope = vec2f(0.0);
  var dropAlpha = 0.0;
  var dropSize = 0.0;
  for (var k = 0u; k < cnt; k++) {
    let j = tileIdx[tid * LENS_MAX_TILE + k];
    let d = drops[j];
    let r = d.v.z;
    if (r <= 1e-6) { continue; }
    let dM = (uvG - d.p.xy) * U.dims.xy;
    let velM = d.v.xy * U.dims.xy;
    let spd = length(velM);
    let dir = select(vec2f(0.0, -1.0), velM / spd, spd > 0.008);
    let perp = vec2f(-dir.y, dir.x);
    let st = d.v.w;
    let along = dot(dM, dir);
    let across = dot(dM, perp);
    let aScaled = select(along / st, along, along >= 0.0);
    let ang = atan2(across, aScaled);
    let wob = 1.0 + 0.05 * sin(3.0 * ang + d.m.w);
    // Analytical edge softening: crisp fine beads on SF-26 visor; subtle soft bokeh on chase lens
    let softness = select(0.36, 0.14, visor);
    let dl = length(vec2f(aScaled, across)) / max(r * wob * (1.0 + softness * 0.25), 1e-5);
    if (dl >= 1.0) { continue; }
    let aMask = smoothstep(1.0, 1.0 - mix(0.18, 0.52, softness), dl);
    let h = sqrt(max(1.0 - dl * dl, 0.0)) * r;
    if (h * aMask > bestH) {
      bestH = h * aMask;
      let sl = (dir * (aScaled / max(r, 1e-5)) + perp * (across / max(r, 1e-5))) / max(sqrt(max(1.0 - dl * dl * 0.78, 0.14)), 0.32);
      dropSlope = clamp(sl, vec2f(-1.45), vec2f(1.45));
      dropAlpha = max(dropAlpha, aMask * select(0.58, 0.84, visor));
      dropSize = r;
    }
  }

  // Delicate translucent rivulet trails (crisp sleek streams on SF-26 visor, subtle on chase lens)
  let tStep = vec2f(1.0 / ${LENS_TW}.0, 1.0 / ${LENS_TH}.0);
  let trC = textureSampleLevel(trailTex, lin, uvG, 0.0).r;
  let trR = textureSampleLevel(trailTex, lin, uvG + vec2f(tStep.x, 0.0), 0.0).r;
  let trL = textureSampleLevel(trailTex, lin, uvG - vec2f(tStep.x, 0.0), 0.0).r;
  let trU = textureSampleLevel(trailTex, lin, uvG + vec2f(0.0, tStep.y), 0.0).r;
  let trD = textureSampleLevel(trailTex, lin, uvG - vec2f(0.0, tStep.y), 0.0).r;
  let trailSlope = vec2f(trL - trR, trD - trU) * select(0.85, 1.35, visor);
  let trailMask = smoothstep(0.08, 0.45, trC) * select(0.18, 0.32, visor);

  var slope = mix(trailSlope, dropSlope, dropAlpha);
  // Keep SF-26 lower cockpit steering wheel HUD clean & readable (gentle fade near bottom-center)
  let hudKeep = select(1.0, 1.0 - 0.75 * smoothstep(0.62, 0.92, in.uv.y) * (1.0 - smoothstep(0.18, 0.38, abs(in.uv.x - 0.5))), visor);
  let alpha = sat(max(dropAlpha, trailMask)) * hudKeep;
  if (alpha <= 0.004) { return vec4f(0.0); }

  let viewDir = normalize(viewRayUV(in.uv, vec2f(0.0)));
  let nWater = normalize(-viewDir + view.camRight.xyz * (slope.x * 0.58) + view.camUp.xyz * (slope.y * 0.58));
  let ndv = sat(dot(nWater, -viewDir));
  let F = min(wcFresnel(ndv), 0.32);

  // Clean crisp Snell refraction (zero murky dark soap-bubble look!)
  let refrScale = select(0.032, 0.024, visor) * mix(0.65, 1.25, clamp(dropSize * 1800.0, 0.0, 1.0));
  let refrUV = clamp(in.uv + vec2f(-slope.x, slope.y) * refrScale, vec2f(0.004), vec2f(0.996));
  let sharpCol = textureSampleLevel(sceneTex, lin, refrUV, 0.0).rgb;
  let blurCol = textureSampleLevel(fineTex, lin, refrUV, 0.0).rgb;
  let refrCol = mix(sharpCol, blurCol, select(0.42, 0.16, visor));

  // Upper-hemisphere sky Fresnel reflection + sun & headlight/floodlight specular glints
  let reflDir = reflect(viewDir, nWater);
  let skyDir = normalize(vec3f(reflDir.x, max(reflDir.y, 0.08), reflDir.z));
  let skyRefl = textureSampleLevel(skyTex, lin, skyDir, 0.7).rgb * view.preExp.x;
  var col = refrCol * (1.0 - F * 0.85) + skyRefl * (F * 0.88);

  let L = normalize(view.sunDir.xyz);
  let H = normalize(L - viewDir);
  let sunGlint = D_GGX(sat(dot(nWater, H)), select(0.08, 0.045, visor)) * 0.24 * max(F, 0.04) * sat(dot(nWater, L)) * view.sunDir.w;
  col += view.sunColor.rgb * (sunGlint * 0.015 * view.preExp.x);

  let glowUV = clamp(in.uv + vec2f(-slope.x, slope.y) * 0.075, vec2f(0.01), vec2f(0.99));
  col += textureSampleLevel(coarseTex, lin, glowUV, 0.0).rgb * (smoothstep(0.28, 1.1, length(slope)) * dropAlpha * 0.28);

  return vec4f(hdr3(col * alpha), alpha);
}`;

// Premultiplied-alpha composite pass for blending windscreen / visor water into HDR scene BEFORE bloom & CA
const WATER_COMP_FS = /* wgsl */`
@group(0) @binding(0) var waterTex: texture_2d<f32>;
@group(0) @binding(1) var lin: sampler;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  return textureSampleLevel(waterTex, lin, in.uv, 0.0);
}`;
// Combined scene + water copy-composite used ONLY when TAA is active and motion blur is off (keeps TAA history clean)
const WATER_COPY_COMP_FS = /* wgsl */`
@group(0) @binding(0) var sceneTex: texture_2d<f32>;
@group(0) @binding(1) var waterTex: texture_2d<f32>;
@group(0) @binding(2) var lin: sampler;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let c = textureLoad(sceneTex, vec2i(in.pos.xy), 0).rgb;
  let w = textureSampleLevel(waterTex, lin, in.uv, 0.0);
  return vec4f(c * (1.0 - w.a) + w.rgb, 1.0);
}`;

// Scene downsample for water refraction (plain energy-preserving mean)
const WATER_DOWN_FS = /* wgsl */`
@group(0) @binding(0) var srcT: texture_2d<f32>;
@group(0) @binding(1) var lin: sampler;
@group(0) @binding(2) var<uniform> P: vec4f;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let n = max(i32(P.z), 1);
  let uv0 = floor(in.pos.xy) * P.xy;
  var acc = vec3f(0.0);
  for (var j = 0; j < n; j++) {
    for (var i = 0; i < n; i++) {
      acc += textureSampleLevel(srcT, lin, uv0 + (vec2f(f32(i), f32(j)) + 0.5) / f32(n) * P.xy, 0.0).rgb;
    }
  }
  return vec4f(acc / f32(n * n), 1.0);
}`;

// ---- Fast Bloom-Chain Lens Ghosts (~18 taps instead of ~300 taps/px!) -------------------------------------------
const GHOST_FS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_EXPO_U}
${POST_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> pu: PostU;
@group(0) @binding(2) var srcFine: texture_2d<f32>;
@group(0) @binding(3) var srcCoarse: texture_2d<f32>;
@group(0) @binding(4) var lin: sampler;
@group(0) @binding(5) var<storage, read> expo: ExpoState;

// scale through centre, coarse mip mix (0 = fine 67p, 1 = coarse 34p), relative weight
const GS = array<vec3f, 6>(vec3f(0.58, 0.0, 1.0), vec3f(0.22, 0.0, 0.65), vec3f(-0.22, 0.15, 0.8),
                           vec3f(-0.48, 0.45, 0.55), vec3f(-0.9, 0.8, 0.45), vec3f(-1.35, 1.0, 0.3));
const GC = array<vec3f, 6>(vec3f(1.0, 0.86, 0.7), vec3f(0.82, 0.9, 1.0), vec3f(0.94, 1.0, 0.88),
                           vec3f(1.0, 0.84, 0.88), vec3f(0.84, 0.9, 1.0), vec3f(1.0, 0.93, 0.82));

fn brightAt(uv: vec2f, coarseW: f32, e: f32) -> vec3f {
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return vec3f(0.0); }
  let c0 = textureSampleLevel(srcFine, lin, uv, 0.0).rgb;
  let c1 = textureSampleLevel(srcCoarse, lin, uv, 0.0).rgb;
  let c = mix(c0, c1, coarseW);
  let l = luma(c) * e;
  let edge = sat(min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)) / 0.05);
  let vig = pow(sat(1.0 - length(uv - 0.5) * 1.35), 0.75);
  return c * (max(l - pu.lens.z, 0.0) / max(l, 1e-6) * edge * vig);
}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let e = max(expo.e, 1e-12) / view.preExp.x;
  let radial = in.uv - 0.5;
  var acc = vec3f(0.0);
  for (var i = 0; i < 6; i++) {
    let s = GS[i].x;
    let cw = GS[i].y;
    let p0 = 0.5 + radial / s;
    let disp = radial * (0.012 / max(abs(s), 0.2));
    // Subtle chromatic dispersion across 3 taps per ghost (18 taps total — 15x faster than 300-tap gather!)
    let r = brightAt(p0 + disp, cw, e).r;
    let g = brightAt(p0, cw, e).g;
    let b = brightAt(p0 - disp, cw, e).b;
    acc += GC[i] * vec3f(r, g, b) * (GS[i].z / max(s * s, 0.25));
  }
  return vec4f(acc * (pu.lens.x * 0.45), pu.sun.w);
}`;

// ---- display transform (clean — water already composited pre-bloom & pre-CA!) -----------------------------------
const FINAL_FS = (hdr) => /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_EXPO_U}
${POST_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var scene: texture_2d<f32>;
@group(0) @binding(2) var bloom: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> expo: ExpoState;
@group(0) @binding(4) var lin: sampler;
@group(0) @binding(5) var<uniform> pu: PostU;
@group(0) @binding(6) var ghostTex: texture_2d<f32>;
const AGX_IN = mat3x3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                       0.0784335999999992, 0.878468636469772, 0.0784336,
                       0.0792237451477643, 0.0791661274605434, 0.879142973793104);
const AGX_OUT = mat3x3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                        -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                        -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
fn curve(x: vec3f) -> vec3f {
  let xa = pow(max(x, vec3f(0.0)), vec3f(pu.curve.x));
  let xad = pow(max(x, vec3f(0.0)), vec3f(pu.curve.x * pu.curve.y));
  return min(xa / (xad * pu.curve.z + pu.curve.w), vec3f(1.0));
}
fn srgbEncode(c: vec3f) -> vec3f {
  let lo = c * 12.92; let hi = 1.055 * pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.4)) - 0.055;
  return select(hi, lo, c <= vec3f(0.0031308));
}
fn displayTransform(c0: vec3f) -> vec3f {
  var c = AGX_IN * c0;
  c = curve(c);
  c = max(AGX_OUT * c, vec3f(0.0));
  let l = luma(c);
  c = max(vec3f(l) + pu.look.y * (c - vec3f(l)), vec3f(0.0));
  let t = smoothstep(0.02, 0.6, l * pu.look.x);
  c *= mix(pu.lo.rgb, pu.hi.rgb, t);
  return c * pu.look.x;
}
fn displayTransformHDR(c0: vec3f) -> vec3f {
  let peak = pu.look.x;
  let ci = max(c0, vec3f(0.0));
  let Yi = max(luma(ci), 1e-9);
  let Yo = curve(vec3f(Yi)).x * peak;
  var c = mix(ci * (Yo / Yi), vec3f(Yo), smoothstep(0.5 * peak, peak, Yo));
  let l = luma(c);
  c = max(vec3f(l) + pu.look.y * (c - vec3f(l)), vec3f(0.0));
  c *= mix(pu.lo.rgb, pu.hi.rgb, smoothstep(0.02, 0.6, l));
  let Y = luma(c); let mx = max(c.r, max(c.g, c.b));
  if (mx > peak && Y < peak) { c = vec3f(Y) + (c - vec3f(Y)) * ((peak - Y) / (mx - Y)); }
  return min(c, vec3f(peak));
}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let uv = in.uv;
  let e = expo.e / view.preExp.x;
  let st = view.outSize.zw;
  var c = textureLoad(scene, vec2i(in.pos.xy), 0).rgb;
  let rad = (uv - 0.5) * vec2f(view.outSize.x * view.outSize.w, 1.0);
  let ca = pu.lens.y * dot(rad, rad);
  if (ca > 0.05) {
    let dca = (uv - 0.5) * st * ca * 2.0 / max(length(uv - 0.5) * 2.0, 1e-3);
    c = vec3f(textureSampleLevel(scene, lin, uv + dca, 0.0).r, c.g, textureSampleLevel(scene, lin, uv - dca, 0.0).b);
  }
  if (pu.lens.w < 0.5) {
    let n = textureSampleLevel(scene, lin, uv + vec2f(0.0, -st.y), 0.0).rgb; let s = textureSampleLevel(scene, lin, uv + vec2f(0.0, st.y), 0.0).rgb;
    let w = textureSampleLevel(scene, lin, uv + vec2f(-st.x, 0.0), 0.0).rgb; let ea = textureSampleLevel(scene, lin, uv + vec2f(st.x, 0.0), 0.0).rgb;
    let lc = sqrt(luma(c) * e); let ln = sqrt(luma(n) * e); let ls = sqrt(luma(s) * e); let lw = sqrt(luma(w) * e); let le = sqrt(luma(ea) * e);
    let lmin = min(lc, min(min(ln, ls), min(lw, le))); let lmax = max(lc, max(max(ln, ls), max(lw, le)));
    let amp = sqrt(sat(min(lmin, 2.0 - lmax) / max(lmax, 1e-5)));
    let k = -amp * min(pu.hi.w + 0.1 * sat((1.0 - view.misc2.w) / 0.4), 0.20);
    let lsharp = clamp((lc + (ln + ls + lw + le) * k) / (1.0 + 4.0 * k), lmin, lmax);
    c *= (lsharp * lsharp) / max(lc * lc, 1e-9);
  }
  // Bloom (includes bloomed specular glints from windscreen & visor water!)
  c = mix(c, textureSampleLevel(bloom, lin, uv, 0.0).rgb, pu.look.w);
  if (pu.lens.x > 0.0) { c += textureSampleLevel(ghostTex, lin, uv, 0.0).rgb; }
  let L = luma(c);
  let rod = pu.look.z * (1.0 - smoothstep(0.03, 1.2, L / view.preExp.x));
  c = mix(c, vec3f(L) * vec3f(0.78, 0.94, 1.32), rod);
  c *= pu.wb.rgb * e;
  let tv = (uv - 0.5) * 2.0 * view.misc.xy;
  c *= 1.0 / sq(1.0 + dot(tv, tv) * pu.wb.w);
  var o = ${hdr ? 'displayTransformHDR' : 'displayTransform'}(c);
  let g = hash21(in.pos.xy + vec2f(view.camUp.w * 7.3, view.camUp.w * 3.1)) - 0.5;
  let lo = luma(o);
  o *= 1.0 + g * pu.lo.w * (1.0 - smoothstep(0.3, 1.0, lo));
  ${hdr ? `return vec4f(srgbEncode(max(o, vec3f(0.0))), 1.0);` : `let d = (ign(in.pos.xy, view.camUp.w) - 0.5) / 255.0;
  return vec4f(srgbEncode(sat3(o)) + d, 1.0);`}
}`;

// Zero-allocation Lottes curve helper
function lottesInto(out, a, d, hdrMax, midIn, midOut) {
  const A = midIn ** a, AD = midIn ** (a * d), H = hdrMax ** a, HD = hdrMax ** (a * d);
  out[0] = a; out[1] = d;
  out[2] = (-A + H * midOut) / ((HD - AD) * midOut);
  out[3] = (HD * A - H * AD * midOut) / ((HD - AD) * midOut);
}

const GRADE_KEYS = [
  { y: -0.11, comp: 0.0, wb: [0.93, 1.0, 1.10], lo: [0.94, 0.99, 1.08], hi: [1.04, 1.0, 0.95], sat: 0.95, rod: 0.6, contrast: 1.38 },
  { y: -0.05, comp: -0.4, wb: [0.97, 1.0, 1.04], lo: [0.95, 0.99, 1.07], hi: [1.05, 1.0, 0.94], sat: 1.0, rod: 0.35, contrast: 1.42 },
  { y: 0.01, comp: -0.45, wb: [1.01, 1.0, 0.98], lo: [0.96, 0.99, 1.06], hi: [1.04, 1.0, 0.95], sat: 1.05, rod: 0.0, contrast: 1.45 },
  { y: 0.10, comp: -0.25, wb: [1.03, 1.0, 0.96], lo: [0.99, 1.0, 1.01], hi: [1.03, 1.0, 0.96], sat: 1.05, rod: 0.0, contrast: 1.45 },
  { y: 0.25, comp: -0.15, wb: [1.02, 1.0, 0.97], lo: [0.99, 1.0, 1.01], hi: [1.02, 1.0, 0.97], sat: 1.04, rod: 0.0, contrast: 1.42 },
  { y: 0.50, comp: -0.1, wb: [1.025, 1.0, 0.965], lo: [0.995, 1.0, 1.005], hi: [1.02, 1.0, 0.975], sat: 1.02, rod: 0.0, contrast: 1.4 },
];
function gradeInto(out, sunY) {
  const K = GRADE_KEYS;
  let i = 0;
  while (i < K.length - 2 && sunY > K[i + 1].y) i++;
  const a = K[i], b = K[i + 1], t = saturate((sunY - a.y) / (b.y - a.y));
  out.comp = a.comp + (b.comp - a.comp) * t;
  out.sat = a.sat + (b.sat - a.sat) * t;
  out.rod = a.rod + (b.rod - a.rod) * t;
  out.contrast = a.contrast + (b.contrast - a.contrast) * t;
  for (let k = 0; k < 3; k++) {
    out.wb[k] = a.wb[k] + (b.wb[k] - a.wb[k]) * t;
    out.lo[k] = a.lo[k] + (b.lo[k] - a.lo[k]) * t;
    out.hi[k] = a.hi[k] + (b.hi[k] - a.hi[k]) * t;
  }
  return out;
}

function configureExtended(ctx) {
  ctx.configure({ device: gpu.device, format: 'rgba16float', colorSpace: 'srgb', toneMapping: { mode: 'extended' }, alphaMode: 'opaque' });
  return ctx.getConfiguration?.()?.toneMapping?.mode === 'extended';
}

class Post {
  async init() {
    const hdr = [{ format: HDR_FORMAT }], vel = [{ format: VEL_FORMAT }];
    const premulBlend = { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'zero', dstFactor: 'one' } };
    [this.pTaa, this.pTileX, this.pTileY, this.pNbr, this.pMotion, this.pDown, this.pUp, this.pFinal, this.pWaterComp, this.pWaterCopyComp] = await Promise.all([
      fullscreenPipeline('taa', TAA_FS, [{ format: HDR_FORMAT }, { format: VEL_FORMAT }]),
      fullscreenPipeline('mb-tilex', MB_TILE_X, vel), fullscreenPipeline('mb-tiley', MB_TILE_Y, vel), fullscreenPipeline('mb-neighbour', MB_NEIGHBOUR, vel),
      fullscreenPipeline('motionblur', MB_GATHER, hdr),
      fullscreenPipeline('bloom-down', BLOOM_DOWN_FS, hdr),
      fullscreenPipeline('bloom-up', BLOOM_UP_FS, [{
        format: HDR_FORMAT,
        blend: { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'zero' } },
      }]),
      fullscreenPipeline('final', FINAL_FS(false), [{ format: gpu.format }]),
      fullscreenPipeline('water-comp', WATER_COMP_FS, [{ format: HDR_FORMAT, blend: premulBlend }]),
      fullscreenPipeline('water-copy-comp', WATER_COPY_COMP_FS, hdr),
    ]);
    this.glass = new Windscreen();
    this.lensWater = new LensWater();
    this.fsr = new Fsr3();
    this.aa = 'fsr';
    this._aaAlloc = null;
    [this.pDrops, this.pGhost, this.pWDown] = await Promise.all([
      fullscreenPipeline('lens-drops', DROPS_FS, [{ format: 'rgba16float' }]),
      fullscreenPipeline('lens-ghosts', GHOST_FS, [{ format: HDR_FORMAT, blend: { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'zero' } } }]),
      fullscreenPipeline('water-down', WATER_DOWN_FS, [{ format: HDR_FORMAT }]),
      this.glass.init(),
      this.lensWater.init(),
      this.fsr.init(),
    ]);
    const d = gpu.device;
    const em = shader('exposure', EXPO_CS);
    [this.pHist, this.pAvg] = await Promise.all([
      computePipeline({ label: 'expo-hist', layout: 'auto', compute: { module: em, entryPoint: 'hist' } }),
      computePipeline({ label: 'expo-avg', layout: 'auto', compute: { module: em, entryPoint: 'average' } }),
    ]);
    this.expoU = uniformBuffer('expo-u', 64);
    this.binBuf = storageBuffer('expo-bins', EXPO_BINS * 4);
    this.expoBuf = storageBuffer('expo-state', 16);
    this._rb = [0, 1, 2].map(() => d.createBuffer({ label: 'expo-read', size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
    this._rbFree = [true, true, true]; this._rbPending = -1;
    this.meteredE = 0; this.preExp = 1;
    this.postU = uniformBuffer('post-u', 128);
    this.gAvg = d.createBindGroup({ layout: this.pAvg.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.expoU } }, { binding: 2, resource: { buffer: this.binBuf } }, { binding: 3, resource: { buffer: this.expoBuf } }] });
    this.hdrOut = false; this.peak = 1;
    this.pFinalSDR = this.pFinal;
    this.tweak = {};
    this.prmBufs = [];
    for (let i = 0; i < BLOOM_LEVELS * 2 - 1; i++) this.prmBufs.push(uniformBuffer('bloom-prm', 16));
    this.mbUbo = uniformBuffer('mb-u', 16);
    this._mbData = new Float32Array(4);
    this._postU = new Float32Array(32);
    this.sunUV = [0.5, 0.5, 0];
    this._expoU = new Float32Array(16);
    this._karisU = new Float32Array(1);
    this._grade = { comp: 0, wb: [1, 1, 1], lo: [1, 1, 1], hi: [1, 1, 1], sat: 1, rod: 0, contrast: 1.4 };
    this._cv = new Float32Array(4);
    this._dummySsr = texture('post-ssr-dummy', 'rgba16float', 1, 1, { usage: GPUTextureUsage.TEXTURE_BINDING });
    this._dummySsrView = this._dummySsr.createView();
    this.motionBlur = true;
    this.lens = true;
    this.flip = 0;
    this.textures = [];
  }

  resize(w, h, viewUbo, hdrView, velView, depthView, rw = w, rh = h, maskView = null) {
    this._resizeArgs = [w, h, viewUbo, hdrView, velView, depthView, rw, rh, maskView];
    this._aaAlloc = this.aa;
    const d = gpu.device, lin = sampler('linear');
    this.outW = w; this.outH = h;
    this.lensWater.aspect = w / Math.max(h, 1);
    for (const t of this.textures) t.destroy();
    this.textures = [];
    const mk = (label, ww, hh, format = HDR_FORMAT) => { const t = texture(label, format, ww, hh); this.textures.push(t); return t; };
    const mkv = (label, ww, hh) => mk(label, ww, hh, VEL_FORMAT);

    // Lazy AA allocation: FSR keeps its own internal history, so allocate only 1 resolved output target (saves ~66 MB @ 4K!)
    if (this.aa === 'fsr') {
      const t0 = mk('taa0', w, h);
      const v0 = t0.createView();
      this.hist = [t0];
      this.histViews = [v0, v0];
    } else {
      this.fsr.destroy?.();
      this.hist = [mk('taa0', w, h), mk('taa1', w, h)];
      this.histViews = this.hist.map((t) => t.createView());
    }
    // Preserve velHist (taavel0/taavel1) when display dimensions are unchanged (e.g. AA-only toggle)
    // so ssr.js / gi.js bind groups never reference destroyed velocity textures mid-frame!
    if (!this.velHist || this._velW !== w || this._velH !== h) {
      if (this.velHist) for (const t of this.velHist) t.destroy();
      this.velHist = [texture('taavel0', VEL_FORMAT, w, h), texture('taavel1', VEL_FORMAT, w, h)];
      this.velHistViews = this.velHist.map((t) => t.createView());
      this._velW = w; this._velH = h;
    }
    this.mb = mk('motion', w, h); this.mbView = this.mb.createView();
    this.srcViews = [this.histViews[0], this.histViews[1], this.mbView];

    const K = Math.max(8, Math.round(24 * h / 1080));
    const tw = Math.ceil(w / K), th = Math.ceil(h / K);
    this.tileX = mkv('mb-tilex', tw, h); this.tile = mkv('mb-tile', tw, th); this.nbr = mkv('mb-nbr', tw, th);
    [this.tileXView, this.tileView, this.nbrView] = [this.tileX, this.tile, this.nbr].map((t) => t.createView());
    this._mbData[0] = K; this._mbData[1] = K; this._mbData[2] = this._reflView ? 1 : 0; this._mbData[3] = 0;
    d.queue.writeBuffer(this.mbUbo, 0, this._mbData);

    this.bloom = []; this.bloomViews = [];
    let bw = w, bh = h;
    for (let i = 0; i < BLOOM_LEVELS; i++) {
      bw = Math.max(2, bw >> 1); bh = Math.max(2, bh >> 1);
      const t = mk('bloom' + i, bw, bh); this.bloom.push(t); this.bloomViews.push(t.createView());
    }

    // Half-resolution visor/lens drops (540p-720p, crisp analytical bokeh — replaces old 270p 3-pass black blur!)
    const lds = h > 1600 ? 3 : 2;
    this.drops = mk('lens-drops', Math.ceil(w / lds), Math.ceil(h / lds), 'rgba16float');
    this.dropsView = this.drops.createView();

    const level = (rows) => Math.min(BLOOM_LEVELS - 1, Math.max(0, Math.round(Math.log2(h / rows)) - 1));
    const kA = Math.max(1, Math.round(h / 270)), aw = Math.ceil(w / kA), ah = Math.ceil(h / kA), cw = Math.ceil(aw / 8), ch = Math.ceil(ah / 8);
    this.wA = mk('water-scene-a', aw, ah); this.wAView = this.wA.createView();
    this.wC = mk('water-scene-c', cw, ch); this.wCView = this.wC.createView();
    if (!this.wdU) this.wdU = [uniformBuffer('water-down-a', 16), uniformBuffer('water-down-c', 16)];
    d.queue.writeBuffer(this.wdU[0], 0, new Float32Array([1 / aw, 1 / ah, Math.ceil(kA / 2), 0]));
    d.queue.writeBuffer(this.wdU[1], 0, new Float32Array([1 / cw, 1 / ch, 4, 0]));
    this.gWDownA = this.srcViews.map((v) => bindGroup(this.pWDown, 0, [v, lin, this.wdU[0]]));
    this.gWDownC = bindGroup(this.pWDown, 0, [this.wAView, lin, this.wdU[1]]);

    // Windscreen resize receives srcViews so drops refract crisp full-res post-AA scene + fineTex!
    this.glass.resize(w, h, viewUbo, depthView, this.wAView, this.wCView, this.srcViews);
    this._gDrops = null;
    this._dropsSky = null;
    this._gCompGlass = bindGroup(this.pWaterComp, 0, [this.glass.view, lin], 'water-comp-glass');
    this._gCompDrops = bindGroup(this.pWaterComp, 0, [this.dropsView, lin], 'water-comp-drops');
    this._gCopyCompGlass = this.histViews.map((v) => bindGroup(this.pWaterCopyComp, 0, [v, this.glass.view, lin], 'water-copy-glass'));
    this._gCopyCompDrops = this.histViews.map((v) => bindGroup(this.pWaterCopyComp, 0, [v, this.dropsView, lin], 'water-copy-drops'));

    // Fast bloom-chain ghosts: read bloom level ~67p & ~34p (18 taps total instead of 300!)
    const gl = level(135);
    this.ghosts = mk('lens-ghosts', this.bloom[gl].width, this.bloom[gl].height); this.ghostsView = this.ghosts.createView();
    this.gGhost = bindGroup(this.pGhost, 0, [viewUbo, this.postU, this.bloomViews[level(67)], this.bloomViews[level(34)], lin, this.expoBuf]);

    if (this.aa === 'fsr') {
      this.gTaa = null;
      this.fsr.resize(rw, rh, w, h, { viewUbo, color: hdrView, velocity: velView, depth: depthView, masks: maskView, expoBuf: this.expoBuf, out: this.histViews, vel: this.velHistViews });
    } else {
      this.gTaa = [0, 1].map((i) => bindGroup(this.pTaa, 0, [viewUbo, hdrView, this.histViews[1 - i], velView, depthView, lin, this.velHistViews[1 - i], this.expoBuf]));
    }

    this.gTileX = [0, 1].map((i) => bindGroup(this.pTileX, 0, [viewUbo, this.mbUbo, this.velHistViews[i]]));
    this.gTileY = bindGroup(this.pTileY, 0, [this.mbUbo, this.tileXView]);
    this.gNbr = bindGroup(this.pNbr, 0, [this.tileView]);
    this._mbArgs = [viewUbo, depthView, lin];
    this.setReflections(this._reflView);

    this.gDown = []; this.gUp = [];
    const q = d.queue;
    for (let i = 0; i < BLOOM_LEVELS; i++) {
      const srcW = i === 0 ? w : this.bloom[i - 1].width, srcH = i === 0 ? h : this.bloom[i - 1].height;
      q.writeBuffer(this.prmBufs[i], 0, new Float32Array([1 / srcW, 1 / srcH, i === 0 ? 1 : 0, 0]));
      this.gDown.push(i === 0
        ? this.srcViews.map((v) => bindGroup(this.pDown, 0, [this.prmBufs[0], v, lin]))
        : bindGroup(this.pDown, 0, [this.prmBufs[i], this.bloomViews[i - 1], lin]));
    }
    for (let i = BLOOM_LEVELS - 1; i > 0; i--) {
      const sw = this.bloom[i].width, sh = this.bloom[i].height;
      q.writeBuffer(this.prmBufs[BLOOM_LEVELS + i - 1], 0, new Float32Array([1 / sw, 1 / sh, 0.7, 0]));
      this.gUp[i] = bindGroup(this.pUp, 0, [this.prmBufs[BLOOM_LEVELS + i - 1], this.bloomViews[i], lin]);
    }
    this.meterSize = [Math.max(1, w >> 2), Math.max(1, h >> 2)];
    this.gHist = this.srcViews.map((v) => d.createBindGroup({ layout: this.pHist.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: this.expoU } }, { binding: 1, resource: v }, { binding: 2, resource: { buffer: this.binBuf } },
      { binding: 4, resource: this.bloomViews[0] }, { binding: 5, resource: lin }] }));
    this._viewUbo = viewUbo;
    this._bindFinal();
  }

  // Note: does NOT call this.fsr.setReflections (dead binding removed in fsr3.js per #7).
  setReflections(view) {
    this._reflView = view;
    if (!this._mbArgs) return;
    const [viewUbo, depthView, lin] = this._mbArgs;
    const rv = view || this._dummySsrView;
    this._mbData[2] = view ? 1 : 0;
    gpu.device.queue.writeBuffer(this.mbUbo, 0, this._mbData);
    this.gMotion = [0, 1].map((i) => bindGroup(this.pMotion, 0, [viewUbo, this.mbUbo, this.histViews[i], this.velHistViews[i], depthView, this.nbrView, lin, rv]));
  }

  _bindFinal() {
    const lin = sampler('linear');
    this.gFinal = this.srcViews.map((v) => bindGroup(this.pFinal, 0, [this._viewUbo, v, this.bloomViews[0], this.expoBuf, lin, this.postU, this.ghostsView]));
  }

  _ensureDropsGroups() {
    const sky = this.glass.sky;
    if (!sky || (this._gDrops && this._dropsSky === sky)) return;
    this._dropsSky = sky;
    const lin = sampler('linear'), lw = this.lensWater;
    this._gDrops = this.srcViews.map((sv) => [0, 1].map((f) => bindGroup(this.pDrops, 0, [
      this._viewUbo, this.postU, lw.U, lw.drops, lw.tileCount, lw.tileIdx, lw.trailViews[f],
      sv, this.wAView, this.wCView, lin, sky,
    ], 'lens-drops')));
  }

  hdrSupport() {
    if (typeof matchMedia !== 'function' || !matchMedia('(dynamic-range: high)').matches) return 'Not available: this display does not report high dynamic range.';
    try {
      const ctx = document.createElement('canvas').getContext('webgpu');
      if (!ctx) return 'Not available: this browser has no WebGPU canvas for HDR.';
      const ok = configureExtended(ctx);
      ctx.unconfigure();
      if (!ok) return 'Not available: this browser cannot show an extended-range canvas.';
    } catch (e) { return 'Not available: this browser cannot show an extended-range canvas.'; }
    return this.hdrBroken || '';
  }

  async setOutput(on) {
    const ticket = this._outTicket = (this._outTicket || 0) + 1;
    let hdr = !!on && !this.hdrSupport();
    if (hdr && !this.pFinalHDR) {
      try { this.pFinalHDR = await fullscreenPipeline('final-hdr', FINAL_FS(true), [{ format: 'rgba16float' }]); }
      catch (e) { hdr = false; this.hdrBroken = 'Not available: the HDR pipeline failed to build on this GPU.'; }
    }
    if (ticket !== this._outTicket) return this.hdrOut;
    const ctx = gpu.context;
    if (hdr) {
      try { hdr = configureExtended(ctx); } catch (e) { hdr = false; }
    }
    if (!hdr) ctx.configure({ device: gpu.device, format: gpu.format, alphaMode: 'opaque' });
    this.hdrOut = hdr;
    this.pFinal = hdr ? this.pFinalHDR : this.pFinalSDR;
    if (hdr) this._probeHeadroom();
    this.peak = hdr ? this.hdrPeak() : 1;
    if (this.srcViews) this._bindFinal();
    return hdr;
  }

  hdrPeak() {
    if (this.headroom > 1) return this.headroom;
    const s = this.hdrSettings || {};
    return Math.max(1, (s.hdrPeak || 1000) / (s.hdrSys || 240));
  }
  hdrPaperOut() {
    if (this.headroom > 1) return 1;
    const s = this.hdrSettings || {};
    return Math.min((s.hdrPaper || 203) / (s.hdrSys || 240), this.hdrPeak());
  }
  async _probeHeadroom() {
    if (this._probed) return;
    this._probed = true;
    try {
      if (typeof window.getScreenDetails !== 'function' || !navigator.permissions) return;
      if ((await navigator.permissions.query({ name: 'window-management' })).state !== 'granted') return;
      const sd = await window.getScreenDetails();
      const read = () => { const h = sd.currentScreen && sd.currentScreen.highDynamicRangeHeadroom; this.headroom = h > 1 ? h : 0; };
      read();
      sd.addEventListener('currentscreenchange', read);
    } catch (e) { /* fallback to settings */ }
  }

  update(guide, sunY, dt, reset) {
    const g = gradeInto(this._grade, sunY), T = this.tweak, q = gpu.device.queue;
    const P = (k, v) => (T[k] !== undefined ? T[k] : v);
    const peak = this.peak = this.hdrOut ? this.hdrPeak() : 1;
    const contrast = P('contrast', g.contrast);
    const paper = this.hdrOut ? this.hdrPaperOut() : 1;
    lottesInto(this._cv, contrast, P('shoulder', 0.975), P('white', 40), 0.18, 0.18 * paper / peak);
    const wb = P('wb', g.wb), lo = P('lo', g.lo), hi = P('hi', g.hi);
    const pu = this._postU, eu = this._expoU;
    pu.set(this._cv, 0);
    pu[4] = peak; pu[5] = P('sat', g.sat); pu[6] = P('rod', g.rod); pu[7] = P('bloom', this.bloomMix ?? 0.045);
    pu[8] = wb[0]; pu[9] = wb[1]; pu[10] = wb[2]; pu[11] = P('vignette', 0.175);
    pu[12] = lo[0]; pu[13] = lo[1]; pu[14] = lo[2]; pu[15] = P('grain', 0.014);
    pu[16] = hi[0]; pu[17] = hi[1]; pu[18] = hi[2]; pu[19] = P('sharpen', this.sharpen ?? 0.12);
    pu[20] = P('flare', this.lens ? 4e-4 : 0); pu[21] = P('ca', this.lens ? 0.7 * Math.max(1, (this.outH || 1440) / 1440) : 0);
    pu[22] = P('flareT', 2); pu[23] = this.aa === 'fsr' ? 1 : 0;
    pu[24] = this.sunUV[0]; pu[25] = this.sunUV[1]; pu[26] = this.sunUV[2];
    pu[27] = reset ? 1 : 1 - Math.exp(-Math.min(dt, 0.25) / 0.02);
    pu[28] = this.lens && this.lensWater.active ? 1 : 0; pu[29] = this.lensFlow || 0; pu[30] = this.glass.active ? 1 : 0; pu[31] = 0;
    q.writeBuffer(this.postU, 0, pu);
    eu[0] = -10; eu[1] = 28; eu[2] = P('pLo', 0.4); eu[3] = P('pHi', 0.93);
    eu[4] = P('rateUp', 1.4); eu[5] = P('rateDown', 2.8); eu[6] = Math.min(dt, 0.25); eu[7] = reset ? 1 : 0;
    eu[8] = P('key', 0.18 - 0.035 * saturate((sunY - 0.12) / 0.3)); eu[9] = P('keyExp', 0.14); eu[10] = P('comp', g.comp); eu[11] = guide;
    eu[12] = P('guideLo', 0.03); eu[13] = P('guideHi', 5); eu[14] = 1 / this.preExp; eu[15] = pu[7];
    q.writeBuffer(this.expoU, 0, eu);
  }

  collect() {
    const i = this._rbPending; this._rbPending = -1;
    if (i < 0) return;
    const b = this._rb[i];
    b.mapAsync(GPUMapMode.READ).then(() => {
      const v = new Float32Array(b.getMappedRange(0, 16))[0];
      b.unmap();
      if (v > 0 && Number.isFinite(v)) this.meteredE = v;
      this._rbFree[i] = true;
    }).catch(() => { this._rbFree[i] = true; });
  }

  run(enc, target, exposure, reset = false) {
    // Re-allocate cleanly if AA mode toggled dynamically between 'fsr' and 'taa'
    if (this._aaAlloc !== this.aa && this._resizeArgs) this.resize(...this._resizeArgs);
    const cur = this.flip; this.flip = 1 - this.flip;
    const pass = (pipe, view, group, clear = CLEAR_BLACK) => drawFullscreen(enc, pipe, [view], [group], pipe.label, clear);
    this._karisU[0] = exposure / this.preExp;
    gpu.device.queue.writeBuffer(this.prmBufs[0], 12, this._karisU);

    if (this.aa === 'fsr') this.fsr.run(enc, cur);
    else drawFullscreen(enc, this.pTaa, [this.histViews[cur], this.velHistViews[cur]], [this.gTaa[cur]], 'taa', CLEAR_BLACK);

    let src = this.aa === 'fsr' ? 0 : cur;
    if (this.motionBlur && !reset && this.gMotion) {
      pass(this.pTileX, this.tileXView, this.gTileX[cur]);
      pass(this.pTileY, this.tileView, this.gTileY);
      pass(this.pNbr, this.nbrView, this.gNbr);
      pass(this.pMotion, this.mbView, this.gMotion[src]);
      src = 2;
    }

    // Windscreen & Visor/Lens Water: simulate, render, and composite BEFORE bloom & CA so specular glints glow naturally!
    const doLens = this._postU[28] > 0 && this.lensWater.active;
    const doGlass = this._postU[30] > 0 && this.glass.active;
    if (doLens || doGlass) {
      pass(this.pWDown, this.wAView, this.gWDownA[src], null);
      pass(this.pWDown, this.wCView, this.gWDownC, null);
      const canBlendInPlace = src === 2 || this.aa === 'fsr';
      if (doLens) {
        this._ensureDropsGroups();
        if (this._gDrops && this.lensWater.run(enc)) {
          pass(this.pDrops, this.dropsView, this._gDrops[src][this.lensWater.trailIndex], CLEAR_ZERO);
          if (canBlendInPlace) {
            drawFullscreen(enc, this.pWaterComp, [this.srcViews[src]], [this._gCompDrops], 'water-comp-drops', null);
          } else {
            drawFullscreen(enc, this.pWaterCopyComp, [this.mbView], [this._gCopyCompDrops[src]], 'water-copy-drops', null);
            src = 2;
          }
        }
      }
      if (doGlass && this.glass.run(enc, src)) {
        if (canBlendInPlace || src === 2) {
          drawFullscreen(enc, this.pWaterComp, [this.srcViews[src]], [this._gCompGlass], 'water-comp-glass', null);
        } else {
          drawFullscreen(enc, this.pWaterCopyComp, [this.mbView], [this._gCopyCompGlass[src]], 'water-copy-glass', null);
          src = 2;
        }
      }
    }

    // Bloom chain, fast bloom-chain lens ghosts, exposure metering & display transform
    for (let i = 0; i < BLOOM_LEVELS; i++) pass(this.pDown, this.bloomViews[i], i === 0 ? this.gDown[0][src] : this.gDown[i]);
    if (this._postU[20] > 0) pass(this.pGhost, this.ghostsView, this.gGhost, null);
    for (let i = BLOOM_LEVELS - 1; i > 0; i--) pass(this.pUp, this.bloomViews[i - 1], this.gUp[i], null);
    {
      const c = enc.beginComputePass({ label: 'exposure' });
      c.setPipeline(this.pHist); c.setBindGroup(0, this.gHist[src]);
      c.dispatchWorkgroups(Math.ceil(this.meterSize[0] / 16), Math.ceil(this.meterSize[1] / 16));
      c.setPipeline(this.pAvg); c.setBindGroup(0, this.gAvg); c.dispatchWorkgroups(1);
      c.end();
      const i = this._rbFree.indexOf(true);
      if (i >= 0) { enc.copyBufferToBuffer(this.expoBuf, 0, this._rb[i], 0, 16); this._rbFree[i] = false; this._rbPending = i; }
    }
    pass(this.pFinal, target, this.gFinal[src]);
  }
}

export { Post };
