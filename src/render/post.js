// Post chain: temporal anti-aliasing, motion blur, bloom, metered exposure, and the display transform.
import { gpu, texture, fullscreenPipeline, bindGroup, drawFullscreen, sampler, shader, computePipeline, uniformBuffer, storageBuffer } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_VIEW_RAY, WGSL_TEMPORAL, HDR_FORMAT } from './common.js';
import { saturate } from '../core/math.js';

const BLOOM_LEVELS = 6;
const VEL_FORMAT = 'rg16float';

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
fn tm(c: vec3f) -> vec3f { let e = c * view.sunColor.w; return e / (1.0 + luma(e)); }
fn itm(c: vec3f) -> vec3f {
  let e = max(c, vec3f(0.0));
  return e / max(1.0 - min(luma(e), 0.995), 5e-3) / view.sunColor.w;
}
fn toY(c: vec3f) -> vec3f { return vec3f(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b); }
fn fromY(c: vec3f) -> vec3f { return vec3f(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }
fn histCatmull(uv: vec2f, size: vec2f) -> vec3f {
  let sp = uv * size; let p1 = floor(sp - 0.5) + 0.5; let f = sp - p1;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f)); let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f)); let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2; let o12 = w2 / w12;
  let t0 = (p1 - 1.0) / size; let t3 = (p1 + 2.0) / size; let t12 = (p1 + o12) / size;
  var r = vec3f(0.0);
  r += tm(textureSampleLevel(histTex, lin, vec2f(t12.x, t0.y), 0.0).rgb) * (w12.x * w0.y);
  r += tm(textureSampleLevel(histTex, lin, vec2f(t0.x, t12.y), 0.0).rgb) * (w0.x * w12.y);
  r += tm(textureSampleLevel(histTex, lin, vec2f(t12.x, t12.y), 0.0).rgb) * (w12.x * w12.y);
  r += tm(textureSampleLevel(histTex, lin, vec2f(t3.x, t12.y), 0.0).rgb) * (w3.x * w12.y);
  r += tm(textureSampleLevel(histTex, lin, vec2f(t12.x, t3.y), 0.0).rgb) * (w12.x * w3.y);
  let wsum = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
  return max(r / wsum, vec3f(0.0));
}
struct TaaOut { @location(0) color: vec4f, @location(1) vel: vec4f }
@group(0) @binding(6) var velPrev: texture_2d<f32>;
// Temporal reconstruction at display resolution from jittered frames at render resolution (TAAU; 1:1 at native).
// History alpha holds the accumulated sample weight, so the blend is a running weighted mean: each frame's samples
// count by how close they land to the display pixel, and rejection (disocclusion, clipping, motion edges) works by
// lowering that weight rather than by a fixed feedback factor.
@fragment fn fs_main(in: FsOut) -> TaaOut {
  let osize = view.outSize.xy;
  let rsize = view.size.xy;
  let maxP = vec2i(rsize) - 1;
  // display pixels per render pixel: the confidence of a sample falls off in display pixels (a sample counts fully
  // only where it lands on this pixel), while the colour estimate uses a wider kernel so it never looks blocky
  let k = min(osize.x * view.size.z, 2.0);
  let kc = 0.5 + 0.5 * k;
  // where this frame's samples really sit: the image is shifted by +jitter (NDC), so sample q came from q - jpx
  let jpx = vec2f(view.jitter.x * 0.5 * rsize.x, -view.jitter.y * 0.5 * rsize.y);
  let rp = in.uv * rsize;                                 // this display pixel's centre in render pixels
  let q0 = vec2i(floor(rp));
  // neighbourhood statistics, a Gaussian-reconstructed current sample, the closest depth and the motion spread
  var m1 = vec3f(0.0); var m2 = vec3f(0.0);
  var nmin = vec3f(1e9); var nmax = vec3f(-1e9);
  var cf = vec3f(0.0); var wf = 0.0; var wmax = 0.0;
  var best = -1.0; var bestP = clamp(q0, vec2i(0), maxP);
  var vlo = vec2f(1e9); var vhi = vec2f(-1e9);
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let qq = q0 + vec2i(x, y);
    let q = clamp(qq, vec2i(0), maxP);
    let c = toY(tm(hdr3(textureLoad(curTex, q, 0).rgb)));
    m1 += c; m2 += c * c; nmin = min(nmin, c); nmax = max(nmax, c);
    let d = vec2f(qq) + 0.5 - jpx - rp;
    let w = exp(-2.29 * dot(d, d) * kc * kc);
    cf += c * w; wf += w; wmax = max(wmax, exp(-2.29 * dot(d, d) * k * k));
    let dz = textureLoad(depthTex, q, 0);
    if (dz > best) { best = dz; bestP = q; }
    let vq = textureLoad(velTex, q, 0).xy;
    vlo = min(vlo, vq); vhi = max(vhi, vq);
  } }
  let cur = cf / max(wf, 1e-6);
  // velocity of the nearest surface in the neighbourhood (edges reproject with the object in front)
  var vel = textureLoad(velTex, bestP, 0).xy;
  if (best <= 0.0) {
    // sky: reproject the view direction at infinity
    let dir = viewRayUV(in.uv, vec2f(0.0));
    let pc = view.prevViewProjNJ * vec4f(dir, 0.0);
    let pu = ndcToUv(pc.xy / max(pc.w, 1e-4));
    vel = in.uv - pu;
  }
  vel = finite4(vec4f(vel, 0.0, 0.0), vec4f(0.0)).xy;
  let prevUV = in.uv - vel;
  let speed = length(vel * osize);
  // the filter's strength follows the motion per 1/60 s, not per frame: when frame times vary (a heavy frame every
  // other vsync) a per-frame measure would filter alternate frames harder and the noisy parts flicker
  let speedN = speed * dtScale60();
  // motion edge: surfaces in the neighbourhood that move differently (a car against the streaming road); their
  // history is the usual source of ghost trails, so it is clipped tighter and trusted for fewer frames
  let edge = sat((length((vhi - vlo) * osize) - 1.5) / 6.0);
  let hs = finite4(textureSampleLevel(histTex, lin, prevUV, 0.0), vec4f(0.0));
  var hist = toY(histCatmull(prevUV, osize));
  // disocclusion: the history texel belonged to a surface that moved differently (e.g. the car that used to cover it)
  let pp = clamp(vec2i(prevUV * osize), vec2i(0), vec2i(osize) - 1);
  let vp = textureLoad(velPrev, pp, 0).xy * prevDtScale();   // to this frame's dt
  // (relative: a road point's screen motion legitimately grows by a third or more per frame as it nears the lens)
  let dvel = length((vp - vel) * osize);
  let rel = dvel / max(max(speed, length(vp * osize)), 1.0);
  let disocc = sat((dvel - 1.0) / 2.0) * sat((rel - 0.45) / 0.25);
  // variance clipping (YCoCg, tone-mapped) toward the centre of the box; tighter in motion and at motion edges.
  // (wider while still, so per-frame noise such as half-resolution AO can converge)
  let mean = m1 / 9.0;
  let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3f(0.0)));
  let gamma = mix(1.35, 0.9, sat(speedN / 4.0)) * mix(1.0, 0.85, edge);
  let mv = max(sat(speedN / 2.0), edge);
  let lo = mix(mean - gamma * sigma, max(nmin, mean - gamma * sigma), mv);
  let hi = mix(mean + gamma * sigma, min(nmax, mean + gamma * sigma), mv);
  let ctr = 0.5 * (hi + lo); let ext = 0.5 * abs(hi - lo) + 1e-5;
  let dv = hist - ctr;
  let units = abs(dv / ext);
  let mu = max(units.x, max(units.y, units.z));
  if (mu > 1.0) { hist = ctr + dv / mu; }
  // accumulated weight: long while still, shorter in motion, at motion edges and where the history was clipped hard
  let cap = mix(10.0, 4.5, sat(speedN / 24.0)) * mix(1.0, 0.65, edge);
  var H = finite4(vec4f(min(hs.a, cap) * (1.0 - disocc) * mix(1.0, 0.55, sat(mu - 1.0))), vec4f(0.0)).x;
  if (prevUV.x < 0.0 || prevUV.x > 1.0 || prevUV.y < 0.0 || prevUV.y > 1.0 || view.misc2.z > 0.5) { H = 0.0; }
  let wc = max(wmax, 0.03);
  let alpha = wc / (H + wc);
  let outc = fromY(mix(hist, cur, alpha));
  var o: TaaOut;
  o.color = vec4f(hdr3(itm(max(outc, vec3f(0.0)))), H + wc);
  // debug views: 9 = disocclusion (red) / feedback (green) / clipping (blue), 10 = velocity
  let dbg = i32(view.misc2.y + 0.5);
  if (dbg == 9) { o.color = vec4f(itm(vec3f(max(disocc, edge * 0.5), sat(alpha * 3.0), sat(mu - 1.0)) * 0.7), 1.0); }
  if (dbg == 10) { o.color = vec4f(itm(vec3f(min(abs(vel * osize) / 16.0, vec2f(1.0)), 0.0) * 0.7), 1.0); }
  o.vel = vec4f(vel, 0.0, 0.0);
  return o;
}`;

// ---- motion blur: per-pixel reconstruction filter (after McGuire et al. 2012 and Jimenez 2014) -------------------
// Velocities in pixels (half the blur extent), scaled by the shutter and capped at the tile size K.
const WGSL_MB = /* wgsl */`
struct MbU { k: f32, cap: f32, pad0: f32, pad1: f32 }
fn mbScale() -> f32 { return view.pad.x * 0.5 * (1.0 / 60.0) / max(view.camFwd.w, 1.0 / 400.0); }
fn capLen(v: vec2f, cap: f32) -> vec2f { let l = length(v); return select(v, v * (cap / l), l > cap); }`;

// pass 1: max velocity over K pixels in x (output: ceil(w/K) x h)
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
// pass 2: max over K rows of pass 1 (output: tiles)
const MB_TILE_Y = /* wgsl */`
struct MbU { k: f32, cap: f32, pad0: f32, pad1: f32 }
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
// pass 3: neighbourhood max over 3x3 tiles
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
    // diagonal tiles only count when they move toward this one
    let diag = x != 0 && y != 0;
    let toward = dot(v, -vec2f(f32(x), f32(y))) > 0.0;
    if (l > bl && (!diag || toward)) { bl = l; best = v; }
  } }
  return vec4f(best, 0.0, 1.0);
}`;
// pass 4: depth-aware gather along the dominant neighbourhood velocity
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
${WGSL_MB}
fn cone(d: f32, l: f32) -> f32 { return sat(1.0 - d / l); }
fn cyl(d: f32, l: f32) -> f32 { return 1.0 - smoothstep(0.95 * l, 1.05 * l, d); }
fn linZ(p: vec2i) -> f32 {
  // (depth stays at render resolution)
  let r = min(vec2i(vec2f(p) * view.size.xy * view.outSize.zw), vec2i(view.size.xy) - 1);
  return view.camRight.w / max(textureLoad(depthTex, r, 0), 1e-7);
}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let pix = vec2i(in.pos.xy);
  let size = view.outSize.xy;
  let maxP = vec2i(size) - 1;
  let c0 = textureLoad(src, pix, 0).rgb;
  // jittered tile lookup hides the tile grid
  let h2 = hash22(in.pos.xy + vec2f(view.camUp.w * 3.17, view.camUp.w * 1.73)) - 0.5;
  let tdim = vec2i(textureDimensions(nbrTex)) - 1;
  let tp = clamp(vec2i((in.pos.xy + h2 * mb.k * 0.5) / mb.k), vec2i(0), tdim);
  let vN = textureLoad(nbrTex, tp, 0).xy;
  let lenN = length(vN);
  if (lenN < 0.5) { return vec4f(c0, 1.0); }
  let s = size * mbScale();
  let vX = capLen(textureLoad(velTex, pix, 0).xy * s, mb.cap);
  let lenX = max(length(vX), 0.5);
  let zX = linZ(pix);
  let j = ign(in.pos.xy, view.camUp.w) - 0.5;
  var sum = c0 / lenX; var wsum = 1.0 / lenX;
  const PAIRS = 7;
  // even pairs follow the neighbourhood's dominant motion, odd pairs this pixel's own (smooth blur of slow
  // surfaces inside fast surroundings, such as the chased car against the streaming road)
  let ownDir = lenX > 1.0 && lenX < lenN * 0.7;
  for (var i = 0; i < PAIRS; i++) {
    let useOwn = ownDir && (i & 1) == 1;
    let dv = select(vN, vX, useOwn);
    let t = (f32(i) + 0.5 + j * 0.9) / f32(PAIRS);
    let dist = t * select(lenN, lenX, useOwn);
    for (var sd = -1.0; sd <= 1.0; sd += 2.0) {
      let q = in.pos.xy + dv * (t * sd);
      let qi = clamp(vec2i(q), vec2i(0), maxP);
      let vY = capLen(textureLoad(velTex, qi, 0).xy * s, mb.cap);
      let lenY = max(length(vY), 0.5);
      let zY = linZ(qi);
      let ext = 0.025 * min(zX, zY) + 0.04;
      let fg = sat(1.0 - (zY - zX) / ext);           // Y in front of (or level with) X
      let bg = sat(1.0 - (zX - zY) / ext);           // Y behind X
      let a = fg * cone(dist, lenY) + bg * cone(dist, lenX) + 2.0 * cyl(dist, lenY) * cyl(dist, lenX);
      sum += textureSampleLevel(src, lin, q / size, 0.0).rgb * a; wsum += a;
    }
  }
  // soft start: fade the reconstruction in over the first pixel of motion
  return vec4f(mix(c0, sum / wsum, sat(lenN - 0.5)), 1.0);
}`;

const BLOOM_DOWN_FS = /* wgsl */`
${WGSL_COMMON}
struct P { texel: vec2f, first: f32, pad: f32 }
@group(0) @binding(0) var<uniform> prm: P;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var lin: sampler;
fn s(uv: vec2f, o: vec2f) -> vec3f { return textureSampleLevel(src, lin, uv + o * prm.texel, 0.0).rgb; }
fn kw(c: vec3f) -> f32 { return 1.0 / (1.0 + luma(c) * prm.pad); }
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let uv = in.uv;
  let a = s(uv, vec2f(-2.0, -2.0)); let b = s(uv, vec2f(0.0, -2.0)); let c = s(uv, vec2f(2.0, -2.0));
  let d = s(uv, vec2f(-2.0, 0.0)); let e = s(uv, vec2f(0.0, 0.0)); let f = s(uv, vec2f(2.0, 0.0));
  let g = s(uv, vec2f(-2.0, 2.0)); let h = s(uv, vec2f(0.0, 2.0)); let i = s(uv, vec2f(2.0, 2.0));
  let j = s(uv, vec2f(-1.0, -1.0)); let k = s(uv, vec2f(1.0, -1.0)); let l = s(uv, vec2f(-1.0, 1.0)); let m = s(uv, vec2f(1.0, 1.0));
  var r: vec3f;
  if (prm.first > 0.5) {
    // Karis average on the first step keeps single hot pixels from flickering through the whole chain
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
struct P { texel: vec2f, first: f32, pad: f32 }
@group(0) @binding(0) var<uniform> prm: P;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var lin: sampler;
fn s(uv: vec2f, o: vec2f) -> vec3f { return textureSampleLevel(src, lin, uv + o * prm.texel, 0.0).rgb; }
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let uv = in.uv;
  var r = s(uv, vec2f(0.0)) * 4.0;
  r += (s(uv, vec2f(-1.0, 0.0)) + s(uv, vec2f(1.0, 0.0)) + s(uv, vec2f(0.0, -1.0)) + s(uv, vec2f(0.0, 1.0))) * 2.0;
  r += s(uv, vec2f(-1.0, -1.0)) + s(uv, vec2f(1.0, -1.0)) + s(uv, vec2f(-1.0, 1.0)) + s(uv, vec2f(1.0, 1.0));
  return vec4f(r / 16.0, prm.first);        // alpha = blend weight toward this (wider) level
}`;

// ---- exposure: a centre-weighted luminance histogram (compute), metered between two percentiles ------------------
// The meter aims the trimmed mean at a key that falls with the scene's absolute brightness (a dim scene is shown
// dim, as a photograph of it would be), times a compensation the grade chooses per time of evening, and adapts in
// EV with separate rates for brightening and darkening. The incident-light estimate (view.sunColor.w) bounds it.
const EXPO_BINS = 128;
const WGSL_EXPO_U = /* wgsl */`
struct ExpoU {
  range: vec4f,       // x = log2 luminance at bin 0, y = log2 range, z = low percentile, w = high percentile
  adapt: vec4f,       // x = rate while the image brightens, y = rate while it darkens, z = dt, w = reset
  key: vec4f,         // x = key at 3000 nits, y = exponent of the key's fall with luminance, z = compensation (EV), w = guide
  clampG: vec4f,      // x, y = exposure bounds relative to the guide
}
struct ExpoState { e: f32, avg: f32, goal: f32, ev: f32 }`;
const EXPO_CS = /* wgsl */`
${WGSL_EXPO_U}
@group(0) @binding(0) var<uniform> eu: ExpoU;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> bins: array<atomic<u32>, ${EXPO_BINS}>;
@group(0) @binding(3) var<storage, read_write> state: ExpoState;
var<workgroup> local: array<atomic<u32>, ${EXPO_BINS}>;
@compute @workgroup_size(16, 16) fn hist(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li < ${EXPO_BINS}u) { atomicStore(&local[li], 0u); }
  workgroupBarrier();
  let dims = textureDimensions(src);
  if (gid.x < dims.x && gid.y < dims.y) {
    let c = textureLoad(src, vec2i(gid.xy), 0).rgb;
    let l = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    let uv = (vec2f(gid.xy) + 0.5) / vec2f(dims);
    // centre- and lower-weighted: the road ahead matters more than the sky and the frame edges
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

// ---- display transform -----------------------------------------------------------------------------------------
// Scene-referred radiance -> exposure -> white balance -> per-channel filmic curve on AgX-inset primaries (keeps hues
// steady and lets bright saturated light desaturate toward white) -> outset -> restrained grade -> display encoding.
// The curve is Lottes' (contrast a, shoulder d, mid grey pinned, white at hdrMax). HDR output pins the same mid grey
// and lets the shoulder run up to the display's peak instead of 1.
const FINAL_FS = (hdr) => /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_EXPO_U}
struct PostU {
  curve: vec4f,       // Lottes a, d, b, c
  look: vec4f,        // x = peak (display-linear), y = saturation, z = purkinje strength, w = bloom mix
  wb: vec4f,          // white balance gains (rgb), w = vignette
  lo: vec4f,          // shadow tint (rgb, multiplicative), w = grain
  hi: vec4f,          // highlight tint (rgb), w = sharpen
  lens: vec4f,        // x = flare ghosts, y = chromatic aberration (display px at the corners), z = halation, w = flare threshold
  sun: vec4f,         // xy = the sun's position on screen (uv), z = 1 when it is in front of the camera and in frame
}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var scene: texture_2d<f32>;
@group(0) @binding(2) var bloom: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> expo: ExpoState;
@group(0) @binding(4) var lin: sampler;
@group(0) @binding(5) var<uniform> pu: PostU;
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
  // grade in display-linear light: saturation, then a split tone (cool-ish shadows, warm highlights at golden hour)
  let l = luma(c);
  c = max(vec3f(l) + pu.look.y * (c - vec3f(l)), vec3f(0.0));
  let t = smoothstep(0.02, 0.6, l * pu.look.x);
  c *= mix(pu.lo.rgb, pu.hi.rgb, t);
  return c * pu.look.x;
}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let uv = in.uv;
  let e = expo.e;
  let st = view.outSize.zw;
  var c = textureLoad(scene, vec2i(in.pos.xy), 0).rgb;
  // lateral chromatic aberration of a real lens: red and blue focus at slightly different image heights, growing
  // toward the corners (two extra taps; the green channel stays put, so sharpness does not suffer)
  let rad = (uv - 0.5) * vec2f(view.outSize.x * view.outSize.w, 1.0);
  let ca = pu.lens.y * dot(rad, rad);
  if (ca > 0.05) {
    let dca = (uv - 0.5) * st * ca * 2.0 / max(length(uv - 0.5) * 2.0, 1e-3);
    c = vec3f(textureSampleLevel(scene, lin, uv + dca, 0.0).r, c.g, textureSampleLevel(scene, lin, uv - dca, 0.0).b);
  }
  // contrast-adaptive sharpening of luminance only (no colour ringing), clamped to the neighbourhood's range so
  // high-contrast silhouettes (ridges against the sky) get no halo; a little stronger when upscaling
  let n = textureSampleLevel(scene, lin, uv + vec2f(0.0, -st.y), 0.0).rgb; let s = textureSampleLevel(scene, lin, uv + vec2f(0.0, st.y), 0.0).rgb;
  let w = textureSampleLevel(scene, lin, uv + vec2f(-st.x, 0.0), 0.0).rgb; let ea = textureSampleLevel(scene, lin, uv + vec2f(st.x, 0.0), 0.0).rgb;
  // (in a perceptual domain, so dark and bright edges sharpen alike)
  let lc = sqrt(luma(c) * e); let ln = sqrt(luma(n) * e); let ls = sqrt(luma(s) * e); let lw = sqrt(luma(w) * e); let le = sqrt(luma(ea) * e);
  let lmin = min(lc, min(min(ln, ls), min(lw, le))); let lmax = max(lc, max(max(ln, ls), max(lw, le)));
  let amp = sqrt(sat(min(lmin, 2.0 - lmax) / max(lmax, 1e-5)));
  let k = -amp * min(pu.hi.w + 0.1 * sat((1.0 - view.misc2.w) / 0.4), 0.20);
  let lsharp = clamp((lc + (ln + ls + lw + le) * k) / (1.0 + 4.0 * k), lmin, lmax);
  c *= (lsharp * lsharp) / max(lc * lc, 1e-9);
  // bloom: energy-conserving mix toward the wide, soft blur of the frame
  var b = textureSampleLevel(bloom, lin, uv, 0.0).rgb;
  // halation: the widest glow picks up a warm fringe, as light scattered back through film does
  b *= mix(vec3f(1.0), vec3f(1.18, 0.96, 0.82), pu.lens.z);
  c = mix(c, b, pu.look.w);
  // lens flare from the sun: ghost discs strung along the line from the sun through the image centre, and a faint
  // ring, as the elements of a coated zoom throw them. Their strength is the light actually reaching the lens from
  // the sun's direction: the blurred frame at the sun's screen position (trees, ridges and cloud put it out).
  if (pu.lens.x > 0.0 && pu.sun.z > 0.0) {
    let sv = max(luma(textureSampleLevel(bloom, lin, pu.sun.xy, 0.0).rgb) * e - pu.lens.w, 0.0) * pu.sun.z;
    if (sv > 0.0) {
      let asp = vec2f(view.outSize.x * view.outSize.w, 1.0);
      let axis = vec2f(0.5) - pu.sun.xy;
      var fl = vec3f(0.0);
      // (position along the axis, radius, strength) and tint per ghost
      var G = array<vec3f, 6>(vec3f(0.42, 0.018, 1.0), vec3f(0.78, 0.045, 0.35), vec3f(1.22, 0.028, 0.6), vec3f(1.48, 0.09, 0.18), vec3f(1.9, 0.06, 0.25), vec3f(2.35, 0.14, 0.08));
      var C = array<vec3f, 6>(vec3f(1.0, 0.86, 0.7), vec3f(0.82, 0.9, 1.0), vec3f(0.94, 1.0, 0.88), vec3f(1.0, 0.84, 0.88), vec3f(0.84, 0.9, 1.0), vec3f(1.0, 0.93, 0.82));
      for (var i = 0; i < 6; i++) {
        let d = length((uv - (pu.sun.xy + axis * G[i].x)) * asp);
        fl += C[i] * (G[i].z * smoothstep(G[i].y, G[i].y * 0.55, d) * (0.6 + 0.4 * smoothstep(G[i].y * 0.4, G[i].y, d)));
      }
      let hd = length((uv - 0.5 - axis * 0.15) * asp);
      fl += vec3f(0.55, 0.75, 1.0) * 0.12 * smoothstep(0.035, 0.0, abs(hd - 0.36)) * sat(dot(normalize((uv - 0.5) * asp + 1e-5), normalize(-axis * asp + 1e-5)));
      c += fl * min(sv, 24.0) * pu.lens.x / max(e, 1e-9);
    }
  }
  // night vision: very dim light loses its colour and drifts blue (rod vision), lamp-lit surfaces keep theirs
  let L = luma(c);
  let rod = pu.look.z * (1.0 - smoothstep(0.03, 1.2, L));
  c = mix(c, vec3f(L) * vec3f(0.78, 0.94, 1.32), rod);
  c *= pu.wb.rgb * e;
  // vignette (natural light fall-off, in scene light before the display transform)
  let cc = (uv - 0.5) * vec2f(view.outSize.x * view.outSize.w, 1.0);
  c *= 1.0 / sq(1.0 + dot(cc, cc) * pu.wb.w);
  var o = displayTransform(c);
  // film grain, luminance only, strongest in the mid tones
  let g = hash21(in.pos.xy + vec2f(view.camUp.w * 7.3, view.camUp.w * 3.1)) - 0.5;
  let lo = luma(o);
  o *= 1.0 + g * pu.lo.w * (1.0 - smoothstep(0.3, 1.0, lo));
  ${hdr ? `// extended-range linear output for an HDR canvas (1 = SDR white)
  return vec4f(max(o, vec3f(0.0)), 1.0);` : `// sRGB encode, then dither before 8-bit quantisation
  let d = (ign(in.pos.xy, view.camUp.w) - 0.5) / 255.0;
  return vec4f(srgbEncode(sat3(o)) + d, 1.0);`}
}`;

// Lottes' curve constants: contrast a, shoulder d, mid grey in -> out, white point hdrMax (scene, relative to exposure)
function lottes(a, d, hdrMax, midIn, midOut) {
  const A = midIn ** a, AD = midIn ** (a * d), H = hdrMax ** a, HD = hdrMax ** (a * d);
  return [a, d, (-A + H * midOut) / ((HD - AD) * midOut), (HD * A - H * AD * midOut) / ((HD - AD) * midOut)];
}
// The grade by time of evening, keyed on the sun's elevation (sin). Interpolated between neighbours.
//   comp: exposure compensation (EV); wb: white balance gains; lo/hi: split-tone multipliers; sat: saturation
const GRADE_KEYS = [
  { y: -0.11, comp: 0.0, wb: [0.93, 1.0, 1.10], lo: [0.94, 0.99, 1.08], hi: [1.04, 1.0, 0.95], sat: 0.95, rod: 0.6, contrast: 1.38 },
  { y: -0.05, comp: -0.4, wb: [0.97, 1.0, 1.04], lo: [0.95, 0.99, 1.07], hi: [1.05, 1.0, 0.94], sat: 1.0, rod: 0.35, contrast: 1.42 },
  { y: 0.01, comp: -0.45, wb: [1.01, 1.0, 0.98], lo: [0.96, 0.99, 1.06], hi: [1.06, 1.0, 0.92], sat: 1.05, rod: 0.0, contrast: 1.45 },
  { y: 0.10, comp: -0.25, wb: [1.08, 1.0, 0.87], lo: [0.99, 1.0, 1.01], hi: [1.06, 1.0, 0.91], sat: 1.05, rod: 0.0, contrast: 1.45 },
  { y: 0.25, comp: -0.15, wb: [1.06, 1.0, 0.90], lo: [0.99, 1.0, 1.01], hi: [1.05, 1.0, 0.93], sat: 1.04, rod: 0.0, contrast: 1.42 },
  { y: 0.50, comp: -0.1, wb: [1.025, 1.0, 0.965], lo: [0.995, 1.0, 1.005], hi: [1.02, 1.0, 0.975], sat: 1.02, rod: 0.0, contrast: 1.4 },
];
function gradeFor(sunY) {
  const K = GRADE_KEYS;
  let i = 0;
  while (i < K.length - 2 && sunY > K[i + 1].y) i++;
  const a = K[i], b = K[i + 1], t = saturate((sunY - a.y) / (b.y - a.y));
  const m = (x, y) => x + (y - x) * t, mv = (x, y) => x.map((v, k) => m(v, y[k]));
  return { comp: m(a.comp, b.comp), wb: mv(a.wb, b.wb), lo: mv(a.lo, b.lo), hi: mv(a.hi, b.hi), sat: m(a.sat, b.sat), rod: m(a.rod, b.rod), contrast: m(a.contrast, b.contrast) };
}

class Post {
  async init() {
    const hdr = [{ format: HDR_FORMAT }], vel = [{ format: VEL_FORMAT }];
    [this.pTaa, this.pTileX, this.pTileY, this.pNbr, this.pMotion, this.pDown, this.pUp, this.pFinal] = await Promise.all([
      fullscreenPipeline('taa', TAA_FS, [{ format: HDR_FORMAT }, { format: VEL_FORMAT }]),
      fullscreenPipeline('mb-tilex', MB_TILE_X, vel), fullscreenPipeline('mb-tiley', MB_TILE_Y, vel), fullscreenPipeline('mb-neighbour', MB_NEIGHBOUR, vel),
      fullscreenPipeline('motionblur', MB_GATHER, hdr),
      fullscreenPipeline('bloom-down', BLOOM_DOWN_FS, hdr),
      fullscreenPipeline('bloom-up', BLOOM_UP_FS, [{
        format: HDR_FORMAT,
        blend: { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'zero' } },
      }]),
      fullscreenPipeline('final', FINAL_FS(false), [{ format: gpu.format }]),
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
    this.postU = uniformBuffer('post-u', 112);
    this.gAvg = d.createBindGroup({ layout: this.pAvg.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.expoU } }, { binding: 2, resource: { buffer: this.binBuf } }, { binding: 3, resource: { buffer: this.expoBuf } }] });
    this.hdrOut = false; this.peak = 1;
    this.pFinalSDR = this.pFinal;
    // grade parameters; renderer.updateGrade() fills them per frame (tweakable live through `tweak`)
    this.tweak = {};
    this.prmBufs = [];
    for (let i = 0; i < BLOOM_LEVELS * 2 - 1; i++) this.prmBufs.push(uniformBuffer('bloom-prm', 16));
    this.mbUbo = uniformBuffer('mb-u', 16);
    this._postU = new Float32Array(28);
    this.sunUV = [0.5, 0.5, 0];
    this._expoU = new Float32Array(16);
    this._karisU = new Float32Array(1);
    this.motionBlur = true;
    this.lens = true;             // flare ghosts and chromatic aberration (off on Low)
    this.flip = 0;
    this.textures = [];
  }

  // viewUbo: main view uniform; inputs are texture views at render resolution
  // w, h: display resolution (TAA reconstructs to it; everything after runs there)
  resize(w, h, viewUbo, hdrView, velView, depthView) {
    const d = gpu.device, lin = sampler('linear');
    this.outH = h;
    for (const t of this.textures) t.destroy();
    this.textures = [];
    const mk = (label, ww, hh) => { const t = texture(label, HDR_FORMAT, ww, hh); this.textures.push(t); return t; };
    const mkv = (label, ww, hh) => { const t = texture(label, VEL_FORMAT, ww, hh); this.textures.push(t); return t; };
    this.hist = [mk('taa0', w, h), mk('taa1', w, h)];
    this.histViews = this.hist.map((t) => t.createView());
    // dilated velocity of each resolved frame (disocclusion test next frame, motion blur this frame)
    this.velHist = [mkv('taavel0', w, h), mkv('taavel1', w, h)];
    this.velHistViews = this.velHist.map((t) => t.createView());
    this.mb = mk('motion', w, h); this.mbView = this.mb.createView();
    // motion blur tiles: K pixels square, K = the largest blur radius (so a moving object is at most one tile away)
    const K = this.tileK = Math.max(8, Math.round(24 * h / 1080));
    const tw = Math.ceil(w / K), th = Math.ceil(h / K);
    this.tileX = mkv('mb-tilex', tw, h); this.tile = mkv('mb-tile', tw, th); this.nbr = mkv('mb-nbr', tw, th);
    [this.tileXView, this.tileView, this.nbrView] = [this.tileX, this.tile, this.nbr].map((t) => t.createView());
    d.queue.writeBuffer(this.mbUbo, 0, new Float32Array([K, K, 0, 0]));
    this.bloom = []; this.bloomViews = [];
    let bw = w, bh = h;
    for (let i = 0; i < BLOOM_LEVELS; i++) {
      bw = Math.max(2, bw >> 1); bh = Math.max(2, bh >> 1);
      const t = mk('bloom' + i, bw, bh); this.bloom.push(t); this.bloomViews.push(t.createView());
    }
    this.gTaa = [0, 1].map((i) => bindGroup(this.pTaa, 0, [viewUbo, hdrView, this.histViews[1 - i], velView, depthView, lin, this.velHistViews[1 - i]]));
    this.gTileX = [0, 1].map((i) => bindGroup(this.pTileX, 0, [viewUbo, this.mbUbo, this.velHistViews[i]]));
    this.gTileY = bindGroup(this.pTileY, 0, [this.mbUbo, this.tileXView]);
    this.gNbr = bindGroup(this.pNbr, 0, [this.tileView]);
    this.gMotion = [0, 1].map((i) => bindGroup(this.pMotion, 0, [viewUbo, this.mbUbo, this.histViews[i], this.velHistViews[i], depthView, this.nbrView, lin]));
    // bloom chain: down from the resolved frame, then back up blending each level into the next finer one
    this.gDown = []; this.gUp = [];
    const q = d.queue;
    for (let i = 0; i < BLOOM_LEVELS; i++) {
      const srcW = i === 0 ? w : this.bloom[i - 1].width, srcH = i === 0 ? h : this.bloom[i - 1].height;
      q.writeBuffer(this.prmBufs[i], 0, new Float32Array([1 / srcW, 1 / srcH, i === 0 ? 1 : 0, 0]));
      this.gDown.push(i === 0
        ? [0, 1, 2].map((src) => bindGroup(this.pDown, 0, [this.prmBufs[0], src === 2 ? this.mbView : this.histViews[src], lin]))
        : bindGroup(this.pDown, 0, [this.prmBufs[i], this.bloomViews[i - 1], lin]));
    }
    for (let i = BLOOM_LEVELS - 1; i > 0; i--) {
      const sw = this.bloom[i].width, sh = this.bloom[i].height;
      // radius grows with depth in the chain; alpha is how much of the wider level is blended in
      // (a wide, soft kernel: the coarse levels carry most of the weight, so bright light spreads as a gentle veil)
      q.writeBuffer(this.prmBufs[BLOOM_LEVELS + i - 1], 0, new Float32Array([1 / sw, 1 / sh, 0.7, 0]));
      this.gUp[i] = bindGroup(this.pUp, 0, [this.prmBufs[BLOOM_LEVELS + i - 1], this.bloomViews[i], lin]);
    }
    // the meter reads the quarter-resolution level of the bloom chain (after the down passes, before the up passes)
    this.meterSrc = this.bloom[1]; this.gHist = bindGroup(this.pHist, 0, [this.expoU, this.bloomViews[1], this.binBuf]);
    this._viewUbo = viewUbo;
    this._bindFinal();
  }
  _bindFinal() {
    const lin = sampler('linear');
    this.gFinal = [0, 1, 2].map((src) => bindGroup(this.pFinal, 0, [this._viewUbo, src === 2 ? this.mbView : this.histViews[src], this.bloomViews[0], this.expoBuf, lin, this.postU]));
  }

  // Why HDR output cannot work here ('' when it can): the display must report high dynamic range and the browser
  // must accept an extended-range float canvas. Probed on a scratch canvas so the live one is never touched.
  hdrSupport() {
    if (typeof matchMedia !== 'function' || !matchMedia('(dynamic-range: high)').matches) return 'Not available: this display does not report high dynamic range.';
    try {
      const ctx = document.createElement('canvas').getContext('webgpu');
      if (!ctx) return 'Not available: this browser has no WebGPU canvas for HDR.';
      ctx.configure({ device: gpu.device, format: 'rgba16float', colorSpace: 'srgb', toneMapping: { mode: 'extended' }, alphaMode: 'opaque' });
      const cfg = ctx.getConfiguration ? ctx.getConfiguration() : null;
      ctx.unconfigure();
      if (!(cfg && cfg.toneMapping && cfg.toneMapping.mode === 'extended')) return 'Not available: this browser cannot show an extended-range canvas.';
    } catch (e) { return 'Not available: this browser cannot show an extended-range canvas.'; }
    return this.hdrBroken || '';
  }

  // HDR output: an extended-range float canvas when hdrSupport() allows it; otherwise (or when `on` is false) the
  // usual 8-bit sRGB canvas. Returns whether HDR is live. The HDR pipeline is compiled BEFORE the canvas changes
  // format, and the canvas, pipeline and bind groups then switch together: a frame that pairs one format's pipeline
  // with the other's canvas fails validation and takes everything encoded with it down.
  async setOutput(on) {
    const ticket = this._outTicket = (this._outTicket || 0) + 1;
    let hdr = !!on && !this.hdrSupport();
    if (hdr && !this.pFinalHDR) {
      try { this.pFinalHDR = await fullscreenPipeline('final-hdr', FINAL_FS(true), [{ format: 'rgba16float' }]); }
      catch (e) { hdr = false; this.hdrBroken = 'Not available: the HDR pipeline failed to build on this GPU.'; }
    }
    if (ticket !== this._outTicket) return this.hdrOut;     // a later call has taken over
    const ctx = gpu.context;
    if (hdr) {
      try {
        ctx.configure({ device: gpu.device, format: 'rgba16float', colorSpace: 'srgb', toneMapping: { mode: 'extended' }, alphaMode: 'opaque' });
        const cfg = ctx.getConfiguration ? ctx.getConfiguration() : null;
        hdr = !!(cfg && cfg.toneMapping && cfg.toneMapping.mode === 'extended');
      } catch (e) { hdr = false; }
    }
    if (!hdr) ctx.configure({ device: gpu.device, format: gpu.format, alphaMode: 'opaque' });
    this.hdrOut = hdr;
    this.pFinal = hdr ? this.pFinalHDR : this.pFinalSDR;
    // headroom: browsers do not report the display's peak; 4x SDR white is a safe, visible stretch on HDR monitors
    this.peak = hdr ? 4 : 1;
    if (this.histViews) this._bindFinal();
    return hdr;
  }

  // Per-frame grade and meter parameters. guide: the renderer's incident-light exposure estimate; sunY: sin of the
  // sun's elevation (selects the grade); dt: frame time; reset: snap the exposure.
  update(guide, sunY, dt, reset) {
    const g = gradeFor(sunY), T = this.tweak, q = gpu.device.queue;
    const P = (k, v) => (T[k] !== undefined ? T[k] : v);
    const contrast = P('contrast', g.contrast), peak = this.peak;
    const cv = lottes(contrast, P('shoulder', 0.975), P('white', 40), 0.18, 0.18 / peak);
    const wb = P('wb', g.wb), lo = P('lo', g.lo), hi = P('hi', g.hi);
    const pu = this._postU, eu = this._expoU;
    pu.set(cv, 0);
    pu[4] = peak; pu[5] = P('sat', g.sat); pu[6] = P('rod', g.rod); pu[7] = P('bloom', this.bloomMix ?? 0.045);
    // (speedFx 0..1: the player's speed; the frame closes in a little and the lens fringes more, for a sense of pace)
    const sp = this.speedFx || 0;
    pu.set(wb, 8); pu[11] = P('vignette', 0.19) + 0.07 * sp;
    pu.set(lo, 12); pu[15] = P('grain', 0.014);
    pu.set(hi, 16); pu[19] = P('sharpen', this.sharpen ?? 0.12);
    // lens: flare ghosts, chromatic aberration (px at the corners), halation, flare threshold (display-relative)
    pu[20] = P('flare', this.lens ? 0.005 : 0); pu[21] = P('ca', this.lens ? 0.7 * Math.max(1, (this.outH || 1440) / 1440) : 0) * (1 + 0.6 * sp);
    pu[22] = P('halation', 0.5); pu[23] = P('flareT', 1.2);
    pu.set(this.sunUV, 24);
    q.writeBuffer(this.postU, 0, pu);
    eu[0] = -10; eu[1] = 28; eu[2] = P('pLo', 0.4); eu[3] = P('pHi', 0.93);
    eu[4] = P('rateUp', 1.4); eu[5] = P('rateDown', 2.8); eu[6] = Math.min(dt, 0.25); eu[7] = reset ? 1 : 0;
    // (by day the key is a little lower: with 0.18 the meter asked for more than its ceiling in every daylight view,
    // so the exposure sat on the ceiling and an open, bright view (water, pale concrete, toward the sun) came out
    // as much brighter than a forest road as it metered. Lower, it takes those views down and leaves the rest.)
    eu[8] = P('key', 0.18 - 0.035 * saturate((sunY - 0.12) / 0.3)); eu[9] = P('keyExp', 0.14); eu[10] = P('comp', g.comp); eu[11] = guide;
    eu[12] = P('guideLo', 0.03); eu[13] = P('guideHi', 5);
    q.writeBuffer(this.expoU, 0, eu);
  }
  // Developer read-back of the meter: { e, avg (nits), goal, ev }
  async readExposure() {
    const d = gpu.device, b = d.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = d.createCommandEncoder(); enc.copyBufferToBuffer(this.expoBuf, 0, b, 0, 16); d.queue.submit([enc.finish()]);
    await b.mapAsync(GPUMapMode.READ); const f = new Float32Array(b.getMappedRange().slice(0)); b.unmap(); b.destroy();
    return { e: f[0], avg: f[1], goal: f[2], ev: f[3] };
  }

  // Encodes the chain; `target` is the canvas view. exposureKaris scales the firefly filter to the current exposure.
  run(enc, target, exposure, reset = false) {
    const cur = this.flip; this.flip = 1 - this.flip;
    const pass = (pipe, view, group, clear = [0, 0, 0, 1]) => drawFullscreen(enc, pipe, [view], [group], pipe.label, clear);
    this._karisU[0] = exposure;
    gpu.device.queue.writeBuffer(this.prmBufs[0], 12, this._karisU);
    drawFullscreen(enc, this.pTaa, [this.histViews[cur], this.velHistViews[cur]], [this.gTaa[cur]], 'taa', [0, 0, 0, 1]);
    let src = cur;
    // no blur on the first frame after a cut or resize: object motion would be measured against a stale camera
    if (this.motionBlur && !reset) {
      pass(this.pTileX, this.tileXView, this.gTileX[cur]);
      pass(this.pTileY, this.tileView, this.gTileY);
      pass(this.pNbr, this.nbrView, this.gNbr);
      pass(this.pMotion, this.mbView, this.gMotion[cur]); src = 2;
    }
    for (let i = 0; i < BLOOM_LEVELS; i++) pass(this.pDown, this.bloomViews[i], i === 0 ? this.gDown[0][src] : this.gDown[i]);
    {
      const c = enc.beginComputePass({ label: 'exposure' });
      c.setPipeline(this.pHist); c.setBindGroup(0, this.gHist);
      c.dispatchWorkgroups(Math.ceil(this.meterSrc.width / 16), Math.ceil(this.meterSrc.height / 16));
      c.setPipeline(this.pAvg); c.setBindGroup(0, this.gAvg); c.dispatchWorkgroups(1);
      c.end();
    }
    for (let i = BLOOM_LEVELS - 1; i > 0; i--) pass(this.pUp, this.bloomViews[i - 1], this.gUp[i], null);
    pass(this.pFinal, target, this.gFinal[src]);
  }
}

export { Post };
