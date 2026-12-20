// Post chain: temporal anti-aliasing (FSR 3.1 / legacy TAA), motion blur, pre-bloom curved-glass & visor/lens
// water compositing, then the iris, five-scale bloom and film response from cameraResponse.js.
import { gpu, texture, fullscreenPipeline, bindGroup, drawFullscreen, sampler, shader, computePipeline, uniformBuffer, storageBuffer } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_VIEW_RAY, WGSL_TEMPORAL, WGSL_EXPO_STATE, WGSL_SHOWN_EXPO, WGSL_BRDF, HDR_FORMAT } from './common.js';
import { POST_U, METER_CS, BLOOM_LEVELS, BLOOM_FS, GLARE_FS, FINAL_FS } from './cameraResponse.js';
import { Windscreen, LensWater, WGSL_GLASS, LENS_TX, LENS_TY, LENS_MAX_TILE, LENS_TW, LENS_TH } from './windscreen.js';
import { Fsr3 } from './fsr3.js';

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
${WGSL_EXPO_STATE}
@group(0) @binding(7) var<storage, read> expo: ExpoState;
${WGSL_SHOWN_EXPO}
fn histTap(uv: vec2f) -> vec3f { return tm(baseOf(textureSampleLevel(histTex, lin, uv, 0.0).rgb * view.preExp.z)); }
fn tm(c: vec3f) -> vec3f { let e = c * shownExposure(); return e / (1.0 + luma(e)); }
fn itm(c: vec3f) -> vec3f {
  let e = max(c, vec3f(0.0));
  return e / max(1.0 - min(luma(e), 0.995), 5e-3) / shownExposure();
}
const TAA_KNEE = 199.0;
fn baseOf(c: vec3f) -> vec3f { return c * min(1.0, TAA_KNEE / max(luma(c) * shownExposure(), 1e-9)); }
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
    let c = RGBToYCoCg(tm(cb));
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
  var hist = RGBToYCoCg(histCatmull(prevUV, osize));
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
  let outc = YCoCgToRGB(mix(hist, cur, alpha));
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
const WGSL_MBU = /* wgsl */`
struct MbU { k: f32, cap: f32, hasMask: f32, pad1: f32 }`;
const WGSL_MB = /* wgsl */`
${WGSL_MBU}
fn mbScale() -> f32 { return view.venue.w * 0.5 * (1.0 / 60.0) / max(view.camFwd.w, 1.0 / 400.0); }
fn capLen(v: vec2f, cap: f32) -> vec2f { let l = length(v); return select(v, v * (cap / l), l > cap); }`;

// Carry a conservative bound on the spread of motion through the existing tile
// reductions. Smooth flow can integrate colour along the shutter without doing a
// second depth, velocity and reflection lookup at every tap. Keep full reconstruction
// at discontinuities (e.g. the edge of a wheel against the road).
const MB_TILE_X = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> mb: MbU;
@group(0) @binding(2) var velTex: texture_2d<f32>;
@group(0) @binding(3) var motionMask: texture_2d<f32>;
${WGSL_MB}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let t = vec2i(in.pos.xy);
  let K = i32(mb.k);
  let size = vec2i(view.outSize.xy);
  let s = view.outSize.xy * mbScale();
  var best = vec2f(0.0); var bl = -1.0;
  var lo = vec2f(1e6); var hi = -lo;
  var dynamic = 0.0;
  for (var x = 0; x < K; x++) {
    let q = vec2i(min(t.x * K + x, size.x - 1), t.y);
    let v = textureLoad(velTex, q, 0).xy * s;
    let l = dot(v, v);
    if (l > bl) { bl = l; best = v; }
    let limited = capLen(v, mb.cap);
    lo = min(lo, limited); hi = max(hi, limited);
    if (mb.hasMask > 0.5) {
      let p = min(vec2i((vec2f(q) + 0.5) * view.size.xy * view.outSize.zw), vec2i(view.size.xy) - 1);
      dynamic = max(dynamic, textureLoad(motionMask, p, 0).g);
    }
  }
  best = capLen(best, mb.cap);
  // A moving reflection has a separate velocity. Never smear it along the road.
  return vec4f(best, select(max(best - lo, hi - best), vec2f(mb.cap), dynamic > 0.04));
}`;
const MB_TILE_Y = /* wgsl */`
${WGSL_MBU}
@group(0) @binding(0) var<uniform> mb: MbU;
@group(0) @binding(1) var src: texture_2d<f32>;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let t = vec2i(in.pos.xy);
  let K = i32(mb.k);
  let h = i32(textureDimensions(src).y);
  var best = vec2f(0.0); var bl = -1.0;
  var lo = vec2f(1e6); var hi = -lo;
  for (var y = 0; y < K; y++) {
    let row = textureLoad(src, vec2i(t.x, min(t.y * K + y, h - 1)), 0);
    let v = row.xy;
    lo = min(lo, v - row.zw); hi = max(hi, v + row.zw);
    let l = dot(v, v);
    if (l > bl) { bl = l; best = v; }
  }
  return vec4f(best, max(best - lo, hi - best));
}`;
const MB_NEIGHBOUR = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var src: texture_2d<f32>;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let t = vec2i(in.pos.xy);
  let mx = vec2i(textureDimensions(src)) - 1;
  var best = vec2f(0.0); var bl = -1.0;
  var lo = vec2f(1e6); var hi = -lo;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let tile = textureLoad(src, clamp(t + vec2i(x, y), vec2i(0), mx), 0);
    let v = tile.xy;
    lo = min(lo, v - tile.zw); hi = max(hi, v + tile.zw);
    let l = dot(v, v);
    let diag = x != 0 && y != 0;
    let toward = dot(v, -vec2f(f32(x), f32(y))) > 0.0;
    if (l > bl && (!diag || toward)) { bl = l; best = v; }
  } }
  return vec4f(best, length(hi - lo), 0.0);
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
@group(0) @binding(7) var motionMask: texture_2d<f32>;
${WGSL_MB}
fn cone(d: f32, l: f32) -> f32 { return sat(1.0 - d / l); }
fn reflMoving(p: vec2i) -> f32 {
  // The lighting pass knows how much of this pixel actually came from
  // a moving reflection, after upsampling, roughness and Fresnel weighting.
  if (mb.hasMask < 0.5) { return 0.0; }
  let r = min(vec2i((vec2f(p) + 0.5) * view.size.xy * view.outSize.zw), vec2i(view.size.xy) - 1);
  return textureLoad(motionMask, r, 0).g;
}
fn cyl(d: f32, l: f32) -> f32 { return 1.0 - smoothstep(0.95 * l, 1.05 * l, d); }
fn linZ(p: vec2i) -> f32 {
  let r = min(vec2i(vec2f(p) * view.size.xy * view.outSize.zw), vec2i(view.size.xy) - 1);
  return view.camRight.w / max(textureLoad(depthTex, r, 0), 1e-7);
}
fn motionTap(q: vec2f, maxP: vec2i, s: vec2f, mX: f32, zX: f32, lenX: f32, dvDir: vec2f, alignX: f32, dist: f32) -> vec4f {
  let qi = clamp(vec2i(q), vec2i(0), maxP);
  let mY = reflMoving(qi);
  let vY = capLen(textureLoad(velTex, qi, 0).xy * s, mb.cap) * (1.0 - mY);
  let lenY = max(length(vY), 0.5);
  let zY = linZ(qi);
  let ext = 0.025 * min(zX, zY) + 0.04;
  // Directional velocity alignment (Jimenez 2014): prevents moving foreground cars/wipers from smearing along orthogonal road vectors
  let alignY = sat(abs(dot(vY, dvDir)) / max(lenY, 0.5));
  let dz = (zY - zX) / ext;
  let fg = sat(1.0 - dz) * (1.0 - mX * (1.0 - mY)) * alignY;
  let bg = sat(1.0 + dz) * (1.0 - mY * (1.0 - mX)) * alignX;
  let a = fg * cone(dist, lenY) + bg * cone(dist, lenX) + 2.0 * cyl(dist, lenY) * cyl(dist, lenX) * alignY * alignX;
  return vec4f(textureSampleLevel(src, lin, q / view.outSize.xy, 0.0).rgb * a, a);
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
  let tile = textureLoad(nbrTex, tp, 0);
  let vN = tile.xy;
  let lenN = length(vN);
  if (lenN < 0.5) { return vec4f(c0, 1.0); }
  let s = size * mbScale();
  let mX = reflMoving(pix);
  let vX = capLen(textureLoad(velTex, pix, 0).xy * s, mb.cap) * (1.0 - mX);
  let lenX = max(length(vX), 0.5);
  // Smooth 4x4 Bayer ordered offset (eliminates diagonal IGN hatching/stipple in strongly blurred asphalt)
  let j = (bayer4(in.pos.xy) - 0.5) * 0.35;
  var sum = c0 / lenX; var wsum = 1.0 / lenX;
  let pairs = clamp(i32(ceil(lenN * 0.58)), 2, 6);
  if (tile.z < 0.42 * lenN && mX < 0.04) {
    // Integrate coherent motion around the actual pixel's vector rather than
    // stretching the whole patch along its fastest neighbour.
    let dv = vX * view.outSize.zw;
    for (var i = 0; i < pairs; i++) {
      let t = (f32(i) + 0.5 + j) / f32(pairs);
      let neg = textureSampleLevel(src, lin, in.uv - dv * t, 0.0).rgb;
      let pos = textureSampleLevel(src, lin, in.uv + dv * t, 0.0).rgb;
      let w = 4.0 - 2.0 * t;
      sum += (neg + pos) * w; wsum += 2.0 * w;
    }
    return vec4f(mix(c0, sum / wsum, sat(lenX - 0.5)), 1.0);
  }
  let zX = linZ(pix);
  let ownDir = lenX > 1.0 && lenX < lenN * 0.7;
  for (var i = 0; i < pairs; i++) {
    let useOwn = ownDir && (i & 1) == 1;
    let dv = select(vN, vX, useOwn);
    let dvLen = max(length(dv), 1e-4);
    let dvDir = dv / dvLen;
    let t = (f32(i) + 0.5 + j) / f32(pairs);
    let dist = t * select(lenN, lenX, useOwn);
    let alignX = sat(abs(dot(vX, dvDir)) / max(lenX, 0.5));
    // Keep the two independent gathers together so the GPU can overlap their texture fetches.
    let neg = motionTap(in.pos.xy - dv * t, maxP, s, mX, zX, lenX, dvDir, alignX, dist);
    let pos = motionTap(in.pos.xy + dv * t, maxP, s, mX, zX, lenX, dvDir, alignX, dist);
    sum += neg.rgb; wsum += neg.w;
    sum += pos.rgb; wsum += pos.w;
  }
  return vec4f(mix(c0, sum / wsum, sat(lenN - 0.5)), 1.0);
}`;

// ---- visor (SF-26) and chase-cam lens water: reduced-resolution drops with analytical bokeh ---------------------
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
  let blur = max(U.inlet.w, U.dims.y * view.outSize.w * 1.25);
  // screen uv with y flipped (v = 0 at the bottom), the way gravity and the airflow run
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
    let limit = r * d.v.w * 1.12 + blur;
    if (dot(dM, dM) >= limit * limit) { continue; }
    let velM = d.v.xy * U.dims.xy;
    let spd = length(velM);
    let dir = select(vec2f(0.0, -1.0), velM / max(1e-5, spd), spd > 0.008);
    let perp = vec2f(-dir.y, dir.x);
    let along = dot(dM, dir);
    let tail = select(d.v.w, 1.0, along >= 0.0);
    let local = vec2f(along / tail, dot(dM, perp));
    // Stretch in the slipstream without inflating the cap's volume.
    let width = r * pow(2.0 / (1.0 + d.v.w), 1.0 / 3.0);
    let wob = 1.0 + 0.05 * sin(3.0 * atan2(local.y, local.x) + d.m.w);
    let cap = capProfile(local, width * wob, blur, tail);
    if (cap.z > bestH) {
      bestH = cap.z;
      dropSlope = dir * cap.x + perp * cap.y;
      dropSize = r;
    }
    dropAlpha += (1.0 - dropAlpha) * cap.z;
  }

  // Delicate translucent rivulet trails (crisp sleek streams on SF-26 visor, subtle on chase lens)
  let tStep = vec2f(1.0 / ${LENS_TW}.0, 1.0 / ${LENS_TH}.0);
  let trC = textureSampleLevel(trailTex, lin, uvG, 0.0).r;
  let trailMask = smoothstep(0.012, 0.55, trC) * 0.34;
  // Coverage enters once in the premultiplied composite. Attenuating the
  // slope by the same factor would erase highlights on defocused beads.
  let cover = dropAlpha + (1.0 - dropAlpha) * trailMask;
  let alpha = cover * U.env.z;
  if (alpha <= 0.003) { return vec4f(0.0); }
  let trR = textureSampleLevel(trailTex, lin, uvG + vec2f(tStep.x, 0.0), 0.0).r;
  let trL = textureSampleLevel(trailTex, lin, uvG - vec2f(tStep.x, 0.0), 0.0).r;
  let trU = textureSampleLevel(trailTex, lin, uvG + vec2f(0.0, tStep.y), 0.0).r;
  let trD = textureSampleLevel(trailTex, lin, uvG - vec2f(0.0, tStep.y), 0.0).r;
  // R encodes a wet track at 52 units/mm. Use its metric gradient
  // and the same entrance pupil as the caps. The two banks of a thin
  // rivulet should not refract like a pair of large stationary beads.
  let trailSlope = vec2f(trL - trR, trD - trU) * (0.0005 / 52.0) / (U.dims.xy * tStep);
  let slope = mix(trailSlope, dropSlope, dropAlpha / cover);
  let viewDir = normalize(viewRayUV(in.uv, vec2f(0.0)));
  let nWater = normalize(-viewDir - view.camRight.xyz * slope.x - view.camUp.xyz * slope.y);
  let ray = beadRefraction(viewDir, nWater);
  let tir = smoothstep(0.65, 1.32, ray.w);
  let F = mix(wcFresnel(sqrt(max(0.0, 1.0 - ray.w))), 1.0, tir);
  let screen = vec2f(dot(ray.xyz, view.camRight.xyz), -dot(ray.xyz, view.camUp.xyz));
  let projected = 0.5 + 0.5 * screen / (view.misc.xy * max(dot(ray.xyz, view.camFwd.xyz), 0.15));
  let aspect = view.outSize.x / view.outSize.y;
  let pixelScale = vec2f(aspect, 1.0);
  let delta = (projected - in.uv) * pixelScale;
  let resolved = smoothstep(0.0, 1.45 * blur, dropSize);
  let arc = mix(0.055, 0.24, resolved);
  let shift = delta * inverseSqrt(1.0 + dot(delta, delta) / sq(arc));
  let path = in.uv + shift / pixelScale;
  // Average over a finite pupil in display pixels. Near the perimeter,
  // continue the transmitted ray into the environment past the frame.
  let across = vec2f(-shift.y, shift.x) * mix(0.22, 0.085, resolved) / pixelScale;
  let centre = textureSampleLevel(sceneTex, lin, path, 0.0).rgb;
  let sides = textureSampleLevel(fineTex, lin, path + across, 0.0).rgb
            + textureSampleLevel(fineTex, lin, path - across, 0.0).rgb;
  let diffused = textureSampleLevel(coarseTex, lin, path, 0.0).rgb;
  let sharp = mix(0.5 * sides, centre, select(0.17, 0.36, visor) * resolved);
  let refrCol = mix(diffused, sharp, select(0.41, 0.67, visor) + 0.24 * resolved);
  let base = textureSampleLevel(fineTex, lin, in.uv, 0.0).rgb;
  let skyDir = normalize(vec3f(ray.x, abs(ray.y) + 0.03, ray.z));
  let skyRefl = textureSampleLevel(skyTex, lin, skyDir, 0.8).rgb * view.preExp.x;
  let outside = mix(base * 0.56, skyRefl * 0.85, smoothstep(-0.22, 0.35, ray.y));
  let edge = max(abs(path.x - 0.5), abs(path.y - 0.5));
  let transmitted = mix(refrCol, outside, max(0.22 * dropAlpha, smoothstep(0.445, 0.52, edge)));
  let reflected = mix(base * 0.29, skyRefl * 0.56, smoothstep(-0.32, 0.55, reflect(viewDir, nWater).y));
  // When the footprint of the aperture encloses a whole cap, the image
  // is the integral over its normals. The rim no longer cuts a dark ring.
  let wholeCap = 0.52 * diffused + 0.26 * skyRefl + 0.22 * base;
  let integral = mix(wholeCap, mix(transmitted, reflected, F), resolved);
  var col = mix(0.82 * sharp + 0.18 * diffused, integral, dropAlpha / cover);

  let L = normalize(view.sunDir.xyz);
  let H = normalize(L - viewDir);
  let sunGlint = D_GGX(sat(dot(nWater, H)), select(0.09, 0.064, visor)) * 0.18 * max(F, 0.04)
    * sat(dot(nWater, L)) * view.sunDir.w * (1.0 - view.misc.z);
  col += view.sunColor.rgb * (sunGlint * 0.015 * view.preExp.x);

  // An out-of-focus source illuminates the pupil even when a thin bright
  // line misses the central ray. This also spreads its colour over the cap.
  let shoulder = smoothstep(0.22, 0.85, length(slope)) * resolved * (1.0 - 0.7 * tir);
  col += diffused * (shoulder * 0.39);
  // Average the large solid-angle highlight reflected by the road and
  // the sky across a defocused cap, even against a dark background.
  let source = textureSampleLevel(coarseTex, lin, mix(in.uv, vec2f(0.5, 0.49), 0.6), 0.0).rgb;
  col += source * ((0.18 + shoulder * 0.26) * (1.0 - 0.55 * resolved) * dropAlpha / cover);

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

function configureExtended(ctx) {
  ctx.configure({ device: gpu.device, format: 'rgba16float', colorSpace: 'srgb', toneMapping: { mode: 'extended' }, alphaMode: 'opaque' });
  return ctx.getConfiguration?.()?.toneMapping?.mode === 'extended';
}

class Post {
  async init(lights) {
    this.lightUbo = lights.ubo;
    const hdr = [{ format: HDR_FORMAT }];
    const premulBlend = { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'zero', dstFactor: 'one' } };
    [this.pTaa, this.pTileX, this.pTileY, this.pNbr, this.pMotion, this.pDown, this.pGlare, this.pFinal, this.pWaterComp, this.pWaterCopyComp] = await Promise.all([
      fullscreenPipeline('taa', TAA_FS, [{ format: HDR_FORMAT }, { format: VEL_FORMAT }]),
      fullscreenPipeline('mb-tilex', MB_TILE_X, hdr), fullscreenPipeline('mb-tiley', MB_TILE_Y, hdr), fullscreenPipeline('mb-neighbour', MB_NEIGHBOUR, hdr),
      fullscreenPipeline('motionblur', MB_GATHER, hdr),
      fullscreenPipeline('bloom-down', BLOOM_FS, hdr),
      fullscreenPipeline('aperture', GLARE_FS, hdr),
      fullscreenPipeline('final', FINAL_FS(false), [{ format: gpu.format }]),
      fullscreenPipeline('water-comp', WATER_COMP_FS, [{ format: HDR_FORMAT, blend: premulBlend }]),
      fullscreenPipeline('water-copy-comp', WATER_COPY_COMP_FS, hdr),
    ]);
    this.glass = new Windscreen();
    this.lensWater = new LensWater();
    this.fsr = new Fsr3();
    this.aa = 'fsr';
    this._aaAlloc = null;
    [this.pDrops, this.pWDown] = await Promise.all([
      fullscreenPipeline('lens-drops', DROPS_FS, [{ format: 'rgba16float' }]),
      fullscreenPipeline('water-down', WATER_DOWN_FS, [{ format: HDR_FORMAT }]),
      this.glass.init(),
      this.lensWater.init(),
      this.fsr.init(),
    ]);
    const d = gpu.device;
    this.pMeter = await computePipeline({ label: 'meter', layout: 'auto', compute: { module: shader('exposure', METER_CS), entryPoint: 'measure' } });
    this.expoU = uniformBuffer('expo-u', 32);
    this.expoBuf = storageBuffer('expo-state', 32);
    this._rb = [0, 1, 2].map(() => d.createBuffer({ label: 'expo-read', size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
    this._rbFree = [true, true, true]; this._rbPending = -1;
    this.meteredE = 0; this.preExp = 1;
    this.onAfterAA = null;        // (enc, target): draws over the anti-aliased image (main.js: the rain)
    this.postU = uniformBuffer('post-u', 64);
    this.hdrOut = false; this.hdrNote = ''; this.peak = 1;
    this.pFinalSDR = this.pFinal;
    this.tweak = {};
    this.sharpen = 0.95; this.bloomMix = 0.12;   // (tweak.sharpen / tweak.bloom override them)
    this.prmBufs = [];
    for (let i = 0; i < BLOOM_LEVELS; i++) this.prmBufs.push(uniformBuffer('bloom-prm', 16));
    this.mbUbo = uniformBuffer('mb-u', 16);
    this._mbData = new Float32Array(4);
    this._postU = new Float32Array(16);
    this._expoU = new Float32Array(8);
    this._dummyMask = texture('post-mask-dummy', 'rgba16float', 1, 1, { usage: GPUTextureUsage.TEXTURE_BINDING });
    this._dummyMaskView = this._dummyMask.createView();
    this.motionBlur = true;
    this.lens = true;
    this.flip = 0;
    this.textures = [];
  }

  resize(w, h, viewUbo, hdrView, velView, depthView, rw = w, rh = h, maskView = null) {
    this._resizeArgs = [w, h, viewUbo, hdrView, velView, depthView, rw, rh, maskView];
    // Auto adjusts the scene independently of the canvas. Motion,
    // bloom, lens and windscreen targets still cover the same pixels.
    // Only bind groups reading a scene texture must follow that change.
    if (this._aaAlloc !== this.aa || this._viewUbo !== viewUbo || this.outW !== w || this.outH !== h ||
        this._mbData[2] !== (maskView ? 1 : 0)) {
      this._resizeOutput(w, h, viewUbo, depthView, maskView);
    }
    const lin = sampler('linear');
    if (this.aa === 'fsr') {
      this.gTaa = null;
      this.fsr.resize(rw, rh, w, h, { viewUbo, color: hdrView, velocity: velView, depth: depthView, masks: maskView, expoBuf: this.expoBuf, out: this.histViews, vel: this.velHistViews });
    } else {
      this.gTaa = [0, 1].map((i) => bindGroup(this.pTaa, 0, [viewUbo, hdrView, this.histViews[1 - i], velView, depthView, lin, this.velHistViews[1 - i], this.expoBuf]));
    }

    const mask = maskView || this._dummyMaskView;
    this.gTileX = [0, 1].map((i) => bindGroup(this.pTileX, 0, [viewUbo, this.mbUbo, this.velHistViews[i], mask]));
    this.gMotion = [0, 1].map((i) => bindGroup(this.pMotion, 0, [viewUbo, this.mbUbo, this.histViews[i], this.velHistViews[i], depthView, this.nbrView, lin, mask]));
    this.gMeter = this.srcViews.map((v) => bindGroup(this.pMeter, 0, [viewUbo, v, lin, this.expoBuf, depthView, this.lightUbo, this.expoU]));
  }

  _resizeOutput(w, h, viewUbo, depthView, maskView) {
    this._aaAlloc = this.aa;
    const d = gpu.device, lin = sampler('linear');
    this.outW = w; this.outH = h;
    this.lensWater.aspect = w / Math.max(h, 1);
    for (const t of this.textures) t.destroy();
    this.textures = [];
    const mk = (label, ww, hh, format = HDR_FORMAT) => { const t = texture(label, format, ww, hh); this.textures.push(t); return t; };

    // FSR keeps its own history, so it needs one resolved output target; the legacy TAA ping-pongs two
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
    // the velocity history (taavel0/1) is kept while the display size is the same (an anti-aliasing switch), so the
    // bind groups of ssr.js and gi.js never point at destroyed textures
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
    this.tileX = mk('mb-tilex', tw, h); this.tile = mk('mb-tile', tw, th); this.nbr = mk('mb-nbr', tw, th);
    [this.tileXView, this.tileView, this.nbrView] = [this.tileX, this.tile, this.nbr].map((t) => t.createView());
    this._mbData[0] = K; this._mbData[1] = K; this._mbData[2] = maskView ? 1 : 0; this._mbData[3] = 0;
    d.queue.writeBuffer(this.mbUbo, 0, this._mbData);

    this.bloom = []; this.bloomViews = [];
    let bw = w, bh = h;
    for (let i = 0; i < BLOOM_LEVELS; i++) {
      bw = Math.max(2, bw >> 1); bh = Math.max(2, bh >> 1);
      const t = mk('bloom' + i, bw, bh); this.bloom.push(t); this.bloomViews.push(t.createView());
    }

    this.glareView = mk('aperture', this.bloom[1].width, this.bloom[1].height).createView();
    this.gGlare = bindGroup(this.pGlare, 0, [...this.bloomViews.slice(0, 3), lin]);

    // visor and lens drops at a half (a third above 1600 lines) of the display size, with analytical bokeh
    const lds = h > 1600 ? 3 : 2;
    this.drops = mk('lens-drops', Math.ceil(w / lds), Math.ceil(h / lds), 'rgba16float');
    this.dropsView = this.drops.createView();

    const kA = Math.max(1, Math.round(h / 270)), aw = Math.ceil(w / kA), ah = Math.ceil(h / kA), cw = Math.ceil(aw / 8), ch = Math.ceil(ah / 8);
    this.wA = mk('water-scene-a', aw, ah); this.wAView = this.wA.createView();
    this.wC = mk('water-scene-c', cw, ch); this.wCView = this.wC.createView();
    if (!this.wdU) this.wdU = [uniformBuffer('water-down-a', 16), uniformBuffer('water-down-c', 16)];
    d.queue.writeBuffer(this.wdU[0], 0, new Float32Array([1 / aw, 1 / ah, Math.ceil(kA / 2), 0]));
    d.queue.writeBuffer(this.wdU[1], 0, new Float32Array([1 / cw, 1 / ch, 4, 0]));
    this.gWDownA = this.srcViews.map((v) => bindGroup(this.pWDown, 0, [v, lin, this.wdU[0]]));
    this.gWDownC = bindGroup(this.pWDown, 0, [this.wAView, lin, this.wdU[1]]);

    // the windscreen gets srcViews, so its drops refract the full-resolution anti-aliased scene
    this.glass.resize(w, h, viewUbo, depthView, this.wAView, this.wCView, this.srcViews);
    this._gDrops = null;
    this._dropsSky = null;
    this._gCompGlass = bindGroup(this.pWaterComp, 0, [this.glass.view, lin], 'water-comp-glass');
    this._gCompDrops = bindGroup(this.pWaterComp, 0, [this.dropsView, lin], 'water-comp-drops');
    this._gCopyCompGlass = this.histViews.map((v) => bindGroup(this.pWaterCopyComp, 0, [v, this.glass.view, lin], 'water-copy-glass'));
    this._gCopyCompDrops = this.histViews.map((v) => bindGroup(this.pWaterCopyComp, 0, [v, this.dropsView, lin], 'water-copy-drops'));

    this.gTileY = bindGroup(this.pTileY, 0, [this.mbUbo, this.tileXView]);
    this.gNbr = bindGroup(this.pNbr, 0, [this.tileView]);
    this.gDown = [];
    for (let i = 0; i < BLOOM_LEVELS; i++) {
      const sw = i === 0 ? w : this.bloom[i - 1].width, sh = i === 0 ? h : this.bloom[i - 1].height;
      const halfStep = sw === 2 * this.bloom[i].width && sh === 2 * this.bloom[i].height;
      d.queue.writeBuffer(this.prmBufs[i], 0, new Float32Array([1 / sw, 1 / sh, i === 0 ? 1 : 0, halfStep ? 1 : 0]));
      const down = (v) => bindGroup(this.pDown, 0, [this.prmBufs[i], v, lin, this.expoBuf, viewUbo]);
      this.gDown.push(i === 0 ? this.srcViews.map(down) : down(this.bloomViews[i - 1]));
    }
    this._viewUbo = viewUbo;
    this._bindFinal();
  }

  _bindFinal() {
    const lin = sampler('linear');
    this.gFinal = this.srcViews.map((v) => bindGroup(this.pFinal, 0, [this._viewUbo, v, this.expoBuf, lin, this.postU, ...this.bloomViews, this.glareView]));
  }

  _ensureDropsGroups() {
    const sky = this.glass.sky;
    if (!sky || (this._gDrops && this._dropsSky === sky)) return;
    this._dropsSky = sky;
    const lin = sampler('linear'), lw = this.lensWater;
    this._gDrops = this.srcViews.map((sv) => [0, 1].map((f) => bindGroup(this.pDrops, 0, [
      this._viewUbo, this.postU, lw.U, lw.dropsBufs[f], lw.tileCount, lw.tileIdx, lw.trailViews[f],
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
    const why = on ? this.hdrSupport() : '';
    let hdr = !!on && !why;
    this.hdrNote = why;   // the menu reads it at once; it is final once the output is configured below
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
    this.outputVersion = ticket;
    // why HDR output was asked for and is not on (the Graphics menu shows it)
    this.hdrNote = !on || hdr ? '' : why || this.hdrBroken || 'Not available: this browser cannot show an extended-range canvas.';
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

  update(sunY, dt, cockpit = false) {
    const T = this.tweak, q = gpu.device.queue;
    const pu = this._postU, eu = this._expoU;
    this.peak = this.hdrOut ? this.hdrPeak() : 1;
    const fsr = this.aa === 'fsr';
    pu[0] = this.peak; pu[1] = this.hdrOut ? this.hdrPaperOut() : 1;
    pu[2] = T.sat ?? 1.025; pu[3] = T.style ?? 0.86;
    pu[4] = T.bloom ?? this.bloomMix; pu[5] = T.grain ?? 0.0065;
    // RCAS already sharpens FSR. The native detail pass is for legacy TAA.
    pu[6] = T.sharpen ?? (fsr ? 0 : this.sharpen);
    pu[7] = T.ca ?? (this.lens ? 0.00042 : 0);
    pu[8] = T.flare ?? (this.lens ? 0.72 : 0); pu[9] = T.vignette ?? 0.63;
    pu[10] = fsr ? 1 : 0;
    pu[12] = this.lensWater.active ? 1 : 0;
    q.writeBuffer(this.postU, 0, pu);
    // Calibrate relative to the incident-light guide. Keep a night sky dark when no car or lamp fills the frame.
    eu[0] = T.key ?? 0.104; eu[1] = T.comp ?? -0.035;
    eu[2] = T.guideLo ?? 0.03; eu[3] = T.guideHi ?? (2.38 + 5.42 * Math.min(1, Math.max(0, (sunY + 0.12) / 0.2)));
    eu[4] = T.rateUp ?? 2.32; eu[5] = T.rateDown ?? 5.18; eu[6] = Math.min(dt, 0.25);
    eu[7] = cockpit ? 1 : 0;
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

  run(enc, target, reset = false) {
    const cur = this.flip; this.flip = 1 - this.flip;
    const pass = (pipe, view, group, clear = CLEAR_BLACK) => drawFullscreen(enc, pipe, [view], [group], pipe.label, clear);

    if (this.aa === 'fsr') this.fsr.run(enc, cur);
    else drawFullscreen(enc, this.pTaa, [this.histViews[cur], this.velHistViews[cur]], [this.gTaa[cur]], 'taa', CLEAR_BLACK);

    let src = this.aa === 'fsr' ? 0 : cur;
    if (this.motionBlur && !reset && this.gMotion) {
      pass(this.pTileX, this.tileXView, this.gTileX[cur]);
      pass(this.pTileY, this.tileView, this.gTileY);
      pass(this.pNbr, this.nbrView, this.gNbr);
      pass(this.pMotion, this.mbView, this.gMotion[cur]);
      src = 2;
    }

    // falling rain, over the upscaled image (rain.js drawPost: a history would average its streaks away)
    if (this.aa === 'fsr' && this.onAfterAA) this.onAfterAA(enc, this.srcViews[src]);

    // windscreen and visor/lens water: simulated, drawn and composited before bloom and chromatic aberration, so
    // their glints bloom
    const doLens = this.lensWater.active;
    const doGlass = this.glass.active;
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

    // Measure the resolved linear scene before the lens scatters the highlights.
    {
      const c = enc.beginComputePass({ label: 'exposure' });
      c.setPipeline(this.pMeter); c.setBindGroup(0, this.gMeter[src]); c.dispatchWorkgroups(1);
      c.end();
      const i = this._rbFree.indexOf(true);
      if (i >= 0) { enc.copyBufferToBuffer(this.expoBuf, 0, this._rb[i], 0, 16); this._rbFree[i] = false; this._rbPending = i; }
    }
    for (let i = 0; i < BLOOM_LEVELS; i++) pass(this.pDown, this.bloomViews[i], i === 0 ? this.gDown[0][src] : this.gDown[i]);
    if (this._postU[8] > 0) pass(this.pGlare, this.glareView, this.gGlare);
    pass(this.pFinal, target, this.gFinal[src]);
  }
}

export { Post };
