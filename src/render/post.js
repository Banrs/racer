// Post chain: temporal anti-aliasing, motion blur, bloom, metered exposure, and the display transform.
import { gpu, texture, fullscreenPipeline, bindGroup, drawFullscreen, sampler, shader, computePipeline, uniformBuffer, storageBuffer } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_VIEW_RAY, WGSL_TEMPORAL, HDR_FORMAT } from './common.js';
import { saturate } from '../core/math.js';
import { Windscreen, LensWater, WGSL_GLASS } from './windscreen.js';
import { Fsr3 } from './fsr3.js';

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
struct ExpoState { e: f32, avg: f32, goal: f32, ev: f32 }
@group(0) @binding(7) var<storage, read> expo: ExpoState;
// The resolve works on tone-mapped values, so a few bright samples cannot outweigh the rest of the neighbourhood. It
// maps with the metered exposure of the previous frame, the image as it will be shown, not the incident-light guide,
// which can sit several stops away from it at night or under a dark sky. (Both are absolute; the frame and the
// history are pre-exposed, common.js hdr3, so the exposure that shows them is the metered one over the pre-exposure.)
fn expoT() -> f32 { return select(view.sunColor.w, expo.e, expo.e > 0.0) / view.preExp.x; }
// a tap of the history, which last frame pre-exposed by its own exposure: brought to this frame's before mapping, so
// a changing exposure does not read as a changing image
fn histTap(uv: vec2f) -> vec3f { return tm(baseOf(textureSampleLevel(histTex, lin, uv, 0.0).rgb * view.preExp.z)); }
fn tm(c: vec3f) -> vec3f { let e = c * expoT(); return e / (1.0 + luma(e)); }
fn itm(c: vec3f) -> vec3f {
  let e = max(c, vec3f(0.0));
  return e / max(1.0 - min(luma(e), 0.995), 5e-3) / expoT();
}
// The tone-mapped resolve holds light up to 200 times white (where its inverse stops), and averaging in that space
// would make the energy of a light far above it swing with every jitter step: the mean of values near 1 depends on how
// near. The light above the knee goes around it, resolved linearly with the same weights: a linear running mean
// conserves the energy of a source smaller than a pixel as the jitter samples it (the property Karis' tone-mapped
// weights give up to stop fireflies, "High Quality Temporal Supersampling", SIGGRAPH 2014), and what lies so far
// above white shows as white whatever its value; only its glare, ghosts and bloom, which spread its energy, see it.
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
  var xf = vec3f(0.0); var xmax = vec3f(0.0);         // the light above the knee (baseOf)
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
  // the light above the knee: last frame's, blended linearly with the same weight. Where this neighbourhood holds less
  // (a light that has moved on), it fades by a quarter a frame rather than at once: a light smaller than a pixel is
  // missed by some jitter positions and must not blink out with them.
  let hl = hs.rgb * view.preExp.z;
  let xp = hl - baseOf(hl);
  let xh = min(xp, max(2.0 * xmax, 0.75 * xp));
  let xo = mix(xh, xf / max(wf, 1e-6), alpha);
  var o: TaaOut;
  o.color = vec4f(hdr3(itm(max(outc, vec3f(0.0))) + max(xo, vec3f(0.0))), H + wc);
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
@group(0) @binding(7) var ssrTex: texture_2d<f32>;
${WGSL_MB}
fn cone(d: f32, l: f32) -> f32 { return sat(1.0 - d / l); }
// The motion vectors are the visible surface's, but a mirror-like surface shows light that moves with whatever it
// reflects: the car's image on a wet road travels with the car, not with the road streaming under it, so blurring it
// along the road's vectors drags the dark underside of every car down the screen as a smeared box. The specular part
// of a pixel has its own motion, that of the reflected path (Zimmer et al., "Path-space Motion Estimation and
// Decomposition for Robust Animation Filtering", EGSR 2015). Lacking it here, where the reflections (ssr.js) flag a
// reflection of something moving (alpha + 2, its confidence in the rest) the blur is cut: such a pixel neither
// streaks along the road's vector nor is spread over its neighbours, as an object in front that stands still would.
fn reflMoving(p: vec2i) -> f32 {
  let d = vec2i(textureDimensions(ssrTex));
  let a = textureLoad(ssrTex, min(vec2i(vec2f(p) * vec2f(d) * view.outSize.zw), d - 1), 0).a;
  return select(0.0, sat(a - 2.0), a >= 1.5);
}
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
  let mX = reflMoving(pix);
  let vX = capLen(textureLoad(velTex, pix, 0).xy * s, mb.cap) * (1.0 - mX);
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
      let mY = reflMoving(qi);
      let vY = capLen(textureLoad(velTex, qi, 0).xy * s, mb.cap) * (1.0 - mY);
      let lenY = max(length(vY), 0.5);
      let zY = linZ(qi);
      let ext = 0.025 * min(zX, zY) + 0.04;
      // (a still reflection counts as in front of the streaming surface around it, and that surface as behind it)
      let fg = sat(1.0 - (zY - zX) / ext) * (1.0 - mX * (1.0 - mY));           // Y in front of (or level with) X
      let bg = sat(1.0 - (zX - zY) / ext) * (1.0 - mY * (1.0 - mX));           // Y behind X
      let a = fg * cone(dist, lenY) + bg * cone(dist, lenX) + 2.0 * cyl(dist, lenY) * cyl(dist, lenX);
      sum += textureSampleLevel(src, lin, q / size, 0.0).rgb * a; wsum += a;
    }
  }
  // soft start: fade the reconstruction in over the first pixel of motion
  return vec4f(mix(c0, sum / wsum, sat(lenN - 0.5)), 1.0);
}`;

// bloom passes: prm.texel = source texel size; first = down: Karis average (first step), up: blend weight;
// pad = down: the exposure (firefly filter)
const WGSL_BLOOM_IO = /* wgsl */`
struct P { texel: vec2f, first: f32, pad: f32 }
@group(0) @binding(0) var<uniform> prm: P;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var lin: sampler;
fn s(uv: vec2f, o: vec2f) -> vec3f { return textureSampleLevel(src, lin, uv + o * prm.texel, 0.0).rgb; }`;
const BLOOM_DOWN_FS = /* wgsl */`
${WGSL_COMMON}
${WGSL_BLOOM_IO}
// (Karis' weight 1 / (1 + luma) on the exposed image took ~99.9% of the light of a floodlight head, about 2000 times
// white, out of the bloom, so the brightest sources glowed least. The frame comes from TAA, which has already
// averaged the flickering single-pixel highlights this weight exists for, and a lens scatters a fixed share of all
// the light it passes (veiling glare, ISO 9358), so the weight only starts to bite far above any steady source. With
// the frame pre-exposed (common.js hdr3) the steady sources reach far higher: the sun's disc is some 1e4 to 1e5 times
// white, and the knee sits above even that, at the most a pre-exposed pixel can hold.)
const KARIS_KNEE = 5.0e5;
fn kw(c: vec3f) -> f32 { return 1.0 / (1.0 + luma(c) * prm.pad / KARIS_KNEE); }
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
${WGSL_BLOOM_IO}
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
  clampG: vec4f,      // x, y = exposure bounds relative to the guide, z = 1 / the frame's pre-exposure (common.js hdr3), w = bloom mix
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
// The meter reads the image as it reaches the sensor, veiling glare included: a camera meters through its lens, so the
// light a bright source scatters over the frame counts toward the exposure (Ray, "Applied Photographic Optics", 3rd
// ed. 2002, on TTL metering and flare). Metered without it, a floodlight in a dark frame, its glare now carrying its
// full energy (pre-exposure), washed the picture out while the meter held the exposure for the dark track.
// src: the resolved frame (display resolution), metered at a quarter of it as 4 x 4 box means; veil: the bloom.
@compute @workgroup_size(16, 16) fn hist(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li < ${EXPO_BINS}u) { atomicStore(&local[li], 0u); }
  workgroupBarrier();
  let fd = vec2f(textureDimensions(src));
  let dims = max(vec2u(textureDimensions(src)) / 4u, vec2u(1u));
  if (gid.x < dims.x && gid.y < dims.y) {
    let uv = (vec2f(gid.xy) + 0.5) / vec2f(dims);
    var f = vec3f(0.0);
    for (var k = 0; k < 4; k++) { f += textureSampleLevel(src, lin, uv + (vec2f(f32(k & 1), f32(k >> 1)) * 2.0 - 1.0) / fd, 0.0).rgb; }
    // (in nits: the frame is pre-exposed)
    let c = mix(f * 0.25, textureSampleLevel(veil, lin, uv, 0.0).rgb, eu.clampG.w) * eu.clampG.z;
    let l = dot(c, vec3f(0.2126, 0.7152, 0.0722));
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

const POST_U = /* wgsl */`
struct PostU {
  curve: vec4f,       // Lottes a, d, b, c
  look: vec4f,        // x = peak (display-linear), y = saturation, z = purkinje strength, w = bloom mix
  wb: vec4f,          // white balance gains (rgb), w = vignette
  lo: vec4f,          // shadow tint (rgb, multiplicative), w = grain
  hi: vec4f,          // highlight tint (rgb), w = sharpen
  lens: vec4f,        // x = ghost reflectance, y = chromatic aberration (display px at the corners), z = ghost threshold, w = 1: no sharpening (FSR's RCAS did it)
  sun: vec4f,         // xy = the sun's position on screen (uv), z = 1 when it is in front of the camera and in frame, w = the ghosts' blend this frame
  drops: vec4f,       // rain on the lens: x = how wet the glass is (0..1), y = the air driving it back (0..1); z = 1: water on the windscreen
}
`;

// The rain on a camera's port or an open car's visor (windscreen.js LensWater simulates it), drawn at about 270 rows
// (the drops are out of focus: their edges are softened by the pupil's width, so a finer grid would show nothing
// more), and blended in by the final pass with one filtered tap (premultiplied: rgb = the light the drops pass, a = how
// much of the pixel's light goes through a drop).
// The drops sit on the glass a few centimetres in front of a lens focused far away (U.misc.y: 2 cm before a camera, 3
// cm before the eye on a visor), so none is seen sharp: the bundle of parallel rays that makes one pixel crosses the
// glass as a disc the size of the entrance pupil, each ray at its own point. The pixel is the mean of what those rays
// bring, and since they are parallel (the pixel's direction), what each brings depends only on where it crosses the
// glass: the image through the glass as a pinhole camera there would see it, averaged over the pupil's disc. So the
// drops are drawn in two steps, exactly: DROPS_FS traces one ray per pixel through the drop it meets (a refracting cap
// with a body, as on the windscreen: WGSL_WATER_CORE wcCap), which shows the scene shrunk and turned over (the bright
// sky in its lower half, the road in its upper) and dark in a ring where its face is steeper than the critical angle
// and sends the ray back into the housing; then DROPS_BLUR_FS spreads that image over the pupil's disc. (Taking a
// dozen rays over the pupil in one pass instead drew every drop as a rosette of a dozen offset copies of its rim.)
const DROPS_FS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${POST_U}
${WGSL_GLASS}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> pu: PostU;
@group(0) @binding(2) var fineTex: texture_2d<f32>;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var<uniform> U: GlassU;
@group(0) @binding(5) var<storage, read> water: array<f32>;
@group(0) @binding(6) var coarseTex: texture_2d<f32>;
@group(0) @binding(7) var<storage, read> airD: array<vec4f>;
// the scene blurred over about a radians, between the two levels of the down chain
fn sceneAt(uv: vec2f, a: f32) -> vec3f {
  let rf = f32(textureDimensions(fineTex).y); let rc = f32(textureDimensions(coarseTex).y);
  let rows = 2.0 * view.misc.y / max(a, 1e-4);
  let w = sat(log2(rf / rows) / log2(rf / rc));
  return mix(textureSampleLevel(fineTex, lin, uv, 0.0).rgb, textureSampleLevel(coarseTex, lin, uv, 0.0).rgb, w);
}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  if (pu.drops.x <= 0.0) { return vec4f(0.0); }
  let asp = view.outSize.x * view.outSize.w;
  let Hg = U.dom.y;                                      // the frame's height on the glass (m)
  // this pixel's point of the glass (m from the grid's corner), and its ray (camera frame: x right, y up, z out)
  let p = vec2f(((in.uv.x - 0.5) * asp) * Hg + 0.5 * U.grid.x * U.grid.z, (1.0 - in.uv.y) * Hg);
  let ndc = uvToNdc(in.uv);
  let r = normalize(vec3f(ndc.x * view.misc.x, ndc.y * view.misc.y, 1.0));
  let g0 = vec2i(floor(p / U.grid.zw));
  // the highest cap over this point (a running drop drawn out along its way, as on the windscreen: wcStretch)
  var bestH = 0.0; var best = vec4f(0.0); var bex = vec4f(0.0);
  for (var dj = -6; dj <= 6; dj++) {
    for (var di = -6; di <= 6; di++) {
      let q = g0 + vec2i(di, dj);
      if (!inGrid(q)) { continue; }
      let j = idx(q);
      let m = water[j];
      if (m < MIN_VIS) { continue; }
      let rr = radiusOf(m);
      let cp = cellPos(q, j);
      let d0 = p - cp;
      if (dot(d0, d0) > sq(rr * 1.7)) { continue; }
      let F = dropForce(m, rr, airD[j]);
      let ex = vec4f(normalize(F + vec2f(0.0, -1e-12)), wcStretch(runSpeed(F, rr)));
      let d = vec2f(dot(d0, ex.xy) / ex.z, dot(d0, vec2f(-ex.y, ex.x)) / ex.w);
      // (the bigger drops a little out of round)
      let hj = jit(j + 7u); let an = atan2(d.y, d.x);
      let re = rr * (1.0 + smoothstep(0.8e-3, 2.0e-3, rr) * (0.09 * sin(3.0 * an + 6.3 * hj.x) + 0.05 * sin(5.0 * an + 6.3 * hj.y)));
      let dl = length(d);
      if (dl >= re) { continue; }
      let Rs = re / SIN_C;
      let hh = sqrt(Rs * Rs - dl * dl) - Rs * COS_C;
      if (hh > bestH) { bestH = hh; best = vec4f(d0, re, rr); bex = ex; }
    }
  }
  if (bestH <= 0.0) { return vec4f(0.0); }
  let E1 = bex.xy; let E2 = vec2f(-bex.y, bex.x);
  let Rs = best.z / SIN_C;
  // into the water at the glass (a parallel-sided pane does not turn the ray), through the cap and out
  let rw = refract(r, vec3f(0.0, 0.0, -1.0), 1.0 / 1.333);
  let o = wcCap(vec3f(dot(best.xy, E1), dot(best.xy, E2), 0.0), vec3f(dot(rw.xy, E1), dot(rw.xy, E2), rw.z), Rs, COS_C, bex.zw);
  // (a ray sent back through the glass ends in the housing's black interior)
  if (o.w <= 0.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let oc = vec3f(E1 * o.x + E2 * o.y, o.z);
  // The scene that way: in the frame, or past its edge the frame's edge that way (blurred the more the further out),
  // blurred over the directions a pixel's footprint on the glass spans through the drop's focal length (about 3 Rs):
  // a floodlight or a tail lamp in a drop's field shows in it as a small turned-over spot.
  let foot = 2.0 * Hg / f32(textureDimensions(fineTex).y);
  let uo = vec2f(0.5 + 0.5 * oc.x / (max(oc.z, 0.05) * view.misc.x), 0.5 - 0.5 * oc.y / (max(oc.z, 0.05) * view.misc.y));
  let past = length(max(abs(uo - 0.5) - 0.5, vec2f(0.0)));
  let s = sceneAt(clamp(uo, vec2f(0.0), vec2f(1.0)), max(foot / (3.0 * Rs), past * 2.0 * view.misc.y));
  return vec4f(s * (o.w * (1.0 - wcFresnel(r.z))), 1.0);
}`;
// The spread over the entrance pupil's disc (see above): a Gaussian of the disc's variance (radius R: sigma = R / 2),
// in two passes, across then down. The pupil: a compact onboard camera's lens, 3 mm at f/2.8, about 1.1 mm across (the
// 1/2.3-inch sensor cameras used on board race cars and on chase rigs); the eye's, about 3 mm in the dim light of
// rain, for a visor.
const DROPS_BLUR_FS = /* wgsl */`
const PI = 3.14159265358979;
${WGSL_GLASS}
@group(0) @binding(0) var srcT: texture_2d<f32>;
@group(0) @binding(1) var<uniform> U: GlassU;
fn blur(pos: vec2f, dir: vec2i) -> vec4f {
  let sz = vec2i(textureDimensions(srcT));
  let pupil = select(0.55e-3, 1.5e-3, U.misc.y > 0.025);
  let R = pupil / U.dom.y * f32(sz.y);
  let sig = max(0.5 * R, 0.5); let n = i32(ceil(2.0 * sig));
  var acc = vec4f(0.0); var ws = 0.0;
  for (var k = -n; k <= n; k++) {
    let w = exp(-0.5 * sq(f32(k) / sig));
    acc += w * textureLoad(srcT, clamp(vec2i(pos) + dir * k, vec2i(0), sz - 1), 0); ws += w;
  }
  return acc / ws;
}
fn sq(x: f32) -> f32 { return x * x; }
@fragment fn fs_h(in: FsOut) -> @location(0) vec4f { return blur(in.pos.xy, vec2i(1, 0)); }
@fragment fn fs_v(in: FsOut) -> @location(0) vec4f { return blur(in.pos.xy, vec2i(0, 1)); }`;

// The scene the water on a pane shows (the windscreen's drops, a camera port's): the resolved frame averaged down to
// about 270 rows, and that to about 34, as plain means of the light. (The bloom chain's first level weighs a bright
// texel by 1 / (1 + its luminance) to keep fireflies out of the glow, which takes a floodlight or a lamp down a
// hundredfold: a drop, which gathers the light of a wide cone, then never showed the lights in its field. A drop on
// the glass is a lens that spreads a floodlight over its whole disc, so that at night it glows where a light is behind
// it; that needs the light's energy kept.) Each output texel is the mean of its footprint, n x n bilinear taps each
// the mean of 2 x 2 texels.
const WATER_DOWN_FS = /* wgsl */`
@group(0) @binding(0) var srcT: texture_2d<f32>;
@group(0) @binding(1) var lin: sampler;
@group(0) @binding(2) var<uniform> P: vec4f;    // xy = 1 / this level's size, z = taps across a texel's footprint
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

// ---- lens ghosts for every bright source --------------------------------------------------------------------------
// Light reflected twice inside the lens (off one surface back, then off another forward) reaches the sensor as a ghost:
// an out-of-focus image of the aperture, on the line from the source through the image centre, at a fixed scale of the
// source's distance from the centre (Hullin et al., "Physically-Based Real-Time Lens Flare Rendering", SIGGRAPH 2011).
// Each ghost carries the product of two surface reflectances, about 1e-4 of the source's light for multi-coated
// glass, so only sources far brighter than the scene (the sun, floodlights, headlamps head-on) show them. Drawn at
// about 135 rows from the down chain (the image-based method of Chapman's "pseudo lens flare", 2013): for each ghost,
// the source image is gathered over the aperture disc and scaled through the centre, its light spread over the
// ghost's area. The sun's disc among them: the pre-exposed frame (common.js hdr3) holds its full radiance, so its
// ghosts come from the image like any other source's.
const GHOST_FS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_EXPO_U}
${POST_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> pu: PostU;
@group(0) @binding(2) var src: texture_2d<f32>;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var<storage, read> expo: ExpoState;
// per ghost: x = scale through the image centre (negative: turned over), y = radius of the aperture image (frame
// heights; at most 0.08 |x|, the widest disc the gather below covers without gaps), z = relative reflectance
const GS = array<vec3f, 6>(vec3f(0.58, 0.018, 1.0), vec3f(0.22, 0.017, 0.6), vec3f(-0.22, 0.017, 0.8),
                           vec3f(-0.48, 0.038, 0.5), vec3f(-0.9, 0.06, 0.4), vec3f(-1.35, 0.1, 0.25));
// the tint each ghost's coatings leave (anti-reflection layers reflect the ends of the spectrum most)
const GC = array<vec3f, 6>(vec3f(1.0, 0.86, 0.7), vec3f(0.82, 0.9, 1.0), vec3f(0.94, 1.0, 0.88),
                           vec3f(1.0, 0.84, 0.88), vec3f(0.84, 0.9, 1.0), vec3f(1.0, 0.93, 0.82));
// the part of the light above the threshold (display-relative), fading out over the frame's outermost 3 per cent
fn bright(uv: vec2f, e: f32) -> vec3f {
  let c = textureSampleLevel(src, lin, uv, 0.0).rgb;
  let l = luma(c) * e;
  let edge = sat(min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)) / 0.03);
  return c * (max(l - pu.lens.z, 0.0) / max(l, 1e-6) * edge);
}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let e = max(expo.e, 1e-12) / view.preExp.x;
  let asp = view.outSize.x * view.outSize.w;
  let rows = f32(textureDimensions(src).y);
  var acc = vec3f(0.0);
  for (var i = 0; i < 6; i++) {
    let s = GS[i].x;
    let rs = GS[i].y / abs(s);                 // the aperture disc in the source image
    let p0 = 0.5 + (in.uv - 0.5) / s;          // the source point whose ghost lands here
    // A floodlight or the sun is a texel or two of this level, and a ghost pixel sees it only where one of the taps
    // falls within the bilinear footprint of that texel: with too few taps over a disc of R texels the ghost was a
    // pattern of separate dots, one per tap, which crawled as the source moved by a fraction of a texel. So the taps
    // are as many as the disc has texels (one per texel, about a texel apart: the footprints overlap), from 16 for
    // the smallest disc to 96 for the widest; the ghost's edge stays as sharp as the level allows.
    let R = rs * rows;
    let n = u32(clamp(ceil(3.4 * R * R), 16.0, 96.0));
    let nf = f32(n);
    var g = vec3f(0.0);
    for (var k = 0u; k < n; k++) {
      let r = sqrt((f32(k) + 0.5) / nf) * rs; let a = f32(k) * 2.39996;
      g += bright(p0 + vec2f(cos(a) * r / asp, sin(a) * r), e);
    }
    // the mean over the disc, its light spread over the ghost's area (|s|^2 times the source's)
    acc += GC[i] * (g / nf) * (GS[i].z / (s * s));
  }
  // Blended into the last frames' ghosts over about 20 ms (pu.sun.w): a floodlight or the sun is a texel or two of
  // the down chain, whose energy there changes as it moves across the texel grid (the firefly filter of the first
  // level weighs a bright texel by 1 / (1 + its luminance), so a source spread over two texels counts nearly twice);
  // drawn after the anti-aliasing, the ghosts would flicker with it from frame to frame.
  return vec4f(acc * pu.lens.x, pu.sun.w);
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
${POST_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var scene: texture_2d<f32>;
@group(0) @binding(2) var bloom: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> expo: ExpoState;
@group(0) @binding(4) var lin: sampler;
@group(0) @binding(5) var<uniform> pu: PostU;
@group(0) @binding(6) var dropTex: texture_2d<f32>;
@group(0) @binding(7) var ghostTex: texture_2d<f32>;
@group(0) @binding(8) var glassTex: texture_2d<f32>;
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
// HDR output (paper white = 1, the display's peak = pu.look.x). The per-channel curve at a peak of 4 to 10 times white
// turned hues as a light neared it (a sodium flood 20 degrees toward yellow) and drove the strongest channel of a
// saturated light past the peak, where the display clips it. Here, as in Fry's HDR pipeline for Frostbite ("High
// Dynamic Range Color Grading and Display in Frostbite", GDC 2017), the curve maps luminance and the colour keeps its
// hue; highlights lose their saturation over the top half of the range toward the peak, as a display that cannot show
// a saturated colour at its peak must, and what still reaches past the peak is pulled toward white at constant
// luminance (the gamut reduction of ITU-R BT.2390, section 5.4, toward the achromatic axis). The curve is the SDR
// one's Lottes form with its white at the peak (update()), so mid grey and the tones around it sit as in SDR. The
// output stays within the sRGB primaries the scene is lit in: a value outside them would be an artefact of the
// mapping, not a colour of the scene.
fn displayTransformHDR(c0: vec3f) -> vec3f {
  let peak = pu.look.x;
  let ci = max(c0, vec3f(0.0));
  let Yi = max(luma(ci), 1e-9);
  let Yo = curve(vec3f(Yi)).x * peak;
  var c = mix(ci * (Yo / Yi), vec3f(Yo), smoothstep(0.5 * peak, peak, Yo));
  // the grade, as in SDR over paper-white units
  let l = luma(c);
  c = max(vec3f(l) + pu.look.y * (c - vec3f(l)), vec3f(0.0));
  c *= mix(pu.lo.rgb, pu.hi.rgb, smoothstep(0.02, 0.6, l));
  let Y = luma(c); let mx = max(c.r, max(c.g, c.b));
  if (mx > peak && Y < peak) { c = vec3f(Y) + (c - vec3f(Y)) * ((peak - Y) / (mx - Y)); }
  return min(c, vec3f(peak));
}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let uv = in.uv;
  let e = expo.e / view.preExp.x;            // (the frame is pre-exposed: common.js hdr3)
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
  // high-contrast silhouettes (ridges against the sky) get no halo; a little stronger when upscaling. (Not after FSR,
  // pu.lens.w: its RCAS pass has sharpened the frame already, and a second sharpening would ring.)
  if (pu.lens.w < 0.5) {
    let n = textureSampleLevel(scene, lin, uv + vec2f(0.0, -st.y), 0.0).rgb; let s = textureSampleLevel(scene, lin, uv + vec2f(0.0, st.y), 0.0).rgb;
    let w = textureSampleLevel(scene, lin, uv + vec2f(-st.x, 0.0), 0.0).rgb; let ea = textureSampleLevel(scene, lin, uv + vec2f(st.x, 0.0), 0.0).rgb;
    // (in a perceptual domain, so dark and bright edges sharpen alike)
    let lc = sqrt(luma(c) * e); let ln = sqrt(luma(n) * e); let ls = sqrt(luma(s) * e); let lw = sqrt(luma(w) * e); let le = sqrt(luma(ea) * e);
    let lmin = min(lc, min(min(ln, ls), min(lw, le))); let lmax = max(lc, max(max(ln, ls), max(lw, le)));
    let amp = sqrt(sat(min(lmin, 2.0 - lmax) / max(lmax, 1e-5)));
    let k = -amp * min(pu.hi.w + 0.1 * sat((1.0 - view.misc2.w) / 0.4), 0.20);
    let lsharp = clamp((lc + (ln + ls + lw + le) * k) / (1.0 + 4.0 * k), lmin, lmax);
    c *= (lsharp * lsharp) / max(lc * lc, 1e-9);
  }
  if (pu.drops.x > 0.0) {
    // rain on the lens: the share of the bundle a drop covers is replaced by the light the drop passes
    let ld = textureSampleLevel(dropTex, lin, uv, 0.0);
    c = c * (1.0 - ld.a) + ld.rgb;
  }
  if (pu.drops.z > 0.0) {
    // the water on the windscreen of a closed cockpit (windscreen.js), premultiplied the same way
    let gw = textureSampleLevel(glassTex, lin, uv, 0.0);
    c = c * (1.0 - gw.a) + gw.rgb;
  }
  // bloom: energy-conserving mix toward the wide, soft blur of the frame
  c = mix(c, textureSampleLevel(bloom, lin, uv, 0.0).rgb, pu.look.w);
  // lens ghosts of the bright sources (GHOST_FS)
  if (pu.lens.x > 0.0) { c += textureSampleLevel(ghostTex, lin, uv, 0.0).rgb; }
  // night vision: very dim light loses its colour and drifts blue (rod vision), lamp-lit surfaces keep theirs
  // (the thresholds are in nits)
  let L = luma(c);
  let rod = pu.look.z * (1.0 - smoothstep(0.03, 1.2, L / view.preExp.x));
  c = mix(c, vec3f(L) * vec3f(0.78, 0.94, 1.32), rod);
  c *= pu.wb.rgb * e;
  // vignette: natural illumination fall-off with the field angle, the cos^4 law (Kingslake, "Optical System Design",
  // 1983) written as 1 / (1 + tan^2)^2, of which a real lens keeps a share (pu.wb.w; pupil aberration and the
  // retrofocus layout of a wide zoom open the pupil off axis): the wider the field, the more the corners fall off
  let tv = (uv - 0.5) * 2.0 * view.misc.xy;
  c *= 1.0 / sq(1.0 + dot(tv, tv) * pu.wb.w);
  var o = ${hdr ? 'displayTransformHDR' : 'displayTransform'}(c);
  // film grain, luminance only, strongest in the mid tones
  let g = hash21(in.pos.xy + vec2f(view.camUp.w * 7.3, view.camUp.w * 3.1)) - 0.5;
  let lo = luma(o);
  o *= 1.0 + g * pu.lo.w * (1.0 - smoothstep(0.3, 1.0, lo));
  ${hdr ? `// extended-range output for an HDR canvas (1 = the system's SDR white). The canvas's colour space is 'srgb', the
  // encoded space (WebGPU's predefined colour spaces carry their transfer function; 'srgb-linear' is the linear one),
  // so the light is encoded with the sRGB curve, which extends past 1 unchanged (extended sRGB, IEC 61966-2-1 as
  // used by the browser's float16 canvases). Written linear, the browser decoded it once more: mid grey 0.18 showed
  // as 0.023 and everything above SDR white blew out.
  return vec4f(srgbEncode(max(o, vec3f(0.0))), 1.0);` : `// sRGB encode, then dither before 8-bit quantisation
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
  // (the low sun's light is already warm in the scene: a daylight-balanced camera adds nothing to it, and warming it
  // again here turned golden hour sepia; the grade keeps only a hint)
  { y: 0.01, comp: -0.45, wb: [1.01, 1.0, 0.98], lo: [0.96, 0.99, 1.06], hi: [1.04, 1.0, 0.95], sat: 1.05, rod: 0.0, contrast: 1.45 },
  { y: 0.10, comp: -0.25, wb: [1.03, 1.0, 0.96], lo: [0.99, 1.0, 1.01], hi: [1.03, 1.0, 0.96], sat: 1.05, rod: 0.0, contrast: 1.45 },
  { y: 0.25, comp: -0.15, wb: [1.02, 1.0, 0.97], lo: [0.99, 1.0, 1.01], hi: [1.02, 1.0, 0.97], sat: 1.04, rod: 0.0, contrast: 1.42 },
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

// Configures a canvas context for extended-range float output; whether the browser kept the extended tone mapping.
function configureExtended(ctx) {
  ctx.configure({ device: gpu.device, format: 'rgba16float', colorSpace: 'srgb', toneMapping: { mode: 'extended' }, alphaMode: 'opaque' });
  return ctx.getConfiguration?.()?.toneMapping?.mode === 'extended';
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
    this.glass = new Windscreen();
    this.lensWater = new LensWater();
    // anti-aliasing: AMD FSR 3.1 in Native AA mode (fsr3.js; it upscales too when the render scale drops below 1), or
    // the legacy TAA above ('fsr' | 'taa')
    this.fsr = new Fsr3();
    this.aa = 'fsr';
    [this.pDrops, this.pGhost, this.pWDown, this.pDropsH, this.pDropsV] = await Promise.all([
      fullscreenPipeline('lens-drops', DROPS_FS, [{ format: 'rgba16float' }]),
      fullscreenPipeline('lens-ghosts', GHOST_FS, [{ format: HDR_FORMAT, blend: { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'zero' } } }]),
      fullscreenPipeline('water-down', WATER_DOWN_FS, [{ format: HDR_FORMAT }]),
      fullscreenPipeline('lens-drops-h', DROPS_BLUR_FS, [{ format: 'rgba16float' }], 'fs_h'),
      fullscreenPipeline('lens-drops-v', DROPS_BLUR_FS, [{ format: 'rgba16float' }], 'fs_v'),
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
    // a ring of buffers reading the metered exposure back (collect) and the pre-exposure the renderer sets each frame
    this._rb = [0, 1, 2].map(() => d.createBuffer({ label: 'expo-read', size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
    this._rbFree = [true, true, true]; this._rbPending = -1;
    this.meteredE = 0; this.preExp = 1;
    this.postU = uniformBuffer('post-u', 128);
    this.gAvg = d.createBindGroup({ layout: this.pAvg.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.expoU } }, { binding: 2, resource: { buffer: this.binBuf } }, { binding: 3, resource: { buffer: this.expoBuf } }] });
    this.hdrOut = false; this.peak = 1;
    this.pFinalSDR = this.pFinal;
    // overrides of the grade and meter parameters by name (see update(); for live tuning from the console)
    this.tweak = {};
    this.prmBufs = [];
    for (let i = 0; i < BLOOM_LEVELS * 2 - 1; i++) this.prmBufs.push(uniformBuffer('bloom-prm', 16));
    this.mbUbo = uniformBuffer('mb-u', 16);
    this._postU = new Float32Array(32);
    this.sunUV = [0.5, 0.5, 0];
    this._expoU = new Float32Array(16);
    this._karisU = new Float32Array(1);
    this.motionBlur = true;
    this.lens = true;             // flare ghosts and chromatic aberration (off on Low)
    this.flip = 0;
    this.textures = [];
  }

  // viewUbo: main view uniform; inputs are texture views at render resolution
  // w, h: display resolution (TAA reconstructs to it; everything after runs there); rw, rh: render resolution;
  // maskView: the transparents' reactive (r) and transparency & composition (g) masks, for FSR
  resize(w, h, viewUbo, hdrView, velView, depthView, rw = w, rh = h, maskView = null) {
    const d = gpu.device, lin = sampler('linear');
    this.outH = h;
    for (const t of this.textures) t.destroy();
    this.textures = [];
    const mk = (label, ww, hh, format = HDR_FORMAT) => { const t = texture(label, format, ww, hh); this.textures.push(t); return t; };
    const mkv = (label, ww, hh) => mk(label, ww, hh, VEL_FORMAT);
    this.hist = [mk('taa0', w, h), mk('taa1', w, h)];
    this.histViews = this.hist.map((t) => t.createView());
    // dilated velocity of each resolved frame (disocclusion test next frame, motion blur this frame)
    this.velHist = [mkv('taavel0', w, h), mkv('taavel1', w, h)];
    this.velHistViews = this.velHist.map((t) => t.createView());
    this.mb = mk('motion', w, h); this.mbView = this.mb.createView();
    // what the bloom and the final pass read: the resolved frame (either TAA history) or its motion-blurred copy
    this.srcViews = [...this.histViews, this.mbView];
    // motion blur tiles: K pixels square, K = the largest blur radius (so a moving object is at most one tile away)
    const K = Math.max(8, Math.round(24 * h / 1080));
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
    // (the lens drops at about 270 rows: the pupil's disc they are spread over is some 7 of those rows across, so a finer
    // grid would show nothing more)
    const ds = Math.max(1, Math.round(h / 270));
    this.drops = mk('lens-drops', Math.ceil(w / ds), Math.ceil(h / ds), 'rgba16float'); this.dropsView = this.drops.createView();
    // (the drops as a pinhole would see them, and spread across: DROPS_BLUR_FS spreads them over the pupil into drops)
    this.dropsA = mk('lens-drops-sharp', Math.ceil(w / ds), Math.ceil(h / ds), 'rgba16float'); this.dropsAView = this.dropsA.createView();
    this.dropsB = mk('lens-drops-h', Math.ceil(w / ds), Math.ceil(h / ds), 'rgba16float'); this.dropsBView = this.dropsB.createView();
    // levels of the down chain (read before the up passes blend the wider levels in) by their height in rows
    const level = (rows) => Math.min(BLOOM_LEVELS - 1, Math.max(0, Math.round(Math.log2(h / rows)) - 1));
    // the scene the water on the panes shows (WATER_DOWN_FS): about 270 rows (k display pixels a texel), and 8 times
    // coarser
    // coarser
    const kA = Math.max(1, Math.round(h / 270)), aw = Math.ceil(w / kA), ah = Math.ceil(h / kA), cw = Math.ceil(aw / 8), ch = Math.ceil(ah / 8);
    this.wA = mk('water-scene-a', aw, ah); this.wAView = this.wA.createView();
    this.wC = mk('water-scene-c', cw, ch); this.wCView = this.wC.createView();
    if (!this.wdU) this.wdU = [uniformBuffer('water-down-a', 16), uniformBuffer('water-down-c', 16)];
    d.queue.writeBuffer(this.wdU[0], 0, new Float32Array([1 / aw, 1 / ah, Math.ceil(kA / 2), 0]));
    d.queue.writeBuffer(this.wdU[1], 0, new Float32Array([1 / cw, 1 / ch, 4, 0]));
    this.gWDownA = this.srcViews.map((v) => bindGroup(this.pWDown, 0, [v, lin, this.wdU[0]]));
    this.gWDownC = bindGroup(this.pWDown, 0, [this.wAView, lin, this.wdU[1]]);
    // the rain on a camera's port (windscreen.js LensWater; DROPS_FS): the scene a drop shows, blurred over the cone
    // a pixel's footprint spans through it, between those two levels (as the windscreen's)
    this.gDrops = bindGroup(this.pDrops, 0, [viewUbo, this.postU, this.wAView, lin, this.lensWater.U, this.lensWater.mass[0], this.wCView, this.lensWater.air]);
    this.gDropsH = bindGroup(this.pDropsH, 0, [this.dropsAView, this.lensWater.U]);
    this.gDropsV = bindGroup(this.pDropsV, 0, [this.dropsBView, this.lensWater.U]);
    // the water on a closed car's windscreen (windscreen.js): the scene a drop shows, blurred over the cone its share
    // of the pupil spans, between the same two levels
    this.glass.resize(w, h, viewUbo, depthView, this.wAView, this.wCView);
    // the ghosts are drawn at about 135 rows from the level at about 67 (a blur of about 1/50 of the frame height)
    const gl = level(135);
    this.ghosts = mk('lens-ghosts', this.bloom[gl].width, this.bloom[gl].height); this.ghostsView = this.ghosts.createView();
    this.gGhost = bindGroup(this.pGhost, 0, [viewUbo, this.postU, this.bloomViews[level(67)], lin, this.expoBuf]);
    this.gTaa = [0, 1].map((i) => bindGroup(this.pTaa, 0, [viewUbo, hdrView, this.histViews[1 - i], velView, depthView, lin, this.velHistViews[1 - i], this.expoBuf]));
    // FSR resolves into the same frames (the RCAS output) and motion (the dilated vectors) the TAA writes
    this.fsr.resize(rw, rh, w, h, { viewUbo, color: hdrView, velocity: velView, depth: depthView, masks: maskView, expoBuf: this.expoBuf, out: this.histViews, vel: this.velHistViews });
    this.gTileX = [0, 1].map((i) => bindGroup(this.pTileX, 0, [viewUbo, this.mbUbo, this.velHistViews[i]]));
    this.gTileY = bindGroup(this.pTileY, 0, [this.mbUbo, this.tileXView]);
    this.gNbr = bindGroup(this.pNbr, 0, [this.tileView]);
    this._mbArgs = [viewUbo, depthView, lin];
    this.setReflections(this._reflView);
    // bloom chain: down from the resolved frame, then back up blending each level into the next finer one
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
      // radius grows with depth in the chain; alpha is how much of the wider level is blended in
      // (a wide, soft kernel: the coarse levels carry most of the weight, so bright light spreads as a gentle veil)
      q.writeBuffer(this.prmBufs[BLOOM_LEVELS + i - 1], 0, new Float32Array([1 / sw, 1 / sh, 0.7, 0]));
      this.gUp[i] = bindGroup(this.pUp, 0, [this.prmBufs[BLOOM_LEVELS + i - 1], this.bloomViews[i], lin]);
    }
    // the meter reads the quarter-resolution level of the bloom chain (after the down passes, before the up passes)
    // the meter reads the resolved frame with its veil (EXPO_CS), after the up passes, at a quarter of the resolution
    this.meterSize = [Math.max(1, w >> 2), Math.max(1, h >> 2)];
    this.gHist = this.srcViews.map((v) => d.createBindGroup({ layout: this.pHist.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: this.expoU } }, { binding: 1, resource: v }, { binding: 2, resource: { buffer: this.binBuf } },
      { binding: 4, resource: this.bloomViews[0] }, { binding: 5, resource: lin }] }));
    this._viewUbo = viewUbo;
    this._bindFinal();
  }
  // The reflections (ssr.js view: its alpha flags reflections of moving things, which the motion blur leaves sharp).
  // Called whenever that view changes (renderer _bindLighting).
  setReflections(view) {
    this._reflView = view;
    if (view) this.fsr.setReflections(view);
    if (!view || !this._mbArgs) return;
    const [viewUbo, depthView, lin] = this._mbArgs;
    this.gMotion = [0, 1].map((i) => bindGroup(this.pMotion, 0, [viewUbo, this.mbUbo, this.histViews[i], this.velHistViews[i], depthView, this.nbrView, lin, view]));
  }
  _bindFinal() {
    const lin = sampler('linear');
    this.gFinal = this.srcViews.map((v) => bindGroup(this.pFinal, 0, [this._viewUbo, v, this.bloomViews[0], this.expoBuf, lin, this.postU, this.dropsView, this.ghostsView, this.glass.view]));
  }

  // Why HDR output cannot work here ('' when it can): the display must report high dynamic range and the browser
  // must accept an extended-range float canvas. Probed on a scratch canvas so the live one is never touched.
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

  // The HDR canvas's peak in its own units (1 = the system's SDR white). Chrome reports the display's headroom only
  // behind its experimental web platform features (ScreenDetailed.highDynamicRangeHeadroom, through the Window
  // Management permission; read when that permission was already given, never asked for). Otherwise the settings:
  // the display's peak over the system's SDR white level, the brightness the browser shows 1 at.
  hdrPeak() {
    if (this.headroom > 1) return this.headroom;
    const s = this.hdrSettings || {};
    return Math.max(1, (s.hdrPeak || 1000) / (s.hdrSys || 240));
  }
  // Where the game's diffuse white (paper white) sits on the HDR canvas, in the same units: the paper white the
  // player chose over the system's SDR white. Games keep the two apart (Microsoft's Advanced Color guidance for games;
  // ITU-R BT.2408's reference of 203 nits for graphics white) so the scene's white can sit below the desktop's and
  // leave the display's range above it for highlights. Never above the peak.
  hdrPaperOut() {
    if (this.headroom > 1) return 1;                         // (a reported headroom is relative to the system white)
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
    } catch (e) { /* not available: the settings decide */ }
  }

  // Per-frame grade and meter parameters. guide: the renderer's incident-light exposure estimate; sunY: sin of the
  // sun's elevation (selects the grade); dt: frame time; reset: snap the exposure.
  update(guide, sunY, dt, reset) {
    const g = gradeFor(sunY), T = this.tweak, q = gpu.device.queue;
    const P = (k, v) => (T[k] !== undefined ? T[k] : v);
    const peak = this.peak = this.hdrOut ? this.hdrPeak() : 1;
    const contrast = P('contrast', g.contrast);
    // mid grey lands at 0.18 of the paper white (HDR: paper white in the canvas's units, see hdrPaperOut), the
    // shoulder runs up to the peak
    const paper = this.hdrOut ? this.hdrPaperOut() : 1;
    const cv = lottes(contrast, P('shoulder', 0.975), P('white', 40), 0.18, 0.18 * paper / peak);
    const wb = P('wb', g.wb), lo = P('lo', g.lo), hi = P('hi', g.hi);
    const pu = this._postU, eu = this._expoU;
    pu.set(cv, 0);
    pu[4] = peak; pu[5] = P('sat', g.sat); pu[6] = P('rod', g.rod); pu[7] = P('bloom', this.bloomMix ?? 0.045);
    // vignette: the share of the cos^4 law of natural illumination fall-off (see the final pass) this lens keeps; both
    // it and the lateral colour are fixed properties of the lens, whatever the subject does
    pu.set(wb, 8); pu[11] = P('vignette', 0.175);
    pu.set(lo, 12); pu[15] = P('grain', 0.014);
    pu.set(hi, 16); pu[19] = P('sharpen', this.sharpen ?? 0.12);
    // lens: ghost reflectance (see GHOST_FS), chromatic aberration (px at the corners), flare threshold (display-relative)
    pu[20] = P('flare', this.lens ? 4e-4 : 0); pu[21] = P('ca', this.lens ? 0.7 * Math.max(1, (this.outH || 1440) / 1440) : 0);
    // (w: RCAS sharpens the FSR output, so the display transform's own sharpening stands down)
    pu[22] = P('flareT', 2); pu[23] = this.aa === 'fsr' ? 1 : 0;
    pu.set(this.sunUV, 24); pu[27] = reset ? 1 : 1 - Math.exp(-Math.min(dt, 0.25) / 0.02);
    pu[28] = this.lens && this.lensWater.active ? this.lensRain || 0 : 0; pu[29] = this.lensFlow || 0; pu[30] = this.glass.active ? 1 : 0;
    q.writeBuffer(this.postU, 0, pu);
    eu[0] = -10; eu[1] = 28; eu[2] = P('pLo', 0.4); eu[3] = P('pHi', 0.93);
    eu[4] = P('rateUp', 1.4); eu[5] = P('rateDown', 2.8); eu[6] = Math.min(dt, 0.25); eu[7] = reset ? 1 : 0;
    // (by day the key is a little lower: with 0.18 the meter asked for more than its ceiling in every daylight view,
    // so the exposure sat on the ceiling and an open, bright view (water, pale concrete, toward the sun) came out
    // as much brighter than a forest road as it metered. Lower, it takes those views down and leaves the rest.)
    eu[8] = P('key', 0.18 - 0.035 * saturate((sunY - 0.12) / 0.3)); eu[9] = P('keyExp', 0.14); eu[10] = P('comp', g.comp); eu[11] = guide;
    eu[12] = P('guideLo', 0.03); eu[13] = P('guideHi', 5); eu[14] = 1 / this.preExp; eu[15] = pu[7];
    q.writeBuffer(this.expoU, 0, eu);
  }

  // After the frame's submit: map the exposure copied this frame. meteredE then holds the latest metered exposure
  // (a frame or two old), which the renderer pre-exposes the next frames by.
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

  // Encodes the chain; `target` is the canvas view. `exposure` scales the bloom's firefly filter to the image.
  run(enc, target, exposure, reset = false) {
    const cur = this.flip; this.flip = 1 - this.flip;
    const pass = (pipe, view, group, clear = [0, 0, 0, 1]) => drawFullscreen(enc, pipe, [view], [group], pipe.label, clear);
    this._karisU[0] = exposure / this.preExp;     // (display-relative: the frame is pre-exposed)
    gpu.device.queue.writeBuffer(this.prmBufs[0], 12, this._karisU);
    if (this.aa === 'fsr') this.fsr.run(enc, cur);
    else drawFullscreen(enc, this.pTaa, [this.histViews[cur], this.velHistViews[cur]], [this.gTaa[cur]], 'taa', [0, 0, 0, 1]);
    let src = cur;
    // no blur on the first frame after a cut or resize: object motion would be measured against a stale camera
    if (this.motionBlur && !reset) {
      pass(this.pTileX, this.tileXView, this.gTileX[cur]);
      pass(this.pTileY, this.tileView, this.gTileY);
      pass(this.pNbr, this.nbrView, this.gNbr);
      pass(this.pMotion, this.mbView, this.gMotion[cur]); src = 2;
    }
    for (let i = 0; i < BLOOM_LEVELS; i++) pass(this.pDown, this.bloomViews[i], i === 0 ? this.gDown[0][src] : this.gDown[i]);
    if (this._postU[28] > 0 || this._postU[30] > 0) { pass(this.pWDown, this.wAView, this.gWDownA[src], null); pass(this.pWDown, this.wCView, this.gWDownC, null); }
    if (this._postU[28] > 0) {
      this.lensWater.run(enc);
      pass(this.pDrops, this.dropsAView, this.gDrops, [0, 0, 0, 0]);
      pass(this.pDropsH, this.dropsBView, this.gDropsH, null); pass(this.pDropsV, this.dropsView, this.gDropsV, null);
    }
    if (this._postU[20] > 0) pass(this.pGhost, this.ghostsView, this.gGhost, null);
    if (this._postU[30] > 0) this.glass.run(enc);
    for (let i = BLOOM_LEVELS - 1; i > 0; i--) pass(this.pUp, this.bloomViews[i - 1], this.gUp[i], null);
    {
      const c = enc.beginComputePass({ label: 'exposure' });
      c.setPipeline(this.pHist); c.setBindGroup(0, this.gHist[src]);
      c.dispatchWorkgroups(Math.ceil(this.meterSize[0] / 16), Math.ceil(this.meterSize[1] / 16));
      c.setPipeline(this.pAvg); c.setBindGroup(0, this.gAvg); c.dispatchWorkgroups(1);
      c.end();
      // the metered exposure back to the CPU for the next frames' pre-exposure (a free buffer of the ring, if any)
      const i = this._rbFree.indexOf(true);
      if (i >= 0) { enc.copyBufferToBuffer(this.expoBuf, 0, this._rb[i], 0, 16); this._rbFree[i] = false; this._rbPending = i; }
    }
    pass(this.pFinal, target, this.gFinal[src]);
  }
}

export { Post };
