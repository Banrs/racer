// Post chain: temporal anti-aliasing (FSR 3.1), motion blur, pre-bloom curved-glass & visor/lens
// water compositing, then the iris, six-scale bloom and film response from cameraResponse.js.
import { bindings, tex2d, depth2d, uniform } from './bindings.js';
import { gpu, texture, layerView, mipCount, WGSL_DOWN_COLOR, fullscreenPipeline, bindGroup, drawFullscreen, sampler, shader, computePipeline, uniformBuffer, storageBuffer } from '../gpu/device.js';
import { WGSL_COMMON, WGSL_VIEW_RAY, HDR_FORMAT, WGSL_SHARED } from './common.js';
import { DAYLIGHT, METER_CS, BLOOM_LEVELS, BLOOM_FS, GLARE_FS, FINAL_FS } from './cameraResponse.js';
import { Windscreen, LensWater } from './windscreen.js';
import { Fsr3 } from './fsr3.js';
import { LocalExposure } from './localexposure.js';
import { Heat } from './heat.js';

const VEL_FORMAT = 'rg16float';
const CLEAR_BLACK = [0, 0, 0, 1];

// ---- motion blur: per-pixel reconstruction filter ---------------------------------------------------------------
const WGSL_MBU = /* wgsl */`
struct MbU { k: f32, cap: f32, hasMask: f32, pad1: f32 }`;
const MAX_SPUN = 24, BINS = 64;
function binLimit(p, near, far, focal, lower) {
  const z = (p < 0) === lower ? near : far;
  const i = Math.floor((1 + p * focal / z) * (BINS / 2));
  return lower ? Math.max(0, i) : Math.min(BINS - 1, i);
}
const WGSL_MB = /* wgsl */`
${WGSL_MBU}
fn mbScale() -> f32 { return view.venue.w * 0.5 * (1.0 / 60.0) / max(view.camFwd.w, 1.0 / 400.0); }
fn capLen(v: vec2f, cap: f32) -> vec2f { let l = length(v); return select(v, v * (cap / l), l > cap); }`;

// Carry a conservative bound on the spread of motion through the existing tile
// reductions. Smooth flow can integrate colour along the shutter without doing a
// second depth, velocity and reflection lookup at every tap. Keep full reconstruction
// at discontinuities (e.g. the edge of a wheel against the road).
const MB_TILE_X = /* wgsl */`
${WGSL_SHARED}
${bindings({ view: uniform('View'), mb: uniform('MbU'), velTex: tex2d, motionMask: tex2d })}
${WGSL_MB}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let t = vec2i(in.pos.xy);
  let K = i32(mb.k);
  let size = vec2i(view.outSize.xy);
  let s = view.outSize.xy * mbScale();
  var best = vec2f(0.0); var bl = -1.0;
  var lo = vec2f(1e6); var hi = -lo;
  var dynamic = vec2f(0.0);
  for (var x = 0; x < K; x++) {
    let q = vec2i(min(t.x * K + x, size.x - 1), t.y);
    let v = textureLoad(velTex, q, 0).xy * s;
    let l = dot(v, v);
    if (l > bl) { bl = l; best = v; }
    let limited = capLen(v, mb.cap);
    lo = min(lo, limited); hi = max(hi, limited);
    if (mb.hasMask > 0.5) {
      let p = min(vec2i((vec2f(q) + 0.5) * view.size.xy * view.outSize.zw), vec2i(view.size.xy) - 1);
      let m = textureLoad(motionMask, p, 0);
      dynamic = max(dynamic, m.gb);
    }
  }
  best = capLen(best, mb.cap);
  // The signs carry reflection (G) and car shadow (B) presence through both reductions.
  // Give even uniform flow a nonzero magnitude so half storage never loses a flag to -0.
  let spread = select(max(best - lo, hi - best), vec2f(mb.cap), any(dynamic > vec2f(0.04, 0.02)));
  return vec4f(best, select(spread, -max(spread, vec2f(1e-4)), dynamic > vec2f(0)));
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
  var flags = vec2f(0);
  for (var y = 0; y < K; y++) {
    let row = textureLoad(src, vec2i(t.x, min(t.y * K + y, h - 1)), 0);
    let v = row.xy;
    flags = min(flags, row.zw);
    lo = min(lo, v - abs(row.zw)); hi = max(hi, v + abs(row.zw));
    let l = dot(v, v);
    if (l > bl) { bl = l; best = v; }
  }
  let spread = max(best - lo, hi - best);
  return vec4f(best, select(spread, -spread, flags < vec2f(0)));
}`;
const MB_NEIGHBOUR = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var src: texture_2d<f32>;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let t = vec2i(in.pos.xy);
  let mx = vec2i(textureDimensions(src)) - 1;
  var best = vec2f(0.0); var bl = -1.0;
  var lo = vec2f(1e6); var hi = -lo;
  var flags = vec2f(0);
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let tile = textureLoad(src, clamp(t + vec2i(x, y), vec2i(0), mx), 0);
    let v = tile.xy;
    flags = min(flags, tile.zw);
    lo = min(lo, v - abs(tile.zw)); hi = max(hi, v + abs(tile.zw));
    let l = dot(v, v);
    let diag = x != 0 && y != 0;
    let toward = dot(v, -vec2f(f32(x), f32(y))) > 0.0;
    if (l > bl && (!diag || toward)) { bl = l; best = v; }
  } }
  return vec4f(best, length(hi - lo), dot(vec2f(flags < vec2f(0)), vec2f(1, 2)));
}`;
const MB_GATHER = /* wgsl */`
${WGSL_SHARED}
${bindings({
  view: uniform('View'), mb: uniform('MbU'), src: tex2d, velTex: tex2d, depthTex: depth2d,
  nbrTex: tex2d, lin: 'sampler', motionMask: tex2d,
})}
${WGSL_MB}
${WGSL_VIEW_RAY}
// The wheels near the camera: the centre of the face it sees (from the camera, m) and the radius; the axis, outward, and
// the angle the wheel turns through while the shutter is open.
struct Wheels { bins: array<vec4u, ${BINS / 2}>, w: array<vec4f, ${MAX_SPUN * 2}> }
fn wheelMask(uv: vec2f) -> u32 {
  let bin = min(vec2u(uv * ${BINS}.0), vec2u(${BINS - 1}u));
  return wheels.bins[bin.x >> 2u][bin.x & 3u] & wheels.bins[${BINS / 4}u + (bin.y >> 2u)][bin.y & 3u];
}
@group(0) @binding(8) var<uniform> wheels: Wheels;
// h: the height of a point over the wheel's face, r2: its distance from the axis, squared. On the wheel itself, that is neither
// the bodywork before it nor the road at its foot; and outside the rim only on the wall, for the tread and its shoulders run straight.
fn onFace(h: f32, r2: f32, R: f32) -> bool {
  return h < 0.012 && r2 < R * R && h > select(-0.45, -0.03, r2 > 0.52 * R * R);
}
// A motion vector is a straight line, and a wheel at speed turns through a quarter of a turn in one exposure: its picture is
// drawn out round its own axis instead. a: how much of that this pixel takes (0 off the wheels).
fn spun(uv: vec2f, z: f32, mask: u32) -> vec4f {
  let ray = viewRayUV(uv, vec2f(0.0));
  for (var bits = mask; bits != 0u; bits &= bits - 1u) {
    let i = i32(firstTrailingBit(bits));
    let c = wheels.w[2 * i]; let axis = wheels.w[2 * i + 1];
    let facing = dot(ray, axis.xyz);
    let own = ray * z - c.xyz; let h = dot(own, axis.xyz);
    if (abs(facing) < 0.05 || !onFace(h, dot(own, own) - h * h, c.w)) { continue; }
    let d = ray * (dot(c.xyz, axis.xyz) / facing) - c.xyz; let side = cross(axis.xyz, d);
    let arc = length(d) * axis.w / (z * view.misc.y) * 0.5 * view.outSize.y;         // (px)
    let taps = clamp(i32(arc * 0.4), 8, 48);
    var sum = vec3f(0.0); var ws = 0.0;
    for (var k = 0; k < taps; k++) {
      let a = axis.w * ((f32(k) + 0.5) / f32(taps) - 0.5);
      let q = c.xyz + d * cos(a) + side * sin(a);
      let at = ndcToUv(vec2f(dot(q, view.camRight.xyz) / view.misc.x, dot(q, view.camUp.xyz) / view.misc.y) / dot(q, view.camFwd.xyz));
      let zq = linZ(clamp(vec2i(at * view.outSize.xy), vec2i(0), vec2i(view.outSize.xy) - 1));
      let oq = viewRayUV(at, vec2f(0.0)) * zq - c.xyz; let hq = dot(oq, axis.xyz);
      if (!onFace(hq, dot(oq, oq) - hq * hq, c.w)) { continue; }
      let s = textureSampleLevel(src, lin, at, 0.0).rgb;
      let w = 1.0 / (1.0 + 8.0 * luma(s));                      // (white is 1/8: a glint a pixel wide would leave its dots)
      sum += s * w; ws += w;
    }
    if (ws > 0.0) { return vec4f(sum / ws, smoothstep(0.03, 0.12, axis.w)); }
  }
  return vec4f(0.0);
}
fn cone(d: f32, l: f32) -> f32 { return sat(1.0 - d / l); }
fn reflMoving(p: vec2i) -> f32 {
  // The lighting pass knows how much of this pixel actually came from
  // a moving reflection, after upsampling, roughness and Fresnel weighting.
  if (mb.hasMask < 0.5) { return 0.0; }
  let r = min(vec2i((vec2f(p) + 0.5) * view.size.xy * view.outSize.zw), vec2i(view.size.xy) - 1);
  return textureLoad(motionMask, r, 0).g;
}
// How far a car shades the ground at an output uv (lighting.js gCarShade; the lit frame is jittered, the resolved one is
// not).
fn shadeUV(uv: vec2f) -> vec2f { return uv + view.jitter.xy * vec2f(0.5, -0.5); }
fn carShade(uv: vec2f) -> f32 {
  if (mb.hasMask < 0.5) { return 0.0; }
  return textureSampleLevel(motionMask, lin, shadeUV(uv), 0.0).b;
}
// A car's shadow stands still under the car while the ground streams through it, so a pixel is streaked with ground in
// the same shade as itself: the shadow keeps its outline, and on either side of it the asphalt still runs. A pixel of the
// penumbra is part lit ground, part shaded, and takes of both by those shares (held to its own shade alone it found next
// to nothing alike, and a line of ground stood unstreaked along the shadow's edge). Ground as bright as the pixel serves
// too: where a tree shades both, the car's outline does not show.
fn sameShade(uv: vec2f, shade: f32, c: vec3f, c0: vec3f) -> f32 {
  if (mb.hasMask < 0.5) { return 1.0; }
  let d = textureGather(2, motionMask, lin, shadeUV(uv));
  let dark = min(min(d.x, d.y), min(d.z, d.w)); let bright = 1.0 - max(max(d.x, d.y), max(d.z, d.w));
  let l = luma(c); let l0 = luma(c0);
  let alike = 1.0 - smoothstep(0.12, 0.3, abs(l - l0) / max(max(l, l0), 1e-6));
  return max(mix(bright * bright, dark * dark, shade), alike);
}
// A pixel on the outline of something nearer that hardly moves (the car ahead of the camera) is part that thing and part
// the ground rushing past, mixed by the anti-aliasing. Streaking it as ground alone threw the mix away and left the
// outline in bare steps: so take the two apart, as a matte does, streak the ground and lay the thing's share back over
// it. near.rgb: the thing's colour, near.a: its share.
fn outline(pix: vec2i, maxP: vec2i, pos: vec2f, c0: vec3f, zX: f32, lenX: f32) -> vec4f {
  var to = vec2f(0.0);
  for (var i = 0; i < 9; i++) {
    let o = vec2i(i % 3 - 1, i / 3 - 1);
    let q = clamp(pix + o, vec2i(0), maxP);
    // (beside something that itself hardly streaks: leaf before leaf in a wood that rushes past is no outline)
    if (linZ(q) < zX * 0.96 - 0.04 && length(textureLoad(velTex, q, 0).xy * view.outSize.xy) * mbScale() < min(1.5, 0.35 * lenX)) { to += vec2f(o); }
  }
  let l = length(to);
  if (l < 0.5) { return vec4f(0.0); }
  let d = to * (1.6 / l);
  let F = textureSampleLevel(src, lin, (pos + d) * view.outSize.zw, 0.0).rgb;
  let B = textureSampleLevel(src, lin, (pos - d) * view.outSize.zw, 0.0).rgb;
  let fb = F - B;
  return vec4f(F, sat(dot(c0 - B, fb) / max(dot(fb, fb), 1e-6)));
}
fn cyl(d: f32, l: f32) -> f32 { return 1.0 - smoothstep(0.95 * l, 1.05 * l, d); }
fn linZ(p: vec2i) -> f32 {
  let r = min(vec2i(vec2f(p) * view.size.xy * view.outSize.zw), vec2i(view.size.xy) - 1);
  return view.camRight.w / max(textureLoad(depthTex, r, 0), 1e-7);
}
fn motionTap(q: vec2f, maxP: vec2i, s: vec2f, mX: f32, zX: f32, lenX: f32, dvDir: vec2f, alignX: f32, dist: f32, reflectors: bool, shade: f32, c0: vec3f) -> vec4f {
  let qi = clamp(vec2i(q), vec2i(0), maxP);
  var mY = 0.0;
  if (reflectors) { mY = reflMoving(qi); }
  let vY = capLen(textureLoad(velTex, qi, 0).xy * s, mb.cap) * (1.0 - mY);
  let lenY = max(length(vY), 0.5);
  let zY = linZ(qi);
  let ext = 0.025 * min(zX, zY) + 0.04;
  // Directional velocity alignment (Jimenez 2014): prevents moving foreground cars/wipers from smearing along orthogonal road vectors
  let alignY = sat(abs(dot(vY, dvDir)) / max(lenY, 0.5));
  let dz = (zY - zX) / ext;
  let fg = sat(1.0 - dz) * (1.0 - mX * (1.0 - mY)) * alignY;
  let bg = sat(1.0 + dz) * (1.0 - mY * (1.0 - mX)) * alignX;
  var a = fg * cone(dist, lenY) + bg * cone(dist, lenX) + 2.0 * cyl(dist, lenY) * cyl(dist, lenX) * alignY * alignX;
  let uv = q / view.outSize.xy;
  let c = textureSampleLevel(src, lin, uv, 0.0).rgb;
  if (shade >= 0.0) { a *= sameShade(uv, shade, c, c0); }
  return vec4f(c * a, a);
}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let pix = vec2i(in.pos.xy);
  let size = view.outSize.xy;
  let maxP = vec2i(size) - 1;
  let c0 = textureLoad(src, pix, 0).rgb;
  let mask = wheelMask(in.uv);
  if (mask != 0u) {
    let turned = spun(in.uv, linZ(pix), mask);
    if (turned.a > 0.0) { return vec4f(mix(c0, turned.rgb, turned.a), 1.0); }
  }
  // Gentle 2x2 ordered jitter hides tile seams without injecting post-AA white-noise stipple
  let b2 = vec2f(f32(pix.x & 1), f32(pix.y & 1)) - 0.5;
  let tdim = vec2i(textureDimensions(nbrTex)) - 1;
  let tp = clamp(vec2i((in.pos.xy + b2 * mb.k * 0.25) / mb.k), vec2i(0), tdim);
  let tile = textureLoad(nbrTex, tp, 0);
  let vN = tile.xy;
  let lenN = length(vN);
  if (lenN < 0.5) { return vec4f(c0, 1.0); }
  let s = size * mbScale();
  let reach = lenN > 0.6 * mb.k;
  let reflection = ((u32(tile.w) & 1u) != 0u) || reach;
  var mX = 0.0;
  if (reflection) { mX = reflMoving(pix); }
  let vX = capLen(textureLoad(velTex, pix, 0).xy * s, mb.cap) * (1.0 - mX);
  let lenX = max(length(vX), 0.5);
  var sum = c0 / lenX; var wsum = 1.0 / lenX;
  // (a tap at least every pixel and a half: spaced wider they print copies of an edge along the streak, and an offset
  // that varies from pixel to pixel to hide those is a pattern of dots that nothing after this pass takes out)
  let pairs = clamp(i32(ceil(lenN / 1.5)), 2, 16);
  if (tile.z < 0.42 * lenN && mX < 0.04) {
    // Integrate coherent motion around the actual pixel's vector rather than
    // stretching the whole patch along its fastest neighbour.
    let dv = vX * view.outSize.zw;
    for (var i = 0; i < pairs; i++) {
      let t = (f32(i) + 0.5) / f32(pairs);
      let neg = textureSampleLevel(src, lin, in.uv - dv * t, 0.0).rgb;
      let pos = textureSampleLevel(src, lin, in.uv + dv * t, 0.0).rgb;
      let w = 4.0 - 2.0 * t;
      sum += (neg + pos) * w; wsum += 2.0 * w;
    }
    return vec4f(mix(c0, sum / wsum, sat(lenX - 0.5)), 1.0);
  }
  let zX = linZ(pix);
  // A row containing a moving reflection or car shadow expands both bounds by cap,
  // giving the 3x3 neighbourhood a spread of at least 2*sqrt(2)*cap. Short streaks
  // stay inside it even with tile jitter and the mask's bilinear footprint.
  var shade = -1.0;
  let dynamic = tile.z > 2.5 * mb.cap || reach || mX > 0.04;
  if ((tile.w >= 2.0 || reach) && dynamic) { shade = carShade(in.uv); }
  let ownDir = lenX > 1.0 && lenX < lenN * 0.7;
  for (var i = 0; i < pairs; i++) {
    let useOwn = ownDir && (i & 1) == 1;
    let dv = select(vN, vX, useOwn);
    let dvLen = max(length(dv), 1e-4);
    let dvDir = dv / dvLen;
    let t = (f32(i) + 0.5) / f32(pairs);
    let dist = t * select(lenN, lenX, useOwn);
    let alignX = sat(abs(dot(vX, dvDir)) / max(lenX, 0.5));
    // Keep the two independent gathers together so the GPU can overlap their texture fetches.
    let neg = motionTap(in.pos.xy - dv * t, maxP, s, mX, zX, lenX, dvDir, alignX, dist, reflection && dynamic, shade, c0);
    let pos = motionTap(in.pos.xy + dv * t, maxP, s, mX, zX, lenX, dvDir, alignX, dist, reflection && dynamic, shade, c0);
    sum += neg.rgb; wsum += neg.w;
    sum += pos.rgb; wsum += pos.w;
  }
  var streak = sum / wsum;
  if (lenX > 1.5) {
    let near = outline(pix, maxP, in.pos.xy, c0, zX, lenX);
    streak = mix(streak, near.rgb, near.a);
  }
  return vec4f(mix(c0, streak, sat(lenN - 0.5)), 1.0);
}`;

// Premultiplied-alpha composite pass for blending windscreen / visor water into HDR scene BEFORE bloom & CA
const WATER_COMP_FS = /* wgsl */`
@group(0) @binding(0) var waterTex: texture_2d<f32>;
@group(0) @binding(1) var lin: sampler;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  return textureSampleLevel(waterTex, lin, in.uv, 0.0);
}`;

// Scene downsample for water refraction (plain energy-preserving mean)
const WATER_DOWN_FS = /* wgsl */`
${bindings({ srcT: tex2d, lin: 'sampler', P: uniform('vec4f'), pane: tex2d })}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let n = max(i32(P.z), 1);
  let uv0 = floor(in.pos.xy) * P.xy;
  let masked = textureDimensions(pane).x > 1u;
  var acc = vec4f(0.0);
  for (var j = 0; j < n; j++) {
    for (var i = 0; i < n; i++) {
      let uv = uv0 + (vec2f(f32(i), f32(j)) + 0.5) / f32(n) * P.xy;
      // Alpha carries exterior coverage. A drop on the far side of the
      // glass cannot collect light from the dash or the window pillar.
      var weight = 1.0;
      if (masked) { weight = smoothstep(0.6, 1.0, textureSampleLevel(pane, lin, uv, 0.0).a); }
      acc += vec4f(textureSampleLevel(srcT, lin, uv, 0.0).rgb, 1.0) * weight;
    }
  }
  return acc / f32(n * n);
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
    [this.pTileX, this.pTileY, this.pNbr, this.pMotion, this.pDown, this.pGlare, this.pFinal, this.pWaterComp] = await Promise.all([
      fullscreenPipeline('mb-tilex', MB_TILE_X, hdr), fullscreenPipeline('mb-tiley', MB_TILE_Y, hdr), fullscreenPipeline('mb-neighbour', MB_NEIGHBOUR, hdr),
      fullscreenPipeline('motionblur', MB_GATHER, hdr),
      fullscreenPipeline('bloom-down', BLOOM_FS, hdr),
      fullscreenPipeline('aperture', GLARE_FS, hdr),
      fullscreenPipeline('final', FINAL_FS(false), [{ format: gpu.format }]),
      fullscreenPipeline('water-comp', WATER_COMP_FS, [{ format: HDR_FORMAT, blend: premulBlend }]),
    ]);
    this.glass = new Windscreen();
    this.lensWater = new LensWater();
    this.fsr = new Fsr3();
    this.tone = new LocalExposure();
    [this.pWDown, this.pWaterMip] = await Promise.all([
      fullscreenPipeline('water-down', WATER_DOWN_FS, hdr),
      fullscreenPipeline('water-mip', WGSL_DOWN_COLOR, hdr),
      this.glass.init(),
      this.lensWater.init(),
      this.fsr.init(),
      this.tone.init(),
    ]);
    const d = gpu.device;
    this.pMeter = await computePipeline({ label: 'meter', layout: 'auto', compute: { module: shader('exposure', METER_CS), entryPoint: 'measure' } });
    this.expoU = uniformBuffer('expo-u', 16);
    this.expoBuf = storageBuffer('expo-state', 32);
    this._rb = [0, 1, 2].map(() => d.createBuffer({ label: 'expo-read', size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
    this._rbFree = [true, true, true]; this._rbPending = -1;
    this.meteredE = 0; this.fixed = false;     // (fixed: the renderer's own exposure, unmetered: the garage)
    this.onAfterAA = null;        // (enc, target): draws over the anti-aliased image (main.js: the rain)
    this.postU = uniformBuffer('post-u', 32);
    this.heat = new Heat();
    this.hdrOut = false; this.hdrNote = ''; this.peak = 1;
    this.whiteout = 0;          // the picture overexposed, 0 .. 1 (all light): the way out of the garage and into the race
    this.pFinalSDR = this.pFinal;
    this.prmBufs = [];
    for (let i = 0; i < BLOOM_LEVELS; i++) this.prmBufs.push(uniformBuffer('bloom-prm', 16));
    this.mbUbo = uniformBuffer('mb-u', 16);
    this._mbData = new Float32Array(4);
    this._wheels = new Float32Array(BINS * 2 + MAX_SPUN * 8);
    this._bins = new Uint32Array(this._wheels.buffer, 0, BINS * 2);
    this.wheelUbo = uniformBuffer('mb-wheels', this._wheels.byteLength);
    this._postU = new Float32Array(8);
    this._expoU = new Float32Array(4);
    this._dummyMask = texture('post-mask-dummy', 'rgba16float', 1, 1, { usage: GPUTextureUsage.TEXTURE_BINDING });
    this._dummyMaskView = this._dummyMask.createView();
    this.motionBlur = true;
    this.lens = true;
    this.flip = 0;
    this.textures = [];
  }

  resize(w, h, viewUbo, hdrView, velView, depthView, rw = w, rh = h, maskView = null, normals = null) {
    this._depthView = depthView;
    // Auto adjusts the scene independently of the canvas. Motion,
    // bloom, lens and windscreen targets still cover the same pixels.
    // Only bind groups reading a scene texture must follow that change.
    const display = this._viewUbo !== viewUbo || this.outW !== w || this.outH !== h || this._mbData[2] !== (maskView ? 1 : 0);
    const mk = (label, ww, hh, format = HDR_FORMAT, mips = 1) => { const t = texture(label, format, ww, hh, { mips }); this.textures.push(t); return t; };
    if (display) {
      for (const t of this.textures) t.destroy();
      this.textures.length = 0;
      // SSR and GI read last frame's velocity before FSR writes this frame's.
      // Blur then reads the new field. Only colour histories overlap.
      this.velocity = mk('velocity', w, h, VEL_FORMAT).createView();
      this.srcViews = [mk('resolved', w, h).createView()];
    }
    this.fsr.resize(rw, rh, w, h, { viewUbo, color: hdrView, velocity: velView, depth: depthView, masks: maskView, normals, expoBuf: this.expoBuf, out: this.srcViews[0], vel: this.velocity });
    if (display) {
      // Accumulation finishes reading the old history before RCAS.
      // That surface is free until the next frame overwrites it.
      this.srcViews.push(...this.fsr.v.hist);
      this._resizeOutput(w, h, viewUbo, maskView, mk);
    }
    const lin = sampler('linear');
    const mask = maskView || this._dummyMaskView;
    this.gTileX = bindGroup(this.pTileX, 0, [viewUbo, this.mbUbo, this.velocity, mask]);
    this.gMotion = bindGroup(this.pMotion, 0, [viewUbo, this.mbUbo, this.srcViews[0], this.velocity, depthView, this.nbrView, lin, mask, this.wheelUbo]);
    this.gMeter = this.srcViews.map((v) => bindGroup(this.pMeter, 0, [viewUbo, v, lin, this.expoBuf, depthView, this.lightUbo, this.expoU]));
    this._bindFinal();
  }

  _resizeOutput(w, h, viewUbo, maskView, mk) {
    const d = gpu.device, lin = sampler('linear');
    this.outW = w; this.outH = h;
    this.lensWater.aspect = w / Math.max(h, 1);
    // (the longest streak, either way: the road beside a car at 300 km/h asks for some 12 px of 1080)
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

    this.tone.resize(w, h, this.bloomViews[0]);
    this.glareView = mk('aperture', this.bloom[1].width, this.bloom[1].height).createView();
    this.gGlare = bindGroup(this.pGlare, 0, [...this.bloomViews, lin, viewUbo, this.postU]);

    // visor and lens drops at a half (a third above 1600 lines) of the display size, with analytical bokeh
    // Nothing reads these drops after the composite. Bloom will
    // overwrite the same target later in this command buffer.
    this.dropsView = h > 1600 ? mk('lens-drops', Math.ceil(w / 3), Math.ceil(h / 3)).createView() : this.bloomViews[0];

    const kA = Math.max(1, Math.round(h / 270)), aw = Math.ceil(w / kA), ah = Math.ceil(h / kA), cw = Math.ceil(aw / 8), ch = Math.ceil(ah / 8);
    this.wA = mk('water-scene-a', aw, ah); this.wAView = this.wA.createView();
    const mips = Math.min(mipCount(cw, ch), 4);
    this.wC = mk('water-scene-c', cw, ch, HDR_FORMAT, mips);
    this.waterLevels = Array.from({ length: mips }, (_, i) => layerView(this.wC, 0, i));
    this.gWaterMips = this.waterLevels.slice(0, -1).map(v => bindGroup(this.pWaterMip, 0, [lin, v]));
    const coarse = this.wC.createView();
    if (!this.wdU) this.wdU = [uniformBuffer('water-down-a', 16), uniformBuffer('water-down-c', 16)];
    d.queue.writeBuffer(this.wdU[0], 0, new Float32Array([1 / aw, 1 / ah, Math.ceil(kA / 2), 0]));
    d.queue.writeBuffer(this.wdU[1], 0, new Float32Array([1 / cw, 1 / ch, 4, 0]));
    this.gWDownA = this.srcViews.map(v => bindGroup(this.pWDown, 0, [v, lin, this.wdU[0], this._dummyMaskView]));
    this.downMask = null;

    // the windscreen gets srcViews, so its drops refract the full-resolution anti-aliased scene
    this.glass.setInputs(viewUbo, this.wAView, coarse, this.srcViews);
    this.lensWater.setInputs(viewUbo, this.srcViews, coarse);
    this.glassTargets = [...this.srcViews, this.bloomViews[0]];
    this._gCompGlass = this.glassTargets.map(v => bindGroup(this.pWaterComp, 0, [v, lin], 'water-comp-glass'));
    this._gCompDrops = bindGroup(this.pWaterComp, 0, [this.dropsView, lin], 'water-comp-drops');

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
  }

  _bindFinal() {
    const lin = sampler('linear');
    this.gFinal = this.srcViews.map((v) => bindGroup(this.pFinal, 0, [this._viewUbo, v, this.expoBuf, lin, this.postU, ...this.bloomViews.slice(0, 3), this.glareView, this.tone.view, this.heat.ubo, this._depthView]));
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

  // Project conservative wheel bounds onto the two screen axes. A pixel
  // intersects the column and row masks to test only nearby spinning faces.
  spin(cars, view, open) {
    const d = this._wheels, bins = this._bins, W = cars?.wheels, turn = cars?.wheelTurn;
    const { pos: eye, world: m, proj } = view;
    bins.fill(0);
    let n = 0;
    for (let i = 0; turn && i < cars.visible && n < MAX_SPUN; i++) for (let k = 0; k < 4 && n < MAX_SPUN; k++) {
      const o = cars.wheelAt(i, k), angle = turn[i * 4 + k] * open;
      const x = W[o + 3] - eye[0], y = W[o + 7] - eye[1], z = W[o + 11] - eye[2];
      if (angle < 0.03 || x * x + y * y + z * z > 1600) continue;                    // (40 m: nine pixels across)
      const ax = W[o], ay = W[o + 4], az = W[o + 8], s = (ax * x + ay * y + az * z > 0 ? -1 : 1) / (Math.hypot(ax, ay, az) || 1);
      const half = W[o + 25] * s, X = x + ax * half, Y = y + ay * half, Z = z + az * half;
      const depth = -(X * m[8] + Y * m[9] + Z * m[10]), radius = W[o + 24] * 0.97;
      // onFace accepts the inner rim up to 45 cm behind the wheel plane.
      const r = Math.hypot(0.45, radius) + 0.002;
      if (depth + r <= 0) continue;
      const near = Math.max(0.001, depth - r), far = Math.max(near, depth + r);
      const u = X * m[0] + Y * m[1] + Z * m[2], v = -(X * m[4] + Y * m[5] + Z * m[6]);
      const x0 = binLimit(u - r, near, far, proj[0], true), x1 = binLimit(u + r, near, far, proj[0], false);
      const y0 = binLimit(v - r, near, far, proj[5], true), y1 = binLimit(v + r, near, far, proj[5], false);
      if (x0 > x1 || y0 > y1) continue;
      for (let j = x0; j <= x1; j++) bins[j] |= 1 << n;
      for (let j = y0; j <= y1; j++) bins[BINS + j] |= 1 << n;
      const q = 2 * BINS + 8 * n++;
      d[q] = X; d[q + 1] = Y; d[q + 2] = Z; d[q + 3] = radius;
      d[q + 4] = ax * s; d[q + 5] = ay * s; d[q + 6] = az * s; d[q + 7] = Math.min(angle, 2.6);
    }
    gpu.device.queue.writeBuffer(this.wheelUbo, 0, d, 0, 2 * BINS + n * 8);
  }

  update(sunY, dt, cockpit = false, lampShare = 0) {
    const q = gpu.device.queue;
    const pu = this._postU, eu = this._expoU;
    this.peak = this.hdrOut ? this.hdrPeak() : 1;
    pu[0] = this.peak; pu[1] = this.hdrOut ? this.hdrPaperOut() : 1;
    pu[2] = this.whiteout; pu[3] = this.lens ? 1 : 0;
    pu.set(this.fixed ? [1, 1, 1] : DAYLIGHT, 4);        // (the garage's camera is set for its own lamps)
    pu[7] = this.hdrOut ? 1.055 * this.peak ** (1 / 2.4) - 0.055 : 1;
    q.writeBuffer(this.postU, 0, pu);
    // How far above the incident light's estimate the meter may go: a moonlit field is meant to stay dark, a road under lamps
    // is exposed for like a road by day, if never quite as far.
    eu[0] = Math.max(2.38 + 5.42 * Math.min(1, Math.max(0, (sunY + 0.12) / 0.2)), 2.38 + 0.82 * lampShare); eu[1] = Math.min(dt, 0.25); eu[2] = cockpit ? 1 : 0; eu[3] = this.fixed ? 1 : 0;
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

    this.fsr.run(enc, cur);
    const spare = 1 + (1 - cur);
    let src = 0;
    if (this.motionBlur && !reset && this.gMotion) {
      pass(this.pTileX, this.tileXView, this.gTileX);
      pass(this.pTileY, this.tileView, this.gTileY);
      pass(this.pNbr, this.nbrView, this.gNbr);
      src = spare;
      pass(this.pMotion, this.srcViews[src], this.gMotion);
    }

    // falling rain, over the upscaled image (rain.js drawPost: a history would average its streaks away)
    if (this.onAfterAA) this.onAfterAA(enc, this.srcViews[src]);

    // windscreen and visor/lens water: simulated, drawn and composited before bloom and chromatic aberration, so
    // their glints bloom
    const doLens = this.lensWater.active;
    const doGlass = this.glass.active;
    if (doLens || doGlass) {
      const mask = doGlass ? this.glass.glassMetaView : this._dummyMaskView;
      if (mask !== this.downMask) {
        this.downMask = mask;
        this.gWDownC = bindGroup(this.pWDown, 0, [this.wAView, sampler('linear'), this.wdU[1], mask]);
      }
      pass(this.pWDown, this.wAView, this.gWDownA[src], null);
      pass(this.pWDown, this.waterLevels[0], this.gWDownC, null);
      for (let i = 0; i < this.gWaterMips.length; i++) pass(this.pWaterMip, this.waterLevels[i + 1], this.gWaterMips[i], null);
      if (doLens && this.lensWater.run(enc, src, this.dropsView, this.glass.sky)) {
        drawFullscreen(enc, this.pWaterComp, [this.srcViews[src]], [this._gCompDrops], 'water-comp-drops');
      }
      // Refract from the sharp or blurred picture into the unused
      // one. Above 1600 lines the pane uses the half-size target.
      const pane = this.outH > 1600 ? 3 : src ? 0 : spare;
      if (doGlass && this.glass.run(enc, src, this.glassTargets[pane])) {
        drawFullscreen(enc, this.pWaterComp, [this.srcViews[src]], [this._gCompGlass[pane]], 'water-comp-glass');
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
    this.tone.run(enc);
    pass(this.pGlare, this.glareView, this.gGlare);
    pass(this.pFinal, target, this.gFinal[src]);
  }
}

export { Post };
