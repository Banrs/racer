// Cascaded shadow maps for the sun: four stable (texel-snapped, rotation-invariant) orthographic cascades.
//
// The first cascade holds no tree crowns (Shadows.tallFrom). Its texels are millimetres across, for the shadows the
// cars cast on the road and on themselves; a crown ten metres up throws a penumbra several centimetres wide, which the
// second cascade's texels already resolve, and drawing thousands of leaf cards at the first one's density cost more
// than everything else that goes into the shadow maps together (4 ms a frame beside a forest). So a point in the
// first cascade asks both: the first for what is near it, the second for what stands more than `lift` metres toward
// the sun (params.y), and takes the darker answer.
import { gpu, texture, uniformBuffer, shader, renderPipeline } from '../gpu/device.js';
import { m4, v3 } from '../core/math.js';
import { SHADOW_FORMAT, V } from './common.js';

const CASCADES = 4;
const MAX_TAPS = 24;

const WGSL_SHADOW_U = /* wgsl */`
struct ShadowU {
  vp: array<mat4x4f, ${CASCADES}>,
  sphere: array<vec4f, ${CASCADES}>,     // xyz = world centre, w = radius of each cascade's bounding sphere
  info: array<vec4f, ${CASCADES}>,       // x = world size of one texel, y = depth range (m), z = blocker-search taps, w = filter taps
  params: vec4f,               // x = resolution, y = lift (m): the first cascade leaves tall casters to the second from this far
                               // toward the sun (0: it holds everything), z = max filter radius (texels), w = penumbra width per metre of gap
}`;

// Single comparison tap in the finest cascade holding p. off = vec3f(sunTexels, upTexels, zBiasTexels).
// Returns vec2f(visibility, inCascade) where inCascade is 1.0 if inside a cascade, else 0.0.
const WGSL_SHADOW_TAP = /* wgsl */`
fn shadowTap(p: vec3f, off: vec3f) -> vec2f {
  for (var i = 0; i < ${CASCADES}; i++) {
    let s = shadowU.sphere[i];
    if (distance(p, s.xyz) < s.w * 0.94) {
      let info = shadowU.info[i];
      let c = shadowU.vp[i] * vec4f(p + view.sunDir.xyz * (info.x * off.x) + vec3f(0.0, info.x * off.y, 0.0), 1.0);
      let uv = c.xy * vec2f(0.5, -0.5) + 0.5;
      var v = textureSampleCompareLevel(shadowTex, shadowCmp, uv, i, c.z - off.z * info.x / info.y);
      if (i == 0 && shadowU.params.y > 0.0) {
        // (the tall casters, from the second cascade)
        let i1 = shadowU.info[1];
        let c1 = shadowU.vp[1] * vec4f(p + view.sunDir.xyz * (shadowU.params.y + i1.x * off.x) + vec3f(0.0, i1.x * off.y, 0.0), 1.0);
        let uv1 = c1.xy * vec2f(0.5, -0.5) + 0.5;
        if (all(uv1 > vec2f(0.0)) && all(uv1 < vec2f(1.0))) { v = min(v, textureSampleCompareLevel(shadowTex, shadowCmp, uv1, 1, c1.z - off.z * i1.x / i1.y)); }
      }
      return vec2f(v, 1.0);
    }
  }
  return vec2f(1.0, 0.0);
}`;

// Unit directions of a Vogel spiral: tap i of n sits at radius sqrt((i + 0.5) / n) along direction i, so one table
// serves any tap count (the cascades near the camera take more taps than the far ones: Shadows.taps).
function vogelDirs(samples, phase) {
  const dirs = Array.from({ length: samples }, (_, i) => `vec2f(${Math.cos(i * 2.39996323 + phase).toFixed(9)}, ${Math.sin(i * 2.39996323 + phase).toFixed(9)})`);
  return `array<vec2f, ${samples}>(${dirs.join(', ')})`;
}
// The sample disk is fixed. Only its rotation changes per pixel, including in cascade overlaps.
function vogelDisk(samples, phase) {
  const offsets = Array.from({ length: samples }, (_, i) => {
    const radius = Math.sqrt((i + 0.5) / samples), angle = i * 2.39996323 + phase;
    return `vec2f(${(Math.cos(angle) * radius).toFixed(9)}, ${(Math.sin(angle) * radius).toFixed(9)})`;
  });
  return `array<vec2f, ${samples}>(${offsets.join(', ')})`;
}

const WGSL_SHADOWS = /* wgsl */`
${WGSL_SHADOW_U}
const MAX_TAPS = ${MAX_TAPS};
const BLOCKER_DIRS = ${vogelDirs(MAX_TAPS, 1.3)};
const FILTER_DIRS = ${vogelDirs(MAX_TAPS, 0)};
const OVERLAP_DISK = ${vogelDisk(6, 0.7)};
// The including shader declares the globals: shadowU (ShadowU), shadowTex (texture_depth_2d_array), shadowCmp (sampler_comparison).
// Share of the lift a receiver applies (sunShadowW): 1, or 0 for foliage, which is shaded by the leaves right beside
// it and takes everything the second cascade holds.
var<private> gShadowLift: f32 = 1.0;
// Set for the surfaces of a car. At speed the shadows of trees and fences sweep over them, a different part every frame,
// so the few taps that average out over several frames on standing ground stay visible as grain: the full disk at once.
var<private> gShadowSwept: bool = false;
// How far the surface moves in a frame (m, world). What the trees and fences throw on it is averaged over that way, as a
// shutter does: at 90 m/s it is 1.5 m, and one instant a frame made the dapples jump from one pattern to an unrelated next.
var<private> gShadowSweep: vec3f = vec3f(0.0);
fn sweptTall(p0: vec3f, N: vec3f, L: vec3f, rotation: mat2x2f, noise: f32) -> f32 {
  // (from above the car's own bodywork, which does not pass by)
  let p = p0 + L * max(shadowU.params.y, 1.35 / max(L.y, 0.12));
  let c = shadowU.vp[1] * vec4f(shadowBiasPos(1, p, N, L), 1.0);
  let uv = c.xy * vec2f(0.5, -0.5) + 0.5;
  if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0))) { return 1.0; }
  let way = (shadowU.vp[1] * vec4f(gShadowSweep, 0.0)).xyz;
  let r = clamp(16.0 * shadowU.params.w * 0.5 / shadowU.info[1].x, 1.25, 5.0) / shadowU.params.x;
  var sum = 0.0;
  for (var i = 0; i < MAX_TAPS; i++) {
    let t = (f32((i * 7) % MAX_TAPS) + noise) / f32(MAX_TAPS);
    let o = rotation * FILTER_DIRS[i] * (sqrt((f32(i) + 0.5) / f32(MAX_TAPS)) * r) + way.xy * vec2f(0.5, -0.5) * t;
    sum += textureSampleCompareLevel(shadowTex, shadowCmp, uv + o, 1, c.z + way.z * t);
  }
  return sum / f32(MAX_TAPS);
}
// Sun visibility 0..1 at world position p with geometric normal N. noise in [0, 1).
// x = visibility, y = how far the cascades cover this point (1 inside, fading to 0 at the end of the last one).
fn sunShadowW(p: vec3f, N: vec3f, L: vec3f, noise: f32) -> vec2f {
  var ci = -1;
  var fade = 0.0;
  for (var i = 0; i < ${CASCADES}; i++) {
    let s = shadowU.sphere[i];
    let d = distance(p, s.xyz);
    if (d < s.w * 0.94) {
      // (the first cascade's near end, where the camera stands near its sphere, does not blend toward the next one;
      // fade stays 1 at 0.94 r, so this adds no seam)
      let lo = select(0.80, mix(0.92, 0.80, smoothstep(0.3 * s.w, 0.55 * s.w, distance(p, view.camPos.xyz))), i == 0);
      ci = i; fade = smoothstep(s.w * lo, s.w * 0.94, d); break;
    }
  }
  if (ci < 0) { return vec2f(1.0, 0.0); }
  let angle = noise * TAU;
  let spin = vec2f(cos(angle), sin(angle));
  let rotation = mat2x2f(spin, vec2f(-spin.y, spin.x));
  var vis = shadowCascade(ci, p, N, L, rotation);
  if (ci == 0 && shadowU.params.y > 0.0 && vis > 0.004 && dot(gShadowSweep, gShadowSweep) > 0.01) {
    vis = min(vis, sweptTall(p, N, L, rotation, fract(noise * 7.13)));
  } else if (ci == 0 && shadowU.params.y > 0.0 && vis > 0.004) {
    let q = p + L * (shadowU.params.y * gShadowLift);
    let r = tallPenumbra(q, N, L, rotation);
    if (r > 0.0) { vis = min(vis, shadowCascadeFast(1, q, N, L, rotation, r)); }
  }
  if (fade > 0.0) {
    if (ci + 1 < ${CASCADES}) { vis = mix(vis, shadowCascadeFast(ci + 1, p, N, L, rotation, max(1.6, shadowU.params.z * 0.14)), fade); }
    else { return vec2f(vis, 1.0 - fade); }
  }
  return vec2f(vis, 1.0);
}
// How much stands between p and the sun along the sun's ray, in metres, from the finest cascade holding p: the
// distance from the first occluder the cascade recorded to p, over a small rotated 2 x 2 footprint (0 where lit).
// Thin things (needles, blades, leaves) pass sunlight on through this much of themselves.
fn sunThickness(p: vec3f, noise: f32) -> f32 {
  for (var i = 0; i < ${CASCADES}; i++) {
    let s = shadowU.sphere[i];
    if (distance(p, s.xyz) >= s.w * 0.94) { continue; }
    if (i == 0 && shadowU.params.y > 0.0) { continue; }           // (no foliage in the first cascade)
    let c = shadowU.vp[i] * vec4f(p, 1.0);
    let uv = c.xy * vec2f(0.5, -0.5) + 0.5;
    if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0))) { return 0.0; }
    let res = shadowU.params.x;
    let maxI = vec2i(i32(res) - 1);
    let a = noise * TAU;
    let o1 = vec2f(cos(a), sin(a)) * 1.5; let o2 = vec2f(-o1.y, o1.x);
    var t = 0.0;
    t += max(c.z - textureLoad(shadowTex, clamp(vec2i(uv * res + o1), vec2i(0), maxI), i, 0), 0.0);
    t += max(c.z - textureLoad(shadowTex, clamp(vec2i(uv * res - o1), vec2i(0), maxI), i, 0), 0.0);
    t += max(c.z - textureLoad(shadowTex, clamp(vec2i(uv * res + o2), vec2i(0), maxI), i, 0), 0.0);
    t += max(c.z - textureLoad(shadowTex, clamp(vec2i(uv * res - o2), vec2i(0), maxI), i, 0), 0.0);
    return t * 0.25 * shadowU.info[i].y;
  }
  return 0.0;
}
fn shadowBiasPos(ci: i32, p: vec3f, N: vec3f, L: vec3f) -> vec3f {
  let texel = shadowU.info[ci].x;
  let ndl = sat(dot(N, L));
  let nb = select(1.0, 0.4, ci >= 2);
  return p + N * texel * nb * (1.2 + 2.6 * (1.0 - ndl)) + L * texel * 0.6 * nb;
}
// Receiver-plane correction, for the orthographic sun projection. XY map to half
// the cascade extent, with V inverted. Cap slopes at grazing angles and leave
// two-sided leaf cards on their original depth.
fn sunDepthGradient(ci: i32, N: vec3f, L: vec3f) -> vec2f {
  let radius = shadowU.sphere[ci].w;
  let depthRange = shadowU.info[ci].y;
  let local = (shadowU.vp[ci] * vec4f(N, 0.0)).xy * radius;
  return vec2f(1.0, -1.0) * local * (2.0 * radius * gShadowLift / (depthRange * max(dot(N, L), 0.18)));
}
// Fast 6-tap rotated PCF for the second cascade's answer (saves 17 taps vs full PCSS): the narrow overlap blend band, and
// the tree crowns over the first cascade. radius: in texels.
fn shadowCascadeFast(ci: i32, p: vec3f, N: vec3f, L: vec3f, rotation: mat2x2f, radius: f32) -> f32 {
  let c = shadowU.vp[ci] * vec4f(shadowBiasPos(ci, p, N, L), 1.0);
  let uv = c.xy * vec2f(0.5, -0.5) + 0.5;
  if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0) { return 1.0; }
  let r = radius / shadowU.params.x;
  let grad = sunDepthGradient(ci, N, L);
  var sum = 0.0;
  if (gShadowSwept) {
    for (var i = 0; i < MAX_TAPS; i++) {
      let o = rotation * FILTER_DIRS[i] * (sqrt((f32(i) + 0.5) / f32(MAX_TAPS)) * r);
      sum += textureSampleCompareLevel(shadowTex, shadowCmp, uv + o, ci, c.z + dot(grad, o));
    }
    return sum / f32(MAX_TAPS);
  }
  for (var i = 0; i < 6; i++) {
    let o = rotation * OVERLAP_DISK[i] * r;
    sum += textureSampleCompareLevel(shadowTex, shadowCmp, uv + o, ci, c.z + dot(grad, o));
  }
  return sum / 6.0;
}
// Filter radius (second cascade's texels) for the tall casters over p, from the mean gap to them in five taps, or that
// of a crown some 16 m up where the taps meet nothing. The second cascade holds everything, and the first has already
// drawn all but the crowns at a quarter of the texel: a tap that meets what the first one holds at the same place does
// not count, and where they all do the answer is -1, no second lookup. (Taking the darker of the two put the second
// cascade's coarse steps back into the shadow edge of every roof.) The two are compared texel by texel, not by the mean
// gap round p: a crown hangs among its own branches, and those are in both.
fn tallPenumbra(p: vec3f, N: vec3f, L: vec3f, rotation: mat2x2f) -> f32 {
  let q = shadowBiasPos(1, p, N, L);
  let c = shadowU.vp[1] * vec4f(q, 1.0);
  let c0 = shadowU.vp[0] * vec4f(q, 1.0);
  let res = shadowU.params.x;
  let at = (c.xy * vec2f(0.5, -0.5) + 0.5) * res;
  let at0 = (c0.xy * vec2f(0.5, -0.5) + 0.5) * res;
  let finer = shadowU.info[1].x / shadowU.info[0].x;              // (the cascades share their axes)
  let maxI = vec2i(i32(res) - 1);
  let o1 = rotation * vec2f(2.0, 0.0); let o2 = vec2f(-o1.y, o1.x);
  let taps = array<vec2f, 5>(vec2f(0.0), o1, -o1, o2, -o2);
  let lift = shadowU.params.y * gShadowLift;
  var sum = 0.0; var n = 0.0; var same = 0.0;
  let count = select(5, 17, gShadowSwept);
  for (var i = 0; i < count; i++) {
    var o = vec2f(0.0);
    if (!gShadowSwept) { o = taps[i]; } else if (i > 0) { o = rotation * BLOCKER_DIRS[i - 1] * (sqrt((f32(i) - 0.5) / 16.0) * 3.5); }
    let px = clamp(vec2i(at + o), vec2i(0), maxI);
    let gap = (c.z - textureLoad(shadowTex, px, 1, 0)) * shadowU.info[1].y + lift;
    if (gap < lift + 0.2) { continue; }
    let px0 = clamp(vec2i(at0 + (vec2f(px) + 0.5 - at) * finer), vec2i(0), maxI);
    let gap0 = (c0.z - textureLoad(shadowTex, px0, 0, 0)) * shadowU.info[0].y + lift;
    if (abs(gap - gap0) < 0.12 + 0.01 * gap) { same += 1.0; continue; }
    sum += gap; n += 1.0;
  }
  if (n < 0.5 && same > 0.5) { return -1.0; }
  return clamp(select(16.0, sum / max(n, 1.0), n > 0.5) * shadowU.params.w * 0.5 / shadowU.info[1].x, 1.25, 5.0);
}
fn shadowCascade(ci: i32, p: vec3f, N: vec3f, L: vec3f, rotation: mat2x2f) -> f32 {
  let texel = shadowU.info[ci].x;
  let c = shadowU.vp[ci] * vec4f(shadowBiasPos(ci, p, N, L), 1.0);
  let uv = c.xy * vec2f(0.5, -0.5) + 0.5;
  if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0) { return 1.0; }
  let res = shadowU.params.x;
  // Blocker search with texel-consistent depth bias (no constant-offset peter-panning) and center tap.
  let bEps = max(1.5 * texel / shadowU.info[ci].y, 1e-5);
  let searchR = min(shadowU.params.z * 0.65, 0.36 / texel) / res;
  let maxI = vec2i(i32(res) - 1);
  let grad = sunDepthGradient(ci, N, L);
  var blockSum = 0.0; var blockN = 0.0;
  let dc = textureLoad(shadowTex, clamp(vec2i(uv * res), vec2i(0), maxI), ci, 0);
  if (dc < c.z - bEps) { blockSum += dc; blockN += 1.0; }
  let nb = select(clamp(i32(shadowU.info[ci].z), 4, MAX_TAPS), MAX_TAPS, gShadowSwept);
  let nf = select(clamp(i32(shadowU.info[ci].w), 4, MAX_TAPS), MAX_TAPS, gShadowSwept);
  for (var i = 0; i < nb; i++) {
    let o = rotation * BLOCKER_DIRS[i] * (sqrt((f32(i) + 0.5) / f32(nb)) * searchR);
    let pixel = clamp(vec2i((uv + o) * res), vec2i(0), maxI);
    let dz = textureLoad(shadowTex, pixel, ci, 0);
    let receiver = c.z + dot(grad, (vec2f(pixel) + 0.5) / res - uv);
    if (dz < min(1.0, receiver) - bEps) { blockSum += dz + (c.z - receiver); blockN += 1.0; }
  }
  // Soft fallback: verify center with hardware 2x2 PCF before early-out so thin casters never pepper-flicker.
  var radius: f32;
  if (blockN < 0.5) {
    let cPcf = textureSampleCompareLevel(shadowTex, shadowCmp, uv, ci, c.z);
    if (cPcf >= 0.999) { return 1.0; }
    radius = 1.5 / res;
  } else {
    let gap = max(c.z - blockSum / blockN, 0.0) * shadowU.info[ci].y;
    let penumbra = gap * shadowU.params.w;
    radius = clamp(penumbra * 0.5 / texel, 1.25, shadowU.params.z) / res;
  }
  var sum = 0.0;
  for (var i = 0; i < nf; i++) {
    let o = rotation * FILTER_DIRS[i] * (sqrt((f32(i) + 0.5) / f32(nf)) * radius);
    sum += textureSampleCompareLevel(shadowTex, shadowCmp, uv + o, ci, c.z + dot(grad, o));
  }
  return sum / f32(nf);
}`;

// Puts a cached far cascade back under a moving caster's footprint (a scissor rect): the cached depth, written as is.
const RESTORE_WGSL = /* wgsl */`
@group(0) @binding(0) var cacheLayer: texture_depth_2d;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @builtin(frag_depth) f32 {
  return textureLoad(cacheLayer, vec2i(pos.xy), 0);
}`;

const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

class Shadows {
  constructor(View, resolution = 2048) {
    this.splits = [0.1, 14, 52, 220, 750];
    this.views = [];
    for (let i = 0; i < CASCADES; i++) this.views.push(new View('shadow' + i));
    // Far cascades keep their static casters in a cache that is re-rendered on a stagger (cascade 1
    // every 1/30 s, the others every 1/15 s of frame time, one a frame); moving casters (cars) are drawn
    // over the cache every frame, with the matrix the cache was rendered with. 0 = every cascade live.
    this.cacheFrom = 1;
    // PCSS taps per cascade: [blocker search, filter]. The far cascades' penumbrae are a texel or two wide.
    this.taps = [[12, 16], [8, 14], [8, 14], [8, 14]];
    // World point the live cascades' texel grid is tied to (the followed car at speed), or null for the world itself.
    // A shadow map places an edge to the nearest texel. Snapped to the world, the texels stand still under the
    // scenery, so its shadows do not crawl as the camera moves, but a car at speed lands on a different part of a
    // texel every frame and the shadows it casts on its own bodywork wobble by up to a texel, which from the chase
    // camera is several pixels and from the cockpit dozens. Snapped to the car instead, its own shadows hold still,
    // and it is the road's that shift under it, where at that speed nothing can be seen of it.
    this.anchor = null;
    // The first cascade that holds tree crowns and other tall soft casters (0: all of them do), and how far toward
    // the sun a caster must stand for the cascades before it to leave it to that one (see the head of this file).
    this.tallFrom = 1; this.lift = 2.5;
    this.prevRects = [];        // per cached layer: last frame's moving casters' footprints in it (texel rects)
    this.setResolution(resolution);
    this.data = new Float32Array(CASCADES * 16 + CASCADES * 8 + 4);
    this.ubo = uniformBuffer('shadows', this.data.byteLength);
    this._world = m4.create(); this._proj = m4.create();
    this._fwd = new Float32Array(3); this._up = new Float32Array(3);
    this._xAxis = new Float32Array(3); this._yAxis = new Float32Array(3); this._eye = new Float32Array(3);
    this._last = Array.from({ length: CASCADES }, () => ({ valid: false, n: 0, f: 0, res: 0, back: 0, r: 0, tan: 0, time: 0, sun: new Float32Array(3), pos: new Float32Array(3), fwd: new Float32Array(3) }));
    this._fpBufs = Array.from({ length: CASCADES }, () => ({ flip: 0, a: [], b: [] }));
    this.casterDistance = 700;      // how far toward the sun casters are kept
  }

  // Every cascade is rendered afresh next frame (the cached ones too).
  invalidate() {
    this.refresh = new Array(CASCADES).fill(true);
    if (this._last) for (const l of this._last) l.valid = false;
  }

  // (Re)creates the cascade array (and the cache, for the cascades from cacheFrom on). Everything that bound the old
  // views must rebind (the renderer arranges it).
  setResolution(resolution, cacheFrom = this.cacheFrom) {
    if (this.tex && this.res === resolution && this.cacheFrom === cacheFrom) return false;
    if (this.tex) this.tex.destroy();
    this.res = resolution; this.cacheFrom = cacheFrom;
    this.tex = texture('shadow-cascades', SHADOW_FORMAT, resolution, resolution, { layers: CASCADES, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    this.layerViews = [];
    for (let i = 0; i < CASCADES; i++) this.layerViews.push(this.tex.createView({ dimension: '2d', baseArrayLayer: i, arrayLayerCount: 1 }));
    // (one cache layer per cached cascade: cache layer i - cacheFrom holds cascade i)
    if (this.cache) this.cache.destroy();
    const nc = Math.max(1, CASCADES - (this.cacheFrom || CASCADES));
    this.cache = texture('shadow-cache', SHADOW_FORMAT, resolution, resolution, { layers: nc, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING });
    this.cacheViews = [];
    for (let i = 0; i < nc; i++) this.cacheViews.push(this.cache.createView({ dimension: '2d', baseArrayLayer: i, arrayLayerCount: 1 }));
    this.prevRects = [];
    this._restoreGroups();
    this.invalidate();
    this.arrayView = this.tex.createView({ dimension: '2d-array' });
    return true;
  }

  // The pipeline that restores a cached layer under last frame's moving casters (renderer.js), so a frame whose cache
  // was not re-rendered need not copy the whole layer back (at 4096 texels, ~64 MB a layer: 0.5 ms a frame).
  async init() {
    this.restorePipe = await renderPipeline({
      label: 'shadow-restore', layout: 'auto',
      vertex: { module: shader('shadow-restore', RESTORE_WGSL), entryPoint: 'vs' },
      fragment: { module: shader('shadow-restore', RESTORE_WGSL), entryPoint: 'fs', targets: [] },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: SHADOW_FORMAT, depthWriteEnabled: true, depthCompare: 'always' },
    });
    this._restoreGroups();
  }
  _restoreGroups() {
    if (!this.restorePipe || !this.cacheViews) { this.restoreGroups = null; return; }
    this.restoreGroups = this.cacheViews.map((v) => gpu.device.createBindGroup({ label: 'shadow-restore', layout: this.restorePipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: v }] }));
  }
  // Texel rects [x, y, w, h] covering spheres ([x, y, z, r] each, world) in cascade i as it is set now.
  // Alternates two reusable pools per cascade so `prevRects` stays intact without per-frame allocations.
  footprints(i, spheres) {
    const vp = this.views[i].viewProj, res = this.res;
    const pool = this._fpBufs[i];
    const out = pool.flip ? pool.b : pool.a;
    pool.flip ^= 1;
    let count = 0;
    const k = Math.hypot(vp[0], vp[4], vp[8]) * 0.5 * res;          // texels per metre (orthographic)
    for (let s = 0; s < spheres.length; s += 4) {
      const x = spheres[s], y = spheres[s + 1], z = spheres[s + 2];
      const u = (vp[0] * x + vp[4] * y + vp[8] * z + vp[12]) * 0.5 * res + 0.5 * res;
      const v = 0.5 * res - (vp[1] * x + vp[5] * y + vp[9] * z + vp[13]) * 0.5 * res;
      const rt = spheres[s + 3] * k + 2;
      const x0 = Math.max(0, Math.floor(u - rt)), y0 = Math.max(0, Math.floor(v - rt));
      const x1 = Math.min(res, Math.ceil(u + rt)), y1 = Math.min(res, Math.ceil(v + rt));
      if (x1 > x0 && y1 > y0) {
        let r = out[count];
        if (!r) r = out[count] = [0, 0, 0, 0];
        r[0] = x0; r[1] = y0; r[2] = x1 - x0; r[3] = y1 - y0;
        count++;
      }
    }
    out.length = count;
    return out;
  }

  // main: the main View (already set for this frame); sunDir: unit vector toward the sun; time: the renderer's clock (s)
  update(main, sunDir, tanX, tanY, time) {
    const fwd = this._fwd, up = this._up, xAxis = this._xAxis, yAxis = this._yAxis, eye = this._eye;
    fwd[0] = -main.world[8]; fwd[1] = -main.world[9]; fwd[2] = -main.world[10];
    const d = this.data;
    // light basis: looks along -sunDir
    if (Math.abs(sunDir[1]) > 0.98) { up[0] = 1; up[1] = 0; up[2] = 0; } else { up[0] = 0; up[1] = 1; up[2] = 0; }
    const zAxis = sunDir;
    v3.normalize(xAxis, v3.cross(xAxis, up, zAxis));
    v3.cross(yAxis, zAxis, xAxis);
    // The cached cascade to render again, one a frame as each draws the whole static world: the one furthest past its
    // due by age, by how far the camera went (1/20 of its radius), turned (4 degrees) or zoomed (3%). What a late one
    // no longer covers, the next one out does. Only a map of another place, lens or sun (a cut) does not wait its turn.
    let next = -1, most = 1;
    for (let i = 0; i < CASCADES; i++) {
      this.refresh[i] = !this.cacheFrom || i < this.cacheFrom;
      if (this.refresh[i]) continue;
      const L = this._last[i], P = main.pos;
      const late = !L.valid ? Infinity : Math.max((time - L.time + 1e-4) * 60 / (i === this.cacheFrom ? 2 : 4),
        Math.hypot(P[0] - L.pos[0], P[1] - L.pos[1], P[2] - L.pos[2]) / (0.05 * L.r),
        Math.acos(Math.min(1, dot3(fwd, L.fwd))) / 0.07, Math.abs(L.tan - tanX - tanY) / (0.03 * L.tan));
      this.refresh[i] = late > 6 || L.n !== this.splits[i] || L.f !== this.splits[i + 1] || L.res !== this.res
        || L.back !== this.casterDistance || dot3(L.sun, sunDir) < 0.999995;
      if (this.refresh[i]) next = -2;
      else if (late >= most && next > -2) { most = late; next = i; }
    }
    if (next >= 0) this.refresh[next] = true;
    for (let i = 0; i < CASCADES; i++) {
      if (!this.refresh[i]) continue;
      const n = this.splits[i], f = this.splits[i + 1], L = this._last[i];
      // bounding sphere of the frustum slice (independent of camera rotation)
      const k = tanX * tanX + tanY * tanY, sk = Math.sqrt(k);
      const c = Math.min(f, 0.5 * (f + n) * (1 + k));
      // (the slice's near corners kept within 0.9 of the radius: the cascades are chosen at 0.94 of it, and the
      // camera sits on the plain fit's surface)
      const radius = Math.ceil(Math.max(Math.hypot(f - c, f * sk), Math.hypot(c - n, n * sk) / 0.9) * 16) / 16;
      const cx = main.pos[0] + fwd[0] * c, cy = main.pos[1] + fwd[1] * c, cz = main.pos[2] + fwd[2] * c;
      // snap the centre to whole texels in light space so the map does not shimmer as the camera moves (the grid's
      // origin: the world's, or the anchor's for the cascades rendered afresh every frame)
      const texel = (2 * radius) / this.res;
      let lx = cx * xAxis[0] + cy * xAxis[1] + cz * xAxis[2];
      let ly = cx * yAxis[0] + cy * yAxis[1] + cz * yAxis[2];
      const lz = cx * zAxis[0] + cy * zAxis[1] + cz * zAxis[2];
      let ox = 0, oy = 0;
      const A = this.anchor;
      if (A && !(this.cacheFrom && i >= this.cacheFrom)) {
        ox = A[0] * xAxis[0] + A[1] * xAxis[1] + A[2] * xAxis[2]; oy = A[0] * yAxis[0] + A[1] * yAxis[1] + A[2] * yAxis[2];
        ox -= Math.round(ox / texel) * texel; oy -= Math.round(oy / texel) * texel;
      }
      lx = Math.round((lx - ox) / texel) * texel + ox; ly = Math.round((ly - oy) / texel) * texel + oy;
      const sx = xAxis[0] * lx + yAxis[0] * ly + zAxis[0] * lz, sy = xAxis[1] * lx + yAxis[1] * ly + zAxis[1] * lz, sz = xAxis[2] * lx + yAxis[2] * ly + zAxis[2] * lz;
      const back = this.casterDistance;
      eye[0] = sx + zAxis[0] * back; eye[1] = sy + zAxis[1] * back; eye[2] = sz + zAxis[2] * back;
      m4.fromBasis(this._world, xAxis, yAxis, zAxis, eye);
      const depthRange = back + radius;
      m4.ortho(this._proj, -radius, radius, -radius, radius, 0, depthRange);
      const view = this.views[i];
      view.first = true;                                     // no motion vectors needed in shadow passes
      view.set(this._world, this._proj, 0, 0, this.res, this.res, 0);
      // LOD and morphing must match the main view
      const vd = view.data;
      vd[V.pad + 3] = i < this.tallFrom ? 1 : 0;             // (pad.w: this cascade leaves the crowns out, trees.js)
      vd.set(main.data.subarray(V.camPos, V.camPos + 4), V.camPos);
      vd.set(main.data.subarray(V.wind, V.wind + 4), V.wind);
      view.upload();
      d.set(view.viewProj, i * 16);
      const so = CASCADES * 16 + i * 4, io = CASCADES * 20 + i * 4;
      d[so] = sx; d[so + 1] = sy; d[so + 2] = sz; d[so + 3] = radius;
      d[io] = texel; d[io + 1] = depthRange;
      L.valid = true; L.n = n; L.f = f; L.res = this.res; L.back = back; L.r = radius; L.tan = tanX + tanY; L.time = time;
      L.sun[0] = sunDir[0]; L.sun[1] = sunDir[1]; L.sun[2] = sunDir[2];
      L.pos[0] = main.pos[0]; L.pos[1] = main.pos[1]; L.pos[2] = main.pos[2];
      L.fwd[0] = fwd[0]; L.fwd[1] = fwd[1]; L.fwd[2] = fwd[2];
    }
    for (let i = 0; i < CASCADES; i++) { const io = CASCADES * 20 + i * 4; d[io + 2] = this.taps[i][0]; d[io + 3] = this.taps[i][1]; }
    // Cap max PCSS filter radius <= 28 texels so 4096 cascades stay cache-coherent and noise-free.
    const po = CASCADES * 24;
    d[po] = this.res; d[po + 1] = this.tallFrom > 0 ? this.lift : 0; d[po + 2] = Math.min(28, 18 * this.res / 2048); d[po + 3] = 0.0062;
    gpu.device.queue.writeBuffer(this.ubo, 0, d);
  }
}

export { CASCADES, WGSL_SHADOW_U, WGSL_SHADOW_TAP, WGSL_SHADOWS, Shadows };
