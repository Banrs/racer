// Four texel-snapped sun cascades. Reserve the finest for car detail. Tree crowns cast broad penumbras, so
// sample the second map for blockers more than lift metres up-sun and combine the darker result.
import { gpu, texture, storageBuffer, uniformBuffer, bindGroup, shader, renderPipeline, computePassPipeline } from '../gpu/device.js';
import { m4, v3 } from '../core/math.js';
import { sunDepth, V } from './common.js';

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

// A shorter Vogel sequence uses the same offsets, scaled once per
// disk by sqrt(MAX_TAPS / n) to keep the sample density constant.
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
const BLOCKER_DIRS = ${vogelDisk(MAX_TAPS, 1.3)};
const FILTER_DIRS = ${vogelDisk(MAX_TAPS, 0)};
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
    let o = rotation * FILTER_DIRS[i] * r + way.xy * vec2f(0.5, -0.5) * t;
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
      let o = rotation * FILTER_DIRS[i] * r;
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
// Estimate the penumbra in second-map texels from five blocker gaps (16 m crown if none hit). Reject matching
// depths per tap to keep roof edges sharp without rejecting foliage near branches. Return −1 to skip when every
// tap matches.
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
    if (!gShadowSwept) { o = taps[i]; } else if (i > 0) { o = rotation * BLOCKER_DIRS[i - 1] * (sqrt(f32(MAX_TAPS) / 16.0) * 3.5); }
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
  let searchR = min(shadowU.params.z * 0.65, 0.36 / texel);
  let maxI = vec2i(i32(res) - 1);
  let grad = sunDepthGradient(ci, N, L);
  var separation = 0.0; var blockN = 0.0;
  let dc = textureLoad(shadowTex, clamp(vec2i(uv * res), vec2i(0), maxI), ci, 0);
  if (dc < c.z - bEps) { separation += c.z - dc; blockN += 1.0; }
  let nb = select(clamp(i32(shadowU.info[ci].z), 4, MAX_TAPS), MAX_TAPS, gShadowSwept);
  let nf = select(clamp(i32(shadowU.info[ci].w), 4, MAX_TAPS), MAX_TAPS, gShadowSwept);
  let disk = rotation * (searchR * sqrt(f32(MAX_TAPS) / f32(nb)));
  // Accumulate the separation at the sampled texel, preserving small
  // gaps that disappear in the difference of two large depth sums.
  let coord = uv * res; let slope = grad / res;
  for (var i = 0; i < nb; i++) {
    let o = disk * BLOCKER_DIRS[i];
    let pixel = clamp(vec2i(coord + o), vec2i(0), maxI);
    let dz = textureLoad(shadowTex, pixel, ci, 0);
    let receiver = c.z + dot(slope, vec2f(pixel) + 0.5 - coord);
    if (dz < min(1.0, receiver) - bEps) { separation += receiver - dz; blockN += 1.0; }
  }
  // Soft fallback: verify center with hardware 2x2 PCF before early-out so thin casters never pepper-flicker.
  var radius: f32;
  if (blockN < 0.5) {
    let cPcf = textureSampleCompareLevel(shadowTex, shadowCmp, uv, ci, c.z);
    if (cPcf >= 0.999) { return 1.0; }
    radius = 1.5 / res;
  } else {
    let gap = separation / blockN * shadowU.info[ci].y;
    let penumbra = gap * shadowU.params.w;
    radius = clamp(penumbra * 0.5 / texel, 1.25, shadowU.params.z) / res;
  }
  var sum = 0.0;
  let filterDisk = rotation * (radius * sqrt(f32(MAX_TAPS) / f32(nf)));
  for (var i = 0; i < nf; i++) {
    let o = filterDisk * FILTER_DIRS[i];
    sum += textureSampleCompareLevel(shadowTex, shadowCmp, uv + o, ci, c.z + dot(grad, o));
  }
  return sum / f32(nf);
}`;

// Back up each 16×16 static depth tile once, before any car enters. Untouched tiles stay pristine until the
// next static refresh, so new tiles can be saved before restoring old ones.
const TILE = 16;
const TILES = /* wgsl */`
const T = ${TILE}u;
struct List { side: u32, first: u32, ids: array<u32> }
@group(0) @binding(0) var<storage, read> tiles: List;
fn origin(i: u32) -> vec2u {
  let t = tiles.ids[i];
  return vec2u(t % tiles.side, t / tiles.side) * T;
}
fn offset(i: u32, px: vec2u) -> u32 {
  return (i * T * T + (px.y % T) * T + px.x % T) >> 1u;
}`;
// Store horizontal pairs. UNORM16 round-trips through f32 exactly enough
// to repack all 65,536 codes, including the clear value.
const SAVE = (compact) => TILES + /* wgsl */`
@group(0) @binding(1) var<storage, read_write> saved: array<${compact ? 'u32' : 'vec2f'}>;
@group(0) @binding(2) var layer: texture_depth_2d;
@compute @workgroup_size(${TILE / 2}, ${TILE})
fn save(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_id) px: vec3u) {
  let i = tiles.first + g.x;
  let at = origin(i) + vec2u(px.x * 2u, px.y);
  let pair = vec2f(textureLoad(layer, at, 0), textureLoad(layer, at + vec2u(1, 0), 0));
  saved[offset(i, at)] = ${compact ? 'pack2x16unorm(pair)' : 'pair'};
}`;
const RESTORE = (compact) => TILES + /* wgsl */`
@group(0) @binding(1) var<storage, read> saved: array<${compact ? 'u32' : 'vec2f'}>;
struct V { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) slot: u32 }
@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> V {
  let p = origin(i) + vec2u(v & 1u, v >> 1u) * T;
  let uv = vec2f(p) / f32(tiles.side * T);
  return V(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), i);
}
@fragment fn fs(in: V) -> @builtin(frag_depth) f32 {
  let p = vec2u(in.pos.xy);
  let pair = saved[offset(in.slot, p)];
  return ${compact ? 'unpack2x16unorm(pair)' : 'pair'}[p.x & 1u];
}`;

class ShadowTiles {
  constructor(sh, i) {
    const side = sh.res / TILE, cells = side * side;
    // The nearer cache covers the pack. Its projected area falls rapidly with range.
    this.cap = Math.min(cells, Math.max(192, Math.ceil(cells / (4 ** i))));
    this.seen = new Uint8Array(cells);
    this.list = new Uint32Array(2 + this.cap);
    this.list[0] = side;
    this.count = 0;
    this.ids = storageBuffer('shadow-tiles', this.list.byteLength);
    this.saved = storageBuffer('shadow-depth', this.cap * TILE * TILE * (sh.compact ? 2 : 4));
    this.saveGroup = bindGroup(sh.savePipe, 0, [this.ids, this.saved, sh.layerViews[i]]);
    this.restoreGroup = bindGroup(sh.restorePipe, 0, [this.ids, this.saved]);
  }

  destroy() { this.ids.destroy(); this.saved.destroy(); }

  // Conservative projection of moving caster spheres into the cached light matrix.
  // Unknown bounds or an exceptionally tight zoom make this layer live next frame.
  save(enc, sh, i, spheres) {
    if (sh.refresh[i]) { this.seen.fill(0); this.count = 0; }
    this.restoreCount = this.count;
    this.overflow = !spheres;
    if (!spheres) return;
    const vp = sh.views[i].viewProj, side = this.list[0], half = side / 2;
    const k = Math.hypot(vp[0], vp[4], vp[8]) * half;
    let count = this.count;
    for (let s = 0; s < spheres.length; s += 4) {
      const x = spheres[s], y = spheres[s + 1], z = spheres[s + 2];
      const u = (1 + vp[0] * x + vp[4] * y + vp[8] * z + vp[12]) * half;
      const v = (1 - vp[1] * x - vp[5] * y - vp[9] * z - vp[13]) * half;
      const r = spheres[s + 3] * k + 2 / TILE;
      const l = Math.max(0, Math.floor(u - r)), t = Math.max(0, Math.floor(v - r));
      const right = Math.min(side, Math.ceil(u + r)), bottom = Math.min(side, Math.ceil(v + r));
      for (let j = t; j < bottom; j++) for (let a = l; a < right; a++) {
        const id = j * side + a;
        if (this.seen[id]) continue;
        if (count === this.cap) { this.overflow = true; return; }
        this.seen[id] = 1;
        this.list[2 + count++] = id;
      }
    }
    if (count === this.count) return;
    this.list[1] = this.count;
    gpu.device.queue.writeBuffer(this.ids, 0, this.list, 0, count + 2);
    const pass = enc.beginComputePass({ label: 'shadow-save' });
    pass.setPipeline(sh.savePipe); pass.setBindGroup(0, this.saveGroup);
    pass.dispatchWorkgroups(count - this.count); pass.end();
    this.count = count;
  }
}

class Shadows {
  constructor(View, resolution = 2048) {
    this.splits = [0.1, 14, 52, 220, 750];
    this.views = [];
    for (let i = 0; i < CASCADES; i++) this.views.push(new View('shadow' + i));
    // Keep the far scenery between updates. Redraw cars every frame
    // with the matrix that produced the cached layer. 0 keeps all live.
    this.cacheFrom = 1;
    // PCSS taps per cascade: [blocker search, filter]. The far cascades' penumbrae are a texel or two wide.
    this.taps = [[12, 16], [8, 14], [8, 14], [8, 14]];
    // At speed, snap the live grid to the followed car to stabilise fine cockpit shadows. Null anchors to the
    // world for stationary shots.
    this.anchor = null;
    // The first cascade that holds tree crowns and other tall soft casters (0: all of them do), and how far toward
    // the sun a caster must stand for the cascades before it to leave it to that one (see the head of this file).
    this.tallFrom = 1; this.lift = 2.5;
    this.tiles = [];
    this.setResolution(resolution);
    this.data = new Float32Array(CASCADES * 16 + CASCADES * 8 + 4);
    this.ubo = uniformBuffer('shadows', this.data.byteLength);
    this._world = m4.create(); this._proj = m4.create();
    this._fwd = new Float32Array(3); this._up = new Float32Array(3);
    this._xAxis = new Float32Array(3); this._yAxis = new Float32Array(3); this._eye = new Float32Array(3);
    this._last = this.views.map(() => ({ sun: new Float32Array(3) }));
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
    this.format = sunDepth();
    this.compact = this.format === 'depth16unorm';
    this.tex = texture('shadow-cascades', this.format, resolution, resolution, { layers: CASCADES, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.layerViews = [];
    for (let i = 0; i < CASCADES; i++) this.layerViews.push(this.tex.createView({ dimension: '2d', baseArrayLayer: i, arrayLayerCount: 1 }));
    this.arrayView = this.tex.createView({ dimension: '2d-array' });
    this._cache();
    this.invalidate();
    return true;
  }

  async init() {
    const module = shader('shadow-restore', RESTORE(this.compact));
    [this.savePipe, this.restorePipe] = await Promise.all([
      computePassPipeline('shadow-save', SAVE(this.compact), 'save'),
      renderPipeline({
        label: 'shadow-restore', layout: 'auto',
        vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [] },
        primitive: { topology: 'triangle-strip' },
        depthStencil: { format: this.format, depthWriteEnabled: true, depthCompare: 'always' },
      }),
    ]);
    this._cache();
  }

  _cache() {
    for (const t of this.tiles) t?.destroy();
    this.tiles = this.layerViews.map((_, i) => this.restorePipe && this.cacheFrom && i >= this.cacheFrom ? new ShadowTiles(this, i) : null);
  }

  // A wide field of view can put receivers past the ordinary caster limit.
  // Keep the whole slice plus 90 m for local relief. CPU culling can still
  // omit distant objects too high to shade it at this sun elevation.
  casterReach(radius, sinE = 0.02) {
    return Math.min(Math.max(this.casterDistance, radius + 90), radius + 90 / Math.max(sinE, 0.02));
  }
  update(main, sunDir, tanX, tanY, time) {
    const fwd = this._fwd, up = this._up, xAxis = this._xAxis, yAxis = this._yAxis, eye = this._eye;
    fwd[0] = -main.world[8]; fwd[1] = -main.world[9]; fwd[2] = -main.world[10];
    const d = this.data;
    // light basis: looks along -sunDir
    if (Math.abs(sunDir[1]) > 0.98) { up[0] = 1; up[1] = 0; up[2] = 0; } else { up[0] = 0; up[1] = 1; up[2] = 0; }
    const zAxis = sunDir;
    v3.normalize(xAxis, v3.cross(xAxis, up, zAxis));
    v3.cross(yAxis, zAxis, xAxis);
    // Fit the current frustum even when reusing a cached layer. Rank the
    // maps by lost coverage and estimated motion on their own texel grids.
    const k = tanX * tanX + tanY * tanY, sk = Math.sqrt(k);
    const speed = 0.25 * main.data[V.wind + 2]; // m/s near the 95th percentile of mainSwayG
    const maxFilter = Math.min(28, 18 * this.res / 2048), spread = 0.0062;
    let next = -1, most = 1;
    for (let i = 0; i < CASCADES; i++) {
      const n = this.splits[i], f = this.splits[i + 1], L = this._last[i];
      // bounding sphere of the frustum slice (independent of camera rotation)
      const c = Math.min(f, 0.5 * (f + n) * (1 + k));
      // (the slice's near corners kept within 0.9 of the radius: the cascades are chosen at 0.94 of it, and the
      // camera sits on the plain fit's surface)
      const radius = Math.ceil(Math.max(Math.hypot(f - c, f * sk), Math.hypot(c - n, n * sk) / 0.9) * 16) / 16;
      const cx = main.pos[0] + fwd[0] * c, cy = main.pos[1] + fwd[1] * c, cz = main.pos[2] + fwd[2] * c;
      L.x = cx; L.y = cy; L.z = cz; L.r = radius;
      const so = CASCADES * 16 + i * 4, old = d[so + 3], io = CASCADES * 20 + i * 4;
      this.refresh[i] = !this.cacheFrom || i < this.cacheFrom || !L.valid || this.tiles[i]?.overflow
        || n !== L.n || f !== L.f || L.back !== this.casterDistance;
      if (this.refresh[i]) continue;
      const drift = Math.hypot(cx - d[so], cy - d[so + 1], cz - d[so + 2]) + Math.abs(radius - old);
      const angle = Math.hypot(L.sun[0] - zAxis[0], L.sun[1] - zAxis[1], L.sun[2] - zAxis[2]);
      const dt = time - L.time + 1e-4;
      if (drift > 0.30 * old || angle > 0.00316 || dt < 0) { this.refresh[i] = true; continue; }
      // A 20 m tree casts a longer shadow near dusk. Project the change
      // in the light ray and the moving crown onto the map, in metres.
      const travel = angle * 20 / Math.max(0.1, zAxis[1]) + speed * dt;
      // A fast turn can put every map over budget. Raise age to the
      // fourth power to give a late far layer its turn even under load.
      const age = dt / (i === 1 ? 0.05 : i === 2 ? 0.11 : 0.16);
      // (the second map's crowns sway within a penumbra ten times as wide: two thirds of a texel does not show there)
      const late = Math.max(age ** 4, travel / ((i === 1 ? 0.7 : 0.45) * d[io]), drift / (0.06 * old));
      if (late >= most) { most = late; next = i; }
    }
    if (next >= 0) this.refresh[next] = true;
    // At speed the camera leaves a map by its front. The second one, which every wood is drawn into, is laid a little ahead
    // along the way, so that it serves one frame more. The eye stays well inside: that map shades the cabin too.
    const was = this._was ??= [NaN, 0, 0], mx = main.pos[0] - was[0], mz = main.pos[2] - was[2], step = Math.hypot(mx, mz);
    if (this.refresh[1] && this.cacheFrom && step > 0.2 && step < 12 && (mx * fwd[0] + mz * fwd[2]) / step > 0.7) {
      const L = this._last[1], lead = Math.min(0.05 * L.r, L.r - Math.hypot(L.x - main.pos[0], L.y - main.pos[1], L.z - main.pos[2]) - 1);
      if (lead > 0) { L.x += mx / step * lead; L.z += mz / step * lead; }
    }
    was[0] = main.pos[0]; was[1] = main.pos[1]; was[2] = main.pos[2];
    for (let i = 0; i < CASCADES; i++) {
      if (!this.refresh[i]) continue;
      const L = this._last[i], { x: cx, y: cy, z: cz, r: radius } = L;
      // Snap the live map to the car and cached maps to the world.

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
      // Preserve all receiver depths plus the greatest separation PCSS can
      // distinguish. Beyond it hardware clamps depths but retains silhouettes.
      const reach = radius + 2 * maxFilter * texel / spread;
      const limit = this.casterReach(radius);
      const back = this.compact ? Math.min(reach, limit) : limit;
      eye[0] = sx + zAxis[0] * back; eye[1] = sy + zAxis[1] * back; eye[2] = sz + zAxis[2] * back;
      m4.fromBasis(this._world, xAxis, yAxis, zAxis, eye);
      const depthRange = back + radius;
      m4.ortho(this._proj, -radius, radius, -radius, radius, 0, depthRange);
      const view = this.views[i];
      view.first = true;                                     // no motion vectors needed in shadow passes
      view.set(this._world, this._proj, 0, 0, this.res, this.res, 0);
      // LOD and morphing must match the main view
      const vd = view.data;
      vd.set(main.data.subarray(V.camPos, V.camPos + 4), V.camPos);
      vd.set(main.data.subarray(V.wind, V.wind + 4), V.wind);
      view.upload();
      d.set(view.viewProj, i * 16);
      const so = CASCADES * 16 + i * 4, io = CASCADES * 20 + i * 4;
      d[so] = sx; d[so + 1] = sy; d[so + 2] = sz; d[so + 3] = radius;
      d[io] = texel; d[io + 1] = depthRange;
      L.valid = true; L.n = this.splits[i]; L.f = this.splits[i + 1]; L.back = this.casterDistance; L.time = time;
      L.sun.set(sunDir);
    }
    for (let i = 0; i < CASCADES; i++) { const io = CASCADES * 20 + i * 4; d[io + 2] = this.taps[i][0]; d[io + 3] = this.taps[i][1]; }
    // Cap max PCSS filter radius <= 28 texels so 4096 cascades stay cache-coherent and noise-free.
    const po = CASCADES * 24;
    d[po] = this.res; d[po + 1] = this.tallFrom > 0 ? this.lift : 0; d[po + 2] = maxFilter; d[po + 3] = spread;
    gpu.device.queue.writeBuffer(this.ubo, 0, d);
  }
}

export { CASCADES, WGSL_SHADOW_U, WGSL_SHADOW_TAP, WGSL_SHADOWS, Shadows };
