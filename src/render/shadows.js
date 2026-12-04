// Cascaded shadow maps for the sun: four stable (texel-snapped, rotation-invariant) orthographic cascades.
import { gpu, texture, uniformBuffer } from '../gpu/device.js';
import { m4, v3 } from '../core/math.js';
import { SHADOW_FORMAT, V } from './common.js';

const CASCADES = 4;

const WGSL_SHADOW_U = /* wgsl */`
struct ShadowU {
  vp: array<mat4x4f, ${CASCADES}>,
  sphere: array<vec4f, ${CASCADES}>,     // xyz = world centre, w = radius of each cascade's bounding sphere
  info: array<vec4f, ${CASCADES}>,       // x = world size of one texel, y = depth range (m), z = unused, w = unused
  params: vec4f,               // x = resolution, y = cascade count, z = max filter radius (texels), w = penumbra width per metre of gap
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
      return vec2f(textureSampleCompareLevel(shadowTex, shadowCmp, uv, i, c.z - off.z * info.x / info.y), 1.0);
    }
  }
  return vec2f(1.0, 0.0);
}`;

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
const BLOCKER_DISK = ${vogelDisk(8, 1.3)};
const FILTER_DISK = ${vogelDisk(14, 0)};
// The including shader declares the globals: shadowU (ShadowU), shadowTex (texture_depth_2d_array), shadowCmp (sampler_comparison).
// Sun visibility 0..1 at world position p with geometric normal N. noise in [0, 1).
// x = visibility, y = how far the cascades cover this point (1 inside, fading to 0 at the end of the last one).
fn sunShadowW(p: vec3f, N: vec3f, L: vec3f, noise: f32) -> vec2f {
  var ci = -1;
  var fade = 0.0;
  for (var i = 0; i < ${CASCADES}; i++) {
    let s = shadowU.sphere[i];
    let d = distance(p, s.xyz);
    if (d < s.w * 0.94) { ci = i; fade = smoothstep(s.w * 0.80, s.w * 0.94, d); break; }
  }
  if (ci < 0) { return vec2f(1.0, 0.0); }
  let angle = noise * TAU;
  let spin = vec2f(cos(angle), sin(angle));
  let rotation = mat2x2f(spin, vec2f(-spin.y, spin.x));
  var vis = shadowCascade(ci, p, N, L, rotation);
  if (fade > 0.0) {
    if (ci + 1 < ${CASCADES}) { vis = mix(vis, shadowCascade(ci + 1, p, N, L, rotation), fade); }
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
fn shadowCascade(ci: i32, p: vec3f, N: vec3f, L: vec3f, rotation: mat2x2f) -> f32 {
  let texel = shadowU.info[ci].x;
  let ndl = sat(dot(N, L));
  // normal-offset bias grows at grazing light. In the two far cascades it is a fraction of that in texels: their
  // texels are 8 to 80 cm, the filter there is at its narrowest (so the casters' slope bias covers it), and the
  // full offset lifted the receiver above everything low (barriers, rails, kerbs), whose shadows then only
  // appeared inside the near cascades.
  let nb = select(1.0, 0.4, ci >= 2);
  let pb = p + N * texel * nb * (1.2 + 2.6 * (1.0 - ndl)) + L * texel * 0.6 * nb;
  let c = shadowU.vp[ci] * vec4f(pb, 1.0);
  let uv = c.xy * vec2f(0.5, -0.5) + 0.5;
  if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0) { return 1.0; }
  let res = shadowU.params.x;
  // blocker search for contact-hardening penumbrae
  var blockSum = 0.0; var blockN = 0.0;
  let searchR = min(shadowU.params.z, 0.5 / texel) / res;
  let maxI = vec2i(i32(res) - 1);
  for (var i = 0; i < 8; i++) {
    let o = rotation * BLOCKER_DISK[i] * searchR;
    let dz = textureLoad(shadowTex, clamp(vec2i((uv + o) * res), vec2i(0), maxI), ci, 0);
    if (dz < c.z - 0.00004) { blockSum += dz; blockN += 1.0; }
  }
  if (blockN < 0.5) { return 1.0; }
  let gap = max(c.z - blockSum / blockN, 0.0) * shadowU.info[ci].y;         // metres between blocker and receiver
  let penumbra = gap * shadowU.params.w;                                     // world width
  let radius = clamp(penumbra * 0.5 / texel, 1.1, shadowU.params.z) / res;
  var sum = 0.0;
  for (var i = 0; i < 14; i++) {
    let o = rotation * FILTER_DISK[i] * radius;
    sum += textureSampleCompareLevel(shadowTex, shadowCmp, uv + o, ci, c.z);
  }
  return sum / 14.0;
}`;

class Shadows {
  constructor(View, resolution = 2048) {
    this.splits = [0.1, 13, 44, 150, 520];
    this.views = [];
    for (let i = 0; i < CASCADES; i++) this.views.push(new View('shadow' + i));
    // Far cascades keep their static casters in a cache that is re-rendered on a stagger (cascade 2 every other
    // frame, cascade 3 every fourth, never both in one frame); moving casters (cars) are drawn over a copy of the
    // cache every frame, with the matrix the cache was rendered with. 0 = every cascade live.
    this.cacheFrom = 2;
    this.setResolution(resolution);
    this.data = new Float32Array(CASCADES * 16 + CASCADES * 8 + 4);
    this.ubo = uniformBuffer('shadows', this.data.byteLength);
    this._world = m4.create(); this._proj = m4.create();
    this.casterDistance = 700;      // how far toward the sun casters are kept
    this.frame = 0;
  }

  // Every cascade is rendered afresh next frame (the cached ones too).
  invalidate() { this.refresh = new Array(CASCADES).fill(true); this._last = []; }

  // (Re)creates the cascade array. Everything that bound the old views must rebind (the renderer arranges it).
  setResolution(resolution) {
    if (this.tex && this.res === resolution) return false;
    if (this.tex) this.tex.destroy();
    this.res = resolution;
    this.tex = texture('shadow-cascades', SHADOW_FORMAT, resolution, resolution, { layers: CASCADES, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    this.layerViews = [];
    for (let i = 0; i < CASCADES; i++) this.layerViews.push(this.tex.createView({ dimension: '2d', baseArrayLayer: i, arrayLayerCount: 1 }));
    // (one cache layer per cached cascade: cache layer i - cacheFrom holds cascade i)
    if (this.cache) this.cache.destroy();
    const nc = Math.max(1, CASCADES - (this.cacheFrom || CASCADES));
    this.cache = texture('shadow-cache', SHADOW_FORMAT, resolution, resolution, { layers: nc, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    this.cacheViews = [];
    for (let i = 0; i < nc; i++) this.cacheViews.push(this.cache.createView({ dimension: '2d', baseArrayLayer: i, arrayLayerCount: 1 }));
    this.invalidate();
    this.arrayView = this.tex.createView({ dimension: '2d-array' });
    return true;
  }

  // main: the main View (already set for this frame); sunDir: unit vector toward the sun
  update(main, sunDir, tanX, tanY) {
    const fwd = [-main.world[8], -main.world[9], -main.world[10]];
    const d = this.data;
    // light basis: looks along -sunDir
    const up = Math.abs(sunDir[1]) > 0.98 ? [1, 0, 0] : [0, 1, 0];
    const zAxis = sunDir;                                   // camera "back" axis
    const xAxis = v3.normalize([0, 0, 0], v3.cross([0, 0, 0], up, zAxis));
    const yAxis = v3.cross([0, 0, 0], zAxis, xAxis);
    const fr = ++this.frame;
    for (let i = 0; i < CASCADES; i++) {
      const n = this.splits[i], f = this.splits[i + 1];
      if (this.cacheFrom && i >= this.cacheFrom) {
        // a cached cascade is re-rendered when due, or early when the sun, the splits or the view have moved enough
        // that the old one no longer covers the slice (5% of its radius, or 4 degrees of turn)
        const L = this._last[i], P = main.pos;
        const due = i === this.cacheFrom ? (fr & 1) === 0 : (fr & 3) === 1;
        const stale = !L || L.n !== n || L.f !== f || L.res !== this.res || L.back !== this.casterDistance
          || L.sun[0] * sunDir[0] + L.sun[1] * sunDir[1] + L.sun[2] * sunDir[2] < 0.999995
          || Math.hypot(P[0] - L.pos[0], P[1] - L.pos[1], P[2] - L.pos[2]) > 0.05 * L.r
          || fwd[0] * L.fwd[0] + fwd[1] * L.fwd[1] + fwd[2] * L.fwd[2] < 0.9976 || Math.abs(L.tan - tanX - tanY) > 0.03 * L.tan;
        this.refresh[i] = due || stale;
        if (!this.refresh[i]) continue;
      } else this.refresh[i] = true;
      // bounding sphere of the frustum slice (independent of camera rotation)
      const k = tanX * tanX + tanY * tanY;
      const c = Math.min(f, 0.5 * (f + n) * (1 + k));
      const radius = Math.ceil(Math.hypot(f - c, f * Math.sqrt(k)) * 16) / 16;
      const cx = main.pos[0] + fwd[0] * c, cy = main.pos[1] + fwd[1] * c, cz = main.pos[2] + fwd[2] * c;
      // snap the centre to whole texels in light space so the map does not shimmer as the camera moves
      const texel = (2 * radius) / this.res;
      let lx = cx * xAxis[0] + cy * xAxis[1] + cz * xAxis[2];
      let ly = cx * yAxis[0] + cy * yAxis[1] + cz * yAxis[2];
      const lz = cx * zAxis[0] + cy * zAxis[1] + cz * zAxis[2];
      lx = Math.round(lx / texel) * texel; ly = Math.round(ly / texel) * texel;
      const sx = xAxis[0] * lx + yAxis[0] * ly + zAxis[0] * lz, sy = xAxis[1] * lx + yAxis[1] * ly + zAxis[1] * lz, sz = xAxis[2] * lx + yAxis[2] * ly + zAxis[2] * lz;
      const back = this.casterDistance;
      const eye = [sx + zAxis[0] * back, sy + zAxis[1] * back, sz + zAxis[2] * back];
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
      d.set([sx, sy, sz, radius], CASCADES * 16 + i * 4);
      d.set([texel, depthRange, 0, 0], CASCADES * 16 + CASCADES * 4 + i * 4);
      this._last[i] = { n, f, res: this.res, back, r: radius, sun: [sunDir[0], sunDir[1], sunDir[2]], pos: [main.pos[0], main.pos[1], main.pos[2]], fwd, tan: tanX + tanY };
    }
    // (the widest penumbra is a fixed size in the world, so its radius in texels follows the resolution)
    // penumbra: two thirds of the sun's 0.0093 rad. The blocker search averages a whole crown into one distance,
    // which alone smears the shadow of every branch; the narrower cone gives dappled light back its shape.
    d.set([this.res, CASCADES, 22 * this.res / 2048, 0.0062], CASCADES * 16 + CASCADES * 8);
    gpu.device.queue.writeBuffer(this.ubo, 0, d);
  }
}

export { CASCADES, WGSL_SHADOW_U, WGSL_SHADOW_TAP, WGSL_SHADOWS, Shadows };
