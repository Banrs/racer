// Reflections: every reflective pixel shoots a ray, first through the screen, then through the world.
//
// Hi-Z: a max-depth pyramid of the reversed-Z depth buffer (the closest surface in each cell), built in compute.
// Trace: one ray per pixel, the reflection of a GGX visible-normal sample (Heitz 2018) so rough surfaces get a
// stochastic, roughness-shaped lobe and mirrors a clean ray.
//  1. Screen space: the ray walks the depth pyramid (uv and depth are linear there), climbing levels through empty
//     space and descending where it may hit, and accepts a hit within a thickness band. The radiance comes from the
//     previous frame's lit surfaces at the hit. Exact for everything on screen, vegetation and crowds included.
//  2. World space, for whatever the screen cannot answer (the ray left the screen, went behind something, or met a
//     back face): the ray is traced against the scene itself. WebGPU has no hardware ray tracing, so this is done in
//     the shader: the land as a height field, every car as an instance of the body hierarchy plus four wheel
//     cylinders, the built venue as a bounding-volume hierarchy of its triangles (rtscene.js), the mountains and the
//     forest canopy beyond as the far height pyramid, and the sky with its clouds behind it all. A hit that is itself
//     visible on screen takes its radiance from the previous frame; any other is shaded here from its material: sun
//     through the shadow cascades, sky light, floodlights and headlamps, and its own lamps.
// Temporal pass: reprojects last frame's reflections by the surface's own motion, clamps them to this frame's
// neighbourhood and blends, which turns the stochastic rays into a stable, roughness-blurred image.
// Output: rgb = reflected radiance x confidence, a = confidence. With world tracing the confidence is the roughness
// fade alone; without it (lower tiers) the lighting pass falls back to the environment cube where the screen missed.
// A new render size (Auto's resolution steps) is not a cut: last frame's lit surfaces are resampled into the new
// target (carryLit), so the rays still find what the screen showed. Without them every ray that met a tree, a person
// or the grass (none of which the world trace knows) went on to the sky, and the forest vanished from a wet road for
// a frame at each step, along with the trees' change of detail that the new size brings.
import { gpu, buffer, texture, uniformBuffer, storageBuffer, sampler, bindGroup, entryBindGroup, computePassPipeline, fullscreenPipeline, dispatch2D, clearTextures } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_BRDF, WGSL_VIEW_RAY, WGSL_TEMPORAL, WGSL_BLUE_NOISE, blueNoiseView, MODEL, HDR_FORMAT } from './common.js';
import { WGSL_SHADOW_U, WGSL_SHADOW_TAP } from './shadows.js';
import { WGSL_ATMO, WGSL_DOME_UV, WGSL_SKY_RAD } from './atmosphere.js';
import { WGSL_FARFIELD } from './farfield.js';
import { WGSL_LIGHTS_DIFFUSE } from './lights.js';
import { wgslFog } from './lighting.js';
import { WGSL_VOL_U } from './volumetrics.js';
import { WGSL_CAR_MATERIAL } from './cars.js';
import { MAX_CAR_OCC } from './carProfile.js';
import { WGSL_RT_COMMON, WGSL_WORLD, rtTraceWgsl } from './rtscene.js';
import { WGSL_DDGI_U, WGSL_DDGI_FAST } from './ddgi.js';
import { WGSL_GI_OFFSET } from './gi.js';
import { ZONE } from '../world/carslot.js';

const HIZ_LEVELS = 9, NEAR_ORIGIN = 256;
// Highest far terrain texel plus the near forest's 17 m canopy and rounding margin, cached per terrain array:
// an upward ray above it cannot meet the far land, so it stops marching.
const _farTopCache = new WeakMap();
function farTopHeight(F, T) {
  const fh = F?.tex?.cpu?.farH || T?.cpu?.farH;
  if (!fh || !fh.length) return 4200;
  let v = _farTopCache.get(fh);
  if (v === undefined) {
    let mx = -Infinity;
    for (let i = 0; i < fh.length; i++) { const x = fh[i]; if (x > mx) mx = x; }
    v = Number.isFinite(mx) ? mx + 24.0 : 4200;
    _farTopCache.set(fh, v);
  }
  return v;
}
// Highest near height-map texel plus the upward trace band's 0.3 m bias and a rounding margin: a rising ray above
// it cannot get within the hit band of the terrain, so traceGround stops at once. Cached per terrain array.
const _nearTopCache = new WeakMap();
function nearTopHeight(T) {
  const nh = T?.cpu?.nearH;
  if (!nh || !nh.length) return 1e9;
  let v = _nearTopCache.get(nh);
  if (v === undefined) {
    let mx = -Infinity;
    for (let i = 0; i < nh.length; i++) { const x = nh[i]; if (x > mx) mx = x; }
    v = Number.isFinite(mx) ? mx + 1.3 : 1e9;
    _nearTopCache.set(nh, v);
  }
  return v;
}
// Per-frame broad-phase data: near terrain top, world AABBs of each car's mid-LOD body plus its four wheel
// bounding spheres, and the wheel sphere bounds separately so wheel misses skip the instance fetch and frame.
// Layout: head(4) | box[20](2 vec4 each: min.xyz + valid, max.xyz) | wheel[20*4](center.xyz, radius^2; -1 = none).
const AUX_WORDS = 4 + MAX_CAR_OCC * 2 * 4 + MAX_CAR_OCC * 4 * 4;
function packCarAux(u, C, modelBounds) {
  const n = Math.min(C?.visible ?? 0, MAX_CAR_OCC);
  const B = C?.body, W = C?.wheels, MI = C?.modelIndex;
  const count = C?.count ?? 0;
  const stride = B && count ? B.length / count : 0;
  const wstride = W && count ? W.length / (4 * count) : 0;
  const boxBase = 4, wheelBase = 4 + MAX_CAR_OCC * 2 * 4;
  for (let i = 0; i < n; i++) {
    const bx = boxBase + i * 8, wx = wheelBase + i * 16;
    for (let k = 0; k < 4; k++) { u[wx + k * 4] = 0; u[wx + k * 4 + 1] = 0; u[wx + k * 4 + 2] = 0; u[wx + k * 4 + 3] = -1; }
    const mi = MI ? MI[i] : -1;
    const mb = modelBounds && mi >= 0 && mi < modelBounds.length ? modelBounds[mi] : null;
    const o = i * stride;
    if (!mb || !B || stride < 48 || o + 47 >= B.length) {
      u[bx] = 0; u[bx + 1] = 0; u[bx + 2] = 0; u[bx + 3] = 0; u[bx + 4] = 0; u[bx + 5] = 0; u[bx + 6] = 0; u[bx + 7] = 0;
      continue;
    }
    const r00 = B[o], r01 = B[o + 1], r02 = B[o + 2], tx = B[o + 3];
    const r10 = B[o + 4], r11 = B[o + 5], r12 = B[o + 6], ty = B[o + 7];
    const r20 = B[o + 8], r21 = B[o + 9], r22 = B[o + 10], tz = B[o + 11];
    const cx = (mb[0] + mb[3]) * 0.5, cy = (mb[1] + mb[4]) * 0.5, cz = (mb[2] + mb[5]) * 0.5;
    const hx = (mb[3] - mb[0]) * 0.5, hy = (mb[4] - mb[1]) * 0.5, hz = (mb[5] - mb[2]) * 0.5;
    const px = r00 * cx + r01 * cy + r02 * cz + tx;
    const py = r10 * cx + r11 * cy + r12 * cz + ty;
    const pz = r20 * cx + r21 * cy + r22 * cz + tz;
    const ex = Math.abs(r00) * hx + Math.abs(r01) * hy + Math.abs(r02) * hz;
    const ey = Math.abs(r10) * hx + Math.abs(r11) * hy + Math.abs(r12) * hz;
    const ez = Math.abs(r20) * hx + Math.abs(r21) * hy + Math.abs(r22) * hz;
    let x0 = px - ex, y0 = py - ey, z0 = pz - ez, x1 = px + ex, y1 = py + ey, z1 = pz + ez;
    if (W && wstride >= 48) {
      for (let k = 0; k < 4; k++) {
        const wo = ((k >> 1) * count + i) * 2 * wstride + (k & 1) * wstride;
        if (wo + 25 < W.length) {
          const cwx = W[wo + 3], cwy = W[wo + 7], cwz = W[wo + 11];
          const R = W[wo + 24], Wd = W[wo + 25];
          const rr = Math.sqrt(R * R + Wd * Wd) + 0.04;
          const r2 = rr * rr;
          const wi = wx + k * 4;
          u[wi] = cwx; u[wi + 1] = cwy; u[wi + 2] = cwz; u[wi + 3] = r2;
          if (cwx - rr < x0) x0 = cwx - rr; if (cwy - rr < y0) y0 = cwy - rr; if (cwz - rr < z0) z0 = cwz - rr;
          if (cwx + rr > x1) x1 = cwx + rr; if (cwy + rr > y1) y1 = cwy + rr; if (cwz + rr > z1) z1 = cwz + rr;
        }
      }
    }
    const m = 0.05;
    u[bx] = x0 - m; u[bx + 1] = y0 - m; u[bx + 2] = z0 - m; u[bx + 3] = 1;
    u[bx + 4] = x1 + m; u[bx + 5] = y1 + m; u[bx + 6] = z1 + m; u[bx + 7] = 0;
  }
  return AUX_WORDS;
}

// The broad phase needs just the origin, local up axis and squared radius.
// Keep all 20 together in the ray uniforms. The 192-byte instance records
// (including rig, paint and previous pose) are only needed on a hit.
function packCarBounds(u, C, centre) {
  const n = Math.min(C?.visible ?? 0, MAX_CAR_OCC);
  u[9] = u[0];
  if (!n) return 12;
  const b = C.body, stride = b.length / C.count;
  const compact = centre && n === C.visible;
  let count = 0;
  for (let i = 0; i < n; i++) {
    const o = i * stride, k = 12 + i * 8;
    u[k] = b[o + 3]; u[k + 1] = b[o + 7]; u[k + 2] = b[o + 11]; u[k + 3] = b[o + 25] ** 2;
    u[k + 4] = b[o + 1]; u[k + 5] = b[o + 5]; u[k + 6] = b[o + 9];
    // A traced segment starting near the camera can reach no farther
    // than NEAR_ORIGIN + ray length. Inflate by the banked sphere's
    // centre offset, radius and float rounding. Keep original hit order.
    if (compact) {
      const x = u[k] - centre[0], y = u[k + 1] - centre[1], z = u[k + 2] - centre[2];
      const reach = NEAR_ORIGIN + u[5] + Math.abs(b[o + 25]) + 0.75;
      if (x * x + y * y + z * z <= reach * reach) u[19 + 8 * count++] = i;
      // The eye inside a car's bounding sphere is the cockpit view: its
      // traced rays start on that car, so they try the cars before the land.
      const ex = centre[0] - (u[k] + u[k + 4] * 0.55), ey = centre[1] - (u[k + 1] + u[k + 5] * 0.55), ez = centre[2] - (u[k + 2] + u[k + 6] * 0.55);
      if (ex * ex + ey * ey + ez * ez <= u[k + 3]) u[10] = 1;
    }
  }
  if (compact) u[9] = count;
  return 12 + n * 8;
}

const HIZ_CS = /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
@compute @workgroup_size(16, 16) fn down(@builtin(global_invocation_id) id: vec3u) {
  let od = textureDimensions(dst);
  if (id.x >= od.x || id.y >= od.y) { return; }
  let sd = vec2i(textureDimensions(src)) - 1;
  let p = vec2i(id.xy) * 2;
  // odd source sizes: the last row / column also takes the texel the halving would drop
  let ex = select(1, 2, (sd.x + 1) % 2 == 1 && i32(id.x) == i32(od.x) - 1);
  let ey = select(1, 2, (sd.y + 1) % 2 == 1 && i32(id.y) == i32(od.y) - 1);
  var m = textureLoad(src, p, 0).r;
  m = max(m, textureLoad(src, min(p + vec2i(1, 0), sd), 0).r);
  m = max(m, textureLoad(src, min(p + vec2i(0, 1), sd), 0).r);
  m = max(m, textureLoad(src, min(p + vec2i(1, 1), sd), 0).r);
  if (ex > 1) {
    m = max(m, textureLoad(src, min(p + vec2i(2, 0), sd), 0).r);
    m = max(m, textureLoad(src, min(p + vec2i(2, 1), sd), 0).r);
  }
  if (ey > 1) {
    m = max(m, textureLoad(src, min(p + vec2i(0, 2), sd), 0).r);
    m = max(m, textureLoad(src, min(p + vec2i(1, 2), sd), 0).r);
  }
  if (ex > 1 && ey > 1) { m = max(m, textureLoad(src, min(p + vec2i(2, 2), sd), 0).r); }
  textureStore(dst, vec2i(id.xy), vec4f(m, 0.0, 0.0, 0.0));
}`;
// Build the two largest levels together. Keep the unfiltered depth for
// exact hits, and reduce directly from the same loads. Fold any odd last
// column and row into the final 2x2 footprint, just like the later mips.
const HIZ_COPY_CS = /* wgsl */`
@group(0) @binding(0) var src: texture_depth_2d;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var halfZ: texture_storage_2d<r32float, write>;
fn copyDepth(p: vec2u) -> f32 {
  let d = textureLoad(src, p, 0);
  textureStore(dst, p, vec4f(d, 0.0, 0.0, 0.0));
  return d;
}
@compute @workgroup_size(16, 16) fn copy(@builtin(global_invocation_id) id: vec3u) {
  let od = textureDimensions(halfZ);
  if (any(id.xy >= od)) { return; }
  let p = id.xy * 2u;
  let sd = textureDimensions(dst);
  var m = max(max(copyDepth(p), copyDepth(p + vec2u(1, 0))),
              max(copyDepth(p + vec2u(0, 1)), copyDepth(p + vec2u(1, 1))));
  let extra = (id.xy + vec2u(1) == od) & ((sd & vec2u(1)) == vec2u(1));
  if (extra.x) {
    m = max(m, max(copyDepth(p + vec2u(2, 0)), copyDepth(p + vec2u(2, 1))));
  }
  if (extra.y) {
    m = max(m, max(copyDepth(p + vec2u(0, 2)), copyDepth(p + vec2u(1, 2))));
  }
  if (extra.x && extra.y) { m = max(m, copyDepth(p + vec2u(2, 2))); }
  textureStore(halfZ, id.xy, vec4f(m, 0.0, 0.0, 0.0));
}`;

const WGSL_SSR_U = /* wgsl */`
struct SsrU {
  p0: vec4f,     // x = max roughness traced, y = roughness where the fade starts, z = max iterations, w = thickness (m)
  p1: vec4f,     // x = temporal blend, y = 1: no history (the temporal pass starts again), z = top Hi-Z level,
                 // w = scene pixels per reflection pixel (1 or 2)
  p2: vec4f,     // x = roughness from which a 2 x 2 quad shares one ray (0: every pixel its own), y = this frame's
                 // pixel of the quad that traces it (0..3), z = lake water level (m), w = 1: no froxel light in reflections
  p3: vec4f,     // zw = broad-lobe pair threshold and parity (z = 0 disables), y = grazing roughness extension. x = 1: last frame's lit surfaces are lost (a camera cut): the rays take nothing from the screen
}`;

// prevVel: test prevColor against its own motion vectors (one more sampled texture than WebGPU's base limit of 16)
const PREV_SAME = /* wgsl */`
fn prevSame(puv: vec2f, v: vec2f) -> bool {
  let ps = vec2i(textureDimensions(velPrevTex));
  let vp = textureLoad(velPrevTex, clamp(vec2i(puv * vec2f(ps)), vec2i(0), ps - 1), 0).xy * clamp(view.camFwd.w / max(view.prevDt.x, 1e-4), 0.25, 4.0);
  return prevVelSame(vp, v, view.size.xy);
}
`;
// Current-frame local scattering (radiance/metre) and extinction (1/m),
// before the camera-path integral. Use a single trilinear tap per segment.
// This avoids differencing two nearly opaque half-float transmittances.
// The scattering phase is still that seen by the primary camera.
const FROXEL_SEGMENT = /* wgsl */`
fn froxelSegment(c: vec3f, p: vec3f, R: vec3f, L: f32) -> vec3f {
  let froxOn = view.misc.z > 0.01 || view.fog.x > 0.00008 || lightU.head2.y > 0.01 || vu.valley.x > 0.0 || lightU.head2.w > 0.0;
  if (vu.grid.w < 0.5 || su.p2.w > 0.5 || L <= 0.12 || !froxOn) { return c; }
  // Eight intervals exponential in distance from the reflector. Even
  // a sky ray across the 600 m grid samples its first metre of spray.
  let k = 0.35;
  let ratio = exp(log(1.0 + min(L, vu.depth.y) / k) * 0.125);
  let origin = view.viewProjNJ * vec4f(p, 1.0);
  let step = view.viewProjNJ * vec4f(R, 0.0);
  var acc = vec3f(0.0); var T = 1.0; var t0 = 0.0;
  for (var i = 0; i < 8; i++) {
    let t1 = (t0 + k) * ratio - k;
    let q = origin + step * (0.5 * (t0 + t1));
    if (q.w <= vu.depth.x || q.w > vu.depth.y || T < 0.002) { break; }
    let ndc = q.xy / q.w;
    // Outside the view the local plume is unknown. Do not extrude the
    // last lit voxel on the edge of the screen to the horizon.
    let edge = max(abs(ndc.x), abs(ndc.y));
    if (edge >= 1.04) { break; }
    let uvw = vec3f(ndcToUv(ndc), log(q.w / vu.depth.x) / vu.depth.z);
    let m = textureSampleLevel(volTex, lin, uvw, 0.0);
    let ds = (t1 - t0) * (1.0 - smoothstep(0.97, 1.04, edge));
    let tr = exp(-m.a * ds);
    acc += T * m.rgb * select((1.0 - tr) / max(m.a, 1e-9), ds, m.a * ds < 1e-3);
    T *= tr; t0 = t1;
  }
  return max(vec3f(0.0), c * T + acc);
}`;
// Dense second dispatch for world misses. The first 16 bytes double as
// indirect arguments and a counter. Only the first pass writes the queue.
// Position, normal and the ray origin reconstruct from the same G-buffer.
// Each pixel contributes at most one 48-byte record, even across a quad.
const RAY_BYTES = 48;
const WGSL_QUEUE = /* wgsl */`
struct WorldRay {
  dir: vec3f, fade: f32,
  screen: vec3f, confidence: f32,
  dist: f32, rough: f32, z: f32, key: u32,
}
struct OutputQueue { groups: vec3u, count: atomic<u32>, items: array<WorldRay> }
struct InputQueue { groups: vec3u, count: u32, items: array<WorldRay> }
@group(0) @binding(12) var<storage, read_write> pending: OutputQueue;
@group(0) @binding(13) var<storage, read> rays: InputQueue;
var<private> nextRay: WorldRay;
var<private> missed: bool;
var<workgroup> bucket: atomic<u32>;
var<workgroup> baseRay: u32;

fn flushRays(lane: u32) {
  var slot = 0u;
  if (missed) { slot = atomicAdd(&bucket, 1u); }
  workgroupBarrier();
  if (lane == 0u) {
    let n = atomicExchange(&bucket, 0u);
    if (n > 0u) { baseRay = atomicAdd(&pending.count, n); }
  }
  workgroupBarrier();
  if (missed) {
    pending.items[baseRay + slot] = nextRay;
    missed = false;
  }
}

@compute @workgroup_size(1) fn rayDispatch() {
  pending.groups = vec3u((atomicLoad(&pending.count) + 63u) / 64u, 1u, 1u);
}

@compute @workgroup_size(64) fn world(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= rays.count) { return; }
  let ray = rays.items[id.x];
  let t = vec2u(ray.key & 16383u, (ray.key >> 14u) & 16383u);
  let hitDyn = (ray.key & (1u << 28u)) != 0u;
  let lake = (ray.key & (1u << 29u)) != 0u;
  let pix = min(vec2i(t) * i32(su.p1.w), vec2i(view.size.xy) - 1);
  var N = vec3f(0.0, 1.0, 0.0);
  if (!lake) { N = octDecode(textureLoad(gNormal, pix, 0).xy); }
  let p = view.camPos.xyz + viewRay((vec2f(pix) + 0.5) / view.size.xy) * ray.z;
  if (ru.ext.z > 0.5) { worldCarFirst = true; } else { worldCarFirst = onCar(p); }
  let wc = traceWorld(p + N * (0.02 + ray.z * 0.002), ray.dir, false);
  storeRay(t, p, ray.dir, ray.rough, ray.fade, hitDyn, ray.screen, ray.confidence, ray.dist, wc, 1.0 - ray.confidence);
}`;

const traceCs = (prevVel, volFog, useBN, ddgiBounce, queued = false) => /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_ATMO}
${WGSL_BRDF}
${WGSL_SSR_U}
${ddgiBounce ? WGSL_DDGI_U : ''}
struct CarBounds { origin: vec4f, up: vec4f }
struct RtU {
  head: vec4f,     // x = cars drawn, y = car BLAS triangle base (vec4s), z = car capacity, w = trace into the world
  opt: vec4f,      // x = parts traced (bits: 1 ground, 2 cars, 4 venue, 8 far land), y = reach (m), z = GI rays per pixel,
                   // w = 1 when DDGI multi-bounce is live
  ext: vec4f,      // x = first venue triangle in rtScene, y = count for nearby ray origins, z = eye inside a car sphere,
                   // w = upper bound of far terrain + canopy height (m)
  bounds: array<CarBounds, ${MAX_CAR_OCC}>,
}
struct CarInst { m0: vec4f, m1: vec4f, m2: vec4f, q0: vec4f, q1: vec4f, q2: vec4f, c0: vec4f, c1: vec4f, aero: vec4f, rig0: vec4f, rig1: vec4f, rig2: vec4f }
// Per-frame broad phase (packCarAux): head.x = near terrain top bound; box = 2 vec4 per car (world AABB min + valid
// flag in w, max); wheel = one bounding sphere per wheel (centre xyz, radius^2; negative w = not available).
struct AuxU { head: vec4f, box: array<vec4f, ${MAX_CAR_OCC * 2}>, wheel: array<vec4f, ${MAX_CAR_OCC * 4}> }
${WGSL_SHADOW_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> su: SsrU;
@group(0) @binding(2) var hiz: texture_2d<f32>;
@group(0) @binding(3) var gNormal: texture_2d<f32>;
@group(0) @binding(4) var gMaterial: texture_2d<f32>;
@group(0) @binding(5) var prevColor: texture_2d<f32>;    // last frame's lit surfaces, before fog and transparents
@group(0) @binding(6) var lin: sampler;
@group(0) @binding(7) var outTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var velTex: texture_2d<f32>;
${prevVel ? '@group(0) @binding(9) var velPrevTex: texture_2d<f32>;    // the motion vectors of the frame prevColor holds (the TAA keeps them)' : ''}
@group(0) @binding(10) var giOut: texture_storage_2d<rgba16float, write>;   // ray-traced diffuse light (gi entry)
${useBN ? '@group(0) @binding(11) var blueNoiseTex: texture_2d<f32>;' : ''}
@group(1) @binding(0) var<uniform> ru: RtU;
@group(1) @binding(1) var<storage, read> rtScene: array<vec4f>;      // the venue's nodes, then its triangles
@group(1) @binding(2) var signTex: texture_2d<f32>;
@group(1) @binding(3) var<storage, read> carBlas: array<vec4f>;
@group(1) @binding(4) var<storage, read> liveries: array<CarLivery>;
@group(1) @binding(5) var<storage, read> carInst: array<CarInst>;
@group(1) @binding(6) var<storage, read> wheelInst: array<CarInst>;
@group(1) @binding(7) var heightNear: texture_2d<f32>;
@group(1) @binding(8) var nearInfo: texture_2d<f32>;
@group(1) @binding(9) var<uniform> ff: FarU;
@group(1) @binding(10) var farPyr: texture_2d<f32>;
@group(1) @binding(11) var farNormal: texture_2d<f32>;
@group(1) @binding(12) var forestMask: texture_2d<f32>;
@group(1) @binding(13) var horizonTex: texture_2d<f32>;
@group(1) @binding(14) var<uniform> shadowU: ShadowU;
@group(1) @binding(15) var shadowTex: texture_depth_2d_array;
@group(1) @binding(16) var shadowCmp: sampler_comparison;
@group(1) @binding(17) var irrSky: texture_cube<f32>;
@group(1) @binding(18) var<uniform> au: AtmoU;
@group(1) @binding(19) var skyTex: texture_2d<f32>;
@group(1) @binding(20) var domeTex: texture_2d<f32>;
@group(1) @binding(21) var rep: sampler;
@group(1) @binding(22) var<uniform> lightU: LightU;
@group(1) @binding(23) var<storage, read> staticLights: array<Light>;
@group(1) @binding(24) var<storage, read> lightCells: array<vec4u>;
${volFog ? `${WGSL_VOL_U}
@group(1) @binding(25) var volTex: texture_3d<f32>;         // current local scattering and extinction (volumetrics.js)
@group(1) @binding(26) var<uniform> vu: VolU;` : ''}
@group(1) @binding(${volFog ? 27 : 25}) var<uniform> aux: AuxU;
${ddgiBounce ? `@group(2) @binding(0) var<uniform> ddU: DdgiU;
@group(2) @binding(1) var ddIrr: texture_2d_array<f32>;
@group(2) @binding(2) var<storage, read> ddMeta: array<vec4f>;
${WGSL_DDGI_FAST}` : ''}
${useBN ? WGSL_BLUE_NOISE : ''}
fn sampleNoise2(pix: vec2i, frame: f32) -> vec2f { return ${useBN ? 'blueNoise2(pix, frame)' : 'ldNoise2(vec2f(pix), frame)'}; }
${WGSL_VIEW_RAY}
${WGSL_SHADOW_TAP}
${WGSL_DOME_UV}
${WGSL_SKY_RAD}
${WGSL_FARFIELD}
// The far-terrain march (farfield.js wgslFarTrace) with the near-canopy tap deferred. The forest mask adds at most
// 17 m to the far surface: once the ray clears the far height by more than that, no canopy tap can turn the sample
// into a hit, so it is only fetched if the next step hits and needs the previous sample's penetration. Same samples,
// arithmetic and hit interpolation as traceFar.
fn traceFarRefl(ro: vec3f, rd: vec3f, t0: f32, steps: i32) -> f32 {
  let uv0 = (ro.xz - ff.origin) * ff.invSize;
  let duv = rd.xz * ff.invSize;
  let uvN0 = (ro.xz - ff.nearOrigin) / ff.nearSize;
  let duvN = rd.xz / ff.nearSize;
  var t = t0; var pt = 0.0; var pd = 1.0;
  var prevSkip = false; var prevT = 0.0; var prevQy = 0.0; var prevH = 0.0;
  for (var i = 0; i < steps; i++) {
    let qy = ro.y + rd.y * t;
    if (rd.y >= 0.0 && qy > ru.ext.w) { return -1.0; }
    let uv = uv0 + duv * t;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || qy > 4200.0) { return -1.0; }
    let stepLen = t * 0.13 + 10.0;
    let hFar = textureSampleLevel(farPyr, lin, uv, max(log2(stepLen * 0.020833333333333332), 0.0)).r;
    var h = hFar;
    var skipped = false;
    if (qy - hFar > 17.01) {
      skipped = true;
    } else {
      let uvN = uvN0 + duvN * t;
      if (uvN.x > 0.0 && uvN.x < 1.0 && uvN.y > 0.0 && uvN.y < 1.0) {
        h += textureSampleLevel(forestMask, lin, uvN, 0.0).r * 17.0;
      }
    }
    let d = qy - h;
    if (!skipped && d < 0.0) {
      var pdPrev = pd;
      if (prevSkip && i > 0) {
        let puvN = uvN0 + duvN * prevT;
        var ph = prevH;
        if (puvN.x > 0.0 && puvN.x < 1.0 && puvN.y > 0.0 && puvN.y < 1.0) {
          ph += textureSampleLevel(forestMask, lin, puvN, 0.0).r * 17.0;
        }
        pdPrev = prevQy - ph;
      }
      return select(t, mix(pt, t, sat(pdPrev / (pdPrev - d))), i > 0);
    }
    pt = t;
    if (skipped) { prevSkip = true; prevT = t; prevQy = qy; prevH = hFar; }
    else { prevSkip = false; pd = d; }
    t += stepLen;
  }
  return -1.0;
}
${WGSL_LIGHTS_DIFFUSE}
${WGSL_CAR_MATERIAL}
${WGSL_RT_COMMON}
${rtTraceWgsl('traceVenue', 'rtScene')}
${rtTraceWgsl('traceCarBody', 'carBlas', false, 0.3)}
${rtTraceWgsl('occCarBody', 'carBlas', true, 0.3)}
// set by traceWorld when its ray ends on a car: something that moves under the reflecting surface
var<private> worldDyn = false;
// set by traceWorld: distance to what the ray met (1e9 when it escaped to the sky or the far land)
var<private> worldT = 1e9;
// set by traceWorld: the ray left the venue for the sky or the far land (what the sky irradiance probe holds)
var<private> worldEnv = false;
// set by the caller: traceWorld leaves the cars out (the diffuse rays of the standing world: see gi())
var<private> worldNoCars = false;
// set by the caller: the ray starts on a car, so traceWorld tries the cars before the ground. Most such rays end on
// the same car within a metre, and whatever is found first shortens the search for the rest: with the land's height
// field marched first, every ray from the cockpit's own panels paid for a full march before meeting the car.
var<private> worldCarFirst = false;

// GGX visible-normal sample around the +Z axis (Heitz 2018), returned in tangent space
fn sampleVNDF(Ve: vec3f, a: f32, u: vec2f) -> vec3f {
  let Vh = normalize(vec3f(a * Ve.x, a * Ve.y, Ve.z));
  let lensq = Vh.x * Vh.x + Vh.y * Vh.y;
  let T1 = select(vec3f(1.0, 0.0, 0.0), vec3f(-Vh.y, Vh.x, 0.0) / sqrt(lensq), lensq > 1e-8);
  let T2 = cross(Vh, T1);
  let r = sqrt(u.x); let phi = TAU * u.y;
  let t1 = r * cos(phi); var t2 = r * sin(phi);
  let s = 0.5 * (1.0 + Vh.z);
  t2 = (1.0 - s) * sqrt(max(1.0 - t1 * t1, 0.0)) + s * t2;
  let Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
  return normalize(vec3f(a * Nh.x, a * Nh.y, max(0.0, Nh.z)));
}
// screen position: uv and reversed-Z depth (both linear along a screen-space segment)
fn toScreen(p: vec3f) -> vec3f {
  let c = view.viewProj * vec4f(p, 1.0);
  return vec3f(ndcToUv(c.xy / c.w), c.z / c.w);
}
// The screen-space extent of a ray from p (view depth zv; o: where its trace starts on screen) along dir, at most maxLen
// long: kept in front of the camera and clipped to the screen.
fn screenSegment(o: vec3f, p: vec3f, dir: vec3f, zv: f32, maxLen: f32) -> vec3f {
  let fz = dot(dir, view.camFwd.xyz);
  var len = maxLen;
  if (fz < 0.0) { len = min(len, max((zv - view.camRight.w * 2.0) / -fz, 0.0)); }
  let dv = toScreen(p + dir * len) - o;
  var tMax = 1.0;
  if (dv.x > 1e-6) { tMax = min(tMax, (1.0 - o.x) / dv.x); } else if (dv.x < -1e-6) { tMax = min(tMax, -o.x / dv.x); }
  if (dv.y > 1e-6) { tMax = min(tMax, (1.0 - o.y) / dv.y); } else if (dv.y < -1e-6) { tMax = min(tMax, -o.y / dv.y); }
  return dv * (max(tMax, 0.0) * 0.999);
}
// o2, d2: segment start and extent with xy in full-resolution pixels; cs: cell size (pixels) of the level.
// stp, sgn and safe are the direction's step, border offset and nonzero-axis mask, hoisted out of the walk.
fn cellExit(o2: vec2f, invD: vec2f, cell: vec2f, cs: f32, stp: vec2f, sgn: vec2f, safe: vec2<bool>) -> f32 {
  let b = (cell + stp) * cs + sgn;
  let tt = (b - o2) * invD;
  return min(select(1e9, tt.x, safe.x), select(1e9, tt.y, safe.y));
}
// x = t of the hit along the segment, y = 1 when hit
fn traceHiZ(o: vec3f, dv: vec3f, maxIt: i32, topLevel: i32) -> vec2f {
  var level = 0;
  var cs = 1.0;
  var invCs = 1.0;
  let near = view.camRight.w;
  let o2 = o.xy; let d2 = dv.xy;
  let stp = step(vec2f(0.0), d2);
  let sgn = sign(d2) * 0.01;
  let safe = abs(d2) > vec2f(1e-9);
  let invD = 1.0 / select(vec2f(1.0), d2, safe);
  let od = textureDimensions(hiz, 0);
  var t = cellExit(o2, invD, floor(o2), 1.0, stp, sgn, safe);
  for (var i = 0; i < maxIt; i++) {
    if (t >= 1.0) { break; }
    let p = o + dv * t;
    let lv = u32(level);
    let dims = vec2i(max(vec2u(od.x >> lv, od.y >> lv), vec2u(1u)));
    let cell = floor(p.xy * invCs);
    let zc = textureLoad(hiz, clamp(vec2i(cell), vec2i(0), dims - 1), level).r;
    let tExit = min(cellExit(o2, invD, cell, cs, stp, sgn, safe), 1.0);
    let dExit = o.z + dv.z * tExit;
    if (min(p.z, dExit) > zc) {
      t = tExit;
      if (level < topLevel) { level += 1; cs *= 2.0; invCs *= 0.5; }
    } else if (level > 0) {
      if (p.z > zc && dv.z < 0.0) { t = max(t, (zc - o.z) / dv.z); }
      level -= 1; cs *= 0.5; invCs *= 2.0;
    } else {
      var tc = t;
      if (p.z > zc && dv.z < 0.0) { tc = min((zc - o.z) / dv.z, tExit); }
      let rd = o.z + dv.z * tc;
      // Reject back-to-front piercing when moving toward the camera (dv.z > 0 and ray starts behind zc and exits in front).
      let pierceBack = dv.z > 0.0 && p.z < zc && dExit > zc;
      if (!pierceBack && zc > 0.0) {
        let zr = near / max(rd, 1e-7); let zs = near / max(zc, 1e-7);
        if (zr - zs < su.p0.w + zs * 0.012) { return vec2f(tc, 1.0); }
      }
      t = tExit;
    }
  }
  return vec2f(t, 0.0);
}

// ---------------- the world behind the screen ----------------
// Cars: each one is an instance of the body hierarchy (the ray is taken into the car frame) plus four wheel cylinders.
struct CarHit { t: f32, car: i32, part: i32, kind: i32, lp: vec3f, n: vec3f }      // kind 1 body (part = triangle), 2 wheel
// Instance rows are the world axes, so its columns are the axes of the car/wheel in the world.
fn instBasis(ci: CarInst) -> mat3x3f {
  return mat3x3f(vec3f(ci.m0.x, ci.m1.x, ci.m2.x), vec3f(ci.m0.y, ci.m1.y, ci.m2.y), vec3f(ci.m0.z, ci.m1.z, ci.m2.z));
}
fn instOrigin(ci: CarInst) -> vec3f { return vec3f(ci.m0.w, ci.m1.w, ci.m2.w); }
fn carBounds(i: i32) -> CarBounds {
  if (i < ${MAX_CAR_OCC}) { return ru.bounds[i]; }
  // Extra instances in developer scenes are still traced.
  let ci = carInst[i];
  return CarBounds(vec4f(instOrigin(ci), ci.c0.y * ci.c0.y), vec4f(instBasis(ci)[1], 0.0));
}
fn wheelIndex(car: i32, wheel: i32) -> i32 { return (car + (wheel / 2) * i32(ru.head.z)) * 2 + (wheel & 1); }
// A common list for all near rays keeps adjacent lanes on the same car.
// Far origins and oversized developer scenes use the complete field.
fn carCount(p: vec3f) -> i32 {
  let d = p - view.camPos.xyz;
  return i32(select(ru.head.x, ru.ext.y, dot(d, d) <= ${NEAR_ORIGIN ** 2}.0));
}
fn carIndex(slot: i32, n: i32) -> i32 {
  if (n == i32(ru.head.x)) { return slot; }
  return i32(ru.bounds[slot].up.w);
}
fn traceCars(ro: vec3f, rd: vec3f, tMax: f32, isGI: bool) -> CarHit {
  var best = CarHit(tMax, -1, -1, 0, vec3f(0.0), vec3f(0.0, 1.0, 0.0));
  let n = carCount(ro);
  let invR = rtInv(rd);
  for (var j = 0; j < n; j++) {
    let i = carIndex(j, n);
    var tNear = 0.0;
    var boxed = false;
    if (i < ${MAX_CAR_OCC}) {
      let bmin = aux.box[i * 2];
      if (bmin.w > 0.5) {
        if (rtBox(ro, invR, bmin.xyz, aux.box[i * 2 + 1].xyz, best.t) >= 1e30) { continue; }
        boxed = true;
      }
    }
    if (!boxed) {
      let bnd = carBounds(i);
      let oc = ro - (bnd.origin.xyz + bnd.up.xyz * 0.55);
      let b = dot(oc, rd); let c = dot(oc, oc) - bnd.origin.w;
      if (c > 0.0) {
        if (b > 0.0 || b * b < c) { continue; }
        tNear = -b - sqrt(b * b - c);
      }
      if (tNear > best.t) { continue; }
    }
    if (isGI) {
      let bnd = carBounds(i);
      let oc = ro - (bnd.origin.xyz + bnd.up.xyz * 0.55);
      let b = dot(oc, rd); let c = dot(oc, oc) - bnd.origin.w;
      tNear = 0.0;
      if (c > 0.0) { tNear = -b - sqrt(max(b * b - c, 0.0)); }
    }
    let bounds = carBounds(i);
    let o = bounds.origin.xyz;
    let ci = carInst[i];
    let bm = instBasis(ci); let bt = transpose(bm);
    let lo = bt * (ro - o); let ld = bt * rd;
    let triBase = u32(ru.head.y);
    // (a diffuse ray takes the first panel the ordered walk finds, not the nearest of them all: from a seat inside
    // the cockpit nearly every ray ends on the car's own bodywork a hand's width away, and searching the rest of the
    // car for something nearer still made those rays cost several times what they do from the chase camera)
    var h: RtHit;
    if (isGI) { h = occCarBody(lo, ld, best.t, u32(ci.c0.x), triBase); } else { h = traceCarBody(lo, ld, best.t, u32(ci.c0.x), triBase); }
    if (h.tri >= 0) {
      let tb = triBase + u32(h.tri) * 4u;
      let ln = normalize(cross(carBlas[tb + 1u].xyz, carBlas[tb + 2u].xyz));
      best = CarHit(h.t, i, h.tri, 1, lo + ld * h.t, bm * ln);
    }
    // Skip wheel cylinder tests for distant diffuse GI rays where wheel silhouettes are negligible.
    if (isGI && tNear > 28.0) { continue; }
    for (var k = 0; k < 4; k++) {
      var auxWheel = false;
      if (i < ${MAX_CAR_OCC}) {
        let wb4 = aux.wheel[i * 4 + k];
        if (wb4.w >= 0.0) {
          auxWheel = true;
          let woc = ro - wb4.xyz;
          let wb = dot(woc, rd);
          let wc = dot(woc, woc) - wb4.w;
          if (wc > 0.0 && (wb > 0.0 || wb * wb < wc)) { continue; }
        }
      }
      let wi = wheelInst[wheelIndex(i, k)];
      let R = wi.c0.x; let W = wi.c0.y;
      let woc = ro - instOrigin(wi);
      if (!auxWheel) {
        // A wheel lies inside the sphere about its hub of radius sqrt(R^2 + W^2): reject misses before
        // building its frame and solving the cylinders (margin covers rounding of the bounding sphere).
        let wb = dot(woc, rd);
        let wc = dot(woc, woc) - (R * R + W * W + 0.001);
        if (wc > 0.0 && (wb > 0.0 || wb * wb < wc)) { continue; }
      }
      let wm = instBasis(wi); let wt = transpose(wm);
      let q = wt * woc; let e = wt * rd;
      var tw = -1.0; var nw = vec3f(1.0, 0.0, 0.0);
      // tread: the cylinder about the axle (local x)
      let A = dot(e.yz, e.yz); let B = dot(q.yz, e.yz); let C = dot(q.yz, q.yz) - R * R;
      let disc = B * B - A * C;
      if (A > 1e-8 && disc > 0.0) {
        let t0 = (-B - sqrt(disc)) / A;
        let hx = q + e * t0;
        if (t0 > 1e-3 && abs(hx.x) <= W) { tw = t0; nw = vec3f(0.0, hx.y, hx.z) / R; }
      }
      // the side wall facing the ray
      if (abs(e.x) > 1e-6) {
        let sx = select(W, -W, e.x > 0.0);
        let t1 = (sx - q.x) / e.x;
        let hx = q + e * t1;
        if (t1 > 1e-3 && dot(hx.yz, hx.yz) <= R * R && (tw < 0.0 || t1 < tw)) { tw = t1; nw = vec3f(sign(sx), 0.0, 0.0); }
      }
      if (tw > 0.0 && tw < best.t) { best = CarHit(tw, i, k, 2, q + e * tw, wm * nw); }
    }
  }
  return best;
}
${WGSL_WORLD}
${wgslFog('irrSky', 'sat(view.misc.z)')}
${volFog ? FROXEL_SEGMENT : 'fn froxelSegment(c: vec3f, p: vec3f, R: vec3f, L: f32) -> vec3f { return c; }'}
// Whether the last resolved frame showed the same surface at puv: its motion there then matches the motion v now.
// (A barrier a car has just uncovered is visible this frame, but prevColor still holds the car at that spot, and a
// reflection that reads it trails the car's image along the road behind it.)
${prevVel ? PREV_SAME : 'fn prevSame(puv: vec2f, v: vec2f) -> bool { return true; }'}
// Last frame's light at uv (unjittered, as the motion vectors lead back). prevColor is that frame's lit surfaces as the
// lighting pass wrote them, before the aerial perspective, the froxel light, rain, spray and glazing: what a ray meets
// is the surface's own light, not the camera's view of it through the air (Lumen's screen traces likewise read the
// previous frame's opaque scene colour; Wright et al., SIGGRAPH 2022). It was rendered with last frame's jitter.
fn prevLight(puv: vec2f) -> vec3f {
  // (stored pre-exposed by last frame's exposure: back to nits)
  return textureSampleLevel(prevColor, lin, puv + vec2f(view.jitter.z, -view.jitter.w) * 0.5, 0.0).rgb * view.preExp.w;
}
// A world point as the screen already shows it: last frame's light there, if the point is the visible surface there.
fn seen(hp: vec3f) -> vec4f {
  if (su.p3.x >= 0.5) { return vec4f(0.0); }
  let c = view.viewProj * vec4f(hp, 1.0);
  if (c.w <= view.camRight.w * 1.5) { return vec4f(0.0); }
  let uv = ndcToUv(c.xy / c.w);
  if (any(uv < vec2f(0.004)) || any(uv > vec2f(0.996))) { return vec4f(0.0); }
  let pix = clamp(vec2i(uv * view.size.xy), vec2i(0), vec2i(view.size.xy) - 1);
  let d = textureLoad(hiz, pix, 0).r;
  if (d <= 0.0) { return vec4f(0.0); }
  let zs = view.camRight.w / d;
  if (abs(zs - c.w) > 0.06 + c.w * 0.012) { return vec4f(0.0); }
  let v = textureLoad(velTex, pix, 0).xy;
  let puv = uv - v;
  if (any(puv < vec2f(0.0)) || any(puv > vec2f(1.0)) || !prevSame(puv, v)) { return vec4f(0.0); }
  return vec4f(prevLight(puv), 1.0);
}
// Sun reaching a point: one comparison tap in the finest cascade that holds it, the terrain horizon beyond them.
fn sunTap(q: vec3f) -> f32 {
  let ts = terrainSun(q);
  if (view.sunDir.w < 0.5) { return ts.x; }
  let st = shadowTap(q, vec3f(1.5, 0.0, 0.0));
  return select(ts.x, ts.y * st.x, st.y > 0.5);
}
// Radiance leaving an off-screen surface toward the ray: diffuse under the sun, fast 1-probe DDGI multi-bounce
// (when bound), and diffuse local lights, plus a glossy sky sheen for smooth materials (f0 > 0).
fn shadeHit(p: vec3f, N: vec3f, alb: vec3f, emis: vec3f, f0: f32, rd: vec3f) -> vec3f {
  let L = view.sunDir.xyz;
  let ndl = max(dot(N, L), 0.0);
  var sun = vec3f(0.0);
  if (ndl > 0.0 && hasSun(view.sunColor.rgb, view.pad.y)) { sun = view.sunColor.rgb * (ndl * sunTap(p + N * 0.06)); }
  var skyUp = vec3f(0.0);
  var skyUpReady = false;
  var ind = vec4f(0.0);
${ddgiBounce ? '  if (ru.opt.w > 0.5) { ind = ddgiBounceAt(p, N); }' : ''}
  if (ind.a < 0.5) {
    skyUp = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
    skyUpReady = true;
    let sky = textureSampleLevel(irrSky, lin, N, 0.0).rgb;
    ind = vec4f(sky * 0.85 + vec3f(0.1) * (view.sunColor.rgb * max(L.y, 0.0) / PI + skyUp) * sat(0.5 - 0.5 * N.y), 1.0);
  }
  var c = alb * (sun / PI + ind.rgb) + emis;
  c += localLightsDiffuse(p, N, alb);
  if (f0 > 0.0) {
    if (!skyUpReady) { skyUp = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb; }
    let nv = max(dot(N, -rd), 0.05);
    let F = F_Schlick1(f0, nv);
    let R = reflect(rd, N);
    c = c * (1.0 - F) + mix(skyUp * 0.35, skyAt(R), smoothstep(-0.05, 0.1, R.y)) * F;
  }
  return c;
}
// Nearest thing a ray meets in the world and the radiance it sends back.
fn traceWorld(ro: vec3f, rd: vec3f, isGI: bool) -> vec3f {
  var tMax = ru.opt.y;
  var kind = 0;
  worldEnv = false;
  let parts = u32(ru.opt.x);
  let cars = (parts & 2u) != 0u && !worldNoCars;
  var ch = CarHit(tMax, -1, -1, 0, vec3f(0.0), vec3f(0.0, 1.0, 0.0));
  if (cars && worldCarFirst) {
    ch = traceCars(ro, rd, tMax, isGI);
    if (ch.car >= 0) { tMax = ch.t; kind = 2; }
  }
  var tg = -1.0;
  if ((parts & 1u) != 0u) { tg = traceGround(ro, rd, tMax, aux.head.x); }
  if (tg > 0.0) { tMax = tg; kind = 1; }
  if (cars && !worldCarFirst) {
    ch = traceCars(ro, rd, tMax, isGI);
    if (ch.car >= 0) { tMax = ch.t; kind = 2; }
  }
  var vh = RtHit(tMax, -1, 0.0, 0.0);
  if ((parts & 4u) != 0u) { vh = traceVenue(ro, rd, tMax, 0u, u32(ru.ext.x)); }
  if (vh.tri >= 0) { tMax = vh.t; kind = 3; }
  if (kind == 0) {
    var tf = -1.0;
    worldT = 1e9;
    worldEnv = true;
    if (rd.y < 0.5 && (parts & 8u) != 0u) { tf = traceFarRefl(ro, rd, max(ru.opt.y, 30.0), 40); }
    if (tf <= 0.0) { return skyAt(rd); }
    worldT = tf;
    let fp = ro + rd * tf;
    let fs = seen(fp);
    if (fs.a > 0.5) { return fs.rgb; }
    let up = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
    let land = shadeFar(fp, view.sunColor.rgb, view.sunDir.xyz, up * 0.8);
    return applyFog(land, ro.y, rd, tf, 1.0);
  }
  let hp = ro + rd * tMax;
  worldT = tMax;
  worldDyn = kind == 2;
  let s = seen(hp);
  if (s.a > 0.5) { return s.rgb; }
  if (kind == 1) {
    if (hp.y < ff.lake) {
      let F = F_Schlick1(0.02, max(-rd.y, 0.0));
      let up = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
      return mix(vec3f(0.012, 0.035, 0.04) * up, skyAt(vec3f(rd.x, -rd.y, rd.z)), F);
    }
    return shadeHit(hp, vec3f(0.0, 1.0, 0.0), groundAlbedo(hp), vec3f(0.0), 0.0, rd);
  }
  if (kind == 2) {
    let ci = carInst[ch.car];
    var ca = vec3f(0.02); var ce = vec3f(0.0); var cf = 0.0;
    if (ch.kind == 1) {
      let zone = i32(bitcast<u32>(carBlas[u32(ru.head.y) + u32(ch.part) * 4u].w) & 0xffu);
      let palette = liveries[ch.car];
      let lamps = lampLevel(ci.c1.w);
      if (zone == ${ZONE.PAINT} || zone == ${ZONE.HELMET}) { ca = palette.c0.rgb; cf = 0.04; }
      else if (zone == ${ZONE.ACCENT}) { ca = palette.c1.rgb; cf = 0.04; }
      else if (zone == ${ZONE.TOWSTRAP}) { ca = vec3f(0.46, 0.013, 0.009); }
      else if (zone == ${ZONE.MACHINED}) { ca = vec3f(0.72, 0.74, 0.76); cf = 0.70; }
      else if (zone == ${ZONE.TEX}) { ca = vec3f(0.23); cf = 0.04; }
      else if (zone == ${ZONE.TEXMETAL}) { ca = vec3f(0.22); cf = 0.6; }
      else if (zone == ${ZONE.CHROME}) { ca = vec3f(0.7); cf = 0.94; }
      else if (zone == ${ZONE.MIRROR}) { ca = vec3f(0.02); cf = 0.86; }        // silvered glass (mirrors.js)
      else if (zone == ${ZONE.GLASS}) { ca = vec3f(0.006); cf = 0.04; }
      else if (zone == ${ZONE.CARBON}) { ca = vec3f(0.017); cf = 0.04; }
      else if (zone == ${ZONE.HEADLIGHT}) { ca = vec3f(0.5); ce = vec3f(0.86, 0.93, 1.0) * select(0.0, mix(600.0, 40000.0, lamps * lamps), lamps > 0.0); }
      else if (zone == ${ZONE.DRL}) { ca = vec3f(0.15); ce = vec3f(0.67, 0.83, 1.0) * runningLightNits(lamps, view.sunColor.w); }
      else if (zone == ${ZONE.TAILLIGHT}) { ca = vec3f(0.3, 0.01, 0.005); ce = vec3f(1.0, 0.03, 0.015) * mix(mix(90.0, 1400.0, lamps), 26000.0, ci.c0.w); }
      else if (zone == ${ZONE.RAINLIGHT}) { ce = vec3f(1.0, 0.007, 0.004) * rainLed(ci.rig0.w, view.camPos.w) * safetyLedNits(view.sunColor.w); }
      else if (zone == ${ZONE.MIRRORLIGHT}) { ce = vec3f(1.0, 0.32, 0.015) * mirrorLed(ci.rig2.z, view.camPos.w) * safetyLedNits(view.sunColor.w) * 0.65; }
      else if (zone == ${ZONE.STATUSLED}) { ce = vec3f(0.025, 1.0, 0.12) * safetyLedNits(view.sunColor.w) * 0.3; }
      else if (zone == ${ZONE.RIM} || zone == ${ZONE.ALLOY}) { ca = vec3f(0.14); cf = 0.5; }
      else if (zone == ${ZONE.DISC}) { ca = vec3f(0.04); }
      else { ca = vec3f(0.03); }
    } else {
      let dims = wheelInst[wheelIndex(ch.car, ch.part)].c0.xy;
      if (length(ch.lp.yz) < dims.x * 0.66 && abs(ch.lp.x) > dims.y * 0.9) { ca = vec3f(0.11); cf = 0.5; }
    }
    var cn = ch.n;
    if (dot(cn, rd) > 0.0) { cn = -cn; }
    return shadeHit(hp, cn, ca, ce, cf, rd);
  }
  // ---- venue triangle: material and tint from the packed word, uv interpolated for boards and lamps
  let tb = u32(ru.ext.x) + u32(vh.tri) * 4u;
  let t1 = rtScene[tb + 1u]; let t2 = rtScene[tb + 2u]; let t3 = rtScene[tb + 3u];
  var wn = normalize(cross(t1.xyz, t2.xyz));
  if (dot(wn, rd) > 0.0) { wn = -wn; }
  let uv = vec2f(t1.w, t2.w) * (1.0 - vh.u - vh.v) + t3.xy * vh.u + t3.zw * vh.v;
  let vm = venueMaterial(bitcast<u32>(rtScene[tb].w), uv, true);
  return shadeHit(hp, wn, vm.alb, vm.emis, vm.f0, rd);
}

// Screen-only rays and queued world hits share the same exposure, fog,
// confidence weighting and history flags.
fn storeRay(t: vec2u, p: vec3f, R: vec3f, rough: f32, fadeR: f32, hitDyn: bool,
            scCol: vec3f, conf: f32, scDist: f32, wc: vec3f, wconf: f32) {
  var res = vec4f(0.0);
  let totConf = conf + wconf;
  var c = vec3f(0.0);
  if (totConf > 1e-4) {
    c = (scCol * conf + wc * wconf) / totConf;
    c = froxelSegment(c, p, R, (scDist * conf + min(worldT, 1e4) * wconf) / totConf);
    let expM = max(view.preExp.x * 8.0, 1e-12);
    let capL = mix(32.0, 3.2, smoothstep(0.05, 0.28, rough));
    c *= min(1.0, capL / max(luma(c) * expM, 1e-6));
    c *= totConf;
  }
  res = vec4f(c, totConf) * fadeR;
  if ((hitDyn || (worldDyn && wconf > 0.15)) && res.a > 0.02) { res.a += 2.0; }
  textureStore(outTex, vec2i(t), vec4f(hdr3(max(res.rgb, vec3f(0.0)) * view.preExp.x), finite4(res, vec4f(0.0)).a));
}

${queued ? WGSL_QUEUE : ''}
// True when this pixel took the quad's shared ray.
fn reflectAt(t: vec2u, allowSkipRough: bool, pair: bool) -> bool {
  worldDyn = false;
  let full = vec2i(view.size.xy);
  let sc = i32(su.p1.w);
  let pix = min(vec2i(t) * sc, full - 1);
  let depth = textureLoad(hiz, pix, 0).r;
  if (depth <= 0.0) {
    textureStore(outTex, vec2i(t), vec4f(0.0, 0.0, 0.0, -2.0));
    return false;
  }
  let rayU = viewRay((vec2f(pix) + 0.5) / view.size.xy);
  var zv = view.camRight.w / max(depth, 1e-7);
  var lake = false;
  if (rayU.y < -0.0005 && view.camPos.y > ff.lake) {
    let tw = (view.camPos.y - ff.lake) / -rayU.y;
    if (tw < zv && view.camPos.y + rayU.y * zv < ff.lake - 0.03) { lake = true; zv = tw; }
  }
  var rough = 0.04;
  var N = vec3f(0.0, 1.0, 0.0);
  if (!lake) {
    let mat = textureLoad(gMaterial, pix, 0);
    let model = i32(mat.r * 255.0 + 0.5);
    if (model == ${MODEL.FOLIAGE} || model == ${MODEL.GRASS}) {
      textureStore(outTex, vec2i(t), vec4f(0.0, 0.0, 0.0, -2.0));
      return false;
    }
    let nr = textureLoad(gNormal, pix, 0);
    let coat = model == ${MODEL.CLEARCOAT} && mat.g > 0.3;
    rough = select(max(nr.z, 0.04), 0.045, coat);
    if (rough >= su.p0.x + su.p3.y) {
      textureStore(outTex, vec2i(t), vec4f(0.0, 0.0, 0.0, -2.0));
      return false;
    }
    N = octDecode(nr.xy);
    // Alternate the broad lobe on continuous surfaces, like wet asphalt.
    // Require a real sample on the other half of the pair. Keep both
    // in the cockpit, at depth steps, and along specular silhouettes.
    if (pair && zv > 1.8 && rough >= su.p3.z && rough < su.p0.x) {
      let adj = vec2i(i32(t.x ^ 1u) * sc, pix.y);
      if (adj.x < full.x) {
        let dn = textureLoad(hiz, adj, 0).r;
        let nn = textureLoad(gNormal, adj, 0);
        let mn = textureLoad(gMaterial, adj, 0);
        if (abs(dn - depth) < depth * 0.045 && nn.z >= 0.095 && nn.z < su.p0.x &&
            abs(nn.z - rough) < 0.15 && abs(nr.w - nn.w) < 0.16 && dot(octDecode(nn.xy), N) > 0.91 &&
            mat.r == mn.r && !(model == ${MODEL.CLEARCOAT} && mn.g > 0.3)) {
          textureStore(outTex, vec2i(t), vec4f(0.0, 0.0, 0.0, -1.0));
          return false;
        }
      }
    }
  }
  let Vv = -normalize(rayU);
  let grazing = 1.0 - smoothstep(0.08, 0.3, dot(N, Vv));
  let maxR = su.p0.x + su.p3.y * grazing;
  var didRough = false;
  if (lake || rough < maxR) {
    if (allowSkipRough && !lake && rough >= su.p2.x) {
      textureStore(outTex, vec2i(t), vec4f(0.0, 0.0, 0.0, -1.0));
      return false;
    }
    didRough = su.p2.x > 0.0 && !lake && rough >= su.p2.x;
    let p = view.camPos.xyz + rayU * zv;
    let a = rough * rough;
    var R = reflect(-Vv, N);
    if (a > 0.003) {
      let onb = orthoBasis(N);
      let Ve = transpose(onb) * Vv;
      // Sample blue noise on the contiguous quad grid when 2x2 quad-sharing is active to preserve spatial spectrum & R2 sequence.
      let u = sampleNoise2(select(vec2i(t), vec2i(t >> vec2u(1u)), didRough), view.camUp.w);
      let trim = mix(0.92, 0.72, smoothstep(0.08, 0.35, rough));
      let H = onb * sampleVNDF(Ve, a, u * vec2f(trim, 1.0));
      let Rs = reflect(-Vv, H);
      R = select(R, Rs, dot(Rs, N) > 0.02);
    }
    let fadeR = 1.0 - smoothstep(su.p0.y + su.p3.y * grazing, maxR, rough);
    var scCol = vec3f(0.0); var conf = 0.0; var hitDyn = false; var scDist = 0.0;
    let o = toScreen(p + N * (0.015 + zv * 0.002));
    let dv = screenSegment(o, p, R, zv, 300.0);
    let S = vec3f(view.size.xy, 1.0);
    if (length(dv.xy * view.size.xy) > 1.0) {
      let h = traceHiZ(o * S, dv * S, i32(su.p0.z), i32(su.p1.z));
      if (h.y > 0.5) {
        let q = o + dv * h.x;
        let hp = clamp(vec2i(q.xy * view.size.xy), vec2i(0), full - 1);
        let Nh = octDecode(textureLoad(gNormal, hp, 0).xy);
        conf = sat(-dot(Nh, R) * 4.0 + 0.25);
        let edge = min(min(q.x, 1.0 - q.x), min(q.y, 1.0 - q.y));
        conf *= smoothstep(0.0, 0.06, edge);
        let hvel = textureLoad(velTex, hp, 0).xy;
        let puv = q.xy - hvel;
        if (su.p3.x < 0.5 && all(puv > vec2f(0.0)) && all(puv < vec2f(1.0)) && conf > 0.0 && prevSame(puv, hvel)) {
          let zh = view.camRight.w / max(textureLoad(hiz, hp, 0).r, 1e-7);
          let hw = view.camPos.xyz + viewRay((vec2f(hp) + 0.5) / view.size.xy) * zh;
          scDist = distance(hw, p);
          scCol = applyFog(prevLight(puv), p.y, R, scDist, 1.0);
        } else { conf = 0.0; }
        hitDyn = conf > 0.08 && length((hvel - textureLoad(velTex, pix, 0).xy) * view.size.xy) > 1.5;
      }
    }
    var wc = vec3f(0.0); var wconf = 0.0;
    if (ru.head.w > 0.5 && conf < 0.98 && fadeR > 0.02) {
      ${queued ? `// Two 14-bit coordinates leave room for both flags at every supported resolution.
      let key = t.x | (t.y << 14u) | select(0u, 1u << 28u, hitDyn) | select(0u, 1u << 29u, lake);
      nextRay = WorldRay(R, fadeR, scCol, conf, scDist, rough, zv, key);
      missed = true;
      return didRough;` : `if (ru.ext.z > 0.5) { worldCarFirst = true; } else { worldCarFirst = onCar(p); }
      wc = traceWorld(p + N * (0.02 + zv * 0.002), R, false);
      wconf = 1.0 - conf;`}
    }
    storeRay(t, p, R, rough, fadeR, hitDyn, scCol, conf, scDist, wc, wconf);
  } else {
    // Keep matte pixels distinct from a traced miss. They have no history or neighbourhood to reconstruct.
    textureStore(outTex, vec2i(t), vec4f(0.0, 0.0, 0.0, -2.0));
  }
  return didRough;
}

// One thread per texel (half-res), or one thread per 2x2 quad when rough ray-sharing is active (Ultra full-res)
// to keep 32/32 warp lanes active on rough road/concrete. Starts at sel and tracks gotRough so if sel lands on
// sky/foliage, the first reflective rough texel in the quad traces instead — eliminating 3-of-4 silhouette dropout!
@compute @workgroup_size(8, 8) fn trace(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  let od = textureDimensions(outTex);
  if (su.p2.x <= 0.0) {
    // Keep the two parities in separate groups of 32 adjacent lanes.
    // Each 8x8 workgroup still covers exactly the same tile.
    var t = id.xy;
    let pair = su.p3.z > 0.0;
    if (pair) {
      let y = (lane >> 2u) & 7u;
      let x = (lane & 3u) * 2u + ((y ^ (lane >> 5u) ^ u32(su.p3.w)) & 1u);
      t = (t & vec2u(0xfffffff8u)) + vec2u(x, y);
    }
    if (all(t < od)) { _ = reflectAt(t, false, pair && lane >= 32u); }
    ${queued ? 'flushRays(lane);' : ''}
    return;
  }
  let sel = u32(su.p2.y);
  var gotRough = false;
  for (var st = 0u; st < 4u; st++) {
    let k = (sel + st) & 3u;
    let t = id.xy * 2u + vec2u(k & 1u, k >> 1u);
    if (t.x < od.x && t.y < od.y) {
      if (reflectAt(t, gotRough, false)) { gotRough = true; }
    }
    ${queued ? 'flushRays(lane);' : ''}
  }
}

// ---------------- ray-traced diffuse light (Ultra) ----------------
// One texel per 2 x 2 block of the half-resolution grid per frame (quarter resolution), cycling over 4 frames.
// Writes pre-exposed radiance (times view.preExp.x) so night GI stays well above FP16 subnormals.
${WGSL_GI_OFFSET}
// Whether world point p lies on a car (within its bounding sphere and above the ground it stands on).
fn onCar(p: vec3f) -> bool {
  let n = carCount(p);
  for (var j = 0; j < n; j++) {
    let i = carIndex(j, n);
    if (i < ${MAX_CAR_OCC}) {
      let bmin = aux.box[i * 2];
      if (bmin.w > 0.5) {
        if (all(p >= bmin.xyz) && all(p <= aux.box[i * 2 + 1].xyz)) { return true; }
        continue;
      }
    }
    let bounds = carBounds(i);
    let up = bounds.up.xyz;
    let d = p - bounds.origin.xyz;
    let h = dot(d, up);
    let c = d - up * 0.55;
    if (h > 0.035 && dot(c, c) < bounds.origin.w) { return true; }
  }
  return false;
}
@compute @workgroup_size(8, 8) fn gi(@builtin(global_invocation_id) id: vec3u) {
  let od = textureDimensions(giOut);
  if (id.x >= od.x || id.y >= od.y) { return; }
  let hq = id.xy * 2u + vec2u(giOffset());
  let full = vec2i(view.size.xy);
  let pix = min(vec2i(hq) * 2, full - 1);
  let depth = textureLoad(hiz, pix, 0).r;
  if (depth <= 0.0) { textureStore(giOut, vec2i(id.xy), vec4f(0.0)); return; }
  let zv = view.camRight.w / depth;
  if (zv > 900.0) { textureStore(giOut, vec2i(id.xy), vec4f(0.0)); return; }
  let rayU = viewRay((vec2f(pix) + 0.5) / view.size.xy);
  let p = view.camPos.xyz + rayU * zv;
  let N = octDecode(textureLoad(gNormal, pix, 0).xy);
  let onb = orthoBasis(N);
  let ro = p + N * (0.03 + zv * 0.002);
  let o = toScreen(ro);
  let S = vec3f(view.size.xy, 1.0);
  // The standing world does not see the cars in its diffuse light. A car at speed covers a patch of road for a few
  // frames only, so the light under and beside it never has a history to settle into: it stayed as raw as the rays
  // (the road around the car one follows boiled, worst in shade where this light is all there is). The cars' share
  // of that occlusion is taken instead from their ellipsoids in the lighting pass (lighting.js carOcclusion), which
  // has no noise and moves with the car. The cars themselves still see everything, each other included.
  worldNoCars = !onCar(p);
  worldCarFirst = !worldNoCars;
  let n = max(i32(ru.opt.z), 1);
  let r01 = sampleNoise2(vec2i(id.xy), view.camUp.w);
  let r0 = r01.x; let r1 = r01.y;
  let up = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
  let canopyRad = vec3f(0.05, 0.085, 0.032) * (up + view.sunColor.rgb * (max(view.sunDir.y, 0.0) * view.sunDir.w * 0.3 / PI));
  let expM = max(view.preExp.x * 8.0, 1e-12);
  var sum = vec3f(0.0);
  // The sky as a control variate. Most of what a ray on open ground returns is the sky, and the sky is the noisiest
  // thing it can return (a cloud is several times brighter than the blue beside it), yet its integral over the
  // hemisphere is known exactly: the sky irradiance probe (atmosphere.js irrSky: sky, clouds and far land above the
  // horizon). So the rays estimate only how the surroundings differ from it: with env the sky's radiance along each
  // ray (whether or not the ray reached it) and open the share of the rays that did,
  //   light = mean(L) + open * (irrSky(N) - mean(env)).
  // Under an open sky that is the probe itself, with no noise at all; where every ray is stopped it is the plain
  // estimate; in between the sky's variance falls with the share of sky. (Unbiased for any fixed weight; taking the
  // weight from the same rays leaves an error of second order.)
  var envSum = vec3f(0.0); var open = 0.0;
  for (var i = 0; i < n; i++) {
    let w = sampleCosHemisphere(onb, fract(r0 + f32(i) / f32(n)), fract(r1 + f32(i) * 0.7548777));
    var L = vec3f(0.0);
    var done = false;
    var env = vec3f(0.0); var esc = 0.0;
    // (the probe's irradiance leaves out the lower hemisphere: atmosphere.js IRRADIANCE_FS)
    let above = smoothstep(-0.04, 0.02, w.y);
    let dv = screenSegment(o, ro, w, zv, 120.0);
    if (length(dv.xy * view.size.xy) > 1.0) {
      let h = traceHiZ(o * S, dv * S, min(i32(su.p0.z) / 2, 24), i32(su.p1.z));
      if (h.y > 0.5) {
        let q = o + dv * h.x;
        let hp = clamp(vec2i(q.xy * view.size.xy), vec2i(0), full - 1);
        let Nh = octDecode(textureLoad(gNormal, hp, 0).xy);
        let hvel = textureLoad(velTex, hp, 0).xy;
        let puv = q.xy - hvel;
        var take = dot(Nh, w) < 0.2 && su.p3.x < 0.5 && all(puv > vec2f(0.0)) && all(puv < vec2f(1.0)) && prevSame(puv, hvel);
        if (take && worldNoCars) {
          // (a car on screen in the ray's way: the world behind it answers instead)
          let hz = view.camRight.w / max(textureLoad(hiz, hp, 0).r, 1e-7);
          take = !onCar(view.camPos.xyz + viewRay((vec2f(hp) + 0.5) / view.size.xy) * hz);
        }
        if (take) { L = prevLight(puv); done = true; }
      }
    }
    if (!done) {
      L = traceWorld(ro, w, true);
      let T = canopyPass(ro, w, worldT);
      if (worldEnv) { env = L; esc = T; }
      L = L * T + canopyRad * (1.0 - T);
    }
    if (esc <= 0.0 && above > 0.0) { env = skyAt(w); }
    L *= min(1.0, 4.0 / max(luma(L) * expM, 1e-6));
    env *= above * min(1.0, 4.0 / max(luma(env) * expM, 1e-6));
    sum += L; envSum += env; open += esc;
  }
  let inv = 1.0 / f32(n);
  let skyE = textureSampleLevel(irrSky, lin, N, 0.0).rgb;
  let E = sum * inv + (open * inv) * (skyE - envSum * inv);
  textureStore(giOut, vec2i(id.xy), vec4f(hdr3(max(E, vec3f(0.0)) * view.preExp.x), zv));
}`;

const TEMPORAL_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_SSR_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> su: SsrU;
@group(0) @binding(2) var cur: texture_2d<f32>;
@group(0) @binding(3) var hist: texture_2d<f32>;
@group(0) @binding(4) var velTex: texture_2d<f32>;
@group(0) @binding(5) var gDepth: texture_depth_2d;
@group(0) @binding(6) var outTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var velPrevTex: texture_2d<f32>;    // the last resolved frame's motion vectors
@group(0) @binding(8) var gNormal: texture_2d<f32>;       // octahedral normal (xy) and roughness (z)
@group(0) @binding(9) var gMaterial: texture_2d<f32>;     // shading model (r), clear coat (g)
${WGSL_VIEW_RAY}
${WGSL_TEMPORAL}
struct ReprojV { pq: vec2i, puv: vec2f, speed: f32, valid: bool, vel: vec2f }
fn reprojectPixelV(q: vec2i, od: vec2i, scale: i32) -> ReprojV {
  let full = vec2i(view.size.xy);
  let pix = min(q * scale, full - 1);
  let vel = textureLoad(velTex, pix, 0).xy;
  let puv = (vec2f(pix) + 0.5) * view.size.zw - vel;
  let f = histCoord(puv, scale);
  let pq = vec2i(floor(f + 0.5));
  let valid = all(puv > vec2f(0.0)) && all(puv < vec2f(1.0)) && all(pq >= vec2i(0)) && all(pq < od);
  return ReprojV(pq, puv, length(vel * view.size.xy), valid, vel);
}
// SSR textures store pre-exposed radiance (nits * view.preExp.x), so multiplying by 8.0 puts values in exposure units [0, 1).
fn expScale() -> f32 { return 8.0; }
// Normalized tone compression in exposure units [0, 1) — invariant from midnight to noon and safe from itmc blow-up.
fn rayWeight(c: vec3f) -> f32 { return 1.0 / (1.0 + luma(max(c, vec3f(0.0))) * expScale()); }
fn tmc(c: vec3f) -> vec3f { let ce = max(c, vec3f(0.0)) * expScale(); return ce / (1.0 + luma(ce)); }
fn itmc(c: vec3f) -> vec3f {
  let l = luma(max(c, vec3f(0.0)));
  let cc = max(c, vec3f(0.0)) * min(1.0, 0.985 / max(l, 1e-6));
  return cc / (max(1.0 - luma(cc), 0.015) * expScale());
}
fn tml(c: vec3f) -> f32 { let l = luma(max(c, vec3f(0.0))) * expScale(); return l / (1.0 + l); }
fn capRay(c: vec4f, cap: f32) -> vec4f {
  let l = tml(c.rgb);
  if (l <= cap) { return c; }
  let k = (cap / max(1.0 - cap, 0.015)) / max(l / max(1.0 - l, 0.015), 1e-6);
  return vec4f(c.rgb * k, c.a);
}
fn quadRay(q: vec2i) -> vec2i {
  if (su.p2.x <= 0.0) { return q; }
  let s = i32(su.p2.y);
  return (q & vec2i(-2)) + vec2i(s & 1, s >> 1);
}
// Compact 9-tap (3x3 stride 2) depth- & normal-aware wide gather with firefly capping (2.8x fewer loads than 5x5).
struct Wide { avg: vec4f, mean: vec4f, sig: vec4f }
fn wideAvg(q: vec2i, od: vec2i, sc: i32, z0: f32, n0: vec3f, r0: f32, cap: f32, own: vec4f) -> Wide {
  let full = vec2i(view.size.xy) - 1;
  let base = quadRay(q);
  var s = vec4f(0.0); var ws = 0.0;
  var m1 = vec4f(0.0); var m2 = vec4f(0.0); var n = 0.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let k = clamp(base + vec2i(x, y) * 2, vec2i(0), od - 1);
    let isHere = k.x == q.x && k.y == q.y;
    var c = own;
    if (!isHere) { c = textureLoad(cur, k, 0); }
    if (c.a < -0.5) { continue; }
    c.a -= 2.0 * step(1.5, c.a);
    if (!isHere) {
      let pk = min(k * sc, full);
      let dk = textureLoad(gDepth, pk, 0);
      if (dk <= 0.0) { continue; }
      let zk = view.camRight.w / dk;
      if (abs(zk - z0) >= z0 * 0.08) { continue; }
      let nrk = textureLoad(gNormal, pk, 0);
      if (abs(nrk.z - r0) > 0.18 || dot(octDecode(nrk.xy), n0) < 0.85) { continue; }
    }
    c = capRay(c, cap);
    let w = rayWeight(c.rgb);
    s += c * w; ws += w;
    let ct = vec4f(tmc(c.rgb), c.a);
    m1 += ct; m2 += ct * ct; n += 1.0;
  } }
  let mean = m1 / max(n, 1.0);
  return Wide(s / max(ws, 1e-6), mean, sqrt(max(m2 / max(n, 1.0) - mean * mean, vec4f(0.0))));
}
// Manual bilinear tap of hist: strips the +2.0 dynamic flag BEFORE interpolating confidence alpha, avoiding alpha leaks.
struct HistSSR { val: vec4f, dyn: f32 }
fn sampleHist(puv: vec2f, od: vec2i, sc: i32) -> HistSSR {
  let fc = histCoord(puv, sc);
  let i0 = vec2i(floor(fc)); let fw = fc - floor(fc);
  var acc = vec4f(0.0); var wsum = 0.0; var dMax = 0.0;
  for (var k = 0; k < 4; k++) {
    let o = vec2i(k & 1, k >> 1);
    let p = clamp(i0 + o, vec2i(0), od - 1);
    var h = textureLoad(hist, p, 0);
    h = vec4f(hdr3(max(h.rgb, vec3f(0.0)) * view.preExp.z), h.a);
    let fl = step(1.5, h.a);
    h.a = max(h.a - 2.0 * fl, 0.0);
    let w = select(1.0 - fw.x, fw.x, o.x == 1) * select(1.0 - fw.y, fw.y, o.y == 1);
    acc += h * w; wsum += w;
    if (w > 0.2) { dMax = max(dMax, fl); }
  }
  return HistSSR(acc / max(wsum, 1e-6), dMax);
}
@compute @workgroup_size(8, 8) fn resolve(@builtin(global_invocation_id) id: vec3u) {
  let od = vec2i(textureDimensions(outTex));
  if (i32(id.x) >= od.x || i32(id.y) >= od.y) { return; }
  let q = vec2i(id.xy);
  let sc = i32(su.p1.w);
  let full = vec2i(view.size.xy) - 1;
  let p0 = min(q * sc, full);
  let d0 = textureLoad(gDepth, p0, 0);
  if (d0 <= 0.0) { textureStore(outTex, q, vec4f(0.0)); return; }
  let ownRaw = textureLoad(cur, q, 0);
  if (ownRaw.a < -1.5) { textureStore(outTex, q, vec4f(0.0)); return; }
  let z0 = view.camRight.w / d0;
  let nr0 = textureLoad(gNormal, p0, 0);
  let n0 = octDecode(nr0.xy);
  let m0 = textureLoad(gMaterial, p0, 0);
  let coat0 = i32(m0.r * 255.0 + 0.5) == ${MODEL.CLEARCOAT} && m0.g > 0.3;
  let rayU = viewRay((vec2f(p0) + 0.5) * view.size.zw);
  let isLake = view.camPos.y > su.p2.z && rayU.y < -0.0005 && (view.camPos.y + rayU.y * z0 < su.p2.z - 0.03);
  let rough = select(select(nr0.z, 0.045, coat0), 0.04, isLake);
  // All 4 pixels of a quad-shared rough block (including the traced pixel!) use stride-2 over neighboring traced quads;
  // otherwise the traced pixel saw 8 skipped -1.0 neighbors (nv=1, sig=0) and wiped its temporal history every 4th frame.
  let isShared = su.p2.x > 0.0 && rough >= su.p2.x;
  let rStep = select(1, 2, isShared);
  let qCenter = quadRay(q);
  let nBase = select(q, qCenter, isShared);
  var rBase = select(q, select(qCenter, q, ownRaw.a >= -0.5), isShared);
  if (isShared && textureLoad(cur, clamp(rBase, vec2i(0), od - 1), 0).a < -0.5) {
    let q0 = q & vec2i(-2);
    for (var k = 0; k < 4; k++) {
      let c2 = clamp(q0 + vec2i(k & 1, k >> 1), vec2i(0), od - 1);
      if (textureLoad(cur, c2, 0).a >= -0.5) { rBase = c2; break; }
    }
  }
  var taps: array<vec4f, 9>;
  var compat: array<f32, 9>;
  var l1 = 0.0; var l2 = 0.0; var nv = 0.0;
  var dynSelf = 0.0;
  var idx = 0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let k = select(clamp(nBase + vec2i(x, y) * rStep, vec2i(0), od - 1), clamp(rBase, vec2i(0), od - 1), x == 0 && y == 0);
    var c = ownRaw;
    if (k.x != q.x || k.y != q.y) { c = textureLoad(cur, k, 0); }
    var ok = 0.0;
    if (c.a >= -0.5) {
      let fl = step(1.5, c.a); c.a -= 2.0 * fl;
      if (x == 0 && y == 0) { dynSelf = fl; }
      let l = tml(c.rgb);
      if (l > l1) { l2 = l1; l1 = l; } else if (l > l2) { l2 = l; }
      nv += 1.0;
      if (x == 0 && y == 0) {
        ok = 1.0;
      } else {
        let pk = min(k * sc, full);
        let dk = textureLoad(gDepth, pk, 0);
        if (dk > 0.0) {
          let zk = view.camRight.w / max(dk, 1e-7);
          if (abs(zk - z0) < z0 * 0.06) {
            let nrk = textureLoad(gNormal, pk, 0);
            if (abs(nrk.z - nr0.z) <= 0.18 && dot(octDecode(nrk.xy), n0) > 0.85) { ok = 1.0; }
          }
        }
      }
    }
    taps[idx] = c;
    compat[idx] = ok;
    idx++;
  } }
  let ffK = smoothstep(0.06, 0.14, rough);
  let cap = select(1.0, mix(1.0, l2, ffK), nv >= 3.0);
  let roughW = smoothstep(0.08, 0.24, rough);
  let sEdge = mix(0.5, 0.85, roughW);
  let sCorn = mix(0.25, 0.65, roughW);
  var m1 = vec4f(0.0); var m2 = vec4f(0.0); var mn = 0.0;
  var c0 = vec4f(0.0); var wsum = 0.0;
  var fb = vec4f(0.0); var fbw = 0.0;
  for (var i = 0; i < 9; i++) {
    var c = taps[i];
    if (c.a < -0.5) { continue; }
    c = capRay(c, cap);
    let ix = (i % 3) - 1; let iy = (i / 3) - 1;
    let sw = select(select(sEdge, sCorn, ix != 0 && iy != 0), 1.0, ix == 0 && iy == 0);
    let rw = rayWeight(c.rgb);
    fb += c * (sw * rw); fbw += sw * rw;
    if (compat[i] < 0.5) { continue; }
    let ct = vec4f(tmc(c.rgb), c.a);
    m1 += ct; m2 += ct * ct; mn += 1.0;
    c0 += c * (sw * rw); wsum += sw * rw;
  }
  if (wsum <= 1e-6) {
    c0 = fb; wsum = fbw;
    let cf = fb / max(fbw, 1e-6);
    m1 = vec4f(tmc(cf.rgb), cf.a); m2 = m1 * m1; mn = 1.0;
  }
  var mean = m1 / max(mn, 1.0);
  var sig = sqrt(max(m2 / max(mn, 1.0) - mean * mean, vec4f(0.0)));
  var curc = c0 / max(wsum, 1e-6);
  // Shared-quad pixels ALREADY gathered 9 stride-2 traced rays above; only non-shared rough pixels need wideAvg.
  let wideK = select(smoothstep(0.28, 0.44, rough), 0.0, isShared);
  var wide = curc; var wideReady = isShared;
  if (wideK > 0.01) {
    let wa = wideAvg(q, od, sc, z0, n0, nr0.z, cap, ownRaw);
    wide = wa.avg; wideReady = true;
    curc = mix(curc, wide, wideK);
  }
  var outc = curc;
  let rp = reprojectPixelV(q, od, sc);
  // Where the reflection was a frame ago is not where the surface was. A wet road at speed streams down the screen
  // at hundreds of pixels a frame while what it mirrors, the sky, the tree line, the wall, the car the camera
  // follows, hardly moves on it: the history fetched at the tarmac's old place was some other part of the picture,
  // the clamp threw it out, and half of every frame was one raw ray per pixel, a grain that boiled from frame to
  // frame. So there is a second place to look: where the same view direction was last frame, which is where the
  // image of anything far off, or of anything that travels with the camera, was. Whichever of the two histories
  // agrees better with this frame's rays is the one that is kept.
  let uv0 = (vec2f(p0) + 0.5) * view.size.zw;
  let dir0 = viewRay(uv0);
  let pcI = view.prevViewProjNJ * vec4f(view.camPos.xyz + dir0 * 4.0e4, 1.0);
  var puvI = uv0;
  var validI = pcI.w > 0.0 && rough < 0.5;
  if (validI) {
    puvI = ndcToUv(pcI.xy / pcI.w) + view.jitter.xy * vec2f(0.5, -0.5);
    let fI = histCoord(puvI, sc);
    validI = all(puvI > vec2f(0.0)) && all(puvI < vec2f(1.0)) && all(fI >= vec2f(-0.5)) && all(fI < vec2f(od) - 0.5);
  }
  if (su.p1.y < 0.5 && (rp.valid || validI)) {
    // (a wide lobe's rays differ by what they met, sky or tree line, not by error: clamping the history to 1.15
    // sigma of nine such rays let each frame's noise through. A rough reflection has no sharp image for a wider
    // band to smear.)
    let cSig = mix(1.35, 2.4, smoothstep(0.08, 0.25, rough));
    let lo = mean - sig * cSig - vec4f(0.002); let hi = mean + sig * cSig + vec4f(0.002);
    var hs: HistSSR; var h0t: vec4f; var ht: vec4f; var errS = 1e9;
    if (rp.valid) {
      hs = sampleHist(rp.puv, od, sc);
      h0t = vec4f(tmc(hs.val.rgb), hs.val.a);
      ht = clamp(h0t, lo, hi);
      errS = length(h0t.rgb - ht.rgb);
    }
    var still = false;
    if (validI) {
      let hsI = sampleHist(puvI, od, sc);
      let hI = vec4f(tmc(hsI.val.rgb), hsI.val.a);
      let hIc = clamp(hI, lo, hi);
      // (unless it is plainly the worse of the two: where both fit, as in the speckle of a fence mirrored in the
      // road, choosing by a hair between them took the surface's history half the time and kept that speckle alive)
      if (length(hI.rgb - hIc.rgb) <= errS + 0.03) { still = true; hs = hsI; h0t = hI; ht = hIc; }
    }
    var h = vec4f(itmc(ht.rgb), sat(ht.a));
    let hDyn = hs.dyn;
    let roughT = smoothstep(0.10, 0.30, rough);
    let spS = sat(rp.speed * dtScale60() / 40.0);
    var a = mix(mix(su.p1.x, 0.09, roughT), mix(0.45, 0.15, roughT), spS);
    var occ = 0.0;
    var rej = max(dynSelf, hDyn);
    if (still) {
      // (the image has moved by the camera's turning alone; under it the surface, whose roughness and tilt shape
      // the lobe, has been changed for another, so a seventh of the new frame is still let in at speed)
      let spI = sat(length((uv0 - puvI) * view.size.xy) * dtScale60() / 40.0);
      a = max(mix(mix(su.p1.x, 0.09, roughT), mix(0.45, 0.15, roughT), spI), mix(0.16, 0.1, roughT) * spS);
      // a car mirrored here a frame ago and a car mirrored here now: the one the camera follows, and its image is
      // history like any other (it was dropped each frame, and its reflection redrawn from single rays)
      rej = max(0.45 * abs(dynSelf - hDyn), 0.15 * min(dynSelf, hDyn));
    } else {
      let v = rp.vel;
      let ps = vec2i(textureDimensions(velPrevTex));
      let vp = textureLoad(velPrevTex, clamp(vec2i(rp.puv * vec2f(ps)), vec2i(0), ps - 1), 0).xy * prevDtScale();
      let dv = length((vp - v) * view.size.xy);
      occ = sat((dv - 2.0) / 2.0) * sat((dv / max(max(length(v * view.size.xy), length(vp * view.size.xy)), 1.0) - 0.45) / 0.25);
      rej = max(rej, occ);
    }
    let lJump = smoothstep(0.05, 0.22, length(h0t.rgb - ht.rgb));
    var aDyn = select(0.85, 0.96, hDyn > 0.5 && dynSelf < 0.5);
    // A car's lacquer in the chase view: the panel stands still on screen while everything it reflects streams past,
    // so every ray it shoots is "moving" against it and its history was dropped whole, each frame showing one raw
    // ray per pixel: a tree line passing over the paint flashed frame by frame. Half the history is kept there, an
    // exposure of about two frames: the reflection smears along its travel as it would through a shutter, and the
    // clamp to this frame's neighbourhood above still keeps it from trailing.
    var jumpK = select(0.72, 0.4, still);
    if (coat0) { aDyn = 0.5; jumpK = min(jumpK, 0.5); }
    a = max(max(a, rej * aDyn), lJump * jumpK);
    let fresh = max(occ, hDyn * (1.0 - dynSelf));
    let meanLin = vec4f(itmc(mean.rgb), sat(mean.a));
    var start = mix(curc, meanLin, 0.6 * rej * (1.0 - wideK));
    if (fresh > 0.05) {
      if (!wideReady) { wide = wideAvg(q, od, sc, z0, n0, nr0.z, cap, ownRaw).avg; }
      start = mix(start, wide, fresh);
    }
    outc = mix(h, start, a);
  }
  let cleanOut = finite4(outc, vec4f(0.0));
  textureStore(outTex, q, vec4f(hdr3(max(cleanOut.rgb, vec3f(0.0))), clamp(cleanOut.a, 0.0, 1.0) + 2.0 * dynSelf));
}`;

// The temporal resolve when no 2 x 2 quad shares rays (every preset except Ultra's full resolution):
// each 16 x 16 block stages its 20 x 20 halo's colour, view depth and decoded normal once in workgroup memory.
// The 9-tap gather and the stride-2 wide gather then read the same surface samples from shared memory instead of
// re-fetching and re-decoding them for every neighbouring texel. Arithmetic and ordering inside the resolve are
// unchanged, so each texel gets the same output.
const TEMPORAL_TILE_CS = TEMPORAL_CS.slice(0, TEMPORAL_CS.indexOf('@compute @workgroup_size(8, 8) fn resolve')) + /* wgsl */`
var<workgroup> tileC: array<vec4f, 400>;
var<workgroup> tileN: array<vec4f, 400>;
var<workgroup> tileZ: array<f32, 400>;
fn wideAvgTile(lx: i32, ly: i32, z0: f32, n0: vec3f, r0: f32, cap: f32) -> Wide {
  var s = vec4f(0.0); var ws = 0.0;
  var m1 = vec4f(0.0); var m2 = vec4f(0.0); var n = 0.0;
  let missing = tileC[(ly + 2) * 20 + lx + 2].a < -0.5;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    // Stride two would land on the same (missing) parity. Gather
    // across it inside the existing two-texel halo instead.
    let dx = select(x * 2, x, missing);
    let dy = select(y * 2, y, missing && x == 0);
    let ti = (ly + dy + 2) * 20 + (lx + dx + 2);
    var c = tileC[ti];
    if (c.a < -0.5) { continue; }
    c.a -= 2.0 * step(1.5, c.a);
    let zk = tileZ[ti];
    if (zk <= 0.0) { continue; }
    if (abs(zk - z0) >= z0 * 0.08) { continue; }
    let nk = tileN[ti];
    if (abs(nk.w - r0) > 0.18 || dot(nk.xyz, n0) < 0.85) { continue; }
    c = capRay(c, cap);
    let w = rayWeight(c.rgb);
    s += c * w; ws += w;
    let ct = vec4f(tmc(c.rgb), c.a);
    m1 += ct; m2 += ct * ct; n += 1.0;
  } }
  let mean = m1 / max(n, 1.0);
  return Wide(s / max(ws, 1e-6), mean, sqrt(max(m2 / max(n, 1.0) - mean * mean, vec4f(0.0))));
}
@compute @workgroup_size(16, 16) fn resolve(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) wid: vec3u) {
  let od = vec2i(textureDimensions(outTex));
  let sc = i32(su.p1.w);
  let full = vec2i(view.size.xy) - 1;
  let q0 = vec2i(wid.xy) * vec2i(16);
  let maxQ = od - vec2i(1);
  for (var e = lane; e < 400u; e += 256u) {
    let tx = i32(e % 20u) - 2;
    let ty = i32(e / 20u) - 2;
    let g = clamp(q0 + vec2i(tx, ty), vec2i(0), maxQ);
    let c = textureLoad(cur, g, 0);
    let pg = min(g * sc, full);
    var d = 0.0;
    if (c.a >= -1.5) { d = textureLoad(gDepth, pg, 0); }
    var z = 0.0;
    var n = vec4f(0.0);
    if (d > 0.0) {
      z = view.camRight.w / d;
      let nr = textureLoad(gNormal, pg, 0);
      n = vec4f(octDecode(nr.xy), nr.z);
    }
    tileC[e] = c; tileZ[e] = z; tileN[e] = n;
  }
  workgroupBarrier();
  let q = vec2i(id.xy);
  if (i32(id.x) >= od.x || i32(id.y) >= od.y) { return; }
  let lx = q.x - q0.x; let ly = q.y - q0.y;
  let te = (ly + 2) * 20 + (lx + 2);
  let z0 = tileZ[te];
  if (z0 <= 0.0) { textureStore(outTex, q, vec4f(0.0)); return; }
  let ownRaw = tileC[te];
  if (ownRaw.a < -1.5) { textureStore(outTex, q, vec4f(0.0)); return; }
  let p0 = min(q * sc, full);
  let nr0z = tileN[te].w;
  let n0 = tileN[te].xyz;
  let m0 = textureLoad(gMaterial, p0, 0);
  let coat0 = i32(m0.r * 255.0 + 0.5) == ${MODEL.CLEARCOAT} && m0.g > 0.3;
  let rayU = viewRay((vec2f(p0) + 0.5) * view.size.zw);
  let isLake = view.camPos.y > su.p2.z && rayU.y < -0.0005 && (view.camPos.y + rayU.y * z0 < su.p2.z - 0.03);
  let rough = select(select(nr0z, 0.045, coat0), 0.04, isLake);
  var taps: array<vec4f, 9>;
  var compat: array<f32, 9>;
  var l1 = 0.0; var l2 = 0.0; var nv = 0.0;
  var dynSelf = 0.0;
  var idx = 0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let ti = (ly + y + 2) * 20 + (lx + x + 2);
    var c = tileC[ti];
    var ok = 0.0;
    if (c.a >= -0.5) {
      let fl = step(1.5, c.a); c.a -= 2.0 * fl;
      if (x == 0 && y == 0) { dynSelf = fl; }
      let l = tml(c.rgb);
      if (l > l1) { l2 = l1; l1 = l; } else if (l > l2) { l2 = l; }
      nv += 1.0;
      if (x == 0 && y == 0) {
        ok = 1.0;
      } else {
        let zk = tileZ[ti];
        if (zk > 0.0 && abs(zk - z0) < z0 * 0.06) {
          let nk = tileN[ti];
          if (abs(nk.w - nr0z) <= 0.18 && dot(nk.xyz, n0) > 0.85) {
            ok = 1.0;
            if (ownRaw.a < -0.5) { dynSelf = max(dynSelf, fl); }
          }
        }
      }
    }
    taps[idx] = c;
    compat[idx] = ok;
    idx++;
  } }
  let ffK = smoothstep(0.06, 0.14, rough);
  // The second peak of four checker samples is a lower quantile
  // than the second of nine. Avoid dimming isolated lamp reflections.
  let peak = mix(l2, l1, select(0.0, 0.38, su.p3.z > 0.0 && nv >= 4.0 && nv <= 5.0 && z0 > 1.8));
  let cap = select(1.0, mix(1.0, peak, ffK), nv >= 3.0);
  let roughW = smoothstep(0.08, 0.24, rough);
  let sEdge = mix(0.5, 0.85, roughW);
  let sCorn = mix(0.25, 0.65, roughW);
  var m1 = vec4f(0.0); var m2 = vec4f(0.0); var mn = 0.0;
  var c0 = vec4f(0.0); var wsum = 0.0;
  var fb = vec4f(0.0); var fbw = 0.0;
  for (var i = 0; i < 9; i++) {
    var c = taps[i];
    if (c.a < -0.5) { continue; }
    c = capRay(c, cap);
    let ix = (i % 3) - 1; let iy = (i / 3) - 1;
    let sw = select(select(sEdge, sCorn, ix != 0 && iy != 0), 1.0, ix == 0 && iy == 0);
    let rw = rayWeight(c.rgb);
    fb += c * (sw * rw); fbw += sw * rw;
    if (compat[i] < 0.5) { continue; }
    let ct = vec4f(tmc(c.rgb), c.a);
    m1 += ct; m2 += ct * ct; mn += 1.0;
    c0 += c * (sw * rw); wsum += sw * rw;
  }
  if (wsum <= 1e-6) {
    c0 = fb; wsum = fbw;
    let cf = fb / max(fbw, 1e-6);
    m1 = vec4f(tmc(cf.rgb), cf.a); m2 = m1 * m1; mn = 1.0;
  }
  var mean = m1 / max(mn, 1.0);
  var sig = sqrt(max(m2 / max(mn, 1.0) - mean * mean, vec4f(0.0)));
  var curc = c0 / max(wsum, 1e-6);
  let wideK = smoothstep(0.28, 0.44, rough);
  var wide = curc; var wideReady = false;
  if (wideK > 0.01) {
    let wa = wideAvgTile(lx, ly, z0, n0, nr0z, cap);
    wide = wa.avg; wideReady = true;
    curc = mix(curc, wide, wideK);
  }
  var outc = curc;
  let rp = reprojectPixelV(q, od, sc);
  let uv0 = (vec2f(p0) + 0.5) * view.size.zw;
  let dir0 = viewRay(uv0);
  let pcI = view.prevViewProjNJ * vec4f(view.camPos.xyz + dir0 * 4.0e4, 1.0);
  var puvI = uv0;
  var validI = pcI.w > 0.0 && rough < 0.5;
  if (validI) {
    puvI = ndcToUv(pcI.xy / pcI.w) + view.jitter.xy * vec2f(0.5, -0.5);
    let fI = histCoord(puvI, sc);
    validI = all(puvI > vec2f(0.0)) && all(puvI < vec2f(1.0)) && all(fI >= vec2f(-0.5)) && all(fI < vec2f(od) - 0.5);
  }
  if (su.p1.y < 0.5 && (rp.valid || validI)) {
    let cSig = mix(1.35, 2.4, smoothstep(0.08, 0.25, rough));
    let lo = mean - sig * cSig - vec4f(0.002); let hi = mean + sig * cSig + vec4f(0.002);
    var hs: HistSSR; var h0t: vec4f; var ht: vec4f; var errS = 1e9;
    if (rp.valid) {
      hs = sampleHist(rp.puv, od, sc);
      h0t = vec4f(tmc(hs.val.rgb), hs.val.a);
      ht = clamp(h0t, lo, hi);
      errS = length(h0t.rgb - ht.rgb);
    }
    var still = false;
    if (validI) {
      let hsI = sampleHist(puvI, od, sc);
      let hI = vec4f(tmc(hsI.val.rgb), hsI.val.a);
      let hIc = clamp(hI, lo, hi);
      if (length(hI.rgb - hIc.rgb) <= errS + 0.03) { still = true; hs = hsI; h0t = hI; ht = hIc; }
    }
    var h = vec4f(itmc(ht.rgb), sat(ht.a));
    let hDyn = hs.dyn;
    let roughT = smoothstep(0.10, 0.30, rough);
    let spS = sat(rp.speed * dtScale60() / 40.0);
    var a = mix(mix(su.p1.x, 0.09, roughT), mix(0.45, 0.15, roughT), spS);
    var occ = 0.0;
    var rej = max(dynSelf, hDyn);
    if (still) {
      let spI = sat(length((uv0 - puvI) * view.size.xy) * dtScale60() / 40.0);
      a = max(mix(mix(su.p1.x, 0.09, roughT), mix(0.45, 0.15, roughT), spI), mix(0.16, 0.1, roughT) * spS);
      rej = max(0.45 * abs(dynSelf - hDyn), 0.15 * min(dynSelf, hDyn));
    } else {
      let v = rp.vel;
      let ps = vec2i(textureDimensions(velPrevTex));
      let vp = textureLoad(velPrevTex, clamp(vec2i(rp.puv * vec2f(ps)), vec2i(0), ps - 1), 0).xy * prevDtScale();
      let dv = length((vp - v) * view.size.xy);
      occ = sat((dv - 2.0) / 2.0) * sat((dv / max(max(length(v * view.size.xy), length(vp * view.size.xy)), 1.0) - 0.45) / 0.25);
      rej = max(rej, occ);
    }
    let lJump = smoothstep(0.05, 0.22, length(h0t.rgb - ht.rgb));
    var aDyn = select(0.85, 0.96, hDyn > 0.5 && dynSelf < 0.5);
    var jumpK = select(0.72, 0.4, still);
    if (coat0) { aDyn = 0.5; jumpK = min(jumpK, 0.5); }
    a = max(max(a, rej * aDyn), lJump * jumpK);
    let fresh = max(occ, hDyn * (1.0 - dynSelf));
    let meanLin = vec4f(itmc(mean.rgb), sat(mean.a));
    var start = mix(curc, meanLin, 0.6 * rej * (1.0 - wideK));
    if (fresh > 0.05) {
      if (!wideReady) { wide = wideAvgTile(lx, ly, z0, n0, nr0z, cap).avg; }
      start = mix(start, wide, fresh);
    }
    outc = mix(h, start, a);
  }
  let cleanOut = finite4(outc, vec4f(0.0));
  textureStore(outTex, q, vec4f(hdr3(max(cleanOut.rgb, vec3f(0.0))), clamp(cleanOut.a, 0.0, 1.0) + 2.0 * dynSelf));
}`;

// Post-temporal rough-only cross-bilateral filter, in three passes one, three and seven texels apart (zero extra
// VRAM: they alternate between ssr-trace, dead after the resolve, and ssr-out, dead once copied to the history).
// Early-outs immediately on sky, mirrors, clearcoat car bodies, smooth wet puddles, and lake water (rough < 0.09).
// The wide passes are what a wet road needs at speed: its lobe is wide (a film over the asphalt's grain, roughness
// 0.15 to 0.4), a ray meets either the sky or a dark tree line, and the road's texels cross the screen too fast for
// the temporal pass to gather more than a few frames; one pass of eight neighbours left the tree line's reflection
// as a pepper of dots. Neighbours are weighed by their distance from the surface's own plane, not by view depth,
// which on a road seen at a grazing angle differs by several per cent from one row to the next; the plane is the
// shading normal's, which the asphalt's grain tilts from texel to texel, hence the wide tolerance.
const blurCs = (stride) => /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_SSR_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> su: SsrU;
@group(0) @binding(2) var src: texture_2d<f32>;
@group(0) @binding(3) var gDepth: texture_depth_2d;
@group(0) @binding(4) var gNormal: texture_2d<f32>;
@group(0) @binding(5) var gMaterial: texture_2d<f32>;
@group(0) @binding(6) var outTex: texture_storage_2d<rgba16float, write>;
${stride === 1 ? '@group(0) @binding(7) var histOut: texture_storage_2d<rgba16float, write>;' : ''}
${WGSL_VIEW_RAY}
fn rayWeight(c: vec3f) -> f32 { return 1.0 / (1.0 + luma(max(c, vec3f(0.0))) * 8.0); }
${stride === 1 ? `var<workgroup> tileC: array<vec4f, 144>;
var<workgroup> tileN: array<vec4f, 144>;
var<workgroup> tileW: array<vec4f, 144>;
var<workgroup> tileR: array<f32, 144>;` : ''}
@compute @workgroup_size(${stride === 1 ? '8, 8' : '16, 16'}) fn blur(@builtin(global_invocation_id) id: vec3u${stride === 1 ? ', @builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) wid: vec3u' : ''}) {
${stride === 1 ? `  // The 8 x 8 block stages its 12 x 12 halo (the kernel reaches two texels) once: colour, decoded normal
  // and raw roughness, world position and view depth, and the centre ray's y. Each thread then reads its
  // eight neighbours from shared memory instead of fetching and decoding them again.
  let od = vec2i(textureDimensions(outTex));
  let sc = i32(su.p1.w);
  let full = vec2i(view.size.xy) - 1;
  let q0 = vec2i(wid.xy) * vec2i(8);
  let maxQ = od - vec2i(1);
  for (var e = lane; e < 144u; e += 64u) {
    let tx = i32(e % 12u) - 2;
    let ty = i32(e / 12u) - 2;
    let g = clamp(q0 + vec2i(tx, ty), vec2i(0), maxQ);
    let c = textureLoad(src, g, 0);
    let dynC = step(1.5, c.a);
    let ca = max(c.a - 2.0 * dynC, 0.0);
    var n = vec4f(0.0);
    var w = vec4f(0.0);
    var ry = 0.0;
    if (ca > 1e-4) {
      let pg = min(g * sc, full);
      let d = textureLoad(gDepth, pg, 0);
      if (d > 0.0) {
        let z = view.camRight.w / d;
        let ray = viewRay((vec2f(pg) + 0.5) * view.size.zw);
        w = vec4f(view.camPos.xyz + ray * z, z);
        ry = ray.y;
        let nr = textureLoad(gNormal, pg, 0);
        n = vec4f(octDecode(nr.xy), nr.z);
      }
    }
    tileC[e] = c; tileN[e] = n; tileW[e] = w; tileR[e] = ry;
  }
  workgroupBarrier();
  let q = vec2i(id.xy);
  if (q.x >= od.x || q.y >= od.y) { return; }
  let lx = q.x - q0.x; let ly = q.y - q0.y;
  let te = (ly + 2) * 12 + (lx + 2);
  let c0 = tileC[te];
  let dyn0 = step(1.5, c0.a);
  let a0 = max(c0.a - 2.0 * dyn0, 0.0);
  if (a0 <= 1e-4) { textureStore(outTex, q, c0); textureStore(histOut, q, c0); return; }
  let p0 = min(q * sc, full);
  let z0 = tileW[te].w;
  if (z0 <= 0.0) { textureStore(outTex, q, c0); textureStore(histOut, q, c0); return; }
  let nr0z = tileN[te].w;
  if (nr0z < 0.09) { textureStore(outTex, q, c0); textureStore(histOut, q, c0); return; }
  let m0 = textureLoad(gMaterial, p0, 0);
  let coat0 = i32(m0.r * 255.0 + 0.5) == ${MODEL.CLEARCOAT} && m0.g > 0.3;
  if (coat0) { textureStore(outTex, q, c0); textureStore(histOut, q, c0); return; }
  let w0 = tileW[te].xyz;
  let isLake = view.camPos.y > su.p2.z && tileR[te] < -0.0005 && (view.camPos.y + tileR[te] * z0 < su.p2.z - 0.03);
  if (isLake) { textureStore(outTex, q, c0); textureStore(histOut, q, c0); return; }
  let rough = nr0z;
  let n0 = tileN[te].xyz;
  let blurK = smoothstep(0.09, 0.22, rough);
  let zTerm = 0.015 * max(z0, 0.1);
  let rw0 = rayWeight(c0.rgb);
  var sum = vec4f(c0.rgb, a0) * rw0;
  var wsum = rw0;` : `  let od = vec2i(textureDimensions(outTex));
  let q = vec2i(id.xy);
  if (q.x >= od.x || q.y >= od.y) { return; }
  let c0 = textureLoad(src, q, 0);
  let dyn0 = step(1.5, c0.a);
  let a0 = max(c0.a - 2.0 * dyn0, 0.0);
  if (a0 <= 1e-4) {
    textureStore(outTex, q, c0);
    return;
  }
  let sc = i32(su.p1.w);
  let full = vec2i(view.size.xy) - 1;
  let p0 = min(q * sc, full);
  let d0 = textureLoad(gDepth, p0, 0);
  if (d0 <= 0.0) {
    textureStore(outTex, q, c0);
    return;
  }
  let nr0 = textureLoad(gNormal, p0, 0);
  if (nr0.z <= 0.1) {
    textureStore(outTex, q, c0);
    return;
  }
  let m0 = textureLoad(gMaterial, p0, 0);
  let coat0 = i32(m0.r * 255.0 + 0.5) == ${MODEL.CLEARCOAT} && m0.g > 0.3;
  if (coat0) {
    textureStore(outTex, q, c0);
    return;
  }
  let z0 = view.camRight.w / d0;
  let rayU = viewRay((vec2f(p0) + 0.5) * view.size.zw);
  let isLake = view.camPos.y > su.p2.z && rayU.y < -0.0005 && (view.camPos.y + rayU.y * z0 < su.p2.z - 0.03);
  if (isLake) {
    textureStore(outTex, q, c0);
    return;
  }
  let rough = nr0.z;
  let n0 = octDecode(nr0.xy);
  let blurK = ${stride > 1 ? 'smoothstep(0.1, 0.2, rough)' : 'smoothstep(0.09, 0.22, rough)'};
  let w0 = view.camPos.xyz + rayU * z0;
  let zTerm = 0.015 * max(z0, 0.1);
  let rw0 = rayWeight(c0.rgb);
  var sum = vec4f(c0.rgb, a0) * rw0;
  var wsum = rw0;`}
  // 8-tap hybrid axial + knight's-move kernel at full-res (spans across 2x2 quads with zero parity holes),
  // compact 3x3 at half-res.
  var offsFull = array<vec2i, 8>(
    vec2i(-1, 0), vec2i(1, 0), vec2i(0, -1), vec2i(0, 1),
    vec2i(-2, -1), vec2i(2, 1), vec2i(-1, 2), vec2i(1, -2));
  var offsHalf = array<vec2i, 8>(
    vec2i(-1, 0), vec2i(1, 0), vec2i(0, -1), vec2i(0, 1),
    vec2i(-1, -1), vec2i(1, 1), vec2i(-1, 1), vec2i(1, -1));
  for (var i = 0; i < 8; i++) {
${stride === 1 ? `    let off = select(offsHalf[i], offsFull[i], sc <= 1);
    let ti = (ly + off.y + 2) * 12 + (lx + off.x + 2);
    let ck = tileC[ti];
    let dynK = step(1.5, ck.a);
    let ak = max(ck.a - 2.0 * dynK, 0.0);
    if (ak <= 1e-4) { continue; }
    let nw = tileN[ti]; let ww = tileW[ti];
    if (ww.w <= 0.0) { continue; }
    let dw = ww.xyz - w0;
    let e = abs(dot(n0, dw)) / (zTerm + 0.35 * length(dw)) + abs(nw.w - rough) * 10.0;
    let dn = sat(dot(nw.xyz, n0));
    let dn2 = dn * dn; let dn4 = dn2 * dn2; let wn = (dn4 * dn4) * dn4;
    let wd = select(1.0, 0.15, abs(dynK - dyn0) > 0.5);
    let kw = select(0.55, 0.80, i < 4) * blurK;
    let w = kw * exp(-e) * wn * wd * rayWeight(ck.rgb);
    sum += vec4f(ck.rgb, ak) * w;
    wsum += w;` : `    let off = select(offsHalf[i], offsFull[i], sc <= 1)${stride > 1 ? ' * ' + stride : ''};
    let k = clamp(q + off, vec2i(0), od - 1);
    let ck = textureLoad(src, k, 0);
    let dynK = step(1.5, ck.a);
    let ak = max(ck.a - 2.0 * dynK, 0.0);
    if (ak <= 1e-4) { continue; }
    let pk = min(k * sc, full);
    let dk = textureLoad(gDepth, pk, 0);
    if (dk <= 0.0) { continue; }
    let zk = view.camRight.w / dk;
    let nrk = textureLoad(gNormal, pk, 0);
    let dw = view.camPos.xyz + viewRay((vec2f(pk) + 0.5) * view.size.zw) * zk - w0;
    let e = abs(dot(n0, dw)) / (zTerm + 0.35 * length(dw)) + abs(nrk.z - rough) * ${stride > 1 ? '2.0' : '10.0'};
    let dn = sat(dot(octDecode(nrk.xy), n0));
    ${stride > 1 ? 'let wn = dn * dn * dn;' : 'let dn2 = dn * dn; let dn4 = dn2 * dn2; let wn = (dn4 * dn4) * dn4;'}
    let wd = select(1.0, 0.15, abs(dynK - dyn0) > 0.5);
    let kw = select(0.55, 0.80, i < 4) * blurK;
    let w = kw * exp(-e) * wn * wd * rayWeight(ck.rgb);
    sum += vec4f(ck.rgb, ak) * w;
    wsum += w;`}
  }
  let fin = finite4(sum / max(wsum, 1e-6), vec4f(c0.rgb, a0));
  textureStore(outTex, q, vec4f(hdr3(max(fin.rgb, vec3f(0.0))), clamp(fin.a, 0.0, 1.0) + 2.0 * dyn0));
  ${stride === 1 ? 'textureStore(histOut, q, c0);' : ''}
}`;
// Last frame's lit surfaces, from the lit target of the old render size into the new one (carryLit).
const CARRY_FS = /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var lin: sampler;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f { return textureSampleLevel(src, lin, in.uv, 0.0); }`;


class SSR {
  constructor() {
    this.enabled = true; this.maxRough = 0.46; this.grazing = 0.12; this.iterations = 56; this.textures = [];
    this.world = true;          // rays the screen cannot answer go on into the world (needs bindWorld)
    this.div = 2;               // scene pixels per reflection pixel: 2 = half resolution, 1 = full
    this.parts = 15;            // what world rays are tested against (bits: 1 ground, 2 cars, 4 venue, 8 far land)
    this.reach = 700;           // how far a world ray looks for the ground, cars and the venue (m)
    this.giRays = 1;            // ray-traced diffuse light: rays per quarter-res pixel (runGI)
    this.shareRough = 0;        // full resolution: roughness from which a 2 x 2 quad shares one ray per frame (0: off)
    this.phase = 0;             // which texel of each quad traces the shared ray this frame
    this.froxelFog = true;      // the froxel light between a reflector and what it shows (where the device allows it)
    this._uboData = new Float32Array(16);
    this._rtData = new Float32Array(12 + 8 * MAX_CAR_OCC);
    this._farTop = 4200; this._rtData[11] = 4200;
    this._auxData = new Float32Array(AUX_WORDS);
    this._nearTop = 1e9; this._modelBounds = null;
    this._carry = null;         // the old lit target to resample into the new one at the next run (carryLit)
    this._carried = null;       // the one the last run read, released at the next (that frame has been submitted)
  }
  async init() {
    const maxTex = gpu.device.limits.maxSampledTexturesPerShaderStage;
    this.prevVel = maxTex >= 17;
    this.volFog = maxTex >= 18;
    this.useBN = maxTex >= 19;
    this.ddgiBounce = maxTex >= 20;
    this.traceCode = traceCs(this.prevVel, this.volFog, this.useBN, this.ddgiBounce);
    [this.pCopy, this.pDown, this.pTrace, this.pTemporal, this.pTemporalTile, this.pBlur, this.pBlur3, this.pBlur7, this.pGI, this.pCarry] = await Promise.all([
      computePassPipeline('hiz-copy', HIZ_COPY_CS, 'copy'),
      computePassPipeline('hiz-down', HIZ_CS, 'down'),
      computePassPipeline('ssr-trace', this.traceCode, 'trace'),
      computePassPipeline('ssr-temporal', TEMPORAL_CS, 'resolve'),
      computePassPipeline('ssr-resolve-tile', TEMPORAL_TILE_CS, 'resolve'),
      computePassPipeline('ssr-blur', blurCs(1), 'blur'),
      computePassPipeline('ssr-blur-3', blurCs(3), 'blur'),
      computePassPipeline('ssr-blur-7', blurCs(7), 'blur'),
      computePassPipeline('ssr-gi', this.traceCode, 'gi'),
      fullscreenPipeline('lit-carry', CARRY_FS, [{ format: HDR_FORMAT }]),
    ]);
    if (gpu.device.limits.maxStorageBuffersPerShaderStage >= 9) {
      this.queueCode = traceCs(this.prevVel, this.volFog, this.useBN, this.ddgiBounce, true);
      [this.pScreen, this.pArgs, this.pWorld] = await Promise.all([
        computePassPipeline('ssr-screen', this.queueCode, 'trace'),
        computePassPipeline('ssr-dispatch', this.queueCode, 'rayDispatch'),
        computePassPipeline('ssr-world', this.queueCode, 'world'),
      ]);
    }
    this.ubo = uniformBuffer('ssr', 64);
    this.rtUbo = uniformBuffer('ssr-rt', this._rtData.byteLength);
    this.auxUbo = uniformBuffer('ssr-aux', this._auxData.byteLength);
    this._dummyView = texture('ssr-dummy', 'rgba16float', 1, 1, { usage: GPUTextureUsage.TEXTURE_BINDING }).createView();
    this.view = this._dummyView;
  }
  _freeQueue() {
    this.rayQueue?.destroy();
    this.rayQueue = this.gScreen = this.gArgs = this.gRays = null;
  }
  _makeQueue() {
    if (!this.pScreen || !this.world) return;
    const count = this.hw * this.hh;
    const bytes = 16 + count * RAY_BYTES;
    // Large outputs and devices with eight bindings keep the single-dispatch
    // tracer. Never truncate a list or shrink the reflection surface.
    if (bytes > 96 * 1024 * 1024 || bytes > gpu.device.limits.maxStorageBufferBindingSize ||
        Math.ceil(count / 64) > gpu.device.limits.maxComputeWorkgroupsPerDimension) return;
    const U = GPUBufferUsage;
    this.rayQueue = buffer('reflection-rays', bytes, U.STORAGE | U.INDIRECT | U.COPY_DST);
    const lists = this._giRes.map(r => [...r, this.rayQueue, this.rayQueue]);
    this.gScreen = lists.map(r => entryBindGroup(this.pScreen, this.queueCode, 'trace', r, 'screen-reflections'));
    this.gArgs = entryBindGroup(this.pArgs, this.queueCode, 'rayDispatch', lists[0], 'ray-dispatch');
    this.gRays = lists.map(r => entryBindGroup(this.pWorld, this.queueCode, 'world', r, 'world-reflections'));
  }
  _free() {
    this._freeQueue();
    for (const t of this.textures) t.destroy();
    this.textures = [];
    this.hiz = this.trace = this.out = this.hist = null;
    this.gCopy = this.gDown = this.gTrace = this.gTemporal = this.gTemporalTile = this.gBlur = this.gBlur3 = this.gBlur7 = this.gGI = this._giRes = this._giTarget = null;
    this.view = this._dummyView;
  }
  resize(w, h, viewUbo, depthView, normalView, materialView, velView, litView, velHistViews) {
    this._size = [w, h, viewUbo, depthView, normalView, materialView, velView, litView, velHistViews];
    this._free();
    this.w = w; this.h = h;
    this.hw = Math.max(1, Math.ceil(w / this.div)); this.hh = Math.max(1, Math.ceil(h / this.div));
    this.cleared = false;
    this.fresh = true;
    if (!this.enabled) return;
    const U = GPUTextureUsage;
    const levels = Math.min(HIZ_LEVELS, 1 + Math.floor(Math.log2(Math.max(w, h))));
    this.hiz = texture('hiz', 'r32float', w, h, { mips: levels, usage: U.TEXTURE_BINDING | U.STORAGE_BINDING });
    this.levels = levels;
    const su = U.TEXTURE_BINDING | U.STORAGE_BINDING | U.COPY_SRC | U.COPY_DST | U.RENDER_ATTACHMENT;
    const mkTex = (label) => texture(label, 'rgba16float', this.hw, this.hh, { usage: su });
    this.trace = mkTex('ssr-trace'); this.out = mkTex('ssr-out'); this.hist = mkTex('ssr-hist');
    this.textures = [this.hiz, this.trace, this.out, this.hist];
    // The post-temporal rough blur alternates between ssr-trace (dead after ssr-resolve) and ssr-out (dead once it is
    // copied to the history) and ends in ssr-trace, the final exposed view: zero extra VRAM.
    this.view = this.trace.createView();
    const mipView = (m) => this.hiz.createView({ baseMipLevel: m, mipLevelCount: 1 });
    this.gCopy = bindGroup(this.pCopy, 0, [depthView, mipView(0), mipView(1)]);
    this.gDown = [];
    for (let m = 2; m < levels; m++) this.gDown.push(bindGroup(this.pDown, 0, [mipView(m - 1), mipView(m)]));
    const lin = sampler('linear'), hizAll = this.hiz.createView(), bn = this.useBN ? blueNoiseView() : null;
    this._giRes = velHistViews.map((vh) => [viewUbo, this.ubo, hizAll, normalView, materialView, litView, lin, this.trace, velView, this.prevVel ? vh : null, null, bn]);
    this.gTrace = this._giRes.map((r) => entryBindGroup(this.pTrace, this.traceCode, 'trace', r, 'ssr-trace'));
    this.gGI = null; this._giTarget = null;
    this.gTemporal = velHistViews.map((vh) => bindGroup(this.pTemporal, 0, [viewUbo, this.ubo, this.trace, this.hist, velView, depthView, this.out, vh, normalView, materialView]));
    this.gTemporalTile = velHistViews.map((vh) => bindGroup(this.pTemporalTile, 0, [viewUbo, this.ubo, this.trace, this.hist, velView, depthView, this.out, vh, normalView, materialView]));
    this.gBlur = bindGroup(this.pBlur, 0, [viewUbo, this.ubo, this.out, depthView, normalView, materialView, this.trace, this.hist], 'ssr-blur');
    this.gBlur3 = bindGroup(this.pBlur3, 0, [viewUbo, this.ubo, this.trace, depthView, normalView, materialView, this.out], 'ssr-blur-3');
    this.gBlur7 = bindGroup(this.pBlur7, 0, [viewUbo, this.ubo, this.out, depthView, normalView, materialView, this.trace], 'ssr-blur-7');
  }
  // A new render size at the same display size (renderer.resize, after resize here): tex, the old lit target, holds
  // last frame's lit surfaces, which the next run resamples into the new one before the rays read it. Taken over: it is
  // destroyed once used. (A second resize before that frame: the pending one is the one rendered into, tex is not.)
  carryLit(tex) {
    if (this._carry || !this.enabled || !this.pCarry) { tex.destroy(); return; }
    this._carry = { tex, group: bindGroup(this.pCarry, 0, [tex, sampler('linear')], 'lit-carry') };
  }
  setQuality(enabled, div) {
    enabled = !!enabled;
    const changed = enabled !== this.enabled || (enabled && div !== this.div);
    this.enabled = enabled;
    this.div = div;
    if (!this.world && this.rayQueue) this._freeQueue();
    if (changed && this._size) this.resize(...this._size);
    return changed;
  }
  _ddgiDummy() {
    if (!this._ddDummy) {
      const prevScope = gpu.scope;
      gpu.scope = null;
      try {
        const arr = texture('ssr-ddgi-dummy', 'rgba16float', 1, 1, { layers: 1, usage: GPUTextureUsage.TEXTURE_BINDING }).createView({ dimension: '2d-array' });
        this._ddDummy = [uniformBuffer('ssr-ddgi-u', 128), arr, storageBuffer('ssr-ddgi-meta', 32)];
      } finally { gpu.scope = prevScope; }
    }
    return this._ddDummy;
  }
  // res: { rt, cars, terrain, farfield, shadows, atmosphere, clouds, lights, signTex, ddgi, vol }
  bindWorld(res) {
    const C = res.cars;
    this.cars = C;
    this._farTop = farTopHeight(res.farfield, res.terrain);
    this._nearTop = nearTopHeight(res.terrain);
    this._modelBounds = C?.blas?.bounds || null;
    if (!res.rt || !res.rt.scene || !C || !C.blas || !res.signTex) { this.gWorld = null; return; }
    const T = res.terrain, F = res.farfield, A = res.atmosphere, L = res.lights, D = res.ddgi;
    this._lakeY = F?.data?.[7] ?? -1e6;
    this.gWorldGI = null;
    this.venueBase = res.rt.triBase;
    this._worldList = [
      this.rtUbo, res.rt.scene, res.signTex, C.blas.data, C.liveryBuf, C.bodyBuf, C.wheelBuf,
      T.heightNear, T.nearInfo, F.ubo, F.pyrView, T.normalFar, T.forest, F.horizonView,
      res.shadows.ubo, res.shadows.arrayView, sampler('shadow'), A.irrSkyView, A.ubo, A.skyTex,
      res.clouds.domeView, sampler('linearRepeat'), L.ubo, L.staticBuf, L.cellBuf,
      ...(this.volFog ? [res.vol.mediumView, res.vol.ubo] : []),
      this.auxUbo,
    ];
    this.gWorld = bindGroup(this.pTrace, 1, this._worldList, 'ssr-world');
    if (this.pScreen) {
      this.gScreenWorld = entryBindGroup(this.pScreen, this.queueCode, 'trace', this._worldList, 'screen-params', 1);
      this.gRaysWorld = entryBindGroup(this.pWorld, this.queueCode, 'world', this._worldList, 'world-params', 1);
    }
    this._ddgiReady = !!(this.ddgiBounce && D && D.ready);
    if (this.ddgiBounce) {
      const ddList = this._ddgiReady ? [D.ubo, D.irrView, D.tex.meta] : this._ddgiDummy();
      this.gDDGI = bindGroup(this.pTrace, 2, ddList, 'ssr-ddgi');
      if (this.pWorld) this.gRaysGI = bindGroup(this.pWorld, 2, ddList, 'world-ddgi');
      this.gDDGIGI = bindGroup(this.pGI, 2, ddList, 'ssr-gi-ddgi');
    }
  }
  // reset: the temporal pass starts again; cut: last frame's view is not this one's (a camera cut), so the rays take
  // nothing from the screen. A reset that is no cut keeps the screen only where last frame's lit surfaces were carried
  // into a new target (carryLit): otherwise that target is new and empty.
  run(enc, latest, reset, cut = reset, centre, wetness = 1) {
    if (this._carried) { this._carried.destroy(); this._carried = null; }
    const carried = !!this._carry;
    if (carried) {
      const { tex, group } = this._carry;
      this._carry = null; this._carried = tex;
      const p = enc.beginRenderPass({ label: 'lit-carry', colorAttachments: [{ view: this._size[7], loadOp: 'clear', clearValue: [0, 0, 0, 1], storeOp: 'store' }] });
      p.setPipeline(this.pCarry); p.setBindGroup(0, group); p.draw(3); p.end();
    }
    if (!this.enabled || !this.out) return;
    const d = gpu.device, C = this.cars;
    const share = this.div === 1 ? this.shareRough * Math.sqrt(Math.min(1, 1080 / this.h)) : 0;
    this.phase = (this.phase + 1) & 3;
    const iters = this.div === 1 ? Math.min(this.iterations, 64) : this.iterations;
    const u = this._uboData;
    u[0] = this.maxRough; u[1] = this.maxRough * 0.72; u[2] = iters; u[3] = 0.25;
    u[4] = 0.14; u[5] = reset || this.fresh ? 1 : 0; u[6] = this.levels - 1; u[7] = this.div;
    u[8] = share; u[9] = [0, 3, 1, 2][this.phase]; u[10] = this._lakeY ?? -1e6; u[11] = this.froxelFog ? 0 : 1;
    u[12] = cut || (reset && !carried) ? 1 : 0; u[13] = this.grazing;
    // Keep the first frame, small targets and sharp puddles fully sampled.
    u[14] = this.div === 2 && !u[5] && !u[12] && this.h >= 600
      ? Math.max(0.11, 0.11 * Math.sqrt(1080 / this.h)) : 0;
    u[15] = this.phase & 1;
    d.queue.writeBuffer(this.ubo, 0, u);
    const ru = this._rtData;
    ru[0] = C?.visible ?? 0; ru[1] = C?.blas?.triBase ?? 0; ru[2] = C?.count ?? 0; ru[3] = this.world ? 1 : 0;
    ru[4] = this.parts; ru[5] = this.reach; ru[6] = this.giRays; ru[7] = this._ddgiReady ? 1 : 0;
    ru[8] = this.venueBase ?? 0; ru[9] = 0; ru[10] = 0; ru[11] = this._farTop;
    d.queue.writeBuffer(this.rtUbo, 0, ru, 0, packCarBounds(ru, C, centre));
    const aux = this._auxData;
    aux[0] = this._nearTop;
    d.queue.writeBuffer(this.auxUbo, 0, aux, 0, packCarAux(aux, C, this._modelBounds));
    if (!this.gWorld) {
      if (!this.cleared) { clearTextures(enc, 'ssr-clear', [this.trace, this.out, this.hist]); this.cleared = true; }
      return;
    }
    this.cleared = false;
    this.fresh = false;
    let c = enc.beginComputePass({ label: 'hiz' });
    dispatch2D(c, this.pCopy, this.gCopy, this.w >> 1, this.h >> 1, 16, 16);
    for (let m = 2; m < this.levels; m++) dispatch2D(c, this.pDown, this.gDown[m - 2], Math.max(1, this.w >> m), Math.max(1, this.h >> m), 16, 16);
    c.end();
    if (!this.rayQueue && this.world) this._makeQueue();
    const queued = this.rayQueue && this.world;
    const q = share > 0 ? 2 : 1;
    if (queued) enc.clearBuffer(this.rayQueue, 0, 16);
    c = enc.beginComputePass({ label: 'ssr' });
    if (queued) {
      c.setPipeline(this.pScreen); c.setBindGroup(0, this.gScreen[latest]); c.setBindGroup(1, this.gScreenWorld);
    } else {
      c.setPipeline(this.pTrace); c.setBindGroup(0, this.gTrace[latest]); c.setBindGroup(1, this.gWorld);
      if (this.ddgiBounce) c.setBindGroup(2, this.gDDGI);
    }
    c.dispatchWorkgroups(Math.ceil(this.hw / (8 * q)), Math.ceil(this.hh / (8 * q)));
    if (queued) {
      c.setPipeline(this.pArgs); c.setBindGroup(0, this.gArgs); c.dispatchWorkgroups(1);
      c.setPipeline(this.pWorld); c.setBindGroup(0, this.gRays[latest]); c.setBindGroup(1, this.gRaysWorld);
      if (this.ddgiBounce) c.setBindGroup(2, this.gRaysGI);
      c.dispatchWorkgroupsIndirect(this.rayQueue, 0);
    }
    c.end();
    c = enc.beginComputePass({ label: 'ssr-resolve' });
    if (share <= 0) dispatch2D(c, this.pTemporalTile, this.gTemporalTile[latest], this.hw, this.hh, 16, 16);
    else dispatch2D(c, this.pTemporal, this.gTemporal[latest], this.hw, this.hh);
    c.end();
    c = enc.beginComputePass({ label: 'ssr-blur' });
    dispatch2D(c, this.pBlur, this.gBlur, this.hw, this.hh);
    // The first filter writes both the final texture and history. Spread
    // long, noisy highlights across wet paving with two extra strides.
    if (wetness > 0.02 || this.div === 1) {
      dispatch2D(c, this.pBlur3, this.gBlur3, this.hw, this.hh, 16, 16);
      dispatch2D(c, this.pBlur7, this.gBlur7, this.hw, this.hh, 16, 16);
    }
    c.end();
  }
  runGI(enc, latest, target) {
    if (!this.enabled || !this.out || !this.gWorld || !this._giRes) return false;
    if (this._giTarget !== target) {
      this._giTarget = target;
      const tv = target.createView();
      this.gGI = this._giRes.map((r) => {
        const list = r.slice(); list[10] = tv;
        return entryBindGroup(this.pGI, this.traceCode, 'gi', list, 'ssr-gi');
      });
    }
    if (!this.gWorldGI) this.gWorldGI = entryBindGroup(this.pGI, this.traceCode, 'gi', this._worldList, 'ssr-gi-world', 1);
    const c = enc.beginComputePass({ label: 'rtgi' });
    c.setPipeline(this.pGI); c.setBindGroup(0, this.gGI[latest]); c.setBindGroup(1, this.gWorldGI);
    if (this.ddgiBounce) c.setBindGroup(2, this.gDDGIGI);
    c.dispatchWorkgroups(Math.ceil(target.width / 8), Math.ceil(target.height / 8));
    c.end();
    return true;
  }
}

export { SSR };
