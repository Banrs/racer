// Render each mirror at its projected size, sharing one vegetation dispatch across the exact views.
// Use the main deferred shaders with probe lighting, the cloud panorama and depth-faded spray. Omit
// grass, screen-space occlusion, traced reflections, froxels and rain streaks.
// Reflect the eye across the mirror plane (Akenine-Möller et al. 2018). A Kooima (2008) off-axis frustum makes
// the glass the near plane, clipping the housing while preserving reversed Z (cf. Lengyel 2005).
// For a convex mirror, centre the view at the paraxial image of the eye. Fit all reflected directions and
// correct each pixel once for parallax using reflected depth. Nearby occlusions can still err by a few
// centimetres.
// Rear cameras feed a horizontally reversed display at 60 Hz (Gentex).
import { bindings, uniform, read } from './bindings.js';
import { gpu, texture, uniformBuffer, storageBuffer, shader, renderPipeline, computePassPipeline, sampler, bindGroup, entryBindGroup, vertexBuffer, indexBuffer, dispatch2D, clearTextures } from '../gpu/device.js';
import { v3, m4, sphereInFrustum, clamp } from '../core/math.js';
import { V, WGSL_VIEW, WGSL_BRDF, GBUFFER_FORMATS, DEPTH_FORMAT, HDR_FORMAT, transparentTargets, halton, WGSL_SHARED } from './common.js';
import { ZONE } from '../world/carslot.js';
import { GT3_SCREEN, sampleRear } from './rearview.js';

// cars.runs index of the first mirror view (0 is the main view, 1 to 4 the shadow cascades)
const MIRROR_RUNS = 5;
const MIRROR_SLOTS = 3;

// Second-surface aluminium mirror. Use Rakić (1995) optical constants at 652, 564 and 443 nm. Derive internal
// transmittance T from 91% through 2 mm Optifloat Clear (EN 410, n=1.52). Sum the internal reflections with
// metal reflectance ρ and glass Fresnel F.
// R = F + (1−F)²ρT² / (1−FρT²), about 85–87%.
const N_GLASS = 1.52;
const F0_GLASS = ((N_GLASS - 1) / (N_GLASS + 1)) ** 2;
const AL_NK = [[1.5724, 7.7354], [1.0728, 6.7839], [0.6079, 5.3676]];
const T_GLASS = (() => {
  // (1 - F)^2 Ti / (1 - F^2 Ti^2) = 0.91, solved for the internal transmittance Ti of the 2 mm pane
  const t = 0.91, a = t * F0_GLASS * F0_GLASS, b = (1 - F0_GLASS) ** 2;
  return (-b + Math.sqrt(b * b + 4 * a * t)) / (2 * a);
})();
const AL_UNDER_GLASS = AL_NK.map(([n, k]) => ((N_GLASS - n) ** 2 + k * k) / ((N_GLASS + n) ** 2 + k * k));
const MIRROR_RGB = AL_UNDER_GLASS.map((rho) => {
  const x = rho * T_GLASS * T_GLASS;
  return +(F0_GLASS + (1 - F0_GLASS) ** 2 * x / (1 - F0_GLASS * x)).toFixed(4);
});

// What sets a view's size: at least this many display pixels across and up the glass on screen, or it is left to the
// cheap reflection of the G-buffer (cars.js ZONE.MIRROR).
const MIN_PX = [24, 8];
// Use the main camera's adapted daylight reference only to set LCD brightness
// and a night gain ceiling. The rear camera meters its own view.
const DAY_EXPOSURE = 1.18e-4;
// Let the head move a little without replacing a whole row of samples.
function viewPixels(size, last, lo, hi) {
  const n = Math.ceil(size);
  return clamp(Math.abs(n - last) <= Math.max(1, last / 32) ? last : n, lo, hi);
}
const ROUND = 64;
const IDLE_FREE_FRAMES = 120;
const QUALITY = {
  low:    { hz: 15, scale: 0.4,  maxTex: [256, 128] }, // rear camera only
  medium: { hz: 30, scale: 0.5,  maxTex: [512, 256] },
  high:   { hz: 60, scale: 0.65, maxTex: [768, 256] },
  ultra:  { hz: 60, scale: 0.85, maxTex: [1024, 320] },
};

// Centre-weighted log luminance with a finite range about the driver’s adaptation.
// Each of 64 lanes meters four cells of the image. Ignore isolated headlamp peaks
// and black borders. Six reductions replace the 256-element bitonic sort.
const METER_WGSL = /* wgsl */`
${WGSL_VIEW}
struct MeterU { rect: vec4f, p: vec4f }
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> mu: MeterU;
@group(0) @binding(2) var pic: texture_2d_array<f32>;
@group(0) @binding(3) var<storage, read_write> meter: array<f32, 4>;
var<workgroup> acc: array<vec2f, 64>;
@compute @workgroup_size(64) fn main(@builtin(local_invocation_index) lane: u32) {
  let dims = vec2f(textureDimensions(pic).xy) * mu.rect.xy;
  var sum = vec2f(0.0);
  for (var i = lane; i < 256u; i += 64u) {
    let uv = (vec2f(f32(i & 15u), f32(i >> 4u)) + 0.5) / 16.0;
    let c = textureLoad(pic, vec2i(uv * dims), i32(mu.rect.z), 0).rgb;
    let y = clamp(dot(c, vec3f(0.2126, 0.7152, 0.0722)) * 8.0, 0.004, 3.5);
    let d = uv - vec2f(0.5, 0.56);
    sum += vec2f(log2(y), 1.0) / (1.0 + 9.0 * dot(d, d));
  }
  acc[lane] = sum;
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    workgroupBarrier();
    if (lane < stride) { acc[lane] += acc[lane + stride]; }
  }
  if (lane == 0u) {
    let gain = clamp(mu.p.x * exp2(-acc[0].x / acc[0].y), 0.03, mu.p.z);
    let goal = gain * view.preExp.x * 8.0;
    let prev = meter[0];
    let k = select(mu.p.y, mu.p.w, prev > goal);
    let e = select(exp2(mix(log2(max(prev, 1e-30)), log2(goal), k)), goal, prev <= 0.0 || k >= 1.0);
    meter[0] = e;
    // Store conversion with the captured frame. The main exposure can change
    // between video frames, even while the scene is paused.
    meter[1] = e / max(view.preExp.x, 1e-12);
  }
}`;

// the composite: the glass of the followed car's mirrors drawn again in the forward transparent pass (renderer.js),
// over the lit G-buffer, with what each mirror's view saw
const COMPOSITE_WGSL = /* wgsl */`
${WGSL_SHARED}
${WGSL_BRDF}
struct Face {
  c: vec4f,        // centre of the glass from main eye, w = kind: 0 not drawn this frame, 1 mirror, 2 camera screen
  u: vec4f,        // across the glass (world), w = half width (m)
  v: vec4f,        // up the glass, w = half height
  n: vec4f,        // its normal, toward the viewer, w = curvature across (1 / m, 0 flat)
  o: vec4f,        // the reflected eye from main eye, w = curvature up the glass
  rect: vec4f,     // xy = the view's share of its layer (w / W, h / H), z = its near plane (m), w = 1: the screen's
                   // picture was not redrawn this frame
  refl: vec4f,     // mirror: rgb = the aluminium's reflectance under the glass, w = the glass's internal transmittance
                   // (two passes, at normal incidence)
  scr: vec4f,      // screen: x = peak luminance (nits), y = black level, zw = the active area's half extents over the face's
  vp: mat4x4f,     // the view's view-projection (no jitter)
  pvp: mat4x4f,    // last frame's
}
struct MirrorU { faces: array<Face, ${MIRROR_SLOTS}>, radar: vec4f, tracked: array<vec4f, 4> }
${bindings({
  view: uniform('View'), mu: uniform('MirrorU'), mHdr: 'texture_2d_array<f32>',
  mDepth: 'texture_depth_2d_array', mVel: 'texture_2d_array<f32>', lin: 'sampler',
  meter: read('array<f32, 4>'),  // the rear-view camera's exposure (METER_WGSL)
})}
struct VIn {
  @location(0) pos: vec4f,                                   // MODEL-frame position, w = face index
  @location(4) m0: vec4f, @location(5) m1: vec4f, @location(6) m2: vec4f,
  @location(7) p0: vec4f, @location(8) p1: vec4f, @location(9) p2: vec4f,
}
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) relative: vec3f, @location(1) cur: vec4f, @location(2) prev: vec4f,
  @location(3) @interpolate(flat) face: u32,
}
@vertex fn vs(v: VIn) -> VOut {
  var o: VOut;
  let p = localPoint(v.m0, v.m1, v.m2, v.pos.xyz, view.camPos.xyz, view.eyeLo.xyz);
  let pp = localPoint(v.p0, v.p1, v.p2, v.pos.xyz, view.prevEye.xyz, view.prevEyeLo.xyz);
  o.pos = projectLocal(view.viewProj, p);
  o.relative = p;
  o.cur = projectLocal(view.viewProjNJ, p);
  o.prev = projectLocal(view.prevViewProjNJ, pp);
  o.face = u32(v.pos.w + 0.5);
  return o;
}
// where a point (w = 1) or a direction (w = 0) falls in a view's picture: uv, and the clip w (> 0 in front)
fn pictureUV(m: mat4x4f, q: vec4f) -> vec3f {
  let c = m * q;
  return vec3f(ndcToUv(c.xy / max(abs(c.w), 1e-6) * sign(c.w)), c.w);
}
// Draw in physical camera pixels, left and right as seen by the driver. One second on
// the left gauge spans two major divisions. A dark edge keeps marks visible against sky.
// The rear camera saturates before the LCD picture is enlarged. Filtering raw
// irradiance first would let a single headlamp bleach its dark neighbours.
fn videoAt(p: vec2i, layer: i32) -> vec3f {
  let x = max(textureLoad(mHdr, p, layer, 0).rgb, vec3f(0.0)) * meter[1];
  return x / (1.0 + x);
}
fn rearInk(channel: vec3f, p: vec2f, width: f32) -> vec3f {
  var col = channel;
  let tick = abs(fract((p.y - 46.0) / 95.0 + 0.5) - 0.5) * 95.0;
  let line = max(abs(p.x - 44.0) - select(2.5, 13.0, tick < 3.0), abs(p.y - 236.0) - 192.0);
  col = mix(col, vec3f(0.005), 1.0 - smoothstep(2.0, 2.0 + width, line));
  col = mix(col, vec3f(0.97), 1.0 - smoothstep(-width, width, line));
  for (var k = 0u; k < u32(mu.radar.y); k++) {
    let mark = mu.tracked[k];
    let color = select(select(vec3f(0.01, 0.9, 0.025), vec3f(1.0, 0.8, 0.0), mark.z > 10.0), vec3f(1.0, 0.01, 0.0), mark.z >= 20.0);
    let q = p - mark.xy * vec2f(800.0, 480.0);
    let tri = max(abs(q.x) + q.y * 0.49, -q.y - 50.0);
    let gap = abs(p - vec2f(44.0, 426.0 - 190.0 * mark.w));
    let d = min(tri, select(1000.0, max(gap.x - 19.0, gap.y - 9.0), mark.w <= 2.0));
    col = mix(col, vec3f(0.0), 1.0 - smoothstep(3.0, 3.0 + width, d));
    col = mix(col, color, 1.0 - smoothstep(-width, width, d));
  }
  if (select(mu.radar.z, mu.radar.w, p.x > 400.0) > 0.0) {
    let x = min(p.x, 800.0 - p.x); let y = abs(p.y - 64.0);
    let d = min(max(y - (x - 10.0) * 0.8, x - 64.0), max(y - 18.0, abs(x - 93.0) - 33.0));
    col = mix(col, vec3f(0.0), 1.0 - smoothstep(3.0, 3.0 + width, d));
    col = mix(col, vec3f(1.0, 0.0, 0.0), 1.0 - smoothstep(-width, width, d));
  }
  return col;
}

struct COut { @location(0) color: vec4f, @location(1) velocity: vec4f, @location(2) masks: vec4f }
@diagnostic(off, derivative_uniformity)
@fragment fn fs(in: VOut) -> COut {
  let F = mu.faces[in.face];
  let kind = F.c.w;
  if (kind < 0.5) { discard; }
  let I = normalize(in.relative);
  let d = in.relative - F.c.xyz;
  let a = dot(d, F.u.xyz); let b = dot(d, F.v.xyz);
  var uv = vec2f(0.0); var R = vec3f(0.0); var cosI = 1.0;
  let screen = kind > 1.5;
  if (screen) {
    // the camera's picture, mirrored left to right as a mirror shows it, over the panel's active area
    uv = vec2f(0.5 - 0.5 * a / (F.u.w * F.scr.z), 0.5 - 0.5 * b / (F.v.w * F.scr.w));
  } else {
    // the glass's normal: its plane's, turned by its curvature across and up it (a convex face fans out)
    let N = normalize(F.n.xyz + F.u.xyz * (a * F.n.w) + F.v.xyz * (b * F.o.w));
    cosI = clamp(-dot(I, N), 1e-3, 1.0);
    R = reflect(I, N);
    uv = pictureUV(F.vp, vec4f(R, 0.0)).xy;
    // a curved face: one step toward where the ray from this point of the glass meets what the view saw there (the
    // view's eye is not on every reflected ray: a near object stands off by the glass's size over its distance)
    if (F.n.w + F.o.w > 0.0) {
      let dims = vec2f(textureDimensions(mDepth).xy);
      let px = vec2i(clamp(uv * F.rect.xy, vec2f(0.0), F.rect.xy - 1e-4) * dims);
      let dz = textureLoad(mDepth, px, i32(in.face), 0);
      if (dz > 0.0) {
        let z = F.rect.z / dz;
        let rayOrigin = in.relative - F.o.xyz;
        let t = (z - dot(rayOrigin, F.n.xyz)) / max(dot(R, F.n.xyz), 0.05);
        let q = pictureUV(F.vp, vec4f(rayOrigin + R * max(t, 0.0), 0.0));
        // (taken only where the picture there shows the same surface: beside the edge of something near, the car's
        // own wing against the road behind it, the step landed on the other surface and drew it out in a smear)
        let px2 = vec2i(clamp(q.xy * F.rect.xy, vec2f(0.0), F.rect.xy - 1e-4) * dims);
        let dz2 = textureLoad(mDepth, px2, i32(in.face), 0);
        if (q.z > 0.0 && dz2 > 0.0 && abs(F.rect.z / dz2 - z) < 0.25 * z) { uv = q.xy; }
      }
    }
  }
  // (the map from the picture to the screen, for the picture's motion below; taken before any clamp)
  let dx = dpdx(uv); let dy = dpdy(uv);
  let layer = i32(in.face);
  let dims = vec2f(textureDimensions(mHdr).xy);
  let inside = all(uv >= vec2f(0.0)) && all(uv <= vec2f(1.0));
  let uvL = clamp(uv * F.rect.xy, 0.5 / dims, F.rect.xy - 0.5 / dims);
  // What the picture's content did since last frame, in its own uv: the view's motion vectors where it saw a surface;
  // the sky moves with the view's turn alone. A screen holding its last picture shows no motion.
  var vm = vec2f(0.0);
  if (F.rect.w < 0.5) {
    let px = vec2i(uvL * dims);
    if (textureLoad(mDepth, px, layer, 0) > 0.0) { vm = textureLoad(mVel, px, layer, 0).xy; }
    else if (!screen) {
      let pu = pictureUV(F.pvp, vec4f(R, 0.0));
      if (pu.z > 0.0) { vm = uv - pu.xy; }
    }
  }
  // The glass follows the car. Preserve its velocity and flag the moving picture as composited content for FSR.
  var vel = velocityFrom(in.cur, in.prev);
  let act = !screen || all(abs(vec2f(a / (F.u.w * F.scr.z), b / (F.v.w * F.scr.w))) <= vec2f(1.0));
  let det = dx.x * dy.y - dy.x * dx.y;
  if (act && abs(det) > 1e-14 && inside) {
    let dp = vec2f(dy.y * vm.x - dy.x * vm.y, dx.x * vm.y - dx.y * vm.x) / det;      // pixels
    vel += clamp(dp * view.size.zw, vec2f(-0.25), vec2f(0.25));
  }
  var o: COut;
  o.velocity = vec4f(vel, 0.0, 1.0);
  // (FSR: the transparency & composition mask keeps the upscaler's history on the reflection on a short leash, as for
  // any composited layer whose disocclusions the glass's depth cannot reveal)
  o.masks = vec4f(0.0, select(0.0, 0.35, act), 0.0, 0.0);
  if (screen) {
    // Only the active rectangle belongs to this camera. The unused part of
    // the texture can hold pixels from a previous, larger view.
    let p = max(uvL * dims - 0.5, vec2f(0.0));
    let lo = vec2i(p);
    let hi = min(lo + 1, vec2i(round(F.rect.xy * dims)) - 1);
    let a0 = mix(videoAt(lo, layer), videoAt(vec2i(hi.x, lo.y), layer), fract(p.x));
    let a1 = mix(videoAt(vec2i(lo.x, hi.y), layer), videoAt(hi, layer), fract(p.x));
    var encoded = mix(a0, a1, fract(p.y));
    if (mu.radar.x > 0.0) {
      let px = vec2f(1.0 - uv.x, uv.y) * vec2f(800.0, 480.0);
      encoded = rearInk(encoded, px, max(0.5, 280.0 * max(length(dx), length(dy))));
    }
    let lum = F.scr.y + (F.scr.x - F.scr.y) * encoded;
    o.color = vec4f(hdr3(select(vec3f(0.0), lum, act) * view.preExp.x), select(0.0, 0.92, act));
    return o;
  }
  // The mirror: the front face's Fresnel reflection and the aluminium's seen through the glass (refracted, so the
  // path in the glass grows as 1 / cos t), the reflections between them summed (see MIRROR_RGB).
  let L = textureSampleLevel(mHdr, lin, uvL, layer, 0.0).rgb;
  let Ff = F_Schlick1(${F0_GLASS.toFixed(5)}, cosI);
  let cosT = sqrt(max(1.0 - (1.0 - cosI * cosI) / ${(N_GLASS * N_GLASS).toFixed(4)}, 0.05));
  let x = F.refl.rgb * pow(F.refl.w, 1.0 / cosT);
  let Rm = Ff + (1.0 - Ff) * (1.0 - Ff) * x / (1.0 - Ff * x);
  o.color = vec4f(hdr3(L * Rm), 1.0);
  return o;
}`;

// The faces of a model that are mirrors or the rear-view screen (ZONE.MIRROR, ZONE.REARVIEW: carassets.js, rb17),
// each a flat cluster of triangles, with their optics (CarModel.mirrorOptics, carslot.js). MODEL frame.
function mirrorFaces(model) {
  const B = model.body, P = B.positions, Z = B.zones, I = B.indices;
  if (!P || !Z || !I) return [];
  const tris = [];
  for (let t = 0; t < I.length; t += 3) { const z = Z[I[t]]; if (z === ZONE.MIRROR || z === ZONE.REARVIEW) tris.push(t); }
  if (!tris.length) return [];
  // clusters: triangles that share a corner (positions to 2 mm)
  const key = (i) => `${Math.round(P[i * 3] * 500)},${Math.round(P[i * 3 + 1] * 500)},${Math.round(P[i * 3 + 2] * 500)}`;
  const parent = tris.map((_, k) => k);
  const find = (k) => { while (parent[k] !== k) k = parent[k] = parent[parent[k]]; return k; };
  const owner = new Map();
  tris.forEach((t, k) => {
    for (let j = 0; j < 3; j++) {
      const kk = key(I[t + j]);
      if (owner.has(kk)) { const r1 = find(owner.get(kk)), r2 = find(k); if (r1 !== r2) parent[r1] = r2; } else owner.set(kk, k);
    }
  });
  const groups = new Map();
  tris.forEach((t, k) => { const r = find(k); if (!groups.has(r)) groups.set(r, []); groups.get(r).push(t); });
  const faces = [];
  for (const list of groups.values()) {
    let area = 0; const n = [0, 0, 0], c = [0, 0, 0];
    for (const t of list) {
      const a = I[t] * 3, b = I[t + 1] * 3, d = I[t + 2] * 3;
      const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
      const vx = P[d] - P[a], vy = P[d + 1] - P[a + 1], vz = P[d + 2] - P[a + 2];
      const cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx, ar = Math.hypot(cx, cy, cz) / 2;
      n[0] += cx / 2; n[1] += cy / 2; n[2] += cz / 2; area += ar;
      for (let k = 0; k < 3; k++) c[k] += (P[a + k] + P[b + k] + P[d + k]) / 3 * ar;
    }
    if (area < 1e-5) continue;
    for (let k = 0; k < 3; k++) c[k] /= area;
    let nl = Math.hypot(n[0], n[1], n[2]) || 1;
    // the face looks back toward the driver (+Z, the MODEL frame's rearward)
    const s = n[2] < 0 ? -1 : 1;
    const N = [s * n[0] / nl, s * n[1] / nl, s * n[2] / nl];
    const opt = (model.mirrorOptics || []).find((e) => e.box && c.every((x, k) => x >= e.box[0][k] && x <= e.box[1][k])) || {};
    const eye = model.anchors?.driverEye;
    if (opt.aim && eye) {
      // The adjusted normal bisects the eye and target directions. Set
      // it once in model space so leaning and head movement retain parallax.
      const unit = v => v.map(x => x / Math.max(1e-6, Math.hypot(...v)));
      const to = p => unit(p.map((x, k) => x - c[k]));
      const target = to(opt.aim), bisector = unit(to(eye).map((x, k) => x + target[k]));
      for (let k = 0; k < 3; k++) N[k] = bisector[k];
    }
    // its axes: up the glass (the model's up, in its plane) and across it
    const vy0 = [-N[0] * N[1], 1 - N[1] * N[1], -N[2] * N[1]], vl = Math.hypot(...vy0) || 1;
    const Vv = vy0.map((x) => x / vl);
    const U = [Vv[1] * N[2] - Vv[2] * N[1], Vv[2] * N[0] - Vv[0] * N[2], Vv[0] * N[1] - Vv[1] * N[0]];
    let a0 = Infinity, a1 = -Infinity, b0 = Infinity, b1 = -Infinity, front = 0;
    for (const t of list) for (let j = 0; j < 3; j++) {
      const q = I[t + j] * 3, dx = P[q] - c[0], dy = P[q + 1] - c[1], dz = P[q + 2] - c[2];
      const a = dx * U[0] + dy * U[1] + dz * U[2], b = dx * Vv[0] + dy * Vv[1] + dz * Vv[2];
      a0 = Math.min(a0, a); a1 = Math.max(a1, a); b0 = Math.min(b0, b); b1 = Math.max(b1, b);
      front = Math.max(front, dx * N[0] + dy * N[1] + dz * N[2]);
    }
    const C = [0, 1, 2].map((k) => c[k] + U[k] * (a0 + a1) / 2 + Vv[k] * (b0 + b1) / 2);
    const hu = (a1 - a0) / 2, hv = (b1 - b0) / 2;
    const zone = Z[I[list[0]]];
    const curvature = opt.radius > 0 ? 1 / opt.radius : 0;
    const ku = opt.turn ? opt.turn[0] / (2 * hu) : curvature, kv = opt.turn ? opt.turn[1] / (2 * hv) : curvature;
    const camera = zone === ZONE.REARVIEW ? opt.camera || null : null;
    if (zone === ZONE.REARVIEW && !camera) continue;
    // (front: how far the mesh's glass stands out of its plane toward the viewer, the view's near plane lies past it)
    faces.push({ tris: list, C, N, U, V: Vv, hu, hv, ku, kv, front, kind: camera ? 2 : 1, camera });
  }
  if (model.id === 'ferrari_296gt3') faces.push(GT3_SCREEN);
  // the screen first, then the mirrors by size
  faces.sort((a, b) => (b.kind - a.kind) || (b.hu * b.hv - a.hu * a.hv));
  return faces.slice(0, MIRROR_SLOTS);
}

// Reflect the eye about the tangent plane, then apply the convex
// mirror's transverse magnification about its centre. Scaling only
// the axial distance makes an off-axis ray miss the glass entirely.
function mirrorEye(out, eye, C, N, dEye, curvature) {
  const magnification = 1 / (1 + 2 * curvature * dEye);
  for (let k = 0; k < 3; k++) {
    out[k] = C[k] + magnification * (eye[k] - C[k] - 2 * dEye * N[k]);
  }
  return out;
}

const CORNERS4 = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
const TAPS3 = [-1, 0, 1];
const v3add = (out, a, b, s = 1) => { out[0] = a[0] + b[0] * s; out[1] = a[1] + b[1] * s; out[2] = a[2] + b[2] * s; return out; };
const v3sub = (out, a, b) => { out[0] = a[0] - b[0]; out[1] = a[1] - b[1]; out[2] = a[2] - b[2]; return out; };
const v3dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

class Mirrors {
  // View: the renderer's per-view class (renderer.js)
  constructor(View) {
    this.View = View;
    this.enabled = true;
    this.scale = QUALITY.high.scale;
    this.maxTex = QUALITY.high.maxTex;
    this.views = [];
    for (let k = 0; k < MIRROR_SLOTS; k++) { const v = new View('mirror' + k); v.isMirror = true; this.views.push(v); }
    this.active = [];            // this frame's faces: pooled slot entries
    this.renderList = [];       // those of them rendered this frame
    // (a slot keeps its view from the last frame it was valid in: a held camera picture shows it again)
    this._slotPool = this.views.map((mv, k) => ({ k, mv, valid: false, f: null, C: [0, 0, 0], N: [0, 0, 0], U: [0, 0, 0], V: [0, 0, 0], O: [0, 0, 0], w: 0, h: 0, held: false, near: 0.05, fresh: false }));
    this._s0 = [0, 0, 0]; this._s1 = [0, 0, 0]; this._s2 = [0, 0, 0]; this._s3 = [0, 0, 0];
    this._s4 = [0, 0, 0]; this._s5 = [0, 0, 0]; this._s6 = [0, 0, 0]; this._s7 = [0, 0, 0];
    this._px = [0, 0]; this._px0 = [0, 0]; this._px1 = [0, 0]; this._px2 = [0, 0]; this._px3 = [0, 0];
    this._tan = [0, 0, 0, 0];
    this.count = 0;              // views rendered or shown this frame
    this.rendering = false;      // any of them rendered this frame (not a held camera picture)
    this.data = new Float32Array(MIRROR_SLOTS * 64 + 20);
    this.radar = this.data.subarray(-20);
    this.size = [0, 0];
    this.faceCache = new Map();
    this.meshCache = new Map();
    this.camClock = this.captureDt = this.radarDt = 0;
    this._idleFrames = 0;
    this.dirty = true;
  }

  setQuality(q) {
    const cfg = QUALITY[q] || QUALITY.high;
    this.videoOnly = q === 'low';
    this.scale = cfg.scale;
    this.cameraHz = cfg.hz;
    this.maxTex = cfg.maxTex;
    if (!this.enabled || (this.t && (this.size[0] > this.maxTex[0] || this.size[1] > this.maxTex[1]))) this._freeTargets();
  }

  _clearLast() { for (const slot of this._slotPool) slot.valid = false; }

  _freeTargets() {
    if (this.t) {
      for (const x of Object.values(this.t)) x.destroy();
      this.t = null; this.v = null;
      this.lightGroups = null; this.giGroups = null; this.group = null; this.meterGroup = null;
      this._gpAtt = null;
    }
    this.size[0] = 0; this.size[1] = 0;
    this._clearLast();
    this.dirty = true;
  }

  async init() {
    this.ubo = uniformBuffer('mirrors', this.data.byteLength);
    this.meterU = uniformBuffer('mirror-meter-u', 32); this.meterData = new Float32Array(8);
    this.meterBuf = storageBuffer('mirror-meter', 16);
    this.meterSlot = -1; this.meterOn = false;
    this.meterPipe = await computePassPipeline('mirror-meter', METER_WGSL, 'main');
    const module = shader('mirror-composite', COMPOSITE_WGSL);
    const inst = { arrayStride: 48 * 4, stepMode: 'instance', attributes: [4, 5, 6, 7, 8, 9].map((loc, i) => ({ shaderLocation: loc, offset: i * 16, format: 'float32x4' })) };
    this.pipe = await renderPipeline({
      label: 'mirror-composite', layout: 'auto',
      vertex: { module, entryPoint: 'vs', buffers: [{ arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] }, inst] },
      fragment: { module, entryPoint: 'fs', targets: transparentTargets() },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      // the glass as the G-buffer drew it (its depth, pulled a hair toward the eye: two shaders' rounding)
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: 'greater-equal', depthBias: 64, depthBiasSlopeScale: 1 },
    });
    const RT = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    this.dummy = texture('mirror-none', 'rgba16float', 1, 1, { usage: RT }).createView();
  }

  invalidate() { this.dirty = true; }

  _faces(model) {
    let f = this.faceCache.get(model);
    if (!f) { f = mirrorFaces(model); this.faceCache.set(model, f); }
    return f;
  }
  // the composite's mesh of a model's faces: MODEL-frame positions, w = face index
  _mesh(model, faces) {
    let m = this.meshCache.get(model);
    if (m) return m;
    const P = model.body.positions, I = model.body.indices, verts = [], idx = [];
    faces.forEach((f, k) => {
      if (!f.tris) {
        const base = verts.length / 4;
        for (const [u, v] of CORNERS4) {
          for (let j = 0; j < 3; j++) verts.push(f.C[j] + u * f.hu * f.U[j] + v * f.hv * f.V[j]);
          verts.push(k);
        }
        idx.push(base, base + 1, base + 2, base + 2, base + 3, base);
        return;
      }
      for (const t of f.tris) for (let j = 0; j < 3; j++) { const q = I[t + j] * 3; idx.push(verts.length / 4); verts.push(P[q], P[q + 1], P[q + 2], k); }
    });
    m = { vb: vertexBuffer('mirror-glass', new Float32Array(verts)), ib: indexBuffer('mirror-glass-ib', new Uint32Array(idx)), count: idx.length };
    this.meshCache.set(model, m);
    return m;
  }

  _targets(W, H) {
    if (W <= this.size[0] && H <= this.size[1] && this.t) return false;
    W = Math.max(W, this.size[0]); H = Math.max(H, this.size[1]);
    if (this.t) for (const x of Object.values(this.t)) x.destroy();
    this.size = [W, H];
    const RT = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    const ST = RT | GPUTextureUsage.STORAGE_BINDING;
    const hw = Math.ceil(W / 2), hh = Math.ceil(H / 2);
    const g = GBUFFER_FORMATS.slice(0, 3).map((f, i) => texture('mirror-g' + i, f, W, H, { usage: RT }));
    const t = this.t = {
      g0: g[0], g1: g[1], g2: g[2], lit: texture('mirror-lit', HDR_FORMAT, W, H, { usage: RT }), masks: texture('mirror-masks', 'rgba8unorm', W, H, { usage: RT }),
      gi: texture('mirror-gi', 'rgba16float', hw, hh, { usage: ST }), spec: texture('mirror-gi-spec', 'r32float', hw, hh, { usage: ST }),
      hdr: texture('mirror-hdr', HDR_FORMAT, W, H, { usage: RT | GPUTextureUsage.COPY_SRC, layers: MIRROR_SLOTS }),   // (copy: developer read-backs)
      vel: texture('mirror-velocity', GBUFFER_FORMATS[3], W, H, { usage: RT | GPUTextureUsage.COPY_SRC, layers: MIRROR_SLOTS }),
      depth: texture('mirror-depth', DEPTH_FORMAT, W, H, { usage: RT, layers: MIRROR_SLOTS }),
    };
    const layer = (tex, k) => tex.createView({ dimension: '2d', baseArrayLayer: k, arrayLayerCount: 1 });
    this.v = {
      g: [t.g0, t.g1, t.g2].map((x) => x.createView()), lit: t.lit.createView(), masks: t.masks.createView(), gi: t.gi.createView(), spec: t.spec.createView(),
      hdr: [0, 1, 2].map((k) => layer(t.hdr, k)), vel: [0, 1, 2].map((k) => layer(t.vel, k)), depth: [0, 1, 2].map((k) => layer(t.depth, k)),
      hdrA: t.hdr.createView({ dimension: '2d-array' }), velA: t.vel.createView({ dimension: '2d-array' }), depthA: t.depth.createView({ dimension: '2d-array' }),
    };
    this._gpAtt = [0, 1, 2].map((k) => ({
      colors: [...this.v.g, this.v.vel[k]].map((view) => ({ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] })),
      depth: { view: this.v.depth[k], depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
      litColors: [this.v.lit, this.v.masks].map((view) => ({ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] })),
      atmoColors: [{ view: this.v.hdr[k], loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }],
    }));
    this._clearLast();
    this.dirty = true;
    return true;
  }

  _bind(R) {
    const v = this.v;
    this.lightGroups = this.views.map((mv, k) => R.lighting.bind({
      viewUbo: mv.ubo, g0: v.g[0], g1: v.g[1], g2: v.g[2], depth: v.depth[k], lit: v.lit,
      shadows: R.shadows, atmosphere: R.atmo, farfield: R.farfield, lights: R.lights, terrain: R.terrain, noise: R.textures.noise, ao: this.dummy,
      clouds: R.clouds, vol: R.vol, fog: R.vol.emptyView, ssr: this.dummy, carUbo: R.carUbo, carShades: R._cars()?.shadeBuf, gi: v.gi, giSpec: v.spec, around: R.ssr.surroundings.buffer,
    }));
    this.giGroups = this.views.map((mv, k) => R.gi.probeGroupFor(mv.ubo, v.depth[k], v.g[1], v.g[2], v.gi, v.spec));
    this.group = entryBindGroup(this.pipe, [R.main.ubo, { buffer: this.ubo }, v.hdrA, v.depthA, v.velA, sampler('linear'), { buffer: this.meterBuf }], 'mirror-composite');
    this.meterGroup = bindGroup(this.meterPipe, 0, [R.main.ubo, { buffer: this.meterU }, v.hdrA, { buffer: this.meterBuf }], 'mirror-meter');
    this.giCleared = false;
    this.dirty = false;
  }

  // Which of the followed car's faces are on screen this frame, and their views. R: the renderer, its main view set
  // for this frame; dt: the frame's time step.
  plan(R, dt) {
    this.active.length = 0; this.renderList.length = 0; this.count = 0; this.rendering = false;
    const cars = R._cars();
    const ci = cars?.cabinCar ?? -1;
    if (!this.enabled || !this.pipe || !cars?.slots || ci < 0 || ci >= cars.count || !R.terrain) {
      this._clearLast();
      if (this.t && ++this._idleFrames >= IDLE_FREE_FRAMES) this._freeTargets();
      return;
    }
    const model = cars.models[cars.modelIndex[ci]], faces = this._faces(model);
    if (!faces.length) {
      this._clearLast();
      if (this.t && ++this._idleFrames >= IDLE_FREE_FRAMES) this._freeTargets();
      return;
    }
    const main = R.main, eye = main.pos, B = cars.body, o = ci * (B.length / cars.count);
    const b0 = B[o], b1 = B[o + 1], b2 = B[o + 2], b3 = B[o + 3];
    const b4 = B[o + 4], b5 = B[o + 5], b6 = B[o + 6], b7 = B[o + 7];
    const b8 = B[o + 8], b9 = B[o + 9], b10 = B[o + 10], b11 = B[o + 11];
    const rotTo = (out, p) => v3.set(out, b0 * p[0] + b1 * p[1] + b2 * p[2], b4 * p[0] + b5 * p[1] + b6 * p[2], b8 * p[0] + b9 * p[1] + b10 * p[2]);
    const xfTo = (out, p) => v3.set(out, b0 * p[0] + b1 * p[1] + b2 * p[2] + b3, b4 * p[0] + b5 * p[1] + b6 * p[2] + b7, b8 * p[0] + b9 * p[1] + b10 * p[2] + b11);
    const M = main.viewProjNJ, ow = R.outW, oh = R.outH, maxW = this.maxTex[0], maxH = this.maxTex[1];
    const screenPxTo = (out, p) => {
      const x = p[0] - eye[0], y = p[1] - eye[1], z = p[2] - eye[2];
      const cx = M[0] * x + M[4] * y + M[8] * z, cy = M[1] * x + M[5] * y + M[9] * z;
      const cw = M[3] * x + M[7] * y + M[11] * z;
      if (cw <= 1e-3) return false;
      out[0] = (cx / cw * 0.5 + 0.5) * ow; out[1] = (0.5 - cy / cw * 0.5) * oh;
      return true;
    };
    const s0 = this._s0, s1 = this._s1, s2 = this._s2, s3 = this._s3, s4 = this._s4, s5 = this._s5, s6 = this._s6, s7 = this._s7;
    const px = this._px, px0 = this._px0, px1 = this._px1, px2 = this._px2, px3 = this._px3, tan = this._tan;
    // the screen keeps its picture between the camera's frames
    this.camClock += dt;
    this.captureDt += dt;
    this.radarDt += R.simDt ?? dt;
    let camStep = 0;
    for (let k = 0; k < faces.length; k++) {
      const f = faces[k], slot = this._slotPool[k];
      if (this.videoOnly && f.kind !== 2) continue;
      const C = rotTo(slot.C, f.C); C[0] += b3; C[1] += b7; C[2] += b11;
      const N = rotTo(slot.N, f.N), U = rotTo(slot.U, f.U), Vv = rotTo(slot.V, f.V);
      // seen from inside the cabin only (the screen), from in front (a mirror), on screen, large enough to matter
      if (f.kind === 2 && cars.interior !== ci) continue;
      v3sub(s0, eye, C);
      const dEye = v3dot(s0, N);
      if (dEye <= 0.02) continue;
      if (!sphereInFrustum(main.planes, main.planeCount, C[0], C[1], C[2], Math.hypot(f.hu, f.hv))) continue;
      const okU0 = screenPxTo(px0, v3add(s1, C, U, -f.hu)), okU1 = screenPxTo(px1, v3add(s1, C, U, f.hu));
      const okV0 = screenPxTo(px2, v3add(s1, C, Vv, -f.hv)), okV1 = screenPxTo(px3, v3add(s1, C, Vv, f.hv));
      const lenU = okU0 && okU1 ? Math.hypot(px1[0] - px0[0], px1[1] - px0[1]) : maxW;
      const lenV = okV0 && okV1 ? Math.hypot(px3[0] - px2[0], px3[1] - px2[1]) : maxH;
      if (lenU < MIN_PX[0] || lenV < MIN_PX[1]) continue;
      // and some of it inside the frame (its corners' box, clipped to the screen, a few pixels across and up)
      {
        let sx0 = Infinity, sx1 = -Infinity, sy0 = Infinity, sy1 = -Infinity, behind = false;
        for (let ci4 = 0; ci4 < 4; ci4++) {
          const su = CORNERS4[ci4][0], sv = CORNERS4[ci4][1];
          v3add(s1, C, U, su * f.hu); v3add(s1, s1, Vv, sv * f.hv);
          if (!screenPxTo(px, s1)) { behind = true; break; }
          if (px[0] < sx0) sx0 = px[0]; if (px[0] > sx1) sx1 = px[0];
          if (px[1] < sy0) sy0 = px[1]; if (px[1] > sy1) sy1 = px[1];
        }
        if (!behind && (Math.min(sx1, ow) - Math.max(sx0, 0) < 4 || Math.min(sy1, oh) - Math.max(sy0, 0) < 4)) continue;
      }
      // Video comes first. While its previous frame is held, draw a newly
      // visible side mirror into the existing allocation. Grow it on the
      // next camera tick so the video never loses a frame on resize.
      const cap = f.camera ? f.camera.lcd : this.active[0]?.held ? this.size : this.maxTex;
      // (sized as the main view renders the glass: the upscaler brings both to the display's resolution)
      const sc = this.scale * Math.min(1, R.width / R.outW);
      const keep = !R.resetHistory && slot.valid && slot.f === f;
      const w = viewPixels(lenU * sc, keep ? slot.w : 0, 16, Math.min(cap[0], maxW));
      const h = viewPixels(lenV * sc, keep ? slot.h : 0, 8, Math.min(cap[1], maxH));
      const mv = slot.mv, fresh = !keep || !this.t || w > this.size[0] || h > this.size[1];
      slot.f = f; slot.fresh = fresh;
      if (f.kind === 2) {
        const cam = f.camera, step = 1 / Math.min(this.cameraHz || 60, cam.fps || 60);
        const due = fresh || this.camClock >= step - 1e-4;
        if (!due) {
          slot.held = true;
          this.active.push(slot);
          continue;
        }
        camStep = step;
        // the camera: at the tail, looking straight back, level with the car
        const O = xfTo(slot.O, cam.pos);
        if (fresh || !cam.radar) this.radar.fill(0);
        if (cam.radar) sampleRear(this.radar, cars, O, cam, this.radarDt, R.track?.sightLines);
        slot.elapsed = this.captureDt;
        this.captureDt = this.radarDt = 0;
        v3.set(s1, -b2, -b6, -b10);                    // back = -rot([0,0,1])
        v3.set(s2, b1, b5, b9);                        // up = rot([0,1,0])
        v3.normalize(s3, v3.cross(s3, s2, s1));        // right = norm(cross(up, back))
        const tx = Math.tan(cam.hfov * Math.PI / 360), ty = tx * cam.active[1] / cam.active[0];
        tan[0] = -tx; tan[1] = tx; tan[2] = -ty; tan[3] = ty;
        this._setView(mv, R, O, s3, s2, s1, tan, 0.05, w, h, fresh);
        slot.w = w; slot.h = h; slot.held = false; slot.near = 0.05;
        this.active.push(slot);
        continue;
      }
      // Refresh glass every frame to avoid alternating parallax errors at speed. Convex image distance is 1/(2k
      // + 1/s_o) for the stronger curvature k.
      const O = mirrorEye(slot.O, eye, C, N, dEye, Math.max(f.ku, f.kv));
      // the frustum: every direction the glass reflects (corners, edge middles, centre), as tangents in a camera
      // looking through the glass along its normal
      const fwd = N, up = Vv;
      v3.normalize(s1, v3.cross(s1, fwd, up));         // right
      v3.set(s2, -fwd[0], -fwd[1], -fwd[2]);           // back
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (let ia = 0; ia < 3; ia++) for (let ib = 0; ib < 3; ib++) {
        const a = TAPS3[ia] * f.hu, b = TAPS3[ib] * f.hv;
        v3add(s3, C, U, a); v3add(s3, s3, Vv, b);                         // p
        v3add(s4, N, U, a * f.ku); v3add(s4, s4, Vv, b * f.kv); v3.normalize(s4, s4); // n
        v3.normalize(s5, v3sub(s5, s3, eye));                             // i
        const idn = 2 * v3dot(s5, s4);
        v3add(s6, s5, s4, -idn);                                          // r
        const z = v3dot(s6, fwd);
        if (z <= 0.02) continue;
        const tx = v3dot(s6, s1) / z, ty = v3dot(s6, up) / z;
        if (tx < x0) x0 = tx; if (tx > x1) x1 = tx;
        if (ty < y0) y0 = ty; if (ty > y1) y1 = ty;
      }
      if (!(x1 > x0 && y1 > y0)) continue;
      // (a margin of a texel and a hair, for the bilinear taps at the glass's edge)
      const mx = (x1 - x0) * (0.01 + 1 / w), my = (y1 - y0) * (0.01 + 1 / h);
      // the near plane: just in front of the glass (the glass itself, drawn two-sided, and what is behind it, its
      // housing and the car, are not in the reflection; the housing's lip in front of the glass is, as in the real one)
      v3sub(s7, C, O);
      const near = Math.max(0.02, v3dot(s7, fwd) + f.front + 0.004);
      tan[0] = x0 - mx; tan[1] = x1 + mx; tan[2] = y0 - my; tan[3] = y1 + my;
      this._setView(mv, R, O, s1, up, s2, tan, near, w, h, fresh);
      slot.w = w; slot.h = h; slot.held = false; slot.near = near;
      this.active.push(slot);
    }
    // Keep the video and its warnings together between camera ticks.
    if (camStep) this.camClock = clamp(this.camClock - camStep, 0, camStep);
    this._clearLast();
    this.count = this.active.length;
    if (!this.count) {
      if (this.t && ++this._idleFrames >= IDLE_FREE_FRAMES) this._freeTargets();
      return;
    }
    this._idleFrames = 0;
    let W = 0, H = 0;
    for (let i = 0; i < this.count; i++) { const a = this.active[i]; if (a.w > W) W = a.w; if (a.h > H) H = a.h; }
    this._targets(Math.min(maxW, Math.ceil(W / ROUND) * ROUND), Math.min(maxH, Math.ceil(H / ROUND) * ROUND));
    for (const a of this.active) {
      a.valid = true;
      if (!a.held) this.renderList.push(a);
    }
    this.rendering = this.renderList.length > 0;
    if (!this.count) return;
    if (this.dirty) this._bind(R);
    this._upload(R);
  }

  // A view looking out of `back`'s opposite from O, its frustum tangents tan = [left, right, bottom, top] at unit
  // distance, near plane at `near`, drawn into w x h of its layer: reversed-Z, far plane at infinity, off-axis.
  _setView(mv, R, O, right, up, back, tan, near, w, h, fresh) {
    const [l, r, b, t] = tan;
    const P = this._proj ??= m4.create(), Wm = this._world ??= new Float64Array(16);
    P.fill(0);
    P[0] = 2 / (r - l); P[5] = 2 / (t - b); P[8] = (r + l) / (r - l); P[9] = (t + b) / (t - b); P[11] = -1; P[14] = near;
    m4.fromBasis(Wm, right, up, back, O);
    mv.data.set(R.main.data);
    if (fresh) mv.first = true;
    // Match the main view's eight-sample Halton (2,3) jitter. Its temporal filter also integrates the reflected
    // image.
    const ph = (R.frame % 8) + 1;
    mv.set(Wm, P, (halton(ph, 2) - 0.5) * 2 / w, (halton(ph, 3) - 0.5) * 2 / h, w, h, near);
    const d = mv.data;
    // (view rays from uv: the off-axis shift and the jitter ride in the jitter slot, which viewRay takes off the ndc;
    // motion vectors put the shift back, which the previous frame's position still carries)
    d[V.jitter] = -mv.proj[8]; d[V.jitter + 1] = -mv.proj[9]; d[V.jitter + 2] = 0; d[V.jitter + 3] = 0;
    d[V.shift] = -P[8]; d[V.shift + 1] = -P[9];
    d[V.misc2] = 1; d[V.misc2 + 2] = fresh ? 1 : 0; d[V.misc2 + 3] = 1;
    d[V.outSize] = w; d[V.outSize + 1] = h; d[V.outSize + 2] = 1 / w; d[V.outSize + 3] = 1 / h;
    d[V.pad + 2] = 1;
    // Terrain still morphs to its parent at the original ring boundaries.
    // Match the index stride to this lens, even on narrow telephoto feeds.
    const focal = h * P[5] / 2;
    mv.terrainStep = focal < 110 ? 4 : focal < 680 ? 2 : 1;
    d[V.pad + 3] = mv.terrainStep * 2 - 1;
  }

  _upload(R) {
    const d = this.data, eye = R.main.pos;
    d.fill(0, 0, MIRROR_SLOTS * 64);
    const W = this.size[0], H = this.size[1], T2 = T_GLASS * T_GLASS;
    for (let i = 0; i < this.active.length; i++) {
      const a = this.active[i], o = a.k * 64, f = a.f, mv = a.mv;
      const C = a.C, U = a.U, Vv = a.V, N = a.N, O = a.O;
      for (let j = 0; j < 3; ++j) {
        d[o + j] = C[j] - eye[j];
        d[o + 16 + j] = O[j] - eye[j];
      }
      d[o + 3] = f.kind;
      d[o + 4] = U[0]; d[o + 5] = U[1]; d[o + 6] = U[2]; d[o + 7] = f.hu;
      d[o + 8] = Vv[0]; d[o + 9] = Vv[1]; d[o + 10] = Vv[2]; d[o + 11] = f.hv;
      d[o + 12] = N[0]; d[o + 13] = N[1]; d[o + 14] = N[2]; d[o + 15] = f.ku;
      d[o + 19] = f.kv;
      d[o + 20] = a.w / W; d[o + 21] = a.h / H; d[o + 22] = a.near; d[o + 23] = a.held ? 1 : 0;
      d[o + 24] = AL_UNDER_GLASS[0]; d[o + 25] = AL_UNDER_GLASS[1]; d[o + 26] = AL_UNDER_GLASS[2]; d[o + 27] = T2;
      if (f.camera) {
        // The panel dims as the light falls (night anti-glare dimming), and the rear camera's exposure ceiling is
        // tightened toward the driver's adapted exposure so dark wet night asphalt does not crank ISO to daytime grey.
        const cam = f.camera, eAdapt = Math.max(1e-12, 8 * R.preExp);
        const dayRatio = Math.min(1, DAY_EXPOSURE / eAdapt);
        const dusk = Math.min(1, Math.sqrt(dayRatio * 6)), nightDim = 0.62 + 0.38 * dusk;
        // Adapt the rear display to ambient light, keeping it dim enough to preserve night vision.
        const peak = Math.min(cam.nits, 0.85 * nightDim / eAdapt);
        d[o + 28] = peak; d[o + 29] = peak / (cam.contrast || 500);
        d[o + 30] = Math.min(1, cam.active[0] / (2 * f.hu)); d[o + 31] = Math.min(1, cam.active[1] / (2 * f.hv));
        if (!a.held) {
          const fresh = !this.meterOn || a.fresh;
          const hiBand = 1.65 + 3.35 * Math.sqrt(dayRatio);
          const md = this.meterData;
          md[0] = a.w / W; md[1] = a.h / H; md[2] = a.k; md[3] = 0;
          // Lift the mid-tones when a sunlit panel has run out of backlight.
          md[4] = clamp(0.20 / Math.sqrt(peak * eAdapt), 0.24, 0.55) * dusk;
          md[6] = hiBand;
          md[5] = fresh ? 1 : -Math.expm1(-a.elapsed * 2.32);
          md[7] = fresh ? 1 : -Math.expm1(-a.elapsed * 6);      // close faster on a bright light
          gpu.device.queue.writeBuffer(this.meterU, 0, md);
          this.meterSlot = a.k; this.meterOn = true;
        }
      }
      d.set(mv.viewProjNJ, o + 32); d.set(mv.prevViewProjNJ, o + 48);
      if (!a.held) mv.upload();
    }
    gpu.device.queue.writeBuffer(this.ubo, 0, d);
  }

  // The views on the GPU: their culling, G-buffers, diffuse light, lighting and sky (after the main view's G-buffer,
  // in a command buffer of their own: renderer.js).
  render(enc, R) {
    const list = this.renderList;
    if (!list.length) return;
    const cars = R._cars();
    // The actual off-axis planes include half a pixel for jitter. The road
    // and terrain each get a list per view. Vegetation shares one dispatch.
    const scale = R.lodScale * Math.tan(R.fovY / 2) * 2 / R.height;
    let lodScale = 0;
    for (const a of list) {
      const px = a.h * a.mv.projNJ[5] / 2;
      a.mv.lodScale = scale * px;
      lodScale = Math.max(lodScale, a.mv.lodScale);
      const tail = a.f.kind === 2, limit = Math.hypot(a.w, a.h) / 2;
      for (const dr of R.drawables) dr.cullView?.(a.mv, MIRROR_RUNS + a.k, px, limit, tail ? cars.cabinCar : -1);
    }
    for (const dr of R.drawables) dr.prepareMirrors?.(R, list, lodScale);
    if (R._prof) R._prof.prefix = 'mirror/';
    R.cull(enc, true);
    if (R._prof) R._prof.prefix = '';
    for (let i = 0; i < list.length; i++) {
      const a = list[i], { k, mv, w, h } = a, att = this._gpAtt[k];
      mv.mirrorIndex = i;
      for (const dr of R.drawables) dr.cover?.(enc, mv, MIRROR_RUNS + k);
      const gp = enc.beginRenderPass({ label: 'mirror-gbuffer', colorAttachments: att.colors, depthStencilAttachment: att.depth });
      gp.setViewport(0, 0, w, h, 0, 1); gp.setScissorRect(0, 0, w, h);
      R.drawGBuffer(gp, mv, MIRROR_RUNS + k);
      gp.end();
      if (this.giGroups[k]) {
        const c = enc.beginComputePass({ label: 'mirror-gi' });
        dispatch2D(c, R.gi.pProbe, this.giGroups[k], Math.ceil(w / 2), Math.ceil(h / 2));
        c.end();
        this.giCleared = false;
      } else if (!this.giCleared) { clearTextures(enc, 'mirror-gi-clear', [this.t.gi]); this.giCleared = true; }
      const pLit = enc.beginRenderPass({ label: 'mirror-lighting', colorAttachments: att.litColors });
      pLit.setViewport(0, 0, w, h, 0, 1); pLit.setScissorRect(0, 0, w, h);
      pLit.setPipeline(R.lighting.pipeline); pLit.setBindGroup(0, this.lightGroups[k].lit); pLit.draw(3); pLit.end();
      const pAtmo = enc.beginRenderPass({ label: 'mirror-atmosphere', colorAttachments: att.atmoColors });
      pAtmo.setViewport(0, 0, w, h, 0, 1); pAtmo.setScissorRect(0, 0, w, h);
      pAtmo.setPipeline(R.lighting.atmoPipeline); pAtmo.setBindGroup(0, this.lightGroups[k].atmo); pAtmo.draw(3); pAtmo.end();
      if (R._fx && !R._fx.idle) {
        const mp = enc.beginRenderPass({
          label: 'mirror-particles',
          colorAttachments: [{ view: this.v.hdr[k], loadOp: 'load', storeOp: 'store' }],
          depthStencilAttachment: { view: this.v.depth[k], depthReadOnly: true },
        });
        mp.setViewport(0, 0, w, h, 0, 1); mp.setScissorRect(0, 0, w, h);
        R._fx.draw(mp, R, mv.ubo, this.v.depth[k], k + 1);
        mp.end();
      }
      if (a.f.kind === 2 && this.meterSlot === k) {
        const c = enc.beginComputePass({ label: 'mirror-meter' });
        c.setPipeline(this.meterPipe); c.setBindGroup(0, this.meterGroup); c.dispatchWorkgroups(1); c.end();
      }
    }
  }

  // The glass of the followed car with what its views saw (renderer.js, the forward transparent pass).
  composite(pass, R) {
    if (!this.count) return;
    const cars = R._cars(), ci = cars.cabinCar;
    const model = cars.models[cars.modelIndex[ci]], mesh = this._mesh(model, this._faces(model));
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, this.group);
    pass.setVertexBuffer(0, mesh.vb);
    pass.setVertexBuffer(1, cars.bodyBuf);
    pass.setIndexBuffer(mesh.ib, 'uint32');
    pass.drawIndexed(mesh.count, 1, 0, 0, ci);
  }
}

export { MIRROR_RGB, MIRROR_RUNS, MIRROR_SLOTS, Mirrors, mirrorFaces, mirrorEye };
