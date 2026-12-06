// Rear-view mirrors and the rear-view camera's screen of the car the camera follows, with real reflections.
//
// What a mirror shows is the scene itself, rendered each frame from the mirror's own viewpoint through the same deferred
// pipeline as the main view (renderer.js): the same G-buffer of every drawable, the same lighting pass (sun, cascades,
// the probe volume's diffuse light, lamps and headlamps, rain on the surfaces, sky, clouds and fog), so a car behind
// is lit, shadowed and wet in the mirror as it is when it passes. A mirror's view is the planar-reflection camera of
// real-time rendering: the eye reflected in the mirror's plane, looking through the mirror (Akenine-Moller et al.,
// "Real-Time Rendering", 4th ed., 2018, on planar reflections). Its frustum is the off-axis one through the mirror's outline
// with its near plane in the mirror's plane, the "generalized perspective projection" of a viewer through a fixed
// window (Kooima, 2008): the projection plane is the glass itself, so nothing behind the glass (the housing, the car)
// is drawn and the picture maps onto the glass texel for texel. This is what Lengyel's oblique near plane does for a
// view kept on the eye's axis (Lengyel, "Oblique View Frustum Depth Projection and Clipping", JGT 10(2), 2005); a
// frustum turned to face the plane makes the near plane the clip plane by construction, and keeps reversed-Z depth
// exact. Racing simulators render their mirrors as views of their own too, and offer the trade as settings (Assetto
// Corsa Competizione: the rear-view mirrors' resolution, their visibility distance and a frame-rate limit), here
// made by the glass's size on screen and by the effects cut below.
//
// A convex mirror has no single virtual eye: each point of the glass reflects about its own normal. Its view is taken
// from the paraxial image of the eye in it (the mirror equation, 1/s_o + 1/s_i = 2/R, with R < 0 for a convex face:
// the image sits behind the glass, nearer than the eye's distance), with a frustum wide enough for every reflected
// direction across the glass; each pixel of the glass then reads the true reflected ray's direction from that picture,
// corrected once for parallax by the picture's own depth (where a near object stands off the ray). The residual is of
// the order of the glass's size, a few centimetres, against objects metres away.
//
// The rear-view camera's screen (LMH: cameras and screens for rear vision are allowed, carassets.js) is a camera at
// the tail whose picture the screen shows mirrored left to right, as a mirror would, at the panel's luminance; it is
// redrawn at the camera's frame rate (60 per second, Gentex), not the game's.
//
// Cost (renderer.js: only the mirrors on screen, of the followed car only): the shared G-buffer, the probe volume's
// diffuse light (gi.js) and the lighting and atmosphere passes, at about the glass's size on screen; cut: screen-space
// ambient occlusion and reflections (the lighting pass's environment and probes stand in), the traced diffuse light of
// Ultra (the probes stand in), the froxel volume, traced clouds (the cloud panorama stands in) and falling rain
// streaks (volumetric spray/smoke/dust puffs ARE drawn). Trees and terrain take one culling for all views.
import { gpu, texture, uniformBuffer, storageBuffer, shader, renderPipeline, computePassPipeline, sampler, bindGroup, entryBindGroup, vertexBuffer, indexBuffer, dispatch2D, clearTextures } from '../gpu/device.js';
import { v3, m4, sphereInFrustum, clamp } from '../core/math.js';
import { V, WGSL_VIEW, WGSL_COMMON, GBUFFER_FORMATS, DEPTH_FORMAT, HDR_FORMAT, frameBindGroup, transparentTargets, halton } from './common.js';
import { ZONE } from '../world/carslot.js';
import { carLod } from './carlod.js';

// cars.runs / people runs index of the first mirror view (0 is the main view, 1 to 4 the shadow cascades)
const MIRROR_RUNS = 5;
const SLOTS = 3;

// ---- the glass: aluminium behind float glass (second-surface mirror)
// Aluminium's optical constants (Rakic, "Algorithm for the determination of intrinsic optical constants of metal
// films: application to aluminum", Appl. Opt. 34, 4755, 1995) at 652, 564 and 443 nm, for r, g, b; the glass a
// soda-lime float glass of n = 1.52 (EN 572-2), 2 mm thick, whose light transmittance is 91% (Pilkington Optifloat
// Clear 2 mm, EN 410): its internal transmittance follows from the two surfaces' Fresnel loss. The metal under the
// glass reflects |(n_g - N) / (n_g + N)|^2, N = n + ik; the mirror as a whole, the front face's Fresnel reflection plus
// the metal's light seen through the glass twice, with the reflections between the two summed:
//   R = F + (1 - F)^2 rho T^2 / (1 - F rho T^2).
// That is 85 to 87% (a touch blue, as an aluminium mirror is), within the 80-90% of aluminium-backed mirrors and above
// the 40% UN ECE R46 asks of a road car's (6.1.2.2.5).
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
// cheap reflection of the G-buffer (cars.js ZONE.MIRROR); and the largest picture a view renders.
const MIN_PX = [24, 8];
// The main view's metered exposure on a sunlit afternoon (measured: Sarthe, dusk(-1), the meter at the ceiling of its
// band, 1.18e-4): the light in which the rear-view screen runs at its full luminance.
const DAY_EXPOSURE = 1.18e-4;
// The rear-view screen's white as a share of the display's white (its picture rolls off below that: COMPOSITE).
const SCREEN_WHITE = 0.85;
const MAX_TEX = [1024, 320];
const ROUND = 64;
const IDLE_FREE_FRAMES = 120;
const QUALITY = {
  low:    { enabled: false, scale: 0,    maxTex: [0, 0] },
  medium: { enabled: true,  scale: 0.5,  maxTex: [512, 256] },
  high:   { enabled: true,  scale: 0.65, maxTex: [768, 256] },
  ultra:  { enabled: true,  scale: 0.85, maxTex: [1024, 320] },
};

// The rear-view camera's auto exposure: the mean log luminance of its picture (16 x 16 samples of it) between the
// same percentiles as the main view's meter (post.js: 40 and 93%, so a dark sky does not push a night picture's
// lit road to white), brought to mid grey, 0.18 (the "key" of a normal scene: Reinhard et al., "Photographic Tone
// Reproduction for Digital Images", SIGGRAPH 2002), clamped around the driver's adapted exposure (mu.q.z) so night
// views stay authentically dark instead of cranking ISO up to daytime brightness.
const METER_WGSL = /* wgsl */`
${WGSL_VIEW}
// rect: xy = the picture's share of its layer, z = layer; p: x = key, y = blend (1: snap), zw = band; q: xy = percentiles, z = adapted exposure
struct MeterU { rect: vec4f, p: vec4f, q: vec4f }
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> mu: MeterU;
@group(0) @binding(2) var pic: texture_2d_array<f32>;
@group(0) @binding(3) var<storage, read_write> meter: array<f32, 4>;
var<workgroup> acc: array<f32, 256>;
@compute @workgroup_size(16, 16) fn main(@builtin(local_invocation_index) li: u32, @builtin(local_invocation_id) id: vec3u) {
  let dims = vec2f(textureDimensions(pic).xy);
  let uv = (vec2f(id.xy) + 0.5) / 16.0 * mu.rect.xy;
  let c = textureLoad(pic, vec2i(uv * dims), i32(mu.rect.z), 0).rgb / max(view.preExp.x, 1e-12);
  acc[li] = log2(max(dot(c, vec3f(0.2126, 0.7152, 0.0722)), 1e-4));
  workgroupBarrier();
  // (sorted: a bitonic sort of the 256 samples)
  for (var k = 2u; k <= 256u; k = k << 1u) {
    for (var j = k >> 1u; j > 0u; j = j >> 1u) {
      let o = li ^ j;
      if (o > li) {
        let x = acc[li]; let y = acc[o];
        if ((x > y) == ((li & k) == 0u)) { acc[li] = y; acc[o] = x; }
      }
      workgroupBarrier();
    }
  }
  if (li == 0u) {
    let i0 = u32(mu.q.x * 256.0); let i1 = max(u32(mu.q.y * 256.0), i0 + 1u);
    var sum = 0.0;
    for (var i = i0; i < i1; i++) { sum += acc[i]; }
    let guide = select(view.sunColor.w, mu.q.z, mu.q.z > 0.0);
    let goal = clamp(mu.p.x / exp2(sum / f32(i1 - i0)), guide * mu.p.z, guide * mu.p.w);
    let prev = meter[0];
    meter[0] = select(exp2(mix(log2(max(prev, 1e-30)), log2(goal), mu.p.y)), goal, prev <= 0.0 || mu.p.y >= 1.0);
  }
}`;

// the composite: the glass of the followed car's mirrors drawn again in the forward transparent pass (renderer.js),
// over the lit G-buffer, with what each mirror's view saw
const COMPOSITE_WGSL = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
struct Face {
  c: vec4f,        // centre of the glass (world), w = kind: 0 not drawn this frame, 1 mirror, 2 camera screen
  u: vec4f,        // across the glass (world), w = half width (m)
  v: vec4f,        // up the glass, w = half height
  n: vec4f,        // its normal, toward the viewer, w = curvature across (1 / m, 0 flat)
  o: vec4f,        // the view's eye (world), w = curvature up the glass
  rect: vec4f,     // xy = the view's share of its layer (w / W, h / H), z = its near plane (m), w = 1: the screen's
                   // picture was not redrawn this frame
  refl: vec4f,     // mirror: rgb = the aluminium's reflectance under the glass, w = the glass's internal transmittance
                   // (two passes, at normal incidence)
  scr: vec4f,      // screen: x = peak luminance (nits), y = black level, zw = the active area's half extents over the face's
  vp: mat4x4f,     // the view's view-projection (no jitter)
  pvp: mat4x4f,    // last frame's
}
struct MirrorU { faces: array<Face, ${SLOTS}>, head: vec4f }   // head: x = FSR transparency & composition mask, y = reactive mask
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> mu: MirrorU;
@group(0) @binding(2) var mHdr: texture_2d_array<f32>;
@group(0) @binding(3) var mDepth: texture_depth_2d_array;
@group(0) @binding(4) var mVel: texture_2d_array<f32>;
@group(0) @binding(5) var lin: sampler;
@group(0) @binding(6) var<storage, read> meter: array<f32, 4>;    // the rear-view camera's exposure (METER_WGSL)
struct VIn {
  @location(0) pos: vec4f,                                   // MODEL-frame position, w = face index
  @location(4) m0: vec4f, @location(5) m1: vec4f, @location(6) m2: vec4f,
  @location(7) p0: vec4f, @location(8) p1: vec4f, @location(9) p2: vec4f,
}
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f, @location(1) cur: vec4f, @location(2) prev: vec4f,
  @location(3) @interpolate(flat) face: u32,
}
fn xf(r0: vec4f, r1: vec4f, r2: vec4f, p: vec3f) -> vec3f { return vec3f(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w); }
@vertex fn vs(v: VIn) -> VOut {
  var o: VOut;
  let wp = xf(v.m0, v.m1, v.m2, v.pos.xyz);
  let pp = xf(v.p0, v.p1, v.p2, v.pos.xyz);
  o.pos = view.viewProj * vec4f(wp, 1.0);
  o.wp = wp;
  o.cur = view.viewProjNJ * vec4f(wp, 1.0);
  o.prev = view.prevViewProjNJ * vec4f(pp, 1.0);
  o.face = u32(v.pos.w + 0.5);
  return o;
}
fn velocityFrom(cur: vec4f, prev: vec4f) -> vec2f {
  let v = (cur.xy / max(cur.w, 1e-4) - prev.xy / max(prev.w, 1e-4)) * vec2f(0.5, -0.5);
  return clamp(finite4(vec4f(v, 0.0, 0.0), vec4f(0.0)).xy, vec2f(-2.0), vec2f(2.0));
}
// where a point (w = 1) or a direction (w = 0) falls in a view's picture: uv, and the clip w (> 0 in front)
fn pictureUV(m: mat4x4f, q: vec4f) -> vec3f {
  let c = m * q;
  return vec3f(ndcToUv(c.xy / max(abs(c.w), 1e-6) * sign(c.w)), c.w);
}
struct COut { @location(0) color: vec4f, @location(1) velocity: vec4f, @location(2) masks: vec4f }
@diagnostic(off, derivative_uniformity)
@fragment fn fs(in: VOut) -> COut {
  let F = mu.faces[in.face];
  let kind = F.c.w;
  if (kind < 0.5) { discard; }
  let I = normalize(in.wp - view.camPos.xyz);
  let d = in.wp - F.c.xyz;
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
        let t = (z - dot(in.wp - F.o.xyz, F.n.xyz)) / max(dot(R, F.n.xyz), 0.05);
        let q = pictureUV(F.vp, vec4f(in.wp + R * max(t, 0.0), 1.0));
        if (q.z > 0.0) { uv = q.xy; }
      }
    }
  }
  // (the map from the picture to the screen, for the picture's motion below; taken before any clamp)
  let dx = dpdx(uv); let dy = dpdy(uv);
  let layer = i32(in.face);
  let dims = vec2f(textureDimensions(mHdr).xy);
  let inside = all(uv >= vec2f(0.0)) && all(uv <= vec2f(1.0));
  let uvL = clamp(uv * F.rect.xy, 0.5 / dims, F.rect.xy - 0.5 / dims);
  let L = textureSampleLevel(mHdr, lin, uvL, layer, 0.0).rgb;     // pre-exposed, as the main view's targets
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
  // On screen: the glass moves with the car (its own motion vector) and the picture moves across the glass. The
  // picture's motion vm (its uv) is carried to the screen through the inverse of the map's derivatives (uv per pixel),
  // so the upscaler reprojects the reflection by its own motion, not the glass's (FSR 3.1's motion vectors are per
  // pixel of what the pixel shows; a reflection is "composited" content of its own).
  var vel = velocityFrom(in.cur, in.prev);
  let act = !screen || all(abs(vec2f(a / (F.u.w * F.scr.z), b / (F.v.w * F.scr.w))) <= vec2f(1.0));
  let det = dx.x * dy.y - dy.x * dx.y;
  if (act && abs(det) > 1e-14 && inside) {
    let dp = vec2f(dy.y * vm.x - dy.x * vm.y, dx.x * vm.y - dx.y * vm.x) / det;      // pixels
    vel += clamp(dp * view.size.zw, vec2f(-0.25), vec2f(0.25));
  }
  var o: COut;
  o.velocity = vec4f(vel, 0.0, 1.0);
  o.masks = select(vec4f(0.0), vec4f(mu.head.y, mu.head.x, 0.0, 0.0), act);
  if (screen) {
    // An LCD shows what the camera encodes: the scene through the camera's exposure (its own auto exposure, METER_WGSL)
    // and a highlight roll-off (x / (1 + x)), at the panel's peak luminance over its black level. Active pixels replace
    // the underlying G-buffer (0.92 premultiplied alpha leaves a subtle cover-glass sheen); bezel pixels stay untouched.
    let x = max(L / max(view.preExp.x, 1e-12), vec3f(0.0)) * meter[0];
    let lum = F.scr.y + (F.scr.x - F.scr.y) * x / (1.0 + x);
    o.color = vec4f(hdr3(select(vec3f(0.0), lum, act) * view.preExp.x), select(0.0, 0.92, act));
    return o;
  }
  // The mirror: the front face's Fresnel reflection and the aluminium's seen through the glass (refracted, so the
  // path in the glass grows as 1 / cos t), the reflections between them summed (see MIRROR_RGB).
  let F0 = ${F0_GLASS.toFixed(5)};
  let Ff = F0 + (1.0 - F0) * pow(1.0 - cosI, 5.0);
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
    const opt = (model.mirrorOptics || []).find((e) => e.box && C.every((x, k) => x >= e.box[0][k] && x <= e.box[1][k])) || {};
    // curvature across and up the face: from a turn of its normal over its width, or a radius
    const ku = opt.turn ? opt.turn[0] / (2 * hu) : opt.radius && isFinite(opt.radius[0]) ? 1 / opt.radius[0] : 0;
    const kv = opt.turn ? opt.turn[1] / (2 * hv) : opt.radius && isFinite(opt.radius[1]) ? 1 / opt.radius[1] : 0;
    const camera = zone === ZONE.REARVIEW ? opt.camera || null : null;
    if (zone === ZONE.REARVIEW && !camera) continue;
    // (front: how far the mesh's glass stands out of its plane toward the viewer, the view's near plane lies past it)
    faces.push({ tris: list, C, N, U, V: Vv, hu, hv, ku, kv, front, kind: camera ? 2 : 1, camera });
  }
  // the screen first, then the mirrors by size
  faces.sort((a, b) => (b.kind - a.kind) || (b.hu * b.hv - a.hu * a.hv));
  return faces.slice(0, SLOTS);
}

const CORNERS4 = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
const TAPS3 = [-1, 0, 1];
const SIGNS2 = [-1, 1];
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
    for (let k = 0; k < SLOTS; k++) { const v = new View('mirror' + k); v.isMirror = true; this.views.push(v); }
    this.union = new View('mirror-union');
    this.union.isMirror = true;
    this.active = [];            // this frame's faces: pooled slot entries
    this._renderList = [];
    this._slotPool = [];
    this.last = [];
    for (let k = 0; k < SLOTS; k++) {
      this._slotPool.push({ k, f: null, C: [0, 0, 0], N: [0, 0, 0], U: [0, 0, 0], V: [0, 0, 0], O: [0, 0, 0], mv: this.views[k], w: 0, h: 0, held: false, near: 0.05, fresh: false });
      this.last.push({ valid: false, face: null, w: 0, h: 0, near: 0.05, O: [0, 0, 0] });
    }
    this._s0 = [0, 0, 0]; this._s1 = [0, 0, 0]; this._s2 = [0, 0, 0]; this._s3 = [0, 0, 0];
    this._s4 = [0, 0, 0]; this._s5 = [0, 0, 0]; this._s6 = [0, 0, 0]; this._s7 = [0, 0, 0];
    this._px = [0, 0]; this._px0 = [0, 0]; this._px1 = [0, 0]; this._px2 = [0, 0]; this._px3 = [0, 0];
    this._tan = [0, 0, 0, 0];
    this._uPts = Array.from({ length: SLOTS * 4 }, () => [0, 0, 0]);
    this._uDirs = Array.from({ length: SLOTS * 4 }, () => [0, 0, 0]);
    this.count = 0;              // views rendered or shown this frame
    this.rendering = false;      // any of them rendered this frame (not a held camera picture)
    this.tc = 0.35;              // FSR's transparency & composition mask over the glass (_upload)
    this.data = new Float32Array(SLOTS * 64 + 4);
    this.size = [0, 0];
    this.faceCache = new Map();
    this.meshCache = new Map();
    this.camClock = 0;
    this._idleFrames = 0;
    this.dirty = true;
  }

  setQuality(q) {
    const cfg = QUALITY[q] || QUALITY.high;
    this.enabled = cfg.enabled;
    this.scale = cfg.scale;
    this.maxTex = cfg.maxTex;
    if (!this.enabled) {
      this._freeTargets();
    } else if (this.t && (this.size[0] > this.maxTex[0] || this.size[1] > this.maxTex[1])) {
      this._freeTargets();
    }
  }

  _clearLast() { for (let k = 0; k < SLOTS; k++) this.last[k].valid = false; }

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

  async init(textures) {
    this.textures = textures;
    for (const v of [...this.views, this.union]) v.group = frameBindGroup(v.ubo, textures);
    this.ubo = uniformBuffer('mirrors', this.data.byteLength);
    this.meterU = uniformBuffer('mirror-meter-u', 48); this.meterData = new Float32Array(12);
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
      for (const t of f.tris) for (let j = 0; j < 3; j++) { const q = I[t + j] * 3; idx.push(verts.length / 4); verts.push(P[q], P[q + 1], P[q + 2], k); }
    });
    m = { vb: vertexBuffer('mirror-glass', new Float32Array(verts)), ib: indexBuffer('mirror-glass-ib', new Uint32Array(idx.length % 2 ? [...idx, 0] : idx)), count: idx.length };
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
      g0: g[0], g1: g[1], g2: g[2], lit: texture('mirror-lit', HDR_FORMAT, W, H, { usage: RT }), masks: texture('mirror-masks', 'rg8unorm', W, H, { usage: RT }),
      gi: texture('mirror-gi', 'rgba16float', hw, hh, { usage: ST }), spec: texture('mirror-gi-spec', 'rgba16float', hw, hh, { usage: ST }),
      hdr: texture('mirror-hdr', HDR_FORMAT, W, H, { usage: RT | GPUTextureUsage.COPY_SRC, layers: SLOTS }),   // (copy: developer read-backs)
      vel: texture('mirror-velocity', GBUFFER_FORMATS[3], W, H, { usage: RT | GPUTextureUsage.COPY_SRC, layers: SLOTS }),
      depth: texture('mirror-depth', DEPTH_FORMAT, W, H, { usage: RT, layers: SLOTS }),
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
      clouds: R.clouds, vol: R.vol, ssr: this.dummy, carUbo: R.carUbo, gi: v.gi, giSpec: v.spec,
    }));
    this.giGroups = this.views.map((mv, k) => R.gi.probeGroupFor(mv.ubo, v.depth[k], v.g[1], v.g[2], v.gi, v.spec));
    this.group = entryBindGroup(this.pipe, COMPOSITE_WGSL, 'fs', [R.main.ubo, { buffer: this.ubo }, v.hdrA, v.depthA, v.velA, sampler('linear'), { buffer: this.meterBuf }], 'mirror-composite');
    this.meterGroup = bindGroup(this.meterPipe, 0, [R.main.ubo, { buffer: this.meterU }, v.hdrA, { buffer: this.meterBuf }], 'mirror-meter');
    this.giCleared = false;
    this.dirty = false;
  }

  // Which of the followed car's faces are on screen this frame, and their views. R: the renderer, its main view set
  // for this frame; dt: the frame's time step.
  plan(R, dt) {
    this.active.length = 0; this.count = 0; this.rendering = false;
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
      const cx = M[0] * p[0] + M[4] * p[1] + M[8] * p[2] + M[12], cy = M[1] * p[0] + M[5] * p[1] + M[9] * p[2] + M[13];
      const cw = M[3] * p[0] + M[7] * p[1] + M[11] * p[2] + M[15];
      if (cw <= 1e-3) return false;
      out[0] = (cx / cw * 0.5 + 0.5) * ow; out[1] = (0.5 - cy / cw * 0.5) * oh;
      return true;
    };
    const s0 = this._s0, s1 = this._s1, s2 = this._s2, s3 = this._s3, s4 = this._s4, s5 = this._s5, s6 = this._s6, s7 = this._s7;
    const px = this._px, px0 = this._px0, px1 = this._px1, px2 = this._px2, px3 = this._px3, tan = this._tan;
    // the screen keeps its picture between the camera's frames
    this.camClock += dt;
    let camDue = false;
    for (let k = 0; k < faces.length; k++) {
      const f = faces[k], slot = this._slotPool[k];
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
      const cap = f.camera ? f.camera.lcd : this.maxTex;
      // (sized as the main view renders the glass: the upscaler brings both to the display's resolution)
      const sc = this.scale * Math.min(1, R.width / R.outW);
      const w = clamp(Math.ceil(lenU * sc), 16, Math.min(cap[0], maxW)), h = clamp(Math.ceil(lenV * sc), 8, Math.min(cap[1], maxH));
      const mv = this.views[k], prev = this.last[k];
      const fresh = R.resetHistory || !prev.valid || prev.face !== f || !this.t || w > this.size[0] || h > this.size[1];
      slot.k = k; slot.f = f; slot.mv = mv; slot.fresh = fresh;
      if (f.kind === 2) {
        const cam = f.camera, step = 1 / (cam.fps || 60);
        const due = fresh || this.camClock >= step - 1e-4 || prev.w !== w || prev.h !== h;
        if (!due) {
          slot.w = prev.w; slot.h = prev.h; slot.held = true; slot.near = prev.near;
          v3.set(slot.O, prev.O[0], prev.O[1], prev.O[2]);
          this.active.push(slot);
          continue;
        }
        camDue = true;
        // the camera: at the tail, looking straight back, level with the car
        const O = xfTo(slot.O, cam.pos);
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
      // (A mirror is drawn every frame. Drawn every other frame, the frame between showed the last picture from where
      // the glass now is: at speed the eye had moved a metre and more, the road beside the car stood elsewhere in
      // it, and the two pictures alternated on the glass as a double image.)
      // The mirror's view. Flat: the eye reflected in the glass's plane. Convex: the eye's paraxial image, nearer the
      // glass by the mirror equation (|s_i| = 1 / (2 k + 1 / s_o), k the stronger curvature).
      const kmax = Math.max(f.ku, f.kv), si = 1 / (2 * kmax + 1 / dEye);
      v3add(s0, eye, N, -dEye);                       // foot
      const O = v3add(slot.O, s0, N, -si);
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
    if (camDue) {
      // (the camera's next frame is due one period after this one; a frame the game could not show is dropped)
      const step = 1 / (faces[0].camera?.fps || 60);
      this.camClock = this.camClock >= step ? Math.min(this.camClock - step, step) : 0;
    }
    this._clearLast();
    for (let i = 0; i < this.active.length; i++) {
      const a = this.active[i], L = this.last[a.k];
      L.valid = true; L.face = a.f; L.w = a.w; L.h = a.h; L.near = a.near;
      L.O[0] = a.O[0]; L.O[1] = a.O[1]; L.O[2] = a.O[2];
    }
    this.count = this.active.length;
    if (!this.count) {
      if (this.t && ++this._idleFrames >= IDLE_FREE_FRAMES) this._freeTargets();
      return;
    }
    this._idleFrames = 0;
    let W = 0, H = 0;
    for (let i = 0; i < this.count; i++) { const a = this.active[i]; if (a.w > W) W = a.w; if (a.h > H) H = a.h; }
    if (this._targets(Math.min(maxW, Math.ceil(W / ROUND) * ROUND), Math.min(maxH, Math.ceil(H / ROUND) * ROUND))) {
      // (new targets: any held slot cannot survive; drop it for this frame and mark last invalid so next frame draws)
      let wr = 0;
      for (let i = 0; i < this.count; i++) {
        const a = this.active[i];
        if (a.held) { this.last[a.k].valid = false; continue; }
        this.active[wr++] = a;
      }
      this.active.length = this.count = wr;
    }
    let anyRender = false;
    for (let i = 0; i < this.count; i++) if (!this.active[i].held) { anyRender = true; break; }
    this.rendering = anyRender;
    if (!this.count) return;
    if (this.dirty) this._bind(R);
    this._union(R);
    this._upload(R);
  }

  // A view looking out of `back`'s opposite from O, its frustum tangents tan = [left, right, bottom, top] at unit
  // distance, near plane at `near`, drawn into w x h of its layer: reversed-Z, far plane at infinity, off-axis.
  _setView(mv, R, O, right, up, back, tan, near, w, h, fresh) {
    const [l, r, b, t] = tan;
    const P = this._proj || (this._proj = m4.create()), Wm = this._world || (this._world = m4.create());
    P.fill(0);
    P[0] = 2 / (r - l); P[5] = 2 / (t - b); P[8] = (r + l) / (r - l); P[9] = (t + b) / (t - b); P[11] = -1; P[14] = near;
    m4.fromBasis(Wm, right, up, back, O);
    mv.data.set(R.main.data);
    if (fresh) mv.first = true;
    // A sub-pixel jitter, Halton (2, 3) over 8 frames as the main view's TAA: the picture is drawn once a pixel, and
    // what is finer than its pixels (asphalt's glints under the lamps, a distant fence) aliased into a fixed pattern;
    // jittered, the glass's pixels differ from frame to frame by that detail, which the upscaler's accumulation over
    // the main view (the glass's own motion vectors, composite below) averages as it does the main view's.
    const ph = (R.frame % 8) + 1;
    mv.set(Wm, P, (halton(ph, 2) - 0.5) * 2 / w, (halton(ph, 3) - 0.5) * 2 / h, w, h, near);
    const d = mv.data;
    // (view rays from uv: the off-axis shift and the jitter ride in the jitter slot, which viewRay takes off the ndc)
    d[V.jitter] = -mv.proj[8]; d[V.jitter + 1] = -mv.proj[9]; d[V.jitter + 2] = 0; d[V.jitter + 3] = 0;
    d[V.misc2] = 1; d[V.misc2 + 2] = fresh ? 1 : 0; d[V.misc2 + 3] = 1;
    d[V.outSize] = w; d[V.outSize + 1] = h; d[V.outSize + 2] = 1 / w; d[V.outSize + 3] = 1 / h;
    d[V.pad + 2] = 1;
  }

  // One frustum holding every drawn view's, for the drawables that cull once per frame (trees on the GPU, the
  // terrain's quadtree): from behind the views' eyes, wide enough for all their near corners and directions.
  _union(R) {
    const list = this._renderList; list.length = 0;
    for (let i = 0; i < this.active.length; i++) if (!this.active[i].held) list.push(this.active[i]);
    const nL = list.length;
    if (!nL) return;
    const F = this._s0, U0 = this._s1, O = this._s2, up0 = this._s3, right = this._s4, up = this._s5, negF = this._s6, tmp = this._s7;
    v3.set(F, 0, 0, 0); v3.set(U0, 0, 0, 0);
    const invL = 1 / nL;
    for (let i = 0; i < nL; i++) {
      const W = list[i].mv.world, pos = list[i].mv.pos;
      F[0] -= W[8]; F[1] -= W[9]; F[2] -= W[10];
      U0[0] += pos[0] * invL; U0[1] += pos[1] * invL; U0[2] += pos[2] * invL;
    }
    v3.normalize(F, F);
    const pts = this._uPts, dirs = this._uDirs;
    let np = 0;
    for (let i = 0; i < nL; i++) {
      const a = list[i], W = a.mv.world, P = a.mv.projNJ, pos = a.mv.pos, nr = a.near;
      for (let ix = 0; ix < 2; ix++) for (let iy = 0; iy < 2; iy++) {
        const tx = (SIGNS2[ix] - P[8]) / P[0], ty = (SIGNS2[iy] - P[9]) / P[5];
        const dx = -W[8] + W[0] * tx + W[4] * ty, dy = -W[9] + W[1] * tx + W[5] * ty, dz = -W[10] + W[2] * tx + W[6] * ty;
        const dl = Math.hypot(dx, dy, dz) || 1;
        const dv = dirs[np], pv = pts[np];
        dv[0] = dx / dl; dv[1] = dy / dl; dv[2] = dz / dl;
        pv[0] = pos[0] + dx * nr; pv[1] = pos[1] + dy * nr; pv[2] = pos[2] + dz * nr;
        np++;
      }
    }
    let back = 0.5;
    for (let i = 0; i < np; i++) {
      v3sub(tmp, pts[i], U0);
      const b = -v3dot(tmp, F) + 0.3;
      if (b > back) back = b;
    }
    v3add(O, U0, F, -back);
    if (Math.abs(F[1]) > 0.95) v3.set(up0, 1, 0, 0); else v3.set(up0, 0, 1, 0);
    v3.normalize(right, v3.cross(right, F, up0));
    v3.cross(up, right, F);
    v3.set(negF, -F[0], -F[1], -F[2]);
    let tx = 0.1, ty = 0.1;
    for (let i = 0; i < np; i++) {
      v3sub(tmp, pts[i], O);
      let z = Math.max(v3dot(tmp, F), 1e-3);
      tx = Math.max(tx, Math.abs(v3dot(tmp, right)) / z); ty = Math.max(ty, Math.abs(v3dot(tmp, up)) / z);
      const q = dirs[i];
      z = Math.max(v3dot(q, F), 1e-3);
      tx = Math.max(tx, Math.abs(v3dot(q, right)) / z); ty = Math.max(ty, Math.abs(v3dot(q, up)) / z);
    }
    tx = Math.min(tx, 6); ty = Math.min(ty, 6);
    const P = this._proj || (this._proj = m4.create()), Wm = this._world || (this._world = m4.create());
    P.fill(0); P[0] = 1 / tx; P[5] = 1 / ty; P[11] = -1; P[14] = 0.1;
    m4.fromBasis(Wm, right, up, negF, O);
    const u = this.union;
    u.data.set(R.main.data);
    u.first = true;
    u.set(Wm, P, 0, 0, 256, 256, 0.1);
    u.data[V.pad + 2] = 1;
    u.data[V.sunDir + 3] = 0;       // (no shadow-cascade lists again: the trees' cull made them for the main view)
  }

  _upload(R) {
    const d = this.data;
    d.fill(0);
    const W = this.size[0], H = this.size[1], T2 = T_GLASS * T_GLASS;
    for (let i = 0; i < this.active.length; i++) {
      const a = this.active[i], o = a.k * 64, f = a.f, mv = a.mv;
      const C = a.C, U = a.U, Vv = a.V, N = a.N, O = a.O || mv.pos;
      d[o] = C[0]; d[o + 1] = C[1]; d[o + 2] = C[2]; d[o + 3] = f.kind;
      d[o + 4] = U[0]; d[o + 5] = U[1]; d[o + 6] = U[2]; d[o + 7] = f.hu;
      d[o + 8] = Vv[0]; d[o + 9] = Vv[1]; d[o + 10] = Vv[2]; d[o + 11] = f.hv;
      d[o + 12] = N[0]; d[o + 13] = N[1]; d[o + 14] = N[2]; d[o + 15] = f.ku;
      d[o + 16] = O[0]; d[o + 17] = O[1]; d[o + 18] = O[2]; d[o + 19] = f.kv;
      d[o + 20] = a.w / W; d[o + 21] = a.h / H; d[o + 22] = a.near || mv.near; d[o + 23] = a.held ? 1 : 0;
      d[o + 24] = AL_UNDER_GLASS[0]; d[o + 25] = AL_UNDER_GLASS[1]; d[o + 26] = AL_UNDER_GLASS[2]; d[o + 27] = T2;
      if (f.camera) {
        // The panel dims as the light falls (night anti-glare dimming), and the rear camera's exposure ceiling is
        // tightened toward the driver's adapted exposure so dark wet night asphalt does not crank ISO to daytime grey.
        const cam = f.camera, eAdapt = R.post.meteredE > 0 ? R.post.meteredE : R.exposure;
        const dayRatio = Math.min(1, DAY_EXPOSURE / Math.max(eAdapt, 1e-12));
        const nightDim = 0.62 + 0.38 * Math.min(1, Math.sqrt(dayRatio * 6));
        // An auto-brightness panel, like the steering-wheel screen (cars.js ZONE.DISPLAY): it holds a steady level
        // on screen, its white at SCREEN_WHITE of the display's. (At the panel's rated luminance, cam.nits, it showed
        // at under a fifth of that by day: next to the sunlit view through the windscreen the picture was too dark
        // to read the car behind in.)
        const peak = Math.max(cam.nits * dayRatio, SCREEN_WHITE / Math.max(eAdapt, 1e-12)) * nightDim;
        d[o + 28] = peak; d[o + 29] = peak / (cam.contrast || 500);
        d[o + 30] = Math.min(1, cam.active[0] / (2 * f.hu)); d[o + 31] = Math.min(1, cam.active[1] / (2 * f.hv));
        if (!a.held) {
          const eu = R.post._expoU || [], fresh = !this.meterOn || a.fresh;
          const up = eu[4] || 1.4, step = 1 / (cam.fps || 60);
          const hiBand = 1.65 + ((eu[13] || 5) - 1.65) * Math.sqrt(dayRatio);
          const md = this.meterData;
          md[0] = a.w / W; md[1] = a.h / H; md[2] = a.k; md[3] = 0;
          md[4] = 0.18; md[5] = fresh ? 1 : 1 - Math.exp(-step * up); md[6] = eu[12] || 0.03; md[7] = hiBand;
          md[8] = eu[2] || 0.4; md[9] = eu[3] || 0.93; md[10] = eAdapt; md[11] = 0;
          gpu.device.queue.writeBuffer(this.meterU, 0, md);
          this.meterSlot = a.k; this.meterOn = true;
        }
      }
      d.set(mv.viewProjNJ, o + 32); d.set(mv.prevViewProjNJ, o + 48);
      if (!a.held) mv.upload();
    }
    // FSR (fsr3.js): the reflection rides on its own motion vectors (fs above); the transparency & composition mask
    // keeps the upscaler's history on it on a short leash, as for any composited layer whose disocclusions the glass's
    // depth cannot reveal
    d[SLOTS * 64] = this.tc; d[SLOTS * 64 + 1] = 0;
    gpu.device.queue.writeBuffer(this.ubo, 0, d);
  }

  // The views on the GPU: their culling, G-buffers, diffuse light, lighting and sky (after the main view's G-buffer,
  // in a command buffer of their own: renderer.js).
  render(enc, R) {
    const list = this._renderList; list.length = 0;
    for (let i = 0; i < this.active.length; i++) if (!this.active[i].held) list.push(this.active[i]);
    if (!list.length) return;
    const cars = R._cars();
    // The drawables that keep one list per frame cull for the union of the views, at the views' level of detail: the
    // renderer as they see it (a stand-in over it) has the views' pixels per radian, not the main view's, and no
    // history (no occlusion test against the main view's depth: the trees take it while the history is reset).
    let pxRad = 1;
    for (let i = 0; i < list.length; i++) { const a = list[i]; pxRad = Math.max(pxRad, a.h * a.mv.projNJ[5] / 2); }
    const ratio = pxRad / ((R.height / 2) / Math.tan(R.fovY / 2));
    const Rm = Object.create(R);
    Rm.resetHistory = true; Rm.lodScale = R.lodScale * ratio; Rm.height = R.height * ratio;
    if (R._prof) R._prof.prefix = 'mirror/';
    for (const dr of R.drawables) {
      if (dr.skipMirror) continue;
      if (dr === cars) for (let i = 0; i < list.length; i++) { const a = list[i]; this._cullCars(cars, a.mv, MIRROR_RUNS + a.k, a.h * a.mv.projNJ[5] / 2, Math.hypot(a.w, a.h) / 2); }
      else if (dr.cullView) for (let i = 0; i < list.length; i++) dr.cullView(list[i].mv, MIRROR_RUNS + list[i].k);
      else if (dr.select && dr.r0 !== undefined) dr.select(this.union.planes, this.union.planeCount, this.union.pos);
      else if (dr.prepare) dr.prepare(Rm, this.union, enc);
    }
    if (R._prof) R._prof.prefix = '';
    for (let i = 0; i < list.length; i++) {
      const a = list[i], { k, mv, w, h } = a, att = this._gpAtt[k];
      const gp = enc.beginRenderPass({ label: 'mirror-gbuffer', colorAttachments: att.colors, depthStencilAttachment: att.depth });
      gp.setViewport(0, 0, w, h, 0, 1); gp.setScissorRect(0, 0, w, h);
      gp.setBindGroup(0, mv.group);
      for (const dr of R.drawables) {
        if (dr.skipMirror) continue;
        dr.draw(gp, 'gbuffer', dr === cars || dr.cullView ? MIRROR_RUNS + k : 0, mv);
      }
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
        R._fx.drawMirror(mp, R, mv.ubo, this.v.depth[k], k);
        mp.end();
      }
      if (a.f.kind === 2 && this.meterSlot === k) {
        const c = enc.beginComputePass({ label: 'mirror-meter' });
        c.setPipeline(this.meterPipe); c.setBindGroup(0, this.meterGroup); c.dispatchWorkgroups(1); c.end();
      }
    }
  }

  // The cars in a view (pxRad: its pixels per radian; pxMax: its half diagonal in pixels), each at the level of detail
  // of its size there (carlod.js, by size alone: the main view's near range, which keeps a car within 16 m at full
  // detail at any resolution, does not apply to a picture a few hundred pixels across), no larger than the picture
  // itself (the car the mirror is on fills part of it: its full mesh, 0.2 to 1.6 million triangles, cost the
  // RB17's mirror 0.2 ms at 1080p for nothing a 46-pixel-high picture can show). The main view's level is the
  // hysteresis' last one.
  _cullCars(C, view, v, pxRad, pxMax) {
    const runs = C.runs[v] ??= [];
    runs.length = 0;
    const B = C.body, IF = B.length / C.count, P = view.pos;
    for (let i = 0; i < C.visible; i++) {
      const o = i * IF;
      if (!sphereInFrustum(view.planes, view.planeCount, B[o + 3], B[o + 7] + 0.55, B[o + 11], B[o + 25])) continue;
      const dist = Math.hypot(B[o + 3] - P[0], B[o + 7] - P[1], B[o + 11] - P[2]);
      const level = C.forceLod >= 0 ? C.forceLod : carLod(Infinity, Math.min(pxRad * B[o + 25] / Math.max(dist, 0.01), pxMax), C.lod[i * 2]);
      const key = C.modelIndex[i] * 3 + level, L = runs.length;
      if (L && runs[L - 3] === key && runs[L - 2] + runs[L - 1] === i) runs[L - 1]++;
      else runs.push(key, i, 1);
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

export { MIRROR_RGB, MIRROR_RUNS, Mirrors, mirrorFaces };
