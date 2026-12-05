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
import { gpu, texture, uniformBuffer, sampler, bindGroup, entryBindGroup, computePassPipeline, dispatch2D, clearTextures } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_BRDF, WGSL_VIEW_RAY, WGSL_TEMPORAL, MODEL } from './common.js';
import { WGSL_SHADOW_U, WGSL_SHADOW_TAP } from './shadows.js';
import { WGSL_ATMO, WGSL_DOME_UV, WGSL_SKY_RAD } from './atmosphere.js';
import { WGSL_FARFIELD } from './farfield.js';
import { WGSL_LIGHTS } from './lights.js';
import { wgslFog } from './lighting.js';
import { WGSL_VOL_U } from './volumetrics.js';
import { WGSL_CAR_MATERIAL } from './cars.js';
import { WGSL_RT_COMMON, WGSL_WORLD, rtTraceWgsl } from './rtscene.js';
import { wgslRadCache } from './radcache.js';
import { ZONE } from '../world/carslot.js';

const HIZ_LEVELS = 9;

const HIZ_CS = /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
@compute @workgroup_size(8, 8) fn down(@builtin(global_invocation_id) id: vec3u) {
  let od = textureDimensions(dst);
  if (id.x >= od.x || id.y >= od.y) { return; }
  let sd = vec2i(textureDimensions(src)) - 1;
  let p = vec2i(id.xy) * 2;
  // odd source sizes: the last row / column also takes the texel the halving would drop
  let ex = select(1, 2, (sd.x + 1) % 2 == 1 && i32(id.x) == i32(od.x) - 1);
  let ey = select(1, 2, (sd.y + 1) % 2 == 1 && i32(id.y) == i32(od.y) - 1);
  var m = 0.0;
  for (var y = 0; y <= ey; y++) { for (var x = 0; x <= ex; x++) {
    m = max(m, textureLoad(src, min(p + vec2i(x, y), sd), 0).r);
  } }
  textureStore(dst, vec2i(id.xy), vec4f(m, 0.0, 0.0, 0.0));
}`;
const HIZ_COPY_CS = /* wgsl */`
@group(0) @binding(0) var src: texture_depth_2d;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
@compute @workgroup_size(8, 8) fn copy(@builtin(global_invocation_id) id: vec3u) {
  let od = textureDimensions(dst);
  if (id.x >= od.x || id.y >= od.y) { return; }
  textureStore(dst, vec2i(id.xy), vec4f(textureLoad(src, vec2i(id.xy), 0), 0.0, 0.0, 0.0));
}`;

const WGSL_SSR_U = /* wgsl */`
struct SsrU {
  p0: vec4f,     // x = max roughness traced, y = roughness where the fade starts, z = max iterations, w = thickness (m)
  p1: vec4f,     // x = temporal blend, y = reset, z = top Hi-Z level, w = scene pixels per reflection pixel (1 or 2)
  p2: vec4f,     // x = roughness from which a 2 x 2 quad shares one ray (0: every pixel its own), y = this frame's
                 // pixel of the quad that traces it (0..3), w = 1: no froxel light in reflections (developer switch)
}`;

// prevVel: test prevColor against its own motion vectors (one more sampled texture than WebGPU's base limit of 16)
const PREV_SAME = /* wgsl */`
fn prevSame(puv: vec2f, v: vec2f) -> bool {
  let ps = vec2i(textureDimensions(velPrevTex));
  let vp = textureLoad(velPrevTex, clamp(vec2i(puv * vec2f(ps)), vec2i(0), ps - 1), 0).xy * clamp(view.camFwd.w / max(view.prevDt.x, 1e-4), 0.25, 4.0);
  return prevVelSame(vp, v, view.size.xy);
}
`;
// The froxel volume's light between a reflecting surface and what it reflects. volumetrics.js integrates the medium
// it injects (the excess over the analytic haze: mist, rain-laden air, lamp cones) along each camera ray; the medium at
// a point is recovered from two neighbouring slices of that integral through the point (the extinction from the ratio
// of their transmittances, the light scattered per metre from the difference of their sums), and the reflected
// segment is integrated as four slabs, each homogeneous at its midpoint, that lengthen with the distance as the
// grid's slices do (Hillaire, "Physically Based and Unified Volumetric Rendering in Frostbite", SIGGRAPH 2015: the
// froxel grid answers any point in the frustum, and is integrated slab by slab in just this way). The
// grid read is last frame's (the volume is integrated after this pass), found through last frame's camera; points
// off its frustum take its nearest edge, the medium changing slowly across the view. The scattered light is the
// grid's own, toward the camera rather than along the reflected ray: the phase function's difference is left out.
const FROXEL_SEGMENT = /* wgsl */`
fn froxelMedium(x: vec3f) -> vec4f {
  let c = view.prevViewProjNJ * vec4f(x, 1.0);
  if (c.w <= vu.depth.x) { return vec4f(0.0); }
  let uv = clamp(ndcToUv(c.xy / c.w), vec2f(0.0), vec2f(1.0));
  let z = min(c.w, vu.depth.y / exp(vu.depth.z / vu.grid.z));
  let w = log(z / vu.depth.x) / vu.depth.z - 0.5 / vu.grid.z;
  let A = textureSampleLevel(volTex, lin, vec3f(uv, w), 0.0);
  let B = textureSampleLevel(volTex, lin, vec3f(uv, w + 1.0 / vu.grid.z), 0.0);
  let d = (exp(vu.depth.z / vu.grid.z) - 1.0) * z * distance(x, view.camPos.xyz) / c.w;      // metres between them
  let tA = max(A.a, 1e-4); let tr = clamp(B.a / tA, 1e-4, 1.0);
  let sig = -log(tr) / d;
  let src = max(B.rgb - A.rgb, vec3f(0.0)) / tA;
  return vec4f(src * select(sig / max(1.0 - tr, 1e-6), 1.0 / d, sig * d < 1e-3), sig);
}
fn froxelSegment(c: vec3f, p: vec3f, R: vec3f, L: f32) -> vec3f {
  if (vu.grid.w < 0.5 || su.p2.w > 0.5 || L <= 0.0) { return c; }
  let Lc = min(L, vu.depth.y);
  var acc = vec3f(0.0); var T = 1.0; var t0 = 0.0;
  for (var i = 1; i <= 4; i++) {
    let t1 = Lc * sq(f32(i) / 4.0);
    let m = froxelMedium(p + R * (0.5 * (t0 + t1)));
    let ds = t1 - t0;
    let tr = exp(-m.a * ds);
    acc += T * m.rgb * select((1.0 - tr) / max(m.a, 1e-9), ds, m.a * ds < 1e-3);
    T *= tr; t0 = t1;
  }
  return c * T + acc;
}`;
const traceCs = (prevVel, volFog) => /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_ATMO}
${WGSL_BRDF}
${WGSL_SSR_U}
struct RtU {
  head: vec4f,     // x = cars drawn, y = car BLAS triangle base (vec4s), z = car capacity, w = trace into the world
  opt: vec4f,      // x = parts traced (bits: 1 ground, 2 cars, 4 venue, 8 far land), y = reach (m), z = GI rays per pixel,
                   // w = 1 when the radiance cache is live (radcache.js)
  ext: vec4f,      // x = first venue triangle in rtScene (vec4s)
}
struct CarInst { m0: vec4f, m1: vec4f, m2: vec4f, q0: vec4f, q1: vec4f, q2: vec4f, c0: vec4f, c1: vec4f, aero: vec4f, rig0: vec4f, rig1: vec4f, rig2: vec4f }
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
@group(1) @binding(25) var volTex: texture_3d<f32>;         // last frame's froxel light, integrated from the camera (volumetrics.js)
@group(1) @binding(26) var<uniform> vu: VolU;` : ''}
${wgslRadCache(2, 'ru.opt.w > 0.5')}
${WGSL_VIEW_RAY}
${WGSL_SHADOW_TAP}
${WGSL_DOME_UV}
${WGSL_SKY_RAD}
${WGSL_FARFIELD}
${WGSL_LIGHTS}
${WGSL_CAR_MATERIAL}
${WGSL_RT_COMMON}
${rtTraceWgsl('traceVenue', 'rtScene', 'rtScene', true)}
${rtTraceWgsl('traceCarBody', 'carBlas', 'carBlas', true)}
// set by traceWorld when its ray ends on a car: something that moves under the reflecting surface
var<private> worldDyn = false;
// set by traceWorld: distance to what the ray met (1e9 when it escaped to the sky or the far land)
var<private> worldT = 1e9;
// set by traceWorld: the point it met (xyz) and what it was (w: 0 sky or far land, 1 ground, 2 car, 3 venue), and the
// surface's normal there, facing the ray
var<private> worldHit = vec4f(0.0);
var<private> worldNrm = vec3f(0.0, 1.0, 0.0);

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
// o, dv: segment start and extent with xy in full-resolution pixels; cs: cell size (pixels) of the level
fn cellExit(o: vec3f, dv: vec3f, cell: vec2f, cs: f32) -> f32 {
  let b = (cell + step(vec2f(0.0), dv.xy)) * cs + sign(dv.xy) * 0.01;
  let tt = (b - o.xy) / dv.xy;
  return min(select(1e9, tt.x, abs(dv.x) > 1e-9), select(1e9, tt.y, abs(dv.y) > 1e-9));
}
// x = t of the hit along the segment, y = 1 when hit
fn traceHiZ(o: vec3f, dv: vec3f, maxIt: i32, topLevel: i32) -> vec2f {
  var level = 0;
  let near = view.camRight.w;
  var t = cellExit(o, dv, floor(o.xy), 1.0);
  for (var i = 0; i < maxIt; i++) {
    if (t >= 1.0) { break; }
    let p = o + dv * t;
    let cs = exp2(f32(level));
    let dims = vec2i(textureDimensions(hiz, level));
    let cell = floor(p.xy / cs);
    let zc = textureLoad(hiz, clamp(vec2i(cell), vec2i(0), dims - 1), level).r;
    let tExit = min(cellExit(o, dv, cell, cs), 1.0);
    let dExit = o.z + dv.z * tExit;
    if (min(p.z, dExit) > zc) {
      t = tExit;
      level = min(level + 1, topLevel);
    } else if (level > 0) {
      if (p.z > zc && dv.z < 0.0) { t = max(t, (zc - o.z) / dv.z); }
      level -= 1;
    } else {
      var tc = t;
      if (p.z > zc && dv.z < 0.0) { tc = min((zc - o.z) / dv.z, tExit); }
      let rd = o.z + dv.z * tc;
      let zr = near / max(rd, 1e-7); let zs = near / max(zc, 1e-7);
      if (zc > 0.0 && zr - zs < su.p0.w + zs * 0.02) { return vec2f(tc, 1.0); }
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
fn wheelIndex(car: i32, wheel: i32) -> i32 { return (car + (wheel / 2) * i32(ru.head.z)) * 2 + (wheel & 1); }
fn traceCars(ro: vec3f, rd: vec3f, tMax: f32) -> CarHit {
  var best = CarHit(tMax, -1, -1, 0, vec3f(0.0), vec3f(0.0, 1.0, 0.0));
  let n = i32(ru.head.x);
  for (var i = 0; i < n; i++) {
    let ci = carInst[i];
    let bm = instBasis(ci); let o = instOrigin(ci);
    let oc = ro - (o + bm[1] * 0.55);
    let b = dot(oc, rd); let c = dot(oc, oc) - ci.c0.y * ci.c0.y;
    if (c > 0.0 && (b > 0.0 || b * b < c)) { continue; }
    if (c > 0.0 && -b - sqrt(b * b - c) > best.t) { continue; }
    let bt = transpose(bm);
    let lo = bt * (ro - o); let ld = bt * rd;
    let triBase = u32(ru.head.y);
    let h = traceCarBody(lo, ld, best.t, u32(ci.c0.x), triBase);
    if (h.tri >= 0) {
      let tb = triBase + u32(h.tri) * 4u;
      let ln = normalize(cross(carBlas[tb + 1u].xyz, carBlas[tb + 2u].xyz));
      best = CarHit(h.t, i, h.tri, 1, lo + ld * h.t, bm * ln);
    }
    for (var k = 0; k < 4; k++) {
      let wi = wheelInst[wheelIndex(i, k)];
      let R = wi.c0.x; let W = wi.c0.y;
      let wm = instBasis(wi); let wt = transpose(wm);
      let q = wt * (ro - instOrigin(wi)); let e = wt * rd;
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
  if (su.p1.y >= 0.5) { return vec4f(0.0); }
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
// Radiance leaving an off-screen surface toward the ray: diffuse under the sun, the indirect light and the lamps, plus
// a glossy share of the sky for smooth materials (f0 > 0) so glass, paint and metal keep their sheen in a reflection.
// The indirect light is the radiance cache's where it has the surface's cell (Ultra: the sky as the venue lets it
// through, and every bounce); elsewhere an estimate under an open sky: the sky probe, and a tenth of the light on the
// ground for what faces down.
fn shadeHit(p: vec3f, N: vec3f, alb: vec3f, emis: vec3f, f0: f32, rd: vec3f) -> vec3f {
  let L = view.sunDir.xyz;
  let ndl = max(dot(N, L), 0.0);
  var sun = vec3f(0.0);
  if (ndl > 0.0 && view.sunColor.r + view.sunColor.g + view.sunColor.b > 1.0) { sun = view.sunColor.rgb * (ndl * sunTap(p + N * 0.06)); }
  let skyUp = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
  var ind = rcLookup(p, N);
  if (ind.a < 0.5) {
    let sky = textureSampleLevel(irrSky, lin, N, 0.0).rgb;
    ind = vec4f(sky * 0.85 + vec3f(0.1) * (view.sunColor.rgb * max(L.y, 0.0) / PI + skyUp) * sat(0.5 - 0.5 * N.y), 0.0);
  }
  let nv = max(dot(N, -rd), 0.05);
  var c = alb * (sun / PI + ind.rgb) + emis;
  c += localLights(p, N, -rd, alb, vec3f(0.04), 0.7, nv, 0.0);
  if (f0 > 0.0) {
    let F = F_Schlick1(f0, nv);
    let R = reflect(rd, N);
    c = c * (1.0 - F) + mix(skyUp * 0.35, skyAt(R), smoothstep(-0.05, 0.1, R.y)) * F;
  }
  return c;
}
// Nearest thing a ray meets in the world and the radiance it sends back.
fn traceWorld(ro: vec3f, rd: vec3f) -> vec3f {
  var tMax = ru.opt.y;
  var kind = 0;
  let parts = u32(ru.opt.x);
  var tg = -1.0;
  if ((parts & 1u) != 0u) { tg = traceGround(ro, rd, tMax); }
  if (tg > 0.0) { tMax = tg; kind = 1; }
  var ch = CarHit(tMax, -1, -1, 0, vec3f(0.0), vec3f(0.0, 1.0, 0.0));
  if ((parts & 2u) != 0u) { ch = traceCars(ro, rd, tMax); }
  if (ch.car >= 0) { tMax = ch.t; kind = 2; }
  var vh = RtHit(tMax, -1, 0.0, 0.0);
  if ((parts & 4u) != 0u) { vh = traceVenue(ro, rd, tMax, 0u, u32(ru.ext.x)); }
  if (vh.tri >= 0) { tMax = vh.t; kind = 3; }
  worldHit = vec4f(ro + rd * tMax, f32(kind));
  worldNrm = vec3f(0.0, 1.0, 0.0);
  if (kind == 0) {
    // nothing near: the mountains and the forest canopy from the far height pyramid, else the sky. The far map
    // starts where the ground trace's reach ends: its texels are tens of metres across and its canopy is smeared over
    // the clearing the track runs through, so closer in it stands above the road and a ray skimming a puddle would
    // meet a green hillside where the screen shows sky between the trees.
    var tf = -1.0;
    worldT = 1e9;
    if (rd.y < 0.5 && (parts & 8u) != 0u) { tf = traceFar(ro, rd, max(ru.opt.y, 30.0), 40); }
    if (tf <= 0.0) { return skyAt(rd); }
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
  // (the venue triangle: its normal is known before the screen is asked, for the radiance cache's update)
  let tb = u32(ru.ext.x) + u32(max(vh.tri, 0)) * 4u;
  if (kind == 3) {
    worldNrm = normalize(cross(rtScene[tb + 1u].xyz, rtScene[tb + 2u].xyz));
    if (dot(worldNrm, rd) > 0.0) { worldNrm = -worldNrm; }
  }
  let s = seen(hp);
  if (s.a > 0.5) { return s.rgb; }
  if (kind == 1) {
    if (hp.y < ff.lake) {
      // open water: mostly a mirror of the sky from a shallow angle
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
      else if (zone == ${ZONE.HEADLIGHT}) { ca = vec3f(0.5); ce = vec3f(0.86, 0.93, 1.0) * mix(600.0, 40000.0, lamps * lamps); }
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
  let t1 = rtScene[tb + 1u]; let t2 = rtScene[tb + 2u]; let t3 = rtScene[tb + 3u];
  let uv = vec2f(t1.w, t2.w) * (1.0 - vh.u - vh.v) + t3.xy * vh.u + t3.zw * vh.v;
  let vm = venueMaterial(bitcast<u32>(rtScene[tb].w), uv, true);
  return shadeHit(hp, worldNrm, vm.alb, vm.emis, vm.f0, rd);
}

// The reflection at texel t of the output. own: the texel traces its own ray even where its quad shares one (see
// trace); a texel that leaves its ray to the quad returns alpha -1, which the resolve fills from its neighbours.
fn reflectAt(t: vec2u, own: bool) -> vec4f {
  worldDyn = false;
  rcRng = rcHash(t.x * 1973u + t.y * 9277u + u32(view.camUp.w) * 26699u);
  let full = vec2i(view.size.xy);
  let pix = min(vec2i(t) * i32(su.p1.w), full - 1);
  let depth = textureLoad(hiz, pix, 0).r;
  var res = vec4f(0.0);
  let nr = textureLoad(gNormal, pix, 0);
  let mat = textureLoad(gMaterial, pix, 0);
  let model = i32(mat.r * 255.0 + 0.5);
  // clear-coated surfaces (paint, glass) reflect through their smooth lacquer
  let coat = model == ${MODEL.CLEARCOAT} && mat.g > 0.3;
  var rough = select(max(nr.z, 0.04), 0.045, coat);
  let rayU = viewRay((vec2f(pix) + 0.5) / view.size.xy);
  let Vv = -normalize(rayU);
  var N = octDecode(nr.xy);
  var zv = view.camRight.w / max(depth, 1e-7);
  // open water lies over its bed: there the ray leaves from the surface, a level mirror (the lighting pass reads
  // the result back through its waves)
  var lake = false;
  if (depth > 0.0 && rayU.y < -0.0005 && view.camPos.y > ff.lake) {
    let tw = (view.camPos.y - ff.lake) / -rayU.y;
    if (tw < zv && view.camPos.y + rayU.y * zv < ff.lake - 0.03) { lake = true; zv = tw; N = vec3f(0.0, 1.0, 0.0); rough = 0.04; }
  }
  // at grazing angles Fresnel makes even rough surfaces (dry asphalt) mirror-like enough to show a soft sheen of
  // what stands on them, so the cut-off rises there
  let grazing = 1.0 - smoothstep(0.08, 0.3, dot(N, Vv));
  let maxR = su.p0.x + 0.28 * grazing;
  if (depth > 0.0 && (lake || (rough < maxR && model != ${MODEL.FOLIAGE} && model != ${MODEL.GRASS}))) {
    if (!own && !lake && rough >= su.p2.x) { return vec4f(0.0, 0.0, 0.0, -1.0); }
    let p = view.camPos.xyz + rayU * zv;
    let onb = orthoBasis(N);
    let Ve = transpose(onb) * Vv;
    let a = rough * rough;
    var R = reflect(-Vv, N);
    if (a > 0.003) {
      // (a low-discrepancy pair over the frames, spatially well spread: common.js ldNoise2. The second number was a
      // hash per frame, white noise, so a pixel's rays clumped in the lobe for frames at a time and the history
      // swung with them.)
      let u = ldNoise2(vec2f(t), view.camUp.w);
      let H = onb * sampleVNDF(Ve, a, u * vec2f(0.92, 1.0));
      let Rs = reflect(-Vv, H);
      R = select(R, Rs, dot(Rs, N) > 0.02);
    }
    // rough lobes fade out toward the cut-off of the quality tier
    let fadeR = 1.0 - smoothstep(su.p0.y + 0.28 * grazing, maxR, rough);
    // ---- 1. the screen. Segment: as far as 300 m, cut short of the near plane for rays toward the camera
    var sc = vec3f(0.0); var conf = 0.0; var hitDyn = false; var scDist = 0.0;
    let fz = dot(R, view.camFwd.xyz);
    var len = 300.0;
    if (fz < 0.0) { len = min(len, max((zv - view.camRight.w * 2.0) / -fz, 0.0)); }
    let o = toScreen(p + N * (0.01 + zv * 0.0015));
    let e = toScreen(p + R * len);
    var dv = e - o;
    // clip the segment to the screen
    var tMax = 1.0;
    if (dv.x > 1e-6) { tMax = min(tMax, (1.0 - o.x) / dv.x); } else if (dv.x < -1e-6) { tMax = min(tMax, -o.x / dv.x); }
    if (dv.y > 1e-6) { tMax = min(tMax, (1.0 - o.y) / dv.y); } else if (dv.y < -1e-6) { tMax = min(tMax, -o.y / dv.y); }
    dv *= max(tMax, 0.0) * 0.999;
    let S = vec3f(view.size.xy, 1.0);
    if (length(dv.xy * view.size.xy) > 1.0) {
      let h = traceHiZ(o * S, dv * S, i32(su.p0.z), i32(su.p1.z));
      if (h.y > 0.5) {
        let q = o + dv * h.x;
        // back faces of what was hit and the screen borders lower the confidence
        let hp = clamp(vec2i(q.xy * view.size.xy), vec2i(0), full - 1);
        let Nh = octDecode(textureLoad(gNormal, hp, 0).xy);
        conf = sat(-dot(Nh, R) * 4.0 + 0.6);
        let edge = min(min(q.x, 1.0 - q.x), min(q.y, 1.0 - q.y));
        conf *= smoothstep(0.0, 0.06, edge);
        // radiance at the hit, from last frame's lit surfaces (followed back along the motion of what was hit)
        let hvel = textureLoad(velTex, hp, 0).xy;
        let puv = q.xy - hvel;
        if (su.p1.y < 0.5 && all(puv > vec2f(0.0)) && all(puv < vec2f(1.0)) && conf > 0.0 && prevSame(puv, hvel)) {
          // the air between the reflecting surface and what it shows (the camera's own share is added to the
          // reflecting surface later, by the atmosphere pass)
          let zh = view.camRight.w / max(textureLoad(hiz, hp, 0).r, 1e-7);
          let hw = view.camPos.xyz + viewRay((vec2f(hp) + 0.5) / view.size.xy) * zh;
          scDist = distance(hw, p);
          sc = applyFog(prevLight(puv), p.y, R, scDist, 1.0);
        }
        else { conf = 0.0; }
        // what was hit moves across the screen unlike the reflecting surface (a car passing over the road): the
        // reflection does not follow the surface, so its history must not either
        hitDyn = conf > 0.25 && length((hvel - textureLoad(velTex, pix, 0).xy) * view.size.xy) > 1.5;
      }
    }
    // ---- 2. the world, for the share the screen could not answer
    var wc = vec3f(0.0); var wconf = 0.0;
    if (ru.head.w > 0.5 && conf < 0.98 && fadeR > 0.02) {
      wc = traceWorld(p + N * (0.02 + zv * 0.002), R);
      wconf = 1.0 - conf;
    }
    var c = sc * conf + wc * wconf;
    // the froxel light between the surface and what it shows (lamp cones, mist): along the screen ray's or the world
    // ray's length, whichever answered more
    if (conf + wconf > 0.0) { c = froxelSegment(c, p, R, (scDist * conf + min(worldT, 1e4) * wconf) / (conf + wconf)); }
    // tame fireflies (sun glints on chrome, lamps seen in a rough lobe) relative to the current exposure
    let l = luma(c) * view.sunColor.w;
    c *= min(1.0, 6.0 / max(l, 1e-6));
    res = vec4f(c, conf + wconf) * fadeR;
    // alpha + 2 flags a reflection of something moving (decoded by the resolve and the lighting pass)
    if ((hitDyn || (worldDyn && wconf > 0.25)) && res.a > 0.02) { res.a += 2.0; }
  }
  return min(finite4(res, vec4f(0.0)), vec4f(6.0e4));
}
// One thread per output texel; or, where rough lobes share rays (Ultra, full resolution), one thread per 2 x 2 quad:
// it traces the quad's smooth texels one by one, but of its rough ones only the texel whose turn it is this frame. A
// rough lobe's single ray is noise the resolve averages over a wide footprint anyway, so a quarter of the rays gives
// nearly the same image (ray reuse between neighbours, Stachowiak & Uludag, "Stochastic Screen-Space Reflections",
// SIGGRAPH 2015), and a thread per quad keeps the rays that remain packed together instead of leaving three lanes of
// four idle beside each one.
@compute @workgroup_size(8, 8) fn trace(@builtin(global_invocation_id) id: vec3u) {
  let od = textureDimensions(outTex);
  if (su.p2.x <= 0.0) {
    if (id.x >= od.x || id.y >= od.y) { return; }
    textureStore(outTex, vec2i(id.xy), reflectAt(id.xy, true));
    return;
  }
  let sel = u32(su.p2.y);
  for (var k = 0u; k < 4u; k++) {
    let t = id.xy * 2u + vec2u(k & 1u, k >> 1u);
    if (t.x < od.x && t.y < od.y) {
      textureStore(outTex, vec2i(t), reflectAt(t, k == sel));
    }
  }
}

// ---------------- ray-traced diffuse light (Ultra) ----------------
// Diffuse light for every pixel of a half-resolution grid: cosine-distributed rays, first through the depth pyramid
// (what the screen shows answers with its own light from the last frame, which carries that frame's bounce: light
// keeps bouncing from frame to frame), then through the world (venue, cars, land, far mountains, sky with its clouds)
// and the forest volume, where what a ray meets is shaded with the radiance cache (all bounces off screen as well).
// The result is the irradiance / pi the pixel receives from the whole sphere it faces: sky, sun-lit surroundings and
// occlusion in one, so it replaces the sky probe, the occlusion of the venue and the ground bounce in the lighting
// pass. a = view depth.
// Rays are spent on one texel of every 2 x 2 block of that grid per frame (a quarter-resolution set of samples, the
// texel it takes turning through the block over four frames: giOffset), and gi.js fills the rest with a depth- and
// normal-aware upsample before its temporal pass: diffuse light varies slowly across a surface, so the same rays
// spread over a wider footprint and a longer history give the same image at a quarter of the cost. Lumen traces its
// screen probes one per 16 x 16 pixels and interpolates them the same way (Wright, "Lumen: Real-time Global
// Illumination in Unreal Engine 5", SIGGRAPH 2022), AMD's GI-1.0 one per 8 x 8 (Boissé et al., 2023); here the
// footprint stays small (4 x 4 pixels) so creases keep their own samples.
// The cache's update rides along: in every other workgroup (alternating each frame, whole workgroups so the extra ray
// does not hold up its neighbours), the first ray's world hit on the ground or the venue sends one more cosine ray
// from there and adds what it brings back to that surface's cell.
fn giOffset() -> vec2u {
  let k = u32(view.camUp.w) & 3u;
  return vec2u(select(0u, 1u, k == 1u || k == 2u), select(0u, 1u, k == 1u || k == 3u));
}
@compute @workgroup_size(8, 8) fn gi(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) wg: vec3u) {
  let od = textureDimensions(giOut);
  if (id.x >= od.x || id.y >= od.y) { return; }
  let hq = id.xy * 2u + giOffset();            // the half-resolution texel traced this frame
  rcRng = rcHash(hq.x * 7919u + hq.y * 104729u + u32(view.camUp.w) * 15485863u);
  let update = ru.opt.w > 0.5 && ((wg.x + wg.y + u32(view.camUp.w)) & 1u) == 0u;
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
  let n = max(i32(ru.opt.z), 1);
  // (the rays' cosine samples: a low-discrepancy pair over the frames per sample, common.js ldNoise2, stratified
  // across the rays of the frame below)
  let r01 = ldNoise2(vec2f(id.xy), view.camUp.w);
  let r0 = r01.x; let r1 = r01.y;
  let up = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
  // the light the forest gives back where a ray ends in it: needles lit by the sky and, in the crowns' sunlit outer
  // layer that most rays meet first, by a share of the sun
  let canopyRad = vec3f(0.05, 0.085, 0.032) * (up + view.sunColor.rgb * (max(view.sunDir.y, 0.0) * view.sunDir.w * 0.3 / PI));
  var sum = vec3f(0.0);
  for (var i = 0; i < n; i++) {
    let w = sampleCosHemisphere(onb, fract(r0 + f32(i) / f32(n)), fract(r1 + f32(i) * 0.7548777));
    var L = vec3f(0.0);
    var done = false;
    // ---- the screen
    let fz = dot(w, view.camFwd.xyz);
    var len = 120.0;
    if (fz < 0.0) { len = min(len, max((zv - view.camRight.w * 2.0) / -fz, 0.0)); }
    var dv = toScreen(ro + w * len) - o;
    var tMax = 1.0;
    if (dv.x > 1e-6) { tMax = min(tMax, (1.0 - o.x) / dv.x); } else if (dv.x < -1e-6) { tMax = min(tMax, -o.x / dv.x); }
    if (dv.y > 1e-6) { tMax = min(tMax, (1.0 - o.y) / dv.y); } else if (dv.y < -1e-6) { tMax = min(tMax, -o.y / dv.y); }
    dv *= max(tMax, 0.0) * 0.999;
    if (length(dv.xy * view.size.xy) > 1.0) {
      let h = traceHiZ(o * S, dv * S, i32(su.p0.z) / 2, i32(su.p1.z));
      if (h.y > 0.5) {
        let q = o + dv * h.x;
        let hp = clamp(vec2i(q.xy * view.size.xy), vec2i(0), full - 1);
        let Nh = octDecode(textureLoad(gNormal, hp, 0).xy);
        let hvel = textureLoad(velTex, hp, 0).xy;
        let puv = q.xy - hvel;
        if (dot(Nh, w) < 0.2 && su.p1.y < 0.5 && all(puv > vec2f(0.0)) && all(puv < vec2f(1.0)) && prevSame(puv, hvel)) {
          L = prevLight(puv); done = true;
        }
      }
    }
    // ---- the world
    if (!done) {
      L = traceWorld(ro, w);
      let T = canopyPass(ro, w, worldT);
      L = L * T + canopyRad * (1.0 - T);
      let hit = worldHit; let hn = worldNrm;
      if (update && i == 0 && (hit.w == 1.0 || hit.w == 3.0)) {
        let ro2 = hit.xyz + hn * (0.03 + distance(hit.xyz, view.camPos.xyz) * 0.002);
        let w2 = sampleCosHemisphere(orthoBasis(hn), rcRand(), rcRand());
        var L2 = traceWorld(ro2, w2);
        let T2 = canopyPass(ro2, w2, worldT);
        L2 = L2 * T2 + canopyRad * (1.0 - T2);
        rcAdd(hit.xyz, hn, L2 * min(1.0, 3.0 / max(luma(L2) * view.sunColor.w, 1e-6)));
      }
    }
    // keep sun glints and lamps from becoming fireflies
    L *= min(1.0, 3.0 / max(luma(L) * view.sunColor.w, 1e-6));
    sum += L;
  }
  textureStore(giOut, vec2i(id.xy), vec4f(min(finite4(vec4f(sum / f32(n), 0.0), vec4f(0.0)).rgb, vec3f(6.0e4)), zv));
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
@group(0) @binding(5) var lin: sampler;
@group(0) @binding(6) var outTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var velPrevTex: texture_2d<f32>;    // the last resolved frame's motion vectors
@group(0) @binding(8) var gNormal: texture_2d<f32>;       // octahedral normal (xy) and roughness (z)
@group(0) @binding(9) var gMaterial: texture_2d<f32>;     // shading model (r), clear coat (g)
${WGSL_TEMPORAL}
// Roughness as the rays saw it: clear-coated surfaces (paint, glass) reflect through their smooth lacquer.
fn rayRough(p: vec2i) -> f32 {
  let m = textureLoad(gMaterial, p, 0);
  if (i32(m.r * 255.0 + 0.5) == ${MODEL.CLEARCOAT} && m.g > 0.3) { return 0.045; }
  return textureLoad(gNormal, p, 0).z;
}
// Weight of one ray's result in a spatial average: 1 / (1 + luma) in exposure units, after Karis, "High Quality Temporal
// Supersampling" (SIGGRAPH 2014): the average is taken over tone-compressed values, so a single ray that met a lamp
// (a floodlight seen through a rain ripple) cannot outshine its neighbours as a white speck, while a reflection that
// is bright over its whole footprint keeps its level.
fn rayWeight(c: vec3f) -> f32 { return 1.0 / (1.0 + luma(c) * view.sunColor.w); }
// The same tone compression as a colour transform and its inverse (Karis 2014): the neighbourhood statistics that
// clamp the history are taken over compressed values. Over radiance, one ray that met a lamp head carried the mean and
// the spread of its whole neighbourhood up by stops, the box let any history through, and the speck it left decayed
// over a dozen frames: the sparkle of a wet road under the lamp rows. Compressed, that ray counts at most as white.
fn tmc(c: vec3f) -> vec3f { return c / (1.0 + luma(c) * view.sunColor.w); }
fn itmc(c: vec3f) -> vec3f { return c / max(1.0 - luma(c) * view.sunColor.w, 1e-3); }
// compressed luminance of a ray's result (0..1)
fn tml(c: vec3f) -> f32 { let l = luma(c) * view.sunColor.w; return l / (1.0 + l); }
// Brings c down to the compressed luminance cap (unchanged below it).
fn capRay(c: vec4f, cap: f32) -> vec4f {
  let l = tml(c.rgb);
  if (l <= cap) { return c; }
  // (the compressed cap back to exposure units, over the ray's own)
  let k = (cap / max(1.0 - cap, 1e-3)) / max(l / max(1.0 - l, 1e-3), 1e-6);
  return vec4f(c.rgb * k, c.a);
}
// The texel of q's 2 x 2 quad that traced this frame's shared ray (q itself when quads do not share rays).
fn quadRay(q: vec2i) -> vec2i {
  if (su.p2.x <= 0.0) { return q; }
  let s = i32(su.p2.y);
  return (q & vec2i(-2)) + vec2i(s & 1, s >> 1);
}
// This frame's rays averaged over a 9 x 9 footprint (every other pixel: where quads share rays, the texels that traced
// them), from the same kind of surface only: similar roughness and facing (a car's clear coat beside the road keeps
// its sharp reflections to itself). Also the mean and spread of those rays (unweighted, tone-compressed), for the
// history clamp where a quad shares one ray and the 3 x 3 neighbourhood holds too few of them.
struct Wide { avg: vec4f, mean: vec4f, sig: vec4f }
fn wideAvg(q: vec2i, od: vec2i, sc: i32) -> Wide {
  let full = vec2i(view.size.xy) - 1;
  let p0 = min(q * sc, full);
  let n0 = octDecode(textureLoad(gNormal, p0, 0).xy);
  let r0 = rayRough(p0);
  let base = quadRay(q);
  var s = vec4f(0.0); var ws = 0.0;
  var m1 = vec4f(0.0); var m2 = vec4f(0.0); var n = 0.0;
  for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) {
    let k = clamp(base + vec2i(x, y) * 2, vec2i(0), od - 1);
    let pk = min(k * sc, full);
    var c = textureLoad(cur, k, 0);
    if (c.a < -0.5) { continue; }
    c.a -= 2.0 * step(1.5, c.a);
    let same = step(abs(rayRough(pk) - r0), 0.15) * step(0.85, dot(octDecode(textureLoad(gNormal, pk, 0).xy), n0));
    let w = same * rayWeight(c.rgb);
    s += c * w; ws += w;
    let ct = vec4f(tmc(c.rgb), c.a);
    m1 += ct * same; m2 += ct * ct * same; n += same;
  } }
  let mean = m1 / max(n, 1.0);
  return Wide(s / max(ws, 1e-6), mean, sqrt(max(m2 / max(n, 1.0) - mean * mean, vec4f(0.0))));
}
@compute @workgroup_size(8, 8) fn resolve(@builtin(global_invocation_id) id: vec3u) {
  let od = vec2i(textureDimensions(outTex));
  if (i32(id.x) >= od.x || i32(id.y) >= od.y) { return; }
  let q = vec2i(id.xy);
  let sc = i32(su.p1.w);
  let rough = rayRough(min(q * sc, vec2i(view.size.xy) - 1));
  // Fireflies: a ray of a rough lobe that alone in its 3 x 3 met something far brighter than its neighbours did (a
  // lamp head in the lobe of a wet road) is brought down to the second brightest of them, the anti-firefly rule of
  // NVIDIA's ReBLUR (NRD documentation: the centre held to the range of its neighbours without it), as a rank filter
  // on the compressed luminance. Two neighbours that agree on a highlight keep it; mirror-like lobes, whose rays are
  // all but exact and whose one-pixel highlights (a lamp head in a puddle) are real, are left alone.
  let ffK = smoothstep(0.06, 0.12, rough);
  var l1 = 0.0; var l2 = 0.0; var nv = 0.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let c = textureLoad(cur, clamp(q + vec2i(x, y), vec2i(0), od - 1), 0);
    if (c.a < -0.5) { continue; }
    let l = tml(c.rgb);
    if (l > l1) { l2 = l1; l1 = l; } else if (l > l2) { l2 = l; }
    nv += 1.0;
  } }
  let cap = select(1.0, mix(1.0, l2, ffK), nv >= 3.0);
  var m1 = vec4f(0.0); var m2 = vec4f(0.0);
  var c0 = vec4f(0.0); var wsum = 0.0;
  var dynN = 0.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    var c = textureLoad(cur, clamp(q + vec2i(x, y), vec2i(0), od - 1), 0);
    if (c.a < -0.5) { continue; }          // (a texel that left its ray to its quad: no sample)
    let fl = step(1.5, c.a); c.a -= 2.0 * fl; dynN = max(dynN, fl);
    c = capRay(c, cap);
    let ct = vec4f(tmc(c.rgb), c.a);
    m1 += ct; m2 += ct * ct;
    let w = select(0.5, 1.0, x == 0 && y == 0) * select(1.0, 0.5, x != 0 && y != 0) * rayWeight(c.rgb);
    c0 += c * w; wsum += w;
  } }
  // (every quad's tracing texel lies within one texel of each of the quad's texels, so nv >= 1)
  // mean and spread of the compressed rays: the history's box
  var mean = m1 / max(nv, 1.0);
  var sig = sqrt(max(m2 / max(nv, 1.0) - mean * mean, vec4f(0.0)));
  var curc = c0 / max(wsum, 1e-6);         // a small spatial filter on this frame's rays
  // rough surfaces (asphalt at a grazing angle) scatter their single rays widely: there the wide average is this frame's value
  // where a quad shares one ray, the 3 x 3 neighbourhood holds one to four rays: the wide footprint's 25 carry at least
  // half of this frame's estimate and set the clamp box for the history
  let pooled = su.p2.x > 0.0 && rough >= su.p2.x;
  let wideK = select(smoothstep(0.25, 0.42, rough), max(smoothstep(0.25, 0.42, rough), 0.5), pooled);
  var wide = curc;
  if (wideK > 0.01) {
    let wa = wideAvg(q, od, sc);
    wide = wa.avg; curc = mix(curc, wide, wideK);
    if (pooled) { mean = wa.mean; sig = wa.sig; }
  }
  var outc = curc;
  let rp = reprojectPixel(q, od, sc);
  if (su.p1.y < 0.5 && rp.valid) {
    // colour filtered, the moving-reflection flag from the nearest texel (filtering would mix it into the alpha)
    var h = textureSampleLevel(hist, lin, rp.puv, 0.0);
    let hn = textureLoad(hist, clamp(vec2i(rp.puv * vec2f(od)), vec2i(0), od - 1), 0);
    let hDyn = step(1.5, hn.a);
    h.a = select(h.a, max(hn.a - 2.0 * hDyn, 0.0), h.a > 1.0 || hDyn > 0.5);
    // (variance clipping, Salvi 2016, in the compressed space: Karis 2014)
    let ht = clamp(vec4f(tmc(h.rgb), h.a), mean - sig * 1.5 - vec4f(0.002), mean + sig * 1.5 + vec4f(0.002));
    h = vec4f(itmc(max(ht.rgb, vec3f(0.0))), ht.a);
    var a = mix(su.p1.x, 0.45, sat(rp.speed * dtScale60() / 40.0));   // per 1/60 s (see the TAA)
    // disocclusion: last frame showed something moving differently there (the car that covered this bit of road),
    // and that surface's reflections are no history for this one
    let v = textureLoad(velTex, min(q * sc, vec2i(view.size.xy) - 1), 0).xy;
    let ps = vec2i(textureDimensions(velPrevTex));
    let vp = textureLoad(velPrevTex, clamp(vec2i(rp.puv * vec2f(ps)), vec2i(0), ps - 1), 0).xy * prevDtScale();   // to this frame's dt
    let dv = length((vp - v) * view.size.xy);
    let occ = sat((dv - 2.0) / 2.0) * sat((dv / max(max(length(v * view.size.xy), length(vp * view.size.xy)), 1.0) - 0.45) / 0.25);
    // a reflection of something moving does not travel with the surface: where one shows now or showed last frame,
    // the history at the surface's old place holds something else (a car's reflection left behind on the road)
    let rej = max(max(dynN, hDyn), occ);
    a = max(a, rej * 0.85);
    // what has no history to settle on starts from the average of this frame's rays over a wide footprint (9 x 9,
    // every other pixel): single rays from a rough lobe scatter, and from them alone the history would need a dozen
    // frames to settle, which shows as a bright speckled trail on the road behind every car. (Not where a moving car
    // is reflected now: on a wet track that reflection is sharp.)
    let fresh = max(occ, hDyn * (1.0 - dynN));
    let meanLin = vec4f(itmc(max(mean.rgb, vec3f(0.0))), mean.a);
    var start = mix(curc, meanLin, 0.6 * rej * (1.0 - wideK));
    if (fresh > 0.01) {
      if (wideK <= 0.01) { wide = wideAvg(q, od, sc).avg; }
      start = mix(start, wide, fresh);
    }
    outc = mix(h, start, a);
  }
  outc = min(max(finite4(outc, vec4f(0.0)), vec4f(0.0)), vec4f(6.0e4));
  outc.a = min(outc.a, 1.0) + 2.0 * dynN;
  textureStore(outTex, q, outc);
}`;


class SSR {
  constructor() {
    this.enabled = true; this.maxRough = 0.6; this.iterations = 56; this.textures = [];
    this.world = true;          // rays the screen cannot answer go on into the world (needs bindWorld)
    this.div = 2;               // scene pixels per reflection pixel: 2 = half resolution, 1 = full
    this.parts = 15;            // what world rays are tested against (bits: 1 ground, 2 cars, 4 venue, 8 far land)
    this.reach = 700;           // how far a world ray looks for the ground, cars and the venue (m)
    this.giRays = 1;            // ray-traced diffuse light: rays per half-resolution pixel (runGI)
    this.cacheOn = false;       // world hits read the radiance cache, and runGI fills it (bindWorld's cache is live)
    this.shareRough = 0;        // full resolution: roughness from which a 2 x 2 quad shares one ray per frame (0: off)
    this.phase = 0;             // which texel of each quad traces the shared ray this frame
    this.froxelFog = true;      // the froxel light between a reflector and what it shows (where the device allows it)
  }
  async init() {
    this.prevVel = gpu.device.limits.maxSampledTexturesPerShaderStage >= 17;
    // the froxel light in reflections needs one sampled texture more
    this.volFog = gpu.device.limits.maxSampledTexturesPerShaderStage >= (this.prevVel ? 18 : 17);
    [this.pCopy, this.pDown, this.pTrace, this.pTemporal] = await Promise.all([
      computePassPipeline('hiz-copy', HIZ_COPY_CS, 'copy'),
      computePassPipeline('hiz-down', HIZ_CS, 'down'),
      computePassPipeline('ssr-trace', traceCs(this.prevVel, this.volFog), 'trace'),
      computePassPipeline('ssr-temporal', TEMPORAL_CS, 'resolve'),
    ]);
    this.giCode = traceCs(this.prevVel, this.volFog);
    this.pGI = await computePassPipeline('ssr-gi', this.giCode, 'gi');
    this.ubo = uniformBuffer('ssr', 48);
    this.rtUbo = uniformBuffer('ssr-rt', 48);
    this._dummyView = texture('ssr-dummy', 'rgba16float', 1, 1, { usage: GPUTextureUsage.TEXTURE_BINDING }).createView();
    this.view = this._dummyView;
  }
  _free() {
    for (const t of this.textures) t.destroy();
    this.textures = [];
    this.hiz = this.trace = this.out = this.hist = null;
    this.gCopy = this.gDown = this.gTrace = this.gTemporal = null;
    this.view = this._dummyView;
  }
  // w, h: scene resolution. litView: the lighting pass's output, which holds last frame's lit surfaces until this
  // frame's lighting pass (the radiance source); velHistViews: the post chain's two velocity histories (the latest is
  // that frame's motion vectors).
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
    this.view = this.out.createView();
    const mipView = (m) => this.hiz.createView({ baseMipLevel: m, mipLevelCount: 1 });
    this.gCopy = bindGroup(this.pCopy, 0, [depthView, mipView(0)]);
    this.gDown = [];
    for (let m = 1; m < levels; m++) this.gDown.push(bindGroup(this.pDown, 0, [mipView(m - 1), mipView(m)]));
    const lin = sampler('linear'), hizAll = this.hiz.createView();
    this.gTrace = velHistViews.map((vh) => bindGroup(this.pTrace, 0, [viewUbo, this.ubo, hizAll, normalView, materialView, litView, lin, this.trace, velView, ...(this.prevVel ? [vh] : [])]));
    this._giRes = velHistViews.map((vh) => [viewUbo, this.ubo, hizAll, normalView, materialView, litView, lin, this.trace, velView, this.prevVel ? vh : null]);
    this.gGI = null; this._giTarget = null;
    this.gTemporal = velHistViews.map((vh) => bindGroup(this.pTemporal, 0, [viewUbo, this.ubo, this.trace, this.hist, velView, lin, this.out, vh, normalView, materialView]));
  }
  // Enable/disable and half or full resolution; the caller re-binds whatever samples this.view afterwards.
  setQuality(enabled, div) {
    enabled = !!enabled;
    const changed = enabled !== this.enabled || (enabled && div !== this.div);
    this.enabled = enabled;
    this.div = div;
    if (changed && this._size) this.resize(...this._size);
    return changed;
  }
  setDivisor(div) { return this.setQuality(this.enabled, div); }
  // The world the rays go on into. res: { rt (RtScene), cars (Cars), terrain (generateTerrain result), farfield,
  // shadows, atmosphere, clouds, lights, signTex, cache (RadianceCache), vol (Volumetrics) }; call again whenever
  // one of them re-creates a resource.
  bindWorld(res) {
    const C = res.cars;
    this.cars = C;
    if (!res.rt || !res.rt.scene || !C || !C.blas || !res.signTex) { this.gWorld = null; return; }
    const T = res.terrain, F = res.farfield, A = res.atmosphere, L = res.lights;
    this.gWorldGI = null;
    this.venueBase = res.rt.triBase;
    this._worldList = [
      this.rtUbo, res.rt.scene, res.signTex, C.blas.data, C.liveryBuf, C.bodyBuf, C.wheelBuf,
      T.heightNear, T.nearInfo, F.ubo, F.pyrView, T.normalFar, T.forest, F.horizonView,
      res.shadows.ubo, res.shadows.arrayView, sampler('shadow'), A.irrSkyView, A.ubo, A.skyTex,
      res.clouds.domeView, sampler('linearRepeat'), L.ubo, L.staticBuf, L.cellBuf,
      ...(this.volFog ? [res.vol.integView, res.vol.ubo] : []),
    ];
    this.gWorld = bindGroup(this.pTrace, 1, this._worldList, 'ssr-world');
    this.gCache = bindGroup(this.pTrace, 2, [res.cache.buffer], 'ssr-cache');
    this.gCacheGI = bindGroup(this.pGI, 2, [res.cache.buffer], 'ssr-gi-cache');
  }
  // latest: index of the post chain's most recently resolved frame
  run(enc, latest, reset) {
    if (!this.enabled || !this.out) return;
    const d = gpu.device, C = this.cars;
    // shareRough is set for 1080 lines. A lobe's spread is fixed in angle (its width grows with alpha = roughness^2)
    // while a pixel's angle shrinks as the lines grow, so at a higher resolution the same lobe covers more pixels and
    // a smoother one already covers as many rays' worth of footprint as the 1080-line threshold: alpha scales with the
    // pixel's angle, the roughness with its square root (4K: 0.25 -> 0.18). The rays per lobe footprint, and with them
    // the noise the resolve filters, stay what they are at 1080 lines (the cone-footprint argument of Stachowiak &
    // Uludag 2015 for sharing rays between neighbours).
    const share = this.div === 1 ? this.shareRough * Math.sqrt(Math.min(1, 1080 / this.h)) : 0;
    this.phase = (this.phase + 1) & 3;
    // the quad's tracing texel visits its four texels in a diagonal-first order (0,0) (1,1) (1,0) (0,1)
    d.queue.writeBuffer(this.ubo, 0, new Float32Array([this.maxRough, this.maxRough * 0.72, this.iterations, 0.25, 0.14, reset || this.fresh ? 1 : 0, this.levels - 1, this.div,
      share, [0, 3, 1, 2][this.phase], 0, this.froxelFog ? 0 : 1]));
    d.queue.writeBuffer(this.rtUbo, 0, new Float32Array([C?.visible ?? 0, C?.blas?.triBase ?? 0, C?.count ?? 0, this.world ? 1 : 0, this.parts, this.reach, this.giRays, this.cacheOn ? 1 : 0, this.venueBase ?? 0, 0, 0, 0]));
    if (!this.gWorld) {
      if (!this.cleared) { clearTextures(enc, 'ssr-clear', [this.out, this.hist]); this.cleared = true; }
      return;
    }
    this.cleared = false;
    this.fresh = false;
    // three passes so the developer profiler times the depth pyramid, the rays and the resolve separately
    let c = enc.beginComputePass({ label: 'hiz' });
    dispatch2D(c, this.pCopy, this.gCopy, this.w, this.h);
    for (let m = 1; m < this.levels; m++) dispatch2D(c, this.pDown, this.gDown[m - 1], Math.max(1, this.w >> m), Math.max(1, this.h >> m));
    c.end();
    c = enc.beginComputePass({ label: 'ssr' });
    c.setPipeline(this.pTrace); c.setBindGroup(0, this.gTrace[latest]); c.setBindGroup(1, this.gWorld); c.setBindGroup(2, this.gCache);
    const q = share > 0 ? 2 : 1;          // (one thread per quad where quads share rays)
    c.dispatchWorkgroups(Math.ceil(this.hw / (8 * q)), Math.ceil(this.hh / (8 * q)));
    c.end();
    c = enc.beginComputePass({ label: 'ssr-resolve' });
    dispatch2D(c, this.pTemporal, this.gTemporal[latest], this.hw, this.hh);
    c.end();
    enc.copyTextureToTexture({ texture: this.out }, { texture: this.hist }, [this.hw, this.hh]);
  }
  // Ray-traced diffuse light into target (a half-resolution rgba16float storage texture: gi.js denoises it). After
  // run() (it uses the depth pyramid built there). False when the world is not bound (the caller falls back).
  runGI(enc, latest, target) {
    if (!this.enabled || !this.out || !this.gWorld || !this._giRes) return false;
    if (this._giTarget !== target) {
      this._giTarget = target;
      const tv = target.createView();
      this.gGI = this._giRes.map((r) => entryBindGroup(this.pGI, this.giCode, 'gi', [...r, tv], 'ssr-gi'));
    }
    if (!this.gWorldGI) this.gWorldGI = bindGroup(this.pGI, 1, this._worldList.slice(0, 25), 'ssr-gi-world');
    const c = enc.beginComputePass({ label: 'rtgi' });
    c.setPipeline(this.pGI); c.setBindGroup(0, this.gGI[latest]); c.setBindGroup(1, this.gWorldGI); c.setBindGroup(2, this.gCacheGI);
    c.dispatchWorkgroups(Math.ceil(target.width / 8), Math.ceil(target.height / 8));
    c.end();
    return true;
  }
}

export { SSR };
