// Reflections: every reflective pixel shoots a ray, first through the screen, then through the world.
//
// Hi-Z: a max-depth pyramid of the reversed-Z depth buffer (the closest surface in each cell), built in compute.
// Trace: one ray per pixel, the reflection of a GGX visible-normal sample (Heitz 2018) so rough surfaces get a
// stochastic, roughness-shaped lobe and mirrors a clean ray.
//  1. Screen space: the ray walks the depth pyramid (uv and depth are linear there), climbing levels through empty
//     space and descending where it may hit, and accepts a hit within a thickness band. The radiance comes from the
//     previous resolved frame at the hit. Exact for everything on screen, vegetation and crowds included.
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
import { WGSL_CAR_MATERIAL } from './cars.js';
import { WGSL_RT_COMMON, rtTraceWgsl } from './rtscene.js';
import { SM } from './static.js';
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
}`;

// prevVel: test prevColor against its own motion vectors (one more sampled texture than WebGPU's base limit of 16)
const PREV_SAME = /* wgsl */`
fn prevSame(puv: vec2f, v: vec2f) -> bool {
  let ps = vec2i(textureDimensions(velPrevTex));
  let vp = textureLoad(velPrevTex, clamp(vec2i(puv * vec2f(ps)), vec2i(0), ps - 1), 0).xy * clamp(view.camFwd.w / max(view.prevDt.x, 1e-4), 0.25, 4.0);
  return prevVelSame(vp, v, view.size.xy);
}
`;
const traceCs = (prevVel) => /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_ATMO}
${WGSL_BRDF}
${WGSL_SSR_U}
struct RtU {
  head: vec4f,     // x = cars drawn, y = car BLAS triangle base (vec4s), z = car capacity, w = trace into the world
  opt: vec4f,      // x = parts traced (bits: 1 ground, 2 cars, 4 venue, 8 far land), y = reach (m), z = GI rays per pixel
}
struct CarInst { m0: vec4f, m1: vec4f, m2: vec4f, q0: vec4f, q1: vec4f, q2: vec4f, c0: vec4f, c1: vec4f, aero: vec4f, rig0: vec4f, rig1: vec4f, rig2: vec4f }
${WGSL_SHADOW_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> su: SsrU;
@group(0) @binding(2) var hiz: texture_2d<f32>;
@group(0) @binding(3) var gNormal: texture_2d<f32>;
@group(0) @binding(4) var gMaterial: texture_2d<f32>;
@group(0) @binding(5) var prevColor: texture_2d<f32>;
@group(0) @binding(6) var lin: sampler;
@group(0) @binding(7) var outTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var velTex: texture_2d<f32>;
${prevVel ? '@group(0) @binding(9) var velPrevTex: texture_2d<f32>;    // the motion vectors of prevColor (the TAA writes both)' : ''}
@group(0) @binding(10) var giOut: texture_storage_2d<rgba16float, write>;   // ray-traced diffuse light (gi entry)
@group(1) @binding(0) var<uniform> ru: RtU;
@group(1) @binding(1) var<storage, read> rtNodes: array<vec4f>;
@group(1) @binding(2) var<storage, read> rtTris: array<vec4f>;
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
@group(1) @binding(25) var signTex: texture_2d<f32>;
${WGSL_VIEW_RAY}
${WGSL_SHADOW_TAP}
${WGSL_DOME_UV}
${WGSL_SKY_RAD}
${WGSL_FARFIELD}
${WGSL_LIGHTS}
${WGSL_CAR_MATERIAL}
${WGSL_RT_COMMON}
${rtTraceWgsl('traceVenue', 'rtNodes', 'rtTris')}
${rtTraceWgsl('traceCarBody', 'carBlas', 'carBlas', true)}
// set by traceWorld when its ray ends on a car: something that moves under the reflecting surface
var<private> worldDyn = false;
// set by traceWorld: distance to what the ray met (1e9 when it escaped to the sky or the far land)
var<private> worldT = 1e9;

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
// The land around the circuit as a height field (the near height map, which follows the track surface).
fn nearUV(xz: vec2f) -> vec2f { return (xz - ff.nearOrigin) / ff.nearSize; }
fn groundH(xz: vec2f) -> f32 {
  let res = vec2f(textureDimensions(heightNear));
  let f = nearUV(xz) * res - 0.5;
  let i = vec2i(floor(f)); let w = f - floor(f);
  let m = vec2i(res) - 1;
  let h00 = textureLoad(heightNear, clamp(i, vec2i(0), m), 0).r;
  let h10 = textureLoad(heightNear, clamp(i + vec2i(1, 0), vec2i(0), m), 0).r;
  let h01 = textureLoad(heightNear, clamp(i + vec2i(0, 1), vec2i(0), m), 0).r;
  let h11 = textureLoad(heightNear, clamp(i + vec2i(1, 1), vec2i(0), m), 0).r;
  return mix(mix(h00, h10, w.x), mix(h01, h11, w.x), w.y);
}
// Distance along the ray to the ground, or -1. Rays heading down close in on the surface like Newton steps; rays
// heading up (off the road, toward a bank or a crest) march with growing steps and need the land to rise clearly
// above them, so the few centimetres between the height map and the road mesh never read as a hit.
fn traceGround(ro: vec3f, rd: vec3f, tMax: f32) -> f32 {
  let down = rd.y < -0.02;
  let bias = select(0.3, 0.02, down);
  var t = 0.0; var pt = 0.0;
  var pd = ro.y - groundH(ro.xz);
  if (pd < -0.3) { return -1.0; }
  pd = max(pd, 0.01);
  for (var i = 0; i < 18; i++) {
    let adv = select(max(1.0, t * 0.35 + pd * 0.5), clamp(pd / -rd.y * 0.92, 0.25, 80.0), down);
    t += adv;
    if (t > tMax) { return -1.0; }
    let q = ro + rd * t;
    let uv = nearUV(q.xz);
    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return -1.0; }
    let d = q.y - groundH(q.xz);
    if (d < bias) { return mix(pt, t, sat((pd - bias) / max(pd - d, 1e-4))); }
    pt = t; pd = d;
  }
  return -1.0;
}
// The sky a ray escapes to: the sky-view table and the cloud panorama (no sun disc: the highlight of the sun itself
// belongs to the direct lighting).
fn skyAt(dir: vec3f) -> vec3f {
  let d = normalize(vec3f(dir.x, max(dir.y, 0.004), dir.z));
  let s = skyRad(d);
  let c = textureSampleLevel(domeTex, rep, domeUV(d), 0.0);
  return s * c.a + c.rgb;
}
${wgslFog('irrSky', 'sat(view.misc.z)')}
// Whether the last resolved frame showed the same surface at puv: its motion there then matches the motion v now.
// (A barrier a car has just uncovered is visible this frame, but prevColor still holds the car at that spot, and a
// reflection that reads it trails the car's image along the road behind it.)
${prevVel ? PREV_SAME : 'fn prevSame(puv: vec2f, v: vec2f) -> bool { return true; }'}
// A world point as the screen already shows it: the last resolved frame, if the point is the visible surface there.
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
  return vec4f(textureSampleLevel(prevColor, lin, puv, 0.0).rgb, 1.0);
}
// Sun reaching a point: one comparison tap in the finest cascade that holds it, the terrain horizon beyond them.
fn sunTap(q: vec3f) -> f32 {
  let ts = terrainSun(q);
  if (view.sunDir.w < 0.5) { return ts.x; }
  let st = shadowTap(q, vec3f(1.5, 0.0, 0.0));
  return select(ts.x, ts.y * st.x, st.y > 0.5);
}
// Radiance leaving an off-screen surface toward the ray: diffuse under the sun, the sky and the lamps, plus a glossy
// share of the sky for smooth materials (f0 > 0) so glass, paint and metal keep their sheen in a reflection.
fn shadeHit(p: vec3f, N: vec3f, alb: vec3f, emis: vec3f, f0: f32, rd: vec3f) -> vec3f {
  let L = view.sunDir.xyz;
  let ndl = max(dot(N, L), 0.0);
  var sun = vec3f(0.0);
  if (ndl > 0.0 && view.sunColor.r + view.sunColor.g + view.sunColor.b > 1.0) { sun = view.sunColor.rgb * (ndl * sunTap(p + N * 0.06)); }
  let sky = textureSampleLevel(irrSky, lin, N, 0.0).rgb;
  let skyUp = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
  // what faces the ground is lit by it
  let bounce = vec3f(0.1) * (view.sunColor.rgb * max(L.y, 0.0) / PI + skyUp) * sat(0.5 - 0.5 * N.y);
  let nv = max(dot(N, -rd), 0.05);
  var c = alb * (sun / PI + sky * 0.85 + bounce) + emis;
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
  if ((parts & 4u) != 0u) { vh = traceVenue(ro, rd, tMax); }
  if (vh.tri >= 0) { tMax = vh.t; kind = 3; }
  let dusk = smoothstep(0.11, 0.015, view.sunDir.y);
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
  let s = seen(hp);
  if (s.a > 0.5) { return s.rgb; }
  if (kind == 1) {
    if (hp.y < ff.lake) {
      // open water: mostly a mirror of the sky from a shallow angle
      let F = F_Schlick1(0.02, max(-rd.y, 0.0));
      let up = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
      return mix(vec3f(0.012, 0.035, 0.04) * up, skyAt(vec3f(rd.x, -rd.y, rd.z)), F);
    }
    // asphalt on the track, grass beside it, darker under the trees
    let dims = vec2f(textureDimensions(nearInfo));
    let info = textureLoad(nearInfo, clamp(vec2i(nearUV(hp.xz) * dims), vec2i(0), vec2i(dims) - 1), 0);
    let wood = textureSampleLevel(forestMask, lin, nearUV(hp.xz), 0.0).r;
    var ga = mix(vec3f(0.055, 0.08, 0.03), vec3f(0.02, 0.035, 0.016), wood);
    ga = mix(vec3f(0.075, 0.075, 0.078) * mix(1.0, 0.6, sat(view.misc.w * 1.6)), ga, smoothstep(-0.2, 0.4, info.x));
    return shadeHit(hp, vec3f(0.0, 1.0, 0.0), ga, vec3f(0.0), 0.0, rd);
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
  // ---- venue triangle: material id and tint from the packed word, uv interpolated for boards and lamps
  let tb = u32(vh.tri) * 4u;
  let t0 = rtTris[tb]; let t1 = rtTris[tb + 1u]; let t2 = rtTris[tb + 2u]; let t3 = rtTris[tb + 3u];
  let bits = bitcast<u32>(t0.w);
  let m = i32(bits & 0xffu);
  let tint = vec3f(f32((bits >> 8u) & 0xffu), f32((bits >> 16u) & 0xffu), f32((bits >> 24u) & 0xffu)) / 255.0;
  let uv = vec2f(t1.w, t2.w) * (1.0 - vh.u - vh.v) + t3.xy * vh.u + t3.zw * vh.v;
  var N = normalize(cross(t1.xyz, t2.xyz));
  if (dot(N, rd) > 0.0) { N = -N; }
  var alb = tint; var emis = vec3f(0.0); var f0 = 0.0;
  // average colour, sheen and glow of each static material (static.js draws the detail; a reflection needs the tone)
  if (m == ${SM.CONCRETE}) { alb = vec3f(0.325, 0.32, 0.305) * tint; }
  else if (m == ${SM.BARRIER}) { alb = vec3f(0.3, 0.3, 0.28); }
  else if (m == ${SM.GALV}) { alb = vec3f(0.3) * tint; f0 = 0.5; }
  else if (m == ${SM.RAIL}) { alb = vec3f(0.3) * tint; f0 = 0.45; }
  else if (m == ${SM.WOOD}) { alb = vec3f(0.22, 0.14, 0.075) * tint; }
  else if (m == ${SM.BELT}) { alb = tint * 0.75; }
  else if (m == ${SM.CLAD} || m == ${SM.ROOF}) { alb = tint * 0.94; f0 = 0.04; }
  else if (m == ${SM.DECK}) { alb = tint * 0.85; }
  else if (m == ${SM.SHUTTER}) { alb = tint * 0.85; f0 = 0.08; }
  else if (m == ${SM.GLASS}) { alb = vec3f(0.014); f0 = 0.04; emis = vec3f(0.9, 0.75, 0.55) * 150.0 * dusk; }
  else if (m == ${SM.LAMP}) { emis = tint * uv.x * mix(dusk, 1.0, step(0.5, uv.y)); }
  else if (m == ${SM.SIGN}) { alb = textureSampleLevel(signTex, lin, uv, 2.0).rgb * tint; emis = alb * dusk * 150.0; }
  else if (m == ${SM.BOARD}) { alb = textureSampleLevel(signTex, lin, uv, 2.0).rgb * tint * 0.95; }
  else if (m == ${SM.LED}) { let lc = textureSampleLevel(signTex, lin, uv, 2.0).rgb * tint; alb = lc * 0.12; emis = lc * 4500.0; }
  else if (m == ${SM.ASPHALT}) { alb = vec3f(0.07) * tint; }
  else if (m == ${SM.CURTAIN}) { alb = vec3f(0.08); f0 = 0.04; emis = vec3f(0.09, 0.07, 0.05) * mix(30.0, 370.0, dusk); }
  else if (m == ${SM.SOFFIT}) { alb = tint * 0.9; emis = vec3f(mix(8.4, 0.6, dusk)); }
  return shadeHit(hp, N, alb, emis, f0, rd);
}

@compute @workgroup_size(8, 8) fn trace(@builtin(global_invocation_id) id: vec3u) {
  let od = textureDimensions(outTex);
  if (id.x >= od.x || id.y >= od.y) { return; }
  let full = vec2i(view.size.xy);
  let pix = min(vec2i(id.xy) * i32(su.p1.w), full - 1);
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
    let p = view.camPos.xyz + rayU * zv;
    let onb = orthoBasis(N);
    let Ve = transpose(onb) * Vv;
    let a = rough * rough;
    var R = reflect(-Vv, N);
    if (a > 0.003) {
      let fr = view.camUp.w;
      let u = vec2f(ign(vec2f(id.xy), fr), fract(hash21(vec2f(id.xy) + fract(fr * 0.6180339) * 97.0)));
      let H = onb * sampleVNDF(Ve, a, u * vec2f(0.92, 1.0));
      let Rs = reflect(-Vv, H);
      R = select(R, Rs, dot(Rs, N) > 0.02);
    }
    // rough lobes fade out toward the cut-off of the quality tier
    let fadeR = 1.0 - smoothstep(su.p0.y + 0.28 * grazing, maxR, rough);
    // ---- 1. the screen. Segment: as far as 300 m, cut short of the near plane for rays toward the camera
    var sc = vec3f(0.0); var conf = 0.0; var hitDyn = false;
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
        // radiance at the hit, from the last resolved frame (followed back along the motion of what was hit)
        let hvel = textureLoad(velTex, hp, 0).xy;
        let puv = q.xy - hvel;
        if (su.p1.y < 0.5 && all(puv > vec2f(0.0)) && all(puv < vec2f(1.0)) && conf > 0.0 && prevSame(puv, hvel)) { sc = textureSampleLevel(prevColor, lin, puv, 0.0).rgb; }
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
    // tame fireflies (sun glints on chrome, lamps seen in a rough lobe) relative to the current exposure
    let l = luma(c) * view.sunColor.w;
    c *= min(1.0, 6.0 / max(l, 1e-6));
    res = vec4f(c, conf + wconf) * fadeR;
    // alpha + 2 flags a reflection of something moving (decoded by the resolve and the lighting pass)
    if ((hitDyn || (worldDyn && wconf > 0.25)) && res.a > 0.02) { res.a += 2.0; }
  }
  textureStore(outTex, vec2i(id.xy), min(finite4(res, vec4f(0.0)), vec4f(6.0e4)));
}

// ---------------- ray-traced diffuse light (Ultra) ----------------
// The forest is not in the venue's hierarchy: near the circuit it is a volume over the forest mask, from a few metres
// above the ground to the crowns' tops, that a ray crosses with an extinction of about 0.08 per metre (a gap between
// trunks every dozen metres or so). Returns the share of the ray that passes it within tEnd.
fn canopyPass(ro: vec3f, rd: vec3f, tEnd: f32) -> f32 {
  let tE = min(tEnd, 90.0);
  let dt = tE / 10.0;
  var od = 0.0;
  for (var i = 0; i < 10; i++) {
    let q = ro + rd * ((f32(i) + 0.5) * dt);
    let uv = nearUV(q.xz);
    if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0))) { continue; }
    let f = textureSampleLevel(forestMask, lin, uv, 0.0).r;
    let h = q.y - groundH(q.xz);
    od += f * smoothstep(0.5, 3.0, h) * (1.0 - smoothstep(20.0, 28.0, h)) * dt;
  }
  return exp(-od * 0.065);
}
// One bounce of diffuse light for every pixel of a half-resolution grid: cosine-distributed rays, first through the
// depth pyramid (what the screen shows answers with its own light from the last frame, which carries that frame's
// bounce: light keeps bouncing from frame to frame), then through the world (venue, cars, land, far mountains,
// sky with its clouds) and the forest volume. The result is the irradiance / pi the pixel receives from the whole
// sphere it faces: sky, sun-lit surroundings and occlusion in one, so it replaces the sky probe, the occlusion of
// the venue and the ground bounce in the lighting pass. a = view depth.
@compute @workgroup_size(8, 8) fn gi(@builtin(global_invocation_id) id: vec3u) {
  let od = textureDimensions(giOut);
  if (id.x >= od.x || id.y >= od.y) { return; }
  let full = vec2i(view.size.xy);
  let pix = min(vec2i(id.xy) * 2, full - 1);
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
  let fr = view.camUp.w;
  let r0 = ign(vec2f(id.xy), fr);
  let r1 = fract(hash21(vec2f(id.xy) * 1.31 + fract(fr * 0.6180339) * 97.0));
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
          L = textureSampleLevel(prevColor, lin, puv, 0.0).rgb; done = true;
        }
      }
    }
    // ---- the world
    if (!done) {
      L = traceWorld(ro, w);
      let T = canopyPass(ro, w, worldT);
      L = L * T + canopyRad * (1.0 - T);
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
// This frame's rays averaged over a 9 x 9 footprint (every other pixel), from the same kind of surface only: similar
// roughness and facing (a car's clear coat beside the road keeps its sharp reflections to itself).
fn wideAvg(q: vec2i, od: vec2i, sc: i32) -> vec4f {
  let full = vec2i(view.size.xy) - 1;
  let p0 = min(q * sc, full);
  let n0 = octDecode(textureLoad(gNormal, p0, 0).xy);
  let r0 = rayRough(p0);
  var s = vec4f(0.0); var ws = 0.0;
  for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) {
    let k = clamp(q + vec2i(x, y) * 2, vec2i(0), od - 1);
    let pk = min(k * sc, full);
    let w = step(abs(rayRough(pk) - r0), 0.15) * step(0.85, dot(octDecode(textureLoad(gNormal, pk, 0).xy), n0));
    var c = textureLoad(cur, k, 0);
    c.a -= 2.0 * step(1.5, c.a);
    s += c * w; ws += w;
  } }
  return s / max(ws, 1.0);
}
@compute @workgroup_size(8, 8) fn resolve(@builtin(global_invocation_id) id: vec3u) {
  let od = vec2i(textureDimensions(outTex));
  if (i32(id.x) >= od.x || i32(id.y) >= od.y) { return; }
  let q = vec2i(id.xy);
  var m1 = vec4f(0.0); var m2 = vec4f(0.0);
  var c0 = vec4f(0.0); var wsum = 0.0;
  var dynN = 0.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    var c = textureLoad(cur, clamp(q + vec2i(x, y), vec2i(0), od - 1), 0);
    let fl = step(1.5, c.a); c.a -= 2.0 * fl; dynN = max(dynN, fl);
    m1 += c; m2 += c * c;
    let w = select(0.5, 1.0, x == 0 && y == 0) * select(1.0, 0.5, x != 0 && y != 0);
    c0 += c * w; wsum += w;
  } }
  let mean = m1 / 9.0;
  let sig = sqrt(max(m2 / 9.0 - mean * mean, vec4f(0.0)));
  var curc = c0 / wsum;                    // a small spatial filter on this frame's rays
  // rough surfaces (asphalt at a grazing angle) scatter their single rays widely: there the wide average is this frame's value
  let sc = i32(su.p1.w);
  let rough = rayRough(min(q * sc, vec2i(view.size.xy) - 1));
  let wideK = smoothstep(0.25, 0.42, rough);
  var wide = curc;
  if (wideK > 0.01) { wide = wideAvg(q, od, sc); curc = mix(curc, wide, wideK); }
  var outc = curc;
  let rp = reprojectPixel(q, od, sc);
  if (su.p1.y < 0.5 && rp.valid) {
    // colour filtered, the moving-reflection flag from the nearest texel (filtering would mix it into the alpha)
    var h = textureSampleLevel(hist, lin, rp.puv, 0.0);
    let hn = textureLoad(hist, clamp(vec2i(rp.puv * vec2f(od)), vec2i(0), od - 1), 0);
    let hDyn = step(1.5, hn.a);
    h.a = select(h.a, max(hn.a - 2.0 * hDyn, 0.0), h.a > 1.0 || hDyn > 0.5);
    h = clamp(h, mean - sig * 1.5 - vec4f(0.002), mean + sig * 1.5 + vec4f(0.002));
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
    var start = mix(curc, mean, 0.6 * rej * (1.0 - wideK));
    if (fresh > 0.01) {
      if (wideK <= 0.01) { wide = wideAvg(q, od, sc); }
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
  }
  async init() {
    this.prevVel = gpu.device.limits.maxSampledTexturesPerShaderStage >= 17;
    [this.pCopy, this.pDown, this.pTrace, this.pTemporal] = await Promise.all([
      computePassPipeline('hiz-copy', HIZ_COPY_CS, 'copy'),
      computePassPipeline('hiz-down', HIZ_CS, 'down'),
      computePassPipeline('ssr-trace', traceCs(this.prevVel), 'trace'),
      computePassPipeline('ssr-temporal', TEMPORAL_CS, 'resolve'),
    ]);
    this.giCode = traceCs(this.prevVel);
    this.pGI = await computePassPipeline('ssr-gi', this.giCode, 'gi');
    this.ubo = uniformBuffer('ssr', 32);
    this.rtUbo = uniformBuffer('ssr-rt', 32);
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
  // w, h: scene resolution. histViews: the post chain's two resolved-frame textures (radiance source), velHistViews
  // their motion vectors.
  resize(w, h, viewUbo, depthView, normalView, materialView, velView, histViews, velHistViews) {
    this._size = [w, h, viewUbo, depthView, normalView, materialView, velView, histViews, velHistViews];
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
    this.gTrace = histViews.map((hv, i) => bindGroup(this.pTrace, 0, [viewUbo, this.ubo, hizAll, normalView, materialView, hv, lin, this.trace, velView, ...(this.prevVel ? [velHistViews[i]] : [])]));
    this._giRes = histViews.map((hv, i) => [viewUbo, this.ubo, hizAll, normalView, materialView, hv, lin, this.trace, velView, this.prevVel ? velHistViews[i] : null]);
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
  // shadows, atmosphere, clouds, lights, signTex }; call again whenever one of them re-creates a resource.
  bindWorld(res) {
    const C = res.cars;
    this.cars = C;
    if (!res.rt || !res.rt.tris || !C || !C.blas || !res.signTex) { this.gWorld = null; return; }
    const T = res.terrain, F = res.farfield, A = res.atmosphere, L = res.lights;
    this.gWorldGI = null;
    this._worldList = [
      this.rtUbo, res.rt.nodes, res.rt.tris, C.blas.data, C.liveryBuf, C.bodyBuf, C.wheelBuf,
      T.heightNear, T.nearInfo, F.ubo, F.pyrView, T.normalFar, T.forest, F.horizonView,
      res.shadows.ubo, res.shadows.arrayView, sampler('shadow'), A.irrSkyView, A.ubo, A.skyTex,
      res.clouds.domeView, sampler('linearRepeat'), L.ubo, L.staticBuf, L.cellBuf, res.signTex,
    ];
    this.gWorld = bindGroup(this.pTrace, 1, this._worldList, 'ssr-world');
  }
  // latest: index of the post chain's most recently resolved frame
  run(enc, latest, reset) {
    if (!this.enabled || !this.out) return;
    const d = gpu.device, C = this.cars;
    d.queue.writeBuffer(this.ubo, 0, new Float32Array([this.maxRough, this.maxRough * 0.72, this.iterations, 0.25, 0.14, reset || this.fresh ? 1 : 0, this.levels - 1, this.div]));
    d.queue.writeBuffer(this.rtUbo, 0, new Float32Array([C?.visible ?? 0, C?.blas?.triBase ?? 0, C?.count ?? 0, this.world ? 1 : 0, this.parts, this.reach, this.giRays, 0]));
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
    c.setPipeline(this.pTrace); c.setBindGroup(0, this.gTrace[latest]); c.setBindGroup(1, this.gWorld);
    c.dispatchWorkgroups(Math.ceil(this.hw / 8), Math.ceil(this.hh / 8));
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
    if (!this.gWorldGI) this.gWorldGI = bindGroup(this.pGI, 1, this._worldList, 'ssr-gi-world');
    const c = enc.beginComputePass({ label: 'rtgi' });
    c.setPipeline(this.pGI); c.setBindGroup(0, this.gGI[latest]); c.setBindGroup(1, this.gWorldGI);
    c.dispatchWorkgroups(Math.ceil(target.width / 8), Math.ceil(target.height / 8));
    c.end();
    return true;
  }
}

export { SSR };
