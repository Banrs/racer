// Falling rain at the rain's own drop density. Real rain of 20 mm/h holds about 1200 drops of half a millimetre and
// more in every cubic metre, and the eye sees only those in front of it: so the drops are not simulated in a box
// around the camera (which spent eight in ten on air nobody looks at, and drew a tenth of the rain) but generated
// afresh every frame where the camera looks, from a field that is fixed to the falling rain:
//  - the drops are sorted by size into six classes, each falling at its own terminal velocity (Gunn & Kinzer) and
//    drifting with the wind, and each class's drops are fixed points in a frame that moves so;
//  - that frame is cut into 2 m cells, and a cell holds as many drops as the Marshall-Palmer spectrum puts in 8 m^3
//    of the class, each where a hash of the cell and its index puts it. So a drop is the same drop from frame to
//    frame, falls smoothly, and exists wherever the camera turns, with nothing to spawn, wrap or pop;
//  - out to d_full (several metres, as far as the tier's drop budget reaches) every real drop is drawn; beyond, a
//    share falling as (d_full / d)^4, each standing for the rest (gain: the streaks keep the rain's contrast, the mean
//    they leave out is the rain's veil, which the haze holds, main.js applySky);
//  - a drop under a roof, under the ground or in the rain shadow a car has swept clear behind it is not drawn, and
//    one in a car's wake is carried by the air as far as its inertia lets it.
// Each drop is drawn as the eye records it: its image (a disc millimetres across, blurred by the pixel and the eye's
// focus) swept along its path over the eye's integration time, a soft streak that fades in and out at its ends and
// across its width (see fs), not a lit rod. A small simulated set of drops (sim) lands on the road and the cars and
// splashes there.
import { gpu, shader, renderPipeline, uniformBuffer, buffer, bindGroup, entryBindGroup, sampler, computePassPipeline } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, transparentTargets, DEPTH_READ, RAIN_TOP, RAIN_RANGE } from './common.js';
import { WGSL_LIGHTS_CORE, LIGHTS_PER_CELL } from './lights.js';
import { WGSL_AIR, WGSL_CABIN } from './airflow.js';
import { WGSL_DROP, WGSL_SPLASH, NQ } from './particles.js';

// the simulated drops whose landings splash (particles.js splash), in a box of this half size ahead of the camera
const SPLASH_DROPS = 16384, R_SPLASH = 8, SHIFT_SPLASH = 0.6;
const ONBOARD_FOCUS = 40;
// The field: its cell (m), the period of its hash (cells, a power of two: 2 km, far past anything seen), the furthest
// drop drawn (m), the size classes' edges (mm), and the most cells in view at once
const CELL = 2, PERIOD = 1024, D_MAX = 40, MAX_CELLS = 131072;
const BINS = [0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 6.0];
const NCLS = BINS.length - 1;
// Drops drawn at most per tier (48 bytes each). d_full is set each frame to spend about three quarters of it: at
// 10 mm/h and a 55 degree view, every drop within 9 m on High and within 11 m on Ultra.
const TIER_DROPS = { low: 150000, medium: 400000, high: 800000, ultra: 1500000 };
// The window over the exposure (a Gaussian of this standard deviation, in shares of the streak: the streak fades in
// and out), and the share of it drawn either side of the middle. The exposure is the game camera's: its shutter's
// share of the frame (renderer.shutter, half), as every other moving thing in the image is blurred by it.
const TAU = 0.25, EXT = 2.6 * TAU;
const exposureOf = (r) => Math.min(1 / 60, Math.max(1 / 480, (r.shutter ?? 0.5) * (Number.isFinite(r.dt) && r.dt > 0 ? r.dt : 1 / 60)));
// The eye's pupil (m) at the light it has adapted to (cd/m^2; Moon & Spencer 1944): about 3 mm on an overcast day,
// 4 under floodlights, 7 on a dark night. The adapted luminance is the scene's middle grey at the exposure in use
// (renderer.js: an exposure E puts a white surface under illuminance 0.55 / E lux)
const pupilOf = (r) => {
  const e = r.post?.meteredE > 0 ? r.post.meteredE : r.exposure;
  const L = 0.18 * 0.55 / (Math.PI * Math.max(e, 1e-9));
  return (4.9 - 3 * Math.tanh(0.4 * Math.log10(Math.max(L, 1e-4)))) * 1e-3;
};
// A drawn drop's coverage, softly capped (see fs)
const A_MAX = 0.3;

// Terminal velocity of a drop d mm across (m/s; Gunn & Kinzer 1949, as WGSL_DROP gunnKinzer)
const GK = [[0.1, 0.27], [0.2, 0.72], [0.3, 1.17], [0.4, 1.62], [0.5, 2.06], [0.6, 2.47], [0.7, 2.87], [0.8, 3.27], [0.9, 3.67], [1.0, 4.03],
  [1.2, 4.64], [1.4, 5.17], [1.6, 5.65], [1.8, 6.09], [2.0, 6.49], [2.4, 7.18], [2.8, 7.71], [3.2, 8.14], [3.6, 8.46], [4.0, 8.83], [4.4, 8.98],
  [4.8, 9.07], [5.2, 9.12], [5.6, 9.16], [5.8, 9.17], [8.0, 9.17]];
function vTerminal(d) {
  let i = 0;
  while (i < GK.length - 2 && GK[i + 1][0] < d) i++;
  const a = GK[i], b = GK[i + 1];
  return a[1] + (b[1] - a[1]) * Math.min(1, Math.max(0, (d - a[0]) / (b[0] - a[0])));
}
// Marshall-Palmer: N(D) = 8000 exp(-L D) per m^3 per mm, L = 4.1 R^-0.21 per mm at R mm/h
const mpSlope = (rate) => 4.1 * Math.pow(Math.max(rate, 0.1), -0.21);

const WGSL_RAIN_U = /* wgsl */`
struct RainU {
  fall: vec4f,     // x Marshall-Palmer slope (1/mm), y road water film (m), z reset, w the eye's pupil (m)
  cam: vec4f,      // xyz camera velocity (m/s), w focus distance (m)
  cab: array<vec4f, 3>,  // camera's car world-to-car rows
  cabLo: vec4f,    // cabin box low corner, w = 1 if closed cabin
  cabHi: vec4f,    // cabin box high corner
  cabCut: vec4f,   // windscreen plane (outward normal, d)
  sim: vec4f,      // x dt, y frame, z simulated drops, w the camera's exposure (s)
}
struct Drop { p: vec4f, v: vec4f, c: vec4f }`;

const WGSL_ROOF = /* wgsl */`
fn underRoof(p: vec3f) -> bool {
  if (view.rain.w < 0.5) { return false; }
  let uv = (p.xz - view.rain.xy) * view.rain.z;
  if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0))) { return false; }
  let dim = vec2i(textureDimensions(rainOcc));
  let top = ${RAIN_TOP}.0 - textureLoad(rainOcc, clamp(vec2i(uv * vec2f(dim)), vec2i(0), dim - 1), 0) * ${RAIN_RANGE}.0;
  return p.y < top - 0.3;
}`;

// ---- the splash source: a few simulated drops that land ----------------------------------------------------------
const SIM = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_RAIN_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> ru: RainU;
@group(0) @binding(2) var<storage, read_write> drops: array<Drop>;
@group(0) @binding(3) var<uniform> airU: AirU;
@group(0) @binding(4) var groundTex: texture_2d<f32>;
@group(0) @binding(5) var rainOcc: texture_depth_2d;
@group(0) @binding(9) var<storage, read_write> queue: array<P>;
@group(0) @binding(10) var<storage, read_write> ctl: array<atomic<u32>, 8>;
${WGSL_AIR}
${WGSL_DROP}
${WGSL_SPLASH}
${WGSL_ROOF}
const NQ = ${NQ}u;
const R = ${R_SPLASH.toFixed(1)};

fn mpDiameter(s: u32) -> f32 { return min(0.5 - log(max(1.0 - rf(s), 1e-6)) / ru.fall.x, 6.0) * 1e-3; }
fn fresh(i: u32, k: u32) -> u32 { return i * 0x9E3779B9u + u32(ru.sim.y) * 0x85EBCA6Bu + k * 0xC2B2AE35u; }
// the centre of the box: the camera, moved ahead along its heading (level) by part of the half size
fn boxAt() -> vec3f {
  let h = view.camFwd.xz;
  let l = length(h);
  return view.camPos.xyz + select(vec3f(0.0), vec3f(h.x, 0.0, h.y) * (R * ${SHIFT_SPLASH} / max(l, 1e-3)), l > 1e-3);
}

@compute @workgroup_size(64) fn sim(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= u32(ru.sim.z)) { return; }
  let dt = ru.sim.x;
  let C = boxAt();
  var dr = drops[i];
  var p = dr.p.xyz; var v = dr.v.xyz; var d = dr.p.w;
  var born = false;
  if (ru.fall.z > 0.5 || d <= 0.0) {
    d = mpDiameter(fresh(i, 1u));
    p = C + (vec3f(rf(fresh(i, 2u)), rf(fresh(i, 3u)), rf(fresh(i, 4u))) * 2.0 - 1.0) * R;
    v = airAt(p) - vec3f(0.0, gunnKinzer(d * 1000.0), 0.0);
    born = true;
  } else {
    let ua = airAt(p);
    v = dragStep(v, ua, dragTau(d, RHO_W, length(v - ua), dropShape(d)), dt, GRAV);
    p += v * dt;
  }
  var rel = p - C;
  var wrapped = false;
  if (abs(rel.x) > R) { rel.x -= 2.0 * R * round(rel.x / (2.0 * R)); rel.z = (rf(fresh(i, 5u)) * 2.0 - 1.0) * R; wrapped = true; }
  if (abs(rel.z) > R) { rel.z -= 2.0 * R * round(rel.z / (2.0 * R)); rel.x = (rf(fresh(i, 6u)) * 2.0 - 1.0) * R; wrapped = true; }
  if (rel.y > R) { rel.y -= 2.0 * R; wrapped = true; }
  if (wrapped) {
    rel.y = select(rel.y, (rf(fresh(i, 7u)) * 2.0 - 1.0) * R, abs(rel.x) <= R && abs(rel.z) <= R);
    d = mpDiameter(fresh(i, 8u));
    p = C + rel;
    v = airAt(p) - vec3f(0.0, gunnKinzer(d * 1000.0), 0.0);
    born = true;
  }
  let gr = groundAt(p.xz);
  var lq: vec3f;
  let car = carHit(p, &lq);
  let landed = p.y < gr.x || car >= 0 || underRoof(p);
  if (landed || rel.y < -R) {
    if (landed && !born && dr.v.w < 0.5) {
      if (car >= 0) {
        let c = airU.cars[car];
        splash(p, v - c.v.xyz, d, 1.0, c.u.xyz, 2e-4, fresh(i, 9u));
      } else if (p.y < gr.x) {
        splash(vec3f(p.x, gr.x, p.z), v, d, 1.0, vec3f(0.0, 1.0, 0.0), select(2e-4, ru.fall.y, gr.y < 1.5), fresh(i, 9u));
      }
    }
    d = mpDiameter(fresh(i, 10u));
    p = C + vec3f((rf(fresh(i, 11u)) * 2.0 - 1.0) * R, R * (1.0 - 0.05 * rf(fresh(i, 13u))), (rf(fresh(i, 12u)) * 2.0 - 1.0) * R);
    v = airAt(p) - vec3f(0.0, gunnKinzer(d * 1000.0), 0.0);
    born = true;
  }
  if (born && (p.y < groundAt(p.xz).x || underRoof(p))) { p.y = C.y + R; }
  drops[i] = Drop(vec4f(p, d), vec4f(v, select(0.0, 1.0, born)), vec4f(0.0));
}`;

// ---- the field: the drops in view, generated each frame ------------------------------------------------------------
const WGSL_FIELD_U = /* wgsl */`
struct FieldU {
  lod: vec4f,      // x d_full (m), y furthest drop (m), z Marshall-Palmer slope (1/mm), w cull margin (m)
  cam: vec4f,      // xyz camera velocity (m/s), w the eye's time times the window drawn (s)
  dims: vec4u,     // candidate cells per class: across x, y, z, and their count
  misc: vec4u,     // x drops drawn at most
  cls: array<vec4f, ${NCLS}>,   // per class: xyz its frame's velocity (wind and fall, m/s), w drops per cell
  bin: array<vec4f, ${NCLS}>,   // x, y the class's diameters (mm), z its share of the wake's air it takes up
  base: array<vec4i, ${NCLS}>,  // the camera's cell in the class's frame (modulo the period)
  frac: array<vec4f, ${NCLS}>,  // the camera's place in that cell (m)
  dmin: array<vec4i, ${NCLS}>,  // the first candidate cell, relative to the camera's
}
struct Drop { p: vec4f, v: vec4f, c: vec4f }`;

const WGSL_RAIN_LIGHT = /* wgsl */`
fn dropPhase(c: f32) -> f32 { return mix(hg(c, 0.85), hg(c, -0.2), 0.16); }
fn lampOnDrop(l: Light, p: vec3f, toCam: vec3f) -> vec3f {
  let d3 = l.pos.xyz - p;
  let e = lightIrradiance(l, d3, dot(d3, d3), 0.3);
  if (all(e <= vec3f(0.0))) { return e; }
  return e * dropPhase(dot(-normalize(d3), toCam));
}
// Direct sunlight / moonlight and the lamps, through a raindrop's Mie phase function
fn rainLight(p: vec3f, toCam: vec3f) -> vec3f {
  var sum = vec3f(0.0);
  if (view.sunDir.w > 0.01) {
    sum += view.sunColor.rgb * (view.sunDir.w * 0.45 * dropPhase(dot(-view.sunDir.xyz, toCam)));
  }
  let cb = lampCell(p);
  if (cb >= 0) {
    for (var k = 0u; k < ${LIGHTS_PER_CELL}u; k++) {
      let id = cellLamp(cb, k);
      if (id == 0xffffu) { break; }
      let lv = staticLampLevel(id);
      if (lv <= 0.0) { break; }
      sum += lampOnDrop(staticLights[id], p, toCam) * lv;
    }
  }
  let n = i32(lightU.head2.x);
  for (var i = 0; i < n; i++) { sum += lampOnDrop(lightU.dyn[i], p, toCam); }
  return sum;
}`;

const FIELD = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_FIELD_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> fu: FieldU;
@group(0) @binding(2) var<storage, read_write> drops: array<Drop>;
@group(0) @binding(3) var<storage, read_write> fdraw: array<atomic<u32>, 8>;
@group(0) @binding(4) var<storage, read_write> cellRec: array<vec4i>;
@group(0) @binding(5) var<storage, read_write> cellN: array<u32>;
@group(0) @binding(6) var<storage, read_write> cellPre: array<u32>;
@group(0) @binding(7) var<storage, read_write> fdisp: array<u32, 4>;
@group(0) @binding(8) var<uniform> airU: AirU;
@group(0) @binding(9) var groundTex: texture_2d<f32>;
@group(0) @binding(10) var rainOcc: texture_depth_2d;
@group(0) @binding(11) var<uniform> lightU: LightU;
@group(0) @binding(12) var<storage, read> staticLights: array<Light>;
@group(0) @binding(13) var<storage, read> lightCells: array<vec4u>;
${WGSL_LIGHTS_CORE}
${WGSL_AIR}
${WGSL_DROP}
${WGSL_ROOF}
${WGSL_RAIN_LIGHT}
const CELL = ${CELL.toFixed(1)};
const PMASK = ${PERIOD - 1}u;
const NCLS = ${NCLS}u;
const MAXC = ${MAX_CELLS}u;

// (Jarzynski & Olano 2020)
fn pcg4d(a: vec4u) -> vec4u {
  var v = a * 1664525u + 1013904223u;
  v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
  v ^= v >> vec4u(16u);
  v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
  return v;
}
// Whether a sphere of radius r about p (from the eye) reaches into the view
fn inView(p: vec3f, r: f32) -> bool {
  let z = dot(p, view.camFwd.xyz);
  let x = abs(dot(p, view.camRight.xyz));
  let y = abs(dot(p, view.camUp.xyz));
  let tx = view.misc.x; let ty = view.misc.y;
  return z > -r && (x - tx * z) * inverseSqrt(1.0 + tx * tx) < r && (y - ty * z) * inverseSqrt(1.0 + ty * ty) < r;
}
// The share of the rain drawn at distance d: all of it out to d_full
fn drawnShare(d: f32) -> f32 { let q = fu.lod.x / max(d, 1e-3); return min(1.0, q * q * q * q); }
// Whether a drop at p moving at v has come through a car: its path back over the last two seconds, in the car's frame,
// crosses the car's box. Behind a car at speed that is a wedge of clear air, sloping from its roof to the road over
// its speed over the drops' fall (14 m behind a car a metre tall at 250 km/h), which the rain has yet to refill.
fn inCarShadow(p: vec3f, v: vec3f) -> bool {
  let n = i32(airU.wind.w);
  for (var k = 0; k < n; k++) {
    let c = airU.cars[k];
    let d = p - c.p.xyz;
    if (dot(d, d) > 900.0) { continue; }
    let l = vec3f(dot(d, c.r.xyz), dot(d, c.u.xyz), -dot(d, c.f.xyz));
    let vr = c.v.xyz - v;
    var b = vec3f(dot(vr, c.r.xyz), dot(vr, c.u.xyz), -dot(vr, c.f.xyz));
    b = select(b, vec3f(1e-6), abs(b) < vec3f(1e-6));
    let t0 = (vec3f(-c.b.x, 0.05, -c.v.w) - l) / b;
    let t1 = (vec3f(c.b.x, c.u.w, c.r.w) - l) / b;
    let tn = min(t0, t1); let tf = max(t0, t1);
    if (max(max(tn.x, tn.y), max(tn.z, 0.0)) <= min(min(tf.x, tf.y), min(tf.z, 2.0))) { return true; }
  }
  return false;
}

@compute @workgroup_size(1) fn fieldReset() {
  atomicStore(&fdraw[0], 6u); atomicStore(&fdraw[1], 0u); atomicStore(&fdraw[2], 0u); atomicStore(&fdraw[3], 0u);
  atomicStore(&fdraw[4], 0u); atomicStore(&fdraw[5], 0u);
}

// The cells in view, and how many of each one's drops may be drawn
@compute @workgroup_size(64) fn cells(@builtin(global_invocation_id) gid: vec3u) {
  let per = fu.dims.w;
  if (gid.x >= per * NCLS) { return; }
  let c = gid.x / per;
  let r = gid.x - c * per;
  let ix = r % fu.dims.x; let iy = (r / fu.dims.x) % fu.dims.y; let iz = r / (fu.dims.x * fu.dims.y);
  let dc = fu.dmin[c].xyz + vec3i(i32(ix), i32(iy), i32(iz));
  let ctr = (vec3f(dc) + 0.5) * CELL - fu.frac[c].xyz;
  let rc = 0.866 * CELL;
  let dist = length(ctr);
  if (dist - rc > fu.lod.y || !inView(ctr, rc + fu.lod.w)) { return; }
  let n = u32(ceil(drawnShare(max(dist - rc, 0.05)) * fu.cls[c].w * 1.125 + 0.5));
  let slot = atomicAdd(&fdraw[4], 1u);
  if (slot >= MAXC) { return; }
  cellRec[slot] = vec4i(dc, i32(c));
  cellN[slot] = n;
}

// Each cell's first drop in the list of all of them (one workgroup), and the dispatch that makes them
var<workgroup> part: array<u32, 256>;
@compute @workgroup_size(256) fn scan(@builtin(local_invocation_index) lid: u32) {
  let n = min(atomicLoad(&fdraw[4]), MAXC);
  let per = (n + 255u) / 256u;
  let a = min(lid * per, n);
  let b = min(a + per, n);
  var s = 0u;
  for (var i = a; i < b; i++) { s += cellN[i]; }
  part[lid] = s;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var add = 0u;
    if (lid >= off) { add = part[lid - off]; }
    workgroupBarrier();
    part[lid] += add;
    workgroupBarrier();
  }
  var run = 0u;
  if (lid > 0u) { run = part[lid - 1u]; }
  for (var i = a; i < b; i++) { cellPre[i] = run; run += cellN[i]; }
  if (lid == 255u) {
    // (in rows of up to 65535 workgroups: past four million candidates a single row would run out)
    let total = part[255];
    atomicStore(&fdraw[5], total);
    let groups = (total + 63u) / 64u;
    let gx = min(groups, 65535u);
    fdisp[0] = gx; fdisp[1] = select(0u, (groups + gx - 1u) / max(gx, 1u), gx > 0u); fdisp[2] = 1u;
  }
}

fn makeDrop(t: u32, out: ptr<function, Drop>) -> bool {
  let nc = min(atomicLoad(&fdraw[4]), MAXC);
  var lo = 0u; var hi = nc - 1u;
  while (lo < hi) { let m = (lo + hi + 1u) >> 1u; if (cellPre[m] <= t) { lo = m; } else { hi = m - 1u; } }
  let rec = cellRec[lo];
  let k = t - cellPre[lo];
  let c = u32(rec.w);
  let cell = bitcast<vec3u>(fu.base[c].xyz + rec.xyz) & vec3u(PMASK);
  let h = pcg4d(vec4u(cell, k * 8u + c));
  let u = vec4f(h >> vec4u(8u)) * (1.0 / 16777216.0);
  let rel = (vec3f(rec.xyz) + u.xyz) * CELL - fu.frac[c].xyz;
  let d = length(rel);
  if (d > fu.lod.y || d < 0.1) { return false; }
  // the share of the cell's drops drawn at this distance, and this one's part in it by its rank: it fades in and out
  // over a quarter of the share where the share changes with distance, so none pops as the camera moves
  let w = drawnShare(d);
  let K = fu.cls[c].w;
  let W = 1.0 + 0.25 * w * K * smoothstep(0.9 * fu.lod.x, 1.25 * fu.lod.x, d);
  let al = sat((w * K + 0.5 * W - (f32(k) + u.w)) / W);
  if (al <= 0.0) { return false; }
  // in view, or its streak is
  let vc = fu.cls[c].xyz;
  if (!inView(rel, length(vc - fu.cam.xyz) * fu.cam.w + 0.05)) { return false; }
  let p = view.camPos.xyz + rel;
  if (p.y < groundAt(p.xz).x || underRoof(p)) { return false; }
  // In a car's wake the air carries a drop as far as its inertia lets it: a drop relaxes to the air in about its
  // terminal velocity over g (0.4 s for a millimetre), and a car's wake passes a point in a fraction of that
  let v = vc + (airAt(p) - airU.wind.xyz) * fu.bin[c].z;
  if (inCarShadow(p, v)) { return false; }
  let h2 = rh(h.x ^ (h.w * 0x9E3779B9u));
  let L = fu.lod.z; let d0 = fu.bin[c].x; let d1 = fu.bin[c].y;
  let dmm = d0 - log(1.0 - (f32(h2 >> 8u) / 16777216.0) * (1.0 - exp(-L * (d1 - d0)))) / L;
  let g = al * inverseSqrt(w) * smoothstep(0.2, 0.5, d);
  *out = Drop(vec4f(p, dmm * 1e-3), vec4f(v, g), vec4f(rainLight(p, -rel / d), f32(rh(h2) >> 8u) / 16777216.0 * 6.2831853));
  return true;
}

var<workgroup> wgN: atomic<u32>;
var<workgroup> wgBase: u32;
@compute @workgroup_size(64) fn emitDrops(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) nw: vec3u, @builtin(local_invocation_index) lid: u32) {
  let t = (wg.y * nw.x + wg.x) * 64u + lid;
  var dr: Drop;
  var keep = false;
  if (t < atomicLoad(&fdraw[5])) { keep = makeDrop(t, &dr); }
  var slot = 0u;
  if (keep) { slot = atomicAdd(&wgN, 1u); }
  workgroupBarrier();
  if (lid == 0u) { wgBase = atomicAdd(&fdraw[1], atomicLoad(&wgN)); }
  workgroupBarrier();
  let i = wgBase + slot;
  if (keep && i < fu.misc.x) { drops[i] = dr; }
}

@compute @workgroup_size(1) fn clampDraw() { atomicStore(&fdraw[6], atomicLoad(&fdraw[1])); atomicMin(&fdraw[1], fu.misc.x); }`;

// ---- drawing ---------------------------------------------------------------------------------------------------
// The rain is drawn over the upscaled image (drawPost, at the display's resolution, after FSR and motion blur), as a
// camera's own exposure records it: a temporal upscaler fed the streaks would average them over its history, which
// leaves of rain's fine grain only its mean, and to keep them it would have to stop accumulating the scene behind
// every streak, and real rain covers every pixel. Under the legacy TAA it is drawn with the transparents (draw).
const DRAW = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_RAIN_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> ru: RainU;
@group(0) @binding(2) var<storage, read> drops: array<Drop>;
@group(0) @binding(3) var skyCube: texture_cube<f32>;
@group(0) @binding(4) var lin: sampler;
@group(0) @binding(5) var cockpitGlass: texture_2d<f32>;
@group(0) @binding(6) var sceneDepth: texture_depth_2d;
const WIN = ${TAU.toFixed(3)};
const A_MAX = ${A_MAX.toFixed(3)};
const EXT = ${EXT.toFixed(3)};   // the window drawn, either side of the streak's middle (shares of the streak)

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) @interpolate(flat) col: vec3f,
  @location(2) @interpolate(flat) c: vec4f,       // centre xyz, w the drop's radius (m)
  @location(3) @interpolate(flat) mv: vec4f,      // the streak (m, over the exposure), w the image's sigma (m)
  @location(4) @interpolate(flat) k: vec4f,       // x gain, y..z the window kept, w unused
  @location(5) @interpolate(flat) osc: vec4f,     // the drop's oscillation along the streak: x depth, y rad per share, z phase
}
struct FOut { @location(0) color: vec4f, @location(1) vel: vec4f, @location(2) mask: vec4f }

${WGSL_CABIN('ru')}

fn envL(dir: vec3f) -> vec3f { return textureSampleLevel(skyCube, lin, dir, 2.0).rgb; }
fn across(x: vec3f, d: vec3f) -> f32 { return length(x - d * dot(x, d)); }

// post: drawn over the upscaled image (no jitter, the display's pixels)
fn streak(vi: u32, ii: u32, post: bool) -> VOut {
  var o: VOut;
  let id = vi % 6u;
  let c = vec2f(select(-1.0, 1.0, id == 1u || id == 2u || id == 4u), select(-1.0, 1.0, id == 2u || id == 4u || id == 5u));
  let dr = drops[ii];
  let pc = dr.p.xyz;
  let rel = pc - view.camPos.xyz;
  let dist = length(rel);
  let toCam = -rel / max(dist, 1e-3);
  // The streak: the drop's path against the camera over its exposure (the shutter's share of the frame, sim.w). At
  // speed that is a line from the vanishing point, as long as the drop is near, and as faint as it is long (the
  // coverage below): at 250 km/h a drop's light is spread over ten times the length it falls through at rest.
  let D = (dr.v.xyz - ru.cam.xyz) * ru.sim.w;
  let len = max(length(D), 1e-5);
  let axis = D / len;
  // the window drawn, cut where it enters the cabin or passes the near plane
  let a0 = pc - axis * (EXT * len);
  let span = 2.0 * EXT * len;
  var keep = outsideCabin(a0, a0 + axis * span);
  let za = dot(a0 - view.camPos.xyz, view.camFwd.xyz);
  let zb = za + dot(axis, view.camFwd.xyz) * span;
  let zn = select(0.35, 0.75, ru.cabLo.w > 0.5);
  if (za < zn) { keep.x = max(keep.x, select(2.0, (zn - za) / (zb - za), zb > zn)); }
  else if (zb < zn) { keep.y = min(keep.y, (zn - za) / (zb - za)); }
  if (keep.y <= keep.x || dr.p.w <= 0.0) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  // The drop's image: its disc, the pixel's footprint and the eye's blur circle (its pupil, fall.w, is as wide as
  // the light it has adapted to opens it: 3 mm on an overcast day, 7 at night), as one Gaussian (sigma, m at the drop)
  let r = 0.5 * dr.p.w;
  let px = dist * view.misc.y * 2.0 / select(view.size.y, view.outSize.y, post);
  let z = max(dot(rel, view.camFwd.xyz), zn);
  let coc = ru.fall.w * abs(1.0 - z / max(ru.cam.w, 0.5));
  let sg = sqrt(0.2 * r * r + 0.18 * coc * coc + 0.3 * px * px);
  // Its share of the pixel at the middle of its streak, at most (fs): a drop that darkens or lightens no pixel by
  // more than a few hundredths of a per cent is not drawn (thousands of them over each other would still show)
  let dAcross = across(D, toCam);
  let peak = 0.5 * r * r / (sg * sg) / sqrt(1.0 + dAcross * dAcross * WIN * WIN / (sg * sg));
  let g = dr.v.w;
  if (peak * g < 3e-4) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  let pm = a0 + axis * (span * 0.5 * (keep.x + keep.y));
  let hl = 0.5 * span * (keep.y - keep.x) + 2.5 * sg;
  let side = normalize(cross(axis, toCam) + vec3f(1e-5, 0.0, 0.0));
  let wp = pm + axis * (c.y * hl) + side * (c.x * 3.0 * sg);
  if (post) { o.pos = view.viewProjNJ * vec4f(wp, 1.0); } else { o.pos = view.viewProj * vec4f(wp, 1.0); }
  o.wp = wp;
  o.col = dr.c.rgb;
  o.c = vec4f(pc, r);
  o.mv = vec4f(D, sg);
  o.k = vec4f(g, (keep.x - 0.5) * 2.0 * EXT, (keep.y - 0.5) * 2.0 * EXT, 0.0);
  // A falling drop rings at its lowest mode (Rayleigh: w^2 = 8 sigma / (rho r^3), 120 Hz for 2 mm across), and the
  // light it sends the camera swings with its shape along the streak (Garg & Nayar 2006). Under a millimetre across a
  // drop is all but round and its ringing dies within a few cycles (in r^2 / 5 nu); over two the eddies it sheds keep
  // its axis ratio swinging by a few per cent (Beard & Kubesh 1991), each drop by its own amount. (Drawn alike, the
  // beads of the hundred streaks over each pixel at speed would add up to a ripple across the sky.)
  let w = sqrt(8.0 * 0.0728 / (1000.0 * r * r * r));
  let ring = fract(dr.c.w * 651.9);
  o.osc = vec4f(0.1 * smoothstep(0.5e-3, 1.25e-3, r) * ring * ring, w * ru.sim.w, dr.c.w, 0.0);
  return o;
}
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut { return streak(vi, ii, false); }
@vertex fn vsPost(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut { return streak(vi, ii, true); }

// The streak's colour and coverage at this pixel (premultiplied), the scene's pixel at render resolution being sp
fn shade(in: VOut, sp: vec2f) -> vec4f {
  // Pixel-exact closed-cockpit glazing barrier: ZERO raindrops can ever leak inside any curved canopy!
  let gDim = vec2i(textureDimensions(cockpitGlass));
  if (gDim.x > 1) {
    let gm = textureLoad(cockpitGlass, clamp(vec2i(sp), vec2i(0), gDim - 1), 0);
    let fragZ = dot(in.wp - view.camPos.xyz, view.camFwd.xyz);
    if (gm.a > 0.5 && fragZ < gm.b + 0.05) { return vec4f(0.0); }
  }
  let ray = normalize(in.wp - view.camPos.xyz);
  // The drop's image is a Gaussian of sigma sg about its centre, which moves along D over the exposure (t, in shares
  // of the streak, weighted by a Gaussian of WIN): what this pixel's ray records is the integral over t of the image at
  // the ray's distance from the moving centre, |q0 + t qD|, closed form for the two Gaussians. Its share of the pixel
  // is the drop's disc over the image's 2 pi sg^2, times that.
  let sg = in.mv.w;
  let is2 = 1.0 / (sg * sg);
  let co = in.c.xyz - view.camPos.xyz;
  let q0 = co - ray * dot(co, ray);
  let qD = in.mv.xyz - ray * dot(in.mv.xyz, ray);
  let P = dot(qD, qD) * is2 + 1.0 / (WIN * WIN);
  let Bh = dot(q0, qD) * is2;
  let fmin = dot(q0, q0) * is2 - Bh * Bh / P;
  let mu = -Bh / P;
  var J = exp(-0.5 * fmin) / (WIN * sqrt(P));
  J *= smoothstep(in.k.y - 0.03, in.k.y + 0.06, mu) * (1.0 - smoothstep(in.k.z - 0.06, in.k.z + 0.03, mu));
  J *= 1.0 + in.osc.x * cos(in.osc.y * mu + in.osc.z);
  let cov = 0.5 * in.c.w * in.c.w * is2 * J;
  // Near the camera each drawn drop is a real drop (k.x 1); further off it stands for the many left out, so its
  // coverage is scaled up, softly capped: where it would cover the pixel it stays translucent, as the rain it stands
  // for is spread across many pixels
  let a = A_MAX * (1.0 - exp(-cov * in.k.x / A_MAX));
  if (a < 2e-5) { return vec4f(0.0); }
  // A drop is a wide-angle lens: it shows the scene over most of the sphere behind and around it, the bright sky
  // above it included (Garg & Nayar 2004), so it reads lighter than the trees behind it and darker than the sky
  let L = 0.85 * (0.6 * envL(vec3f(0.0, 1.0, 0.0)) + 0.4 * envL(ray)) + in.col;
  return vec4f(hdr3(L * (a * view.preExp.x)), a);
}

@fragment fn fs(in: VOut) -> FOut {
  var o: FOut;
  let s = shade(in, in.pos.xy);
  if (s.a <= 0.0) { discard; }
  o.color = s;
  o.vel = vec4f(0.0);
  // (under the legacy TAA: no motion vectors of their own, so the streaks are reactive in proportion to their contrast)
  o.mask = vec4f(sat(s.a * 25.0), sat(s.a * 25.0), 0.0, 0.0);
  return o;
}
// Over the upscaled image: hidden where the scene (at render resolution) lies in front of the streak
@fragment fn fsPost(in: VOut) -> @location(0) vec4f {
  let sp = in.pos.xy * view.size.xy * view.outSize.zw;
  let dDim = vec2i(textureDimensions(sceneDepth));
  let dz = textureLoad(sceneDepth, clamp(vec2i(sp), vec2i(0), dDim - 1), 0);
  let fragZ = dot(in.wp - view.camPos.xyz, view.camFwd.xyz);
  if (dz > 0.0 && fragZ > view.camRight.w / dz) { discard; }
  let s = shade(in, sp);
  if (s.a <= 0.0) { discard; }
  return s;
}`;

class Rain {
  constructor() {
    this.amount = 0;              // how much of the rain falls (0..1): its drops' density with the rate's
    this.rate = 10;               // rainfall (mm/h): the drops' number and sizes (Marshall-Palmer)
    this.cabin = new Float32Array(24);
    this.u = new Float32Array(40);
    this.frame = 0;
    this.reset = true;
    this._cap = TIER_DROPS.high;
    // each class's frame: where it has moved to (m, modulo the field's period), in doubles
    this._off = new Float64Array(NCLS * 3);
    this._fu = new ArrayBuffer(16 * (4 + 5 * NCLS));
    this._ff = new Float32Array(this._fu);
    this._fi = new Int32Array(this._fu);
    this._vt = new Float64Array(NCLS);
    this.drawn = 0;               // drops drawn last frame, as planned (developer readout)
    this.dFull = 0;
    // The share of the view's volume that holds drops (the rest is under the road, under roofs and in cars' rain
    // shadows: about half, looking level from a car), as read back from the field a frame or two late
    this.fill = 0.6;
    this._rb = [];
  }

  setQuality(q) { this._cap = TIER_DROPS[q] ?? TIER_DROPS.high; }

  async init() {
    const module = shader('rain', DRAW);
    // Disable velocity writes (target 1 writeMask: 0) so falling rain streaks NEVER disturb background surface motion vectors!
    const rainTargets = transparentTargets();
    rainTargets[1] = { ...rainTargets[1], writeMask: 0 };
    const names = ['fieldReset', 'cells', 'scan', 'emitDrops', 'clampDraw'];
    const [draw, post, sim, ...fp] = await Promise.all([renderPipeline({
      label: 'rain', layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: rainTargets },
      primitive: { topology: 'triangle-list' },
      depthStencil: DEPTH_READ,
    }), renderPipeline({
      label: 'rain-post', layout: 'auto',
      vertex: { module, entryPoint: 'vsPost' },
      fragment: { module, entryPoint: 'fsPost', targets: [rainTargets[0]] },
      primitive: { topology: 'triangle-list' },
    }), computePassPipeline('rain-sim', SIM, 'sim'), ...names.map((n) => computePassPipeline('rain-' + n, FIELD, n))]);
    this.pipeline = draw; this.postPipe = post; this.simPipe = sim;
    this.fp = Object.fromEntries(names.map((n, i) => [n, fp[i]]));
    this.ubo = uniformBuffer('rain-u', this.u.byteLength);
    this.fubo = uniformBuffer('rain-field-u', this._fu.byteLength);
    this.drops = buffer('rain-splash-drops', SPLASH_DROPS * 48, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.fdraw = buffer('rain-field-draw', 32, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
    gpu.device.queue.writeBuffer(this.fdraw, 0, new Uint32Array([6, 0, 0, 0, 0, 0, 0, 0]));
    this.fdisp = buffer('rain-field-dispatch', 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST);
    this.cellRec = buffer('rain-field-cells', MAX_CELLS * 16, GPUBufferUsage.STORAGE);
    this.cellN = buffer('rain-field-cell-n', MAX_CELLS * 4, GPUBufferUsage.STORAGE);
    this.cellPre = buffer('rain-field-cell-first', MAX_CELLS * 4, GPUBufferUsage.STORAGE);
  }

  _focus(r) {
    const C = r._cars(), w = r.main.world, i = C ? C.cabinCar ?? -1 : -1;
    if (!w || i < 0 || i >= C.count) return ONBOARD_FOCUS;
    const b = C.body, o = i * (b.length / C.count), dx = b[o + 3] - w[12], dy = b[o + 7] + 0.5 - w[13], dz = b[o + 11] - w[14];
    if (dx * dx + dy * dy + dz * dz < 2.5 * 2.5) return ONBOARD_FOCUS;
    return Math.max(1, -(dx * w[8] + dy * w[9] + dz * w[10]));
  }

  bindSim(r, fx) {
    this.simGroup = entryBindGroup(this.simPipe, SIM, 'sim', [
      r.main.ubo, this.ubo, { buffer: this.drops }, fx.air.ubo, fx.air.groundView,
      r.textures.rainOccView, null, null, null, { buffer: fx.queue }, { buffer: fx.ctl },
    ], 'rain-sim');
  }

  // The classes' terminal velocities at this rain (the number-weighted mean diameter of each class's drops)
  _classes() {
    const L = mpSlope(this.rate), vt = this._vt;
    for (let c = 0; c < NCLS; c++) {
      const d0 = BINS[c], dd = BINS[c + 1] - d0, e = Math.exp(-L * dd);
      vt[c] = vTerminal(d0 + 1 / L - dd * e / (1 - e));
    }
    return L;
  }

  // The drawing's part of the uniforms, every frame: the camera's velocity, focus, exposure and pupil, and its cabin.
  // (The sim's part, simulate, stays as it set it: the last write of a frame is what all of the frame's passes read.)
  _upload(r, fx) {
    const u = this.u, cv = fx.camVel;
    u[3] = pupilOf(r);
    u[4] = cv[0]; u[5] = cv[1]; u[6] = cv[2]; u[7] = this._focus(r);
    u.set(this.cabin, 8);
    u[35] = this._T = exposureOf(r);
    gpu.device.queue.writeBuffer(this.ubo, 0, u);
  }

  simulate(pass, r, dt, fx) {
    if (r.resetHistory) this.reset = true;              // (a camera cut: seed the splash box around the new view at once)
    // each class's frame moves with the wind and falls at the class's speed
    if (dt > 0) {
      this._classes();
      const o = this._off, w = fx.wind, P = PERIOD * CELL;
      for (let c = 0; c < NCLS; c++) {
        o[c * 3] = (o[c * 3] + w[0] * dt) % P;
        o[c * 3 + 1] = (o[c * 3 + 1] + (w[1] - this._vt[c]) * dt) % P;
        o[c * 3 + 2] = (o[c * 3 + 2] + w[2] * dt) % P;
      }
    }
    if (!this.simGroup || (dt <= 0 && !this.reset && this.simulated)) return;
    const u = this.u, n = Math.ceil(SPLASH_DROPS * this.amount);
    u[0] = mpSlope(this.rate); u[1] = fx.film; u[2] = this.reset ? 1 : 0;
    u[32] = dt; u[33] = ++this.frame; u[34] = n;
    this._upload(r, fx);
    if (n <= 0) return;
    pass.setPipeline(this.simPipe); pass.setBindGroup(0, this.simGroup);
    pass.dispatchWorkgroups(Math.ceil(n / 64));
    this.reset = false;
    this.simulated = true;
  }

  _fieldBuffers(r, fx) {
    const cap = this._cap, Li = r.lights, air = fx.air;
    if (this._fieldCap !== cap) {
      this.fieldDrops?.destroy();
      this.fieldDrops = buffer('rain-field-drops', cap * 48, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);   // (copy source: developer read-backs)
      this._fieldCap = cap;
      this._fg = null; this.group = null;
    }
    const key = [r.main.ubo, air.ubo, air.groundView, r.textures.rainOccView, Li.ubo, Li.staticBuf, Li.cellBuf, this.fieldDrops];
    if (this._fg && this._fgKey.every((x, i) => x === key[i])) return;
    const res = [r.main.ubo, this.fubo, { buffer: this.fieldDrops }, { buffer: this.fdraw }, { buffer: this.cellRec }, { buffer: this.cellN },
      { buffer: this.cellPre }, { buffer: this.fdisp }, air.ubo, air.groundView, r.textures.rainOccView, Li.ubo, Li.staticBuf, Li.cellBuf];
    this._fg = Object.fromEntries(Object.keys(this.fp).map((n) => [n, entryBindGroup(this.fp[n], FIELD, n, res, 'rain-' + n)]));
    this._fgKey = key;
  }

  // The drops in view this frame (FIELD), before the transparent pass
  field(enc, r, fx) {
    this.drawn = 0;
    const w = r.main.world;
    if (this.amount <= 0.01 || !this.fp || !w || !fx?.air?.ubo) return;
    this._fieldBuffers(r, fx);
    const L = this._classes(), f = this._ff, i32 = this._fi, cap = this._cap, vt = this._vt;
    const tY = Math.tan(r.fovY / 2), tX = tY * r.width / r.height;
    // drops per cell of each class, and all of them per cubic metre
    let rho = 0;
    const V = CELL * CELL * CELL, base = 16;
    for (let c = 0; c < NCLS; c++) {
      const K = 8000 / L * (Math.exp(-L * BINS[c]) - Math.exp(-L * BINS[c + 1])) * V * this.amount;
      rho += K / V;
      const q = base + c * 4;
      f[q] = fx.wind[0]; f[q + 1] = fx.wind[1] - vt[c]; f[q + 2] = fx.wind[2]; f[q + 3] = K;
      const b = base + (NCLS + c) * 4;
      f[b] = BINS[c]; f[b + 1] = BINS[c + 1]; f[b + 2] = 1 - Math.exp(-0.15 * 9.81 / vt[c]); f[b + 3] = 0;
    }
    // d_full: the drops in view, (4 tx ty) (d_full^3 / 3 + d_full^3 (1 - d_full / D_MAX)) rho times the share of the view
    // that holds them, at three quarters of the tier's
    const want = 0.75 * cap / (4 * tX * tY * rho * this.fill);
    let lo = 0.5, hi = 20;
    for (let k = 0; k < 30; k++) { const m = 0.5 * (lo + hi); if (m ** 3 * (1 / 3 + 1 - m / D_MAX) > want) hi = m; else lo = m; }
    const dFull = this.dFull = lo;
    const cv = fx.camVel, sp = Math.hypot(cv[0], cv[1], cv[2]);
    this._upload(r, fx);
    const T = this._T, margin = Math.min(1.5, EXT * T * (sp + 9)) + 0.05;
    f[0] = dFull; f[1] = D_MAX; f[2] = L; f[3] = margin;
    f[4] = cv[0]; f[5] = cv[1]; f[6] = cv[2]; f[7] = EXT * T;
    // The view's bounding box (from the eye, m): its far corners, and the furthest reach along any axis it looks down
    const R = [w[0], w[1], w[2]], U = [w[4], w[5], w[6]], F = [-w[8], -w[9], -w[10]];
    const mn = [0, 0, 0], mx = [0, 0, 0];
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
      const d = [0, 1, 2].map((a) => F[a] + sx * tX * R[a] + sy * tY * U[a]), l = Math.hypot(d[0], d[1], d[2]);
      for (let a = 0; a < 3; a++) { const x = d[a] / l * D_MAX; mn[a] = Math.min(mn[a], x); mx[a] = Math.max(mx[a], x); }
    }
    for (let a = 0; a < 3; a++) {
      for (const s of [-1, 1]) {
        const z = s * F[a], x = Math.abs(R[a]), y = Math.abs(U[a]);
        if (z > 0 && x <= tX * z && y <= tY * z) { if (s > 0) mx[a] = D_MAX; else mn[a] = -D_MAX; }
      }
      mn[a] = Math.max(mn[a], -D_MAX) - margin; mx[a] = Math.min(mx[a], D_MAX) + margin;
    }
    // each class's frame: the camera's cell in it, its place in that cell, and the candidate cells around it
    const P = PERIOD * CELL, dims = [1, 1, 1];
    for (let c = 0; c < NCLS; c++) {
      const bq = base + (2 * NCLS + c) * 4, fq = base + (3 * NCLS + c) * 4, mq = base + (4 * NCLS + c) * 4;
      for (let a = 0; a < 3; a++) {
        let x = (w[12 + a] - this._off[c * 3 + a]) % P;
        if (x < 0) x += P;
        const cell = Math.floor(x / CELL), fr = x - cell * CELL;
        i32[bq + a] = cell % PERIOD; f[fq + a] = fr;
        const d0 = Math.floor((mn[a] + fr) / CELL), d1 = Math.floor((mx[a] + fr) / CELL);
        i32[mq + a] = d0; dims[a] = Math.max(dims[a], d1 - d0 + 1);
      }
      i32[bq + 3] = 0; f[fq + 3] = 0; i32[mq + 3] = 0;
    }
    const per = dims[0] * dims[1] * dims[2];
    i32[8] = dims[0]; i32[9] = dims[1]; i32[10] = dims[2]; i32[11] = per;
    i32[12] = cap; i32[13] = 0; i32[14] = 0; i32[15] = 0;
    gpu.device.queue.writeBuffer(this.fubo, 0, this._fu);
    const planned = 4 * tX * tY * rho * dFull ** 3 * (1 / 3 + 1 - dFull / D_MAX);
    this.drawn = Math.min(cap, Math.round(planned * this.fill));
    const c = enc.beginComputePass({ label: 'rain-field' }), g = this._fg, p = this.fp;
    const go = (n, x) => { c.setPipeline(p[n]); c.setBindGroup(0, g[n]); c.dispatchWorkgroups(x); };
    go('fieldReset', 1);
    go('cells', Math.ceil(per * NCLS / 64));
    go('scan', 1);
    c.setPipeline(p.emitDrops); c.setBindGroup(0, g.emitDrops); c.dispatchWorkgroupsIndirect(this.fdisp, 0);
    go('clampDraw', 1);
    c.end();
    this._readBack(enc, planned);
  }

  // How many drops the view held (fdraw[6], before the cap) against the plan: the fill, a frame or two late
  _readBack(enc, planned) {
    let b = this._rb.find((x) => x.free);
    if (!b) {
      if (this._rb.length >= 3) return;
      b = { buf: buffer('rain-field-count', 16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ), free: true };
      this._rb.push(b);
    }
    b.free = false;
    enc.copyBufferToBuffer(this.fdraw, 16, b.buf, 0, 16);
    queueMicrotask(() => gpu.device.queue.onSubmittedWorkDone().then(() => b.buf.mapAsync(GPUMapMode.READ)).then(() => {
      const n = new Uint32Array(b.buf.getMappedRange(0, 16))[2];
      b.buf.unmap();
      // (gently: the count comes back two or three frames late, and a quicker loop swings d_full to and fro)
      if (planned > 1000) this.fill += (Math.min(1, Math.max(0.2, n / planned)) - this.fill) * 0.2;
      b.free = true;
    }).catch(() => { b.free = true; }));
  }

  _drawGroup(r, post) {
    const glass = r.post.glass.glassMetaView, sky = r.atmo.cubeView, k = post ? 'gPost' : 'gMain';
    const key = [r.main.ubo, sky, glass, this.fieldDrops, post ? r.depthView : null];
    const e = this[k];
    if (e && e.key.every((x, i) => x === key[i])) return e.group;
    const res = [r.main.ubo, this.ubo, { buffer: this.fieldDrops }, sky, sampler('linear'), glass];
    if (post) res.push(r.depthView);
    this[k] = { key, group: bindGroup(post ? this.postPipe : this.pipeline, 0, res, post ? 'rain-post' : 'rain') };
    return this[k].group;
  }

  // With the transparents: only under the legacy TAA (see DRAW)
  draw(pass, r) {
    if (this.amount <= 0.01) { this.reset = true; return; }
    if (!this.fieldDrops || !this.drawn || r.post.aa === 'fsr') return;
    pass.setPipeline(this.pipeline); pass.setBindGroup(0, this._drawGroup(r, false));
    pass.drawIndirect(this.fdraw, 0);
  }

  // Over the upscaled image (post.js run: target, the display-resolution radiance after FSR and motion blur)
  drawPost(enc, target, r) {
    if (this.amount <= 0.01 || !this.fieldDrops || !this.drawn || !this.postPipe) return;
    const pass = enc.beginRenderPass({ label: 'rain-post', colorAttachments: [{ view: target, loadOp: 'load', storeOp: 'store' }] });
    pass.setPipeline(this.postPipe); pass.setBindGroup(0, this._drawGroup(r, true));
    pass.drawIndirect(this.fdraw, 0);
    pass.end();
  }
}

export { Rain };
