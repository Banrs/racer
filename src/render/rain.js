// Falling rain at the rain's own drop density. Real rain of 20 mm/h holds about 1200 drops of half a millimetre and
// more in every cubic metre, and the eye sees only those in front of it: so the drops are not simulated in a box
// around the camera (which spent eight in ten on air nobody looks at, and drew a tenth of the rain) but generated
// afresh every frame where the camera looks, from a field that is fixed to the falling rain:
//  - the drops are sorted by size into six classes, each falling at its own terminal velocity (Gunn & Kinzer) and
//    drifting with the wind, and each class's drops are fixed points in a frame that moves so;
//  - that frame is cut into 2 m cells, and a cell holds as many drops as the Marshall-Palmer spectrum puts in 8 m^3
//    of the class, each where a hash of the cell and its index puts it. So a drop is the same drop from frame to
//    frame, falls smoothly, and exists wherever the camera turns, with nothing to spawn, wrap or pop;
//  - in dense rain, sample the small diameter classes before emitting candidates and carry their optical
//    weight with each streak. Out to d_full keep the complete sampled population. Beyond, use a
//    share falling as (d_full / d)^4, each standing for the rest (gain: the streaks keep the rain's contrast, the mean
//    they leave out is the rain's veil, which the haze holds, main.js applySky);
//  - a drop under a roof, under the ground or in the rain shadow a car has swept clear behind it is not drawn, and
//    one in a car's wake is carried by the air as far as its inertia lets it.
// Each drop is drawn as the eye records it: its image (a disc millimetres across, blurred by the pixel and the eye's
// focus) swept along its path over the eye's integration time, a soft streak that fades in and out at its ends and
// across its width (see fs), not a lit rod. A small simulated set of drops (sim) lands on the road and the cars and
// splashes there.
import { gpu, shader, renderPipeline, uniformBuffer, storageBuffer, buffer, entryBindGroup, sampler, computePassPipeline } from '../gpu/device.js';
import { V, WGSL_VIEW, WGSL_COMMON, transparentTargets, DEPTH_READ, RAIN_HIT_BYTES, WGSL_RAIN_HITS, RAIN_TOP, RAIN_RANGE } from './common.js';
import { mpSlope, vTerminal, pupilOf } from './rainPhysics.js';
import { WGSL_PROJECTOR } from './headlights.js';
import { WGSL_SHADOW_U, WGSL_SHADOW_TAP } from './shadows.js';
import { WGSL_CLOUD_U, WGSL_CLOUD_SHADOW } from './clouds.js';
import { WGSL_LIGHTS_CORE } from './lights.js';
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
// Capacity per tier, in 64-byte streak records.
const TIER_DROPS = { low: 150000, medium: 400000, high: 800000, ultra: 1500000 };
// The window over the exposure (a Gaussian of this standard deviation, in shares of the streak: the streak fades in
// and out), and the share of it drawn either side of the middle. The exposure is the game camera's: its shutter's
// share of the frame (renderer.shutter, half), as every other moving thing in the image is blurred by it.
const TAU = 0.25, EXT = 2.6 * TAU;
const exposureOf = (r) => Math.min(1 / 60, Math.max(1 / 480, (r.shutter ?? 0.5) * (Number.isFinite(r.dt) && r.dt > 0 ? r.dt : 1 / 60)));
// Integrate the near population and the 1/r^4 tail over the view's solid angle.
// Pad the four sides for the shutter sweep. A cut from road to sky must not overflow
// the buffer and remove the last size classes while waiting for a readback.
function rainBudget(tx, ty, rho, pad, cap) {
  const omega = 4 * Math.atan(tx * ty / Math.sqrt(1 + tx * tx + ty * ty));
  const perimeter = 4 * (Math.atan(tx / Math.hypot(1, ty)) + Math.atan(ty / Math.hypot(1, tx)));
  const count = (r) => {
    const t = r / D_MAX;
    const cone = omega * r ** 3 * (4 / 3 - t);
    const sides = perimeter * pad * r ** 2 * (1 - 0.5 * t * t);
    const corners = 2 * Math.PI * pad ** 2 * (r * (4 - t ** 3) / 3 + pad);
    return rho * (cone + sides + corners);
  };
  // The fade window retains up to an eighth of the population plus half a
  // record per class per cell at the boundary. Allow for both on the smaller tiers.
  const cells = NCLS * (omega * D_MAX ** 3 / 3 + perimeter * pad * D_MAX ** 2 / 2) / CELL ** 3;
  const available = (0.97 * cap - 0.5 * cells) / 1.125;
  let lo = 0.5, hi = D_MAX / 2;
  for (let i = 0; i < 18; i++) {
    const r = (lo + hi) * 0.5;
    if (count(r) > available) hi = r;
    else lo = r;
  }
  return { radius: lo, planned: Math.round(count(lo)) };
}

// A drawn drop's coverage, softly capped (see fs)
const A_MAX = 0.3;
// Sample optically faint streaks only in dense rain. Daylight shows more
// contrast against the sky. Leave sparse drizzle and distinct drops alone.
function streakBudget(rate, sunSin, ultra) {
  const day = Math.min(1, Math.max(0, (sunSin + 0.12) / 0.24));
  const wet = Math.min(1, Math.max(0, (rate - 2) / 16));
  return 0.0003 + wet * (0.0072 - 0.0035 * day) * (ultra ? 0.6 : 1);
}

// Nearly all of the *count* of a downpour is in its smallest classes.
// Consolidate their subpixel contributions before cell dispatch. This
// changes neither the diameter spectrum of splash impacts nor the drop
// positions. Sparse rain and the largest, individually visible drops stay
// fully sampled. Avoid a sudden population change as the shower begins.
const DENSE_SHARE = [0.17, 0.31, 0.57, 0.86, 1, 1];
function classShare(bin, rate, cap) {
  const t = Math.min(1, Math.max(0, (rate - 1.5) / 7.5));
  const dense = t * t * (3 - 2 * t);
  return 1 - (1 - DENSE_SHARE[bin]) * dense * (cap === TIER_DROPS.ultra ? 0.62 : 1);
}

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
@group(0) @binding(6) var<storage, read_write> hits: array<atomic<u32>>;
${WGSL_RAIN_HITS}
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
  // Keep the last ground collision alive while the slot's next raindrop
  // falls. Reset cuts and reactivated slots cannot seed the wrong road.
  var hit = dr.c;
  hit.z += dt;
  if (ru.fall.z > 0.5 || hit.z >= HIT_LIFE) { hit.w = 0.0; }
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
        splash(p, v, c.v.xyz, d, 1.0, c.u.xyz, 2e-4, fresh(i, 9u));
      } else if (p.y < gr.x) {
        // Interpolate the instant of crossing instead of splashing
        // where the end of the step would lie beneath the surface.
        let age = clamp((gr.x - p.y) / max(-v.y, 0.01), 0.0, dt);
        let xz = p.xz - v.xz * age;
        let contact = groundAt(xz);
        let impact = vec3f(xz.x, contact.x, xz.y);
        if (!underRoof(impact)) {
          splash(impact, v, vec3f(0.0), d, 1.0, vec3f(0.0, 1.0, 0.0), select(2e-4, ru.fall.y, contact.y < 1.5), fresh(i, 9u));
          if (contact.y < 1.5) {
            // Packet amplitude scales with sqrt(normal kinetic energy).
            let strength = clamp(pow(d * 1000.0, 1.5) * abs(v.y) * 0.098, 0.0, 1.0);
            hit = vec4f(xz, age, strength);
          }
        }
      }
    }
    d = mpDiameter(fresh(i, 10u));
    p = C + vec3f((rf(fresh(i, 11u)) * 2.0 - 1.0) * R, R * (1.0 - 0.05 * rf(fresh(i, 13u))), (rf(fresh(i, 12u)) * 2.0 - 1.0) * R);
    v = airAt(p) - vec3f(0.0, gunnKinzer(d * 1000.0), 0.0);
    born = true;
  }
  if (born && (p.y < groundAt(p.xz).x || underRoof(p))) { p.y = C.y + R; }
  if (hit.w > 0.0 && distance(hit.xy, view.camPos.xz) < 14.0) {
    // 9+9 bits for subcell position (0.49 mm), 8 for age, 6 for
    // strength. Prefer the most energetic event if the cell was hit twice.
    let unit = hit.xy * 4.0;
    let sub = vec2u(fract(unit) * 512.0);
    let ageBits = u32(round(hit.z * 255.0 / HIT_LIFE));
    let energy = u32(round(hit.w * 63.0));
    let key = sub.x | (sub.y << 9u) | (ageBits << 18u) | (energy << 26u);
    if (energy > 0u) { atomicMax(&hits[hitIndex(vec2i(floor(unit)))], key); }
  }
  drops[i] = Drop(vec4f(p, d), vec4f(v, select(0.0, 1.0, born)), hit);
}`;

// ---- the field: the drops in view, generated each frame ------------------------------------------------------------
const WGSL_FIELD_U = /* wgsl */`
struct FieldU {
  lod: vec4f,      // x d_full (m), y furthest drop (m), z Marshall-Palmer slope (1/mm), w cull margin (m)
  cam: vec4f,      // xyz camera velocity (m/s), w peak opacity above which every streak is drawn
  dims: vec4u,     // candidate cells per class: across x, y, z, and their count
  capacity: u32, time: f32, post: u32, occlusion: u32, // simulation clock stops with the cars
  cls: array<vec4f, ${NCLS}>,   // per class: xyz its frame's velocity (wind and fall, m/s), w drops per cell
  bin: array<vec4f, ${NCLS}>,   // xy diameters (mm), z wake response, w shutter margin (m)
  base: array<vec4i, ${NCLS}>,  // the camera's cell in the class's frame (modulo the period)
  frac: array<vec4f, ${NCLS}>,  // xyz camera position in the cell (m), w inverse sampling probability
  dmin: array<vec4i, ${NCLS}>,  // the first candidate cell, relative to the camera's
}
// Streak optical quantities are constant across the exposure. Keep one record per visible drop.
struct Streak {
  centre: vec4f,  // relative to the eye, alpha scale
  path: vec4f,    // motion during shutter, sigma (m)
  col: vec3f, window: u32, // direct radiance, clipped time interval
  osc: vec3f, widthEnergy: u32, // strength, frequency, phase, packed half-width and sample weight
}`;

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
  if (view.sunDir.w > 0.01 && cu.extra.z < 1.0) {
    let vis = cloudShadow(p) * shadowTap(p, vec3f(0.65, 0.0, 0.3)).x;
    sum += view.sunColor.rgb * (vis * 0.45 * dropPhase(dot(-view.sunDir.xyz, toCam)));
  }
  let cb = lampCell(p);
  var slots = cb.y;
  while (slots != 0u) {
    let k = countTrailingZeros(slots);
    slots &= slots - 1u;
    let id = cellLamp(cb.x, k);
    let lv = staticLampLevel(id);
    sum += lampOnDrop(staticLights[id], p, toCam) * lv;
  }
  var candidates = dynamicMask(p);
  while (candidates != 0u) {
    let i = i32(countTrailingZeros(candidates));
    candidates &= candidates - 1u;
    let l = lightU.dyn[i];
    let delta = l.pos.xyz - p;
    let e = movingIrradiance(i, l, delta, dot(delta, delta), 0.3);
    if (all(e <= vec3f(0.0))) { continue; }
    let lit = e * dropPhase(dot(-normalize(delta), toCam));
    if (i < i32(lightU.head2.w) && any(lit > vec3f(0.0))) {
      let source = lightU.dyn[i].pos.xyz;
      let veil = beamVeil(source, view.camPos.xyz, dot(normalize(p - source), toCam));
      let glare = max(lit.r, max(lit.g, lit.b)) * view.sunColor.w;
      sum += lit * (beamVisibility(i, p, vec3f(0.0), false) / (1.0 + veil * glare * 0.88));
    } else { sum += lit; }
  }
  return sum;
}`;

const FIELD = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_FIELD_U}
${WGSL_RAIN_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> fu: FieldU;
@group(0) @binding(2) var<storage, read_write> drops: array<Streak>;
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
@group(0) @binding(14) var beamDepth: texture_depth_2d_array;
@group(0) @binding(15) var shadowCmp: sampler_comparison;
${WGSL_SHADOW_U}
${WGSL_CLOUD_U}
@group(0) @binding(16) var<uniform> shadowU: ShadowU;
@group(0) @binding(17) var shadowTex: texture_depth_2d_array;
@group(0) @binding(18) var<uniform> cu: CloudU;
@group(0) @binding(19) var cloudShadowTex: texture_2d<f32>;
@group(0) @binding(20) var lin: sampler;
@group(0) @binding(21) var<uniform> ru: RainU;
@group(0) @binding(22) var farDepth: texture_2d<f32>;
@group(0) @binding(23) var skyCube: texture_cube<f32>;
${WGSL_CABIN('ru')}
const WIN = ${TAU.toFixed(3)};
const SKYR = ${2 * MAX_CELLS + 2}u;
const SKYI = ${2 * MAX_CELLS + 5}u;
const SKYD = ${2 * MAX_CELLS + 7}u;
const SKYG = ${2 * MAX_CELLS + 13}u;
const A_MAX = ${A_MAX.toFixed(3)};
const EXT = ${EXT.toFixed(3)};   // the window drawn, either side of the streak's middle (shares of the streak)

fn across(x: vec3f, d: vec3f) -> f32 { return length(x - d * dot(x, d)); }


${WGSL_SHADOW_TAP}
${WGSL_CLOUD_SHADOW}
${WGSL_LIGHTS_CORE}
${WGSL_PROJECTOR}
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
  return z > -r && (x - tx * z) * bitcast<f32>(cellPre[SKYI]) < r && (y - ty * z) * bitcast<f32>(cellPre[SKYI + 1u]) < r;
}
// The share of the rain drawn at distance d: all of it out to d_full
fn drawnShare(d: f32) -> f32 { let q = fu.lod.x / max(d, 1e-3); return min(1.0, q * q * q * q); }
// Whether a drop at p moving at v has come through a car: its path back over the last two seconds, in the car's frame,
// crosses its hull or canopy. Behind a car at speed that is a wedge of clear air, sloping from its roof to the road over
// its speed over the drops' fall (14 m behind a car a metre tall at 250 km/h), which the rain has yet to refill.
fn inCarShadow(p: vec3f, v: vec3f, mask: u32) -> bool {
  var candidates = mask;
  while (candidates != 0u) {
    let k = countTrailingZeros(candidates);
    candidates &= candidates - 1u;
    let c = airU.cars[k];
    let d = p - c.p.xyz;
    let d2 = dot(d, d);
    if (d2 > 900.0) { continue; }
    // Before transforming and dividing, can the relative trajectory even
    // reach the sphere enclosing the car? Retain tangencies and inside hits.
    let vr = c.v.xyz - v;
    let b0 = dot(d, vr);
    let outside = d2 - c.b.y;
    if (outside > 0.0 && (b0 >= 0.0 || b0 * b0 < outside * dot(vr, vr))) { continue; }
    let l = vec3f(dot(d, c.r.xyz), dot(d, c.u.xyz), -dot(d, c.f.xyz));
    var b = vec3f(dot(vr, c.r.xyz), dot(vr, c.u.xyz), -dot(vr, c.f.xyz));
    b = select(b, vec3f(1e-6), abs(b) < vec3f(1e-6));
    let t0 = (vec3f(-c.b.x, 0.05, -c.v.w) - l) / b;
    let t1 = (vec3f(c.b.x, c.u.w, c.r.w) - l) / b;
    let tn = min(t0, t1); let tf = max(t0, t1);
    let tIn = max(max(tn.x, tn.y), max(tn.z, 0.0));
    let tOut = min(min(tf.x, tf.y), min(tf.z, 2.0));
    if (tIn <= tOut && rainHitsCar(c, l + b * tIn, b, tOut - tIn)) { return true; }
  }
  return false;
}

@compute @workgroup_size(1) fn fieldReset() {
  atomicStore(&fdraw[0], 4u); atomicStore(&fdraw[1], 0u); atomicStore(&fdraw[2], 0u); atomicStore(&fdraw[3], 0u);
  atomicStore(&fdraw[4], 0u); atomicStore(&fdraw[5], 0u);
  // The zenith term of every streak's ambient sky is the same. Sample it once
  // here instead of at all four vertices of every streak.
  // Lightning (View.prevDt.z, the illuminance of the cloud it lights) is in no cube, so its dome is added here.
  let up = 0.6 * textureSampleLevel(skyCube, lin, vec3f(0.0, 1.0, 0.0), 2.0).rgb + vec3f(0.86, 0.92, 1.0) * (view.prevDt.z / PI);
  cellPre[SKYR] = bitcast<u32>(up.r);
  cellPre[SKYR + 1u] = bitcast<u32>(up.g);
  cellPre[SKYR + 2u] = bitcast<u32>(up.b);
  // Frame-constant view and per-class terms, shared by every candidate.
  cellPre[SKYI] = bitcast<u32>(inverseSqrt(1.0 + view.misc.x * view.misc.x));
  cellPre[SKYI + 1u] = bitcast<u32>(inverseSqrt(1.0 + view.misc.y * view.misc.y));
  let L = fu.lod.z;
  for (var c = 0u; c < NCLS; c++) {
    cellPre[SKYD + c] = bitcast<u32>(exp(-L * (fu.bin[c].y - fu.bin[c].x)));
    let dg = vec2f(0.153, 0.215) * (1.26 - 0.506 * smoothstep(0.5, 3.2, fu.bin[c].x));
    cellPre[SKYG + 2u * c] = bitcast<u32>(dg.x);
    cellPre[SKYG + 2u * c + 1u] = bitcast<u32>(dg.y);
  }
}

// A cell's drops share two conservative candidate lists, never the sampled
// velocity or the occlusion result. The largest gust displacement is bounded by
// hypot(.215 * 1.26, .193) < .34 m. Include world-coordinate rounding too.
fn carCandidates(p: vec3f) -> vec2u {
  var wakes = 0u;
  var shadows = 0u;
  // A drop lies in the +/-CELL/2 cube about the cell centre plus at most 0.4 m of
  // gust/pulse displacement and world-coordinate rounding. Project the cube's
  // exact support onto each car axis rather than using its enclosing sphere.
  let half = 0.5 * CELL;
  let ball = 0.4;
  let radius = 0.86603 * CELL + ball;
  for (var k = 0u; k < u32(airU.wind.w); k++) {
    let car = airU.cars[k];
    let d = p - car.p.xyz;
    let bit = 1u << k;
    if (dot(d, d) <= sq(30.0 + radius)) { shadows |= bit; }
    if (car.p.w < 2.0) { continue; }
    let sf = half * (abs(car.f.x) + abs(car.f.y) + abs(car.f.z)) + ball;
    let behind = -dot(d, car.f.xyz);
    if (behind + sf < -car.v.w - 0.5 || behind - sf > 55.0) { continue; }
    let spread = 1.0 + max(behind + sf - car.r.w, 0.0) * 0.045;
    let sr = half * (abs(car.r.x) + abs(car.r.y) + abs(car.r.z)) + ball;
    let right = abs(dot(d, car.r.xyz));
    if (right > car.f.w * spread + 3.5 + sr) { continue; }
    let su = half * (abs(car.u.x) + abs(car.u.y) + abs(car.u.z)) + ball;
    let up = dot(d, car.u.xyz);
    if (up < -0.5 - su || up > car.u.w * spread + 5.5 + su) { continue; }
    wakes |= bit;
  }
  return vec2u(wakes, shadows);
}

// The cells in view, and how many of each one's drops may be drawn
// A 2 m cell plus the maximum curl stays within one ground texel of
// its centre in both axes. All bilinear taps of all drops in the cell
// therefore lie in this 4x4 footprint. Only mixed cells need a per-drop
// lookup. At the rolling map edge, keep groundAt's outside behaviour.
fn groundBand(p: vec3f) -> i32 {
  let uv = p.xz / GH - 0.5;
  let base = vec2i(floor(uv)) - 1;
  let tile = base - vec2i(airU.gorg.xy);
  if (airU.gorg.z < 0.5 || any(tile < vec2i(0)) || any(tile + 3 >= vec2i(GN))) { return 0; }
  var lo = 1e9; var hi = -1e9;
  for (var y = 0; y < 4; y++) { for (var x = 0; x < 4; x++) {
    let h = textureLoad(groundTex, (base + vec2i(x, y)) & vec2i(GMASK), 0).x;
    lo = min(lo, h); hi = max(hi, h);
  } }
  let extent = CELL * 0.5 + 0.36;
  if (p.y + extent < lo) { return -1; }
  return i32(p.y - extent > hi);
}

@compute @workgroup_size(64) fn cells(@builtin(global_invocation_id) gid: vec3u) {
  let per = fu.dims.w;
  if (gid.x >= per * NCLS) { return; }
  // Submit all sizes in each neighbourhood before advancing through the field.
  let c = gid.x % NCLS;
  let r = gid.x / NCLS;
  let ix = r % fu.dims.x; let iy = (r / fu.dims.x) % fu.dims.y; let iz = r / (fu.dims.x * fu.dims.y);
  let dc = fu.dmin[c].xyz + vec3i(i32(ix), i32(iy), i32(iz));
  let ctr = (vec3f(dc) + 0.5) * CELL - fu.frac[c].xyz;
  let rc = 0.86603 * CELL;
  // Distance to the near face/edge/corner, rather than to the sphere that
  // surrounds the cube. Curl can move a drop by at most 0.333 m.
  let nearest = max(length(max(abs(ctr) - 0.5 * CELL, vec3f(0.0))) - 0.36, 0.05);
  if (nearest > fu.lod.y || !inView(ctr, rc + fu.lod.w)) { return; }
  let band = groundBand(view.camPos.xyz + ctr);
  if (band < 0) { return; }
  let farthest = length(ctr) + rc + 0.36;
  let fade = smoothstep(0.9 * fu.lod.x, 1.25 * fu.lod.x, farthest);
  let n = u32(ceil(drawnShare(nearest) * fu.cls[c].w * (1.0 + 0.125 * fade) + 0.5001));
  let slot = atomicAdd(&fdraw[4], 1u);
  if (slot >= MAXC) { return; }
  // A sparse tail cell may emit only one candidate, which often fades to
  // zero. Defer its tests until after the visibility and coverage checks.
  var masks = vec2u(u32(airU.prm.z), (1u << u32(airU.wind.w)) - 1u);
  if (n > 3u) { masks = carCandidates(view.camPos.xyz + ctr); }
  // nearest <= 40 m above bounds each relative index to +/-22. Three
  // biased bytes leave room for both masks in the existing 16-byte record.
  let coord = dc + vec3i(128);
  let packed = coord.x | (coord.y << 8u) | (coord.z << 16u) | (band << 24u);
  cellRec[slot] = vec4i(packed, vec2i(masks), i32(c));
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
  // The second half maps the first thread of each 64-drop workgroup
  // back to its cell. Each group start belongs to exactly one interval.
  for (var i = a; i < b; i++) {
    cellPre[i] = run;
    let next = run + cellN[i];
    for (var j = (run + 63u) >> 6u; j < min((next + 63u) >> 6u, MAXC); j++) {
      cellPre[MAXC + j] = i;
    }
    run = next;
  }
  if (lid == 255u) {
    // (in rows of up to 65535 workgroups: past four million candidates a single row would run out)
    let total = part[255];
    // Publish the immutable counts with the lookup table. Only the draw
    // counter needs atomics once the emit pass starts.
    cellPre[2u * MAXC] = n;
    cellPre[2u * MAXC + 1u] = total;
    atomicStore(&fdraw[5], total);
    let groups = (total + 63u) / 64u;
    // Balance the rows. Just over the limit, two full rows would launch
    // almost as many empty workgroups as useful ones.
    let rows = max(1u, (groups + 65534u) / 65535u);
    fdisp[0] = (groups + rows - 1u) / rows; fdisp[1] = rows; fdisp[2] = 1u;
  }
}

fn makeDrop(t: u32, total: u32, out: ptr<function, Streak>) -> bool {
  let nc = cellPre[2u * MAXC];
  let block = t >> 6u;
  var lo = 0u; var hi = nc - 1u;
  if (block < MAXC) {
    lo = cellPre[MAXC + block];
    // At least one candidate per cell. For the last partial block, never
    // read the next entry (it might still belong to an earlier frame).
    if (block + 1u < MAXC && (block + 1u) * 64u < total) {
      hi = cellPre[MAXC + block + 1u];
    } else { hi = min(hi, lo + 63u); }
  }
  while (lo < hi) { let m = (lo + hi + 1u) >> 1u; if (cellPre[m] <= t) { lo = m; } else { hi = m - 1u; } }
  let rec = cellRec[lo];
  let k = t - cellPre[lo];
  let c = u32(rec.w);
  let dc = ((vec3i(rec.x) >> vec3u(0u, 8u, 16u)) & vec3i(255)) - vec3i(128);
  let cell = bitcast<vec3u>(fu.base[c].xyz + dc) & vec3u(PMASK);
  let h = pcg4d(vec4u(cell, k * 8u + c));
  let u = vec4f(h >> vec4u(8u)) * (1.0 / 16777216.0);
  let rest = (vec3f(dc) + u.xyz) * CELL - fu.frac[c].xyz;
  // Reject before the second hash and trigonometry. Give the drop the
  // closest and most favourable position it could reach in the gust.
  let K = fu.cls[c].w;
  let rank = f32(k) + u.w;
  let nearest = max(length(rest) - 0.36, 0.05);
  if (rank > drawnShare(nearest) * K * 1.125 + 0.5001 || !inView(rest, fu.lod.w)) { return false; }
  // Afterlight's wind curl and vertical pulse, evaluated in the falling field. Differentiate
  // the same displacement for the exposure so streaks follow the actual moving beads.
  let vc = fu.cls[c].xyz;
  let y = rest.y + view.camPos.y;
  // Keep the wind and glint phases independent of subcell position. Reusing u.x
  // made every two-metre cell compress the same side of its falling population.
  let mark = vec4f(pcg4d(h ^ vec4u(0xA511E9B3u)) >> vec4u(8u)) * (1.0 / 16777216.0);
  let pulse = 0.52 * y + fu.time * 1.41 + 42.0 * mark.z;
  let turn = fu.time * 3.1 + 5.73 * mark.x + 0.144 * y;
  let curl = vec2f(sin(turn), cos(turn));
  let drag = vec2f(bitcast<f32>(cellPre[SKYG + 2u * c]), bitcast<f32>(cellPre[SKYG + 2u * c + 1u]));
  let offset = drag * curl;
  let rel = rest + vec3f(offset.x, 0.193 * sin(pulse), offset.y);
  let d = length(rel);
  if (d > fu.lod.y || d < 0.1) { return false; }
  // the share of the cell's drops drawn at this distance, and this one's part in it by its rank: it fades in and out
  // over a quarter of the share where the share changes with distance, so none pops as the camera moves
  let w = drawnShare(d);
  let W = 1.0 + 0.25 * w * K * smoothstep(0.9 * fu.lod.x, 1.25 * fu.lod.x, d);
  let al = sat((w * K + 0.5 * W - rank) / W);
  if (al <= 0.0) { return false; }
  // in view, or its streak is
  if (!inView(rel, fu.bin[c].w)) { return false; }
  let p = view.camPos.xyz + rel;
  if (((rec.x >> 24u) == 0 && p.y < groundAt(p.xz).x) || underRoof(p)) { return false; }
  // In a car's wake the air carries a drop as far as its inertia lets it: a drop relaxes to the air in about its
  // terminal velocity over g (0.4 s for a millimetre), and a car's wake passes a point in a fraction of that
  let drift = drag * vec2f(curl.y, -curl.x) * (3.1 + 0.144 * vc.y);
  let gust = vec3f(drift.x, 0.193 * (1.41 + 0.52 * vc.y) * cos(pulse), drift.y);
  let v = vc + gust + (airFrom(p, u32(rec.y)) - airU.wind.xyz) * fu.bin[c].z;
  let L = fu.lod.z; let d0 = fu.bin[c].x;
  let dmm = d0 - log(1.0 - mark.w * (1.0 - bitcast<f32>(cellPre[SKYD + c]))) / L;
  let g = al * inverseSqrt(w) * smoothstep(0.2, 0.5, d);
  let phase = 76.1 * mark.y + 3.0 * offset.x + fu.time * (26.0 + 5.73 * mark.z);
  // The low bytes were discarded when constructing u. This rank follows
  // a drop through its whole flight, including across camera cell changes.
  let sampleRank = (f32(((h.z & 255u) << 8u) | (h.w & 255u)) + 0.5) / 65536.0;
  return prepareStreak(p, rel, v, u32(rec.z), d, dmm * 1e-3, g, phase, sampleRank, fu.frac[c].w, out);
}

// Clip the complete swept quad, including its Gaussian support, before
// evaluating lights. Reversed Z: only the farthest occluder is safe. Depth
// is shared with the vegetation pass. The raster depth test stays exact.
fn sweptHidden(rel: vec3f, D: vec3f, sg: f32) -> bool {
  if (fu.occlusion == 0u) { return false; }
  let z = dot(rel, view.camFwd.xyz);
  // Corners extend 2.5 sigma along the axis and 3 along the side.
  // Allow for the tiny bias in the cross product at grazing incidence.
  let pad = 5.51 * sg;
  let dz = abs(dot(D, view.camFwd.xyz)) * EXT + pad;
  let front = z - dz;
  if (front < 0.01) { return false; }
  let p = vec2f(dot(rel, view.camRight.xyz), dot(rel, view.camUp.xyz)) / z;
  let dr = abs(vec2f(dot(D, view.camRight.xyz), dot(D, view.camUp.xyz))) * EXT + pad;
  let ext = (dr + abs(p) * dz) / (front * view.misc.xy) + 0.00001;
  let ndc = p / view.misc.xy + select(view.jitter.xy, vec2f(0.0), fu.post != 0u);
  if (any(abs(ndc) > 1.0 + ext)) { return true; }

  let uv = 0.5 + ndc * vec2f(0.5, -0.5);
  let a = saturate(uv - 0.5 * ext);
  let b = saturate(uv + 0.5 * ext);
  let span = vec2f(textureDimensions(farDepth)) * (b - a);
  let level = i32(ceil(log2(max(1.0, max(span.x, span.y)))));
  let size = vec2i(textureDimensions(farDepth, level));
  let lo = min(vec2i(a * vec2f(size)), size - 1);
  let hi = min(vec2i(b * vec2f(size)), size - 1);
  let d = min(min(textureLoad(farDepth, lo, level).x, textureLoad(farDepth, hi, level).x),
              min(textureLoad(farDepth, vec2i(lo.x, hi.y), level).x, textureLoad(farDepth, vec2i(hi.x, lo.y), level).x));
  return d * front > view.camRight.w * 1.0001;
}

// Compute the shutter, footprint and clip window once. Reject zero-coverage streaks before lighting or rasterization.
fn prepareStreak(pc: vec3f, rel: vec3f, v: vec3f, shadowMask: u32, dist: f32, diameter: f32, weight: f32, phase: f32, sampleRank: f32, multiplicity: f32, out: ptr<function, Streak>) -> bool {
  if (diameter <= 0.0) { return false; }
  let toCam = -rel / dist;
  let post = fu.post != 0u;
  // The streak: the drop's path against the camera over its exposure (the shutter's share of the frame, sim.w). At
  // speed that is a line from the vanishing point, as long as the drop is near, and as faint as it is long (the
  // coverage below): at 250 km/h a drop's light is spread over ten times the length it falls through at rest.
  let grain = fract(diameter * 41321.0);
  let relative = across(v - ru.cam.xyz, toCam);
  let streakTime = 0.00682 + 0.00946 * grain + 0.01274 * smoothstep(5.2, 22.0, dist);
  // A fast pass across the lens catches only a brief highlight, as for detached spray.
  let shutter = min(ru.sim.w, mix(streakTime, 0.00261 + 0.00191 * grain, smoothstep(7.0, 32.0, relative)));
  let D = (v - ru.cam.xyz) * shutter;
  let len = max(length(D), 1e-5);
  let axis = D / len;
  let zn = select(0.35, 0.75, ru.cabLo.w > 0.5);
  // The drop's image: its disc, the pixel's footprint and the eye's blur circle (its pupil, fall.w, is as wide as
  // the light it has adapted to opens it: 3 mm on an overcast day, 7 at night), as one Gaussian (sigma, m at the drop)
  let r = 0.5 * diameter;
  let px = dist * view.misc.y * 2.0 / select(view.size.y, view.outSize.y, post);
  let z = max(dot(rel, view.camFwd.xyz), zn);
  let coc = ru.fall.w * abs(1.0 - z / max(ru.cam.w, 0.5));
  // Projected variance for a uniformly lit disc is radius²/4. The
  // circle of confusion is a diameter. Include the pixel box (1/12)
  // plus reconstruction, and a small angular blur for distant drops.
  let haze = z * (0.00016 + 0.00034 * smoothstep(5.1, 26.0, z));
  let sg = sqrt(0.25 * r * r + 0.0625 * coc * coc + 0.177 * px * px + haze * haze);
  // Its share of the pixel at the middle of its streak, at most (fs): a drop that darkens or lightens no pixel by
  // more than a few hundredths of a per cent is not drawn (thousands of them over each other would still show)
  let dAcross = across(D, toCam);
  let peak = 0.5 * r * r / (sg * sg) / sqrt(1.0 + dAcross * dAcross * WIN * WIN / (sg * sg));
  // Preserve sparse, bright streaks over the continuous atmospheric veil. Fade very long
  // near-camera traces and limit the gain on the tiny drops already represented by the haze.
  let spanPx = dAcross / max(px, 1e-6);
  let height = select(view.size.y, view.outSize.y, post);
  let gain = mix(0.86, 5.74, smoothstep(0.32e-3, 0.98e-3, r)) * (0.47 + 0.91 * grain);
  let g = weight * gain * (1.0 - smoothstep(0.107, 0.353, spanPx / height)) * mix(0.20, 1.0, chaseWater(rel, view.follow));
  if (peak * g < 3e-4) { return false; }
  // Russian roulette with a symmetric fade across the selection boundary
  // (PBRT 4e §2.2). The integral of the ramp over the unit interval is p.
  // Scale AFTER the optical response so expected opacity and radiance
  // stay constant. Wind, drop trajectories and splash impacts are unchanged.
  // A small streak already representing several drops has less scope
  // for further thinning. Apply both weights after the optical response.
  let p = min(1.0, peak * g * sqrt(multiplicity) / fu.cam.w);
  let shoulder = 0.45 * min(p, 1.0 - p);
  if (sampleRank >= p + shoulder) { return false; }
  var energy = 1.0;
  if (p < 1.0) { energy = smoothstep(-shoulder, shoulder, p - sampleRank) / p; }
  // The clip window, roof and car occlusion are independent of the sampled
  // energy. Test them only for kept streaks, after the sample decision, so
  // rejected faint streaks never pay for texture fetches or profile rays.
  let a0 = pc - axis * (EXT * len);
  let span = 2.0 * EXT * len;
  var keep = outsideCabin(a0, a0 + axis * span);
  let za = dot(a0 - view.camPos.xyz, view.camFwd.xyz);
  let zb = za + dot(axis, view.camFwd.xyz) * span;
  if (za < zn) { keep.x = max(keep.x, select(2.0, (zn - za) / (zb - za), zb > zn)); }
  else if (zb < zn) { keep.y = min(keep.y, (zn - za) / (zb - za)); }
  if (keep.y <= keep.x || (shadowMask != 0u && inCarShadow(pc, v, shadowMask)) ||
      sweptHidden(rel, D, sg)) { return false; }
  // A falling drop rings at its lowest mode (Rayleigh: w^2 = 8 sigma / (rho r^3), 120 Hz for 2 mm across), and the
  // light it sends the camera swings with its shape along the streak (Garg & Nayar 2006). Under a millimetre across a
  // drop is all but round and its ringing dies within a few cycles (in r^2 / 5 nu); over two the eddies it sheds keep
  // its axis ratio swinging by a few per cent (Beard & Kubesh 1991), each drop by its own amount. (Drawn alike, the
  // beads of the hundred streaks over each pixel at speed would add up to a ripple across the sky.)
  let w = sqrt(8.0 * 0.0728 / (1000.0 * r * r * r));
  let shine = 0.5 + 0.5 * sin(phase * 0.973);
  // Afterlight compresses intense flashes before applying pixel coverage. Here the
  // incident guide converts scene radiance into camera units for that shoulder.
  let direct = rainLight(pc, toCam) * (0.62 + 1.04 * shine * shine);
  let col = direct / (1.0 + 0.129 * view.sunColor.w * max(direct.r, max(direct.g, direct.b)));
  let resolved = smoothstep(0.57, 4.73, 0.5 * dAcross / sg);
  let shape = resolved * smoothstep(0.36e-3, 0.95e-3, r) * (1.0 - smoothstep(0.004, 0.013, coc));
  let packed = pack2x16float(vec2f(0.16 + 0.69 * shine, energy * multiplicity));
  *out = Streak(vec4f(rel, 0.5 * r * r * g / (sg * sg)), vec4f(D, sg), col, pack2x16unorm(keep), vec3f(shape, w * shutter, phase), packed);
  return true;
}

var<workgroup> wgN: atomic<u32>;
var<workgroup> wgBase: u32;
@compute @workgroup_size(64) fn emitDrops(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) nw: vec3u, @builtin(local_invocation_index) lid: u32) {
  let t = (wg.y * nw.x + wg.x) * 64u + lid;
  var dr: Streak;
  var keep = false;
  let total = cellPre[2u * MAXC + 1u];
  if (t < total) { keep = makeDrop(t, total, &dr); }
  var slot = 0u;
  if (keep) { slot = atomicAdd(&wgN, 1u); }
  workgroupBarrier();
  if (lid == 0u) {
    let n = atomicLoad(&wgN);
    if (n > 0u) { wgBase = atomicAdd(&fdraw[1], n); }
  }
  workgroupBarrier();
  let i = wgBase + slot;
  if (keep && i < fu.capacity) { drops[i] = dr; }
}

@compute @workgroup_size(1) fn clampDraw() { atomicMin(&fdraw[1], fu.capacity); }`;

// ---- drawing ---------------------------------------------------------------------------------------------------
// The rain is drawn over the upscaled image (drawPost, at the display's resolution, after FSR and motion blur), as a
// camera's own exposure records it: a temporal upscaler fed the streaks would average them over its history, which
// leaves of rain's fine grain only its mean, and to keep them it would have to stop accumulating the scene behind
// every streak, and real rain covers every pixel. Under the legacy TAA it is drawn with the transparents (draw).
const DRAW = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_FIELD_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> drops: array<Streak>;
@group(0) @binding(2) var skyCube: texture_cube<f32>;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var cockpitGlass: texture_2d<f32>;
@group(0) @binding(5) var sceneDepth: texture_depth_2d;
@group(0) @binding(6) var<storage, read> cellPre: array<u32>;
const WIN = ${TAU.toFixed(3)};
const A_MAX = ${A_MAX.toFixed(3)};
const EXT = ${EXT.toFixed(3)};   // the window drawn, either side of the streak's middle (shares of the streak)
const SKYR = ${2 * MAX_CELLS + 2}u;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) @interpolate(flat) id: u32,
  @location(1) line: vec2f,
  @location(2) @interpolate(flat) coeff: vec4f,
  @location(3) sky: vec3f,
}
struct FOut { @location(0) color: vec4f, @location(1) vel: vec4f, @location(2) mask: vec4f }
fn envL(dir: vec3f) -> vec3f { return textureSampleLevel(skyCube, lin, dir, 2.0).rgb; }
// Use the camera frame throughout. At kilometre world coordinates a float ULP can exceed a drop radius.
fn streak(vi: u32, ii: u32, post: bool) -> VOut {
  let dr = drops[ii];
  let c = vec2f(select(-1.0, 1.0, (vi & 1u) != 0u), select(-1.0, 1.0, vi >= 2u));
  let rel = dr.centre.xyz; let D = dr.path.xyz; let sg = dr.path.w;
  let keep = unpack2x16unorm(dr.window);
  let len = max(length(D), 1e-5);
  let axis = D / len;
  let normal = cross(D, rel);
  let area2 = dot(normal, normal);
  let side = -normal * inverseSqrt(max(area2, 1e-24));
  let t = select(keep.x, keep.y, c.y > 0.0);
  let v = rel + D * ((t - 0.5) * (2.0 * EXT)) + sg * (axis * (2.5 * c.y) + side * (3.0 * c.x));
  let z = dot(v, view.camFwd.xyz);
  let xy = vec2f(dot(v, view.camRight.xyz), dot(v, view.camUp.xyz)) / view.misc.xy;
  let jitter = select(view.jitter.xy, vec2f(0.0), post);
  let u = (t - 0.5) * (2.0 * EXT) + 2.5 * c.y * sg / len;
  let coeff = vec4f(area2 / (sg * sg), dot(D, rel), dot(D, D), sg * sg) / dot(rel, rel);
  // The diffuse environment has already been blurred to mip 2. Integrate
  // it at both ends and both sides of the exposure using the actual corner
  // directions. The zenith sample is common to every vertex and streak.
  let up = vec3f(bitcast<f32>(cellPre[SKYR]), bitcast<f32>(cellPre[SKYR + 1u]), bitcast<f32>(cellPre[SKYR + 2u]));
  let sky = 0.85 * (up + 0.4 * envL(v));
  return VOut(vec4f(xy + jitter * z, view.camRight.w, z), ii, vec2f(u, c.x * 3.0), coeff, sky);
}
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut { return streak(vi, ii, false); }
@vertex fn vsPost(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut { return streak(vi, ii, true); }

// The streak's colour and coverage at this pixel (premultiplied), the scene's pixel at render resolution being sp
fn shade(in: VOut, sp: vec2f) -> vec4f {
  // Pixel-exact closed-cockpit glazing barrier: ZERO raindrops can ever leak inside any curved canopy!
  let gDim = vec2i(textureDimensions(cockpitGlass));
  if (gDim.x > 1) {
    let gm = textureLoad(cockpitGlass, clamp(vec2i(sp), vec2i(0), gDim - 1), 0);
    let fragZ = 1.0 / in.pos.w;
    if (gm.a > 0.5 && fragZ < gm.b + 0.05) { return vec4f(0.0); }
  }
  // The ray passes through C + u D + y sigma S, where S is the unit side
  // perpendicular to both C and D. Expand streakIntegral's perpendicular
  // distances via cross products, cancelling the common |C|². This is the
  // same Gaussian shutter integral, including perspective at both tips.
  let u = in.line.x;
  let b = in.line.y * in.line.y;
  let f = in.coeff;
  let q = 1.0 + u * (2.0 * f.y + u * f.z) + b * f.w;
  let invW2 = 1.0 / (WIN * WIN);
  let inv = 1.0 / (f.x + b * f.z + invW2 * q);
  let mu = (u * f.x - b * f.y) * inv;
  let falloff = ((b + invW2 * u * u) * f.x + invW2 * b) * inv;
  var J = sqrt(invW2 * q * inv) * exp(-0.5 * falloff);
  let keep = (unpack2x16unorm(drops[in.id].window) - 0.5) * (2.0 * EXT);
  J *= smoothstep(keep.x - 0.03, keep.x + 0.06, mu) * (1.0 - smoothstep(keep.y - 0.06, keep.y + 0.03, mu));
  // Near the camera each drawn drop is a real drop (k.x 1); further off it stands for the many left out, so its
  // coverage is scaled up, softly capped: where it would cover the pixel it stays translucent, as the rain it stands
  // for is spread across many pixels
  let opacity = A_MAX * (1.0 - exp(-drops[in.id].centre.w * J / A_MAX));
  if (opacity < 2e-5) { return vec4f(0.0); }
  let widthEnergy = unpack2x16float(drops[in.id].widthEnergy);
  let osc = drops[in.id].osc;
  let col = drops[in.id].col;
  let a = min(A_MAX, opacity * widthEnergy.y);
  // A drop is a wide-angle lens: it shows the scene over most of the sphere behind and around it, the bright sky
  // above it included (Garg & Nayar 2004), so it reads lighter than the trees behind it and darker than the sky
  // A moving caustic redistributes radiance along the streak. It does not open holes
  // in the drop's silhouette or invent a direct reflection inside the lamp shadow.
  var glint = 0.0;
  if (osc.x > 0.0) {
    let along = clamp(mu / EXT, -1.0, 1.0);
    let beat = osc.z + mix(mu * osc.y, along * (3.92 + 4.4 * widthEnergy.x), 0.65);
    let flash = 0.44 * sin(beat) + 0.56 * cos(0.391 * beat + osc.z);
    let bright = max(flash, 0.0);
    let peak = bright * bright * bright * bright;
    glint = osc.x * (0.536 * flash + 1.77 * widthEnergy.x * peak - 0.036);
  }
  let L = in.sky * (1.0 + 0.32 * glint) + col * (1.0 + glint);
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
  if (dz > view.camRight.w * in.pos.w) { return vec4f(0.0); }
  return shade(in, sp);
}
// At 1:1 the depth attachment already holds this pixel. Allow fixed-function early rejection.
@fragment fn fsNative(in: VOut) -> @location(0) vec4f { return shade(in, in.pos.xy); }`;

class Rain {
  constructor() {
    this.amount = 0;              // how much of the rain falls (0..1): its drops' density with the rate's
    this.rate = 10;               // rainfall (mm/h): the drops' number and sizes (Marshall-Palmer)
    this.cabin = new Float32Array(24);
    this.u = new Float32Array(40);
    this.frame = 0;
    this.time = 0;
    this.reset = true;
    this._cap = TIER_DROPS.high;
    // each class's frame: where it has moved to (m, modulo the field's period), in doubles
    this._off = new Float64Array(NCLS * 3);
    this._fu = new ArrayBuffer(16 * (4 + 5 * NCLS));
    this._ff = new Float32Array(this._fu);
    this._fi = new Int32Array(this._fu);
    this._vt = new Float64Array(NCLS);
    this.drawn = 0;               // expected drops before roof, road and vehicle occlusion
    this.dFull = 0;
  }

  setQuality(q) { this._cap = TIER_DROPS[q] ?? TIER_DROPS.high; }

  async init() {
    this.impacts = storageBuffer('rain-impacts', RAIN_HIT_BYTES);
    const module = shader('rain', DRAW);
    // Disable velocity writes (target 1 writeMask: 0) so falling rain streaks NEVER disturb background surface motion vectors!
    const rainTargets = transparentTargets();
    rainTargets[1] = { ...rainTargets[1], writeMask: 0 };
    const names = ['fieldReset', 'cells', 'scan', 'emitDrops', 'clampDraw'];
    const make = (label, vs, fs, targets, depthStencil) => renderPipeline({
      label, layout: 'auto', vertex: { module, entryPoint: vs },
      fragment: { module, entryPoint: fs, targets },
      primitive: { topology: 'triangle-strip' }, depthStencil,
    });
    const [draw, post, native, sim, ...fp] = await Promise.all([
      make('rain', 'vs', 'fs', rainTargets, DEPTH_READ),
      make('rain-post', 'vsPost', 'fsPost', [rainTargets[0]]),
      make('rain-native', 'vsPost', 'fsNative', [rainTargets[0]], { ...DEPTH_READ, depthCompare: 'greater-equal' }),
      computePassPipeline('rain-sim', SIM, 'sim'), ...names.map((n) => computePassPipeline('rain-' + n, FIELD, n)),
    ]);
    this.pipeline = draw; this.postPipe = post; this.nativePipe = native; this.simPipe = sim;
    this.fp = Object.fromEntries(names.map((n, i) => [n, fp[i]]));
    this.ubo = uniformBuffer('rain-u', this.u.byteLength);
    this.fubo = uniformBuffer('rain-field-u', this._fu.byteLength);
    this.drops = buffer('rain-splash-drops', SPLASH_DROPS * 48, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.fdraw = buffer('rain-field-draw', 32, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
    gpu.device.queue.writeBuffer(this.fdraw, 0, new Uint32Array([4, 0, 0, 0, 0, 0, 0, 0]));
    this.fdisp = buffer('rain-field-dispatch', 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST);
    this.cellRec = buffer('rain-field-cells', MAX_CELLS * 16, GPUBufferUsage.STORAGE);
    this.cellN = buffer('rain-field-cell-n', MAX_CELLS * 4, GPUBufferUsage.STORAGE);
    this.cellPre = buffer('rain-field-cell-first', MAX_CELLS * 8 + 112, GPUBufferUsage.STORAGE);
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
      r.textures.rainOccView, { buffer: this.impacts }, null, null, { buffer: fx.queue }, { buffer: fx.ctl },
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

  beginFrame(enc, r, dt, raining) {
    // Pause preserves the last packet ages. A cut or rain stopping
    // invalidates the whole set. Clear reactivated slots on rate changes.
    // (view.misc2.z, not resetHistory: a step of the render scale is no cut, and the drops are held in the world)
    const cut = r.main.data?.[V.misc2 + 2] > 0.5;
    if (cut || !raining) this.reset = true;
    if (cut || (this.simulated && (!raining || dt > 0))) enc.clearBuffer(this.impacts);
    if (!raining) { this.simulated = false; return; }
    const n = Math.ceil(SPLASH_DROPS * this.amount);
    if (dt > 0 && !this.reset && n > this.u[34]) {
      enc.clearBuffer(this.drops, this.u[34] * 48, (n - this.u[34]) * 48);
    }
  }

  simulate(pass, r, dt, fx) {
    if (r.main.data?.[V.misc2 + 2] > 0.5) this.reset = true;   // (a camera cut: seed the splash box around the new view at once)
    // each class's frame moves with the wind and falls at the class's speed
    this.time += dt;
    this._classes();
    const o = this._off, w = fx.wind, P = PERIOD * CELL;
    for (let c = 0; c < NCLS; c++) {
      o[c * 3] = (o[c * 3] + w[0] * dt) % P;
      o[c * 3 + 1] = (o[c * 3 + 1] + (w[1] - this._vt[c]) * dt) % P;
      o[c * 3 + 2] = (o[c * 3 + 2] + w[2] * dt) % P;
    }
    if (!this.simGroup) return;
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
      this.fieldDrops = buffer('rain-field-drops', cap * 64, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);   // (copy source: developer read-backs)
      this._fieldCap = cap;
      this._fg = null; this.group = null;
    }
    const key = [r.main.ubo, air.ubo, air.groundView, r.textures.rainOccView, Li.ubo, Li.staticBuf, Li.cellBuf, this.fieldDrops, Li.projectors.depthView,
      r.shadows.ubo, r.shadows.arrayView, r.clouds.ubo, r.clouds.shadowView, r.atmo.cubeView];
    if (this._fg && this._fgKey.every((x, i) => x === key[i])) return;
    const res = [r.main.ubo, this.fubo, { buffer: this.fieldDrops }, { buffer: this.fdraw }, { buffer: this.cellRec }, { buffer: this.cellN },
      { buffer: this.cellPre }, { buffer: this.fdisp }, air.ubo, air.groundView, r.textures.rainOccView, Li.ubo, Li.staticBuf, Li.cellBuf,
      Li.projectors.depthView, sampler('shadow'), r.shadows.ubo, r.shadows.arrayView, r.clouds.ubo, r.clouds.shadowView, sampler('linear'), this.ubo, r.farDepth.view,
      r.atmo.cubeView];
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
    let rho = 0, samples = 0;
    const vol = CELL * CELL * CELL, base = 16;
    for (let c = 0; c < NCLS; c++) {
      const K = 8000 / L * (Math.exp(-L * BINS[c]) - Math.exp(-L * BINS[c + 1])) * vol * this.amount;
      const share = classShare(c, this.rate, cap);
      // Use the full physical density to size the near region. Increasing
      // its radius to fill the allocation would defeat early sampling.
      rho += K / vol;
      samples += K * share / vol;
      f[base + (3 * NCLS + c) * 4 + 3] = 1 / share;
      const q = base + c * 4;
      f[q] = fx.wind[0]; f[q + 1] = fx.wind[1] - vt[c]; f[q + 2] = fx.wind[2]; f[q + 3] = K * share;
      const b = base + (NCLS + c) * 4;
      f[b] = BINS[c]; f[b + 1] = BINS[c + 1]; f[b + 2] = 1 - Math.exp(-0.15 * 9.81 / vt[c]); f[b + 3] = 0;
    }
    const cv = fx.camVel;
    this._upload(r, fx);
    const T = this._T;
    let pad = 0;
    for (let c = 0; c < NCLS; c++) {
      const i = base + 4 * c;
      const speed = Math.hypot(f[i] - cv[0], f[i + 1] - cv[1], f[i + 2] - cv[2]);
      const edge = EXT * T * (speed + 1) + 0.05;
      f[i + 4 * NCLS + 3] = edge;
      pad = Math.max(pad, edge);
    }
    const margin = pad + 0.36;
    const { radius: dFull, planned } = rainBudget(tX, tY, rho, pad, cap);
    this.dFull = dFull;
    this.drawn = Math.round(planned * samples / Math.max(rho, 1e-6));
    f[0] = dFull; f[1] = D_MAX; f[2] = L; f[3] = margin;
    f[4] = cv[0]; f[5] = cv[1]; f[6] = cv[2];
    f[7] = streakBudget(this.rate, r.sunSin ?? 0, cap === TIER_DROPS.ultra);
    // Extrema of the spherical sector occur along its edges or on a world axis.
    const R = [w[0], w[1], w[2]], U = [w[4], w[5], w[6]], F = [-w[8], -w[9], -w[10]];
    const mn = [0, 0, 0], mx = [0, 0, 0];
    for (let a = 0; a < 3; a++) {
      for (const s of [-1, 1]) {
        const z = s * F[a], x = Math.abs(R[a]), y = Math.abs(U[a]);
        // Maximize (z + x u + y v) / sqrt(1 + u² + v²) on each of the two outer edges.
        const u = Math.min(tX, x * (1 + tY * tY) / Math.max(z + y * tY, 1e-9));
        const v = Math.min(tY, y * (1 + tX * tX) / Math.max(z + x * tX, 1e-9));
        const reach = z > 0 && x <= tX * z && y <= tY * z ? 1 : Math.max(0,
          (z + x * u + y * tY) / Math.hypot(1, u, tY), (z + x * tX + y * v) / Math.hypot(1, tX, v));
        (s > 0 ? mx : mn)[a] = s * (reach * D_MAX + margin);
      }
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
      i32[bq + 3] = 0; i32[mq + 3] = 0;
    }
    const per = dims[0] * dims[1] * dims[2];
    i32[8] = dims[0]; i32[9] = dims[1]; i32[10] = dims[2]; i32[11] = per;
    i32[12] = cap; f[13] = this.time; i32[14] = r.post.aa === 'fsr' ? 1 : 0;
    // The dashboard and A-pillars hide a large fraction of drops in-car.
    // In chase views the fixed-function test alone usually wins.
    i32[15] = r._cars()?.interior >= 0 ? 1 : 0;
    gpu.device.queue.writeBuffer(this.fubo, 0, this._fu);
    const c = enc.beginComputePass({ label: 'rain-field' }), g = this._fg, p = this.fp;
    const go = (n, x) => { c.setPipeline(p[n]); c.setBindGroup(0, g[n]); c.dispatchWorkgroups(x); };
    go('fieldReset', 1);
    go('cells', Math.ceil(per * NCLS / 64));
    go('scan', 1);
    c.setPipeline(p.emitDrops); c.setBindGroup(0, g.emitDrops); c.dispatchWorkgroupsIndirect(this.fdisp, 0);
    go('clampDraw', 1);
    c.end();
  }

  _drawGroup(r, pipe) {
    const sampleDepth = pipe === this.postPipe;
    const glass = r.post.glass.glassMetaView, sky = r.atmo.cubeView, k = sampleDepth ? 'gPost' : pipe === this.nativePipe ? 'gNative' : 'gMain';
    const key = [r.main.ubo, sky, glass, this.fieldDrops, this.cellPre, sampleDepth ? r.depthView : null];
    const e = this[k];
    if (e && e.key.every((x, i) => x === key[i])) return e.group;
    const entries = [
      { binding: 0, resource: { buffer: r.main.ubo } },
      { binding: 1, resource: { buffer: this.fieldDrops } },
      { binding: 2, resource: sky },
      { binding: 3, resource: sampler('linear') },
      { binding: 4, resource: glass },
    ];
    if (sampleDepth) entries.push({ binding: 5, resource: r.depthView });
    entries.push({ binding: 6, resource: { buffer: this.cellPre } });
    this[k] = { key, group: gpu.device.createBindGroup({ label: 'rain', layout: pipe.getBindGroupLayout(0), entries }) };
    return this[k].group;
  }

  // With the transparents: only under the legacy TAA (see DRAW)
  draw(pass, r) {
    if (this.amount <= 0.01 || !this.fieldDrops || !this.drawn || r.post.aa === 'fsr') return;
    pass.setPipeline(this.pipeline); pass.setBindGroup(0, this._drawGroup(r, this.pipeline));
    pass.drawIndirect(this.fdraw, 0);
  }

  // Over the upscaled image (post.js run: target, the display-resolution radiance after FSR and motion blur)
  drawPost(enc, target, r) {
    if (this.amount <= 0.01 || !this.fieldDrops || !this.drawn || !this.postPipe || r.post.aa !== 'fsr') return;
    const native = r.width === r.outW && r.height === r.outH;
    const pipe = native ? this.nativePipe : this.postPipe;
    const pass = enc.beginRenderPass({ label: 'rain-post', colorAttachments: [{ view: target, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: native ? { view: r.depthView, depthReadOnly: true } : undefined });
    pass.setPipeline(pipe); pass.setBindGroup(0, this._drawGroup(r, pipe));
    pass.drawIndirect(this.fdraw, 0);
    pass.end();
  }
}

export { Rain, rainBudget, streakBudget, classShare };
