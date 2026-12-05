// Particles: water thrown up by the cars, tyre smoke, dust, stones, turf and grass cuttings, sparks and exhaust
// flames, as one physical simulation on the GPU.
//
// Two descriptions, each where it holds (the Eulerian-Lagrangian split of spray and dust modelling: the dispersed
// fine phase as a concentration field carried by the gas, the coarse bodies tracked one by one; Crowe, Sommerfeld &
// Tsuji, "Multiphase Flows with Droplets and Particles", 2nd ed. 2011, ch. 1 and 9):
// - Fine particulates, the media: spray mist in two size classes, tyre smoke, and the dust of light (gravel, sand)
//   and dark (soil) beds. Each is a field of extinction (1/m) on the air's own grid (airflow.js), carried by the
//   solved air with the same semi-Lagrangian scheme as the air itself (Stam 1999), spread by the turbulence the grid
//   cannot resolve (an eddy diffusivity), settling through the air at its class's terminal speed and depositing on
//   the road, evaporating (the mist) and buoyant (the smoke's heat, a temperature field that lifts the air). Its
//   sources are put into it where the tyres, the floor and the beds make them. A light pass lights it (sun through
//   the cascades and through the medium itself, sky, floodlights, headlamps, the cars' rain and tail lamps, each
//   species through its own phase function) and the froxel integration (volumetrics.js) draws it as a participating
//   medium, the same extinction-and-phase medium as the fog and the clouds. So a plume is one continuous body whose
//   shape is the flow's: no sprite, no blob, nothing that repeats.
// - Coarse bodies (drops of a few tenths of a millimetre and up, stones, turf, cuttings, sparks) are parcels moving
//   through the same air under gravity and their own drag, colliding with the road, splashing, bouncing and coming to
//   rest; each is drawn as the body it is, swept over the exposure. A parcel stands for many drops or grains of one
//   size and history (the "computational parcel" of Lagrangian spray models: Gaylard, Kirwan & Lockerby 2017).
// Cars beyond the air box feed a coarser far field (2 m cells over 192 m) carried by the wind, the same media.
//
// On "RAGE-style": Rockstar has published no Navier-Stokes solver for its spray or weather. What it has described is
// the rendering this feeds: one participating medium of extinction and phase, integrated in camera froxels near and
// ray-marched far (F. Bauer, "Creating the Atmospheric World of Red Dead Redemption 2", SIGGRAPH 2019 Advances in
// Real-Time Rendering); GTA V's water and wet surfaces are normal-map and screen-space work (A. Courreges, "GTA V -
// Graphics Study", 2015). The fluid here is Stam's stable fluids (airflow.js) carrying the media above; the look is
// Bauer's single medium (volumetrics.js). No sub-grid noise is added to the field: detail below the half-metre cell
// would have to be invented, and the resolved eddies of the wake and the vortices already break the plume up.
//
// Pipeline per frame (compute, run from Volumetrics.run before the froxel passes; see compute()): the air solve,
// rain (rain.js, which queues its splashes here), this frame's parcels and media sources from the CPU emitters, the
// move pass (forces, collisions, splashes, lighting of the drawn ones into a draw list), the splash queue, the
// media transport and its light, then the far field's. In the transparent pass: one indirect draw of the list, and
// FSR's reactive mask for the mist.
import { gpu, shader, renderPipeline, uniformBuffer, buffer, storageBuffer, sampler, texture, computePassPipeline, entryBindGroup, bindGroup, FULLSCREEN_VS } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_BRDF, transparentTargets, DEPTH_READ } from './common.js';
import { WGSL_SHADOW_U } from './shadows.js';
import { WGSL_LIGHTS, LIGHTS_PER_CELL } from './lights.js';
import { AirFlow, WGSL_AIR, AIR_N, AIR_H, FAR_N, FAR_H, MIST_SCALE } from './airflow.js';

const N = 131072;            // parcels
const NQ = 16384;            // the last NQ slots: a ring for parcels the GPU spawns (splashes)
const NCPU = N - NQ;         // the ring the CPU emitters fill
const MAXD = 32768;          // drawn particles per frame
const MAXE = 1024;           // parcel emitters per frame (and as many media sources)
const EMF = 28;              // floats per emitter
const MAXFS = 32;            // far-field sources per frame (one per car beyond the air box)
const REAR_LAMPS = 24;       // rear lamps of the nearest cars (three per car: rain light, two tail lamps)
const LAMP_RANGE = 14;       // (m) past this a rear lamp adds under 2 lux
const NA = AIR_N[0] * AIR_N[1] * AIR_N[2];
const PLANCK_N = 48, PLANCK_T0 = 600, PLANCK_DT = 60;
const ACC_SCALE = 65536;     // fixed point of the media sources: extinction (1/m) or kelvin per unit
const NCH = 9;               // source channels: 0 fine mist, 1 coarse mist, 2 smoke, 3 light dust, 4 dark dust, 5 heat (K),
                             // 6-8 the push on the air (m/s, signed: airflow.js PUSH_CH)
// parcel kinds: 1 water, 4 stone, 5 grass cutting, 6 clod, 7 spark, 8 flame
// parcel emitter kinds (Emit.p.w): 1 tyre water, 2 floor water, 3 lock-up water, 6 stones/turf, 7 sparks, 8 flame

// U floats: sim 0, sun 4, cam 8, near 12, far 16, n 20, misc 24, planck 28.., lamp after
const U_PLANCK = 28, U_LAMP = U_PLANCK + PLANCK_N * 4, U_FLOATS = U_LAMP + REAR_LAMPS * 12;

const WGSL_PU = /* wgsl */`
struct PU {
  sim: vec4f,      // x dt, y frame, z the CPU ring's head, w parcels to emit this frame
  sun: vec4f,      // x sun visibility from far terrain at the camera, y water film on the road (m), z relative humidity, w emitters
  cam: vec4f,      // camera velocity (m/s), w shutter (s)
  near: vec4f,     // the far field's first cell last frame (global, 2 m cells), w = 1 if it held anything
  far: vec4f,      // the far field's first cell now, w far sources
  n: vec4f,        // x rear lamps
  misc: vec4f,     // x = 1: empty the media, y media source points, z media emitters
  planck: array<vec4f, ${PLANCK_N}>,   // blackbody radiance (nits, linear sRGB) from ${PLANCK_T0} K in ${PLANCK_DT} K steps
  lamp: array<vec4f, ${REAR_LAMPS * 3}>,
}`;

// Water and air, and the drag of a drop or a grain. Shared with rain.js.
const WGSL_DROP = /* wgsl */`
const RHO_A = 1.2;        // air (kg/m^3), 15 C
const MU_A = 1.8e-5;      // its viscosity (Pa s)
const RHO_W = 1000.0;
const SIG_W = 0.072;      // water's surface tension (N/m)
const MU_W = 1.0e-3;
const GRAV = vec3f(0.0, -9.81, 0.0);
// Terminal velocity of raindrops in still air at sea level, Gunn & Kinzer (1949), diameter (mm) -> m/s. (Atlas et
// al.'s 1973 fit to it, 9.65 - 10.3 exp(-0.6 D), agrees within 0.1 m/s from 1 to 5 mm.)
const GK = array<vec2f, 26>(vec2f(0.1, 0.27), vec2f(0.2, 0.72), vec2f(0.3, 1.17), vec2f(0.4, 1.62), vec2f(0.5, 2.06),
  vec2f(0.6, 2.47), vec2f(0.7, 2.87), vec2f(0.8, 3.27), vec2f(0.9, 3.67), vec2f(1.0, 4.03), vec2f(1.2, 4.64), vec2f(1.4, 5.17),
  vec2f(1.6, 5.65), vec2f(1.8, 6.09), vec2f(2.0, 6.49), vec2f(2.4, 7.18), vec2f(2.8, 7.71), vec2f(3.2, 8.14), vec2f(3.6, 8.46),
  vec2f(4.0, 8.83), vec2f(4.4, 8.98), vec2f(4.8, 9.07), vec2f(5.2, 9.12), vec2f(5.6, 9.16), vec2f(5.8, 9.17), vec2f(8.0, 9.17));
fn gunnKinzer(dmm: f32) -> f32 {
  if (dmm <= 0.1) { return 0.27 * dmm * dmm / 0.01; }       // Stokes below: v ~ d^2
  var i = 0;
  for (; i < 24; i++) { if (GK[i + 1].x >= dmm) { break; } }
  let a = GK[i]; let b = GK[i + 1];
  return mix(a.y, b.y, sat((dmm - a.x) / (b.x - a.x)));
}
// Schiller & Naumann (1933): Cd = 24 / Re (1 + 0.15 Re^0.687) up to Re = 1000, 0.44 beyond (Newton's regime); it tends
// to Stokes' 24 / Re for small drops. Returns Cd |u| (1/s m), which stays finite as the relative speed goes to zero.
fn cdU(d: f32, ur: f32) -> f32 {
  let re = RHO_A * ur * d / MU_A;
  if (re < 1000.0) { return 24.0 * MU_A / (RHO_A * d) * (1.0 + 0.15 * pow(re, 0.687)); }
  return 0.44 * ur;
}
// A raindrop above a millimetre flattens as it falls (Pruppacher & Pitter 1971) and drags more than a sphere: the
// factor that makes Schiller-Naumann's terminal velocity Gunn & Kinzer's (1.0 to 1 mm, about 1.12 at 2 mm, 1.27 at 4).
fn dropShape(d: f32) -> f32 {
  let dmm = d * 1000.0;
  if (dmm <= 0.8) { return 1.0; }
  let vt = gunnKinzer(dmm);
  let need = 4.0 / 3.0 * RHO_W * 9.81 * d / (RHO_A * vt * vt);
  return max(need / (cdU(d, vt) / vt), 1.0);
}
// response time (s) of a particle of diameter d and density rho to the air, at relative speed ur, drag factor f
fn dragTau(d: f32, rho: f32, ur: f32, f: f32) -> f32 { return 4.0 * rho * d / (3.0 * RHO_A * cdU(d, ur) * f); }
// the velocity after dt: implicit in the drag (stable for the smallest drops, whose response time is far below a frame)
fn dragStep(v: vec3f, ua: vec3f, tau: f32, dt: f32, g: vec3f) -> vec3f { return (v + dt * (ua / tau + g)) / (1.0 + dt / tau); }
fn rh(n: u32) -> u32 { var x = n * 747796405u + 2891336453u; x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u; return (x >> 22u) ^ x; }
fn rf(n: u32) -> f32 { return f32(rh(n)) / 4294967296.0; }
fn gauss2(n: u32) -> vec2f { let a = max(rf(n), 1e-7); let b = rf(n + 7919u); let r = sqrt(-2.0 * log(a)); return r * vec2f(cos(6.2831853 * b), sin(6.2831853 * b)); }
// log-normal: median m, geometric spread s (ln)
fn lognorm(n: u32, m: f32, s: f32) -> f32 { return m * exp(s * gauss2(n).x); }`;

// Lights and phases shared by the move pass and the grids' light passes.
const WGSL_PLIGHT = /* wgsl */`
// Sun visibility: a few wide taps in the cascade that holds p, times what the far terrain leaves of the sun.
fn sunVis(p: vec3f) -> f32 {
  let base = pu.sun.x;
  if (view.sunDir.w < 0.5 || base < 0.003) { return select(base, 0.0, view.sunDir.w < 0.5); }
  for (var i = 0; i < 4; i++) {
    let s = shadowU.sphere[i];
    if (distance(p, s.xyz) < s.w * 0.92) {
      let c = shadowU.vp[i] * vec4f(p + view.sunDir.xyz * 0.25, 1.0);
      let uv = c.xy * vec2f(0.5, -0.5) + 0.5;
      let r = 1.7 / shadowU.params.x;
      var v = textureSampleCompareLevel(shadowTex, shadowCmp, uv + vec2f(r, r), i, c.z);
      v += textureSampleCompareLevel(shadowTex, shadowCmp, uv + vec2f(-r, r), i, c.z);
      v += textureSampleCompareLevel(shadowTex, shadowCmp, uv + vec2f(r, -r), i, c.z);
      v += textureSampleCompareLevel(shadowTex, shadowCmp, uv + vec2f(-r, -r), i, c.z);
      return base * v * 0.25;
    }
  }
  return base;
}
// Phase functions (per steradian) of the three media, for light turned through acos(c):
// - water droplets of 10-100 um: Mie scattering by spheres far larger than the wavelength, a strong forward peak
//   (asymmetry g = 0.85, as for cloud droplets) with a weak backward lobe (the glory and the rainbow ray: 15% of a
//   g = -0.2 lobe), and a second, broader octave for light already scattered more than once inside the plume
//   (Wrenninge et al. 2013, "Oz: The Great and Volumetric");
// - tyre smoke, sub-micron droplets of pyrolysis oil: g = 0.55;
// - mineral dust: g = 0.7 (Dubovik et al. 2002).
fn phWater(c: f32) -> f32 { return mix((hg(c, 0.85) + 0.5 * hg(c, 0.42)) / 1.5, hg(c, -0.2), 0.15); }
fn phSmoke(c: f32) -> f32 { return (hg(c, 0.55) + 0.5 * hg(c, 0.27)) / 1.5; }
fn phDust(c: f32) -> f32 { return (hg(c, 0.7) + 0.5 * hg(c, 0.35)) / 1.5; }
struct LampSum { w: vec3f, s: vec3f, d: vec3f, e: vec3f }   // irradiance (lux) times each medium's phase; e plain
fn lampAdd(sum: ptr<function, LampSum>, e: vec3f, c: f32) {
  (*sum).w += e * phWater(c); (*sum).s += e * phSmoke(c); (*sum).d += e * phDust(c); (*sum).e += e;
}
// The floodlights, headlamps and the rear lamps of the cars around p (Hillaire 2015: local lights in participating
// media, each through the phase at its own scattering angle). soft2: the square of the distance under which a lamp's
// 1/d^2 is held. For a grid cell of side h it is the cell's mean irradiance, not its centre's: the light a lamp puts
// into a cell is at most its intensity times the beam's solid angle Omega, spread over the cell's cross-section, so
// E <= I Omega / h^2, i.e. d^2 >= h^2 / Omega; for a headlamp's beam (about +-10 degrees, 0.1 sr) and the near grid's
// half-metre cells that is 2.5 m^2, taken as 1 m^2 for the wider floodlight beams; 4 m^2 for the far field's 2 m
// cells. (A centre a few centimetres from a lamp would otherwise make the whole cell glow like the lamp itself.)
fn lampsAt(p: vec3f, toCam: vec3f, soft2: f32) -> LampSum {
  var sum: LampSum;
  let level = lightU.head2.y;
  if (level > 0.0 || lightU.head2.z > 0.5) {
    let dim = i32(lightU.head.w);
    let cc = vec2i(floor((p.xz - lightU.head.xy) / lightU.head.z));
    if (cc.x >= 0 && cc.y >= 0 && cc.x < dim && cc.y < dim) {
      let ci = u32(cc.y * dim + cc.x) * ${LIGHTS_PER_CELL / 8}u;
      for (var k = 0u; k < ${LIGHTS_PER_CELL}u; k++) {
        let id = (lightCells[ci + (k >> 3u)][(k >> 1u) & 3u] >> ((k & 1u) * 16u)) & 0xffffu;
        if (id == 0xffffu) { break; }
        let lv = select(level, 1.0, staticLights[id].pos.w < 0.0);
        if (lv <= 0.0) { break; }
        let l = staticLights[id];
        let d3 = l.pos.xyz - p;
        let e = lightIrradiance(l, d3, dot(d3, d3), soft2) * lv;
        if (any(e > vec3f(0.0))) { lampAdd(&sum, e, dot(-normalize(d3), toCam)); }
      }
    }
  }
  let n = i32(lightU.head2.x);
  for (var i = 0; i < n; i++) {
    let l = lightU.dyn[i];
    let d3 = l.pos.xyz - p;
    let e = lightIrradiance(l, d3, dot(d3, d3), soft2);
    if (any(e > vec3f(0.0))) { lampAdd(&sum, e, dot(-normalize(d3), toCam)); }
  }
  // the rear lamps of the cars: the red glow inside the plume a following driver steers by
  let nr = i32(pu.n.x);
  for (var i = 0; i < nr; i++) {
    let d3 = pu.lamp[i * 3].xyz - p;
    let d2 = dot(d3, d3);
    if (d2 > ${LAMP_RANGE * LAMP_RANGE}.0) { continue; }
    let Ld = d3 * inverseSqrt(max(d2, 1e-6));
    let ax = sat(dot(-Ld, pu.lamp[i * 3 + 2].xyz));
    let win = 1.0 - d2 * d2 / ${LAMP_RANGE ** 4}.0;
    lampAdd(&sum, pu.lamp[i * 3 + 1].rgb * (ax * ax * win * win / max(d2, soft2)), dot(-Ld, toCam));
  }
  return sum;
}
// blackbody radiance (nits) at T (K): Planck's law through the CIE 1931 observer (see planckTable)
fn planck(T: f32) -> vec3f {
  let x = clamp((T - ${PLANCK_T0}.0) / ${PLANCK_DT}.0, 0.0, ${PLANCK_N - 1}.0);
  let i = u32(floor(min(x, ${PLANCK_N - 2}.0)));
  // (log-linear: the radiance spans many decades over the table)
  let a = max(pu.planck[i].rgb, vec3f(1e-12)); let b = max(pu.planck[i + 1u].rgb, vec3f(1e-12));
  return select(exp(mix(log(a), log(b), x - f32(i))), vec3f(0.0), T < ${PLANCK_T0}.0);
}`;

// A parcel, and the splash a drop makes: shared with rain.js, which queues its splashes into the same ring. The
// including shader declares queue (array<P>) and ctl (array<atomic<u32>, 8>), and NQ.
const WGSL_SPLASH = /* wgsl */`
struct P { p: vec4f, v: vec4f, a: vec4f, b: vec4f }
fn pushQueue(q: P) {
  let k = atomicAdd(&ctl[4], 1u);
  if (k < NQ) { queue[k] = q; }
}
// The splash of a drop hitting a wet surface. Cossali, Coghe & Marengo (1997) find a drop splashes on a liquid film
// when K = We Oh^-0.4 exceeds 2100 + 5880 H*^1.44 (H* = film depth / drop diameter); below it the drop merges with the
// film. A splash throws a crown of secondary drops about a tenth to a third of the drop's size; a share of the water
// (taken as 20 per cent) leaves in them, with the drop's sliding speed and a few tenths of its impact speed upward and
// out. Returns true if it splashed.
fn splash(p: vec3f, v: vec3f, d: f32, n: f32, nrm: vec3f, film: f32, seed: u32) -> bool {
  let vn = max(-dot(v, nrm), 0.0);
  let we = RHO_W * vn * vn * d / SIG_W;
  let oh = MU_W / sqrt(RHO_W * SIG_W * d);
  let K = we * pow(oh, -0.4);
  let Kc = 2100.0 + 5880.0 * pow(min(film / d, 1.0), 1.44);
  if (K < Kc) { return false; }
  let vt = v + nrm * vn;
  let ns = select(2u, 3u, K > 2.0 * Kc);
  for (var j = 0u; j < ns; j++) {
    var q: P;
    let ds = d * (0.1 + 0.25 * rf(seed + j * 13u));
    let az = 6.2831853 * (f32(j) + rf(seed + j * 17u)) / f32(ns);
    let t = normalize(cross(nrm, vec3f(0.31, 0.0, 0.95)));
    let b = cross(nrm, t);
    let out = (t * cos(az) + b * sin(az));
    q.p = vec4f(p + nrm * 0.004, ds);
    q.v = vec4f(vt * 0.6 + (out * 0.35 + nrm * (0.3 + 0.4 * rf(seed + j * 23u))) * vn, 0.0);
    q.a = vec4f(1.0, 1.5, n * 0.2 / f32(ns) * pow(d / ds, 3.0), rf(seed + j * 29u));
    q.b = vec4f(0.0);
    pushQueue(q);
  }
  return true;
}

`;

const CODE = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_BRDF}
${WGSL_SHADOW_U}
${WGSL_PU}
struct Emit { p: vec4f, v: vec4f, a: vec4f, b: vec4f, c: vec4f, q: vec4f, h: vec4f }
struct D { p: vec4f, a: vec4f, c: vec4f, n: vec4f }
struct FarSrc { a: vec4f, b: vec4f, q: vec4f }
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> pu: PU;
@group(0) @binding(2) var<storage, read_write> parts: array<P>;
@group(0) @binding(3) var<storage, read> emits: array<Emit>;
@group(0) @binding(4) var<storage, read_write> ctl: array<atomic<u32>, 8>;   // 0-3 the indirect draw, 4 queued, 5 queue head
@group(0) @binding(5) var<storage, read_write> drawList: array<D>;
@group(0) @binding(6) var<storage, read_write> acc: array<atomic<u32>>;
@group(0) @binding(7) var<uniform> airU: AirU;
@group(0) @binding(8) var airVel: texture_3d<f32>;
@group(0) @binding(9) var airRep: sampler;
@group(0) @binding(10) var groundTex: texture_2d<f32>;
@group(0) @binding(11) var<uniform> shadowU: ShadowU;
@group(0) @binding(12) var shadowTex: texture_depth_2d_array;
@group(0) @binding(13) var shadowCmp: sampler_comparison;
@group(0) @binding(14) var irrCube: texture_cube<f32>;
@group(0) @binding(15) var lin: sampler;
@group(0) @binding(16) var<uniform> lightU: LightU;
@group(0) @binding(17) var<storage, read> staticLights: array<Light>;
@group(0) @binding(18) var<storage, read> lightCells: array<vec4u>;
@group(0) @binding(19) var<storage, read_write> queue: array<P>;
// the media: med0 = extinction (1/m) of fine mist, coarse mist, smoke, light dust; med1 = dark dust, temperature
// excess (K); far = the far field's water, smoke, light and dark dust. Each read as it stands and written anew.
@group(0) @binding(20) var med0: texture_3d<f32>;
@group(0) @binding(21) var med0Out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(22) var mistOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(23) var<storage, read> farSrc: array<FarSrc>;
@group(0) @binding(24) var farOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(25) var med1: texture_3d<f32>;
@group(0) @binding(26) var med1Out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(27) var farMed: texture_3d<f32>;
@group(0) @binding(28) var farMedOut: texture_storage_3d<rgba16float, write>;
${WGSL_LIGHTS}
${WGSL_AIR}
${WGSL_DROP}
${WGSL_PLIGHT}
const NCPU = ${NCPU}u;
const NQ = ${NQ}u;
const NA = ${NA}u;
const ACC = ${ACC_SCALE}.0;

fn rnd(i: u32, k: u32) -> f32 { return rf(i * 0x9E3779B9u + k * 0x85EBCA6Bu + u32(pu.sim.y) * 0xC2B2AE35u); }
fn rnd3(i: u32, k: u32) -> vec3f { return vec3f(rnd(i, k), rnd(i, k + 1u), rnd(i, k + 2u)); }

// ---------------------------------------------------------------------------------------------------------------
// Emission. Thread i makes the i-th parcel of this frame; its emitter is found by its start index (Emit.v.w).
@compute @workgroup_size(64) fn emit(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (f32(i) >= pu.sim.w) { return; }
  var lo = 0u; var hi = u32(pu.sun.w) - 1u;
  while (lo < hi) { let m = (lo + hi + 1u) >> 1u; if (emits[m].v.w <= f32(i)) { lo = m; } else { hi = m - 1u; } }
  let e = emits[lo];
  let ek = u32(e.p.w + 0.5);
  let s = i * 31u + u32(pu.sim.y) * 7919u;
  let r = rnd3(s, 1u);
  var q: P;
  q.v = vec4f(e.v.xyz, 0.0);
  q.b = vec4f(0.0);
  q.a.w = rnd(s, 9u);
  let U = length(e.v.xyz);
  let f = e.a.xyz; let up = e.b.xyz; let rt = e.c.xyz;
  switch ek {
    case 1u: {
      // Water off a tyre (Weir, Strange & Heffley 1978, FHWA-RD-79-84, through Gaylard et al. 2017): the bow wave and the
      // side waves push large drops out ahead of and beside the contact patch on ballistic paths; the tread's grooves
      // pick water up and throw it off early in the rotation (Weir: under 1 mm to about 4 mm; it leaves at about 30
      // degrees, Symonds 2022); a capillary film released near the top of the tyre makes a very fine spray holding about
      // 1% of what the tread picked up. The parcels are shared out 30 / 45 / 25 and carry 40 / 59 / 1% of the water.
      let R = e.a.w; let w = e.b.w; let vol = e.c.w;
      let hub = e.p.xyz + up * R;
      var d: f32; var share: f32;
      if (r.x < 0.3) {
        // bow and side waves: 3-5 mm drops (Symonds), leaving forward and outward at a fraction of the speed
        d = clamp(lognorm(s + 11u, 2.6e-3, 0.35), 1.0e-3, 5.5e-3);
        share = 0.40 / 0.30;
        let side = select(-1.0, 1.0, r.y < 0.5);
        q.p = vec4f(e.p.xyz + f * (0.12 + 0.15 * r.z) + rt * side * (0.5 * w + 0.03) + up * 0.03, 0.0);
        q.v = vec4f(e.v.xyz * (0.25 + 0.3 * rnd(s, 5u)) + normalize(rt * side * 0.8 + up * 0.35) * U * (0.12 + 0.2 * rnd(s, 6u)), 0.0);
      } else if (r.x < 0.75) {
        // tread pick-up: thrown off tangentially phi = 15-45 degrees up the back of the tyre; a point of the tread there
        // moves at U (1 - cos phi) forward and U sin phi up over the ground
        d = clamp(lognorm(s + 11u, 0.9e-3, 0.5), 0.2e-3, 4.0e-3);
        share = 0.59 / 0.45;
        let ph = radians(15.0 + 30.0 * r.y);
        q.p = vec4f(hub + R * (-f * sin(ph) - up * cos(ph)) + rt * (r.z - 0.5) * w, 0.0);
        q.v = vec4f(e.v.xyz + U * (-f * cos(ph) + up * sin(ph)) + rt * (rnd(s, 5u) - 0.5) * 0.08 * U, 0.0);
      } else {
        // capillary film near the top of the tyre: tens of microns (behind a lorry Shearman, Hoare & Hutton 1998 found
        // mostly drops under 0.1 mm, peaking at the smallest they could measure, 9 um; number mean 87 um)
        d = clamp(lognorm(s + 11u, 40e-6, 0.6), 8e-6, 150e-6);
        share = 0.01 / 0.25;
        let ph = radians(110.0 + 70.0 * r.y);
        q.p = vec4f(hub + R * (-f * sin(ph) - up * cos(ph)) + rt * (r.z - 0.5) * w, 0.0);
        q.v = vec4f(e.v.xyz + U * (-f * cos(ph) + up * sin(ph)), 0.0);
      }
      q.p.w = d;
      q.a = vec4f(1.0, 6.0, vol * share / (0.5236 * d * d * d), q.a.w);
    }
    case 2u: {
      // Water lifted off the road by the floor's suction and thrown out of the diffuser (lane C's source: in the FIA's
      // wet tests at Silverstone in 2023 and Fiorano in 2024 the wheel covers left much of the plume, because the
      // diffuser still threw up a lot of water; the programme was dropped in May 2024). Across the exit, leaving at
      // 30-50% of the car's speed and rising up the ramp at sin(17 deg) of it. The film is torn into drops by the
      // underfloor flow; they start at a few tenths of a millimetre (the 0.2 mm mode Bouchet, Delpech & Palier
      // measured behind a wheel at 80 km/h, 2004) and break up further in the wake.
      let hw = e.a.w; let vol = e.c.w;
      let d = clamp(lognorm(s + 11u, 0.35e-3, 0.6), 30e-6, 2.0e-3);
      let fr = 0.3 + 0.2 * r.x;
      q.p = vec4f(e.p.xyz + f * 0.0 + rt * (2.0 * r.y - 1.0) * hw + up * (0.12 * r.z), d);
      q.v = vec4f(e.v.xyz * fr + up * (0.29 * fr * U * (0.8 + 0.4 * rnd(s, 5u))) + rt * (rnd(s, 6u) - 0.5) * 2.0, 0.0);
      q.a = vec4f(1.0, 6.0, vol / (0.5236 * d * d * d), q.a.w);
    }
    case 3u: {
      // A wheel sliding over a wet road squeezes the film out from under the locked tread (and the water keeps the
      // rubber too cool to smoke: Persson 2006, the flash temperature): drops from the contact patch's sides and
      // rear, low and slow.
      let vol = e.c.w;
      let d = clamp(lognorm(s + 11u, 0.3e-3, 0.7), 20e-6, 2.5e-3);
      let side = select(-1.0, 1.0, r.y < 0.5);
      q.p = vec4f(e.p.xyz + rt * side * (0.15 + 0.1 * r.z) - f * 0.1 + up * 0.03, d);
      q.v = vec4f(e.v.xyz * (0.15 + 0.2 * r.x) + rt * side * (1.0 + 2.5 * rnd(s, 5u)) + up * (0.4 + 1.2 * rnd(s, 6u)), 0.0);
      q.a = vec4f(1.0, 6.0, vol / (0.5236 * d * d * d), q.a.w);
    }
    case 6u: {
      // What a tyre throws out of a gravel bed or off grass. Gravel: rounded river stones about a centimetre across
      // (the FIA's traps want them rounded, not crushed: Pirelli's complaint at Losail in 2025 was that its gravel was
      // sharp), quartz-like at 2650 kg/m^3. Off grass: cut blades and clods of turf.
      let surf = e.b.w;
      let vel = e.v.xyz * (0.25 + 0.3 * r.x) + rt * (r.y - 0.5) * 5.0 + up * (1.5 + 4.5 * r.z) + f * (rnd(s, 5u) - 0.5) * 2.0;
      q.p = vec4f(e.p.xyz + up * 0.05, 0.0);
      q.v = vec4f(vel, 0.0);
      if (surf > 2.5) {
        q.p.w = 0.004 + 0.012 * rnd(s, 6u) * rnd(s, 8u);
        q.a = vec4f(4.0, 5.0 + 3.0 * rnd(s, 7u), 0.0, q.a.w);
      } else if (rnd(s, 6u) < 0.65) {
        // a cut blade of grass: 10-35 mm long (p.w), flat and light; b = its normal, a.z its spin (rad/s)
        q.p.w = 0.01 + 0.025 * rnd(s, 8u);
        q.v = vec4f(vel * 0.7, 0.0);
        q.b = vec4f(normalize(rnd3(s, 20u) - 0.5), 0.0);
        q.a = vec4f(5.0, 5.0 + 3.0 * rnd(s, 7u), (rnd(s, 23u) - 0.5) * 60.0, q.a.w);
      } else {
        // a clod of turf, 1.5-5 cm
        q.p.w = 0.015 + 0.035 * rnd(s, 8u) * rnd(s, 8u);
        q.a = vec4f(6.0, 4.0 + 2.0 * rnd(s, 7u), 0.0, q.a.w);
      }
    }
    case 7u: {
      // Sparks: titanium worn off the skid blocks (titanium since 2015, for the sparks: it burns as it flies). Hot
      // fragments a tenth to a few tenths of a millimetre across, leaving at most of the car's speed.
      let spread = e.a.x; let upv = e.a.y;
      q.p = vec4f(e.p.xyz + vec3f(r.x - 0.5, 0.0, r.y - 0.5) * 0.2 + vec3f(0.0, 0.03, 0.0), 0.0001 + 0.0003 * r.z * r.z);
      q.v = vec4f(e.v.xyz * (0.5 + 0.45 * rnd(s, 5u)) + vec3f(rnd(s, 6u) - 0.5, 0.0, rnd(s, 8u) - 0.5) * spread + vec3f(0.0, 0.4 + rnd(s, 7u) * upv, 0.0), 0.0);
      // burning holds it near titanium's combustion temperature (about 3000 K) for a time that grows with its size
      q.a = vec4f(7.0, 2.0, 2950.0, q.a.w);
      q.b = vec4f(0.0, 0.0, 0.0, 0.12 + 1500.0 * q.p.w * (0.5 + rnd(s, 12u)));
    }
    case 8u: {
      // An exhaust pop: a jet of burning mixture, soot glowing at about 1800 K; a pale core at the pipe, redder behind
      let k = e.a.w;
      let back = 0.03 + k * 0.1; let uj = 4.0 + k * 3.0;
      q.p = vec4f(e.p.xyz - f * back, 0.03 + k * 0.02);
      q.v = vec4f(e.v.xyz - f * uj + vec3f(0.0, 0.3 * k, 0.0), 0.0);
      q.a = vec4f(8.0, 0.045 + 0.04 * r.x, 1900.0 - 250.0 * k, q.a.w);
    }
    default: { return; }
  }
  parts[(u32(pu.sim.z) + i) % NCPU] = q;
}

// Media sources. Thread i puts the i-th share of this frame's sources into the media (the second half of the emitter
// buffer, Emit.v.w = its first share). An emitter's volume is the box it fills over the frame: swept back along the
// car's path over the time step (so a fast car leaves an unbroken trail), across its width (a.w each side), from the
// road to its height (b.w), and h.z behind the point. q: the extinction cross-sections (m^2) of fine mist, coarse
// mist, smoke and light dust it releases this frame; h.x dark dust (m^2), h.y heat (J).
@compute @workgroup_size(64) fn source(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (f32(i) >= pu.misc.y) { return; }
  var lo = 0u; var hi = u32(pu.misc.z) - 1u;
  while (lo < hi) { let m = (lo + hi + 1u) >> 1u; if (emits[${MAXE}u + m].v.w <= f32(i)) { lo = m; } else { hi = m - 1u; } }
  let e = emits[${MAXE}u + lo];
  let nxt = select(pu.misc.y, emits[${MAXE}u + lo + 1u].v.w, lo + 1u < u32(pu.misc.z));
  let k = 1.0 / max(nxt - e.v.w, 1.0) / (AH * AH * AH);
  let s = i * 131u + u32(pu.sim.y) * 7919u + 17u;
  let r = rnd3(s, 1u);
  var pt = e.p.xyz - e.v.xyz * (pu.sim.x * rnd(s, 4u)) + e.c.xyz * ((2.0 * r.x - 1.0) * e.a.w) + e.b.xyz * (0.04 + e.b.w * r.y)
         - e.a.xyz * (e.h.z * r.z);
  // A point inside a car's body (a closed car's wheels are in its bodywork, under the arches) is no place for the air
  // to carry anything: the air there moves with the car (airflow.js), so what was put there would ride along with it.
  // What a tyre throws inside the bodywork leaves through the arches' vents and out at the back: it is put just
  // behind the body instead.
  var lq: vec3f;
  let hit = carHit(pt, &lq);
  if (hit >= 0) { pt -= airU.cars[hit].f.xyz * (airU.cars[hit].r.w - lq.z + 0.3); }
  let ch = array<f32, 6>(e.q.x, e.q.y, e.q.z, e.q.w, e.h.x, e.h.y / 1206.0);
  for (var c = 0u; c < 6u; c++) { if (ch[c] > 0.0) { splat(pt, c, ch[c] * k, s + c * 977u); } }
  // What the tread throws (c.w kg this frame: the dust's mass) leaves it at the speed of the tread where it lets go,
  // 30 degrees up the back of the tyre (Weir et al.: the pick-up leaves early in the rotation): over the road,
  // U (1 - cos 30) forward and U sin 30 up. Fine grains stop within millimetres of air (a 20 um grain's response time
  // is a millisecond), so all of that momentum, relative to the air there, goes into the air.
  if (e.c.w > 0.0) {
    let U = length(e.v.xyz);
    let w = e.v.xyz * 0.134 / max(U, 1e-3) * U + e.b.xyz * (0.5 * U);
    splatPush(pt, (w - airAt(pt)) * (e.c.w * k / RHO_A), s + 4099u);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Splat into the near grid (trilinear; channel-major: 0 water, 1 smoke, 2 light dust, 3 dark dust, 4 heat)
fn splat(p: vec3f, ch: u32, val: f32, seed: u32) {
  if (!airInside(p, 1.5) || val <= 0.0) { return; }
  let c = p / AH - 0.5;
  let i0 = vec3i(floor(c));
  let f = c - vec3f(i0);
  let dither = rf(seed);
  for (var k = 0u; k < 8u; k++) {
    let o = vec3i(i32(k & 1u), i32((k >> 1u) & 1u), i32(k >> 2u));
    let w = select(1.0 - f, f, vec3<bool>(o.x == 1, o.y == 1, o.z == 1));
    let l = airWrap(i0 + o);
    let idx = ch * NA + (u32(l.z) * u32(AN.y) + u32(l.y)) * u32(AN.x) + u32(l.x);
    let x = val * w.x * w.y * w.z * ACC + dither;
    if (x >= 1.0) { atomicAdd(&acc[idx], u32(x)); }
  }
}
// The push of a parcel or a source on the air: a velocity change dv (m/s) of the cell's air, spread trilinearly,
// signed fixed point (two's complement: the sums wrap correctly in u32)
fn splatPush(p: vec3f, dv: vec3f, seed: u32) {
  if (!airInside(p, 1.5) || dot(dv, dv) < 1e-12) { return; }
  let c = p / AH - 0.5;
  let i0 = vec3i(floor(c));
  let f = c - vec3f(i0);
  for (var k = 0u; k < 8u; k++) {
    let o = vec3i(i32(k & 1u), i32((k >> 1u) & 1u), i32(k >> 2u));
    let w = select(1.0 - f, f, vec3<bool>(o.x == 1, o.y == 1, o.z == 1));
    let l = airWrap(i0 + o);
    let idx = (u32(l.z) * u32(AN.y) + u32(l.y)) * u32(AN.x) + u32(l.x);
    let x = dv * (w.x * w.y * w.z * ACC);
    let r = rf(seed + k * 31u);
    for (var j = 0u; j < 3u; j++) {
      let xi = i32(floor(x[j] + r));
      if (xi != 0) { atomicAdd(&acc[(6u + j) * NA + idx], bitcast<u32>(xi)); }
    }
  }
}
${WGSL_SPLASH}
// what a solid bit, lit (albedo a, facing the sun f), sends back (nits)
fn litSolid(p: vec3f, alb: vec3f, toCam: vec3f, facing: f32) -> vec3f {
  let irr = textureSampleLevel(irrCube, lin, normalize(vec3f(0.0, 1.0, 0.0) + toCam * 0.5), 0.0).rgb;
  let ls = lampsAt(p, toCam, 0.3);
  return alb * (irr + (view.sunColor.rgb * sunVis(p) * facing + ls.e * 0.5) / PI);
}
fn pushDraw(p: vec3f, w: f32, vel: vec3f, kind: f32, col: vec3f, op: f32, n: vec4f) {
  let k = atomicAdd(&ctl[1], 1u);
  if (k >= ${MAXD}u) { atomicSub(&ctl[1], 1u); return; }
  drawList[k] = D(vec4f(p, w), vec4f(vel, kind), vec4f(col, op), n);
}

// ---------------------------------------------------------------------------------------------------------------
@compute @workgroup_size(64) fn step(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= ${N}u) { return; }
  var q = parts[i];
  if (q.a.y <= 0.0) { return; }
  let dt = pu.sim.x;
  let kind = u32(q.a.x + 0.5);
  let seed = i * 0x2545F491u + u32(pu.sim.y) * 0x9E3779B9u;
  q.v.w += dt;
  if (q.v.w >= q.a.y) { parts[i].a.y = 0.0; return; }
  var p = q.p.xyz; var v = q.v.xyz;
  let ua = airAt(p);
  let wind = airU.wind.xyz;
  let gr = groundAt(p.xz);
  let toCam = view.camPos.xyz - p;
  let dist = length(toCam);
  let tc = toCam / max(dist, 1e-3);
  // Turbulent dispersion: the air seen by a parcel is the resolved field plus a random eddy velocity, redrawn every
  // eddy lifetime (Gosman & Ioannides 1981's eddy-interaction model). Its spread is 40 per cent of the wake's
  // velocity (turbulence intensity behind an open-wheel car exceeds 40%: Wilson, Dominy & Straker 2008) plus the
  // atmosphere's own half a metre per second; an eddy lives about 0.5 m over its speed.
  var uf = ua;
  if (kind == 1u) {
    q.b.w -= dt;
    if (q.b.w <= 0.0) {
      let sg = 0.4 * length(ua - wind) + 0.5;
      q.b = vec4f(vec3f(gauss2(seed), gauss2(seed + 3u).x) * sg, clamp(0.5 / sg, 0.03, 1.0));
    }
    // (near the road the wall damps the vertical eddies: they scale with the height in the surface layer)
    uf = ua + q.b.xyz * vec3f(1.0, sat((p.y - gr.x) / 0.5), 1.0);
  }
  switch kind {
    case 1u: {
      // ---- water
      var d = q.p.w; var n = q.a.z;
      let ur = length(v - uf);
      let tau = dragTau(d, RHO_W, ur, dropShape(d));
      let v0 = v;
      v = dragStep(v, uf, tau, dt, GRAV);
      // the drag it felt, given back to the air (airflow.js): - n m dv_drag / (rho_a V_cell)
      splatPush(p, (v0 + GRAV * dt - v) * (n * RHO_W * 0.5236 * d * d * d / (RHO_A * AH * AH * AH)), seed + 500u);
      // Secondary breakup: above a critical Weber number We = rho_a u^2 d / sigma of about 12 (corrected for viscosity,
      // We_c (1 + 1.077 Oh^1.6)) the air tears a drop apart, after an initiation time of 1.9 (We - We_c)^-0.25
      // (1 + 2.2 Oh^1.6) in units of d / u sqrt(rho_l / rho_a) (Pilch & Erdman 1987). In bag breakup the film of the bag
      // shatters into drops a few per cent of the parent's size (SMD / d0 of 0.04-0.055; Kulkarni 2023 after Chou &
      // Faeth 1998) and the rim into larger ones, about a third of it: a parcel becomes one or the other, half the time
      // each, keeping its water.
      let ur2 = length(v - uf);
      let we = RHO_A * ur2 * ur2 * d / SIG_W;
      let oh = MU_W / sqrt(RHO_W * SIG_W * d);
      let wec = 12.0 * (1.0 + 1.077 * pow(oh, 1.6));
      if (we > wec && ur2 > 0.1) {
        let tini = 1.9 * pow(we - wec, -0.25) * (1.0 + 2.2 * pow(oh, 1.6)) * d / ur2 * 28.87;
        if (rf(seed + 101u) < dt / max(tini, dt)) {
          let dn = select(d * 0.3, d * 0.045, rf(seed + 103u) < 0.5) * exp(0.3 * gauss2(seed + 107u).x);
          n *= pow(d / dn, 3.0);
          d = max(dn, 4e-6);
        }
      }
      // Evaporation: the d^2 law, d(d^2)/dt = -8 D_v (rho_vs / rho_w)(1 - RH), sped up by the air flowing past the drop
      // (Ranz & Marshall 1952: Sh = 2 + 0.6 Re^1/2 Sc^1/3). D_v = 2.5e-5 m^2/s, rho_vs = 12.8 g/m^3 at 15 C; in rain
      // the air is nearly saturated, so a 20 um drop lasts a few seconds and a 100 um one a minute.
      let re = RHO_A * ur2 * d / MU_A;
      let d2 = d * d - 8.0 * 2.5e-5 * 1.28e-5 * (1.0 - pu.sun.z) * (1.0 + 0.3 * sqrt(re) * 0.843) * dt;
      // A drop that has broken up or dried below 0.15 mm has become mist: it follows the air (its response time is
      // under a tenth of a second) and is part of the media field, whose sources already hold the mist the tyres and
      // the floor make, breakup included (see the emitters in game.js). It leaves the parcels.
      if (d2 < 2.25e-8) { parts[i].a.y = 0.0; return; }
      d = sqrt(d2);
      p += v * dt;
      // the road: it splashes or merges with the film
      if (p.y < gr.x) {
        let film = select(0.0, pu.sun.y, gr.y < 1.5);
        splash(vec3f(p.x, gr.x, p.z), v, d, n, vec3f(0.0, 1.0, 0.0), film, seed + 200u);
        parts[i].a.y = 0.0; return;
      }
      // a car: the water lands on it
      var lq: vec3f;
      if (carHit(p, &lq) >= 0) { parts[i].a.y = 0.0; return; }
      if (!airInside(p, 0.0) && d < 3e-4) { parts[i].a.y = 0.0; return; }
      q.p = vec4f(p, d); q.v = vec4f(v, q.v.w); q.a.z = n;
      // the larger drops, near enough to show, are drawn as streaks (lit as lenses: the sky around them, the sun and the
      // lamps through the droplet phase function)
      if (d > 2.5e-4 && dist < 35.0) {
        let ls = lampsAt(p, tc, 0.3);
        let col = ls.w + view.sunColor.rgb * sunVis(p) * phWater(dot(-view.sunDir.xyz, tc));
        // (a parcel of many drops: a few of its drops at most are near enough to be seen as one)
        pushDraw(p, d, v, 1.0, col, min(n, 2.0), vec4f(0.0));
      }
    }
    case 4u, 6u: {
      // ---- stones and clods: ballistic, with the drag of natural grains (about 1.3 times a sphere's: Dietrich 1982)
      let d = q.p.w;
      let rho = select(2650.0, 1500.0, kind == 6u);     // quartz; moist topsoil's bulk density
      let ur = length(v - ua);
      v = dragStep(v, ua, dragTau(d, rho, ur, 1.3), dt, GRAV);
      p += v * dt;
      let r = 0.5 * d;
      if (p.y < gr.x + r) {
        p.y = gr.x + r;
        // bounce: normal restitution and Coulomb friction (rock on gravel or soil, about 0.2-0.35; on hard ground about
        // 0.5: the rockfall measurements of Chau, Wong & Wu 2002); resting, it rolls and slides to a stop
        let soft = gr.y > 1.5;
        let e = select(select(0.45, 0.2, soft), 0.1, kind == 6u);
        let mu = select(0.4, 0.7, soft);
        if (v.y < -0.3) {
          let vn = -v.y;
          var vt = vec3f(v.x, 0.0, v.z);
          let lt = length(vt);
          vt *= max(0.0, 1.0 - mu * (1.0 + e) * vn / max(lt, 1e-4));
          v = vt + vec3f(0.0, e * vn, 0.0);
        } else {
          v.y = 0.0;
          let lt = length(v);
          v *= max(0.0, lt - mu * 9.81 * dt) / max(lt, 1e-4);
        }
      }
      q.p = vec4f(p, d); q.v = vec4f(v, q.v.w);
      if (dist < 120.0) {
        let alb = select(vec3f(0.42, 0.39, 0.34), vec3f(0.16, 0.12, 0.08), kind == 6u);
        let col = litSolid(p, alb, tc, 0.5);
        pushDraw(p, d, v, select(4.0, 6.0, kind == 6u), col, sat(q.a.y - q.v.w), vec4f(0.0));
      }
    }
    case 5u: {
      // ---- a grass cutting: a flat plate a few mm wide (a quarter of its length) and 0.25 mm thick, of fresh leaf
      // (about 900 kg/m^3). The air pushes on its face with a flat plate's broadside drag (C_N 1.17, Hoerner 1965) and
      // barely along it (skin friction, 0.05), so an inclined blade glides as well as falls; the pressure acts ahead
      // of its centre and turns it broadside, overshooting into the fluttering and tumbling of falling plates (Andersen,
      // Pesavento & Wang 2005). It falls broadside at about 1.7 m/s.
      let L = q.p.w;
      var nrm = q.b.xyz;
      let area = L * L * 0.25;
      let m = area * 0.25e-3 * 900.0;
      let urel = v - uf;
      let un = dot(urel, nrm);
      let ut = urel - un * nrm;
      let F = -0.5 * RHO_A * area * (1.17 * abs(un) * un * nrm + 0.05 * length(ut) * ut);
      v = v + dt * (F / m + GRAV);
      // spin: torque toward broadside ~ rho u^2 A L sin 2a / 4, about the axis n x u; damped by the air
      let ur = length(urel);
      var om = q.a.z;
      if (ur > 0.05) {
        let ud = urel / ur;
        let ax = cross(nrm, ud * sign(un));
        let s2 = length(ax);
        let I = m * L * L / 12.0;
        om += dt * (0.25 * RHO_A * ur * ur * area * L * s2 / I - 2.0 * ur / L * om);
        if (s2 > 1e-3) {
          let k = ax / s2;
          let a = om * dt;
          nrm = nrm * cos(a) + cross(k, nrm) * sin(a) + k * dot(k, nrm) * (1.0 - cos(a));
        }
      }
      om = clamp(om, -150.0, 150.0);
      p += v * dt;
      if (p.y < gr.x + 0.002) { p.y = gr.x + 0.002; v = vec3f(0.0); nrm = vec3f(0.0, 1.0, 0.0); om = 0.0; }
      q.p = vec4f(p, L); q.v = vec4f(v, q.v.w); q.b = vec4f(normalize(nrm), 0.0); q.a.z = om;
      if (dist < 90.0) {
        // a leaf: green, and as translucent as it is reflective (leaf transmittance and reflectance are similar)
        let col = litSolid(p, vec3f(0.10, 0.16, 0.05), tc, 0.5 + 0.5 * abs(dot(nrm, view.sunDir.xyz)));
        pushDraw(p, L, v, 5.0, col, sat(q.a.y - q.v.w), vec4f(nrm, L * 0.25));
      }
    }
    case 7u: {
      // ---- spark: a titanium droplet (4500 kg/m^3) under drag and gravity, burning, then cooling by convection
      // (Ranz-Marshall: Nu = 2 + 0.6 Re^1/2 Pr^1/3, air at about 1000 K: k = 0.066 W/m K) and radiation (emissivity of
      // its oxide 0.7). Its colour and brightness are its temperature's (planck).
      let d = q.p.w;
      let ur = length(v - ua);
      v = dragStep(v, ua, dragTau(d, 4500.0, ur, 1.0), dt, GRAV);
      p += v * dt;
      if (p.y < gr.x + 0.001) {
        p.y = gr.x + 0.001;
        if (v.y < 0.0) { v = vec3f(v.x * 0.7, -0.35 * v.y, v.z * 0.7); }
      }
      var T = q.a.z;
      q.b.w -= dt;
      if (q.b.w <= 0.0) {
        let re = RHO_A * ur * d / MU_A;
        let h = (2.0 + 0.6 * sqrt(re) * 0.89) * 0.066 / d;
        let loss = h * (T - 290.0) + 0.7 * 5.67e-8 * (T * T * T * T - 7.0e9);
        T -= loss * 6.0 / (4500.0 * 700.0 * d) * dt;
      }
      if (T < 750.0) { parts[i].a.y = 0.0; return; }
      q.p = vec4f(p, d); q.v = vec4f(v, q.v.w); q.a.z = T;
      pushDraw(p, d, v, 7.0, planck(T) * 0.7, 0.0, vec4f(0.0));
    }
    case 8u: {
      // ---- exhaust flame: a blob of glowing soot carried off by the air (relaxing to it within some 20 ms), cooling
      // and thinning fast; a sooty flame a few centimetres thick has an emissivity of a few tenths
      let s = q.v.w / q.a.y;
      v = ua + (v - ua) * exp(-dt / 0.02);
      p += v * dt;
      let T = q.a.z * (1.0 - 0.35 * s);
      q.p = vec4f(p, q.p.w); q.v = vec4f(v, q.v.w);
      pushDraw(p, q.p.w * (1.0 + 0.7 * s), v, 8.0, planck(T) * (0.35 * (1.0 - s)), 0.0, vec4f(0.0));
    }
    default: { parts[i].a.y = 0.0; return; }
  }
  parts[i] = q;
}

// the splash queue into its ring
@compute @workgroup_size(64) fn flush(@builtin(global_invocation_id) gid: vec3u) {
  let n = min(atomicLoad(&ctl[4]), NQ);
  if (gid.x >= n) { return; }
  parts[NCPU + (atomicLoad(&ctl[5]) + gid.x) % NQ] = queue[gid.x];
}
@compute @workgroup_size(1) fn ctlNext() {
  let n = min(atomicLoad(&ctl[4]), NQ);
  atomicStore(&ctl[5], (atomicLoad(&ctl[5]) + n) % NQ);
  atomicStore(&ctl[4], 0u);
}
@compute @workgroup_size(1) fn ctlReset() { atomicStore(&ctl[1], 0u); }

// ---------------------------------------------------------------------------------------------------------------
// The media, carried by the air. Per cell: the media where the air now in the cell was a step ago (a second-order
// backtrace through the solved field, as the air advects itself: Stam 1999), spread by the eddies the grid cannot
// resolve, settling through the air, evaporating, plus this frame's sources.
// - Unresolved turbulence: an eddy diffusivity of Smagorinsky's form, nu_t = (C_s Delta)^2 |S| from the resolved
//   strain rate (C_s = 0.17, Lilly 1967; Delta the cell), over a turbulent Schmidt number of 0.7 (Tominaga & Stathopoulos
//   2007's review of dispersion modelling), plus the surface layer's own 0.1 m^2/s in a rain-day breeze. That holds for
//   eddies a little smaller than a cell; a car's wake also carries eddies of its own size, fed by its velocity defect
//   and decaying with it: a mixing length of half a metre (a quarter of the car's width) at a turbulence intensity of
//   40% of the defect (over 40% measured behind a race car: Wilson, Dominy & Straker 2008), K = 0.2 m |u - u_wind|.
//   Behind a car at speed that is 1-2 m^2/s: a plume rises and widens by a metre or two a second.
// - Settling: each class falls through the air at its terminal speed (the drift-flux description of a dispersed
//   phase whose response time is far below the flow's): fine mist, drops of about 40 um, at Stokes' rho_w g d^2 / 18 mu
//   = 0.05 m/s; coarse mist, about 0.25 mm, at Gunn & Kinzer's 0.95 m/s; mineral dust of the light beds (sand and
//   gravel fines, quartz, about 30 um) at 0.07 m/s and soil dust (about 20 um) at 0.03 m/s; smoke not at all. What
//   settles out of the lowest cell lands on the road and leaves the air.
// - Evaporation of the fine mist by the d^2 law (see the parcels' step): its cross-section lasts d^2 / (8 D_v
//   (rho_vs / rho_w)(1 - RH)), some 20 s in rain-saturated air (RH 0.97), 2.5 s in a dry 75%.
const WS0 = vec4f(0.05, 0.95, 0.0, 0.07);
const WS1 = vec4f(0.03, 0.0, 0.0, 0.0);
struct Med { a: vec4f, b: vec4f }
fn medAt(q: vec3f) -> Med {
  let uv = q / AH / vec3f(AN);
  return Med(textureSampleLevel(med0, airRep, uv, 0.0), textureSampleLevel(med1, airRep, uv, 0.0));
}
fn cellOfA(id: vec3u) -> vec3i { let o = vec3i(airU.org.xyz); return o + airWrap(vec3i(id) - o); }
fn velT(g: vec3i, d: vec3i) -> vec3f {
  let o = vec3i(airU.org.xyz);
  return textureLoad(airVel, airWrap(clamp(g + d, o, o + AN - 1)), 0).xyz;
}
// The road. A cell whose centre is under it holds no air, but it is not left empty: it repeats the lowest cell of
// air above it (a ghost cell, a zero gradient through the wall), so that the interpolation of the backtrace, of the
// diffusion and of the drawing next to the road never mixes in an empty cell (that leaks the media into the ground
// at every step), and what a source puts into it is the lowest air cell's.
fn sourceAt(l: vec3i) -> vec4f {
  let idx = (u32(l.z) * u32(AN.y) + u32(l.y)) * u32(AN.x) + u32(l.x);
  return vec4f(f32(atomicLoad(&acc[idx])), f32(atomicLoad(&acc[NA + idx])), f32(atomicLoad(&acc[2u * NA + idx])), f32(atomicLoad(&acc[3u * NA + idx]))) / ACC;
}
fn sourceAt1(l: vec3i) -> vec4f {
  let idx = (u32(l.z) * u32(AN.y) + u32(l.y)) * u32(AN.x) + u32(l.x);
  return vec4f(f32(atomicLoad(&acc[4u * NA + idx])), f32(atomicLoad(&acc[5u * NA + idx])), 0.0, 0.0) / ACC;
}
// The bow of a car. In the car's frame the air ahead of a bluff body slows to a stagnation point and turns aside, so
// the mist it meets is carried round the body, not ahead of it; in the ground frame the air is pushed forward only
// within about a body radius of the nose (potential flow past a sphere: U (R/x)^3 on the axis, an eighth of U one
// radius out). On the half-metre grid the body's forcing (its 0.35 m margin) and the pressure projection spread that
// push over two metres, and a medium advected by it rides along in front of the nose as a standing bubble (in rain at
// night it sat lit 160 kcd-bright by the car's own headlamps a metre or two ahead of them). So, for the media only,
// the forward part of the air's motion ahead of each nose is taken off, fading out two metres ahead; the mist stays
// where it hangs, the nose sweeps into it, and what it sweeps is dropped with the body's cells (the share that would
// spill round the sides is small next to what the car's own tyres throw).
fn bowFree(p: vec3f, u: vec3f) -> vec3f {
  var o = u;
  let n = i32(airU.wind.w);
  for (var k = 0; k < n; k++) {
    let c = airU.cars[k];
    let d = p - c.p.xyz;
    let l = vec3f(dot(d, c.r.xyz), dot(d, c.u.xyz), -dot(d, c.f.xyz));
    let ahead = -c.v.w - l.z;
    if (ahead > -0.5 && ahead < 2.0 && abs(l.x) < c.b.x + 0.5 && l.y > -0.5 && l.y < c.u.w + 0.5) {
      o -= c.f.xyz * (max(dot(o - airU.wind.xyz, c.f.xyz), 0.0) * min(1.0 - ahead / 2.0, 1.0));
    }
  }
  return o;
}
@compute @workgroup_size(4, 4, 4) fn media(@builtin(global_invocation_id) id: vec3u) {
  if (any(vec3i(id) >= AN)) { return; }
  let g0 = cellOfA(id);
  let o = vec3i(airU.org.xyz);
  let gy = groundAt((vec2f(g0.xz) + 0.5) * AH).x;
  // the cell this one stands for: itself, or the lowest air cell above it
  let lift = max(i32(floor(gy / AH - 0.5)) + 1 - g0.y, 0);
  let g = g0 + vec3i(0, lift, 0);
  let p = (vec3f(g) + 0.5) * AH;
  let e = min(g - o, o + AN - 1 - g);
  var a = vec4f(0.0); var b = vec4f(0.0);
  let po = vec3i(airU.prev.xyz);
  let dt = pu.sim.x;
  // (nothing inside a car's body: the media flow round it)
  var lq: vec3f;
  let inCar = carHit(p, &lq) >= 0;
  if (!inCar && lift <= 3 && e.y >= 0 && pu.misc.x < 0.5 && airU.prm.w < 0.5 && all(g >= po) && all(g < po + AN)) {
    let u0 = bowFree(p, textureLoad(airVel, airWrap(g), 0).xyz);
    let ph = p - 0.5 * dt * u0;
    let um = bowFree(ph, textureSampleLevel(airVel, airRep, ph / AH / vec3f(AN), 0.0).xyz);
    let pd = p - dt * um;
    let cd = pd / AH - airU.prev.xyz;
    if (all(cd >= vec3f(1.5)) && all(cd <= vec3f(AN) - 1.5)) {
      let c = medAt(pd);
      let xp = medAt(pd + vec3f(AH, 0.0, 0.0)); let xm = medAt(pd - vec3f(AH, 0.0, 0.0));
      let zp = medAt(pd + vec3f(0.0, 0.0, AH)); let zm = medAt(pd - vec3f(0.0, 0.0, AH));
      let yp = medAt(pd + vec3f(0.0, AH, 0.0));
      var ym = medAt(pd - vec3f(0.0, AH, 0.0));
      // (the road: nothing diffuses through it)
      if (pd.y - AH < groundAt(pd.xz).x) { ym = c; }
      // the resolved strain rate |S| = sqrt(2 S:S)
      let gx = (velT(g, vec3i(1, 0, 0)) - velT(g, vec3i(-1, 0, 0))) / (2.0 * AH);
      let gyv = (velT(g, vec3i(0, 1, 0)) - velT(g, vec3i(0, -1, 0))) / (2.0 * AH);
      let gz = (velT(g, vec3i(0, 0, 1)) - velT(g, vec3i(0, 0, -1))) / (2.0 * AH);
      let s2 = 2.0 * (gx.x * gx.x + gyv.y * gyv.y + gz.z * gz.z) + sq(gx.y + gyv.x) + sq(gx.z + gz.x) + sq(gyv.z + gz.y);
      // (held below the explicit scheme's limit, K dt / h^2 < 1/6)
      let K = min((0.0289 * AH * AH * sqrt(s2) + 0.2 * length(u0 - airU.wind.xyz)) / 0.7 + 0.1, 0.15 * AH * AH / dt);
      let kl = dt * K / (AH * AH);
      a = c.a + kl * (xp.a + xm.a + zp.a + zm.a + yp.a + ym.a - 6.0 * c.a) + (dt / AH) * WS0 * (yp.a - c.a);
      b = c.b + kl * (xp.b + xm.b + zp.b + zm.b + yp.b + ym.b - 6.0 * c.b) + (dt / AH) * WS1 * (yp.b - c.b);
      // evaporation of the fine mist (the d^2 law for 40 um drops)
      a.x *= max(1.0 - dt * 8.0 * 2.5e-5 * 1.28e-5 * max(1.0 - pu.sun.z, 0.0) / 1.6e-9, 0.0);
      // the hot gas loses its excess to the cooler air it does not mix with as well (radiation and the cold, wet road),
      // over some ten seconds
      b.y *= exp(-dt / 10.0);
      // Turbulent deposition onto the road (the wet surface keeps every drop it is hit by). Drops of tens of microns
      // are in the inertia-moderated regime (tau+ = tau_p u*^2 / nu in the hundreds behind a car), where the
      // deposition velocity is about 0.13 u* (Wood 1981, J. Aerosol Sci. 12; Papavergos & Hedley 1984, Chem. Eng. Res.
      // Des. 62); u* from the log law over wet asphalt (z0 about 2 mm) at the first cell's 0.25 m, kappa / ln(z / z0)
      // = 0.4 / 4.8 of the air's speed there. In the wake the air runs at tens of m/s over the road and takes some
      // 0.3 m/s of mist down with it; in still air a few cm/s. The smoke's sub-micron soot is in the diffusion regime
      // and stays. Through the lowest air cell only, over its height.
      if (g.y == i32(floor(gy / AH - 0.5)) + 1) {
        let vd = 0.13 * 0.083 * length(u0);
        let kd = exp(-dt * vd / AH);
        a *= vec4f(kd, kd, 1.0, kd); b.x *= kd;
      }
    }
  }
  // this frame's sources: the cell's own and, for the lowest air cell, those put into the ghost cells under it
  if (!inCar && lift <= 3 && e.y >= 0) {
    a += sourceAt(airWrap(g)); b += sourceAt1(airWrap(g));
    let gb = i32(floor(gy / AH - 0.5));
    if (g.y == gb + 1) {
      for (var k = 1; k <= 2; k++) { let l = airWrap(g - vec3i(0, k, 0)); a += sourceAt(l); b += sourceAt1(l); }
    }
  }
  // (the outer two cells fade out, where the box wraps around)
  let edge = select(sat(f32(min(e.x, min(e.z, e.y + 2)) - 1) / 2.0), 0.0, lift > 3 || e.y < 0);
  textureStore(med0Out, vec3i(id), min(max(finite4(a, vec4f(0.0)), vec4f(0.0)), vec4f(6.0e4)) * edge);
  textureStore(med1Out, vec3i(id), min(max(finite4(b, vec4f(0.0)), vec4f(0.0)), vec4f(6.0e4)) * edge);
}

// The light the media scatter toward the camera, per metre (W/m^3 sr, as nits per metre), and their extinction.
// Albedo: water 1 (it hardly absorbs visible light); tyre smoke 0.85 (white-grey); dust the bed's colour.
const ALB_SMOKE = vec3f(0.85);
const ALB_DUSTL = vec3f(0.60, 0.54, 0.44);
const ALB_DUSTD = vec3f(0.36, 0.31, 0.21);
fn mediumLight(p: vec3f, s: vec4f, tSun: f32, tSky: f32, soft2: f32) -> vec3f {
  let toCam = normalize(view.camPos.xyz - p);
  let L = view.sunDir.xyz;
  let c = dot(-L, toCam);
  let sunE = view.sunColor.rgb * (sunVis(p) * tSun);
  let dust = s.z * ALB_DUSTL + s.w * ALB_DUSTD;
  var o = sunE * (s.x * phWater(c) + s.y * ALB_SMOKE * phSmoke(c) + dust * phDust(c));
  // the sky and the ground's light, isotropically (the probe holds E / pi for each hemisphere)
  let amb = 0.5 * (textureSampleLevel(irrCube, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb + textureSampleLevel(irrCube, lin, vec3f(0.0, -1.0, 0.0), 0.0).rgb);
  o += amb * tSky * (s.x + s.y * ALB_SMOKE + dust);
  let ls = lampsAt(p, toCam, soft2);
  o += ls.w * s.x + ls.s * s.y * ALB_SMOKE + ls.d * dust;
  return o;
}
@compute @workgroup_size(4, 4, 4) fn light(@builtin(global_invocation_id) id: vec3u) {
  if (any(vec3i(id) >= AN)) { return; }
  let m0 = textureLoad(med0, vec3i(id), 0);
  let m1 = textureLoad(med1, vec3i(id), 0);
  let s = vec4f(m0.x + m0.y, m0.z, m0.w, m1.x);
  let st = s.x + s.y + s.z + s.w;
  if (st < 1e-4) { textureStore(mistOut, vec3i(id), vec4f(0.0)); return; }
  let g = cellOfA(id);
  let p = (vec3f(g) + 0.5) * AH;
  // The plume shades itself: optical depth toward the sun (four steps of 0.6 m), and the sky's light, which arrives
  // from the whole sky, through the medium above and around (two steps of 0.75 m up, two of 1 m to each of four
  // sides, weighted as an overcast sky's radiance by elevation: the zenith three times the horizon, Moon & Spencer 1942)
  let L = view.sunDir.xyz;
  var tauS = 0.0;
  for (var k = 1; k <= 4; k++) {
    let d = medAt(p + L * (0.6 * f32(k)));
    tauS += (dot(d.a, vec4f(1.0)) + d.b.x) * 0.6;
  }
  var tauU = 0.0;
  for (var k = 1; k <= 2; k++) {
    let d = medAt(p + vec3f(0.0, 0.75 * f32(k), 0.0));
    tauU += (dot(d.a, vec4f(1.0)) + d.b.x) * 0.75;
  }
  var tSide = 0.0;
  for (var k = 0; k < 4; k++) {
    let dir = vec3f(select(0.0, select(-0.94, 0.94, k == 0), k < 2), 0.34, select(0.0, select(-0.94, 0.94, k == 2), k >= 2));
    let d1 = medAt(p + dir); let d2 = medAt(p + dir * 2.0);
    let t = (dot(d1.a + d2.a, vec4f(1.0)) + d1.b.x + d2.b.x);
    tSide += 0.6 * exp(-t) + 0.4 * exp(-0.5 * t);
  }
  // (multiple scattering carries light deeper than the single-scattering transmittance: Wrenninge's octaves, the
  // second at half the extinction)
  let tSun = 0.6 * exp(-tauS) + 0.4 * exp(-0.5 * tauS);
  let tSky = 0.6 * (0.6 * exp(-tauU) + 0.4 * exp(-0.5 * tauU)) + 0.4 * tSide * 0.25;
  textureStore(mistOut, vec3i(id), vec4f(min(mediumLight(p, s, tSun, tSky, 1.0) / ${MIST_SCALE}.0, vec3f(6.0e4)), st));
}

// ---------------------------------------------------------------------------------------------------------------
// The far field: the same media (water, smoke, light and dark dust) on 2 m cells over 192 x 24 x 192 m, for the cars
// beyond the air box. No air is solved out there: the media drift with the wind, spread at the eddy diffusivity of a
// car's far wake and the stirred air over a busy straight (1.5 m^2/s: a plume spreads over the width of the track,
// some 15 m, within a few tens of seconds, as the mist of a wet race fills a straight),
// settle and evaporate as near. Each car beyond the box lays its share of the frame as a Gaussian tube along the
// stretch of road it covered (FarSrc: a = start, lateral spread; b = end, vertical spread; q = cross-sections, m^2),
// at the height and spread its wake has lifted the near plumes to.
const FN3 = vec3i(${FAR_N[0]}, ${FAR_N[1]}, ${FAR_N[2]});
const FH = ${FAR_H.toFixed(1)};
const WSF = vec4f(0.2, 0.0, 0.07, 0.03);
fn farAt(q: vec3f) -> vec4f { return textureSampleLevel(farMed, airRep, q / FH / vec3f(FN3), 0.0); }
fn farCell(id: vec3u) -> vec3i { let o = vec3i(pu.far.xyz); return o + (((vec3i(id) - o) % FN3) + FN3) % FN3; }
@compute @workgroup_size(4, 4, 4) fn farMedia(@builtin(global_invocation_id) id: vec3u) {
  if (any(vec3i(id) >= FN3)) { return; }
  let g = farCell(id);
  let p = (vec3f(g) + 0.5) * FH;
  let dt = pu.sim.x;
  var c = vec4f(0.0);
  let po = vec3i(pu.near.xyz);
  if (pu.near.w > 0.5 && pu.misc.x < 0.5 && all(g >= po) && all(g < po + FN3)) {
    let pd = p - dt * airU.wind.xyz;
    let cd = pd / FH - pu.near.xyz;
    if (all(cd.xz >= vec2f(1.5)) && all(cd.xz <= vec2f(FN3.xz) - 1.5)) {
      let c0 = farAt(pd);
      let up = select(vec4f(0.0), farAt(pd + vec3f(0.0, FH, 0.0)), cd.y < f32(FN3.y) - 1.5);
      let dn = select(c0, farAt(pd - vec3f(0.0, FH, 0.0)), cd.y > 1.5);
      let lap = farAt(pd + vec3f(FH, 0.0, 0.0)) + farAt(pd - vec3f(FH, 0.0, 0.0)) + farAt(pd + vec3f(0.0, 0.0, FH)) + farAt(pd - vec3f(0.0, 0.0, FH)) + up + dn - 6.0 * c0;
      c = c0 + (dt * 1.5 / (FH * FH)) * lap + (dt / FH) * WSF * (up - c0);
      c.x *= max(1.0 - dt * 8.0 * 2.5e-5 * 1.28e-5 * max(1.0 - pu.sun.z, 0.0) / 1.6e-9, 0.0);
    }
  }
  let n = u32(pu.far.w);
  for (var k = 0u; k < n; k++) {
    let f = farSrc[k];
    let seg = f.b.xyz - f.a.xyz;
    let L2 = max(dot(seg, seg), 1e-6);
    let e = p - f.a.xyz - seg * clamp(dot(p - f.a.xyz, seg) / L2, 0.0, 1.0);
    let sl = f.a.w; let sy = f.b.w;
    let r2 = (e.x * e.x + e.z * e.z) / (sl * sl) + e.y * e.y / (sy * sy);
    if (r2 > 12.0) { continue; }
    c += f.q * (exp(-0.5 * r2) / (6.2832 * sl * sy * (sqrt(L2) + 2.5066 * sl)));
  }
  let ef = min(g - vec3i(pu.far.xyz), vec3i(pu.far.xyz) + FN3 - 1 - g);
  textureStore(farMedOut, vec3i(id), min(max(finite4(c, vec4f(0.0)), vec4f(0.0)), vec4f(6.0e4)) * sat(f32(min(ef.x, ef.z) - 1) / 2.0));
}
@compute @workgroup_size(4, 4, 4) fn farLight(@builtin(global_invocation_id) id: vec3u) {
  if (any(vec3i(id) >= FN3)) { return; }
  let s = textureLoad(farMed, vec3i(id), 0);
  let st = s.x + s.y + s.z + s.w;
  if (st < 1e-4) { textureStore(farOut, vec3i(id), vec4f(0.0)); return; }
  let p = (vec3f(farCell(id)) + 0.5) * FH;
  // (the medium above and around shades it from the sky, as near)
  let tU = farAt(p + vec3f(0.0, FH, 0.0));
  let tL = farAt(p + vec3f(FH, 0.0, 0.0)) + farAt(p - vec3f(FH, 0.0, 0.0)) + farAt(p + vec3f(0.0, 0.0, FH)) + farAt(p - vec3f(0.0, 0.0, FH));
  let t = 0.6 * exp(-0.75 * dot(tU, vec4f(1.0)) * FH) + 0.4 * exp(-0.75 * 0.25 * dot(tL, vec4f(1.0)) * FH);
  textureStore(farOut, vec3i(id), vec4f(min(mediumLight(p, s, t, t, FH * FH) / ${MIST_SCALE}.0, vec3f(6.0e4)), st));
}`;


// Drops, stones and sparks are drawn as what they are, small solid bodies, swept along their path during the exposure:
// a sphere (an ellipsoid for a large raindrop) moving from c - D/2 to c + D/2 relative to the camera. A pixel sees the
// body for the fraction of the exposure its ray passes within the body's radius of the moving centre (a quadratic in
// time), and the surface it meets at the middle of that interval. A water drop's surface is a lens: it reflects
// (Fresnel, n = 1.333) and refracts the light around it through two interfaces, showing the inverted wide-angle view of
// its surroundings a real drop holds (Garg & Nayar 2004, "Photometric model of a rain drop"; the environment from the
// irradiance probe). Large raindrops flatten as they fall: axis ratio b/a = 1.0048 + 0.0057 D - 2.628 D^2 + 3.682 D^3
// - 1.677 D^4 (D in cm; Beard & Chuang 1987), 0.93 at 2 mm, 0.78 at 4 mm.
// A body smaller than a pixel, or blurred by the lens, is drawn over a disc of radius rd > r: the same light is spread
// over it (coverage times (r / rd)^2), and its surface blends toward the drop's mean radiance (what an unresolved drop
// shows: the sky and the lamps through its phase function).
const WGSL_IMPOSTOR = /* wgsl */`
fn dropAxis(d: f32) -> f32 { let D = d * 100.0; return clamp(1.0048 + 0.0057 * D - 2.628 * D * D + 3.682 * D * D * D - 1.677 * D * D * D * D, 0.5, 1.0); }
// xyz: the surface normal met at mid-coverage, w: the fraction of the exposure (from tlo to thi, of -0.5..0.5) the ray
// spends inside the body
fn sweptBody(o: vec3f, d: vec3f, c: vec3f, D: vec3f, rd: f32, ab: f32, tlo: f32, thi: f32) -> vec4f {
  let S = vec3f(1.0, 1.0 / ab, 1.0);
  let co = (c - o) * S;
  let dn = normalize(d * S);
  let Ds = D * S;
  let q0 = co - dn * dot(co, dn);
  let qD = Ds - dn * dot(Ds, dn);
  let A = dot(qD, qD); let B = 2.0 * dot(q0, qD); let C = dot(q0, q0) - rd * rd;
  var t0 = tlo; var t1 = thi;
  if (A < 1e-14) {
    if (C > 0.0) { return vec4f(0.0); }
  } else {
    let disc = B * B - 4.0 * A * C;
    if (disc <= 0.0) { return vec4f(0.0); }
    let s = sqrt(disc);
    t0 = max(tlo, (-B - s) / (2.0 * A)); t1 = min(thi, (-B + s) / (2.0 * A));
    if (t1 <= t0) { return vec4f(0.0); }
  }
  let qm = q0 + (0.5 * (t0 + t1)) * qD;
  let h = sqrt(max(rd * rd - dot(qm, qm), 0.0));
  let P = -qm - dn * h;
  return vec4f(normalize(P * S), t1 - t0);
}
fn envL(dir: vec3f) -> vec3f { return textureSampleLevel(irrCube, lin, dir, 0.0).rgb; }
// what a water drop shows along view ray d where its surface normal is n: the reflection, and the light refracted in
// and out again (Snell at both surfaces, total internal reflection where it happens)
fn waterLook(d: vec3f, n: vec3f) -> vec3f {
  let c1 = sat(dot(-d, n));
  let F1 = 0.02 + 0.98 * pow(1.0 - c1, 5.0);
  let t1 = refract(d, n, 0.75);
  let n2 = normalize(n + t1 * (-2.0 * dot(t1, n)));
  var t2 = refract(t1, -n2, 1.333);
  if (dot(t2, t2) < 0.5) { t2 = reflect(t1, -n2); }
  let F2 = 0.02 + 0.98 * pow(1.0 - sat(dot(t1, n2)), 5.0);
  return F1 * envL(reflect(d, n)) + (1.0 - F1) * (1.0 - F2) * envL(t2);
}`;

// ---- drawing: the coarse particles, each the body it is, swept through the exposure ------------------------------
const DRAW = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_PU}
struct D { p: vec4f, a: vec4f, c: vec4f, n: vec4f }
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> pu: PU;
@group(0) @binding(2) var<storage, read> drawList: array<D>;
@group(0) @binding(3) var irrCube: texture_cube<f32>;
@group(0) @binding(4) var lin: sampler;
${WGSL_IMPOSTOR}
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) @interpolate(flat) col: vec4f,      // radiance (nits): a drop's lamps and sun, a solid's or a glow's all; w its weight
  @location(2) @interpolate(flat) c: vec4f,        // centre at mid-exposure, w kind
  @location(3) @interpolate(flat) mv: vec4f,       // motion over the exposure relative to the camera, w true radius
  @location(4) @interpolate(flat) rd: vec4f,       // drawn radius, axis ratio, a cutting's half width; w flake
  @location(5) @interpolate(flat) nrm: vec3f,      // a cutting's normal
}
struct FOut { @location(0) color: vec4f, @location(1) vel: vec4f, @location(2) mask: vec4f }
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var o: VOut;
  let d = drawList[ii];
  let id = vi % 6u;
  let c = vec2f(select(-1.0, 1.0, id == 1u || id == 2u || id == 4u), select(-1.0, 1.0, id == 2u || id == 4u || id == 5u));
  let kind = d.a.w;
  let pc = d.p.xyz;
  let rel = pc - view.camPos.xyz;
  let dist = length(rel);
  let toCam = -rel / max(dist, 1e-3);
  if (dot(rel, view.camFwd.xyz) < 0.25) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  // the path relative to the camera during the exposure (the motion blur's shutter, held between 1/480 and 1/60 s)
  let sh = clamp(view.pad.x * view.camFwd.w, 1.0 / 480.0, 1.0 / 60.0);
  let path = (d.a.xyz - pu.cam.xyz) * sh;
  let px = dist * view.misc.y * 2.0 / view.size.y;
  let flake = kind > 4.5 && kind < 5.5;
  let r = 0.5 * d.p.w;
  // (a flame is a glowing gas blob of its own size; a cutting a thin plate across its own width)
  let rd = max(select(r, d.n.w, flake), px * 0.7);
  let len = length(path);
  let axis = select(normalize(cross(toCam, view.camRight.xyz)), path / max(len, 1e-6), len > 1e-5);
  let L = select(len + 2.0 * rd, max(len + 2.0 * r, 2.0 * rd), flake);
  let side = normalize(cross(axis, toCam) + vec3f(1e-5, 0.0, 0.0));
  let wp = pc + axis * (c.y * 0.5 * L) + side * (c.x * rd * 1.05);
  o.pos = view.viewProj * vec4f(wp, 1.0);
  o.wp = wp;
  o.col = d.c;
  o.c = vec4f(pc, kind);
  o.mv = vec4f(path, r);
  o.rd = vec4f(rd, select(1.0, dropAxis(d.p.w), kind < 1.5), d.n.w, select(0.0, 1.0, flake));
  o.nrm = d.n.xyz;
  return o;
}
@fragment fn fs(in: VOut) -> FOut {
  var o: FOut;
  o.vel = vec4f(0.0);
  let kind = in.c.w;
  let ray = normalize(in.wp - view.camPos.xyz);
  if (in.rd.w > 0.5) {
    // a grass cutting: a thin plate, the card it is (its width across, its length along its path)
    let a = sat(in.col.a * (in.mv.w * 2.0 * in.rd.z) / (in.rd.x * 2.0 * max(length(in.mv.xyz) + 2.0 * in.mv.w, 2.0 * in.rd.x)) * 4.0);
    o.color = vec4f(hdr3(in.col.rgb * (a * view.preExp.x)), a);
    o.mask = vec4f(a, 0.0, 0.0, 0.0);
    return o;
  }
  let hit = sweptBody(view.camPos.xyz, ray, in.c.xyz, in.mv.xyz, in.rd.x, in.rd.y, -0.5, 0.5);
  if (hit.w <= 0.0) { discard; }
  let k = in.mv.w / in.rd.x;
  let cover = hit.w * k * k;
  if (kind > 6.5) {
    // a glow: its radiance over the time it covers the pixel (a flame softer at its edge)
    let e = in.col.rgb * cover * select(1.0, sat(dot(hit.xyz, -ray)) * 1.5, kind > 7.5);
    o.color = vec4f(hdr3(e * view.preExp.x), 0.0);
    // FSR's reactive mask: a glow covers nothing; by its brightness against white at the exposure guide
    o.mask = vec4f(sat(luma(e) * view.sunColor.w), 0.0, 0.0, 0.0);
    return o;
  }
  var L: vec3f;
  if (kind < 1.5) {
    // a water drop: the lens, toward its mean radiance where it is unresolved; plus its lamps and sun (a parcel's
    // weight: the few of its drops near enough to be seen as one)
    let mean = envL(vec3f(0.0, 1.0, 0.0)) * 0.8;
    L = mix(mean, waterLook(ray, hit.xyz), k * k) + in.col.rgb;
  } else {
    // a stone or a clod: its lit radiance, shaded across its round face
    L = in.col.rgb * (0.65 + 0.55 * sat(dot(hit.xyz, view.sunDir.xyz) * 0.5 + 0.5) * k);
  }
  let a = sat(cover * in.col.a);
  o.color = vec4f(hdr3(L * (a * view.preExp.x)), a);
  o.mask = vec4f(sat(a * 2.0), 0.0, 0.0, 0.0);
  return o;
}`;

// FSR's reactive mask for the mist: what the plume in front of the scene hides of it (1 - its transmittance, from
// the froxel integration). The colour and motion targets are left as they are.
const MASK = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var gDepth: texture_depth_2d;
@group(0) @binding(2) var mistT: texture_3d<f32>;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var<uniform> vd: vec4f;     // froxel near, far, log(far / near), slices
struct FOut { @location(0) color: vec4f, @location(1) vel: vec4f, @location(2) mask: vec4f }
@fragment fn fs_main(in: FsOut) -> FOut {
  var o: FOut;
  let pix = vec2i(in.pos.xy);
  let dz = textureLoad(gDepth, pix, 0);
  let z = select(view.camRight.w / max(dz, 1e-7), vd.y, dz <= 0.0);
  let s = log(max(z, vd.x) / vd.x) / vd.z;
  let t = textureSampleLevel(mistT, lin, vec3f(in.uv, sat(s - 0.5 / vd.w)), 0.0).r;
  o.color = vec4f(0.0); o.vel = vec4f(0.0);
  o.mask = vec4f(sat((1.0 - t) * 1.5), 0.0, 0.0, 0.0);
  return o;
}`;

// The rain light's pattern, as rainLed in cars.js draws it: 1 steady, 2 rapid flashing, 3 one flash per second,
// 4 two flashes per second; the fraction of the state is the car's own phase.
function rainLed(state, time) {
  const c = (time + (state % 1)) % 1;
  switch (Math.floor(state)) {
    case 1: return 1;
    case 2: return (c * 5) % 1 < 0.5 ? 1 : 0;
    case 3: return c < 0.12 ? 1 : 0;
    case 4: return c < 0.1 || (c >= 0.22 && c < 0.32) ? 1 : 0;
    default: return 0;
  }
}

// Blackbody radiance (nits, linear sRGB) for the table in PU: Planck's law integrated against the CIE 1931 2-degree
// observer (the multi-lobe Gaussian fit of Wyman, Sloan & Shirley 2013), Y times 683 lm/W, XYZ to Rec. 709.
function planckTable() {
  const g = (x, m, s1, s2) => { const t = (x - m) / (x < m ? s1 : s2); return Math.exp(-0.5 * t * t); };
  const out = new Float32Array(PLANCK_N * 4);
  for (let k = 0; k < PLANCK_N; k++) {
    const T = PLANCK_T0 + k * PLANCK_DT;
    let X = 0, Y = 0, Z = 0;
    for (let l = 380; l <= 780; l += 5) {
      const lm = l * 1e-9;
      const B = 2 * 6.62607e-34 * 2.99792e8 ** 2 / lm ** 5 / (Math.exp(6.62607e-34 * 2.99792e8 / (lm * 1.380649e-23 * T)) - 1) * 5e-9;
      X += B * (1.056 * g(l, 599.8, 37.9, 31.0) + 0.362 * g(l, 442.0, 16.0, 26.7) - 0.065 * g(l, 501.1, 20.4, 26.2));
      Y += B * (0.821 * g(l, 568.8, 46.9, 40.5) + 0.286 * g(l, 530.9, 16.3, 31.1));
      Z += B * (1.217 * g(l, 437.0, 11.8, 36.0) + 0.681 * g(l, 459.0, 26.0, 13.8));
    }
    X *= 683; Y *= 683; Z *= 683;
    out[k * 4] = Math.max(0, 3.2406 * X - 1.5372 * Y - 0.4986 * Z);
    out[k * 4 + 1] = Math.max(0, -0.9689 * X + 1.8758 * Y + 0.0415 * Z);
    out[k * 4 + 2] = Math.max(0, 0.0557 * X - 0.2040 * Y + 1.0570 * Z);
  }
  return out;
}

class Particles {
  constructor() {
    this.u = new Float32Array(U_FLOATS);
    this.u.set(planckTable(), U_PLANCK);
    this.em = new Float32Array(MAXE * EMF);
    this.ne = 0; this.spawn = 0; this.head = 0;
    this.fem = new Float32Array(MAXE * EMF);   // media sources
    this.nf = 0; this.fspawn = 0;
    this.farSrc = new Float32Array(MAXFS * 12);
    this.nfar = 0;
    this.farOrg = null;           // the far field's first cell (global, 2 m cells)
    this.farLive = 0;             // seconds the far field may still hold something
    this.wind = [0.9, 0, 0.6];    // air velocity (m/s)
    this.camVel = [0, 0, 0];      // streaks are drawn relative to the camera's motion
    this.cam = [0, 0, 0, 0, 1];   // where the last frame was seen from, and the camera's heading (xz)
    this.focus = null;            // the watched car: x, y, z, heading x, z
    this.film = 0;                // water on the road (m)
    this.humidity = 0.95;
    this.live = 0;                // seconds of particle life still possibly on screen
    this.air = new AirFlow();
    this.frame = 0;
    this.time = 0;
  }

  async init() {
    const U = GPUTextureUsage;
    await this.air.init(`${WGSL_COMMON}\n`);
    this.code = CODE;
    const names = ['emit', 'source', 'step', 'flush', 'ctlNext', 'ctlReset', 'media', 'light', 'farMedia', 'farLight'];
    const ps = await Promise.all(names.map((n) => computePassPipeline('fx-' + n, CODE, n)));
    this.p = Object.fromEntries(names.map((n, i) => [n, ps[i]]));
    const dm = shader('fx-draw', DRAW);
    this.drawPipe = await renderPipeline({
      label: 'fx-draw', layout: 'auto',
      vertex: { module: dm, entryPoint: 'vs' },
      fragment: { module: dm, entryPoint: 'fs', targets: transparentTargets() },
      primitive: { topology: 'triangle-list' },
      depthStencil: DEPTH_READ,
    });
    // (the mask pass writes only the mask target)
    const tt = transparentTargets();
    tt[0] = { ...tt[0], writeMask: 0 }; tt[1] = { ...tt[1], writeMask: 0 };
    const mm = shader('fx-mistmask', FULLSCREEN_VS + MASK);
    this.maskPipe = await renderPipeline({
      label: 'fx-mistmask', layout: 'auto',
      vertex: { module: mm, entryPoint: 'vs_full' },
      fragment: { module: mm, entryPoint: 'fs_main', targets: tt },
      primitive: { topology: 'triangle-list' },
      depthStencil: { ...DEPTH_READ, depthCompare: 'always' },
    });
    this.parts = buffer('fx-parts', N * 64, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.queue = buffer('fx-queue', NQ * 64, GPUBufferUsage.STORAGE);
    this.emitBuf = buffer('fx-emit', 2 * MAXE * EMF * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.ctl = buffer('fx-ctl', 32, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST);
    gpu.device.queue.writeBuffer(this.ctl, 0, new Uint32Array([6, 0, 0, 0, 0, 0, 0, 0]));
    this.drawList = buffer('fx-draw', MAXD * 64, GPUBufferUsage.STORAGE);
    this.acc = buffer('fx-acc', NA * NCH * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.farBuf = storageBuffer('fx-far-src', MAXFS * 48);
    this.ubo = uniformBuffer('fx-u', this.u.byteLength);
    const m3 = (label, n, extra = 0) => texture(label, 'rgba16float', n[0], n[1], { layers: n[2], dimension: '3d', usage: U.STORAGE_BINDING | U.TEXTURE_BINDING | extra });
    const v3 = (t) => t.createView({ dimension: '3d' });
    // the media as they stand (read) and as the transport pass writes them (copied over after it)
    this.med0 = m3('fx-med0', AIR_N, U.COPY_DST); this.med1 = m3('fx-med1', AIR_N, U.COPY_DST); this.farMed = m3('fx-far-med', FAR_N, U.COPY_DST);
    this.med0N = m3('fx-med0-new', AIR_N, U.COPY_SRC); this.med1N = m3('fx-med1-new', AIR_N, U.COPY_SRC); this.farMedN = m3('fx-far-med-new', FAR_N, U.COPY_SRC);
    this.mistT = m3('fx-mist', AIR_N); this.farT = m3('fx-far', FAR_N);
    this.views = { m0: v3(this.med0), m1: v3(this.med1), fm: v3(this.farMed), m0N: v3(this.med0N), m1N: v3(this.med1N), fmN: v3(this.farMedN) };
    this.mistView = v3(this.mistT);
    this.farView = v3(this.farT);
    this.mistU = uniformBuffer('fx-mist-u', 32);
    this.mistData = new Float32Array(8);
    this.air._groups(this.views.m1, this.acc);
    this.mist = { near: this.mistView, far: this.farView, ubo: this.mistU };
    this.vdU = uniformBuffer('fx-mask-u', 16);
  }

  clear() {
    gpu.device.queue.writeBuffer(this.parts, 0, new Float32Array(N * 16));
    this.live = 0; this.farLive = 0; this.air.reset = true; this.mediaReset = true;
  }

  // ---- emitters: (x, y, z) a point on the ground (a contact patch), (vx, vy, vz) the velocity of the car -------------
  _e(kind, count, x, y, z, vx, vy, vz, a, b, c) {
    if (count <= 0 || this.ne >= MAXE - 1) return;
    const o = this.ne * EMF, e = this.em;
    e[o] = x; e[o + 1] = y; e[o + 2] = z; e[o + 3] = kind;
    e[o + 4] = vx; e[o + 5] = vy; e[o + 6] = vz; e[o + 7] = this.spawn;
    e.set(a, o + 8); e.set(b, o + 12); e.set(c, o + 16);
    this.ne++; this.spawn += count;
    this.live = 8;
  }
  // Water off a tyre, as drops: count parcels carrying vol (m^3) of water between them. f, u, r: the car's forward,
  // up and right; R the tyre's radius, w its width. (Its mist is a media source: media.)
  tyreWater(x, y, z, vx, vy, vz, f, u, r, R, w, vol, count) {
    this._e(1, count, x, y, z, vx, vy, vz, [f[0], f[1], f[2], R], [u[0], u[1], u[2], w], [r[0], r[1], r[2], vol / Math.max(count, 1)]);
  }
  // Water from the floor, as drops, across the diffuser's exit (centre x, y, z; half width hw)
  floorWater(x, y, z, vx, vy, vz, f, u, r, hw, vol, count) {
    this._e(2, count, x, y, z, vx, vy, vz, [f[0], f[1], f[2], hw], [u[0], u[1], u[2], 0], [r[0], r[1], r[2], vol / Math.max(count, 1)]);
  }
  lockWater(x, y, z, vx, vy, vz, f, u, r, vol, count) {
    this._e(3, count, x, y, z, vx, vy, vz, [f[0], f[1], f[2], 0], [u[0], u[1], u[2], 0], [r[0], r[1], r[2], vol / Math.max(count, 1)]);
  }
  // A source of the media (see the source pass): at (x, y, z) on the road, the car moving at v along f (u up, r right);
  // the volume it fills this frame: hw each side, ht high, back behind. q: cross-sections (m^2) of fine mist, coarse
  // mist, smoke, light dust, dark dust, and heat (J). count: the points it is put in at (more near the camera). mass:
  // the kilograms of it the tread throws (its push on the air; see the source pass).
  media(x, y, z, vx, vy, vz, f, u, r, hw, ht, back, q, count, mass = 0) {
    if (count <= 0 || this.nf >= MAXE - 1) return;
    const o = this.nf * EMF, e = this.fem;
    e[o] = x; e[o + 1] = y; e[o + 2] = z; e[o + 3] = 9;
    e[o + 4] = vx; e[o + 5] = vy; e[o + 6] = vz; e[o + 7] = this.fspawn;
    e[o + 8] = f[0]; e[o + 9] = f[1]; e[o + 10] = f[2]; e[o + 11] = hw;
    e[o + 12] = u[0]; e[o + 13] = u[1]; e[o + 14] = u[2]; e[o + 15] = ht;
    e[o + 16] = r[0]; e[o + 17] = r[1]; e[o + 18] = r[2]; e[o + 19] = mass;
    e[o + 20] = q[0]; e[o + 21] = q[1]; e[o + 22] = q[2]; e[o + 23] = q[3];
    e[o + 24] = q[4]; e[o + 25] = q[5]; e[o + 26] = back; e[o + 27] = 0;
    this.nf++; this.fspawn += count;
    // (fine mist hangs in rain-saturated air for some twenty seconds: see the media pass)
    this.live = 20;
  }
  // stones (surface 3) or turf and cuttings (2)
  bits(x, y, z, vx, vy, vz, f, u, r, surface, count) {
    this._e(6, count, x, y, z, vx, vy, vz, [f[0], f[1], f[2], 0], [u[0], u[1], u[2], surface], [r[0], r[1], r[2], 0]);
  }
  sparks(x, y, z, vx, vy, vz, n, spread, up) { this._e(7, n, x, y, z, vx, vy, vz, [spread, up, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]); }
  // exhaust pop: (fx, fy, fz) = the car's forward axis
  flash(x, y, z, vx, vy, vz, fx, fy, fz) { for (let k = 0; k < 3; k++) this._e(8, 1, x, y, z, vx, vy, vz, [fx, fy, fz, k], [0, 0, 0, 0], [0, 0, 0, 0]); }

  // A far source (a car beyond the air box): what it put into the air this frame, laid along the stretch of road it
  // covered, (x0, y0, z0) to (x1, y1, z1) at the plume's centre height; lateral and vertical spreads sl, sy (m);
  // q: cross-sections (m^2) of water, smoke, light and dark dust.
  farSource(x0, y0, z0, x1, y1, z1, sl, sy, q) {
    if (this.nfar >= MAXFS) return;
    this.farSrc.set([x0, y0, z0, sl, x1, y1, z1, sy, q[0], q[1], q[2], q[3]], this.nfar * 12);
    this.nfar++;
    this.farLive = 30;
  }

  // the air: the cars (AirFlow.setCars) and the watched car
  setCars(list) { this.air.setCars(list); }

  update(dt) {
    this.time += dt;
    this.live = Math.max(0, this.live - dt);
    this.farLive = Math.max(0, this.farLive - dt);
    this.dt = dt;
  }

  // The rear lamps of the cars nearest the camera, from the poses and lamp states the car renderer holds
  // (Cars.set: world rows at 0..11, brake at 27, headlamp level in the fraction of 31, rain-light state at 39; rear
  // is +z in a model's frame). The FIA rain light is a rear fog lamp, which ECE R38 allows up to 300 cd on its axis;
  // a tail lamp is a position lamp of about 12 cd at night and a stop lamp of about 120 cd under braking (ECE R7:
  // 4-17 cd and 60-185 cd). Returns the lamp count.
  _rearLamps(r) {
    const C = r._cars(), u = this.u, c = this.cam;
    if (!C || !C.body) return 0;
    const b = C.body, IF = b.length / C.count, t = r.time, near = [];
    for (let i = 0; i < C.count; i++) {
      const o = i * IF, dx = b[o + 3] - c[0], dy = b[o + 7] - c[1], dz = b[o + 11] - c[2], d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < 150 * 150 && (b[o + 39] > 0 || b[o + 27] > 0 || b[o + 31] % 1 > 0)) near.push([d2, i]);
    }
    near.sort((x, y) => x[0] - y[0]);
    let n = 0;
    const put = (o, p, cd) => {
      if (cd <= 0 || n >= REAR_LAMPS) return;
      const q = U_LAMP + n * 12;
      u[q] = b[o] * p[0] + b[o + 1] * p[1] + b[o + 2] * p[2] + b[o + 3];
      u[q + 1] = b[o + 4] * p[0] + b[o + 5] * p[1] + b[o + 6] * p[2] + b[o + 7];
      u[q + 2] = b[o + 8] * p[0] + b[o + 9] * p[1] + b[o + 10] * p[2] + b[o + 11];
      u[q + 4] = cd; u[q + 5] = cd * 0.02; u[q + 6] = cd * 0.01;           // a red LED (about 625 nm)
      u[q + 8] = b[o + 2]; u[q + 9] = b[o + 6]; u[q + 10] = b[o + 10];
      n++;
    };
    for (let k = 0; k < Math.min(near.length, REAR_LAMPS / 3); k++) {
      const i = near[k][1], o = i * IF, an = C.models[C.modelIndex[i]].anchors || {};
      const rl = an.rainLight;
      if (rl && !r.lights.rainCars?.has(i)) put(o, rl, 300 * rainLed(b[o + 39], t));
      const tail = 12 * Math.min(1, (b[o + 31] % 1) * 2) + 120 * b[o + 27];
      for (const p of an.taillights || []) if (!rl || Math.hypot(p[0] - rl[0], p[1] - rl[1], p[2] - rl[2]) > 0.05) put(o, p, tail);
    }
    return n;
  }

  // The far field's place: 192 x 24 x 192 m on 2 m cells around the air box's centre, from 4 m below the box's floor.
  // Toroidal like the air box (a cell's texel is its global index modulo the grid), so it slides without copying.
  _farOrigin() {
    const o = this.air.org, H = AIR_H;
    const cx = (o[0] + AIR_N[0] / 2) * H, cz = (o[2] + AIR_N[2] / 2) * H, cy = o[1] * H;
    return [Math.floor(cx / FAR_H) - FAR_N[0] / 2, Math.floor((cy - 4) / FAR_H), Math.floor(cz / FAR_H) - FAR_N[2] / 2];
  }

  _bind(r, rain) {
    const sh = r.shadows, Li = r.lights, air = this.air, V = this.views;
    const res = [r.main.ubo, this.ubo, { buffer: this.parts }, { buffer: this.emitBuf }, { buffer: this.ctl }, { buffer: this.drawList }, { buffer: this.acc },
      air.ubo, air.velView, air.sampler, air.groundView, sh.ubo, sh.arrayView, sampler('shadow'), r.atmo.irrView, sampler('linear'),
      Li.ubo, Li.staticBuf, Li.cellBuf, { buffer: this.queue }, V.m0, V.m0N, this.mistView, { buffer: this.farBuf }, this.farView,
      V.m1, V.m1N, V.fm, V.fmN];
    const g = (n) => entryBindGroup(this.p[n], CODE, n, res, 'fx-' + n);
    this.groups = {};
    for (const n of ['emit', 'source', 'step', 'flush', 'ctlNext', 'ctlReset', 'media', 'light', 'farMedia', 'farLight']) this.groups[n] = g(n);
    this.drawGroup = bindGroup(this.drawPipe, 0, [r.main.ubo, this.ubo, { buffer: this.drawList }, r.atmo.irrView, sampler('linear')]);
    this.bound = { sh: sh.arrayView, irr: r.atmo.irrView, lv: Li.version, cell: Li.cellBuf };
    if (rain) rain.bindSim(r, this);
  }

  // Compute work of the frame (Volumetrics.run calls it, after the shadows and before the froxels). r: the renderer.
  compute(enc, r, rain) {
    const dev = gpu.device, sh = r.shadows, Li = r.lights;
    if (!this.groups || this.bound.sh !== sh.arrayView || this.bound.irr !== r.atmo.irrView || this.bound.lv !== Li.version || this.bound.cell !== Li.cellBuf) this._bind(r, rain);
    const dt = Math.min(Math.max(this.dt || 1 / 60, 1e-4), 1 / 20);
    this.dt = 0;
    const w = r.main.world;
    if (w) { this.cam[0] = w[12]; this.cam[1] = w[13]; this.cam[2] = w[14]; const h = Math.hypot(w[8], w[10]) || 1; this.cam[3] = -w[8] / h; this.cam[4] = -w[10] / h; }
    const raining = rain && rain.amount > 0.01;
    const active = this.live > 0 || this.farLive > 0 || raining;
    this.mistData[3] = 0; this.mistData[7] = 0;
    if (!active) {
      dev.queue.writeBuffer(this.mistU, 0, this.mistData); this.idle = true;
      this.ne = this.nf = this.nfar = 0; this.spawn = this.fspawn = 0;
      this.mediaReset = true; this.farOrg = null;
      return;
    }
    this.idle = false;
    this.frame++;
    const air = this.air;
    air.update(dt, this.cam, this.focus, this.wind, this.track);
    const fo = this._farOrigin(), fp = this.farOrg;
    const u = this.u;
    u.set([dt, this.frame, this.head, this.spawn], 0);
    u.set([r.camLit, this.film, this.humidity, this.ne], 4);
    u.set([this.camVel[0], this.camVel[1], this.camVel[2], r.shutter ?? 0.5], 8);
    u.set(fp ? [fp[0], fp[1], fp[2], 1] : [0, 0, 0, 0], 12);
    u.set([fo[0], fo[1], fo[2], this.nfar], 16);
    u[20] = this._rearLamps(r);
    u.set([this.mediaReset ? 1 : 0, this.fspawn, this.nf, 0], 24);
    if (this.ne) dev.queue.writeBuffer(this.emitBuf, 0, this.em, 0, this.ne * EMF);
    if (this.nf) dev.queue.writeBuffer(this.emitBuf, MAXE * EMF * 4, this.fem, 0, this.nf * EMF);
    if (this.nfar) dev.queue.writeBuffer(this.farBuf, 0, this.farSrc, 0, this.nfar * 12);
    dev.queue.writeBuffer(this.ubo, 0, u);
    air.run(enc);
    enc.clearBuffer(this.acc);
    let c = enc.beginComputePass({ label: 'fx-sim' });
    const go = (n, x, y = 1, z = 1) => { c.setPipeline(this.p[n]); c.setBindGroup(0, this.groups[n]); c.dispatchWorkgroups(x, y, z); };
    go('ctlReset', 1);
    if (raining) rain.simulate(c, r, dt);
    if (this.spawn) go('emit', Math.ceil(this.spawn / 64));
    if (this.fspawn) go('source', Math.ceil(this.fspawn / 64));
    go('step', N / 64);
    go('flush', NQ / 64);
    go('ctlNext', 1);
    c.end();
    c = enc.beginComputePass({ label: 'fx-media' });
    go('media', AIR_N[0] / 4, AIR_N[1] / 4, AIR_N[2] / 4);
    go('farMedia', FAR_N[0] / 4, FAR_N[1] / 4, FAR_N[2] / 4);
    c.end();
    enc.copyTextureToTexture({ texture: this.med0N }, { texture: this.med0 }, AIR_N);
    enc.copyTextureToTexture({ texture: this.med1N }, { texture: this.med1 }, AIR_N);
    enc.copyTextureToTexture({ texture: this.farMedN }, { texture: this.farMed }, FAR_N);
    c = enc.beginComputePass({ label: 'fx-media-light' });
    go('light', AIR_N[0] / 4, AIR_N[1] / 4, AIR_N[2] / 4);
    go('farLight', FAR_N[0] / 4, FAR_N[1] / 4, FAR_N[2] / 4);
    c.end();
    const ao = air.org;
    this.mistData.set([ao[0], ao[1], ao[2], 1, fo[0], fo[1], fo[2], 1], 0);
    dev.queue.writeBuffer(this.mistU, 0, this.mistData);
    this.head = (this.head + this.spawn) % NCPU;
    this.ne = 0; this.spawn = 0; this.nf = 0; this.fspawn = 0; this.nfar = 0;
    this.farOrg = fo; this.mediaReset = false;
  }

  // Called inside the renderer's transparent pass.
  draw(pass, r) {
    if (this.idle || !this.drawGroup) return;
    pass.setPipeline(this.drawPipe); pass.setBindGroup(0, this.drawGroup);
    pass.drawIndirect(this.ctl, 0);
    // the mist's reactive mask (only when the froxels hold it)
    const V = r.vol;
    if (V && V.mistTView && V.enabled) {
      if (this.maskDepth !== r.depthView || this.maskT !== V.mistTView) {
        this.maskGroup = bindGroup(this.maskPipe, 0, [r.main.ubo, r.depthView, V.mistTView, sampler('linear'), this.vdU]);
        this.maskDepth = r.depthView; this.maskT = V.mistTView;
      }
      gpu.device.queue.writeBuffer(this.vdU, 0, new Float32Array([V.near, V.far, Math.log(V.far / V.near), V.grid[2]]));
      pass.setPipeline(this.maskPipe); pass.setBindGroup(0, this.maskGroup); pass.draw(3);
    }
  }
}

export { Particles, rainLed, WGSL_DROP, WGSL_PLIGHT, WGSL_PU, WGSL_SPLASH, WGSL_IMPOSTOR, NQ, NCPU };
