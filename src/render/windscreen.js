// Rain on glass: on a closed car's windscreen, seen from the driver's seat, and on the port of a camera outside the car
// (or an open car's helmet visor).
//
// The water lives on a grid laid over the glass (u across, v up it), as a volume per cell: the lattice model of
// droplets on a glass plate (Kaneda, Kagawa & Yamashita 1993; Kaneda et al. 1996). Each substep every cell decides
// where its water goes (nowhere, one neighbour, or all of it into a bigger drop it touches), then every cell gathers
// what came to it. A drop stays put while contact-angle hysteresis pins it, and slides once the force on it beats that:
//  - Pinning: Furmidge's retention force F = k gamma w (cos theta_r - cos theta_a) with ElSherbini & Jacobi's shape
//    factor k = 48 / pi^3 ("Retention forces and contact angles for critical liquid drops on non-horizontal surfaces",
//    J. Colloid Interface Sci. 2006); a hydrophobic screen coating, theta_a about 95 and theta_r about 75 degrees, and
//    base width w = 2r: F = 0.078 r (N, r in metres). A drop slides down a vertical pane past r = 2.2 mm (17 uL), as
//    measured drops of 15-30 uL do.
//  - The air: the drag on the cap (frontal area 1.3 r^2, drag coefficient 0.6) in the air at half its height. On
//    the windscreen the drop sits in the turbulent boundary layer of the glass: the skin friction of a flat plate
//    (Schlichting: cf = 0.0576 Re_x^-0.2) under the outer speed the flow solve below finds at that point of the glass,
//    and the velocity profile across the layer of Reichardt (1951). So the air drives the big drops at far lower car
//    speeds than the small ones, which sit deep in the slow wall layer: a 1 mm drop starts up the glass at about
//    90 km/h, a 2 mm one at about 50, while a 0.2 mm speck stays put even at 250. This matches the drop-shedding
//    measurements of Milne & Amirfazli ("Drop shedding by shear flow for hydrophilic to superhydrophobic surfaces",
//    Langmuir 2009: of order 10 m/s for drops of tens of microlitres in a wind tunnel's wall layer, more for smaller
//    ones) and White & Schmucker's depinning of drops in a turbulent boundary layer (Phys. Rev. Fluids 2021).
//  - Moving, a drop is held back by the viscous dissipation at its contact line (de Gennes 1985: F = zeta r U with
//    zeta = 6 pi mu ln(L/a) / theta, about 0.16 N s/m^2 for water at 80 degrees), so it runs at the excess force over
//    that: a few cm/s to dm/s down a pane (as Le Grand, Daerr & Limat measured sliding drops, J. Fluid Mech. 2005),
//    metres a second up a windscreen at racing speed, streaking.
//  - A sliding drop picks its way among the three cells ahead, preferring glass that is already wet, so later drops
//    follow the first one's trail into rivulets, and now and then it leaves a speck behind. Drops that touch merge.
//  - Rain lands at the rate the glass meets it: the drops of the Marshall-Palmer distribution (1948: N(D) = N0
//    exp(-Lambda D), N0 = 8000 m^-3 mm^-1, Lambda = 4.1 R^-0.21 mm^-1 for a rain rate R in mm/h; which also holds the
//    rain's water content) in the volume the glass sweeps through, falling at about 5 m/s and met by the glass
//    moving through them; plus the spray thrown up by the cars ahead.
//  - The car's own wiper (swung by the car renderer, cars.js findWiper/wiperAngle) pushes the water in its path ahead
//    of the blade as a bow, which it drops at the end of its stroke; it leaves the glass clean but for a few lines
//    where the rubber is worn, and a film that dries in a fraction of a second (drawn, not simulated).
//
// The air over the windscreen is solved once per model (AirSolve below): the potential flow around the car's own
// shape, voxelised, which gives the slow air in the corner at the foot of the screen, its acceleration up the glass
// toward the roof and its spreading toward the pillars, and the speed at each cell of the glass.
//
// Drawing: a full-screen pass finds the glass point behind each pixel (the windscreen as the plane of its centre-line
// edge, cars.js glassOf), skips pixels where something inside the cabin stands in front of it, and looks for drops
// in the cells around it. A drop is a spherical cap (contact angle 80 degrees); the ray from the eye is refracted into
// the water at the glass and out of the cap's curved surface, so each drop shows the scene turned over and shrunk,
// and its rim, where the light is totally reflected back into the cabin, shows the dark cabin. The onboard camera is
// focused on the road through an entrance pupil about 1.4 mm across (a small onboard camera's lens), so the rays
// that make one pixel cross the glass as a bundle that wide: eight rays across it, each looking at the scene through
// the drop over the patch of directions its share of the pupil spans (a level of the bloom chain that blurry). Drops
// too small to draw one by one cover their share of the glass, each spreading the light it passes over a wide cone.
import { gpu, shader, computePipeline, fullscreenPipeline, uniformBuffer, storageBuffer, texture, entryBindGroup, drawFullscreen, sampler } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_VIEW_RAY } from './common.js';

const MAX_STEPS = 32;
const RAIN_MAX = 15;          // mm/h at the heaviest rain setting (heavy: above 8 mm/h)
const D_DROP_MAX = 4;         // mm: the largest raindrops (bigger ones break up in the fall)
// m/s: the fastest a drop runs over the glass (the substeps keep up with it, a cell each). About the speed of the
// wiper's tip (2.4-2.5 m/s on the 499P and the RB17), which the substeps must keep up with anyway; the air drives the
// biggest drops up the screen faster than that at racing speed, but those cross the glass in a fifth of a second as it
// is, and the cell-by-cell steps it takes cost a pass pair each (at 4 m/s the screen took 36 substeps a frame at 60 Hz).
const DROP_RUN = 2.5;
const LENS_ROWS = 48, LENS_SPAN = 2.4;   // the camera port's grid: cells per frame height, frame heights across
// The wiper's swing through its cycle, -1..1 of its amplitude at phase x (rad). A race car's wiper is driven by a
// reversing motor (Bosch Motorsport's Wiper Direct Actuator and Direct Drive, used on prototypes and GT cars), which
// runs the blade across the screen at a steady speed and slows it only to turn at the ends: asin(k sin x) / asin(k)
// is that (k -> 0 the crank-and-rocker linkage's near-sine of a road car, k -> 1 a constant speed with a hard
// reversal); k = 0.9 spends about a tenth of each stroke turning, the brief dwell at the reversals of real footage.
// Peak angular speed WIPER_PEAK times the sine's.
const WIPER_K = 0.9;
const WIPER_PEAK = WIPER_K / Math.asin(WIPER_K);
const wiperProfileWgsl = (x) => `(asin(${WIPER_K.toFixed(2)} * sin(${x})) / ${Math.asin(WIPER_K).toFixed(7)})`;

// The rain a pane meets per second per square metre: drops (number) and the mean diameter (mm), for a rain of
// `rain` (0..1 of RAIN_MAX), with the glass's outward normal n (car frame: y up, z back) moving at v (m/s) forward.
// Marshall-Palmer: N_total = N0 / Lambda drops per m^3 (all falling at about 5 m/s, the terminal speed of the
// millimetre drops that carry the water); the flux through the pane is that times the air's speed through it.
function rainFlux(rain, ny, nz, v) {
  const R = rain * RAIN_MAX;
  if (R < 0.05) return [0, 1];
  const L = 4.1 * R ** -0.21, N = 8000 / L;
  return [N * Math.max(0, 5 * ny - v * nz), 1 / L];
}

// The spray the cars ahead leave in the air, as a volume share of water, at the driver's car: each car going fast on
// a wet track throws out water at its tyres, and the plume behind it holds several times the water of heavy rain
// for some tens of metres (Weir, Strange & Heffley's truck spray, FHWA 1978, measured a few grams of water per cubic
// metre close behind a lorry at highway speed; the FIA's 2024 spray-guard tests show the plume of a racing car
// standing some 2-4 m tall over 50-100 m). This takes the plume's water content as 1e-6 (1 g/m^3) behind a car at
// racing speed on a soaked track (Weir et al. measured about that 20-30 m behind a lorry), less as it slows (the tyres throw less, and as finer drops), falling off over 40 m
// behind it and 1.8 m to the side.
function sprayAhead(race, me, wet) {
  if (!race || !me || wet < 0.05) return 0;
  let c = 0;
  for (const o of race.cars) {
    if (o === me) continue;
    const dx = o.pos[0] - me.pos[0], dy = o.pos[1] - me.pos[1], dz = o.pos[2] - me.pos[2];
    const ahead = dx * me.fwd[0] + dy * me.fwd[1] + dz * me.fwd[2];
    if (ahead < 1 || ahead > 160) continue;
    const side = dx * me.right[0] + dy * me.right[1] + dz * me.right[2];
    c += 1e-6 * wet * Math.min(1, Math.max(0, (o.speed - 8) / 40)) * Math.exp(-ahead / 40 - (side / 1.8) ** 2);
  }
  return c;
}


// ---- the core of the water on every surface (the glass here, the lens, the bodywork: bodywater.js) -------------------
// Struct-free functions in SI units (r in m, speeds in m/s, forces in N, volumes in mm^3), so that every grid's
// simulation and drawing reads the same physics.
const WGSL_WATER_CORE = /* wgsl */`
const WC_NU = 1.5e-5;        // kinematic viscosity of air (m^2/s)
const WC_ZETA = 0.16;        // contact-line dissipation of a moving drop: F = WC_ZETA r U (de Gennes 1985; see the top)
// The air's speed at half the height of a cap of base radius r (its height 0.84 r at 80-85 degrees), where the outer
// flow over the surface runs at ue: run > 0, a turbulent boundary layer run metres long (Schlichting's skin friction
// cf = 0.0576 Re_x^-0.2 and Reichardt's 1951 profile across the wall layer); run < 0, the laminar layer of a flow onto
// a face (Hiemenz), -run / sqrt(V) thick at the stream's speed V (a Pohlhausen cubic across it).
fn wcAirAt(r: f32, ue: f32, run: f32, V: f32) -> f32 {
  let yc = 0.42 * r;
  if (run > 0.0) {
    let cf = 0.0576 * pow(max(ue * run / WC_NU, 1e4), -0.2);
    let ut = ue * sqrt(0.5 * cf);
    let yp = yc * ut / WC_NU;
    let up = 2.5 * log(1.0 + 0.4 * yp) + 7.8 * (1.0 - exp(-yp / 11.0) - yp / 11.0 * exp(-yp / 3.0));
    return min(ut * up, ue);
  }
  let e = min(yc * sqrt(max(V, 0.5)) / -run, 1.0);
  return ue * (1.5 * e - 0.5 * e * e * e);
}
// the drag of air at uh on a cap of base radius r: frontal area 1.3 r^2, drag coefficient 0.6 (N per unit direction)
fn wcDrag(r: f32, uh: f32) -> f32 { return 0.468 * r * r * uh * uh; }
// the speed (m/s) a drop of base radius r runs at under a force F against its pinning pin: where the contact line's
// dissipation takes up the excess (de Gennes 1985; Le Grand, Daerr & Limat 2005)
fn wcRun(F: f32, pin: f32, r: f32) -> f32 { return clamp((F - pin) / (WC_ZETA * max(r, 1e-5)), 0.0, ${DROP_RUN.toFixed(1)}); }
// A raindrop's diameter (mm) of the Marshall-Palmer distribution (exponential, mean dm mm) for a uniform x.
fn wcDiameter(dm: f32, x: f32) -> f32 { return min(-dm * log(1.0 - 0.999 * x), ${D_DROP_MAX.toFixed(1)}); }
// The water (mm^3) on a spot holding m (wet: it holds a drop) after a drop of diameter d (mm) lands on it at vn m/s
// along the surface's normal. Past Mundo, Sommerfeld & Tropea's splashing threshold (K = Oh Re^1.25 > 57.7:
// "Droplet-wall collisions", Int. J. Multiphase Flow 1995) the drop splashes and throws off a share of its water as
// finer drops, 0.2-0.8 of it on a dry wall; on a wet one the crown takes up liquid from the film too, so that the
// splash may carry off up to 1.1 times the drop's own water (Bai & Gosman, SAE 950283, 1995): most raindrops that
// meet a screen or a nose at racing speed, few that fall on a roof at a standstill.
fn wcLanded(m: f32, wet: bool, d: f32, vn: f32, x: f32) -> f32 {
  let v = 0.5235988 * d * d * d;
  let re = vn * d * 1e-3 / 1e-6;
  let oh = 1e-3 / sqrt(1000.0 * 0.072 * d * 1e-3);
  if (oh * pow(re, 1.25) < 57.7) { return m + v; }
  if (wet) { return max(m + v - v * (0.2 + 0.9 * x), 0.0); }
  return m + v * (0.2 + 0.6 * x);
}
// A running drop drawn out along its way (Le Grand, Daerr & Limat 2005: the faster, the longer): the stretch of its
// cap along it and across, keeping its water, at run speed u (m/s).
fn wcStretch(u: f32) -> vec2f { let s = 1.0 + min(u / 0.4, 1.5); return vec2f(pow(s, 0.6667), pow(s, -0.3333)); }
// The wiper's swing at phase ph (rad) of its cycle, -1..1 of its amplitude (wiperProfileWgsl; cars.js swings the
// blade by the same)
fn wcWiper(ph: f32) -> f32 { return ${wiperProfileWgsl('ph')}; }
// Schlick's Fresnel reflectance of a water surface (F0 = 0.02) at the cosine c of the angle of incidence
fn wcFresnel(c: f32) -> f32 { return 0.02 + 0.98 * pow(1.0 - clamp(c, 0.0, 1.0), 5.0); }
// The one model of a drop's body, shared by every pane that is seen through (the windscreen, a camera's port, a
// visor): a cap of a sphere of radius Rs (its base radius over sin theta_c) standing on the face, which is z = 0 of the
// drop's own frame (x along its run, y across it, z out of the face), the sphere's centre Rs cos theta_c below it;
// a running drop is that cap drawn out by st (wcStretch: along, across), traced in its own unstretched frame. A ray
// already in the water at p (on the face, z = 0), going d (unit, refracted into the water at the face: a parallel-sided
// pane does not turn it), meets the curved surface and leaves through it by Snell's law; where the surface is steeper
// than the critical angle (48.6 degrees for water) it is reflected totally and crosses the drop again (up to twice
// more). Returns the direction it leaves in (unit, drop frame) and the light it keeps after the surfaces' Fresnel
// reflections; w < 0 when it comes back down through the face (the drop's rim, which shows what is behind the face).
fn wcCap(p: vec3f, d0: vec3f, Rs: f32, cosC: f32, st: vec2f) -> vec4f {
  let C = vec3f(0.0, 0.0, -Rs * cosC);
  var P = p; var d = d0; var T = 1.0;
  for (var b = 0; b < 3; b++) {
    let oc = vec3f(P.x / st.x, P.y / st.y, P.z) - C;
    let dl = vec3f(d.x / st.x, d.y / st.y, d.z);
    let qa = dot(dl, dl); let bb = dot(oc, dl);
    let tt = (-bb + sqrt(max(bb * bb - qa * (dot(oc, oc) - Rs * Rs), 0.0))) / qa;
    let X = P + d * tt;
    if (X.z < 0.0) { break; }
    let Nl = (oc + dl * tt) / Rs;
    let N = normalize(vec3f(Nl.x / st.x, Nl.y / st.y, Nl.z));
    let o = refract(d, -N, 1.333);
    if (dot(o, o) > 0.5) { return vec4f(o, T * (1.0 - wcFresnel(dot(d, N)))); }
    d = reflect(d, N); P = X;
  }
  return vec4f(d, -T);
}
`;

const WGSL_GLASS = /* wgsl */`
${WGSL_WATER_CORE}
struct GlassU {
  grid: vec4f,    // cells across, cells up, cell size across (m), cell size up (m)
  dom: vec4f,     // u at the grid's edge (m), length of the glass up its slope (m), half its width (m), random seed
  air: vec4f,     // x = the car's speed through the air (m/s), y = substeps this frame, z = gravity down the glass (m/s^2), w = substep (s)
  spawn: vec4f,   // x = raindrops landing per cell per substep, y = their mean diameter (mm), z = spray drops per cell per substep, w = water a drop of 1 mm base radius evaporates per substep (mm^3; in proportion to its radius)
  wiper: vec4f,   // pivot u, pivot v (m), arm length (m), 1 when it runs
  wipe: vec4f,    // x = the blade's phase at the frame's start (rad), y = its advance over the frame (rad), z = blade start along the arm, w = 1/omega (s)
  blade: vec4f,   // x = where it parks, y = the swing's amplitude (rad from up the glass, toward +u), z = the phase now, w = how long the film it leaves lasts (s)
  r0: vec4f, r1: vec4f, r2: vec4f,   // world to car
  frame: vec4f,   // the glass's centre-line foot (y, z) and the direction up it (y, z)
  ext: vec4f,     // u range of the glass, its length, 1 when drawn
  misc: vec4f,    // x = the drawing pass's pixel size in display pixels, y = pupil radius on the glass (m), z = coalescence reach (cells), w = 1 for a camera port
  phys: vec4f,    // x = pinning force per metre of base radius (N/m), y = the most water a cell holds (mm^3), z = the rain's speed onto the glass (m/s), w = the mount's shaking (m/s^2 rms)
  gust: vec4f,    // xy = the air across the face per unit speed besides the steady field (a camera port's oncoming gusts: LensWater)
}
const MIN_VIS = 2e-4;        // mm^3: less is a dry cell
const RESID = 4e-3;          // mm^3 a sliding drop now and then leaves behind (a 0.2 mm speck)
const CAP = 0.518;           // a cap of contact angle 80 deg holds CAP pi r^3
const SIN_C = 0.9848; const COS_C = 0.1736;
fn pcg(v: u32) -> u32 { let s = v * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
fn rnd(i: u32, salt: u32) -> f32 { return f32(pcg(i ^ pcg(salt))) * (1.0 / 4294967296.0); }
fn jit(i: u32) -> vec2f { return vec2f(rnd(i, 11u), rnd(i, 13u)) - 0.5; }
// base radius (m) of a drop of v mm^3
fn radiusOf(v: f32) -> f32 { return pow(v / (CAP * PI), 1.0 / 3.0) * 1e-3; }
fn dirOf(k: u32) -> vec2i { let a = f32(k) * 0.7853982; return vec2i(i32(round(cos(a))), i32(round(sin(a)))); }
fn dirIndex(d: vec2i) -> u32 { return u32(i32(round(atan2(f32(d.y), f32(d.x)) / 0.7853982)) + 8) % 8u; }
fn dirOfAngle(a: f32) -> u32 { return u32(i32(round(a / 0.7853982)) + 16) % 8u; }
fn cellPos(q: vec2i, j: u32) -> vec2f { return (vec2f(q) + 0.5 + 0.35 * jit(j)) * U.grid.zw; }
fn inGrid(q: vec2i) -> bool { return all(q >= vec2i(0)) && q.x < i32(U.grid.x) && q.y < i32(U.grid.y); }
fn idx(q: vec2i) -> u32 { return u32(q.y) * u32(U.grid.x) + u32(q.x); }

// the forces on a drop, for this pane (the core: WGSL_WATER_CORE)
// its weight down the glass and the drag of the air at half its height (A: the air over its cell, see Water.air)
fn dropForce(m: f32, r: f32, A: vec4f) -> vec2f {
  var F = vec2f(0.0, -1000.0 * m * 1e-9 * U.air.z);
  let a = A.xy + U.gust.xy;
  let ue = U.air.x * length(a);
  if (ue > 0.05) { F += wcDrag(r, wcAirAt(r, ue, A.z, U.air.x)) * normalize(a); }
  return F;
}
fn runSpeed(F: vec2f, r: f32) -> f32 { return wcRun(length(F), U.phys.x * r, r); }
`;

const SIM_CS = /* wgsl */`
const PI = 3.14159265358979;
const TAU = 6.28318530718;
${WGSL_GLASS}
struct StepU { k: vec4f }
@group(0) @binding(0) var<uniform> U: GlassU;
@group(0) @binding(1) var<uniform> S: StepU;
@group(0) @binding(2) var<storage, read> massIn: array<f32>;
@group(0) @binding(3) var<storage, read_write> tgt: array<u32>;
@group(0) @binding(4) var<storage, read_write> massOut: array<f32>;
@group(0) @binding(5) var<storage, read> airF: array<vec4f>;
fn salt() -> u32 { return pcg(u32(U.dom.w) * 64u + u32(S.k.x)); }
fn aff(i: u32) -> f32 { return 0.4 + 0.6 * rnd(i, 7u); }      // the glass's own unevenness: where a drop would rather go

// The blade's angle a fraction f through this frame (as cars.js wiperAngle: wiperProfileWgsl about where it parks).
fn bladeAt(f: f32) -> f32 { return U.blade.x + U.blade.y * wcWiper(U.wipe.x + U.wipe.y * f); }
// Whether the blade passes the point c this substep (the angles between its positions at the substep's ends: the
// substeps tile each stroke, so every point of the arc is passed once a stroke, at any frame rate), and which way.
fn swept(c: vec2f) -> i32 {
  if (U.wiper.w < 0.5) { return 0; }
  let rel = vec2f(U.dom.x + c.x - U.wiper.x, c.y - U.wiper.y);
  let rho = length(rel);
  if (rho < U.wipe.z * U.wiper.z || rho > U.wiper.z + 0.01) { return 0; }
  let a = bladeAt(S.k.x / U.air.y); let b = bladeAt((S.k.x + 1.0) / U.air.y);
  let phi = atan2(rel.x, rel.y);
  if (phi >= min(a, b) && phi < max(a, b)) { return select(-1, 1, b > a); }
  return 0;
}

// Where the water of each cell goes this substep: 0 nowhere; else 8 + the direction to a neighbour, + 16 for all of
// it (merging into a bigger drop, or pushed by the blade), + 32 for all but a film (pushed by a worn stretch of blade)
@compute @workgroup_size(8, 8) fn decide(@builtin(global_invocation_id) id: vec3u) {
  let q0 = vec2i(id.xy);
  if (!inGrid(q0)) { return; }
  let i = idx(q0);
  let m = massIn[i];
  var t = 0u;
  if (m > MIN_VIS) {
    let r = radiusOf(m);
    let c = cellPos(q0, i);
    let sw = swept(c);
    if (sw != 0) {
      // the blade pushes it ahead, all of it, tangent to its arc; on a few radii (worn rubber) it leaves a film
      let rel = vec2f(U.dom.x + c.x - U.wiper.x, c.y - U.wiper.y);
      let phi = atan2(rel.x, rel.y);
      let d = f32(sw) * vec2f(cos(phi) / U.grid.z, -sin(phi) / U.grid.w);
      let worn = rnd(u32(length(rel) / 1.5e-3), 29u) < 0.05;
      // (the bow is ragged: now and then the water slips a cell along the blade as it goes)
      let x = rnd(i, salt() + 9u);
      let slip = select(0.0, select(-0.7853982, 0.7853982, x > 0.85), x < 0.15 || x > 0.85);
      t = dirOfAngle(atan2(d.y, d.x) + slip) + select(24u, 40u, worn);
      // Chatter: past the speed at which the air lifts the blade (U.gust.z), the lip loses its grip on the glass now
      // and then and the blade hops (stick-slip of the rubber on wet glass: Koenen & Sanon, "Tribological and
      // vibroacoustic behavior of a contact between rubber and glass (application to wiper blade)", Tribology
      // International 2007), at some 30 hops a second, leaving the water it passes over in bands across the stroke.
      let ph = U.wipe.x + U.wipe.y * (S.k.x + 0.5) / U.air.y;
      if (U.gust.z > 0.0 && rnd(u32(floor(ph * U.wipe.w * 30.0) + 4096.0), 37u) < 0.5 * U.gust.z) { t = 0u; }
    } else {
      // a drop touching a bigger one runs into it, all of it (coalescence)
      var best = m; var bd = vec2i(0);
      let R = i32(U.misc.z);
      for (var dj = -R; dj <= R; dj++) {
        for (var di = -R; di <= R; di++) {
          let q = q0 + vec2i(di, dj);
          if ((di == 0 && dj == 0) || !inGrid(q)) { continue; }
          let j = idx(q);
          let mn = massIn[j];
          if (mn < best || (mn == best && j < i)) { continue; }
          if (distance(c, cellPos(q, j)) < r + radiusOf(mn)) { best = mn; bd = vec2i(sign(vec2f(f32(di), f32(dj)))); }
        }
      }
      if (any(bd != vec2i(0))) {
        t = dirIndex(bd) + 24u;
      } else {
        // the forces on it: its weight down the glass, and the drag of the air at half its height
        var F = dropForce(m, r, airF[i]);
        // the shaking of the mount (a camera's: U.phys.w m/s^2 rms, a direction of its own each substep), which shakes
        // a drop loose once its inertia beats its pinning (Noblin, Buguin & Brochard-Wyart, "Vibrated sessile drops",
        // Eur. Phys. J. E 2004): the bigger drops wander, meet and merge, and are caught by the air
        if (U.phys.w > 0.0) { let th = TAU * rnd(i, salt() + 12u); F += 1000.0 * m * 1e-9 * U.phys.w * vec2f(cos(th), sin(th)); }
        let vd = runSpeed(F, r);
        if (vd > 0.0) {
          // (one cell per substep at most)
          let s = salt();
          let phi = atan2(F.y / U.grid.w, F.x / U.grid.z);
          let stp = length(vec2f(cos(phi) * U.grid.z, sin(phi) * U.grid.w));
          if (rnd(i, s) < vd * U.air.w / stp) {
            let k0 = i32(round(phi / 0.7853982));
            var w = array<f32, 3>(0.0, 0.0, 0.0); var tot = 0.0;
            for (var e = 0; e < 3; e++) {
              let kk = u32((k0 + e - 1 + 16) % 8);
              let q = q0 + dirOf(kk);
              var we = max(cos(f32(kk) * 0.7853982 - phi), 0.0);
              we *= we;
              if (inGrid(q)) { let j = idx(q); we *= aff(j) * (1.0 + 3.0 * step(MIN_VIS, massIn[j])); }
              w[e] = we; tot += we;
            }
            var x = rnd(i, s + 1u) * tot; var pick = 1;
            for (var e = 0; e < 3; e++) { if (x < w[e]) { pick = e; break; } x -= w[e]; }
            t = u32((k0 + pick - 1 + 16) % 8) + 8u;
          }
        }
      }
    }
  }
  tgt[i] = t;
}

// the water (mm^3) in a cell holding m after a drop of diameter d (mm) lands in it (WGSL_WATER_CORE wcLanded)
fn landed(m: f32, d: f32, x: f32) -> f32 { return wcLanded(m, m > MIN_VIS, d, U.phys.z, x); }
// what a cell keeps of its own water this substep
fn kept(t: u32, m: f32, i: u32) -> f32 {
  if ((t & 8u) == 0u) { return m; }
  if ((t & 32u) != 0u) { return min(m, RESID * 0.5); }
  if ((t & 16u) != 0u) { return 0.0; }
  return select(0.0, min(m, RESID), rnd(i, salt() + 2u) < 0.35);
}
@compute @workgroup_size(8, 8) fn gather(@builtin(global_invocation_id) id: vec3u) {
  let q0 = vec2i(id.xy);
  if (!inGrid(q0)) { return; }
  let i = idx(q0);
  var nm = kept(tgt[i], massIn[i], i);
  for (var k = 0u; k < 8u; k++) {
    let q = q0 - dirOf(k);
    if (!inGrid(q)) { continue; }
    let j = idx(q);
    let tn = tgt[j];
    if ((tn & 8u) != 0u && (tn & 7u) == k) { nm += massIn[j] - kept(tn, massIn[j], j); }
  }
  let s = salt();
  // a raindrop landing: a diameter of the Marshall-Palmer distribution (exponential, mean U.spawn.y mm), spread on
  // the glass into a bead of what it leaves there; and the finer drops of spray (Weir et al.: mostly 0.1-0.5 mm)
  if (rnd(i, s + 3u) < U.spawn.x) { let d = wcDiameter(U.spawn.y, rnd(i, s + 4u)); nm = landed(nm, d, rnd(i, s + 5u)); }
  if (rnd(i, s + 6u) < U.spawn.z) { let d = min(-0.2 * log(1.0 - 0.999 * rnd(i, s + 7u)), 1.5); nm = landed(nm, d, rnd(i, s + 8u)); }
  // (evaporation, in proportion to the drop's radius: see Water.frameCommon)
  nm = max(nm - U.spawn.w * radiusOf(nm) * 1e3, 0.0);
  massOut[i] = min(nm, U.phys.y);
}`;

// ---- the air over the windscreen ----------------------------------------------------------------------------------
// The car's shape, for the flow solve: its body (and glazing) rasterised from above into columns of 4 cm cells, each
// column solid from the lowest surface over it to the highest (the cabin under its canopy, the nose, the fenders);
// in the car's frame (x right, y up, z back). Run once per model at load (cars.js).
const VOX = 0.04;
function carSolid(m) {
  const t0 = performance.now();
  const P = m.body?.positions, I = m.body?.indices;
  if (!P || !I) return null;
  const meshes = [[P, I]];
  if (m.glazing?.positions && m.glazing?.indices) meshes.push([m.glazing.positions, m.glazing.indices]);
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const [Q] of meshes) for (let i = 0; i < Q.length; i += 3) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], Q[i + a]); hi[a] = Math.max(hi[a], Q[i + a]); }
  if (!(hi[0] > lo[0])) return null;
  // the domain: half a metre beside the car, a metre and more over it, 0.8 m ahead of its nose and behind its tail
  const x0 = -Math.max(-lo[0], hi[0]) - 0.6, y0 = lo[1] - 0.04, z0 = lo[2] - 0.8;
  const nx = Math.ceil(-2 * x0 / VOX), ny = Math.ceil((hi[1] - y0 + 1.2) / VOX), nz = Math.ceil((hi[2] - z0 + 0.8) / VOX);
  const top = new Float32Array(nx * nz).fill(-Infinity), bot = new Float32Array(nx * nz).fill(Infinity);
  const put = (x, y, z) => {
    const i = Math.floor((x - x0) / VOX), k = Math.floor((z - z0) / VOX);
    if (i < 0 || k < 0 || i >= nx || k >= nz) return;
    const c = k * nx + i;
    if (y > top[c]) top[c] = y; if (y < bot[c]) bot[c] = y;
  };
  // each triangle: the columns whose centres its footprint from above covers (the height of its plane there), and
  // points along its edges a cell apart (its steep faces, seen edge on from above)
  for (const [Q, J] of meshes) {
    for (let t = 0; t < J.length; t += 3) {
      const a = J[t] * 3, b = J[t + 1] * 3, c = J[t + 2] * 3;
      const ax = Q[a], ay = Q[a + 1], az = Q[a + 2], bx = Q[b], by = Q[b + 1], bz = Q[b + 2], cx = Q[c], cy = Q[c + 1], cz = Q[c + 2];
      for (const [px, py, pz, qx, qy, qz] of [[ax, ay, az, bx, by, bz], [bx, by, bz, cx, cy, cz], [cx, cy, cz, ax, ay, az]]) {
        const n = Math.min(256, Math.ceil(Math.hypot(qx - px, qy - py, qz - pz) / VOX));
        for (let s = 0; s <= n; s++) { const f = s / n; put(px + (qx - px) * f, py + (qy - py) * f, pz + (qz - pz) * f); }
      }
      const det = (bx - ax) * (cz - az) - (cx - ax) * (bz - az);
      if (Math.abs(det) < 1e-12) continue;
      const i0 = Math.max(0, Math.ceil((Math.min(ax, bx, cx) - x0) / VOX - 0.5)), i1 = Math.min(nx - 1, Math.floor((Math.max(ax, bx, cx) - x0) / VOX - 0.5));
      const k0 = Math.max(0, Math.ceil((Math.min(az, bz, cz) - z0) / VOX - 0.5)), k1 = Math.min(nz - 1, Math.floor((Math.max(az, bz, cz) - z0) / VOX - 0.5));
      for (let k = k0; k <= k1; k++) for (let i = i0; i <= i1; i++) {
        const x = x0 + (i + 0.5) * VOX, z = z0 + (k + 0.5) * VOX;
        const u = ((x - ax) * (cz - az) - (cx - ax) * (z - az)) / det, v = ((bx - ax) * (z - az) - (x - ax) * (bz - az)) / det;
        if (u < 0 || v < 0 || u + v > 1) continue;
        const y = ay + (by - ay) * u + (cy - ay) * v, col = k * nx + i;
        if (y > top[col]) top[col] = y; if (y < bot[col]) bot[col] = y;
      }
    }
  }
  const solid = new Uint32Array(nx * ny * nz);
  for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
    const c = k * nx + i;
    if (!(top[c] >= bot[c])) continue;
    const j0 = Math.max(0, Math.floor((bot[c] - y0) / VOX)), j1 = Math.min(ny - 1, Math.floor((top[c] - y0) / VOX));
    for (let j = j0; j <= j1; j++) solid[i + nx * (j + ny * k)] = 1;
  }
  return { dims: [nx, ny, nz], org: [x0, y0, z0], solid, ms: performance.now() - t0 };
}

// Potential flow (Laplace's equation for the velocity potential, phi = z far from the car: a unit air speed toward
// +z, the car's back) around the voxelised car: the glass and bodywork are walls the air cannot cross (no flow through
// a solid cell's faces), the ground below is a wall, the domain's other faces hold the free stream. Red-black
// successive over-relaxation on the GPU from the free stream, then the speed over the glass sampled two cells off
// its surface: the outer edge of the boundary layer the drops sit in. (Inviscid: no separation at the screen's
// header, where the drops leave the glass anyway; the corner at its foot is a stagnation region, as wind-tunnel
// water tests on windscreens show: Gaylard, Kirwan & Lynch, "Surface contamination of cars: A review", Proc. IMechE
// D 2017, and Hagemeier, Hartmann & Thevenin, "Practice of vehicle soiling investigations: A review", Int. J.
// Multiphase Flow 2011, where screen water is driven up the glass and out to the A-pillars.)
const SOR_ITERS = 360;
const AIR_CS = /* wgsl */`
struct AirU { dims: vec4f, org: vec4f, g0: vec4f, g1: vec4f }   // dims: nx ny nz, parity; org: corner, cell; g0: foot (y, z), up (y, z); g1: u at the grid's edge, cell sizes (u, v), cells across
@group(0) @binding(0) var<uniform> A: AirU;
@group(0) @binding(1) var<storage, read_write> phi: array<f32>;
@group(0) @binding(2) var<storage, read> solid: array<u32>;
@group(0) @binding(3) var<storage, read_write> outF: array<vec4f>;
fn nd() -> vec3i { return vec3i(A.dims.xyz); }
fn cidx(q: vec3i) -> u32 { let n = nd(); return u32(q.x + n.x * (q.y + n.y * q.z)); }
@compute @workgroup_size(4, 4, 4) fn sor(@builtin(global_invocation_id) id: vec3u) {
  let n = nd(); let q = vec3i(id);
  if (any(q >= n)) { return; }
  if (u32(q.x + q.y + q.z) % 2u != u32(A.dims.w)) { return; }
  let i = cidx(q);
  var s = 0.0; var c = 0.0;
  for (var k = 0; k < 6; k++) {
    var o = vec3i(0); o[k / 2] = select(-1, 1, (k & 1) == 1);
    let p = q + o;
    if (p.y < 0) { continue; }                                     // the ground: a wall
    if (any(p < vec3i(0)) || any(p >= n)) { s += A.org.z + (f32(p.z) + 0.5) * A.org.w; c += 1.0; continue; }   // free stream
    let j = cidx(p);
    if (solid[j] == 0u) { s += phi[j]; c += 1.0; }                 // (a solid neighbour: a wall, no flux)
  }
  if (c == 0.0) { return; }
  // a solid cell beside the air takes the mean of its fluid neighbours (a ghost value, so gradients near the wall
  // read sensibly); a fluid cell relaxes toward the mean of its fluid neighbours
  if (solid[i] != 0u) { phi[i] = s / c; } else { phi[i] = mix(phi[i], s / c, 1.94); }
}
fn isSolid(p: vec3f) -> bool {
  let q = vec3i(floor((p - A.org.xyz) / A.org.w));
  if (any(q < vec3i(0)) || any(q >= nd())) { return false; }
  return solid[cidx(q)] != 0u;
}
fn phiAt(p: vec3f) -> f32 {
  let g = (p - A.org.xyz) / A.org.w - 0.5;
  let b = vec3i(floor(g)); let f = g - floor(g);
  var v = 0.0;
  for (var k = 0; k < 8; k++) {
    let o = vec3i(k & 1, (k >> 1) & 1, (k >> 2) & 1);
    let q = clamp(b + o, vec3i(0), nd() - 1);
    let w = mix(1.0 - f, f, vec3f(o));
    v += phi[cidx(q)] * w.x * w.y * w.z;
  }
  return v;
}
// per cell of the glass's grid: the air's velocity along the glass per unit car speed (u, v), the boundary layer's
// run (m), and 1 where it was found
@compute @workgroup_size(8, 8) fn sample(@builtin(global_invocation_id) id: vec3u) {
  let GW = u32(A.g1.w);
  if (id.x >= GW || id.y >= u32(A.dims.w)) { return; }
  let u = A.g1.x + (f32(id.x) + 0.5) * A.g1.y; let v = (f32(id.y) + 0.5) * A.g1.z;
  let s3 = vec3f(0.0, A.g0.z, A.g0.w); let n = vec3f(0.0, A.g0.w, -A.g0.z);
  let P = vec3f(u, A.g0.x, A.g0.y) + s3 * v;
  // out from the plane (from a little behind it: a curved screen's sides lie behind the centre line's plane) to the
  // first air, then two cells further
  let h = A.org.w;
  var t = -0.2; var found = false;
  for (var k = 0; k < 40; k++) {
    if (!isSolid(P + n * t) && !isSolid(P + n * (t + h))) { found = true; break; }
    t += 0.5 * h;
  }
  var o = vec4f(0.0, 0.7, 0.3 + v, 0.0);
  if (found) {
    let X = P + n * (t + 2.0 * h);
    let gr = vec3f(phiAt(X + vec3f(h, 0.0, 0.0)) - phiAt(X - vec3f(h, 0.0, 0.0)),
                   phiAt(X + vec3f(0.0, h, 0.0)) - phiAt(X - vec3f(0.0, h, 0.0)),
                   phiAt(X + vec3f(0.0, 0.0, h)) - phiAt(X - vec3f(0.0, 0.0, h))) / (2.0 * h);
    // (the layer starts afresh in the slow corner at the screen's foot, about a hand's width ahead of it)
    o = vec4f(gr.x, dot(gr, s3), 0.15 + v, 1.0);
  }
  outF[id.y * GW + id.x] = o;
}`;

class AirSolve {
  async init() {
    const m = shader('glass-air', AIR_CS);
    [this.pSor, this.pSample] = await Promise.all([
      computePipeline({ label: 'glass-air-sor', layout: 'auto', compute: { module: m, entryPoint: 'sor' } }),
      computePipeline({ label: 'glass-air-sample', layout: 'auto', compute: { module: m, entryPoint: 'sample' } }),
    ]);
  }
  // Encodes the solve for the car's shape vox (carSolid) and the glass frame (cars.glassOf), writing the air over each
  // cell of the GW x GH grid into out. The scratch buffers are freed after the queue has run it.
  solve(enc, vox, frame, GW, GH, out) {
    const [nx, ny, nz] = vox.dims, N = nx * ny * nz;
    const phi = storageBuffer('glass-air-phi', N * 4), solid = storageBuffer('glass-air-solid', N * 4);
    const init = new Float32Array(N);
    for (let k = 0; k < nz; k++) init.fill(vox.org[2] + (k + 0.5) * VOX, k * nx * ny, (k + 1) * nx * ny);
    gpu.device.queue.writeBuffer(phi, 0, init);
    gpu.device.queue.writeBuffer(solid, 0, vox.solid);
    const xlo = frame[16], xhi = frame[17], L = frame[18];
    const ub = [0, 1].map((p) => {
      const b = uniformBuffer('glass-air-u', 64);
      gpu.device.queue.writeBuffer(b, 0, new Float32Array([nx, ny, nz, p, ...vox.org, VOX, frame[12], frame[13], frame[14], frame[15], xlo, (xhi - xlo) / GW, L / GH, GW]));
      return b;
    });
    const su = uniformBuffer('glass-air-su', 64);
    gpu.device.queue.writeBuffer(su, 0, new Float32Array([nx, ny, nz, GH, ...vox.org, VOX, frame[12], frame[13], frame[14], frame[15], xlo, (xhi - xlo) / GW, L / GH, GW]));
    const g = ub.map((b) => entryBindGroup(this.pSor, AIR_CS, 'sor', [b, phi, solid, out], 'glass-air-sor'));
    const gs = entryBindGroup(this.pSample, AIR_CS, 'sample', [su, phi, solid, out], 'glass-air-sample');
    const c = enc.beginComputePass({ label: 'glass-air' });
    c.setPipeline(this.pSor);
    for (let it = 0; it < SOR_ITERS; it++) for (const p of [0, 1]) { c.setBindGroup(0, g[p]); c.dispatchWorkgroups(Math.ceil(nx / 4), Math.ceil(ny / 4), Math.ceil(nz / 4)); }
    c.setPipeline(this.pSample); c.setBindGroup(0, gs); c.dispatchWorkgroups(Math.ceil(GW / 8), Math.ceil(GH / 8));
    c.end();
    this.pending = [phi, solid, ...ub, su];
    this.cells = N;
  }
  release() {
    const p = this.pending; this.pending = null;
    if (p) gpu.device.queue.onSubmittedWorkDone().then(() => p.forEach((b) => b.destroy()));
  }
}

// ---- the water on a pane: the simulation -------------------------------------------------------------------------
// How fast a drop dries (mm^3/s per mm of its base radius), at rain 0..1, in air moving past it at speed m/s. A sessile
// drop evaporates as fast as its vapour diffuses away: dV/dt = -pi R D dc (0.27 theta^2 + 1.30) / rho for a cap of
// contact angle theta (Hu & Larson, "Evaporation of a sessile droplet on a substrate", J. Phys. Chem. B 2002; the
// rate in proportion to its radius, as Picknett & Bexon measured, J. Colloid Interface Sci. 1977), with D = 2.5e-5
// m^2/s for water vapour in air and dc the air's shortfall of vapour from saturation (12.8 g/m^3 at 15 C): about 2 per
// cent of it in rain, 10 per cent once it stops. Moving air carries the vapour off faster, by the Ranz-Marshall
// Sherwood number Sh / 2 = 1 + 0.3 Re^0.5 Sc^(1/3) (Ranz & Marshall, Chem. Eng. Prog. 1952) for a drop 2 mm across
// in air at half the car's speed. So a millimetre drop in still air outlasts a race's rain by an hour, and one at
// racing speed dries in minutes; the air sheds the bigger ones far sooner (the simulation above).
function evaporation(rain, speed) {
  const dc = 12.8e-3 * (0.1 - 0.08 * Math.min(Math.max(rain, 0), 1));
  const still = Math.PI * 1e-3 * 2.5e-5 * dc * (0.27 * 1.40 ** 2 + 1.30) / 1000 * 1e9;
  const re = 0.5 * speed * 2e-3 / 1.5e-5;
  return still * (1 + 0.3 * Math.sqrt(re) * 0.6 ** (1 / 3));
}
class Water {
  constructor(GW, GH) {
    this.GW = GW; this.GH = GH;
    this.u = new Float32Array(60);
    this.active = false; this.reset = true; this.key = ''; this.seed = 0; this.steps = 4;
  }
  async initSim() {
    const m = shader('glass-sim', SIM_CS);
    [this.pDecide, this.pGather] = await Promise.all([
      computePipeline({ label: 'glass-decide', layout: 'auto', compute: { module: m, entryPoint: 'decide' } }),
      computePipeline({ label: 'glass-gather', layout: 'auto', compute: { module: m, entryPoint: 'gather' } }),
    ]);
    const n = this.GW * this.GH;
    this.U = uniformBuffer('glass-u', this.u.byteLength);
    this.stepU = uniformBuffer('glass-steps', 256 * MAX_STEPS);
    const st = new Float32Array(64 * MAX_STEPS);
    for (let k = 0; k < MAX_STEPS; k++) st[k * 64] = k;
    gpu.device.queue.writeBuffer(this.stepU, 0, st);
    this.mass = [storageBuffer('glass-water-a', n * 4), storageBuffer('glass-water-b', n * 4)];
    this.tgt = storageBuffer('glass-target', n * 4);
    this.air = storageBuffer('glass-air', n * 16);
    this.gSim = [];
    for (let k = 0; k < MAX_STEPS; k++) {
      const res = [this.U, { buffer: this.stepU, offset: 256 * k, size: 16 }, this.mass[k & 1], this.tgt, this.mass[1 - (k & 1)], this.air];
      this.gSim.push([entryBindGroup(this.pDecide, SIM_CS, 'decide', res, 'glass-decide'), entryBindGroup(this.pGather, SIM_CS, 'gather', res, 'glass-gather')]);
    }
  }
  // The common part of a frame's uniforms: the substeps (enough that the fastest drop and the blade's tip move at
  // most a cell in one), the car's speed, the rain and spray landing per cell per substep.
  // flux: drops per m^2 per s and their mean diameter (rainFlux); sprayN: spray drops per m^2 per s
  frameCommon(speed, dt, flux, sprayN, tip = 0, most = MAX_STEPS, rain = 1) {
    const u = this.u, cu = u[2], cv = u[3];
    // (even: the water ends in mass[0], which the drawing reads)
    let n = Math.min(most, Math.max(2, Math.ceil(dt * Math.max(DROP_RUN, tip) / Math.min(cu, cv))));
    n += n & 1;
    this.steps = n;
    const h = dt / n;
    u[7] = this.seed = (this.seed + 1) % 65536;
    u[8] = speed; u[9] = n; u[11] = h;
    u[12] = flux[0] * cu * cv * h; u[13] = flux[1];
    u[14] = sprayN * cu * cv * h;
    u[15] = evaporation(rain, speed) * h;
    u[52] = 0.078; u[53] = 80; u[55] = 0;            // pinning (see the top), the most water in a cell, no shaking
  }
  simulate(enc) {
    if (this.reset) { enc.clearBuffer(this.mass[0]); enc.clearBuffer(this.mass[1]); this.reset = false; }
    gpu.device.queue.writeBuffer(this.U, 0, this.u);
    const n = this.steps;
    const c = enc.beginComputePass({ label: 'glass-sim' });
    const gx = Math.ceil(this.GW / 8), gy = Math.ceil(this.GH / 8);
    for (let k = 0; k < n; k++) {
      c.setPipeline(this.pDecide); c.setBindGroup(0, this.gSim[k][0]); c.dispatchWorkgroups(gx, gy);
      c.setPipeline(this.pGather); c.setBindGroup(0, this.gSim[k][1]); c.dispatchWorkgroups(gx, gy);
    }
    c.end();
  }
}

// The volume share of rain in the air (Marshall-Palmer's water content, pi N0 / Lambda^4) at `rain`: for comparing spray.
const rainContent = (rain) => { const R = rain * RAIN_MAX; if (R < 0.05) return 0; const L = 4.1 * R ** -0.21; return Math.PI * 8000 / L ** 4 * 1e-9; };
// spray drops per m^3 of air, for a water share c (drops of mean diameter 0.2 mm: pi/6 E[D^3] = pi 0.2^3 mm^3)
const sprayDrops = (c) => c / (Math.PI * 0.008e-9);

// ---- the windscreen ------------------------------------------------------------------------------------------------
const GW = 384, GH = 320;
const DRAW_FS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_GLASS}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> U: GlassU;
@group(0) @binding(2) var<storage, read> water: array<f32>;
@group(0) @binding(3) var depthTex: texture_depth_2d;
@group(0) @binding(4) var fineTex: texture_2d<f32>;
@group(0) @binding(5) var coarseTex: texture_2d<f32>;
@group(0) @binding(6) var lin: sampler;
@group(0) @binding(7) var skyTex: texture_cube<f32>;
@group(0) @binding(8) var<storage, read> airD: array<vec4f>;
${WGSL_VIEW_RAY}
fn rotCar(d: vec3f) -> vec3f { return vec3f(dot(U.r0.xyz, d), dot(U.r1.xyz, d), dot(U.r2.xyz, d)); }
fn toWorld(d: vec3f) -> vec3f { return U.r0.xyz * d.x + U.r1.xyz * d.y + U.r2.xyz * d.z; }
fn fresnel02(c: f32) -> f32 { return 0.02 + 0.98 * pow(1.0 - sat(c), 5.0); }
// The scene outside in world direction d, blurred over a cone of about a radians: the frame (between two levels of
// the bloom chain) where it shows the outside that way, else the environment probe (the sky, and a stand-in ground
// below the horizon). A drop sits outside the glass: much of its wide field (above the roof, below the cowl) is out
// of the frame or hidden in it by the cabin, which does not shade the drop.
// The probe holds the sky and the light of the sun and moon, but not what lights the air close by: the floodlights,
// the haze and spray they light, the lamps of the cars ahead. At night it was near black, and every drop turned into a
// black speck on a screen glowing with lit spray. So where the drop's field leaves the frame, it sees half the probe
// and half the scene just behind the drop itself (fb, blurred over a tenth of a radian: the light around it, as
// screen-space refraction falls back on the unrefracted image).
fn sceneDir(d: vec3f, a: f32, fb: vec2f) -> vec3f {
  let lv = clamp(log2(a * f32(textureDimensions(skyTex).x) / 1.5708), 0.0, f32(textureNumLevels(skyTex) - 1u));
  let env = mix(textureSampleLevel(skyTex, lin, d, lv).rgb * view.preExp.x, sceneAt(fb, max(a, 0.1)), 0.5);
  let cc = view.viewProjNJ * vec4f(view.camPos.xyz + d * 1000.0, 1.0);
  if (cc.w < 1e-3) { return env; }
  let uv = ndcToUv(cc.xy / cc.w);
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return env; }
  let z = view.camRight.w / max(textureLoad(depthTex, min(vec2i(uv * view.size.xy), vec2i(view.size.xy) - 1), 0), 1e-7);
  return mix(env, sceneAt(uv, a), smoothstep(1.2, 2.5, z));
}
fn sceneAt(uv: vec2f, a: f32) -> vec3f {
  let rf = f32(textureDimensions(fineTex).y); let rc = f32(textureDimensions(coarseTex).y);
  // rows of the frame whose texel spans a: the frame is 2 tan(fovY / 2) tall
  let rows = 2.0 * view.misc.y / max(a, 1e-4);
  let w = sat(log2(rf / rows) / log2(rf / rc));
  return mix(textureSampleLevel(fineTex, lin, uv, 0.0).rgb, textureSampleLevel(coarseTex, lin, uv, 0.0).rgb, w);
}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let dirW = viewRayUV(in.uv, vec2f(0.0));                 // (one along the view axis)
  let e = rotCar(view.camPos.xyz) + vec3f(U.r0.w, U.r1.w, U.r2.w);
  let r = rotCar(dirW);
  let n = vec3f(0.0, U.frame.w, -U.frame.z);               // the glass's outward normal
  let s3 = vec3f(0.0, U.frame.z, U.frame.w);
  let B = vec3f(0.0, U.frame.x, U.frame.y);
  let dn = dot(n, r);
  if (dn <= 1e-4) { return vec4f(0.0); }
  let t = dot(n, B - e) / dn;                              // the glass's view depth along this pixel
  if (t <= 0.0) { return vec4f(0.0); }
  let h = e + r * t;
  let u = h.x; let v = dot(h - B, s3);
  if (u < U.ext.x || u > U.ext.y || v < 0.0 || v > U.ext.z) { return vec4f(0.0); }
  // a pillar, the dashboard or a mirror inside the cabin, in front of the glass; or the roof's lining just behind the
  // plane where the real screen curves back from it at its top (through the glass the nearest thing is the car's
  // own bodywork, a hand's width and more beyond it)
  let dz = textureLoad(depthTex, min(vec2i(in.uv * view.size.xy), vec2i(view.size.xy) - 1), 0);
  if (view.camRight.w / max(dz, 1e-7) < t * 0.97 + 0.08) { return vec4f(0.0); }
  // The camera is focused on the road, so the rays that make this pixel cross the glass as a bundle the width of its
  // entrance pupil, drawn out along the slope by the oblique view: every drop is seen blurred by that disc. So the
  // pixel is the mean of rays spread over it (a Vogel disc, turned per pixel), all parallel, each entering the glass
  // at its own point.
  let rl = length(r); let rn = r / rl;
  let cosI = max(dn / rl, 0.15);
  let fp = t * rl * (2.0 * view.misc.y * view.outSize.w * U.misc.x) / cosI;
  let pupil = U.misc.y;
  let rb = vec2f(max(pupil, 0.5 * fp), max(pupil / cosI, 0.5 * fp));
  let p = vec2f(u - U.dom.x, v);
  let g0 = vec2i(floor(p / U.grid.zw));
  // what the cabin shows where the light is totally reflected back into it (the dashboard below the glass)
  let cabin = textureSampleLevel(coarseTex, lin, vec2f(in.uv.x, min(in.uv.y + 0.3, 0.97)), 0.0).rgb;
  // the drops that reach the disc (the biggest few), and the specks too small to matter one by one
  var cand: array<vec4f, 8>; var cand2: array<vec4f, 8>; var nc = 0; var mist = 0.0;
  for (var dj = -3; dj <= 3; dj++) {
    for (var di = -3; di <= 3; di++) {
      let q = g0 + vec2i(di, dj);
      if (!inGrid(q)) { continue; }
      let j = idx(q);
      let m = water[j];
      if (m < MIN_VIS) { continue; }
      let rr = radiusOf(m);
      if (rr < 1.5e-4) { mist += PI * rr * rr; continue; }
      let cp = cellPos(q, j);
      // (out of reach even drawn out its furthest, 2.5^(2/3) = 1.84 times: skipped before its forces are worked out)
      let d2 = (p - cp) / (rb + rr * 2.12);
      if (dot(d2, d2) > 1.0) { continue; }
      // A running drop is drawn out along its way (Le Grand, Daerr & Limat, "Shape and motion of drops sliding down
      // an inclined plane", J. Fluid Mech. 2005: the faster, the longer, toward a corner at the rear): its speed
      // from the same forces the simulation moves it by, the cap stretched by s^(2/3) along and s^(-1/3) across
      // (its water kept).
      let F = dropForce(m, rr, airD[j]);
      let ex = vec4f(normalize(F + vec2f(0.0, -1e-12)), wcStretch(runSpeed(F, rr)));
      let dd = (p - cp) / (rb + rr * ex.z * 1.15);
      if (dot(dd, dd) > 1.0) { continue; }
      if (nc < 8) { cand[nc] = vec4f(cp, rr, f32(j)); cand2[nc] = ex; nc++; }
      else {
        var lo = 0; for (var k = 1; k < 8; k++) { if (cand[k].z < cand[lo].z) { lo = k; } }
        if (rr > cand[lo].z) { cand[lo] = vec4f(cp, rr, f32(j)); cand2[lo] = ex; }
      }
    }
  }
  var col = vec3f(0.0); var al = 0.0;
  if (nc > 0) {
    let rw = refract(rn, -n, 1.0 / 1.333);
    let T0 = 1.0 - fresnel02(dot(rn, n));
    // (the same disc for every pixel: turned per pixel, the inside of a drop would be a grain of eight unrelated views,
    // which nothing after this pass averages away)
    let turn = 0.0;
    for (var k = 0; k < 8; k++) {
      // a ray of the bundle: where it meets the glass, and the drop there (the highest cap over that point)
      let a = f32(k) * 2.3999632 + turn; let rad = sqrt((f32(k) + 0.5) / 8.0);
      let qk = p + rb * rad * vec2f(cos(a), sin(a));
      var bestH = 0.0; var bi = -1; var bre = 0.0;
      for (var c = 0; c < nc; c++) {
        let e = cand2[c];
        let d0 = qk - cand[c].xy; let rr = cand[c].z;
        let d = vec2f(dot(d0, e.xy) / e.z, dot(d0, vec2f(-e.y, e.x)) / e.w);     // (in the drop's own frame, unstretched)
        // (the bigger drops a little out of round)
        let hj = jit(u32(cand[c].w) + 7u); let an = atan2(d.y, d.x);
        let re = rr * (1.0 + smoothstep(0.8e-3, 2.0e-3, rr) * (0.09 * sin(3.0 * an + 6.3 * hj.x) + 0.05 * sin(5.0 * an + 6.3 * hj.y)));
        let dl = length(d);
        if (dl >= re) { continue; }
        let Rs = re / SIN_C;
        let hh = sqrt(Rs * Rs - dl * dl) - Rs * COS_C;
        if (hh > bestH) { bestH = hh; bi = c; bre = re; }
      }
      if (bi < 0) { continue; }
      // through the drop, a cap of a sphere (centre below the glass by Rs cos theta_c): into the water at the flat
      // glass, across to the curved face and out; where the face reflects it totally the ray crosses the drop again
      // (up to twice), and one that comes back down through the glass shows the cabin behind the eye
      // (a stretched drop: traced as the sphere's cap in its own frame, where it is round)
      let cd = cand[bi]; let ex = cand2[bi];
      let E1 = vec3f(ex.x, 0.0, 0.0) + s3 * ex.y; let E2 = vec3f(-ex.y, 0.0, 0.0) + s3 * ex.x;
      let Rs = bre / SIN_C;
      // The drop is a lens of focal length about 3 Rs (a ball lens's face, n = 1.33): the directions it sends this
      // ray's share of the pupil (an eighth of the disc, about 2 rb / 2.8 across) span 2 rb / (2.8 x 3 Rs) radians,
      // so the scene is read blurred over that cone (half as wide again, so that the shares overlap without gaps),
      // not at a point (a floodlight in the drop's field lights the drop softly, as an out-of-focus drop does,
      // instead of one pixel in eight at its full brightness).
      let cone = rb.x / (2.83 * Rs);
      // (the drop's frame: E1 along its run, E2 across, n out of the glass; WGSL_WATER_CORE wcCap)
      let pl = vec3f(U.dom.x + qk.x, 0.0, 0.0) + s3 * qk.y - (vec3f(U.dom.x + cd.x, 0.0, 0.0) + s3 * cd.y);
      let o = wcCap(vec3f(dot(pl, E1), dot(pl, E2), 0.0), vec3f(dot(rw, E1), dot(rw, E2), dot(rw, n)), Rs, COS_C, ex.zw);
      var thru = cabin * abs(o.w) * T0;
      if (o.w > 0.0) { thru = sceneDir(toWorld(E1 * o.x + E2 * o.y + n * o.z), cone, in.uv) * (o.w * T0); }
      col += thru; al += 1.0;
    }
    col *= 0.125; al *= 0.125;
  }
  // The specks too small to draw one by one cover their share of the glass (their footprints' area over the cells
  // searched); each is a lens of a fraction of a millimetre's focal length, which spreads the light it passes over a
  // cone of some 20 degrees (and its rim, as a big drop's, returns the cabin's), so the share of the light they pass
  // is the scene that blurred.
  let cov = min(mist / (49.0 * U.grid.z * U.grid.w), 1.0) * (1.0 - al);
  if (cov > 0.0) { col += cov * (0.58 * sceneAt(in.uv, 0.35) + 0.42 * cabin); al += cov; }
  // The film the blade leaves behind it: water a volume with a thickness, not a tint. A blade squeegees the glass down
  // to a film of a micrometre or so, which bends the light by far less than a pixel; but a worn rubber leaves ridges
  // along its stroke, some 20 um thick and about a millimetre apart, each a cylindrical lenslet. Refraction through a
  // film of thickness h(x) turns a ray by (n - 1) dh/dx: up to 0.33 x 20e-6 x 2 pi / 1e-3 = 0.04 rad across the ridges
  // (along the blade), so the bundle of one pixel, spanning a ridge or two, sees the scene smeared along the blade
  // by up to that much, and a bright light becomes a short streak. The film dewets and dries in a fraction of a
  // second (U.blade.w), its ridges thinning with it, and covers only the worn stretches (a share of the radii).
  if (U.wiper.w > 0.5) {
    let rel = vec2f(u - U.wiper.x, v - U.wiper.y);
    let rho = length(rel);
    let sp = (atan2(rel.x, rel.y) - U.blade.x) / U.blade.y;
    if (rho > U.wipe.z * U.wiper.z && rho < U.wiper.z && abs(sp) < 1.0) {
      // the time since the blade last passed this point: its phase then was x1 or pi - x1 (wcWiper turned back)
      let x1 = asin(clamp(sin(sp * 1.1197695) / 0.90, -1.0, 1.0)); let x2 = PI - x1;
      let ago = min(fract((U.blade.z - x1) / TAU), fract((U.blade.z - x2) / TAU)) * TAU * U.wipe.w;
      let life = exp(-ago / U.blade.w);
      // The whole arc: behind a sound lip a film of about a micrometre, its thickness rippled across the stroke as
      // the lip's pressure varies along the blade (some 1e-3 rad of deflection: lamps drawn into faint lines); on
      // the worn radii, in bands a few millimetres wide, the ridges; and where the air lifts the blade (U.gust.z) a
      // thicker film over all of it. The film breaks up as it dewets from the coated glass (a film this thin on a
      // surface it does not wet is unstable and ruptures into droplets within a fraction of a second: de Gennes,
      // Brochard-Wyart & Quere, "Capillarity and Wetting Phenomena", 2004, ch. 7), and for a moment the droplets it
      // leaves scatter the light into a faint haze over the wiped arc: lamps at night glow and streak behind the
      // blade, then the arc clears.
      let band = smoothstep(0.55, 0.9, rnd(u32(rho / 4e-3), 31u));
      let cover = life * min(0.35 + 0.65 * band + U.gust.z, 1.0);
      if (cover > 0.004) {
        // along the blade on the screen: the projection of the radial direction at this point
        let rd = normalize(rel);
        let h2 = h + vec3f(rd.x, 0.0, 0.0) * 0.02 + s3 * (rd.y * 0.02);
        let c1 = view.viewProjNJ * vec4f(toWorld(h2 - vec3f(U.r0.w, U.r1.w, U.r2.w)), 1.0);
        let sd = normalize(ndcToUv(c1.xy / c1.w) - in.uv + vec2f(1e-6));
        // the deflection across the ridges (rad), as a length on the screen (the frame is 2 tan(fovY / 2) tall)
        let dev = (0.003 + 0.037 * band + 0.03 * U.gust.z) * life / (2.0 * view.misc.y);
        var st = vec3f(0.0);
        for (var k = -3; k <= 3; k++) { st += textureSampleLevel(fineTex, lin, in.uv + sd * (f32(k) / 3.0 * dev), 0.0).rgb; }
        // (the haze of the droplets it breaks into: rising as the film ruptures, over the first tenth of a second,
        // fading as they dry; a few per cent of the light spread over some 20 degrees)
        let hz = 0.06 * (1.0 - exp(-ago / 0.08)) * cover;
        st = mix(st / 7.0, sceneAt(in.uv, 0.35), hz / max(cover, 1e-4));
        let fa = cover * (1.0 - al);
        col += fa * st; al += fa;
      }
    }
  }
  return vec4f(col, al);
}`;

class Windscreen extends Water {
  constructor() {
    super(GW, GH);
    this.frame = new Float32Array(28);       // cars.glassOf fills it
    this.airKey = '';
    this.vox = null;
  }
  async init() {
    this.solver = new AirSolve();
    const [, , pDraw] = await Promise.all([this.initSim(), this.solver.init(), fullscreenPipeline('glass-water', DRAW_FS, [{ format: 'rgba16float' }])]);
    this.pDraw = pDraw;
  }
  // at the display size; fine, coarse: the frame averaged down to about 270 and 34 rows (post.js WATER_DOWN_FS), the
  // scene the drops show
  resize(w, h, viewUbo, depthView, fineView, coarseView) {
    // (a drop of a millimetre or two at half a metre is a few pixels at 1080 rows: the pass draws at about that)
    this.ds = Math.max(1, Math.round(h / 1080));
    if (this.tex) this.tex.destroy();
    this.tex = texture('glass-water', 'rgba16float', Math.ceil(w / this.ds), Math.ceil(h / this.ds));
    this.view = this.tex.createView();
    this._res = [viewUbo, this.U, this.mass[0], depthView, fineView, coarseView, sampler('linear')];
    this.gDraw = null; this._sky = null;
  }
  // Each frame: frame = the glass of the car whose cockpit the camera is in (cars.glassOf), or null; rain 0..1; the
  // car's speed (m/s); key names the car and its model (a new one starts dry); time: the renderer's clock for this
  // frame and car the car's index, for the wiper's swing (as cars.js wiperAngle); vox: the car's shape for the air
  // (cars.js airShapeOf); spray: the water share of the spray in the air ahead (sprayAhead).
  set(frame, rain, speed, dt, key = '', time = 0, car = 0, vox = null, spray = 0) {
    this.active = !!frame;
    if (!frame) return;
    if (key !== this.key) { this.key = key; this.reset = true; }
    if (vox !== this.vox) { this.vox = vox; this.airKey = ''; }
    dt = Math.min(dt, 0.05);
    const u = this.u, [by, bz, sy, sz] = [frame[12], frame[13], frame[14], frame[15]], xlo = frame[16], xhi = frame[17], L = frame[18];
    const cu = (xhi - xlo) / GW, cv = L / GH;
    u[0] = GW; u[1] = GH; u[2] = cu; u[3] = cv;
    u[4] = xlo; u[5] = L; u[6] = Math.max(Math.abs(xlo), Math.abs(xhi));
    u[10] = 9.81 * sy;
    // the car's wiper: its swing (wiperProfileWgsl) about where it parks while it rains (cars.js wiperAngle), its phase
    // kept in double precision here
    const on = rain >= 0.02 && frame[25] > 0;
    const T = wiperPeriod(rain), w = 2 * Math.PI / T, ph0 = ((car * 0.618) % 1) * 2 * Math.PI;
    const phase = (t) => (w * t + ph0) % (2 * Math.PI);
    u[16] = frame[20]; u[17] = frame[21]; u[18] = frame[22]; u[19] = on ? 1 : 0;
    u[20] = phase(time - dt); u[21] = w * dt; u[22] = 0.25; u[23] = 1 / w;
    u[24] = frame[24]; u[25] = frame[23]; u[26] = phase(time); u[27] = 0.18 + 0.2 * lift(speed);
    u[58] = lift(speed); u[59] = 0;
    u.set(frame.subarray(0, 12), 28);
    u[40] = by; u[41] = bz; u[42] = sy; u[43] = sz;
    u[44] = xlo; u[45] = xhi; u[46] = L; u[47] = 1;
    u[48] = this.ds || 1; u[49] = 0.7e-3; u[50] = 2; u[51] = 0;
    // rain met by the glass (outward normal (0, sz, -sy)) moving forward, and the spray ahead met at the car's speed
    const flux = rainFlux(rain, sz, -sy, speed);
    const sprayN = sprayDrops(spray) * speed * Math.max(sy, 0);
    this.frameCommon(speed, dt, flux, sprayN, on ? frame[23] * w * frame[22] * WIPER_PEAK : 0, MAX_STEPS, rain);
    u[54] = 5 * sz + speed * Math.max(sy, 0);        // the speed the rain meets the glass at, along its normal
    this.lastSpray = spray; this.lastFlux = flux;
  }
  // the water share of the spray ahead of car `me` in the race (sprayAhead), for set and the lens
  sprayAhead(race, me, wet) { return sprayAhead(race, me, wet); }
  // The simulation and the drawing, when the camera is in a closed cockpit; returns whether it drew.
  run(enc) {
    if (!this.active || !this._res || !this.sky) return false;
    if (this._sky !== this.sky) {
      // (the environment probe: set by the caller, main.js, as the renderer's atmosphere cube)
      this._sky = this.sky;
      this.gDraw = entryBindGroup(this.pDraw, DRAW_FS, 'fs_main', [...this._res, this.sky, this.air], 'glass-water');
    }
    if (this.airKey !== this.key) {
      // the air over this car's glass, solved once per model (none known: a uniform flow up the glass)
      this.airKey = this.key;
      if (this.vox) {
        // (in a command buffer of its own, ahead of the frame's)
        const t0 = performance.now(), e2 = gpu.device.createCommandEncoder({ label: 'glass-air' });
        this.solver.solve(e2, this.vox, this.frame, GW, GH, this.air);
        gpu.device.queue.submit([e2.finish()]);
        this.solver.release();
        this.airSolveMs = performance.now() - t0;
      } else {
        const a = new Float32Array(GW * GH * 4);
        for (let j = 0; j < GH; j++) for (let i = 0; i < GW; i++) a.set([0, 0.8, 0.15 + (j + 0.5) * this.u[3], 0], (j * GW + i) * 4);
        gpu.device.queue.writeBuffer(this.air, 0, a);
      }
    }
    this.simulate(enc);
    drawFullscreen(enc, this.pDraw, [this.view], [this.gDraw], 'glass-water', [0, 0, 0, 0]);
    return true;
  }
}

// The wiper's period (s) at rain 0..1: 40 cycles a minute in light rain to 60 in heavy, the two speeds Bosch
// Motorsport's Wiper Direct Actuator offers (it is calibrated from 0 to 60 cycles a minute; the WDD2 direct drive
// reaches 63; FMVSS 104 asks at least 45 a minute of a road car's highest setting). Shared with cars.js wiperAngle.
const wiperPeriod = (rain) => 60 / (40 + 20 * Math.min(Math.max(rain, 0), 1));
const wiperPeriodWgsl = (rain) => `(60.0 / (40.0 + 20.0 * clamp(${rain}, 0.0, 1.0)))`;
// The air would lift a blade off the glass at speed (the lift on its section grows with the square of the speed), but a
// prototype's wiper is built to stay on the glass at its top speed: a pre-curved beam blade matched to the screen,
// a spoiler that turns the oncoming air into load on the blade, a stiff arm spring and a direct-drive actuator
// (Bosch Motorsport WDA/WDD2). These cars wipe in the rain at over 300 km/h on the Mulsanne, so the blade keeps its
// contact at every speed here: no lift, no chatter (the hooks for them stay at zero: decide, u[27], u[58]).
const lift = () => 0;

// ---- the camera's port ---------------------------------------------------------------------------------------------
// The water on the glass in front of a camera outside the car (its port, or the filter on a TV lens), or on an open
// car's helmet visor: the same simulation on a grid over the frame (LENS_SPAN x 1 frame heights, LENS_ROWS cells per
// frame height), the frame being about 2.2 cm tall on the glass of a compact camera's port 2 cm before the lens (3.4 cm on a visor 3 cm before
// the eye). The air meets the glass head on: on a camera's port it parts from the stagnation point at the middle and
// runs out over the face of the housing, as over a disc facing the stream (Lamb, "Hydrodynamics", 1932, art. 108:
// u = (2 / pi) V rho / sqrt(R^2 - rho^2) on the face of a disc of radius R; here a housing of 3 cm), in a laminar
// layer a fraction of a millimetre thick, so a drop meets nearly the full speed: at speed the drops are blown out
// from the middle to the edges and off. On a helmet the face of a sphere (u = 1.5 V sin(rho / R), R = 14 cm), the
// stagnation point below the eyes, in the cockpit's sheltered air (0.7 of the car's speed).
class LensWater extends Water {
  constructor() { super(Math.round(LENS_ROWS * LENS_SPAN), LENS_ROWS); this.mode = ''; }
  async init() { await this.initSim(); }
  airField(mode) {
    const visor = mode === 'visor', H = visor ? 0.034 : 0.022, cell = H / LENS_ROWS;
    const R = visor ? 0.14 : 0.03, k = visor ? 0.7 : 1, cy = visor ? -0.35 * H : 0;
    const zl = -2.4 * Math.sqrt(1.5e-5 * R * (visor ? 1 / 1.5 : Math.PI / 2));     // -(Hiemenz thickness) x sqrt(V)
    const a = new Float32Array(this.GW * this.GH * 4);
    for (let j = 0; j < this.GH; j++) for (let i = 0; i < this.GW; i++) {
      const x = (i + 0.5) * cell - LENS_SPAN * H / 2, y = (j + 0.5) * cell - H / 2 - cy, rho = Math.hypot(x, y) + 1e-6;
      const s = visor ? 1.5 * Math.sin(Math.min(rho / R, 1.5)) : (2 / Math.PI) * Math.min(rho, 0.95 * R) / Math.sqrt(R * R - Math.min(rho, 0.95 * R) ** 2);
      a.set([k * s * x / rho, k * s * y / rho, zl, 1], (j * this.GW + i) * 4);
    }
    gpu.device.queue.writeBuffer(this.air, 0, a);
    return { H, cell };
  }
  // Each frame: rain 0..1, the camera's speed through the air (m/s, 0 for one standing by the track), mode 'lens' or
  // 'visor', key: a new one starts dry; spray as for the windscreen.
  // The port stays wet after the rain stops: its drops are only shed by the air or dried (evaporation), so the
  // simulation runs on while water is left on it (this.water: the total, read back from the GPU twice a second).
  set(rain, speed, dt, mode = 'lens', key = '', spray = 0) {
    if (key !== this.key) { this.key = key; this.reset = true; this.water = 0; }
    this.readback();
    this.active = rain > 0.01 || this.water > 0.05;
    if (!this.active) return;
    if (mode !== this.mode) { this.mode = mode; this.geo = this.airField(mode); this.reset = true; }
    dt = Math.min(dt, 0.05);
    const u = this.u, { H, cell } = this.geo;
    u[0] = this.GW; u[1] = this.GH; u[2] = cell; u[3] = cell;
    u[4] = -LENS_SPAN * H / 2; u[5] = H; u[6] = LENS_SPAN * H / 2;
    u[10] = 9.81; u[19] = 0;
    u[48] = 1; u[49] = mode === 'visor' ? 0.03 : 0.02; u[50] = 3; u[51] = 1;
    // A port facing forward meets the rain head on at the camera's speed. Its hood shades the port from the rain that
    // comes in at an angle theta off the axis (tan theta = 5 m/s of fall over the camera's speed) over a share
    // (depth / width) tan theta of its face: a short hood, half as deep as the port is wide (the pod on a roll hoop, a
    // chase rig's housing), so that the rain reaches the whole port at racing speed, two thirds of it at 25 km/h, none
    // standing. (The visor of an open car has no hood.)
    const flux = rainFlux(rain, 0.1, -1, speed);
    if (mode !== 'visor') flux[0] *= Math.max(0, 1 - 0.5 * 5 / Math.max(speed, 1e-3));
    // (at most 12 substeps: a drop on the port's fine grid then runs at most 0.6-1.2 m/s at 60-120 frames a second)
    this.frameCommon(speed, dt, flux, sprayDrops(spray) * speed, 0, 12, rain);
    // A camera's port is coated to shed water (theta_a about 110, theta_r about 95 degrees: about half a windscreen's
    // pinning), and the biggest drop it holds is the one its weight slides off a vertical pane (r = 2.2 mm, 17 mm^3).
    // A race car shakes its camera mounts by some g at speed (the engine's firing, the kerbs and the bumps of the
    // track, through a stiff carbon tub: several g rms at the hundreds of hertz of the engine), less as it slows.
    u[52] = 0.04; u[53] = 17; u[54] = speed; u[55] = 40 * Math.min(1, speed / 50);
    // The oncoming air is not steady. Turbulence and the car's own yaw and pitch through corners and over bumps turn
    // it a few degrees this way and that, and the stagnation point on the port wanders with it, so the drops near the
    // middle, which the steady flow leaves pinned, are pushed now one way, now another. Taken as a random flow across
    // the face of rms Tu times the speed, correlated over a tenth of a second (an Ornstein-Uhlenbeck process): Tu
    // about 0.1 in clean air (the turbulence a moving car meets on the road is some 2-10 per cent, and yaw adds a few
    // degrees more), rising toward 0.4 in another car's wake, where its spray is (Wilson, Dominy & Straker, SAE
    // 2008-01-0658: turbulence intensities over 40 per cent behind a race car).
    const tu = 0.1 + 0.3 * Math.min(1, spray / 1e-6), e = Math.exp(-dt / 0.1), q = tu * Math.sqrt(1 - e * e);
    const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
    u[56] = u[56] * e + q * gauss(); u[57] = u[57] * e + q * gauss();
    this.frameH = H;
  }
  run(enc) {
    if (!this.active || !this.pDecide) return false;
    this.simulate(enc);
    // (the water left on the port, twice a second: a copy of the grid to read back once the frame has run)
    const now = performance.now();
    if (!this.rbBusy && !this.rbQueued && !(now - (this.rbAt || 0) < 500)) {
      if (!this.rb) this.rb = gpu.device.createBuffer({ label: 'lens-water-readback', size: this.GW * this.GH * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      enc.copyBufferToBuffer(this.mass[0], 0, this.rb, 0, this.GW * this.GH * 4);
      this.rbQueued = true; this.rbAt = now;
    }
    return true;
  }
  readback() {
    if (!this.rbQueued || this.rbBusy) return;
    this.rbQueued = false; this.rbBusy = true;
    const key = this.key;
    this.rb.mapAsync(GPUMapMode.READ).then(() => {
      const m = new Float32Array(this.rb.getMappedRange());
      let t = 0; for (let i = 0; i < m.length; i++) t += m[i];
      this.rb.unmap();
      if (key === this.key) this.water = t;
    }).catch(() => {}).finally(() => { this.rbBusy = false; });
  }
}

export { Windscreen, LensWater, carSolid, sprayAhead, wiperPeriod, wiperPeriodWgsl, wiperProfileWgsl, rainContent, rainFlux, WGSL_GLASS, WGSL_WATER_CORE, LENS_ROWS, LENS_SPAN };
