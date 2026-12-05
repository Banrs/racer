// Combined-slip tyre model: a normalised "similarity" Pacejka curve with load sensitivity.
// Slip inputs are the tyre's relaxed slip STATES (see vehicle.js), so the same model holds a
// parked car still (bristle spring) and produces ordinary slip forces at speed.

// ---------------------------------------------------------------------------------------------- off-track surfaces
// Real-world baselines (REAL_*) for the surfaces a circuit actually has, then named simcade easing factors on top. Keep
// them separate: the baseline is physics, the easing is a design choice.
//   EASE         grip x EASE, rolling / plough resistance / EASE (both loose surfaces)
//   CORNER_EASE  extra CORNERING (lateral) grip on the loose surfaces only, so a car on the grass can be steered back
//                onto the road with the keys; traction and braking there keep the EASE-only figure
//
// Resistance model per wheel (vehicle.js): F = load * surfaceDrag(v), opposing the contact-patch velocity (the plough
// part also resists sideways motion). Load includes aero downforce (it presses the car in).
//
// Asphalt reference: racing slick, dry, peak mu ~1.9 (params.tire.mu); rolling resistance 0.010-0.015 for car tyres
//   on asphalt/concrete (Engineering ToolBox, "Rolling resistance"; hpwizard.com tyre friction / rolling table).
// Grass: circuit run-off grass is short, mown, dry and on a firm, drained base. Friction of a car tyre on dry grass is
//   ~0.35-0.5 (Engineering ToolBox friction table: ~0.35 against 0.72 on dry asphalt; P. Cenek, "Frictional
//   characteristics of roadside grass types", NZ: dry rye-grass 0.4-0.5). Baseline mu 0.45 (absolute). Rolling
//   resistance on firm, short turf is low, ~0.03-0.05 (published tables for car tyres on firm grass / hard ground;
//   J.Y. Wong, Theory of Ground Vehicles, ~0.05 for medium-hard soil): baseline 0.04, no ploughing on firm turf. That
//   is why real cars cross dry grass at racing speed and lose little: little grip, but little drag too.
//   (The previous baseline, 0.06 plus a plough term, was for softer ground.)
// Gravel: the gravel traps here are SHALLOW beds of rounded stone on a firm base, not deep arrester beds. A tyre on
//   loose gravel over a firm base has mu ~0.5-0.6. Resistance: rolling on loose gravel ~0.18 (Wong: 0.1-0.3 for loose
//   sand) plus a dig-in term that is largest slow or sideways (the tyre sinks and ploughs) and fades as speed rises
//   (the car skims over the top): 0.18 x exp(-v / 12 m/s). With the aero load and drag a coasting car slows at
//   ~0.25-0.5 g (motorsport safety studies report ~0.4-1 g for DEEP beds). The ceiling is traction: a rear-driven car
//   pulls away from rest on loose gravel with ~0.4 g (rear axle share x mu), so a bed resisting more than ~0.3 g when
//   slow would beach it; these beds must let a car drive out.
//   (A deep road arrester bed, about 0.70 x (1 - exp(-v / 20 m/s)) - Laker, TRRL; Arizona DOT AZ280 - is meant to
//   trap a car, so it is not the model here.)
import { PI } from '../core/math.js';

const REF_MU = 1.88;                      // slick on dry asphalt (params.tire.mu), the reference the multipliers use
const REAL_GRASS = { mu: 0.45, rr: 0.04, sink: 0, sinkV: 1, skim: false };
const REAL_GRAVEL = { mu: 0.55, rr: 0.18, sink: 0.18, sinkV: 12, skim: true };
// THE simcade easing factors (global constants).
const EASE = 1.25;
const CORNER_EASE = 1.4;

const eased = (name, real, ease, slip, rumble) => ({
  name, mu: real.mu * ease / REF_MU, slip, rr: real.rr / ease, sink: real.sink / ease, sinkV: real.sinkV, skim: real.skim,
  cornerEase: CORNER_EASE, rumble,
});

// Per-surface behaviour, indexed by the SURF code from world/track/track.js.
//  mu: grip multiplier on the tyre's asphalt friction, slip: peak-slip multiplier (loose surfaces peak later),
//  rr: rolling resistance coefficient, sink / sinkV / skim: speed-dependent plough resistance (coefficient, m/s; skim:
//  fades with speed instead of building up), cornerEase: lateral grip multiplier on top of mu, rumble: vibration (audio).
const SURFACE = [
  { name: 'asphalt', mu: 1.00, slip: 1.00, rr: 0.011, sink: 0, sinkV: 1, rumble: 0.0 },
  { name: 'kerb', mu: 0.95, slip: 1.05, rr: 0.014, sink: 0, sinkV: 1, rumble: 1.0 },
  eased('grass', REAL_GRASS, EASE, 1.9, 0.3),
  eased('gravel', REAL_GRAVEL, EASE, 2.3, 0.45),
  { name: 'runoff', mu: 0.97, slip: 1.00, rr: 0.012, sink: 0, sinkV: 1, rumble: 0.04 },
];

// Plough part of the resistance coefficient at contact speed v (m/s).
function surfaceSink(sp, v) {
  const x = Math.exp(-Math.abs(v) / sp.sinkV);
  return sp.sink * (sp.skim ? x : 1 - x);
}

function makeTire(t) {
  const C = t.shapeC, B = Math.tan(PI / (2 * C));   // peak of sin(C atan(B x)) sits at x = 1
  return {
    C, B, CB: C * B,
    mu: t.mu, muLongRatio: t.muLongRatio, muDriveRatio: t.muDriveRatio ?? t.muLongRatio, driveLoad: t.driveLoad ?? [0, 1], refLoad: t.refLoad,
    loadExp: t.loadExp ?? 0.12, slipLoadExp: t.slipLoadExp ?? 0,
    kPeak: t.peakSlipRatio, bPeak: Math.tan(t.peakSlipAngle),
  };
}

// Peak friction coefficient at a vertical load: mu = mu_ref (Fz / Fz_ref)^-loadExp,
// the degressive load sensitivity of a slick (grip force grows less than in proportion to load: Fy,max ~ Fz^(1-n)).
function tireMu(T, Fz) {
  return T.mu * Math.pow(Math.max(Fz, 0.05 * T.refLoad) / T.refLoad, -T.loadExp);
}

// Longitudinal peak over the lateral one while the tyre drives the car (kappa > 0), at Fz = the driven axle's mean load
// per tyre (weight, weight transfer and aero: not the corner-to-corner split, so a fast corner's light inside wheel is
// not mistaken for a standing start): muDriveRatio at light load (up to driveLoad[0]), easing back to the braking value
// muLongRatio by driveLoad[1]. The grip curve is calibrated
// on cornering at speed; extrapolated to the light loads of a standing start it put both cars ~40-60 % over real
// traction-limited launches, so the drive peak is calibrated there on its own (see params) and the cars are unchanged
// in cornering, in braking and once the aero load is on the rear tyres.
function driveRatio(T, Fz) {
  const [a, b] = T.driveLoad;
  return T.muDriveRatio + (T.muLongRatio - T.muDriveRatio) * Math.min(1, Math.max(0, (Fz - a) / (b - a)));
}

// Peak-slip scale at a vertical load: the carcass and the longer patch of a loaded tyre reach their peak at larger
// slip (cornering stiffness grows less than load).
function slipLoadScale(T, Fz) {
  return T.slipLoadExp ? Math.pow(Math.max(Fz, 0.05 * T.refLoad) / T.refLoad, T.slipLoadExp) : 1;
}

// Tyre forces for slip states (kappa = slip ratio, beta = tan(slip angle)) at load Fz.
// Writes o.fx, o.fy (N, in the contact frame: + forward, + left), o.dfx (dFx/dkappa >= 0, for the implicit
// wheel solver), o.rho (normalised combined slip, 1 = peak), o.lim (friction limit, N) and o.ratio (the longitudinal peak
// over the lateral one in use: driveRatio() while the tyre drives the car, kappa > 0, muLongRatio while it brakes).
// Fd: the axle's mean load per tyre for driveRatio (default Fz).
function tireForce(T, kappa, beta, Fz, muScale, slipScale, o, Fd = Fz) {
  const mu = tireMu(T, Fz) * muScale;
  const Fm = mu * Fz;
  const ls = slipLoadScale(T, Fz);
  const kp = T.kPeak * slipScale * ls, bp = T.bPeak * slipScale * ls;
  const kn = kappa / kp, bn = beta / bp;
  const rho = Math.sqrt(kn * kn + bn * bn);
  const lr = o.ratio = kappa > 0 ? driveRatio(T, Fd) : T.muLongRatio;
  o.lim = Fm * lr;
  if (rho < 1e-7) {
    o.fx = 0; o.fy = 0; o.rho = 0;
    o.dfx = Fm * lr * T.CB / kp;
    return o;
  }
  const br = T.B * rho;
  const at = Math.atan(br);
  const f = Math.sin(T.C * at);
  const df = Math.cos(T.C * at) * T.CB / (1 + br * br);
  const c = kn / rho, s = bn / rho;
  o.fx = Fm * lr * f * c;
  o.fy = Fm * f * s;
  const slope = df * c * c + (f / rho) * (1 - c * c);
  o.dfx = slope > 0 ? Fm * lr * slope / kp : 0;
  o.rho = rho;
  return o;
}

export { SURFACE, surfaceSink, makeTire, tireMu, driveRatio, slipLoadScale, tireForce };
