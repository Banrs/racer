// Combined-slip tyre model: normalised similarity Pacejka curve with load sensitivity.
// Slip inputs are relaxed slip states (vehicle.js), holding a parked car still (bristle spring) and producing normal slip forces at speed.
//
// Off-track surfaces: real-world dry baselines (REAL_*) with simcade easing (EASE scales grip up & drag down;
// CORNER_EASE adds lateral grip on loose surfaces so cars steer back on keys). Per-wheel drag: F = load * (rr + surfaceSink(v)).
// Asphalt slick peak mu ~1.9, rr ~0.011; firm mown grass mu ~0.45, rr ~0.04; shallow gravel mu ~0.55, rr ~0.18 + skim plough 0.18*exp(-v/12).
// The multipliers are relative to that real slick (REF_MU), not to the game's tyres (params tire.mu 2.32): grass gives
// ~0.30 and gravel ~0.37 of the tyre's asphalt mu.
import { PI, saturate } from '../core/math.js';
import { gripOf } from './weather.js';

const REF_MU = 1.88;                      // real-world slick on dry asphalt, the reference the multipliers use
const REAL_GRASS = { mu: 0.45, rr: 0.04, sink: 0 };
const REAL_GRAVEL = { mu: 0.55, rr: 0.18, sink: 0.18 };
// THE simcade easing factors (global constants).
const EASE = 1.25;
const CORNER_EASE = 1.4;

const eased = (name, real, ease, slip, rumble) => ({
  name, mu: real.mu * ease / REF_MU, slip, rr: real.rr / ease, sink: real.sink / ease, cornerEase: CORNER_EASE, rumble,
});

// Per-surface behaviour, indexed by the SURF code from world/track/track.js.
//  mu: grip multiplier on the tyre's asphalt friction, slip: peak-slip multiplier (loose surfaces peak later),
//  rr: rolling resistance coefficient, sink: plough resistance coefficient (fades with speed, surfaceSink), cornerEase:
//  lateral grip multiplier on top of mu, rumble: vibration (audio).
const SURFACE = [
  { name: 'asphalt', mu: 1.00, slip: 1.00, rr: 0.011, sink: 0, cornerEase: 1, rumble: 0.0 },
  { name: 'kerb', mu: 0.95, slip: 1.05, rr: 0.014, sink: 0, cornerEase: 1, rumble: 1.0 },
  eased('grass', REAL_GRASS, EASE, 1.9, 0.3),
  eased('gravel', REAL_GRAVEL, EASE, 2.3, 0.45),
  { name: 'runoff', mu: 0.97, slip: 1.00, rr: 0.012, sink: 0, cornerEase: 1, rumble: 0.04 },
];

// Mixed ground is explicitly encoded at the few worn margins of a
// gravel bed. Precompute pressure-weighted responses for the fixed-step
// solver and its assists. Only gravel ploughs, so its speed law stays
// unchanged and its contribution scales with the share under the tyre.
const margin = Array.from({ length: 257 }, (_, i) => {
  const grass = SURFACE[2], stone = SURFACE[3], f = i / 256;
  const mix = key => grass[key] + (stone[key] - grass[key]) * f;
  return { ...stone, mu: mix('mu'), slip: mix('slip'), rr: mix('rr'),
    sink: stone.sink * f, rumble: mix('rumble') };
});

function wheelSurface(w) {
  return w.gravelFraction >= 0 && (w.surface === 2 || w.surface === 3)
    ? margin[Math.round(256 * w.gravelFraction)] : SURFACE[w.surface || 0];
}

// Plough part of the resistance coefficient at contact speed v (m/s): a wheel skims over the stones at speed.
const surfaceSink = (sp, v) => sp.sink * Math.exp(-Math.abs(v) / 12);

// The grip of a wheel on a wet road over what the whole track's water already takes (gripOf in makeTire's wet, and the
// compound's own share in w.gripScale). water: the track's, here: the wheel's own (weather.js waterAt), set: car.tyres
// (none: a treaded tyre), i: the wheel, surface: SURF code, v: speed (m/s).
//  - its own water, for the rubber (at most 3 % more: the rivals keep the track's one grip) and for the compound: a
//    slick comes back to life on a dry line;
//  - wet paint: a kerb keeps about 0.7 of the wet asphalt's grip;
//  - aquaplaning where the water is deeper than the track's (whose wet grip has its own share of it): from ~200 km/h,
//    earlier the deeper it is, and on slick or worn tyres.
const WATER_W = [0, 0.15, 0.3, 0.55, 0.85, 1];      // the water at each entry of a compound's wet[] (compound.js)
function compoundWet(c, w) {
  let i = 1;
  while (i < WATER_W.length - 1 && w > WATER_W[i]) i++;
  return c.wet[i - 1] + (c.wet[i] - c.wet[i - 1]) * (w - WATER_W[i - 1]) / (WATER_W[i] - WATER_W[i - 1]);
}
function wetRoadGrip(water, here, set, i, surface, v) {
  if (surface === 2 || surface === 3) return 1;
  let k = Math.min(1.03, gripOf(here) / gripOf(water));
  if (set) k *= compoundWet(set.compound, here) / compoundWet(set.compound, water);
  if (surface === 1) k *= 1 - 0.28 * saturate(here / 0.3);
  const film = saturate((here - Math.max(0.3, water)) / 0.7);
  if (film > 0) {
    const from = 60 - 18 * film - (set ? (set.compound.squirm ? 0 : 8) + 6 * set.wear[i] : 0);
    k *= 1 - 0.35 * film * saturate((v - from) / 40);
  }
  return k;
}

// wet: the grip now as a share of the dry tyre's (mu is that share of t.mu; Race moves both with the weather).
function makeTire(t, wet = 1) {
  const C = t.shapeC, B = Math.tan(PI / (2 * C));   // peak of sin(C atan(B x)) sits at x = 1
  return {
    C, B, CB: C * B,
    wet, mu: t.mu * wet, muLongRatio: t.muLongRatio, muDriveRatio: t.muDriveRatio, driveLoad: t.driveLoad, refLoad: t.refLoad,
    loadExp: t.loadExp, slipLoadExp: t.slipLoadExp,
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

// Drive force a driven wheel w can transmit now (N): its longitudinal peak on its surface, at the axle's mean load
// per tyre (Car._autoDeploy and traction control).
const driveLimit = (T, w, mean) => tireMu(T, w.load) * wheelSurface(w).mu * w.gripScale * (w.wetK ?? 1) * driveRatio(T, mean) * w.load;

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

export { SURFACE, wheelSurface, surfaceSink, wetRoadGrip, makeTire, tireMu, driveRatio, driveLimit, slipLoadScale, tireForce };
