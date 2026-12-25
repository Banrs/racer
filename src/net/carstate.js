// The state of a car that another machine simulates: what the race, the renderer, the audio and the effects read
// from it. A state is one flat record (Float64Array, in FIELDS order). It goes over the wire at each field's
// precision.
//
//   const rec = makeRecord();   readCar(car, rec)   ·   writeCar(car, rec, dt)   (then car.savePrev())
//   encodeCar(writer, rec) / decodeCar(reader, rec)
//   validRecord(rec, car)       whether a state from another machine can go on this car (the race server asks)
//
// Not sent, rebuilt on arrival: fwd / up / right, world angular velocity, speed and the wheel centres
// (car.updateBasis), the body-frame speeds, the tyre contact points, the tyres' forces (as Car.step works them out from
// the same slip and load, for the smoke, dust and stones they raise), and the wheel spin (integrated from omega,
// which stays smooth where the spin angle would alias between states).
import { SURFACE, wheelSurface, surfaceSink, tireMu, slipLoadScale, tireForce } from '../sim/tire.js';

// [path on the car, count, wire type, wire unit, [lowest, highest]]: values are sent as round(value / unit)
// in the wire type. The last is for a field whose wire type holds more than the simulation does (an index into a
// table, a count of wheels, a flag): a decoded value is clamped to it.
const FLAG = [0, 1];
const CAR = [
  ['pos', 3, 'f32', 0], ['quat', 4, 'i16', 1 / 32767], ['vel', 3, 'i16', 0.01],
  ['angVelB', 3, 'i16', 0.001], ['accel', 3, 'i16', 0.01], ['s', 1, 'f32', 0], ['d', 1, 'i16', 0.001],
  ['rpm', 1, 'u16', 1], ['gear', 1, 'i8', 1, [-1, 8]], ['throttle', 1, 'u8', 1 / 255], ['brake', 1, 'u8', 1 / 255],
  ['steer', 1, 'i8', 1 / 127], ['shiftTimer', 1, 'u8', 0.004], ['boostEnergy', 1, 'u8', 1 / 255],
  ['boostActive', 1, 'bool'], ['overtake', 1, 'u8', 1, [0, 2]], ['lamp', 1, 'u8', 1, [0, 4]], ['kerbRumble', 1, 'u8', 1 / 255],
  ['offTrack', 1, 'u8', 1, [0, 4]], ['airborne', 1, 'bool'], ['wrongWay', 1, 'bool'], ['startPhase', 1, 'bool'],
  ['ghost', 1, 'u8', 0.02], ['respawns', 1, 'u8', 1],
  ['aero.trim', 1, 'u8', 1 / 255], ['aero.airBrake', 1, 'u8', 1 / 255], ['aero.lowDrag', 1, 'u8', 1 / 255],
  ['aero.straightMode', 1, 'u8', 1 / 255],
];
const WHEEL = [
  ['comp', 1, 'i16', 0.0001], ['steer', 1, 'i16', 0.0001], ['omega', 1, 'i16', 0.02],
  ['slip', 1, 'u8', 0.02], ['slipRatio', 1, 'i8', 0.02], ['slipAngle', 1, 'i8', 0.0122],
  ['load', 1, 'u16', 1], ['brakeGlow', 1, 'u8', 1 / 255], ['surface', 1, 'u8', 1, [0, SURFACE.length - 1]],
  ['contact', 1, 'bool'], ['surf.edge', 1, 'i8', 0.1],
];
const RANGE = { i8: [-128, 127], u8: [0, 255], i16: [-32768, 32767], u16: [0, 65535] };

// One accessor per scalar: get(car) / set(car, v), with its wire type, unit and limits (lim, if any).
function accessor(root, path, index, type, unit, lim) {
  const keys = path.split('.'), last = keys.pop();
  const owner = (car) => { let o = root(car); for (const k of keys) o = o[k]; return o; };
  const bool = type === 'bool';
  return index < 0
    ? { type: bool ? 'u8' : type, unit: bool ? 1 : unit, bool, lim: bool ? FLAG : lim,
      get: (car) => +(owner(car)[last] ?? 0), set: (car, v) => { owner(car)[last] = bool ? v > 0.5 : v; } }
    : { type, unit, lim, get: (car) => owner(car)[last][index], set: (car, v) => { owner(car)[last][index] = v; } };
}
const FIELDS = [];
for (const [path, n, type, unit, lim] of CAR) {
  for (let i = 0; i < n; i++) FIELDS.push(accessor((c) => c, path, n > 1 ? i : -1, type, unit, lim));
}
for (let w = 0; w < 4; w++) {
  for (const [path, , type, unit, lim] of WHEEL) FIELDS.push(accessor((c) => c.wheels[w], path, -1, type, unit, lim));
}
// record index of a car-level field
const offsetOf = (path) => CAR.slice(0, CAR.findIndex(([p]) => p === path)).reduce((n, f) => n + f[1], 0);
const POS = offsetOf('pos'), Q0 = offsetOf('quat'), VEL = offsetOf('vel'), ANG = offsetOf('angVelB'), S = offsetOf('s'), RESPAWNS = offsetOf('respawns');
const GEAR = offsetOf('gear');

const makeRecord = () => new Float64Array(FIELDS.length);

function readCar(car, rec) {
  for (let i = 0; i < FIELDS.length; i++) rec[i] = FIELDS[i].get(car);
  return rec;
}

// Writes a state onto a car this machine does not simulate. dt: seconds since the last write (wheel spin).
const TF = {};
function writeCar(car, rec, dt = 0) {
  for (let i = 0; i < FIELDS.length; i++) FIELDS[i].set(car, rec[i]);
  const q = car.quat, l = 1 / (Math.hypot(q[0], q[1], q[2], q[3]) || 1);
  q[0] *= l; q[1] *= l; q[2] *= l; q[3] *= l;
  car.updateBasis();
  const v = car.vel, f = car.fwd, r = car.right, u = car.up;
  car.forwardSpeed = v[0] * f[0] + v[1] * f[1] + v[2] * f[2];
  car.lateralSpeed = v[0] * r[0] + v[1] * r[1] + v[2] * r[2];
  for (const w of car.wheels) {
    const R = w.radius;
    w.spin += w.omega * dt;
    w.cx = w.px - u[0] * R; w.cy = w.py - u[1] * R; w.cz = w.pz - u[2] * R;
    // The packet contains the dominant ground. Recover the mixed
    // fraction for sound and spray from the shared verge at this tyre.
    w.gravelFraction = -1;
    if (w.surface === 2 || w.surface === 3) car.track?.surveyRoad?.cover(w.cx, w.cz, w);
    const T = car.tire, sp = wheelSurface(w), vl = w.vl = car.forwardSpeed;
    const beta = Math.tan(w.slipAngle), slide = Math.abs(vl) * Math.hypot(w.slipRatio, beta);
    tireForce(T, w.slipRatio, beta, w.load, tireMu(T, w.load) * sp.mu * w.gripScale, sp.slip * slipLoadScale(T, w.load), slide, w.load, TF);
    w.Fa = TF.fx; w.Fs = TF.fy * sp.cornerEase; w.Fres = -(sp.rr + surfaceSink(sp, vl)) * w.load * Math.sign(vl);
  }
}

function encodeCar(wr, rec) {
  for (let i = 0; i < FIELDS.length; i++) {
    const f = FIELDS[i];
    if (f.type === 'f32') wr.f32(rec[i]);
    else {
      const [lo, hi] = RANGE[f.type], q = Math.round(rec[i] / f.unit);
      wr[f.type](q < lo ? lo : q > hi ? hi : q === q ? q : 0);
    }
  }
}

function decodeCar(rd, rec) {
  for (let i = 0; i < FIELDS.length; i++) {
    const f = FIELDS[i];
    if (f.type === 'f32') {
      const v = rd.f32();
      if (!Number.isFinite(v)) throw new Error('non-finite f32');
      rec[i] = v;
    } else {
      const v = rd[f.type]() * f.unit, lim = f.lim;
      rec[i] = !lim ? v : v < lim[0] ? lim[0] : v > lim[1] ? lim[1] : v;
    }
  }
  return rec;
}

// Whether a state that came from another machine can go on this car: every value finite and one the simulation can
// hold (whole where it indexes a table, a gear this car has), the rotation a unit quaternion (as far as the wire
// keeps one).
function validRecord(rec, car) {
  for (let i = 0; i < FIELDS.length; i++) {
    const f = FIELDS[i], v = rec[i], lim = f.lim;
    if (!Number.isFinite(v)) return false;
    if (lim && (v < lim[0] || v > lim[1] || (f.unit === 1 && !f.bool && !Number.isInteger(v)))) return false;
  }
  if (rec[GEAR] > car.p.ratios.length) return false;
  return Math.abs(Math.hypot(rec[Q0], rec[Q0 + 1], rec[Q0 + 2], rec[Q0 + 3]) - 1) < 0.01;
}

export { FIELDS, POS, Q0, VEL, ANG, S, RESPAWNS, makeRecord, readCar, writeCar, encodeCar, decodeCar, validRecord };
