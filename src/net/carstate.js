// The state of a car that another machine simulates: what the race, the renderer, the audio and the effects read
// from it. A state is one flat record (Float64Array, in FIELDS order). It goes over the wire at each field's
// precision, and two states blend into the pose drawn between them.
//
//   const rec = makeRecord();   readCar(car, rec)   ·   writeCar(car, rec, dt)   (then car.savePrev())
//   encodeCar(writer, rec) / decodeCar(reader, rec)  ·  blendRecords(out, a, b, t)
//   validRecord(rec, car)       whether a state from another machine can go on this car (the race server asks)
//
// Not sent, rebuilt on arrival: fwd / up / right, world angular velocity, speed and the wheel centres
// (car.updateBasis), the body-frame speeds, the tyre contact points, and the wheel spin (integrated from omega,
// which stays smooth where the spin angle would alias between states).
import { SURFACE } from '../sim/tire.js';

// [path on the car, count, wire type, wire unit, blended, [lowest, highest]]: values are sent as round(value / unit)
// in the wire type. The last is for a field whose wire type holds more than the simulation does (an index into a
// table, a count of wheels, a flag): a decoded value is clamped to it.
const FLAG = [0, 1];
const CAR = [
  ['pos', 3, 'f32', 0, true], ['quat', 4, 'i16', 1 / 32767, true], ['vel', 3, 'i16', 0.01, true],
  ['angVelB', 3, 'i16', 0.001, true], ['accel', 3, 'i16', 0.01, true], ['s', 1, 'f32', 0, false], ['d', 1, 'i16', 0.001, true],
  ['rpm', 1, 'u16', 1, true], ['gear', 1, 'i8', 1, false, [-1, 8]], ['throttle', 1, 'u8', 1 / 255, true], ['brake', 1, 'u8', 1 / 255, true],
  ['steer', 1, 'i8', 1 / 127, true], ['shiftTimer', 1, 'u8', 0.004, false], ['boostEnergy', 1, 'u8', 1 / 255, true],
  ['boostActive', 1, 'bool'], ['overtake', 1, 'u8', 1, false, [0, 2]], ['lamp', 1, 'u8', 1, false, [0, 4]], ['kerbRumble', 1, 'u8', 1 / 255, true],
  ['offTrack', 1, 'u8', 1, false, [0, 4]], ['airborne', 1, 'bool'], ['wrongWay', 1, 'bool'], ['startPhase', 1, 'bool'],
  ['ghost', 1, 'u8', 0.02, false], ['respawns', 1, 'u8', 1, false],
  ['aero.trim', 1, 'u8', 1 / 255, true], ['aero.frontFlap', 1, 'u8', 1 / 255, true], ['aero.rearWing', 1, 'u8', 1 / 255, true],
  ['aero.airBrake', 1, 'u8', 1 / 255, true], ['aero.lowDrag', 1, 'u8', 1 / 255, true], ['aero.straightMode', 1, 'u8', 1 / 255, true],
];
const WHEEL = [
  ['comp', 1, 'i16', 0.0001, true], ['steer', 1, 'i16', 0.0001, true], ['omega', 1, 'i16', 0.02, true],
  ['slip', 1, 'u8', 0.02, true], ['slipRatio', 1, 'i8', 0.02, true], ['slipAngle', 1, 'i8', 0.005, true],
  ['load', 1, 'u16', 1, true], ['brakeGlow', 1, 'u8', 1 / 255, true], ['surface', 1, 'u8', 1, false, [0, SURFACE.length - 1]],
  ['contact', 1, 'bool'], ['surf.edge', 1, 'i8', 0.1, false],
];
const RANGE = { i8: [-128, 127], u8: [0, 255], i16: [-32768, 32767], u16: [0, 65535] };

// One accessor per scalar: get(car) / set(car, v), with its wire type, unit, blend flag and limits (lim, if any).
function accessor(root, path, index, type, unit, blend, lim) {
  const keys = path.split('.'), last = keys.pop();
  const owner = (car) => { let o = root(car); for (const k of keys) o = o[k]; return o; };
  const bool = type === 'bool';
  return index < 0
    ? { type: bool ? 'u8' : type, unit: bool ? 1 : unit, blend: !!blend, bool, lim: bool ? FLAG : lim,
      get: (car) => +(owner(car)[last] ?? 0), set: (car, v) => { owner(car)[last] = bool ? v > 0.5 : v; } }
    : { type, unit, blend: !!blend, lim, get: (car) => owner(car)[last][index], set: (car, v) => { owner(car)[last][index] = v; } };
}
const FIELDS = [];
for (const [path, n, type, unit, blend, lim] of CAR) {
  for (let i = 0; i < n; i++) FIELDS.push(accessor((c) => c, path, n > 1 ? i : -1, type, unit, blend, lim));
}
for (let w = 0; w < 4; w++) {
  for (const [path, , type, unit, blend, lim] of WHEEL) FIELDS.push(accessor((c) => c.wheels[w], path, -1, type, unit, blend, lim));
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

// out = the state t (0..1) of the way from a to b; discrete fields take b's value.
function blendRecords(out, a, b, t) {
  // the quaternion takes the short way round
  const flip = a[Q0] * b[Q0] + a[Q0 + 1] * b[Q0 + 1] + a[Q0 + 2] * b[Q0 + 2] + a[Q0 + 3] * b[Q0 + 3] < 0 ? -1 : 1;
  for (let i = 0; i < FIELDS.length; i++) {
    if (!FIELDS[i].blend) { out[i] = b[i]; continue; }
    const bi = i >= Q0 && i < Q0 + 4 ? b[i] * flip : b[i];
    out[i] = a[i] + (bi - a[i]) * t;
  }
  return out;
}

export { FIELDS, POS, Q0, VEL, ANG, S, RESPAWNS, makeRecord, readCar, writeCar, encodeCar, decodeCar, validRecord, blendRecords };
