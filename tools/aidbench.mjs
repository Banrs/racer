#!/usr/bin/env node
// Driving-aid bench: how the aids behave on each car class at each level, on the flat test pad (skidpad.mjs), with no browser.
//
//   node tools/aidbench.mjs [--class f1|lmh|gt3] [--keys] [--speeds 40,60,80,100,130,160,200]
//
//   launch   from rest, full throttle                                          -> 0-100 / 0-200 km/h, wheelspin
//   rollon   at 70 / 120 / 180 km/h, lift 0.4 s, then full throttle            -> speed won in 2 s (turbo and motor included)
//   exit     a hairpin (30 m) and a long corner (95 m) held at 70 / 60 % of the grip, then full throttle -> slide, width used
//   brake    300 -> 100 km/h at full pedal                                     -> distance, peak front / rear slip
//   grip     at a held speed, the lateral g with the steering key held down, as a share of the best the car reaches without
//            help over a sweep of fixed steering angles: under ~0.95 is understeer the aid makes, over 1 its other tools
// spin: time with a rear slip ratio over 1.25 x its peak (s); kMax, aMax: the largest rear slip ratio and angle over their peaks;
// cut: the share of the engine's torque the aids let through while on the throttle.
import { parseArgs } from 'node:util';
import { skidpad } from './skidpad.mjs';
import { Race } from '../src/sim/race.js';
import { slipLoadScale } from '../src/sim/tire.js';
import { AID_PRESETS } from '../src/sim/aids.js';

const { values: opt } = parseArgs({ options: {
  class: { type: 'string', multiple: true, default: ['f1', 'lmh', 'gt3'] }, keys: { type: 'boolean', default: false },
  speeds: { type: 'string', default: '40,60,80,100,130,160,200' },
} });
const DT = 1 / 60, S0 = 100, STRAIGHT = 800;                      // (S0: on the first straight, clear of the grid)
const HAIRPIN = [30, 0.7], LONG = [95, 0.6];                     // radius, share of the grip
const COAST = { steer: 0, throttle: 0, brake: 0 };
const r2 = (x) => (x === undefined ? '-' : (+x).toFixed(2));

// One car on a pad with corners of radius R, racing, at (s, d) and v m/s.
function carOn(R, cls, assists, autoBoost, s, d, v) {
  const race = new Race({ track: skidpad(R, STRAIGHT), carCount: 1, playerSlot: 0, models: [{ class: cls }], assists: { ...assists, autoGears: true, autoBoost } });
  while (race.phase !== 'racing') { race.step(DT, COAST); race.clearEvents(); }
  const car = race.player;
  car.boostEnergy = 1;
  car.reset(s, d, v);
  // steps for `seconds`, or until `input`, called with the time before every step, returns nothing
  const drive = (seconds, input, after = () => {}) => {
    for (let t = 0; t < seconds; t += DT) {
      const controls = input(t);
      if (!controls) return;
      race.step(DT, { ...COAST, keyboardSteer: opt.keys, ...controls });
      race.clearEvents();
      after(t + DT);
    }
  };
  return { car, drive };
}

// A wheel's slip over the peaks of its tyre, which scale with its surface and load, as the aids' targets do (aids.js).
function slipShare(car, w) {
  const { tire } = car.p, scale = w.slipScale * slipLoadScale(car.tire, w.load);
  return w.onGround ? [w.slipRatio / (tire.peakSlipRatio * scale), Math.abs(w.slipAngle) / (tire.peakSlipAngle * scale)] : [0, 0];
}
const slide = (car) => Math.abs(Math.atan2(car.vel[0] * car.right[0] + car.vel[2] * car.right[2], Math.max(car.speed, 1)));

// What the rear wheels do under power: a function to call after every step, and its summary.
function rearWatch(car) {
  let kMax = 0, aMax = 0, spin = 0, cut = 0, n = 0;
  return {
    step() {
      const [k, a] = [2, 3].map((i) => slipShare(car, car.wheels[i])).reduce((x, y) => x.map((v, j) => Math.max(v, y[j])));
      kMax = Math.max(kMax, k); aMax = Math.max(aMax, a);
      if (k > 1.25) spin += DT;
      if (car.throttle > 0.05) { n++; cut += car.tcF * car.scCut; }
    },
    text: () => `spin ${r2(spin)} kMax ${r2(kMax)} aMax ${r2(aMax)} cut ${r2(n ? cut / n : 1)}`,
  };
}

function launch(cls, A) {
  const { car, drive } = carOn(60, cls, A, true, S0, 0, 0), rear = rearWatch(car), at = {};
  drive(12, () => !at[200] && { throttle: 1 }, (t) => { rear.step(); for (const v of [100, 200]) if (car.speed * 3.6 >= v) at[v] ??= t; });
  return `0-100 ${r2(at[100])} 0-200 ${r2(at[200])}  ${rear.text()}`;
}
function rollon(cls, A, kmh) {
  const { car, drive } = carOn(60, cls, A, true, S0, 0, kmh / 3.6), rear = rearWatch(car);
  drive(1.5, () => ({ throttle: car.speed * 3.6 < kmh ? 0.6 : 0.2 }));
  drive(0.4, () => COAST);
  const v0 = car.speed;
  drive(2, () => ({ throttle: 1 }), rear.step);
  return `+${r2((car.speed - v0) * 3.6)} km/h in gear ${car.gear}  ${rear.text()}`;
}
function exit(cls, A, [R, share]) {
  const track = skidpad(R, STRAIGHT), apex = STRAIGHT + R * Math.PI / 3;
  const { car, drive } = carOn(R, cls, A, true, apex - 40, 0, 20);
  let v = 20, st = 0, slideMax = 0, dMax = 0;
  for (let i = 0; i < 30; i++) v = Math.sqrt(share * car._latGrip(v) * R);
  car.reset(apex - 40, 0, v);
  // Pure pursuit along the centreline, the error of the path's curvature integrated: every level is asked for the same path.
  const steer = () => {
    const u = Math.max(car.speed, 3), to = track.toWorld(car.s + Math.max(10, 0.45 * u), 0), dx = to[0] - car.pos[0], dz = to[2] - car.pos[2];
    const want = 2 * (dx * car.right[0] + dz * car.right[2]) / (dx * dx + dz * dz), is = -car.angVelB[1] / u;       // + right
    return st = Math.max(-1, Math.min(1, st + 48 * DT * (want - is) * car.p.wheelbase / Math.tan(car.p.steerLock)));
  };
  drive(0.6, () => ({ steer: steer(), throttle: car.speed < v ? 0.45 : 0.1, keyboardSteer: false }));
  const v0 = car.speed, rear = rearWatch(car);
  drive(2, () => ({ steer: steer(), throttle: 1, keyboardSteer: false }), () => { rear.step(); slideMax = Math.max(slideMax, slide(car)); dMax = Math.max(dMax, Math.abs(car.d)); });
  return `${r2(v * 3.6)} km/h +${r2((car.speed - v0) * 3.6)}  slide ${r2(slideMax * 57.3)} deg |d| ${r2(dMax)} m  ${rear.text()}`;
}
function brake(cls, A) {
  const { car, drive } = carOn(60, cls, A, true, S0, 0, 300 / 3.6), k = [0, 0];
  let x = 0;
  drive(8, () => car.speed > 100 / 3.6 && { brake: 1 }, () => {
    x += car.speed * DT;
    car.wheels.forEach((w, i) => { k[i >> 1] = Math.max(k[i >> 1], -slipShare(car, w)[0]); });
  });
  return `${r2(x)} m  kF ${r2(k[0])} kR ${r2(k[1])}`;
}

// The steady lateral g with the steering at `st` (+ right) at a held speed, or 0 if the car spun or left the asphalt.
function lateral(cls, A, kmh, st, keyboardSteer) {
  const v = kmh / 3.6, seconds = Math.min(2.2, Math.max(1.4, 120 / v / 2.2)), { car, drive } = carOn(60, cls, A, false, S0, 40, v);
  let sum = 0, n = 0, lost = false;
  drive(seconds, () => {
    const over = car.speed - v;
    return !lost && { steer: st, throttle: over < 0 ? Math.min(1, 0.35 - over * 0.4) : 0.2, brake: over > 1.5 ? Math.min(1, over * 0.08) : 0, keyboardSteer };
  }, (t) => {
    lost ||= car.offTrack || Math.abs(car.d) > 52 || slide(car) > 0.3;
    if (t > seconds * 0.6) { sum += Math.abs(car.angVelB[1]) * car.speed; n++; }
  });
  return lost || Math.abs(car.speed - v) > 0.12 * v ? 0 : sum / n / 9.81;
}
function grip(cls, kmh) {
  let best = 0;
  for (let st = 0.06; st <= 1.0001; st += 0.06) best = Math.max(best, lateral(cls, { ...AID_PRESETS.full, steerHelp: 0, sc: 0 }, kmh, st, false));
  const share = (A) => { const g = lateral(cls, A, kmh, 1, true); return g ? (g / best).toFixed(3) : 'spin'; };
  return `${r2(best)} g  medium ${share(AID_PRESETS.medium)} full ${share(AID_PRESETS.full)}`;
}

for (const cls of opt.class) {
  console.log(`\n=== ${cls}`);
  for (const [name, A] of Object.entries(AID_PRESETS)) {
    const line = (what, text) => console.log(`${name.padEnd(7)}${what.padEnd(12)}${text}`);
    line('launch', launch(cls, A));
    for (const v of [70, 120, 180]) line(`rollon ${v}`, rollon(cls, A, v));
    for (const corner of [HAIRPIN, LONG]) line(`exit R${corner[0]}`, exit(cls, A, corner));
    line('brake', brake(cls, A));
  }
  for (const kmh of opt.speeds.split(',').map(Number)) console.log(`${'grip'.padEnd(7)}${String(kmh).padStart(3)} km/h    ${grip(cls, kmh)}`);
}
