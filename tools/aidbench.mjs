#!/usr/bin/env node
// Driving-aid bench: how traction control and ABS behave on each car class, with no browser.
//
//   node tools/aidbench.mjs [--class f1|lmh|both] [--keys] [--circuit id]
//
// Scenarios on a flat, straight piece of the circuit (and a constant-radius exit for the corner case):
//   launch   from rest, full throttle (keys: launch control)            -> 0-100 / 0-200 km/h, wheelspin
//   rollon   at 70 / 120 / 180 km/h in the gear reset() picks (gearForSpeed), lift 0.4 s then full throttle (turbo spool + motor ramp)
//   exit     steady cornering at ~55 % of the grip, then full throttle with the key held -> rear slip, yaw excess
//   brake    300 -> 100 km/h at full pedal                              -> distance, peak front/rear slip ratio / its peak
// Columns: spin = time with a rear slip ratio over 1.25 x its peak (s); kMax = peak rear slip ratio / its peak;
// cut = mean TC drive factor while on the throttle; aMax rear slip angle / its peak.
import { circuitById, DEFAULT_CIRCUIT } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';
import { slipLoadScale } from '../src/sim/tire.js';

const HZ = 60, DT = 1 / HZ;
const o = { cls: 'both', keys: false, circuit: DEFAULT_CIRCUIT };
for (let i = 2; i < process.argv.length; i++) {
  const a = process.argv[i];
  const next = () => { if (i + 1 >= process.argv.length) throw new Error(`missing value for ${a}`); return process.argv[++i]; };
  if (a === '--class') o.cls = next();
  else if (a === '--keys') o.keys = true;
  else if (a === '--circuit') o.circuit = next();
  else throw new Error('unknown option ' + a);
}
await prepareCircuit(circuitById(o.circuit));
const track = getTrack(o.circuit);

// the straightest 700 m of the lap (start of it)
function straightAt() {
  let best = 0, bestK = Infinity;
  for (let s = 0; s < track.length; s += 25) {
    let k = 0; for (let x = 0; x < 700; x += 10) k += Math.abs(track.frame(s + x).k) + Math.abs(track.frame(s + x).grade || 0) * 0.02;
    if (k < bestK) { bestK = k; best = s; }
  }
  return best;
}
const S0 = straightAt();

function makeRace(cls, assists) {
  const race = new Race({ track, carCount: 1, playerSlot: 0, skipFormationLap: true, models: [{ class: cls }], assists: { ...assists, autoGears: true, autoBoost: true } });
  for (let i = 0; i < 40 * HZ && race.phase !== 'racing'; i++) { race.step(DT, { steer: 0, throttle: 0, brake: 0 }); race.clearEvents(); }
  race.player.boostUnlimited = false; race.player.boostEnergy = 1;
  return race;
}

// A wheel's peaks scale with its surface and load, as the aids' targets do (aids.js).
const peakScale = (car, w) => (w.slipScale || 1) * slipLoadScale(car.tire, w.load);

function sample(car, acc) {
  const p = car.p, W = car.wheels;
  let kr = 0, ar = 0;
  for (let i = 2; i < 4; i++) {
    const w = W[i]; if (!w.onGround) continue;
    const sc = peakScale(car, w);
    kr = Math.max(kr, (w.slipRatio || 0) / (p.tire.peakSlipRatio * sc));
    ar = Math.max(ar, Math.abs(w.slipAngle || 0) / (p.tire.peakSlipAngle * sc));
  }
  acc.kMax = Math.max(acc.kMax || 0, kr); acc.aMax = Math.max(acc.aMax || 0, ar);
  if (kr > 1.25) acc.spin = (acc.spin || 0) + DT;
  if (car.throttle > 0.05) { acc.cutN = (acc.cutN || 0) + 1; acc.cut = (acc.cut || 0) + car.tcF * car.scCut; }
}
const fin = (acc) => ({ ...acc, cut: acc.cutN ? +(acc.cut / acc.cutN).toFixed(2) : 1, cutN: undefined });
const r2 = (x) => (x === undefined ? '-' : (+x).toFixed(2));

function launch(cls, A) {
  const race = makeRace(cls, A), car = race.player;
  car.reset(S0, 0, 0);
  const acc = {};
  let t = 0, t100, t200;
  while (t < 12 && !(t200)) {
    race.step(DT, { steer: 0, throttle: 1, brake: 0, keyboardSteer: o.keys }); race.clearEvents(); t += DT;
    sample(car, acc);
    const v = car.speed * 3.6;
    if (!t100 && v >= 100) t100 = t;
    if (!t200 && v >= 200) t200 = t;
  }
  return { ...fin(acc), t100, t200 };
}

function rollon(cls, A, kmh) {
  const race = makeRace(cls, A), car = race.player;
  car.reset(S0, 0, kmh / 3.6);
  // settle at speed (cruise throttle), lift, then full
  let t = 0; const acc = {};
  for (; t < 1.5; t += DT) { const thr = car.speed * 3.6 < kmh ? 0.6 : 0.2; race.step(DT, { steer: 0, throttle: thr, brake: 0, keyboardSteer: o.keys }); race.clearEvents(); }
  for (let k = 0; k < 0.4 * HZ; k++) { race.step(DT, { steer: 0, throttle: 0, brake: 0, keyboardSteer: o.keys }); race.clearEvents(); }
  const v0 = car.speed;
  for (t = 0; t < 2; t += DT) { race.step(DT, { steer: 0, throttle: 1, brake: 0, keyboardSteer: o.keys }); race.clearEvents(); sample(car, acc); }
  return { ...fin(acc), dv: (car.speed - v0) * 3.6, gear: car.gear };
}

// Pure pursuit along the centreline (offset d): the driver's steering input is integrated on the path curvature error,
// so every steering level is asked for the same path.
function follower(car, track, d) {
  let st = 0;
  return (dt) => {
    const u = Math.max(car.speed, 3), look = Math.max(10, 0.45 * u);
    const tgt = track.toWorld(car.s + look, d);
    const dx = tgt[0] - car.pos[0], dz = tgt[2] - car.pos[2], D2 = dx * dx + dz * dz;
    const lat = dx * car.right[0] + dz * car.right[2];
    const kCmd = 2 * lat / D2, kAct = -car.angVelB[1] / u;              // + right
    st = Math.max(-1, Math.min(1, st + 6 * (kCmd - kAct) * car.p.wheelbase / Math.tan(car.p.steerLock) * dt * 8));
    return st;
  };
}
function apexSpeed(car, R, frac) { let v = 20; for (let i = 0; i < 30; i++) v = Math.sqrt(frac * car._latGrip(v) * R); return v; }

function exit(cls, A, sApex, R, frac, hold = 0.6) {
  const race = makeRace(cls, A), car = race.player;
  const v = apexSpeed(car, R, frac);
  car.reset(sApex - 40, 0, v);
  car.gear = Math.max(1, car.gear);
  const steer = follower(car, track, 0);
  const acc = {}; let t;
  for (t = 0; t < hold; t += DT) { const thr = car.speed < v ? 0.45 : 0.1; race.step(DT, { steer: steer(DT), throttle: thr, brake: 0 }); race.clearEvents(); }
  const v0 = car.speed; let slideMax = 0, dMax = 0;
  for (t = 0; t < 2; t += DT) {
    race.step(DT, { steer: steer(DT), throttle: 1, brake: 0 }); race.clearEvents(); sample(car, acc);
    const vbx = car.vel[0] * car.right[0] + car.vel[2] * car.right[2];
    slideMax = Math.max(slideMax, Math.abs(Math.atan2(vbx, Math.max(car.speed, 1))) * 57.3);
    dMax = Math.max(dMax, Math.abs(car.d));
  }
  return { ...fin(acc), v: v * 3.6, dv: (car.speed - v0) * 3.6, slideMax, dMax };
}

function brake(cls, A) {
  const race = makeRace(cls, A), car = race.player;
  car.reset(S0, 0, 300 / 3.6);
  car.gear = car.p.gears.length;
  const acc = {}; let x = 0, kF = 0, kR = 0;
  for (let t = 0; t < 8 && car.speed > 100 / 3.6; t += DT) {
    race.step(DT, { steer: 0, throttle: 0, brake: 1, keyboardSteer: o.keys }); race.clearEvents();
    x += car.speed * DT;
    car.wheels.forEach((w, i) => {
      if (!w.onGround) return;
      const k = -(w.slipRatio || 0) / (car.p.tire.peakSlipRatio * peakScale(car, w));
      if (i < 2) kF = Math.max(kF, k); else kR = Math.max(kR, k);
    });
  }
  return { x, kF, kR };
}

function findCorners() {
  if (o.circuit === 'arvenne') return [[2970, 30, 0.7], [4080, 95, 0.6]];   // (Arvenne: the hairpin, and the long right)
  const picks = [];
  for (const [sMin, rMax, frac] of [[200, 60, 0.7], [200, 150, 0.6]]) {
    let bestS = -1, bestK = 0;
    for (let s = sMin; s < track.length - 200; s += 20) {
      const k = Math.abs(track.frame(s).k);
      if (k > 1 / rMax && k > bestK && !picks.some(([ps]) => Math.abs(ps - s) < 400)) { bestK = k; bestS = s; }
    }
    if (bestS >= 0) picks.push([bestS, Math.round(1 / bestK), frac]);
  }
  return picks;
}
const EXITS = findCorners();
const LEVELS = { off: { abs: 0, tc: 0, sc: 0, steerHelp: 0 }, medium: { abs: 1, tc: 1, sc: 1, steerHelp: 1 }, full: { abs: 2, tc: 2, sc: 2, steerHelp: 2 } };
const classes = o.cls === 'both' ? ['lmh', 'f1'] : [o.cls];
console.log(`straight at s=${S0.toFixed(0)} on ${o.circuit}, keys=${o.keys}`);
for (const cls of classes) {
  console.log(`\n=== ${cls}`);
  for (const [name, A] of Object.entries(LEVELS)) {
    const L = launch(cls, A);
    console.log(`${name.padEnd(6)} launch  0-100 ${r2(L.t100)} 0-200 ${r2(L.t200)}  spin ${r2(L.spin || 0)} kMax ${r2(L.kMax)} cut ${L.cut}`);
    for (const v of [70, 120, 180]) {
      const R = rollon(cls, A, v);
      console.log(`       rollon ${v} g${R.gear} dv2s ${r2(R.dv)}  spin ${r2(R.spin || 0)} kMax ${r2(R.kMax)} cut ${R.cut}`);
    }
    for (const [sA, R, f] of EXITS) {
      const E = exit(cls, A, sA, R, f);
      console.log(`       exit s${sA} ${r2(E.v)}km/h dv2s ${r2(E.dv)}  spin ${r2(E.spin || 0)} kMax ${r2(E.kMax)} aMax ${r2(E.aMax)} slide ${r2(E.slideMax)}deg |d| ${r2(E.dMax)} cut ${E.cut}`);
    }
    const B = brake(cls, A);
    console.log(`       brake 300-100 ${r2(B.x)} m  kF ${r2(B.kF)} kR ${r2(B.kR)}`);
  }
}
