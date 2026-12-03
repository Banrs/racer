#!/usr/bin/env node
// Cornering grip the steering aids leave unused: on the flat test pad (tools/skidpad.mjs), at a held speed,
//   ref    the raw car's best steady lateral g over a sweep of fixed steering angles (what the car can corner at)
//   medium / full   the steady lateral g with the key held fully on (keyboard), as a share of ref
// A share under ~0.95 is understeer the aid makes (the key cannot reach the grip); over 1 is the aid's other tools.
//   node tools/gripbench.mjs [--class f1|lmh|both] [--speeds 40,60,...] [--part 0.5,1]
import { skidpad } from './skidpad.mjs';
import { Race } from '../src/sim/race.js';

const o = { cls: 'both', speeds: [40, 60, 80, 100, 130, 160, 200], part: [1] };
for (let i = 2; i < process.argv.length; i++) {
  const a = process.argv[i];
  if (a === '--class') o.cls = process.argv[++i];
  else if (a === '--speeds') o.speeds = process.argv[++i].split(',').map(Number);
  else if (a === '--part') o.part = process.argv[++i].split(',').map(Number);
}
const track = skidpad(60), DT = 1 / 60;
const S0 = 20;     // start of the first straight (300 m)

// steady lateral g with input st (+ right) at kmh, or null if the car spun or left the asphalt
function run(cls, A, kmh, st, keys) {
  const race = new Race({ track, carCount: 1, playerSlot: 0, skipFormationLap: true, models: [{ class: cls }], assists: { ...A, autoGears: true, autoBoost: false } });
  for (let i = 0; i < 40 * 60 && race.phase !== 'racing'; i++) { race.step(DT, { steer: 0, throttle: 0, brake: 0 }); race.clearEvents(); }
  const car = race.player, v = kmh / 3.6;
  car.reset(S0, st > 0 ? 40 : -40, v);
  const T = Math.min(2.2, Math.max(1.4, 120 / v / 2.2));
  let ay = 0, n = 0, beta = 0;
  for (let k = 0; k < T * 60; k++) {
    const ev = car.speed - v;
    race.step(DT, { steer: st, throttle: ev < 0 ? Math.min(1, 0.35 - ev * 0.4) : 0.2, brake: ev > 1.5 ? Math.min(1, ev * 0.08) : 0, keyboardSteer: keys });
    race.clearEvents();
    if (car.offTrack || Math.abs(car.d) > 52) return null;
    const vbx = car.vel[0] * car.right[0] + car.vel[2] * car.right[2];
    beta = Math.max(beta, Math.abs(Math.atan2(vbx, Math.max(car.speed, 1))));
    if (k > T * 60 * 0.6) { ay += Math.abs(car.angVelB[1]) * car.speed; n++; }
  }
  if (beta > 0.3 || Math.abs(car.speed - v) > 0.12 * v) return null;
  return ay / n / 9.81;
}

const classes = o.cls === 'both' ? ['lmh', 'f1'] : [o.cls];
const RAW = { steerHelp: 0, tc: 2, sc: 0, abs: 2 }, MED = { steerHelp: 1, tc: 1, sc: 1, abs: 1 }, FULL = { steerHelp: 2, tc: 2, sc: 2, abs: 2 };
for (const cls of classes) {
  console.log(`=== ${cls}   (km/h: ref g | medium | full share${o.part.length > 1 || o.part[0] !== 1 ? ' at key ' + o.part.join('/') : ''})`);
  for (const kmh of o.speeds) {
    let ref = 0;
    for (let st = 0.06; st <= 1.0001; st += 0.06) { const g = run(cls, RAW, kmh, st, false); if (g && g > ref) ref = g; }
    const cols = [];
    for (const part of o.part) {
      const m = run(cls, MED, kmh, part, true), f = run(cls, FULL, kmh, part, true);
      cols.push(`${m ? (m / ref).toFixed(3) : ' spin'} | ${f ? (f / ref).toFixed(3) : ' spin'}`);
    }
    console.log(`${String(kmh).padStart(4)}: ${ref.toFixed(2)} g | ${cols.join('   ')}`);
  }
}
