// Car outputs the HUD shows: the published pedals, the aid lamps against the assist levels, and a sound state.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';

await prepareCircuit(circuitById('arvenne'));
const track = getTrack('arvenne');
const DT = 1 / 60, IDLE = { steer: 0, throttle: 0, brake: 0 };

// One car, the player's, past the start (cls 'f1': a standing start, 'lmh' rolling).
function solo(cls, assists = {}) {
  const race = new Race({ track, carCount: 1, playerSlot: 0, models: [{ class: cls }], assists: { ...assists, autoGears: true, autoBoost: true } });
  for (let i = 0; i < 40 * 60 && race.phase !== 'racing'; i++) { race.step(DT, IDLE); race.clearEvents(); }
  return race;
}
// The start of the circuit's straightest 500 m.
let straight = 0;
for (let s = 0, best = Infinity; s < track.length; s += 25) {
  let k = 0;
  for (let x = 0; x < 500; x += 10) k += Math.abs(track.frame(s + x).k);
  if (k < best) { best = k; straight = s; }
}

test('at rest with no input the brake pedal reads 0 (the hold at rest is the car\'s own)', () => {
  const race = solo('f1'), car = race.player;
  for (let i = 0; i < 60; i++) { race.step(DT, IDLE); race.clearEvents(); }
  assert.ok(car.speed < 0.5);
  assert.equal(car.brake, 0);
});

test('the ABS lamp follows the ABS, not the stability control\'s brake release', () => {
  const lit = (abs) => {
    let n = 0;
    for (const steer of [0.5, 1]) {
      const race = solo('lmh', { abs, tc: 2, sc: 2, steerHelp: 0 }), car = race.player;
      car.reset(straight, 0, 200 / 3.6);
      for (let i = 0; i < 90; i++) { race.step(DT, { steer, throttle: 0, brake: 0.9 }); race.clearEvents(); if (car.absActive) n++; }
    }
    return n;
  };
  assert.equal(lit(0), 0, 'ABS off: never lit');
  assert.ok(lit(2) > 0, 'ABS on: lit under the same braking');
});

test('an AI field keeps a finite state and its energy store within bounds', () => {
  const race = new Race({ track, carCount: 6, playerSlot: -1, models: Array(6).fill({ class: 'f1' }) });
  let ok = true, energy = true;
  for (let i = 0; i < 40 * 60; i++) {
    race.step(DT, null); race.clearEvents();
    if (i % 30) continue;
    for (const c of race.cars) {
      ok &&= [...c.pos, ...c.vel, ...c.angVelB, c.rpm].every(Number.isFinite);
      energy &&= c.boostEnergy >= 0 && c.boostEnergy <= 1;
    }
  }
  assert.ok(ok, 'finite pose, velocity, rates and rpm');
  assert.ok(energy, 'boostEnergy in [0, 1]');
  assert.ok(race.cars.every((c) => c.raceDist > 1000), 'the field races');
});
