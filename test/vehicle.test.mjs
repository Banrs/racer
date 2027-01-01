// Car outputs the HUD shows: the published pedals, the aid lamps against the assist levels, and a sound state.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Race } from '../src/sim/race.js';
import { Car } from '../src/sim/vehicle.js';
import { makeCarParams, classParams, SIM_HZ } from '../src/sim/params.js';
import { course } from './helpers.mjs';

const track = await course('arvenne');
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

// The path of every number in the car's own state and scratch that is not finite (not its track, parameters or driver).
function notFinite(car) {
  const bad = [], seen = new Set();
  const walk = (o, path) => {
    if (typeof o === 'number') { if (!Number.isFinite(o)) bad.push(path); return; }
    if (o === null || typeof o !== 'object' || seen.has(o)) return;
    seen.add(o);
    if (ArrayBuffer.isView(o) || Array.isArray(o)) { for (let i = 0; i < Math.min(o.length, 64); i++) walk(o[i], `${path}[${i}]`); return; }
    for (const k of Object.keys(o)) if (!['track', 'p', 'tire', 'events', 'line', 'ai', 'model', 'board', 'runner'].includes(k)) walk(o[k], `${path}.${k}`);
  };
  walk(car, 'car');
  return bad;
}
const finite = (car) => [...car.pos, ...car.vel, ...car.quat, ...car.angVelB].every(Number.isFinite);
// A race already under way (a flying start: the cars 60 m apart on the racing line, at speed).
const underway = (n) => new Race({ track, carCount: n, playerSlot: -1, laps: 9, models: Array(n).fill({ class: 'lmh' }), flyingStart: { distance: 400 } });

// Local rotation around the car's longitudinal (+Z) axis.
function roll(car, angle) {
  const [x, y, z, w] = car.quat, s = Math.sin(angle * 0.5), c = Math.cos(angle * 0.5);
  car.quat.set([c * x + s * y, c * y - s * x, c * z + s * w, c * w - s * z]);
  car.updateBasis();
}

test('the loaded shoulder supports a leaning car and stays inside the tread', () => {
  const car = new Car(track, makeCarParams(classParams('f1')), 0, []);
  for (const angle of [-0.16, 0, 0.16]) {
    car.reset(straight, 0, 15);
    roll(car, angle);
    car.pos[1] += Math.abs(Math.sin(angle)) * 0.72;
    const [x, y, z] = car.pos, [a, b, c] = car.right;
    car.step(1 / SIM_HZ);
    const wheel = car.wheels[angle < 0 ? 1 : 0];
    assert.ok(wheel.contact);
    const dx = a * (wheel.cx - x) + b * (wheel.cy - y) + c * (wheel.cz - z) - wheel.bx;
    assert.ok(angle ? Math.sign(angle) * dx < -0.01 : Math.abs(dx) < 1e-6);
    assert.ok(Math.abs(dx) <= car.p.tire.treadF * 0.5);
  }
});

test('a car thrown at the ground on its side stays finite: tyre force and body rates are bounded', () => {
  for (const cls of ['lmh', 'f1', 'gt3']) {
    const car = new Car(track, makeCarParams(classParams(cls)), 0, []), h = 1 / SIM_HZ;
    car.reset(600, 0, 40);
    // rolled 80 degrees about its nose, sunk 0.3 m into the road, tumbling
    roll(car, -1.4);
    car.pos[1] -= 0.3; car.angVelB[0] = 8; car.angVelB[1] = -4; car.angVelB[2] = 8;
    car.updateBasis();
    let rate = 0, force = 0, speed = 0, ok = true;
    for (let k = 0; k < 4 * SIM_HZ && ok; k++) {
      car.step(h);
      rate = Math.max(rate, ...car.angVelB.map(Math.abs)); speed = Math.max(speed, car.speed);
      for (const w of car.wheels) force = Math.max(force, w.tyreF);
      car.collideWalls(h);
      ok = finite(car);
    }
    assert.ok(ok, `${cls}: the state stays finite`);
    assert.ok(rate <= 25, `${cls}: body rates within 25 rad/s (${rate.toFixed(1)})`);
    assert.ok(force <= 150e3, `${cls}: tyre force within 150 kN (${(force / 1000).toFixed(0)})`);
    assert.ok(speed < 60, `${cls}: not flung away (${speed.toFixed(0)} m/s)`);
  }
});

test('Car.reset leaves every number finite, whatever the state was', () => {
  const race = underway(1), car = race.cars[0];
  assert.deepEqual(notFinite(car), []);
  car.vel[0] = NaN; car.boostEnergy = NaN; car.input.steer = car.input.throttle = NaN;
  for (let k = 0; k < 3; k++) { car.step(race.h); car.collideWalls(race.h); }       // (the car alone: the race would put it back)
  assert.ok(notFinite(car).length > 20, 'the whole state is gone');
  car.reset(1000, 1, 30);
  assert.deepEqual(notFinite(car), []);
  for (let k = 0; k < 90; k++) { car.step(race.h); car.collideWalls(race.h); }
  assert.deepEqual(notFinite(car), [], 'and it stays finite');
  assert.ok(car.speed > 20 && Math.abs(car.s - 1000) < 40);
});

test('a car whose state is not a number is put back where it was last sound and touches no other car', () => {
  for (const field of ['vel', 'pos', 'angVelB']) {
    const race = underway(4), c = race.cars[1];
    for (let i = 0; i < 60; i++) { race.step(DT, null); race.clearEvents(); }
    const s0 = c.s, d0 = race.cars.map((o) => o.raceDist);
    c[field][0] = NaN;
    const back = [];
    for (let i = 0; i < 120; i++) { race.step(DT, null); back.push(...race.events.filter((e) => e.type === 'respawn')); race.clearEvents(); }
    assert.ok(race.cars.every((o) => notFinite(o).length === 0 && Number.isFinite(o.raceDist)), `${field}: every car is finite`);
    assert.deepEqual(back.map((e) => e.car), [1], `${field}: put back, once`);
    const ds = track.deltaS(s0, c.s);
    assert.ok(ds > -30 && ds < 150 && c.speed > 10, `${field}: it races on from where it was (${ds.toFixed(0)} m on)`);
    race.cars.forEach((o, k) => { if (o !== c) assert.ok(o.raceDist - d0[k] > 70, `${field}: car ${k} raced on`); });
  }
});

test('another machine\'s car with a state that is not a number leaves this machine\'s cars alone', () => {
  const race = underway(2), [a, b] = race.cars;
  race.setRemote(b);
  for (const bad of [['pos', 'vel'], ['s', 'd', 'speed']]) {
    b.reset(a.s + 3, a.d + 0.5, 0);              // overlapping a
    for (const k of bad) { if (typeof b[k] === 'number') b[k] = NaN; else b[k].fill(NaN); }
    for (let i = 0; i < 30; i++) { race.step(DT, null); race.clearEvents(); }
    assert.deepEqual(notFinite(a), [], `${bad}`);
    assert.ok(a.speed > 10);
  }
});
