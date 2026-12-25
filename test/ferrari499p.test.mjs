// The Ferrari 499P with no rulebook: its published figures, its motor on the front axle, and a class apart from the RB17's.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CAR_CATALOG } from '../src/world/carassets.js';
import { carParams, modelClass, Race } from '../src/sim/race.js';
import { aeroDownforce, aeroDrag, driveForceAt, engineTorque, motorForceAt, G } from '../src/sim/params.js';
import { Car } from '../src/sim/vehicle.js';
import { course } from './helpers.mjs';

const track = await course('arvenne');
const of = (id) => CAR_CATALOG.find((c) => c.id === id);
const P = carParams(of('ferrari_499p'));

test('the 499P carries the figures its set is built from', () => {
  assert.equal(P.vehicleMass, 1030 - 39);
  assert.ok(Math.abs(engineTorque(P, 8750) * 8750 * Math.PI / 30 / 1000 - 662) < 1, 'the V6 at 900 cv');
  assert.equal(engineTorque(P, 5500), 850);
  assert.equal(P.boostPower, 220e3);
  assert.ok(Math.abs(P.aero.ClA / 4.25 - 1.53) < 0.01, '53 % more downforce');
  assert.ok(Math.abs(P.aero.ClA / P.aero.CdA / (4.25 / 1.04) - 1.66) < 0.01, '66 % more of it for its drag');
});

test('the 499P and the RB17 are two classes, each on its own figures', () => {
  assert.deepEqual(['ferrari_499p', 'redbull_rb17'].map((id) => modelClass(of(id))), ['lmh', 'track']);
  const rb17 = carParams(of('redbull_rb17'));
  assert.equal(rb17.vehicleMass, 875);
  assert.equal(rb17.motorAxle, 'rear');
  assert.equal(P.motorAxle, 'front');
});

test('its top speed on the level is a Le Mans car\'s without limits', () => {
  let v = 60;
  const low = P.activeAero.lowDragTrim;
  while (driveForceAt(P, v, 0) > aeroDrag(P, v, low) + 0.011 * (P.mass * G + aeroDownforce(P, v, low))) v += 0.1;
  assert.ok(v * 3.6 > 355 && v * 3.6 < 400, `${(v * 3.6).toFixed(0)} km/h on the engine alone`);
});

// A straight run at a speed with these pedals: the car after a moment, and the mean of the front and rear tyres' forces.
function run(speed, input, store = 0.5, seconds = 0.6) {
  const car = new Car(track, P, 0, []);
  car.reset(5000, 0, speed);
  car.boostEnergy = store; car.assists = { ...car.assists, autoBoost: false };
  Object.assign(car.input, { steer: 0, throttle: 0, brake: 0, boost: false }, input);
  for (let i = 0; i < seconds * 360; i++) car.step(1 / 360);
  return { car, front: car.wheels[0].Fa + car.wheels[1].Fa, rear: car.wheels[2].Fa + car.wheels[3].Fa };
}

test('the motor drives the front wheels, evenly, and the engine the rear ones', () => {
  const off = run(60, { throttle: 1 }), on = run(60, { throttle: 1, boost: true });
  assert.ok(off.front < 0 && off.rear > 5000, `engine alone: front ${off.front.toFixed(0)} N, rear ${off.rear.toFixed(0)} N`);
  assert.ok(on.front > 0.8 * motorForceAt(P, 60, P.boostPower) + off.front, `with the motor: front ${on.front.toFixed(0)} N`);
  assert.ok(Math.abs(on.rear / off.rear - 1) < 0.03, 'the rear tyres carry the same');
  assert.ok(Math.abs(on.car.wheels[0].Fa / on.car.wheels[1].Fa - 1) < 0.1, 'both front wheels alike');
  assert.ok(on.car.boostEnergy < 0.5 && on.car.motorPower > 0.95 * P.boostPower);
});

test('off the throttle and on the brakes the front axle refills the store', () => {
  const coast = run(60, {}), full = run(60, {}, 1), brake = run(60, { brake: 0.6 });
  assert.ok(coast.car.regenPower > 20e3 && coast.car.boostEnergy > 0.5, `lift-off: ${(coast.car.regenPower / 1e3).toFixed(0)} kW`);
  assert.ok(full.car.regenPower < 1, 'a full store takes no more');
  assert.ok(coast.front < full.front - 300 && Math.abs(coast.rear / full.rear - 1) < 0.1, `the front tyres do that braking: ${coast.front.toFixed(0)} N, ${full.front.toFixed(0)} N with the store full`);
  assert.ok(brake.car.regenPower > 150e3 && brake.car.regenPower <= P.regenPower * 1.001, `braking: ${(brake.car.regenPower / 1e3).toFixed(0)} kW`);
});

test('from rest, full throttle and the motor leave the front tyres short of spinning', () => {
  const race = new Race({ track, carCount: 1, playerSlot: 0, models: [of('ferrari_499p')], start: 'standing', assists: { tc: 0, abs: 0, sc: 0, steerHelp: 0, autoGears: true, autoBoost: false } });
  for (let i = 0; i < 2400 && race.phase !== 'racing'; i++) { race.step(1 / 60, null); race.clearEvents(); }
  const car = race.player; car.boostEnergy = 1;
  let front = 0;
  for (let i = 0; i < 120; i++) {
    race.step(1 / 60, { steer: 0, throttle: 0.5, brake: 0, boost: true }); race.clearEvents();
    if (i > 5) front = Math.max(front, car.wheels[0].slip, car.wheels[1].slip);
  }
  assert.ok(front < 1.15, `front slip at most ${front.toFixed(2)} of its peak`);
});
