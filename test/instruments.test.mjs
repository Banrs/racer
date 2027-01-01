import { test } from 'node:test';
import assert from 'node:assert/strict';
import { GT3_SCREEN, sampleRear } from '../src/render/rearview.js';
import { SightLines } from '../src/world/trackside/sightlines.js';
import { instruments, litresPerSecond, measure, pressure, readings, STINT_MJ } from '../src/game/telemetry.js';
import { COMPOUNDS } from '../src/sim/compound.js';

const EPS = (a, b, tol = 1e-6) => assert.ok(Math.abs(a - b) < tol, a + ' vs ' + b);

function radar() {
  const count = 10, body = new Float32Array(48 * count), velocities = Array(count).fill(null);
  const cars = { body, velocities, yawRates: new Float32Array(count), count, visible: count, cabinCar: 0, models: [{ dims: { height: 1.2 } }],
    modelIndex: new Uint8Array(count) };
  function put(i, x, z, speed = 60) {
    const o = 48 * i;
    body[o] = body[o+5] = body[o+10] = body[o+28] = 1;
    body[o+30] = 2; body[o+3] = x; body[o+11] = z;
    velocities[i] = [0, 0, -speed];
  }
  put(0, 0, 0, 50);
  const out = new Float32Array(20), { camera } = GT3_SCREEN, wall = new SightLines();
  function scan(expected, dt = .02) {
    sampleRear(out, cars, camera.pos, camera, dt, wall);
    assert.equal(out[1], expected);
  }
  return { out, put, cars, wall, scan };
}

test('rear radar uses the actual camera projection, closing speed and time gap', () => {
  const { out, put, scan } = radar();
  put(1, 0, 20); scan(1);
  EPS(out[4], .5);
  assert.ok(out[5] < .5);
  EPS(out[6], 36, .01);
  EPS(out[7], 1 / 3);
  put(1, -2, 10); scan(1);
  assert.ok(out[4] < .5 && out[2] === 1 && !out[3]);
  put(1, 2, 10); scan(1, .04);
  EPS(out[2], .96); EPS(out[3], 1);
  put(1, 2, 10, 35); scan(1, 1.001);
  assert.ok(out[6] < 0 && !out[2] && !out[3]);
});

test('on a bend a following car stays in lane and a pass warns on the inside', () => {
  // Two cars on a 100 m radius corner, 10 m apart. At the instant sampled
  // the follower has 4.2 m/s across the camera even in the same lane.
  for (const turn of [-1, 1]) for (const inside of [0, 2.25]) {
    const { out, put, scan, cars } = radar();
    const radius = 100 - inside, sin = 10 / radius, cos = Math.sqrt(1 - sin * sin);
    put(0, 0, 0, 34);
    put(1, turn * (radius * cos - 100), 10, 42 * cos);
    cars.velocities[1][0] = turn * 42 * sin;
    cars.yawRates[0] = turn * 34 / 100;
    cars.yawRates[1] = turn * 42 / radius;
    scan(1, 1 / 30);
    assert.equal(out[2], +(inside > 0 && turn > 0));
    assert.equal(out[3], +(inside > 0 && turn < 0));
  }
});

test('barriers, occlusions, ghosts and changing grid size do not generate false markers', () => {
  const { out, put, scan, cars, wall } = radar();
  put(1, 0, 30);
  put(2, 0, 10, 40);
  put(3, 18, 90); // inside the video but outside the far radar cone
  put(4, 0, 103);
  put(5, 0, -10);
  scan(1);
  assert.ok(out[6] < 0);
  cars.velocities[2] = null; scan(1);
  assert.ok(out[6] > 0);
  const a = { x: -5, y: 0, z: 13 }, b = { ...a, x: 5 };
  wall.add(a, b, 3, 1.2); scan(0);
  put(2, 0, 10);
  cars.visible = 2; scan(0);
  cars.visible = 3; scan(1);
});

test('four nearest visible returns survive irrespective of grid order', () => {
  const { out, put, scan } = radar();
  for (let i = 1; i <= 6; ++i) put(i, (i - 3.5) * 3.2, 31 - i * 2, 50 + i);
  scan(4, .1);
  for (let i = 0; i < 3; i++) assert.ok(out[i * 4 + 7] < out[i * 4 + 11]);
});

function sensor(carClass) {
  const wheels = Array.from({ length: 4 }, () => ({ onGround: true, vl: 50, load: 3000, omega: 150, radius: .333, brakeTemp: 460 }));
  const player = { model: { id: carClass === 'gt3' ? 'ferrari_296gt3' : 'other' }, p: { carClass, brakeTorqueF: 1200, brakeTorqueR: 800 }, wheels, assists: { tc: 2, abs: 1 },
    tyres: { compound: COMPOUNDS.soft, temp: new Float32Array([80, 81, 82, 83]) }, lapsDone: 0, lap: 1, lapStart: 0,
    motorPower: 0, regenPower: 0, combustionTorque: 400, engW: 628, rpm: 6000, shaftPower: 500000 };
  const race = { phase: 'racing', player, time: 0 }, d = instruments(race, 240);
  return { d, player, race, step(dt) { race.time += dt; measure(d, race, dt); return readings(d, player); } };
}

test('499P energy integrates positive work and splits a tick at each timing line', () => {
  const { player: p, race, step } = sensor('lmh');
  EPS(step(1).remaining, STINT_MJ - .5);
  p.shaftPower = -120000;
  const coasting = step(.25);
  EPS(coasting.remaining, STINT_MJ - .5); EPS(coasting.shaftKW, -120);
  p.shaftPower = 200000; p.lapsDone++; p.lapStart = 1.26;
  const second = step(.025);
  EPS(second.last, .502); EPS(second.remaining, STINT_MJ - .505);
  p.finished = true; p.lapsDone++; p.lapStart = 1.28; race.phase = 'finished';
  const finish = step(.01);
  EPS(finish.last, .004); EPS(finish.remaining, STINT_MJ - .506);
  p.shaftPower = -70000;
  const cool = step(2);
  assert.equal(cool.remaining, finish.remaining); EPS(cool.shaftKW, -70);
});

test('499P shows mean signed shaft power but only spends positive work after the start line', () => {
  const { player, step } = sensor('lmh');
  player.lapStart = .012;
  EPS(step(.02).remaining, 896 - .004);
  player.shaftPower = -300000;
  const d = step(.02);
  EPS(d.shaftKW, 100); EPS(d.remaining, 896 - .004);
  assert.equal(d.fuel, null);
});

test('296 engine meter tracks the turbo V6 proxy, shift cut, overrun and stationary idle', () => {
  // EPA ALPHA, Tier 2 Ford 2.7 V6. Equal rpm and brake mean effective pressure.
  const scale = 2.992 / 2.694, rpm = 4002, engW = rpm * Math.PI / 30;
  const engine = { combustionTorque: 225.9 * scale, rpm, engW, _locked: true, throttle: .5 };
  EPS(litresPerSecond(engine), 6.337 * scale * 42900 / 32e6, .0003);
  assert.equal(litresPerSecond({ ...engine, shiftTimer: .03 }), 0);
  assert.equal(litresPerSecond({ ...engine, combustionTorque: -90 }), 0);
  const { player, step } = sensor('gt3');
  Object.assign(player, { combustionTorque: 0, throttle: 0, rpm: 1700, engW: 1700 * Math.PI / 30, runner: { state: 'boarding' } });
  assert.equal(step(3).fuel, 0);
  player.runner.state = 'away';
  assert.ok(step(1).fuel > 0);
});

test('296 sensors distinguish braking slip from a lifted wheel or a stop and respect thermal lag', () => {
  const { player: p, d, step } = sensor('gt3');
  for (const w of p.wheels) w.omega = 0;
  p.wheels[1].onGround = false; p.wheels[2].vl = 2;
  const start = step(.01);
  assert.equal(d.lockMask, 9); assert.equal(start.bias, 60);
  EPS(pressure(80, 'soft'), 1.75); EPS(pressure(55, 'wet'), 1.75);
  EPS(pressure(70, 'inter', 250), 1.75 + .02943);
  for (const w of p.wheels) w.omega = 150;
  assert.ok(step(.08).pressure[0] > start.pressure[0]);
  assert.equal(d.lockMask, 9);
  step(.05); assert.equal(d.lockMask, 0);
  const full = step(.1); p.combustionTorque = 0; p._locked = true;
  EPS(step(.2).fuel, full.fuel);
  assert.ok(full.fuel > 0 && full.pressure[0] < 1.75);
});
