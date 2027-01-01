// Net codec, clock and interpolation.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Race } from '../src/sim/race.js';
import { FIELDS, POS, Q0, VEL, ANG, RESPAWNS, makeRecord, readCar, writeCar } from '../src/net/carstate.js';
import { encodeCarMsg, encodeSnapshot, encodeJSON, decode, timingOf, applyTiming, KIND } from '../src/net/protocol.js';
import { NetClient, Clock, StateBuffer } from '../src/net/client.js';
import { course } from './helpers.mjs';

const track = await course('arvenne');
const race = (opts) => new Race({ track, carCount: 4, playerSlot: -1, models: Array(4).fill({ class: 'f1' }), ...opts });
// a field at racing speed, so every field of the state is busy
const live = race();
for (let i = 0; i < 60 * 14; i++) { live.step(1 / 60, null); live.clearEvents(); }
const car = live.cars[0];

test('a car state survives the wire within its precision', () => {
  const rec = readCar(car, makeRecord());
  const back = decode(encodeCarMsg(12.5, rec));
  assert.equal(back.kind, KIND.CAR);
  assert.equal(back.t, 12.5);
  FIELDS.forEach((f, i) => {
    const tol = f.type === 'f32' ? Math.abs(rec[i]) * 1e-6 + 1e-6 : f.unit / 2 + 1e-9;
    assert.ok(Math.abs(back.rec[i] - rec[i]) <= tol, `field ${i}: ${rec[i]} -> ${back.rec[i]}`);
  });
  assert.ok(encodeCarMsg(0, rec).length < 140, 'compact');
});

test('a written state rebuilds the derived state the renderer and audio read', () => {
  const other = race({ role: 'client', playerSlot: 0 }).cars[0];
  const rec = decode(encodeCarMsg(0, readCar(car, makeRecord()))).rec;
  writeCar(other, rec, 1 / 30);
  for (const k of ['fwd', 'up', 'right']) for (let i = 0; i < 3; i++) assert.ok(Math.abs(other[k][i] - car[k][i]) < 1e-3, k);
  assert.ok(Math.abs(other.speed - car.speed) < 0.05);
  assert.ok(Math.abs(other.forwardSpeed - car.forwardSpeed) < 0.05);
  assert.ok(Math.abs(other.s - car.s) < 1e-2 && Math.abs(other.d - car.d) < 1e-3);
  other.wheels.forEach((w, i) => assert.ok(Math.hypot(w.px - car.wheels[i].px, w.pz - car.wheels[i].pz) < 0.01));
});

// what the tyres' smoke, dust and stones are made from (Game's effects read these from every car)
test('a car another machine drives has its tyres’ forces: braked on the road, sliding on the verge, spinning', () => {
  const one = { carCount: 1, models: [{ class: 'lmh' }] }, own = race(one).cars[0], other = race({ ...one, role: 'client', playerSlot: 0 }).cars[0];
  const verge = track.wall[0][Math.floor(300 / track.ds)] - 1.5;
  for (const [name, d, yaw, steps] of [['road', 0, 0, 60], ['verge', verge, 0, 60], ['spin', 0, 3, 120]]) {
    own.reset(300, d, 45); own.angVelB[1] = yaw;
    for (let i = 0; i < steps; i++) { own.input = { throttle: 0, brake: 1, steer: yaw ? 1 : 0.9, handbrake: 1 }; own.step(1 / 240); }
    writeCar(other, decode(encodeCarMsg(0, readCar(own, makeRecord()))).rec, 1 / 60);
    const grip = (w) => Math.hypot(w.Fa, w.Fs), power = (car) => car.wheels.reduce((sum, w) => sum + grip(w) * Math.abs(Math.tan(w.slipAngle) * w.vl), 0);
    const loaded = own.wheels.filter((w) => w.load > 500);
    assert.ok(loaded.length >= 2, name);
    for (const w of loaded) {
      const i = own.wheels.indexOf(w), o = other.wheels[i], what = `${name}, wheel ${i} on surface ${w.surface}`;
      assert.ok(Math.abs(grip(o) / grip(w) - 1) < 0.15, `${what}: ${grip(w).toFixed(0)} N here, ${grip(o).toFixed(0)} N there`);
      assert.ok(Math.abs(o.Fres / w.Fres - 1) < 0.05, `${what}: ${w.Fres.toFixed(0)} N of drag here, ${o.Fres.toFixed(0)} N there`);
    }
    assert.ok(Math.abs(power(other) / power(own) - 1) < 0.15, `${name}: sideways ${power(own).toFixed(0)} W here, ${power(other).toFixed(0)} W there`);
  }
});

test('snapshots carry the race clock and many cars', () => {
  const cars = live.cars.map((c, slot) => ({ slot, age: slot * 4.5, rec: readCar(c, makeRecord()) }));
  const s = decode(encodeSnapshot(123456.75, live, cars));
  assert.equal(s.kind, KIND.SNAPSHOT);
  assert.equal(s.clock, 123456.75);
  assert.equal(s.time, live.time);
  assert.equal(s.phase, 'racing');
  assert.deepEqual(s.cars.map((c) => c.slot), [0, 1, 2, 3]);
  assert.deepEqual(s.cars.map((c) => c.age), [0, 4.5, 9, 13.5], 'each car carries the age of its own state');
  assert.equal(decode(new Uint8Array([KIND.SNAPSHOT, 1, 2])), null, 'a truncated message is dropped');
});

test('timing reaches a client race', () => {
  const client = race({ role: 'client', playerSlot: 1 });
  applyTiming(client, decode(encodeJSON(timingOf(live))).msg);
  assert.deepEqual(client.order, live.order);
  live.cars.forEach((c, i) => { assert.equal(client.cars[i].place, c.place); assert.equal(client.cars[i].raceDist, c.raceDist); });
});

test('a close remote follower only makes contact when it closes the gap, at any display rate', () => {
  const run = (hz, speed, ghostHumans = false) => {
    const client = race({ role: 'client', playerSlot: 0, carCount: 2, ghostHumans });
    const [mine, tail] = client.cars, net = new NetClient('ws://x', {}, {}, () => ({}));
    client.phase = 'racing'; client.giveControl(mine);
    mine.reset(25, 0, 70);
    tail.reset(25 - 2 * mine.p.halfExtents[2] - 0.45, 0, speed);
    net.follow(client);
    net.buffers[1].push(1000, readCar(tail, makeRecord()));
    client.step(0.001);   // carry a fraction of a physics tick into the first frame
    for (let t = 0; t < 0.1 - 1e-9;) {
      const dt = Math.min(1 / hz, 0.1 - t);
      t += dt;
      net._place(1001 + 1000 * t, dt);
      client.step(dt);
    }
    return client;
  };
  const free = run(60, 70, true);
  for (const hz of [10, 20, 30, 60, 144]) {
    assert.deepEqual(run(hz, 70).player.pos, free.player.pos, `45 cm clear at ${hz} Hz`);
    assert.equal(run(hz, 80).events.filter(e => e.type === 'collision').length, 1, `closing at ${hz} Hz`);
  }
});

test('the state buffer coasts from the newest state for a quarter of a second at most, whatever comes late', () => {
  const buf = new StateBuffer(), r = makeRecord(), out = makeRecord();
  assert.equal(buf.sample(1000, out), false, 'nothing known yet');
  for (let k = 0; k < 5; k++) { r[0] = k * 10; r[7] = 300; buf.push(1000 + k * 33, r); }   // x = 10 per 33 ms, vx = 300 m/s
  r[0] = -99; buf.push(1050, r);                                 // late: ignored
  buf.sample(1120, out); assert.equal(out[0], 40, 'the newest state, though the clock has slipped behind it');
  buf.sample(1132 + 100, out); assert.ok(Math.abs(out[0] - (40 + 300 * 0.1)) < 1e-9);
  buf.sample(1132 + 5000, out); assert.ok(Math.abs(out[0] - (40 + 300 * 0.25)) < 1e-9, 'prediction stops');
});

test('a car is predicted on with its acceleration and its rotation rate', () => {
  const buf = new StateBuffer(), r = makeRecord(), out = makeRecord();
  r[Q0 + 3] = 1;                                                  // facing the default way
  r[VEL] = 50; buf.push(1000, r);
  r[POS] = 0.8; r[VEL] = 46; r[ANG + 1] = 1; buf.push(1016, r);  // braking at 250 m/s² (more than any car: capped), turning at 1 rad/s
  buf.sample(1016 + 50, out);
  const a = -60, dt = 0.05;                                      // (capped at MAX_ACCEL)
  assert.ok(Math.abs(out[POS] - (0.8 + 46 * dt + 0.5 * a * dt * dt)) < 1e-9, `x ${out[POS]}`);
  assert.ok(Math.abs(out[VEL] - (46 + a * dt)) < 1e-9);
  const yaw = 2 * Math.atan2(out[Q0 + 1], out[Q0 + 3]);
  assert.ok(Math.abs(yaw - dt) < 1e-4, `turned ${yaw} rad`);
});

test('a delayed rotation correction follows the short arc and respawns discard it and prior acceleration', () => {
  const net = new NetClient('ws://x', {}, {}, () => ({})), client = race({ role: 'client', playerSlot: 0 });
  net.follow(client);
  const c = client.cars[1], r = readCar(c, makeRecord()), buf = net.buffers[1];
  c.remote = true;
  r.set([0, 0, 0, 1], Q0); r.fill(0, VEL, ANG + 3);
  buf.push(1000, r);
  net._place(1060, 0.01);
  // Same hemisphere after sign correction, with a small turn of 0.2 rad.
  r.set([0, -Math.sin(0.1), 0, -Math.cos(0.1)], Q0);
  buf.push(1010, r);
  net._place(1070, 0.01);
  assert.ok(Math.abs(c.quat[1]) > 0.01 && Math.abs(c.quat[1]) < 0.06);
  for (let t = 1080; t <= 1240; t += 10) net._place(t, 0.01);
  assert.ok(Math.abs(Math.abs(c.quat[1]) - Math.sin(0.1)) < 0.001);
  r[POS] += 12; r[VEL] = 55; r[RESPAWNS]++; r.set([0, 0, 0, 1], Q0);
  buf.push(1100, r);
  net._place(1250, 0.01);
  assert.equal(c.pos[0], r[POS] + 55 * 0.15);
  assert.equal(c.quat[1], 0);
  assert.ok(client.events.some(e => e.type === 'respawn' && e.car === c.index));
  buf.clear();
  assert.equal(buf.sample(1500, makeRecord()), false);
});

test('prediction integrates steady turning at the midpoint but rejects a sudden angular impulse', () => {
  const buf = new StateBuffer(), r = makeRecord(), out = makeRecord();
  r[Q0 + 3] = 1;
  for (let i = 0; i <= 32; i++) {
    r[ANG + 1] = i * 0.02;
    buf.push(1000 + i * 20, r);
  }
  buf.sample(1740, out);
  assert.ok(Math.abs(2 * Math.atan2(out[Q0 + 1], out[Q0 + 3]) - 0.069) < 1e-6);
  r[ANG + 1] = -2;
  buf.push(1660, r);
  buf.sample(1760, out);
  assert.equal(out[ANG + 1], -2);
});

test('the clock finds the server time through jitter', () => {
  let local = 0;
  const clock = new Clock(() => local), offset = 50000;
  for (let k = 0; k < 16; k++) {
    const up = 2 + (k * 7 % 5), down = 2 + (k * 3 % 11);       // asymmetric, jittery legs (ms)
    const sent = local; local += up;
    const server = local + offset; local += down;
    clock.sample(sent, server);
    local += 100;
  }
  assert.equal(clock.samples.length, 16);
  assert.ok(Math.abs(clock.serverNow() - (local + offset)) < 4, `offset error ${clock.serverNow() - local - offset}`);
  assert.ok(clock.rtt >= 4 && clock.rtt < 8);
});

test('a client that hears nothing mid-race for 5 s of frames reports the link lost; any message resets the count', () => {
  const ws = { readyState: 1, send() {}, close() { this.readyState = 3; this.closes = (this.closes || 0) + 1; } };
  const lost = [], c = new NetClient('ws://x', {}, { error: (t) => lost.push(t) }, () => ws);
  for (let i = 0; i < 100; i++) c.update(0.1);
  assert.deepEqual(lost, [], 'no race: no count');
  c.follow(race({ role: 'client', playerSlot: 0 }));
  c._receive(encodeSnapshot(0, live, []));
  for (let i = 0; i < 45; i++) c.update(1);                    // a stalled page: each frame counts 0.1 s at most
  c._receive(encodeJSON({ type: 'pong', t: 0, ts: 0 }));
  for (let i = 0; i < 50; i++) c.update(0.1);
  assert.deepEqual(lost, []);
  c.update(0.1);
  assert.deepEqual(lost, ['The race server stopped answering.']);
  assert.equal(ws.closes, 1);
  ws.onclose();
  assert.equal(lost.length, 1, 'said once');
});

test('a car this machine drives is sent 120 times a second at most, and no slower on a display that is not a multiple of it', () => {
  const sent = [], ws = { readyState: 1, send(b) { sent.push(b[0]); }, close() {} };
  const c = new NetClient('ws://x', {}, {}, () => ws), mine = race({ role: 'client', playerSlot: 0 });
  c.follow(mine);
  c._receive(encodeSnapshot(0, live, []));
  mine.player.remote = false;
  for (let i = 0; i < 144; i++) { c.update(1 / 144); c.afterStep(); }
  const states = sent.filter((kind) => kind === KIND.CAR).length;
  assert.ok(Math.abs(states - 120) <= 1, `${states} states in a second at 144 Hz`);
});
