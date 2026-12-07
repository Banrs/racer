// Net codec, clock and interpolation.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';
import { FIELDS, POS, Q0, VEL, ANG, makeRecord, readCar, writeCar, blendRecords } from '../src/net/carstate.js';
import { encodeCarMsg, encodeSnapshot, encodeJSON, decode, timingOf, applyTiming, KIND } from '../src/net/protocol.js';
import { NetClient, Clock, StateBuffer } from '../src/net/client.js';

await prepareCircuit(circuitById('arvenne'));
const track = getTrack('arvenne');
const race = (opts) => new Race({ track, carCount: 4, playerSlot: -1, models: Array(4).fill({ class: 'f1' }), skipFormationLap: true, ...opts });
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

test('snapshots carry the race clock and many cars', () => {
  const cars = live.cars.map((c, slot) => ({ slot, age: slot * 4.5, rec: readCar(c, makeRecord()) }));
  const s = decode(encodeSnapshot(123456.75, live, cars));
  assert.equal(s.kind, KIND.SNAPSHOT);
  assert.equal(s.clock, 123456.75);
  assert.equal(s.time, live.time);
  assert.equal(s.phase, 'racing');
  assert.deepEqual(s.cars.map((c) => c.slot), [0, 1, 2, 3]);
  assert.deepEqual(s.cars.map((c) => c.age), [0, 4.5, 9, 13.5], 'each car carries the age of its own state');
  assert.equal(s.relay, false);
  const relay = decode(encodeSnapshot(1, live, cars.slice(0, 1), true));
  assert.ok(relay.relay && relay.phase === 'racing', 'a relayed state is marked, and the phase survives the mark');
  assert.equal(decode(new Uint8Array([KIND.SNAPSHOT, 1, 2])), null, 'a truncated message is dropped');
});

test('timing reaches a client race', () => {
  const client = race({ role: 'client', playerSlot: 1 });
  applyTiming(client, decode(encodeJSON(timingOf(live))).msg);
  assert.deepEqual(client.order, live.order);
  live.cars.forEach((c, i) => { assert.equal(client.cars[i].place, c.place); assert.equal(client.cars[i].raceDist, c.raceDist); });
});

test('blending takes the short way round the quaternion', () => {
  const a = readCar(car, makeRecord()), b = a.slice();
  for (let i = 3; i < 7; i++) b[i] = -a[i];                      // the same rotation, other hemisphere
  b[0] = a[0] + 2;
  const m = blendRecords(makeRecord(), a, b, 0.5);
  assert.ok(Math.abs(m[0] - a[0] - 1) < 1e-9);
  for (let i = 3; i < 7; i++) assert.ok(Math.abs(m[i] - a[i]) < 1e-9);
});

test('the state buffer interpolates, holds the past and coasts past the newest', () => {
  const buf = new StateBuffer(), r = makeRecord(), out = makeRecord();
  for (let k = 0; k < 5; k++) { r[0] = k * 10; r[7] = 300; buf.push(1000 + k * 33, r); }   // x = 10 per 33 ms, vx = 300 m/s
  buf.push(1050, r);                                             // late: ignored
  assert.ok(buf.sample(1000 + 33 * 1.5, out)); assert.ok(Math.abs(out[0] - 15) < 1e-9);
  buf.sample(0, out); assert.equal(out[0], 0);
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
