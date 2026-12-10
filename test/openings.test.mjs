import { test } from 'node:test';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack, BARRIER } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';

// The cars meet a barrier only where one stands (src/sim/vehicle.js collideWalls): an opening (BARRIER.NONE) lets
// them through, a car beyond a barrier meets its back face, and a barrier's start is a face along the track.
await prepareCircuit(circuitById('spa'));
const track = getTrack('spa'), n = track.n, DT = 1 / 60;
const race = new Race({ track, carCount: 1, playerSlot: 0, models: [{ class: 'lmh' }] });
const car = race.player;

// A Spa opening (over 15 m) that runs into a barrier standing nearer the track, on the straightest stretch:
// side, [first, last] station. sg: the sign of d on that side.
const bend = (st) => { let k = 0; for (let x = -15; x <= 15; x += 5) k = Math.max(k, Math.abs(track.frame((st + x) * track.ds).k)); return k; };
let open = null, side = 0;
for (const sd of [0, 1]) {
  const T = track.barType[sd], W = track.wall[sd];
  for (let i = 1; i < n - 1; i++) {
    if (T[i] !== BARRIER.NONE || T[i - 1] === BARRIER.NONE) continue;
    let j = i;
    while (T[(j + 1) % n] === BARRIER.NONE) j++;
    const next = (j + 1) % n;
    if (j - i > 15 && W[next] + 3 < W[j] && W[next] > 8 && (!open || bend(j) < bend(open[1]))) { open = [i, j]; side = sd; }
  }
}
const W = track.wall[side], sg = side === 0 ? 1 : -1, OUT = sg * Math.PI / 2;

function drive(st, d, yaw, speed, seconds) {
  car.reset(st * track.ds, d, speed, yaw);
  car.aiActive = false;
  let hits = 0;
  for (let t = 0; t < seconds; t += DT) {
    car.throttle = 0; car.brake = 0; car.steer = 0;
    car.step(DT);
    if (car.collideWalls(DT)) hits++;
  }
  return hits;
}

test('Spa has an opening in front of a nearer barrier', () => {
  assert.ok(open, 'an opening to test');
});

test('a car drives out through an opening: no invisible wall at the run width', () => {
  // a station of the opening where the ground runs on level past the run width (no bank) and the car is located there
  const o = {}, level = (st) => {
    const f = track.frame(st * track.ds), y = (e) => track.surface(f.x + f.lx * sg * e, f.z + f.lz * sg * e, f.i, o).y;
    for (let e = W[st] - 4; e < W[st] + 8; e += 0.5) if (Math.abs(y(e + 0.6) - y(e)) > 0.25) return false;
    return true;
  };
  let st = -1;
  for (let k = open[0] + 5; k < open[1] - 5 && st < 0; k++) {
    if (!level(k)) continue;
    car.reset(k * track.ds, sg * (W[k] - 3), 0, OUT);
    if (Math.abs(car.s - k * track.ds) < 2) st = k;
  }
  assert.ok(st >= 0, 'a level stretch of the opening');
  const w = W[st], hits = drive(st, sg * (w - 3), OUT, 10, 1.2);
  assert.equal(hits, 0);
  assert.ok(sg * car.d > w + 3, `out past the run width (${(sg * car.d).toFixed(1)} m vs ${w.toFixed(1)})`);
});

test('a car beyond a barrier meets its back face, not put back through it', () => {
  const st = (open[1] + 30) % n, w = W[st];
  drive(st, sg * (w + 4), -OUT, 8, 2);
  assert.ok(sg * car.d > w, `still beyond the barrier (${(sg * car.d).toFixed(2)} m vs ${w.toFixed(2)})`);
  assert.ok(sg * car.d < w + 4, 'it reached the barrier');
});

test('a car running along the opening meets the barrier\'s start along the track', () => {
  const end = (open[1] + 1) % n, d = W[end] + 4;
  const hits = drive(open[1] - 10, sg * d, 0, 10, 2.5);
  assert.ok(hits > 0, 'it hit the barrier end');
  assert.ok(car.s < (open[1] + 1.5) * track.ds, `stopped at the end (s ${car.s.toFixed(1)}, end ${((open[1] + 1) * track.ds).toFixed(1)})`);
  assert.ok(sg * car.d > W[end] + 2, `not thrown across onto the track (${(sg * car.d).toFixed(1)} m)`);
  assert.ok(car.speed < 4, `stopped (${car.speed.toFixed(1)} m/s)`);
});

test('a bank where the run-off ends against higher ground stops the car rather than launching it', () => {
  // scanning the opening's rows outward: the first bank (the ground rises more than 0.5 m within 0.6 m) with level
  // ground under all four wheels 6 m short of it
  const o = {}, wheelSpread = () => {
    const ys = car.wheels.map((wh) => track.surface(car.pos[0] + car.right[0] * wh.bx - car.fwd[0] * wh.bz,
      car.pos[2] + car.right[2] * wh.bx - car.fwd[2] * wh.bz, car.trackHint, o).y);
    return Math.max(...ys) - Math.min(...ys);
  };
  let at = null;
  for (let k = open[0] + 3; k <= open[1] - 3 && !at; k++) {
    const f = track.frame(k * track.ds), y = (e) => track.surface(f.x + f.lx * sg * e, f.z + f.lz * sg * e, f.i, o).y;
    for (let e = 10; e < W[k] + 8; e += 0.25) {
      if (y(e + 0.6) - y(e) <= 0.5) continue;
      car.reset(k * track.ds, sg * (e - 6), 0, OUT);
      if (wheelSpread() < 0.3) at = [k, e];
      break;
    }
  }
  if (!at) return;                     // (no bank at this opening)
  const [k, e] = at;
  car.reset(k * track.ds, sg * (e - 6), 10, OUT);
  car.aiActive = false;
  let vy = 0, hits = 0;
  for (let t = 0; t < 1.5; t += DT) {
    car.throttle = 0; car.brake = 0; car.steer = 0;
    car.step(DT);
    if (car.collideWalls(DT)) hits++;
    vy = Math.max(vy, car.vel[1]);
  }
  assert.ok(hits > 0, 'it met the bank');
  assert.ok(vy < 3, `not launched (vertical speed up to ${vy.toFixed(1)} m/s)`);
});
