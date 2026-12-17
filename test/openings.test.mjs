import { test } from 'node:test';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack, BARRIER } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';

// The cars meet a barrier only where one stands (src/sim/vehicle.js collideWalls): an opening (BARRIER.NONE) lets
// them through, a car beyond a barrier meets its back face, a barrier's start is a face along the track, and where
// the barrier steps (one run ends, the next starts further in or out) the gap between the two runs is open. A bank
// in the ground (where the road and run-off mesh ends against higher terrain) stops a car at its own face.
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
  // a station of the opening where the ground runs on level past the run width (no bank) over the stations the car
  // spans, and the car is located there
  const o = {}, level = (st) => {
    for (let k = st - 3; k <= st + 3; k++) {
      const f = track.frame(k * track.ds), y = (e) => track.surface(f.x + f.lx * sg * e, f.z + f.lz * sg * e, f.i, o).y;
      for (let e = W[st] - 4; e < W[st] + 8; e += 0.5) if (Math.abs(y(e + 0.6) - y(e)) > 0.25) return false;
    }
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
  const end = (open[1] + 1) % n, d = W[end] - 0.5;
  const hits = drive(open[1] - 10, sg * d, 0, 10, 2.5);
  assert.ok(hits > 0, 'it hit the barrier end');
  assert.ok(car.s < (open[1] + 1.5) * track.ds, `stopped at the end (s ${car.s.toFixed(1)}, end ${((open[1] + 1) * track.ds).toFixed(1)})`);
  assert.ok(sg * car.d > W[end] - 2.5, `against the end, not thrown off it toward the track (${(sg * car.d).toFixed(1)} m)`);
  assert.ok(car.speed < 4, `stopped (${car.speed.toFixed(1)} m/s)`);
});

test('a car running along the opening beyond the next barrier\'s line passes behind its start', () => {
  // (it used to be stopped there by a cliff across the run-off where the barrier offset jumps, not by the barrier)
  const end = (open[1] + 1) % n, d = W[end] + 4;
  const hits = drive(open[1] - 10, sg * d, 0, 10, 2.5);
  assert.equal(hits, 0, 'nothing in the open ground');
  assert.ok(car.s > (open[1] + 5) * track.ds, `past the barrier's start (s ${car.s.toFixed(1)}, start ${((open[1] + 1) * track.ds).toFixed(1)})`);
  assert.ok(sg * car.d > W[end] + 2, `kept behind the barrier, not thrown across onto the track (${(sg * car.d).toFixed(1)} m)`);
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
  assert.ok(at, 'a bank at this opening');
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

// A long, even bank: the shelf behind a barrier (3 m wide) ending against ground more than 0.4 m higher, over 32
// stations of a straight with the barrier at a steady distance. [side, first station], or null.
function evenBank() {
  const o = {};
  for (const sd of [0, 1]) {
    const Wd = track.wall[sd], sgn = sd === 0 ? 1 : -1;
    const y = (i, e) => track.surface(track.px[i] + track.lx[i] * sgn * e, track.pz[i] + track.lz[i] * sgn * e, i, o).y;
    let run = 0;
    for (let i = 1; i < n - 1; i++) {
      const bank = y(i, Wd[i] + 3.3) - y(i, Wd[i] + 2.7) > 0.4 && Math.abs(y(i, Wd[i] + 2.7) - y(i, Wd[i] + 0.5)) < 0.5;
      run = bank && track.barLink[sd][i] && Math.abs(Wd[i + 1] - Wd[i]) < 0.1 && Math.abs(track.curv[i]) < 0.004 ? run + 1 : 0;
      if (run === 32) return [sd, i - 31];
    }
  }
  return null;
}

test('a car brushing along a bank scrapes it like a wall: no head-on stop, no spin', () => {
  const found = evenBank();
  assert.ok(found, 'a long even bank to test');
  const [sd, k] = found, sgn = sd === 0 ? 1 : -1, edge = track.wall[sd][k] + 3, yaw = 3 * Math.PI / 180;
  // on the shelf, 3 degrees toward the bank at 40 m/s, the leading corner 0.3 m short of it
  const p = car.p, lead = p.halfExtents[0] * Math.cos(yaw) + (p.halfExtents[2] - p.cgLocal[2]) * Math.sin(yaw);
  car.reset((k + 2) * track.ds, sgn * (edge - lead - 0.3), 40, sgn * yaw);
  car.aiActive = false;
  let hits = 0, drop = 0, spin = 0, vy = 0, reach = 0;
  for (let t = 0; t < 0.6; t += DT) {
    car.throttle = 0; car.brake = 0; car.steer = 0;
    car.step(DT);
    const before = Math.hypot(car.vel[0], car.vel[2]);
    if (car.collideWalls(DT)) hits++;
    drop = Math.max(drop, before - Math.hypot(car.vel[0], car.vel[2]));
    spin = Math.max(spin, Math.abs(car.angVel[1]));
    vy = Math.max(vy, car.vel[1]);
    reach = Math.max(reach, sgn * car.d);
  }
  assert.ok(hits > 0, 'it touched the bank');
  assert.ok(drop < 2, `no contact takes more than a scrape (${drop.toFixed(1)} m/s in one step)`);
  assert.ok(car.speed > 30, `still moving after 0.6 s (${car.speed.toFixed(1)} m/s)`);
  assert.ok(spin < 2, `not spun (yaw rate up to ${spin.toFixed(1)} rad/s)`);
  assert.ok(vy < 1, `not launched (vertical speed up to ${vy.toFixed(1)} m/s)`);
  assert.ok(reach < edge - 0.7, `kept off the bank (${reach.toFixed(2)} m, its face at ${edge.toFixed(2)})`);
});

// A barrier step: the run before ends at the station before, the next starts here, more than 3 m further in or
// out. The widest on a straight with both runs level for 6 stations: [side, station], or null.
function widestStep() {
  let best = null, jump = 3;
  for (const sd of [0, 1]) {
    const Wd = track.wall[sd], L = track.barLink[sd];
    for (let i = 20; i < n - 20; i++) {
      if (!track.barStep[sd][i] || Math.abs(Wd[i] - Wd[i - 1]) <= jump) continue;
      let level = true;
      for (let j = 0; j < 6 && level; j++) {
        level = L[i + j] && L[i - 2 - j] && Math.abs(Wd[i + j] - Wd[i]) < 1 && Math.abs(Wd[i - 1 - j] - Wd[i - 1]) < 1
          && Math.abs(track.curv[i + j]) < 0.01 && Math.abs(track.curv[i - 1 - j]) < 0.01;
      }
      if (level) { best = [sd, i]; jump = Math.abs(Wd[i] - Wd[i - 1]); }
    }
  }
  return best;
}

test('no barrier stands across a step: the gap between the two runs is open, as drawn', () => {
  const found = widestStep();
  assert.ok(found, 'a barrier step to test');
  const [sd, i] = found, Wd = track.wall[sd], sgn = sd === 0 ? 1 : -1;
  assert.equal(track.barLink[sd][i - 1], 0, 'nothing is drawn across the step');
  // between the two runs: beyond the nearer, inside the farther, 1.8 m from the nearer one's line
  const near = Math.min(Wd[i - 1], Wd[i]), far = Math.max(Wd[i - 1], Wd[i]), d = near + 1.8;
  // with the stations the car goes from behind the nearer run to inside the farther one (or the reverse), and back
  for (const [from, yaw, dir] of [[i - 7, 0, 1], [i + 6, Math.PI, -1]]) {
    const hits = drive(from, sgn * d, yaw, 15, 1.3);
    assert.equal(hits, 0, `${dir > 0 ? 'with' : 'against'} the stations: nothing in the gap`);
    assert.ok(dir * (car.s / track.ds - i) > 3, `through the gap (station ${(car.s / track.ds).toFixed(1)}, step at ${i})`);
    assert.ok(sgn * car.d > near && sgn * car.d < far, `between the two lines (${(sgn * car.d).toFixed(1)} m)`);
  }
});

test('the two runs at a step still stand: each stops a car from its own side', () => {
  const [sd, i] = widestStep(), Wd = track.wall[sd], sgn = sd === 0 ? 1 : -1;
  // which run is nearer the track, and a station 4 along each from the step
  const nearFirst = Wd[i - 1] < Wd[i], kn = nearFirst ? i - 5 : i + 4, kf = nearFirst ? i + 4 : i - 5;
  // from the track side into the nearer run: stopped at it
  drive(kn, sgn * (Wd[kn] - 3), OUT, 8, 1.5);
  assert.ok(sgn * car.d < Wd[kn], `kept inside the nearer run (${(sgn * car.d).toFixed(2)} m vs ${Wd[kn].toFixed(2)})`);
  // from between the lines out into the farther run: stopped at it
  drive(kf, sgn * (Wd[kf] - 3), OUT, 8, 1.5);
  assert.ok(sgn * car.d < Wd[kf], `kept inside the farther run (${(sgn * car.d).toFixed(2)} m vs ${Wd[kf].toFixed(2)})`);
  // from behind the nearer run toward the track: its back face
  drive(kn, sgn * (Wd[kn] + 3), -OUT, 8, 1.5);
  assert.ok(sgn * car.d > Wd[kn], `kept behind the nearer run (${(sgn * car.d).toFixed(2)} m vs ${Wd[kn].toFixed(2)})`);
});
