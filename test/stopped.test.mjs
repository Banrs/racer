// Rivals and a car that is not moving (src/sim/ai.js, race.js): one off the road is driven past at speed, one on the
// road is gone round on the side with room, a road that is blocked is waited at and then left by the put-back, and a
// car that stays on its grid slot at a standing start does not hold up the cars behind it.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';

await prepareCircuit(circuitById('arvenne'));
const track = getTrack('arvenne');
const DT = 1 / 60;

// A rolling start with nobody at the controls; once the leader is within 300 m of station `at` (and at least a second
// into the race), the last cars in the order are left there at rest, one for each [d, yaw] in `where` (d: metres
// across the road, or 'line' for the racing line, or a function of the car), then `seconds` of racing. Returns, for
// the rivals, the time each got 30 m past station `at` (-1: never), the lowest speed each showed from 200 m before it
// to there, the longest any stood still, and the contacts, the put-backs and the cars left there.
function leftAt(at, where, seconds, { cls = 'lmh', cars = 6, seed = 20261121 } = {}) {
  const race = new Race({ track, carCount: cars, playerSlot: -1, seed, models: Array(cars).fill({ class: cls }) });
  let contacts = 0, putBack = 0, stood = 0;
  for (let f = 0; f < 60 * 60 && race.phase !== 'racing'; f++) { race.step(DT, null); race.clearEvents(); }
  assert.equal(race.phase, 'racing');
  const t0 = race.time;
  const ahead = () => track.wrapS(at - race.cars[race.order[0]].s);     // (how far the leader has to go to it, 0..lap)
  while (race.time - t0 < 1 || ahead() > 300) { race.step(DT, null); race.clearEvents(); }
  const parked = race.order.slice(-where.length).reverse().map((k) => race.cars[k]), rivals = race.cars.filter((c) => !parked.includes(c));
  const past = rivals.map(() => -1), slowest = rivals.map(() => 1e9), rest = rivals.map(() => 0);
  where.forEach(([d, yaw], i) => {
    const c = parked[i];
    race.giveControl(c);
    c.reset(at, d === 'line' ? c.line.offsetAt(at) : typeof d === 'function' ? d(c) : d, 0, yaw);
    c.input.throttle = c.input.brake = c.input.steer = c.input.handbrake = 0;
  });
  const t1 = race.time;
  while (race.time - t1 < seconds) {
    race.step(DT, null);
    for (const e of race.events) { if (e.type === 'collision') contacts++; else if (e.type === 'respawn') putBack++; }
    race.clearEvents();
    rivals.forEach((c, i) => {
      const ds = track.deltaS(c.s, at);
      if (past[i] < 0 && ds < -30) past[i] = race.time - t1;
      if (past[i] < 0 && ds < 200 && c.speed < slowest[i]) slowest[i] = c.speed;
      rest[i] = c.speed < 0.5 ? rest[i] + DT : 0;
      if (rest[i] > stood) stood = rest[i];
    });
  }
  return { past, slowest, stood, contacts, putBack, parked };
}
const unmoved = (c, at) => c.speed < 0.2 && Math.abs(track.deltaS(c.s, at)) < 0.5;
const secs = (r) => r.past.map((t) => t.toFixed(1)).join(' ');

test('a car standing off the road is driven past at speed', () => {
  // (4 m beyond the edge of the road on the side the racing line runs along: the rivals used to stop on the road for it)
  const r = leftAt(260, [[9.6, 0]], 8);
  assert.ok(r.past.every((t) => t > 0), `all past it: ${secs(r)}`);
  assert.ok(Math.min(...r.slowest) > 40, `nobody slows for it: ${r.slowest.map((v) => v.toFixed(0))} m/s`);
  assert.equal(r.contacts, 0);
  assert.equal(r.putBack, 0);
});

test('a car standing on the racing line is gone round, without contact and without a stop', () => {
  const r = leftAt(260, [['line', 0]], 15);
  assert.ok(r.past.every((t) => t > 0), `all past it: ${secs(r)}`);
  assert.ok(r.stood < 0.5, `nobody stops for it: ${r.stood.toFixed(1)} s`);
  assert.ok(Math.min(...r.slowest) > 8, `nor crawls past it: ${r.slowest.map((v) => v.toFixed(0))} m/s`);
  assert.equal(r.contacts, 0);
  assert.equal(r.putBack, 0);
  assert.ok(unmoved(r.parked[0], 260), 'the car left there has not been moved');
});

for (const cls of ['lmh', 'f1']) {
  test(`${cls}: a car at rest where the road narrows just past it is gone round on the side with room`, () => {
    // (1.5 m right of the racing line at 3438 m, which runs 1.1 m from the left edge there; 20 m on, the road is 0.7 m
    // narrower on that side, and going round on the line's side ended in a stop, a contact and three put-backs)
    const r = leftAt(3438, [[(c) => c.line.offsetAt(3438) - 1.5, 0]], 15, { cls, cars: 8, seed: 20261166 });
    assert.ok(r.past.every((t) => t > 0), `all past it: ${secs(r)}`);
    assert.ok(r.stood < 0.5, `nobody stops for it: ${r.stood.toFixed(1)} s`);
    assert.equal(r.contacts, 0);
    assert.equal(r.putBack, 0);
    assert.ok(unmoved(r.parked[0], 3438), 'the car left there has not been moved');
  });
}

test('rivals wait at a road that is blocked, then are put back and drive through as ghosts; none sits there for good', () => {
  // (two cars across the road, side by side: no room for a car on either side or between them)
  const r = leftAt(260, [[2.8, Math.PI / 2], [-2.8, Math.PI / 2]], 24);
  assert.ok(r.past.every((t) => t > 0), `all past it: ${secs(r)}`);
  assert.ok(r.putBack >= r.past.length, `each by a put-back: ${r.putBack}`);
  assert.ok(r.stood > 3 && r.stood < 9, `after a wait: ${r.stood.toFixed(1)} s`);
  for (const c of r.parked) assert.ok(unmoved(c, 260), 'the cars left there have not been moved');
});

for (const cls of ['f1', 'lmh']) {
  test(`${cls}: a car that stays on its grid slot at a standing start is gone round within seconds of the green`, () => {
    const n = 10, slot = 2;
    const race = new Race({ track, carCount: n, playerSlot: slot, start: 'standing', seed: 20261121, models: Array(n).fill({ class: cls }) });
    const idle = race.player, behind = race.cars.filter((c) => c.index > idle.index), past = new Map();
    const hands = { steer: 0, throttle: 0, brake: 0, handbrake: 0 };
    let contacts = 0, putBack = 0, nearest = 1e9;
    for (let f = 0; f < 30 * 60 && race.phase !== 'racing'; f++) { race.step(DT, hands); race.clearEvents(); }
    assert.equal(race.phase, 'racing');
    const s0 = idle.s;
    while (race.time < 8) {
      race.step(DT, hands);
      for (const e of race.events) { if (e.type === 'collision') contacts++; else if (e.type === 'respawn') putBack++; }
      race.clearEvents();
      for (const c of behind) {
        const ds = track.deltaS(c.s, idle.s);
        if (!past.has(c) && ds < -8) past.set(c, race.time);
        // (the room left behind it by a car still in line with it: they used to creep up to 0.3 m and stay there)
        if (ds > 0 && Math.abs(c.d - idle.d) < 1.5) nearest = Math.min(nearest, ds - c.p.halfExtents[2] - idle.p.halfExtents[2]);
      }
    }
    assert.equal(behind.length, n - 1 - slot);
    assert.equal(past.size, behind.length, `past it 8 s after the green: ${past.size} of ${behind.length}`);
    assert.ok(Math.max(...past.values()) < 6, `all within 6 s: ${[...past.values()].map((t) => t.toFixed(1))}`);
    assert.ok(nearest > 1, `none creeps up behind it: ${nearest.toFixed(2)} m`);
    assert.equal(contacts, 0);
    assert.equal(putBack, 0);
    assert.ok(idle.speed < 0.2 && Math.abs(track.deltaS(s0, idle.s)) < 0.5, 'the car on its slot has not been moved');
  });
}
