// The rivals and a car that is not moving: one off the road is driven past, one on the road is gone round, a blocked
// road is waited at and then left by the put-back, and a car that stays on its grid slot does not hold the start up.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';

await prepareCircuit(circuitById('arvenne'));
const track = getTrack('arvenne');
const DT = 1 / 60, CARS = 6, AT = 260;      // the station the cars are left at: on the first straight, a few seconds in

// A rolling start; a second into the race the last cars of the field are left at station AT, nobody at the controls,
// one for each [d, yaw] in `where` (d: metres across the road, or 'line' for the racing line). Then `seconds` of racing.
// Returns, for the rivals, the time each got 30 m past station AT (-1: never), the lowest speed each showed from
// 200 m before it to there, the longest any stood still, and the contacts, the put-backs and the parked cars.
function lapPast(where, seconds) {
  const race = new Race({ track, carCount: CARS, playerSlot: -1, seed: 20261121, models: Array(CARS).fill({ class: 'lmh' }) });
  const parked = [], rivals = race.cars.slice(0, CARS - where.length);
  const past = rivals.map(() => -1), slowest = rivals.map(() => 1e9), rest = rivals.map(() => 0);
  let contacts = 0, putBack = 0, stood = 0;
  for (let f = 0; f < 60 * 60 && race.phase !== 'racing'; f++) { race.step(DT, null); race.clearEvents(); }
  assert.equal(race.phase, 'racing');
  const t0 = race.time;
  while (race.time - t0 < seconds) {
    if (!parked.length && race.time - t0 > 1) {
      where.forEach(([d, yaw], i) => {
        const c = race.cars[CARS - 1 - i];
        race.giveControl(c);
        c.reset(AT, d === 'line' ? c.line.offsetAt(AT) : d, 0, yaw);
        c.input.throttle = c.input.brake = c.input.steer = c.input.handbrake = 0;
        parked.push(c);
      });
    }
    race.step(DT, null);
    for (const e of race.events) { if (e.type === 'collision') contacts++; else if (e.type === 'respawn') putBack++; }
    race.clearEvents();
    rivals.forEach((c, i) => {
      const ds = track.deltaS(c.s, AT);
      if (past[i] < 0 && ds < -30) past[i] = race.time - t0;
      if (past[i] < 0 && ds < 200 && c.speed < slowest[i]) slowest[i] = c.speed;
      rest[i] = c.speed < 0.5 ? rest[i] + DT : 0;
      if (rest[i] > stood) stood = rest[i];
    });
  }
  return { past, slowest, stood, contacts, putBack, parked };
}

test('a car standing off the road is driven past at speed', () => {
  // (4 m beyond the edge of the road on the side the racing line runs along)
  const r = lapPast([[9.6, 0]], 9);
  assert.ok(r.past.every((t) => t > 0 && t < 8), `all past it: ${r.past.map((t) => t.toFixed(1))}`);
  assert.ok(Math.min(...r.slowest) > 40, `nobody slows for it: ${r.slowest.map((v) => v.toFixed(0))} m/s`);
  assert.equal(r.contacts, 0);
  assert.equal(r.putBack, 0);
});

test('a car standing on the racing line is gone round, without contact and without a stop', () => {
  const r = lapPast([['line', 0]], 15);
  assert.ok(r.past.every((t) => t > 0), `all past it: ${r.past.map((t) => t.toFixed(1))}`);
  assert.ok(r.stood < 0.5, `nobody stops for it: ${r.stood.toFixed(1)} s`);
  assert.equal(r.contacts, 0);
  assert.equal(r.putBack, 0);
  assert.ok(r.parked[0].speed < 0.2 && Math.abs(track.deltaS(r.parked[0].s, AT)) < 0.5, 'the car left there has not been moved');
});

test('rivals wait at a road that is blocked, then are put back beyond it; none sits there for good', () => {
  // (two cars across the road, side by side: no room for a car on either side or between them)
  const r = lapPast([[2.8, Math.PI / 2], [-2.8, Math.PI / 2]], 24);
  assert.ok(r.past.every((t) => t > 0), `all past it: ${r.past.map((t) => t.toFixed(1))}`);
  assert.ok(r.putBack >= r.past.length, `each by a put-back: ${r.putBack}`);
  assert.ok(r.stood > 3 && r.stood < 9, `after a wait: ${r.stood.toFixed(1)} s`);
  for (const c of r.parked) assert.ok(c.speed < 0.2 && Math.abs(track.deltaS(c.s, AT)) < 0.5, 'the cars left there have not been moved');
});

for (const cls of ['f1', 'lmh']) {
  test(`${cls}: a car that stays on its grid slot at a standing start is gone round within seconds of the green`, () => {
    const n = 10, slot = 2;
    const race = new Race({ track, carCount: n, playerSlot: slot, start: 'standing', seed: 20261121, models: Array(n).fill({ class: cls }) });
    const idle = race.player, behind = race.cars.filter((c) => c.index > idle.index), past = new Map();
    const hands = { steer: 0, throttle: 0, brake: 0, handbrake: 0 };
    let contacts = 0, putBack = 0;
    for (let f = 0; f < 30 * 60 && race.phase !== 'racing'; f++) { race.step(DT, hands); race.clearEvents(); }
    assert.equal(race.phase, 'racing');
    const s0 = idle.s;
    while (race.time < 8) {
      race.step(DT, hands);
      for (const e of race.events) { if (e.type === 'collision') contacts++; else if (e.type === 'respawn') putBack++; }
      race.clearEvents();
      for (const c of behind) if (!past.has(c) && track.deltaS(c.s, idle.s) < -8) past.set(c, race.time);
    }
    assert.equal(behind.length, n - 1 - slot);
    assert.equal(past.size, behind.length, `past it 8 s after the green: ${past.size} of ${behind.length}`);
    assert.equal(contacts, 0);
    assert.equal(putBack, 0);
    assert.ok(idle.speed < 0.2 && Math.abs(track.deltaS(s0, idle.s)) < 0.5, 'the car on its slot has not been moved');
  });
}
