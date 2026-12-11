// Race control: the jump-start penalty, the order of the classification, and how long the session stays open.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';

await prepareCircuit(circuitById('arvenne'));
const track = getTrack('arvenne');
const DT = 1 / 60;

// A standing start with the player on the grid, throttle held; the clutch goes at `release` seconds into the lights
// (null: at the green). Returns the jumpStart event, the time from the car's first movement to the green, and the car.
function gridStart(release) {
  const race = new Race({ track, carCount: 4, playerSlot: 1, models: Array(4).fill({ class: 'f1' }) }), pl = race.player;
  let ev = null, headStart = 0, moved = false;
  for (let f = 0; f < 12 * 60 && race.phase === 'grid'; f++) {
    const shiftUp = release !== null && race._gridElapsed >= release;
    const toGreen = race._lightsOut - race._gridElapsed;
    race.step(DT, { steer: 0, throttle: 1, brake: 0, shiftUp });
    if (!moved && pl.speed > 0.05) { moved = true; headStart = toGreen; }
    ev = race.events.find((e) => e.type === 'jumpStart') || ev;
    race.clearEvents();
  }
  assert.equal(race.phase, 'racing');
  return { ev, headStart, pl };
}

test('a jump start costs its head start and 5 s more, so leaving early never pays', () => {
  const clean = gridStart(null);
  assert.equal(clean.ev, null);
  assert.equal(clean.pl.penalty, 0);
  const early = gridStart(0.5), late = gridStart(4);
  for (const { ev, headStart, pl } of [early, late]) {
    assert.ok(ev && !ev.dsq, 'the jump start is called');
    assert.ok(headStart > 0.5, `left ${headStart.toFixed(2)} s before the green`);
    assert.ok(Math.abs(ev.penalty - (5 + headStart)) < 0.05, `penalty ${ev.penalty} s for a head start of ${headStart.toFixed(2)} s`);
    assert.equal(pl.penalty, ev.penalty, 'the event carries the whole penalty');
  }
  assert.ok(early.ev.penalty > late.ev.penalty + 3, 'the earlier the car leaves, the more it costs');
});

// A one-lap race already under way (flying start), for a classification written by hand.
const underway = (n, playerSlot = -1) => new Race({ track, carCount: n, playerSlot, laps: 1, models: Array(n).fill({ class: 'lmh' }), flyingStart: { distance: 400 } });

test('the classification orders by time with the penalty, finished or not; who did not finish comes after', () => {
  const race = underway(4, 0), L = track.length, [a, b, c, d] = race.cars;
  assert.equal(race.phase, 'racing');
  race.time = 100;
  race._finish(a, 99); a.penalty = 5;        // first home, 5 s to add
  b.raceDist = L - 120;                        // 2.4 s from the line at its average speed: ahead of a's 104 s
  c.raceDist = L - 400;                        // 8.3 s from it: behind
  d.raceDist = L - 60; d.disqualified = true;
  let rows = race.getClassification();
  assert.deepEqual(rows.map((r) => r.car), [1, 0, 2, 3]);
  assert.deepEqual(rows.map((r) => r.place), [1, 2, 3, 4]);
  assert.deepEqual(rows.map((r) => r.finished), [false, true, false, false]);
  assert.deepEqual(rows.map((r) => r.provisional), [true, false, true, true]);
  assert.equal(rows[1].time, 104);
  assert.ok(rows[0].time >= race.time && rows[0].time < 104, `a running car's time is a projection from now (${rows[0].time.toFixed(2)})`);
  assert.ok(rows[2].time > 104);
  assert.ok(rows[3].dsq && rows[3].time === Infinity && rows[3].gap === Infinity, 'disqualified: last');
  assert.ok(rows.slice(0, 3).every((r, i) => (i === 0 ? r.gap === 0 : r.gap > 0)), 'gaps to the first row');
  // the session is over: only the finisher went the distance
  race.complete = true;
  rows = race.getClassification();
  assert.deepEqual(rows.map((r) => r.car), [0, 1, 2, 3]);
});

test('the session stays open for the larger of 120 s and 1.6 of the winner\'s best lap', () => {
  const open = (bestLap, after) => {
    const race = underway(2), [a] = race.cars;
    a.bestLap = bestLap;
    race._finish(a, 400);
    race.time = 400 + after;
    race.step(DT, null);
    return !race.complete;
  };
  assert.ok(open(70, 119), 'a short lap: still open at 119 s');
  assert.ok(!open(70, 121), 'and closed after 120 s');
  assert.ok(open(350, 130), 'a 350 s lap: a slower car is not cut off mid-lap');
  assert.ok(open(350, 559));
  assert.ok(!open(350, 561), 'closed after 1.6 laps of the winner');
});
