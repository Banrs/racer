// A race against the clock (sim/race.js duration) and a time trial (game/trial.js), without a renderer: the flag falls
// for the leader once the time is up, a lapped car is classified a lap down, and a trial's medals and stored best lap.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';

const store = new Map();
globalThis.window ??= { innerHeight: 900, localStorage: { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, String(v)) } };
const { Game } = await import('../src/game/game.js');
const { MEDAL_PACE, medalFor, loadTrace, saveTrace } = await import('../src/game/trial.js');
const { resultsView } = await import('../src/ui/settings.js');

await prepareCircuit(circuitById('arvenne'));
const track = getTrack('arvenne');
const model = (id, cls) => ({ id, class: cls, anchors: {}, dims: { wheelbase: 3.4, height: 1.05, width: 1.9, length: 5.2 }, body: null });
const models = [model('ferrari_499p', 'lmh'), model('redbull_rb17', 'f1')];
const noop = () => {};
const cars = new Proxy({}, { get: (t, k) => (k in t ? t[k] : noop), set: (t, k, v) => { t[k] = v; return true; } });
const game = () => new Game({ track, cars, models, sampler: { height: () => 0 }, input: null, setEvening: null });
// Runs a game to its end with the AI at the player's wheel (the green hands the car to the player: taken back then).
function drive(g, each) {
  g.inputEnabled = true;
  for (let i = 0; i < 60 * 400 && g.state !== 'finished'; i++) {
    if (g.race.phase === 'racing' && !g.race.player.aiActive) g.race.takeOver(g.race.player);
    g.update(1 / 60, null);
    each?.(i);
  }
  assert.equal(g.state, 'finished');
}

test('a timed race: time up, the leader takes the flag at the line, a lapped car is classified a lap down', () => {
  // five cars; the last is a driver elsewhere who does not move until the AI takes the car over, 80 s in
  const race = new Race({ track, carCount: 5, models: Array(5).fill({ class: 'lmh' }), role: 'host', playerSlot: -1, humanSlots: [4], duration: 100, seed: 11 });
  assert.equal(race.duration, 100);
  assert.equal(race.laps, Math.ceil(100 * 95 / track.length) + 1, 'more laps than the time allows, until the flag');
  const seen = [];
  let taken = false;
  for (let i = 0; i < 60 * 400 && !race.complete; i++) {
    if (!taken && race.phase === 'racing' && race.time > 80) { race.takeOver(race.cars[4]); taken = true; }
    race.step(1 / 60, null);
    for (const e of race.events) if (e.type === 'timeUp' || e.type === 'flag' || e.type === 'finish') seen.push({ ...e, at: race.time });
    race.clearEvents();
    if (race.time < 100) assert.equal(race.flagged, false);
  }
  assert.ok(race.complete, 'every car finishes');
  const of = (type) => seen.filter((e) => e.type === type);
  assert.equal(of('timeUp').length, 1);
  assert.ok(Math.abs(of('timeUp')[0].at - 100) < 0.05, 'time up at ' + of('timeUp')[0].at);
  assert.equal(seen[0].type, 'timeUp', 'nobody finishes before the time is up');
  const [flag] = of('flag');
  assert.equal(of('flag').length, 1);
  assert.ok(flag.at > 100);
  assert.deepEqual([race.flagged, race.laps, flag.laps], [true, 2, 2]);
  const cls = race.getClassification();
  assert.deepEqual(cls.map((r) => r.place), [1, 2, 3, 4, 5]);
  assert.equal(cls[0].car, flag.car, 'the car the flag fell for wins');
  assert.deepEqual(cls.map((r) => [r.laps, r.lapsDown, r.finished]), [...Array(4).fill([2, 0, true]), [1, 1, true]]);
  assert.equal(cls[4].car, 4);
  assert.deepEqual(of('finish').map((e) => e.car), cls.map((r) => r.car), 'each car finishes the next time it crosses the line');
  for (let i = 1; i < 4; i++) assert.ok(cls[i].time > cls[i - 1].time && cls[i].gap > cls[i - 1].gap);
  assert.deepEqual(race.cars.map((c) => c.place), [...Array(5).keys()].map((k) => cls.findIndex((r) => r.car === k) + 1));
});

test('a timed race while cars are still coming home: the flag\'s laps first, then the time with its penalty', () => {
  const race = new Race({ track, carCount: 4, models: Array(4).fill({ class: 'lmh' }), playerSlot: -1, duration: 100, flyingStart: { distance: 400 }, seed: 3 });
  const L = track.length, [a, b, c, d] = race.cars;
  assert.equal(race.phase, 'racing');
  // the time is up and the leader has the flag after two laps, with 10 s to add; then a car a lap down takes it
  race.time = 130; race.flagged = true; race.laps = 2;
  a.lapsDone = 2; race._finish(a, 125); a.penalty = 10;
  d.lapsDone = 1; race._finish(d, 128);
  b.lapsDone = 1; b.raceDist = 2 * L - 100;          // on the leader's lap, about a second from the line: ahead of a's 135 s
  c.lapsDone = 0; c.raceDist = 0.9 * L;              // a lap down and still out
  let rows = race.getClassification();
  assert.deepEqual(rows.map((r) => r.car), [1, 0, 3, 2]);
  assert.deepEqual(rows.map((r) => [r.flagLaps, r.lapsDown, r.provisional]), [[2, 0, true], [2, 0, false], [1, 1, false], [1, 1, true]]);
  assert.ok(rows[0].time > race.time && rows[0].time < 135, 'a running car finishes the lap it is on: ' + rows[0].time);
  assert.deepEqual([rows[1].time, rows[2].time], [135, 128]);
  assert.ok(rows[3].time > 128, 'still out: behind the car that took the flag on the same laps');
  // the session is over: who never reached the line again keeps the laps it did
  race.complete = true;
  rows = race.getClassification();
  assert.deepEqual(rows.map((r) => r.car), [0, 3, 1, 2]);
  assert.deepEqual(rows.map((r) => [r.flagLaps, r.lapsDown]), [[2, 0], [1, 1], [1, 1], [0, 2]]);
});

test('a timed race\'s results page: running cars on their last lap, a lapped car a lap down, until it is final', () => {
  const g = game();
  g.start({ car: 'ferrari_499p', cars: 4, playerSlot: 0, duration: 100, seed: 7 });
  const race = g.race, L = track.length, [me, b, c, d] = race.cars;
  race.time = 130; race.flagged = true; race.laps = 2;
  me.lapsDone = 2; race._finish(me, 125); me.penalty = 10;
  d.lapsDone = 1; race._finish(d, 128);
  b.lapsDone = 1; b.raceDist = 2 * L - 100;
  c.lapsDone = 0; c.raceDist = 0.9 * L;
  const view = () => { const r = g.results(); return [r, resultsView(r, 3.6, 'KM/H')]; };
  let [r, v] = view();
  assert.deepEqual([r.final, r.flagged, r.place, r.totalTime, v.head], [false, true, 2, 135, 'Podium finish']);
  assert.deepEqual(v.rows.map((e) => [e.code, e.time, e.cls.includes('prov')]), [[g.entries[1].code, 'Final lap', true], [g.entries[0].code, '2:15.000', false],
    [g.entries[3].code, '+1 lap', false], [g.entries[2].code, 'Final lap', true]]);
  race.complete = true;
  [r, v] = view();
  assert.deepEqual([r.final, r.place], [true, 1]);
  assert.deepEqual(v.rows.map((e) => e.time), ['2:15.000', '+1 lap', '1/2 laps', '0/2 laps']);
});

test('a race by laps has no clock: no time-up, no flag, the laps it was given', () => {
  const race = new Race({ track, carCount: 2, models: Array(2).fill({ class: 'lmh' }), playerSlot: -1, laps: 1 });
  assert.deepEqual([race.duration, race.laps, race.flagged], [0, 1, false]);
  const types = new Set();
  for (let i = 0; i < 60 * 200 && !race.complete; i++) { race.step(1 / 60, null); for (const e of race.events) types.add(e.type); race.clearEvents(); }
  assert.ok(race.complete);
  assert.ok(!types.has('timeUp') && !types.has('flag'));
  assert.deepEqual(race.getClassification().map((r) => r.lapsDown), [0, 0]);
});

test('a season round through the game: the grid as given, the time left on the HUD, the drive in numbers', () => {
  const g = game();
  g.start({ car: 'ferrari_499p', cars: 4, playerSlot: 2, order: [3, 1, 0, 2], duration: 90, seed: 7 });
  assert.deepEqual(g.entries.map((e) => e.id), [3, 1, 0, 2], 'the season\'s grid, not the seed\'s');
  assert.deepEqual([g.race.playerIndex, g.entries[2].isPlayer, g.race.duration, g.medals], [2, true, 90, null]);
  assert.equal(g.snapshot().timeLeft, 90, 'the whole time before the green');
  let last = 90, zeroAt = 0;
  drive(g, (i) => {
    if (i % 60) return;
    const s = g.snapshot();
    assert.ok(s.timeLeft <= last && s.timeLeft >= 0, 'the time left only runs down');
    if (s.timeLeft === 0 && !zeroAt) zeroAt = g.race.time;
    if (!s.flagged && s.timeLeft > 0) assert.ok(g.race.time < 90);
    last = s.timeLeft;
  });
  assert.ok(zeroAt >= 90 && zeroAt < 91.5);
  const r = g.results();
  assert.equal(r.trial, null);
  assert.deepEqual(r.classification.map((c) => c.id).sort(), [0, 1, 2, 3]);
  assert.deepEqual(r.classification.map((c) => c.lapsDown), [0, 0, 0, 0]);
  const me = r.classification.find((c) => c.isPlayer);
  assert.deepEqual([me.id, me.place], [0, r.place]);
  assert.equal(r.drive.grid, 3);
  assert.deepEqual([r.drive.laps, r.drive.lapTimes.length, r.laps], [2, 2, 2]);
  assert.ok(Math.abs(r.drive.distance - 2 * track.length) < 400 && r.drive.time > 90, JSON.stringify(r.drive));
  assert.ok(r.drive.putBacks === 0 && r.drive.penalty === 0 && r.drive.contacts >= 0 && r.drive.overtakes >= 0);
  // a grid of another size is not this race's: the seed deals it
  g.start({ car: 'ferrari_499p', cars: 4, playerSlot: 2, order: [1, 0], laps: 1, seed: 7 });
  assert.deepEqual(g.entries.map((e) => e.id).sort(), [0, 1, 2, 3]);
  assert.equal(g.snapshot().timeLeft, -1);
});

test('a time trial: four medals from the rivals\' own pace, and a best lap that is kept', () => {
  const g = game();
  g.start({ hotlap: true, car: 'redbull_rb17', laps: 1 });
  const medals = g.medals, marks = g.bestTrace.length;
  assert.equal(medals.length, MEDAL_PACE.length);
  for (let i = 1; i < 4; i++) assert.ok(medals[i] < medals[i - 1], 'each medal quicker than the last: ' + medals);
  assert.ok(medals[0] < 90 && medals[3] > 55, 'laps a car can drive here: ' + medals);
  assert.deepEqual([g.bestLap, g.newBest, g.hasBest], [0, false, false]);
  drive(g);
  const r = g.results(), lap = r.bestLap;
  assert.ok(lap > medals[3] && lap < medals[0] * 1.05, 'the AI\'s own lap is among the medals: ' + lap);
  assert.deepEqual(r.trial, { medals, medal: medalFor(lap, medals), best: lap, newBest: true, flashbacks: 0 });
  assert.deepEqual([r.cars, r.drive.laps, r.drive.lapTimes], [1, 1, [lap]]);
  assert.ok(g.bestTrace[marks - 2] > lap * 0.95 && g.bestTrace[1] > 0, 'the lap\'s trace: the time at each mark');
  // kept between sessions with its trace, and given back to the next trial there in that car
  assert.equal(loadTrace('arvenne', 'redbull_rb17'), null);
  saveTrace('arvenne', 'redbull_rb17', lap, g.bestTrace);
  const kept = loadTrace('arvenne', 'redbull_rb17');
  assert.equal(kept.lap, lap);
  assert.equal(kept.marks.length, marks);
  assert.ok(Math.abs(kept.marks[marks - 2] - g.bestTrace[marks - 2]) < 1e-3);
  assert.equal(loadTrace('arvenne', 'ferrari_499p'), null);
  // a best that this lap will not beat stands: the delta runs against it from the first metre
  g.start({ hotlap: true, car: 'redbull_rb17', laps: 1, best: { lap: lap - 5, marks: kept.marks } });
  assert.deepEqual([g.bestLap, g.hasBest, g.newBest], [lap - 5, true, false]);
  drive(g);
  const again = g.results().trial;
  assert.deepEqual([again.best, again.newBest], [lap - 5, false]);
  assert.ok(Math.abs(g.bestTrace[marks - 2] - kept.marks[marks - 2]) < 1e-6, 'and so does its trace');
  // a trace from a circuit of another length is not this lap's; a race takes none
  g.start({ hotlap: true, car: 'redbull_rb17', laps: 1, best: { lap: 50, marks: new Float32Array(marks + 3) } });
  assert.deepEqual([g.bestLap, g.hasBest], [0, false]);
  g.start({ car: 'redbull_rb17', cars: 2, laps: 1, best: kept });
  assert.deepEqual([g.bestLap, g.hasBest, g.medals], [0, false, null]);
});

test('a medal is earned at its time or better, the best one a lap reaches', () => {
  const times = [72, 68, 66, 65];
  assert.deepEqual([80, 72.001, 72, 70, 68, 66.5, 66, 65.2, 65, 60].map((lap) => medalFor(lap, times)), [-1, -1, 0, 0, 1, 1, 2, 2, 3, 3]);
  assert.equal(medalFor(0, times), -1, 'no lap, no medal');
});
