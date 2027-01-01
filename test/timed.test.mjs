// A race against the clock (sim/race.js duration) and a time trial (game/trial.js), without a renderer: the flag falls
// for the leader once the time is up, a lapped car is classified a lap down, and a trial's medals and stored best lap.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CAR_FERRARI_499P } from '../src/world/cars/ferrari_499p.js';
import { Race } from '../src/sim/race.js';
import { course, gamesOn } from './helpers.mjs';

const store = new Map();
globalThis.window ??= { localStorage: { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, String(v)) } };
const { MEDAL_PACE, medalFor, loadTrace, saveTrace } = await import('../src/game/trial.js');
const { resultsView } = await import('../src/ui/settings.js');

const track = await course('arvenne');
const game = await gamesOn(track);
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
  // five cars; the last is a driver elsewhere who does not move until the AI takes the car over, 90 s in (too late to be
  // home before the leader's flag)
  const race = new Race({ track, carCount: 5, models: Array(5).fill({ class: 'lmh' }), role: 'host', playerSlot: -1, humanSlots: [4], duration: 100, seed: 11 });
  assert.equal(race.duration, 100);
  assert.equal(race.laps, Math.ceil(100 * 95 / track.length) + 1, 'more laps than the time allows, until the flag');
  const seen = [];
  let taken = false;
  for (let i = 0; i < 60 * 400 && !race.complete; i++) {
    if (!taken && race.phase === 'racing' && race.time > 90) { race.takeOver(race.cars[4]); taken = true; }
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
  // (the lapped car crosses it whenever its own lap ends, before or after the last of the leader's lap)
  const home = of('finish').map((e) => e.car);
  assert.deepEqual([...home].sort(), [0, 1, 2, 3, 4], 'each car finishes the next time it crosses the line, once');
  assert.deepEqual(home.filter((c) => c !== 4), cls.slice(0, 4).map((r) => r.car), 'those on the leader\'s lap in the order they place');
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

test('a season round through the game: the grid as given, the time left on the HUD, the drive in numbers', () => {
  const g = game();
  g.start({ car: 'ferrari_499p', cars: 4, playerSlot: 2, order: [3, 1, 0, 2], duration: 60, seed: 7 });
  assert.deepEqual(g.entries.map((e) => e.id), [3, 1, 0, 2], 'the season\'s grid, not the seed\'s');
  assert.deepEqual([g.race.playerIndex, g.entries[2].isPlayer, g.race.duration, g.medals], [2, true, 60, null]);
  assert.equal(g.snapshot().timeLeft, 60, 'the whole time before the green');
  let last = 60, zeroAt = 0;
  drive(g, (i) => {
    if (i % 60) return;
    const s = g.snapshot();
    assert.ok(s.timeLeft <= last && s.timeLeft >= 0, 'the time left only runs down');
    if (s.timeLeft === 0 && !zeroAt) zeroAt = g.race.time;
    if (!s.flagged && s.timeLeft > 0) assert.ok(g.race.time < 60);
    last = s.timeLeft;
  });
  assert.ok(zeroAt >= 60 && zeroAt < 61.5);
  const r = g.results();
  assert.equal(r.trial, null);
  assert.deepEqual(r.classification.map((c) => c.id).sort(), [0, 1, 2, 3]);
  assert.deepEqual(r.classification.map((c) => c.lapsDown), [0, 0, 0, 0]);
  const me = r.classification.find((c) => c.isPlayer);
  assert.deepEqual([me.id, me.place], [0, r.place]);
  assert.equal(r.drive.grid, 3);
  assert.deepEqual([r.drive.laps, r.drive.lapTimes.length, r.laps], [1, 1, 1]);
  assert.ok(Math.abs(r.drive.distance - track.length) < 400 && r.drive.time > 60, JSON.stringify(r.drive));
  assert.ok(r.drive.putBacks === 0 && r.drive.penalty === 0);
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
  assert.ok(Math.abs(g.bestTrace[marks - 2] - kept.marks[marks - 2]) < 1e-4, 'and so does its trace');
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

test('the helmet and cockpit use the same physics samples across steady and irregular display rates', async () => {
  const create = await gamesOn(track, [CAR_FERRARI_499P]);
  const runs = [[1, 1], [1, 1, 1, 1, 1], Array(12).fill(1), [3, 1, 2, 5, 1]].map(parts => {
    const g = create();
    g.start({ hotlap: true, car: CAR_FERRARI_499P.id });
    g.camera.mode = 4;
    g.update(0.001, null);
    return { g, frames: parts.map(k => k / (12 * parts.reduce((a, b) => a + b))) };
  });
  for (let i = 0; i < 96; i++) {
    let ref;
    for (const { g, frames } of runs) {
      if (i === 51) g.respawn();
      for (const dt of frames) g.update(dt, { throttle: 0.65, steer: 0.03 * Math.sin(i * 0.15), brake: i % 30 < 5 ? 0.9 : 0 });
      const pose = [g.race.tick, ...g.heads[0].pose, ...g.camera.eye, ...g.camera.world];
      ref ??= pose;
      assert.ok(pose.every((x, k) => Math.abs(x - ref[k]) < 1e-8), `frame ${i} at ${frames.length * 12} Hz`);
    }
  }
});

test('flashback resumes at the displayed instant between uneven frames with gear, head and assist state intact', () => {
  const g = game(), ref = game();
  for (const a of [g, ref]) a.start({ hotlap: true, car: 'redbull_rb17', laps: 2, weather: 'drying', assists: { autoGears: false } });
  const frame = i => [0.011, 0.017, 0.008, 0.035, 0.012, 0.023, 0.011, 0.010, 0.031, 0.005][i % 10];
  const input = i => ({ throttle: 0.52, brake: 0, steer: 0.02 * Math.cos(i / 24), shiftUp: i % 40 < 2, boostHit: i === 35 || i === 118 });
  const state = a => {
    const c = a.player;
    return [a.race.tick, ...c.pos, ...c.vel, ...c.quat, c.gear, c.shiftTimer, c.boostEnergy, c.steer, c.raceDist,
      ...c.wheels.flatMap(w => [w.comp, w.defl, w.omega, w.spin]), ...a.trace, ...a.sectorTime, a.overtakeOn, a.race._prevUp];
  };
  const car = g.player, wheel = car.wheels[0], pose = car.pos, trace = g.trace, aids = car.assists;
  for (let i = 0; i < 80; ++i) {
    ref.update(frame(i), input(i));
    g.update(frame(i), input(i));
  }
  const part = 0.0035;
  ref.update(part, input(80));
  let back = -part;
  for (let i = 80; i < 181; ++i) {
    if (i === 88) g.race.setAssists({ abs: 0 });
    g.update(frame(i), input(i));
    back += frame(i);
  }
  for (let i = 0; back > 1e-9; ++i) {
    const dt = Math.min(frame(i), back / 3);
    g.update(dt, { rewind: true });
    assert.deepEqual(g.events.map(e => e.type), i ? [] : ['flashback']);
    back -= 3 * dt;
  }
  assert.deepEqual(state(g), state(ref));
  assert.ok(Math.abs(g.race.alpha - ref.race.alpha) < 1e-9);
  assert.deepEqual(g.rs[0].pos, ref.rs[0].pos);
  assert.ok(g.heads[0].pose.every((x, k) => Math.abs(x - ref.heads[0].pose[k]) < 1e-9));
  assert.ok(g.player === car && car.wheels[0] === wheel && car.pos === pose && g.trace === trace && car.assists === aids);
  assert.equal(aids.abs, 0, 'the setting stays as the player left it');
  ref.race.setAssists({ abs: 0 });
  for (const a of [g, ref]) a.update(1 / 144, input(81));
  assert.deepEqual(state(g), state(ref));
  // A second rewind follows the new branch, including its first partial step.
  const branch = state(g);
  g.update(0.06, { brake: 1 });
  g.update(0.02, { rewind: true });
  assert.equal(g.flashback.used, 2);
  assert.deepEqual(state(g), branch);
});

test('a held flashback crosses a reset and stops at the beginning or the 15 second history limit', () => {
  const g = game();
  g.start({ hotlap: true, car: 'ferrari_499p' });
  const start = [...g.player.pos];
  for (let i = 0; i < 90; ++i) g.update(1 / 60, { throttle: 0.3 });
  g.respawn();
  g.update(1 / 60, { throttle: 0.1 });
  assert.equal(g.player.respawns, 1);
  let cuts = 0;
  g.cars.resetMotion = g.people.resetMotion = () => ++cuts;
  g.update(1 / 60, { rewind: true });
  assert.equal(g.player.respawns, 0);
  assert.ok(g.camera.cut, 'crossing the reset in reverse cuts back to the old pose');
  for (let i = 1; i < 90; ++i) g.update(1 / 60, { rewind: true });
  assert.equal(cuts, 2, 'one cut each for the car and driver');
  assert.equal(g.race.tick, 0);
  assert.equal(g.flashback.used, 1);
  assert.deepEqual([...g.player.pos], start);
  g.update(1 / 60, { throttle: 0.4 });
  const elapsed = () => g.race.time + g.race.acc;
  assert.ok(Math.abs(elapsed() - 1 / 60) < 1e-9);
  for (let i = 0; i < 193; i++) g.update(0.091, { brake: 1 });
  const end = elapsed();
  for (let i = 0; i < 56; i++) g.update(0.1, { rewind: true });
  assert.ok(Math.abs(end - elapsed() - 15) < 1e-8);
  assert.equal(g.flashback.used, 2);
});
