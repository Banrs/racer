// A finished session on record (src/game/record.js) against results that follow the classification until it is final
// (game.js results): a season's round and the driver's card are entered once, from the final classification, or as
// the results stand when the driver leaves them before that. Without a renderer, on a race set by hand.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';

const store = new Map();
globalThis.window ??= { innerHeight: 900 };
globalThis.window.localStorage = { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, String(v)) };
const { Game } = await import('../src/game/game.js');
const { SessionRecord } = await import('../src/game/record.js');
const { CALENDAR, POINTS, newSeason, saveSeason, loadSeason, nextRound, roundPoints } = await import('../src/game/season.js');
const { loadProfile } = await import('../src/game/profile.js');

await prepareCircuit(circuitById('arvenne'));
const track = getTrack('arvenne'), L = track.length;
const model = (id, cls) => ({ id, class: cls, anchors: {}, dims: { wheelbase: 3.4, height: 1.05, width: 1.9, length: 5.2 }, body: null });
const models = [model('ferrari_499p', 'lmh'), model('redbull_rb17', 'f1')];
const noop = () => {};
const cars = new Proxy({}, { get: (t, k) => (k in t ? t[k] : noop), set: (t, k, v) => { t[k] = v; return true; } });

// The next round of a new season of eight, started as the season page starts it, and its session's record.
function round(seed) {
  store.clear();
  const s = newSeason({ car: 'ferrari_499p', cars: 8, seed });
  saveSeason(s);
  const nr = nextRound(s), g = new Game({ track, cars, models, sampler: { height: () => 0 }, input: null, setEvening: null });
  const opts = { season: { index: nr.index, name: nr.name, rounds: CALENDAR.length }, car: s.car, cars: s.cars, playerSlot: nr.playerSlot, order: nr.order, seed: nr.seed };
  g.start({ ...opts, laps: 2, difficulty: s.difficulty });
  const race = g.race, me = race.player, others = race.cars.filter((c) => c !== me);
  const rec = new SessionRecord({ game: g, opts, circuit: 'arvenne', car: s.car, difficulty: s.difficulty });
  const id = (car) => g.entries[car.index].id;
  const home = (car, t) => { car.lapsDone = race.laps; race._finish(car, t); };
  race.time = 200;
  return { g, race, me, others, rec, id, home };
}
const entered = () => [loadSeason().rounds.length, loadProfile().starts];

test('a season\'s round goes on record once, when its results are final, and a car still out then is not classified', () => {
  const { race, me, others, rec, id, home } = round(3);
  // the leader, the driver and one more are home; five are on their last lap
  home(others[0], 180); home(me, 185); home(others[1], 190);
  others.slice(2).forEach((c, i) => { c.lapsDone = 1; c.raceDist = (1.95 - i * 0.05) * L; });
  let r = rec.results();
  assert.deepEqual([r.final, r.pending, r.place, r.round.index, r.season, r.report], [false, true, 2, 0, undefined, undefined]);
  assert.deepEqual(entered(), [0, 0], 'nothing entered from a provisional classification');
  r = rec.results();
  assert.deepEqual([r.pending, ...entered()], [true, 0, 0], 'nor on a refresh');
  // four more come home; the last is still out when the session closes
  others.slice(2, -1).forEach((c, i) => home(c, 192 + i));
  race.complete = true;
  r = rec.results();
  assert.deepEqual([r.final, !!r.pending], [true, false]);
  assert.deepEqual(entered(), [1, 1]);
  const [kept] = loadSeason().rounds, last = others.at(-1);
  assert.deepEqual(kept.order, r.classification.map((e) => e.id));
  assert.deepEqual([kept.order[0], kept.order[1], kept.order.at(-1)], [id(others[0]), 0, id(last)]);
  assert.deepEqual(kept.nc, [id(last)], 'still running when it was over: not classified');
  assert.deepEqual([r.season.index, r.season.place, r.season.points, r.season.standing], [0, 2, POINTS[1], 2]);
  assert.deepEqual([r.report.place, r.report.mode, r.card.xp > 0], [2, 'season', true]);
  // the same results from then on, whatever happens: nothing is entered twice
  assert.equal(rec.results(), r);
  assert.equal(rec.results(true), r);
  assert.deepEqual(entered(), [1, 1]);
});

test('results left before they are final go on record as they stand: a car still running where its projection puts it', () => {
  const { race, me, others, rec, id, home } = round(4);
  home(others[0], 180); home(me, 186); me.penalty = 20;
  // a rival on its last lap, a few seconds from the line: projected ahead of the driver's penalty
  const near = others[1];
  near.lapsDone = 1; near.raceDist = 2 * L - 60;
  others.slice(2).forEach((c, i) => { c.lapsDone = 1; c.raceDist = (1.6 - i * 0.05) * L; });
  let r = rec.results();
  assert.deepEqual([r.final, r.pending, r.place], [false, true, 3]);
  assert.deepEqual(entered(), [0, 0]);
  r = rec.results(true);                                           // (Next round, Back to title, Race again, the page closing)
  assert.deepEqual(entered(), [1, 1]);
  const [kept] = loadSeason().rounds;
  assert.deepEqual(kept.order.slice(0, 3), [id(others[0]), id(near), 0]);
  assert.deepEqual(kept.nc, [], 'everyone still running is classified: the session was not over');
  assert.deepEqual([r.season.place, r.season.points], [3, POINTS[2]]);
  // nothing more is entered, also once the race behind it ends
  race.complete = true;
  assert.equal(rec.results(), r);
  assert.deepEqual(entered(), [1, 1]);
  // the next round's grid follows the round as entered
  assert.equal(nextRound(loadSeason()).index, 1);
});

test('a session over before anyone took the flag (a Le Mans start\'s jump start) leaves the field where it stands', () => {
  const { race, me, rec } = round(8);
  me.disqualified = true; me.finished = true; me.finishTime = Infinity; me.penalty = 9999;
  race.phase = 'finished';                                         // (no green: the session goes grid -> finished)
  const r = rec.results();
  assert.deepEqual([r.final, r.dsq, !!r.pending], [true, true, false]);
  const [kept] = loadSeason().rounds;
  assert.deepEqual([kept.dsq, kept.nc, kept.order.at(-1)], [[0], [], 0]);
  assert.deepEqual(kept.order.slice(0, 3).map((id) => roundPoints(kept).get(id)), POINTS.slice(0, 3), 'the rivals score as they stood');
});

test('qualifying is final at its flag: the grid it earned goes to the round at once', () => {
  store.clear();
  const s = newSeason({ car: 'redbull_rb17', cars: 8, seed: 6 });
  saveSeason(s);
  const nr = nextRound(s), g = new Game({ track, cars, models, sampler: { height: () => 0 }, input: null, setEvening: null });
  const opts = { season: { index: nr.index, name: nr.name, rounds: CALENDAR.length }, hotlap: true, qualify: { rivals: nr.rivals }, car: s.car, difficulty: s.difficulty, seed: nr.seed, weather: 'clear' };
  g.start({ ...opts, laps: 1 });
  const race = g.race, pl = race.player;
  pl.bestLap = g.quali[2].time - 0.01; pl.lapsDone = 1;
  race._finish(pl, 80);
  race.step(1 / 60, null);
  const rec = new SessionRecord({ game: g, opts, circuit: 'arvenne', car: s.car, difficulty: s.difficulty });
  const r = rec.results();
  assert.deepEqual([r.final, !!r.pending, r.qualifying.place, r.round.index], [true, false, 3, 0]);
  const kept = loadSeason();
  assert.deepEqual([kept.rounds.length, kept.grid.index, kept.grid.order.indexOf(0)], [0, 0, 2]);
  assert.deepEqual([nextRound(kept).qualified, nextRound(kept).playerSlot], [true, 2]);
  assert.equal(loadProfile().trials, 1);
});

test('a network race is never entered, and its results follow the race to the end', () => {
  const { race, me, others, rec, home } = round(5);
  rec.ctx.opts = { net: { role: 'client' } };
  home(others[0], 180); home(me, 185);
  assert.equal(rec.results().pending, undefined);
  race.complete = true;
  const r = rec.results(true);
  assert.deepEqual([r.final, r.season, r.report], [true, undefined, undefined]);
  assert.deepEqual(entered(), [0, 0]);
  assert.notEqual(rec.results(), r, 'not kept: each call reads the race again');
});

test('main.js enters the session from its results, and settles them on the way out', () => {
  // (main.js needs a browser, so read it)
  const main = readFileSync(new URL('../src/main.js', import.meta.url), 'utf8');
  assert.match(main, /app\.session = sessionRecord\(\);\n\s*const r = app\.session\.results\(\);\n\s*ui\.showResults\(r\);/);
  assert.match(main, /ui\.updateResults\(r\)/);
  assert.equal(main.match(/const r = app\.session\.results\(\);/g).length, 2, 'the page and its refreshes read the record, not the game');
  for (const h of ['onStart(o) {', 'onRestart() {', 'onQuit() {']) assert.match(main.slice(main.indexOf(h), main.indexOf('\n  },', main.indexOf(h)) + 1), /settleSession\(\)/, h);
  assert.match(main, /addEventListener\('pagehide', settleSession\)/);
});
