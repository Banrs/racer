// The career's rules without a browser: storage (src/core/store.js), the driver's card (src/game/profile.js), the
// season (src/game/season.js), the race engineer (src/game/engineer.js), the Race length setting, and the career's
// menu pages and results (src/ui/career.js) on a few lines of stand-in DOM.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { loadJSON, saveJSON } from '../src/core/store.js';

// ---- storage: first with none at all (no window), then a small in-memory one for everything after
test('storage: without any, what was saved is still read back for the session', () => {
  const browser = globalThis.window;
  delete globalThis.window;
  try {
    assert.equal(loadJSON('alpenglow.test.none'), null);
    assert.deepEqual(loadJSON('alpenglow.test.none', { a: 1 }), { a: 1 });
    assert.equal(saveJSON('alpenglow.test.kept', { laps: 3 }), false, 'not stored');
    assert.deepEqual(loadJSON('alpenglow.test.kept'), { laps: 3 });
  } finally { globalThis.window = browser; }
});

const store = new Map();
const useStore = () => { globalThis.window = { localStorage: { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, String(v)) } }; };
test('storage: reads what the browser holds, writes through, and survives what does not parse', () => {
  useStore();
  store.set('alpenglow.test.there', '{"x":2}');
  assert.deepEqual(loadJSON('alpenglow.test.there'), { x: 2 });
  assert.equal(saveJSON('alpenglow.test.new', [1, 2]), true);
  assert.equal(store.get('alpenglow.test.new'), '[1,2]');
  store.set('alpenglow.test.bad', '{not json');
  assert.equal(loadJSON('alpenglow.test.bad', 'fallback'), 'fallback');
});

useStore();
const { GRADES, MEDALS, newProfile, sanitizeProfile, loadProfile, saveProfile, bestOf, gradeOf, consistency, raceReport, applyReport } = await import('../src/game/profile.js');
const { POINTS, LAST_LIGHT, CALENDAR, newSeason, sanitizeSeason, loadSeason, saveSeason, clearSeason, seasonOver, nextRound, setGrid, roundPoints, recordRound, standings, seasonSummary } = await import('../src/game/season.js');
const { Engineer } = await import('../src/game/engineer.js');
const { SETTINGS_SCHEMA, raceLength, lengthText, fmtLap } = await import('../src/ui/settings.js');
const { TIME_OF_DAY } = await import('../src/core/sun.js');
const { circuitById } = await import('../src/world/circuits/index.js');

// ---- the driver's card
const RACE = { mode: 'race', circuit: 'arvenne', car: 'redbull_rb17', place: 2, cars: 20, grid: 10, laps: 3, lapTimes: [75, 70.2, 70.6], bestLap: 70.2, fastest: true, putBacks: 0, penalty: 0, distance: 14000, time: 216, difficulty: 0.62 };

test('a race report pays for the place, the distance, a clean drive and the fastest lap', () => {
  const rep = raceReport(RACE);
  assert.equal(rep.gained, 8);
  assert.equal(rep.clean, true);
  assert.deepEqual(rep.xp, { place: 99, distance: 28, clean: 25, fastest: 15, pole: 0, medal: 0, total: 167 });
  // a race started from a pole the driver qualified for pays for it, and the card counts it
  const pole = raceReport({ ...RACE, grid: 1, pole: true }), card = newProfile();
  assert.deepEqual([pole.pole, pole.xp.pole, pole.xp.total - rep.xp.total], [true, 20, 20]);
  assert.equal(applyReport(card, pole).xp, pole.xp.total);
  assert.deepEqual([card.poles, sanitizeProfile(JSON.parse(JSON.stringify(card))).poles, sanitizeProfile({}).poles], [1, 1, 0]);
  assert.equal(raceReport({ ...RACE, mode: 'trial', pole: true }).pole, false);
  assert.ok(Math.abs(rep.consistency - 0.2) < 1e-9, 'the flying laps\' spread, the lap from the start left out');
  // a harder, fuller field pays more for the same place; a put-back or a penalty is not a clean race
  assert.ok(raceReport({ ...RACE, difficulty: 0.92 }).xp.place > rep.xp.place);
  assert.ok(raceReport({ ...RACE, cars: 6, grid: 5 }).xp.place < rep.xp.place);
  assert.equal(raceReport({ ...RACE, putBacks: 1 }).xp.clean, 0);
  assert.equal(raceReport({ ...RACE, penalty: 5 }).clean, false);
  // last place and a race alone pay nothing for the place; a disqualification pays nothing at all
  assert.equal(raceReport({ ...RACE, place: 20 }).xp.place, 0);
  assert.equal(raceReport({ ...RACE, place: 1, cars: 1, grid: 1 }).xp.place, 0);
  assert.equal(raceReport({ ...RACE, dsq: true }).xp.total, 0);
  assert.equal(consistency([70]), null);
});

test('the card keeps the count, the best laps and a licence that climbs', () => {
  const p = newProfile();
  const got = applyReport(p, raceReport(RACE));
  assert.deepEqual([p.starts, p.wins, p.podiums, p.clean, p.laps, p.distance, p.xp], [1, 0, 1, 1, 3, 14000, 167]);
  assert.deepEqual(got, { xp: 167, grade: gradeOf(167), promoted: false, newBest: true, newMedal: false });
  assert.deepEqual(bestOf(p, 'arvenne', 'redbull_rb17'), { race: 70.2 });
  assert.equal(bestOf(p, 'spa', 'redbull_rb17'), null);
  // a slower lap leaves the best; a win counts; the licence is promoted once the experience is there
  p.xp = GRADES[1][1] - 50;
  const win = applyReport(p, raceReport({ ...RACE, place: 1, bestLap: 71 }));
  assert.equal(win.newBest, false);
  assert.equal(p.wins, 1);
  assert.equal(win.promoted, true);
  assert.equal(win.grade.name, GRADES[1][0]);
  // a disqualified race is a start, and nothing else on the record
  const before = JSON.stringify(p.bests);
  applyReport(p, raceReport({ ...RACE, dsq: true, bestLap: 60 }));
  assert.equal(p.starts, 3);
  assert.equal(JSON.stringify(p.bests), before);
});

test('a time trial pays each medal once, and a rewound lap is not on record', () => {
  const p = newProfile(), medals = [75, 72, 70, 68.5];
  const trial = (bestLap, medal, more) => applyReport(p, raceReport({ mode: 'trial', circuit: 'spa', car: 'redbull_rb17', place: 1, cars: 1, laps: 1, bestLap, medal, medals, distance: 7000, ...more }));
  const first = trial(71, 1);
  assert.equal(first.xp, 14 + MEDALS[0][1] + MEDALS[1][1], 'the distance, Bronze and Silver');
  assert.deepEqual([first.newBest, first.newMedal], [true, true]);
  assert.deepEqual([p.trials, p.starts], [1, 0]);
  assert.equal(trial(71.5, 1).xp, 14, 'the same medal again pays the distance only');
  assert.equal(trial(69, 2).xp, 14 + MEDALS[2][1], 'Gold alone on top');
  assert.deepEqual(bestOf(p, 'spa', 'redbull_rb17'), { trial: 69, medals, medal: 2 });
  const rewound = trial(60, -1, { counted: false });
  assert.deepEqual([rewound.newBest, rewound.newMedal], [false, false]);
  assert.equal(bestOf(p, 'spa', 'redbull_rb17').trial, 69);
});

test('the licence: five grades from the valley to the alpenglow', () => {
  assert.deepEqual(GRADES.map((g) => g[0]), ['Valley', 'Treeline', 'Ridge', 'Summit', 'Alpenglow']);
  assert.deepEqual(gradeOf(0), { index: 0, name: 'Valley', next: 'Treeline', toNext: 400, progress: 0 });
  assert.equal(gradeOf(GRADES[1][1]).name, 'Treeline');
  assert.equal(gradeOf(800).progress, 0.5);
  assert.deepEqual(gradeOf(1e6), { index: 4, name: 'Alpenglow', next: null, toNext: 0, progress: 1 });
});

test('a card read back from storage is whole, whatever storage held', () => {
  assert.deepEqual(sanitizeProfile(null), newProfile());
  assert.deepEqual(sanitizeProfile('nonsense'), newProfile());
  const p = sanitizeProfile({ xp: -5, starts: 'many', wins: 2, bests: { 'spa|redbull_rb17': { trial: 99, medal: 9, medals: [1, 2] }, junk: 7, 'x|y': {} }, seasons: [{ place: 1, points: 120, wins: 4, car: 'redbull_rb17' }, { place: 0 }, null], extra: true });
  assert.deepEqual([p.xp, p.starts, p.wins], [0, 0, 2]);
  assert.deepEqual(p.bests, { 'spa|redbull_rb17': { trial: 99 } });
  assert.deepEqual(p.seasons, [{ place: 1, points: 120, wins: 4, car: 'redbull_rb17', difficulty: 0.62 }]);
  assert.equal('extra' in p, false);
  const mine = newProfile();
  applyReport(mine, raceReport(RACE));
  saveProfile(mine);
  assert.deepEqual(loadProfile(), mine);
});

// ---- the season
const finish = (order, more = {}) => order.map((id, i) => ({ id, place: i + 1, dsq: (more.dsq || []).includes(id), bestLap: more.bestLap?.[id] ?? 80 + i }));

test('the calendar: six rounds on circuits the game has, each later in the day than the last', () => {
  assert.equal(CALENDAR.length, 6);
  const day = Object.keys(TIME_OF_DAY);
  CALENDAR.forEach((r, i) => {
    assert.equal(circuitById(r.circuit).id, r.circuit);
    assert.ok(SETTINGS_SCHEMA.weather.options.some((o) => o[0] === r.weather), r.weather);
    assert.equal(day.indexOf(r.timeOfDay), i, r.name + ': ' + r.timeOfDay);
  });
  assert.deepEqual(CALENDAR.filter((r) => r.duration).map((r) => [r.name, r.duration, r.timeOfDay]), [['Last Light', LAST_LIGHT, 'dusk']]);
});

test('a season\'s grid: the rivals in the order of their pace on the day, the player where they qualified, or last', () => {
  const s = newSeason({ car: 'redbull_rb17', cars: 12, seed: 99 });
  assert.equal(newSeason({ car: 'redbull_rb17', cars: 4 }).cars, 8);
  assert.equal(newSeason({ car: 'redbull_rb17', cars: 99 }).cars, 20);
  const r = nextRound(s);
  // no lap set: the player starts last, behind the rivals in their order
  assert.deepEqual([r.index, r.name, r.circuit, r.playerSlot, r.qualified], [0, 'First Light', 'arvenne', 11, false]);
  assert.deepEqual([...r.rivals].sort((a, b) => a - b), [...Array(11).keys()].map((i) => i + 1));
  assert.deepEqual(r.order, [...r.rivals, 0]);
  assert.deepEqual(nextRound(newSeason({ car: 'redbull_rb17', cars: 12, seed: 99 })), r, 'the same season, the same grid');
  assert.notDeepEqual(nextRound(newSeason({ car: 'redbull_rb17', cars: 12, seed: 100 })).order, r.order);
  // a qualified grid is the round's: a whole field for the round to come, kept with the season, gone once it is raced
  const grid = [r.rivals[0], r.rivals[1], 0, ...r.rivals.slice(2)];
  assert.equal(setGrid(s, grid.slice(1)), false, 'not a whole field');
  assert.equal(setGrid(s, [0, 0, ...grid.slice(2)]), false, 'a driver twice');
  assert.equal(s.grid, undefined);
  assert.equal(setGrid(s, grid), true);
  const q = nextRound(s);
  assert.deepEqual([q.order, q.playerSlot, q.qualified, q.rivals], [grid, 2, true, r.rivals]);
  assert.deepEqual(sanitizeSeason(JSON.parse(JSON.stringify(s))).grid, { index: 0, order: grid });
  assert.equal(sanitizeSeason({ ...s, grid: { index: 1, order: grid } }).grid, undefined, 'a grid for another round is dropped');
  assert.equal(sanitizeSeason({ ...s, grid: { index: 0, order: grid.slice(1) } }).grid, undefined);
  // the player wins from the second row; the next round has no grid until it is qualified for
  const won = [0, ...r.rivals];
  assert.deepEqual(recordRound(s, finish(won)), { index: 0, name: 'First Light', place: 1, points: POINTS[0] + 1, fastest: true, over: false });
  assert.equal(s.grid, undefined);
  const r2 = nextRound(s);
  assert.deepEqual([r2.index, r2.circuit, r2.playerSlot, r2.qualified], [1, 'spa', 11, false]);
  assert.notEqual(r2.seed, r.seed);
  const moved = r2.rivals.reduce((a, id, i) => a + Math.abs(r.rivals.indexOf(id) - i), 0) / 11;
  assert.ok(moved > 0 && moved < 3, 'a little of the day\'s form, not a new order: ' + moved);
});

test('points: the first ten, one more for the fastest lap among them, none for a disqualified car', () => {
  const order = [3, 1, 4, 0, 5, 9, 2, 6, 7, 8, 10, 11];
  const s = newSeason({ car: 'redbull_rb17', cars: 12, seed: 1 });
  // the quickest lap of all was the eleventh classified car's: the point goes to the quickest of the first ten
  const got = recordRound(s, finish(order, { bestLap: { 11: 60, 4: 61 }, dsq: [1] }));
  assert.deepEqual([got.place, got.points, got.fastest], [4, POINTS[2], false], 'third of the classified cars');
  const pts = roundPoints(s.rounds[0]);
  assert.deepEqual(order.map((id) => pts.get(id)), [25, 0, 18 + 1, 15, 12, 10, 8, 6, 4, 2, 1, 0]);
  assert.deepEqual(s.rounds[0], { order, dsq: [1], fl: 4 });
  // the rows may come in any order: the places decide
  const t = newSeason({ car: 'redbull_rb17', cars: 12, seed: 1 });
  recordRound(t, finish(order, { bestLap: { 11: 60, 4: 61 }, dsq: [1] }).reverse());
  assert.deepEqual(t.rounds, s.rounds);
});

test('the tables: points, then countback; the teams the sum of their two cars', () => {
  const s = newSeason({ car: 'redbull_rb17', cars: 8, seed: 5 });
  recordRound(s, finish([0, 1, 2, 3, 4, 5, 6, 7], { bestLap: { 7: 1 } }));       // (the fastest lap to the last car: 25 + 18)
  recordRound(s, finish([1, 0, 2, 3, 4, 5, 6, 7], { bestLap: { 7: 1 } }));
  const st = standings(s);
  const [a, b] = st.drivers;
  assert.deepEqual([a.points, b.points], [43, 43]);
  assert.deepEqual([a.id, a.place, a.wins, a.results], [0, 1, 1, [1, 2]], 'level on points and places: the lower number');
  assert.equal(a.isPlayer, true);
  recordRound(s, finish([2, 1, 0, 3, 4, 5, 6, 7], { bestLap: { 7: 1 } }));
  const after = standings(s);
  assert.deepEqual(after.drivers.slice(0, 3).map((d) => [d.id, d.points]), [[1, 61], [0, 58], [2, 55]]);
  assert.deepEqual(after.teams.map((t) => t.points), [119, 91, 54, 33]);
  assert.equal(after.teams[0].name, 'Alpenglow Works');
  assert.deepEqual(after.teams.map((t) => t.place), [1, 2, 3, 4]);
  // on the same points a win outranks a second and a third, whatever the numbers on the cars
  const tie = newSeason({ car: 'redbull_rb17', cars: 8, seed: 5 });
  tie.rounds.push({ order: [5, 1, 4, 0, 2, 3, 6, 7], dsq: [], fl: -1 }, { order: [1, 4, 2, 3, 6, 5, 0, 7], dsq: [], fl: -1 });
  assert.deepEqual(standings(tie).drivers.slice(0, 3).map((d) => [d.id, d.points, d.wins]), [[1, 43, 1], [5, 33, 1], [4, 33, 0]]);
  // a disqualified car scores nothing and takes no place: the cars behind move up
  tie.rounds.push({ order: [0, 7, 6, 1, 2, 3, 4, 5], dsq: [0], fl: -1 });
  const seven = standings(tie).drivers.find((d) => d.id === 7), me = standings(tie).drivers.find((d) => d.id === 0);
  assert.deepEqual([seven.results, seven.wins, me.results], [[8, 8, 1], 1, [4, 7, 0]]);
});

test('a season runs its six rounds, is kept between sessions, and is refused when damaged', () => {
  clearSeason();
  assert.equal(loadSeason(), null);
  const s = newSeason({ car: 'ferrari_499p', difficulty: 0.78, cars: 10, seed: 42 });
  while (!seasonOver(s)) {
    const r = nextRound(s);
    const got = recordRound(s, finish(r.order));
    saveSeason(s);
    assert.deepEqual(loadSeason(), s);
    assert.equal(got.place, r.playerSlot + 1);
    assert.equal(got.over, s.rounds.length === 6);
  }
  assert.equal(nextRound(s), null);
  assert.equal(recordRound(s, finish([...Array(10).keys()])), null);
  const me = standings(s).drivers.find((d) => d.isPlayer);
  assert.deepEqual(seasonSummary(s), { place: me.place, points: me.points, wins: me.wins, car: 'ferrari_499p', difficulty: 0.78 });
  const copy = () => JSON.parse(JSON.stringify(s));
  assert.deepEqual(sanitizeSeason(copy()), s);
  for (const damage of [(c) => { c.rounds[2].order[0] = c.rounds[2].order[1]; }, (c) => { c.rounds.push(c.rounds[0]); }, (c) => { c.cars = 3; }, (c) => { c.rounds[0].order.pop(); },
    (c) => { c.rounds[1].dsq = [77]; }, (c) => { c.v = 2; }, (c) => { delete c.car; }, (c) => { c.rounds[0].fl = 55; }]) {
    const c = copy();
    damage(c);
    assert.equal(sanitizeSeason(c), null);
  }
  clearSeason();
  assert.equal(loadSeason(), null);
});

// ---- the race engineer
const VIEW = { phase: 'racing', time: 0, lap: 1, laps: 3, place: 5, cars: 10, lastLap: 0, bestLap: 0, gapAhead: null, gapBehind: null, timeLeft: -1, flagged: false, rain: null, fastest: null };
// the lines an engineer gives over a stretch of race: [race time, text, kind]
function radio(eng, seconds, view) {
  const lines = [];
  for (let t = 0; t < seconds; t += 0.5) {
    const v = typeof view === 'function' ? view(t) : view, line = eng.update(0.5, { ...VIEW, ...v, time: t });
    if (line) lines.push([t, line.text, line.kind]);
  }
  return lines;
}

test('the engineer calls a rival within reach once, and never two lines close together', () => {
  const eng = new Engineer(fmtLap);
  const lines = radio(eng, 40, { gapAhead: { code: 'MAR', gap: 0.84 }, gapBehind: { code: 'LIN', gap: 0.42 } });
  assert.deepEqual(lines.map((l) => l[1]), ['MAR is 0.8 ahead. Use the tow', 'LIN is right behind, 0.4. Cover the inside']);
  assert.ok(lines[0][0] >= 3.5, 'quiet over the start');
  assert.ok(lines[1][0] - lines[0][0] >= 9, 'and between lines');
  // the gap opens and closes again: called again
  radio(eng, 10, { gapAhead: { code: 'MAR', gap: 4 } });
  assert.equal(radio(eng, 12, { gapAhead: { code: 'MAR', gap: 0.5 } }).length, 1);
});

test('the engineer gives the lap and the gaps at the line, and the fastest lap changing hands', () => {
  const eng = new Engineer(fmtLap);
  const lines = radio(eng, 60, (t) => ({ lap: t < 20 ? 1 : 2, lastLap: t < 20 ? 0 : 70.25, place: 4, gapAhead: { code: 'MAR', gap: 3.21 }, gapBehind: { code: 'LIN', gap: 1.49 },
    fastest: t < 40 ? { code: 'ROM', time: 69.5, mine: false } : { code: 'NAV', time: 69.1, mine: false } }));
  assert.deepEqual(lines.map((l) => l[1]), ['1:10.250. P4 · MAR +3.2 · LIN −1.5', 'NAV takes fastest lap, 1:09.100']);
  // the last lap of a race by laps has its own banner; the driver's own fastest lap too
  assert.deepEqual(radio(new Engineer(fmtLap), 30, (t) => ({ lap: t < 10 ? 2 : 3, lastLap: 70, fastest: t < 12 ? { code: 'ROM', time: 70, mine: false } : { code: 'YOU', time: 69, mine: true } })), []);
  // nothing before the green, and the next race starts afresh
  assert.deepEqual(radio(new Engineer(fmtLap), 30, { phase: 'grid', gapAhead: { code: 'MAR', gap: 0.2 } }), []);
});

test('the engineer reads the rain off the race\'s own weather, and the light off a timed race', () => {
  const shower = (t) => (t > 100 && t < 200 ? 6 : 0);
  assert.deepEqual(Engineer.forecast(shower, 0), { change: 'rain', eta: 110 });
  assert.deepEqual(Engineer.forecast(shower, 150), { change: 'dry', eta: 50 });
  assert.deepEqual(Engineer.forecast(shower, 300), { change: '', eta: 0 });
  const lines = radio(new Engineer(fmtLap), 260, { rain: shower });
  assert.deepEqual(lines.map((l) => [l[1], l[2]]), [
    ['Rain in about two minutes', 'warn'], ['Rain on track now. Brake early, look for grip off line', 'warn'],
    ['Rain easing in about two minutes', 'info'], ['Rain has stopped. The line dries first', 'good']]);
  assert.ok(lines[1][0] >= 100 && lines[1][0] < 112 && lines[3][0] >= 200 && lines[3][0] < 212);
  const light = radio(new Engineer(fmtLap), 200, (t) => ({ timeLeft: Math.max(0, 190 - t) }));
  assert.deepEqual(light.map((l) => l[1]), ['Two minutes of light left', 'One minute of light left']);
});

// ---- the Race length setting
test('race length: a share of the circuit\'s laps, or a timed race into the dusk', () => {
  assert.deepEqual(['sprint', 'standard', 'long'].map((l) => raceLength('arvenne', l).laps), [2, 3, 6]);
  assert.deepEqual(['sprint', 'standard', 'long'].map((l) => raceLength('nordschleife', l).laps), [1, 1, 2]);
  assert.deepEqual(raceLength('spa', 'lastlight'), { duration: LAST_LIGHT, timeOfDay: 'dusk' });
  assert.equal(lengthText('arvenne', 'long'), '6 laps');
  assert.equal(lengthText('sarthe', 'standard'), '1 lap');
  assert.equal(lengthText('arvenne', 'lastlight'), '10 minutes into the dusk');
  assert.equal(SETTINGS_SCHEMA.raceLength.def, 'standard');
});

// ---- the career's pages (ui/career.js), on a stand-in for the DOM: elements that hold a class, text and children
const node = (tag) => ({ tag, className: '', hidden: false, style: {}, kids: [], own: '',
  append(...k) { this.kids.push(...k); }, get firstChild() { return this.kids[0]; },
  get textContent() { return this.own + this.kids.map((k) => (typeof k === 'string' ? k : k.textContent)).join(''); },
  set textContent(v) { this.own = String(v); this.kids = []; } });
globalThis.document = { createElement: node };
const { createCareer } = await import('../src/ui/career.js');
const all = (n, cls, out = []) => { for (const k of n.kids) if (typeof k !== 'string') { if (k.className.split(' ').includes(cls)) out.push(k); all(k, cls, out); } return out; };

function career() {
  const settings = { circuit: 'arvenne', car: 'redbull_rb17', difficulty: 0.78, gridSize: 12, timeOfDay: 'golden', aids: 'full', abs: 2, tc: 2, sc: 2, steerHelp: 2, autoGears: true, autoBoost: true };
  const log = { set: [], start: [], shown: 0, back: 0 };
  const back = { back: true, hint: '' };
  const c = createCareer({ settings, back, setSetting: (k, v) => { settings[k] = v; log.set.push([k, v]); }, call: (name, o) => { assert.equal(name, 'onStart'); log.start.push(o); },
    menu: { page: 'season', show: () => { log.shown++; }, back: () => { log.back++; } } });
  const row = (page, label) => c.pages[page].items.find((it) => it.label === label);
  const text = (it) => (typeof it === 'function' ? it() : it);
  return { c, settings, log, back, row, text };
}

test('the season page: sets a season up, then races its rounds on their own circuits and grids', () => {
  clearSeason();
  const { c, settings, log, back, row, text } = career();
  assert.deepEqual(c.mainRows.map((r) => [r.label, r.page]), [['Season', 'season'], ['Time trial', 'trial'], ['Driver', 'driver']]);
  assert.equal(c.mainRows[0].detail(), 'The Long Day');
  assert.deepEqual(c.pages.season.items.filter((it) => !it.node).map((it) => it.label || it.key || 'back'), ['Start season', 'car', 'difficulty', 'gridSize', 'Rivals', 'back']);
  assert.match(row('season', 'Start season').hint, /^Round 1 opens with qualifying: Circuit du Val d.Arvenne · 3 laps · Morning sun\./);
  // a season opens with round one's qualifying: one flying lap alone, in the dry, in the round's light
  row('season', 'Start season').run();
  const s = loadSeason(), r = nextRound(s);
  assert.deepEqual([s.car, s.difficulty, s.cars, s.rounds.length], ['redbull_rb17', 0.78, 12, 0]);
  const ql = log.start[0];
  assert.deepEqual(log.set, [], 'already on the first round\'s circuit');
  assert.deepEqual([ql.season, ql.hotlap, ql.qualify, ql.car, ql.difficulty, ql.seed, ql.weather, ql.timeOfDay], [{ index: 0, name: 'First Light', rounds: 6 }, true, { rivals: r.rivals }, 'redbull_rb17', 0.78, r.seed, 'clear', 'morning']);
  assert.deepEqual(ql.assists, { aids: 'full', abs: 2, tc: 2, sc: 2, steerHelp: 2, autoGears: true, autoBoost: true });
  // until a lap is set the page leads with qualifying, and racing means starting last
  assert.deepEqual(c.pages.season.items.filter((it) => !it.node).map((it) => it.label || 'back'), ['Qualify for round 1', 'Race round 1', 'Rivals', 'Standings', 'Abandon season', 'back']);
  assert.equal(row('season', 'Qualify for round 1').primary, true);
  assert.match(row('season', 'Qualify for round 1').hint, /^One flying lap alone at Circuit du Val d.Arvenne, in the dry, against the rivals. laps\. It sets your place on the grid\. No rewinds\.$/);
  assert.match(row('season', 'Race round 1').hint, /With no lap set you start last, P12 of 12 in the /);
  // qualified third: the page leads with the race, from that grid
  setGrid(s, [r.rivals[0], r.rivals[1], 0, ...r.rivals.slice(2)]);
  saveSeason(s);
  assert.deepEqual(c.pages.season.items.slice(0, 2).map((it) => [it.label, it.primary]), [['Race round 1', true], ['Qualify again', false]]);
  assert.match(row('season', 'Race round 1').hint, /^First Light: .* You qualified P3 of 12 in the /);
  row('season', 'Race round 1').run();
  const o = log.start[1];
  assert.deepEqual(o.season, { index: 0, name: 'First Light', rounds: 6, qualified: true });
  assert.deepEqual([o.car, o.difficulty, o.cars, o.playerSlot, o.grid, o.weather, o.timeOfDay, o.duration, o.field, o.hotlap], ['redbull_rb17', 0.78, 12, 2, 3, 'clear', 'morning', undefined, 'same', undefined]);
  assert.deepEqual([o.order, o.seed], [nextRound(s).order, nextRound(s).seed]);
  assert.equal(c.raceRound, row('season', 'Race round 1').run, 'the results screen starts the race the same way');
  // round one is raced: second place. The page offers round two, which is at Spa, with no lap set for it yet
  recordRound(s, finish([o.order[0], 0, ...o.order.filter((id, i) => i > 0 && id !== 0)]));
  saveSeason(s);
  assert.equal(c.mainRows[0].detail(), 'Round 2 of 6');
  const go = row('season', 'Race round 2');
  assert.match(text(go.hint), /^High Sun: Circuit de Spa-Francorchamps · 2 laps · Midday sun · Changeable\. With no lap set you start last, P12 of 12 in the /);
  assert.equal(row('season', 'Standings').detail(), 'P2 · 18 pts');
  go.run();
  assert.deepEqual(log.set, [['circuit', 'spa']]);
  assert.deepEqual([log.start[2].season.index, log.start[2].season.qualified, log.start[2].weather, log.start[2].playerSlot], [1, false, 'changeable', 11]);
  row('season', 'Qualify for round 2').run();
  assert.deepEqual([log.start[3].hotlap, log.start[3].weather, log.start[3].timeOfDay, log.start[3].qualify.rivals.length], [true, 'clear', 'noon', 11], 'qualifying is run in the dry whatever the race brings');
  // the rivals page: a line and a word for each driver of the field
  const rv = c.pages.rivals.items[1].node();
  assert.equal(c.pages.rivals.items[0], back);
  assert.equal(all(rv, 'tb').length, 11);
  assert.match(all(rv, 'tb')[0].textContent, /^8.+ · Alpenglow Works(Late braker)$/);
  // its calendar and tables draw: a line per round, per driver and per team
  const cal = c.pages.season.items.find((it) => it.node).node();
  assert.deepEqual(all(cal, 'tb').map((l) => l.textContent), ["1First Light · Val d'ArvenneP2 · 18 pts", '2High Sun · Spa-FrancorchampsNext', '3Long Shadows · NordschleifeAfternoon', '4Golden Hour · La SartheGolden hour', "5Last Light · Val d'ArvenneDusk", '6Full Moon · Nürburgring 24hNight']);
  assert.equal(c.pages.standings.items[0], back, 'Back first: the table scrolls under it');
  const tb = all(c.pages.standings.items[1].node(), 'tb');
  assert.equal(tb.length, 12 + 6);
  assert.match(tb[1].textContent, /^2You18 pts$/);
  assert.equal(tb[1].className, 'tb me');
  // abandoning it leaves the page ready for a new one
  row('seasonEnd', 'Abandon season').run();
  assert.equal(loadSeason(), null);
  assert.equal(log.back, 1);
  assert.ok(row('season', 'Start season'));
});

test('a finished season shows its result and makes room for the next', () => {
  const { c, row, log } = career();
  const s = newSeason({ car: 'redbull_rb17', cars: 8, seed: 3 });
  while (!seasonOver(s)) recordRound(s, finish([0, 1, 2, 3, 4, 5, 6, 7]));
  saveSeason(s);
  assert.equal(c.mainRows[0].detail(), 'Complete · P1');
  assert.match(c.pages.season.items[0].node().textContent, /^Champion of the Long Day, 156 points, 6 wins in the /);
  assert.equal(row('season', 'Race round 7'), undefined);
  row('season', 'New season').run();
  assert.equal(loadSeason(), null);
  assert.equal(log.shown, 1);
});

test('the time trial and driver pages: the record, the medals and the card', () => {
  const { c, row, log, settings } = career();
  saveProfile(newProfile());
  const record = () => c.pages.trial.items.find((it) => it.node).node();
  assert.match(record().textContent, /^No lap on record here in this car/);
  row('trial', 'Start time trial').run();
  assert.deepEqual([log.start[0].hotlap, log.start[0].car, log.start[0].weather, log.start[0].timeOfDay, log.start[0].season], [true, 'redbull_rb17', 'clear', 'golden', undefined]);
  const p = newProfile(), medals = [72.1, 67.8, 65.6, 64.7];
  applyReport(p, raceReport({ mode: 'trial', circuit: 'arvenne', car: 'redbull_rb17', place: 1, cars: 1, laps: 1, bestLap: 66.4, medal: 1, medals, distance: 5200 }));
  applyReport(p, raceReport(RACE));
  p.seasons.push({ place: 1, points: 131, wins: 3, car: 'redbull_rb17', difficulty: 0.78 });
  saveProfile(p);
  assert.match(record().textContent, /^Your best: 1:06\.400 · Silver medalMedals/);
  assert.deepEqual(all(record(), 'tb').map((l) => [l.textContent, l.className]), [['Alpenglow1:04.700', 'tb'], ['Gold1:05.600', 'tb'], ['✓Silver1:07.800', 'tb me'], ['✓Bronze1:12.100', 'tb me']]);
  settings.car = 'ferrari_499p';
  assert.match(record().textContent, /^No lap on record/, 'another car, another record');
  assert.equal(c.mainRows[2].detail(), 'Valley licence');
  const card = c.pages.driver.items[1].node().textContent;
  assert.match(card, /^Licence: Valley · 237 XP · 163 to Treeline/);
  assert.match(card, /Starts1Wins0Podiums1Poles0Clean races1Laps4Distance19\.2 kmOn track/);
  assert.match(card, /SeasonsP1Red Bull RB17131 pts · 3 wins/);
  assert.match(card, /Best lapsSVal d.Arvenne · Red Bull RB171:06\.400/);
});

test('the results screen: a round\'s points, what the card gained, a trial\'s medal', () => {
  const { c } = career();
  const rep = raceReport(RACE), card = applyReport(newProfile(), rep);
  let stats = node('div'), note = node('p');
  const head = c.results({ report: rep, card, season: { index: 1, name: 'High Sun', place: 2, points: 19, fastest: true, over: false, standing: 3 } }, stats, note);
  assert.equal(head, '');
  assert.equal(stats.textContent, 'Points+19ChampionshipP3');
  assert.equal(note.textContent, 'Round 2 of 6, High Sun · Up 8 places from P10 · Clean race · Laps within 0.20 s · Best race lap here in this car · +167 XP');
  assert.equal(note.hidden, false);
  // a plain race with nothing on the card (a network race): no note
  stats = node('div'); note = node('p');
  assert.equal(c.results({}, stats, note), '');
  assert.deepEqual([stats.kids.length, note.hidden], [0, true]);
  // a time trial: the medal for a heading, the next one for a target
  const medals = [72.1, 67.8, 65.6, 64.7], trial = (medal, more) => ({ bestLap: 66.4, trial: { medals, medal, best: 66.4, newBest: true, flashbacks: 0, ...more } });
  stats = node('div');
  assert.equal(c.results(trial(1), stats, note), 'Silver medal');
  assert.equal(stats.textContent, 'Lap1:06.400Your best1:06.400Gold1:05.600');
  assert.equal(note.textContent, 'New best lap');
  stats = node('div');
  assert.equal(c.results(trial(3), stats, note), 'Alpenglow medal');
  assert.match(stats.textContent, /MedalAlpenglow$/);
  stats = node('div');
  assert.equal(c.results(trial(-1, { flashbacks: 2, newBest: false }), stats, note), 'Time trial');
  assert.match(stats.textContent, /Bronze1:12\.100$/);
  assert.equal(note.textContent, 'Rewound lap: not on record');
  // qualifying: the place on the grid for a heading, the lap against pole, and what the lap earned the card
  const quali = (place, lap, more) => ({ ...trial(1, { newBest: false }), classification: [{ code: 'KES', time: 66.1 }, { code: 'VAL', time: 66.9 }], card: { xp: 9, newMedal: false },
    report: raceReport({ mode: 'trial', circuit: 'arvenne', car: 'redbull_rb17', cars: 12, place, laps: 1, bestLap: lap, distance: 4600, time: 70 }),
    qualifying: { place, cars: 12, lap, gap: lap ? lap - 66.1 : 0, pole: 66.1, poleCode: 'KES', grid: [], ...more } });
  stats = node('div');
  assert.equal(c.results(quali(3, 66.4), stats, note), '3rd on the grid');
  assert.equal(stats.textContent, 'Lap1:06.400Pole1:06.100KESGridP3');
  assert.equal(note.textContent, 'You start P3 of 12 · +9 XP');
  assert.equal(c.results(quali(2, 66.4), node('div'), note), 'Front row');
  stats = node('div');
  const onPole = quali(1, 65.9, { pole: 65.9, poleCode: 'YOU' });
  onPole.classification = [{ code: 'YOU', time: 65.9 }, { code: 'KES', time: 66.1 }];
  assert.equal(c.results(onPole, stats, note), 'Pole position');
  assert.equal(stats.textContent, 'Lap1:05.900Margin0.200KESGridP1');
  stats = node('div');
  assert.equal(c.results(quali(12, 0), stats, note), 'No time set');
  assert.equal(stats.textContent, 'LapNo timePole1:06.100KESGridP12');
  assert.match(note.textContent, /^No lap set: you start last/);
  // a race from a pole that was qualified for says so
  c.results({ report: raceReport({ ...RACE, grid: 1, place: 1, pole: true }), card }, node('div'), note);
  assert.match(note.textContent, /^Held P1 · From pole · Clean race/);
});
