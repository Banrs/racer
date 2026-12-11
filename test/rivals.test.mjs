// The rivals as drivers (src/game/rivals.js) and the qualifying that sets a season's grid (src/game/qualifying.js),
// without a renderer: the styles and what a race makes of them, the engineer's word about a rival, the laps the
// rivals turn in qualifying, and a qualifying session run by the game.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { Race, aiLimits } from '../src/sim/race.js';
import { RIVALS, rivalOf } from '../src/game/rivals.js';
import { DRIVERS } from '../src/game/teams.js';
import { MEDAL_PACE, soloLap, medalTimes } from '../src/game/trial.js';
import { rivalLaps, classify, lapTargets } from '../src/game/qualifying.js';
import { Engineer } from '../src/game/engineer.js';

const store = new Map();
globalThis.window ??= { innerHeight: 900, localStorage: { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, String(v)) } };
const { Game } = await import('../src/game/game.js');

await prepareCircuit(circuitById('arvenne'));
const track = getTrack('arvenne');
const byStyle = (label) => RIVALS.filter((r) => r && r.style === label);

test('every rival has a style of their own, the same from race to race', () => {
  assert.equal(RIVALS.length, DRIVERS.length);
  assert.equal(rivalOf(0), null, 'the player is nobody\'s rival');
  assert.equal(rivalOf(99), null);
  const styles = new Set();
  for (let id = 1; id < DRIVERS.length; id++) {
    const r = rivalOf(id);
    assert.equal(r.id, id);
    styles.add(r.style);
    for (const text of [r.style, r.about, r.ahead, r.behind]) assert.ok(typeof text === 'string' && text.length > 5 && !/\.$/.test(r.ahead + r.behind), text);
    for (const k of ['aggression', 'patience', 'consistency', 'lateBrake']) assert.ok(r[k] >= 0 && r[k] <= 1, k + ' ' + r[k]);
    for (const k of ['wet', 'tyres', 'quali']) assert.ok(r[k] >= -1 && r[k] <= 1, k + ' ' + r[k]);
    assert.ok(Object.isFrozen(r));
  }
  assert.equal(styles.size, 9);
  for (const s of styles) assert.ok(byStyle(s).length >= 2, 'at least two drivers race as a ' + s);
  // two drivers of a style are alike, not the same
  const [a, b] = byStyle('Hard charger');
  assert.ok(a.aggression > 0.85 && b.aggression > 0.85 && a.tyres < -0.6 && b.tyres < -0.6);
  assert.notEqual(a.aggression, b.aggression);
  // what sets the styles apart
  assert.ok(byStyle('Rain master').every((r) => r.wet > 0.9) && byStyle('Wild card').every((r) => r.wet < -0.4));
  assert.ok(byStyle('Tyre whisperer').every((r) => r.tyres > 0.9) && byStyle('One-lap specialist').every((r) => r.quali > 0.9 && r.tyres < 0));
  assert.ok(byStyle('Metronome').every((r) => r.consistency > 0.9) && byStyle('Late braker').every((r) => r.lateBrake > 0.88));
});

const field = (drivers, more) => new Race({ track, carCount: drivers.length, models: Array(drivers.length).fill({ class: 'lmh' }), role: 'host', playerSlot: -1, laps: 1, difficulty: 0.62, seed: 5, drivers, ...more });
const rain = byStyle('Rain master')[0], wild = byStyle('Wild card')[0], whisperer = byStyle('Tyre whisperer')[0], charger = byStyle('Hard charger')[0];

test('a race drives each rival to their style: in a fight, in the rain and on the tyres', () => {
  const drivers = [rain, wild, whisperer, charger, null];
  const dry = field(drivers, { tyres: { compound: 'soft' } });
  dry.cars.forEach((c, k) => assert.equal(c.driver, drivers[k]));
  for (const [k, r] of [[0, rain], [1, wild], [2, whisperer], [3, charger]]) {
    const ai = dry.cars[k].ai;
    assert.deepEqual([ai.aggression, ai.traits.patience, ai.traits.lateBrake], [r.aggression, r.patience, r.lateBrake]);
    assert.equal(ai.wetPace, 1, 'a dry track: nobody\'s rain');
  }
  // (consistency is the driver's own and the grid slot's, half each)
  assert.ok(dry.cars[1].ai.traits.consistency < dry.cars[0].ai.traits.consistency);
  // a set lasts longest under the driver who is gentle with it
  const life = dry.cars.map((c) => c.tyres.lifeS / dry.cars[4].tyres.lifeS);
  assert.ok(life[2] > 1.1 && life[3] < 0.92 && life[4] === 1, 'tyre life: ' + life.map((x) => x.toFixed(2)));
  // on a wet track the rain master finds pace and the wild card gives it away, a little
  const wet = field(drivers, { weather: 'rain' });
  const pace = wet.cars.map((c) => c.ai.wetPace);
  assert.ok(pace[0] > 1.003 && pace[0] < 1.01 && pace[1] < 0.995 && pace[1] > 0.98 && pace[4] === 1, 'wet pace: ' + pace.map((x) => x.toFixed(4)));
  // a field with no drivers named races as it always did
  const plain = field([null, null, null]);
  assert.ok(plain.cars.every((c) => c.driver === null && c.ai.wetPace === 1));
});

const model = (id, cls) => ({ id, class: cls, anchors: {}, dims: { wheelbase: 3.4, height: 1.05, width: 1.9, length: 5.2 }, body: null });
const models = [model('ferrari_499p', 'lmh'), model('redbull_rb17', 'f1')];
const noop = () => {};
const cars = new Proxy({}, { get: (t, k) => (k in t ? t[k] : noop), set: (t, k, v) => { t[k] = v; return true; } });
const game = () => new Game({ track, cars, models, sampler: { height: () => 0 }, input: null, setEvening: null });

test('the game names the rivals of a race on this machine, and the engineer has a word about each', () => {
  const g = game();
  g.start({ car: 'redbull_rb17', cars: 6, playerSlot: 3, laps: 1, seed: 7 });
  g.entries.forEach((e, k) => {
    assert.equal(e.rival, e.isPlayer ? null : rivalOf(e.id));
    assert.equal(g.race.cars[k].driver, e.rival);
  });
  const s = g.snapshot(), ahead = g.entries[2].rival, behind = g.entries[4].rival;
  assert.deepEqual([s.gapAhead.tip, s.gapBehind.tip], [ahead.ahead, behind.behind]);
  // the engineer's call of a rival within reach ends on that word
  const said = [], e = new Engineer((t) => String(t));
  const view = { phase: 'racing', lap: 1, laps: 3, place: 4, cars: 6, lastLap: 0, bestLap: 0, gapAhead: { code: 'AAA', gap: 0.7, tip: ahead.ahead }, gapBehind: { code: 'BBB', gap: 9, tip: behind.behind } };
  for (let t = 20; t < 60; t += 0.5) {
    if (t === 40) { view.gapAhead.gap = 9; view.gapBehind.gap = 0.4; }
    const line = e.update(0.5, { ...view, time: t });
    if (line) said.push(line.text);
  }
  assert.deepEqual(said, ['AAA is 0.7 ahead. ' + ahead.ahead, 'BBB is right behind, 0.4. ' + behind.behind]);
  // the title's demo and a network race have no rivals of this kind
  g.start({ demo: true, car: 'redbull_rb17' });
  assert.ok(g.entries.every((x) => x.rival === null) && g.race.cars.every((c) => c.driver === null));
  g.start({ car: 'redbull_rb17', cars: 4, laps: 1, role: 'client', seed: 3, humans: [{ slot: 0, name: 'Ada', car: 'redbull_rb17' }, { slot: 1, name: 'Bo', car: 'redbull_rb17' }], playerSlot: 1, heroSlot: 0 });
  assert.ok(g.entries.every((x) => x.rival === null));
});

test('qualifying: the rivals\' laps come from their pace on the day, their one-lap style and the session\'s form', () => {
  const g = game();
  g.start({ car: 'redbull_rb17', hotlap: true, laps: 1 });
  const car = g.race.player, rivals = [...Array(19).keys()].map((i) => i + 1);
  // the medals are the best driver's lap alone at each difficulty, as before
  const medals = medalTimes(car);
  MEDAL_PACE.forEach(([d, k], i) => {
    const lim = aiLimits(1, d), plan = car.line.lapTime(car.line.makeProfile({ grip: lim.grip * (car.p.aiLimit.grip ?? 1), brake: lim.brake }));
    assert.ok(Math.abs(medals[i] - k * plan) < 1e-6, 'medal ' + i);
    assert.ok(Math.abs(soloLap(car, 1, d) - medals[i]) < 1e-9);
  });
  assert.ok(soloLap(car, 0, 0.78) > soloLap(car, 1, 0.78), 'the back of the grid is slower alone');
  const laps = rivalLaps(car, rivals, 0.78, 11);
  assert.equal(laps.length, 19);
  assert.deepEqual(laps.map((r) => r.id).sort((a, b) => a - b), rivals);
  for (let i = 1; i < laps.length; i++) assert.ok(laps[i].time >= laps[i - 1].time, 'pole first');
  // the field is covered by a couple of per cent, around the lap the best of them turns alone (the Gold medal's)
  const spread = laps[18].time / laps[0].time - 1;
  assert.ok(spread > 0.008 && spread < 0.03, 'spread ' + spread);
  assert.ok(Math.abs(laps[0].time / medals[2] - 1) < 0.008, 'pole against the Gold medal: ' + laps[0].time + ' ' + medals[2]);
  // the same session, the same laps; another day, another order
  assert.deepEqual(rivalLaps(car, rivals, 0.78, 11), laps);
  assert.notDeepEqual(rivalLaps(car, rivals, 0.78, 12).map((r) => r.time), laps.map((r) => r.time));
  // a harder field is quicker
  assert.ok(rivalLaps(car, rivals, 0.92, 11)[0].time < laps[0].time && rivalLaps(car, rivals, 0.45, 11)[0].time > laps[0].time);
  // over many sessions a one-lap specialist qualifies ahead of where their pace puts them, a tyre whisperer behind
  const gain = (label) => {
    let sum = 0, count = 0;
    for (let seed = 1; seed <= 40; seed++) {
      const order = rivalLaps(car, rivals, 0.78, seed).map((r) => r.id);
      for (const r of byStyle(label)) { sum += rivals.indexOf(r.id) - order.indexOf(r.id); count++; }
    }
    return sum / count;
  };
  const up = gain('One-lap specialist'), down = gain('Tyre whisperer');
  assert.ok(up > 1.5 && down < -0.5, `places gained in qualifying: specialist ${up}, whisperer ${down}`);
});

test('the grid is the laps, quickest first; no lap starts last', () => {
  const laps = [{ id: 4, time: 70.1 }, { id: 2, time: 70.4 }, { id: 7, time: 71 }];
  let q = classify(laps, 70.3);
  assert.deepEqual([q.place, q.grid], [2, [4, 0, 2, 7]]);
  assert.deepEqual(q.rows.map((r) => [r.id, r.place, r.time, +r.gap.toFixed(3)]), [[4, 1, 70.1, 0], [0, 2, 70.3, 0.2], [2, 3, 70.4, 0.3], [7, 4, 71, 0.9]]);
  q = classify(laps, 69.9);
  assert.deepEqual([q.place, q.grid, +q.rows[1].gap.toFixed(3)], [1, [0, 4, 2, 7], 0.2]);
  q = classify(laps, 0);
  assert.deepEqual([q.place, q.grid, q.rows[3].time, q.rows[3].gap], [4, [4, 2, 7, 0], 0, 0]);
  assert.equal(laps.length, 3, 'the rivals\' laps are left as they were');
  // the intro's targets: pole and its driver, then the laps that open the top five, the top ten and the last row
  const many = [...Array(19).keys()].map((i) => ({ id: i + 1, time: 80 + i }));
  assert.deepEqual(lapTargets(many), [{ label: 'Pole', time: 80, code: DRIVERS[1][0].slice(0, 3) }, { label: 'Top five', time: 84, code: '' }, { label: 'Top ten', time: 89, code: '' }, { label: 'Last', time: 98, code: '' }]);
  assert.deepEqual(lapTargets(many.slice(0, 7)).map((t) => t.label), ['Pole', 'Top five', 'Last']);
});

test('a qualifying session: one car on the circuit, the rivals\' laps to beat, the grid in its result', () => {
  const g = game(), rivals = [5, 3, 9, 1, 7, 2, 4];
  g.start({ car: 'redbull_rb17', hotlap: true, qualify: { rivals }, difficulty: 0.78, seed: 21, laps: 1 });
  assert.equal(g.race.cars.length, 1);
  assert.deepEqual(g.quali, rivalLaps(g.race.player, rivals, 0.78, 21));
  assert.ok(g.medals, 'a lap in the dry alone still counts for the medals');
  // no lap yet: last on the grid, with no time
  let r = g.results();
  assert.deepEqual([r.place, r.cars, r.qualifying.place, r.qualifying.lap, r.bestLapIsFastest], [8, 8, 8, 0, false]);
  assert.deepEqual(r.qualifying.grid, [...g.quali.map((x) => x.id), 0]);
  assert.deepEqual([r.classification[7].isPlayer, r.classification[7].noTime, r.classification[0].noTime], [true, true, false]);
  assert.deepEqual([r.fastestLap.time, r.fastestLap.code, r.qualifying.poleCode], [g.quali[0].time, DRIVERS[g.quali[0].id][0].slice(0, 3), r.fastestLap.code]);
  // a lap between the second and the third rival's: third on the grid
  g.race.player.bestLap = (g.quali[1].time + g.quali[2].time) / 2;
  r = g.results();
  assert.deepEqual([r.place, r.qualifying.place, r.qualifying.lap], [3, 3, g.race.player.bestLap]);
  assert.ok(Math.abs(r.qualifying.gap - (g.race.player.bestLap - g.quali[0].time)) < 1e-9);
  assert.deepEqual(r.qualifying.grid, [g.quali[0].id, g.quali[1].id, 0, ...g.quali.slice(2).map((x) => x.id)]);
  const mine = r.classification[2], next = r.classification[3];
  assert.deepEqual([mine.isPlayer, mine.place, mine.time, mine.bestLap, mine.finished], [true, 3, g.race.player.bestLap, g.race.player.bestLap, true]);
  assert.deepEqual([next.id, next.name, next.code, next.isPlayer], [g.quali[2].id, DRIVERS[g.quali[2].id][1], DRIVERS[g.quali[2].id][0].slice(0, 3), false]);
  // pole
  g.race.player.bestLap = g.quali[0].time - 0.05;
  r = g.results();
  assert.deepEqual([r.place, r.bestLapIsFastest, r.fastestLap.car, r.qualifying.pole], [1, true, g.race.playerIndex, g.race.player.bestLap]);
  // the lap cannot be rewound: holding the rewind steps nothing back and uses no flashback
  g.inputEnabled = true;
  for (let i = 0; i < 240; i++) g.update(1 / 60, { throttle: 1, brake: 0, steer: 0, rewind: i > 120 });
  assert.ok(!(g.flashback?.used > 0));
  assert.ok(g.race.time > 3, 'the session ran on: ' + g.race.time);
  // a time trial has no grid to set
  g.start({ car: 'redbull_rb17', hotlap: true, laps: 1 });
  assert.equal(g.quali, null);
  assert.equal(g.results().qualifying, null);
});
