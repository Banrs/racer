// Tyres that wear (src/sim/compound.js), without a renderer: how a compound grips against its temperature, its wear and
// the water on the track; the compound chosen for a race; a field racing on its sets; what the game shows of the
// player's; and the race engineer's lines about them.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';
import { COMPOUNDS, COMPOUND_IDS, START_TEMP, TYRE_FLOOR, tyreGrip, tyreHeat, tyreState, wearScale, pickCompound } from '../src/sim/compound.js';
import { Engineer } from '../src/game/engineer.js';

const store = new Map();
globalThis.window ??= { innerHeight: 900, localStorage: { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, String(v)) } };
const { Game } = await import('../src/game/game.js');
const { SETTINGS_SCHEMA, resultsView } = await import('../src/ui/settings.js');

const { soft, medium, hard, inter, wet } = COMPOUNDS;
const mid = (c) => (c.window[0] + c.window[1]) / 2;

test('a compound grips best in its window, new, on the track it is made for', () => {
  // in the window and new: the compound's own grip (a slick in the dry, an Intermediate on a wet track, a Wet in
  // standing water); the softer the quicker
  for (const [c, water] of [[soft, 0], [medium, 0], [hard, 0], [inter, 0.4], [wet, 1]]) assert.equal(tyreGrip(c, mid(c), 0, water), c.grip);
  assert.ok(soft.grip > medium.grip && medium.grip > hard.grip && hard.grip > 0.95);
  assert.ok(soft.life < medium.life && medium.life < hard.life);
  // cold off the grid, and over the window: less of it both ways, never a cliff
  const cold = tyreGrip(soft, START_TEMP, 0), hot = tyreGrip(soft, soft.window[1] + 20, 0);
  assert.ok(cold < 1 && cold > 0.95, 'cold: ' + cold);
  assert.ok(hot < 1 && hot > 0.93, 'hot: ' + hot);
  assert.deepEqual([tyreState(soft, START_TEMP), tyreState(soft, mid(soft)), tyreState(soft, soft.window[1] + 20)], [-1, 0, 1]);
  assert.equal(tyreState(hard, soft.window[0]), -1, 'a Hard needs more temperature than a Soft');
  // wear: a slow fade, then the tread is through
  const at = (w) => tyreGrip(soft, mid(soft), w);
  for (let w = 0.1; w <= 1.001; w += 0.1) assert.ok(at(w) < at(w - 0.1), 'grip falls with wear at ' + w);
  assert.ok(at(0.7) > 0.98 && at(1) < 0.89, `the fade ${at(0.7)}, the end ${at(1)}`);
  assert.ok(at(1) > TYRE_FLOOR, 'a finished tyre in its window is still inside what the rivals plan for');
  // dirt off the grass
  assert.ok(Math.abs(tyreGrip(soft, mid(soft), 0, 0, 1) - 0.95) < 1e-9);
});

test('the water decides between a slick, an Intermediate and a Wet', () => {
  const g = (c, water) => tyreGrip(c, mid(c), 0, water);
  const best = (water) => COMPOUND_IDS.reduce((a, b) => (g(COMPOUNDS[b], water) > g(COMPOUNDS[a], water) ? b : a));
  assert.deepEqual([0, 0.1, 0.3, 0.5, 0.9, 1].map(best), ['soft', 'soft', 'inter', 'inter', 'wet', 'wet']);
  assert.ok(g(soft, 0.85) < 0.7 && g(wet, 0.85) === 1, 'a slick in standing water gives a third of its grip away');
  assert.ok(g(wet, 0) < g(inter, 0) && g(inter, 0) < g(hard, 0), 'and a treaded tyre is the slowest in the dry');
  // a tyre runs hotter for more work and more speed, cooler in the wet; tread blocks squirm on a dry track
  assert.ok(tyreHeat(soft, 1.1, 0.57) > tyreHeat(soft, 0.7, 0.57) && tyreHeat(soft, 0.7, 0.7) > tyreHeat(soft, 0.7, 0.57));
  assert.ok(tyreHeat(soft, 0.7, 0.57, 0.85) < tyreHeat(soft, 0.7, 0.57) - 15);
  assert.ok(tyreHeat(wet, 0.7, 0.57) > tyreHeat(inter, 0.7, 0.57) && tyreHeat(inter, 0.7, 0.57) > tyreHeat(soft, 0.7, 0.57) + 10);
  assert.equal(tyreHeat(wet, 0.7, 0.57, 0.85), tyreHeat(soft, 0.7, 0.57, 0.85), 'none of that once the track is wet');
  // at a Pro's pace a slick sits in its window in the dry, a Wet over its own; in the rain it is the Wet that works
  assert.equal(tyreState(soft, tyreHeat(soft, 0.7, 0.57)), 0);
  assert.equal(tyreState(wet, tyreHeat(wet, 0.7, 0.57)), 1);
  assert.equal(tyreState(wet, tyreHeat(wet, 0.7, 0.57, 0.85)), 0);
  assert.equal(tyreState(soft, tyreHeat(soft, 0.7, 0.57, 0.85)), -1);
});

test('the compound for a race follows its length, the pace and the sky', () => {
  const std = 210, pick = (x, difficulty, water) => pickCompound({ raceSeconds: x * std, stdSeconds: std, difficulty, water: water === undefined ? null : () => water });
  // a longer race wears a set more slowly, so every compound can still see the flag
  assert.deepEqual([wearScale(std, std), wearScale(1.6 * std, std), wearScale(3.2 * std, std)], [1, 1, 0.5]);
  // a sprint is a Soft's race whoever drives; the harder the pace and the longer the race, the harder the tyre
  for (const d of [0.45, 0.62, 0.92]) assert.equal(pick(0.34, d), 'soft');
  assert.equal(pick(1, 0.45), 'soft');
  assert.equal(pick(1, 0.62), 'soft');
  assert.equal(pick(2, 0.62), 'medium');
  assert.equal(pick(1, 0.92), 'medium');
  assert.equal(pick(2, 0.92), 'hard');
  // the sky: damp, wet, and a race that starts dry and ends in rain
  assert.equal(pick(1, 0.62, 0.1), 'soft');
  assert.equal(pick(1, 0.62, 0.4), 'inter');
  assert.equal(pick(1, 0.62, 0.9), 'wet');
  assert.equal(pickCompound({ raceSeconds: std, stdSeconds: std, difficulty: 0.62, water: (t) => (t < 0.15 * std ? 0 : 0.5) }), 'inter');
  // rivals do not all agree where two compounds are close: the noise decides
  const seen = new Set();
  for (let i = 0; i < 12; i++) seen.add(pickCompound({ raceSeconds: 1.33 * std, stdSeconds: std, difficulty: 0.62, noise: () => (((i * 7919) % 13) / 13 - 0.5) * 0.02 * (i % 2 ? 1 : -1) }));
  assert.ok(seen.size >= 1 && [...seen].every((id) => id === 'medium' || id === 'hard'), [...seen].join());
  // a set that would be finished before the flag is passed over for the next harder one
  assert.equal(pick(1, 0.78), 'medium');
  assert.equal(pick(0.67, 0.78), 'soft');
});

await prepareCircuit(circuitById('arvenne'));
const track = getTrack('arvenne');

test('a field races on its sets: they warm up, wear and slow the cars that wear them out', () => {
  const run = (tyres, laps = 2) => {
    const race = new Race({ track, carCount: 4, models: Array(4).fill({ class: 'f1' }), role: 'host', playerSlot: -1, laps, difficulty: 0.62, seed: 11, tyres });
    assert.equal(race.planning, !!tyres, 'on tyres the rivals carry a second speed plan, for a worn set');
    const base = race.cars.map((c) => c.wheels.map((w) => w.gripBase ?? w.gripScale)), marks = [];
    let hot = 0, last = 0, incidents = 0;
    for (let i = 0; i < 60 * 600 && !race.complete; i++) {
      race.step(1 / 60, null);
      for (const e of race.events) if (e.type === 'respawn') incidents++;
      race.clearEvents();
      const ty = race.cars[0].tyres;
      if (ty && race.phase === 'racing' && race.time - last >= 10) {
        last = race.time; marks.push(Math.max(...ty.wear)); hot = Math.max(hot, Math.max(...ty.temp));
      }
    }
    assert.ok(race.complete, 'the race finishes');
    return { race, base, marks, hot, incidents };
  };
  const on = run({ compound: 'auto' });
  assert.equal(on.race.tyres, true);
  for (const c of on.race.cars) {
    assert.ok(c.ai.planLo && c.ai.planHi && c.ai.blendK < 1, 'the plan in use lies between the two: ' + c.ai.blendK);
    const ty = c.tyres;
    assert.equal(ty.compound.id, 'soft', 'a short race at a Pro\'s pace is a Soft\'s');
    const worst = Math.max(...ty.wear), least = Math.min(...ty.wear);
    assert.ok(worst > 0.25 && worst < 0.85 && least > 0.15, `wear after two of the standard three laps: ${[...ty.wear].map((w) => w.toFixed(2))}`);
    assert.ok(Math.max(ty.wear[2], ty.wear[3]) > Math.min(ty.wear[0], ty.wear[1]), 'the driven axle works hardest');
    assert.ok(ty.k > 0.9 && ty.k < 1, 'grip as the flag falls: ' + ty.k);
    c.wheels.forEach((w, i) => assert.ok(Math.abs(w.gripScale - w.gripBase * ty.grip[i]) < 1e-6));
    assert.ok(c.ai.gripK < c.ai._grip0 && c.ai.gripK > 0.9 * c.ai._grip0, 'and the driver knows it');
  }
  assert.ok(on.marks.length > 8);
  for (let i = 1; i < on.marks.length; i++) assert.ok(on.marks[i] > on.marks[i - 1], 'wear only grows');
  assert.ok(on.hot > soft.window[0] && on.hot < soft.window[1] + 25, 'the set comes up to temperature and does not cook: ' + on.hot);
  assert.equal(on.incidents, 0, 'nobody is put back on the track');
  // without tyres: no sets, the wheels as the car's own setup has them, the one speed plan
  const off = run(null, 1);
  assert.equal(off.race.tyres, false);
  off.race.cars.forEach((c, k) => {
    assert.equal(c.tyres, undefined);
    assert.equal(c.ai.planLo, undefined);
    assert.deepEqual(c.wheels.map((w) => w.gripScale), off.base[k]);
    assert.deepEqual([c.ai.gripK, c.ai.tyrePace, c.ai.blendK], [c.ai._grip0, 1, 1]);
  });
});

test('in the rain the field is on Wets, and they run in their window', () => {
  const race = new Race({ track, carCount: 3, models: Array(3).fill({ class: 'lmh' }), role: 'host', playerSlot: -1, laps: 1, difficulty: 0.62, weather: 'rain', seed: 5, tyres: { compound: 'auto' } });
  assert.deepEqual(race.cars.map((c) => c.tyres.compound.id), ['wet', 'wet', 'wet']);
  for (let i = 0; i < 60 * 400 && !race.complete; i++) { race.step(1 / 60, null); race.clearEvents(); }
  assert.ok(race.complete);
  for (const c of race.cars) {
    const T = Math.max(...c.tyres.temp);
    assert.ok(T > wet.window[0] && T < wet.window[1] + 8, 'a Wet in the rain: ' + T);
    assert.ok(c.tyres.k > 0.93, 'grip: ' + c.tyres.k);
  }
  // the same field asked to race in the dry on a damp-weather forecast picks slicks
  const dry = new Race({ track, carCount: 3, models: Array(3).fill({ class: 'lmh' }), role: 'host', playerSlot: -1, laps: 1, difficulty: 0.62, weather: 'clear', seed: 5, tyres: { compound: 'auto' } });
  assert.ok(dry.cars.every((c) => c.tyres.compound.wet === soft.wet));
});

const model = (id, cls) => ({ id, class: cls, anchors: {}, dims: { wheelbase: 3.4, height: 1.05, width: 1.9, length: 5.2 }, body: null });
const models = [model('ferrari_499p', 'lmh'), model('redbull_rb17', 'f1')];
const noop = () => {};
const cars = new Proxy({}, { get: (t, k) => (k in t ? t[k] : noop), set: (t, k, v) => { t[k] = v; return true; } });
const game = () => new Game({ track, cars, models, sampler: { height: () => 0 }, input: null, setEvening: null });

test('the game fits the set the driver chose, shows it, and reports it at the flag', () => {
  const g = game();
  g.start({ car: 'redbull_rb17', cars: 3, playerSlot: 2, laps: 1, tyres: 'hard', seed: 7 });
  const pl = g.race.player;
  assert.equal(pl.tyres.compound.id, 'hard', 'the driver\'s own choice');
  assert.ok(g.race.cars.every((c) => c.tyres), 'the rivals choose theirs');
  let s = g.snapshot();
  assert.deepEqual([s.tyres.id, s.tyres.code, s.tyres.name], ['hard', 'H', 'Hard']);
  assert.deepEqual([...s.tyres.tread], [1, 1, 1, 1]);
  assert.deepEqual([...s.tyres.state], [-1, -1, -1, -1], 'cold on the grid');
  assert.deepEqual(s.standings.slice(0, 3).map((r) => r.tyre).sort(), g.race.cars.map((c) => c.tyres.compound.code).sort());
  g.inputEnabled = true;
  for (let i = 0; i < 60 * 400 && g.state !== 'finished'; i++) {
    if (g.race.phase === 'racing' && !pl.aiActive) g.race.takeOver(pl);
    g.update(1 / 60, null);
  }
  assert.equal(g.state, 'finished');
  s = g.snapshot();
  assert.ok(s.tyres.tread.every((t) => t < 1 && t > 0.6), 'a lap on Hards: ' + s.tyres.tread.map((t) => t.toFixed(2)));
  const r = g.results();
  assert.deepEqual([r.drive.tyres.name, r.drive.tyres.code], ['Hard', 'H']);
  assert.ok(Math.abs(r.drive.tyres.tread - Math.min(...s.tyres.tread)) < 1e-6);
  assert.equal(r.classification.find((e) => e.isPlayer).tyre, 'H');
  // the results page (settings.js resultsView): the set and its tread among the stats, each driver's compound by the name
  const v = resultsView(r, 3.6, 'KM/H');
  assert.deepEqual(v.stats.at(-1), ['Tyres', 'Hard', '', Math.round(r.drive.tyres.tread * 100) + '% LEFT']);
  assert.deepEqual(v.rows.map((e) => e.tyre), r.classification.map((e) => e.tyre));
  // the engineer's choice; and no tyres to wear when the setting is off, in a time trial, or in the title's demo
  g.start({ car: 'redbull_rb17', cars: 2, laps: 1, tyres: 'auto' });
  assert.equal(g.race.player.tyres.compound.id, 'soft');
  for (const o of [{ tyres: 'off' }, {}, { hotlap: true, tyres: 'auto' }]) {
    g.start({ car: 'redbull_rb17', cars: 2, laps: 1, ...o });
    assert.equal(g.race.tyres, false);
    assert.equal(g.snapshot().tyres, null);
    assert.equal(g.race.player.tyres, undefined);
  }
  // the Tyres setting: the engineer's choice first, every compound, and off
  assert.equal(SETTINGS_SCHEMA.tyres.def, 'auto');
  assert.deepEqual(SETTINGS_SCHEMA.tyres.options.map((o) => o[0]).sort(), ['auto', 'off', ...COMPOUND_IDS].sort());
});

// ---- the engineer on the tyres
const VIEW = { phase: 'racing', time: 0, lap: 1, laps: 3, place: 5, cars: 10, lastLap: 0, bestLap: 0, gapAhead: null, gapBehind: null, timeLeft: -1, flagged: false, rain: null, fastest: null };
const SET = { id: 'soft', code: 'S', name: 'Soft', tread: [1, 1, 1, 1], state: [0, 0, 0, 0], dirt: 0 };
function radio(eng, seconds, view) {
  const lines = [];
  for (let t = 0; t < seconds; t += 0.5) {
    const v = view(t), line = eng.update(0.5, { ...VIEW, ...v, tyres: v.tyres ? { ...SET, ...v.tyres } : undefined, time: t });
    if (line) lines.push([t, line.text, line.kind]);
  }
  return lines;
}

test('the engineer follows the set: cold, up to temperature, one end overheating, the tread going', () => {
  const lines = radio(new Engineer(), 200, (t) => ({ tyres: {
    state: t < 20 ? [-1, -1, -1, -1] : t >= 60 && t < 80 ? [0, 0, 1, 1] : [0, 0, 0, 0],
    tread: [1 - t / 400, 1 - t / 400, 1 - t / 220, 1 - t / 300] } }));
  assert.deepEqual(lines.map((l) => [l[1], l[2]]), [
    ['Softs fitted. Build the temperature before you lean on them', 'info'],
    ['Tyres are up to temperature', 'good'],
    ['Rears are overheating. Gently on the throttle out of the corners', 'warn'],
    ['Half the tread is gone on the rear left', 'info'],
    ['The rear left is down to its last third. Look after it', 'warn'],
    ['The rear left is nearly through. Bring it home', 'warn']]);
  assert.ok(lines[1][0] >= 20 && lines[2][0] >= 64 && lines[3][0] >= 110 && lines[4][0] >= 154 && lines[5][0] >= 198);
  // a set that starts in its window; both ends hot; a second spell is called again, the same spell is not
  const hot = radio(new Engineer(), 120, (t) => ({ tyres: { state: (t >= 20 && t < 50) || t >= 80 ? [1, 0, 0, 1] : [0, 0, 0, 0] } }));
  assert.deepEqual(hot.map((l) => l[1]), ['Softs fitted. They are ready to race', 'Tyres are overheating. Back off for a few corners', 'Tyres are overheating. Back off for a few corners']);
  const fronts = radio(new Engineer(), 40, () => ({ tyres: { state: [1, 1, 0, 0] } }));
  assert.equal(fronts[1][1], 'Fronts are overheating. Ease the car into the corners');
  // nothing about tyres in a race without them
  assert.deepEqual(radio(new Engineer(), 60, () => ({})), []);
});

test('the engineer says when the set is the wrong one for the track, and when it is dirty', () => {
  const water = (t) => (t < 30 ? 0 : t < 90 ? 0.5 : 0.02);
  const slicks = radio(new Engineer(), 150, (t) => ({ water: water(t), tyres: {} }));
  assert.deepEqual(slicks.map((l) => [l[1], l[2]]), [['Softs fitted. They are ready to race', 'info'], ['Too wet for slicks now. Brake early and keep off the kerbs', 'warn']]);
  assert.ok(slicks[1][0] >= 35 && slicks[1][0] < 45);
  const inters = radio(new Engineer(), 150, (t) => ({ water: water(t + 30), tyres: { id: 'inter', code: 'I', name: 'Intermediate' } }));
  assert.deepEqual(inters.map((l) => l[1]), ['Intermediates fitted. They are ready to race', 'The track is dry. Intermediates overheat on it: keep them out of long slides']);
  assert.ok(inters[1][0] >= 65);
  // an excursion: called, and not again for half a minute
  const dirt = radio(new Engineer(), 70, (t) => ({ tyres: { dirt: (t >= 15 && t < 20) || (t >= 30 && t < 36) || t >= 60 ? 0.8 : 0 } }));
  assert.deepEqual(dirt.map((l) => l[1]), ['Softs fitted. They are ready to race', 'Dirt on the tyres. A few corners will clean them', 'Dirt on the tyres. A few corners will clean them']);
  assert.ok(dirt[2][0] >= 60);
});
