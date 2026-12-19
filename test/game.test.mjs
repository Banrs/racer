// The race session (src/game/game.js) without a renderer: field building and the HUD's delta to the best lap. And
// the online flow's end of a race (src/game/online.js).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { readFileSync } from 'node:fs';
import { Particles, rearLampScale, spraySizeScale } from '../src/render/particles.js';
import { encodeJSON } from '../src/net/protocol.js';

globalThis.window ??= { innerHeight: 900 };          // (snapshot() reads the window's height)
const { Game, raceSeed, startSetting } = await import('../src/game/game.js');
const { createOnline } = await import('../src/game/online.js');

await prepareCircuit(circuitById('arvenne'));
const track = getTrack('arvenne');
const model = (id, cls) => ({ id, class: cls, anchors: {}, dims: { wheelbase: 3.4, height: 1.05, width: 1.9, length: 5.2 }, body: null });
const models = [model('ferrari_499p', 'lmh'), model('rb17', 'f1')];
// the renderer's objects: every call does nothing
const noop = () => {};
const cars = new Proxy({}, { get: (t, k) => (k in t ? t[k] : noop), set: (t, k, v) => { t[k] = v; return true; } });
const game = () => new Game({ track, cars, models, sampler: { height: () => 0 }, input: null, setEvening: null });

test('mixed fields of small grids start, the player within their own class', () => {
  const g = game();
  // (each start plans a racing line per class, about a second: the cases that went wrong)
  for (const [car, n, slot] of [['ferrari_499p', 4, 3], ['ferrari_499p', 8, 0], ['rb17', 16, 15], ['rb17', 4, 3]]) {
    g.start({ car, cars: n, playerSlot: slot, field: 'mixed', laps: 1 });
    const pl = g.race.player, grid = g.carModels.map((m) => m.class[0]).join('');
    assert.ok(pl, `${car} ${n} cars, slot ${slot}: a player`);
    assert.match(grid, /^f+l+$/, `${car} ${n} cars: F1 cars first, then Le Mans cars`);
    assert.equal(grid[pl.index], car === 'rb17' ? 'f' : 'l', `${car} ${n} cars, slot ${slot}: the player's class (${grid}, at ${pl.index})`);
  }
});

test('a race started from the menu draws its own seed, so no two share a weather timeline', () => {
  const seeds = new Set();
  for (let i = 0; i < 50; i++) { const s = raceSeed(); assert.ok(Number.isInteger(s) && s > 0 && s <= 0x7fffffff); seeds.add(s); }
  assert.ok(seeds.size > 45, 'a new seed each time');
  // the seed reaches the race's weather: two seeds, two timelines; the same seed, the same one
  const g = game(), timeline = (seed) => { g.start({ car: 'rb17', cars: 2, playerSlot: 1, laps: 1, weather: 'changeable', seed }); return [...g.race.weather.rate]; };
  const [a, b] = [...seeds];
  assert.notDeepEqual(timeline(a), timeline(b));
  assert.deepEqual(timeline(a), timeline(a));
  // main.js needs a browser, so read it: startRace passes a new seed, and an online race's (o.net) replaces it
  const main = readFileSync(new URL('../src/main.js', import.meta.url), 'utf8');
  assert.match(main, /g\.start\(\{[^}]*seed: o\.seed \?\? raceSeed\(\), \.\.\.o\.net \}\)/);
});

test('a race whose weather moves plans its rivals\' wet pace over the first frames, held until it has', () => {
  const g = game();
  g.start({ car: 'ferrari_499p', cars: 6, playerSlot: 5, laps: 1, weather: 'changeable', seed: 3 });
  const race = g.race;
  assert.ok(race.liveGrip && race.planning, 'made without the wet plans');
  let frames = 0;
  while (race.planning) {
    g.update(1 / 60, null);
    if (race.planning) assert.equal(race.tick, 0, 'nothing moves while plans are left to build');
    assert.ok(++frames < 200);
  }
  assert.ok(frames > 1, `over several frames (${frames})`);
  assert.ok(race.cars.every((c) => c.ai.planLo && c.ai.plan));
  g.update(1 / 60, null);
  assert.ok(race.tick > 0, 'then the race runs');
});

test('after a standing start the delta to the best lap stays continuous through lap 2', () => {
  const g = game();
  g.start({ car: 'rb17', cars: 2, playerSlot: 1, start: 'standing', laps: 3 });
  const race = g.race, pl = race.player;
  let prev = null, worst = 0, jump = 0, seen = 0;
  for (let i = 0; i < 20 * 400 && pl.lapsDone < 2; i++) {
    pl.aiActive = true;                               // (the AI drives the player's car)
    g.update(1 / 20, null);
    const d = pl.lapsDone === 1 ? g.snapshot().delta : null;
    if (d == null) { prev = null; continue; }
    seen++;
    worst = Math.max(worst, Math.abs(d));
    if (prev != null) jump = Math.max(jump, Math.abs(d - prev));
    prev = d;
  }
  assert.equal(pl.lapsDone, 2, 'two laps done');
  assert.ok(seen > 500, 'a delta through lap 2');
  assert.ok(jump < 1, `no jump in the delta (largest step ${jump.toFixed(2)} s)`);
  assert.ok(worst < 15, `the delta stays near the lap's pace (worst ${worst.toFixed(2)} s)`);
});

test('the Start setting the menu edits is the one the race follows', () => {
  // (the Grid menu's Start row asks startSetting; the race takes its start from the setting it names)
  assert.equal(startSetting(['lmh'], false, 20), 'startLM');
  assert.equal(startSetting(['f1'], false, 1), 'startF1');
  assert.equal(startSetting(['lmh'], true, 20), 'startF1', 'a mixed field has Formula 1 cars');
  assert.equal(startSetting(['lmh'], true, 1), 'startLM', 'alone on track, mixed or not, there is no other kind');
  assert.equal(startSetting(['lmh'], true, 2), 'startLM', 'two cars are one team');
  assert.equal(startSetting(['lmh', 'lmh', 'f1'], false, 3), 'startF1', 'a lobby: anyone in a Formula 1 car');
  assert.equal(startSetting(['lmh', undefined, 'track'], false, 3), 'startLM');
  const g = game(), starts = { startF1: 'standing', startLM: 'rolling' };
  for (const [car, field, n] of [['ferrari_499p', 'mixed', 1], ['ferrari_499p', 'mixed', 3], ['rb17', 'same', 1]]) {
    g.start({ car, cars: n, playerSlot: 0, field, laps: 1, ...starts });
    const key = startSetting([car === 'rb17' ? 'f1' : 'lmh'], field === 'mixed', n);
    assert.equal(g.race.start, starts[key], `${car}, ${field}, ${n} cars: the race follows ${key}`);
    assert.equal(key, g.carModels.some((m) => m.class === 'f1') ? 'startF1' : 'startLM', `${car}, ${field}, ${n} cars: the setting for the field as it is`);
  }
  // a network race: the drivers' own cars count
  const humans = [{ slot: 0, name: 'A', car: 'ferrari_499p' }, { slot: 1, name: 'B', car: 'rb17' }];
  g.start({ car: 'ferrari_499p', cars: 2, playerSlot: 0, heroSlot: 0, humans, field: 'same', laps: 1, ...starts });
  assert.equal(g.race.start, 'standing');
});

test('with the controls off a start waits for the driver, and a race under way runs on', () => {
  const g = game(), dt = 1 / 20;
  const run = (seconds, on) => { g.inputEnabled = on; for (let i = 0; i < seconds / dt; i++) g.update(dt); };
  // a grid: the lights wait through the intro; past the green the race goes on behind the results
  g.start({ car: 'rb17', cars: 2, playerSlot: 1, start: 'standing', laps: 1 });
  let race = g.race;
  run(2, false);
  assert.equal(race.phase, 'grid');
  assert.equal(race.startLights, 0, 'the lights wait for the driver');
  for (let i = 0; i < 400 && race.phase === 'grid'; i++) run(dt, true);
  assert.equal(race.phase, 'racing');
  let t0 = race.time, d0 = race.cars[0].raceDist;
  run(2, false);
  assert.ok(Math.abs(race.time - t0 - 2) < 0.01, `2 s with the controls off: the race clock moved ${(race.time - t0).toFixed(2)} s`);
  assert.ok(race.cars[0].raceDist > d0 + 10, 'the rival drives on');
  // a formation lap back to the grid waits too
  g.start({ car: 'rb17', cars: 2, playerSlot: 1, start: 'formation', laps: 1 });
  race = g.race;
  d0 = race.cars[0].s;
  run(2, false);
  assert.equal(race.phase, 'formation');
  assert.equal(race.cars[0].s, d0, 'the field stands until the driver has the controls');
  run(2, true);
  assert.notEqual(race.cars[0].s, d0);
  // a hotlap: the flying run-up waits where it begins, and the session runs on once it has been driven
  g.start({ hotlap: true, car: 'ferrari_499p', laps: 1 });
  race = g.race;
  d0 = race.player.raceDist;
  run(2, false);
  assert.equal(race.tick, 0);
  assert.equal(race.player.raceDist, d0, 'the run-up waits for the driver');
  run(0.5, true);
  t0 = race.time;
  assert.ok(t0 > 0.4);
  run(2, false);
  assert.ok(Math.abs(race.time - t0 - 2) < 0.01, `2 s with the controls off: the session clock moved ${(race.time - t0).toFixed(2)} s`);
});

test('hotlap: the lap kept as the fastest is only replaced by a faster one for its circuit and car class', () => {
  const store = new Map(), had = globalThis.localStorage;
  globalThis.localStorage = { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => { store.set(k, String(v)); } };
  const kept = () => JSON.parse(store.get('alpenglow.bestLap')), last = () => JSON.parse(store.get('alpenglow.lastLap'));
  // one run: a new car (as Restart makes), three seconds of samples, then its lap done in `duration`
  const run = (g, duration, carClass = 'lmh') => {
    const car = { lap: 1, lapsDone: 0, lastLap: 0, bestLap: 0, finished: false, lapStart: 0, isPlayer: true, p: { carClass }, input: { throttle: 1, brake: 0 },
      s: 0, d: 0, speed: 60, steer: 0, gear: 5, rpm: 9000, pos: [0, 0, 0], vel: [0, 0, 60], accel: [0, 0, 0], aero: { downforce: 0, straightMode: 0 }, wheels: [] };
    const race = { track, time: 0 };
    g.opts = { hotlap: true }; g._lapRec = null;
    for (let i = 0; i < 30; i++) { race.time = i * 0.1; g._recordLap(car, race); }
    car.lapsDone = 1; car.lastLap = car.bestLap = duration; car.finished = true;
    g._recordLap(car, race);
  };
  try {
    const g = game();
    run(g, 82.469);
    assert.equal(kept().standard.duration, 82.469);
    assert.equal(kept().track, 'arvenne');
    run(g, 107.334);
    assert.equal(kept().standard.duration, 82.469, 'a slower second run leaves the fastest lap');
    assert.equal(g.bestLapTrace.standard.duration, 82.469);
    assert.equal(last().standard.duration, 107.334, 'the last lap is the last one driven');
    // after a reload the stored lap is the one to beat
    const g2 = game();
    run(g2, 90);
    assert.equal(kept().standard.duration, 82.469);
    assert.equal(g2.bestLapTrace.standard.duration, 82.469);
    run(g2, 81.9);
    assert.equal(kept().standard.duration, 81.9, 'a faster lap takes its place');
    // no lap is kept for another class (or circuit): its first lap is the fastest, however slow
    run(g2, 95, 'f1');
    assert.deepEqual([kept().standard.duration, kept().carClass], [95, 'f1']);
    run(g2, 99, 'f1');
    assert.equal(kept().standard.duration, 95);
  } finally { globalThis.localStorage = had; }
});

test('results: a car still running has no time, and the page follows the classification until it is final', () => {
  const g = game();
  g.start({ car: 'rb17', cars: 4, playerSlot: 3, laps: 2 });
  const race = g.race, me = race.player, [a, b, c] = race.cars.filter((x) => x !== me);
  const home = (car, t, penalty = 0) => { car.finished = true; car.finishTime = t; car.lapsDone = race.laps; car.penalty = penalty; };
  const rows = () => { const r = g.results(), by = {}; for (const e of r.classification) by[e.car] = e; return [r, by]; };
  // no green was given and the session is over (a Le Mans jump start): nothing will change
  assert.equal(g.results().final, false);
  race.phase = 'finished';
  assert.equal(g.results().final, true);
  // two rivals are home, one with a penalty; the third is on its last lap and the driver is parked
  race.time = 200; race.leaderFinishTime = 170;
  home(a, 180); home(b, 170, 15);
  c.lapsDone = 1; c.raceDist = 1.9 * track.length;
  let [r, by] = rows();
  assert.deepEqual([r.final, r.provisional, r.totalTime, r.lapsDone, r.laps], [false, true, 0, 0, 2]);
  assert.deepEqual([by[a.index].time, by[a.index].gap, by[b.index].time, by[b.index].gap], [180, 0, 185, 5]);
  for (const car of [c, me]) {
    const e = by[car.index];
    assert.deepEqual([e.provisional, e.finished, e.time, e.gap, e.lapsDone], [true, false, 0, null, car.lapsDone], 'a car still running: its laps, no time');
  }
  // rows ordered by time alone (a car still running, by its projected finish) can put such a car first: the gaps are
  // still to the fastest car home
  const classify = race.getClassification.bind(race);
  race.getClassification = () => classify().sort((x, y) => x.time - y.time).map((e, i, all) => ({ ...e, place: i + 1, gap: e.time - all[0].time }));
  a.penalty = 60; b.penalty = 50;
  [r, by] = rows();
  assert.equal(by[c.index].place, 1, 'the car on its last lap is projected ahead of both penalties');
  assert.deepEqual([by[b.index].time, by[b.index].gap, by[a.index].time, by[a.index].gap, by[c.index].time], [220, 0, 240, 20, 0]);
  // everyone home: the driver's time is the one driven, and the classification is final once the race says so
  home(c, 206); home(me, 260);
  [r, by] = rows();
  assert.deepEqual([r.final, r.provisional, r.totalTime, r.place, by[me.index].gap, by[c.index].gap], [false, false, 260, 4, 54, 0]);
  race.complete = true;
  assert.equal(g.results().final, true);
  // main.js and ui.js need a browser, so read them: results shown once are refreshed in place until they are final
  const main = readFileSync(new URL('../src/main.js', import.meta.url), 'utf8'), ui = readFileSync(new URL('../src/ui/ui.js', import.meta.url), 'utf8');
  assert.match(main, /ui\.showResults\(r\); app\.flow = 'results'; app\.resultsFinal = r\.final;/);
  assert.match(main, /app\.flow === 'results' && !app\.resultsFinal && [^\n]*\{\n[^}]*ui\.updateResults\(r\); app\.resultsFinal = r\.final;/);
  const update = ui.slice(ui.indexOf('ui.updateResults = '), ui.indexOf('\n', ui.indexOf('ui.updateResults = ')));
  assert.match(update, /fillResults\(r\)/);
  assert.doesNotMatch(update, /open\(|setScreen/, 'a refresh opens no menu and changes no screen');
});

// A connected client with a fake socket; msg() feeds it a server message.
function connect(screen = 'title') {
  const sockets = [], views = [];
  const prev = { location: globalThis.location, WebSocket: globalThis.WebSocket };
  globalThis.location = { protocol: 'http:', host: '127.0.0.1:8642' };
  globalThis.WebSocket = class { constructor() { this.readyState = 1; sockets.push(this); } send() {} close() { this.readyState = 3; } };
  const calls = { toTitle: 0, startRace: 0 };
  const ui = { screen, settings: { car: 'ferrari_499p' }, showLobby: (v) => views.push(v), setSetting: noop, message: noop };
  const fake = { race: { cars: [] }, raceOptions: {}, afterStep: null };
  let build = Promise.resolve();
  const online = createOnline({ ui, game: () => fake, switchCircuit: () => build, startRace: () => { calls.startRace++; }, toTitle: () => { calls.toTitle++; } });
  online.connect('127.0.0.1:8642', 'Me');
  const ws = sockets[0], msg = (m) => ws.onmessage({ data: encodeJSON(m).buffer });
  msg({ type: 'welcome', id: 9 });
  const restore = () => { globalThis.location = prev.location; globalThis.WebSocket = prev.WebSocket; };
  return { ui, views, calls, msg, restore, online, slowBuild: () => { let go; build = new Promise((r) => { go = r; }); return () => go(); } };
}
const config = (humans) => ({ seed: 1, cars: 4, settings: { circuit: 'arvenne' }, humans });
const tick = () => new Promise((r) => setTimeout(r, 5));

test('online: the end of a race this client is not in leaves it where it is', async () => {
  const c = connect();
  try {
    c.msg({ type: 'race', config: config([{ id: 3, name: 'Other', car: 'ferrari_499p', slot: 0 }]) });
    await tick();
    c.ui.screen = 'hud';                                // (an offline race meanwhile)
    c.msg({ type: 'end' });
    assert.equal(c.calls.startRace, 0);
    assert.equal(c.calls.toTitle, 0);
  } finally { c.restore(); }
});

test('online: the end of a race takes its driver back to the lobby, not from the results', async () => {
  for (const [screen, back] of [['hud', 1], ['results', 0]]) {
    const c = connect();
    try {
      c.msg({ type: 'race', config: config([{ id: 9, name: 'Me', car: 'ferrari_499p', slot: 0 }]) });
      await tick();
      assert.equal(c.calls.startRace, 1);
      c.ui.screen = screen;
      c.msg({ type: 'end' });
      assert.equal(c.calls.toTitle, back, `on ${screen}`);
    } finally { c.restore(); }
  }
});

test('online: an end while the circuit builds clears the status and starts nothing', async () => {
  const c = connect();
  try {
    const built = c.slowBuild();
    c.msg({ type: 'race', config: config([{ id: 9, name: 'Me', car: 'ferrari_499p', slot: 0 }]) });
    await tick();
    assert.equal(c.views.at(-1).status, 'Building the circuit…');
    c.msg({ type: 'end' });
    built();
    await tick();
    assert.equal(c.calls.startRace, 0);
    assert.equal(c.calls.toTitle, 0);
    assert.equal(c.views.at(-1).status, '');
  } finally { c.restore(); }
});

test('The two projectors follow the rendered car and its Auto, On and Off switch', () => {
  const lampCar = { ...model('redbull_rb17', 'track'), wiper: true,
    anchors: { headlights: [[-0.9, 0.52, -2.09], [0.9, 0.52, -2.09]] } };
  const g = new Game({ track, cars, models: [lampCar], sampler: { height: () => 0 }, input: null, setEvening: null });
  const packed = [];
  g.renderer = { sunSin: 0.5, time: 0, rain: 0 };
  g.lights = { clearDynamic() { packed.length = 0; }, addDynamic(l) { packed.push(structuredClone(l)); }, dynFree() { return 32 - packed.length; } };
  g.start({ car: lampCar.id, cars: 2, playerSlot: 1, laps: 1 });
  const read = () => { g.update(0); return packed.filter(l => l.kind === 2).map(l => l.owner); };
  assert.deepEqual(read(), []);
  g.roadControls.handle({ lamps: true }, 0);
  assert.deepEqual(read(), [1, 1]);
  const [a, b] = packed;
  assert.ok(Math.abs(Math.hypot(...a.pos.map((v, i) => b.pos[i] - v)) - 1.8) < 1e-5);
  for (let i = 0; i < 3; i++) assert.ok(Math.abs(b.pos[i] - a.pos[i] - 1.8 * a.right[i]) < 1e-5);
  g.renderer.sunSin = -0.1;
  g.roadControls.handle({ lamps: true }, 0);
  assert.deepEqual(read(), [-1], 'only the rival still projects light');
  g.roadControls.handle({ lamps: true }, 0);
  assert.deepEqual(read(), [1, 1, -1]);
});

test('each rear strip follows the brake and its own mount without duplicating the warning lamp', () => {
  const g = game();
  g.start({ car: 'ferrari_499p', cars: 1, playerSlot: 0, laps: 1 });
  g.renderer = { sunSin: -0.1, time: 0, rain: 1 };
  g.update(0);
  const packed = [], rs = g.rs[0], warning = [0, 0.4, 2.2];
  g.camera.world.set(rs.pos, 12);
  g.carModels = [{ anchors: { taillights: [[-0.8, 0.5, 2], [0.8, 0.5, 2], warning], rainLight: warning } }];
  const render = (brake, free = 8) => {
    packed.length = 0;
    g.race.player.brake = brake;
    rs.lamp = 1;
    g._rearLights({ addDynamic(l) { packed.push(structuredClone(l)); }, dynFree() { return free; } }, 1);
    return packed.filter(l => l.tailCar === 0);
  };
  const [a, b] = render(0);
  assert.equal(packed.filter(l => l.rainCar === 0).length, 1);
  assert.equal(packed.length, 3);
  assert.ok(Math.abs(Math.hypot(...a.pos.map((v, i) => b.pos[i] - v)) - 1.6) < 1e-5);
  assert.ok(render(1)[0].cd > a.cd * 4);
  assert.equal(render(1, 2).length, 0);
});

test('tyre speed changes the sizes and cross sections of wet spray at constant swept volume', () => {
  const g = game();
  g.start({ car: 'ferrari_499p', cars: 1, playerSlot: 0, laps: 1 });
  g.renderer = { rain: 1, wind: [0, 0, 0] };
  const car = g.race.player;
  car.reset(120, 0, 55);
  g.camera.world.set(car.pos, 12);
  const wheel = car.wheels[0];
  wheel.contact = true;
  wheel.surface = 0;
  function emit(tread, wet, quality) {
    g.wet = wet;
    wheel.omega = tread / wheel.radius;
    const fx = g.fx = new Particles();
    fx.setQuality(quality);
    g._effects(1 / 30);
    const out = {};
    for (let j = 0; j < fx.ne; j++) {
      const e = fx.em.subarray(j * 24, (j + 1) * 24);
      const end = j + 1 === fx.ne ? fx.spawn : fx.em[(j + 1) * 24 + 7];
      out[e[3]] = { amount: (end - e[7]) * e[19], scale: e[e[3] === 1 ? 20 : 23] };
    }
    return out;
  }
  const slow = emit(10, 1, 'low'), fast = emit(70, 1, 'ultra');
  assert.equal(spraySizeScale(-10), spraySizeScale(10));
  assert.equal(spraySizeScale(180), 1);
  assert.equal(spraySizeScale(0), 1.74);
  for (const kind of [1, 10, 11, 15]) {
    assert.ok(slow[kind].scale > fast[kind].scale);
    assert.equal(fast[kind].scale, 1);
    // Ballistic records carry volume directly. Suspended records carry extinction area (3 V / D).
    const volume = e => kind === 1 ? e.amount : e.amount * e.scale * ({ 10: 40e-6, 11: 250e-6, 15: 900e-6 })[kind] / 3;
    assert.ok(volume(fast[kind]) > 0);
    assert.ok(Math.abs(volume(slow[kind]) / volume(fast[kind]) - 1) < 1e-5);
  }
  assert.deepEqual(emit(70, 0, 'high'), {});
});

test('the spray sheet emits every wet tick with the same total area across frame rates and quality', () => {
  const fx = new Particles(), speed = 78;
  for (const mode of [0, 1, 2]) {
    for (const quality of ['low', 'high', 'ultra']) {
      fx.setQuality(quality);
      for (const hz of [20, 30, 60, 144]) {
        fx.ne = fx.spawn = 0;
        let area = 0;
        for (let i = 0; i < hz; i++) {
          const first = fx.spawn, offset = fx.ne * 24;
          fx.media(0, 0, 0, 0, 0, speed, [0, 0, 1], [0, 1, 0], [1, 0, 0], 0.2, 0.7, 1, [], 12,
            mode, 1, 0.01 / hz, speed / hz);
          assert.equal(fx.em[offset + 3], 15);
          assert.ok(fx.spawn > first);
          area += fx.em[offset + 19] * (fx.spawn - first);
        }
        assert.ok(Math.abs(area - 3 * 0.01 * 0.13 / (mode === 1 ? 900e-6 : 450e-6)) < 1e-5);
      }
    }
  }
});

test('rear light spill tapers at dusk and remains visible overnight', () => {
  assert.equal(rearLampScale(0.5), 1);
  assert.ok(rearLampScale(0.5) > rearLampScale(0) && rearLampScale(0) > rearLampScale(-0.25));
  assert.ok(rearLampScale(-0.25) > 0);
});
