// The race session (src/game/game.js) without a renderer: field building, the HUD's delta to the best lap, the results.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Particles, rearLampScale, spraySizeScale } from '../src/render/particles.js';
import { sweptFilm } from '../src/world/track/drainage.js';
import { waterAt } from '../src/sim/weather.js';
import { wetRoadGrip } from '../src/sim/tire.js';
import { CAR_FERRARI_499P } from '../src/world/cars/ferrari_499p.js';
import { course, gamesOn, model } from './helpers.mjs';

const track = await course('arvenne');
const game = await gamesOn(track);
const { raceSeed, startSetting } = await import('../src/game/game.js');     // (once gamesOn has set up window)

test('temperatures and pressures use a forecast set without fitting it to a wear-free car', () => {
  const g = game(), opt = { car: 'ferrari_296gt3', cars: 1, laps: 1 };
  for (const [weather, type] of [['clear', 'soft'], ['drying', 'inter'], ['storm', 'wet']]) {
    g.start({ ...opt, weather });
    assert.equal(g.instruments.fallback.compound.id, type);
    assert.equal(g.race.player.tyres, undefined);
  }
  g.start({ ...opt, weather: 'rain', tyres: 'hard' });
  assert.equal(g.race.player.tyres.compound.id, 'hard');
  assert.equal(g.instruments.fallback, null);
});

test('tyres and spray use drainage at each axle, including spray on a remote car', () => {
  const g = game();
  g.start({ car: 'ferrari_499p', cars: 1, laps: 1, playerSlot: 0, weather: 'storm', seed: 11 });
  const { race } = g, { player: c, h, weather } = race, rate = weather.rateAt(0);
  c.reset(735, 0, 80);
  c.tire.wet = 0.72;
  c.aiActive = false;
  c.step(h, rate);
  const films = c.wheels.map((w, i) => {
    const sf = w.surf, film = sweptFilm(track.drainage.at(sf, sf.d), rate, 1);
    assert.equal(w.wetK, wetRoadGrip(1, waterAt(c.line, sf, 1), c.tyres, i, w.surface, Math.abs(w.vl), film));
    return film;
  });
  assert.ok(new Set(films).size === 4 && new Set(c.wheels.map(w => w.wetK)).size > 1);
  g.camera.world.set(c.pos, 12);
  Object.assign(g.renderer, { wetness: 1, rainRate: rate, rain: 1 });
  g.fx.wind = [0, 0, 0];
  g._effects(1 / 60);
  const mean = values => values.reduce((a, b) => a + b) * 0.25;
  assert.ok(Math.abs(g.sprayDepths[0] - mean(films)) < 1e-9);
  c.remote = true;
  const remote = c.wheels.map(w => {
    w.surf.d = NaN; // the remote packet doesn't include local wheel samples
    const loc = track.locate(w.cx, w.cz, c.trackHint, {});
    return sweptFilm(track.drainage.at(loc, loc.d), rate, 1);
  });
  g._effects(1 / 60);
  assert.ok(Math.abs(g.sprayDepths[0] - mean(remote)) < 1e-9);
});

test('the sun follows elapsed race time through a reset, pause and rewind', () => {
  let sky;
  const g = game({ setEvening: t => { sky = t; } });
  const session = { car: 'ferrari_499p', cars: 2, playerSlot: 0, laps: 2, timeOfDay: 'dusk', seed: 7 };
  g.start(session);
  const [rise, set] = g.sunArc;
  assert.equal(sky, rise);
  g.skipFormation();
  g.update(0);
  // A rolling field can cross the green line part-way through a step.
  assert.ok(g.race.time >= 0 && g.race.time <= g.race.h);
  assert.equal(sky, rise + (set - rise) * (g.race.time / g.sunDuration));
  g.race.time = g.sunDuration / 2;
  g.update(0);
  const half = sky;
  assert.ok(Math.abs(half - (rise + set) / 2) < 1e-8);
  g.player.reset(track.length * 0.8, 0, 50);
  g.paused = true;
  g.update(0.5);
  assert.equal(sky, half);
  g.race.time /= 2;
  g.update(0);
  assert.ok(Math.abs(sky - (rise + 0.25 * (set - rise))) < 1e-8);
  g.start({ ...session, duration: 900 });
  g.skipFormation();
  g.race.time = 450;
  g.update(0);
  assert.equal(sky, half);
  g.race.time = 908;
  g.update(0);
  assert.equal(sky, set);
});

test('mixed fields of small grids start, the player within their own class', () => {
  const g = game();
  // (each start plans a racing line per class, about a second: the cases that went wrong)
  for (const [car, n, slot] of [['ferrari_499p', 4, 3], ['ferrari_499p', 8, 0], ['redbull_rb17', 16, 15], ['redbull_rb17', 4, 3]]) {
    g.start({ car, cars: n, playerSlot: slot, field: 'mixed', laps: 1 });
    const pl = g.race.player, grid = g.carModels.map((m) => m.class[0]).join('');
    assert.ok(pl, `${car} ${n} cars, slot ${slot}: a player`);
    assert.match(grid, /^f+l+$/, `${car} ${n} cars: F1 cars first, then Le Mans cars`);
    assert.equal(grid[pl.index], car === 'redbull_rb17' ? 'f' : 'l', `${car} ${n} cars, slot ${slot}: the player's class (${grid}, at ${pl.index})`);
  }
});

test('a race started from the menu draws its own seed, so no two share a weather timeline', () => {
  const seeds = new Set();
  for (let i = 0; i < 50; i++) { const s = raceSeed(); assert.ok(Number.isInteger(s) && s > 0 && s <= 0x7fffffff); seeds.add(s); }
  assert.ok(seeds.size > 45, 'a new seed each time');
  // the seed reaches the race's weather: two seeds, two timelines; the same seed, the same one
  const g = game(), timeline = (seed) => { g.start({ car: 'redbull_rb17', cars: 2, playerSlot: 1, laps: 1, weather: 'changeable', seed }); return [...g.race.weather.rate]; };
  const [a, b] = [...seeds];
  assert.notDeepEqual(timeline(a), timeline(b));
  assert.deepEqual(timeline(a), timeline(a));
});

test('a race whose weather moves runs from its first frame', () => {
  const g = game();
  g.start({ car: 'ferrari_499p', cars: 6, playerSlot: 5, laps: 1, weather: 'changeable', seed: 3 });
  assert.ok(g.race.liveGrip);
  g.update(1 / 60, null);
  assert.ok(g.race.tick > 0);
});

test('after a standing start the delta to the best lap stays continuous through lap 2', () => {
  const g = game();
  g.start({ car: 'redbull_rb17', cars: 2, playerSlot: 1, start: 'standing', laps: 3 });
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
  assert.equal(startSetting(['gt3'], true, 20), 'startLM', 'GT3 cars race with Le Mans cars');
  const g = game(), starts = { startF1: 'standing', startLM: 'rolling' };
  for (const [car, field, n] of [['ferrari_499p', 'mixed', 1], ['ferrari_499p', 'mixed', 3], ['redbull_rb17', 'same', 1]]) {
    g.start({ car, cars: n, playerSlot: 0, field, laps: 1, ...starts });
    const key = startSetting([car === 'redbull_rb17' ? 'f1' : 'lmh'], field === 'mixed', n);
    assert.equal(g.race.start, starts[key], `${car}, ${field}, ${n} cars: the race follows ${key}`);
    assert.equal(key, g.carModels.some((m) => m.class === 'f1') ? 'startF1' : 'startLM', `${car}, ${field}, ${n} cars: the setting for the field as it is`);
  }
  // a network race: the drivers' own cars count
  const humans = [{ slot: 0, name: 'A', car: 'ferrari_499p' }, { slot: 1, name: 'B', car: 'redbull_rb17' }];
  g.start({ car: 'ferrari_499p', cars: 2, playerSlot: 0, heroSlot: 0, humans, field: 'same', laps: 1, ...starts });
  assert.equal(g.race.start, 'standing');
});

test('with the controls off a start waits for the driver, and a race under way runs on', () => {
  const g = game(), dt = 1 / 20;
  const run = (seconds, on) => { g.inputEnabled = on; for (let i = 0; i < seconds / dt; i++) g.update(dt); };
  // a grid: the lights wait through the intro; past the green the race goes on behind the results
  g.start({ car: 'redbull_rb17', cars: 2, playerSlot: 1, start: 'standing', laps: 1 });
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
  g.start({ car: 'redbull_rb17', cars: 2, playerSlot: 1, start: 'formation', laps: 1 });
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
  assert.ok(Math.abs(d0 + g.track.def.flyingDistance) < 1e-4);
  run(2, false);
  assert.equal(race.tick, 0);
  assert.equal(race.player.raceDist, d0, 'the run-up waits for the driver');
  run(0.5, true);
  t0 = race.time;
  assert.ok(t0 > 0.4);
  run(2, false);
  assert.ok(Math.abs(race.time - t0 - 2) < 0.01, `2 s with the controls off: the session clock moved ${(race.time - t0).toFixed(2)} s`);
});

test('a restart releases the rear view while the new intro holds the car', () => {
  const g = game(), opts = { car: 'redbull_rb17', hotlap: true, seed: 7 };
  g.start(opts);
  g.update(1 / 60, { lookBack: true });
  assert.ok(g.camera.lookBack);
  g.paused = true; g.inputEnabled = false;
  g.start(opts);
  g.update(1 / 60);
  assert.equal(g.race.tick, 0);
  assert.equal(g.camera.lookBack, false);
});

test('the Le Mans overview holds its place when the grid clock starts', async () => {
  const g = (await gamesOn(track, [CAR_FERRARI_499P]))();
  g.inputEnabled = false;
  g.start({ car: CAR_FERRARI_499P.id, cars: 2, start: 'lemans', seed: 7 });
  const eye = g.camera.eye.slice();
  g.inputEnabled = true;
  g.update(1 / 60);
  assert.ok(eye[1] > 500);
  assert.ok(Math.hypot(...g.camera.eye.map((v, i) => v - eye[i])) < 0.1);
});

test('a wet formation lap clears water under the tyres and keeps the rear warning on', () => {
  const g = game();
  g.start({ car: 'redbull_rb17', cars: 2, start: 'formation', weather: 'changeable', seed: 6 });
  const { water, rate, rain, grip } = g.race.weather.sample(0);
  assert.ok(grip < 0.8 && g.race.weather.gripHi > 0.95);
  assert.ok(g.race.cars.every(c => c.tire.wet === grip));
  Object.assign(g.renderer, { wetness: water, rainRate: rate, rain });
  for (let i = 0; i < 50; i++) g.update(0.1);
  assert.ok(g.race.cars.every(c => c.wheels.every(w => w.contact)));
  assert.ok(g.sprayDepths.every(depth => depth > 0));
  assert.equal(g.rs[0].lamp, 1);
  g.skipFormation(); g.update(0);
  assert.equal(g.race.phase, 'grid');
  assert.equal(g.rs[0].lamp, 1);
});

test('results: a car still running has no time, and the page follows the classification until it is final', () => {
  const g = game();
  g.start({ car: 'redbull_rb17', cars: 4, playerSlot: 3, laps: 2 });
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
});

test('The two projectors follow the rendered car and its Auto, On and Off switch', async () => {
  const lampCar = { ...model('redbull_rb17', 'track'), wiper: true,
    anchors: { chase: [0, 0.7, 0], headlights: [[-0.9, 0.52, -2.09], [0.9, 0.52, -2.09]] } };
  const packed = [], lights = { clearDynamic() { packed.length = 0; }, addDynamic(l) { packed.push(structuredClone(l)); }, dynFree() { return 32 - packed.length; } };
  const g = (await gamesOn(track, [lampCar], { lights }))();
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
  g.renderer.sunSin = -0.1; g.renderer.rain = 1;
  g.update(0);
  const packed = [], rs = g.rs[0], warning = [0, 0.4, 2.2];
  g.camera.eye.set(rs.pos);
  g.carModels = [{ anchors: { taillights: [[-0.8, 0.5, 2], [0.8, 0.5, 2], warning], rainLight: warning } }];
  const render = (brake, free = 8) => {
    packed.length = 0;
    g.race.player.brake = brake;
    rs.lamp = 1;
    g.lights = { addDynamic(l) { packed.push(structuredClone(l)); }, dynFree() { return free; } };
    g._rearLights(1);
    return packed.filter(l => l.tailCar === 0);
  };
  const [a, b] = render(0);
  assert.equal(packed.filter(l => l.rainCar === 0).length, 1);
  assert.equal(packed.length, 3);
  assert.ok(Math.abs(Math.hypot(...a.pos.map((v, i) => b.pos[i] - v)) - 1.6) < 1e-5);
  assert.ok(render(1)[0].cd > a.cd * 4);
  assert.equal(render(1, 3).length, 2, 'the centre warning light counts once');
  assert.equal(render(1, 2).length, 0, 'keep the pair together');
});

test('tyre speed changes the sizes and cross sections of wet spray at constant swept volume', () => {
  const g = game();
  g.start({ car: 'ferrari_499p', cars: 1, playerSlot: 0, laps: 1 });
  g.renderer.rain = 1;
  const car = g.race.player;
  car.reset(120, 0, 55);
  g.camera.world.set(car.pos, 12);
  const wheel = car.wheels[0];
  wheel.contact = true;
  wheel.surface = 0;
  function emit(tread, wet, quality) {
    g.renderer.wetness = wet;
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

test('a distant car trails the same plume at any frame rate', () => {
  const plume = (hz, wet) => {
    const g = game();
    g.start({ car: 'ferrari_499p', cars: 1, playerSlot: 0, laps: 1 });
    g.renderer.rain = 1;
    g.renderer.wetness = wet;
    const car = g.race.player, fx = g.fx = new Particles();
    car.reset(120, 0, 70);
    for (const w of car.wheels) { w.contact = true; w.surface = 0; }
    g.camera.world.set([car.pos[0] - 200, car.pos[1], car.pos[2]], 12);
    let area = 0, puffs = 0, speed = 0;
    for (let i = 0; i < hz; i++) {
      for (let k = 0; k < 3; k++) car.pos[k] += car.vel[k] / hz;
      fx.ne = fx.spawn = 0;
      g._effects(1 / hz);
      if (!fx.ne) continue;
      assert.equal(fx.ne, 1);
      area += fx.em[19] * fx.spawn; puffs += fx.spawn; speed = Math.hypot(fx.em[4], fx.em[5], fx.em[6]);
    }
    return { area, puffs, speed };
  };
  for (const wet of [1, 0.28]) {                       // (a soaked track, and one so nearly dry that a frame's share is tiny)
    const at60 = plume(60, wet);
    assert.ok(at60.area > 0 && Math.abs(at60.speed - 17.5) < 0.01, `${at60.area} m^2 at ${at60.speed} m/s`);
    for (const hz of [30, 45, 144, 240]) {
      const p = plume(hz, wet);
      assert.ok(Math.abs(p.area / at60.area - 1) < 0.02, `wet ${wet}, ${hz} fps: ${p.area.toFixed(3)} m^2 a second against ${at60.area.toFixed(3)}`);
      assert.ok(Math.abs(p.puffs - at60.puffs) <= 1, `${hz} fps: ${p.puffs} puffs against ${at60.puffs}`);
      assert.ok(Math.abs(p.speed - at60.speed) < 0.01, `${hz} fps: ${p.speed} m/s against ${at60.speed}`);
    }
  }
});

test('rear light spill tapers at dusk and remains visible overnight', () => {
  assert.equal(rearLampScale(0.5), 1);
  assert.ok(rearLampScale(0.5) > rearLampScale(0) && rearLampScale(0) > rearLampScale(-0.25));
  assert.ok(rearLampScale(-0.25) > 0);
});

test('preparing a field can yield without changing the live session or visible cars', () => {
  const g = game();
  g.start({ car: 'ferrari_499p', cars: 3, seed: 1 });
  const old = g.race, signals = g.renderer.signals;
  const job = g.prepare({ car: 'redbull_rb17', start: 'formation', cars: 12, seed: 88 });
  let step = job.next(), yielded = 0;
  while (!step.done) {
    assert.equal(g.race, old);
    assert.equal(g.renderer.signals, signals);
    assert.equal(g.cars.visible, 3);
    yielded++;
    step = job.next();
  }
  assert.ok(yielded > 10);
  g.enter(step.value);
  assert.equal(g.cars.visible, 12);
  assert.equal(g.race.phase, 'formation');
  assert.equal(g.race.seed, 88);
});

test('the 296 timer measures to the line while the tower counts down to the grid', async () => {
  const car = 'ferrari_296gt3', other = 'redbull_rb17';
  const make = await gamesOn(track, [model(car, 'gt3'), model(other, 'f1')]), g = make();
  g.start({ car, start: 'formation', cars: 2, playerSlot: 0, seed: 7,
    humans: [{ car, slot: 0, name: 'A' }, { car: other, slot: 1, name: 'B' }] });
  const c = g.race.player;
  let near = 1e6, far = 0, remaining = Infinity;
  for (let i = 0; i < 10 * 30; i++) {
    g.update(1 / 30, null);
    const s = g.snapshot();
    assert.equal(s.phase, 'formation');
    assert.ok(s.formationLeft < remaining && s.formationLeft > track.length * 0.9);
    remaining = s.formationLeft;
    near = Math.min(near, s.startDistance);
    if (c.raceDist > 20) far = Math.max(far, s.startDistance);
    assert.equal(s.lapTime, 0);
  }
  assert.ok(near < 0.5 && far > 60);
  g.skipFormation();
  assert.equal(g.snapshot().formationLeft, 0);
});
