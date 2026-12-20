// Weather that moves (sim/weather.js) and the race's tyres and rivals following it.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Weather, gripOf, waterHeld } from '../src/sim/weather.js';
import { WEATHER_GRIP } from '../src/sim/params.js';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';
import { REFERENCE_FILM, sweptFilm, CAP_VOLUME, MIN_RESOLVED, PANE_BINS, PaneRain } from '../src/render/rainPhysics.js';
import { LensWater } from '../src/render/windscreen.js';
import { rainBudget, streakBudget, classShare } from '../src/render/rain.js';
import { Volumetrics } from '../src/render/volumetrics.js';

test('dense rain consolidates the small drops continuously, retaining the large drops and light showers', () => {
  for (const cap of [150000, 400000, 800000, 1500000]) {
    let last = [1, 1, 1, 1, 1, 1];
    for (let i = 0; i <= 80; i++) {
      const rate = i / 4;
      const shares = last.map((_, bin) => classShare(bin, rate, cap));
      for (let bin = 0; bin < shares.length; bin++) {
        const p = shares[bin];
        assert.ok(p >= 0.16 && p <= last[bin] && last[bin] - p < 0.05);
        if (rate <= 1.5 || bin >= 4) assert.equal(p, 1);
        if (bin) assert.ok(p >= shares[bin - 1]);
        assert.ok(p <= classShare(bin, rate, 1500000));
      }
      last = shares;
    }
    assert.ok(last[0] < 0.5 && last[3] > 0.8);
  }
});

test('faint streak sampling leaves sparse rain intact and preserves integrated opacity through the fade', () => {
  assert.equal(streakBudget(1, -1, false), 3e-4);
  const limit = streakBudget(25, -0.4, false);
  assert.ok(streakBudget(25, 0.5, false) < limit);
  assert.ok(streakBudget(25, -0.4, true) < limit);
  assert.ok(limit < 0.008);
  for (const peak of [3e-4, 0.001, 0.0025, limit * 0.99, limit, 0.2]) {
    const p = Math.min(1, peak / limit), s = 0.45 * Math.min(p, 1 - p);
    let sum = 0;
    for (let k = 0; k < 65536; k++) {
      const rank = (k + 0.5) / 65536;
      const x = p === 1 ? 1 : Math.min(1, Math.max(0, (p - rank + s) / (2 * s)));
      const gain = x * x * (3 - 2 * x) / p;
      if (peak >= limit) assert.equal(gain, 1);
      sum += gain;
    }
    assert.ok(Math.abs(sum / 65536 - 1) < 1e-6);
  }
});

test('water picked up by a tyre follows bank, drainage length, rainfall and residual wetness', () => {
  const flat = { hw: 5, slope: 0, grade: 0, edgeShift: 0.7 };
  const bank = { ...flat, slope: 0.03 };
  const uphill = sweptFilm(bank, 3.7, 10, 1);
  const downhill = sweptFilm(bank, -2.3, 10, 1);
  assert.ok(Math.abs(downhill / uphill - 4 ** 0.43) < 1e-6);
  assert.ok(Math.abs(sweptFilm(bank, -2.3, 20, 1) / downhill - 2 ** 0.59) < 1e-6);
  assert.ok(Math.abs(sweptFilm(flat, 3.7, 10, 1) - sweptFilm(flat, -2.3, 10, 1)) < 1e-9);
  assert.equal(sweptFilm(flat, 0, 0, 0.5), REFERENCE_FILM * 0.25);
  assert.equal(sweptFilm(flat, 0, 21, 0), 0);
});

test('lens integrates headwind, spray and rain at the same rate across frame times', () => {
  function collect(hz, sign = 1, spray = 4e-7) {
    const camera = [1,0,0,0, 0,1,0,0, 0,0,sign,0];
    const car = { vel: [0, 0, -48], accel: [3, 0, 0] };
    const lens = new LensWater();
    let events = 0;
    for (let i = 0; i <= 3 * hz; i++) {
      lens.set(1, 48, 1 / hz, 'lens', 'chase', spray, 10, 0.003, camera, car);
      if (i > 0) events += lens.u[44];
      lens.reset = false; // the GPU consumes reset at the end of each frame
    }
    assert.ok(Math.abs(lens.u[36] + 3) < 1e-6);
    return events;
  }
  const n = collect(30);
  assert.ok(n > 0 && Math.abs(n - collect(120)) <= 1);
  assert.ok(collect(60, -1) < n * 0.1);
  assert.ok(collect(30, 1, 0) < n);
});

test('lens pauses, drains and never overlays the enclosed cockpit', () => {
  const lens = new LensWater();
  lens.set(1, 45, 1/30, 'lens', 'chase');
  assert.ok(lens.active);
  lens.reset = false;
  const seed = lens.seed;
  lens.set(1, 45, 0, 'lens', 'chase');
  assert.equal(lens.seed, seed);
  lens.set(0, 0, 1/30, 'lens', 'chase');
  assert.ok(lens.active);
  for (let i = 0; i < 300; i++) lens.set(0, 0, 1/30, 'lens', 'chase');
  assert.ok(!lens.active);
  lens.set(1, 35, 1/30, 'visor', 'glass', 4e-7);
  assert.ok(!lens.active);
  lens.set(1, 35, 1/30, 'visor', 'open', 4e-7);
  assert.ok(lens.active && lens.reset);
});

test('a horizontal collector recovers the rainfall rate, and a tilted one its projected area', () => {
  const rain = new PaneRain(), bins = new Float32Array(4 * PANE_BINS);
  for (const rate of [0, 0.1, 1, 10, 40, 100]) {
    for (const ny of [0, 0.38, 0.925, 1]) {
      rain.integrate(bins, rate, 0.9, 0, ny, 0.5);
      const expected = rate * 1e6 / 3600 * 0.9 * ny * 0.5;
      assert.ok(Math.abs(rain.volume - expected) < 1e-7);
      assert.ok(rain.fineVolume <= rain.volume);
    }
  }
  rain.integrate(bins, 10, 0.9, -12, 1, 1);
  assert.equal(rain.volume, 0, 'outgoing trajectories hit the back face');
  rain.integrate(bins, 10, 0.9, 5, 0, 1);
  const { expected, volume } = rain;
  rain.integrate(bins, 10, 0.9, 10, 0, 1);
  assert.ok(expected > 0 && volume > 0);
  assert.equal(rain.expected, expected * 2);
  assert.equal(rain.volume, volume * 2);
});

test('moving glass encounters more, finer drops with a frame-rate independent size distribution', () => {
  const rain = new PaneRain(), bins = new Float32Array(4 * PANE_BINS);
  rain.integrate(bins, 10, 0.875, 0, 0.925, 1);
  const still = rain.volume / rain.expected;
  rain.integrate(bins, 10, 0.875, 20 * 0.38, 0.925, 1);
  assert.ok(rain.volume / rain.expected < still);
  assert.ok(rain.fineVolume > 0 && rain.fineArea > 0);
  const target = rain.volume * 10;
  const run = (hz) => {
    rain.reset();
    const counts = new Uint32Array(PANE_BINS);
    let water = 0;
    for (let frame = 0; frame < 10 * hz; frame++) {
      rain.integrate(bins, 10, 0.875, 20 * 0.38, 0.925, 1 / hz);
      let n = 0;
      for (let i = 0; i < PANE_BINS; i++) {
        const end = bins[4 * i], radius = bins[4 * i + 1] * 1000;
        counts[i] += end - n;
        n = end;
        const v = CAP_VOLUME * radius ** 3;
        assert.ok(v >= Math.PI * MIN_RESOLVED ** 3 / 6);
        assert.ok(Math.abs(v / bins[4 * i + 2] - 1) < 1e-6);
      }
      assert.equal(n, rain.events);
      water += rain.resolvedVolume + rain.fineVolume;
    }
    // At most one deferred event per cohort over the whole interval.
    let bound = 0;
    for (let i = 0; i < PANE_BINS; i++) bound += bins[4 * i + 2];
    assert.ok(Math.abs(water - target) < bound);
    return counts;
  };
  const counts = run(60);
  for (const hz of [24, 30, 120]) assert.deepEqual(run(hz), counts);
});

test('rain budgets allow room for the sweep and size-class fade before a camera cut', () => {
  for (const cap of [150000, 400000, 800000, 1500000]) {
    const still = rainBudget(0.92, 0.52, 1200, 0.1, cap);
    const moving = rainBudget(0.92, 0.52, 1200, 0.65, cap);
    const wide = rainBudget(1.44, 0.65, 1200, 0.65, cap);
    assert.ok(still.radius > moving.radius && moving.radius > wide.radius && wide.radius > 0.5);
    for (const view of [still, moving, wide]) assert.ok(view.planned * 1.125 < cap);
  }
});

test('the still kinds keep the grip the Weather setting always had', () => {
  for (const kind of ['clear', 'drying', 'rain', 'storm']) assert.ok(Math.abs(new Weather(kind, 7).gripAt(0) - WEATHER_GRIP[kind]) < 0.01, kind);
  assert.ok(Math.abs(waterHeld(10) - 0.85) < 0.01, '10 mm/h holds the rain setting\'s 0.85');
  assert.equal(gripOf(0), 1);
});

test('a timeline is the same on every machine, and a changeable race sees rain and a drying track', () => {
  for (const seed of [1, 2, 3, 4, 5, 6, 7, 8]) {
    const a = new Weather('changeable', seed), b = new Weather('changeable', seed);
    assert.deepEqual(a.sample(431.5), b.sample(431.5));
    assert.equal(a.strikes.length, b.strikes.length);
    let rained = false, dried = false, wMax = 0;
    for (let t = 0; t < 1800; t += 5) {
      const s = a.sample(t);
      if (s.rate > 1) rained = true;
      wMax = Math.max(wMax, s.water);
      if (wMax > 0.3 && s.water < wMax - 0.15 && s.rate === 0) dried = true;
    }
    assert.ok(rained && dried, 'seed ' + seed + ': it rains and dries within half an hour');
  }
});

test('lightning: a storm strikes every quarter minute or so, in order, none after a rewind', () => {
  const w = new Weather('storm', 11), s = w.strikesBetween(0, 600);
  assert.ok(s.length > 15 && s.length < 80, s.length + ' strikes in 10 min');
  for (let i = 1; i < s.length; i++) assert.ok(s[i].t >= s[i - 1].t);
  assert.equal(w.strikesBetween(600, 0).length, 0);
  assert.equal(new Weather('rain', 11).strikes.length, 0);
});

await prepareCircuit(circuitById('arvenne'));
const track = getTrack('arvenne');

test('a changeable race scales every tyre with the water and blends the rivals\' plans', () => {
  let seed = 1, W;
  while (!((W = new Weather('changeable', seed)).gripHi - W.gripLo > 0.1)) seed++;
  const race = new Race({ track, carCount: 4, models: Array(4).fill({ class: 'f1' }), weather: 'changeable', seed, playerSlot: -1 });
  assert.ok(race.liveGrip);
  const ai = race.cars[1].ai;
  assert.ok(race.planning && !ai.planLo, 'the wet plans are built after the race is made');
  assert.equal(race.prepare(), false);
  assert.ok(!race.planning && ai.planLo && ai.planHi && ai.profile === ai.plan);
  // the wet plan is no faster anywhere, and slower through the corners
  let slower = 0;
  for (let i = 0; i < ai.planLo.length; i++) { assert.ok(ai.planLo[i] <= ai.planHi[i] + 1e-3); if (ai.planLo[i] < ai.planHi[i] * 0.97) slower++; }
  assert.ok(slower > ai.planLo.length * 0.1);
  // jump the clock to the wettest moment and the driest: the tyres and the plan follow
  let tWet = 0, tDry = 0;
  for (let t = 0; t < 3600; t += 5) { if (W.gripAt(t) < W.gripAt(tWet)) tWet = t; if (W.gripAt(t) > W.gripAt(tDry)) tDry = t; }
  race.time = tWet; race._weatherGrip();
  const car = race.cars[2];
  assert.ok(Math.abs(car.tire.mu / car.p.dryTireMu - W.gripAt(tWet)) < 1e-6);
  assert.ok(car._wetSafetyLight(), 'the rain light comes on in the wet');
  for (let i = 0; i < ai.plan.length; i += 97) assert.ok(ai.plan[i] <= ai.planHi[i] + 1e-3);
  race.time = tDry; race._weatherGrip();
  assert.ok(Math.abs(car.tire.mu / car.p.dryTireMu - W.gripAt(tDry)) < 1e-6);
  if (W.gripAt(tDry) > 0.999) assert.ok(!car._wetSafetyLight());
});

test('the wet plans can be built a slice at a time, and a race that never asks builds them at its first step', () => {
  let seed = 1, W;
  while (!((W = new Weather('changeable', seed)).gripHi - W.gripLo > 0.1)) seed++;
  const make = () => new Race({ track, carCount: 4, models: Array(4).fill({ class: 'f1' }), weather: 'changeable', seed, playerSlot: -1 });
  const plans = (race) => race.cars.map((c) => [c.ai.planLo, c.ai.lateLo, c.ai.profile, c.ai._late]);
  const whole = make(), sliced = make(), never = make();
  const dry = whole.cars.map((c) => c.tire.mu);
  whole.prepare();
  // one slice per call (0 ms: each call builds one plan and stops)
  let calls = 0;
  while (sliced.prepare(0)) {
    calls++;
    assert.ok(sliced.planning);
    assert.ok(calls < 100);
  }
  assert.ok(calls >= 4, `several slices (${calls})`);
  assert.ok(!sliced.planning);
  assert.deepEqual(plans(sliced), plans(whole), 'the same plans either way');
  assert.deepEqual(sliced.cars.map((c) => c.tire.mu), dry, 'the tyres are back at the grip the race starts with');
  assert.deepEqual(whole.cars.map((c) => c.tire.mu), dry);
  // no prepare(): the first step builds them all before anything moves
  assert.ok(never.planning);
  never.step(1 / 60, null);
  assert.ok(!never.planning);
  assert.deepEqual(never.cars.map((c) => [c.ai.planLo, c.ai.lateLo]), whole.cars.map((c) => [c.ai.planLo, c.ai.lateLo]));
  // and a race whose weather holds still has none to build
  assert.ok(!new Race({ track, carCount: 2, models: Array(2).fill({ class: 'f1' }), weather: 'rain', seed, playerSlot: -1 }).planning);
});

test('the morning valley fog fades with the rain rather than switching off at a shower', () => {
  const vol = new Volumetrics();
  vol.setClock(5 - 24);                       // 05:00: the fog at its fullest
  assert.equal(vol.valleyFog, 1);
  // through a shower setting in and easing off (mm/h): the fog never jumps
  let prev = 1, least = 1;
  for (let i = 0; i <= 400; i++) {
    const rate = 4 * Math.sin(Math.PI * i / 400) ** 2;
    vol.setWeather(rate);
    assert.ok(Math.abs(vol.valleyFog - prev) < 0.05, `at ${rate.toFixed(2)} mm/h the fog moves ${Math.abs(vol.valleyFog - prev).toFixed(2)} in one step`);
    prev = vol.valleyFog; least = Math.min(least, prev);
  }
  assert.equal(least, 0, 'proper rain leaves none');
  assert.equal(prev, 1, 'and it is back when the rain has gone');
  vol.setWeather(0.3); assert.ok(vol.valleyFog > 0.5 && vol.valleyFog < 1, 'a light shower thins it');
  vol.setWeather(10); assert.equal(vol.valleyFog, 0, 'the Rain setting: none, as before');
  vol.setWeather(0); vol.setClock(0); assert.equal(vol.valleyFog, 0, 'and none in the evening, whatever the weather');
});
