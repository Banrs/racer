// Weather that moves (sim/weather.js) and the race's tyres and rivals following it.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Weather, gripOf, waterHeld } from '../src/sim/weather.js';
import { Race } from '../src/sim/race.js';
import { vTerminal, pupilOf, CAP_VOLUME, MIN_RESOLVED, PANE_BINS, PaneRain } from '../src/render/rainPhysics.js';
import { lensRays } from '../src/render/lens.js';
import { LensWater } from '../src/render/windscreen.js';
import { faintest, reachOf } from '../src/render/rain.js';
import { TIME_OF_DAY } from '../src/core/sun.js';
import { Volumetrics } from '../src/render/volumetrics.js';
import { LANES, REFERENCE_FILM, sweptFilm } from '../src/world/track/drainage.js';
import { course } from './helpers.mjs';

test('lens quadrature follows Snell and Fresnel and measures the outgoing solid angle', () => {
  const data = lensRays(), n = data.length / 8;
  const turn = r => Math.asin(r) - Math.asin(0.75 * r);
  for (let j = 0; j < n; j++) {
    const [dx, dy, dz, transmission, x, y, m, area] = data.subarray(8 * j, 8 * (j + 1));
    const r = Math.hypot(x, y), delta = turn(r), h = 1e-6;
    assert.ok(Math.abs(m - r * r + 0.5) < 1e-7);
    assert.ok(Math.abs(Math.hypot(dx, dy, dz) - 1) < 1e-7);
    assert.ok(Math.abs(dz - Math.cos(delta)) < 1e-6 && Math.abs(dx * y - dy * x) < 1e-7 && dx * x + dy * y < 0);
    const sum = Math.asin(r) + Math.asin(0.75 * r);
    const reflect = 0.5 * ((Math.sin(delta) / Math.sin(sum)) ** 2 + (Math.tan(delta) / Math.tan(sum)) ** 2);
    assert.ok(Math.abs(transmission + reflect - 1) < 1e-6);
    const band = Math.PI * (Math.cos(turn(r - h)) - Math.cos(turn(r + h))) / (2 * h * r * n);
    assert.ok(Math.abs(area / band - 1) < 1e-5);
  }
});

test('fall speeds interpolate the measured size intervals and meet the fine-mist and large-drop limits', () => {
  for (const [mm, speed] of [[0, 0], [0.04, 0.0432], [0.1, 0.27], [0.25, 0.945], [1, 4.03],
    [1.1, 4.335], [2, 6.49], [2.2, 6.835], [5.6, 9.16], [5.7, 9.165], [5.8, 9.17], [8, 9.17]]) {
    assert.ok(Math.abs(vTerminal(mm) - speed) < 1e-9, mm + ' mm');
  }
});

test('a streak is drawn as far off as it can be seen, and no more of them than the tier holds', () => {
  const blur = 0.42 * 2 * 0.52 / 1080, tau = 0.25 / 50;
  for (const [r, a] of [[0.5e-3, 4], [0.5e-3, 70], [1.5e-3, 8], [3e-3, 9]]) {
    // the coverage at the middle of a streak at the distance of reachOf is the least one drawn
    const z = reachOf(r, a, blur, 0.002), sg = blur * z;
    assert.ok(Math.abs(0.5 * r * r / (sg * Math.hypot(sg, tau * a)) / 0.002 - 1) < 1e-6);
    assert.ok(reachOf(r, a * 2, blur, 0.002) < z && reachOf(r, a, blur, 0.004) < z && reachOf(r * 1.5, a, blur, 0.002) > z);
  }
  const falling = [0.35, 0.5, 0.7, 1, 1.5, 3].map((mm, i) => [mm * 1e-3, 900 / 2.2 ** i, [0, -3 - i, 0]]);
  const rushing = falling.map(([r, n, v]) => [r, n, [0, v[1], -70]]);
  let last = 0;
  for (const cap of [100000, 250000, 500000, 1000000]) {
    const still = faintest(0.92, 0.52, blur, falling, 0.4, cap), fast = faintest(0.92, 0.52, blur, rushing, 1.2, cap);
    assert.ok(still.count <= cap && fast.count <= cap && still.count > 0.5 * Math.min(cap, last || cap));
    // at speed each streak is fainter, so fewer are in reach and a tier has less to leave out
    assert.ok(fast.faint <= still.faint && fast.faint >= 0.002);
    last = still.count;
  }
});

test('water picked up by a tyre follows fall, drainage length, rainfall and residual wetness', () => {
  const at = (run, fall = 0.03) => ({ run, fall }), uphill = sweptFilm(at(2), 10, 1), downhill = sweptFilm(at(8), 10, 1);
  assert.ok(Math.abs(downhill / uphill - 4 ** 0.43) < 1e-6);
  assert.ok(Math.abs(sweptFilm(at(8), 20, 1) / downhill - 2 ** 0.59) < 1e-6);
  assert.ok(sweptFilm(at(8, 0.01), 10, 1) > downhill);
  assert.equal(sweptFilm(at(5), 0, 0.5), REFERENCE_FILM * 0.25);
  assert.equal(sweptFilm(at(5), 21, 0), 0);
});

test('rain runs down the road it falls on: more of it the lower the place, and none lost on the way', async () => {
  for (const id of ['spa', 'arvenne']) {
    const track = await course(id), { rows, run, across } = track.drainage, low = [], high = [];
    assert.ok(run.every((m) => m > 0 && m <= 120));
    for (let j = 0; j < rows; j++) {
      const fall = across[j * LANES + 6];
      if (Math.abs(fall) < 0.03) continue;
      const [a, b] = fall > 0 ? [1, LANES - 2] : [LANES - 2, 1];      // (it rises to the left with the lane's number)
      low.push(run[j * LANES + a]); high.push(run[j * LANES + b]);
    }
    const mean = (x) => x.reduce((s, v) => s + v, 0) / x.length;
    assert.ok(low.length > 100 && mean(low) > 2.5 * mean(high), `${id}: ${mean(low)} m against ${mean(high)}`);
    const f = track.frame(700.25), here = track.drainage.at(f, 0);
    assert.ok(here.run > 0 && Math.abs(here.fall - Math.hypot(f.slope, f.grade)) < 0.02);
  }
});

test('lens integrates headwind, spray and rain at the same rate across frame times', () => {
  function collect(hz, sign = 1, spray = 4e-7) {
    const camera = [1,0,0,0, 0,1,0,0, 0,0,sign,0];
    const car = { vel: [0, 0, -48], accel: [3, 0, 0] };
    const lens = new LensWater();
    let events = 0;
    for (let i = 0; i <= 3 * hz; i++) {
      lens.set(1, 48, 1 / hz, 'lens', 'nose', spray, 10, 0.003, camera, car);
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

test('a field-of-view change crops the same cover, and only the eye responds to light', () => {
  const lens = new LensWater();
  const set = (mode, fov, pupil) => {
    lens.set(1, 35, 1 / 60, mode, 'open', 0, 10, pupil, null, null, null, fov, 1 / 200);
    const u = lens.u;
    return { area: u[0] * u[1], crop: u[22], shutter: u[23], radius: u[47] };
  };
  const e = { exposure: 0.00001 };
  const bright = pupilOf(e), dark = pupilOf({ ...e, post: { meteredE: 1 } });
  assert.ok(dark > bright * 2);
  const day = set('visor', 1.04, bright);
  lens.reset = false;
  const night = set('visor', 0.65, dark);
  assert.equal(day.area, night.area);
  assert.ok(!lens.reset && night.crop < day.crop);
  assert.ok(Math.abs(night.radius / day.radius - dark / bright) < 1e-6);
  const pod = set('lens', 1.04, bright);
  assert.ok(lens.reset && pod.area < day.area);
  assert.equal(pod.radius, set('lens', 0.65, dark).radius);
  assert.ok(Math.abs(pod.radius - (1 - 0.021 / 40) * 0.0034 / 5.6) < 1e-9);
  assert.ok(Math.abs(pod.shutter - 1 / 200) < 1e-9);
});

test('wind, stochastic arrivals and local forces on the camera use simulation time', () => {
  function advance(hz) {
    const l = new LensWater();
    const car = { vel: [0,0,-43], accel: [0,0,0] };
    const pose = [1,0,0,0, 0,1,0,0, 0,0,1,0], wind = [5,0,0];
    l.set(1, 43, 0, 'lens', 'pod', 0, 7.5, 0.004, pose, car, wind);
    l.reset = false;
    car.accel[0] = 8;
    for (let i = 0; i < hz; i++) l.set(1, 43, 1 / hz, 'lens', 'pod', 0, 7.5, 0.004, pose, car, wind);
    const u = l.u;
    assert.ok(Math.abs(u[20] - 2.6) < 1e-6 && Math.abs(u[36] + 8 * (1 - Math.exp(-1 / 0.12))) < 2e-6);
    return [u[40], u[41], u[43], u[52] + u[51]];
  }
  assert.deepEqual(advance(30), advance(120));
});

test('lens pauses, drains and never overlays the enclosed cockpit', () => {
  const lens = new LensWater();
  lens.set(1, 45, 1/30, 'lens', 'nose');
  assert.ok(lens.active);
  lens.reset = false;
  const seed = lens.seed;
  lens.set(1, 45, 0, 'lens', 'nose');
  assert.equal(lens.seed, seed);
  lens.set(0, 0, 1/30, 'lens', 'nose');
  assert.ok(lens.active);
  for (let i = 0; i < 300; i++) lens.set(0, 0, 1/30, 'lens', 'nose');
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

test('the still kinds keep the grip the Weather setting always had', () => {
  for (const [kind, grip] of [['clear', 1], ['drying', 0.93], ['rain', 0.78]]) assert.equal(new Weather(kind, 7).gripAt(0), grip, kind);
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

const track = await course('arvenne');

const changeable = (more = {}) => {
  let seed = 1, W;
  while (!((W = new Weather('changeable', seed)).gripHi - W.gripLo > 0.1)) seed++;
  const race = new Race({ track, carCount: 4, models: Array(4).fill({ class: 'f1' }), weather: 'changeable', seed, playerSlot: -1, ...more });
  // the wettest moment and the driest
  let tWet = 0, tDry = 0;
  for (let t = 0; t < 3600; t += 5) { if (W.gripAt(t) < W.gripAt(tWet)) tWet = t; if (W.gripAt(t) > W.gripAt(tDry)) tDry = t; }
  return { race, W, at: (t) => { race.time = t; race._weatherGrip(); }, tWet, tDry };
};

test('a changeable race scales every tyre with the water and moves every driver\'s plans with it', () => {
  // (a person's car too: the AI drives it while they are away)
  const { race, W, at, tWet, tDry } = changeable({ playerSlot: 0 });
  assert.ok(race.liveGrip);
  const car = race.cars[2], plans = () => race.cars.flatMap((c) => [c.ai.profile.slice(), c.ai.late.slice()]);
  at(tDry);
  const dry = plans();
  assert.ok(Math.abs(car.tire.mu / car.p.tire.mu - W.gripAt(tDry)) < 1e-6);
  if (W.gripAt(tDry) > 0.999) assert.ok(!car._wetSafetyLight());
  at(tWet);
  const wet = plans();
  assert.ok(Math.abs(car.tire.mu / car.p.tire.mu - W.gripAt(tWet)) < 1e-6);
  assert.ok(car._wetSafetyLight(), 'the rain light comes on in the wet');
  // the wet plan is no faster anywhere, and slower through the corners
  dry.forEach((hi, k) => {
    let slower = 0;
    hi.forEach((v, i) => { assert.ok(wet[k][i] <= v + 1e-3); if (wet[k][i] < v * 0.97) slower++; });
    assert.ok(slower > hi.length * 0.1, `car ${k >> 1}, ${k & 1 ? 'late-braking' : 'usual'} plan`);
  });
  at(tDry);
  assert.deepEqual(plans(), dry, 'and back');
});

test('a storm\'s tyres follow its gusts, and its plans stand', () => {
  const race = new Race({ track, carCount: 2, playerSlot: -1, weather: 'storm', seed: 7 }), car = race.cars[1], W = race.weather;
  const plan = car.ai.profile.slice(), seen = new Set();
  for (let t = 0; t < 600; t += 20) {
    race.time = t; race._weatherGrip();
    const g = car.tire.mu / car.p.tire.mu;
    assert.ok(Math.abs(g - W.gripAt(t)) < 2e-4 && Math.abs(g - 0.73) < 0.01, `${g} at ${t} s`);
    seen.add(g);
  }
  assert.ok(seen.size > 5, 'the grip moves');
  assert.deepEqual(car.ai.profile, plan);
});

test('a driver\'s plan is within 0.2 % of the lap of the profile made for them', () => {
  const { race } = changeable({ carCount: 12, models: Array.from({ length: 12 }, (_, i) => ({ class: i < 6 ? 'f1' : 'lmh' })) });
  for (const line of race.lines.values()) {
    const ais = race.cars.filter((c) => c.line === line).map((c) => c.ai), ai = ais[2];
    const [lo, hi] = line.range[0];
    assert.ok(ai._grip0 > lo && ai._grip0 < hi, 'a middle driver');
    race._setGrip(race.grip);
    for (const [plan, brake] of [[ai.profile, ai._brake0], [ai.late, ai._brake0 * ai.lateK]]) {
      const lap = line.lapTime(line.makeProfile({ grip: ai._grip0, brake }));
      assert.ok(Math.abs(line.lapTime(plan) / lap - 1) < 0.002, `${line.lapTime(plan)} against ${lap}`);
    }
  }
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
  for (const { arc } of Object.values(TIME_OF_DAY)) for (const t of arc) {
    vol.setClock(t); assert.equal(vol.valleyFog, 0, `a dry race at ${t} has no fog bank on the track`);
  }
});
