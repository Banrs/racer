// Weather that moves (sim/weather.js) and the race's tyres and rivals following it.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Weather, gripOf, waterHeld } from '../src/sim/weather.js';
import { WEATHER_GRIP } from '../src/sim/params.js';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';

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
  assert.ok(ai.planLo && ai.planHi && ai.profile === ai.plan);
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
