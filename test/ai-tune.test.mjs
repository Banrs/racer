// The AI drivers and hybrid deployment are tuned per car: each model has its own limits and deploy map,
// every car drives a clean solo lap, and a one-lap hotlap uses its full store over that lap.
import test from 'node:test';
import assert from 'node:assert/strict';
import { course } from './helpers.mjs';
import { Race, carParams } from '../src/sim/race.js';
import { CAR_CATALOG } from '../src/world/carassets.js';

const track = await course('arvenne');
const IDS = ['redbull_rb17', 'ferrari_499p', 'ferrari_sf26', 'ferrari_296gt3', 'alpenglow_arete_gt3'];
const model = (id) => CAR_CATALOG.find((c) => c.id === id);
const solo = (id, more) => new Race({ track, carCount: 1, playerSlot: -1, difficulty: 0.92, laps: 2, models: [model(id)], flyingStart: { distance: 400 }, ...more });

test('every car has its own AI limits and, if hybrid, its own one-lap deploy setting', () => {
  for (const id of IDS) {
    const p = carParams(model(id));
    assert.ok(p.aiLimit && p.aiLimit.brake > 0.8 && p.aiLimit.brake <= 0.92, id + ' brake');
    assert.ok(p.aiLimit.grip >= 1 && p.aiLimit.grip <= 1.05, id + ' grip');
    if (p.boostPower > 0) {
      assert.ok(p.deploy.lap < p.deploy.value && p.deploy.value < 2, id + ' race map spends more than half a store');
      assert.ok(p.deploy.reserve > 0, id + ' keeps a reserve in a fight');
    }
  }
});

test('every car’s AI driver completes a clean solo flying lap', () => {
  for (const id of IDS) {
    const race = solo(id), car = race.cars[0];
    let respawns = 0;
    for (let i = 0; i < 60 * 150 && car.lapTimes.length < 1; i++) {
      race.step(1 / 60, null);
      for (const e of race.events) if (e.type === 'respawn') respawns++;
      race.clearEvents();
    }
    assert.equal(car.lapTimes.length, 1, id + ' finished its lap');
    assert.equal(respawns, 0, id + ' stayed on the road');
    assert.ok(car.lapTimes[0] > 30 && car.lapTimes[0] < 140, id + ' lap time ' + car.lapTimes[0]);
  }
});

test('a hotlap starts the timed lap with a full store and spends it over the single lap', () => {
  const id = 'ferrari_sf26';
  const hot = solo(id, { hotlap: true }), c = hot.cars[0];
  let eLine = null;
  for (let i = 0; i < 60 * 150 && c.lapTimes.length < 1; i++) {
    const before = c.raceDist;
    hot.step(1 / 60, null); hot.clearEvents();
    if (before < 0 && c.raceDist >= 0) eLine = c.boostEnergy;
  }
  assert.equal(c.lapTimes.length, 1);
  assert.equal(c.hotlap, true);
  assert.ok(eLine > 0.995, 'full at the line: ' + eLine);
  assert.ok(c.boostEnergy < 0.3, 'one-lap map leaves little: ' + c.boostEnergy.toFixed(2));
  const race = solo(id), r = race.cars[0];
  for (let i = 0; i < 60 * 150 && r.lapTimes.length < 1; i++) { race.step(1 / 60, null); race.clearEvents(); }
  assert.ok(c.lapTimes[0] < r.lapTimes[0], `hotlap ${c.lapTimes[0].toFixed(2)} vs race map ${r.lapTimes[0].toFixed(2)}`);
  assert.ok(r.boostEnergy > c.boostEnergy, 'the race map saves charge');
});
