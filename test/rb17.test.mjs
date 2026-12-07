import { test } from 'node:test';
import assert from 'node:assert/strict';
import { makeCarParams, WEATHER_GRIP } from '../src/sim/params.js';
import { Car, makeRenderState } from '../src/sim/vehicle.js';
import { buildRB17Car } from '../src/world/cars/rb17.js';
import { ZONE } from '../src/world/carslot.js';

test('RB17 full build produces non-empty finite geometry with unit normals and valid articulations', async () => {
  const model = await buildRB17Car();
  for (const [name, mesh] of [
    ['body', model.body], ['lampCovers', model.lampCovers], ['glazing', model.glazing],
    ['wheel', model.wheel], ['wheelRear', model.wheelRear],
  ]) {
    assert.ok(mesh.indices.length > 0 && mesh.zones.length > 0, `${name} non-empty`);
    assert.ok(mesh.positions.every(Number.isFinite), `${name} finite positions`);
    assert.ok(mesh.normals.every(Number.isFinite), `${name} finite normals`);
    for (let i = 0; i < mesh.zones.length; i++) {
      const l = Math.hypot(mesh.normals[i * 3], mesh.normals[i * 3 + 1], mesh.normals[i * 3 + 2]);
      assert.ok(Math.abs(l - 1) < 1e-3, `${name} vertex ${i} unit normal (${l})`);
    }
  }
  assert.ok(model.articulations.length >= 10);
  for (const a of model.articulations) {
    assert.ok(Number.isInteger(a.part) && a.part > 0 && a.part <= 11, `valid part ${a.part}`);
  }
});

test('RB17 rear safety light has its own lens and follows track conditions', async () => {
  const model = await buildRB17Car({ sections: ['rear'] });
  const { positions, zones, parts } = model.body;
  const stations = new Set();
  let nearestLens = Infinity, loopTop = -Infinity, lensBottom = Infinity;
  for (let i = 0; i < zones.length; i++) {
    const x = positions[3 * i], y = positions[3 * i + 1];
    if (zones[i] === ZONE.TAILLIGHT) {
      assert.ok(Math.abs(x) > .6);
      stations.add(Math.sign(x));
    }
    if (zones[i] === ZONE.TOWSTRAP) loopTop = Math.max(loopTop, y);
    if (zones[i] === ZONE.RAINLIGHT) {
      const z = positions[3 * i + 2];
      const anchor = model.anchors.rainLight;
      nearestLens = Math.min(nearestLens, Math.hypot(x - anchor[0], y - anchor[1], z - anchor[2]));
      lensBottom = Math.min(lensBottom, y);
      assert.equal(parts[i], 0);
    }
  }
  assert.deepEqual(stations, new Set([-1, 1]));
  assert.ok(nearestLens < .001, 'the rain light anchor sits on the centre lens');
  assert.ok(Number.isFinite(loopTop) && loopTop < lensBottom, 'the dyed recovery loop sits below the lens');

  const car = new Car(null, makeCarParams()), state = makeRenderState();
  car.model = model;
  for (const [weather, expected] of [['clear', 0], ['drying', 1], ['rain', 1]]) {
    car.p.tire.mu = car.p.dryTireMu * WEATHER_GRIP[weather];
    for (const brake of [0, 1]) {
      car.brake = brake;
      assert.equal(car.sampleRender(1, state).lamp, expected, weather);
    }
  }
  car.model = { class: 'lmh', anchors: {} };
  assert.equal(car.sampleRender(1, state).lamp, 0);
});
