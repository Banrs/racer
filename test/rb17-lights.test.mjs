import { test } from 'node:test';
import assert from 'node:assert/strict';
import { isDeepStrictEqual } from 'node:util';
import { makeCarParams } from '../src/sim/params.js';
import { Weather } from '../src/sim/weather.js';
import { Car, makeRenderState } from '../src/sim/vehicle.js';
import { buildRB17Car } from '../src/world/cars/rb17.js';
import { ZONE } from '../src/world/carslot.js';
import { buildCarLods } from '../src/render/carlod.js';

test('rebuilding the forebody preserves the headlamp housings and lenses', () => {
  const first = buildRB17Car({ sections: ['forebody'] });
  const next = buildRB17Car({ sections: ['forebody'] });
  for (const key of ['body', 'lampCovers']) {
    assert.ok(first[key]?.positions.length && isDeepStrictEqual(first[key], next[key]), key);
  }
});

test('RB17 keeps the two light guides separate from the outer LED cores at all distances', () => {
  const { body } = buildRB17Car({ sections: ['forebody'] });
  for (const { positions, indices, zones } of buildCarLods(body)) {
    for (const side of [-1, 1]) {
      let inside = Infinity, outside = 0, nearestCore = Infinity;
      for (const v of indices) {
        const x = positions[3 * v] * side;
        if (x <= 0) continue;
        if (zones[v] === ZONE.DRL) { inside = Math.min(x, inside); outside = Math.max(x, outside); }
        if (zones[v] === ZONE.HEADLIGHT) nearestCore = Math.min(x, nearestCore);
      }
      assert.ok(inside < 0.25 && outside > 0.82, 'the light guide spans the forebody');
      assert.ok(nearestCore > outside && nearestCore < 0.87, 'the projector bank begins past the guide');
    }
  }
});

test('RB17 rear safety light has its own lens and follows track conditions', () => {
  const model = buildRB17Car({ sections: ['rear'] });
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
    car.tire.wet = new Weather(weather).gripAt(0);
    for (const brake of [0, 1]) {
      car.brake = brake;
      assert.equal(car.sampleRender(1, state).lamp, expected, weather);
    }
  }
  car.model = { class: 'lmh', anchors: {} };
  assert.equal(car.sampleRender(1, state).lamp, 0);
});
