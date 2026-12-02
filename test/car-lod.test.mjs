import test from 'node:test';
import assert from 'node:assert/strict';
import { m4 } from '../src/core/math.js';
import { gpu } from '../src/gpu/device.js';
import { carLod } from '../src/render/carlod.js';
import { Cars } from '../src/render/cars.js';

test('near cars and projected opponents select body and wheel detail across render scales', (t) => {
  const device = gpu.device;
  t.after(() => { gpu.device = device; });
  gpu.device = { queue: { writeBuffer() {} } };

  // Far car, chase subject, near opponent, and an opponent near the edge of the view.
  const positions = [[0, 0, -56], [0, 0, -8], [0, 0, -16], [23, 0, -38]];
  const cars = new Cars({ dims: {}, wheel: { zones: [], positions: [] } }, positions.length);
  const wheels = Array(4).fill({ steer: 0, spin: 0, pos: [0, 0, 0] });
  positions.forEach((pos, i) => cars.set(i, { pos, quat: [0, 0, 0, 1], wheels }, 0, 0));
  const view = { world: m4.create(), proj: m4.create(), pos: [0, 0, 0], data: [], planes: [], planeCount: 0 };
  view.proj[5] = 2;
  for (const [outH, height, expected] of [
    [360, 126, [2, 0, 0, 2]],
    [1080, 378, [2, 0, 0, 1]],
    [1080, 1080, [2, 0, 0, 1]],
    [1080, 1620, [1, 0, 0, 1]],
  ]) {
    view.height = height;
    cars.prepare({ outH, shadows: { views: [] } }, view);
    assert.deepEqual(positions.map((_, i) => cars.lod[i * 2]), expected);
  }
});

test('distance and projected size have separate entry and exit thresholds', () => {
  assert.equal(carLod(17, 20, 2), 2);
  assert.equal(carLod(18, 20, 0), 0);
  assert.equal(carLod(19, 20, 0), 2);
  assert.equal(carLod(30, 250, 2), 0);
  assert.equal(carLod(30, 225, 0), 0);
  assert.equal(carLod(30, 224, 0), 1);
  assert.equal(carLod(40, 80, 1), 1);
  assert.equal(carLod(40, 80, 2), 2);
});
