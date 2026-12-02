import test from 'node:test';
import assert from 'node:assert/strict';
import { m4 } from '../src/core/math.js';
import { gpu } from '../src/gpu/device.js';
import { V } from '../src/render/common.js';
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

test('far shadow cascades use car LOD 2 while near cascades keep 0 or 1', (t) => {
  const device = gpu.device;
  t.after(() => { gpu.device = device; });
  gpu.device = { queue: { writeBuffer() {} } };

  const cars = new Cars({ dims: {}, wheel: { zones: [], positions: [] } }, 2);
  const wheels = Array(4).fill({ steer: 0, spin: 0, pos: [0, 0, 0] });
  cars.set(0, { pos: [0, 0, -5], quat: [0, 0, 0, 1], wheels }, 0, 0);
  cars.set(1, { pos: [0, 0, -40], quat: [0, 0, 0, 1], wheels }, 0, 0);
  const data = new Float32Array(V.sunDir + 4);
  data[V.sunDir + 3] = 1;
  const view = { world: m4.create(), proj: m4.create(), pos: [0, 0, 0], height: 1080, data, planes: [], planeCount: 0 };
  view.proj[5] = 2;
  const shadowViews = Array.from({ length: 4 }, () => ({ planes: [], planeCount: 0 }));
  cars.prepare({ outH: 1080, shadows: { views: shadowViews } }, view);

  // Near cascades (v=1,2): car 0 uses LOD 0, car 1 uses LOD 1.
  assert.deepEqual(cars.runs[1], [0, 0, 1, 1, 1, 1]);
  assert.deepEqual(cars.runs[2], [0, 0, 1, 1, 1, 1]);
  // Far cascades (v=3,4): both cars use LOD 2 and coalesce into one run.
  assert.deepEqual(cars.runs[3], [2, 0, 2]);
  assert.deepEqual(cars.runs[4], [2, 0, 2]);
});

test('hasGlazing checks only main-frustum runs for optics-bearing models', (t) => {
  const device = gpu.device;
  t.after(() => { gpu.device = device; });
  gpu.device = { queue: { writeBuffer() {} } };

  const models = [
    { dims: {}, wheel: { zones: [], positions: [] } },
    { dims: {}, wheel: { zones: [], positions: [] } },
  ];
  const cars = new Cars(models, 2);
  cars.setModel(0, 0);
  cars.setModel(1, 1);
  cars.lensPipeline = {};
  cars.slots = [{ optics: [] }, { optics: [{}] }];
  const wheels = Array(4).fill({ steer: 0, spin: 0, pos: [0, 0, 0] });
  cars.set(0, { pos: [0, 0, -10], quat: [0, 0, 0, 1], wheels }, 0, 0);
  cars.set(1, { pos: [0, 0, 20], quat: [0, 0, 0, 1], wheels }, 0, 0);

  // Single frustum plane: -z >= 0 (keeps z <= 0, culls car 1 at z = +20 behind camera).
  const view = { world: m4.create(), proj: m4.create(), pos: [0, 0, 0], height: 1080, data: [], planes: new Float32Array([0, 0, -1, 0]), planeCount: 1 };
  view.proj[5] = 2;
  cars.prepare({ outH: 1080, shadows: { views: [] } }, view);
  assert.equal(cars.hasGlazing(), false);

  // Bring the optics-bearing car into the main frustum.
  cars.set(1, { pos: [0, 0, -15], quat: [0, 0, 0, 1], wheels }, 0, 0);
  cars.prepare({ outH: 1080, shadows: { views: [] } }, view);
  assert.equal(cars.hasGlazing(), true);
});
