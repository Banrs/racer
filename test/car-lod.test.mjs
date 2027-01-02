import test from 'node:test';
import assert from 'node:assert/strict';
import { m4 } from '../src/core/math.js';
import { gpu } from '../src/gpu/device.js';
import { V } from '../src/render/common.js';
import { carLod, carLevel, PACK_LOD, shadowIndices } from '../src/render/carlod.js';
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
    [360, 126, [1, 0, 0, 1]],
    [1080, 378, [1, 0, 0, 1]],
    [1080, 1620, [1, 0, 0, 0]],
  ]) {
    view.height = height;
    cars.prepare({ outH, shadows: { views: [] } }, view);
    assert.deepEqual(positions.map((_, i) => cars.lod[i * 2]), expected);
  }
});

test('distance and projected size have separate entry and exit thresholds', () => {
  assert.equal(carLod(17, 10, 2), 2);
  assert.equal(carLod(18, 10, 0), 0);
  assert.equal(carLod(19, 10, 0), 2);
  assert.equal(carLod(30, 135, 2), 0);
  assert.equal(carLod(30, 120, 0), 0);
  assert.equal(carLod(30, 119, 0), 1);
  assert.equal(carLod(40, 17, 1), 1);
  assert.equal(carLod(40, 17, 2), 2);
});

test('dense opponents keep full detail at close range and high magnification', () => {
  assert.equal(carLevel(1, 0, 3, 1080, 2, true), 0);
  assert.equal(carLevel(7, 7, 3, 736, PACK_LOD, true), 0);
  assert.equal(carLevel(12, 12, 3, 3240, 0, true), 0);
  assert.equal(carLevel(12, 12, 3, 1080, 0, false), 0);
  assert.equal(carLevel(12, 12, 3, 1080, 0, true), PACK_LOD);
  assert.equal(carLevel(8.6, 8.6, 3, 1080, PACK_LOD, true), PACK_LOD);
  assert.equal(carLevel(8.6, 8.6, 3, 1080, 0, true), 0);
  assert.equal(carLevel(32, 32, 3, 1080, PACK_LOD, true), 1);
});

test('the driven car takes full detail immediately, even mid-fade or far from a low-resolution camera', () => {
  const cars = new Cars({ dims: {}, wheel: { zones: [], positions: [] } }, 3);
  cars.slots = [{ lods: [[], [], [], []] }];
  cars.bodyFade = new Float32Array(cars.body.length);
  cars.wheelFade = new Float32Array(cars.wheels.length);
  const wheels = Array(4).fill({ steer: 0, spin: 0, pos: [0, 0, 0] });
  const view = { world: m4.create(), proj: m4.create(), pos: [0, 0, 0], height: 180 };
  const renderer = { outH: 360, dt: 1 / 60 };
  for (const [i, z] of [-12, -12, -100].entries()) {
    cars.set(i, { pos: [0, 0, z], quat: [0, 0, 0, 1], wheels }, 0, 0);
  }
  cars.cabinCar = 1;
  cars._selectLods(renderer, view);
  assert.deepEqual([...cars.lod], [PACK_LOD, 1, 0, 0, 2, 1]);
  view.pos[2] = -95;
  cars._selectLods(renderer, view);
  assert.ok(cars.fades.fading(2));
  assert.equal(cars.lod[2], 0);
  cars.cabinCar = 2;
  view.pos[2] = 0;
  cars._selectLods(renderer, view);
  assert.equal(cars.lod[2], PACK_LOD, 'the previous subject gets ordinary distance selection again');
  assert.deepEqual([...cars.lod.slice(4)], [0, 0]);
  assert.equal(cars.fades.fading(2), false);
  assert.equal(cars.body[2 * 48 + 26], 0);
  assert.equal(cars.wheels[4 * 48 + 26], 2);
  assert.equal(cars.wheels[10 * 48 + 26], 2);
});

test('shadow indices weld seams, discard collapsed and duplicate faces and keep moving panels independent', () => {
  const mesh = {
    positions: new Float32Array([0,0,0, 0,1,0, 0,0,1, 0,0,0, 0,0,0]),
    zones: new Uint8Array(5), parts: new Uint8Array([0,0,0,0,1]),
    levels: [new Uint32Array([0,1,2, 2,1,3, 3,0,1, 4,1,2])],
  };
  assert.deepEqual([...shadowIndices(mesh, 0.1, false, false)], [0,1,2, 4,1,2]);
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

test('one optical run batches every surface and leaves only the cockpit canopy to the rain mask', () => {
  const calls = [], optics = { canopy: 6, indexCount: 15 };
  const cars = new Cars({ dims: {}, wheel: { zones: [], positions: [] }, interiorCut: true }, 4);
  cars.slots = [{ lensPipeline: {}, lensGroups: [], optics }];
  cars.runs = [[0, 0, 4]];
  const draw = () => cars.drawGlazing({ setPipeline() {}, setBindGroup() {}, setVertexBuffer() {}, setIndexBuffer() {},
    drawIndexed(...args) { calls.push(args); } }, { atmo: {}, main: {}, textures: {} });
  cars.interior = -1;
  draw();
  assert.deepEqual(calls.splice(0), [[15, 4, 0, 0, 0]]);
  cars.interior = 2;
  draw();
  assert.deepEqual(calls.splice(0), [[15, 2, 0, 0, 0], [9, 1, 6, 0, 2], [15, 1, 0, 0, 3]]);
  cars.interior = 0;
  optics.canopy = 15;
  draw();
  assert.deepEqual(calls, [[15, 3, 0, 0, 1]]);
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
  cars.slots = [{ optics: [] }, { lensPipeline: {}, optics: [{}] }];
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
