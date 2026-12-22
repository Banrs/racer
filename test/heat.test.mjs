// The hot gas behind the exhausts (render/heat.js): what is handed to the picture, and from where.
import test from 'node:test';
import assert from 'node:assert/strict';
import { gpu } from '../src/gpu/device.js';

globalThis.GPUBufferUsage ??= { UNIFORM: 64, COPY_DST: 8, STORAGE: 128, COPY_SRC: 4 };
const sent = [];
gpu.device = { createBuffer: (d) => ({ ...d, destroy() {} }), queue: { writeBuffer: (b, o, data, at, n) => sent.push(Array.from(data.subarray(at, at + n))) } };
const { Heat, MAX_PLUMES } = await import('../src/render/heat.js');
const at = (x) => ({ pos: [x, 0, 0], quat: [0, 0, 0, 1] }), pipe = [[0, 0.5, 2]];
const settle = (h, load, speed, x = 0) => { for (let i = 0; i < 120; i++) { h._count = 0; h.car(0, at(x), pipe, load, speed, 1 / 60); } };

test('a plume starts at the exhaust, seen from the camera, and runs aft', () => {
  const h = new Heat(); settle(h, 1, 80); h.commit(1, 2, 3, 0);
  const [n, , , , x, y, z, , ax, ay, az, bend] = sent.at(-1);
  assert.equal(n, 1); assert.deepEqual([x, y, z].map((v) => +v.toFixed(3)), [-1, -1.5, -1]);
  assert.ok(Math.abs(ax) < 1e-6 && Math.abs(ay) < 0.01 && az > 2 && bend > 0);
});
test('a hard-worked engine throws a longer, hotter plume than one idling, whose gas rises', () => {
  const read = (load, speed) => { const h = new Heat(); settle(h, load, speed); h.commit(0, 0, 0, 0); return sent.at(-1).slice(8, 12); };
  const away = read(1, 6), idle = read(0, 0), flat = read(1, 80);
  assert.ok(away[2] > idle[2] && away[3] > idle[3]); assert.ok(idle[1] > 0.2 && flat[1] < 0.01);
  // (at speed its eddies average out within one exposure)
  assert.ok(flat[2] > away[2] && flat[3] < 0.2 * away[3]);
});
test('of a full grid the nearest are kept, none beyond reach, and the last are cleared once', () => {
  const h = new Heat();
  for (let i = 19; i >= 0; i--) h.car(i, at(i * 4), pipe, 1, 60, 1 / 60);
  h.commit(0, 0, 0, 0);
  const d = sent.at(-1); assert.equal(d[0], MAX_PLUMES);
  assert.deepEqual(Array.from({ length: MAX_PLUMES }, (_, k) => d[4 + 8 * k] / 4), [0, 1, 2, 3, 4, 5, 6, 7]);
  h.car(0, at(500), pipe, 1, 60, 1 / 60); h.commit(0, 0, 0, 0); assert.equal(sent.at(-1)[0], 0);
  const calls = sent.length; h.commit(0, 0, 0, 0); assert.equal(sent.length, calls);
});
test('switched off (Low quality) there is nothing to see', () => {
  const h = new Heat(); h.on = false; h.car(0, at(0), pipe, 1, 60, 1 / 60); h.commit(0, 0, 0, 0);
  assert.ok(sent.at(-1)[0] === 0);
});
