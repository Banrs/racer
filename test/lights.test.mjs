import test from 'node:test';
import assert from 'node:assert/strict';
import { gpu } from '../src/gpu/device.js';
import { TERRAIN } from '../src/world/terrain/terraingen.js';
import { Lights, LIGHTS_PER_CELL } from '../src/render/lights.js';

// A 64 m light grid (4 x 4 cells of 16 m) on a mock device that keeps the last upload of each buffer.
function setup(t) {
  const prev = { device: gpu.device, usage: globalThis.GPUBufferUsage, terrain: { ...TERRAIN } };
  globalThis.GPUBufferUsage = { COPY_SRC: 1, COPY_DST: 2, INDEX: 4, VERTEX: 8, UNIFORM: 16, STORAGE: 32 };
  const writes = new Map();
  gpu.device = {
    createBuffer: (desc) => ({ label: desc.label, size: desc.size, getMappedRange: () => new ArrayBuffer(desc.size), unmap() {}, destroy() {} }),
    queue: { writeBuffer: (buf, off, data) => writes.set(buf.label, data) },
  };
  Object.assign(TERRAIN, { nearSize: 64, nearOrigin: [0, 0] });
  t.after(() => {
    gpu.device = prev.device;
    globalThis.GPUBufferUsage = prev.usage;
    for (const k of Object.keys(TERRAIN)) delete TERRAIN[k];
    Object.assign(TERRAIN, prev.terrain);
  });
  return writes;
}

// The lamp ids of cell (cx, cz) as the shaders read them: 16-bit, two to a u32, low half first.
function cellIds(cells, dim, cx, cz) {
  const W = LIGHTS_PER_CELL / 2, base = (cz * dim + cx) * W, out = [];
  for (let k = 0; k < LIGHTS_PER_CELL; k++) out.push((cells[base + (k >> 1)] >>> ((k & 1) * 16)) & 0xffff);
  return out;
}

test('Lights.build packs each cell all-day lamps first, then strongest first, padded with 0xffff', (t) => {
  const writes = setup(t);
  const lights = new Lights();
  const flood = (cd) => ({ pos: [24, 10, 24], at: [24, 0, 24], color: [1, 1, 1], cd, range: 30 });
  lights.addStatic(flood(1000));                                                                // 0: weak floodlight
  lights.addStatic(flood(5000));                                                                // 1: strong floodlight
  lights.addStatic({ pos: [24, 5, 24], kind: 0, color: [1, 1, 1], cd: 100, range: 20, always: true });   // 2: work light
  lights.build();
  const cells = writes.get('light-cells');
  assert.ok(cells instanceof Uint32Array);
  assert.equal(cells.length, 4 * 4 * LIGHTS_PER_CELL / 2);
  assert.deepEqual(cellIds(cells, 4, 1, 1), [2, 1, 0, ...Array(LIGHTS_PER_CELL - 3).fill(0xffff)]);
  assert.deepEqual(cellIds(cells, 4, 3, 3), Array(LIGHTS_PER_CELL).fill(0xffff));   // out of every lamp's reach
  assert.equal(lights.anyAlways, true);
});

test('Lights.build keeps the strongest lamps of a full cell', (t) => {
  const writes = setup(t);
  const lights = new Lights();
  const n = LIGHTS_PER_CELL + 6, cds = [];
  for (let i = 0; i < n; i++) cds.push(100 + ((i * 17) % n) * 10);   // distinct, in no particular order
  for (const cd of cds) lights.addStatic({ pos: [24, 10, 24], kind: 0, color: [1, 1, 1], cd, range: 30 });
  lights.build();
  const want = cds.map((cd, i) => [cd, i]).sort((a, b) => b[0] - a[0]).slice(0, LIGHTS_PER_CELL).map(([, i]) => i);
  assert.deepEqual(cellIds(writes.get('light-cells'), 4, 1, 1), want);
  assert.equal(lights.anyAlways, false);
});
