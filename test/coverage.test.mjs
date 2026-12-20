import { test } from 'node:test';
import assert from 'node:assert/strict';
import { LOD_COUNT } from '../src/render/carlod.js';
import { gpu } from '../src/gpu/device.js';
import { CarCoverage, canFilterBody, partitionBody } from '../src/render/coverage.js';

test('coverage requires storage-compatible full-size rigid body indices and a legal dispatch', () => {
  const limits = { maxStorageBufferBindingSize: 4 << 20, maxComputeWorkgroupsPerDimension: 65535 };
  const body = { zones: { length: 80000 }, indices: new Uint32Array(600000) };
  const can = (model = {}, part = body, caps = limits) => canFilterBody(model, part, 32 * part.zones.length, caps);
  assert.ok(can());
  const split = { zones: { length: 150000 }, indices: new Uint32Array(450000) };
  assert.ok(can({}, split, { ...limits, maxStorageBufferBindingSize: 8 << 20 }));
  assert.ok(!can({}, split)); // its split vertices exceed this device's binding cap
  assert.ok(can({ articulations: [{ part: 1 }] }));
  assert.ok(!can({ headPart: 0, class: 'f1' }));
  assert.ok(!can({ wiper: { blade: 0 } }));
  assert.ok(!can({ articulations: [{ part: 0 }] }));
  assert.ok(!can({}, { ...body, indices: new Uint16Array(600000) }));
  assert.ok(!can({}, { ...body, zones: { length: 65536 } }));
  assert.ok(!can({}, { ...body, indices: body.indices.subarray(0, 599997) }));
  assert.ok(!can({}, body, { ...limits, maxComputeWorkgroupsPerDimension: 3124 }));
  assert.ok(!can({}, body, { ...limits, maxStorageBufferBindingSize: 2500000 }));
});

test('coverage reorders only the upload and keeps mixed triangles on the articulated path', () => {
  const indices = new Uint32Array([1, 0, 3, 2, 1, 0, 4, 3, 5, 0, 1, 2, 1, 4, 2]);
  const before = [...indices];
  const parts = new Uint8Array([0, 0, 0, 2, 1, 1]);
  const result = partitionBody({ indices, parts });
  assert.equal(result.rigidCount, 6);
  assert.deepEqual([...result.indices], [2, 1, 0, 0, 1, 2, 1, 0, 3, 4, 3, 5, 1, 4, 2]);
  assert.deepEqual([...indices], before);
  for (const uniform of [undefined, new Uint8Array(6), new Uint8Array(6).fill(1)]) {
    const body = partitionBody({ indices, parts: uniform });
    assert.equal(body.indices, indices);
    assert.equal(body.rigidCount, uniform?.[0] ? 0 : indices.length);
  }
});

test('dense bodies reuse scratch space and retain every instance when the budget fills', async t => {
  const old = { device: gpu.device, features: gpu.features };
  const keys = ['GPUBuffer', 'GPUTexture', 'GPUBufferUsage'];
  const saved = keys.map(k => globalThis[k]);
  t.after(() => {
    Object.assign(gpu, old);
    keys.forEach((k, i) => { if (saved[i] === undefined) delete globalThis[k]; else globalThis[k] = saved[i]; });
  });
  globalThis.GPUBuffer = class {};
  globalThis.GPUTexture = class {};
  globalThis.GPUBufferUsage = { STORAGE: 1, INDEX: 2, INDIRECT: 4, COPY_DST: 8 };
  let bytes = 0, groups = 0;
  gpu.device = {
    createBuffer(desc) {
      if (desc.label === 'car-visible') bytes += desc.size;
      return Object.assign(new GPUBuffer(), desc);
    },
    createBindGroup() { groups++; return {}; },
    queue: { writeBuffer(target, off, data) { target.args = [...data]; } },
  };
  gpu.features = new Set();
  assert.equal(await CarCoverage.create({}), null, 'fallback without indirect-first-instance');
  const mesh = { indexCount: 3_000_000, indexFormat: 'uint32', vb: new GPUBuffer(), ib: new GPUBuffer(), coverageSource: true };
  const slots = [{ lods: [[mesh]] }, { lods: [[]] }];
  const c = new CarCoverage({ count: 20, bodyBuf: new GPUBuffer(), slots }, [mesh, null], { getBindGroupLayout() {} });
  const view = { ubo: new GPUBuffer() };
  const enc = { beginComputePass() { return {
    setPipeline() {}, setBindGroup() {}, end() {},
    dispatchWorkgroups(n) { assert.equal(n, Math.ceil(mesh.indexCount / 192)); },
  }; } };
  c.prepare(enc, view, [1, 0, 3, LOD_COUNT, 3, 5]); // other LOD, other model
  assert.equal(bytes, 0);
  c.prepare(enc, view, [0, 1, 1]);
  assert.equal(bytes, mesh.indexCount * 4);
  c.prepare(enc, view, [0, 2, 1]);
  assert.equal(groups, 1);
  assert.equal(c.frame[1], null);
  assert.deepEqual(c.frame[2].draw.args, [0, 1, 0, 0, 2]);
  c.prepare(enc, view, [1, 2, 1], [0, 2, 1]);
  assert.equal(c.frame[2], null);
  const outgoing = [];
  c.draw({ setIndexBuffer() {}, drawIndexedIndirect(d) { outgoing.push(d.args[4]); } }, mesh, 2, 1, true);
  assert.deepEqual(outgoing, [2], 'filter the outgoing dense body');
  c.prepare(enc, view, [0, 2, 10]);
  assert.equal(c.outgoing[2], null);
  assert.ok(bytes <= 64 * 1024 * 1024);
  const drawn = [];
  let direct = 0;
  c.draw({
    setIndexBuffer() {},
    drawIndexedIndirect(draw) { drawn.push(draw.args[4]); },
    drawIndexed(n, count, offset, base, first) {
      direct++;
      assert.equal(n, mesh.indexCount);
      for (let i = 0; i < count; i++) drawn.push(first + i);
    },
  }, mesh, 2, 10);
  assert.equal(direct, 1);
  assert.deepEqual(drawn, [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);

  c.cars.cabinCar = 3;
  c.prepare(enc, view, [0, 2, 3]);
  assert.equal(c.frame[3], null);
  const mixed = [];
  c.draw({
    setIndexBuffer() {},
    drawIndexedIndirect(d) { mixed.push(['filtered', d.args[4]]); },
    drawIndexed(n, count, start, base, first) { mixed.push(['full', first, count, n]); },
  }, mesh, 2, 3);
  assert.deepEqual(mixed, [['filtered', 2], ['full', 3, 1, mesh.indexCount], ['filtered', 4]]);
});
