import { test } from 'node:test';
import assert from 'node:assert/strict';
import { LOD_COUNT } from '../src/render/carlod.js';
import { m4 } from '../src/core/math.js';
import { loadFigure } from '../src/world/people/assets.js';
import { People, driverClusters } from '../src/render/people.js';
import { Cars } from '../src/render/cars.js';
import { gpu } from '../src/gpu/device.js';
import { CarCoverage, canFilterBody, partitionBody, cabinIndices, cabinFits } from '../src/render/coverage.js';

test('driver clusters reconstruct every corner and harness flag at all three levels', async () => {
  const mesh = await loadFigure(), { data, levels } = driverClusters(mesh);
  const width = data.length / (2 * levels[2].end);
  assert.ok(levels[2].end * 20 < 65536, 'a full field fits one dispatch');
  for (const [l, { start, end, n }] of levels.entries()) {
    const first = [mesh.near + mesh.far, mesh.near, 0][l], belts = [mesh.distantBelts, mesh.farBelts, mesh.belts][l];
    let i = 0, vertices = 0;
    for (let cluster = start; cluster < end; cluster++) for (let lane = 0; lane < width; lane++) {
      const base = cluster * width * 2, o = base + lane * 2, tri = data[o + 1];
      if (data[o]) vertices++;
      if (!tri) continue;
      assert.equal(tri >>> 24, +(i < belts));
      for (let k = 0; k < 3; k++) {
        const local = (tri >>> (k * 8)) & 255;
        assert.ok(local < width);
        assert.equal(data[base + 2 * local] - 1, mesh.indices[first + i++]);
      }
    }
    assert.equal(i, n);
    assert.ok(vertices < i * 0.4, 'reuse the posed vertices');
  }
});

test('a seated driver casts a full shadow even when the cockpit hides the head', () => {
  const p = new People(null, 3), view = { pos: [0, 0, 0], planeCount: 0 };
  p.mesh = { near: 900, own: 600, far: 300, distant: 90, belts: 3 };
  p.visible = 3;
  for (let i = 0; i < p.visible; i++) p.meta[i * 16 + 13] = 1;
  p.own[0] = 1;
  p.level.fill(2);
  p.clusters = [{ n: 90, start: 0, end: 1 }, { n: 300, start: 1, end: 4 }, { n: 900, start: 4, end: 12 }];
  assert.equal(p._select(view, 0, 0, 900), 900);
  const b = p.batches[0];
  assert.deepEqual(b.direct, [0, 2, 2, 2], 'eye and overflow use the direct path');
  assert.equal(b.count, 1);
  assert.deepEqual([...b.data.subarray(0, 7)], [0, 1, 0, 0, 1, 4, 8]);
  const seen = [], pass = {
    setPipeline() {}, setBindGroup() {}, setVertexBuffer() {}, setIndexBuffer() {},
    drawIndexed(count, n, offset, base, i) { seen.push([count, i]); },
  };
  p._select(view, 0, 0, 0);
  p._select(view, 1, 0, 0);
  p.draw(pass, 'gbuffer', 0);
  p.draw(pass, 'shadow', 1);
  assert.deepEqual(seen, [[597, 0], [897, 1], [897, 2], [897, 0], [897, 1], [897, 2]]);
  p.ib = { size: 720 };
  p.roots.fill(20);
  p.cullView(view, 5, 10);
  assert.deepEqual(p.batches[5].direct, []);
  assert.equal(p.batches[5].count, 2, 'only the two rivals in a mirror');
});

test('coverage requires storage-compatible full-size rigid body indices and a legal dispatch', () => {
  const limits = { maxStorageBufferBindingSize: 4 << 20, maxComputeWorkgroupsPerDimension: 65535 };
  const body = { zones: { length: 80000 }, indices: new Uint32Array(600000) };
  const can = (model = {}, part = body, caps = limits) => canFilterBody(model, part, 32 * part.zones.length, caps);
  assert.ok(can());
  const split = { zones: { length: 150000 }, indices: new Uint32Array(450000) };
  assert.ok(can({}, split, { ...limits, maxStorageBufferBindingSize: 8 << 20 }));
  assert.ok(!can({}, split)); // its split vertices exceed this device's binding cap
  assert.ok(can({ articulations: [{ part: 1 }] }));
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

test('cockpit reduction keeps spanning triangles and the original order of distant panels', () => {
  const eye = [0, 0, 0], p = [], ids = [];
  function face(x, z, size = .01) {
    const i = p.length / 3;
    p.push(x - size, 0, z, x + size, 0, z, x, size, z);
    ids.push(i, i + 1, i + 2);
  }
  face(0, .25); face(8, -1);                // behind the driver, beyond the right side
  face(0, -2, 9);                            // all three corners outside, still visible
  for (let j = 1; j < 32; j++) face(0, -2);
  for (let j = 0; j < 32; j++) face(0, -1.2);
  face(.01, -.32);                         // foreground in a partial cluster
  face(0, -.28);                           // a rigged triangle after the rigid prefix
  const src = Uint32Array.from(ids);
  const order = cabinIndices(eye, p, src, src.length - 3);
  assert.deepEqual([...order], [...ids.slice(-6, -3), ...ids.slice(6, -6)]);
  assert.deepEqual([...src], ids);
});

test('the cockpit list is valid only inside its envelope and only for the seated instance', () => {
  const eye = [-.3, .8, -.2], b = new Float32Array(48 * 3);
  const pose = m4.create(), proj = m4.create();
  // A rotated car away from the origin, looking down world -X.
  b.set([0, 0, 1, 5137, 0, 1, 0, 40, -1, 0, 0, -3950], 48);
  pose[0] = pose[10] = 0; pose[2] = -1; pose[8] = 1;
  const v = { world: pose, pos: [5136.8, 40.8, -3949.7], proj, planeCount: 0 };
  m4.perspective(proj, Math.PI / 3, 21 / 9, .01);
  proj[8] = -.001; proj[9] = .002;
  assert.ok(cabinFits(eye, v, b, 48));
  v.pos[0] += .5;
  assert.ok(!cabinFits(eye, v, b, 48));
  v.pos[0] -= .5;
  proj[0] = .1;                            // wide or transitioning view
  assert.ok(!cabinFits(eye, v, b, 48));
  const cars = { seatDraw: 1, body: b, visible: 3, runs: [], modelIndex: [0, 0, 0] };
  Cars.prototype._cull.call(cars, 0, v, () => 0);
  assert.deepEqual(cars.runs[0], [0, 0, 1, 0, 1, 1, 0, 2, 1]);
  Cars.prototype._cull.call(cars, 1, v, () => 0);
  assert.deepEqual(cars.runs[1], [0, 0, 3]);
  cars.seatDraw = -1;
  Cars.prototype._cull.call(cars, 0, v, () => 0);
  assert.deepEqual(cars.runs[0], [0, 0, 3]);
});

test('dense bodies reuse scratch space and retain every instance when the budget fills', async t => {
  const old = { device: gpu.device, features: gpu.features };
  const keys = ['GPUBuffer', 'GPUTexture', 'GPUBufferUsage'];
  const saved = keys.map(k => globalThis[k]);
  t.after(() => {
    Object.assign(gpu, old);
    keys.forEach((k, i) => { if (saved[i] === undefined) delete globalThis[k]; else globalThis[k] = saved[i]; });
  });
  globalThis.GPUBuffer = class { destroy() {
    if (!this.dead && this.label === 'car-visible') bytes -= this.size;
    this.dead = true;
  } };
  globalThis.GPUTexture = class {};
  globalThis.GPUBufferUsage = { STORAGE: 1, INDEX: 2, INDIRECT: 4, COPY_DST: 8 };
  let bytes = 0, groups = 0;
  gpu.device = {
    createBuffer(desc) {
      if (desc.label === 'car-visible') bytes += desc.size;
      return Object.assign(new GPUBuffer(), desc);
    },
    createBindGroup({ entries }) { groups++; return { camera: entries.find(e => e.binding === 0)?.resource.buffer }; },
    queue: { writeBuffer(target, off, data, start, n) { target.args = [...data.slice(start, start + n)]; } },
  };
  gpu.features = new Set();
  assert.equal(await CarCoverage.create({}), null, 'fallback without indirect-first-instance');
  const mesh = { indexCount: 3_000_000, indexFormat: 'uint32', vb: new GPUBuffer(), ib: new GPUBuffer(), coverageSource: true };
  const slots = [{ lods: [[mesh]] }, { lods: [[]] }];
  const c = new CarCoverage({ count: 20, bodyBuf: new GPUBuffer(), slots }, [mesh, null], [{ getBindGroupLayout() {} }]);
  const view = { ubo: new GPUBuffer() };
  const enc = { beginComputePass() { return {
    setPipeline() {}, setBindGroup() {}, end() {},
    dispatchWorkgroups(n) { assert.equal(n, Math.ceil(mesh.indexCount / 192)); },
  }; } };
  c.prepare(enc, view, [1, 0, 3, LOD_COUNT, 3, 5]); // other LOD, other model
  assert.equal(bytes, 0);
  c.prepare(enc, view, [0, 1, 1]);
  assert.ok(bytes >= mesh.indexCount * 4);
  c.prepare(enc, view, [0, 2, 1]);
  assert.equal(groups, 1);
  assert.equal(c.frame[1], null);
  assert.deepEqual(c.frame[2].draw.args, [0, 1, 0, 0, 2, 24]);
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
    drawIndexedIndirect(draw, offset) {
      assert.equal(draw.args[offset / 4 + 2], mesh.indexCount * drawn.length);
      drawn.push(draw.args[offset / 4 + 4]);
    },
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
    drawIndexedIndirect(d, offset) { mixed.push(['filtered', d.args[offset / 4 + 4]]); },
    drawIndexed(n, count, start, base, first) { mixed.push(['full', first, count, n]); },
  }, mesh, 2, 3);
  assert.deepEqual(mixed, [['filtered', 2], ['full', 3, 1, mesh.indexCount], ['filtered', 4]]);

  const dispatches = [];
  const collect = { beginComputePass() { return {
    setPipeline() {}, setBindGroup() {}, end() {},
    dispatchWorkgroups(n, instances) { dispatches.push([n, instances]); },
  }; } };
  const full = { ...mesh, rigidCount: 600003 }, mid = { ...mesh, rigidCount: 90000, ib: new GPUBuffer() };
  const all = [{ lods: [[full], [mid]] }];
  const field = { count: 20, slots: all, cabinCar: 10, interior: -1, bodyBuf: new GPUBuffer() };
  gpu.features.add('indirect-first-instance');
  gpu.device.createShaderModule = () => ({ getCompilationInfo: async () => ({ messages: [] }) });
  gpu.device.createComputePipelineAsync = async () => ({ getBindGroupLayout() {} });
  const stable = await CarCoverage.create(field);
  stable.prepare(collect, view, [1, 0, 8, 0, 10, 1]);
  assert.equal(stable.frame[10].draw.args[4], 10);
  assert.equal(stable.frame[10].draw.args[2], 0, 'reserve the subject before medium rivals');
  assert.equal(stable.frame[0].draw.args[2], full.rigidCount);
  assert.deepEqual(dispatches, [[Math.ceil(full.rigidCount / 192), 1], [1, 1], [Math.ceil(full.rigidCount / 384), 1],
    [Math.ceil(mid.rigidCount / 192), 8]]);
  const small = stable.ib;
  stable.prepare(collect, view, [0, 9, 4]);
  assert.equal(small.dead, true);
  assert.ok(stable.ib.size >= full.rigidCount * 16);
  assert.equal(stable.frame[10].batch.ib, stable.ib);
  field.interior = 10;
  stable.prepare(collect, view, [0, 10, 1]);
  assert.equal(stable.frame[10], null, 'cockpit stays on the original direct path');

  // All the mirrors' argument writes precede the first draw. Each render
  // pass consumes its indices before the next camera can overwrite them.
  const cameras = new Set(), held = new Set(), ib = stable.ib;
  const views = Array.from({ length: 3 }, () => ({ ubo: new GPUBuffer(), isMirror: true }));
  const pass = { ...collect.beginComputePass(), setBindGroup(i, group) { if (group.camera) cameras.add(group.camera); } };
  for (const mv of views) {
    cameras.clear();
    stable.prepare({ beginComputePass: () => pass }, mv, [0, 10, 3]);
    assert.equal(cameras.size, 1);
    assert.ok(cameras.has(mv.ubo));
    assert.ok(stable.frame[10], 'a side mirror sees the car that carries it');
    const draws = new Set();
    for (const slot of stable.frame) if (slot) {
      assert.ok(!held.has(slot.draw));
      assert.equal(slot.batch.ib, ib);
      draws.add(slot.draw);
    }
    for (const draw of draws) held.add(draw);
    assert.ok(!ib.dead);
  }
  assert.equal(held.size, 6);
  cameras.clear();
  stable.prepare({ beginComputePass: () => pass }, view, [0, 9, 1]);
  assert.equal(cameras.size, 1);
  assert.ok(cameras.has(view.ubo), 'return to the original projection');
  assert.ok(stable.ib.size + stable.maskBytes <= 64 * 1024 * 1024);

  const wheel = { indexCount: 19500, vb: new GPUBuffer(), ib: new GPUBuffer(), coverable: true };
  field.slots[0].lods[0].push(wheel, wheel);
  const pack = await CarCoverage.create(field);
  dispatches.length = 0;
  pack.prepare(collect, view, [0, 2, 3, 0, 8, 2]);
  assert.deepEqual(dispatches, [[Math.ceil(full.rigidCount / 192), 5], [Math.ceil(wheel.indexCount / 192), 20]]);
  const spans = [], draw = pack.wheels[0][4].draw;
  for (const [axle, list] of pack.wheels.entries()) for (const [i, job] of list.entries()) if (job) {
    const at = job.offset / 4;
    assert.equal(job.draw, draw);
    assert.equal(draw.args[at + 4], i);
    assert.equal(draw.args[at + 5], (i + (1 + 2 * axle) * field.count) * 12);
    spans.push([draw.args[at + 2], wheel.indexCount]);
  }
  for (const job of pack.frame) if (job) spans.push([job.draw.args[job.offset / 4 + 2], full.rigidCount]);
  let cursor = 0;
  for (const [start, length] of spans.sort(([a], [b]) => a - b)) {
    assert.equal(start, cursor, 'each output range starts where the previous one ends');
    cursor += length;
  }
  assert.equal(cursor, 5 * full.rigidCount + 20 * wheel.indexCount);
  assert.ok(cursor * 4 <= pack.size);

  const outgoingWheel = { ...wheel, ib: new GPUBuffer() };
  field.slots[0].lods[1].push(outgoingWheel, outgoingWheel);
  field.slots[0].lods[3] = [mid, wheel, wheel];
  field.lod = new Uint8Array(field.count * 2);
  pack.prepare(collect, view, [0, 2, 3], [1, 2, 1, 3, 4, 1]);
  for (const [a, list] of pack.outWheels.entries()) {
    assert.equal(list[4].batch.mesh, outgoingWheel);
    assert.equal(list[5].draw.args[list[5].offset / 4 + 5], (5 + (1 + 2 * a) * field.count) * 12);
    assert.equal(list[8], null, 'full and pack share their wheels');
  }
  // Two simultaneous transitions. The second changes only the body.
  const pose = job => job.draw.args[job.offset / 4 + 5];
  const prev = [0, 0, 1, 0, 3];
  const order = [0,8,2,10, 12,4,14,6, 3,11,1,9, 15,7,13,5];
  for (let n = 1; n < 16; n++) {
    field.fades = { prev, samples: i => prev[i] ? n : 16 };
    pack.prepare(collect, view, [0, 2, 3], [1, 2, 1, 3, 4, 1]);
    const bits = order.reduce((mask, rank, j) => mask | ((rank < n) << j), 0);
    assert.equal(pose(pack.frame[2]) >>> 16, bits ^ 65535);
    assert.equal(pose(pack.outgoing[2]) >>> 16, bits);
    assert.equal(pose(pack.outgoing[4]) >>> 16, bits);
    assert.equal(pose(pack.frame[3]), 3 * 12);
    for (let axle = 0; axle < 2; axle++) {
      assert.equal(pose(pack.outWheels[axle][5]) >>> 16, bits);
      assert.equal(pose(pack.wheels[axle][5]) >>> 16, bits ^ 65535);
      assert.equal(pose(pack.wheels[axle][8]) >>> 16, 0, 'a shared wheel keeps every sample');
    }
  }
  pack.prepare(collect, view, [0, 2, 1]);
  assert.equal(pose(pack.frame[2]), 2 * 12, 'mirror draws keep all samples');
  assert.equal(pack.outWheels[1][5], null);
});
