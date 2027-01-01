import { test } from 'node:test';
import assert from 'node:assert/strict';
import { finish } from '../src/core/pieces.js';
import { growVegetation } from '../src/world/vegetation/treegen.js';
import { gpu } from '../src/gpu/device.js';
import { IMP, VIEWS } from '../src/world/vegetation/shaders.js';
import { Trees } from '../src/world/vegetation/trees.js';
import { Grass } from '../src/world/vegetation/grass.js';
import { packRootNormal, TuftBatch, CLOSE_RINGS, MAX_CLOSE, ringBlades, bladeBands, bladeSplit } from '../src/world/vegetation/tufts.js';

test('tuft roots retain the slope and radius of banks up to sixty degrees', () => {
  for (let i = 0; i <= 60; i++) for (let j = 0; j < 360; j += 3) {
    const a = i * Math.PI / 180, b = j * Math.PI / 180;
    const x = Math.sin(a) * Math.cos(b), y = Math.cos(a), z = Math.sin(a) * Math.sin(b);
    const word = packRootNormal(x, y, z), k = word >>> 31 ? 75 : 25;
    assert.equal(word & 0x1fffff, 0);
    const u = ((word >>> 21 & 31) - 16) / k, v = ((word >>> 26 & 31) - 16) / k;
    const d = u * u + v * v, nx = 2 * u / (1 + d), nz = 2 * v / (1 + d);
    for (const [a, b] of [[0, .34], [.34, 0], [.24, .24]]) {
      const dy = -(a * nx + b * nz), dx = a + u * dy, dz = b + v * dy;
      assert.ok(Math.abs(Math.hypot(dx, dy, dz) - Math.hypot(a, b)) < 1e-8);
      assert.ok(Math.abs(dx * x + dy * y + dz * z) < .019);
    }
  }
});

test('a wood-only shadow range includes every branch and no spray cards', () => {
  for (const env of ['country', 'alpine']) {
    const { mb, types, quadFirst } = finish(growVegetation(env));
    assert.deepEqual([...mb.idx.slice(quadFirst, quadFirst + 6)], [0, 1, 3, 0, 3, 2]);
    for (let row = 0; row < IMP.ROWS; row++) {
      const a = 4 + 2 * row, first = quadFirst + 6 + row * 6;
      assert.deepEqual([...mb.idx.slice(first, first + 6)], [a, a + 1, a + 3, a, a + 3, a + 2]);
    }
    let wood = 0, leaves = 0;
    for (const t of types) for (const { first, count, woody } of t.ranges) {
      assert.equal(woody % 3, 0);
      assert.ok(woody <= count);
      for (let i = 0; i < count; i++) {
        const code = mb.i16[mb.idx[first + i] * 16 + 9] / 512;
        if ((code < 8) !== (i < woody)) assert.fail(`${env} ${t.def.sp} index ${i} from ${first}`);
      }
      if (t.def.imp) { wood += woody; leaves += count - woody; }
    }
    assert.ok(wood > 0 && leaves > wood);
  }
});

test('tree uploads keep tall groups for reflections and switch shadow geometry with resolution', () => {
  const device = gpu.device, usage = globalThis.GPUBufferUsage;
  try {
    globalThis.GPUBufferUsage = { STORAGE: 128 };
    gpu.device = {
      createBuffer({ mappedAtCreation, size }) {
        assert.ok(mappedAtCreation);
        return { data: new ArrayBuffer(size), getMappedRange() { return this.data; }, unmap() {} };
      },
      queue: { writeBuffer() {} },
    };
    const types = [true, false, true].map(imp => ({ def: { imp }, ranges: [{ count: 24, woody: 9 }, { count: 12, woody: 3 }] }));
    const data = new ArrayBuffer(688);
    const batch = Object.assign(Object.create(Trees.prototype), {
      types, baked: true, ready: true, quadFirst: 0, hull: { first: 18, count: 21 },
      cullData: data, cullF32: new Float32Array(data), cullU32: new Uint32Array(data),
    });
    batch.setQuality('high');
    const groups = types.map((_, i) => [1, 2, 3, 0, 1, i, 7, 0.5]);
    const { typeBase, trees } = batch._upload(groups);
    assert.deepEqual(typeBase, [0, 1, 2]);
    const table = batch._drawTables(3, typeBase, 64, 50), main = 15 * types.length;
    assert.equal(batch.argsTemplate.length, main * 5 + 5);
    assert.equal(batch.argsTemplate[main * 5 + 1], 3);
    for (let v = 0; v < 3; v++) for (let l = 0; l < 5; l++) for (let t = 0; t < types.length; t++) {
      const block = v * 5 + l, slot = block * types.length + t;
      const at = (main + slot) * 64;
      assert.equal(batch.mirrorArgs[slot * 5], [24, 12, 21, 6, 6][l]);
      assert.deepEqual([...table.slice(at, at + 4)], [block * 3 + t, Math.min(l, 2), 0, +(l >= 3)]);
    }
    assert.deepEqual([...new Float32Array(batch.instBuf.data)], groups.flat());
    assert.deepEqual([...trees], [...groups[0], ...groups[2]]);
    const view = { pos: [0, 2, 0], height: 48, data: new Array(96).fill(0), projNJ: [1, 0, 0, 0, 0, 1], prevViewProjNJ: [], planes: [1, 0, 0, -1], planeCount: 1 };
    const shadows = { views: [view], splits: [25, 100, 250, 500] };
    for (const [res, tallFrom, trimmed] of [[2048, 1, 2], [4096, 0, 3], [1024, 1, 2]]) {
      batch.prepare({ shadows: { ...shadows, res, tallFrom } }, view);
      const args = batch.argsTemplate;
      for (let v = 1; v < VIEWS; v++) {
        const stride = types.length * 5, at = ([0, 5, 8, 10, 12][v] * types.length + 2) * 5;
        if (v < 3) assert.equal(args[at], v <= tallFrom ? 9 : 24);
        assert.equal(args[at + stride], v <= tallFrom ? 3 : 12);
        assert.equal(args[at + stride * 2], v <= trimmed ? IMP.ROWS * 6 : 6);
        assert.equal(args[at + stride * 2 + 2], v <= trimmed ? 6 : 0);
      }
      assert.deepEqual([...batch.cullF32.slice(36, 44)], [...view.planes, 0, 0, 0, 1]);
      assert.deepEqual([...batch.cullF32.slice(60, 64)], [0, 0, 0, 1]);
    }
    view.lodScale = 0.08;
    view.data[60] = 1;
    const right = { ...view, lodScale: 1, pos: [1, 2, 0], planes: [-1, 0, 0, 4] };
    batch.prepareMirrors({ shadows, main: view }, [{ mv: view }, { mv: right }], 1);
    assert.equal(batch.cullU32[9], 2);
    assert.equal(batch.cullU32[11], 0);
    assert.deepEqual([...batch.cullF32.slice(156, 164)], [2,0,0,0, 2,0,0,-2]);
    assert.deepEqual([...batch.cullF32.slice(168, 170)], [Math.fround(0.4), 1]);
    assert.equal(batch.cullF32[150], 0, 'never cull against the main depth');
    assert.deepEqual([...batch.cullF32.slice(12, 16)], view.planes);
    assert.deepEqual([...batch.cullF32.slice(36, 40)], right.planes);
    assert.equal(batch._upload([[], groups[1], []]).trees.length, 0);
    assert.equal(batch._upload([[], [], []]).trees.length, 0);
  } finally {
    gpu.device = device;
    if (usage === undefined) delete globalThis.GPUBufferUsage;
    else globalThis.GPUBufferUsage = usage;
  }
});

test('distant shadows use crowns where available and retain reduced sapling meshes', () => {
  const types = [{ def: { shadow: 3, imp: true }, layer: 0 },
    { def: { shadow: 2, imp: false }, layer: -1 }, { def: { shadow: 1, imp: false }, layer: -1 }];
  const trees = Object.assign(Object.create(Trees.prototype), { types, ready: true, count: 1, mesh: {}, tallFrom: 1 });
  const slots = [];
  const pass = { setVertexBuffer() {}, setIndexBuffer() {}, setPipeline() {}, setBindGroup() {},
    drawIndexedIndirect(_, offset) { slots.push(offset / 20); } };
  trees.draw(pass, 'shadow', 3);
  assert.deepEqual(slots, [11 * 3 + 1, 12 * 3]);
  slots.length = 0;
  trees.draw(pass, 'shadow', 4);
  assert.deepEqual(slots, [14 * 3]);
  for (const i of [2, 0, 1]) {
    slots.length = 0;
    trees.draw(pass, 'gbuffer', 0, { isMirror: true, mirrorIndex: i });
    assert.deepEqual(slots, [0, 3, 1, 4, 2, 5, 6, 9, 12].map(x => 15 * i + x));
  }
  slots.length = 0;
  trees.draw(pass, 'gbuffer', 0, {});
  assert.deepEqual(slots, [0, 3, 1, 4, 2, 5, 6, 9, 12]);
});

const bare = fields => Object.assign(Object.create(Grass.prototype), fields);

test('a full meadow fits the 1080p Ultra ray queue and falls back by entire bands on smaller targets', () => {
  const counts = [28000, 90000, 1536 * 256], args = new Uint32Array(43);
  const sizes = [21, 16, ...Array.from({ length: CLOSE_RINGS }, (_, i) => ringBlades(i, 21, 260))];
  const slots = [counts[0], counts[1], ...Array(CLOSE_RINGS).fill(MAX_CLOSE)];
  let words = 0, groups = 0;
  for (const [i, size] of sizes.entries()) {
    args[5 * i] = size * (i === 1 ? 3 : 9);
    words += slots[i] * (size + 4);
    groups += Math.ceil(slots[i] / 128) * size;
  }
  assert.ok(groups <= 65535);
  const bytes = 1920 * 1080 * 24 + 32;
  const meadow = (bytes - bladeSplit(bytes) - 48) / 4;
  assert.equal(bladeBands(counts, args, meadow), 8);
  for (let end = 8; end >= 2; end--) {
    assert.equal(bladeBands(counts, args, words), end);
    assert.equal(bladeBands(counts, args, words - 1), end === 2 ? 0 : end - 1);
    words -= slots[end - 1] * (sizes[end - 1] + 4);
  }
  counts[2] = 23;
  const small = slots.reduce((a, n) => a + 4 * n, 0) + 23 * 260;
  assert.equal(bladeBands(counts, args, small), 8, 'a candidate occupies only one ring');
  assert.equal(bladeBands(counts, args, small - 1), 7);
  assert.equal(bladeBands(counts, args, 0), 0);
});

test('the verge uploads only ranked prefixes of visible chunks, resizing both buffers together', () => {
  const device = gpu.device, names = ['GPUBufferUsage', 'GPUBuffer', 'GPUTexture'];
  const original = names.map(k => globalThis[k]);
  const uploads = [], draws = [], retired = [], groups = [];
  try {
    Object.assign(globalThis, { GPUBufferUsage: { STORAGE: 128, COPY_DST: 8, VERTEX: 32, INDIRECT: 256, UNIFORM: 64 },
      GPUBuffer: class {}, GPUTexture: class {} });
    gpu.device = {
      createBuffer({ label, size }) { return { label, size, destroy() { retired.push(label); } }; },
      createBindGroup({ entries }) { return entries.map(e => e.resource); },
      queue: { writeBuffer(buf, offset, data, begin, words) {
        assert.ok(buf.size >= (words ?? data.length) * 4);
        if (buf.label === 'grass') uploads.push(Array.from(data.subarray(begin, begin + words)));
      } },
    };
    const view = { pos: [0, 0, 0], height: 1080, projNJ: [0, 0, 0, 0, 0, 1], viewProj: new Float32Array(16),
      planes: [1, 0, 0, 0], planeCount: 1 };
    const pipe = { getBindGroupLayout() {} };
    const pass = { setPipeline() {}, setBindGroup() {}, setIndexBuffer() {},
      dispatchWorkgroups(n) { groups.push(n); },
      setVertexBuffer(slot, buf, offset) { assert.equal(buf, grass.batch.roots); this.start = offset / 16; },
      drawIndexedIndirect(buf, offset) { assert.equal(buf, grass.batch.draws); draws.push([this.start, offset]); } };
    const a = Uint32Array.from({ length: 64 * 4 }, (_, i) => i);
    const b = Uint32Array.from({ length: 10 * 4 }, (_, i) => i + a.length);
    // One close stretch, one in the fade, one outside the frustum.
    const grass = bare({ air: { ubo: {}, gustView: {} }, count: [64, 10, 64], ready: [1, 1, 1], roots: [a, b, a],
      box: [-2, -1, 10, 2, 1, 16, -1, -1, 90, 5, 1, 101, -20, -1, 0, -5, 1, 10] });
    const batch = grass.batch = new TuftBatch(grass, pipe, pipe, {});
    function frame(tier, travel) {
      grass.setQuality(tier);
      grass.prepare({ shutterTravel: travel }, view);
      grass.cullGround(pass);
      grass.draw(pass, 'gbuffer');
      grass.draw(pass, 'tufts');
    }
    frame('high', [0, 0, 0.75]);
    assert.deepEqual(retired, ['grass', 'visible-tufts']);
    assert.deepEqual(uploads[0], [...a, ...b.slice(0, 12)]);
    assert.equal(batch.sources[4], grass.buf);
    assert.deepEqual(Array.from(batch.counts), [128, 128, 67, 0]);
    assert.deepEqual(Array.from(batch.u.slice(12, 16)), [0, 0, 0.75, 0.5625]);
    assert.deepEqual(draws, [[0, 0], [128, 20], ...Array.from({length: CLOSE_RINGS}, (_, i) => [256 + MAX_CLOSE * i, 40 + i * 20])]);
    assert.equal(batch.roots.size, 16 * (256 + MAX_CLOSE * CLOSE_RINGS));
    assert.deepEqual(Array.from(batch.args.slice(0, 10)), [20 * 9, 0, 0, 0, 0, 20 * 3, 0, grass.simpleIndex, 0, 0]);
    for (let i = 0; i < CLOSE_RINGS; i++) {
      const n = ringBlades(i, grass.blades, grass.close.verge);
      assert.equal(batch.args[10 + i * 5], n * 9);
      assert.ok(n <= grass.close.verge && n > grass.blades);
    }
    frame('medium');
    assert.deepEqual(uploads[1], [...a.slice(0, 44 * 4), ...b.slice(0, 8)]);
    assert.equal(batch.args[0], 12 * 9);
    assert.deepEqual(Array.from(batch.u.slice(12, 16)), [0, 0, 0, 0]);
    view.pos[2] = -200;
    frame('ultra');
    assert.equal(grass.candidates, 0);
    assert.equal(draws.length, 2 * (CLOSE_RINGS + 2));
    assert.deepEqual(groups, [2, 1]);
    assert.equal(uploads.length, 2);
    // A camera cut into a fresh set of provisional boxes, all touching
    // the lens. Only the last two centres are ahead.
    view.pos[2] = 0;
    view.planes = [...Array(16).fill(0), 0, 0, 1, -.1]; view.planeCount = 5;
    const planted = [];
    Object.assign(grass, {
      ready: [0, 0, 0, 0], count: [10, 10, 10, 10],
      box: [-16, -10, 10, 16].flatMap(z => [-1, 0, z - 18, 1, 2, z + 18]),
      _generate(c) { planted.push(c); this.ready[c] = 1; this.roots[c] = b; },
    });
    frame('ultra');
    assert.deepEqual(planted, [2, 3]);
    assert.equal(grass.candidates, 20);
    assert.deepEqual(uploads[2], [...b, ...b]);
    grass.destroy();
    assert.deepEqual(retired, ['grass', 'visible-tufts', 'grass', 'visible-tufts']);
  } finally {
    gpu.device = device;
    names.forEach((k, i) => { if (original[i] === undefined) delete globalThis[k]; else globalThis[k] = original[i]; });
  }
});

test('the grass nearest the camera is planted first, and a wide verge has its frame to itself', () => {
  // six bare chunks in a row down the road, the camera beside the fourth
  const C2 = 6, planted = [], at = (c) => c * 20;
  const grass = bare({
    chunks: C2 / 2, count: [900, 900, 900, 900, 9000, 900], ready: new Uint8Array(C2), roots: [],
    box: Array.from({ length: C2 }, (_, c) => [-2, 0, at(c), 2, 1, at(c) + 10]).flat(),
    _generate(c) { planted.push(c); this.ready[c] = 1; this.count[c] = 0; },
  });
  grass.setQuality('high'); grass.density = 1;
  const view = { pos: [0, 1, 65], height: 1080, projNJ: [0, 0, 0, 0, 0, 1], planes: [], planeCount: 0 }, renderer = { wind: [1, 0, 0.5] };
  grass.prepare(renderer, view);
  assert.deepEqual(planted, [3, 2], 'the chunk the camera stands in, then the one beside it');
  grass.prepare(renderer, view);
  assert.deepEqual(planted.slice(2), [4], 'nine thousand tufts are enough for one frame');
  for (let k = 0; k < 4; k++) grass.prepare(renderer, view);
  assert.deepEqual([...planted].sort(), [0, 1, 2, 3, 4, 5]);
});
