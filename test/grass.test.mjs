import { test } from 'node:test';
import assert from 'node:assert/strict';
import { gpu } from '../src/gpu/device.js';
import { Grass } from '../src/world/vegetation/grass.js';

test('grass streams visible roots in rank order through buffer growth, tier changes and partial fades', () => {
  const device = gpu.device, usage = globalThis.GPUBufferUsage;
  const uploads = [], draws = [], retired = [];
  try {
    globalThis.GPUBufferUsage = { VERTEX: 32, COPY_DST: 8 };
    gpu.device = {
      createBuffer({ size }) { return { size, destroy() { retired.push(size); } }; },
      queue: { writeBuffer(buf, offset, data, begin, words) {
        if (data instanceof Uint32Array) {
          assert.ok(buf.size >= words * 4);
          uploads.push(Array.from(data.subarray(begin, begin + words)));
        }
      } },
    };
    const renderer = { wind: [1, 0, 0.5] };
    const view = { pos: [0, 0, 0], height: 1080, projNJ: [0, 0, 0, 0, 0, 1], planes: [1, 0, 0, 0], planeCount: 1 };
    const pass = { setPipeline() {}, setBindGroup() {}, setVertexBuffer() {}, setIndexBuffer() {}, drawIndexed(...args) { draws.push(args); } };
    function roots(points) {
      const pos = new Float32Array(points.length * 4), words = new Uint32Array(pos.buffer);
      points.forEach(([x, z, rank], k) => {
        pos[k * 4] = x; pos[k * 4 + 2] = z;
        words[k * 4 + 3] = 0x4000ff00 | rank;
      });
      return { pos, words };
    }
    // Rank 80 is still fading at 78 m. A tuft just outside a plane can
    // lean into view. Rank 200 at 70 m has fully disappeared.
    const a = roots([[1, 12, 0], [-1, 15, 128]]);
    const b = roots([[-10, 7, 0], [2, 78, 80], [3, 10, 160], [4, 70, 200]]);
    const grass = Object.assign(Object.create(Grass.prototype), {
      chunks: 1, count: [2, 4], ready: [1, 1], roots: [a, b], u: new Float32Array(4), limit2: new Float32Array(256),
      box: [-2, -1, 10, 2, 1, 16, -11, -1, 5, 5, 1, 80],
    });
    function frame(tier, density) {
      grass.setQuality(tier); grass.density = density;
      grass.prepare(renderer, view); grass.draw(pass, 'gbuffer');
    }
    frame('high', 1);
    assert.deepEqual(retired, [32]);
    assert.deepEqual(uploads[0], [...a.words, ...b.words.slice(4, 12)]);
    frame('medium', 0.6);
    assert.deepEqual(uploads[1], [...a.words, ...b.words.slice(8, 12)]);
    frame('low', 0);
    assert.equal(grass.visible, 0);
    view.pos[2] = -200;
    frame('ultra', 1);
    assert.deepEqual(draws, [[20 * 9, 4], [12 * 9, 3]]);
    assert.equal(uploads.length, 2);

    // Far short blades need only a triangle. Keep the same ranks, fade
    // and world-space roots as the full blades when both batches grow.
    const short = (x, z, rank) => {
      const obj = roots([[x, z, rank]]);
      obj.words[3] = (obj.words[3] & ~0x3f00) | (6 << 8);
      return obj;
    };
    const s0 = short(2, 56, 18), s1 = short(2, 57, 8);
    view.pos[2] = 0;
    const split = Object.assign(Object.create(Grass.prototype), {
      chunks: 2, count: [1, 2, 1, 0], ready: [1, 1, 1, 0], roots: [s0, a, s1],
      u: new Float32Array(4), limit2: new Float32Array(256),
      box: [0, 0, 50, 3, 1, 58, -2, 0, 10, 2, 1, 17, 0, 0, 50, 3, 1, 58],
      density: 1,
    });
    split.setQuality('high');
    split.prepare(renderer, view); split.draw(pass, 'gbuffer');
    assert.equal(split.visible, 4);
    assert.equal(split.simple, 2);
    assert.deepEqual(uploads.slice(2), [[...a.words], [...s1.words, ...s0.words]]);
    assert.deepEqual(draws.slice(2), [[20 * 9, 2], [20 * 3, 2, 26 * 9, 0, 2]]);
    view.pos[2] = 52;
    split.prepare(renderer, view);
    assert.equal(split.visible, 4);
    assert.equal(split.simple, 0);

    // Only a transverse sweep hides the tall blades' bend.
    view.pos[2] = 0;
    renderer.shutterTravel = [0, 0, 0.62];
    grass.setQuality('high'); grass.density = 1;
    grass.prepare(renderer, view);
    assert.equal(grass.simple, 0);
    renderer.shutterTravel = [0.62, 0, 0];
    grass.prepare(renderer, view);
    assert.equal(grass.simple, 1);
    assert.equal(grass.visible, 4);
  } finally {
    gpu.device = device;
    if (usage === undefined) delete globalThis.GPUBufferUsage;
    else globalThis.GPUBufferUsage = usage;
  }
});

test('the grass nearest the camera is planted first, and a wide verge has its frame to itself', () => {
  // six bare chunks in a row down the road, the camera beside the fourth
  const C2 = 6, planted = [], at = (c) => c * 20;
  const grass = Object.assign(Object.create(Grass.prototype), {
    chunks: C2 / 2, count: [900, 900, 900, 900, 9000, 900], ready: new Uint8Array(C2), roots: [], u: new Float32Array(4), limit2: new Float32Array(256),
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
