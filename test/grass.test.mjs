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
    assert.deepEqual(draws, [[14 * 9, 4], [10 * 9, 3]]);
    assert.equal(uploads.length, 2);
  } finally {
    gpu.device = device;
    if (usage === undefined) delete globalThis.GPUBufferUsage;
    else globalThis.GPUBufferUsage = usage;
  }
});
