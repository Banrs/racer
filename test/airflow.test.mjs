import test from 'node:test';
import assert from 'node:assert/strict';
import { gpu } from '../src/gpu/device.js';
import { AirFlow, GROUND_CELLS, GUST_STEP } from '../src/render/airflow.js';

// The ground map (airflow.js _ground) is a torus of 2 m cells around the camera (GROUND_CELLS a side). A mock device copies its
// writeTexture calls into a CPU texture; a synthetic track encodes its own id and each cell's coordinates.
const GN = GROUND_CELLS, GH = 2;

function mockGround(t) {
  const prev = gpu.device, tex = new Float32Array(GN * GN * 2);
  gpu.device = { queue: { writeTexture({ origin }, data, { offset, bytesPerRow }, [w, h]) {
    assert.ok(origin[0] >= 0 && origin[1] >= 0 && origin[0] + w <= GN && origin[1] + h <= GN, 'write inside the texture');
    const f = new Float32Array(data.buffer, data.byteOffset + offset);
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
      const d = ((origin[1] + j) * GN + origin[0] + i) * 2, s = (j * bytesPerRow) / 4 + i * 2;
      tex[d] = f[s]; tex[d + 1] = f[s + 1];
    }
  } } };
  t.after(() => { gpu.device = prev; });
  return tex;
}

const track = (id) => ({
  surface(x, z, hint, o) { o.y = id * 1e6 + Math.floor(x / GH) * 1000 + Math.floor(z / GH); o.type = id; o.i = 0; return o; },
});

// Texels that differ from a fresh evaluation of the track over the map's current window.
function stale(tex, air, tr) {
  const [gx, gz] = air.gorg, o = {};
  let bad = 0;
  for (let j = 0; j < GN; j++) for (let i = 0; i < GN; i++) {
    const X = gx + i, Z = gz + j, t = ((((Z % GN) + GN) % GN) * GN + ((X % GN) + GN) % GN) * 2;
    tr.surface((X + 0.5) * GH, (Z + 0.5) * GH, -1, o);
    if (tex[t] !== Math.fround(o.y) || tex[t + 1] !== o.type) bad++;
  }
  return bad;
}

test('the toroidal ground map matches the track along a random walk', (t) => {
  const tex = mockGround(t), air = new AirFlow(), A = track(1);
  let seed = 12345;
  const rnd = () => (seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296;
  let x = 0, z = 0;
  for (let k = 0; k < 600; k++) {
    const jump = rnd() < 0.02 ? 300 : 9;        // now and then a cut of more than the map's width
    x += (rnd() - 0.45) * jump; z += (rnd() - 0.5) * jump;
    air._ground(A, x, z);
    assert.equal(stale(tex, air, A), 0, `step ${k}`);
  }
});

test('a circuit switch rewrites the whole ground map', (t) => {
  const tex = mockGround(t), air = new AirFlow(), A = track(1), B = track(2);
  air._ground(A, 0, 0);
  air._ground(B, 0, 0);                         // (both circuits start at the world origin)
  assert.equal(stale(tex, air, B), 0);
  air._ground(B, 30, 0);
  assert.equal(stale(tex, air, B), 0);
});

test('gust grid includes both ends of a swept wake at any heading, bank, speed or camera offset', () => {
  const air = new AirFlow(), cam = [4121.51, 78, -2182.47];
  const cars = Array.from({ length: 20 }, (_, i) => {
    const a = Math.PI * i / 10, c = Math.cos(a), s = Math.sin(a);
    return { a: [cam[0] + c * 103, cam[1] + 0.5, cam[2] - s * 90], v: [c * 108, 4, s * 89],
      f: [0.96 * c, 0.28, 0.96 * s], r: [-s, 0, c], u: [-0.28 * c, 0.96, -0.28 * s],
      width: 2, height: 1, front: 3.7, rear: 1, span: 1.7, cd: 1, df: 900, wingH: 1 };
  });
  const dt = 0.1, size = GROUND_CELLS;
  air.setCars(cars);
  const grid = air._gusts(cam, dt);
  assert.ok(grid.some(v => !v));
  for (const [i, { a, v, f, r, front }] of cars.entries()) {
    for (const at of [0, dt]) for (const side of [-9, 0, 9]) for (const y of [-4, 0, 4]) for (let k = 0; k <= 40; k++) {
      const d = (front - (-0.05 + 1.65 * k / 40) * Math.hypot(...v) - y * f[1]) / 0.96 ** 2;
      const cell = j => Math.floor((a[j] - v[j] * at + d * f[j] + side * r[j] - cam[j]) / GUST_STEP) + size / 2;
      assert.ok(grid[cell(2) * size + cell(0)] & (1 << i));
    }
  }
});

test('wake bits use the uploaded speed threshold, while all cars retain a full rain collision sphere', (t) => {
  const old = gpu.device;
  let frame;
  gpu.device = { queue: { writeBuffer(target, offset, data) { frame = data.slice(); } } };
  t.after(() => { gpu.device = old; });
  const air = new AirFlow();
  const list = Array.from({ length: 20 }, (_, i) => ({
    a: [i, 0, 0], v: [i === 19 ? 2 : i === 2 ? 55 : 1.99, 0, 0],
    f: [0, 0, -1], r: [1, 0, 0], u: [0, 1, 0], width: 2, height: 1.17, front: 4.1, rear: .9,
    span: 1.7, cd: .7, df: 124, wingH: 1.05,
  }));
  const upload = () => air.update([0, 0, 0, 0, 1], [0, 0, 0], null);
  air.setCars(list); upload();
  assert.equal(frame[3], 20);
  assert.equal(frame[6], (1 << 2) | (1 << 19));
  for (let i = 0; i < 20; i++) {
    const off = 12 + 28 * i;
    assert.ok(frame[off + 25] > 1 + 1.17 ** 2 + 4.1 ** 2);
  }
  air.setCars([]); upload();
  assert.equal(frame[6], 0);
});
