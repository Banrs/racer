import test from 'node:test';
import assert from 'node:assert/strict';
import { gpu } from '../src/gpu/device.js';
import { AirFlow, GROUND_CELLS } from '../src/render/airflow.js';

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
