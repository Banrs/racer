import { test } from 'node:test';
import assert from 'node:assert/strict';
import { kerbTooth, kerbStations } from '../src/world/track/track.js';
import { MAX_TEXTURE_2D, halfArray, fromHalf } from '../src/gpu/device.js';
import { buildTrackData, foldData, roadTextureSizes } from '../src/world/track/roadmesh.js';
import { course } from './helpers.mjs';

// The kerb mesh's rows (roadmesh.js) sample the physics' saw-teeth at their peaks and troughs, so the drawn teeth,
// linear between rows, are the teeth the wheels feel.
test('kerb mesh rows follow the physics saw-teeth (arvenne)', async () => {
  const t = await course('arvenne'), n = t.n, L = t.length;
  let runs = 0;
  for (let side = 0; side < 2; side++) {
    const flags = t.kerb[side];
    for (let i = 0; i < n; i++) {
      if (!flags[i] || flags[(i + n - 1) % n]) continue;
      let len = 0;
      while (flags[(i + len) % n] && len < n) len++;
      const s0 = i * t.ds, s1 = s0 + len * t.ds, st = kerbStations(s0, s1, L);
      runs++;
      assert.equal(st[0], s0); assert.equal(st[st.length - 1], s1);
      for (let r = 1; r < st.length; r++) {
        assert.ok(st[r] - st[r - 1] > 0.049 && st[r] - st[r - 1] < 0.351, `row spacing ${st[r] - st[r - 1]}`);
        if (r < st.length - 1) {
          const h = kerbTooth(t.wrapS(st[r]));
          assert.ok(h < 1e-6 || h > 0.012 - 1e-6, `row at ${st[r]} samples a flank (${h})`);
        }
        const a = st[r - 1], b = st[r];
        if (r === 1 || r === st.length - 1 || (a < L && b >= L)) continue;
        for (const u of [0.25, 0.5, 0.75]) {
          const s = a + (b - a) * u, lin = kerbTooth(t.wrapS(a)) * (1 - u) + kerbTooth(t.wrapS(b)) * u;
          assert.ok(Math.abs(lin - kerbTooth(t.wrapS(s))) < 1e-6, `tooth at ${s}`);
        }
      }
    }
  }
  assert.ok(runs > 10, `${runs} kerb runs`);
});

// Both sides' paint schemes share one channel of the road's track data (row 2, w: left + 4 * right), which the shader reads at
// the nearest station (roadmesh.js tnear): every station's code must come through the half floats and the folding of a long lap.
test('kerb paint schemes of both sides come back from the packed track data at every station', async () => {
  for (const id of ['arvenne', 'sarthe']) {
    const real = await course(id), n = real.n, folded = n > MAX_TEXTURE_2D;
    assert.equal(folded, id === 'sarthe', `${id}: ${n} stations`);
    // a lap that changes scheme often, each side on its own beat (every circuit keeps to one scheme today)
    const kerbScheme = [7, 5].map((beat) => Uint8Array.from({ length: n }, (_, i) => Math.floor(i / beat) % 3));
    const track = Object.create(real, { kerbScheme: { value: kerbScheme } });
    const data = halfArray(buildTrackData(track)), [tw] = roadTextureSizes(track), rows = Math.ceil(n / tw);
    const tex = folded ? foldData(data, n) : data;                                    // Road._data(): rgba16float texels
    const load = (i) => fromHalf(tex[((2 * rows + Math.floor(i / tw)) * tw + (i % tw)) * 4 + 3]);
    for (let i = 0; i < n; i++) assert.equal(load(i), kerbScheme[0][i] + 4 * kerbScheme[1][i], `${id}: station ${i}`);
  }
});
