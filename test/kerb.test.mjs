import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CIRCUITS } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack, kerbTooth, kerbStations } from '../src/world/track/track.js';

// The kerb mesh's rows (roadmesh.js) sample the physics' saw-teeth at their peaks and troughs, so the drawn teeth,
// linear between rows, are the teeth the wheels feel.
test('kerb mesh rows follow the physics saw-teeth (arvenne)', async () => {
  const def = CIRCUITS.find((c) => c.id === 'arvenne');
  await prepareCircuit(def);
  const t = getTrack(def.id), n = t.n, L = t.length;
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
