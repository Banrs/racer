import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CIRCUITS } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack, kerbTooth, kerbStations } from '../src/world/track/track.js';
import { MAX_TEXTURE_2D, halfArray, fromHalf } from '../src/gpu/device.js';
import { buildTrackData, foldData, roadTextureSizes, ROAD_WGSL } from '../src/world/track/roadmesh.js';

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

// Both sides' paint schemes share one channel of the road's track data (row 2, w: left + 4 * right). Read through the
// linear sampler, as every other channel is, the two codes blend across a station where one of them changes: halfway
// between 1 + 4 * 1 and 1 + 4 * 2 the value is 7 = 3 + 4 * 1, a left scheme neither station has. So the kerb branch
// reads the channel at the nearest station (roadmesh.js tnear). The reads below are the shader's, done here in JS on
// the very texels the road uploads: the plain texture of a short lap and the folded one of a long lap.
test('kerb paint schemes are read at the nearest station, so one side changing never recolours the other', async () => {
  const fract = (x) => x - Math.floor(x);
  for (const id of ['arvenne', 'sarthe']) {
    const def = CIRCUITS.find((c) => c.id === id);
    await prepareCircuit(def);
    const real = getTrack(id), n = real.n, L = real.length, folded = n > MAX_TEXTURE_2D;
    assert.equal(folded, id === 'sarthe', `${id}: ${n} stations`);
    // a lap that changes scheme often, each side on its own beat (every circuit keeps to one scheme today)
    const kerbScheme = [Uint8Array.from({ length: n }, (_, i) => Math.floor(i / 7) % 3), Uint8Array.from({ length: n }, (_, i) => Math.floor(i / 5) % 3)];
    const track = Object.create(real, { kerbScheme: { value: kerbScheme } });
    const data = halfArray(buildTrackData(track)), [tw] = roadTextureSizes(track).trackData, rows = Math.ceil(n / tw);
    const tex = folded ? foldData(data, n) : data;                                    // Road._data(): rgba16float texels
    // row 2, w of station i: textureLoad on the plain texture, tload on the folded one
    const load = (i) => fromHalf(tex[((2 * rows + Math.floor(i / tw)) * tw + (i % tw)) * 4 + 3]);
    for (let i = 0; i < n; i++) assert.equal(load(i), kerbScheme[0][i] + 4 * kerbScheme[1][i], `${id}: station ${i}`);
    const near = (s) => load(Math.round(fract(s / L) * n) % n);                       // tnear(s, 2.0).w
    const blend = (s) => { const f = fract(s / L) * n, i0 = Math.floor(f) % n; return load(i0) + (load((i0 + 1) % n) - load(i0)) * (f - Math.floor(f)); };   // tdata(s, 2.0).w
    const sides = (w) => { const k = Math.round(w); return [k & 3, (k >> 2) & 3]; };  // select(schemes >> 2u, schemes, left) & 3u
    let bled = 0;
    for (let i = 0; i < n; i++) for (const u of [0.1, 0.3, 0.45, 0.55, 0.7, 0.9]) {
      const s = (i + u) * L / n, at = (i + Math.round(u)) % n, want = [kerbScheme[0][at], kerbScheme[1][at]];
      assert.deepEqual(sides(near(s)), want, `${id}: schemes at station ${i} + ${u}`);
      const was = sides(blend(s));
      if (was[0] !== kerbScheme[0][i] && was[0] !== kerbScheme[0][(i + 1) % n]) bled++;
    }
    assert.ok(bled > 100, `${id}: the filtered read is the one that bleeds (${bled} wrong left schemes)`);
    // and the shader is the one that reads it so
    const wgsl = ROAD_WGSL(n, !!track.surveyRoad), fn = wgsl.slice(wgsl.indexOf('fn tnear('), wgsl.indexOf('}', wgsl.indexOf('fn tnear(')));
    assert.match(wgsl, /let schemes = u32\(round\(tnear\(s, 2\.0\)\.w\)\);/);
    assert.match(fn, folded ? /return tload\(u32\(round\(fract\(s \/ ru\.length\) \* \d+\.0\)\) % \d+u, row\);/ : /textureLoad\(trackData, vec2i\(i32\(u32\(round\(fract\(s \/ ru\.length\) \* f32\(n\)\)\) % n\), i32\(row\)\), 0\)/);
    assert.ok(!/mix\(|textureSample/.test(fn), 'tnear does not filter');
    assert.ok(!/t2\.w/.test(wgsl), 'nothing reads the shared channel through the filter');
  }
});
