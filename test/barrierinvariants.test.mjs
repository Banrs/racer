import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { inflateRawSync } from 'node:zlib';

// Shipped surveyed profiles (src/assets/<layout>_profile.bin, tools/survey/export_survey.py unpack_rows): 45 float32
// columns per lap station, stored as byte planes of row-delta uint32. Per side: the white-line offset (col 1 / 23),
// the kerb start and width (2, 3 / 24, 25) and the barrier offset (4 / 26), all metres from the centreline.
// Invariants every re-export must keep:
//  - a barrier never stands inside the white line (the surveyed walls that carry the line on their foot, e.g. the
//    Nordschleife start or the 24h link, sit 0.0-0.1 m beyond its centre: 5 cm of slack for the line's half-width)
//  - a kerb never reaches past the barrier.
const COLS = 45, LAYOUTS = ['spa', 'sarthe', 'nordschleife', 'nurburgring24h'];

function profile(layout) {
  const raw = inflateRawSync(readFileSync(new URL(`../src/assets/${layout}_profile.bin`, import.meta.url)));
  const n = raw.length / 4, rows = n / COLS, u = new Uint32Array(n), f = new Float32Array(u.buffer);
  for (let i = 0; i < n; i++) u[i] = raw[i] | (raw[n + i] << 8) | (raw[2 * n + i] << 16) | (raw[3 * n + i] << 24);
  for (let i = COLS; i < n; i++) u[i] = (u[i] + u[i - COLS]) >>> 0;
  assert.ok(Number.isInteger(rows) && rows > 1000, `${layout}: ${n} values are not whole rows`);
  return { f, rows };
}

for (const layout of LAYOUTS) {
  test(`${layout}: barriers stay outside the white line and the kerbs`, () => {
    const { f, rows } = profile(layout), bad = [];
    for (const [side, line, k0, kw, wall] of [['L', 1, 2, 3, 4], ['R', 23, 24, 25, 26]]) {
      for (let r = 0; r < rows; r++) {
        const o = r * COLS, w = f[o + wall];
        if (w - f[o + line] < -0.05) bad.push(`${side} ${r}: barrier ${(w - f[o + line]).toFixed(2)} m inside the line`);
        if (f[o + kw] > 0 && f[o + k0] + f[o + kw] > w + 1e-3) bad.push(`${side} ${r}: kerb past the barrier`);
      }
    }
    assert.deepEqual(bad.slice(0, 10), []);
  });
}
