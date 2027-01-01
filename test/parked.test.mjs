import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ParkedCars, TYPES, shape, faces } from '../src/world/trackside/parkedcars.js';

test('every parked car is the size it says, faces outward and is closed by all levels of detail', () => {
  for (const [k, C] of TYPES.entries()) {
    const v = shape(C), n = v.length / 8, at = (i) => v.slice(i * 8, i * 8 + 8);
    assert.equal(n, shape(TYPES[0]).length / 8, 'one index list serves them all');
    let x0 = Infinity, x1 = -Infinity, half = 0, low = Infinity, roof = 0;
    for (let i = 0; i < n; i++) {
      const [x, y, z, part, a, b, c] = at(i);
      assert.ok(Math.abs(Math.hypot(a, b, c) - 1) < 1e-6, `type ${k}: a unit normal`);
      // Every yaw must fit the tile's 2.7 m radius and the depth test's
      // 2.8 m radius, including mirrors. Venue lots allow an 8% grade.
      assert.ok(Math.hypot(x, z) < 2.7 && Math.abs(y - 1) < 1.2);
      assert.ok(y - 0.08 * Math.abs(x) > -0.6 && y + 0.08 * Math.abs(x) < 2.7);
      low = Math.min(low, y);
      if (part > 1) continue;
      x0 = Math.min(x0, x); x1 = Math.max(x1, x); half = Math.max(half, Math.abs(z)); roof = Math.max(roof, y);
      // (away from the axis of the body)
      if (part === 0) assert.ok(b * (y - 0.45) + c * z > -1e-6, `type ${k}: point ${i} faces inward`);
    }
    assert.ok(Math.abs(x1 - x0 - C.L) < 0.12, `type ${k}: ${x1 - x0} m long`);
    assert.ok(Math.abs(2 * half - C.W) < 0.02, `type ${k}: ${2 * half} m wide`);
    assert.ok(Math.abs(roof - Math.max(...C.top.map((p) => p[1]))) < 0.03, `type ${k}: ${roof} m high`);
    assert.ok(Math.abs(low) < 1e-3, `type ${k} stands on its wheels`);
    for (const far of [0, 1, 2]) {
      const t = faces(far);
      assert.ok(t.every((i) => i >= 0 && i < n));
      assert.ok(t.length / 3 <= [1200, 320, 72][far]);
    }
  }
});

test('parked cars keep their place and paint in the tile they are drawn with', () => {
  const places = Array.from({ length: 40 }, (_, i) => ({ x: i * 9 - 150, y: 2 + i * 0.01, z: 30 - i * 4, tx: 0.6, tz: 0.8, slope: 0.01, type: i / 40, colour: [0.25, 0.01, 1] }));
  const P = new ParkedCars(places), words = new Uint32Array(P.data.buffer), seen = new Set();
  assert.equal(P.tiles.reduce((n, t) => n + t.count, 0), places.length);
  for (const t of P.tiles) for (let k = t.first; k < t.first + t.count; k++) {
    const [x, y, z] = P.data.slice(k * 8, k * 8 + 3);
    assert.ok([x, y, z].every((v, i) => v > t.min[i] && v < t.max[i]));
    assert.ok(P.data[k * 8 + 7] < TYPES.length);
    assert.equal(words[k * 8 + 3], (128 | 26 << 8 | 255 << 16 | (k % 7) << 24) >>> 0);       // (square roots, so dark paints keep their steps)
    seen.add(x.toFixed(2));
  }
  assert.equal(seen.size, places.length);
});
