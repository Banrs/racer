#!/usr/bin/env node
// The Ahmed body (Ahmed, Ramm and Faltin, SAE 840300): the test the tunnel has to pass before it says anything about the car.   ahmed.mjs OUT.bin SLANT_DEGREES
// 1.044 m long, 0.389 m wide, 0.288 m high, 50 mm above the road, front edges rounded with 100 mm, slant 222 mm long.
import { meshOf, writeMesh } from '../mesh.mjs';
const [out, slant] = [process.argv[2], +process.argv[3] * Math.PI / 180], L = 1.044, B = .3895 / 2, H = .288, R = .100, Z0 = .050, m = meshOf(), N = 24, M = 14;
// Cross-sections: a rectangle with rounded corners that shrinks over the nose.
const ring = (x) => { const c = Math.max(0, R - x), back = R - Math.sqrt(Math.max(0, R * R - c * c)), hw = B - back, lo = Z0 + back, hi = Z0 + H - back, r = R - back;
  const top = Math.min(hi, Z0 + H - Math.max(0, (x - (L - .222 * Math.cos(slant))) * Math.tan(slant))), pts = [], round = x < R ? Math.max(1e-4, r * (c / R)) : 1e-4;
  for (const [cw, ch, a0] of [[hw - round, top - round, 0], [-(hw - round), top - round, 1], [-(hw - round), lo + round, 2], [hw - round, lo + round, 3]]) for (let k = 0; k <= 6; k++) { const a = (a0 + k / 6) * Math.PI / 2; pts.push([x, cw + round * Math.cos(a), ch + round * Math.sin(a)]); }
  return pts; };
const xs = [...Array.from({ length: N }, (_, k) => R * (1 - Math.cos(k / N * Math.PI / 2))), R, .3, .55, L - .222 * Math.cos(slant), ...Array.from({ length: M }, (_, k) => L - .222 * Math.cos(slant) * (1 - (k + 1) / M))];
const rows = xs.map(ring), centre = Z0 + H / 2;
const tri = (a, b, c, mid) => { const u = b.map((x, k) => x - a[k]), v = c.map((x, k) => x - a[k]); let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]; const l = Math.hypot(...n); if (l < 1e-12) return; if (n.reduce((s, x, k) => s + x * (a[k] - mid[k]), 0) < 0) n = n.map(x => -x); n = n.map(x => x / l); m.tri(...[a, b, c].map(p => m.v(p, n, 0, 1))); };
for (let i = 0; i + 1 < rows.length; i++) for (let k = 0, n = rows[0].length; k < n; k++) { const [a, b, c, d] = [rows[i][k], rows[i][(k + 1) % n], rows[i + 1][(k + 1) % n], rows[i + 1][k]], mid = [Math.min(L - .3, Math.max(.2, a[0])), 0, Z0 + .11]; tri(a, b, c, mid); tri(a, c, d, mid); }
for (const row of [rows[0], rows.at(-1)]) for (let k = 0, n = row.length; k < n; k++) tri([row[0][0], 0, Z0 + .1], row[k], row[(k + 1) % n], [L / 2, 0, centre]);
writeMesh(out, m);
