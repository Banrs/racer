#!/usr/bin/env node
// The bare sheets of the form, uncut, with plain wheels: a quick look at proportions and reflections.   raw.mjs OUT.bin
import { writeMesh, meshOf } from './mesh.mjs';
import { NOSE, DOORS, TAIL, CANOPY, FASCIA, PKG } from '../../src/world/cars/arete/form.js';
import { linspace } from '../../src/world/cars/arete/cad.js';
const m = meshOf();
// Roughly what the cuts will take away: the arches, the fender behind the front wheel, the front of the rear quarter, sheets under others.
const arch = (p, s0, h0, r) => Math.hypot(p[0] - s0, p[2] - h0) < r && Math.abs(p[1]) > .905;
const skip = (k, p) => k !== 3 && (arch(p, -1.35, .350, .368) || arch(p, 1.35, .365, .382)) || k === 0 && (p[0] > -.93 + .10 * (p[2] - .4)) || k === 2 && p[0] < .42 + .5 * Math.max(0, Math.abs(p[2] - .48) - .10) || k === 1 && p[0] > .78
  || k === 3 && p[2] < .56;
for (const [k, surface] of [NOSE, DOORS, TAIL, CANOPY, FASCIA].entries()) for (const side of [1, -1]) {
  const nu = 160, nv = 90, ids = [], [u0, u1] = surface.domain;
  for (const u of linspace(u0, u1, nu)) for (const v of linspace(0, 1, nv)) { const { p, n } = surface.frame(u, v); const q = n[2] < 0 && 0 ? -1 : 1; ids.push(m.v([p[0], side * p[1], p[2]], [q * n[0], side * q * n[1], q * n[2]], k === 3 ? 3 : 0)); }
  for (let i = 0; i + 1 < nu; i++) for (let j = 0; j + 1 < nv; j++) { const P = k => m.p.slice(3 * k, 3 * k + 3), q0 = P(ids[i * nv + j]); if (skip(k, q0)) continue; const a = ids[i * nv + j], b = ids[i * nv + j + 1], c = ids[(i + 1) * nv + j + 1], d = ids[(i + 1) * nv + j]; m.tri(a, b, c); m.tri(a, c, d); }
}
for (const [s, half, { radius, width }] of [[PKG.sFront, PKG.halfTrackF, PKG.tyreF], [PKG.sRear, PKG.halfTrackR, PKG.tyreR]]) for (const side of [1, -1]) {
  const n = 72, x0 = side * (half - width / 2), x1 = side * (half + width / 2);
  for (const r0 of [0]) { const ring = linspace(0, 2 * Math.PI, n + 1).map(a => [Math.sin(a), Math.cos(a)]);
    for (let i = 0; i < n; i++) { const [a, b] = [ring[i], ring[i + 1]], P = (x, q, r) => [s + q[0] * r, x, radius + q[1] * r];
      const f = [P(x0, a, radius), P(x1, a, radius), P(x1, b, radius), P(x0, b, radius)].map((p, k) => m.v(p, [k < 2 ? a[0] : b[0], 0, k < 2 ? a[1] : b[1]], 6)); m.tri(f[0], f[1], f[2]); m.tri(f[0], f[2], f[3]);
      for (const x of [x0, x1]) { const nn = [0, x === x1 ? side : -side, 0], g = [P(x, a, radius), P(x, b, radius), P(x, [0, 0], 0)].map(p => m.v(p, nn, 6)); m.tri(...g); } } }
}
writeMesh(process.argv[2], m);
