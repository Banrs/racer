#!/usr/bin/env node
// Mesh audit for the procedural RB17 (src/world/cars/rb17.js).
//
//   node tools/rb17/audit.mjs [--sections a,b] [--verbose] [--strict]
//
// Per section: triangle count, degenerate triangles, bad normals, triangles wound against their vertex normals,
// and a clipping check: vertices of inner parts (carbon, glass, lamps, metal) that sit just outside the painted skin
// when seen from above, from the side or from the front. --strict exits 1 on any defect.
// CarMesh.build() drops zero-area triangles and winds each triangle to its vertex normals, so 'degen' and 'flipped'
// only catch what happens after the build. Two columns see through that: 'opposed' counts vertices whose normal points
// against the face of an incident triangle (folded geometry), 'zeroN' the normals CarMesh.v had to replace. Both are
// listed, not counted as defects.
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const { buildRB17Car } = await import(pathToFileURL(join(ROOT, 'src', 'world', 'cars', 'rb17.js')).href);
const { ZONE } = await import(pathToFileURL(join(ROOT, 'src', 'world', 'carslot.js')).href);
const { CarMesh } = await import(pathToFileURL(join(ROOT, 'src', 'world', 'cars', 'rb17', 'cad.js')).href);
const ZONE_NAME = Object.fromEntries(Object.entries(ZONE).map(([k, v]) => [v, k]));

const argv = process.argv.slice(2);
const flag = (name) => argv.includes(name);
const value = (name) => { const i = argv.indexOf(name); return i >= 0 ? argv[i + 1] : null; };
const ALL = ['body', 'forebody', 'greenhouse', 'wheels', 'suspension', 'cockpit', 'sidepod', 'rear'];
const sections = value('--sections')?.split(',') ?? ALL;
const verbose = flag('--verbose');

// Parts that stand outside the painted skin on purpose: [s0, s1, |w|0, |w|1, h0, h1].
const box = (name, s0, s1, w0, w1, h0, h1) => ({
  name, in: (p) => p.s >= s0 && p.s <= s1 && Math.abs(p.w) >= w0 && Math.abs(p.w) <= w1 && p.h >= h0 && p.h <= h1,
});
const EXPECTED = [
  box('front wing endplate', -2.42, -1.88, 0.96, 1.03, 0.03, 0.30),
  box('endplate stay and boss', -2.14, -2.03, 0.90, 1.00, 0.15, 0.21),
  // the dark underside of the fender cap's edge, which stands over the shoulder beneath it
  box('underside of the fender cap', -1.98, -0.98, 0.78, 0.99, 0.60, 0.80),
];

const CELL = 0.004;           // metres per height-map cell
const POKE_MIN = 0.0008;      // a vertex this far outside the paint counts as poking through
const POKE_MAX = 0.045;       // anything further out is a separate part (mirror, wing), not a poke

// Height map of the painted skin along one car-frame axis: for each (a, b) cell, the outermost paint coordinate.
// axis 2 = from above (h), axis 1 = from the right side (w), axis 0 = from the front (-s).
function paintMap(mesh, axis, sign) {
  const [ia, ib] = axis === 2 ? [0, 1] : axis === 1 ? [0, 2] : [1, 2];
  const P = mesh.car, I = mesh.indices, Z = mesh.zones, N = mesh.carN;
  const map = new Map();
  const key = (a, b) => (a + 4096) * 16384 + (b + 4096);
  for (let t = 0; t < I.length; t += 3) {
    const i0 = I[t], i1 = I[t + 1], i2 = I[t + 2];
    if (Z[i0] !== ZONE.PAINT) continue;
    // Outward-facing paint only: an inner flange or return lip is not the skin.
    if ((N[i0 * 3 + axis] + N[i1 * 3 + axis] + N[i2 * 3 + axis]) * sign < 0.75) continue;
    const a0 = P[i0 * 3 + ia], b0 = P[i0 * 3 + ib], c0 = P[i0 * 3 + axis] * sign;
    const a1 = P[i1 * 3 + ia], b1 = P[i1 * 3 + ib], c1 = P[i1 * 3 + axis] * sign;
    const a2 = P[i2 * 3 + ia], b2 = P[i2 * 3 + ib], c2 = P[i2 * 3 + axis] * sign;
    const det = (b1 - b2) * (a0 - a2) + (a2 - a1) * (b0 - b2);
    if (Math.abs(det) < 1e-12) continue;
    const amin = Math.floor(Math.min(a0, a1, a2) / CELL), amax = Math.floor(Math.max(a0, a1, a2) / CELL);
    const bmin = Math.floor(Math.min(b0, b1, b2) / CELL), bmax = Math.floor(Math.max(b0, b1, b2) / CELL);
    for (let ca = amin; ca <= amax; ca++) {
      for (let cb = bmin; cb <= bmax; cb++) {
        const a = (ca + 0.5) * CELL, b = (cb + 0.5) * CELL;
        const l0 = ((b1 - b2) * (a - a2) + (a2 - a1) * (b - b2)) / det;
        const l1 = ((b2 - b0) * (a - a2) + (a0 - a2) * (b - b2)) / det;
        const l2 = 1 - l0 - l1;
        if (l0 < -0.02 || l1 < -0.02 || l2 < -0.02) continue;
        const c = l0 * c0 + l1 * c1 + l2 * c2, k = key(ca, cb);
        const prev = map.get(k);
        if (prev === undefined || c > prev) map.set(k, c);
      }
    }
  }
  return { map, key, ia, ib, axis, sign };
}

function pokes(mesh, pm) {
  const P = mesh.car, Z = mesh.zones, out = [];
  for (let i = 0; i < Z.length; i++) {
    if (Z[i] === ZONE.PAINT || Z[i] === ZONE.ACCENT) continue;
    const a = P[i * 3 + pm.ia], b = P[i * 3 + pm.ib], c = P[i * 3 + pm.axis] * pm.sign;
    const ca = Math.floor(a / CELL), cb = Math.floor(b / CELL);
    // Require paint in the whole 3 x 3 neighbourhood: a vertex at the rim of a trimmed opening is not a poke.
    let ref = -Infinity, covered = true;
    for (let da = -1; da <= 1 && covered; da++) {
      for (let db = -1; db <= 1; db++) {
        const h = pm.map.get(pm.key(ca + da, cb + db));
        if (h === undefined) { covered = false; break; }
        if (h > ref) ref = h;
      }
    }
    if (!covered) continue;
    const d = c - ref;
    if (d > POKE_MIN && d < POKE_MAX) out.push({ i, d, s: P[i * 3], w: P[i * 3 + 1], h: P[i * 3 + 2], zone: Z[i] });
  }
  return out;
}

function carFrame(mesh) {
  const n = mesh.zones.length, car = new Float32Array(n * 3), carN = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    car[i * 3] = mesh.positions[i * 3 + 2]; car[i * 3 + 1] = mesh.positions[i * 3]; car[i * 3 + 2] = mesh.positions[i * 3 + 1];
    carN[i * 3] = mesh.normals[i * 3 + 2]; carN[i * 3 + 1] = mesh.normals[i * 3]; carN[i * 3 + 2] = mesh.normals[i * 3 + 1];
  }
  return { ...mesh, car, carN };
}

function basic(mesh) {
  const P = mesh.positions, N = mesh.normals, I = mesh.indices;
  const r = { tris: I.length / 3, verts: mesh.zones.length, degen: [], badN: [], flipped: [], zones: {} };
  for (let i = 0; i < mesh.zones.length; i++) {
    const l = Math.hypot(N[i * 3], N[i * 3 + 1], N[i * 3 + 2]);
    if (!(Math.abs(l - 1) < 1e-3) || !Number.isFinite(P[i * 3] + P[i * 3 + 1] + P[i * 3 + 2])) r.badN.push(i);
  }
  for (let t = 0; t < I.length; t += 3) {
    const a = I[t] * 3, b = I[t + 1] * 3, c = I[t + 2] * 3;
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
    const vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const area = 0.5 * Math.hypot(nx, ny, nz);
    const zn = ZONE_NAME[mesh.zones[I[t]]] ?? `zone${mesh.zones[I[t]]}`;
    r.zones[zn] = (r.zones[zn] ?? 0) + 1;
    if (!(area > 1e-10)) { r.degen.push(t / 3); continue; }
    const d = nx * (N[a] + N[b] + N[c]) + ny * (N[a + 1] + N[b + 1] + N[c + 1]) + nz * (N[a + 2] + N[b + 2] + N[c + 2]);
    if (d < 0) r.flipped.push(t / 3);
  }
  return r;
}

// Vertices whose normal has a negative dot product with the face normal of an incident triangle.
function opposed(mesh) {
  const P = mesh.positions, N = mesh.normals, I = mesh.indices, bad = new Set();
  for (let t = 0; t < I.length; t += 3) {
    const a = I[t] * 3, b = I[t + 1] * 3, c = I[t + 2] * 3;
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
    const vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const k of [a, b, c]) if (nx * N[k] + ny * N[k + 1] + nz * N[k + 2] < 0) bad.add(k / 3);
  }
  return [...bad];
}

function where(mesh, tri) {
  const P = mesh.positions, I = mesh.indices, a = I[tri * 3] * 3;
  return `s=${P[a + 2].toFixed(3)} w=${P[a].toFixed(3)} h=${P[a + 1].toFixed(3)} ${ZONE_NAME[mesh.zones[I[tri * 3]]]}`;
}

// Group pokes into 6 cm boxes so a report names places, not vertices.
function clusters(list) {
  const boxes = new Map();
  for (const p of list) {
    const k = `${Math.round(p.s / 0.06)}|${Math.round(p.w / 0.06)}|${Math.round(p.h / 0.06)}|${p.zone}`;
    const b = boxes.get(k) ?? { n: 0, d: 0, s: 0, w: 0, h: 0, zone: p.zone };
    b.n++; b.d = Math.max(b.d, p.d); b.s += p.s; b.w += p.w; b.h += p.h;
    boxes.set(k, b);
  }
  return [...boxes.values()].map((b) => ({ ...b, s: b.s / b.n, w: b.w / b.n, h: b.h / b.n })).sort((x, y) => y.n - x.n);
}

const t0 = Date.now();
const fullCar = await buildRB17Car({ sections, keepCaches: true });
const full = carFrame(fullCar.body);
const skins = [
  ['above', paintMap(full, 2, 1)],
  ['right', paintMap(full, 1, 1)],
  ['left', paintMap(full, 1, -1)],
  ['front', paintMap(full, 0, -1)],
];

let defects = 0, bodyTris = 0;
const row = (name, b, extra) => `${name.padEnd(11)} ${String(b.tris).padStart(6)} ${String(b.verts).padStart(8)} ${String(b.degen.length).padStart(7)} ${String(b.badN.length).padStart(5)} ${String(b.flipped.length).padStart(8)} ${String(b.opposed.length).padStart(8)} ${String(b.zeroN).padStart(6)}  ${extra}`;
console.log('section      tris    verts   degen  badN  flipped  opposed  zeroN  pokes(above/right/left/front)');
for (const name of sections) {
  let car;
  const zero0 = CarMesh.badNormals;
  try { car = await buildRB17Car({ sections: [name], keepCaches: true }); } catch (err) { console.log(`${name.padEnd(11)} FAILED: ${err.message}`); defects++; continue; }
  if (!car.body.indices.length) continue;
  const mesh = carFrame(car.body), b = { ...basic(mesh), opposed: opposed(mesh), zeroN: CarMesh.badNormals - zero0 };
  const pk = skins.map(([, pm]) => pokes(mesh, pm).filter((p) => !EXPECTED.some((e) => e.in(p))));
  bodyTris += b.tris;
  // From above is the check that counts: nothing but paint may show over the painted skin. From the sides and the
  // front the map also sees inner parts through the wheel openings and the intake, so those are listed, not counted.
  defects += b.degen.length + b.badN.length + b.flipped.length + pk[0].length;
  console.log(row(name, b, pk.map((l) => l.length).join(' / ')));
  if (verbose) {
    console.log(`    zones: ${Object.entries(b.zones).map(([k, v]) => `${k} ${v}`).join(', ')}`);
    for (const t of b.degen.slice(0, 12)) console.log(`    degenerate tri ${t}: ${where(mesh, t)}`);
    for (const t of b.flipped.slice(0, 12)) console.log(`    flipped tri ${t}: ${where(mesh, t)}`);
    for (const i of b.badN.slice(0, 12)) console.log(`    bad normal vertex ${i}: s=${mesh.car[i * 3].toFixed(3)} w=${mesh.car[i * 3 + 1].toFixed(3)} h=${mesh.car[i * 3 + 2].toFixed(3)}`);
    for (const c of clusters(b.opposed.map((i) => ({ s: mesh.car[i * 3], w: mesh.car[i * 3 + 1], h: mesh.car[i * 3 + 2], d: 0, zone: mesh.zones[i] }))).slice(0, 10)) {
      console.log(`    opposed ${String(c.n).padStart(4)} verts near s=${c.s.toFixed(2)} w=${c.w.toFixed(2)} h=${c.h.toFixed(2)} ${ZONE_NAME[c.zone]}`);
    }
    pk.forEach((list, k) => {
      for (const c of clusters(list).slice(0, 10)) {
        console.log(`    poke ${skins[k][0].padEnd(5)} ${String(c.n).padStart(4)} verts, up to ${(c.d * 1000).toFixed(1)} mm, near s=${c.s.toFixed(2)} w=${c.w.toFixed(2)} h=${c.h.toFixed(2)} ${ZONE_NAME[c.zone]}`);
      }
    });
  }
}

const tri = (m) => m.indices.length / 3;
const wheelTris = 2 * tri(fullCar.wheel) + 2 * tri(fullCar.wheelRear);
for (const [name, mesh] of [['wheel front', fullCar.wheel], ['wheel rear', fullCar.wheelRear]]) {
  if (!mesh.indices.length) continue;
  const b = { ...basic(mesh), opposed: opposed(mesh), zeroN: '-' };
  defects += b.degen.length + b.badN.length + b.flipped.length;
  console.log(row(name, b, '(x2)'));
}
console.log(`body ${bodyTris.toLocaleString('en')} + wheels ${wheelTris.toLocaleString('en')} = ${(bodyTris + wheelTris).toLocaleString('en')} triangles, ${defects} defects, ${Date.now() - t0} ms`);
if (flag('--strict') && defects) process.exit(1);
