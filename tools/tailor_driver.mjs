#!/usr/bin/env node
// Tailors the racing driver's overall: takes the imported body (tools/README.md; its suit is drawn tight on the figure),
// cuts an overall with real ease over it and drapes that as cloth, standing and seated. The folds are the cloth's own.
//
//   git show e13e68c:src/assets/driver_body.bin > /tmp/body.bin
//   node tools/tailor_driver.mjs /tmp/body.bin [--out tools/driver/driver_body.bin]
//
// The suit's surface becomes the body under it (softened, and drawn in by the room the under-layers leave). The overall is
// the same surface, each triangle cut in four, with longer edges round the limbs and along them. It is relaxed (XPBD: edge
// lengths, bending, friction on the body, cloth against cloth, gravity) twice: standing with the arms down, then moved
// into the driving seat. Both shapes are taken back through the skinning to the rest pose, where the game blends them by
// how far each joint is bent (world/people/figure.js).
//
// The asset: the kept pieces of the old body in its own format, their suit at the pattern's shape, then the two shapes of
// the cloth, as offsets from the pattern (corners) and from the mean of an edge's ends (its middle).
import { readFileSync, writeFileSync } from 'node:fs';
import { deflateRawSync, inflateRawSync } from 'node:zlib';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2), outAt = args.indexOf('--out');
const outFile = outAt >= 0 ? args.splice(outAt, 2)[1] : join(ROOT, 'tools/driver/driver_body.bin');
if (!args[0]) { console.error('usage: node tools/tailor_driver.mjs <body.bin> [--out file]'); process.exit(1); }
const { decodeMesh, subdivide } = await import('./bake/driverbody.mjs');
const { GROUPS } = await import('./bake/driverskin.mjs');
const { PZONE } = await import(pathToFileURL(join(ROOT, 'src/world/people/assets.js')));
const { DRIVER_BODY } = await import(pathToFileURL(join(ROOT, 'src/world/people/driverbody.js')));
const raw = inflateRawSync(readFileSync(args[0])), body = decodeMesh(raw);
// The imported weights are for 22 joints (tools/bake/driverskin.mjs spreads them over the game's), and so is the drape.
const JOINT = { spine: 'spine1', chest: 'spine3', upperChest: 'spine4', neck: 'neck1' };
const BONES = GROUPS.map((name, i) => ({ name, parent: i < 6 ? i - 1 : /^clavicle/.test(name) ? 3 : /^thigh/.test(name) ? 0 : i - 2, head: DRIVER_BODY.bones.find((b) => b.name === (JOINT[name] ?? name)).head }));
const NB = BONES.length, BONE = Object.fromEntries(BONES.map((b, i) => [b.name, i]));

const DEG = Math.PI / 180, { min, max, abs, hypot, floor, sqrt } = Math;
const lerp = (a, b, t) => a + (b - a) * t, ease = (a, b, x) => { const t = min(1, max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const AXES = [0, 1, 2], sub3 = (a, b) => AXES.map((k) => a[k] - b[k]), unit3 = (v) => { const l = hypot(...v) || 1; return v.map((x) => x / l); };
const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

// ---------------------------------------------------------------- the pieces: which are kept, and which is the overall
const { positions: P, indices: I, zones: Z } = body, NV = Z.length;
const point = (v) => [P[v * 3], P[v * 3 + 1], P[v * 3 + 2]];
const weld = new Int32Array(NV), seen = new Map();
for (let i = 0; i < NV; i++) { const k = Z[i] + ':' + point(i).map((x) => Math.round(x * 2e4)).join(); if (!seen.has(k)) seen.set(k, i); weld[i] = seen.get(k); }
const parent = Int32Array.from({ length: NV }, (_, i) => i), find = (x) => { while (parent[x] !== x) x = parent[x] = parent[parent[x]]; return x; };
for (let t = 0; t < I.length; t += 3) for (const k of [1, 2]) parent[find(weld[I[t]])] = find(weld[I[t + k]]);
const pieces = new Map();
for (let t = 0; t < I.length; t += 3) {
  const r = find(weld[I[t]]); let p = pieces.get(r);
  if (!p) pieces.set(r, p = { zone: Z[I[t]], tris: [], lo: [9, 9, 9], hi: [-9, -9, -9] });
  p.tris.push(t);
  for (let k = 0; k < 3; k++) point(I[t + k]).forEach((x, j) => { p.lo[j] = min(p.lo[j], x); p.hi[j] = max(p.hi[j], x); });
}
const suit = [...pieces.values()].filter((p) => p.zone === PZONE.SUIT).sort((a, b) => b.tris.length - a.tris.length);
const kept = [...pieces.values()].filter((p) => p.zone === PZONE.GLOVE || p.zone === PZONE.BALACLAVA
  || p === suit[1]                                                   // the collar, rolled
  || (p.zone === PZONE.TRIM && (p.lo[1] > 1.52 || (p.lo[1] > 1.07 && p.hi[1] < 1.12))));      // its edge, and the belt

// The turned-in hem of the old suit: its faces look at the leg.
const turnedIn = (t) => {
  const p = [0, 1, 2].map((k) => point(I[t + k]));
  if (min(p[0][1], p[1][1], p[2][1]) > 0.125) return false;
  const n = unit3(cross3(sub3(p[1], p[0]), sub3(p[2], p[0]))), c = AXES.map((k) => (p[0][k] + p[1][k] + p[2][k]) / 3);
  const rx = c[0] - (c[0] < 0 ? -0.2 : 0.204), rz = c[2] - 0.06;
  return (n[0] * rx + n[2] * rz) / hypot(rx, rz) < 0.55;
};
// The mesh written out: the kept pieces, then the overall's corners.
const vertices = [], index = [], newOf = new Map();
const keep = (v) => { let i = newOf.get(v); if (i === undefined) { newOf.set(v, i = vertices.length); vertices.push(v); } return i; };
for (const p of kept) for (const t of p.tris) for (let k = 0; k < 3; k++) index.push(keep(I[t + k]));
const SUIT_VERTEX = vertices.length, SUIT_INDEX = index.length;
for (const t of suit[0].tris) {
  const c = [0, 1, 2].map((k) => weld[I[t + k]]);
  if (c[0] !== c[1] && c[1] !== c[2] && c[0] !== c[2] && !turnedIn(t)) for (const v of c) index.push(keep(v));
}

// ---------------------------------------------------------------- the pattern: the old surface, the legs tapered to the boot
const NC = vertices.length - SUIT_VERTEX, corners = Uint32Array.from(index.slice(SUIT_INDEX), (i) => i - SUIT_VERTEX);
const { fine: F, ends, count: N } = subdivide(corners, NC), NF = F.length / 3;
const pattern = new Float64Array(N * 3), weights = Array.from({ length: N }, () => new Float64Array(NB));
for (let i = 0; i < NC; i++) {
  const v = vertices[SUIT_VERTEX + i], p = point(v);
  for (let k = 0; k < 4; k++) weights[i][body.joints[v * 4 + k]] += body.weights[v * 4 + k] / 255;
  if (p[1] < 0.5 && abs(p[0]) < 0.4) {
    const s = p[0] < 0 ? 'L' : 'R', a = BONES[BONE['shin' + s]].head, b = BONES[BONE['foot' + s]].head, k = (p[1] - a[1]) / (b[1] - a[1]);
    const cx = lerp(a[0], b[0], k), cz = lerp(a[2], b[2], k) + 0.004, r = hypot(p[0] - cx, p[2] - cz);
    const m = lerp(1, min(1, lerp(0.060, 0.050, ease(0.3, 0.12, p[1])) / r), 0.9 * ease(0.50, 0.12, p[1]));
    p[0] = cx + (p[0] - cx) * m; p[2] = cz + (p[2] - cz) * m;
  }
  pattern.set(p, i * 3);
}
for (let i = NC; i < N; i++) {
  const a = ends[(i - NC) * 2], b = ends[(i - NC) * 2 + 1];
  for (let k = 0; k < 3; k++) pattern[i * 3 + k] = (pattern[a * 3 + k] + pattern[b * 3 + k]) / 2;
  for (let k = 0; k < NB; k++) weights[i][k] = (weights[a][k] + weights[b][k]) / 2;
}
const at = (i) => [pattern[i * 3], pattern[i * 3 + 1], pattern[i * 3 + 2]];

// edges, the pairs across each edge (bending), neighbours, and the open ends
const edgeOf = new Map();
for (let t = 0; t < NF * 3; t += 3) for (let k = 0; k < 3; k++) {
  const a = F[t + k], b = F[t + (k + 1) % 3], q = min(a, b) * N + max(a, b);
  if (!edgeOf.has(q)) edgeOf.set(q, [min(a, b), max(a, b)]);
  edgeOf.get(q).push(F[t + (k + 2) % 3]);
}
const edges = [], bends = [], near = Array.from({ length: N }, () => []), open = new Float64Array(N).fill(9);
let front = [];
for (const [a, b, c, d] of edgeOf.values()) {
  edges.push([a, b]); near[a].push(b); near[b].push(a);
  if (d !== undefined) bends.push([c, d]); else for (const v of [a, b]) if (open[v]) { open[v] = 0; front.push(v); }
}
while (front.length) {                    // the distance from an open end, along the cloth
  const next = [];
  for (const v of front) for (const w of near[v]) { const d = open[v] + hypot(...sub3(at(v), at(w))); if (d < open[w] - 1e-6 && d < 0.2) { open[w] = d; next.push(w); } }
  front = next;
}
function normalsOf(X) {
  const n = new Float64Array(N * 3);
  for (let t = 0; t < NF * 3; t += 3) {
    const a = F[t] * 3, b = F[t + 1] * 3, c = F[t + 2] * 3;
    const ux = X[b] - X[a], uy = X[b + 1] - X[a + 1], uz = X[b + 2] - X[a + 2], vx = X[c] - X[a], vy = X[c + 1] - X[a + 1], vz = X[c + 2] - X[a + 2];
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    for (const q of [a, b, c]) { n[q] += x; n[q + 1] += y; n[q + 2] += z; }
  }
  for (let i = 0; i < N * 3; i += 3) { const l = hypot(n[i], n[i + 1], n[i + 2]) || 1; n[i] /= l; n[i + 1] /= l; n[i + 2] /= l; }
  return n;
}

// ---------------------------------------------------------------- ease: how much longer the cloth is than the body
const EASE = { torso: [1.05, 1.03], chest: [1.03, 1.03], yoke: [1.02, 1.02], thigh: [1.05, 1.045], shin: [1.08, 1.06], upperArm: [1.09, 1.06], forearm: [1.11, 1.085] };   // round the limb, along it
const UP = [0, 1, 0], along = (a, b) => unit3(sub3(BONES[BONE[b]].head, BONES[BONE[a]].head));
const LIMBS = ['L', 'R'].flatMap((s) => [
  [['upperArm' + s], EASE.upperArm, along('upperArm' + s, 'forearm' + s)], [['forearm' + s, 'hand' + s], EASE.forearm, along('forearm' + s, 'hand' + s)],
  [['thigh' + s], EASE.thigh, along('thigh' + s, 'shin' + s)], [['shin' + s, 'foot' + s], EASE.shin, along('shin' + s, 'foot' + s)], [['clavicle' + s], EASE.yoke, UP]])
  .concat([[['hips', 'spine', 'chest'], EASE.torso, UP], [['upperChest', 'neck'], EASE.chest, UP]])
  .map(([names, e, axis]) => [names.map((n) => BONE[n]), e, axis.map((x) => x * Math.sign(axis[1]))]);
const cut = weights.map((w) => {
  let round = 0, long = 0, sum = 0; const axis = [0, 0, 0];
  for (const [bones, e, a] of LIMBS) { let k = 0; for (const b of bones) k += w[b]; round += k * e[0]; long += k * e[1]; sum += k; for (let j = 0; j < 3; j++) axis[j] += k * a[j]; }
  return { round: round / sum, long: long / sum, axis: unit3(axis) };
});
const lengths = ([a, b]) => {
  const d = sub3(at(b), at(a)), A = cut[a], B = cut[b], axis = unit3(A.axis.map((x, k) => x + B.axis[k])), l = hypot(...d);
  const al = d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2], k = ease(0, 0.05, min(open[a], open[b]));
  return [l, hypot(al * lerp(1, (A.long + B.long) / 2, k), sqrt(max(0, l * l - al * al)) * lerp(1, (A.round + B.round) / 2, k))];
};
const flatten = (pairs) => ({ n: pairs.length, a: Int32Array.from(pairs, (p) => p[0]), b: Int32Array.from(pairs, (p) => p[1]), from: Float64Array.from(pairs, (p) => lengths(p)[0]), to: Float64Array.from(pairs, (p) => lengths(p)[1]) });
const stretch = flatten(edges), bend = flatten(bends);

// ---------------------------------------------------------------- the body under it
const soft = pattern.slice();
for (let it = 0; it < 220; it++) {        // (no muscles show through three layers, and the seat has a gusset)
  const Y = soft.slice();
  for (let i = 0; i < N; i++) {
    const [x, y] = at(i), seat = ease(0.09, 0.03, abs(x - 0.002)) * ease(0.70, 0.78, y) * ease(1.02, 0.94, y), k = it < 10 ? 0.5 : 0.5 * seat;
    if (open[i] < 0.03 || k < 0.01) continue;
    for (let j = 0; j < 3; j++) { let m = 0; for (const w of near[i]) m += Y[w * 3 + j]; soft[i * 3 + j] = lerp(Y[i * 3 + j], m / near[i].length, k); }
  }
}
const softN = normalsOf(soft), skin = soft.map((x, q) => { const i = floor(q / 3); return x - softN[q] * lerp(0.006, 0.012, ease(1.04, 1.09, cut[i].round)) * ease(0, 0.06, open[i]); });
const waist = Uint8Array.from({ length: N }, (_, i) => weights[i][0] + weights[i][1] + weights[i][2] > 0.5 && abs(at(i)[1] - 1.093) < 0.016 ? 1 : 0);
const sewn = Uint8Array.from({ length: N }, (_, i) => open[i] < 0.012 || at(i)[1] > 1.512 ? 1 : 0);     // cuffs, hems, collar

// ---------------------------------------------------------------- poses (3x3 rotations, row-major): 0 standing, 1 at the wheel
const mul = (a, b) => { const o = new Array(9); for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c]; return o; };
const turn = (m, v) => [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2], m[6] * v[0] + m[7] * v[1] + m[8] * v[2]];
const about = (axis, degrees) => { const [x, y, z] = unit3(axis), a = degrees * DEG, c = Math.cos(a), s = Math.sin(a), t = 1 - c; return [t * x * x + c, t * x * y - s * z, t * x * z + s * y, t * x * y + s * z, t * y * y + c, t * y * z - s * x, t * x * z - s * y, t * y * z + s * x, t * z * z + c]; };
function pose(k) {
  const L = { spine: about([1, 0, 0], -8 * k), chest: about([1, 0, 0], -8 * k) };
  for (const [s, g] of [['L', -1], ['R', 1]]) {
    L['clavicle' + s] = about(UP, g * 12 * k);
    L['upperArm' + s] = mul(about([1, 0, 0], 62 * k), about([0, 0, 1], -g * 29));
    L['forearm' + s] = about(cross3(along('upperArm' + s, 'forearm' + s), along('forearm' + s, 'hand' + s)), lerp(-24, 42, k));
    L['thigh' + s] = mul(about([0, 0, 1], -g * 3 * (1 - k)), about([1, 0, 0], 82 * k));
    L['shin' + s] = about([1, 0, 0], -88 * k); L['foot' + s] = about([1, 0, 0], 12 * k);
  }
  const M = [], T = [];
  BONES.forEach((b, i) => {
    const local = L[b.name] || [1, 0, 0, 0, 1, 0, 0, 0, 1];
    if (b.parent < 0) { M[i] = local; T[i] = b.head; return; }
    M[i] = mul(M[b.parent], local);
    T[i] = turn(M[b.parent], sub3(b.head, BONES[b.parent].head)).map((x, j) => x + T[b.parent][j]);
  });
  return M.map((m, i) => [...m, ...sub3(T[i], turn(m, BONES[i].head))]);
}
const blend = (S, i) => { const m = new Array(12).fill(0); for (let b = 0; b < NB; b++) if (weights[i][b]) for (let k = 0; k < 12; k++) m[k] += weights[i][b] * S[b][k]; return m; };
const moved = (S, i, p) => { const m = blend(S, i); return turn(m, p).map((x, k) => x + m[9 + k]); };
const unmoved = (S, i, p) => {             // the inverse of the blended matrix
  const m = blend(S, i), q = [p[0] - m[9], p[1] - m[10], p[2] - m[11]], c0 = [m[0], m[3], m[6]], c1 = [m[1], m[4], m[7]], c2 = [m[2], m[5], m[8]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], det = dot(c0, cross3(c1, c2));
  return [dot(q, cross3(c1, c2)) / det, dot(c0, cross3(q, c2)) / det, dot(c0, cross3(c1, q)) / det];
};
// The body itself is posed with dual quaternions, which keep the volume of a bent elbow or knee.
function dualQuaternion(m) {
  const [a, b, c, d, e, f, g, h, i, x, y, z] = m, t = a + e + i; let q;
  if (t > 0) { const s = sqrt(t + 1) * 2; q = [s / 4, (h - f) / s, (c - g) / s, (d - b) / s]; }
  else if (a > e && a > i) { const s = sqrt(1 + a - e - i) * 2; q = [(h - f) / s, s / 4, (b + d) / s, (c + g) / s]; }
  else if (e > i) { const s = sqrt(1 + e - a - i) * 2; q = [(c - g) / s, (b + d) / s, s / 4, (f + h) / s]; }
  else { const s = sqrt(1 + i - a - e) * 2; q = [(d - b) / s, (c + g) / s, (f + h) / s, s / 4]; }
  const [w, i1, j1, k1] = q;
  return [...q, -0.5 * (x * i1 + y * j1 + z * k1), 0.5 * (x * w + y * k1 - z * j1), 0.5 * (-x * k1 + y * w + z * i1), 0.5 * (x * j1 - y * i1 + z * w)];
}
function rounded(D, i, p) {
  const o = new Array(8).fill(0); let first = null;
  for (let b = 0; b < NB; b++) if (weights[i][b]) { const d = D[b]; first ??= d; const k = first[0] * d[0] + first[1] * d[1] + first[2] * d[2] + first[3] * d[3] < 0 ? -weights[i][b] : weights[i][b]; for (let j = 0; j < 8; j++) o[j] += k * d[j]; }
  const l = hypot(o[0], o[1], o[2], o[3]), [a, x, y, z, d, e, f, g] = o.map((v) => v / l), v = [x, y, z];
  const u = cross3(v, p).map((c, j) => c + a * p[j]), r = cross3(v, u);
  return [p[0] + 2 * r[0] + 2 * (-d * x + e * a - f * z + g * y), p[1] + 2 * r[1] + 2 * (-d * y + e * z + f * a - g * x), p[2] + 2 * r[2] + 2 * (-d * z - e * y + f * x + g * a)];
}

// ---------------------------------------------------------------- the cloth
const GRAVITY = 5, SUBSTEPS = 14, STIFF = 0.2, CLEAR = 0.0025, FRICTION = 0.35, DAMP = 0.975, THICK = 0.0068;
const X = new Float64Array(N * 3), V = new Float64Array(N * 3), Q = new Float64Array(N * 3), under = new Float64Array(N * 3), held = new Float64Array(N * 3);
const contact = Int32Array.from({ length: N }, (_, i) => i);
let underN = null;
function place(S) {
  const D = S.map(dualQuaternion);
  for (let i = 0; i < N; i++) { under.set(rounded(D, i, [skin[i * 3], skin[i * 3 + 1], skin[i * 3 + 2]]), i * 3); if (sewn[i]) held.set(moved(S, i, at(i)), i * 3); }
  underN = normalsOf(under);
}
function hold(set, amount, k) {
  for (let e = 0; e < set.n; e++) {
    const a = set.a[e], b = set.b[e], wa = 1 - sewn[a], wb = 1 - sewn[b];
    if (!(wa + wb)) continue;
    const o = a * 3, q = b * 3, dx = X[q] - X[o], dy = X[q + 1] - X[o + 1], dz = X[q + 2] - X[o + 2], l = sqrt(dx * dx + dy * dy + dz * dz) || 1e-9;
    const m = k * (l - lerp(set.from[e], set.to[e], amount)) / l / (wa + wb);
    X[o] += dx * m * wa; X[o + 1] += dy * m * wa; X[o + 2] += dz * m * wa; X[q] -= dx * m * wb; X[q + 1] -= dy * m * wb; X[q + 2] -= dz * m * wb;
  }
}
// Cloth against cloth: points a few centimetres apart in the pattern keep the cloth's thickness between them.
const HASH = 1 << 17, head = new Int32Array(HASH), link = new Int32Array(N), cell = new Int32Array(N * 3), hash = (x, y, z) => ((x * 73856093) ^ (y * 19349663) ^ (z * 83492791)) & (HASH - 1);
function layers() {
  head.fill(-1);
  for (let i = 0; i < N; i++) { const o = i * 3; for (let k = 0; k < 3; k++) cell[o + k] = floor(X[o + k] / THICK); const h = hash(cell[o], cell[o + 1], cell[o + 2]); link[i] = head[h]; head[h] = i; }
  for (let i = 0; i < N; i++) for (let c = 0, o = i * 3; c < 27; c++) {
    const x = cell[o] + c % 3 - 1, y = cell[o + 1] + floor(c / 3) % 3 - 1, z = cell[o + 2] + floor(c / 9) - 1;
    for (let j = head[hash(x, y, z)]; j >= 0; j = link[j]) {
      const q = j * 3;
      if (j <= i || cell[q] !== x || cell[q + 1] !== y || cell[q + 2] !== z) continue;
      const dx = X[q] - X[o], dy = X[q + 1] - X[o + 1], dz = X[q + 2] - X[o + 2], d2 = dx * dx + dy * dy + dz * dz;
      if (d2 >= THICK * THICK || d2 < 1e-12) continue;
      if ((pattern[q] - pattern[o]) ** 2 + (pattern[q + 1] - pattern[o + 1]) ** 2 + (pattern[q + 2] - pattern[o + 2]) ** 2 < 4.8 * THICK * THICK) continue;
      const wa = 1 - sewn[i], wb = 1 - sewn[j]; if (!(wa + wb)) continue;
      const d = sqrt(d2), m = 0.7 * (THICK - d) / d / (wa + wb);
      X[o] -= dx * m * wa; X[o + 1] -= dy * m * wa; X[o + 2] -= dz * m * wa; X[q] += dx * m * wb; X[q + 1] += dy * m * wb; X[q + 2] += dz * m * wb;
    }
  }
}
const gap2 = (o, c) => (X[o] - under[c * 3]) ** 2 + (X[o + 1] - under[c * 3 + 1]) ** 2 + (X[o + 2] - under[c * 3 + 2]) ** 2;
function rest(i) {                        // on the body: outside it, dragging on it; under the belt, held to it
  const o = i * 3;
  if (sewn[i]) { X[o] = held[o]; X[o + 1] = held[o + 1]; X[o + 2] = held[o + 2]; return; }
  let c = contact[i], best = gap2(o, c);
  for (let it = 0; it < 3; it++) { let m = c; for (const w of near[c]) { const d = gap2(o, w); if (d < best) { best = d; m = w; } } if (m === c) break; c = m; }
  contact[i] = c;
  const q = c * 3, nx = underN[q], ny = underN[q + 1], nz = underN[q + 2], h = (X[o] - under[q]) * nx + (X[o + 1] - under[q + 1]) * ny + (X[o + 2] - under[q + 2]) * nz, up = CLEAR - h;
  if (up <= 0 && !waist[i]) return;
  X[o] += nx * up; X[o + 1] += ny * up; X[o + 2] += nz * up;
  const tx = X[o] - Q[o], ty = X[o + 1] - Q[o + 1], tz = X[o + 2] - Q[o + 2], n = tx * nx + ty * ny + tz * nz, f = waist[i] ? 1 : FRICTION;
  X[o] -= (tx - n * nx) * f; X[o + 1] -= (ty - n * ny) * f; X[o + 2] -= (tz - n * nz) * f;
}
function step(amount) {
  const dt = 1 / 60 / SUBSTEPS;
  for (let s = 0; s < SUBSTEPS; s++) {
    for (let q = 0; q < N * 3; q++) { V[q] = V[q] * DAMP - (q % 3 === 1 ? GRAVITY * dt : 0); Q[q] = X[q]; X[q] += V[q] * dt; }
    hold(stretch, amount, 1); hold(bend, amount, STIFF);
    if (s % 2 === 0) layers();
    for (let i = 0; i < N; i++) rest(i);
    for (let q = 0; q < N * 3; q++) V[q] = max(-1.5, min(1.5, (X[q] - Q[q]) / dt));
  }
}
const shape = (S) => { const o = new Float64Array(N * 3); for (let i = 0; i < N; i++) o.set(unmoved(S, i, [X[i * 3], X[i * 3 + 1], X[i * 3 + 2]]), i * 3); return o; };
let seed = 7; const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
place(pose(0));
for (let i = 0; i < N; i++) X.set(moved(pose(0), i, at(i)).map((x, k) => x + underN[i * 3 + k] * 0.002 * random()), i * 3);
for (let f = 0; f < 110; f++) step(min(1, f / 45));
const standing = shape(pose(0));
for (let f = 0; f < 150; f++) { if (f <= 90) place(pose(f / 90)); step(1); }
const seated = shape(pose(1));

// ---------------------------------------------------------------- the asset
const out = [], u32 = (v) => { const b = Buffer.alloc(4); b.writeUInt32LE(v); out.push(b); }, f32 = (v) => { const b = Buffer.alloc(4); b.writeFloatLE(v); out.push(b); };
const NOUT = vertices.length, bytes = (f) => out.push(Buffer.from(Uint8Array.from({ length: NOUT }, (_, i) => f(vertices[i], i))));
const spot = (i) => i < SUIT_VERTEX ? point(vertices[i]) : at(i - SUIT_VERTEX);
const planes16 = (n, q) => { const low = Buffer.alloc(n), high = Buffer.alloc(n); for (let i = 0; i < n; i++) { const d = q(i), z = d >= 0 ? d * 2 : -d * 2 - 1; low[i] = z & 255; high[i] = z >> 8; } out.push(low, high); };
u32(NOUT); u32(index.length);
const lo = AXES.map((k) => { let m = 9; for (let i = 0; i < NOUT; i++) m = min(m, spot(i)[k]); return m; }), extent = AXES.map((k) => { let m = -9; for (let i = 0; i < NOUT; i++) m = max(m, spot(i)[k]); return m - lo[k]; });
lo.forEach(f32); extent.forEach(f32);
for (const k of AXES) { let last = 0; planes16(NOUT, (i) => { const q = Math.round((spot(i)[k] - lo[k]) / extent[k] * 65535); let d = (q - last) & 65535; if (d >= 32768) d -= 65536; last = q; return d; }); }
const oct = [];
for (const v of vertices) {
  let [x, y, z] = [0, 1, 2].map((k) => body.normals[v * 3 + k]); const l = abs(x) + abs(y) + abs(z) || 1; x /= l; y /= l; z /= l;
  if (z < 0) [x, y] = [(1 - abs(y)) * (x >= 0 ? 1 : -1), (1 - abs(x)) * (y >= 0 ? 1 : -1)];
  oct.push([x, y].map((c) => Math.round((c * 0.5 + 0.5) * 255)));
}
bytes((_, i) => oct[i][0]); bytes((_, i) => oct[i][1]);
for (const a of [body.joints, body.weights]) for (let k = 0; k < 4; k++) bytes((v) => a[v * 4 + k]);
bytes((v) => Z[v]); bytes((v) => body.fold[v]);
const codes = [];
index.forEach((v, i) => {
  const d = v - (i ? index[i - 1] : 0); let code = (d >= 0 ? d * 2 : -d * 2 - 1) + 5;
  for (let lag = 2; lag <= 6 && lag <= i; lag++) if (index[i - lag] === v) { code = lag - 2; break; }
  while (code >= 128) { codes.push((code & 127) | 128); code = floor(code / 128); }
  codes.push(code);
});
out.push(Buffer.from(codes));
const MORPH = 0.032; f32(MORPH);
for (const k of AXES) { let last = 0; bytes((v) => { const q = max(-127, min(127, Math.round(body.buildDelta[v * 3 + k] / MORPH * 127))), d = (q - last) & 255; last = q; return d; }); }
// the cloth
const UNIT = 6e-5; u32(SUIT_VERTEX); u32(SUIT_INDEX); f32(UNIT);
for (const S of [standing, seated]) for (const k of AXES) {
  const q = Int32Array.from({ length: N }, (_, i) => Math.round((S[i * 3 + k] - (S === seated ? standing[i * 3 + k] : pattern[i * 3 + k])) / UNIT));
  planes16(NC, (i) => q[i] - (i ? q[i - 1] : 0));
  planes16(N - NC, (i) => q[NC + i] - Math.round((q[ends[i * 2]] + q[ends[i * 2 + 1]]) / 2));
}
const data = deflateRawSync(Buffer.concat(out), { level: 9 });
writeFileSync(outFile, data);
console.log(`${outFile}: ${data.length} bytes, ${NOUT} vertices kept or cornered, cloth of ${N} vertices and ${NF} triangles`);
