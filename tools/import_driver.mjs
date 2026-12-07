#!/usr/bin/env node
// Builds the racing driver's body, src/world/people/driverbody.js and its mesh asset src/assets/driver_body.bin, from the
// MakeHuman CC0 base mesh & targets.
//
//   node tools/import_driver.mjs <dir with the MakeHuman files> [--out src/world/people/driverbody.js]
//        [--asset src/assets/driver_body.bin]
//
// Inputs (all CC0 1.0, MakeHuman Team, github.com/makehumancommunity/makehuman, makehuman/data/...):
//   <dir>/base.obj               3dobjs/base.obj: the hm08 base mesh (decimetres, +Y up, faces +Z, +X = figure's left)
//   <dir>/default.mhskel         rigs/default.mhskel: the 163-bone default rig (joints = lists of base-mesh vertices)
//   <dir>/default_weights.mhw    rigs/default_weights.mhw: its skin weights
//   <dir>/all_targets/*.target   optional MakeHuman CC0 targets for the built-in WEC/F1 athlete recipe & build morph
//   <dir>/targets/*.target       optional extra morph targets applied at full weight
// No MakeHuman clothing is used: the FIA 8856-2018 overall, gloves, boots, and balaclava are modelled from the body.
//
// Output frame: metres, +Y up, facing -Z, +X = figure's right, origin on the ground midway between the boot soles;
// MakeHuman rest pose, scaled to the average WEC/F1 barefoot stature (1.77 m).
// Material zones (PZONE in src/world/people/assets.js):
//   SUIT 0       tailored FIA 8856-2018 Nomex overall (helper-tights subdivided, athletic ease, smooth seat/crotch
//                gusset, lumbar stretch panel, mandarin collar with Velcro closure tab, tapered cuffs)
//   GLOVE 1      FIA 8856-2018 gauntlet gloves (relaxed half-curl fingers, elasticated wrist, clears tucked sleeve)
//   BOOT 2/SOLE 3  sleek high-top FIA racing boots lofted around the feet (notched Achilles collar, lace shroud,
//                Velcro ankle strap, heel counter, 5.5 mm flat rubber sole with rounded wrap-up pedal heel)
//   BALACLAVA 4  knitted Nomex hood covering the neck from inside the collar up into the helmet opening
//   TRIM 7       accent trim (epaulettes / extractor handles, waist belt & tab, zip placket, collar edge & tab, boot strap)
// Skeleton reduced to 22 bones (GROUPS), at most 4 influences per vertex, plus anchors and a MakeHuman CC0 `build`
// morph delta (-1 lean .. +1 broader/stockier) for per-driver variation across the grid.
import { readFileSync, writeFileSync, readdirSync, existsSync } from 'node:fs';
import { basename, join, resolve, dirname } from 'node:path';
import { deflateRawSync } from 'node:zlib';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const STATURE = 1.77;          // average F1 / WEC barefoot stature (m)
const MORPH_MAX = 0.032;       // max build morph offset per axis (m), quantized into int8
const GROUPS = ['hips', 'spine', 'chest', 'upperChest', 'neck', 'head', 'clavicleL', 'clavicleR', 'upperArmL', 'upperArmR',
  'forearmL', 'forearmR', 'handL', 'handR', 'thighL', 'thighR', 'shinL', 'shinR', 'footL', 'footR', 'toeL', 'toeR'];
const PARENTS = [-1, 0, 1, 2, 3, 4, 3, 3, 6, 7, 8, 9, 10, 11, 0, 0, 14, 15, 16, 17, 18, 19];
const NG = GROUPS.length;
const G = Object.fromEntries(GROUPS.map((g, i) => [g, i]));
const ZONE = { SUIT: 0, GLOVE: 1, BOOT: 2, SOLE: 3, BALACLAVA: 4, TRIM: 7 };
const ZONE_FOLD = { 0: 1, 1: 0.35, 2: 0.25, 3: 0, 4: 0.55, 7: 0.25 };
// Modern FIA 8856-2018 athletic overall ease over skin (m): tailored Sparco/Alpinestars/Puma fit
const SUIT_GAP = [0.015, 0.014, 0.012, 0.012, 0.007, 0.007, 0.011, 0.011, 0.012, 0.012, 0.008, 0.008, 0.006, 0.006,
  0.015, 0.015, 0.010, 0.010, 0.009, 0.009, 0.008, 0.008];

// Official MakeHuman CC0 recipe for an average WEC/F1 driver (~1.77 m, ~73 kg, lean athletic male, strong neck/forearms)
const WEC_F1_RECIPE = [
  ['caucasian-male-young.target', 1 / 3],
  ['african-male-young.target', 1 / 3],
  ['asian-male-young.target', 1 / 3],
  ['universal-male-young-maxmuscle-minweight.target', 0.48],
  ['universal-male-young-maxmuscle-averageweight.target', 0.14],
  ['male-young-averagemuscle-averageweight-idealproportions.target', 0.50],
  ['neck-scale-horiz-incr.target', 0.45],
  ['neck-scale-depth-incr.target', 0.35],
  ['torso-vshape-incr.target', 0.22],
  ['l-upperarm-shoulder-muscle-incr.target', 0.25],
  ['r-upperarm-shoulder-muscle-incr.target', 0.25],
  ['l-lowerarm-muscle-incr.target', 0.35],
  ['r-lowerarm-muscle-incr.target', 0.35],
  ['l-upperleg-muscle-incr.target', 0.25],
  ['r-upperleg-muscle-incr.target', 0.25],
];

// MakeHuman CC0 build morph axis: +1 stockier/broader endurance driver, -1 leaner/slender single-seater driver
const BUILD_MORPH_RECIPE = [
  ['universal-male-young-averagemuscle-maxweight.target', 0.50],
  ['universal-male-young-maxmuscle-averageweight.target', 0.28],
  ['torso-scale-horiz-incr.target', 0.30],
  ['universal-male-young-averagemuscle-minweight.target', -0.55],
  ['torso-scale-horiz-decr.target', -0.25],
];

// ---------------------------------------------------------------- arguments
const argv = process.argv.slice(2);
let inDir = null, outFile = join(ROOT, 'src/world/people/driverbody.js'), assetFile = join(ROOT, 'src/assets/driver_body.bin');
for (let i = 0; i < argv.length; i++) {
  if (argv[i] === '--out') outFile = resolve(argv[++i]);
  else if (argv[i] === '--asset') assetFile = resolve(argv[++i]);
  else inDir = argv[i];
}
if (!inDir) { console.error('usage: node tools/import_driver.mjs <dir with base.obj, default.mhskel, default_weights.mhw> [--out file] [--asset file]'); process.exit(1); }

// ---------------------------------------------------------------- small vector kit
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a) => Math.hypot(a[0], a[1], a[2]);
const norm = (a) => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const lerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const lerp1 = (a, b, t) => a + (b - a) * t;
const mean = (list) => { const c = [0, 0, 0]; for (const p of list) { c[0] += p[0]; c[1] += p[1]; c[2] += p[2]; } return mul(c, 1 / Math.max(1, list.length)); };
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const smoothstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const perp = (v, d) => sub(v, mul(d, dot(v, d)));
function rotMat(axis, ang) {
  const [x, y, z] = norm(axis), c = Math.cos(ang), s = Math.sin(ang), C = 1 - c;
  return [[c + x * x * C, x * y * C - z * s, x * z * C + y * s], [y * x * C + z * s, c + y * y * C, y * z * C - x * s], [z * x * C - y * s, z * y * C + x * s, c + z * z * C]];
}
const mulMV = (R, v) => [dot(R[0], v), dot(R[1], v), dot(R[2], v)];
const mulMM = (A, B) => A.map(row => [0, 1, 2].map(j => row[0] * B[0][j] + row[1] * B[1][j] + row[2] * B[2][j]));
const applyX = (M, v) => add(mulMV(M.R, v), M.t);
const composeX = (A, B) => ({ R: mulMM(A.R, B.R), t: add(mulMV(A.R, B.t), A.t) });
const IDENT = { R: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], t: [0, 0, 0] };

// ---------------------------------------------------------------- mesh kit
function newellNormal(pos, f) {
  const n = [0, 0, 0];
  for (let k = 0; k < f.length; k++) {
    const a = pos[f[k]], b = pos[f[(k + 1) % f.length]];
    n[0] += (a[1] - b[1]) * (a[2] + b[2]); n[1] += (a[2] - b[2]) * (a[0] + b[0]); n[2] += (a[0] - b[0]) * (a[1] + b[1]);
  }
  return n;
}
function vertexNormals(pos, faces) {
  const N = pos.map(() => [0, 0, 0]);
  for (const f of faces) { const n = newellNormal(pos, f); for (const i of f) { N[i][0] += n[0]; N[i][1] += n[1]; N[i][2] += n[2]; } }
  return N.map(norm);
}
function neighbours(n, faces) {
  const sets = Array.from({ length: n }, () => new Set());
  for (const f of faces) for (let k = 0; k < f.length; k++) { const a = f[k], b = f[(k + 1) % f.length]; sets[a].add(b); sets[b].add(a); }
  return sets.map(s => [...s]);
}
function boundaryLoops(faces) {
  const he = new Set(), next = new Map();
  for (const f of faces) for (let k = 0; k < f.length; k++) he.add(f[k] + ',' + f[(k + 1) % f.length]);
  for (const f of faces) for (let k = 0; k < f.length; k++) { const a = f[k], b = f[(k + 1) % f.length]; if (!he.has(b + ',' + a)) next.set(a, b); }
  const loops = [], seen = new Set();
  for (const s of next.keys()) {
    if (seen.has(s)) continue;
    const L = []; let x = s;
    while (!seen.has(x)) { seen.add(x); L.push(x); x = next.get(x); if (x === undefined) break; }
    loops.push(L);
  }
  return loops;
}
function smoothScalar(vals, nbrs, iters, alpha = 0.5, mask = null) {
  let v = Float64Array.from(vals);
  for (let it = 0; it < iters; it++) {
    const o = Float64Array.from(v);
    for (let i = 0; i < v.length; i++) {
      if (mask && !mask[i]) continue;
      const nb = nbrs[i]; if (!nb.length) continue;
      let s = 0; for (const j of nb) s += v[j];
      o[i] = v[i] * (1 - alpha) + alpha * s / nb.length;
    }
    v = o;
  }
  return v;
}
function smoothVec3(vecs, nbrs, iters, alpha = 0.5) {
  let v = vecs.map(p => p.slice());
  for (let it = 0; it < iters; it++) {
    const o = v.map(p => p.slice());
    for (let i = 0; i < v.length; i++) {
      const nb = nbrs[i]; if (!nb.length) continue;
      let sx = 0, sy = 0, sz = 0;
      for (const j of nb) { sx += v[j][0]; sy += v[j][1]; sz += v[j][2]; }
      o[i][0] = v[i][0] * (1 - alpha) + alpha * sx / nb.length;
      o[i][1] = v[i][1] * (1 - alpha) + alpha * sy / nb.length;
      o[i][2] = v[i][2] * (1 - alpha) + alpha * sz / nb.length;
    }
    v = o;
  }
  return v;
}
function triangulate(pos, faces) {
  const out = [];
  for (const f of faces) {
    if (f.length === 3) out.push([f[0], f[1], f[2]]);
    else if (f.length === 4) {
      const d02 = len(sub(pos[f[0]], pos[f[2]])), d13 = len(sub(pos[f[1]], pos[f[3]]));
      if (d02 <= d13) out.push([f[0], f[1], f[2]], [f[0], f[2], f[3]]); else out.push([f[0], f[1], f[3]], [f[1], f[2], f[3]]);
    } else for (let k = 1; k + 1 < f.length; k++) out.push([f[0], f[k], f[k + 1]]);
  }
  return out;
}

class TriGrid {
  constructor(pos, tris, cell = 0.02) {
    this.pos = pos; this.tris = tris; this.cell = cell; this.map = new Map(); this.stamp = new Int32Array(tris.length); this.q = 0;
    tris.forEach((t, ti) => {
      const a = pos[t[0]], b = pos[t[1]], c = pos[t[2]];
      const lo = [0, 1, 2].map(k => Math.floor(Math.min(a[k], b[k], c[k]) / cell)), hi = [0, 1, 2].map(k => Math.floor(Math.max(a[k], b[k], c[k]) / cell));
      for (let x = lo[0]; x <= hi[0]; x++) for (let y = lo[1]; y <= hi[1]; y++) for (let z = lo[2]; z <= hi[2]; z++) {
        const key = this.key(x, y, z); let l = this.map.get(key); if (!l) this.map.set(key, l = []); l.push(ti);
      }
    });
  }
  key(x, y, z) { return ((x + 1024) * 2048 + (y + 1024)) * 2048 + (z + 1024); }
  segment(p0, p1) {
    const c = this.cell, q = ++this.q, hits = [], d = sub(p1, p0);
    const lo = [0, 1, 2].map(k => Math.floor(Math.min(p0[k], p1[k]) / c)), hi = [0, 1, 2].map(k => Math.floor(Math.max(p0[k], p1[k]) / c));
    for (let x = lo[0]; x <= hi[0]; x++) for (let y = lo[1]; y <= hi[1]; y++) for (let z = lo[2]; z <= hi[2]; z++) {
      const l = this.map.get(this.key(x, y, z)); if (!l) continue;
      for (const ti of l) {
        if (this.stamp[ti] === q) continue; this.stamp[ti] = q;
        const t = this.tris[ti], a = this.pos[t[0]], e1 = sub(this.pos[t[1]], a), e2 = sub(this.pos[t[2]], a);
        const pv = cross(d, e2), det = dot(e1, pv); if (Math.abs(det) < 1e-14) continue;
        const tv = sub(p0, a), u = dot(tv, pv) / det; if (u < 0 || u > 1) continue;
        const qv = cross(tv, e1), v = dot(d, qv) / det; if (v < 0 || u + v > 1) continue;
        const tt = dot(e2, qv) / det; if (tt < 0 || tt > 1) continue;
        hits.push({ t: tt, tri: ti });
      }
    }
    return hits.sort((a, b) => a.t - b.t);
  }
}

function catmullClark(verts, faces) {
  const nv = verts.length, D = verts[0].length;
  const comb = (list, w) => { const o = new Float64Array(D); list.forEach((v, k) => { for (let d = 0; d < D; d++) o[d] += v[d] * w[k]; }); return o; };
  const avg = (list) => comb(list, list.map(() => 1 / list.length));
  const emap = new Map(), edges = [];
  const ekey = (a, b) => (a < b ? a * 4194304 + b : b * 4194304 + a);
  faces.forEach((f, fi) => f.forEach((a, k) => {
    const b = f[(k + 1) % f.length], key = ekey(a, b);
    let e = emap.get(key); if (e === undefined) { emap.set(key, e = edges.length); edges.push({ a, b, f: [] }); }
    edges[e].f.push(fi);
  }));
  const fp = faces.map(f => avg(f.map(i => verts[i])));
  const ep = edges.map(e => (e.f.length === 2 ? avg([verts[e.a], verts[e.b], fp[e.f[0]], fp[e.f[1]]]) : avg([verts[e.a], verts[e.b]])));
  const vE = Array.from({ length: nv }, () => []), vF = Array.from({ length: nv }, () => []);
  edges.forEach((e, i) => { vE[e.a].push(i); vE[e.b].push(i); });
  faces.forEach((f, fi) => f.forEach(i => vF[i].push(fi)));
  const vp = verts.map((v, i) => {
    if (!vE[i].length) return v;
    const bnd = vE[i].filter(e => edges[e].f.length === 1);
    if (bnd.length >= 2) {
      const o = bnd.slice(0, 2).map(e => (edges[e].a === i ? verts[edges[e].b] : verts[edges[e].a]));
      return comb([v, o[0], o[1]], [0.75, 0.125, 0.125]);
    }
    const n = vF[i].length, Q = avg(vF[i].map(f => fp[f])), R = avg(vE[i].map(e => avg([verts[edges[e].a], verts[edges[e].b]])));
    return comb([Q, R, v], [1 / n, 2 / n, (n - 3) / n]);
  });
  const out = [...vp, ...ep, ...fp], E0 = nv, F0 = nv + edges.length, nf = [];
  faces.forEach((f, fi) => {
    for (let k = 0; k < f.length; k++) {
      const a = f[k], b = f[(k + 1) % f.length], z = f[(k + f.length - 1) % f.length];
      nf.push([a, E0 + emap.get(ekey(a, b)), F0 + fi, E0 + emap.get(ekey(z, a))]);
    }
  });
  return { verts: out, faces: nf };
}

// ---------------------------------------------------------------- read the MakeHuman CC0 files & morph targets
function parseObj(file) {
  const v = [], faces = []; let g = '';
  for (const line of readFileSync(file, 'utf8').split('\n')) {
    if (line.startsWith('v ')) { const p = line.trim().split(/\s+/); v.push([+p[1], +p[2], +p[3]]); }
    else if (line.startsWith('g ')) g = line.slice(2).trim();
    else if (line.startsWith('f ')) faces.push({ g, v: line.trim().split(/\s+/).slice(1).map(s => parseInt(s, 10) - 1) });
  }
  return { v, faces };
}
function applyTargetFile(arr, file, weight) {
  let n = 0;
  for (const line of readFileSync(file, 'utf8').split('\n')) {
    const p = line.trim().split(/\s+/);
    if (p.length !== 4 || !/^\d+$/.test(p[0])) continue;
    const i = +p[0];
    if (i >= arr.length) continue;
    arr[i][0] += +p[1] * weight; arr[i][1] += +p[2] * weight; arr[i][2] += +p[3] * weight; n++;
  }
  return n;
}

const mh = parseObj(join(inDir, 'base.obj'));
const skel = JSON.parse(readFileSync(join(inDir, 'default.mhskel'), 'utf8'));
const weightsFile = JSON.parse(readFileSync(join(inDir, 'default_weights.mhw'), 'utf8')).weights;

const V = mh.v.map(p => p.slice());
const D_BUILD = mh.v.map(() => [0, 0, 0]);
const targets = [];

const allTargetsDir = join(inDir, 'all_targets');
if (existsSync(allTargetsDir)) {
  for (const [name, w] of WEC_F1_RECIPE) {
    const f = join(allTargetsDir, name);
    if (!existsSync(f)) continue;
    const n = applyTargetFile(V, f, w);
    targets.push({ name, weight: +w.toFixed(3), offsets: n });
  }
  for (const [name, w] of BUILD_MORPH_RECIPE) {
    const f = join(allTargetsDir, name);
    if (!existsSync(f)) continue;
    applyTargetFile(D_BUILD, f, w);
  }
}
const tdir = join(inDir, 'targets');
if (existsSync(tdir)) for (const name of readdirSync(tdir).filter(n => n.endsWith('.target')).sort()) {
  const n = applyTargetFile(V, join(tdir, name), 1);
  targets.push({ name, weight: 1, offsets: n });
}
for (const t of targets) console.log(`target ${t.name} (w=${t.weight}): ${t.offsets} offsets`);

const groupFaces = (g) => mh.faces.filter(f => f.g === g).map(f => f.v);
const bodyFaces = groupFaces('body'), tightsFaces = groupFaces('helper-tights');
const bodyVerts = [...new Set(bodyFaces.flat())];
let minY = Infinity, maxY = -Infinity;
for (const i of bodyVerts) { minY = Math.min(minY, V[i][1]); maxY = Math.max(maxY, V[i][1]); }
const SCALE = STATURE / (maxY - minY);
// Rotate 180 deg about Y (faces -Z, left at -X, right at +X), scale to metres
const P = V.map(p => [-p[0] * SCALE, p[1] * SCALE, -p[2] * SCALE]);
const PB = D_BUILD.map(p => [-p[0] * SCALE, p[1] * SCALE, -p[2] * SCALE]);
const skinFloor = minY * SCALE;
console.log(`scale ${SCALE.toFixed(5)} m/unit, barefoot stature ${((maxY - minY) * SCALE).toFixed(4)} m`);

const J = (name) => mean(skel.joints[name].map(i => P[i]));
const BH = (b) => J(skel.bones[b].head), BT = (b) => J(skel.bones[b].tail);

// ---------------------------------------------------------------- weights: 163 bones -> 22 groups
const boneNames = Object.keys(skel.bones), boneIndex = Object.fromEntries(boneNames.map((b, i) => [b, i]));
function groupOf(name) {
  const side = name.endsWith('.L') ? 'L' : name.endsWith('.R') ? 'R' : '';
  const base = name.replace(/\.[LR]$/, '');
  const direct = { root: 'hips', spine05: 'hips', pelvis: 'hips', spine04: 'spine', spine03: 'spine', spine02: 'chest', spine01: 'upperChest',
    breast: 'upperChest', neck01: 'neck', neck02: 'neck', neck03: 'neck', head: 'head', clavicle: 'clavicle', shoulder01: 'clavicle',
    upperarm01: 'upperArm', upperarm02: 'upperArm', lowerarm01: 'forearm', lowerarm02: 'forearm', wrist: 'hand',
    upperleg01: 'thigh', upperleg02: 'thigh', lowerleg01: 'shin', lowerleg02: 'shin', foot: 'foot' };
  const g = direct[base] ?? (/^(metacarpal|finger)/.test(base) ? 'hand' : /^toe/.test(base) ? 'toe' : null);
  if (g) return G[g + (['clavicle', 'upperArm', 'forearm', 'hand', 'thigh', 'shin', 'foot', 'toe'].includes(g) ? side : '')];
  return groupOf(skel.bones[name].parent);
}
const boneGroup = boneNames.map(groupOf);
const raw = Array.from({ length: V.length }, () => []);
for (const [b, list] of Object.entries(weightsFile)) for (const [i, w] of list) raw[i].push([boneIndex[b], w]);
const GW = new Array(V.length).fill(null);
let filled = 0;
for (let i = 0; i < V.length; i++) {
  let s = 0; for (const [, w] of raw[i]) s += w;
  if (s < 0.25) continue;
  const g = new Float64Array(NG);
  for (const [b, w] of raw[i]) g[boneGroup[b]] += w / s;
  GW[i] = g;
}
for (const i of new Set(tightsFaces.flat())) {
  if (GW[i]) continue;
  let best = -1, bd = Infinity;
  for (const j of bodyVerts) { const d = (V[i][0] - V[j][0]) ** 2 + (V[i][1] - V[j][1]) ** 2 + (V[i][2] - V[j][2]) ** 2; if (d < bd) { bd = d; best = j; } }
  GW[i] = GW[best]; filled++;
}
console.log(`helper-tights vertices filled from nearest body vertex: ${filled}`);
const onehot = (g) => { const a = new Float64Array(NG); a[g] = 1; return a; };
const blendW = (a, b, t) => a.map((x, k) => x * (1 - t) + b[k] * t);

// ---------------------------------------------------------------- relaxed / grip finger curl, baked with the original rig
const HAND = {};
const curled = P.map(p => p);
for (const s of ['L', 'R']) {
  const W = BH('wrist.' + s), F = norm(sub(BH('finger3-1.' + s), W)), T = norm(sub(BH('finger2-1.' + s), BH('finger5-1.' + s)));
  const N = norm(perp(s === 'L' ? cross(F, T) : cross(T, F), F));
  HAND[s] = { W, F, T, N };
  const Gx = new Map();
  for (let k = 1; k <= 5; k++) {
    // Slightly firmer ergonomic driving-glove curl (looks natural both running and gripping a wheel rim)
    const ang = k === 1 ? [14, 18, 12] : [26, 36, 22];
    let acc = IDENT;
    for (let j = 1; j <= 3; j++) {
      const name = `finger${k}-${j}.${s}`, h = BH(name), d = norm(sub(BT(name), h));
      const toward = norm(perp(k === 1 ? add(N, mul(T, -0.6)) : N, d));
      const R = rotMat(cross(d, toward), ang[j - 1] * Math.PI / 180);
      acc = composeX(acc, { R, t: sub(h, mulMV(R, h)) });
      Gx.set(boneIndex[name], acc);
    }
  }
  for (const i of bodyVerts) {
    const fw = raw[i].filter(([b]) => Gx.has(b)); if (!fw.length) continue;
    let tot = 0; for (const [, w] of raw[i]) tot += w;
    let p = mul(P[i], 1);
    for (const [b, w] of fw) { const q = applyX(Gx.get(b), P[i]); p = add(p, mul(sub(q, P[i]), w / tot)); }
    curled[i] = p;
  }
}

// ---------------------------------------------------------------- parts
const parts = [];
function newPart(name, zone) { const p = { name, zone, pos: [], gw: [], bm: [], faces: [] }; parts.push(p); return p; }
function addVert(part, p, gw, bm = [0, 0, 0]) { part.pos.push(p.slice()); part.gw.push(Float64Array.from(gw)); part.bm.push(bm.slice()); return part.pos.length - 1; }
function partFromFaces(name, zone, faces, pos, gwOf, bmOf = () => [0, 0, 0]) {
  const part = newPart(name, zone), map = new Map();
  for (const f of faces) part.faces.push(f.map(i => { let j = map.get(i); if (j === undefined) { map.set(i, j = addVert(part, pos[i], gwOf(i), bmOf(i))); } return j; }));
  part.src = map;
  return part;
}
function extrude(part, loop, rings) {
  let prev = loop;
  for (const ring of rings) {
    const cur = ring.map(r => addVert(part, r.p, r.gw, r.bm ?? [0, 0, 0])), n = loop.length;
    for (let i = 0; i < n; i++) { const a = prev[i], b = prev[(i + 1) % n]; part.faces.push([b, a, cur[i], cur[(i + 1) % n]]); }
    prev = cur;
  }
  return prev;
}
function rim(name, zone, part, loop, rings) {
  const r = newPart(name, zone);
  const copy = loop.map(i => addVert(r, part.pos[i], part.gw[i], part.bm[i]));
  extrude(r, copy, rings);
  return r;
}
function cuffRings(part, loop, out, inward, back) {
  const c = mean(loop.map(i => part.pos[i]));
  const r1 = loop.map(i => { const b = part.pos[i]; return { p: add(b, mul(norm(perp(sub(c, b), out)), inward)), gw: part.gw[i], bm: part.bm[i] }; });
  const r2 = r1.map(r => ({ p: sub(r.p, mul(out, back)), gw: r.gw, bm: r.bm }));
  return [r1, r2];
}
const meshTris = (part) => triangulate(part.pos, part.faces);
function addFace(part, f, want) { part.faces.push(dot(newellNormal(part.pos, f), want) >= 0 ? f : f.slice().reverse()); }
function panel(name, zone, S, Nn, W, lift, closed = false, B = null) {
  const top = newPart(name, zone), wall = newPart(name + 'Edge', zone), I = S.length, Jn = S[0].length;
  const bmAt = (i, j) => (B ? B[i][j] : [0, 0, 0]);
  const T = S.map((row, i) => row.map((p, j) => add(p, mul(Nn[i][j], lift))));
  const Bo = S.map((row, i) => row.map((p, j) => sub(p, mul(Nn[i][j], 0.0005))));
  const tid = T.map((row, i) => row.map((p, j) => addVert(top, p, W[i][j], bmAt(i, j))));
  const iEnd = closed ? I : I - 1;
  for (let i = 0; i < iEnd; i++) for (let j = 0; j + 1 < Jn; j++) {
    const k = (i + 1) % I;
    addFace(top, [tid[i][j], tid[k][j], tid[k][j + 1], tid[i][j + 1]], add(Nn[i][j], Nn[k][j + 1]));
  }
  const strip = (run, away, loop) => {
    const tv = run.map(([i, j]) => addVert(wall, T[i][j], W[i][j], bmAt(i, j)));
    const bv = run.map(([i, j]) => addVert(wall, Bo[i][j], W[i][j], bmAt(i, j)));
    for (let k = 0; k < run.length - (loop ? 0 : 1); k++) {
      const k2 = (k + 1) % run.length;
      addFace(wall, [tv[k], tv[k2], bv[k2], bv[k]], away(run[k]));
    }
  };
  for (const j of [0, Jn - 1]) {
    const o = j === 0 ? 1 : Jn - 2;
    strip(S.map((_, i) => [i, j]), ([i]) => sub(S[i][j], S[i][o]), closed);
  }
  if (!closed) for (const i of [0, I - 1]) {
    const o = i === 0 ? 1 : I - 2;
    strip(S[0].map((_, j) => [i, j]), ([, j]) => sub(S[i][j], S[o][j]), false);
  }
  return top;
}
function surfaceHit(grid, part, normalsOf, p0, p1, which = 'first') {
  const hits = grid.segment(p0, p1); if (!hits.length) return null;
  const h = which === 'first' ? hits[0] : hits[hits.length - 1], t = grid.tris[h.tri], p = lerp(p0, p1, h.t);
  const a = part.pos[t[0]], e1 = sub(part.pos[t[1]], a), e2 = sub(part.pos[t[2]], a), q = sub(p, a);
  const d00 = dot(e1, e1), d01 = dot(e1, e2), d11 = dot(e2, e2), d20 = dot(q, e1), d21 = dot(q, e2), den = d00 * d11 - d01 * d01 || 1;
  const v = (d11 * d20 - d01 * d21) / den, w = (d00 * d21 - d01 * d20) / den, u = 1 - v - w, bc = [u, v, w];
  let n = [0, 0, 0], bm = [0, 0, 0]; const gw = new Float64Array(NG);
  t.forEach((i, k) => {
    n = add(n, mul(normalsOf[i], bc[k]));
    bm = add(bm, mul(part.bm[i], bc[k]));
    for (let g = 0; g < NG; g++) gw[g] += part.gw[i][g] * bc[k];
  });
  n = norm(n); if (dot(n, sub(p0, p1)) < 0) n = mul(n, -1);
  return { p, n, gw, bm };
}
function rollTube(name, zone, centres, outs, ups, gws, r, seg = 6, squash = 0.85, bms = null) {
  const roll = newPart(name, zone), ring = centres.map((c, i) => Array.from({ length: seg }, (_, k) => {
    const a = (k / seg) * 2 * Math.PI;
    return addVert(roll, add(c, add(mul(outs[i], r * Math.cos(a)), mul(ups[i], r * squash * Math.sin(a)))), gws[i], bms ? bms[i] : [0, 0, 0]);
  }));
  for (let i = 0; i < ring.length; i++) for (let k = 0; k < seg; k++) {
    const a = ring[i], b = ring[(i + 1) % ring.length], f = [a[k], b[k], b[(k + 1) % seg], a[(k + 1) % seg]];
    addFace(roll, f, sub(mean(f.map(j => roll.pos[j])), centres[i]));
  }
  return roll;
}
function taubin(pos, nbrs, fixed, iters, lambda = 0.5, mu = -0.53) {
  for (let it = 0; it < iters; it++) for (const f of [lambda, mu]) {
    const np = pos.map((p, i) => (fixed[i] || !nbrs[i].length ? p : lerp(p, mean(nbrs[i].map(j => pos[j])), f)));
    for (let i = 0; i < pos.length; i++) pos[i] = np[i];
  }
}

// ---------------------------------------------------------------- skin grid
const skinTris = triangulate(P, bodyFaces);
const skinGrid = new TriGrid(P, skinTris, 0.02);

// ================================================================= FIA 8856-2018 RACING BOOTS
const footInfo = {};
function hull2(pts) {
  const p = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const cr = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], up = [];
  for (const q of p) { while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
  for (let i = p.length - 1; i >= 0; i--) { const q = p[i]; while (up.length >= 2 && cr(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop(); up.push(q); }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}
function polyDist(poly, x, y) {
  if (!poly || poly.length === 0) return Infinity;
  if (poly.length < 3) { let d = Infinity; for (const q of poly) d = Math.min(d, Math.hypot(x - q[0], y - q[1])); return d; }
  let d = Infinity, inside = true;
  for (let k = 0; k < poly.length; k++) {
    const a = poly[k], b = poly[(k + 1) % poly.length], ex = b[0] - a[0], ey = b[1] - a[1], px = x - a[0], py = y - a[1];
    if (ex * py - ey * px < 0) inside = false;
    const t = clamp((px * ex + py * ey) / (ex * ex + ey * ey || 1), 0, 1);
    d = Math.min(d, Math.hypot(px - ex * t, py - ey * t));
  }
  return inside ? -d : d;
}
function stackDist(stack, axial, x, y) {
  const { start, step, polys } = stack, f = (axial - start) / step, n = polys.length;
  if (f <= 0 || f >= n - 1) {
    const k = f <= 0 ? 0 : n - 1, out = f <= 0 ? -f * step : (f - n + 1) * step, d = polyDist(polys[k], x, y);
    return d <= 0 ? Math.max(d, out) : Math.hypot(d, out);
  }
  const k = Math.floor(f), t = f - k;
  return polyDist(polys[k], x, y) * (1 - t) + polyDist(polys[k + 1], x, y) * t;
}
function makeStack(points, axialOf, coordOf, step, slab) {
  let lo = Infinity, hi = -Infinity;
  for (const p of points) { const a = axialOf(p); lo = Math.min(lo, a); hi = Math.max(hi, a); }
  const n = Math.max(2, Math.ceil((hi - lo) / step) + 1), buckets = Array.from({ length: n }, () => []);
  for (const p of points) {
    const a = axialOf(p), c = coordOf(p);
    const k0 = Math.ceil((a - slab - lo) / step), k1 = Math.floor((a + slab - lo) / step);
    for (let k = Math.max(0, k0); k <= Math.min(n - 1, k1); k++) buckets[k].push(c);
  }
  let polys = buckets.map(b => (b.length ? hull2(b) : null));
  for (let k = 0; k < n; k++) if (!polys[k]) {
    for (let d = 1; d < n; d++) { if (polys[k - d]) { polys[k] = polys[k - d]; break; } if (polys[k + d]) { polys[k] = polys[k + d]; break; } }
  }
  return { start: lo, step, polys };
}

function buildBoot(s) {
  const shin = G['shin' + s], foot = G['foot' + s], toe = G['toe' + s];
  const A = BH(`foot.${s}`), knee = BH(`lowerleg01.${s}`);
  const fwd = norm([BH(`toe3-1.${s}`)[0] - A[0], 0, BH(`toe3-1.${s}`)[2] - A[2]]);
  const lat = norm(cross([0, 1, 0], fwd));
  // Modern FIA high-top racing boot: tall front tongue/collar, lower notched Achilles back for pedal articulation
  const topFront = A[1] + 0.105, topSide = A[1] + 0.098, topBack = A[1] + 0.078, topMax = topFront + 0.035;
  const isLeg = (i) => GW[i] && GW[i][shin] + GW[i][foot] + GW[i][toe] > 0.5 && P[i][1] < topMax;
  const legVerts = bodyVerts.filter(isLeg);
  const pts = [];
  for (const f of bodyFaces) {
    if (!f.every(isLeg)) continue;
    const q = f.map(i => P[i]);
    const n = Math.max(1, Math.ceil(Math.max(len(sub(q[0], q[2])), len(sub(q[1], q[3]))) / 0.003));
    for (let a = 0; a <= n; a++) for (let b = 0; b <= n; b++) {
      const u = a / n, v = b / n;
      pts.push(add(add(mul(q[0], (1 - u) * (1 - v)), mul(q[1], u * (1 - v))), add(mul(q[2], u * v), mul(q[3], (1 - u) * v))));
    }
  }
  let footMin = Infinity; for (const p of pts) footMin = Math.min(footMin, p[1]);
  const ground = footMin - 0.0085;       // 3 mm insole/lining + 5.5 mm flat motorsport rubber sole
  const yWall = footMin + 0.015;
  const ax = (p) => dot(sub(p, A), fwd);
  let xMin = Infinity, xMax = -Infinity; for (const p of pts) if (p[1] < A[1]) { xMin = Math.min(xMin, ax(p)); xMax = Math.max(xMax, ax(p)); }
  // Sleek rounded motorsport toe box
  const xBall = ax(mean([1, 2, 3, 4, 5].map(k => BH(`toe${k}-1.${s}`)))) - 0.012, xTip = xMax + 0.005;
  const ballPts = pts.filter(p => Math.abs(ax(p) - xBall) < 0.003 && p[1] < A[1]).map(p => [dot(sub(p, A), lat), p[1]]);
  const bc = (Math.min(...ballPts.map(q => q[0])) + Math.max(...ballPts.map(q => q[0]))) / 2;
  for (let x = xBall + 0.003; x < xTip; x += 0.003) {
    const u = (x - xBall) / (xTip - xBall), hgt = Math.sqrt(Math.max(0, 1 - u * u)), wid = Math.sqrt(Math.max(0, 1 - u ** 3.6));
    for (const [l, y] of ballPts) {
      const L = bc + (l - bc) * wid;
      pts.push([A[0] + fwd[0] * x + lat[0] * L, footMin + (y - footMin) * hgt, A[2] + fwd[2] * x + lat[2] * L]);
    }
  }
  const along = makeStack(pts, ax, (p) => [dot(sub(p, A), lat), p[1]], 0.004, 0.005);
  const plan = makeStack(pts, (p) => p[1], (p) => [p[0], p[2]], 0.004, 0.005);
  // Flat pedal-feel sole with smooth rounded motorsport heel rocker and slight toe spring
  const rocker = (x) => ground + 0.008 * smoothstep(0, 1, (xMin + 0.038 - x) / 0.038) ** 1.7 + 0.009 * smoothstep(0, 1, (x - (xMax - 0.048)) / 0.048) ** 1.8;
  const h = 0.0035, lo = [Infinity, ground - 0.012, Infinity], hi = [-Infinity, topMax + 0.012, -Infinity];
  for (const p of pts) { lo[0] = Math.min(lo[0], p[0]); hi[0] = Math.max(hi[0], p[0]); lo[2] = Math.min(lo[2], p[2]); hi[2] = Math.max(hi[2], p[2]); }
  lo[0] -= 0.02; lo[2] -= 0.02; hi[0] += 0.02; hi[2] += 0.02;
  const nx = Math.ceil((hi[0] - lo[0]) / h) + 1, ny = Math.ceil((hi[1] - lo[1]) / h) + 1, nz = Math.ceil((hi[2] - lo[2]) / h) + 1;
  const idx = (x, y, z) => (x * ny + y) * nz + z;
  let F = new Float32Array(nx * ny * nz);
  for (let x = 0; x < nx; x++) for (let y = 0; y < ny; y++) for (let z = 0; z < nz; z++) {
    const p = [lo[0] + x * h, lo[1] + y * h, lo[2] + z * h];
    const r = sub(p, A);
    const dA = stackDist(along, dot(r, fwd), dot(r, lat), Math.max(p[1], yWall));
    const dB = stackDist(plan, Math.max(p[1], yWall), p[0], p[2]);
    F[idx(x, y, z)] = Math.max(dA, dB) - 0.003;
  }
  const blur = (Fi) => {
    let a = Fi;
    for (const axis of [0, 1, 2]) {
      const o = new Float32Array(a.length);
      for (let x = 0; x < nx; x++) for (let y = 0; y < ny; y++) for (let z = 0; z < nz; z++) {
        const c = [x, y, z], m = [nx, ny, nz][axis];
        const get = (k) => { const cc = c.slice(); cc[axis] = clamp(k, 0, m - 1); return a[idx(cc[0], cc[1], cc[2])]; };
        o[idx(x, y, z)] = 0.25 * get(c[axis] - 1) + 0.5 * get(c[axis]) + 0.25 * get(c[axis] + 1);
      }
      a = o;
    }
    return a;
  };
  for (let k = 0; k < 6; k++) F = blur(F);
  for (let x = 0; x < nx; x++) for (let y = 0; y < ny; y++) for (let z = 0; z < nz; z++) {
    const p = [lo[0] + x * h, lo[1] + y * h, lo[2] + z * h];
    F[idx(x, y, z)] = Math.max(F[idx(x, y, z)], rocker(dot(sub(p, A), fwd)) - p[1]);
  }
  F = blur(F);
  const sample = (p) => {
    const fx = clamp((p[0] - lo[0]) / h, 0, nx - 1.001), fy = clamp((p[1] - lo[1]) / h, 0, ny - 1.001), fz = clamp((p[2] - lo[2]) / h, 0, nz - 1.001);
    const x = Math.floor(fx), y = Math.floor(fy), z = Math.floor(fz), u = fx - x, v = fy - y, w = fz - z;
    let s0 = 0;
    for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) for (let c = 0; c < 2; c++)
      s0 += F[idx(x + a, y + b, z + c)] * (a ? u : 1 - u) * (b ? v : 1 - v) * (c ? w : 1 - w);
    return s0;
  };
  const grad = (p) => { const e = h * 0.5; return [sample(add(p, [e, 0, 0])) - sample(sub(p, [e, 0, 0])), sample(add(p, [0, e, 0])) - sample(sub(p, [0, e, 0])), sample(add(p, [0, 0, e])) - sample(sub(p, [0, 0, e]))].map(v => v / (2 * e)); };
  const project = (p) => { for (let it = 0; it < 4; it++) { const d = sample(p), g = grad(p), gg = dot(g, g) || 1; p = sub(p, mul(g, d / gg)); } return p; };
  // Crisp surface nets grid (8.5 mm: clean sole welt and toe curve without excessive triangle count)
  const H = 0.0085, cx = Math.ceil((hi[0] - lo[0]) / H), cy = Math.ceil((hi[1] - lo[1]) / H), cz = Math.ceil((hi[2] - lo[2]) / H);
  const node = (x, y, z) => sample([lo[0] + x * H, lo[1] + y * H, lo[2] + z * H]);
  const vals = new Float32Array((cx + 1) * (cy + 1) * (cz + 1)), vi = (x, y, z) => (x * (cy + 1) + y) * (cz + 1) + z;
  for (let x = 0; x <= cx; x++) for (let y = 0; y <= cy; y++) for (let z = 0; z <= cz; z++) vals[vi(x, y, z)] = node(x, y, z);
  const cellVert = new Map(), pos = [];
  const cid = (x, y, z) => (x * cy + y) * cz + z;
  for (let x = 0; x < cx; x++) for (let y = 0; y < cy; y++) for (let z = 0; z < cz; z++) {
    const acc = [0, 0, 0]; let n = 0;
    for (const [a, b] of [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]]) {
      const ca = [(a >> 2) & 1, (a >> 1) & 1, a & 1], cb = [(b >> 2) & 1, (b >> 1) & 1, b & 1];
      const va = vals[vi(x + ca[0], y + ca[1], z + ca[2])], vb = vals[vi(x + cb[0], y + cb[1], z + cb[2])];
      if ((va < 0) === (vb < 0)) continue;
      const t = va / (va - vb);
      acc[0] += lo[0] + (x + ca[0] + (cb[0] - ca[0]) * t) * H; acc[1] += lo[1] + (y + ca[1] + (cb[1] - ca[1]) * t) * H; acc[2] += lo[2] + (z + ca[2] + (cb[2] - ca[2]) * t) * H; n++;
    }
    if (n) { cellVert.set(cid(x, y, z), pos.length); pos.push(mul(acc, 1 / n)); }
  }
  const quads = [];
  for (let x = 1; x < cx; x++) for (let y = 1; y < cy; y++) for (let z = 1; z < cz; z++) {
    const v0 = vals[vi(x, y, z)];
    for (const axis of [0, 1, 2]) {
      const o = [0, 0, 0]; o[axis] = 1;
      if ([x, y, z][axis] + 1 > [cx, cy, cz][axis]) continue;
      const v1 = vals[vi(x + o[0], y + o[1], z + o[2])];
      if ((v0 < 0) === (v1 < 0)) continue;
      const u = [0, 0, 0], w = [0, 0, 0]; u[(axis + 1) % 3] = 1; w[(axis + 2) % 3] = 1;
      const c = [[0, 0], [1, 0], [1, 1], [0, 1]].map(([a, b]) => cellVert.get(cid(x - u[0] * (1 - a) - w[0] * (1 - b), y - u[1] * (1 - a) - w[1] * (1 - b), z - u[2] * (1 - a) - w[2] * (1 - b))));
      if (c.some(v => v === undefined)) continue;
      const n = newellNormal(pos, c), want = v0 < 0 ? 1 : -1;
      quads.push(n[axis] * want >= 0 ? c : c.slice().reverse());
    }
  }
  for (let i = 0; i < pos.length; i++) pos[i] = project(pos[i]);
  const nb = neighbours(pos.length, quads);
  for (let it = 0; it < 12; it++) {
    const np = pos.map((p, i) => (nb[i].length ? lerp(p, mean(nb[i].map(j => pos[j])), 0.5) : p));
    for (let i = 0; i < pos.length; i++) pos[i] = project(np[i]);
  }
  let tris = triangulate(pos, quads);
  const legAt = (y) => lerp(A, knee, (y - A[1]) / (knee[1] - A[1]));
  // Notched Achilles collar: higher at front tongue & sides, dips smoothly behind the Achilles tendon
  const topY = (p) => {
    const c = legAt(p[1]), d = norm([p[0] - c[0], 0, p[2] - c[2]]);
    const f = dot(d, fwd);
    const frontMix = smoothstep(-0.2, 0.8, f);
    const achillesDip = smoothstep(-0.35, -0.95, f);
    return topSide + (topFront - topSide) * frontMix - (topSide - topBack) * achillesDip;
  };
  const upAlong = (p) => { const n = norm(grad(p)), d = norm(perp([0, 1, 0], n)); return d[1] > 0.3 ? d : null; };
  const cutTop = split(pos, tris, (p) => p[1] - topY(p), H * 0.35, upAlong);
  tris = cutTop.neg;
  // Crisp flat rubber sole welt (6 mm) with a smooth, gentle rounded heel wrap (no steep jagged step)
  const soleTopY = (p) => {
    const x = dot(sub(p, A), fwd);
    const heelWrap = 0.0075 * smoothstep(xMin + 0.048, xMin - 0.004, x) ** 2;
    const toeWrap = 0.003 * smoothstep(xMax - 0.025, xMax + 0.002, x) ** 2;
    return rocker(x) + 0.006 + heelWrap + toeWrap;
  };
  const cutSole = split(pos, tris, (p) => p[1] - soleTopY(p), H * 0.28, upAlong);
  const legPts = legVerts.map(i => P[i]);
  const weightOf = (p) => {
    const near = legVerts.map((i, k) => [k, (legPts[k][0] - p[0]) ** 2 + (legPts[k][1] - p[1]) ** 2 + (legPts[k][2] - p[2]) ** 2]).sort((a, b) => a[1] - b[1]).slice(0, 4);
    const g = new Float64Array(NG); let tot = 0;
    for (const [k, d2] of near) {
      const w = 1 / (Math.sqrt(d2) + 0.004), src = GW[legVerts[k]];
      for (const grp of [shin, foot, toe]) { g[grp] += w * src[grp]; tot += w * src[grp]; }
    }
    return g.map(x => x / tot);
  };
  const upper = partFromFaces('boot' + s, ZONE.BOOT, cutSole.posT, pos, (i) => weightOf(pos[i]));
  const loops = boundaryLoops(upper.faces);
  const bottom = loops.reduce((a, b) => (mean(b.map(i => upper.pos[i]))[1] < mean(a.map(i => upper.pos[i]))[1] ? b : a));
  let sole;
  {
    const lp = bottom.map(i => upper.pos[i]), m = lp.length;
    let area = 0; for (let i = 0; i < m; i++) { const a = lp[i], b = lp[(i + 1) % m]; area += a[0] * b[2] - b[0] * a[2]; }
    const inward = lp.map((p, i) => { const t = sub(lp[(i + 1) % m], lp[(i + m - 1) % m]), nl = norm([-t[2], 0, t[0]]); return area > 0 ? nl : mul(nl, -1); });
    const onAxis = (p) => add(A, mul(fwd, dot(sub(p, A), fwd)));
    const atGround = (p, lift = 0) => [p[0], rocker(dot(sub(p, A), fwd)) + lift, p[2]];
    const lip = 0.0014;
    const ring0 = lp.map((p, i) => sub(p, mul(inward[i], lip)));
    const ring1 = lp.map((p, i) => atGround(sub(p, mul(inward[i], lip)), 0.0014));
    const ring2 = lp.map((p, i) => atGround(add(p, mul(inward[i], 0.0014 - lip))));
    const rings = [ring0, ring1, ring2];
    for (let k = 1; k <= 4; k++) rings.push(ring2.map(p => { const c = onAxis(p); return atGround(add(c, mul(sub([p[0], c[1], p[2]], c), 1 - k / 4))); }));
    sole = rim('sole' + s, ZONE.SOLE, upper, bottom, rings.map(r => r.map((p, i) => ({ p, gw: upper.gw[bottom[i]] }))));
  }
  const top = loops.reduce((a, b) => (mean(b.map(i => upper.pos[i]))[1] > mean(a.map(i => upper.pos[i]))[1] ? b : a));
  const un = vertexNormals(upper.pos, upper.faces);
  const ordered = []; { let acc = Infinity; for (let k = 0; k < top.length; k++) { const i = top[k], j = top[(k + 1) % top.length]; if (acc >= 0.006) { ordered.push(i); acc = 0; } acc += len(sub(upper.pos[j], upper.pos[i])); } }
  const rollOut = ordered.map(i => norm([un[i][0], 0, un[i][2]]));
  const roll = rollTube('bootRoll' + s, ZONE.BOOT, ordered.map((i, k) => add(add(upper.pos[i], mul(rollOut[k], 0.0005)), [0, 0.0022, 0])),
    rollOut, ordered.map(() => [0, 1, 0]), ordered.map(i => upper.gw[i]), 0.0048);

  const march = (o, d, maxLen, outward = false) => {
    let t = 0, prev = sample(o);
    for (; t < maxLen; t += 0.001) {
      const v = sample(add(o, mul(d, t + 0.001)));
      if (outward ? v > 0 : v < 0) { const p = project(add(o, mul(d, t + 0.001 * prev / (prev - v)))); return { p, n: norm(grad(p)) }; }
      prev = v;
    }
    return null;
  };
  const up = [0, 1, 0], axisAt = (y) => [A[0], y, A[2]];
  const grid2 = (rows, name, zone, lift, closed) => {
    if (rows.some(r => r.some(h => !h))) { console.warn(`${name}: ray missed, skipped`); return null; }
    return panel(name, zone, rows.map(r => r.map(h => h.p)), rows.map(r => r.map(h => h.n)), rows.map(r => r.map(h => weightOf(h.p))), lift, closed);
  };
  // Lace shroud / tongue panel up the instep
  {
    const c0 = add(A, add(mul(fwd, xBall + 0.004), mul(up, footMin - A[1] + 0.028))), c1 = add(A, add(mul(fwd, 0.026), mul(up, 0.055)));
    const rows = [];
    for (let i = 0; i <= 14; i++) {
      const sN = i / 14, d = norm(lerp([0, -1, 0], mul(fwd, -1), sN)), c = lerp(c0, c1, sN), half = 0.020 - 0.004 * sN;
      rows.push([-1, -0.5, 0, 0.5, 1].map(v => march(add(sub(c, mul(d, 0.12)), mul(lat, v * half)), d, 0.24)));
    }
    grid2(rows, 'bootFlap' + s, ZONE.BOOT, 0.0022, false);
  }
  // FIA Velcro ankle strap across the front instep/ankle (using true ankle axis so rays always hit cleanly)
  {
    const np = norm(sub(mul(up, Math.cos(0.42)), mul(fwd, Math.sin(0.42)))), fp = norm(perp(fwd, np));
    const C = add(A, add(mul(fwd, 0.015), mul(up, -0.012)));
    const rows = [];
    for (let i = 0; i <= 20; i++) {
      const th = -1.65 + 3.3 * i / 20, d = add(mul(fp, Math.cos(th)), mul(lat, Math.sin(th)));
      rows.push([-0.011, 0, 0.011].map(o => { const c = add(C, mul(np, o)); return march(add(c, mul(d, 0.18)), mul(d, -1), 0.22); }));
    }
    grid2(rows, 'bootStrap' + s, ZONE.TRIM, 0.0035, false);
  }
  // Reinforced heel counter cup (starts cleanly above the sole welt)
  {
    const rows = [];
    for (let i = 0; i <= 18; i++) {
      const th = Math.PI - 1.45 + 2.9 * i / 18, d = add(mul(fwd, Math.cos(th)), mul(lat, Math.sin(th)));
      const back = Math.cos(th - Math.PI), x = dot(sub(add(A, mul(d, 0.05)), A), fwd), y0 = rocker(x) + 0.015, y1 = y0 + 0.028 + 0.018 * back * back;
      rows.push([0, 0.33, 0.66, 1].map(f => march(axisAt(y0 + (y1 - y0) * f), d, 0.15, true)));
    }
    grid2(rows, 'bootHeel' + s, ZONE.BOOT, 0.0018, false);
  }
  const soleBottom = sole.pos.filter(p => p[1] < ground + 0.002);
  footInfo[s] = { A, fwd, ground, footMin, upper, sole, roll, soleCentre: mean(soleBottom), xMin, xMax };
}

function split(pos, tris, fn, snap, dirOf) {
  let c = pos.map(fn);
  for (let i = 0; i < pos.length; i++) {
    if (Math.abs(c[i]) >= snap) continue;
    const d = dirOf(pos[i]); if (!d) continue;
    const q = add(pos[i], mul(d, -c[i] / d[1])); if (Math.abs(fn(q)) > 0.0005) continue;
    pos[i] = q; c[i] = 0;
  }
  const emap = new Map(), neg = [], posT = [];
  const cut = (a, b) => {
    const key = a < b ? a + ',' + b : b + ',' + a; let v = emap.get(key);
    if (v === undefined) { const t = c[a] / (c[a] - c[b]); v = pos.length; pos.push(lerp(pos[a], pos[b], t)); c.push(0); emap.set(key, v); }
    return v;
  };
  for (const t of tris) {
    const s = t.map(i => Math.sign(c[i]));
    if (s.every(x => x <= 0)) { neg.push(t); continue; }
    if (s.every(x => x >= 0)) { posT.push(t); continue; }
    const pn = [], pp = [];
    for (let k = 0; k < 3; k++) {
      const a = t[k], b = t[(k + 1) % 3];
      if (c[a] <= 0) pn.push(a); if (c[a] >= 0) pp.push(a);
      if ((c[a] < 0 && c[b] > 0) || (c[a] > 0 && c[b] < 0)) { const v = cut(a, b); pn.push(v); pp.push(v); }
    }
    for (let k = 1; k + 1 < pn.length; k++) neg.push([pn[0], pn[k], pn[k + 1]]);
    for (let k = 1; k + 1 < pp.length; k++) posT.push([pp[0], pp[k], pp[k + 1]]);
  }
  const area = (t) => len(cross(sub(pos[t[1]], pos[t[0]]), sub(pos[t[2]], pos[t[0]])));
  return { neg: neg.filter(t => area(t) > 1e-12), posT: posT.filter(t => area(t) > 1e-12), pos };
}
buildBoot('L'); buildBoot('R');
const bootTris = [], bootPos = [];
for (const part of parts) {
  const o = bootPos.length; bootPos.push(...part.pos); for (const t of meshTris(part)) bootTris.push(t.map(i => i + o));
}
const bootGrid = new TriGrid(bootPos, bootTris, 0.02);

// ================================================================= FIA 8856-2018 RACING SUIT
const kneeY = Math.min(BH('lowerleg01.L')[1], BH('lowerleg01.R')[1]);
// Modern tailored boot-cover trouser hem: sits neatly over the racing boot collar without bell-bottom flare
const hemAt = (p) => { const A = BH(p[0] < 0 ? 'foot.L' : 'foot.R'); return A[1] + 0.014 - 0.16 * (p[2] - A[2]); };
const NECK0 = BH('neck01');
const neckFront = [0, NECK0[1] - 0.032, NECK0[2] - 0.072], neckBack = [0, NECK0[1] + 0.002, NECK0[2] + 0.036];
const necklineY = (p) => neckFront[1] + (neckBack[1] - neckFront[1]) * (p[2] - neckFront[2]) / (neckBack[2] - neckFront[2]);
// Also trim suit sleeves ~2.4 cm back from wrist so the knitted wrist cuff tucks cleanly inside the glove gauntlet
const wristCutAt = (p) => {
  const s = p[0] < 0 ? 'L' : 'R';
  const W = BH(`wrist.${s}`), E = BH(`lowerarm01.${s}`), u = norm(sub(E, W));
  if (len(sub(p, W)) > 0.16) return -1;
  return 0.024 - dot(sub(p, W), u);
};
const suitCut = (p) => Math.max(
  hemAt(p) - p[1],
  p[1] - necklineY(p) - 3 * Math.max(0, Math.hypot(p[0], p[2] - NECK0[2]) - 0.09),
  wristCutAt(p),
);

function clipPolys(verts, faces, fn) {
  const c = verts.map(v => fn(v)), shortest = verts.map(() => Infinity);
  for (const f of faces) for (let k = 0; k < f.length; k++) { const a = f[k], b = f[(k + 1) % f.length], l = len(sub(verts[a], verts[b])); shortest[a] = Math.min(shortest[a], l); shortest[b] = Math.min(shortest[b], l); }
  for (let i = 0; i < verts.length; i++) {
    if (c[i] === 0 || Math.abs(c[i]) > 0.22 * shortest[i]) continue;
    const up = Float64Array.from(verts[i]); up[1] += 1e-4;
    const rate = (fn(up) - c[i]) / 1e-4; if (Math.abs(rate) < 0.5) continue;
    verts[i][1] -= c[i] / rate; c[i] = 0;
  }
  const emap = new Map(), out = [];
  const cut = (a, b) => {
    const key = a < b ? a + ',' + b : b + ',' + a; let v = emap.get(key);
    if (v === undefined) { const t = c[a] / (c[a] - c[b]); v = verts.length; verts.push(verts[a].map((x, k) => x + (verts[b][k] - x) * t)); c.push(0); emap.set(key, v); }
    return v;
  };
  for (const f of faces) {
    if (f.every(i => c[i] <= 0)) { out.push(f); continue; }
    if (f.every(i => c[i] >= 0)) continue;
    const poly = [];
    for (let k = 0; k < f.length; k++) {
      const a = f[k], b = f[(k + 1) % f.length];
      if (c[a] <= 0) poly.push(a);
      if ((c[a] < 0 && c[b] > 0) || (c[a] > 0 && c[b] < 0)) poly.push(cut(a, b));
    }
    if (poly.length >= 3) out.push(poly);
  }
  return out;
}

let suit;
{
  const map = new Map(), all = [];
  // Carry position (3) + build morph (3) + skin weights (NG) through Catmull-Clark
  let faces = tightsFaces.map(f => f.map(i => { let j = map.get(i); if (j === undefined) { map.set(i, j = all.length); all.push(Float64Array.from([...P[i], ...PB[i], ...GW[i]])); } return j; }));
  faces = clipPolys(all, faces, suitCut);
  const used = new Map(), verts = [];
  faces = faces.map(f => f.map(i => { let j = used.get(i); if (j === undefined) { used.set(i, j = verts.length); verts.push(all[i]); } return j; }));
  const cc = catmullClark(verts, faces);
  suit = newPart('suit', ZONE.SUIT);
  for (const v of cc.verts) {
    suit.pos.push([v[0], v[1], v[2]]);
    suit.bm.push([v[3], v[4], v[5]]);
    suit.gw.push(Float64Array.from(v.subarray(6, 6 + NG)));
  }
  suit.faces = cc.faces;
}

const torsoOf = (g) => g[G.hips] + g[G.spine] + g[G.chest] + g[G.upperChest];
let crotch;
{
  const n0 = suit.pos.length, pos0 = suit.pos.map(p => p.slice());
  const nb = neighbours(n0, suit.faces);
  const edge = new Uint8Array(n0); for (const L of boundaryLoops(suit.faces)) for (const i of L) edge[i] = 1;
  // Skin weights from nearest body skin (blurred slightly for clean Nomex cloth deformation at hips/shoulders)
  {
    const cell = 0.03, hash = new Map(), key = (c) => c.join(',');
    for (const i of bodyVerts) {
      if (!GW[i] || GW[i][G.head] > 0.5) continue;
      const k = key(P[i].map(v => Math.floor(v / cell))); let l = hash.get(k); if (!l) hash.set(k, l = []); l.push(i);
    }
    suit.gw = suit.pos.map(p => {
      const c = p.map(v => Math.floor(v / cell)); let cand = [];
      for (let r = 1; cand.length < 4 && r <= 5; r++) {
        cand = [];
        for (let dx = -r; dx <= r; dx++) for (let dy = -r; dy <= r; dy++) for (let dz = -r; dz <= r; dz++) cand.push(...(hash.get(key([c[0] + dx, c[1] + dy, c[2] + dz])) ?? []));
      }
      const near = cand.map(i => [i, len(sub(P[i], p))]).sort((a, b) => a[1] - b[1]).slice(0, 4);
      const g = new Float64Array(NG); let tot = 0;
      for (const [i, d] of near) { const w = 1 / (d + 0.005); tot += w; for (let k = 0; k < NG; k++) g[k] += GW[i][k] * w; }
      return g.map(x => x / tot);
    });
    for (let it = 0; it < 5; it++) suit.gw = suit.gw.map((g, i) => {
      const o = g.map(v => v * 0.5);
      for (const j of nb[i]) for (let k = 0; k < NG; k++) o[k] += 0.5 * suit.gw[j][k] / nb[i].length;
      return o;
    });
  }
  // Attenuate build morph smoothly near cuffs/collar so gloves, boots, and helmet neck always stay locked with zero clipping
  {
    const wL = BH('wrist.L'), wR = BH('wrist.R'), aL = BH('foot.L'), aR = BH('foot.R');
    suit.bm = smoothVec3(suit.bm, nb, 4, 0.5).map((b, i) => {
      const p = suit.pos[i];
      const fWrist = smoothstep(0.06, 0.16, Math.min(len(sub(p, wL)), len(sub(p, wR))));
      const fAnkle = smoothstep(0.05, 0.18, Math.min(len(sub(p, aL)), len(sub(p, aR))));
      const fNeck = 1 - smoothstep(NECK0[1] - 0.08, NECK0[1] - 0.01, p[1]);
      const k = fWrist * fAnkle * fNeck;
      return [b[0] * k, b[1] * k * 0.35, b[2] * k];
    });
  }

  // Pre-push cleft elimination: MakeHuman's helper-tights has a deep inward gluteal cleft pocket whose left/right walls
  // face each other (+X / -X). Flatten that pocket onto the convex seat BEFORE computing normals or outward ease!
  {
    const hipY = BH('upperleg01.L')[1];
    let cPre = null;
    for (const p of suit.pos) if (Math.abs(p[0]) < 0.006 && p[1] > kneeY + 0.1 && p[1] < NECK0[1] - 0.3 && (!cPre || p[1] < cPre[1])) cPre = p.slice();
    const y0 = cPre[1] - 0.06, y1 = hipY + 0.14, NS = 28;
    const zBridge = new Float64Array(NS);
    for (let k = 0; k < NS; k++) {
      const y = lerp1(y0, y1, k / (NS - 1));
      let zL = -Infinity, zR = -Infinity;
      for (const p of suit.pos) {
        if (Math.abs(p[1] - y) > 0.015 || p[2] < cPre[2] - 0.01) continue;
        if (p[0] < -0.025 && p[0] > -0.14) zL = Math.max(zL, p[2]);
        if (p[0] > 0.025 && p[0] < 0.14) zR = Math.max(zR, p[2]);
      }
      zBridge[k] = Number.isFinite(zL) && Number.isFinite(zR) ? 0.5 * (zL + zR) : -Infinity;
    }
    suit.pos = suit.pos.map((p, i) => {
      if (edge[i] || p[2] < cPre[2] - 0.015 || p[1] < y0 || p[1] > y1 || Math.abs(p[0]) > 0.09) return p;
      const f = clamp((p[1] - y0) / (y1 - y0) * (NS - 1), 0, NS - 1.001), k = Math.floor(f), t = f - k;
      const zb = zBridge[k] * (1 - t) + zBridge[k + 1] * t;
      if (!Number.isFinite(zb) || p[2] >= zb) return p;
      const w = (1 - smoothstep(0.025, 0.09, Math.abs(p[0]))) * smoothstep(y0, y0 + 0.04, p[1]) * (1 - smoothstep(y1 - 0.04, y1, p[1]));
      return [p[0], p[1], lerp1(p[2], zb, w)];
    });
    const rearMid = suit.pos.map((p, i) => !edge[i] && p[2] > cPre[2] - 0.01 && p[1] > y0 && p[1] < y1 && Math.abs(p[0]) < 0.085);
    for (let it = 0; it < 14; it++) {
      const nz = suit.pos.map((p, i) => {
        if (!rearMid[i] || !nb[i].length) return p[2];
        let s = 0; for (const j of nb[i]) s += suit.pos[j][2];
        return Math.max(p[2], lerp1(p[2], s / nb[i].length, 0.6));
      });
      for (let i = 0; i < suit.pos.length; i++) suit.pos[i] = [suit.pos[i][0], suit.pos[i][1], nz[i]];
    }
  }

  // Ease over the MakeHuman male athletic skin
  let nrm = vertexNormals(suit.pos, suit.faces);
  const gap = suit.pos.map((p, i) => {
    const hits = skinGrid.segment(add(p, mul(nrm[i], 0.01)), sub(p, mul(nrm[i], 0.06)));
    return hits.length ? hits[0].t * 0.07 - 0.01 : NaN;
  });
  let push = suit.pos.map((p, i) => {
    let target = 0; for (let g = 0; g < NG; g++) target += suit.gw[i][g] * SUIT_GAP[g];
    return Number.isNaN(gap[i]) ? NaN : Math.max(0, target - gap[i]);
  });
  for (let it = 0; it < 50 && push.some(Number.isNaN); it++) push = push.map((v, i) => { if (!Number.isNaN(v)) return v; const k = nb[i].map(j => push[j]).filter(x => !Number.isNaN(x)); return k.length ? k.reduce((a, b) => a + b) / k.length : NaN; });
  push = smoothScalar(push.map(v => (Number.isNaN(v) ? 0 : v)), nb, 10);
  suit.pos = suit.pos.map((p, i) => add(p, mul(nrm[i], push[i])));

  crotch = null;
  for (const p of suit.pos) if (Math.abs(p[0]) < 0.005 && p[1] > kneeY + 0.1 && p[1] < NECK0[1] - 0.3 && (!crotch || p[1] < crotch[1])) crotch = p.slice();

  // Convex horizontal torso drape (bridges sternal hollow, waist dip, and spine groove smoothly like layered Nomex)
  {
    const yLo = crotch[1] + 0.05, yHi = BH('upperarm01.L')[1] - 0.04, STEP = 0.01, NS = Math.round((yHi - yLo) / STEP) + 1;
    const secs = [];
    for (let k = 0; k < NS; k++) {
      const y = yLo + k * STEP, pts = [];
      suit.pos.forEach((p, i) => { if (Math.abs(p[1] - y) < 0.009 && torsoOf(suit.gw[i]) > 0.55) pts.push([p[0], p[2]]); });
      const hull = hull2(pts), xs = hull.map(q => q[0]), zs = hull.map(q => q[1]);
      const x0 = Math.min(...xs), x1 = Math.max(...xs), front = Math.min(...zs), back = Math.max(...zs);
      secs.push({ y, hull, cx: (x0 + x1) / 2, cz: (front + back) / 2, front, back });
    }
    const avg = (key, k, r) => { let s = 0, n = 0; for (let j = Math.max(0, k - r); j <= Math.min(NS - 1, k + r); j++) { s += secs[j][key]; n++; } return s / n; };
    secs.forEach((s, k) => {
      const frontS = avg('front', k, 5), backS = avg('back', k, 5);
      const front = Math.min(s.front, frontS + 0.004);
      const back = s.back + (Math.min(s.back, backS) - s.back) * 0.45;
      s.poly = s.hull.map(([x, z]) => [x, z < s.cz ? s.cz + (z - s.cz) * (s.cz - front) / (s.cz - s.front || 1) : s.cz + (z - s.cz) * (back - s.cz) / (s.back - s.cz || 1)]);
    });
    const rayPoly = (poly, cx, cz, dx, dz) => {
      let best = Infinity;
      for (let k = 0; k < poly.length; k++) {
        const a = poly[k], b = poly[(k + 1) % poly.length], ex = b[0] - a[0], ez = b[1] - a[1], den = dx * ez - dz * ex;
        if (Math.abs(den) < 1e-12) continue;
        const t = ((a[0] - cx) * ez - (a[1] - cz) * ex) / den, u = ((a[0] - cx) * dz - (a[1] - cz) * dx) / den;
        if (t > 0 && u >= -1e-9 && u <= 1 + 1e-9) best = Math.min(best, t);
      }
      return best;
    };
    nrm = vertexNormals(suit.pos, suit.faces);
    suit.pos = suit.pos.map((p, i) => {
      if (edge[i]) return p;
      const w = smoothstep(0.3, 0.8, torsoOf(suit.gw[i])) * smoothstep(yLo - 0.03, yLo + 0.02, p[1]) * (1 - smoothstep(yHi - 0.02, yHi + 0.03, p[1]))
        * smoothstep(0.35, 0.75, 1 - Math.abs(nrm[i][1]));
      if (w <= 0) return p;
      const f = clamp((p[1] - yLo) / STEP, 0, NS - 1), k = Math.min(NS - 2, Math.floor(f)), t = f - k;
      const q = [k, k + 1].map(kk => {
        const s = secs[kk], dx = p[0] - s.cx, dz = p[2] - s.cz, l = Math.hypot(dx, dz) || 1, r = rayPoly(s.poly, s.cx, s.cz, dx / l, dz / l);
        return Number.isFinite(r) ? [s.cx + dx / l * r, s.cz + dz / l * r] : [p[0], p[2]];
      });
      return lerp(p, [q[0][0] * (1 - t) + q[1][0] * t, p[1], q[0][1] * (1 - t) + q[1][1] * t], w * 0.82);
    });
  }

  // Tailored athletic trouser legs & sleeves (sleeves taper smoothly into knitted cuffs tucked inside the glove gauntlet;
  // legs taper gently toward the ankle with NO bell-bottom flare!)
  const limbTube = (s, top, bottom, member, upHint, blendFrom, tubeTo, mode) => {
    const K = BH(top), E = BH(bottom), d = norm(sub(E, K)), L = len(sub(E, K)), e1 = norm(perp(upHint, d)), e2 = cross(d, e1);
    const sx = s === 'L' ? -1 : 1, NB = 36;
    const loc = (p) => { const v = sub(p, K), t = dot(v, d), r = perp(v, d), rl = len(r); return { t, r, rl, th: Math.atan2(dot(r, e2), dot(r, e1)) }; };
    const isMember = (i) => Math.sign(suit.pos[i][0]) === sx && member(suit.gw[i]) > 0.5;
    let Rm = new Float64Array(NB);
    suit.pos.forEach((p, i) => {
      if (!isMember(i)) return; const o = loc(p); if (o.t < -0.01 || o.t > L * tubeTo) return;
      const b = ((Math.round(o.th / (2 * Math.PI) * NB) % NB) + NB) % NB; Rm[b] = Math.max(Rm[b], o.rl);
    });
    for (let it = 0; it < 4; it++) Rm = Rm.map((v, b) => 0.5 * v + 0.25 * (Rm[(b + 1) % NB] + Rm[(b + NB - 1) % NB]));
    suit.pos = suit.pos.map((p, i) => {
      if (!isMember(i)) return p;
      const o = loc(p); if (o.t < blendFrom) return p;
      const fb = ((o.th / (2 * Math.PI) * NB) % NB + NB) % NB, b0 = Math.floor(fb), u = fb - b0;
      let R = Rm[b0 % NB] * (1 - u) + Rm[(b0 + 1) % NB] * u;
      if (mode === 'sleeve') {
        // Knit wrist cuff tapers snugly inside the glove gauntlet over the last 9 cm
        const rSkin = len(perp(sub(pos0[i], K), d));
        const rTuck = rSkin + 0.0025;
        R *= 1 - 0.14 * clamp(o.t / L, 0, 1);
        R += (rTuck - R) * smoothstep(L - 0.11, L - 0.032, o.t);
      } else {
        // Modern tailored FIA trouser leg: sleek athletic taper from calf down to ankle cuff (clears boot cleanly)
        const rSkin = len(perp(sub(pos0[i], K), d)) + 0.012;
        const frac = clamp(o.t / L, 0, 1);
        R = lerp1(R * 0.96, Math.max(rSkin, R * 0.80), smoothstep(0.35, 0.96, frac));
      }
      const q = add(add(K, mul(d, o.t)), mul(o.r, R / (o.rl || 1)));
      return lerp(p, q, smoothstep(blendFrom, 0, o.t));
    });
  };
  for (const s of ['L', 'R']) {
    limbTube(s, `lowerleg01.${s}`, `foot.${s}`, (g) => g[G['shin' + s]] + g[G['foot' + s]] + g[G['toe' + s]] + g[G['thigh' + s]], [0, 0, -1], -0.10, 0.80, 'leg');
    limbTube(s, `lowerarm01.${s}`, `wrist.${s}`, (g) => g[G['forearm' + s]] + g[G['hand' + s]] + g[G['upperArm' + s]], [0, 1, 0], -0.07, 0.78, 'sleeve');
  }

  // Smooth Nomex crotch gusset (eliminates groin pinch cleanly)
  suit.pos = suit.pos.map(p => {
    const dy = p[1] - crotch[1], fy = dy >= 0 ? 1 - smoothstep(0, 0.10, dy) : smoothstep(-0.12, -0.01, dy);
    const gx = Math.exp(-((p[0] / 0.055) ** 2)), gz = Math.exp(-(((p[2] - crotch[2]) / 0.11) ** 2));
    return [p[0], p[1] - 0.024 * fy * gx * gz, p[2] - 0.008 * fy * gx * smoothstep(0.02, -0.06, p[2] - crotch[2])];
  });

  // Explicit horizontal gluteal cleft bridge: replaces any inward vertical crack across the seat with a smooth cloth bridge
  {
    const hipY = BH('upperleg01.L')[1];
    const y0 = crotch[1] - 0.08, y1 = hipY + 0.14, NS = 28;
    const zBridge = new Float64Array(NS);
    for (let k = 0; k < NS; k++) {
      const y = lerp1(y0, y1, k / (NS - 1));
      let zL = -Infinity, zR = -Infinity;
      for (const p of suit.pos) {
        if (Math.abs(p[1] - y) > 0.014 || p[2] < crotch[2] - 0.02) continue;
        if (p[0] < -0.022 && p[0] > -0.14) zL = Math.max(zL, p[2]);
        if (p[0] > 0.022 && p[0] < 0.14) zR = Math.max(zR, p[2]);
      }
      zBridge[k] = Number.isFinite(zL) && Number.isFinite(zR) ? 0.5 * (zL + zR) : -Infinity;
    }
    suit.pos = suit.pos.map((p, i) => {
      if (edge[i] || p[2] < crotch[2] - 0.015 || p[1] < y0 || p[1] > y1 || Math.abs(p[0]) > 0.095) return p;
      const f = clamp((p[1] - y0) / (y1 - y0) * (NS - 1), 0, NS - 1.001), k = Math.floor(f), t = f - k;
      const zb = zBridge[k] * (1 - t) + zBridge[k + 1] * t;
      if (!Number.isFinite(zb) || p[2] >= zb) return p;
      const w = (1 - smoothstep(0.03, 0.095, Math.abs(p[0]))) * smoothstep(y0, y0 + 0.035, p[1]) * (1 - smoothstep(y1 - 0.035, y1, p[1]));
      return [p[0], p[1], lerp1(p[2], zb, w)];
    });
    // Also relax z across the rear seat midline so no sharp ridge/crease remains
    const rearMid = suit.pos.map((p, i) => !edge[i] && p[2] > crotch[2] && p[1] > y0 && p[1] < y1 && Math.abs(p[0]) < 0.08);
    for (let it = 0; it < 16; it++) {
      const nz = suit.pos.map((p, i) => {
        if (!rearMid[i] || !nb[i].length) return p[2];
        let s = 0; for (const j of nb[i]) s += suit.pos[j][2];
        return Math.max(p[2], lerp1(p[2], s / nb[i].length, 0.65));
      });
      for (let i = 0; i < suit.pos.length; i++) suit.pos[i] = [suit.pos[i][0], suit.pos[i][1], nz[i]];
    }
  }

  // Volume-preserving Taubin smooth + outward hollow bridging
  taubin(suit.pos, nb, edge, 8);
  for (let it = 0; it < 20; it++) {
    const nn = vertexNormals(suit.pos, suit.faces);
    suit.pos = suit.pos.map((p, i) => {
      if (edge[i]) return p;
      const out = dot(sub(mean(nb[i].map(j => suit.pos[j])), p), nn[i]);
      return out > 0 ? add(p, mul(nn[i], out * 0.45)) : p;
    });
  }
  // Extra smooth pass over the seat & groin so the Nomex fabric hangs cleanly
  {
    const hipY = BH('upperleg01.L')[1];
    const seat = suit.pos.map((p, i) => !edge[i] && p[1] > crotch[1] - 0.10 && p[1] < hipY + 0.14 && Math.abs(p[0]) < 0.12);
    for (let it = 0; it < 24; it++) {
      const nn = vertexNormals(suit.pos, suit.faces);
      suit.pos = suit.pos.map((p, i) => {
        if (!seat[i]) return p;
        const out = dot(sub(mean(nb[i].map(j => suit.pos[j])), p), nn[i]);
        return out > 0 ? add(p, mul(nn[i], out * 0.5)) : p;
      });
    }
    taubin(suit.pos, nb, edge, 3);
  }
  // Subtle natural trouser break just above the boot
  nrm = vertexNormals(suit.pos, suit.faces);
  suit.pos = suit.pos.map((p, i) => {
    if (p[1] > kneeY) return p;
    const h = p[1] - hemAt(p); if (h < 0 || h > 0.055) return p;
    const fade = 1 - h / 0.055;
    return add(p, mul(nrm[i], fade * (0.0014 + 0.0012 * Math.sin(2 * Math.PI * h / 0.028))));
  });
  // Never closer than 5 mm to skin (except the tucked knitted wrist cuff which sits tightly at 2.5 mm)
  const wL = BH('wrist.L'), wR = BH('wrist.R');
  for (let pass = 0; pass < 2; pass++) {
    nrm = vertexNormals(suit.pos, suit.faces);
    const extra = suit.pos.map((p, i) => {
      const dW = Math.min(len(sub(p, wL)), len(sub(p, wR)));
      const minGap = lerp1(0.0022, 0.005, smoothstep(0.07, 0.13, dW));
      const hits = skinGrid.segment(add(p, mul(nrm[i], 0.01)), sub(p, mul(nrm[i], 0.05)));
      return hits.length ? Math.max(0, minGap - (hits[0].t * 0.06 - 0.01)) : 0;
    });
    const sm = smoothScalar(extra, nb, 3, 0.5).map((v, i) => Math.max(v, extra[i]));
    suit.pos = suit.pos.map((p, i) => add(p, mul(nrm[i], sm[i])));
  }
  // Clear boots & ankle strap cleanly by 5.5 mm where trousers overlap
  for (let pass = 0; pass < 3; pass++) {
    nrm = vertexNormals(suit.pos, suit.faces);
    let extra = suit.pos.map((p, i) => {
      if (p[1] > kneeY) return 0;
      const hits = bootGrid.segment(sub(p, mul(nrm[i], 0.04)), add(p, mul(nrm[i], 0.015)));
      if (!hits.length) return 0;
      const h = hits[hits.length - 1].t * 0.055 - 0.04;
      return Math.max(0, h + 0.0055);
    });
    extra = smoothScalar(extra, nb, 2, 0.45).map((v, i) => Math.max(v, extra[i]));
    suit.pos = suit.pos.map((p, i) => add(p, mul(nrm[i], extra[i])));
  }
}

// Cuffs & FIA 8856-2018 stand-up mandarin collar
const suitLoops = boundaryLoops(suit.faces).map(L => ({ L, c: mean(L.map(i => suit.pos[i])) }));
const neckLoop = suitLoops.reduce((a, b) => (b.c[1] > a.c[1] ? b : a));
const limbLoops = suitLoops.filter(l => l !== neckLoop);
const SUIT_HEM = {};
for (const { L, c } of limbLoops) {
  const ankle = c[1] < kneeY, side = c[0] < 0 ? 'L' : 'R';
  const out = ankle ? norm(sub(BH(`foot.${side}`), BH(`lowerleg01.${side}`))) : norm(sub(BH(`wrist.${side}`), BH(`lowerarm01.${side}`)));
  SUIT_HEM[(ankle ? 'ankle' : 'wrist') + side] = c;
  rim('suitCuff', ZONE.SUIT, suit, L, cuffRings(suit, L, out, ankle ? 0.0032 : 0.0025, 0.008));
}

let collarTop;
{
  const L = neckLoop.L, n0 = BH('neck01'), axis = norm(sub(BH('head'), n0)), K = 4, HGT = 0.036, TOP = 0.041;
  const base = L.map(i => { const b = suit.pos[i], c = add(n0, mul(axis, dot(sub(b, n0), axis))); return { b, c, r: norm(sub(b, c)), R0: len(sub(b, c)) }; });
  const neckR = (q, r, fallback) => { const hits = skinGrid.segment(q, add(q, mul(r, 0.15))); return hits.length ? hits[0].t * 0.15 : fallback; };
  const circSmooth = (arr, it) => { let a = arr.slice(); for (let k = 0; k < it; k++) a = a.map((v, i) => 0.5 * v + 0.25 * (a[(i + 1) % a.length] + a[(i + a.length - 1) % a.length])); return a; };
  const rhoAt = (h) => circSmooth(base.map(o => neckR(add(o.c, mul(axis, h)), o.r, o.R0 - 0.01)), 3);
  const rho = []; for (let k = 0; k <= K; k++) rho.push(rhoAt(HGT * k / K));
  const rhoTop = rhoAt(TOP);
  const ringAt = (h, radii, gws) => base.map((o, i) => ({ p: add(add(o.c, mul(axis, h)), mul(o.r, radii[i])), gw: gws[i] }));
  const outer = [];
  for (let k = 1; k <= K; k++) {
    const R = base.map((o, i) => { const t = rho[k][i] + 0.0085; return k === 1 ? o.R0 + (t - o.R0) * 0.6 : t; });
    outer.push(ringAt(HGT * k / K, R, L.map(i => blendW(suit.gw[i], onehot(G.neck), 0.35 * k / K))));
  }
  const topRing = extrude(suit, L, outer);
  const gwTop = topRing.map(i => suit.gw[i]);
  const edgeRings = [ringAt(0.038, rhoTop.map(r => r + 0.010), gwTop), ringAt(TOP, rhoTop.map(r => r + 0.0084), gwTop), ringAt(TOP + 0.0003, rhoTop.map(r => r + 0.006), gwTop)];
  const edgePart = rim('collarEdge', ZONE.TRIM, suit, topRing, edgeRings);
  collarTop = mean(edgeRings[1].map(r => r.p));
  const last = edgePart.pos.length - L.length, inner = newPart('suitCollarInner', ZONE.SUIT);
  const copy = L.map((_, i) => addVert(inner, edgePart.pos[last + i], edgePart.gw[last + i]));
  const down = [];
  for (let k = K; k >= 0; k--) down.push(ringAt(HGT * k / K, base.map((o, i) => Math.min(rho[k][i] + 0.0055, k === 0 ? o.R0 - 0.002 : Infinity)), gwTop));
  extrude(inner, copy, down);
}

const suitTris = meshTris(suit);
const suitGrid = new TriGrid(suit.pos, suitTris, 0.02);
const suitN = vertexNormals(suit.pos, suit.faces);
const onSuit = (p0, p1) => surfaceHit(suitGrid, suit, suitN, p0, p1);
const detailPanel = (name, rows, lift, closed = false, zone = ZONE.TRIM) => {
  if (rows.some(r => r.some(h => !h))) { console.warn(`${name}: a ray missed the suit, detail skipped`); return null; }
  return panel(name, zone, rows.map(r => r.map(h => h.p)), rows.map(r => r.map(h => h.n)), rows.map(r => r.map(h => h.gw)), lift, closed, rows.map(r => r.map(h => h.bm)));
};

// FIA 8856-2018 suit details:
// 1. Contoured waist belt (34 mm) + rounded front-right Velcro overlap tab
const beltY = BH('spine04')[1] + 0.048;
{
  let cx = 0, cz = 0, n = 0;
  suit.pos.forEach((p, i) => { if (Math.abs(p[1] - beltY) < 0.01 && torsoOf(suit.gw[i]) > 0.6) { cx += p[0]; cz += p[2]; n++; } });
  cx /= n; cz /= n;
  const ray = (th, y) => onSuit([cx + Math.sin(th) * 0.35, y, cz - Math.cos(th) * 0.35], [cx, y, cz]);
  const rows = [];
  for (let i = 0; i < 96; i++) rows.push([-0.017, -0.0055, 0.0055, 0.017].map(dy => ray(2 * Math.PI * i / 96, beltY + dy)));
  detailPanel('belt', rows, 0.0024, true);
  const tab = [];
  for (let i = 0; i <= 10; i++) tab.push([-0.0155, 0, 0.0155].map(dy => ray(-0.06 + 0.42 * i / 10, beltY + dy)));
  detailPanel('beltTab', tab, 0.0046);
  // 2. Lower-back lumbar stretch gusset panel (ribbed Nomex knit panel just above the belt)
  const lum = [];
  for (let i = 0; i <= 14; i++) {
    const th = Math.PI - 0.68 + 1.36 * i / 14;
    lum.push([0.024, 0.052, 0.080, 0.108].map(dy => ray(th, beltY + dy)));
  }
  detailPanel('lumbarPanel', lum, 0.0018, false, ZONE.SUIT);
}
// 3. FIA structural extraction epaulettes (wider 38 mm shoulder handles)
for (const s of ['L', 'R']) {
  const sx = s === 'L' ? -1 : 1;
  const s0 = neckLoop.L.map(i => suit.pos[i]).reduce((a, p) => (p[0] * sx > a[0] * sx ? p : a));
  const start = add(s0, [sx * 0.016, 0, 0]), end = add(BH(`upperarm01.${s}`), [sx * 0.025, 0, 0]);
  const dirPlan = norm([end[0] - start[0], 0, end[2] - start[2]]), across = norm(cross([0, 1, 0], dirPlan)), top = Math.max(start[1], end[1]) + 0.15;
  const rows = [];
  for (let i = 0; i <= 10; i++) {
    const c = lerp(start, end, i / 10);
    rows.push([-0.019, 0, 0.019].map(o => { const q = add(c, mul(across, o)); return onSuit([q[0], top, q[2]], [q[0], top - 0.35, q[2]]); }));
  }
  detailPanel('epaulette' + s, rows, 0.0028);
}
// 4. Concealed zip placket (runs cleanly from mandarin collar base down into the waist belt)
{
  const front = neckLoop.L.map(i => suit.pos[i]).reduce((a, p) => (p[1] < a[1] ? p : a));
  const y0 = beltY + 0.012, y1 = front[1] + 0.004, rows = [];
  for (let i = 0; i <= 18; i++) {
    const y = y0 + (y1 - y0) * i / 18;
    rows.push([-0.013, 0, 0.013].map(x => onSuit([x, y, -0.6], [x, y, 0.3])));
  }
  detailPanel('placket', rows, 0.0020);
}
// 5. Asymmetric front Velcro collar closure tab (dead-center on the front mandarin collar)
{
  const front = neckLoop.L.map(i => suit.pos[i]).reduce((a, p) => (p[1] < a[1] ? p : a));
  const neckMid = mean(neckLoop.L.map(i => suit.pos[i]));
  const cMid = [0, front[1] + 0.019, neckMid[2]];
  const rows = [];
  for (let i = 0; i <= 10; i++) {
    const th = -0.30 + 0.84 * i / 10;
    const d = [Math.sin(th), 0, -Math.cos(th)];
    rows.push([-0.009, 0, 0.009].map(dy => onSuit(add(add(cMid, [0, dy, 0]), mul(d, 0.25)), add(cMid, [0, dy, 0]))));
  }
  detailPanel('collarTab', rows, 0.0028);
}

// ================================================================= FIA 8856-2018 RACING GLOVES
const gloveParts = {};
for (const s of ['L', 'R']) {
  const W = BH(`wrist.${s}`), E = BH(`lowerarm01.${s}`), u = norm(sub(E, W));
  const fa = G['forearm' + s], hd = G['hand' + s];
  // Elongated FIA 8856-2018 gauntlet (extends 9 cm up the forearm, cleanly overlapping the tucked sleeve cuff)
  const inRegion = (i) => GW[i] && GW[i][fa] + GW[i][hd] >= 0.5 && dot(sub(P[i], W), u) <= 0.09;
  const faces = bodyFaces.filter(f => f.every(inRegion));
  const g = partFromFaces('glove' + s, ZONE.GLOVE, faces, curled, (i) => GW[i]);
  const loops = boundaryLoops(g.faces);
  const open = loops.sort((a, b) => b.length - a.length)[0];
  const tOpen = open.reduce((acc, i) => acc + dot(sub(g.pos[i], W), u), 0) / open.length;
  for (const i of open) g.pos[i] = add(g.pos[i], mul(u, tOpen - dot(sub(g.pos[i], W), u)));
  const n = vertexNormals(g.pos, g.faces), nb = neighbours(g.pos.length, g.faces);
  const tHem = dot(sub(SUIT_HEM['wrist' + s], W), u);
  // Measure outermost suit surface along each glove normal (check both inward & outward rays so nothing ever clips)
  let d = g.pos.map((p, i) => {
    const hits = suitGrid.segment(sub(p, mul(n[i], 0.015)), add(p, mul(n[i], 0.06)));
    return hits.length ? hits[hits.length - 1].t * 0.075 - 0.015 : NaN;
  });
  const t = g.pos.map(p => dot(sub(p, W), u));
  for (let i = 0; i < d.length; i++) if (t[i] < tHem - 0.015) d[i] = 0;
  for (let it = 0; it < 80 && d.some(Number.isNaN); it++) d = d.map((v, i) => { if (!Number.isNaN(v)) return v; const k = nb[i].map(j => d[j]).filter(x => !Number.isNaN(x)); return k.length ? Math.max(...k) : NaN; });
  // Guaranteed >= 6 mm clearance over the tucked suit cuff + subtle elasticated wrist cinch
  let off = d.map((v, i) => {
    const ramp = smoothstep(tHem - 0.025, tHem + 0.008, t[i]);
    const cinch = -0.0012 * Math.exp(-(((t[i] - 0.018) / 0.015) ** 2));
    const overSuit = Math.max(0.0045, (Number.isNaN(v) ? 0 : v) + 0.0065);
    return (0.0016 + cinch) * (1 - ramp) + overSuit * ramp;
  });
  const mask = t.map(x => x > tHem - 0.035);
  off = smoothScalar(off, nb, 6, 0.5, mask).map((v, i) => (t[i] > tHem - 0.006 ? Math.max(v, (Number.isNaN(d[i]) ? 0 : d[i]) + 0.006) : v));
  // Subtle knuckle contour seam ridge
  {
    const { N: Nh, F: Fh } = HAND[s], k0 = BH(`finger2-1.${s}`), k1 = BH(`finger5-1.${s}`), kd = sub(k1, k0), kl = dot(kd, kd);
    for (let i = 0; i < g.pos.length; i++) {
      const p = g.pos[i];
      const u2 = dot(sub(p, k0), kd) / kl, c = add(k0, mul(kd, clamp(u2, 0, 1)));
      const along = dot(sub(p, c), Fh), side = dot(sub(p, c), Nh);
      const ends = smoothstep(-0.25, 0, u2) * smoothstep(1.25, 1, u2), back = smoothstep(0.002, -0.006, side);
      off[i] += 0.0026 * Math.exp(-((along / 0.0045) ** 2)) * ends * back;
    }
  }
  g.pos = g.pos.map((p, i) => add(p, mul(n[i], off[i])));
  // Rolled gauntlet cuff
  {
    const cOpen = mean(open.map(i => g.pos[i])), pts = [], gws = [];
    open.forEach((i, k) => { const j = open[(k + 1) % open.length]; pts.push(g.pos[i], lerp(g.pos[i], g.pos[j], 0.5)); gws.push(g.gw[i], blendW(g.gw[i], g.gw[j], 0.5)); });
    const outs = pts.map(p => norm(perp(sub(p, cOpen), u)));
    rollTube('gloveRoll' + s, ZONE.GLOVE, pts.map((p, k) => sub(add(p, mul(outs[k], -0.0008)), mul(u, 0.0015))), outs, pts.map(() => u), gws, 0.0028, 6, 1);
  }
  gloveParts[s] = g;
}

// ================================================================= BALACLAVA
let chinY = Infinity;
for (const i of bodyVerts) if (Math.abs(P[i][0]) < 0.003 && P[i][2] < BT('jaw')[2] && P[i][1] < BH('head')[1] && P[i][1] > BH('neck01')[1]) chinY = Math.min(chinY, P[i][1]);
let neckBottom = Infinity; for (const i of neckLoop.L) neckBottom = Math.min(neckBottom, suit.pos[i][1]);
let balaclava, neckTop;
{
  const nearNeck = (p) => { const t = clamp((p[1] - NECK0[1]) / (BH('head')[1] - NECK0[1]), 0, 1), c = lerp(NECK0, BH('head'), t); return Math.hypot(p[0] - c[0], p[2] - c[2]) < 0.095; };
  const ok = (i) => P[i][1] <= chinY + 0.008 && P[i][1] >= neckBottom - 0.015 && nearNeck(P[i]);
  const b = partFromFaces('balaclava', ZONE.BALACLAVA, bodyFaces.filter(f => f.every(ok)), P, (i) => GW[i]);
  const nb = neighbours(b.pos.length, b.faces), comp = new Int32Array(b.pos.length).fill(-1); let nc = 0;
  for (let s = 0; s < b.pos.length; s++) { if (comp[s] >= 0) continue; const st = [s]; comp[s] = nc; while (st.length) { const x = st.pop(); for (const y of nb[x]) if (comp[y] < 0) { comp[y] = nc; st.push(y); } } nc++; }
  const size = new Array(nc).fill(0); comp.forEach(c => size[c]++);
  const big = size.indexOf(Math.max(...size));
  const keep = b.faces.filter(f => comp[f[0]] === big);
  parts.splice(parts.indexOf(b), 1);
  balaclava = partFromFaces('balaclava', ZONE.BALACLAVA, keep, b.pos, (i) => b.gw[i]);
  const loops = boundaryLoops(balaclava.faces).map(L => ({ L, c: mean(L.map(i => balaclava.pos[i])) }));
  const top = loops.reduce((a, c) => (c.c[1] > a.c[1] ? c : a));
  const neckAxis = norm(sub(BH('head'), NECK0));
  // Smooth the balaclava neck & eliminate any jaw/chin overhang so it flows cleanly straight up into the helmet base
  const bEdge = new Uint8Array(balaclava.pos.length);
  for (const Lp of loops) for (const i of Lp.L) bEdge[i] = 1;
  for (const i of top.L) {
    const p = balaclava.pos[i];
    const c = add(NECK0, mul(neckAxis, dot(sub([p[0], chinY, p[2]], NECK0), neckAxis)));
    const rx = p[0] - c[0], rz = p[2] - c[2], r = Math.hypot(rx, rz) || 1;
    // Clamp front chin lip radius to realistic neck radius (<= 6.4 cm) so no sharp triangular jaw pokes out under the chin bar
    const maxR = rz < 0 ? 0.064 : 0.072;
    const rr = Math.min(r, maxR);
    balaclava.pos[i] = [c[0] + rx / r * rr, chinY + 0.004, c[2] + rz / r * rr];
  }
  const bNb = neighbours(balaclava.pos.length, balaclava.faces);
  taubin(balaclava.pos, bNb, bEdge, 10);
  // Also circularly smooth the top loop itself and re-relax interior verts to match
  for (let it = 0; it < 6; it++) {
    const nxt = top.L.map((i, k) => lerp(balaclava.pos[i], lerp(balaclava.pos[top.L[(k + top.L.length - 1) % top.L.length]], balaclava.pos[top.L[(k + 1) % top.L.length]], 0.5), 0.5));
    top.L.forEach((i, k) => { balaclava.pos[i] = [nxt[k][0], chinY + 0.004, nxt[k][2]]; });
  }
  taubin(balaclava.pos, bNb, bEdge, 6);
  const n = vertexNormals(balaclava.pos, balaclava.faces);
  balaclava.pos = balaclava.pos.map((p, i) => add(p, mul(n[i], 0.0012)));
  neckTop = mean(top.L.map(i => balaclava.pos[i]));
  // Extend the knitted Nomex balaclava 5.5 cm upward into the helmet lining (weighted toward head bone)
  // so there is NEVER an open gap or faceted neck edge between the collar and the helmet rim!
  {
    const cTop = mean(top.L.map(i => balaclava.pos[i]));
    let ringPts = top.L.map(i => balaclava.pos[i].slice());
    const smoothRing = (pts, iters) => {
      let a = pts.map(p => p.slice());
      for (let it = 0; it < iters; it++) a = a.map((p, k) => lerp(p, lerp(a[(k + a.length - 1) % a.length], a[(k + 1) % a.length], 0.5), 0.5));
      return a;
    };
    const rings = [0.015, 0.034, 0.056].map((dy, ri) => {
      ringPts = smoothRing(ringPts, 4);
      const shrink = [0.97, 0.91, 0.82][ri];
      const hw = [0.40, 0.72, 1.0][ri];
      return top.L.map((i, k) => {
        const p = ringPts[k];
        return {
          p: [cTop[0] + (p[0] - cTop[0]) * shrink, cTop[1] + dy, cTop[2] + (p[2] - cTop[2]) * shrink],
          gw: blendW(balaclava.gw[i], onehot(G.head), hw),
        };
      });
    });
    extrude(balaclava, top.L, rings);
  }
}

// ================================================================= anchors & bones
const headVerts = bodyVerts.filter(i => GW[i] && GW[i][G.head] >= 0.5);
const hb = { lo: [Infinity, Infinity, Infinity], hi: [-Infinity, -Infinity, -Infinity] };
for (const i of headVerts) for (let k = 0; k < 3; k++) { hb.lo[k] = Math.min(hb.lo[k], P[i][k]); hb.hi[k] = Math.max(hb.hi[k], P[i][k]); }
let crown = P[bodyVerts[0]]; for (const i of bodyVerts) if (P[i][1] > crown[1]) crown = P[i];
const eye = mean([...new Set([...groupFaces('helper-l-eye'), ...groupFaces('helper-r-eye')].flat())].map(i => P[i]));
const palm = {};
for (const s of ['L', 'R']) {
  const { W, N } = HAND[s], knuckles = mean([2, 3, 4, 5].map(k => BH(`finger${k}-1.${s}`)));
  const p0 = lerp(W, knuckles, 0.55), g = gloveParts[s], grid = new TriGrid(g.pos, meshTris(g), 0.02);
  const hits = grid.segment(p0, add(p0, mul(N, 0.08)));
  palm[s] = { at: hits.length ? add(p0, mul(N, hits[0].t * 0.08)) : p0, n: N };
}
let chest;
{
  const s1 = BH('spine01'), n1 = BH('neck01'), y = s1[1] + 0.4 * (n1[1] - s1[1]), from = [0, y, s1[2]];
  const hits = suitGrid.segment(from, add(from, [0, 0, -0.3]));
  chest = hits.length ? add(from, [0, 0, -0.3 * hits[0].t]) : from;
}
const toeTip = {};
for (const s of ['L', 'R']) { let best = null; for (const p of footInfo[s].upper.pos) if (!best || p[2] < best[2]) best = p; toeTip[s] = best; }
const toeBase = (s) => mean([1, 2, 3, 4, 5].map(k => BH(`toe${k}-1.${s}`)));
const BONES = [
  ['hips', BH('spine05'), BH('spine04')],
  ['spine', BH('spine04'), BH('spine02')],
  ['chest', BH('spine02'), BH('spine01')],
  ['upperChest', BH('spine01'), BH('neck01')],
  ['neck', BH('neck01'), BH('head')],
  ['head', BH('head'), crown],
  ...['L', 'R'].map(s => ['clavicle' + s, BH(`clavicle.${s}`), BH(`upperarm01.${s}`)]),
  ...['L', 'R'].map(s => ['upperArm' + s, BH(`upperarm01.${s}`), BH(`lowerarm01.${s}`)]),
  ...['L', 'R'].map(s => ['forearm' + s, BH(`lowerarm01.${s}`), BH(`wrist.${s}`)]),
  ...['L', 'R'].map(s => ['hand' + s, BH(`wrist.${s}`), BH(`finger3-1.${s}`)]),
  ...['L', 'R'].map(s => ['thigh' + s, BH(`upperleg01.${s}`), BH(`lowerleg01.${s}`)]),
  ...['L', 'R'].map(s => ['shin' + s, BH(`lowerleg01.${s}`), BH(`foot.${s}`)]),
  ...['L', 'R'].map(s => ['foot' + s, BH(`foot.${s}`), toeBase(s)]),
  ...['L', 'R'].map(s => ['toe' + s, toeBase(s), toeTip[s]]),
];
BONES.forEach(([name], i) => { if (name !== GROUPS[i]) throw new Error('bone order'); });

// ---------------------------------------------------------------- ground & centre
let ground = Infinity; for (const s of ['L', 'R']) for (const p of footInfo[s].sole.pos) ground = Math.min(ground, p[1]);
const mid = lerp(footInfo.L.soleCentre, footInfo.R.soleCentre, 0.5);
const SHIFT = [-mid[0], -ground, -mid[2]];
const moved = (p) => add(p, SHIFT);
for (const part of parts) part.pos = part.pos.map(moved);
const r5 = (v) => Math.round(v * 1e5) / 1e5;
const v5 = (p) => p.map(r5);
const anchors = {
  headCentre: v5(moved(lerp(hb.lo, hb.hi, 0.5))),
  headSize: v5([hb.hi[0] - hb.lo[0], hb.hi[1] - chinY, hb.hi[2] - hb.lo[2]]),
  eye: v5(moved(eye)),
  neckTop: v5(moved(neckTop)),
  palmL: v5(moved(palm.L.at)), palmR: v5(moved(palm.R.at)),
  gripL: v5(palm.L.n), gripR: v5(palm.R.n),
  soleL: v5([footInfo.L.soleCentre[0] + SHIFT[0], 0, footInfo.L.soleCentre[2] + SHIFT[2]]),
  soleR: v5([footInfo.R.soleCentre[0] + SHIFT[0], 0, footInfo.R.soleCentre[2] + SHIFT[2]]),
  chest: v5(moved(chest)),
  collar: v5(moved(collarTop)),
  crown: v5(moved(crown)),
};
const bones = BONES.map(([name, h, t], i) => ({ name, parent: PARENTS[i], head: v5(moved(h)), tail: v5(moved(t)) }));
const soleOffset = r5(skinFloor + SHIFT[1]);

// ================================================================= assemble
const positions = [], normals = [], buildDelta = [], joints = [], weights = [], zones = [], fold = [], indices = [];
const perZone = Object.fromEntries(Object.keys(ZONE).map(k => [k, { vertices: 0, triangles: 0 }]));
const ZNAME = Object.fromEntries(Object.entries(ZONE).map(([k, v]) => [v, k]));
const FOLDS = [];
for (const s of ['L', 'R']) {
  FOLDS.push({ at: moved(BH('lowerarm01.' + s)), r: 0.055 }, { at: moved(BH('lowerleg01.' + s)), r: 0.065 },
    { at: moved(add(BH('upperarm01.' + s), [0, -0.045, 0])), r: 0.06 }, { at: moved(BH('wrist.' + s)), r: 0.035 },
    { at: moved(add(BH('foot.' + s), mul(footInfo[s].fwd, 0.035))), r: 0.04 },
    { a: moved(BH('upperleg01.' + s)), b: moved(crotch), r: 0.032, front: true });
}
FOLDS.push({ at: moved(BH('neck02')), r: 0.05 }, { waist: moved([0, beltY, 0])[1], r: 0.038 });
const foldAt = (p, gw) => {
  let f = 0;
  for (const F of FOLDS) {
    if (F.at) f = Math.max(f, Math.exp(-((len(sub(p, F.at)) / F.r) ** 2)));
    else if (F.a) {
      const d = sub(F.b, F.a), c = add(F.a, mul(d, clamp(dot(sub(p, F.a), d) / dot(d, d), 0, 1)));
      f = Math.max(f, Math.exp(-((len(sub(p, c)) / F.r) ** 2)) * smoothstep(0.01, -0.02, p[2] - c[2]));
    } else f = Math.max(f, Math.exp(-(((p[1] - F.waist) / F.r) ** 2)) * smoothstep(0.3, 0.7, torsoOf(gw)));
  }
  return f;
};
for (const part of parts) {
  if (!part.faces.length) continue;
  const key = new Map(), remap = [];
  const pos = [], gw = [], bm = [];
  part.pos.forEach((p, i) => {
    const k = p.map(x => Math.round(x * 1e6)).join(',');
    let j = key.get(k);
    if (j === undefined) { key.set(k, j = pos.length); pos.push(p); gw.push(part.gw[i]); bm.push(part.bm[i]); }
    remap.push(j);
  });
  let faces = part.faces.map(f => f.map(i => remap[i])).map(f => f.filter((v, k) => v !== f[(k + 1) % f.length])).filter(f => f.length >= 3);
  const used = new Set(faces.flat());
  const nrm = vertexNormals(pos, faces), nb = neighbours(pos.length, faces);
  let fr = pos.map((p, i) => foldAt(p, gw[i]));
  fr = smoothScalar(fr, nb, 3, 0.5);
  const base = positions.length / 3, local = new Int32Array(pos.length).fill(-1);
  let nv = 0;
  for (let i = 0; i < pos.length; i++) {
    if (!used.has(i)) continue;
    local[i] = base + nv++;
    positions.push(...pos[i]); normals.push(...nrm[i]); buildDelta.push(...bm[i]);
    const top = [...gw[i]].map((w, g) => [g, w]).sort((a, b) => b[1] - a[1]).slice(0, 4);
    const tot = top.reduce((s, [, w]) => s + w, 0);
    const q = top.map(([, w]) => Math.round(w / tot * 255));
    q[0] += 255 - q.reduce((a, b) => a + b, 0);
    top.forEach(([g], k) => { joints.push(q[k] > 0 ? g : 0); weights.push(q[k]); });
    zones.push(part.zone);
    fold.push(Math.round(clamp(fr[i] * ZONE_FOLD[part.zone], 0, 1) * 255));
  }
  const tris = triangulate(pos, faces);
  for (const t of tris) indices.push(local[t[0]], local[t[1]], local[t[2]]);
  perZone[ZNAME[part.zone]].vertices += nv; perZone[ZNAME[part.zone]].triangles += tris.length;
}
const nVerts = positions.length / 3, nTris = indices.length / 3;
for (const part of parts) { const bad = part.pos.filter(p => p.some(x => !Number.isFinite(x))).length; if (bad) throw new Error(`${part.name}: ${bad} non-finite verts`); }
console.log('parts', parts.map(p => `${p.name}:${p.pos.length}`).join(' '));
console.log(`vertices ${nVerts}, triangles ${nTris}`, JSON.stringify(perZone));

// ================================================================= encode
function encode() {
  const n = nVerts, bytes = [];
  const u32 = (v) => { const b = Buffer.alloc(4); b.writeUInt32LE(v); bytes.push(b); };
  const f32 = (v) => { const b = Buffer.alloc(4); b.writeFloatLE(v); bytes.push(b); };
  const lo = [0, 1, 2].map(k => { let m = Infinity; for (let i = 0; i < n; i++) m = Math.min(m, positions[i * 3 + k]); return m; });
  const ext = [0, 1, 2].map(k => { let m = -Infinity; for (let i = 0; i < n; i++) m = Math.max(m, positions[i * 3 + k]); return Math.max(1e-6, m - lo[k]); });
  u32(n); u32(indices.length); lo.forEach(f32); ext.forEach(f32);
  for (let k = 0; k < 3; k++) {
    const low = Buffer.alloc(n), high = Buffer.alloc(n); let prev = 0;
    for (let i = 0; i < n; i++) {
      const q = Math.round((positions[i * 3 + k] - lo[k]) / ext[k] * 65535);
      let d = (q - prev) & 65535; if (d >= 32768) d -= 65536;
      const z = d >= 0 ? d * 2 : -d * 2 - 1; low[i] = z & 255; high[i] = z >> 8; prev = q;
    }
    bytes.push(low, high);
  }
  const ou = Buffer.alloc(n), ov = Buffer.alloc(n);
  for (let i = 0; i < n; i++) {
    let x = normals[i * 3], y = normals[i * 3 + 1], z = normals[i * 3 + 2];
    const l1 = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1; x /= l1; y /= l1; z /= l1;
    if (z < 0) { const ox = (1 - Math.abs(y)) * (x >= 0 ? 1 : -1), oy = (1 - Math.abs(x)) * (y >= 0 ? 1 : -1); x = ox; y = oy; }
    ou[i] = Math.round((x * 0.5 + 0.5) * 255); ov[i] = Math.round((y * 0.5 + 0.5) * 255);
  }
  bytes.push(ou, ov);
  for (const arr of [joints, weights]) for (let k = 0; k < 4; k++) { const b = Buffer.alloc(n); for (let i = 0; i < n; i++) b[i] = arr[i * 4 + k]; bytes.push(b); }
  bytes.push(Buffer.from(zones), Buffer.from(fold));
  const iv = [];
  for (let i = 0; i < indices.length; i++) {
    const v = indices[i], d = v - (i ? indices[i - 1] : 0);
    let code = (d >= 0 ? d * 2 : -d * 2 - 1) + 5;
    for (let lag = 2; lag <= 6 && lag <= i; lag++) {
      if (indices[i - lag] === v) { code = lag - 2; break; }
    }
    while (code >= 128) { iv.push((code & 127) | 128); code = Math.floor(code / 128); }
    iv.push(code);
  }
  bytes.push(Buffer.from(iv));
  // Optional trailing block: MakeHuman CC0 build morph deltas (3 planes of int8 delta-coded, scaled by MORPH_MAX / 127)
  f32(MORPH_MAX);
  for (let k = 0; k < 3; k++) {
    const b = Buffer.alloc(n); let prevQ = 0;
    for (let i = 0; i < n; i++) {
      const q = clamp(Math.round(buildDelta[i * 3 + k] / MORPH_MAX * 127), -127, 127);
      const d = (q - prevQ) & 255; b[i] = d; prevQ = q;
    }
    bytes.push(b);
  }
  return deflateRawSync(Buffer.concat(bytes), { level: 9 });
}
const data = encode();
const meta = {
  source: 'MakeHuman hm08 base mesh, default rig, weights and male athletic CC0 morph targets (github.com/makehumancommunity/makehuman); FIA 8856-2018 suit, gloves and boots modelled by tools/import_driver.mjs',
  licence: 'CC0 1.0',
  author: 'MakeHuman Team',
  height: STATURE,
  soleOffset,
};
const lines = [
  '// Generated by tools/import_driver.mjs from MakeHuman CC0 base mesh, rig, weights & targets (MakeHuman Team). Do not edit.',
  '// Average WEC/F1 racing driver body in rest pose: metres, +Y up, facing -Z, +X = figure\'s right, feet on y = 0.',
  '// height: barefoot stature; soleOffset: height of the bare sole above ground inside the boots. Decoded by people/assets.js.',
  'const DRIVER_BODY = {',
  ...Object.entries(meta).map(([k, v]) => `  ${k}: ${JSON.stringify(v)},`),
  '  bones: [',
  ...bones.map(b => `    ${JSON.stringify(b).replace(/"(\w+)":/g, '$1: ')},`),
  '  ],',
  `  anchors: ${JSON.stringify(anchors).replace(/"(\w+)":/g, '$1: ')},`,
  `  counts: ${JSON.stringify({ vertices: nVerts, triangles: nTris, perZone }).replace(/"(\w+)":/g, '$1: ')},`,
  '  recentIndices: true,',
  `  asset: '${basename(assetFile)}',`,
  '};',
  'export { DRIVER_BODY };',
];
writeFileSync(assetFile, data);
writeFileSync(outFile, lines.join('\n') + '\n');
console.log(`wrote ${outFile} and ${assetFile} (${data.length} bytes)`);
console.log('anchors', JSON.stringify(anchors));
