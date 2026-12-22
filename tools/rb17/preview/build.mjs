#!/usr/bin/env node
// Builds the RB17 review page, one self-contained file, from the car as it is now.
//
//   node tools/rb17/preview/build.mjs [--out FILE] [--photos DIR] [--no-bake] [--dirs 640]
//
// The page orbits the car, moves its rig, marks defects, and lays the car over the studio photographs that have a
// calibrated camera (cameras.json). Photographs come from photos.py; without them the page leaves that part out.
// They belong to their publisher, so a page built with them stays on this computer.
//
// Packing: positions are 24-bit integers on one grid (about 0.3 micrometres, shared by all objects so coincident
// vertices stay coincident), normals are octahedral at 20 bits per axis. Both, and the indices, are stored as
// predicted differences split into byte planes, which gzip handles well; template.html holds the decoder.
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { registerHooks } from 'node:module';
import os from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { gzipSync } from 'node:zlib';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '..', '..', '..');
const REVIEW = join(ROOT, 'research_notes', 'rb17-review');
const FLOOR = { s0: -4.4, w0: -3.0, ds: 0.0125, ns: 704, nw: 480 };   // occlusion map of the ground, car frame

// ---------------------------------------------------------------------------------------------- the car
// Every vertex takes the name of the function that made it, so the page can say what was clicked. The generator
// does not need those names itself: they are added to its source as it loads.
const SECTIONS = ['body', 'forebody', 'greenhouse', 'wheels', 'suspension', 'cockpit', 'sidepod', 'rear'];
const HELPERS = new Set(['emitBox', 'emitPolarRings', 'addSeam', 'addStud', 'addLever', 'addAperture', 'addLaminatedPane']);
const PLAIN = new Set(['tub', 'dash', 'switchPanel', 'centre', 'overhead', 'footwell', 'sidePad', 'bayGuide', 'bayFasteners', 'vanes', 'winglet']);
const words = (name) => { const t = name.replace(/^(add|emit)(?=[A-Z])/, '').replace(/([a-z])([A-Z])/g, '$1 $2').toLowerCase(); return t[0].toUpperCase() + t.slice(1); };

function nameParts() {
  registerHooks({
    load(url, context, next) {
      const r = next(url, context);
      if (!url.includes('/cars/rb17/')) return r;
      let code = String(r.source);
      if (url.endsWith('/cad.js')) {
        code = code.replace('this.curPart = 0;', 'this.curPart = 0; this.labels = [[0, "Body"]]; this.label = "Body";')
          .replace('  mirrored(fn) {', `  named(name) { const was = this.label; this.label = name; this.labels.push([this.vertexCount, name]); return was; }
  mirrored(fn) {`)
          .replace('const offset = vEnd - vStart;', `const offset = vEnd - vStart, from = this.labels.findLast(([i]) => i <= vStart)[1];
    for (const [i, name] of [[vStart, from], ...this.labels.filter(([i]) => i > vStart && i < vEnd)]) this.labels.push([i + offset, name]);`)
          .replace('const out = {\n      positions,', 'const out = {\n      labels: this.labels,\n      positions,');
        if (code.split('labels').length < 8) throw new Error('cad.js has changed: the part names no longer fit it');
        return { ...r, source: code };
      }
      code = code.replace(/^function (\w+)\((mesh|body|bodyMesh)\b([^]*?)^\}/gm, (all, name, mesh) => {
        if (HELPERS.has(name) || !(/^(add|emit)[A-Z]/.test(name) || PLAIN.has(name))) return all;
        const open = all.indexOf('{\n'); if (open < 0) return all;
        return `${all.slice(0, open)}{ const was_ = ${mesh}.named(${JSON.stringify(words(name))}); try {${all.slice(open + 1, -1)}} finally { ${mesh}.named(was_); } }`;
      });
      if (url.endsWith('/body.js')) code = code.replace('const start = mesh.vertexCount, first = mesh.i.length;', '$& mesh.named(name);');
      return { ...r, source: code };
    },
  });
}

// MODEL [x = w, y = h, z = s] -> car frame [s, w, h], with an optional rigid placement applied first.
function toCar(src, place) {
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i += 3) {
    let x = src[i], y = src[i + 1], z = src[i + 2];
    if (place) {
      if (place.turn) { x = -x; z = -z; }
      x += place.offset[0]; y += place.offset[1]; z += place.offset[2];
    }
    out[i] = z; out[i + 1] = x; out[i + 2] = y;
  }
  return out;
}

async function buildCar() {
  nameParts();
  const at = (...p) => import(pathToFileURL(join(ROOT, 'src', 'world', 'cars', ...p)).href);
  const { buildRB17Car } = await at('rb17.js'), { PKG } = await at('rb17', 'package.js');
  const objects = [], rig = { frontRadius: PKG.tyreF.loadedH, lamps: null, wiper: null, articulations: [] };
  const push = (name, kind, mesh, extra = {}, place = null) => {
    if (!mesh?.indices.length) return;
    const labels = [];
    for (const [i, label] of mesh.labels.toSorted((a, b) => a[0] - b[0])) {
      if (labels.at(-1)?.[0] === i) labels.pop();
      if (labels.at(-1)?.[1] !== label) labels.push([i, label]);
    }
    objects.push({
      name, kind, vertices: mesh.zones.length, triangles: mesh.indices.length / 3, labels, ...extra,
      P: toCar(mesh.positions, place), N: toCar(mesh.normals, place && { turn: place.turn, offset: [0, 0, 0] }),
      I: mesh.indices, Z: mesh.zones, tags: !place && mesh.parts?.some(Boolean) ? mesh.parts : null,
      AO: new Uint8Array(mesh.zones.length).fill(255),
    });
  };
  for (const name of SECTIONS) {
    const car = await buildRB17Car({ sections: [name] });
    push(name, 'body', car.body);
    if (name === 'forebody') push('lamp_covers', 'optics', car.lampCovers);
    if (name === 'greenhouse') { push('canopy_glazing', 'glazing', car.glazing); rig.wiper = car.wiper; }
    if (name === 'cockpit') { rig.articulations = car.articulations; rig.lamps = car.anchors.headlights; }   // the only one that knows the steering column
    if (name !== 'wheels') continue;
    for (const [corner, mesh, side, half, tyre, s] of [
      ['FR', car.wheel, 1, PKG.halfTrackF, PKG.tyreF, PKG.sFront], ['FL', car.wheel, -1, PKG.halfTrackF, PKG.tyreF, PKG.sFront],
      ['RR', car.wheelRear, 1, PKG.halfTrackR, PKG.tyreR, PKG.sRear], ['RL', car.wheelRear, -1, PKG.halfTrackR, PKG.tyreR, PKG.sRear],
    ]) push(`wheel_${corner}`, 'wheel', mesh, { hub: [side * half, tyre.loadedH, s], camber: tyre.camber }, { turn: side < 0, offset: [side * half, tyre.loadedH, s] });
  }
  return { objects, rig };
}

// ---------------------------------------------------------------------------------------------- occlusion baking
// Every direction gets an orthographic depth map of the car; a point sees the sky along that direction when nothing
// in the map lies in front of it. Directions below the horizon reach the floor, which is itself shaded by the car.
function directions(n) {
  const out = [], g = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < n; i++) {
    const h = 1 - (2 * i + 1) / n, r = Math.sqrt(1 - h * h), a = i * g;
    out.push([r * Math.cos(a), r * Math.sin(a), h]);
  }
  return out;
}

const RES = 1536;
function depthMap(dir, occ, pos, centre, radius, map) {
  // basis: u, v across, d toward the light
  const [dx, dy, dz] = dir;
  const ax = Math.abs(dz) < 0.9 ? [0, 0, 1] : [1, 0, 0];
  let ux = ax[1] * dz - ax[2] * dy, uy = ax[2] * dx - ax[0] * dz, uz = ax[0] * dy - ax[1] * dx;
  const ul = Math.hypot(ux, uy, uz); ux /= ul; uy /= ul; uz /= ul;
  const vx = dy * uz - dz * uy, vy = dz * ux - dx * uz, vz = dx * uy - dy * ux;
  const k = RES / (2 * radius), [cx, cy, cz] = centre;
  const n = pos.length / 3, U = occ.U, V = occ.V, D = occ.D;
  for (let i = 0, j = 0; i < n; i++, j += 3) {
    const x = pos[j] - cx, y = pos[j + 1] - cy, z = pos[j + 2] - cz;
    U[i] = (x * ux + y * uy + z * uz + radius) * k;
    V[i] = (x * vx + y * vy + z * vz + radius) * k;
    D[i] = x * dx + y * dy + z * dz;
  }
  map.fill(-1e9);
  const ix = occ.indices;
  for (let t = 0; t < ix.length; t += 3) {
    const a = ix[t], b = ix[t + 1], c = ix[t + 2];
    const au = U[a], bu = U[b], cu = U[c];
    const u0 = Math.ceil(Math.min(au, bu, cu) - 0.5), u1 = Math.floor(Math.max(au, bu, cu) - 0.5);
    if (u1 < u0) continue;
    const av = V[a], bv = V[b], cv = V[c];
    const v0 = Math.ceil(Math.min(av, bv, cv) - 0.5), v1 = Math.floor(Math.max(av, bv, cv) - 0.5);
    if (v1 < v0) continue;
    const area = (bu - au) * (cv - av) - (cu - au) * (bv - av);
    if (Math.abs(area) < 1e-9) continue;
    const inv = 1 / area, ad = D[a], bd = D[b] - ad, cd = D[c] - ad;
    for (let y = v0; y <= v1; y++) {
      const py = y + 0.5 - av, row = y * RES;
      for (let x = u0; x <= u1; x++) {
        const px = x + 0.5 - au;
        const s = (px * (cv - av) - (cu - au) * py) * inv; if (s < 0) continue;
        const r = ((bu - au) * py - px * (bv - av)) * inv; if (r < 0 || s + r > 1) continue;
        const d = ad + s * bd + r * cd, q = row + x;
        if (d > map[q]) map[q] = d;
      }
    }
  }
  return { ux, uy, uz, vx, vy, vz, k };
}

function visible(map, f, centre, radius, dir, x, y, z, bias) {
  x -= centre[0]; y -= centre[1]; z -= centre[2];
  const u = (x * f.ux + y * f.uy + z * f.uz + radius) * f.k - 0.5, v = (x * f.vx + y * f.vy + z * f.vz + radius) * f.k - 0.5;
  const iu = Math.floor(u), iv = Math.floor(v);
  if (iu < 0 || iv < 0 || iu >= RES - 1 || iv >= RES - 1) return 1;
  const d = x * dir[0] + y * dir[1] + z * dir[2] + bias, q = iv * RES + iu, fu = u - iu, fv = v - iv;
  return (map[q] <= d ? (1 - fu) * (1 - fv) : 0) + (map[q + 1] <= d ? fu * (1 - fv) : 0)
    + (map[q + RES] <= d ? (1 - fu) * fv : 0) + (map[q + RES + 1] <= d ? fu * fv : 0);
}

function bakeWorker() {
  const { pos, nrm, occIndices, dirs, centre, radius, floor, floorAO, mode } = workerData;
  const n = pos.length / 3, map = new Float32Array(RES * RES);
  const occ = { indices: occIndices, U: new Float32Array(n), V: new Float32Array(n), D: new Float32Array(n) };
  const sum = new Float32Array(n), wt = new Float32Array(n);
  const nf = mode === 'up' ? floor.ns * floor.nw : 0, fsum = new Float32Array(nf); let fwt = 0;
  const texel = 2 * radius / RES;
  for (const dir of dirs) {
    const f = depthMap(dir, occ, pos, centre, radius, map);
    for (let i = 0, j = 0; i < n; i++, j += 3) {
      const nx = nrm[j], ny = nrm[j + 1], nz = nrm[j + 2];
      const c = nx * dir[0] + ny * dir[1] + nz * dir[2];
      if (c <= 0.02) continue;
      const off = 0.002 + 1.6 * texel * Math.sqrt(1 - c * c);
      const x = pos[j] + nx * off, y = pos[j + 1] + ny * off, z = pos[j + 2] + nz * off;
      let vis = visible(map, f, centre, radius, dir, x, y, z, texel * 0.5);
      if (vis > 0 && dir[2] < 0 && floorAO && z > 0) {
        const t = -z / dir[2];
        const a = Math.round((x + dir[0] * t - floor.s0) / floor.ds), b = Math.round((y + dir[1] * t - floor.w0) / floor.ds);
        if (a >= 0 && b >= 0 && a < floor.ns && b < floor.nw) vis *= floorAO[b * floor.ns + a];
      }
      sum[i] += vis * c; wt[i] += c;
    }
    if (nf) {
      const c = dir[2]; fwt += c;
      for (let b = 0, q = 0; b < floor.nw; b++) for (let a = 0; a < floor.ns; a++, q++)
        fsum[q] += c * visible(map, f, centre, radius, dir, floor.s0 + a * floor.ds, floor.w0 + b * floor.ds, 0.0015, 0.002);
    }
  }
  parentPort.postMessage({ sum, wt, fsum, fwt }, [sum.buffer, wt.buffer, fsum.buffer]);
}

async function runBake(shared, dirs, mode, floorAO) {
  const count = Math.max(1, Math.min(os.cpus().length - 2, dirs.length));
  const parts = await Promise.all(Array.from({ length: count }, (_, k) => new Promise((done, fail) => {
    const w = new Worker(fileURLToPath(import.meta.url), { workerData: { ...shared, mode, floorAO, dirs: dirs.filter((_, i) => i % count === k) } });
    w.on('message', done); w.on('error', fail);
  })));
  const total = parts[0];
  for (const p of parts.slice(1)) {
    for (let i = 0; i < total.sum.length; i++) { total.sum[i] += p.sum[i]; total.wt[i] += p.wt[i]; }
    for (let i = 0; i < total.fsum.length; i++) total.fsum[i] += p.fsum[i];
    total.fwt += p.fwt;
  }
  return total;
}

function bounds(P) {
  const lo = [9, 9, 9], hi = [-9, -9, -9];
  for (let i = 0; i < P.length; i++) { const k = i % 3; if (P[i] < lo[k]) lo[k] = P[i]; if (P[i] > hi[k]) hi[k] = P[i]; }
  return { lo, hi };
}

async function bake(objects, nDirs) {
  const sharedF = (n) => new Float32Array(new SharedArrayBuffer(n * 4));
  const nv = objects.reduce((a, o) => a + o.vertices, 0);
  const pos = sharedF(nv * 3), nrm = sharedF(nv * 3), idx = [];
  let base = 0;
  for (const o of objects) {
    pos.set(o.P, base * 3); nrm.set(o.N, base * 3); o.base = base;
    if (o.kind !== 'glazing' && o.kind !== 'optics') for (const k of o.I) idx.push(k + base);
    base += o.vertices;
  }
  const occIndices = new Uint32Array(new SharedArrayBuffer(idx.length * 4)); occIndices.set(idx);
  const { lo, hi } = bounds(pos);
  const centre = lo.map((v, k) => (v + hi[k]) / 2), radius = Math.hypot(...lo.map((v, k) => (hi[k] - v) / 2)) * 1.01;
  const shared = { pos, nrm, occIndices, centre, radius, floor: FLOOR };
  const all = directions(nDirs), up = all.filter((d) => d[2] > 0.01), down = all.filter((d) => d[2] < -0.01);
  const A = await runBake(shared, up, 'up', null);
  const floorAO = new Float32Array(new SharedArrayBuffer(A.fsum.length * 4));
  for (let i = 0; i < floorAO.length; i++) floorAO[i] = A.fsum[i] / A.fwt;
  const B = await runBake(shared, down, 'down', floorAO);
  for (const o of objects) for (let i = 0; i < o.vertices; i++) {
    const q = o.base + i, w = A.wt[q] + B.wt[q];
    o.AO[i] = w > 0 ? Math.round(255 * (A.sum[q] + B.sum[q]) / w) : 255;
  }
  return Uint8Array.from(floorAO, (v) => Math.round(v * 255));
}

// ------------------------------------------------------------------------------------------------------- packing
// dim interleaved channels of 24-bit values -> predicted differences (order 1 or 2, modulo 2^24, zigzag), byte planes.
function encode(X, dim, order) {
  const n = X.length / dim, out = new Uint8Array(X.length * 3);
  for (let k = 0; k < dim; k++) for (let i = 0; i < n; i++) {
    const x = i * dim + k;
    const p = i === 0 ? 0 : order === 2 && i > 1 ? 2 * X[x - dim] - X[x - 2 * dim] : X[x - dim];
    let r = (X[x] - p) & 0xffffff; if (r & 0x800000) r -= 0x1000000;
    const z = ((r << 1) ^ (r >> 31)) >>> 0, q = k * n + i;
    out[q] = z & 255; out[X.length + q] = (z >>> 8) & 255; out[2 * X.length + q] = (z >>> 16) & 255;
  }
  return out;
}
function best(X, dim) {
  const a = encode(X, dim, 1), b = encode(X, dim, 2);
  return gzipSync(a, { level: 6 }).length <= gzipSync(b, { level: 6 }).length ? { order: 1, bytes: a } : { order: 2, bytes: b };
}
function delta8(X) { const out = new Uint8Array(X.length); for (let i = 0; i < X.length; i++) out[i] = X[i] - (i ? X[i - 1] : 0); return out; }

const OCT = 2 ** 20 - 1;
function octahedral(N) {
  const n = N.length / 3, out = new Int32Array(n * 2);
  for (let i = 0; i < n; i++) {
    let x = N[i * 3], y = N[i * 3 + 1]; const z = N[i * 3 + 2], l = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1;
    x /= l; y /= l;
    if (z < 0) { const t = x; x = (1 - Math.abs(y)) * (t >= 0 ? 1 : -1); y = (1 - Math.abs(t)) * (y >= 0 ? 1 : -1); }
    out[i * 2] = Math.round((x * 0.5 + 0.5) * OCT); out[i * 2 + 1] = Math.round((y * 0.5 + 0.5) * OCT);
  }
  return out;
}

// Triangles sorted by the zone of their first vertex, one group per zone.
function grouped(o) {
  const by = new Map();
  for (let t = 0; t < o.I.length; t += 3) { const z = o.Z[o.I[t]]; if (!by.has(z)) by.set(z, []); by.get(z).push(t); }
  const idx = new Int32Array(o.I.length), groups = []; let at = 0;
  for (const z of [...by.keys()].sort((a, b) => a - b)) {
    const list = by.get(z); groups.push([z, at, list.length * 3]);
    for (const t of list) { idx[at++] = o.I[t]; idx[at++] = o.I[t + 1]; idx[at++] = o.I[t + 2]; }
  }
  return { idx, groups };
}

function git(...a) { try { return execFileSync('git', a, { cwd: ROOT, encoding: 'utf8' }).trim(); } catch { return ''; } }

async function main() {
  const argv = process.argv.slice(2), flag = (f) => argv.includes(f), value = (f, d) => (flag(f) ? argv[argv.indexOf(f) + 1] : d);
  const outFile = resolve(value('--out', join(REVIEW, 'rb17-review.html'))), photoDir = resolve(value('--photos', join(REVIEW, 'photos')));
  const { objects, rig } = await buildCar();
  for (const o of objects) for (let i = 0; i < o.P.length; i++) if (!Number.isFinite(o.P[i]) || !Number.isFinite(o.N[i])) throw new Error(`${o.name}: vertex ${i / 3 | 0} is not finite`);

  let floorAO = new Uint8Array(FLOOR.ns * FLOOR.nw).fill(255);
  if (!flag('--no-bake')) { const t = performance.now(); floorAO = await bake(objects, +value('--dirs', 640)); console.log(`occlusion baked in ${((performance.now() - t) / 1000).toFixed(1)} s`); }

  // one 24-bit grid for the whole car
  const box = objects.map((o) => bounds(o.P)), lo = [0, 1, 2].map((k) => Math.min(...box.map((b) => b.lo[k])));
  const step = Math.max(...lo.map((v, k) => Math.max(...box.map((b) => b.hi[k])) - v)) / (2 ** 24 - 1);
  const chunks = [], meta = []; let off = 0;
  const add = (bytes) => { const at = off; chunks.push(bytes); off += bytes.length; return at; };
  for (const o of objects) {
    const rec = { name: o.name, kind: o.kind, labels: o.labels, v: o.vertices, t: o.triangles };
    if (o.tags) rec.tags = add(delta8(o.tags));
    if (o.hub) Object.assign(rec, { hub: o.hub, camber: o.camber });
    // A left wheel is its right one turned half way about the vertical.
    const pair = o.name.endsWith('L') && o.hub && objects.find((x) => x.name === `${o.name.slice(0, -1)}R`);
    if (pair) rec.copy = { of: pair.name, turn: -1, t: [2 * o.hub[2], 0, 0] };
    else {
      const Q = Int32Array.from(o.P, (v, i) => Math.round((v - lo[i % 3]) / step));
      const p = best(Q, 3), n = best(octahedral(o.N), 2), { idx, groups } = grouped(o), i = best(idx, 3);
      Object.assign(rec, { p: [add(p.bytes), p.order], n: [add(n.bytes), n.order], i: [add(i.bytes), i.order], groups });
    }
    rec.ao = add(delta8(o.AO));
    meta.push(rec);
  }
  const floorAt = add(delta8(floorAO));
  const triangles = objects.reduce((a, o) => a + o.triangles, 0);
  const cameras = JSON.parse(readFileSync(join(HERE, 'cameras.json'), 'utf8'));
  const photos = cameras.filter((c) => existsSync(join(photoDir, `${c.id}.webp`)));
  const data = (name) => readFileSync(join(photoDir, name)).toString('base64');
  const info = {
    rig, origin: lo, step, size: off, triangles, vertices: objects.reduce((a, o) => a + o.vertices, 0), objects: meta, floor: { ...FLOOR, at: floorAt },
    photos: photos.map((c) => ({ ...c, thumb: data(`${c.id}.thumb.webp`) })),
    built: new Date().toISOString().slice(0, 16) + 'Z', rev: git('rev-parse', '--short', 'HEAD') + (git('status', '--porcelain', '--', 'src/world/cars') ? '+' : ''),
  };
  const three = join(ROOT, 'node_modules', 'three'), text = (...p) => readFileSync(join(...p), 'utf8');
  const lib = [text(three, 'build', 'three.core.min.js'), text(three, 'build', 'three.module.min.js'), text(three, 'examples', 'jsm', 'controls', 'OrbitControls.js')];
  const fill = {
    __META__: JSON.stringify(info),
    __GEO__: gzipSync(Buffer.concat(chunks), { level: 9 }).toString('base64'),
    __LIB__: gzipSync(JSON.stringify(lib), { level: 9 }).toString('base64'),
    __PHOTOS__: photos.map((c) => `<script type="text/plain" id="photo-${c.id}">${data(`${c.id}.webp`)}</script>`).join('\n'),
    __MOTION__: text(HERE, 'motion.js').replace(/^export \{.*$/m, ''),
  };
  const page = text(HERE, 'template.html').replace(/__(META|GEO|LIB|PHOTOS|MOTION)__/g, (k) => { const v = fill[k]; if (v === undefined) throw new Error(`template.html uses ${k} twice`); delete fill[k]; return v; });
  if (Object.keys(fill).length) throw new Error(`template.html lacks ${Object.keys(fill)}`);
  writeFileSync(outFile, page);
  console.log(`${triangles.toLocaleString('en')} triangles, ${photos.length} photographs, ${(Buffer.byteLength(page) / 1e6).toFixed(1)} MB -> ${outFile}`);
}

if (isMainThread) await main(); else bakeWorker();
