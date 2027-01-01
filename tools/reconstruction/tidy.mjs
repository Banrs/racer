#!/usr/bin/env node
// Straightens the ground cover of a packed circuit (src/assets/<name>_circuit.bin). The aerial photographs give paving,
// turf and paint with edges that wobble by half a metre, and with islands where a shadow or a worn patch was taken for
// something else. People lay these surfaces along the road, so each edge is averaged along it, on the curve at its own
// distance from the centreline, and islands too small to have been built are given to what surrounds them. What still
// wavers is then drawn onto a fair curve (fair()): seen along the road, a waver of ten centimetres is a ragged edge.
//   node tools/reconstruction/tidy.mjs spa sarthe nordschleife nurburgring24h
// It runs once on what pack.py writes: a second run would round corners further.
import { readFileSync, writeFileSync } from 'node:fs';
import { inflateRawSync, deflateRawSync } from 'node:zlib';
import { circuitById } from '../../src/world/circuits/index.js';
import { prepareCircuit, coverGroup } from '../../src/world/track/surveyedroad.js';
import { getTrack } from '../../src/world/track/track.js';

const CELL = 0.5, PAGE = 32, NONE = 255;
const TURF = 0, GRAVEL = 1, PAVED = 2, MIXED = 10, KERB = 8;         // the field's labels; 3 to 9 are paints on paving
const ALONG = 3.2, FAR = 40;                               // how far an edge is averaged along the road (m, sigma); how far out that holds
const PAINT = 1.2;                                         // (a painted stripe may be no wider than a cell and drift from the road)
const SPREAD = 0.6;                                        // metres to an edge at which the stored distance is full (ground.js: .042 a step)
const BUILT = { [PAVED]: 220, [TURF]: 25 };                 // the least area of an island that was built (m2)
const PAINTED = 14;                                        // and of a painted patch
const FAIR = 6, STRAY = 0.2;                               // the fair curve: a line through the edge around each station (m, sigma), and
                                                           // how far from it the edge may stand and still count (m): a corner stays one

// Follows every edge of paving, turf, gravel and paint along the road, station by station, and moves the cover sideways so that each
// lies on a fair curve. Cells near an edge that moved get their label from where they were, and their distance from the curve.
function fair({ track, cells, nearest, px, pz, lab, dist, step, drawn, W, H, u0, v0 }) {
  const n = track.n, kept = (l) => l === MIXED || l === NONE, trust = (at) => dist[at] || (step[at] - 0.5) * SPREAD / 14.5;
  const mass = new Float32Array(256);
  const label = (x, z) => {
    const u = x / CELL + u0, v = z / CELL + v0, iu = Math.floor(u), iv = Math.floor(v), at = iu + W * iv;
    if (iu < 0 || iv < 0 || iu >= W - 1 || iv >= H - 1) return NONE;
    const four = [at, at + 1, at + W, at + W + 1], fu = u - iu, fv = v - iv, w = [(1 - fu) * (1 - fv), fu * (1 - fv), (1 - fu) * fv, fu * fv];
    let best = lab[at];
    for (const to of four) mass[lab[to]] = 0;
    four.forEach((to, k) => { mass[lab[to]] += w[k] * trust(to); });
    for (const to of four) if (mass[lab[to]] > mass[best]) best = lab[to];
    return best;
  };
  const edges = Array.from({ length: n }, (_, i) => {
    const on = (d) => label(track.px[i] + track.lx[i] * d, track.pz[i] + track.lz[i] * d), found = [];
    for (let d = -FAR, a = on(d); d < FAR; d += 0.125) {
      const b = on(d + 0.125);
      if (b !== a && !kept(a) && !kept(b)) {
        let lo = d, hi = d + 0.125;
        for (let k = 0; k < 4; k++) { const mid = (lo + hi) / 2; if (on(mid) === a) lo = mid; else hi = mid; }
        found.push({ was: (lo + hi) / 2, now: (lo + hi) / 2, a, b, next: null, last: null });
      }
      a = b;
    }
    return found;
  });
  // an edge goes on at the next station as the one between the same two surfaces that lies nearest to where it was heading
  for (let i = 0; i < n; i++) for (const e of edges[i]) {
    const to = e.was + (e.last ? Math.max(-track.ds, Math.min(track.ds, e.was - e.last.was)) : 0);
    let best = 0.3 + 0.3 * track.ds;
    for (const f of edges[(i + 1) % n]) { const d = Math.min(Math.abs(f.was - to), Math.abs(f.was - e.was)); if (f.a === e.a && f.b === e.b && !f.last && d < best) { best = d; e.next = f; } }
    if (e.next) e.next.last = e;
  }
  const reach = Math.ceil(2.5 * FAIR / track.ds), moved = [];
  for (const row of edges) for (const e of row) {
    const line = [[0, e.was]];
    for (let k = 1, f = e.next; f && k <= reach; k++, f = f.next) line.push([k * track.ds, f.was]);
    for (let k = 1, f = e.last; f && k <= reach; k++, f = f.last) line.push([-k * track.ds, f.was]);
    if (line.length * track.ds < FAIR) continue;
    let c = e.was, m = 0;
    for (let turn = 0; turn < 6; turn++) {
      let w0 = 0, w1 = 0, w2 = 0, y0 = 0, y1 = 0;
      const wide = turn ? STRAY : 3 * STRAY;                 // (first the general run of it, then without what strays)
      for (const [s, y] of line) { const w = Math.exp(-0.5 * ((s / FAIR) ** 2 + ((y - c - m * s) / wide) ** 2)); w0 += w; w1 += w * s; w2 += w * s * s; y0 += w * y; y1 += w * s * y; }
      const det = w0 * w2 - w1 * w1;
      if (det < 1e-6 * w0 * w0) break;
      c = (y0 * w2 - y1 * w1) / det; m = (w0 * y1 - w1 * y0) / det;
    }
    if (Math.abs(c - e.was) < 2 * STRAY) { e.now = c; e.lean = 1 / Math.hypot(1, m); moved.push(Math.abs(c - e.was)); }
  }
  for (const row of edges) for (let k = 1; k < row.length; k++) if (row[k].now < row[k - 1].now + 0.02) for (const e of [row[k - 1], row[k]]) e.now = e.was;
  // how far the cover moves at a distance d from the centreline: as the edges on either side do, less with the distance to them
  const FADE = 1.5, shift = (row, d) => {
    let sum = 0, all = 0, near = Infinity;
    for (const e of row) {
      const r = Math.abs(d - e.now);
      if (r > FADE) continue;
      const w = 1 / (r + 1e-3) ** 2; sum += w * (e.was - e.now); all += w; near = Math.min(near, r);
    }
    return all ? sum / all * Math.min(1, 2 - 2 * near / FADE) : 0;
  };
  const newLab = Uint8Array.from(lab), newDist = Float32Array.from(dist);
  cells.forEach((at, q) => {
    const i = nearest[q];
    if (i < 0 || drawn[at] || kept(lab[at])) return;
    // its place in the frames of the two stations it lies between: metres to the left, and along the road
    const x = px(at), z = pz(at), place = (k) => { const dx = x - track.px[k], dz = z - track.pz[k]; return [dx * track.lx[k] + dz * track.lz[k], dz * track.lx[k] - dx * track.lz[k]]; };
    const ways = track.lx[i] * (track.pz[(i + 1) % n] - track.pz[i]) - track.lz[i] * (track.px[(i + 1) % n] - track.px[i]) > 0 ? 1 : -1;
    const [lat, on] = place(i), j = (i + (on * ways > 0 ? 1 : n - 1)) % n, [latJ, onJ] = place(j), t = on * onJ < 0 ? on / (on - onJ) : 0;
    if (Math.abs(lat) >= FAR) return;
    const d = shift(edges[i], lat) * (1 - t) + shift(edges[j], latJ) * t;
    const l = label(x + track.lx[i] * d, z + track.lz[i] * d);
    if (kept(l)) return;
    let far = SPREAD;
    for (const e of edges[i]) if (e.a === l || e.b === l) {
      const f = [e.next, e.last].find((o) => o && edges[j].includes(o));
      if (!f) { if (Math.abs(lat - e.now) < SPREAD) return; continue; }        // (it ends here: left as it is)
      const r = (lat - e.now) * (1 - t) + (latJ - f.now) * t;
      if (Math.abs(r) * (e.lean ?? 1) < far) far = Math.abs(r) * (e.lean ?? 1);
    }
    if (far < SPREAD) { newLab[at] = l; newDist[at] = Math.max(0.01, far); }
  });
  lab.set(newLab); dist.set(newDist);
  moved.sort((a, b) => a - b);
  return `${(100 * (moved[moved.length >> 1] ?? 0)).toFixed(1)} cm, ${(100 * (moved[Math.floor(moved.length * 0.95)] ?? 0)).toFixed(1)} at the most wavering`;
}

for (const name of process.argv.slice(2)) {
  const def = circuitById(name);
  await prepareCircuit(def);
  const track = getTrack(name), { field, tiles, marks } = track.surveyRoad.data, pages = tiles.length / 2;
  let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
  for (let p = 0; p < pages; p++) { x0 = Math.min(x0, tiles[2 * p]); x1 = Math.max(x1, tiles[2 * p]); z0 = Math.min(z0, tiles[2 * p + 1]); z1 = Math.max(z1, tiles[2 * p + 1]); }
  // the pages as one raster of cells: label and distance step
  const W = (x1 - x0 + 1) * PAGE + 2, H = (z1 - z0 + 1) * PAGE + 2, tag = new Uint8Array(W * H).fill(NONE), step = new Uint8Array(W * H);
  const corner = (p) => (tiles[2 * p] - x0) * PAGE + W * (tiles[2 * p + 1] - z0) * PAGE;
  for (let p = 0; p < pages; p++) for (let r = 0; r < 34; r++) for (let c = 0; c < 34; c++) {
    const v = field[p * 1156 + r * 34 + c], at = corner(p) + r * W + c;
    tag[at] = v & 15; step[at] = v >> 4;
  }
  const cells = [];
  for (let at = 0; at < tag.length; at++) if (tag[at] !== NONE) cells.push(at);
  const px = (at) => (x0 * PAGE + at % W - 0.5) * CELL, pz = (at) => (z0 * PAGE + Math.floor(at / W) - 0.5) * CELL;

  // each cell's place by the road: the nearest station of the centreline and the distance left of it
  const n = track.n, bucket = new Map(), key = (a, b) => a * 65536 + b;
  for (let i = 0; i < n; i++) { const k = key(Math.floor(track.px[i] / 32) + 9000, Math.floor(track.pz[i] / 32) + 9000); if (!bucket.has(k)) bucket.set(k, []); bucket.get(k).push(i); }
  const near = (x, z) => {
    const a = Math.floor(x / 32) + 9000, b = Math.floor(z / 32) + 9000;
    let best = Infinity, at = -1;
    for (let u = -2; u <= 2; u++) for (let v = -2; v <= 2; v++) for (const i of bucket.get(key(a + u, b + v)) ?? []) {
      const d = (track.px[i] - x) ** 2 + (track.pz[i] - z) ** 2;
      if (d < best) { best = d; at = i; }
    }
    return at;
  };
  const nearest = Int32Array.from(cells, (at) => near(px(at), pz(at)));
  // One averaging, over `along` metres (sigma), of the edges between the labels map() makes (-1: takes no part): each cell's
  // label and its distance to the edge.
  const average = (along, map) => {
    const lab = new Uint8Array(tag.length).fill(NONE), lead = new Float32Array(tag.length), score = new Float32Array(16);
    const reach = Math.ceil(2.2 * along), weight = Array.from({ length: 2 * reach + 1 }, (_, k) => Math.exp(-0.5 * ((k - reach) / along) ** 2));
    const labels = Int8Array.from({ length: 16 }, (_, l) => map(l));
    const add = (to, w) => { const l = tag[to]; if (l !== NONE && labels[l] >= 0) score[labels[l]] += w * (step[to] - 0.5); };
    cells.forEach((at, q) => {
      const x = px(at), z = pz(at), i = nearest[q], dx = i < 0 ? 0 : x - track.px[i], dz = i < 0 ? 0 : z - track.pz[i];
      const lat = i < 0 ? Infinity : dx * track.lx[i] + dz * track.lz[i], on = i < 0 ? 0 : dx * -track.lz[i] + dz * track.lx[i];
      score.fill(0);
      weight.forEach((w, k) => {
        let u, v;
        if (Math.abs(lat) < FAR) {
          const j = (i + k - reach + n) % n;
          u = (track.px[j] + track.lx[j] * lat - track.lz[j] * on) / CELL + 0.5 - x0 * PAGE; v = (track.pz[j] + track.lz[j] * lat + track.lx[j] * on) / CELL + 0.5 - z0 * PAGE;
        } else {                                           // away from the road an edge has no direction: a disc
          const a = k * 2.4, r = 0.17 * along * Math.sqrt(k) / CELL;
          u = at % W + r * Math.cos(a); v = Math.floor(at / W) + r * Math.sin(a);
        }
        const iu = Math.floor(u), iv = Math.floor(v), fu = u - iu, fv = v - iv, to = iu + W * iv;
        if (iu < 0 || iv < 0 || iu >= W - 1 || iv >= H - 1) return;
        add(to, w * (1 - fu) * (1 - fv)); add(to + 1, w * fu * (1 - fv)); add(to + W, w * (1 - fu) * fv); add(to + W + 1, w * fu * fv);
      });
      let a = 0, b = -1;
      for (let l = 1; l < 16; l++) if (score[l] > score[a]) { b = a; a = l; } else if (b < 0 || score[l] > score[b]) b = l;
      lab[at] = score[a] > 0 ? a : tag[at]; lead[at] = score[a] - score[b];
    });
    // the lead over the runner-up as metres: divided by its slope across the edge
    const dist = new Float32Array(tag.length);
    for (const at of cells) {
      const s = (to) => (lab[to] === NONE ? lead[at] : lab[to] === lab[at] ? lead[to] : -lead[to]);
      const slope = Math.hypot(s(at + 1) - s(at - 1), s(at + W) - s(at - W)) / (2 * CELL);
      dist[at] = slope > 0 ? lead[at] / slope : SPREAD;
    }
    return { lab, dist };
  };
  // gives connected patches of one kind below its least area to the label that most of their outline touches
  const settle = ({ lab, dist }, least) => {
    const seen = new Uint8Array(tag.length);
    let gone = 0;
    for (const start of cells) {
      if (seen[start] || least[lab[start]] === undefined) continue;
      const kind = lab[start], patch = [start], round = new Map();
      seen[start] = 1;
      let open = false;
      for (let k = 0; k < patch.length; k++) for (const to of [patch[k] - 1, patch[k] + 1, patch[k] - W, patch[k] + W]) {
        const l = lab[to] ?? NONE;
        if (l === NONE) open = true;                       // (it goes on beyond the pages)
        else if (l !== kind) round.set(l, (round.get(l) ?? 0) + 1);
        else if (!seen[to]) { seen[to] = 1; patch.push(to); }
      }
      if (patch.length * CELL * CELL >= least[kind] || !round.size || (open && kind !== PAVED)) continue;
      const by = [...round].sort((a, b) => b[1] - a[1])[0][0];
      for (const at of patch) { lab[at] = by; dist[at] = SPREAD; }
      gone++;
    }
    return gone;
  };
  const isPaint = (l) => l > PAVED && l < MIXED;
  const ground = average(ALONG, (l) => (isPaint(l) ? PAVED : l === MIXED ? TURF : l === GRAVEL ? -1 : l));
  const islands = settle(ground, BUILT);
  const paint = average(PAINT, (l) => (isPaint(l) ? l : PAVED));
  const blots = settle(paint, Object.fromEntries([3, 4, 5, 6, 7, 8, 9].map((l) => [l, PAINTED])));

  // the paving under a flat painted kerb (a stroke of blocks among the markings) stays, however narrow it is
  const drawn = new Uint8Array(tag.length);
  for (let i = 0; i < marks.length; i += 12) {
    if (marks[i + 5] !== KERB) continue;
    const dx = marks[i + 2] - marks[i], dz = marks[i + 3] - marks[i + 1], len = Math.hypot(dx, dz), r = marks[i + 4] / 2 + 1;
    for (let a = 0; a <= len; a += CELL / 2) for (let u = -r; u <= r; u += CELL / 2) for (let v = -r; v <= r; v += CELL / 2) {
      const c = Math.round((marks[i] + dx * a / len + u) / CELL + 0.5) - x0 * PAGE, q = Math.round((marks[i + 1] + dz * a / len + v) / CELL + 0.5) - z0 * PAGE;
      if (c >= 0 && q >= 0 && c < W && q < H) drawn[c + q * W] = 1;
    }
  }
  let changed = 0;
  const lab = Uint8Array.from(tag), dist = new Float32Array(tag.length), around = [-1, 1, -W, W], diagonal = [-W - 1, -W + 1, W - 1, W + 1];
  for (const at of cells) {
    // the gravel beds were drawn from measured curves: they and what meets them stay as they are
    if (drawn[at] || [0, ...around, ...diagonal].some((o) => tag[at + o] === GRAVEL || tag[at + o] === MIXED)) continue;
    lab[at] = ground.lab[at]; dist[at] = Math.min(SPREAD, ground.dist[at], lab[at] === PAVED ? paint.dist[at] : SPREAD);
    if (lab[at] === PAVED) lab[at] = paint.lab[at];
    if (lab[at] !== tag[at]) changed++;
  }
  const shifted = fair({ track, cells, nearest, px, pz, lab, dist, step, drawn, W, H, u0: 0.5 - x0 * PAGE, v0: 0.5 - z0 * PAGE });
  const out = new Uint8Array(tag.length);
  for (const at of cells) {
    if (!dist[at]) { out[at] = tag[at] | step[at] << 4; continue; }
    // two cells on either side of an edge are half a metre apart, so their distances to it add up to that
    let d = dist[at];
    for (const o of around) if (lab[at + o] !== lab[at] && lab[at + o] !== NONE) d = Math.min(d, CELL * dist[at] / (dist[at] + (dist[at + o] || SPREAD)));
    out[at] = lab[at] | (1 + Math.min(14, Math.floor(14 * d / SPREAD))) << 4;
  }
  // back into the file: the page cores, then the overlap no neighbour holds (pack.py's Writer.finish)
  const cover = [], have = new Set(), id = (a, b) => a + ',' + b;
  for (let p = 0; p < pages; p++) have.add(id(tiles[2 * p], tiles[2 * p + 1]));
  const rows = (test, r0, r1, c0, c1) => { for (let p = 0; p < pages; p++) if (test(tiles[2 * p], tiles[2 * p + 1])) for (let r = r0; r < r1; r++) cover.push(out.subarray(corner(p) + r * W + c0, corner(p) + r * W + c1)); };
  // As in pack.py's encode_cores. Only the page cores are predicted.
  const core = Buffer.alloc(512 + pages*1024), cursor = new Uint32Array(128);
  const visit = append => {
    for (let p = 0; p < pages; p++) for (let r = 0; r < 32; r++) {
      const start = corner(p) + r*W;
      for (let j = 0; j < 32; j++) {
        const at = start+j, l = j ? out[at-1] : 240, u = r ? out[at-W] : 240;
        const k = coverGroup(l, u, j && r ? out[at-W-1] : 240, j < 31 && r ? out[at-W+1] : 240);
        if (append) core[cursor[k]++] = out[at] ^ (240 | (k & 2 ? u : l));
        else cursor[k]++;
      }
    }
  };
  visit(false);
  for (let i = 0, at = 512; i < 128; i++) {
    const n = cursor[i];
    core.writeUInt32LE(n, i*4); cursor[i] = at; at += n;
  }
  visit(true);
  cover.push(core);
  rows((a, b) => !have.has(id(a, b + 1)), 32, 34, 0, 32);
  rows((a, b) => !have.has(id(a + 1, b)), 0, 34, 32, 34);
  const file = new URL(`../../src/assets/${name}_circuit.bin`, import.meta.url), raw = inflateRawSync(readFileSync(file)), tail = Buffer.concat(cover);
  const packed = deflateRawSync(Buffer.concat([raw.subarray(0, raw.length - tail.length), tail]), { level: 9 });
  writeFileSync(file, packed);
  console.log(`${name}: ${changed} of ${cells.length} cells, ${islands} islands and ${blots} blots of paint gone, edges moved ${shifted}, ${(packed.length / 1048576).toFixed(3)} MiB`);
}
