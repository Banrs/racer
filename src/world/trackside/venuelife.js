// What stands on the paved ground of the venues (terrain/grounds.js): cars in the car parks, hospitality in the paddock.
import { SM } from '../../render/static.js';
import { UP, DOWN, hash, lin, pt } from '../geom.js';
import { TEAMS } from '../../game/teams.js';
import { SIGNS } from './signs.js';
import { blocked } from '../terrain/terraingen.js';

const GRAPHITE = [0.03, 0.033, 0.038], PEARL = [0.74, 0.745, 0.75];
// what people drive: colour and how often
const PAINTS = [[[0.68, 0.69, 0.7], 26], [[0.36, 0.37, 0.39], 18], [[0.085, 0.09, 0.1], 21], [[0.014, 0.015, 0.018], 19], [lin('#1c3f6e'), 8], [lin('#8e1a1c'), 5], [lin('#39584a'), 3]];
const paint = (r) => { let t = r * 100; for (const [c, w] of PAINTS) if ((t -= w) < 0) return c; return PAINTS[0][0]; };
// Where the cars in the car parks stand (parkedcars.js draws them): the open paved areas beyond the barriers, each lot in
// double rows along its own longer side.
function carParks(track, sampler) {
  const T = sampler.cpu, cell = 5, near = track.def.venue.parking || 150, size = Math.round(T.size / cell), at = (i) => (i + 0.5) * cell;
  const depth = new Uint8Array(size * size), info = {}, road = track.surveyRoad, hit = {};
  const X = (i) => T.origin[0] + at(i), Z = (j) => T.origin[1] + at(j);
  for (let j = 1; j < size - 1; j++) for (let i = 1; i < size - 1; i++) {
    if (sampler.paved(X(i), Z(j)) < 0.9 || sampler.paved(X(i), Z(j), true) > 0.5) continue;
    const q = sampler.info(X(i), Z(j), info);
    if (!q || q.beyond < 9 || q.beyond > near || q.hard > 1) continue;
    if (road && road.road(X(i), Z(j), hit)) continue;
    depth[j * size + i] = 1;
  }
  // Seed each lot at least three cells inside the paving. Include its
  // second ring and mark cells as we visit them, all in the same map.
  for (let d = 2; d <= 3; d++) for (let q = size; q < depth.length - size; q++) {
    if (depth[q] === d - 1 && Math.min(depth[q - 1], depth[q + 1], depth[q - size], depth[q + size]) >= d - 1) depth[q] = d;
  }
  const lots = [], places = [], home = track.toWorld(0, 0), neighbours = [1, -1, size, -size];
  for (let s = 0; s < depth.length; s++) {
    if (depth[s] < 3) continue;
    const lot = [s]; depth[s] = 0;
    for (let k = 0; k < lot.length; k++) for (const d of neighbours) {
      const q = lot[k] + d;
      if (depth[q] >= 2) { depth[q] = 0; lot.push(q); }
    }
    if (lot.length < 24) continue;
    let mx = 0, mz = 0;
    for (const q of lot) { mx += X(q % size); mz += Z((q / size) | 0); }
    mx /= lot.length; mz /= lot.length;
    lots.push({ s, lot, mx, mz, far: Math.hypot(mx - home[0], mz - home[2]) });
  }
  // the lots by the start and finish fill first; no single one takes them all
  lots.sort((a, b) => a.far - b.far);
  for (const { s, lot, mx, mz } of lots) {
    if (places.length >= 2600) break;
    // the lot's own axis
    let xx = 0, xz = 0, zz = 0, here = 0;
    for (const q of lot) { const x = X(q % size) - mx, z = Z((q / size) | 0) - mz; xx += x * x; xz += x * z; zz += z * z; }
    const w = 0.5 * Math.atan2(2 * xz, xx - zz), ux = Math.cos(w), uz = Math.sin(w), id = hash(s * 0.013), full = 0.45 + 0.45 * id;
    // Signed 16-bit bay, signed 15-bit aisle, one bit for the side.
    const bays = new Set();
    for (const q of lot) {
      // the bays whose middles lie in this cell: rows 5 m deep on both sides of an aisle of 6, a bay each 2.6 m
      const x = X(q % size) - mx, z = Z((q / size) | 0) - mz, u = x * ux + z * uz, v = z * ux - x * uz;
      for (let r = Math.floor((v - 4) / 16); r <= Math.ceil((v + 4) / 16); r++) for (const sg of [-1, 1]) {
        const vv = r * 16 + sg * 5.5; if (Math.abs(vv - v) > 3.6) continue;
        for (let b = Math.ceil((u - 3.6) / 2.6); b * 2.6 <= u + 3.6; b++) bays.add((b << 16) | ((r & 0x7fff) << 1) | +(sg > 0));
      }
    }
    for (const key of bays) {
      if (here >= 420 || places.length >= 2600) break;
      const b = key >> 16, r = (key << 16) >> 17, sg = key & 1 ? 1 : -1;
      const seed = b * 12.9 + r * 78.2 + sg * 3.1 + id * 91;
      // (people fill a car park from one side, and leave gaps)
      if (hash(seed) > full * (0.75 + 0.5 * hash(Math.floor(b / 9) * 5.3 + r * 7.7 + id))) continue;
      const u = b * 2.6 + 0.24 * (hash(seed + 1) - 0.5), v = r * 16 + sg * (5.5 + 0.5 * (hash(seed + 2) - 0.5)), x = mx + u * ux - v * uz, z = mz + u * uz + v * ux;
      const flip = hash(seed + 3) < 0.3 ? -sg : sg, yaw = 0.05 * (hash(seed + 4) - 0.5), tx = flip * (-uz * Math.cos(yaw) - ux * Math.sin(yaw)), tz = flip * (ux * Math.cos(yaw) - uz * Math.sin(yaw));
      const inside = (p, l) => sampler.paved(x + tx * p + tz * l, z + tz * p - tx * l) > 0.8;
      if (!inside(2.6, 1) || !inside(-2.6, 1) || !inside(2.6, -1) || !inside(-2.6, -1) || blocked(x, z, 4)) continue;
      const f = sampler.height(x + tx * 2, z + tz * 2), t = sampler.height(x - tx * 2, z - tz * 2), l0 = sampler.height(x + tz, z - tx), l1 = sampler.height(x - tz, z + tx);
      if (Math.abs(f - t) > 0.32 || Math.abs(l0 - l1) > 0.14) continue;
      places.push({ x, y: (f + t) / 2 + 0.015, z, tx, tz, slope: (f - t) / 4, type: hash(seed + 5), colour: paint(hash(seed + 0.37)) });
      here++;
    }
  }
  return places;
}

// A team's hospitality in the paddock, W wide from a0 and D deep from l0, its front toward the garages (-l): two glazed
// floors held in one folded pearl frame that leans forward over the entrance, a terrace on top.
function hospitality(B, glass, F, a0, l0, W, D, id) {
  const team = lin(TEAMS[id].primary).map((v) => 0.72 * v + 0.015), a1 = a0 + W, l1 = l0 + D, H = 6.7, front = [-F.lx, 0, -F.lz], back = [F.lx, 0, F.lz];
  const face = [[l0 + 0.9, 0], [l0 + 0.55, 3.3], [l0 - 0.55, H], [l0 - 0.5, H + 0.45]], inner = [[l0 + 1.3, 0], [l0 + 1.2, 3.3], [l0 + 0.9, H]];
  for (const [a, sg] of [[a0, -1], [a1, 1]]) {
    const n = [sg * F.tx, 0, sg * F.tz], i = a - sg * 0.42;
    // the frame's legs, seen from the front, and the flanks
    for (let k = 0; k < 2; k++) {
      B.strip(F, a, i, ...face[k], ...face[k + 1], SM.PAINT, PEARL, front);
      B.quad(pt(F, i, ...face[k]), pt(F, i, ...inner[k]), pt(F, i, ...inner[k + 1]), pt(F, i, ...face[k + 1]), SM.PAINT, team, [-n[0], 0, -n[2]]);
      B.quad(pt(F, a, ...face[k]), pt(F, a, l1, face[k][1]), pt(F, a, l1, face[k + 1][1]), pt(F, a, ...face[k + 1]), SM.PAINT, PEARL, n);
    }
    B.quad(pt(F, a, ...face[2]), pt(F, a, l1, H), pt(F, a, l1, H + 0.45), pt(F, a, ...face[3]), SM.PAINT, PEARL, n);
    B.panel(F, a + sg * 0.01, l0 + 3, l1 - 1, 1, 2.7, SM.CURTAIN, [0.3, 0.17, 0], n);
    glass.panel(F, a, l0 - 0.3, l1, H + 0.45, H + 1.4, SM.PANE, [1, 1, 1], n);
  }
  const c0 = a0 + 0.42, c1 = a1 - 0.42;
  B.strip(F, c0, c1, ...inner[0], ...inner[1], SM.CURTAIN, [0.5, 0.33, 0], front);
  B.strip(F, c0, c1, ...inner[1], ...inner[2], SM.CURTAIN, [0.34, 0.34, 0], front);
  B.strip(F, a0, a1, ...face[2], ...face[3], SM.PAINT, PEARL, front);
  B.strip(F, c0, c1, ...face[2], ...inner[2], SM.PAINT, PEARL, DOWN);
  B.strip(F, a0, a1, ...face[3], l1, H + 0.45, SM.DECK, PEARL, UP);
  B.strip(F, a0, a1, l1, 0, l1, H + 0.45, SM.CLAD, PEARL, back);
  // the floor between the storeys, the canopy over the door
  B.box(F, c0, c1, l0 + 0.62, l0 + 1.3, 3.16, 3.44, SM.PAINT, team, '');
  B.box(F, (a0 + a1) / 2 - 2.2, (a0 + a1) / 2 + 2.2, l0 - 1.3, l0 + 1.2, 2.7, 2.82, SM.PAINT, GRAPHITE, '');
  B.sign(pt(F, (a0 + a1) / 2, l0 - 0.56, H + 0.22), [-F.tx, 0, -F.tz], 3.6, 0.42, SIGNS.team(id), [1, 1, 1], SM.SIGN, front);
  glass.strip(F, a0, a1, l0 - 0.42, H + 0.45, l0 - 0.42, H + 1.4, SM.PANE, [1, 1, 1], front);
  B.box(F, a0 + 2, a1 - 2, l1 - 3.4, l1 - 0.8, H + 0.45, H + 2.7, SM.PAINT, GRAPHITE, '');       // the stairs' head and plant
}

export { carParks, hospitality };
