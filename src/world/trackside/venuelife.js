// What stands on the paved ground of the venues (terrain/grounds.js): cars in the car parks, hospitality in the paddock.
import { SM } from '../../render/static.js';
import { UP, DOWN, hash, lin, pt, GeomBuilder } from '../geom.js';
import { TEAMS } from '../../game/teams.js';
import { SIGNS } from './signs.js';
import { blocked } from '../terrain/terraingen.js';

const GRAPHITE = [0.03, 0.033, 0.038], PEARL = [0.74, 0.745, 0.75], TYRE = [0.012, 0.012, 0.013];
// what people drive: colour and how often
const PAINTS = [[[0.68, 0.69, 0.7], 26], [[0.36, 0.37, 0.39], 18], [[0.085, 0.09, 0.1], 21], [[0.014, 0.015, 0.018], 19], [lin('#1c3f6e'), 8], [lin('#8e1a1c'), 5], [lin('#39584a'), 3]];
const paint = (r) => { let t = r * 100; for (const [c, w] of PAINTS) if ((t -= w) < 0) return c; return PAINTS[0][0]; };
// Parked cars: length, width, roof; the cabin from (share of the length from the nose) at the belt line, and on the roof.
const CARS = [
  { L: 4.3, W: 1.8, belt: 0.9, roof: 1.46, cabin: [0.27, 0.985], top: [0.45, 0.9] },    // hatchback
  { L: 4.75, W: 1.86, belt: 0.92, roof: 1.43, cabin: [0.28, 0.9], top: [0.45, 0.72] },  // saloon
  { L: 4.7, W: 1.92, belt: 1.06, roof: 1.68, cabin: [0.27, 0.985], top: [0.42, 0.91] }, // SUV
  { L: 5.3, W: 1.98, belt: 1.12, roof: 1.98, cabin: [0.14, 0.99], top: [0.28, 0.965] }, // van
];

// One parked car in frame F, nose toward +a, its middle at the origin: a body waisted at the sill, glass drawn in to the
// roof, four wheels. Some 130 triangles: it is seen from the track over a barrier.
function parkedCar(B, F, seed) {
  const C = CARS[[0, 0, 0, 1, 1, 2, 2, 2, 2, 3][Math.floor(hash(seed) * 10)]], col = paint(hash(seed + 0.37)), { L, W } = C;
  // a ring in plan with rounded corners, x from the tail; w: half width, r: how far the corners are drawn in
  const plan = (x0, x1, w, r0, r1, h) => [[x0, w - r0], [x0 + r0 * 0.4, w - r0 * 0.25], [x0 + r0 * 1.6, w], [x1 - r1 * 1.6, w], [x1 - r1 * 0.5, w - r1 * 0.3], [x1, w - r1]]
    .flatMap((p, i, all) => (i === all.length - 1 ? [p, ...all.map(([x, y]) => [x, -y]).reverse()] : [p])).map(([x, y]) => pt(F, x - L / 2, y, h));
  const closed = (r) => [...r, r[0]], side = [F.lx, 0, F.lz];
  const nose = C.belt - (C.roof > 1.9 ? 0.05 : 0.17);
  const lift = (r, f) => r.map((p, i) => [p[0], p[1] + f(i), p[2]]);
  // the bonnet falls to the nose: points 4 to 7 of a ring are the front
  const front = (i) => (i >= 4 && i <= 7 ? nose - C.belt : 0);
  const sill = plan(0.05, L - 0.05, W / 2 - 0.05, 0.3, 0.42, 0.24), waist = plan(0, L, W / 2, 0.26, 0.4, 0.58), belt = lift(plan(0.06, L - 0.22, W / 2 - 0.07, 0.24, 0.42, C.belt), front);
  B.skin([sill, waist, belt].map(closed), SM.PAINT, col, side);
  const mid = pt(F, 0, 0, C.belt + 0.02);
  for (let i = 0; i < belt.length; i++) B.tri(mid, belt[i], belt[(i + 1) % belt.length], SM.PAINT, col, UP);
  const at = (s) => L * (1 - s);
  const g0 = plan(at(C.cabin[1]), at(C.cabin[0]), W / 2 - 0.1, 0.1, 0.16, C.belt), g1 = plan(at(C.top[1]), at(C.top[0]), W / 2 - 0.27, 0.1, 0.12, C.roof - 0.03);
  for (let i = 0; i < g0.length; i++) {
    const j = (i + 1) % g0.length, m = [0, 1, 2].map((k) => (g0[i][k] + g0[j][k]) / 2 - (k === 1 ? 0 : [F.x, 0, F.z][k]));
    B.quad(g0[i], g0[j], g1[j], g1[i], SM.PAINT, [0.012, 0.014, 0.017], [m[0], 0.4, m[2]]);
  }
  const crown = pt(F, at((C.top[0] + C.top[1]) / 2) - L / 2, 0, C.roof);
  for (let i = 0; i < g1.length; i++) B.tri(crown, g1[i], g1[(i + 1) % g1.length], SM.PAINT, col, UP);
  for (const x of [0.19, 0.81]) for (const sg of [-1, 1]) {
    const c = pt(F, (x - 0.5) * L, sg * (W / 2 + 0.005), 0.33), n = [sg * F.lx, 0, sg * F.lz], P = (r, i) => pt(F, (x - 0.5) * L + r * Math.cos(i * Math.PI / 5), sg * (W / 2 + 0.005), 0.33 + r * Math.sin(i * Math.PI / 5));
    for (let i = 0; i < 10; i++) { B.tri(c, P(0.21, i), P(0.21, i + 1), SM.PAINT, [0.3, 0.3, 0.31], n); B.quad(P(0.21, i), P(0.21, i + 1), P(0.33, i + 1), P(0.33, i), SM.PAINT, TYRE, n); }
  }
}

// Cars in the car parks: the open paved areas beyond the barriers, each lot in double rows along its own longer side.
function carParks(track, sampler, scene) {
  const T = sampler.cpu, cell = 5, near = track.def.venue.parking || 150, size = Math.round(T.size / cell), at = (i) => (i + 0.5) * cell;
  const open = new Uint8Array(size * size), info = {}, road = track.surveyRoad, hit = {};
  const X = (i) => T.origin[0] + at(i), Z = (j) => T.origin[1] + at(j);
  for (let j = 1; j < size - 1; j++) for (let i = 1; i < size - 1; i++) {
    if (sampler.paved(X(i), Z(j)) < 0.9 || sampler.paved(X(i), Z(j), true) > 0.5) continue;
    const q = sampler.info(X(i), Z(j), info);
    if (!q || q.beyond < 9 || q.beyond > near || q.hard > 1) continue;
    if (road && road.road(X(i), Z(j), hit)) continue;
    open[j * size + i] = 1;
  }
  // steps to the edge of the paving, and the lots: what hangs together of the ground more than two cells inside
  const depth = new Uint8Array(size * size);
  for (let d = 1; d <= 4; d++) for (let q = size; q < size * size - size; q++) if (open[q] && depth[q] === d - 1 && (d === 1 || Math.min(depth[q - 1], depth[q + 1], depth[q - size], depth[q + size]) >= d - 1)) depth[q] = d;
  const seen = new Uint8Array(size * size), chunks = new Map();
  const lots = [], home = track.toWorld(0, 0);
  for (let s = 0; s < size * size; s++) {
    if (depth[s] < 3 || seen[s]) continue;
    const lot = [s]; seen[s] = 1;
    for (let k = 0; k < lot.length; k++) for (const d of [1, -1, size, -size]) { const q = lot[k] + d; if (depth[q] >= 2 && !seen[q]) { seen[q] = 1; lot.push(q); } }
    if (lot.length < 24) continue;
    let mx = 0, mz = 0;
    for (const q of lot) { mx += X(q % size); mz += Z((q / size) | 0); }
    mx /= lot.length; mz /= lot.length;
    lots.push({ s, lot, mx, mz, far: Math.hypot(mx - home[0], mz - home[2]) });
  }
  // the lots by the start and finish fill first; no single one takes them all
  lots.sort((a, b) => a.far - b.far);
  let count = 0;
  for (const { s, lot, mx, mz } of lots) {
    // the lot's own axis
    let xx = 0, xz = 0, zz = 0, here = 0;
    for (const q of lot) { const x = X(q % size) - mx, z = Z((q / size) | 0) - mz; xx += x * x; xz += x * z; zz += z * z; }
    const w = 0.5 * Math.atan2(2 * xz, xx - zz), ux = Math.cos(w), uz = Math.sin(w), id = hash(s * 0.013), full = 0.45 + 0.45 * id;
    const bays = new Set();
    for (const q of lot) {
      // the bays whose middles lie in this cell: rows 5 m deep on both sides of an aisle of 6, a bay each 2.6 m
      const x = X(q % size) - mx, z = Z((q / size) | 0) - mz, u = x * ux + z * uz, v = z * ux - x * uz;
      for (let r = Math.floor((v - 4) / 16); r <= Math.ceil((v + 4) / 16); r++) for (const sg of [-1, 1]) {
        const vv = r * 16 + sg * 5.5; if (Math.abs(vv - v) > 3.6) continue;
        for (let b = Math.ceil((u - 3.6) / 2.6); b * 2.6 <= u + 3.6; b++) bays.add(`${b},${r},${sg}`);
      }
    }
    for (const key of bays) {
      const [b, r, sg] = key.split(',').map(Number), seed = b * 12.9 + r * 78.2 + sg * 3.1 + id * 91;
      // (people fill a car park from one side, and leave gaps)
      if (hash(seed) > full * (0.75 + 0.5 * hash(Math.floor(b / 9) * 5.3 + r * 7.7 + id)) || count >= 2600 || here >= 420) continue;
      const u = b * 2.6 + 0.24 * (hash(seed + 1) - 0.5), v = r * 16 + sg * (5.5 + 0.5 * (hash(seed + 2) - 0.5)), x = mx + u * ux - v * uz, z = mz + u * uz + v * ux;
      const flip = hash(seed + 3) < 0.3 ? -sg : sg, yaw = 0.05 * (hash(seed + 4) - 0.5), tx = flip * (-uz * Math.cos(yaw) - ux * Math.sin(yaw)), tz = flip * (ux * Math.cos(yaw) - uz * Math.sin(yaw));
      const inside = (p, l) => sampler.paved(x + tx * p + tz * l, z + tz * p - tx * l) > 0.8;
      if (!inside(2.6, 1) || !inside(-2.6, 1) || !inside(2.6, -1) || !inside(-2.6, -1) || blocked(x, z, 4)) continue;
      const f = sampler.height(x + tx * 2, z + tz * 2), t = sampler.height(x - tx * 2, z - tz * 2), l0 = sampler.height(x + tz, z - tx), l1 = sampler.height(x - tz, z + tx);
      if (Math.abs(f - t) > 0.32 || Math.abs(l0 - l1) > 0.14) continue;
      const tile = `${Math.floor(x / 90)},${Math.floor(z / 90)}`;
      if (!chunks.has(tile)) chunks.set(tile, new GeomBuilder(4096, 12288));
      parkedCar(chunks.get(tile), { x, y: (f + t) / 2 + 0.015, z, tx, tz, lx: tz, lz: -tx, gy: (f - t) / 4 }, seed);
      count++; here++;
    }
  }
  for (const B of chunks.values()) scene.add(B.mb, true, 'parked', { near: 520 });
  return count;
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
      B.quad(pt(F, a, ...face[k]), pt(F, i, ...face[k]), pt(F, i, ...face[k + 1]), pt(F, a, ...face[k + 1]), SM.PAINT, PEARL, front);
      B.quad(pt(F, i, ...face[k]), pt(F, i, ...inner[k]), pt(F, i, ...inner[k + 1]), pt(F, i, ...face[k + 1]), SM.PAINT, team, [-n[0], 0, -n[2]]);
      B.quad(pt(F, a, ...face[k]), pt(F, a, l1, face[k][1]), pt(F, a, l1, face[k + 1][1]), pt(F, a, ...face[k + 1]), SM.PAINT, PEARL, n);
    }
    B.quad(pt(F, a, ...face[2]), pt(F, a, l1, H), pt(F, a, l1, H + 0.45), pt(F, a, ...face[3]), SM.PAINT, PEARL, n);
    B.quad(pt(F, a + sg * 0.01, l0 + 3, 1), pt(F, a + sg * 0.01, l1 - 1, 1), pt(F, a + sg * 0.01, l1 - 1, 2.7), pt(F, a + sg * 0.01, l0 + 3, 2.7), SM.CURTAIN, [0.3, 0.17, 0], n);
    glass.quad(pt(F, a, l0 - 0.3, H + 0.45), pt(F, a, l1, H + 0.45), pt(F, a, l1, H + 1.4), pt(F, a, l0 - 0.3, H + 1.4), SM.PANE, [1, 1, 1], n);
  }
  const c0 = a0 + 0.42, c1 = a1 - 0.42;
  B.quad(pt(F, c0, ...inner[0]), pt(F, c1, ...inner[0]), pt(F, c1, ...inner[1]), pt(F, c0, ...inner[1]), SM.CURTAIN, [0.5, 0.33, 0], front);
  B.quad(pt(F, c0, ...inner[1]), pt(F, c1, ...inner[1]), pt(F, c1, ...inner[2]), pt(F, c0, ...inner[2]), SM.CURTAIN, [0.34, 0.34, 0], front);
  B.quad(pt(F, a0, ...face[2]), pt(F, a1, ...face[2]), pt(F, a1, ...face[3]), pt(F, a0, ...face[3]), SM.PAINT, PEARL, front);
  B.quad(pt(F, c0, ...face[2]), pt(F, c1, ...face[2]), pt(F, c1, ...inner[2]), pt(F, c0, ...inner[2]), SM.PAINT, PEARL, DOWN);
  B.quad(pt(F, a0, ...face[3]), pt(F, a1, ...face[3]), pt(F, a1, l1, H + 0.45), pt(F, a0, l1, H + 0.45), SM.DECK, PEARL, UP);
  B.quad(pt(F, a0, l1, 0), pt(F, a1, l1, 0), pt(F, a1, l1, H + 0.45), pt(F, a0, l1, H + 0.45), SM.CLAD, PEARL, back);
  // the floor between the storeys, the canopy over the door
  B.box(F, c0, c1, l0 + 0.62, l0 + 1.3, 3.16, 3.44, SM.PAINT, team, '');
  B.box(F, (a0 + a1) / 2 - 2.2, (a0 + a1) / 2 + 2.2, l0 - 1.3, l0 + 1.2, 2.7, 2.82, SM.PAINT, GRAPHITE, '');
  B.sign(pt(F, (a0 + a1) / 2, l0 - 0.56, H + 0.22), [-F.tx, 0, -F.tz], 3.6, 0.42, SIGNS.team(id), [1, 1, 1], SM.SIGN, front);
  glass.quad(pt(F, a0, l0 - 0.42, H + 0.45), pt(F, a1, l0 - 0.42, H + 0.45), pt(F, a1, l0 - 0.42, H + 1.4), pt(F, a0, l0 - 0.42, H + 1.4), SM.PANE, [1, 1, 1], front);
  B.box(F, a0 + 2, a1 - 2, l1 - 3.4, l1 - 0.8, H + 0.45, H + 2.7, SM.PAINT, GRAPHITE, '');       // the stairs' head and plant
}

export { carParks, hospitality };
