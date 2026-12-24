// A hospitality building beside a corner (venue.lodge): the house the real circuit is planning at the foot of Eau Rouge,
// a hotel with terraces over the track that opens in 2028.
//
// Three floors that follow the road round the bend. Each is a folded band of smoked larch, leaning out over the one below,
// lined with pale larch underneath and with a clear rail on top; behind the band is a terrace, then a glazed storey whose
// rooms are parted by dark fins. The ground floor stands back under the first band, between walls of the local stone. A
// smaller lounge under the same band stands on the roof.
import { SM, CROWD_LOD } from '../../render/static.js';
import { UP, DOWN, pt, hash, lin, GeomBuilder } from '../geom.js';
import { SIGNS } from './signs.js';
import { planLine } from './pitbuilding.js';
import { addPeople } from './grandstands.js';
import { skins, finScreen, wingStyle } from './kit.js';

const BAND = [0.34, 0.25, 0.185], STONE = lin('#b7a78c'), FLAG = [0.62, 0.6, 0.56], DARK = [0.045, 0.042, 0.04];
const G0 = 4.5, STOREY = 3.7, FRONT = 3.3, REAR = 0.9, R = 7;     // ground floor, storeys; how far the bands stand out; the corners' radius
// The band round a floor at h = 0, from the wall out: metres out, metres up. n: how far it stands out.
const bandLine = (n, inner) => [[inner, -0.6], [n - 0.75, -0.5], [n, 0.44], [n - 0.2, 0.47], [n - 0.34, 0.02], [0, 0.02]];

// P: what planLodge (placing.js) lays out.
function buildLodge(track, scene, P) {
  const B = new GeomBuilder(), G = new GeomBuilder(), Pn = new GeomBuilder(), style = wingStyle(track.id), { length: L, depth: D } = P;
  const X = (a, l, h) => pt(P.at(a), 0, l, h), way = (a, out) => { const F = P.at(a); return [F.tx * out[0] + F.lx * out[1], 0, F.tz * out[0] + F.lz * out[1]]; };
  // a storey's plan: the rectangle a0 .. a1, l0 .. l1 with round corners, from the middle of its back round to the same place
  const outline = (a0, a1, l0, l1, r) => {
    const m = (a0 + a1) / 2, plan = planLine([[m, l1], [a1, l1], [a1, l0], [a0, l0], [a0, l1], [m, l1]], r, 4);
    return { ...plan, a0, a1, l0, l1, r, W: (u, d, h) => { const p = plan.at(u); return X(p.a + p.out[0] * d, p.l + p.out[1] * d, h); } };
  };
  // the flat inside an outline, `grow` metres beyond it
  const flat = (o, grow, h, mat, col, hint) => {
    const a0 = o.a0 - grow, a1 = o.a1 + grow, r = o.r + grow, n = Math.ceil((a1 - a0) / 2);
    const cut = (a) => { const x = Math.max(0, r - Math.min(a - a0, a1 - a)); return r - Math.sqrt(Math.max(0, r * r - x * x)); };
    for (let i = 0; i < n; i++) { const a = a0 + (a1 - a0) * i / n, b = a0 + (a1 - a0) * (i + 1) / n; B.quad(X(a, o.l0 - grow + cut(a), h), X(b, o.l0 - grow + cut(b), h), X(b, o.l1 + grow - cut(b), h), X(a, o.l1 + grow - cut(a), h), mat, col, hint); }
  };
  // (0 at the back .. 1 toward the track)
  const lane = (o, u) => { const f = Math.max(0, -o.at(u).out[1]); return f * f * (3 - 2 * f); };
  const wall = (o, d, h0, h1, fn) => {
    for (let i = 0; i + 1 < o.ks.length; i++) {
      const [u, v] = [o.ks[i], o.ks[i + 1]], m = o.at((u + v) / 2), [mat, col] = fn(m, i);
      B.quad(o.W(u, d, h0), o.W(v, d, h0), o.W(v, d, h1), o.W(u, d, h1), mat, col, way(m.a, m.out), [u, 0, v, h1 - h0]);
    }
  };
  const band = (o, h, front, rear, inner) => {
    const line = (u) => bandLine(rear + (front - rear) * lane(o, u), inner), p = o.at(0), q = line(0);
    for (const [j, mat, col] of [[0, style.mat, style.soffit], [1, SM.WOOD, BAND], [2, SM.PAINT, DARK], [3, SM.PAINT, DARK], [4, SM.CONCRETE, FLAG]]) {
      const dl = q[j + 1][0] - q[j][0], dh = q[j + 1][1] - q[j][1], out = way(p.a, p.out), sg = j < 3 ? 1 : -1;
      const side = j === 0 ? DOWN : j === 4 ? UP : j === 2 ? UP : [out[0] * Math.abs(dh) * sg, j === 1 ? -Math.abs(dl) : 0, out[2] * Math.abs(dh) * sg];
      skins(B, (u, d, y) => o.W(u, d, h + y), (u) => line(u).slice(j, j + 2), o.ks, 0, o.len, 1, { ref: 0, side })(0, 1, mat, col);
    }
    const edge = (u) => line(u)[2][0] - 0.1;
    for (let i = 0; i + 1 < o.ks.length; i++) { const [u, v] = [o.ks[i], o.ks[i + 1]], m = o.at((u + v) / 2); G.quad(o.W(u, edge(u), h + 0.46), o.W(v, edge(v), h + 0.46), o.W(v, edge(v), h + 1.12), o.W(u, edge(u), h + 1.12), SM.PANE, [1, 1, 1], way(m.a, m.out)); }
    return edge;
  };
  // guests at the rail and the tables
  const guests = (o, h, edge, seed) => {
    const u0 = o.ks.find((u) => lane(o, u) > 0.99), u1 = o.ks.findLast((u) => lane(o, u) > 0.99);
    for (let u = u0 + 1, i = 0; u < u1 - 1; i++) {
      const r = hash(seed + i * 3.1), q = o.at(u), n = way(q.a, q.out);
      addPeople(Pn.mb, i, i + 1, () => o.W(u, edge(u) - 0.55 - 1.5 * hash(seed + i), h + 0.02), n, [(seed + i % 9) / 255, 0.3 + 0.4 * r, 0.03]);
      u += 0.75 + 3.2 * r * r;
    }
  };

  const o = outline(0, L, FRONT, D, R), top = G0 + 2 * STOREY;
  // the ground floor: glass between stone walls, on a plinth
  const lobby = outline(3, L - 3, FRONT + 3.2, D - 0.6, R - 2.5);
  wall(lobby, 0.12, -2.5, 0.12, () => [SM.CONCRETE, FLAG]);
  wall(lobby, 0, 0.1, G0 - 0.5, (m, i) => (m.out[1] < -0.9 && (i % 7 > 1) ? [SM.CURTAIN, [0.15, 0.44, 0]] : [SM.CONCRETE, STONE]));
  flat(o, 2.2, 0.02, SM.CONCRETE, FLAG, UP);
  for (let k = 0; k < 2; k++) {
    const h = G0 + k * STOREY, edge = band(o, h, FRONT, REAR, k ? 0 : -3.4);
    wall(o, 0, h, h + STOREY - 0.55, (m) => (m.out[1] > 0.99 ? [SM.CLAD, STONE] : [SM.CURTAIN, [0.2 + 0.37 * k, 0.37, 0]]));
    // the fins between the rooms, reaching half way over the terrace
    for (let i = 0, n = Math.round(o.len / 6.2); i < n; i++) {
      const u = (i + 0.5) * o.len / n, f = lane(o, u); if (f < 0.35) continue;
      const q = o.at(u), t = way(q.a, [-q.out[1], q.out[0]]), z = 0.35 + 1.35 * f, S = (x, d, y) => { const p = o.W(u, d, y); return [p[0] + t[0] * x, p[1], p[2] + t[2] * x]; }, h1 = h + STOREY - 0.5;
      for (const x of [-0.13, 0.13]) B.quad(S(x, -0.1, h), S(x, z, h), S(x, z, h1), S(x, -0.1, h1), SM.WOOD, BAND, t.map((c) => c * Math.sign(x)));
      B.quad(S(-0.13, z, h), S(0.13, z, h), S(0.13, z, h1), S(-0.13, z, h1), SM.WOOD, BAND, way(q.a, q.out));
    }
    guests(o, h, edge, 11 + 40 * k);
  }
  // larch fins before the stone at the back
  for (let i = 0; i + 1 < o.ks.length; i++) { const [u, v] = [o.ks[i], o.ks[i + 1]]; if (o.at((u + v) / 2).out[1] > 0.99) finScreen(B, (w, d, y) => o.W(w, d, y), u, v, Math.max(1, Math.round((v - u) / 1.1)), () => G0 + 0.7, () => top - 0.75, (w) => w / 70, style); }
  // the roof terrace and the lounge on it
  const edge = band(o, top, FRONT, REAR, 0), up = outline(L * 0.2, L * 0.72, FRONT + 6.2, D - 2.6, 5);
  flat(o, 0.1, top + 0.03, SM.CONCRETE, FLAG, UP); guests(o, top, edge, 97);
  wall(up, 0, top, top + 3.1, (m) => (m.out[1] > 0.99 ? [SM.CONCRETE, STONE] : [SM.CURTAIN, [0.7, 0.34, 0]]));
  band(up, top + 3.6, 2.6, 0.8, 0); flat(up, 0.1, top + 3.63, SM.ROOF, [0.2, 0.2, 0.2], UP);
  for (const a of [up.a1 + 4, up.a1 + 9]) B.box(P.at(a), -1.6, 1.6, D - 7, D - 4, top, top + 1.5, SM.CLAD, DARK, 'b');
  // the circuit's name on the stone at the end the cars come from
  B.sign(X(-0.02, FRONT + (D - FRONT) / 2, 2.6), way(0, [0, 1]).map((c) => -c), 9, 9 / 16, SIGNS.circuit, [1, 1, 1], SM.SIGN, way(0, [-1, 0]));
  scene.add(B.mb, true, 'lodge');
  scene.add(G.mb, false, 'lodge-glass', null, true);
  scene.add(Pn.mb, false, 'grandstand-people', { near: CROWD_LOD.near });
}

export { buildLodge };
