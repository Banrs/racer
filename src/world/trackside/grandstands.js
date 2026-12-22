// Grandstands: one family of buildings, placed where the mapped stands say spectators sit. Each is a cross-section
// swept along the track: its front line follows the track at a set distance (constant, or drifting linearly to follow
// the mapped stands round a corner) and its floor follows the track's grade, so tiers, shell and roof run parallel to
// the track surface with no steps.
// The language is described at buildStand; the sizes, by kind, at standKind.
// Seats, seat pans and spectators are cut-out cards (static.js SEATBACK / SEATPAN / FIGURE), one seat per 0.5 m.
// planGrandstands() is plain math (Node tests, placing.js); buildStand() makes the meshes.
import { SM, CROWD_LOD } from '../../render/static.js';
import { trackCoords } from './footprints.js';
import { SIGNS } from './signs.js';
import { UP, DOWN, nrm, hash, lin, GeomBuilder } from '../geom.js';
import { TEAMS } from '../../game/teams.js';
import { BLADE, bladeShape, roofBlade, finScreen, wrapSign, wingStyle, fairStations } from './kit.js';

// One spectator quad per seat near the camera (SM.PERSON); the vertex shader stands it up toward the viewer.
function addPeople(mb, s0, s1, at, n, id) {
  const m = SM.PERSON / 255;
  for (let i = Math.ceil(s0 - 1e-4); i + 1 <= s1 + 1e-4; i++) {
    const p = at(i + 0.5);
    const v = (y, ny) => mb.vertex(p[0], p[1] + y, p[2], n[0], ny, n[2], i, 0, id[0], id[1], id[2], m);
    const i0 = v(0, -0.5), i1 = v(0, 0.5), i2 = v(2, 1), i3 = v(2, -1);
    mb.tri(i0, i1, i2); mb.tri(i0, i2, i3);
  }
}

// A few strips along the cloth give the vertex shader a free edge to lift.
// Signed u is metres from the pole, v is metres down from the top seam.
function teamFlag(M, q, n, team, width, height) {
  const primary = lin(team.primary).map(v => 0.65 * v + 0.01);
  const accent = lin(team.accent).map(v => 0.68 * v + 0.02);
  const cols = width < 1.5 ? 8 : 14;
  const p = q(0, 0), e = q(width, 0);
  const dir = Math.sign((e[0] - p[0]) * n[2] - (e[2] - p[2]) * n[0]);
  for (let i = 0; i < cols; ++i) {
    const a = width * i / cols, b = width * (i + 1) / cols;
    const tint = i === cols - 3 ? [0.74, 0.74, 0.7] : i > cols - 3 ? accent : primary;
    for (let j = 0; j < 2; ++j) {
      const top = j * height / 2, bot = top + height / 2;
      M.quad(q(a, top), q(b, top), q(b, bot), q(a, bot), SM.FLAG, tint, n, [dir * a, top, dir * b, bot]);
    }
  }
}

const BAY = 7.7;                    // structural / seating bay along the front: an aisle and 13 seats
const AISLE = 1.2, SEATS = 13, GO = 0.8;

const COL = {
  concrete: [0.86, 0.85, 0.82], tread: [0.5, 0.5, 0.49], pearl: [0.74, 0.745, 0.75], graphite: [0.03, 0.033, 0.038], alloy: [0.36, 0.37, 0.39],
  dark: [0.015, 0.015, 0.02], coral: lin('#ff6a45'), fabric: [0.76, 0.755, 0.735], lamp: [1.0, 0.95, 0.86], deck: [0.62, 0.61, 0.6], galv: [0.72, 0.72, 0.7],
};

// A stand's measures. rows of going GO and `rise`, the first behind a walkway L0 deep and h0 up; from CROSS rows on a
// cross aisle splits them, and the rows behind it start a step higher; WALK, the walkway behind the last. lounge: glazed
// storeys over that walkway. lf: the roof's leading edge, metres back from the front. H: the last tread; top: the deck
// under the roof; crease: the roof's lowest line; back: the facade; depth: the promenade's back edge.
// The sizes follow the real stands, read off the orthophotos and the LiDAR clouds (research_notes/layout): each keeps
// the footprint it has, or a little more where there is open ground behind it, and its height follows from its rows.
const L0 = 1.6, WALK = 2.2, CROSS = 18, STEP = [1.4, 0.6], SILL = 1.1, STOREY = 3.3, LOUNGE = 5.2;
function standKind(rows, o = {}) {
  const K = { rows, rise: 0.46, h0: 1.5, lf: -1.8, lounge: 0, roof: true, boards: true, skirt: 3, vom: rows >= 14, ...o };
  K.cross = rows >= CROSS ? Math.round(rows * 0.42) : rows;
  K.rowL = (r) => L0 + r * GO + (r >= K.cross && K.cross < rows ? STEP[0] : 0);
  K.rowH = (r) => K.h0 + (r + 1) * K.rise + (r >= K.cross ? STEP[1] : 0);
  K.H = K.rowH(rows - 1); K.end = K.rowL(rows - 1) + GO; K.glass = K.end + WALK;
  K.top = K.lounge ? K.H + SILL + K.lounge * STOREY : K.H;
  K.crease = K.top + (K.lounge ? 1.5 : 3.7);
  K.back = K.glass + (K.lounge ? LOUNGE : 0.5); K.depth = K.back + 5;
  return K;
}
const KINDS = {
  grand: standKind(20, { lounge: 2 }),                    // Sarthe's Tribune 18: six levels, 24 m deep, 24 m high
  row: standKind(14), low: standKind(12), slim: standKind(10),   // the stands beside it: 13 m deep, 13 to 14 m high
  boulevard: standKind(22, { rise: 0.42, lounge: 1 }),    // the Nuerburgring's 324 m stand over the boulevard: 31 m deep, 15 to 18 m high
  arena: standKind(26, { rise: 0.45, lounge: 1 }),        // and the one over the first corner: about 30 m, 22 m
  tribune: standKind(20, { lounge: 1 }),                  // the first circuit's main stand
  terrace: standKind(12, { roof: false, masts: true }), bank: standKind(10, { roof: false, masts: true }),
};
// A corner's stand (trackside.js cornerStand): under a roof at the venues of the 2030s, open elsewhere.
function cornerKind(rows, roof) { return standKind(rows, { roof, lounge: roof && rows >= CROSS ? 1 : 0 }); }
const FLOOR = 0.6;                          // floor above the track's height beside it

// ---- planning -------------------------------------------------------------------------------------------------
// P: { stands (mapped outlines), margin, buildings: [{ name, kind, side, s: [s0, s1], dF?: metres or [[s, metres], ...], fit? }] }
// Each building: { name, K, side, sg, s0, s1, nb, st: [{ s, x, z, ax, az, y (floor), g (ground), dF }] }
function planGrandstands(track, P) {
  const c = track._gsPlan;
  if (c && c.P === P) return c.plan;
  const plan = { buildings: P.buildings.map((b) => planBuilding(track, P, b)) };
  track._gsPlan = { P, plan };
  return plan;
}

function planBuilding(track, P, b) {
  const sg = b.side === 0 ? 1 : -1, K = KINDS[b.kind], margin = P.margin ?? 6;
  const wrapD = (x) => track.deltaS(0, x);
  let s0, s1;
  if (b.s) [s0, s1] = b.s;
  else {
    // the lap extent of the named mapped stands on this side
    let ref = null; s0 = Infinity; s1 = -Infinity;
    for (const st of P.stands) {
      if (!b.from.includes(st.name)) continue;
      for (const p of st.pts) {
        const q = trackCoords(track, p[0], p[1]);
        if (Math.sign(q.d) !== sg) continue;
        if (ref === null) ref = q.s;
        const s = ref + wrapD(q.s - ref);
        s0 = Math.min(s0, s); s1 = Math.max(s1, s);
      }
    }
  }
  const wall = (s) => track.wall[b.side][track.nearestIndex(s)];
  let d0, d1;
  const along = Array.isArray(b.dF) && b.dF;
  if (along) d0 = d1 = 0; else if (b.dF != null) d0 = d1 = b.dF;
  else {
    // front of the mapped stands beside the building, in 6 m bins, fitted by a constant or a line
    const bins = new Map();
    for (const st of P.stands) {
      const pts = st.pts;
      for (let i = 0; i < pts.length; i++) {
        const a = pts[i], c = pts[(i + 1) % pts.length], n = Math.max(1, Math.ceil(Math.hypot(c[0] - a[0], c[1] - a[1]) / 2));
        for (let j = 0; j < n; j++) {
          const q = trackCoords(track, a[0] + (c[0] - a[0]) * j / n, a[1] + (c[1] - a[1]) * j / n);
          if (Math.sign(q.d) !== sg) continue;
          const s = s0 + wrapD(q.s - s0);
          if (s < s0 - 4 || s > s1 + 4) continue;
          const key = Math.round(s / 6);
          bins.set(key, Math.min(bins.get(key) ?? Infinity, Math.abs(q.d)));
        }
      }
    }
    const xs = [...bins.keys()].map((k) => k * 6), ys = [...bins.values()];
    if (!xs.length) { d0 = d1 = 30; }
    else if (b.fit === 'const' || xs.length < 3) { const so = [...ys].sort((p, q) => p - q); d0 = d1 = so[so.length >> 1]; }
    else {
      const n = xs.length, mx = xs.reduce((p, q) => p + q, 0) / n, my = ys.reduce((p, q) => p + q, 0) / n;
      let sxy = 0, sxx = 0;
      for (let i = 0; i < n; i++) { sxy += (xs[i] - mx) * (ys[i] - my); sxx += (xs[i] - mx) ** 2; }
      const k = sxx > 0 ? sxy / sxx : 0;
      d0 = my + k * (s0 - mx); d1 = my + k * (s1 - mx);
    }
  }
  // clearance: the front stays `margin` (+0.5) behind the barrier everywhere along the building
  // (pairs: a smooth line through them)
  const line = (s) => {
    if (!along) return 0;
    const n = along.length, j = Math.max(0, Math.min(n - 2, along.findIndex((p) => p[0] > s) - 1 + (s >= along[n - 1][0] ? n : 0))), [p, q] = [along[j], along[j + 1]];
    const slope = (i) => { const [a, c] = [along[Math.max(0, i - 1)], along[Math.min(n - 1, i + 1)]]; return (c[1] - a[1]) / (c[0] - a[0]); };
    const L = q[0] - p[0], u = Math.max(0, Math.min(1, (s - p[0]) / L)), v = u * u * (3 - 2 * u);
    return p[1] + (q[1] - p[1]) * v + L * (slope(j) * u * (1 - u) * (1 - u) - slope(j + 1) * u * u * (1 - u));
  };
  const dF = (s) => d0 + (d1 - d0) * (s - s0) / (s1 - s0) + line(s);
  let lift = 0;
  for (let s = s0 - 3; s <= s1 + 3; s += 1) lift = Math.max(lift, wall(s) + margin + 0.5 - dF(Math.min(s1, Math.max(s0, s))));
  d0 += lift; d1 += lift;
  // stations every bay along the front
  const front = (s) => { const f = track.frame(track.wrapS(s), {}), d = dF(s); return { f, d, x: f.x + f.lx * sg * d, z: f.z + f.lz * sg * d }; };
  let len = 0;
  for (let s = s0, p = front(s0); s < s1; s += 2) { const q = front(Math.min(s1, s + 2)); len += Math.hypot(q.x - p.x, q.z - p.z); p = q; }
  const nb = Math.max(2, Math.round(len / BAY)), st = [];
  for (let k = 0; k <= nb; k++) {
    const s = s0 + (s1 - s0) * k / nb, F = front(s);
    st.push({ s, x: F.x, z: F.z, ax: F.f.lx * sg, az: F.f.lz * sg, y: F.f.y + FLOOR, g: F.f.y, dF: F.d });
  }
  return { name: b.name, K, side: b.side, sg, s0, s1, nb, st, venue: track.id };
}

// A straight building laid out from a frame F ({ x, y, z, tx, tz, lx, lz, gy? }: +l away from the track) between
// a0 and a1 along its tangent, its front `front` metres out; sg: +1 left of the track, -1 right.
function straightStand(F, a0, a1, front, K, name, sg = 1) {
  const nb = Math.max(2, Math.round((a1 - a0) / BAY)), st = [];
  for (let k = 0; k <= nb; k++) {
    const a = a0 + (a1 - a0) * k / nb, g = F.y + (F.gy || 0) * a;
    st.push({ s: a, x: F.x + F.tx * a + F.lx * front, z: F.z + F.tz * a + F.lz * front, ax: F.lx, az: F.lz, y: g + FLOOR, g, dF: front });
  }
  return { name, K, side: sg > 0 ? 0 : 1, sg, s0: a0, s1: a1, nb, st };
}

// World point of building B at fractional station k, l metres back from the front, h above the floor.
function gsWorld(B, k, l, h = 0) {
  const i = Math.max(0, Math.min(B.nb - 1, Math.floor(k))), f = k - i, a = B.st[i], b = B.st[i + 1];
  const ax = a.ax + (b.ax - a.ax) * f, az = a.az + (b.az - a.az) * f, n = Math.hypot(ax, az);
  return [a.x + (b.x - a.x) * f + ax / n * l, a.y + (b.y - a.y) * f + h, a.z + (b.z - a.z) * f + az / n * l];
}

// Ground outline [[x, z] ...] of stations k0..k1 from l0 to l1 (for the tree-free ground and tests).
function gsOutline(B, k0, k1, l0, l1) {
  const out = [];
  for (let k = k0; k <= k1; k++) { const p = gsWorld(B, k, l0); out.push([p[0], p[2]]); }
  for (let k = k1; k >= k0; k--) { const p = gsWorld(B, k, l1); out.push([p[0], p[2]]); }
  return out;
}

// ---- geometry -----------------------------------------------------------------------------------------------------
const newG = () => new GeomBuilder(8192, 16384);

// A stand is layered: a folded parapet with a display let into it; the seats, split by a cross aisle where they are
// many; a glazed lounge set back over the last row; and, clear of all of it on a few slim struts, the roof. Behind, the
// floors and stairs show through glass and a screen of fins that turn as they go, so the screen opens and closes along
// the building between two rising lines.
// The roof is a row of blades (kit.js), one to some 70 m.
const bladeOf = (K, bays, several) => bladeShape({ lt: K.back + BLADE.tail, lf: K.lf, crease: K.crease, several, sweep: Math.min(1, bays / 7) * 8.8 / BAY });
const FLOOD = 0.7;                          // the floods in the underside: metres behind where the glass begins

// Everything for one building. A chunk to each blade's length (solid with shadows; seat and spectator cards without;
// clear screens in the see-through pass).
function buildStand(scene, lights, B0, seed) {
  // (built on the stations' faired line: neither the seats nor the roof follow every bend of the track beside them)
  const B = { ...B0, st: fairStations(B0.st) };
  const K = B.K, hp = K.h0, nb = B.nb, n = K.rows, DEEP = FLOOR + K.skirt, style = wingStyle(B.venue), { rowL, rowH, H } = K;
  const smooth = (x) => { const t = Math.max(0, Math.min(1, x)); return t * t * (3 - 2 * t); };
  const W = (k, l, h) => gsWorld(B, k, l, h);
  const Tk = (k) => { const i = Math.max(0, Math.min(nb - 1, Math.floor(k))), a = B.st[i], b = B.st[i + 1]; return nrm([b.x - a.x, 0, b.z - a.z]); };
  const away = (k) => { const a = W(k, 0, 0), b = W(k, 1, 0); return [b[0] - a[0], 0, b[2] - a[2]]; };
  const toT = (k) => { const a = away(k); return [-a[0], 0, -a[2]]; };
  const P = (k, du, l, h) => { const p = W(k, l, h), t = Tk(k); return [p[0] + t[0] * du, p[1], p[2] + t[2] * du]; };
  // the same point on a cubic through the stations, for the long lines: no corner at any of them
  const C3 = (k, l, h) => {
    if (k <= 0 || k >= nb) return W(k, l, h);
    const i = Math.min(nb - 1, Math.floor(k)), u = k - i, q = (m) => gsWorld(B, m, l, h), a = q(i), b = q(i + 1);
    if (u === 0) return a;
    const p = i > 0 ? q(i - 1) : a.map((v, x) => 2 * v - b[x]), m = i + 2 <= nb ? q(i + 2) : b.map((v, x) => 2 * v - a[x]);
    return a.map((v, x) => v + 0.5 * u * (b[x] - p[x] + u * (2 * p[x] - 5 * v + 4 * b[x] - m[x] + u * (3 * (v - b[x]) + m[x] - p[x]))));
  };
  const strip = (g, k0, k1, l0, h0, l1, h1, mat, col, hint, uv) => g.quad(W(k0, l0, h0), W(k1, l0, h0), W(k1, l1, h1), W(k0, l1, h1), mat, col, hint, uv);
  // a folded line [[l, h] ...] run along a bay, each face with the side it looks to (UP, DOWN or toward the track)
  const fold = (g, k, line, mat, col, hints) => { for (let i = 0; i + 1 < line.length; i++) strip(g, k, k + 1, ...line[i], ...line[i + 1], mat, col, hints[i] || toT(k)); };

  const blades = K.roof ? Math.max(1, Math.round(nb / BLADE.bays)) : Math.max(1, Math.round(nb / 8));
  const cut = (i) => Math.round(nb * i / blades), tb = Math.max(1, Math.round(nb * SEATS / 16)) / 255;
  const screenTop = K.lounge ? K.top + 0.3 : H + 1.3;                          // the least the fins rise to
  for (let c = 0; c < blades; c++) {
    const c0 = cut(c), c1 = cut(c + 1), len = c1 - c0, first = c === 0, last = c === blades - 1, S = newG(), G = newG(), C = newG(), F = newG(), Pn = newG();

    if (K.roof) {
      const b = bladeOf(K, len, blades > 1);
      const from = (t) => (first ? -BLADE.end / BAY : c0 - BLADE.ext + b.sweep * (t - 0.45)), to = (t) => (last ? nb + BLADE.end / BAY : c1 + BLADE.ext + b.sweep * (t - 0.45));
      const { uOf } = roofBlade(S, G, C3, b, { from, to, unit: BAY, steps: Math.max(6, Math.round(len * 1.5)), ribs: 2 * len, style });
      // the struts: a V to every second bay, from the deck behind the last row (or on the lounge's roof); ties behind
      const ls = K.lounge ? K.glass + 1.1 : K.glass - 0.2, ts = (b.lt - ls) / b.reach, under = (k, t) => { const q = b.at(uOf(k, t), t); return C3(k, q.l, q.h + 0.1); };
      for (let k = c0 + 1; k < c1; k += 2) {
        for (const d of [-0.42, 0.42]) S.beam(W(k + d * 0.12, ls, K.top), under(k + d, ts + (K.lounge ? 0.05 : 0.09)), 0.2, 0.34, 0.2, SM.PAINT, style.strut);
        S.beam(W(k, K.back - 0.15, K.top - 0.5), under(k, (b.lt - K.back + 0.15) / b.reach), 0.09, 0.14, 0.14, SM.PAINT, style.strut);
      }
      // floods flush in the underside where the glass begins, one at the middle of each bay
      for (let k = c0; k < c1; k++) {
        const m = k + 0.5, t = b.tg - FLOOD / b.reach, at = (du, dt, dh) => { const q = b.at(uOf(m, t + dt), t + dt), p = C3(m, q.l, q.h - dh), T = Tk(m); return [p[0] + T[0] * du, p[1], p[2] + T[2] * du]; };
        const pane = (w, r, dh, mat, col, uv) => S.quad(at(-w, -r / b.reach, dh), at(w, -r / b.reach, dh), at(w, r / b.reach, dh), at(-w, r / b.reach, dh), mat, col, DOWN, uv);
        pane(0.8, 0.28, 0.015, SM.PAINT, COL.graphite); pane(0.72, 0.2, 0.03, SM.LAMP, COL.lamp, [90000, 0, 90000, 0]);
        if (k % 4 === 2) lights.push({ pos: at(0, -0.6 / b.reach, 0.6), at: W(m, -B.st[k].dF * 0.85, -FLOOR), color: [1.0, 0.95, 0.88], cd: 650000, range: 90, outer: 56 });
        // work lights under the roof onto the seats
        if (k % 4 === 0) { const r = n >> 1, tr = (b.lt - rowL(r) + 2) / b.reach, q = b.at(uOf(m, tr), tr); lights.push({ pos: C3(m, q.l, q.h - 0.6), at: W(m, rowL(r), rowH(r)), color: [1.0, 0.9, 0.78], cd: 24000, range: 28, outer: 72 }); }
      }
    }

    const gate = c0 + (len >> 1);
    // the fins' lower and upper line, rising through each blade's length in the direction of travel
    const low = (k) => 3.75 + Math.min(3.4, 0.3 * K.top) * smooth((k - c0) / len);
    const high = (k) => screenTop + (K.roof ? 0.9 : 0.5) * smooth((k - c0) / len);
    for (let k = c0; k < c1; k++) {
      const fa = AISLE / BAY, tt = toT(k), aw = away(k), T = Tk(k), back = T.map((x) => -x);
      // ---- the parapet: a folded edge over a deep shadow, the display let into it, a clear rail
      strip(S, k, k + 1, 1.5, -DEEP, 1.5, 0.35, SM.PAINT, COL.graphite, tt); strip(S, k, k + 1, 1.5, 0.35, -0.12, 0.5, SM.PAINT, style.shell, DOWN);
      const f0 = 0.5, f1 = hp + 0.02;
      fold(S, k, [[-0.12, f0], [-0.62, f1], [-0.52, f1 + 0.04]], SM.PAINT, style.shell, [null, UP]);
      strip(S, k, k + 1, -0.52, f1 + 0.04, -0.44, f1 + 0.7, SM.PAINT, COL.dark, tt);
      fold(S, k, [[-0.44, f1 + 0.7], [-0.6, f1 + 0.74], [-0.56, f1 + 0.88], [0.18, hp + 0.98], [0.25, hp]], SM.PAINT, style.shell, [DOWN, null, UP, aw]);
      strip(G, k, k + 1, -0.1, hp + 0.95, -0.1, hp + 1.22, SM.PANE, [1, 1, 1], tt);
      if (K.boards && k % 2 === 1) wrapSign(S, (a, l, h) => P(k + 0.5, a, l, h), [[-0.52, f1 + 0.04], [-0.44, f1 + 0.7]], f1 + 0.05, f1 + 0.69, 2.56, SIGNS.brand((k >> 1) + seed), SM.LED, -B.sg, tt);
      // ---- the seats
      strip(S, k, k + 1, 0.25, hp, L0, hp, SM.CONCRETE, COL.tread, UP);
      const r0 = K.cross < n ? K.cross - 4 : Math.floor(n * 0.36), vom = K.vom && k % 4 === 2 ? { r0, r1: r0 + 4, u0: k + 0.5 + fa / 2 - 1.1 / BAY, u1: k + 0.5 + fa / 2 + 1.1 / BAY } : null;
      for (let r = 0; r < n; r++) {
        const l = rowL(r), h = rowH(r), foot = r ? rowH(r - 1) : hp, edge = r === n - 1 || r === K.cross - 1;
        strip(S, k, k + 1, l, foot, l, h, SM.CONCRETE, r === K.cross ? COL.concrete : COL.tread, tt);
        strip(S, k, k + 1, l, h, r + 1 < n ? rowL(r + 1) : l + GO, h, SM.CONCRETE, COL.tread, UP);
        if (r === K.cross) strip(G, k + fa, k + 1, l + 0.05, h, l + 0.05, h + 0.75, SM.PANE, [1, 1, 1], tt);
        // aisle: a half step in the front half of the next row
        if (!edge) {
          strip(S, k, k + fa, l + GO / 2, h, l + GO / 2, h + K.rise / 2, SM.CONCRETE, COL.concrete, tt);
          strip(S, k, k + fa, l + GO / 2, h + K.rise / 2, l + GO, h + K.rise / 2, SM.CONCRETE, COL.concrete, UP);
        }
        // seats and spectators, cut round the way in
        const segs = vom && r >= vom.r0 && r < vom.r1 ? [[k + fa, vom.u0], [vom.u1, k + 1]] : [[k + fa, k + 1]], id = [r / 255, 0.02 + 0.96 * r / Math.max(1, n - 1), tb];
        for (const [u0, u1] of segs) {
          const s0 = k * SEATS + (u0 - k - fa) / (1 - fa) * SEATS, s1 = k * SEATS + (u1 - k - fa) / (1 - fa) * SEATS;
          strip(C, u0, u1, l + 0.24, h + 0.42, l + 0.6, h + 0.42, SM.SEATPAN, id, UP, [s0, 0, s1, 1]);
          C.quad(W(u0, l + 0.62, h), W(u1, l + 0.62, h), W(u1, l + 0.72, h + 0.92), W(u0, l + 0.72, h + 0.92), SM.SEATBACK, id, tt, [s0, 0, s1, 1]);
          F.quad(W(u0, l + 0.47, h), W(u1, l + 0.47, h), W(u1, l + 0.47, h + 1.9), W(u0, l + 0.47, h + 1.9), SM.FIGURE, id, tt, [s0, 0, s1, 1.9]);
          addPeople(Pn.mb, s0, s1, (q) => W(k + fa + (q - k * SEATS) / SEATS * (1 - fa), l + 0.45, h), nrm(tt), id);
        }
        // here and there a flag on a pole above the heads
        const fh = hash(seed * 3.7 + k * 7.3 + r * 3.1);
        if (fh < 0.012 && !edge && r > 0) {
          const u = k + fa + (0.15 + 0.7 * hash(fh * 91)) * (1 - fa), team = TEAMS[Math.floor(hash(fh * 57) * TEAMS.length)], d = hash(fh * 13) < 0.5 ? 1 : -1;
          const root = W(u, l + 0.5, h + 1.0), tip = [root[0] + T[0] * d * 0.25, root[1] + 1.9, root[2] + T[2] * d * 0.25];
          C.beam(root, tip, 0.025, 0.025, 0.025, SM.GALV, COL.galv);
          teamFlag(C, (u, v) => [tip[0] + T[0] * d * u, tip[1] - v - u * 0.11, tip[2] + T[2] * d * u], tt, team, 1.1, 0.68);
        }
      }
      // the aisle's rail, in two lengths where the cross aisle parts them
      const u = k + fa / 2;
      for (const [a, b] of K.cross < n ? [[0, K.cross - 1], [K.cross, n - 1]] : [[0, n - 1]]) {
        S.beam(W(u, rowL(a), rowH(a) + 0.95), W(u, rowL(b) + GO / 2, rowH(b) + 0.95), 0.035, 0.035, 0.035, SM.GALV, COL.galv);
        for (let q = 0; q <= 2; q++) { const r = a + Math.round((b - a) * q / 2); S.beam(W(u, rowL(r) + 0.4, rowH(r) + K.rise / 2), W(u, rowL(r) + 0.4, rowH(r) + 0.95), 0.035, 0.035, 0.035, SM.GALV, COL.galv); }
      }
      if (vom) {
        const la = rowL(vom.r0), ha = rowH(vom.r0) - K.rise, lb = rowL(vom.r1 - 1) + GO, hb = rowH(vom.r1 - 1);
        strip(S, vom.u0, vom.u1, la, ha, la, hb + 0.05, SM.PAINT, COL.dark, tt);
        strip(S, vom.u0, vom.u1, la, hb + 0.05, lb, hb + 0.05, SM.CONCRETE, COL.concrete, UP);
        strip(S, vom.u0, vom.u1, la - 0.02, hb - 0.09, la - 0.02, hb + 0.05, SM.PAINT, style.shell, tt);
        for (const q of [vom.u0, vom.u1]) S.quad(W(q, la, ha), W(q, lb, hb), W(q, lb, hb + 0.05), W(q, la, hb + 0.05), SM.CONCRETE, COL.concrete, q === vom.u0 ? back : T);
        strip(G, vom.u0, vom.u1, la + 0.05, hb + 0.05, la + 0.05, hb + 0.95, SM.PANE, [1, 1, 1], tt);
      }
      // ---- behind the last row: the walkway, then the lounge
      strip(S, k, k + 1, K.end, H, K.back, H, SM.CONCRETE, COL.tread, UP);
      if (K.lounge) {
        const g = K.glass, s0 = H + SILL, room = [hash(seed + k * 1.7), STOREY / 10, 0];
        fold(S, k, [[g, H], [g - 0.3, s0 - 0.12], [g - 0.3, s0], [g + 0.55, s0]], SM.PAINT, style.shell, [null, null, UP]);
        strip(S, k, k + 1, g + 0.5, s0, g + 0.15, K.top - 0.35, SM.CURTAIN, room, tt, [k * BAY, 0, (k + 1) * BAY, K.lounge * STOREY - 0.35]);
        for (let q = 1; q < K.lounge; q++) { const h = s0 + q * STOREY; fold(S, k, [[g + 0.4, h - 0.2], [g - 0.95, h - 0.12], [g - 0.95, h + 0.06], [g + 0.4, h + 0.06]], SM.PAINT, style.shell, [DOWN, null, UP]); strip(G, k, k + 1, g - 0.9, h + 0.06, g - 0.9, h + 1.05, SM.PANE, [1, 1, 1], tt); }
        fold(S, k, [[g + 0.4, K.top - 0.38], [g - 1.5, K.top - 0.2], [g - 1.55, K.top], [K.back, K.top]], SM.PAINT, style.shell, [DOWN, null, UP]);
        S.beam(W(k, g + 0.42, s0), W(k, g + 0.05, K.top - 0.3), 0.07, 0.3, 0.3, SM.PAINT, style.strut);
      } else if (K.roof) strip(G, k, k + 1, K.back - 0.3, H, K.back - 0.3, H + 1.25, SM.PANE, [1, 1, 1], tt);

      // ---- the back: glazed floors over a recessed ground floor on round columns, the screen of fins before them
      const ground = 3.7, wall = K.lounge ? K.top : H, floors = Math.max(1, Math.round((wall - ground) / 3.5)), sh = (wall - ground) / floors;
      S.quad(W(k, K.back, ground), W(k + 1, K.back, ground), W(k + 1, K.back, wall), W(k, K.back, wall), SM.CURTAIN, [hash(seed + k * 1.3), sh / 10, 0], aw, [k * BAY, 0, (k + 1) * BAY, wall - ground]);
      strip(S, k, k + 1, K.back, wall, K.back - 0.25, wall + 0.02, SM.PAINT, style.shell, UP);
      strip(S, k, k + 1, K.back - 2.4, 0, K.back - 2.4, ground, SM.CURTAIN, [hash(seed + k * 2.9), ground / 10, 0], aw, [k * BAY, 0, (k + 1) * BAY, ground]);
      strip(S, k, k + 1, K.back - 2.4, ground, K.back + 0.62, ground, style.mat, style.soffit, DOWN, [k * BAY, 0, (k + 1) * BAY, 3]);
      strip(S, k, k + 1, K.back + 0.62, ground, K.back + 0.62, ground + 0.32, SM.PAINT, style.shell, aw);
      strip(S, k, k + 1, K.back + 0.62, ground + 0.32, K.back, ground + 0.32, SM.PAINT, style.shell, UP);
      if (k !== gate) for (let i = 0; i < 8; i++) { const t0 = i / 8 * 2 * Math.PI, t1 = (i + 1) / 8 * 2 * Math.PI, tm = (t0 + t1) / 2, q = (t, h) => P(k + 0.5, Math.cos(t) * 0.24, K.back - 0.35 + Math.sin(t) * 0.24, h), a = nrm(aw); S.quad(q(t0, -0.2), q(t1, -0.2), q(t1, ground), q(t0, ground), SM.PAINT, style.strut, [T[0] * Math.cos(tm) + a[0] * Math.sin(tm), 0, T[2] * Math.cos(tm) + a[2] * Math.sin(tm)]); }
      strip(S, k, k + 1, K.back - 2.4, 0, K.depth, 0, SM.ASPHALT, COL.deck, UP);
      strip(S, k, k + 1, K.depth, -DEEP, K.depth, 0, SM.CONCRETE, COL.concrete, aw);
      if (k === gate) {
        // the way in: a folded portal, over it the stairs behind clear glass
        const l0 = K.back, l1 = K.back + 3.4, a0 = -3.3, a1 = 3.3, h1 = 4.6, w = 0.42, q = (a, l, h) => P(k + 0.5, a, l, h), A = nrm(aw);
        const frame = (a, b, h0, h2, hint) => S.quad(q(a, l0, h0), q(a, l1, h0), q(b, l1, h2), q(b, l0, h2), SM.WING, style.shell, hint);
        frame(a0, a0, 0, h1, back); frame(a1, a1, 0, h1, T); frame(a0, a1, h1, h1, UP); frame(a0 + w, a0 + w, 0, h1 - w, T); frame(a1 - w, a1 - w, 0, h1 - w, back); frame(a0 + w, a1 - w, h1 - w, h1 - w, DOWN);
        for (const [x0, x1, y0, y1] of [[a0, a0 + w, 0, h1], [a1 - w, a1, 0, h1], [a0 + w, a1 - w, h1 - w, h1]]) S.quad(q(x0, l1, y0), q(x1, l1, y0), q(x1, l1, y1), q(x0, l1, y1), SM.PAINT, style.shell, aw);
        S.sign(q(0, l1 - 0.9, h1 - w - 0.55), T.map((x) => -x * B.sg), 1.0, 1.0, SIGNS.car((c + seed) % 10 + 1), [1, 1, 1], SM.SIGN, A);
        const f0 = ground + 0.35, up = Math.max(1, Math.round((K.top - f0) / 3.4)), dh = (K.top - f0) / up;
        for (let i = 0; i < up; i++) {
          const d = i % 2 ? -1 : 1, y = f0 + i * dh, l = K.back + 0.75 + (i % 2) * 0.9;
          S.beam(q(-2.4 * d, l, y), q(2.4 * d, l, y + dh), 0.85, 0.26, 0.26, SM.PAINT, style.shell);
          S.quad(q(2.3 * d, l0, y + dh), q(3.3 * d, l0, y + dh), q(3.3 * d, l0 + 2.2, y + dh), q(2.3 * d, l0 + 2.2, y + dh), SM.CONCRETE, COL.concrete, UP);
        }
        for (const [p0, p1, hint] of [[[a0, l0], [a0, l0 + 2.3], back], [[a0, l0 + 2.3], [a1, l0 + 2.3], aw], [[a1, l0 + 2.3], [a1, l0], T]]) G.quad(q(...p0, h1), q(...p1, h1), q(...p1, K.top + 1.1), q(...p0, K.top + 1.1), SM.PANE, [1, 1, 1], hint);
        for (const a of [a0, a1]) S.beam(q(a, l0 + 2.3, h1), q(a, l0 + 2.3, K.top + 1.1), 0.12, 0.12, 0.12, SM.PAINT, style.strut);
      } else finScreen(S, (m, l, h) => C3(m, K.back + l, h), k, k + 1, 9, low, high, (m) => (m - c0) / len, style);
      if (K.masts && k % 3 === 1) {
        // light masts behind an open stand: a slim pole that leans over the crest, two housings at its head
        const lm = K.back + 1.4, hm = 17;
        S.beam(W(k + 0.5, lm, 0), W(k + 0.5, lm - 0.5, hm), 0.32, 0.32, 0.16, SM.PAINT, COL.pearl);
        for (const h of [hm - 1.05, hm - 0.3]) {
          const q = (du, l, dh) => P(k + 0.5, du, l, h + dh);
          S.beam(q(-1.35, lm - 0.75, 0), q(1.35, lm - 0.75, 0), 0.4, 0.4, 0.4, SM.PAINT, COL.graphite);
          S.quad(q(-1.3, lm - 0.96, -0.18), q(1.3, lm - 0.96, -0.18), q(1.3, lm - 0.96, 0.18), q(-1.3, lm - 0.96, 0.18), SM.LAMP, COL.lamp, tt, [100000, 0, 100000, 0]);
        }
        lights.push({ pos: W(k + 0.5, lm - 1.2, 16.5), at: W(k + 0.5, -B.st[k].dF * 0.7, 0), color: [1.0, 0.95, 0.88], cd: 90000, range: 60, outer: 60 });
      }
    }

    // ---- the ends: a wall under the rake of the seats with the ground floor's glass let into it, the lounge's side
    for (const [k, sg] of [[0, -1], [nb, 1]]) if (k ? last : first) {
      const t = Tk(k), hint = [t[0] * sg, 0, t[2] * sg], Q = (l, h, d = 0.05) => P(k, sg * d, l, h), low0 = -0.1;
      const rake = [[0.2, hp + 0.98], [L0, hp + 1.0]];
      if (K.cross < n) rake.push([rowL(K.cross - 1), rowH(K.cross - 1) + 0.55], [rowL(K.cross), rowH(K.cross - 1) + 0.55], [rowL(K.cross), rowH(K.cross) + 0.55]);
      rake.push([K.end, H + 0.55], [K.back, H + 0.55]);
      for (let i = 0; i + 1 < rake.length; i++) {
        const [la, ha] = rake[i], [lb, hb] = rake[i + 1];
        if (lb > la) S.quad(Q(la, low0), Q(lb, low0), Q(lb, hb), Q(la, ha), SM.WING, style.shell, hint, [la, 0, lb, hb - low0]);
        S.quad(W(k, la, ha), W(k, lb, hb), Q(lb, hb), Q(la, ha), SM.PAINT, style.shell, UP);
        if (i) G.quad(W(k, la, ha), W(k, lb, hb), W(k, lb, hb + 0.85), W(k, la, ha + 0.85), SM.PANE, [1, 1, 1], hint);
      }
      // the parapet's end
      const f0 = 0.5, f1 = hp + 0.02, nose = [[0.25, f0], [-0.12, f0], [-0.62, f1], [-0.6, f1 + 0.74], [-0.56, f1 + 0.88], [0.25, hp + 0.98]];
      for (let i = 1; i + 1 < nose.length; i++) S.tri(Q(...nose[0], 0), Q(...nose[i], 0), Q(...nose[i + 1], 0), SM.PAINT, style.shell, hint);
      // glass along the concourse under the seats, its head following the rake, in a dark reveal
      const g0 = rowL(Math.round(n * 0.3)), top = (l) => Math.min(3.7, hp + (l - L0) * K.rise / GO - 0.9), m = K.back - 0.6, kink = Math.min(m - 0.1, L0 + (4.6 - hp) * GO / K.rise);
      for (const [a, b] of [[g0, Math.max(g0, kink)], [Math.max(g0, kink), m]]) if (b - a > 0.2) {
        S.quad(Q(a - 0.12, 0, 0.07), Q(b + 0.12, 0, 0.07), Q(b + 0.12, top(b) + 0.14, 0.07), Q(a - 0.12, top(a) + 0.14, 0.07), SM.PAINT, COL.graphite, hint);
        S.quad(Q(a, 0, 0.09), Q(b, 0, 0.09), Q(b, top(b), 0.09), Q(a, top(a), 0.09), SM.CURTAIN, [hash(seed + k), 0.45, 0], hint, [a, 0.4, b, 0.4 + top(b)]);
      }
      S.quad(P(k, 0, 0.6, -DEEP), P(k, 0, K.depth, -DEEP), P(k, 0, K.depth, 0), P(k, 0, 0.6, 0), SM.PAINT, COL.graphite, hint);
      if (K.lounge) {
        const g = K.glass, s0 = H + SILL;
        S.quad(Q(g - 0.3, H), Q(K.back, H), Q(K.back, s0), Q(g - 0.3, s0), SM.WING, style.shell, hint);
        S.quad(Q(g + 0.5, s0), Q(K.back, s0), Q(K.back, K.top - 0.35), Q(g + 0.15, K.top - 0.35), SM.CURTAIN, [hash(seed + k * 5), STOREY / 10, 0], hint, [0, 0, K.back - g - 0.3, K.lounge * STOREY - 0.35]);
        S.quad(Q(g - 1.55, K.top), Q(K.back + 0.4, K.top), Q(K.back + 0.4, K.top - 0.36), Q(g - 1.5, K.top - 0.22), SM.PAINT, style.shell, hint);
      }
      if (K.roof) {
        const q = (d, l, h) => P(k, sg * d, l, h), b = bladeOf(K, len, blades > 1), u = k ? 1 : 0, foot = -0.1, out = BLADE.end;
        const at = (l) => { const e = b.at(u, (b.lt - l) / b.reach); return e.h + e.d * 0.5; };
        // the leg: the roof's end folded down, creased from the roof's crease to its foot
        const lc = b.at(u, b.fold(u)).l, mid = Math.max(K.glass - 1, Math.min(K.back, lc)), ls = [b.lt, mid, Math.min(K.glass - 3.4, mid - 3)], fs = [K.back + 1.5, K.back + 0.2, K.back - 1.1];
        const top = ls.map((l) => [l, at(l)]), depth = [0, 0.16, 0];
        for (let i = 0; i < 2; i++) S.quad(q(out + depth[i], fs[i], foot), q(out + depth[i + 1], fs[i + 1], foot), q(out + depth[i + 1], ...top[i + 1]), q(out + depth[i], ...top[i]), SM.WING, style.shell, hint);
        S.quad(q(out - 0.32, fs[0], foot), q(out - 0.32, fs[2], foot), q(out - 0.32, ...top[2]), q(out - 0.32, ...top[0]), SM.PAINT, style.shell, hint.map((x) => -x));
        for (const [i, side] of [[0, away(k)], [2, toT(k)]]) S.quad(q(out, fs[i], foot), q(out - 0.32, fs[i], foot), q(out - 0.32, ...top[i]), q(out, ...top[i]), SM.PAINT, style.shell, side);
        // the stair between it and the wall, behind clear glass, up to the walkway and the lounge
        const y0 = 0.05, flights = Math.max(1, Math.round((H - y0) / 3.3)), dh = (H - y0) / flights, la = K.back - 6.6, lb = K.back - 1.3, w = out - 0.5;
        for (let i = 0; i < flights; i++) {
          const d = 0.62 + (i % 2) * 0.95, y = y0 + i * dh, [a, z] = i % 2 ? [la, lb] : [lb, la];
          S.beam(q(d, a, y), q(d, z, y + dh), 0.88, 0.24, 0.24, SM.PAINT, style.shell);
          const [m0, m1] = z === la ? [la - 1.1, la] : [lb, lb + 1.1];
          S.quad(q(0.1, m0, y + dh), q(w, m0, y + dh), q(w, m1, y + dh), q(0.1, m1, y + dh), SM.CONCRETE, COL.concrete, UP);
          S.quad(q(0.1, m0, y + dh - 0.2), q(w, m0, y + dh - 0.2), q(w, m1, y + dh - 0.2), q(0.1, m1, y + dh - 0.2), SM.PAINT, style.shell, DOWN);
          S.quad(q(w, m0, y + dh - 0.2), q(w, m1, y + dh - 0.2), q(w, m1, y + dh), q(w, m0, y + dh), SM.PAINT, style.shell, hint);
        }
        const g0 = la - 1.2, g1 = lb + 1.2, h1 = H + 1.15;
        G.quad(q(w, g0, y0), q(w, g1, y0), q(w, g1, h1), q(w, g0, h1), SM.PANE, [1, 1, 1], hint);
        for (const [l, side] of [[g0, toT(k)], [g1, away(k)]]) G.quad(q(0.05, l, y0 + (l === g0 ? 0 : 2.4)), q(w, l, y0 + (l === g0 ? 0 : 2.4)), q(w, l, h1), q(0.05, l, h1), SM.PANE, [1, 1, 1], side);
        for (let i = 0; i <= 4; i++) { const l = g0 + (g1 - g0) * i / 4; S.beam(q(w, l, y0), q(w, l, h1), 0.06, 0.1, 0.1, SM.PAINT, style.strut); }
        S.beam(q(w, g0, h1), q(w, g1, h1), 0.08, 0.1, 0.1, SM.PAINT, style.strut);
      }
    }
    scene.add(S.mb, true, 'grandstand');
    scene.add(G.mb, false, 'grandstand-glass', null, true);
    scene.add(C.mb, false, 'grandstand-seats');
    scene.add(F.mb, false, 'grandstand-crowd', { far: CROWD_LOD.far });
    scene.add(Pn.mb, false, 'grandstand-people', { near: CROWD_LOD.near });
  }
}

export { KINDS, cornerKind, planGrandstands, straightStand, gsWorld, gsOutline, buildStand };
