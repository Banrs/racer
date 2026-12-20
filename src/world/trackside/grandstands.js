// Grandstands of the second circuit: a few buildings in one architectural language, placed where the mapped stands
// say spectators sit. Each building is a cross-section swept along the track: its front line follows the track at a
// set distance (constant, or drifting linearly to follow the mapped stands round a corner) and its floor follows the
// track's grade, so tier lines, glazing and roof edge run parallel to the track surface with no steps.
// Kinds (sections in l metres back from the front, h metres above the floor):
//  main     lower tier, a double-height glazed hospitality level, a steeper upper tier cantilevered over the lower
//           one, and one wing roof cantilevered from raking masts and a spine truss behind the stand; optional
//           deeper roof section carrying the main screen and commentary boxes.
//  medium   one generous tier under the same wing at smaller scale.
//  corner   one tier under a lighter wing.
//  terrace  an open tier with a low back wall, glass end screens and a row of light masts.
//  tribune  (first circuit's pit straight) one tier on a podium carrying sponsor boards, under the same wing on
//           upright columns: the whole building fits the 23 m between the apron and the slope behind.
// scaffoldKind(rows) gives an open temporary stand on a clad scaffold (the first circuit's corner stands).
// Seats, seat pans and spectators are cut-out cards (static.js SEATBACK / SEATPAN / FIGURE), one seat per 0.5 m.
// planGrandstands() is plain math (Node tests); buildGrandstands() makes the meshes.
import { SM, CROWD_LOD } from '../../render/static.js';
import { trackCoords } from './footprints.js';
import { SIGNS } from './signs.js';
import { UP, DOWN, nrm, hash, lin, GeomBuilder } from '../geom.js';
import { TEAMS } from '../../game/teams.js';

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
  concrete: [0.86, 0.85, 0.82], stone: [0.58, 0.54, 0.48], tread: [0.5, 0.5, 0.49], white: [0.68, 0.68, 0.67], steel: [0.32, 0.33, 0.35],
  dark: [0.015, 0.015, 0.02], fascia: lin('#14213a'), coral: lin('#ff6a45'), roof: [0.6, 0.61, 0.62], soffit: [0.6, 0.61, 0.64], clad: [0.66, 0.66, 0.65],
  lamp: [1.0, 0.95, 0.86], deck: [0.62, 0.61, 0.6], galv: [0.72, 0.72, 0.7],
};

// The Ardennes canopy folds above timber-coloured rafters. The GP
// straight has stayed steel cantilevers, Le Mans a shallow silver lip.
const CANOPY = {
  spa: { cap: lin('#b33430'), reveal: lin('#412b26'), lining: lin('#d8ae80'), rib: lin('#865736'), fold: 1.32 },
  nurburgring24h: { cap: lin('#e1e5e8'), reveal: lin('#b31e2e'), lining: lin('#929da6'), rib: lin('#364451'), stays: true },
  sarthe: { cap: lin('#e4e8eb'), reveal: lin('#10529b'), lining: lin('#c4ccd2'), rib: lin('#455566'), fold: .38 },
};

// Sections. tiers: rows of going GO from l0, the first tread one rise above h0; front: l of an upper tier's fascia
// (soffit: its underside). roof (see roofPlan): leading edge lf, underside heights bot0 (back) / bot1 (front), least
// depth th0 at the back, th1 at the leading edge, upturn up. screen: the glass end screen's top line. depth: back of
// the deck behind the stand. ribbon: an LED ribbon on the roof's leading edge.
const KINDS = {
  main: {
    tiers: [{ l0: 2.0, h0: 0, n: 16, rise: 0.4 }, { l0: 11.2, h0: 15.0, n: 24, rise: 0.5, front: 10.0, soffit: 13.6 }],
    hosp: { l: 15.2, h0: 6.4, h1: 13.6 }, back: 31.6, facade: 29.6,
    roof: { lf: -2.5, bot0: 30.2, bot1: 30.9, th0: 2.8, th1: 0.4, up: 0.9 },
    screen: [[0, 1.1], [10, 5.6], [10, 16.3], [31.6, 28.6]], depth: 44, vom: [[1, 0, 6, 10], [3, 1, 8, 13]], cores: 12,
  },
  medium: {
    tiers: [{ l0: 2.0, h0: 0, n: 28, rise: 0.46 }], back: 25.6, facade: 16.2,
    roof: { lf: -1.5, bot0: 16.9, bot1: 17.6, th0: 2.0, th1: 0.3, up: 0.5 },
    screen: [[0, 1.1], [24.4, 14.2], [25.6, 14.3]], depth: 34, vom: [[1, 0, 10, 15]], cores: 8,
  },
  corner: {
    tiers: [{ l0: 2.0, h0: 0, n: 20, rise: 0.44 }], back: 19.2, facade: 10.2,
    roof: { lf: 1.0, bot0: 12.4, bot1: 13.0, th0: 1.4, th1: 0.25, up: 0.3 },
    screen: [[0, 1.1], [18.0, 10.1], [19.2, 10.2]], depth: 26, vom: [[1, 0, 7, 11]], cores: 0,
  },
  terrace: {
    tiers: [{ l0: 1.6, h0: 0, n: 14, rise: 0.42 }], back: 13.6, facade: 7.0, roof: null,
    screen: [[0, 1.1], [12.8, 7.2], [13.6, 7.2]], depth: 17, vom: [], cores: 0, masts: true,
  },
  tribune: {
    tiers: [{ l0: 1.5, h0: 2.2, n: 24, rise: 0.44 }], back: 21.9, facade: 14.6, boards: true,
    roof: { lf: -2.6, bot0: 15.4, bot1: 16.3, th0: 1.7, th1: 0.3, up: 0.5 },
    screen: [[0, 3.3], [20.7, 13.9], [21.9, 14.0]], depth: 22.9, vom: [[1, 0, 8, 13]], cores: 0,
  },
  // the pit grandstand of the 2030s venues (trackside.js pitStand): one steep tier on the roof of the pit building,
  // its front cantilevered `raised.over` metres out over the pit lane (a soffit with downlights under it, an LED
  // ribbon on its fascia) and its roof cantilevered on to the line of the pit wall, as at Shanghai, Jeddah and Madrid.
  // (Its floods are the pit straight's own, on the roof's leading edge: floods: false.)
  pit: {
    tiers: [{ l0: 1.2, h0: 0, n: 14, rise: 0.5 }], back: 14.2, facade: 8.6, skirt: 0.3, raised: { over: 9.2 }, floods: false, ribbon: true,
    roof: { lf: -6.2, bot0: 10.4, bot1: 11.4, th0: 1.2, th1: 0.6, up: 0.7 },
    screen: [[0, 1.1], [13.2, 8.2], [14.2, 8.3]], depth: 26, vom: [[1, 0, 6, 10]], cores: 0,
  },
};
// A permanent stand of the 2030s venues in place of a scaffold one (trackside.js cornerStand): `rows` rows on a podium
// carrying LED boards toward the track, under a knife-edge roof on slim columns, a covered concourse behind.
function permanentKind(rows) {
  const rise = 0.45, top = 2.0 + rows * rise, back = 1.4 + rows * GO + 1.0;
  return { tiers: [{ l0: 1.4, h0: 2.0, n: rows, rise }], back, facade: top + 1.0, boards: true, skirt: 3, ribbon: true,
    roof: { lf: -1.8, bot0: top + 3.4, bot1: top + 4.4, th0: 1.0, th1: 0.5, up: 0.5 },
    screen: [[0, 3.1], [back - 1.2, top + 1.2], [back, top + 1.3]], depth: back + 5, vom: rows >= 12 ? [[1, 0, 4, 8]] : [], cores: 0 };
}
function scaffoldKind(rows) {
  const top = 1.6 + rows * 0.4, back = 0.9 + rows * GO + 0.5;
  return { tiers: [{ l0: 0.9, h0: 1.6, n: rows, rise: 0.4 }], back, facade: top + 1.1, roof: null, scaffold: true, skirt: 6,
    screen: [[0, 2.7], [back - 0.5, top + 1.1], [back, top + 1.1]], depth: back + 0.3, vom: [], cores: 0 };
}
const FLOOR = 0.6;                          // floor above the track's height beside it

// ---- planning -------------------------------------------------------------------------------------------------
// P: { stands (mapped outlines), margin, buildings: [{ name, kind, side, s: [s0, s1], dF?, fit?, feature? }] }
// Each building: { name, K, side, sg, s0, s1, nb, st: [{ s, x, z, ax, az, y (floor), g (ground), dF }], feature }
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
  if (b.dF != null) d0 = d1 = b.dF;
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
  const dF = (s) => d0 + (d1 - d0) * (s - s0) / (s1 - s0);
  let lift = 0;
  for (let s = s0 - 3; s <= s1 + 3; s += 1) lift = Math.max(lift, wall(s) + margin + 0.5 - dF(Math.min(s1, Math.max(s0, s))));
  d0 += lift; d1 += lift;
  // stations every bay along the front
  const front = (s) => { const f = track.frame(track.wrapS(s), {}), d = d0 + (d1 - d0) * (s - s0) / (s1 - s0); return { f, d, x: f.x + f.lx * sg * d, z: f.z + f.lz * sg * d }; };
  let len = 0;
  for (let s = s0, p = front(s0); s < s1; s += 2) { const q = front(Math.min(s1, s + 2)); len += Math.hypot(q.x - p.x, q.z - p.z); p = q; }
  const nb = Math.max(2, Math.round(len / BAY)), st = [];
  for (let k = 0; k <= nb; k++) {
    const s = s0 + (s1 - s0) * k / nb, F = front(s);
    st.push({ s, x: F.x, z: F.z, ax: F.f.lx * sg, az: F.f.lz * sg, y: F.f.y + FLOOR, g: F.f.y, dF: F.d });
  }
  return { name: b.name, K, side: b.side, sg, s0, s1, nb, st, feature: b.feature ?? null, venue: track.id };
}

// A straight building laid out from a frame F ({ x, y, z, tx, tz, lx, lz, gy? }: +l away from the track) between
// a0 and a1 along its tangent, its front `front` metres out; sg: +1 left of the track, -1 right.
function straightStand(F, a0, a1, front, K, name, sg = 1) {
  const nb = Math.max(2, Math.round((a1 - a0) / BAY)), st = [];
  for (let k = 0; k <= nb; k++) {
    const a = a0 + (a1 - a0) * k / nb, g = F.y + (F.gy || 0) * a;
    st.push({ s: a, x: F.x + F.tx * a + F.lx * front, z: F.z + F.tz * a + F.lz * front, ax: F.lx, az: F.lz, y: g + FLOOR, g, dF: front });
  }
  return { name, K, side: sg > 0 ? 0 : 1, sg, s0: a0, s1: a1, nb, st, feature: null };
}

// World point of building B at fractional station k, l metres back from the front, h above the floor.
function gsWorld(B, k, l, h = 0) {
  const i = Math.max(0, Math.min(B.nb - 1, Math.floor(k))), f = k - i, a = B.st[i], b = B.st[i + 1];
  const ax = a.ax + (b.ax - a.ax) * f, az = a.az + (b.az - a.az) * f, n = Math.hypot(ax, az);
  return [a.x + (b.x - a.x) * f + ax / n * l, a.y + (b.y - a.y) * f + h, a.z + (b.z - a.z) * f + az / n * l];
}

// Ground outline [[x, z] ...] of stations k0..k1 from l0 to l1 (for terrain platforms and tests).
function gsOutline(B, k0, k1, l0, l1) {
  const out = [];
  for (let k = k0; k <= k1; k++) { const p = gsWorld(B, k, l0); out.push([p[0], p[2]]); }
  for (let k = k1; k >= k0; k--) { const p = gsWorld(B, k, l1); out.push([p[0], p[2]]); }
  return out;
}

// ---- geometry -----------------------------------------------------------------------------------------------------
const newG = () => new GeomBuilder(8192, 16384);

// Roofs as the stands of the 2020s are roofed: no masts, backstays or spine trusses over the skyline, but one
// knife-edge plane whose cantilever trusses (one every second bay) are inside its depth. It is deepest over its main
// column line, just behind the stand's back wall (lc), where it is a ninth as deep as its cantilever (steel
// cantilever roofs run 1/8 to 1/12), tapers to a thin leading edge, and runs back over the deck behind the stand to
// tie-down columns at the deck's edge (lb), the back span that balances it.
const NJ = 8;
function roofPlan(K) {
  const R = K.roof, lb = K.depth - 0.3, lc = K.back + 0.6;
  return { lb, lc, thC: Math.max(R.th0, (lc - R.lf) / 9), tc: (lb - lc) / (lb - R.lf) };
}
// Underside height and depth of the roof at fraction t from its back (0) to its leading edge (1), above the floor.
function roofSection(K, RP, t) {
  const R = K.roof;
  const th = t <= RP.tc ? RP.thC * (0.72 + 0.28 * t / RP.tc) : R.th1 + (RP.thC - R.th1) * Math.pow((1 - t) / (1 - RP.tc), 1.15);
  return { bot: R.bot0 + (R.bot1 - R.bot0) * t + R.up * t * t, th };
}
// Where the floodlight housings under the leading edge hang (in a full-width bay): l back from the front, h above the floor.
function floodMount(K) {
  const RP = roofPlan(K), t = 1 - 0.4 / NJ;
  return { l: RP.lb + (K.roof.lf - RP.lb) * t, h: roofSection(K, RP, t).bot - 0.1 };
}

// Everything for one building. Chunks of 8 bays (solid with shadows; seat and spectator cards without).
function buildStand(scene, lights, B, seed) {
  const K = B.K, R = K.roof, nb = B.nb, hp = K.tiers[0].h0, DEEP = FLOOR + (K.skirt || 1.5);
  const finish = R && CANOPY[B.venue];
  const W = (k, l, h) => gsWorld(B, k, l, h);
  const Tk = (k) => { const i = Math.max(0, Math.min(nb - 1, Math.floor(k))), a = B.st[i], b = B.st[i + 1]; return nrm([b.x - a.x, 0, b.z - a.z]); };
  const Ak = (k) => { const a = W(k, 0, 0), b = W(k, 1, 0); return [b[0] - a[0], 0, b[2] - a[2]]; };
  const P = (k, du, l, h) => { const p = W(k, l, h), t = Tk(k); return [p[0] + t[0] * du, p[1], p[2] + t[2] * du]; };
  const strip = (g, k0, k1, l0, h0, l1, h1, mat, col, hint, uv) => g.quad(W(k0, l0, h0), W(k1, l0, h0), W(k1, l1, h1), W(k0, l1, h1), mat, col, hint, uv);
  const toT = (k) => { const a = Ak(k); return [-a[0], 0, -a[2]]; };
  const away = (k) => Ak(k);
  const box = (g, k, du0, du1, l0, l1, h0, h1, mat, col, skip = 'b') => {
    const o = W(k, 0, 0), t = Tk(k), a = Ak(k);
    g.box({ x: o[0], y: o[1], z: o[2], tx: t[0], tz: t[2], lx: a[0], lz: a[2] }, du0, du1, l0, l1, h0, h1, mat, col, skip);
  };
  // row bookkeeping: global row ids and fractions across the building's rows
  const rows = [];
  K.tiers.forEach((T, ti) => { for (let r = 0; r < T.n; r++) rows.push({ ti, r, l: T.l0 + r * GO, h: T.h0 + (r + 1) * T.rise, rise: T.rise, last: r === T.n - 1 }); });
  rows.forEach((w, i) => { w.id = i; w.frac = 0.02 + 0.96 * i / Math.max(1, rows.length - 1); });
  const Lseats = nb * SEATS, tb = Math.max(1, Math.round(Lseats / 16)) / 255;
  // the deeper roof section over the line (main): 0..1 by station
  const feat = (k) => {
    if (!B.feature) return 0;
    const s = B.st[Math.max(0, Math.min(nb, Math.round(k)))].s, [fa, fb] = B.feature;
    return Math.max(0, Math.min(1, (s - fa) / BAY + 1, (fb - s) / BAY + 1));
  };
  const featBay = (k) => feat(k) > 0.99 && feat(k + 1) > 0.99;
  // roof profile at station k: points j = 0 (back, over the deck's edge) .. NJ (leading edge); rake at both ends
  const RP = R ? roofPlan(K) : null;
  const roofAt = (k) => {
    const dEnd = Math.min(k, nb - k) * BAY, rake = Math.max(0, 1 - dEnd / (3 * BAY)), fe = feat(k);
    const lf = R.lf + rake * rake * (finish ? 5 : 15), out = [];
    const ridge = finish?.fold ? finish.fold * (1 - Math.abs(k % 4 - 2) / 2) : 0;
    for (let j = 0; j <= NJ; j++) {
      const t = j / NJ, l = RP.lb + (lf - RP.lb) * t, p = roofSection(K, RP, t);
      out.push({ l, bot: p.bot - fe * 1.6 * t + ridge*t, top: p.bot + p.th + ridge*t, t });
    }
    return out;
  };
  // the roof's underside at station k, l metres back from the front
  const botAt = (k, l) => {
    const A = roofAt(k);
    for (let j = 0; j < NJ; j++) if (l <= A[j].l && l >= A[j + 1].l) return A[j].bot + (A[j + 1].bot - A[j].bot) * (A[j].l - l) / (A[j].l - A[j + 1].l);
    return l > A[0].l ? A[0].bot : A[NJ].bot;
  };
  const lastRow = (ti) => rows.filter((w) => w.ti === ti).pop();
  for (let c0 = 0; c0 < nb; c0 += 8) {
    const c1 = Math.min(nb, c0 + 8), S = newG(), G = newG(), C = newG(), F = newG(), Pn = newG();
    for (let k = c0; k < c1; k++) {
      const fa = AISLE / BAY, uvA = k * BAY, uvB = (k + 1) * BAY;
      // base, front walkway, parapet with a glass balustrade
      // (on a podium of height hp, which carries sponsor boards toward the track)
      if (K.raised) {
        // a stand on a building: a white fascia over the edge of the overhang carrying an LED ribbon, a soffit under
        // the overhang with a line of downlights near its edge
        strip(S, k, k + 1, 0, -DEEP, 0, hp + 0.5, SM.PAINT, COL.white, toT(k));
        const t = Tk(k);
        S.sign(W(k + 0.5, -0.04, (hp + 0.5 - DEEP) / 2), [t[0] * B.sg, 0, t[2] * B.sg], BAY - 0.5, (DEEP + hp + 0.5) - 0.3, SIGNS.brand((k >> 1) + seed), [1, 1, 1], SM.LED, toT(k));
        strip(S, k, k + 1, 0, -DEEP, K.raised.over, -DEEP, SM.DECK, [0.73, 0.74, 0.76], DOWN, [uvA, 0, uvB, K.raised.over]);
        strip(S, k, k + 1, 0.6, -DEEP - 0.01, 0.9, -DEEP - 0.01, SM.LAMP, COL.lamp, DOWN, [2400, 0, 2400, 0]);
      } else strip(S, k, k + 1, 0, -DEEP, 0, hp + 0.5, SM.CONCRETE, hp ? (K.scaffold ? COL.dark : COL.concrete) : COL.stone, toT(k), [uvA, hp + 0.5 + DEEP, uvB, 0]);
      strip(S, k, k + 1, 0, hp + 0.5, 0.25, hp + 0.5, SM.CONCRETE, COL.concrete, UP);
      strip(S, k, k + 1, 0.25, hp + 0.5, 0.25, hp, SM.CONCRETE, COL.concrete, away(k));
      strip(S, k, k + 1, 0.25, hp, K.tiers[0].l0, hp, SM.CONCRETE, COL.tread, UP);
      strip(G, k, k + 1, 0.12, hp + 0.5, 0.12, hp + 1.1, SM.SCREENGLASS, [1, 1, 1], toT(k), [uvA, 0.5, uvB, 1.1]);
      strip(S, k, k + 1, 0.06, hp + 1.12, 0.18, hp + 1.12, SM.PAINT, COL.steel, UP);
      if (!K.scaffold) strip(S, k, k + 1, -0.02, hp - 0.25, -0.02, hp - 0.1, SM.LAMP, finish?.reveal || COL.coral, toT(k), [700, 0, 700, 0]);
      if (K.boards && hp > 1.9) {
        const t = Tk(k);
        S.sign(W(k + 0.5, -0.05, hp - 1.12), [t[0] * B.sg, 0, t[2] * B.sg], BAY - 0.7, 1.5, SIGNS.brand((k >> 1) + seed), [1, 1, 1], SM.LED, toT(k));
      }
      // vomitories in this bay: [bay mod 4, tier, first row, last row]
      const voms = K.vom.filter((v) => k % 4 === v[0]).map((v) => ({ ti: v[1], r0: v[2], r1: v[3], u0: k + 0.5 + fa / 2 - 1.1 / BAY, u1: k + 0.5 + fa / 2 + 1.1 / BAY }));
      for (const w of rows) {
        const l = w.l, h = w.h;
        if (B.feature && w.ti === 1 && w.r >= 19 && featBay(k)) continue;          // commentary boxes take the top rows
        strip(S, k, k + 1, l, h - w.rise, l, h, SM.CONCRETE, COL.tread, toT(k));
        strip(S, k, k + 1, l, h, l + GO, h, SM.CONCRETE, COL.tread, UP);
        // aisle: a half step in the front half of the next row
        if (!w.last) {
          strip(S, k, k + fa, l + GO / 2, h, l + GO / 2, h + w.rise / 2, SM.CONCRETE, COL.concrete, toT(k));
          strip(S, k, k + fa, l + GO / 2, h + w.rise / 2, l + GO, h + w.rise / 2, SM.CONCRETE, COL.concrete, UP);
        }
        // seats and spectators, cut round vomitories
        let segs = [[k + fa, k + 1]];
        for (const v of voms) if (v.ti === w.ti && w.r >= v.r0 && w.r < v.r1) segs = [[k + fa, v.u0], [v.u1, k + 1]];
        const id = [w.id / 255, w.frac, tb];
        for (const [u0, u1] of segs) {
          const s0 = k * SEATS + (u0 - k - fa) / (1 - fa) * SEATS, s1 = k * SEATS + (u1 - k - fa) / (1 - fa) * SEATS;
          strip(C, u0, u1, l + 0.24, h + 0.42, l + 0.6, h + 0.42, SM.SEATPAN, id, UP, [s0, 0, s1, 1]);
          C.quad(W(u0, l + 0.62, h), W(u1, l + 0.62, h), W(u1, l + 0.72, h + 0.92), W(u0, l + 0.72, h + 0.92), SM.SEATBACK, id, toT(k), [s0, 0, s1, 1]);
          F.quad(W(u0, l + 0.47, h), W(u1, l + 0.47, h), W(u1, l + 0.47, h + 1.9), W(u0, l + 0.47, h + 1.9), SM.FIGURE, id, toT(k), [s0, 0, s1, 1.9]);
          addPeople(Pn.mb, s0, s1, (q) => W(k + fa + (q - k * SEATS) / SEATS * (1 - fa), l + 0.45, h), nrm(toT(k)), id);
        }
        // here and there a flag on a pole above the heads
        const fh = hash(seed * 3.7 + k * 7.3 + w.id * 3.1);
        if (fh < 0.016 && !w.last && w.r > 0) {
          const u = k + fa + (0.15 + 0.7 * hash(fh * 91)) * (1 - fa), team = TEAMS[Math.floor(hash(fh * 57) * TEAMS.length)], t = Tk(k), d = hash(fh * 13) < 0.5 ? 1 : -1;
          const foot = W(u, l + 0.5, h + 1.0), top = [foot[0] + t[0] * d * 0.25, foot[1] + 1.9, foot[2] + t[2] * d * 0.25];
          C.beam(foot, top, 0.025, 0.025, 0.025, SM.GALV, COL.galv);
          const q = (u, v) => [top[0] + t[0] * d * u, top[1] - v - u * 0.11, top[2] + t[2] * d * u];
          teamFlag(C, q, toT(k), team, 1.1, 0.68);
        }
      }
      // handrails down the aisle of each tier
      K.tiers.forEach((T, ti) => {
        const a = rows.find((w) => w.ti === ti), topR = B.feature && ti === 1 && featBay(k) ? 18 : T.n - 1;
        const b = rows.find((w) => w.ti === ti && w.r === topR), u = k + fa / 2;
        const p0 = W(u, a.l, a.h + 0.95), p1 = W(u, b.l + GO * 0.5, b.h + 0.95);
        S.beam(p0, p1, 0.05, 0.05, 0.05, SM.PAINT, COL.galv);
        for (let q = 0; q <= 2; q++) { const w = rows.find((x) => x.ti === ti && x.r === Math.round(topR * q / 2)); S.beam(W(u, w.l + 0.4, w.h + w.rise / 2), W(u, w.l + 0.4, w.h + 0.95), 0.04, 0.04, 0.04, SM.PAINT, COL.galv); }
      });
      // vomitory mouths: a dark opening with side walls and a slab level with the row above
      for (const v of voms) {
        const ra = rows.find((w) => w.ti === v.ti && w.r === v.r0), rb = rows.find((w) => w.ti === v.ti && w.r === v.r1);
        const top = rb.h - rb.rise + 0.05;
        strip(S, v.u0, v.u1, ra.l, ra.h - ra.rise, ra.l, top, SM.PAINT, COL.dark, toT(k));
        strip(S, v.u0, v.u1, ra.l, top, rb.l, top, SM.CONCRETE, COL.concrete, UP);
        strip(S, v.u0, v.u1, ra.l - 0.02, top - 0.12, ra.l - 0.02, top, SM.PAINT, COL.white, toT(k));
        for (const u of [v.u0, v.u1]) S.quad(W(u, ra.l, ra.h - ra.rise), W(u, rb.l, rb.h - rb.rise), W(u, rb.l, top), W(u, ra.l, top), SM.CONCRETE, COL.concrete, u === v.u0 ? Tk(k).map((x) => -x) : Tk(k));
      }
      const t0 = K.tiers[0], l0end = lastRow(0).l + GO;
      if (K.hosp) {
        // lower concourse walkway, the double-height glazed level, the upper tier's soffit, fascia and balustrade
        const H = K.hosp, U = K.tiers[1];
        strip(S, k, k + 1, l0end, H.h0, H.l, H.h0, SM.CONCRETE, COL.tread, UP);
        strip(S, k, k + 1, H.l, H.h0, H.l, H.h1, SM.CURTAIN, [hash(seed + k * 0.37), 0.36, 0], toT(k), [uvA, 0, uvB, H.h1 - H.h0]);
        strip(S, k, k + 1, U.front, U.soffit, H.l, U.soffit, SM.DECK, COL.soffit, DOWN);
        strip(S, k, k + 1, U.front + 1.4, U.soffit - 0.02, U.front + 1.7, U.soffit - 0.02, SM.LAMP, COL.lamp, DOWN, [3000, 0, 3000, 0]);
        strip(S, k, k + 1, U.front, U.soffit, U.front, U.h0 + 0.4, SM.CLAD, COL.clad, toT(k), [uvA, 0, uvB, U.h0 + 0.4 - U.soffit]);
        if (k % 4 !== 3) {
          const t = Tk(k);
          S.sign(W(k + 0.5, U.front - 0.04, (U.soffit + U.h0 + 0.4) / 2 + 0.1), [t[0] * B.sg, 0, t[2] * B.sg], 6.4, 0.95, SIGNS.brand((k >> 2) + seed + 2), [1, 1, 1], SM.LED, toT(k));
        }
        strip(S, k, k + 1, U.front - 0.02, U.soffit + 0.35, U.front - 0.02, U.soffit + 0.5, SM.LAMP, COL.lamp, toT(k), [1600, 0, 1600, 0]);
        strip(S, k, k + 1, U.front, U.h0 + 0.4, U.front + 0.25, U.h0 + 0.4, SM.CONCRETE, COL.concrete, UP);
        strip(S, k, k + 1, U.front + 0.25, U.h0 + 0.4, U.front + 0.25, U.h0, SM.PAINT, COL.white, away(k));
        strip(S, k, k + 1, U.front + 0.25, U.h0, U.l0, U.h0, SM.CONCRETE, COL.tread, UP);
        strip(G, k, k + 1, U.front + 0.12, U.h0 + 0.4, U.front + 0.12, U.h0 + 1.1, SM.SCREENGLASS, [1, 1, 1], toT(k), [uvA, 0.4, uvB, 1.1]);
        strip(S, k, k + 1, U.front + 0.06, U.h0 + 1.12, U.front + 0.18, U.h0 + 1.12, SM.PAINT, COL.steel, UP);
        if (hash(seed + k * 5.3) < 0.22) {
          // a banner hung over the balustrade
          const team = TEAMS[Math.floor(hash(seed + k * 1.7) * TEAMS.length)], u0 = k + 0.2 + 0.3 * hash(k * 3.3), u1 = u0 + 0.42;
          S.quad(W(u0, U.front - 0.05, U.h0 + 0.3), W(u1, U.front - 0.05, U.h0 + 0.3), W(u1, U.front + 0.08, U.h0 + 1.1), W(u0, U.front + 0.08, U.h0 + 1.1), SM.CLOTH, lin(team.primary).map((v) => v * 0.75 + 0.01), toT(k));
        }
        if (featBay(k)) {
          // commentary boxes in place of the top rows
          const w = rows.find((x) => x.ti === 1 && x.r === 19), lb = w.l;
          strip(S, k, k + 1, lb, w.h - w.rise, lb, R.bot0 - 0.4, SM.CURTAIN, [hash(seed + k), 0.26, 0], toT(k), [uvA, 0, uvB, R.bot0 - 0.4 - w.h + w.rise]);
          strip(S, k, k + 1, lb, R.bot0 - 0.4, K.back, R.bot0 - 0.4, SM.DECK, COL.soffit, DOWN);
        }
      } else {
        strip(S, k, k + 1, l0end, lastRow(0).h, K.back, lastRow(0).h, SM.CONCRETE, COL.tread, UP);
      }
      // back: walkway, inner face (offset by wall thickness from outer face to avoid z-fighting), glazed facade with fins, deck behind
      const top = rows[rows.length - 1].h, tl = rows[rows.length - 1].l + GO;
      if (K.hosp) strip(S, k, k + 1, tl, top, K.back - 0.15, top, SM.CONCRETE, COL.tread, UP);
      const innerTop = R ? botAt(k, K.back) - 0.05 : K.facade;
      strip(S, k, k + 1, K.back - 0.15, top, K.back - 0.15, innerTop, SM.CONCRETE, COL.concrete, toT(k));
      if (R) {
        strip(S, k, k + 1, K.back, 0, K.back, K.facade, SM.CURTAIN, [hash(seed + k * 1.3 + 4), 0.36, 0], away(k), [uvA, 0, uvB, K.facade]);
        strip(S, k, k + 1, K.back, K.facade, K.back, innerTop, SM.CONCRETE, COL.concrete, away(k));
        for (let q = 0; q < 3; q++) box(S, k + (q + 0.5) / 3, -0.12, 0.12, K.back, K.back + 0.7, -0.2, K.facade, SM.PAINT, COL.white);
      } else strip(S, k, k + 1, K.back, -DEEP, K.back, K.facade, K.scaffold ? SM.PAINT : SM.CONCRETE, K.scaffold ? COL.fascia : COL.concrete, away(k));
      strip(S, k, k + 1, K.back + 0.05, 0, K.depth, 0, SM.ASPHALT, COL.deck, UP);
      if (!K.scaffold) strip(S, k, k + 1, K.depth, -DEEP, K.depth, 0, SM.CONCRETE, COL.stone, away(k));
      // stair and lift cores behind the stand, below the roofline
      if (K.cores && k % K.cores === K.cores >> 1 && k + 1 < nb) {
        const h1 = (R ? R.bot0 : K.facade) - 5;
        box(S, k + 0.5, -5, 5, K.back, K.back + 6.5, -FLOOR - 1.5, h1, SM.CONCRETE, COL.concrete);
        const a = away(k + 0.5), q = (du, l, h) => P(k + 0.5, du, l, h);
        S.quad(q(-1.2, K.back + 6.55, 1.5), q(1.2, K.back + 6.55, 1.5), q(1.2, K.back + 6.55, h1 - 1.5), q(-1.2, K.back + 6.55, h1 - 1.5), SM.GLASS, [hash(seed + k), 0.8, 0], a, [0, 0, 2.4, h1 - 3]);
      }
      // flags along the deck edge
      if (k % 2 === 1) {
        const lf = K.depth - 1.2, team = TEAMS[(((seed + k) % TEAMS.length) + TEAMS.length) % TEAMS.length];
        S.beam(W(k + 0.5, lf, 0), W(k + 0.5, lf, 11), 0.1, 0.1, 0.1, SM.GALV, COL.galv);
        teamFlag(S, (u, v) => P(k + 0.5, u, lf + u * 0.1, 10.9 - u * 0.11 - v), away(k), team, 2.85, 1.73);
      }
      if (R) {
        // roof: top skin, soffit with translucent strips, leading edge with its light line, back face
        const A = roofAt(k), Bp = roofAt(k + 1);
        for (let j = 0; j < NJ; j++) {
          const a0 = A[j], a1 = A[j + 1], b0 = Bp[j], b1 = Bp[j + 1];
          S.quad(W(k, a0.l, a0.top), W(k + 1, b0.l, b0.top), W(k + 1, b1.l, b1.top), W(k, a1.l, a1.top), SM.ROOF, COL.roof, UP);
          S.quad(W(k, a0.l, a0.bot), W(k + 1, b0.l, b0.bot), W(k + 1, b1.l, b1.bot), W(k, a1.l, a1.bot), SM.SOFFIT, finish?.lining || COL.soffit, DOWN, [uvA, a0.l, uvB, a1.l]);
        }
        // Bottom flanges follow the roof profile. Shorter sections at the
        // leading edge leave the floodlight rail clear.
        if (k > 0) for (let j = 0; j < NJ; j += 2) {
          const p = A[j], q = A[j + 2];
          const h = (finish ? .72 : .38) * (1 - .55 * j / NJ);
          S.beam(W(k, p.l, p.bot - h * 0.43), W(k, q.l, q.bot - (h - 0.05) * 0.43),
            0.24, h, h - 0.05, SM.PAINT, finish?.rib || [0.21, 0.235, 0.26]);
        }
        const ea = A[NJ], eb = Bp[NJ];
        S.quad(W(k, ea.l, ea.bot - 0.05), W(k + 1, eb.l, eb.bot - 0.05), W(k + 1, eb.l, eb.top), W(k, ea.l, ea.top), SM.PAINT, finish?.cap || COL.white, toT(k));
        if (finish) {
          // Recessed fascia, continuous bottom chord and open diagonals.
          const lip = (u, h) => {
            const e = u === k ? ea : eb;
            return W(u, e.l + .38, e.bot - h);
          };
          S.quad(lip(k, .09), lip(k+1, .09), lip(k+1, .28), lip(k, .28), SM.PAINT, finish.reveal, toT(k));
          const p = lip(k, .67), q = lip(k+1, .67);
          S.beam(p, q, .19, .15, .15, SM.PAINT, finish.rib);
          const centre = p.map((v,i) => .5 * (v + q[i]));
          for (const u of [k,k+1]) S.beam(centre, lip(u, .05), .1, .095, .095, SM.PAINT, finish.rib);
          if (finish.stays && k % 4 === 2) {
            const tip = W(k, RP.lc + 1.6, R.bot1 + RP.thC + 6.4);
            S.beam(W(k, RP.lc, R.bot0), tip, .58, .8, .33, SM.PAINT, finish.cap);
            for (const j of [0,5,7]) {
              const r = A[j];
              S.beam(tip, W(k, r.l, r.top - .04), .11, .11, .11, SM.GALV, COL.galv);
            }
          }
        }
        S.quad(W(k, ea.l + 0.05, ea.bot - 0.06), W(k + 1, eb.l + 0.05, eb.bot - 0.06), W(k + 1, eb.l + 0.5, eb.bot - 0.02), W(k, ea.l + 0.5, ea.bot - 0.02), SM.LAMP, COL.lamp, DOWN, [2600, 0, 2600, 0]);
        if (K.ribbon && !finish && Math.abs(ea.l - eb.l) < 0.5) {
          // an LED ribbon along the leading edge: the circuit's name and the game's wordmark in turn
          const t = Tk(k), h = Math.min(ea.top - ea.bot - 0.12, (BAY - 0.3) / 16);
          S.sign(W(k + 0.5, ea.l - 0.03, (ea.bot + ea.top) / 2), [t[0] * B.sg, 0, t[2] * B.sg], h * 16, h, k % 2 ? SIGNS.circuit : SIGNS.wordmark, [1, 1, 1], SM.LED, toT(k));
        }
        S.quad(W(k, A[0].l, A[0].bot), W(k + 1, Bp[0].l, Bp[0].bot), W(k + 1, Bp[0].l, Bp[0].top), W(k, A[0].l, A[0].top), SM.PAINT, COL.fascia, away(k));
        // floodlight housings under the leading edge, aimed at the track
        {
          const l = (ea.l + eb.l) * .5 + (finish ? 1.35 : (A[NJ-1].l - ea.l) * .4);
          const hh = botAt(k+.5,l) - (finish ? .3 : .1);
          if (finish) box(S,k+.5,-.19,.19,l-.16,l+.16,hh-.01,hh+.36,SM.GALV,COL.galv,'bt');
          box(S, k + 0.5, -0.8, 0.8, l - 0.4, l + 0.4, hh - 0.6, hh, SM.PAINT, COL.dark, '');
          S.quad(P(k + 0.5, -0.7, l - 0.42, hh - 0.55), P(k + 0.5, 0.7, l - 0.42, hh - 0.55), P(k + 0.5, 0.7, l - 0.42, hh - 0.1), P(k + 0.5, -0.7, l - 0.42, hh - 0.1), SM.LAMP, COL.lamp, toT(k), [60000, 0, 60000, 0]);
          if (k % 4 === 2 && K.floods !== false) lights.push({ pos: W(k + 0.5, l - 0.6, hh - 0.6), at: W(k + 0.5, -B.st[k].dF * 0.85, -FLOOR), color: [1.0, 0.95, 0.88], cd: 650000, range: 90, outer: 56 });
        }
        // bowl lights under the roof onto the seats
        if (k % 4 === 0) {
          const up = K.hosp ? K.tiers[1] : t0, lt = (up.l0 + lastRow(K.hosp ? 1 : 0).l) / 2, hb = botAt(k + 0.5, lt) - 0.6;
          lights.push({ pos: W(k + 0.5, lt - 2, hb), at: W(k + 0.5, lt, up.h0 + (lastRow(K.hosp ? 1 : 0).h - up.h0) / 2), color: [1.0, 0.9, 0.78], cd: 24000, range: 28, outer: 72 });
          if (K.hosp) lights.push({ pos: W(k + 0.5, K.tiers[1].front + 1.5, K.tiers[1].soffit - 0.3), at: W(k + 0.5, 7, 3), color: [1.0, 0.9, 0.78], cd: 9000, range: 18, outer: 70 });
        }
        // slim columns every second station: the main line just behind the stand's back wall, and the tie-down
        // columns at the back of the deck (the cantilever trusses are inside the roof's depth)
        if (k % 2 === 0) columns(S, k);
      }
      if (K.masts && k % 3 === 1) {
        // light masts behind an open terrace
        const lm = K.back + 0.8;
        S.beam(W(k + 0.5, lm, 0), W(k + 0.5, lm, 17), 0.35, 0.35, 0.25, SM.GALV, COL.galv);
        box(S, k + 0.5, -1.3, 1.3, lm - 0.6, lm - 0.2, 15.8, 17.6, SM.PAINT, COL.dark, '');
        S.quad(P(k + 0.5, -1.2, lm - 0.62, 15.9), P(k + 0.5, 1.2, lm - 0.62, 15.9), P(k + 0.5, 1.2, lm - 0.62, 17.5), P(k + 0.5, -1.2, lm - 0.62, 17.5), SM.LAMP, COL.lamp, toT(k), [50000, 0, 50000, 0]);
        lights.push({ pos: W(k + 0.5, lm - 1, 16.5), at: W(k + 0.5, -B.st[k].dF * 0.7, 0), color: [1.0, 0.95, 0.88], cd: 90000, range: 60, outer: 60 });
      }
    }
    scene.add(S.mb, true, 'grandstand');
    scene.add(G.mb, false, 'grandstand-glass');
    scene.add(C.mb, false, 'grandstand-seats');
    scene.add(F.mb, false, 'grandstand-crowd', { far: CROWD_LOD.far });
    scene.add(Pn.mb, false, 'grandstand-people', { near: CROWD_LOD.near });
  }
  function columns(S, k) {
    for (const [l, r] of [[RP.lc, 0.26], [RP.lb - 0.5, 0.17]]) S.beam(W(k, l, -0.2), W(k, l, botAt(k, l) + 0.05), r * 2, r * 2, r * 2, SM.PAINT, COL.white);
  }
  // ends: glass end screens over the section (non-shadow, clipped above solid podium/hospitality walls), base, roof end caps, last mast, main screen
  const E = newG(), EG = newG();
  const T0 = K.tiers[0], lt0 = T0.l0 + T0.n * GO, ht0 = hp + T0.n * T0.rise;
  const podH = (l) => (!hp ? 0 : l <= T0.l0 ? hp : l >= lt0 ? ht0 : hp + (ht0 - hp) * (l - T0.l0) / (lt0 - T0.l0));
  for (const [k, sgn] of [[0, -1], [nb, 1]]) {
    const t = Tk(k), hint = [t[0] * sgn, 0, t[2] * sgn], pts = K.screen;
    for (let i = 0; i + 1 < pts.length; i++) {
      const [la, ha] = pts[i], [lb, hb] = pts[i + 1];
      if (lb - la < 0.05) continue;
      const b0 = K.hosp && ha >= K.tiers[1].soffit ? K.tiers[1].soffit : podH(la);
      const b1 = K.hosp && hb >= K.tiers[1].soffit ? K.tiers[1].soffit : podH(lb);
      EG.quad(W(k, la, b0), W(k, lb, b1), W(k, lb, hb), W(k, la, ha), SM.SCREENGLASS, [1, 1, 1], hint, [la, b0, lb, hb]);
      E.quad(W(k, la, ha), W(k, lb, hb), W(k, lb, hb + 0.12), W(k, la, ha + 0.12), SM.PAINT, COL.steel, hint);
    }
    if (K.hosp) EG.quad(W(k, 10, 0), W(k, K.hosp.l, 0), W(k, K.hosp.l, K.hosp.h0), W(k, 10, K.hosp.h0), SM.SCREENGLASS, [1, 1, 1], hint, [10, 0, K.hosp.l, K.hosp.h0]);
    E.quad(W(k, 0, -DEEP), W(k, K.depth, -DEEP), W(k, K.depth, 0), W(k, 0, 0), K.scaffold ? SM.PAINT : SM.CONCRETE, K.scaffold ? COL.dark : COL.stone, hint);
    if (hp) {
      // the podium's end wall up to the line of the tier
      const wm = K.scaffold ? SM.PAINT : SM.CONCRETE, wc = K.scaffold ? COL.dark : COL.concrete;
      E.quad(W(k, 0, 0), W(k, T0.l0, 0), W(k, T0.l0, hp), W(k, 0, hp), wm, wc, hint);
      E.quad(W(k, T0.l0, 0), W(k, lt0, 0), W(k, lt0, ht0), W(k, T0.l0, hp), wm, wc, hint);
      if (K.back > lt0) E.quad(W(k, lt0, 0), W(k, K.back, 0), W(k, K.back, ht0), W(k, lt0, ht0), wm, wc, hint);
    }
    if (K.hosp) E.quad(W(k, K.hosp.l, K.hosp.h0), W(k, K.back, K.hosp.h0), W(k, K.back, K.tiers[1].soffit), W(k, K.hosp.l, K.tiers[1].soffit), SM.CURTAIN, [0.3, 0.36, 0], hint, [K.hosp.l, 0, K.back, K.tiers[1].soffit - K.hosp.h0]);
    if (R) {
      const A = roofAt(k);
      for (let j = 0; j < NJ; j++) E.quad(W(k, A[j].l, A[j].bot), W(k, A[j + 1].l, A[j + 1].bot), W(k, A[j + 1].l, A[j + 1].top), W(k, A[j].l, A[j].top), SM.PAINT, COL.white, hint);
      if (k === nb) columns(E, k);
    }
  }
  if (B.feature && R) {
    // the main screen hung under the deeper roof section over the line
    const [fa, fb] = B.feature, ks = B.st.findIndex((s) => s.s >= (fa + fb) / 2), A = roofAt(ks);
    const j = NJ - 1, l = A[j].l + (A[NJ].l - A[j].l) * 0.3, hb = A[j].bot + (A[NJ].bot - A[j].bot) * 0.3, Wd = 26, Hd = 8;
    const q = (du, dl, h) => P(ks, du, l + dl, h), n = toT(ks);
    for (const du of [-9, 9]) E.beam(q(du, 0.6, hb - 0.6), q(du, 0.6, hb + 0.2), 0.3, 0.3, 0.3, SM.PAINT, COL.steel);
    E.quad(q(-Wd / 2 - 0.4, 0, hb - Hd - 1), q(Wd / 2 + 0.4, 0, hb - Hd - 1), q(Wd / 2 + 0.4, 0, hb - 0.4), q(-Wd / 2 - 0.4, 0, hb - 0.4), SM.PAINT, COL.dark, n);
    E.quad(q(-Wd / 2 - 0.4, 1.2, hb - Hd - 1), q(Wd / 2 + 0.4, 1.2, hb - Hd - 1), q(Wd / 2 + 0.4, 1.2, hb - 0.4), q(-Wd / 2 - 0.4, 1.2, hb - 0.4), SM.PAINT, COL.fascia, away(ks));
    const face = (u0, u1, h0, h1, col, nits, dl = -0.05) => E.quad(q(u0, dl, h0), q(u1, dl, h0), q(u1, dl, h1), q(u0, dl, h1), SM.LAMP, col, n, [nits, 1, nits, 1]);
    face(-Wd / 2, Wd / 2, hb - Hd - 0.6, hb - 0.6, [0.02, 0.05, 0.12], 320, -0.03);
    face(-Wd / 2, Wd / 2, hb - 1.9, hb - 0.6, COL.coral, 520);
    for (let r = 0; r < 7; r++) face(-Wd / 2 + 0.6, -Wd / 2 + 6 + 8 * hash(r + 3), hb - 2.6 - r * 0.8, hb - 2.15 - r * 0.8, [0.85, 0.87, 0.9], 450);
    face(2, Wd / 2 - 0.8, hb - Hd + 0.2, hb - 2.4, [0.08, 0.16, 0.3], 380);
  }
  scene.add(E.mb, true, 'grandstand');
  scene.add(EG.mb, false, 'grandstand-glass');
}

// Builds all planned grandstands (P: the circuit's venue.grandstands). Floodlights go to `lights`.
function buildGrandstands(track, scene, lights, P) {
  const plan = planGrandstands(track, P);
  plan.buildings.forEach((B, i) => buildStand(scene, lights, B, i * 17 + 3));
  return plan;
}

export { KINDS, scaffoldKind, permanentKind, planGrandstands, straightStand, gsWorld, gsOutline, buildStand, buildGrandstands, floodMount };
