// The venue's own family of parts, shared by every circuit: a present-day endurance venue a decade on. Pearl shells over
// graphite cores, and blades that taper instead of lattices.
import { SM } from '../../render/static.js';
import { UP, DOWN, lin, pt } from '../geom.js';
import { TEAMS } from '../../game/teams.js';
import { SIGNS } from './signs.js';

const PEARL = [0.74, 0.745, 0.75], GRAPHITE = [0.03, 0.033, 0.038], ALLOY = [0.36, 0.37, 0.39];
const LAMP_FACE = [0.42, 0.41, 0.39];

// A solid with a four-cornered foot and head, each corner [a, l, h] in frame F, listed around. skip: 'b' foot, 't' head.
function taper(B, F, foot, head, mat, col, skip = '') {
  const w = (c) => pt(F, c[0], c[1], c[2]);
  const mid = [0, 1, 2].map((k) => [...foot, ...head].reduce((sum, c) => sum + c[k], 0) / 8), m = w(mid);
  const face = (a, b, c, d) => {
    const q = [a, b, c, d].map(w);
    B.quad(...q, mat, col, [0, 1, 2].map((k) => (q[0][k] + q[1][k] + q[2][k] + q[3][k]) / 4 - m[k]));
  };
  for (let i = 0; i < 4; i++) { const j = (i + 1) % 4; face(foot[i], foot[j], head[j], head[i]); }
  if (!skip.includes('b')) face(...foot);
  if (!skip.includes('t')) face(...head);
}
const ring = (a0, a1, l0, l1, h) => [[a0, l0, h], [a1, l0, h], [a1, l1, h], [a0, l1, h]];

// A portal over the track in frame F: one folded blade, up from a narrow foot behind each barrier (l = lL and lR, each on
// its own ground, base(l) above F.y), leaning in, bent over a sharp knee and across. Its outside is a pearl shell with a
// crease along the middle, its inside graphite; between H0 and H1 the beam's faces are flat at a = -0.5 and 0.5 for its
// displays. Returns the beam's ends [L0, L1].
function bladePortal(B, F, lL, lR, H0, H1, base = () => 0) {
  const L0 = lR + 0.35, L1 = lL - 0.35, m = (L0 + L1) / 2, bL = base(lL), bR = base(lR);
  for (const [l, b] of [[lL, bL], [lR, bR]]) B.box(F, -0.62, 0.62, l - 0.5, l + 0.5, b - 0.6, b + 0.08, SM.CONCRETE, PEARL);
  // the section round the fold: the inside [l, h] and the outside's crease [l, h], half width a at the inside and outside
  const S = [
    { i: [lR + 0.2, bR + 0.08], o: [lR - 0.16, bR + 0.08], a: 0.34 },
    { i: [L0 + 0.95, H0], o: [L0 - 0.75, H0 + 0.25], a: 0.5 },
    { i: [L0 + 1.35, H0], o: [L0 - 0.1, H1 + 0.34], a: 0.5 },
    { i: [m, H0], o: [m, H1 + 0.5], a: 0.5 },
    { i: [L1 - 1.35, H0], o: [L1 + 0.1, H1 + 0.34], a: 0.5 },
    { i: [L1 - 0.95, H0], o: [L1 + 0.75, H0 + 0.25], a: 0.5 },
    { i: [lL - 0.2, bL + 0.08], o: [lL + 0.16, bL + 0.08], a: 0.34 },
  ];
  // the eaves stand out past the faces: the shell oversails the displays
  const eave = (s, k) => { const t = 0.62; return [s.i[0] + (s.o[0] - s.i[0]) * t, k > 1 && k < 5 ? H1 : s.i[1] + (s.o[1] - s.i[1]) * t]; };
  for (let k = 0; k + 1 < S.length; k++) {
    const [p, q] = [S[k], S[k + 1]], e = eave(p, k), f = eave(q, k + 1), leg = k < 2 || k > 3, w = (s) => s.a + (s.a < 0.5 ? 0.14 : 0.3);
    const mid = [(p.i[0] + q.i[0]) / 2, (p.i[1] + q.i[1]) / 2], out = [(p.o[0] + q.o[0]) / 2 - mid[0], (p.o[1] + q.o[1]) / 2 - mid[1]], away = [F.lx * out[0], out[1], F.lz * out[0]];
    B.quad(pt(F, -p.a, ...p.i), pt(F, p.a, ...p.i), pt(F, q.a, ...q.i), pt(F, -q.a, ...q.i), SM.PAINT, GRAPHITE, away.map((v) => -v));
    for (const sg of [-1, 1]) {
      const n = [F.tx * sg, 0, F.tz * sg], side = n.map((v, i) => v * 1.2 + away[i] / Math.hypot(...away));
      B.quad(pt(F, sg * p.a, ...p.i), pt(F, sg * q.a, ...q.i), pt(F, sg * q.a, ...f), pt(F, sg * p.a, ...e), SM.PAINT, GRAPHITE, n);
      B.quad(pt(F, sg * p.a, ...e), pt(F, sg * q.a, ...f), pt(F, sg * w(q), ...f), pt(F, sg * w(p), ...e), SM.PAINT, leg ? PEARL : [0.5, 0.505, 0.51], away.map((v) => -v));
      B.quad(pt(F, sg * w(p), ...e), pt(F, sg * w(q), ...f), pt(F, 0, ...q.o), pt(F, 0, ...p.o), SM.PAINT, PEARL, side);
    }
  }
  return [L0 + 1.35, L1 - 1.35];
}

// A floodlight mast in its wall frame: a tapering graphite pole that carries two slim LED wings, each six modules
// behind one glass, tipped toward the track. Their lit area and luminance are those of eight 0.8 m floods.
function ledMast(B, F, height) {
  B.pole(F, 0, 0, -5, 0.9, 0.34, 0.33, SM.PAINT, GRAPHITE);
  B.pole(F, 0, 0, 0.9, height - 0.3, 0.3, 0.13, SM.PAINT, ALLOY);
  B.box(F, -0.42, 0.42, -0.42, 0.42, -0.2, 0.12, SM.CONCRETE, PEARL);
  const toTrack = [-F.lx, -0.2, -F.lz];
  for (const h of [height - 1.95, height - 0.75]) {
    B.beam(pt(F, 0, 0.05, h - 0.3), pt(F, 0, -0.4, h), 0.16, 0.22, 0.14, SM.PAINT, GRAPHITE);
    // wing: deepest at its middle, a thin edge at the back
    for (const sg of [-1, 1]) {
      const near = [[0, -0.66, h - 0.34], [0, -0.82, h + 0.34], [0, -0.3, h + 0.3], [0, -0.3, h - 0.1]];
      const far = [[sg * 2.75, -0.7, h - 0.3], [sg * 2.75, -0.82, h + 0.3], [sg * 2.75, -0.58, h + 0.27], [sg * 2.75, -0.58, h - 0.2]];
      taper(B, F, near, far, SM.PAINT, PEARL, 'b');
      for (let k = 0; k < 3; k++) {
        const u0 = sg * (0.07 + k * 0.88), u1 = sg * (0.07 + k * 0.88 + 0.82);
        B.quad(pt(F, u0, -0.69, h - 0.27), pt(F, u1, -0.71, h - 0.27), pt(F, u1, -0.835, h + 0.27), pt(F, u0, -0.835, h + 0.27), SM.LAMP, LAMP_FACE, toTrack, [124000, 0, 124000, 0]);
      }
    }
  }
}

// ---- the venues' buildings: finishes, roof blades, fins ----
// style: pearl all over, larch planks under the roofs and larch fins at Spa, a graphite shell in the Eifel.
// shell, soffit (and the soffit's material), strut: the slim members, fin: the screens.
const WING = { shell: PEARL, soffit: [0.79, 0.795, 0.8], mat: SM.WING, strut: [0.1, 0.105, 0.115], fin: [0.6, 0.605, 0.61] };
const WINGS = {
  spa: { ...WING, soffit: lin('#c9a077'), mat: SM.SOFFIT, fin: lin('#b48a5e') },
  nurburgring24h: { ...WING, shell: [0.085, 0.09, 0.1], soffit: [0.7, 0.705, 0.71], strut: [0.55, 0.555, 0.56], fin: [0.2, 0.207, 0.22] },
};
const wingStyle = (id) => WINGS[id] || WING;

// The clamped uniform cubic B-spline of the control points C, as a function of 0 .. 1.
function bspline(C) {
  const Q = [C[0], C[0], ...C, C.at(-1), C.at(-1)], m = Q.length - 3;
  return (x) => {
    const s = Math.max(0, Math.min(m - 1e-9, x * m)), a = Math.floor(s), u = s - a, v = 1 - u;
    const w = [v * v * v / 6, (3 * u * u * u - 6 * u * u + 4) / 6, (3 * v * v * v - 6 * v * v + 4) / 6, u * u * u / 6];
    return C[0].map((_, d) => w[0] * Q[a][d] + w[1] * Q[a + 1][d] + w[2] * Q[a + 2][d] + w[3] * Q[a + 3][d]);
  };
}
const along = (f, x0, x1, n) => Array.from({ length: n + 1 }, (_, i) => f(x0 + (x1 - x0) * i / n));

// The frames along a straight front F: at(a) is F moved a metres along.
const walk = (F) => (a) => ({ ...F, x: F.x + F.tx * a, y: F.y + (F.gy || 0) * a, z: F.z + F.tz * a });

// A building has one roof, whole from end to end: a single blade, however long. It is a flat diamond in section, creased
// where it is deepest. The crease runs across it from back to front along the building's length and the whole of it
// climbs in one slow S-curve in the direction of travel, so that neither the edge nor the light along the underside is
// ever quite the same, and no line in it breaks. Its last two metres toward the track are glass. At the ends of a building
// it runs on, square, past the last seat.
const BLADE = { T: 1.05, edge: 0.15, nose: 0.24, glass: 2.3, tail: 2.6, end: 2.5 };
// The shape of a blade `length` metres long from its back edge lt to its leading edge lf (metres back from the front) over
// a crease that high. at(u, t), u 0 .. 1 along it and t 0 at the back edge .. 1 at the leading edge:
// { l, h: the underside, d: the depth }.
function bladeShape({ lt, lf, crease, length }) {
  const reach = lt - lf, tg = 1 - BLADE.glass / reach, rise = 0.05 * reach + 0.5, lift = Math.min(2.4, 0.4 + 0.008 * length), T = Math.min(BLADE.T, reach / 17);
  const ease = (u) => { const x = Math.max(0, Math.min(1, u)); return x * x * (3 - 2 * x); }, fold = (u) => 0.22 + 0.36 * ease(u);
  const at = (u, t) => {
    const a = fold(u), e = 1 - 0.3 * Math.abs(2 * u - 1) ** 3, c = crease + lift * (ease(u) - 0.35), D = T * e;
    return {
      l: lt - reach * t, h: t < a ? c + 0.7 * (1 - t / a) : c + rise * Math.pow((t - a) / (1 - a), 1.12),
      d: t < a ? BLADE.edge + (D - BLADE.edge) * t / a : t < tg ? D + (BLADE.nose - D) * (t - a) / (tg - a) : BLADE.nose,
    };
  };
  return { at, fold, tg, reach, lt };
}
// Builds a blade b into S (its glass into the see-through G). X(k, l, h): the world point, k along the building in units
// of `unit` metres; from, to: its two ends; ribs: how many bays its glass edge has. Returns uOf(k), a blade's u at k.
function roofBlade(S, G, X, b, { from, to, unit, steps, ribs, style }) {
  const kOf = (u) => from + (to - from) * u, uOf = (k) => (k - from) / (to - from);
  // (top: 0 the underside, 1 the upper side, more: that much above it)
  const Q = (u, t, top = 0) => { const q = b.at(u, t); return X(kOf(u), q.l, q.h + (top ? q.d + (top - 1) : 0)); };
  const sheet = (t0, t1, m, top, mat, col, hint, u0 = 0, u1 = 1) => {
    const at = (i, j) => { const u = u0 + (u1 - u0) * i / steps, a = t0(u); return [u, a + (t1(u) - a) * j / m]; };
    S.skin(Array.from({ length: steps + 1 }, (_, i) => Array.from({ length: m + 1 }, (_, j) => Q(...at(i, j), top))), mat, col, hint, (i, j) => { const [u, t] = at(i, j); return [kOf(u) * unit, (1 - t) * b.reach]; });
  };
  const zero = () => 0, tg = () => b.tg, o = X(kOf(0.5), 0, 0), f = X(kOf(0.5), 1, 0), away = [f[0] - o[0], 0, f[2] - o[2]], toTrack = away.map((x) => -x);
  sheet(zero, b.fold, 3, 0, style.mat, style.soffit, DOWN); sheet(b.fold, tg, 5, 0, style.mat, style.soffit, DOWN);
  sheet(zero, b.fold, 2, 1, SM.WING, style.shell, UP); sheet(b.fold, tg, 4, 1, SM.WING, style.shell, UP);
  // solar glass over the sunlit slope
  sheet((u) => b.fold(u) + 0.05, () => b.tg - 0.05, 3, 1.05, SM.CLAD, [0.016, 0.021, 0.034], UP, 0.05, 0.95);
  for (const [u, v] of [[0, 0.05], [1, 0.95]]) {
    const p = Q(u, 0), q = Q(v, 0), hint = [p[0] - q[0], 0, p[2] - q[2]], ts = [0, b.fold(u), (b.fold(u) + b.tg) / 2, b.tg];
    for (let i = 0; i < 3; i++) S.quad(Q(u, ts[i]), Q(u, ts[i + 1]), Q(u, ts[i + 1], 1), Q(u, ts[i], 1), SM.PAINT, style.shell, hint);
  }
  for (let i = 0; i < steps; i++) for (const [t, hint] of [[0, away], [b.tg, toTrack]]) S.quad(Q(i / steps, t), Q((i + 1) / steps, t), Q((i + 1) / steps, t, 1), Q(i / steps, t, 1), SM.PAINT, style.shell, hint);
  const mid = (u, t) => { const p = Q(u, t), q = Q(u, t, 1); return p.map((y, z) => (y + q[z]) / 2); };
  for (let i = 0; i <= ribs; i++) {
    const u = i / ribs, v = (i + 1) / ribs;
    S.beam(mid(u, b.tg), mid(u, 1), 0.06, 0.2, 0.14, SM.PAINT, style.shell);
    if (i === ribs) break;
    S.beam(mid(u, 1), mid(v, 1), 0.15, 0.2, 0.2, SM.PAINT, style.shell);
    G.quad(mid(u, b.tg), mid(v, b.tg), mid(v, 1), mid(u, 1), SM.PANE, [1, 1, 1], UP);
  }
  return { uOf };
}

// A screen of n fins from k0 to k1, standing between two lines low(k) and high(k) that a pearl rail follows. The fins are
// 0.42 m deep, turned by up to 60 degrees and twisting as they rise; phase(k) carries the turn along the building, so
// that the screen opens and closes. X(k, l, h): the world point, l metres out from the wall.
function finScreen(S, X, k0, k1, n, low, high, phase, style) {
  const o = X((k0 + k1) / 2, 0, 0), f = X((k0 + k1) / 2, 1, 0), e = X(k1, 0, 0), s = X(k0, 0, 0), A = [f[0] - o[0], 0, f[2] - o[2]], L = Math.hypot(e[0] - s[0], e[2] - s[2]), T = [(e[0] - s[0]) / L, 0, (e[2] - s[2]) / L];
  for (let i = 0; i < n; i++) {
    const m = k0 + (k1 - k0) * (i + 0.5) / n, h0 = low(m), h1 = high(m), u = phase(m);
    const edge = (y, side) => { const a = 1.05 * Math.sin(Math.PI * (u * 1.6 + 0.35 * y + 0.1)), d = side * 0.21, p = X(m, 0.36, h0 + (h1 - h0) * y); return [p[0] + (A[0] * Math.cos(a) + T[0] * Math.sin(a)) * d, p[1], p[2] + (A[2] * Math.cos(a) + T[2] * Math.sin(a)) * d]; };
    for (let j = 0; j < 3; j++) {
      const q = [edge(j / 3, -1), edge(j / 3, 1), edge((j + 1) / 3, 1), edge((j + 1) / 3, -1)];
      for (const d of [1, -1]) S.quad(...q, SM.PAINT, style.fin, T.map((x) => x * d));
    }
  }
  for (const [line, h] of [[low, 0.16], [high, 0.12]]) {
    const p = (k, l, y) => X(k, l, line(k) + y);
    S.quad(p(k0, 0.6, -h), p(k1, 0.6, -h), p(k1, 0.6, h), p(k0, 0.6, h), SM.PAINT, style.shell, A);
    S.quad(p(k0, 0.1, h), p(k1, 0.1, h), p(k1, 0.6, h), p(k0, 0.6, h), SM.PAINT, style.shell, UP);
    S.quad(p(k0, 0.1, -h), p(k1, 0.1, -h), p(k1, 0.6, -h), p(k0, 0.6, -h), SM.PAINT, style.shell, DOWN);
  }
}

// Smooth skins: line(k) is a line of [l, h] points at station k, swept along the stations ks through W(k, l, h), the
// world point. Shaded with the surface's own normals, so that neither a station nor a chunk's edge shows; kA and kB are
// the ends of the building, closed whether the line is a loop, metres the length of one unit of k (uv: metres along, and
// along the line from its point j = origin). side(j, k): the direction the face at that point looks, asked for once.
function skins(B, W, line, ks, kA, kB, metres, { closed = false, origin = 0, ref, side }) {
  const mb = B.mb, lines = new Map(), arcs = new Map(), n = line(ks[0]).length;
  const at = (k) => { let L = lines.get(k); if (!L) lines.set(k, L = line(k)); return L; };
  const arc = (k) => {
    let a = arcs.get(k); if (a) return a;
    const L = at(k); a = new Array(n).fill(0);
    for (let j = origin + 1; j < n; j++) a[j] = a[j - 1] + Math.hypot(L[j][0] - L[j - 1][0], L[j][1] - L[j - 1][1]);
    for (let j = origin - 1; j >= 0; j--) a[j] = a[j + 1] + Math.hypot(L[j][0] - L[j + 1][0], L[j][1] - L[j + 1][1]);
    arcs.set(k, a); return a;
  };
  const wrap = (j) => (closed ? (j + n) % n : Math.max(0, Math.min(n - 1, j)));
  const P = (k, j) => { const [l, h] = at(k)[wrap(j)]; return W(k, l, h); };
  const normal = (k, j) => {
    const a = P(Math.max(kA, k - 0.25), j), b = P(Math.min(kB, k + 0.25), j), c = P(k, j - 1), d = P(k, j + 1);
    const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], v = [d[0] - c[0], d[1] - c[1], d[2] - c[2]];
    return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  };
  const q0 = normal(ks[0], ref), sg = Math.sign(q0[0] * side[0] + q0[1] * side[1] + q0[2] * side[2]);
  return (j0, j1, mat, col) => {
    const m = j1 - j0 + 1, base = mb.vcount;
    for (const k of ks) for (let j = j0; j <= j1; j++) {
      const p = P(k, j), q = normal(k, j), r = sg / (Math.hypot(...q) || 1);
      mb.vertex(p[0], p[1], p[2], q[0] * r, q[1] * r, q[2] * r, k * metres, arc(k)[wrap(j)], col[0], col[1], col[2], mat / 255);
    }
    for (let i = 0; i + 1 < ks.length; i++) for (let j = 0; j + 1 < m; j++) {
      const a = base + i * m + j, b = a + m;
      mb.tri(a, b, b + 1); mb.tri(a, b + 1, a + 1);
    }
  };
}

// A display that lies on a curved face: line, the face's section as [l, h] points in order; P(a, l, h) the world point,
// a metres along; w its width, h0 .. h1 the heights it spans. It bends with the face, 2 cm proud of it (l toward the
// viewer is negative), its picture upright however the section turns. left: the end the picture starts at (-1 or 1).
function wrapSign(B, P, line, h0, h1, w, rect, mat, left, hint) {
  const at = (h) => { for (let j = 0; j + 1 < line.length; j++) { const [a, b] = [line[j], line[j + 1]]; if ((a[1] - h) * (b[1] - h) <= 0 && a[1] !== b[1]) return a[0] + (b[0] - a[0]) * (h - a[1]) / (b[1] - a[1]); } return line[0][0]; };
  const [u0, v0, u1, v1] = rect, n = 6, a0 = left * w / 2, a1 = -a0;
  for (let i = 0; i < n; i++) {
    const ha = h1 + (h0 - h1) * i / n, hb = h1 + (h0 - h1) * (i + 1) / n, va = v0 + (v1 - v0) * i / n, vb = v0 + (v1 - v0) * (i + 1) / n;
    B.quad(P(a0, at(ha) - 0.02, ha), P(a1, at(ha) - 0.02, ha), P(a1, at(hb) - 0.02, hb), P(a0, at(hb) - 0.02, hb), mat, [1, 1, 1], hint, [u0, va, u1, vb]);
  }
}

// The line a long roof follows: the stations of the building under it (x, z, y and the outward direction) smoothed so
// that nothing shorter than some 150 m is left of the track's own bends and undulations, a parabola kept as it is
// (Whittaker's smoother with third differences, solved by banded Cholesky). It is why a leading edge reads as one line.
function fairStations(st) {
  const n = st.length; if (n < 5) return st;
  const w = 3, lam = 1000, A = Array.from({ length: n }, (_, i) => { const r = new Array(w + 1).fill(0); r[0] = 1; return r; }), D = [-1, 3, -3, 1];
  for (let i = 0; i + w < n; i++) for (let a = 0; a <= w; a++) for (let b = 0; b <= a; b++) A[i + a][a - b] += lam * D[a] * D[b];
  for (let i = 0; i < n; i++) for (let d = Math.min(i, w); d >= 0; d--) {
    let v = A[i][d]; const j = i - d;
    for (let q = d + 1; q <= Math.min(i, w); q++) if (q - d <= w) v -= A[i][q] * A[j][q - d];
    A[i][d] = d ? v / A[j][0] : Math.sqrt(v);
  }
  const solve = (key) => {
    const x = st.map((s) => s[key]);
    for (let i = 0; i < n; i++) { for (let d = 1; d <= Math.min(i, w); d++) x[i] -= A[i][d] * x[i - d]; x[i] /= A[i][0]; }
    for (let i = n - 1; i >= 0; i--) { for (let d = 1; d <= w && i + d < n; d++) x[i] -= A[i + d][d] * x[i + d]; x[i] /= A[i][0]; }
    return x;
  };
  const [x, y, z, ax, az] = ['x', 'y', 'z', 'ax', 'az'].map(solve);
  return st.map((s, i) => ({ ...s, x: x[i], y: y[i], z: z[i], ax: ax[i], az: az[i] }));
}

// A braking pylon: a leaning graphite blade with the distance on it (sign: draws the board, centred at a height).
function brakePylon(B, F, sign) {
  taper(B, F, ring(-0.03, 0.09, -0.56, 0.56, -0.6), ring(-0.03, 0.05, -0.6, 0.6, 2.62), SM.PAINT, GRAPHITE, 'b');
  sign(1.96);
}

// A marshal post in its wall frame, its floor 0.35 m up: a pearl shell wrapped round the back and sides with rounded
// corners, orange inside its rim so that it reads as a post at speed, clear screens to the front, under a thin roof
// that lifts toward the track. FM: a see-through chunk.
function marshalPod(B, FM, F) {
  B.box(F, -1.35, 1.35, -0.1, 2.35, -0.6, 0.35, SM.CONCRETE, PEARL);
  // the shell in plan, from the front of one side round the back to the other
  const half = [[1.3, 0.5], [1.3, 1.55], [1.22, 1.95], [0.98, 2.2], [0.6, 2.28]], plan = [...half.map(([a, l]) => [-a, l]), ...half.toReversed()];
  const wall = (k, h0, h1, m, c, hint) => B.skin([h0, h1].map((h) => plan.map(([a, l]) => pt(F, a * k, 0.5 + (l - 0.5) * (k < 1 ? 0.965 : 1), h))), m, c, hint);
  wall(1, 0.3, 2.5, SM.PAINT, PEARL, [F.lx, 0, F.lz]);
  wall(1.004, 1.95, 2.2, SM.PAINT, lin('#f55713'), [F.lx, 0, F.lz]);
  wall(0.955, 0.35, 2.5, SM.PAINT, [0.3, 0.305, 0.31], [-F.lx, 0, -F.lz]);
  for (const sg of [-1, 1]) {
    B.strip(F, sg * 1.3, sg * 1.24, 0.5, 0.35, 0.5, 2.5, SM.PAINT, lin('#f55713'), [-F.lx, 0, -F.lz]);
    B.box(F, ...[sg * 1.24, sg * 1.3].sort((x, y) => x - y), 0, 0.06, 0.35, 2.52, SM.PAINT, GRAPHITE, 'bt');
    FM.panel(F, sg * 1.27, 0.04, 0.5, 0.4, 2.45, SM.PANE, [1, 1, 1], [sg * F.tx, 0, sg * F.tz]);
  }
  FM.strip(F, -1.27, 1.27, 0.02, 0.4, 0.02, 1.5, SM.PANE, [1, 1, 1], [-F.lx, 0, -F.lz]);
  B.beam(pt(F, -1.27, 0.02, 1.52), pt(F, 1.27, 0.02, 1.52), 0.05, 0.04, 0.04, SM.GALV, ALLOY);
  B.box(F, -1.1, 1.1, 0.12, 0.42, 1.12, 1.16, SM.PAINT, GRAPHITE, '');            // the shelf under the screen
  // roof: a shallow aerofoil, highest at the front third
  const sec = (h) => [[-0.75, 2.76 + h * 0.03], [0.1, 2.72 + h * 0.15], [1.2, 2.6 + h * 0.16], [2.5, 2.52 + h * 0.03]];
  for (const [k, c, hint] of [[1, PEARL, UP], [0, [0.45, 0.455, 0.46], DOWN]]) B.skin([-1.55, 1.55].map((a) => sec(k).map(([l, h]) => pt(F, a, l, h))), SM.PAINT, c, hint);
  for (const sg of [-1, 1]) B.skin([sec(0), sec(1)].map((L) => L.map(([l, h]) => pt(F, sg * 1.55, l, h))), SM.PAINT, PEARL, [sg * F.tx, 0, sg * F.tz]);
  B.strip(F, -1.55, 1.55, -0.75, 2.76, -0.75, 2.79, SM.PAINT, PEARL, [-F.lx, 0, -F.lz]);
}

// A closed rounded rectangle. The first corner (in quarter turns) places the UV seam.
function rounded(x0, x1, h0, h1, r, steps = 3, start = -1) {
  const out = [], corners = [[x1 - r, h1 - r], [x0 + r, h1 - r], [x0 + r, h0 + r], [x1 - r, h0 + r]];
  for (let j = start; j < start + 4; j++) {
    const [cx, ch] = corners[j & 3];
    for (let i = 0; i <= steps; i++) {
      const t = (j + i / steps) * Math.PI / 2;
      out.push([cx + r * Math.cos(t), ch + r * Math.sin(t)]);
    }
  }
  out.push(out[0]);
  return out;
}
// Bodywork: such sections ([l, section]) joined along l into one smooth skin, its two ends closed.
function bodywork(B, F, parts, mat, col) {
  const rows = parts.map(([l, sec]) => sec.map(([x, h]) => pt(F, x, l, h))), m = rows[0].length;
  const mid = (r) => [0, 1, 2].map((k) => r.reduce((sum, p) => sum + p[k], 0) / m), a = rows[rows.length >> 1], q = a[m >> 1], c = mid(a);
  B.skin(rows, mat, col, [q[0] - c[0], q[1] - c[1], q[2] - c[2]]);
  for (const [r, sg] of [[rows[0], -1], [rows.at(-1), 1]]) { const o = mid(r); for (let i = 0; i + 1 < m; i++) B.tri(o, r[i], r[i + 1], mat, col, [sg * F.lx, 0, sg * F.lz]); }
}
// A road wheel in the plane x (its outer face), centred at l on the ground, sg the side it faces.
function roadWheel(B, F, x, l, sg, distant) {
  const R = 0.5, w = 0.32, N = 20, out = [sg * F.tx, 0, sg * F.tz], P = (d, r, t) => pt(F, x - sg * d, l + r * Math.cos(t), R + 0.01 + r * Math.sin(t));
  const circle = (d, r) => Array.from({ length: N + 1 }, (_, i) => P(d, r, i / N * 2 * Math.PI));
  const hint = [F.lx * -1, 0, F.lz * -1];                                      // (the middle of the circle, t = pi)
  // Below five pixels per wheel keep each material and bevel boundary,
  // sharing the same vertices with a ten-sided rim and tread.
  const band = (rows, ...surface) => {
    const base = B.mb.vcount, across = (rows.length - 1) * (N + 1);
    B.skin(rows, ...surface);
    for (let i = base; i < base + N; i += 2) {
      const j = i + across;
      distant.push(i, j, j + 2, i, j + 2, i + 2);
    }
  };
  band([circle(w, R), circle(0.05, R)], SM.RUBBER, GRAPHITE, hint);
  band([circle(0.05, R), circle(0, R - 0.05), circle(0.02, 0.3)], SM.RUBBER, GRAPHITE, out);
  band([circle(0.02, 0.3), circle(0.1, 0.26), circle(0.12, 0.13)], SM.GALV, [0.8, 0.8, 0.8], out);
  band([circle(0.12, 0.13), circle(0.02, 0.11), circle(0.0, 0.02)], SM.PAINT, ALLOY, out);
}

// A parked team transporter, tail at l0 and nose toward +l: a pearl trailer with rounded edges, the team's colour
// sweeping up its flanks to the nose and its name on them, side skirts, and a cab-over tractor in the team's colour.
function transporter(B, F, a, l0, id) {
  const distant = [], mb = B.mb;
  let first = mb.icount;
  const a1 = a + 2.55, L = 13.4, nose = l0 + L, primary = TEAMS[id].primary, team = lin(primary).map((v) => v * 0.7 + 0.02);
  bodywork(B, F, [[l0, 0.06], [l0 + 0.06, 0], [nose - 0.25, 0], [nose, 0.12]].map(([l, d]) => [l, rounded(a + d, a1 - d, 1.08 + d, 4 - d, 0.13)]), SM.PAINT, PEARL);
  for (const [x, sg] of [[a - 0.006, -1], [a1 + 0.006, 1]]) {
    const out = [sg * F.tx, 0, sg * F.tz], Q = (l, h) => pt(F, x, l, h);
    // the livery: a sweep that starts low at the tail and fills the flank at the nose
    const run = Array.from({ length: 13 }, (_, i) => i / 12), top = (u) => 1.62 + 2.2 * Math.pow(u, 2.6);
    B.skin([run.map((u) => Q(l0 + 0.4 + u * (L - 0.8), 1.24)), run.map((u) => Q(l0 + 0.4 + u * (L - 0.8), top(u)))], SM.PAINT, team, out);
    B.sign(pt(F, x + sg * 0.004, l0 + 5.2, 2.85), [-sg * F.lx, 0, -sg * F.lz], 6.4, 0.9, SIGNS.team(id), [1, 1, 1], SM.SIGN, out);
    // skirt between the wheels, and the shadow line of the chassis above it
    B.quad(Q(l0 + 5.4, 0.36), Q(l0 + 10.6, 0.36), Q(l0 + 10.6, 1.0), Q(l0 + 5.4, 1.0), SM.PAINT, PEARL, out);
    B.panel(F, x - sg * 0.12, l0 + 0.1, nose - 0.1, 0.8, 1.1, SM.PAINT, GRAPHITE, out);
  }
  B.box(F, a + 0.14, a1 - 0.14, l0 - 0.01, l0 + 0.02, 1.3, 3.8, SM.PAINT, [0.5, 0.505, 0.51], 'btf');
  B.box(F, a1 - 1.29, a1 - 1.26, l0 - 0.02, l0, 1.3, 3.8, SM.PAINT, GRAPHITE, 'bt');
  B.box(F, a + 0.3, a1 - 0.3, l0 + 0.5, nose + 1.9, 0.62, 0.95, SM.PAINT, GRAPHITE, '');
  // the tractor: a lower body, a windscreen raked over it, and a fairing up to the trailer's height
  const c0 = nose + 0.75, c1 = c0 + 2.25, at = (l, d, h0, h1, r) => [l, rounded(a + 0.04 + d, a1 - 0.04 - d, h0, h1, r)];
  bodywork(B, F, [at(c0, 0.02, 0.62, 1.98, 0.1), at(c1 - 0.45, 0, 0.42, 1.98, 0.12), at(c1 - 0.12, 0.05, 0.36, 1.97, 0.16), at(c1, 0.2, 0.42, 1.9, 0.2)], SM.PAINT, team);
  bodywork(B, F, [at(c0, 0.03, 1.94, 3.5, 0.12), at(c1 - 0.62, 0.05, 1.94, 3.42, 0.16), at(c1 - 0.34, 0.1, 1.94, 3.05, 0.2), at(c1 - 0.04, 0.17, 1.94, 2.05, 0.05)], SM.PAINT, GRAPHITE);
  bodywork(B, F, [at(c0 - 0.1, 0.08, 3.3, 3.96, 0.14), at(c0 + 0.8, 0.1, 3.3, 3.86, 0.14), at(c1 - 0.5, 0.22, 3.32, 3.5, 0.08)], SM.PAINT, team);
  for (const [x, sg] of [[a + 0.03, -1], [a1 - 0.03, 1]]) {
    // the pillar behind the door, a mirror on its arm, a lamp unit
    B.box(F, ...[x - sg * 0.03, x + sg * 0.012].sort((p, q) => p - q), c0 + 0.02, c0 + 0.75, 1.95, 3.42, SM.PAINT, team, 'bt');
    B.box(F, ...[x + sg * 0.12, x + sg * 0.3].sort((p, q) => p - q), c1 - 0.42, c1 - 0.32, 2.2, 2.85, SM.PAINT, GRAPHITE, '');
    B.beam(pt(F, x, c1 - 0.45, 2.75), pt(F, x + sg * 0.16, c1 - 0.38, 2.75), 0.04, 0.05, 0.05, SM.PAINT, GRAPHITE);
    B.box(F, ...[x - sg * 0.55, x - sg * 0.18].sort((p, q) => p - q), c1 - 0.04, c1 + 0.012, 0.85, 1.05, SM.GALV, [0.8, 0.8, 0.8], 'n');
    distant.push(...mb.idx.subarray(first, mb.icount));
    for (const l of [l0 + 1.6, l0 + 2.95, l0 + 4.3, nose - 0.35, c1 - 0.85]) roadWheel(B, F, x, l, sg, distant);
    first = mb.icount;
  }
  B.box(F, a + 0.5, a1 - 0.5, c1 - 0.05, c1 + 0.008, 1.2, 1.65, SM.PAINT, GRAPHITE, 'n');
  distant.push(...mb.idx.subarray(first, mb.icount));
  return distant;
}

export { walk, taper, ring, rounded, bladePortal, ledMast, BLADE, bladeShape, roofBlade, finScreen, bspline, along, skins, wrapSign, wingStyle, fairStations, brakePylon, marshalPod, transporter };
