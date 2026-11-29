// HELMET — a full-face closed-car racing helmet generated in code (no asset), worn by the drivers of the Le Mans start.
//
//   buildHelmet({ scale = 1, detail = 1 }) -> { positions, normals, zones, indices, anchors, size }
//
// HEAD frame: metres, origin at the centre of the wearer's skull, +Y up, the face looks toward -Z, +X is the wearer's
// right. Zones are PZONE.SHELL / VISOR / TRIM / PAD / VENT (a triangle takes the zone of its first vertex, so no
// vertex is shared between zones). Triangles wind counter-clockwise seen from outside. detail scales the tessellation
// (detail 1: under 9,000 triangles and 7,000 vertices). Deterministic: pure geometry.
//
// anchors (head frame, scaled):
//   eye                 centre of the eye port, on the visor's outer surface
//   visorPivotL / R     visor hinge centres on the shell (the hinge axis is the shell normal there)
//   hansL / R           HANS posts: on the post axis, half way up (where the tether clip sits)
//   neck, neckRadius    centre and radius of the neck opening in the lining
//
// Construction: the shell is a superquadric with separate front / back / up / down semi-axes, warped (the chin bar
// pushed forward below the visor, the cheeks tapered toward the chin) and sampled on an (azimuth, polar angle) grid
// whose last row is the bottom rim (its rows follow the chin ramp). Openings (eye port, vents) remove the grid cells
// around them and the gap to the exact outline is stitched on the same analytic surface, so every shell vertex carries
// the surface's own normal and nothing is faceted where it should be smooth. Add-on parts (pivot bosses, HANS posts,
// gurney) start below the shell surface, so their junctions are closed from every outside angle.
import { PZONE } from './zones.js';
import { clamp, lerp } from '../../core/math.js';

const MM = 0.001, DEG = Math.PI / 180, PI = Math.PI;
const sstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * t * (t * (t * 6 - 15) + 10); };
const wrap = (a) => { a = (a + PI) % (2 * PI); if (a < 0) a += 2 * PI; return a - PI; };
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b, s = 1) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
const scl = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a) => Math.hypot(a[0], a[1], a[2]);
const unit = (a) => { const l = len(a); return l > 1e-20 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, 0]; };

// Superellipse |X|^p + |Y|^p = 1: the point at parameter t.
const sePoint = (t, p) => { const c = Math.cos(t), s = Math.sin(t); return [Math.sign(c) * Math.abs(c) ** (2 / p), Math.sign(s) * Math.abs(s) ** (2 / p)]; };

// ---- shell (construction frame: origin near the shell's middle; the head frame is placed at the end)
// Semi-axes: half width, up, down at the front / back (the bottom is cut well above), forward, back. Exponents above 2
// flatten the sides (horizontal) and square the crown and jaw (vertical).
const SA = 0.1185, SBU = 0.1315, SBDF = 0.205, SBDB = 0.19, SZF = 0.150, SZB = 0.180, SNH = 2.5, SNV = 2.15;
const CHIN = 0.040, CHIN_RAMP = 15 * DEG, CHIN_W = 82 * DEG;   // chin bar: forward push, its ramp below the visor, its spread
// Eye port in (azimuth, polar angle): ends at +-PT, top edge PT0 dropping PTK toward the ends, bottom edge PB0 rising
// PBK toward the ends (the chin bar climbs to the temples), superellipse corners.
const PT = 95 * DEG, PT0 = 78.5 * DEG, PTK = 5 * DEG, PB0 = 114.4 * DEG, PBK = 13 * DEG, PP = 5;
// Visor: the port grown by VOV all round (9 mm), ears toward the pivots, a lift tab at the bottom centre.
const VT = 116 * DEG, VOV = 3.4 * DEG, VEAR = 2.6 * DEG, TABH = 2.6 * DEG, TABW = 6.5 * DEG, VGAP = 2.5 * MM, VRIM = 2 * MM;
const PIV = 104 * DEG;
// Grid warps: denser toward the face (azimuth) and toward the bottom (polar).
const TH_A = -0.3, BV = 0.25;

const portTop = (th) => { const u = th / PT; return PT0 + PTK * u * u; };
const portBot = (th) => { const u = th / PT; return PB0 - PBK * u * u; };
const portMid = (th) => (portTop(th) + portBot(th)) / 2;
const portHH = (th) => (portBot(th) - portTop(th)) / 2;
const visorHT = (th) => portHH(th) + VOV + VEAR * sstep(80 * DEG, 106 * DEG, Math.abs(th));
const visorHB = (th) => visorHT(th) + TABH * sstep(TABW, 0.55 * TABW, Math.abs(th));
// The visor's lower edge without the tab: where the chin bar starts to rise in front of it.
const chinStart = (th) => portMid(th) + visorHT(th) * (1 - Math.min(1, Math.abs(th / VT)) ** PP) ** (1 / PP) + 0.6 * DEG;
const yEdge = (th) => -0.141 + 0.025 * sstep(0.2 * PI, PI, Math.abs(wrap(th)));   // rim height: rises chin -> nape

function S(th, ph) {
  const s = Math.sin(ph), dx = s * Math.sin(th), dy = Math.cos(ph), dz = -s * Math.cos(th);
  const bd = lerp(SBDF, SBDB, (1 - Math.cos(th)) / 2);
  const hz = (Math.abs(dx) / SA) ** SNH + (Math.abs(dz) / (dz < 0 ? SZF : SZB)) ** SNH;
  const r = (hz ** (SNV / SNH) + (Math.abs(dy) / (dy > 0 ? SBU : bd)) ** SNV) ** (-1 / SNV);
  let x = dx * r, z = dz * r;
  const y = dy * r, at = Math.abs(wrap(th));
  if (at < CHIN_W) {   // swells from under the visor's lower edge, then rounds back under toward the rim
    const p0 = chinStart(th);
    z -= CHIN * sstep(CHIN_W, 0, at) * sstep(p0, p0 + CHIN_RAMP, ph) * (1 - 0.45 * sstep(p0 + CHIN_RAMP, p0 + CHIN_RAMP + 22 * DEG, ph));
  }
  const low = sstep(-0.01, -0.14, y), front = sstep(0.03, -0.15, z);
  x *= 1 - low * (0.09 + 0.13 * front);
  return [x, y, z];
}
const E = 1e-4;
const STh = (th, ph) => scl(sub(S(th + E, ph), S(th - E, ph)), 0.5 / E);
const SPh = (th, ph) => scl(sub(S(th, ph + E), S(th, ph - E)), 0.5 / E);
const SN = (th, ph) => unit(cross(STh(th, Math.max(ph, 3e-3)), SPh(th, Math.max(ph, 3e-3))));

// Polar angle at which the meridian th reaches height y (y falls monotonically with the polar angle).
const phiAtY = (th, y, lo = 2 * DEG, hi = 178 * DEG) => {
  for (let k = 0; k < 44; k++) { const m = (lo + hi) / 2; if (S(th, m)[1] > y) lo = m; else hi = m; }
  return (lo + hi) / 2;
};
const phiEdge = (th) => phiAtY(th, yEdge(th), 80 * DEG);
// Grid rows per meridian in three runs: crown to the foot of the chin ramp (sparser at the crown), the ramp itself,
// then the chin and rim. The knots follow the ramp exactly across the face, so its fillet never aliases on the grid,
// and blend to plain fractions of the meridian toward the back.
const hV = (v) => v + BV / PI * Math.sin(PI * v);
const hInv = (h) => { let lo = 0, hi = 1; for (let k = 0; k < 40; k++) { const m = (lo + hi) / 2; if (hV(m) < h) lo = m; else hi = m; } return (lo + hi) / 2; };
const knots = (th, pm) => {
  const b = sstep(70 * DEG, 105 * DEG, Math.abs(wrap(th))), k1 = lerp(chinStart(th), 0.8 * pm, b);
  return [k1, k1 + lerp(CHIN_RAMP, 0.35 * (pm - k1), b), pm];
};
const rowRuns = (nV) => { const j1 = Math.round(nV * 0.61), j2 = j1 + Math.max(3, Math.round(nV * 0.17)); return [j1, j2, nV]; };
const phiRow = (th, pm, jf, R) => {
  const [k1, k2] = knots(th, pm);
  if (jf <= R[0]) return k1 * hV(jf / R[0]);
  if (jf <= R[1]) return lerp(k1, k2, (jf - R[0]) / (R[1] - R[0]));
  return lerp(k2, pm, (jf - R[1]) / (R[2] - R[1]));
};
const rowOf = (th, ph, R) => {
  const pm = phiEdge(th), [k1, k2] = knots(th, pm);
  if (ph <= k1) return R[0] * hInv(ph / k1);
  if (ph <= k2) return R[0] + (R[1] - R[0]) * (ph - k1) / (k2 - k1);
  return R[1] + (R[2] - R[1]) * (ph - k2) / (pm - k2);
};

// Features in normalized (X, Y) coordinates, the outline being the unit superellipse of exponent p.
const portF = {
  thc: 0, p: PP,
  toXY: (th, ph) => { th = wrap(th); return [th / PT, (portMid(th) - ph) / portHH(th)]; },
  fromXY: (X, Y) => { const th = X * PT; return [th, portMid(th) - Y * portHH(th)]; },
};
const visorF = {
  p: PP,
  fromXY: (X, Y) => { const th = X * VT; return [th, portMid(th) - Y * (Y >= 0 ? visorHT(th) : visorHB(th))]; },
};
// A vent: centre azimuth and height, half width and half height in metres.
function ventF(th, y, hw, hh, p, depth) {
  const ph = phiAtY(th, y), at = hw / len(STh(th, ph)), ap = hh / len(SPh(th, ph));
  return {
    thc: th, p, depth,
    toXY: (t, f) => [wrap(t - th) / at, (ph - f) / ap],
    fromXY: (X, Y) => [th + X * at, ph - Y * ap],
  };
}

function buildHelmet(opts = {}) {
  const scale = opts.scale ?? 1, detail = clamp(opts.detail ?? 1, 0.4, 3);
  const P = [], NR = [], Z = [], I = [];
  const vert = (p, n, z) => {
    const l = len(n) || 1;
    P.push(p[0], p[1], p[2]); NR.push(n[0] / l, n[1] / l, n[2] / l); Z.push(z);
    return Z.length - 1;
  };
  // Wound to agree with its vertex normals; slivers dropped.
  const tri = (a, b, c) => {
    const A = [P[a * 3], P[a * 3 + 1], P[a * 3 + 2]];
    const f = cross(sub([P[b * 3], P[b * 3 + 1], P[b * 3 + 2]], A), sub([P[c * 3], P[c * 3 + 1], P[c * 3 + 2]], A));
    if (dot(f, f) < 1e-20) return;
    let s = 0;
    for (const v of [a, b, c]) s += f[0] * NR[v * 3] + f[1] * NR[v * 3 + 1] + f[2] * NR[v * 3 + 2];
    if (s >= 0) I.push(a, b, c); else I.push(a, c, b);
  };
  // rows[r][c] = { p, n } -> quads between consecutive rows; closed wraps the columns.
  const strip = (rows, zone, closed) => {
    const ids = rows.map((row) => row.map((v) => vert(v.p, v.n, zone)));
    const nc = rows[0].length;
    for (let r = 0; r + 1 < rows.length; r++) for (let c = 0; c < (closed ? nc : nc - 1); c++) {
      const c1 = (c + 1) % nc, a = ids[r][c], b = ids[r][c1], d = ids[r + 1][c1], e = ids[r + 1][c];
      tri(a, b, d); tri(a, d, e);
    }
    return ids;
  };
  // Normals by central differences over a grid of points, turned toward hint(p, r, c).
  const withNormals = (G, closed, hint) => G.map((row, r) => row.map((p, c) => {
    const nc = row.length, nr = G.length;
    const cp = closed ? row[(c + 1) % nc] : row[Math.min(c + 1, nc - 1)], cm = closed ? row[(c - 1 + nc) % nc] : row[Math.max(c - 1, 0)];
    const h = hint(p, r, c);
    let n = unit(cross(sub(cp, cm), sub(G[Math.min(r + 1, nr - 1)][c], G[Math.max(r - 1, 0)][c])));
    if (len(n) === 0) n = unit(h); else if (dot(n, h) < 0) n = scl(n, -1);
    return { p, n };
  }));
  // In-surface direction pointing out of a feature at its outline point (X, Y).
  const outward = (f, X, Y, p, n) => {
    const [t, ph] = f.fromXY(X * 1.01, Y * 1.01), d = sub(S(t, ph), p);
    return unit(add(d, n, -dot(d, n)));
  };
  // Closed outline resampled evenly in arc length: [{ X, Y, th, ph, p, n }].
  const outline = (f, n) => {
    const K = 360, pts = [], acc = [0];
    for (let k = 0; k <= K; k++) {
      const [X, Y] = sePoint(2 * PI * k / K, f.p), [th, ph] = f.fromXY(X, Y);
      pts.push(S(th, ph));
      if (k) acc.push(acc[k - 1] + len(sub(pts[k], pts[k - 1])));
    }
    const out = [];
    for (let k = 0, q = 0; k < n; k++) {
      const s = acc[K] * k / n;
      while (acc[q + 1] < s) q++;
      const t = 2 * PI * (q + (s - acc[q]) / (acc[q + 1] - acc[q])) / K, [X, Y] = sePoint(t, f.p), [th, ph] = f.fromXY(X, Y);
      out.push({ X, Y, th, ph, p: S(th, ph), n: SN(th, ph) });
    }
    return out;
  };

  // ---------------------------------------------------------------- shell grid
  const nT = 2 * Math.max(12, Math.round(30 * detail)), nV = Math.max(16, Math.round(30 * detail)), RR = rowRuns(nV);
  const TH = new Float64Array(nT), PM = new Float64Array(nT);
  for (let i = 0; i < nT; i++) { const u = wrap(2 * PI * i / nT); TH[i] = u + TH_A * Math.sin(u); PM[i] = phiEdge(TH[i]); }
  const im = (i) => ((i % nT) + nT) % nT;
  const gph = (i, j) => phiRow(TH[im(i)], PM[im(i)], j, RR);
  const pole = vert(S(0, 0), SN(0, 0), PZONE.SHELL);
  const gid = new Int32Array(nT * (nV + 1)).fill(pole);
  for (let j = 1; j <= nV; j++) for (let i = 0; i < nT; i++) gid[j * nT + i] = vert(S(TH[i], gph(i, j)), SN(TH[i], gph(i, j)), PZONE.SHELL);
  const g = (i, j) => gid[j * nT + im(i)];
  const owner = new Int16Array(nT * nV).fill(-1);

  // Stitch two closed loops of vertex ids ordered by the same parameter t in [0, 1).
  const stitch = (A, ta, B, tb) => {
    const n = A.length, m = B.length, TA = [...ta, ta[0] + 1], TB = [...tb, tb[0] + 1];
    for (let i = 0, j = 0; i < n || j < m;) {
      if (j >= m || (i < n && TA[i + 1] <= TB[j + 1])) { tri(A[i], A[(i + 1) % n], B[j % m]); i++; }
      else { tri(A[i % n], B[(j + 1) % m], B[j]); j++; }
    }
  };
  const byAngle = (list) => {   // rotate a CCW loop to start at its smallest angle
    let k0 = 0;
    list.forEach((e, k) => { if (e.a < list[k0].a) k0 = k; });
    return [...list.slice(k0), ...list.slice(0, k0)];
  };
  // Cut feature f out of the grid: remove the whole cells around it (a staircase hugging the outline) and stitch the
  // gap to its exact outline of nOut points. Returns the outline [{ X, Y, th, ph, p, n, id }], or null when it would
  // run into an earlier cut or the rim (only at low detail, where a vent is then left out).
  const cut = (f, fid, nOut) => {
    const D = [];
    let lo = Infinity, hi = -Infinity;
    for (let k = 0; k < 720; k++) {
      const [X, Y] = sePoint(2 * PI * k / 720, f.p), [th, ph] = f.fromXY(X, Y), rel = wrap(th - f.thc);
      D.push([rel, rowOf(th, ph, RR) / nV]);
      lo = Math.min(lo, rel); hi = Math.max(hi, rel);
    }
    let i0 = 0;
    for (let i = 1; i < nT; i++) if (Math.abs(wrap(TH[i] - f.thc)) < Math.abs(wrap(TH[i0] - f.thc))) i0 = i;
    const mt = 0.25 * 2 * PI / nT, rel = (i) => wrap(TH[im(i)] - f.thc);
    let ia = i0, ib = i0;
    while (rel(ia) > lo - mt) ia--;
    while (rel(ib) < hi + mt) ib++;
    // per cell column, the rows the outline spans there (plus a margin): the hole hugs the outline as a staircase
    const JA = [], JB = [];
    for (let c = ia; c < ib; c++) {
      const a = rel(c) - mt, b = rel(c + 1) + mt;
      let vlo = Infinity, vhi = -Infinity;
      for (const [r, v] of D) if (r >= a && r <= b) { vlo = Math.min(vlo, v); vhi = Math.max(vhi, v); }
      if (vlo > vhi) return null;
      JA.push(Math.floor(vlo * nV - 0.3)); JB.push(Math.ceil(vhi * nV + 0.3));
      if (JA[c - ia] < 1 || JB[c - ia] > nV - 1) return null;
    }
    for (let c = ia - 1; c <= ib; c++) {
      const k = clamp(c - ia, 0, ib - ia - 1), k2 = clamp(c - ia + 1, 0, ib - ia - 1), k0 = clamp(c - ia - 1, 0, ib - ia - 1);
      const j0 = Math.min(JA[k], JA[k0], JA[k2]) - 1, j1 = Math.max(JB[k], JB[k0], JB[k2]);
      for (let j = j0; j <= j1; j++) if (owner[j * nT + im(c)] >= 0) return null;
    }
    for (let c = ia; c < ib; c++) for (let j = JA[c - ia]; j < JB[c - ia]; j++) owner[j * nT + im(c)] = fid;
    let B = [];
    const go = (i, j) => {   // walk grid vertices one step at a time from the last one to (i, j)
      if (!B.length) { B.push([i, j]); return; }
      let [ci, cj] = B[B.length - 1];
      while (ci !== i || cj !== j) { if (cj !== j) cj += Math.sign(j - cj); else ci += Math.sign(i - ci); B.push([ci, cj]); }
    };
    go(ia, JB[0]); go(ia, JA[0]);
    for (let c = ia; c < ib; c++) { go(c, JA[c - ia]); go(c + 1, JA[c - ia]); }
    go(ib, JB[ib - ia - 1]);
    for (let c = ib - 1; c >= ia; c--) { go(c + 1, JB[c - ia]); go(c, JB[c - ia]); }
    B.pop();
    B = B.map(([i, j]) => { const [X, Y] = f.toXY(TH[im(i)], gph(i, j)); return { id: g(i, j), X, Y, a: Math.atan2(Y, X) }; });
    let area = 0;
    B.forEach((b, k) => { const c = B[(k + 1) % B.length]; area += b.X * c.Y - c.X * b.Y; });
    if (area < 0) B.reverse();
    B = byAngle(B);
    const O = byAngle(outline(f, nOut).map((o) => ({ ...o, a: Math.atan2(o.Y, o.X), id: vert(o.p, o.n, PZONE.SHELL) })));
    const tOf = (e) => (e.a + PI) / (2 * PI);
    stitch(O.map((e) => e.id), O.map(tOf), B.map((e) => e.id), B.map(tOf));
    return O;
  };

  // A recessed pocket inside a cut outline: walls straight in along the normal, then the floor (zone VENT).
  const pocket = (f, O) => {
    const d = f.depth, c = S(...f.fromXY(0, 0)), cn = SN(...f.fromXY(0, 0));
    const W = O.map((o) => ({ ...o, w: outward(f, o.X, o.Y, o.p, o.n) }));
    strip([W.map((o) => ({ p: o.p, n: scl(o.w, -1) })), W.map((o) => ({ p: add(o.p, o.n, -d), n: scl(o.w, -1) }))], PZONE.VENT, true);
    const ring = (s) => O.map((o) => { const [th, ph] = f.fromXY(o.X * s, o.Y * s); return { p: add(S(th, ph), SN(th, ph), -d), n: SN(th, ph) }; });
    strip([ring(1), ring(0.55), O.map(() => ({ p: add(c, cn, -d), n: cn }))], PZONE.VENT, true);
  };

  // ---- openings
  const nPort = Math.max(36, Math.round(72 * detail)), nVent = Math.max(12, Math.round(20 * detail));
  cut(portF, 0, nPort);
  const vents = [
    ventF(0, -0.119, 17 * MM, 5.5 * MM, 4, 5 * MM),                       // chin intake
    ventF(30 * DEG, -0.116, 10 * MM, 3.2 * MM, 4, 4 * MM),              // chin side slots
    ventF(-30 * DEG, -0.116, 10 * MM, 3.2 * MM, 4, 4 * MM),
    ventF(13 * DEG, 0.075, 13 * MM, 4.5 * MM, 4, 4 * MM),              // forehead intakes
    ventF(-13 * DEG, 0.075, 13 * MM, 4.5 * MM, 4, 4 * MM),
    ventF(PI - 20 * DEG, 0.045, 15 * MM, 3.8 * MM, 4, 4 * MM),         // rear exhausts
    ventF(-PI + 20 * DEG, 0.045, 15 * MM, 3.8 * MM, 4, 4 * MM),
  ];
  vents.forEach((f, k) => { const O = cut(f, k + 1, nVent); if (O) pocket(f, O); });

  // remaining shell cells
  for (let j = 0; j < nV; j++) for (let i = 0; i < nT; i++) {
    if (owner[j * nT + i] >= 0) continue;
    if (j === 0) tri(pole, g(i + 1, 1), g(i, 1));
    else { tri(g(i, j), g(i + 1, j), g(i + 1, j + 1)); tri(g(i, j), g(i + 1, j + 1), g(i, j + 1)); }
  }

  // ---- gasket bead round the eye port: a rubber half-round on the shell edge, turning down into the opening
  {
    const rb = 1.6 * MM, B = [-15, 30, 75, 120, 165, 210, 250];
    const L = outline(portF, Math.max(32, Math.round(64 * detail))).map((o) => ({ ...o, w: outward(portF, o.X, o.Y, o.p, o.n) }));
    const rows = B.map((b) => L.map((o) => {
      const c = add(o.p, o.w, 0.8 * MM), nn = add(scl(o.w, Math.cos(b * DEG)), o.n, Math.sin(b * DEG));
      return { p: add(c, nn, rb), n: nn };
    }));
    const last = rows[rows.length - 1];
    rows.push(last.map((v, k) => ({ p: add(v.p, L[k].n, -6 * MM), n: scl(L[k].w, -1) })));
    strip(rows, PZONE.TRIM, true);
  }

  // ---- visor: the shell surface offset VGAP over the port, a square grid squeezed into the superellipse
  {
    const ns = 2 * Math.max(10, Math.round(20 * detail)), nt = 2 * Math.max(4, Math.round(6 * detail));
    // columns packed at the centre (the tab) and at the ears (the rounded ends), rows spanning the height there
    const at = (s, t) => { const X = s - 0.6 * Math.sin(2 * PI * s) / (2 * PI); return visorF.fromXY(X, t * (1 - Math.abs(X) ** PP) ** (1 / PP)); };
    const pt = (s, t) => { const [th, ph] = at(s, t), n = SN(th, ph); return { p: add(S(th, ph), n, VGAP), n }; };
    const rows = [];
    for (let b = 0; b <= nt; b++) { const row = []; for (let a = 0; a <= ns; a++) row.push(pt(-1 + 2 * a / ns, -1 + 2 * b / nt)); rows.push(row); }
    strip(rows, PZONE.VISOR, false);
    // rim: the visor's edge face, a hard crease from the face
    const per = [];
    for (let a = 0; a < ns; a++) per.push([-1 + 2 * a / ns, -1]);
    for (let b = 0; b < nt; b++) per.push([1, -1 + 2 * b / nt]);
    for (let a = ns; a > 0; a--) per.push([-1 + 2 * a / ns, 1]);
    for (let b = nt; b > 0; b--) per.push([-1, -1 + 2 * b / nt]);
    const top = per.map(([s, t]) => pt(s, t)), cen = pt(0, 0).p;
    const G = [top.map((v) => v.p), top.map((v) => add(v.p, v.n, -VRIM))];
    strip(withNormals(G, true, (p, r, c) => { const d = sub(top[c].p, cen); return add(d, top[c].n, -dot(d, top[c].n)); }), PZONE.VISOR, true);
  }

  // ---- revolved studs (visor pivot bosses, HANS posts): profile runs of [radius, height] (mm), crease between runs;
  // the first ring is projected onto the shell, below its surface.
  const revolve = (th, ph, runs, segs, zone) => {
    const o = S(th, ph), ax = SN(th, ph), st = STh(th, ph), sp = SPh(th, ph), tu = unit(st), tv = cross(ax, tu);
    const g11 = dot(st, st), g12 = dot(st, sp), g22 = dot(sp, sp), det = g11 * g22 - g12 * g12;
    const onShell = (d, h) => {
      const a = dot(st, d), b = dot(sp, d), dt = (g22 * a - g12 * b) / det, dp = (g11 * b - g12 * a) / det;
      return add(S(th + dt, ph + dp), SN(th + dt, ph + dp), h);
    };
    runs.forEach((run, ri) => {
      const rows = run.map(([R, h], k) => {
        const q0 = run[Math.max(k - 1, 0)], q1 = run[Math.min(k + 1, run.length - 1)];
        const n2 = unit([q1[1] - q0[1], -(q1[0] - q0[0]), 0]);
        const row = [];
        for (let a = 0; a < segs; a++) {
          const ca = Math.cos(2 * PI * a / segs), sa = Math.sin(2 * PI * a / segs), rad = add(scl(tu, ca), tv, sa);
          const p = ri === 0 && k === 0 ? onShell(scl(rad, R * MM), h * MM) : add(add(o, ax, h * MM), rad, R * MM);
          row.push({ p, n: add(scl(rad, n2[0]), ax, n2[1]) });
        }
        return row;
      });
      strip(rows, zone, true);
    });
    return { o, ax };
  };
  const bossRuns = [[[15, -1], [15, 4.6]], [[15, 4.6], [14.6, 5.5], [13.8, 5.95], [12.5, 6.1]], [[12.5, 6.1], [8, 6.25], [0, 6.35]]];
  const nB = Math.max(16, Math.round(24 * detail));
  const pivR = revolve(PIV, portMid(PIV), bossRuns, nB, PZONE.TRIM), pivL = revolve(-PIV, portMid(-PIV), bossRuns, nB, PZONE.TRIM);
  const hansRuns = [[[5, -1], [5, 4.4], [4.3, 5], [5.9, 5.6], [6, 7.2]], [[6, 7.2], [5.3, 8]], [[5.3, 8], [3, 8.15], [0, 8.2]]];
  const nH = Math.max(12, Math.round(18 * detail)), HTH = 116 * DEG, hansPh = (th) => phiAtY(th, yEdge(th) + 0.042);
  const hR = revolve(HTH, hansPh(HTH), hansRuns, nH, PZONE.TRIM), hL = revolve(-HTH, hansPh(-HTH), hansRuns, nH, PZONE.TRIM);

  // ---- gurney: a spoiler lip across the upper rear, a ramp rising from the crown to a sharp trailing face
  {
    const PG = 63 * DEG, SPAN = 46 * DEG, ns = Math.max(12, Math.round(26 * detail));
    const ramp = [[-40, -0.7], [-30, 1.0], [-20, 3.4], [-11, 6.0], [-4, 8.2], [0, 9.0]], trail = [[0, 9.0], [0.8, -1.2]];
    const G = (prof) => prof.map(([m, h]) => {
      const row = [];
      for (let k = 0; k <= ns; k++) {
        const s = -1 + 2 * k / ns, th = PI + s * SPAN, hf = sstep(1, 0.55, Math.abs(s));
        const ph = PG + m * MM / len(SPh(th, PG)), hh = h < -1 ? h : -0.7 + (h + 0.7) * hf;
        row.push(add(S(th, ph), SN(th, ph), hh * MM));
      }
      return row;
    });
    const along = (p) => { const th = Math.atan2(p[0], -p[2]); return unit(SPh(th, PG)); };
    strip(withNormals(G(ramp), false, (p) => SN(Math.atan2(p[0], -p[2]), PG)), PZONE.SHELL, false);
    strip(withNormals(G(trail), false, along), PZONE.SHELL, false);
  }

  // ---- rolled rubber edge round the bottom opening, then the lining up to the neck hole
  const NECK = [0, -0.111, 0.012], NECKR = 0.075;
  {
    const R = 6 * MM, B = [-65, -35, -5, 25, 55, 85, 115, 150];
    const fr = [];
    for (let i = 0; i < nT; i++) {
      const p = S(TH[i], PM[i]), n = SN(TH[i], PM[i]), t = sub(S(TH[im(i + 1)], PM[im(i + 1)]), S(TH[im(i - 1)], PM[im(i - 1)]));
      let m = unit(cross(n, t));
      if (dot(m, SPh(TH[i], PM[i])) < 0) m = scl(m, -1);
      fr.push({ c: add(p, n, -3 * MM), n, m });
    }
    const rows = B.map((b) => fr.map((f) => { const d = add(scl(f.n, Math.cos(b * DEG)), f.m, Math.sin(b * DEG)); return { p: add(f.c, d, R), n: d }; }));
    strip(rows, PZONE.TRIM, true);
    // lining: from the roll's inner side inward and up to the neck hole, a short sleeve up into it
    const Q = rows[rows.length - 1].map((v) => v.p);
    const G = [0, 1 / 3, 2 / 3, 1].map((t) => Q.map((q) => {
      const a = Math.atan2(q[0] - NECK[0], q[2] - NECK[2]), k = [NECK[0] + NECKR * Math.sin(a), NECK[1], NECK[2] + NECKR * Math.cos(a)];
      const p = [lerp(q[0], k[0], t), lerp(q[1], k[1], t), lerp(q[2], k[2], t)];
      p[1] -= 0.005 * Math.sin(PI * t);
      return p;
    }));
    G.push(G[3].map((k) => { const r = unit([k[0] - NECK[0], 0, k[2] - NECK[2]]); return [k[0] - r[0] * 0.004, k[1] + 0.018, k[2] - r[2] * 0.004]; }));
    strip(withNormals(G, true, (p) => [NECK[0] - p[0], -0.6 * NECKR, NECK[2] - p[2]]), PZONE.PAD, true);
  }

  // ---- head frame: the skull centre 15 mm forward of and 10 mm above the middle of the bounding box
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let k = 0; k < P.length; k += 3) for (let c = 0; c < 3; c++) { lo[c] = Math.min(lo[c], P[k + c]); hi[c] = Math.max(hi[c], P[k + c]); }
  const org = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2 + 0.010, (lo[2] + hi[2]) / 2 - 0.015];
  const toHead = (p) => [(p[0] - org[0]) * scale, (p[1] - org[1]) * scale, (p[2] - org[2]) * scale];
  const positions = new Float32Array(P.length);
  for (let k = 0; k < P.length; k += 3) positions.set(toHead([P[k], P[k + 1], P[k + 2]]), k);
  const eyeTh = 0, eyePh = portMid(0);
  return {
    positions, normals: new Float32Array(NR), zones: new Uint8Array(Z), indices: new Uint32Array(I),
    anchors: {
      eye: toHead(add(S(eyeTh, eyePh), SN(eyeTh, eyePh), VGAP)),
      visorPivotL: toHead(pivL.o), visorPivotR: toHead(pivR.o),
      hansL: toHead(add(hL.o, hL.ax, 4 * MM)), hansR: toHead(add(hR.o, hR.ax, 4 * MM)),
      neck: toHead(NECK), neckRadius: NECKR * scale,
    },
    size: [(hi[0] - lo[0]) * scale, (hi[1] - lo[1]) * scale, (hi[2] - lo[2]) * scale],
  };
}

export { buildHelmet };
