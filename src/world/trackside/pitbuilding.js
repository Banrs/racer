// Pit frame F runs along the lane, away from the track and up. The balcony
// follows the surveyed doors and wraps the corners with the glazed suites.
// Its fascia carries the team displays. The main roof is about 16 m high
// with two storeys, the downhill Spa boxes about 11 m with one.
import { SM } from '../../render/static.js';
import { UP, DOWN, pt } from '../geom.js';
import { SIGNS } from './signs.js';
import { TEAMS } from '../../game/teams.js';
import { bladeShape, roofBlade, finScreen, skins, wrapSign, wingStyle, walk } from './kit.js';

const GLASS = 28.2, BACK = 45.4, OUT = 3.2;              // the storey's front and back; how far a free end stands out past the last garage
const LAMP = [1.0, 0.95, 0.86], GRAPHITE = [0.03, 0.033, 0.038];
// The balcony's section over a floor at h = 0, a folded line: metres out from the glass, metres up. n: how far it stands out.
const edgeLine = (n) => [[0, -0.62], [n - 0.5, -0.62], [n, -0.06], [n - 0.1, -0.02], [n - 0.18, 0.6], [n - 0.02, 0.64], [n - 0.06, 0.78], [n - 0.6, 0.86], [n - 0.65, 0]];
const BAND = 3;                                            // (the face of it the display is let into)

// The plan the storeys follow: a line through the corners P ([a, l] ...) with its bends rounded to radius R, as a
// function of the distance u along it: { a, l, out: [a, l] }, out being the way the wall there faces. ks: stations along
// it, `step` metres apart on the straights.
function planLine(P, R, step = 15) {
  const segs = []; let from = P[0], len = 0;
  const line = (p, q) => { const d = Math.hypot(q[0] - p[0], q[1] - p[1]); if (d < 1e-6) return; const t = [(q[0] - p[0]) / d, (q[1] - p[1]) / d]; segs.push({ u: len, d, at: (x) => ({ a: p[0] + t[0] * x, l: p[1] + t[1] * x, out: [-t[1], t[0]] }) }); len += d; };
  for (let i = 1; i + 1 < P.length; i++) {
    const [p, c, q] = [P[i - 1], P[i], P[i + 1]], n = (a, b) => { const d = Math.hypot(b[0] - a[0], b[1] - a[1]); return [(b[0] - a[0]) / d, (b[1] - a[1]) / d]; };
    const t0 = n(p, c), t1 = n(c, q), s = [c[0] - t0[0] * R, c[1] - t0[1] * R], o = [s[0] + t1[0] * R, s[1] + t1[1] * R], d = R * Math.PI / 2;
    line(from, s);
    segs.push({ u: len, d, corner: true, at: (x) => { const w = x / R, v = [-t1[0] * Math.cos(w) + t0[0] * Math.sin(w), -t1[1] * Math.cos(w) + t0[1] * Math.sin(w)]; return { a: o[0] + v[0] * R, l: o[1] + v[1] * R, out: v }; } });
    len += d; from = [c[0] + t1[0] * R, c[1] + t1[1] * R];
  }
  line(from, P.at(-1));
  const at = (u) => { let s = segs[0]; for (const q of segs) if (u >= q.u - 1e-9) s = q; return s.at(Math.max(0, Math.min(s.d, u - s.u))); };
  const ks = [];
  for (const s of segs) { const n = s.corner ? 8 : Math.max(1, Math.round(s.d / step)); for (let i = 0; i < n; i++) ks.push(s.u + s.d * i / n); }
  ks.push(len);
  return { at, ks, len };
}

// B: the solid chunk, glass: the see-through one. o: { id: circuit, tower: whether race control adjoins the end at a1,
// storeys: 1 or 2, display: material of the boards; where the front is not one straight line, at(a): the frame of the
// front there; back: the storey's back, nose: the roof's front edge (l), foot: how far down its walls go, first: the
// first door's team }. Returns where the pit straight's floods sit: { l, h }.
function pitBuilding(B, glass, F, a0, a1, bays, o) {
  const style = wingStyle(o.id), bw = (a1 - a0) / bays, toTrack = [-F.lx, 0, -F.lz], back = o.back || BACK, at = o.at || walk(F), X = (a, l, h) => pt(at(a), 0, l, h), foot = o.foot ?? -0.25;
  const A = a0 - OUT, Z = o.tower ? a1 + 0.46 : a1 + OUT;
  // the lower storey's ends and back: smooth panels round the garages
  const wall = (a, l, c, r, hint) => { const n = Math.ceil(Math.abs(c - a) / 20) || 1; for (let i = 0; i < n; i++) { const p = a + (c - a) * i / n, q = a + (c - a) * (i + 1) / n, w = Math.hypot(q - p, r - l); B.quad(X(p, l, foot), X(q, r, foot), X(q, r, 4.6), X(p, l, 4.6), SM.WING, style.shell, hint, [i * w, foot, (i + 1) * w, 4.6]); } }, rear = back - 0.4;
  wall(a0 - 0.48, 27, a0 - 0.48, rear, [-F.tx, 0, -F.tz]); wall(a1 + 0.48, 27, a1 + 0.48, rear, [F.tx, 0, F.tz]); wall(a0 - 0.48, rear, a1 + 0.48, rear, [F.lx, 0, F.lz]);
  B.box(at(a0), -0.48, 0.45, 26.98, 27.02, foot, 4.6, SM.PAINT, style.shell, 'bt');
  const wide = Math.min(13, (rear - 27) * 0.72);
  B.sign(X(a0 - 0.5, (27 + rear) / 2, 2.5), [F.lx, 0, F.lz], wide, wide / 16, SIGNS.circuit, [1, 1, 1], SM.SIGN, [-F.tx, 0, -F.tz]);

  // one storey: its ribbon, its glass and its floor. set: metres its glass stands behind the garage front's glass line,
  // nose: how far the ribbon stands out from that glass on the lane's side
  const storey = (h, top, set, nose) => {
    const g = GLASS + set, b = back - set * 0.4, m = (A + Z) / 2;
    const plan = o.tower ? planLine([[Z, g], [A, g], [A, b], [Z, b]], 3) : planLine([[m, b], [Z, b], [Z, g], [A, g], [A, b], [m, b]], 3);
    const W = (u, d, y) => { const p = plan.at(u); return X(p.a + p.out[0] * d, p.l + p.out[1] * d, h + y); };
    const line = (u) => { const lane = Math.max(0, -plan.at(u).out[1]); return edgeLine(0.9 + (nose - 0.9) * lane * lane * (3 - 2 * lane)); };
    const p0 = plan.at(0).out, L0 = line(0);
    for (let i = 0; i + 1 < L0.length; i++) {
      const [d, y] = [L0[i + 1][0] - L0[i][0], L0[i + 1][1] - L0[i][1]], side = [F.tx * p0[0] * y + F.lx * p0[1] * y, -d, F.tz * p0[0] * y + F.lz * p0[1] * y];
      skins(B, W, (u) => line(u).slice(i, i + 2), plan.ks, 0, plan.len, 1, { ref: 0, side })(0, 1, i ? (i === BAND ? SM.PAINT : SM.WING) : style.mat, i ? (i === BAND ? GRAPHITE : style.shell) : style.soffit);
    }
    for (let i = 0; i + 1 < plan.ks.length; i++) {
      const [u, v] = [plan.ks[i], plan.ks[i + 1]], q = plan.at((u + v) / 2).out, hint = [F.tx * q[0] + F.lx * q[1], 0, F.tz * q[0] + F.lz * q[1]];
      B.quad(W(u, 0, 0), W(v, 0, 0), W(v, 0, top - h), W(u, 0, top - h), SM.CURTAIN, [0.1 + 0.3 * (h > 6), (top - h) / 10, 0], hint, [u, 0, v, top - h]);
      const e = (w) => line(w)[8][0], r = (w) => line(w)[6][0] - 0.12;
      B.quad(W(u, 0, 0), W(v, 0, 0), W(v, e(v), 0), W(u, e(u), 0), SM.CONCRETE, [0.86, 0.85, 0.82], UP);
      glass.quad(W(u, r(u), 0.76), W(v, r(v), 0.76), W(v, r(v), 1.12), W(u, r(u), 1.12), SM.PANE, [1, 1, 1], hint);
      // the storey's roof edge and deck
      B.quad(W(u, 0.5, top - h - 0.02), W(v, 0.5, top - h - 0.02), W(v, 0.5, top - h + 0.3), W(u, 0.5, top - h + 0.3), SM.PAINT, style.shell, hint);
      B.quad(W(u, 0, top - h - 0.02), W(v, 0, top - h - 0.02), W(v, 0.5, top - h - 0.02), W(u, 0.5, top - h - 0.02), SM.PAINT, style.shell, DOWN);
      if (q[1] > 0.99) finScreen(B, (w, l, y) => W(w, l, y), u, v, Math.max(1, Math.round((v - u) / 1.05)), () => 0.95, () => top - h + 0.15, (w) => w / 70, style);
    }
    B.quad(X(A - 0.5, g - 0.5, top + 0.28), X(Z + (o.tower ? 0 : 0.5), g - 0.5, top + 0.28), X(Z + (o.tower ? 0 : 0.5), b + 0.5, top + 0.28), X(A - 0.5, b + 0.5, top + 0.28), SM.ROOF, [0.5, 0.505, 0.51], UP);
    // The balcony is one long terrace. Low glass screens part the teams on it, falling from the storey's wall to the rail,
    // each with a slim post at its foot that carries the floor above. (Solid walls from floor to ceiling, one to every
    // garage, stood along the front like a flight of stairs.)
    for (let k = 0; k <= bays; k++) {
      const a = a0 + k * bw, l0 = g - 0.7, l1 = g - nose + 0.8;
      B.beam(X(a, g - 0.45, h), X(a, g - 0.45, top), 0.12, 0.3, 0.3, SM.PAINT, style.strut);
      for (const side of [1, -1]) glass.quad(X(a, l0, h + 0.06), X(a, l1, h + 0.06), X(a, l1, h + 1.12), X(a, l0, h + 1.9), SM.PANE, [1, 1, 1], [F.tx * side, 0, F.tz * side]);
      B.beam(X(a, l0, h + 1.92), X(a, l1, h + 1.14), 0.03, 0.04, 0.04, SM.PAINT, style.strut);
    }
    if (o.tower) for (const u of [0, plan.len]) { const L = line(u), c = W(u, 0.4, 0); for (let j = 0; j < 7; j++) B.tri(c, W(u, ...L[j]), W(u, ...L[j + 1]), SM.WING, style.shell, [F.tx, 0, F.tz]); }
    return edgeLine(nose).slice(BAND, BAND + 2).map(([d, y]) => [g - d, h + y]);   // the display's face over the lane, [l, h]
  };
  const face = storey(5.02, 9.42, 0, 3.4);
  // the teams' names on the ribbon over their doors, and a flush work light in its underside over each apron
  for (let k = 0; k < bays; k++) {
    const a = a0 + (k + 0.5) * bw;
    wrapSign(B, (x, l, h) => X(a + x, l, h), face, 5.01, 5.6, 4.2, SIGNS.team(((k >> 1) + (o.first || 0)) % TEAMS.length), o.display, 1, toTrack);
    B.quad(X(a - 1.3, 26.1, 4.385), X(a + 1.3, 26.1, 4.385), X(a + 1.3, 26.24, 4.385), X(a - 1.3, 26.24, 4.385), SM.LAMP, LAMP, DOWN, [9000, 0, 9000, 0]);
  }
  const two = o.storeys === 2, deck = two ? 13.7 : 9.7, end = o.tower ? Z + 0.2 : Z + 1.6, start = A - 1.6;
  if (two) storey(10.02, 13.4, 1.3, 6.3);
  const shape = bladeShape({ lt: back + 3, lf: o.nose ?? (two ? 22.4 : 21.6), crease: deck + 1.1, length: end - start });
  const { uOf } = roofBlade(B, glass, X, shape, { from: start, to: end, unit: 1, steps: Math.max(12, Math.round((end - start) / 5)), ribs: Math.round((end - start) / 3.8), style });
  const under = (a, l, dh = 0) => X(a, l, shape.at(uOf(a), (shape.lt - l) / shape.reach).h - dh);
  let flood = null;
  for (let k = 0; k < bays; k++) {
    const a = a0 + (k + 0.5) * bw;
    // struts in V from the deck; floods and the lane's light flush in the underside where the glass begins
    if (k % 2 === 0) for (const [l, d] of [[GLASS + 2.4, 1], [back - 2.6, -1]]) for (const x of [-3, 3]) B.beam(X(a + x * 0.12, l, deck), under(a + x, l - d * 0.6, -0.1), 0.18, 0.3, 0.18, SM.PAINT, style.strut);
    const l = shape.lt - shape.reach * shape.tg + 0.7, pane = (w, r, dh, mat, col, uv) => B.quad(under(a - w, l - r, dh), under(a + w, l - r, dh), under(a + w, l + r, dh), under(a - w, l + r, dh), mat, col, DOWN, uv);
    pane(0.8, 0.28, 0.015, SM.PAINT, GRAPHITE); pane(0.72, 0.2, 0.03, SM.LAMP, LAMP, [90000, 0, 90000, 0]);
    flood ||= { l, h: under(a, l)[1] - at(a).y };
  }
  if (!o.at) flood.occludes = mb => behindWall(mb, F, rear, a0, a1, foot + 0.1, 4.5);
  return flood;
}

// Looking back through a rectangular wall from a vertex gives four half
// spaces of possible eye positions. All vertices share the same wall edges,
// so only the tightest slope at each edge survives their intersection.
// Work in the pit's sheared frame. The wall above extends beyond all four
// edges to allow for depth and raster precision.
function behindWall(mb, F, wall, left, right, low, high) {
  const gy = F.gy || 0;
  let l = -Infinity, r = Infinity, b = -Infinity, t = Infinity;
  for (let i = 0; i < mb.vcount * 8; i += 8) {
    const x = mb.f32[i] - F.x, z = mb.f32[i + 2] - F.z;
    const d = x * F.lx + z * F.lz - wall;
    if (d <= 0) return null;
    const a = x * F.tx + z * F.tz, h = mb.f32[i + 1] - F.y - gy * a;
    l = Math.max(l, (left - a) / d); r = Math.min(r, (right - a) / d);
    b = Math.max(b, (low - h) / d); t = Math.min(t, (high - h) / d);
  }
  return ({ pos, near, proj }) => {
    const x = pos[0] - F.x, z = pos[2] - F.z, d = wall - x * F.lx - z * F.lz;
    // Keep the mesh when the near plane might cut through the wall.
    if (d <= 0 || !proj[11] || d <= near * (1 + (1 + Math.abs(proj[8])) / proj[0] + (1 + Math.abs(proj[9])) / proj[5])) return false;
    const a = x * F.tx + z * F.tz, h = pos[1] - F.y - gy * a;
    return a > left + l * d && a < right + r * d && h > low + b * d && h < high + t * d;
  };
}

export { pitBuilding, planLine };
