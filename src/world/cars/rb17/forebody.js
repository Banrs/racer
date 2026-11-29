// Class-A procedural forebody for the Red Bull RB17: nose, bonnet and front fenders.
//
// The painted skin is two smooth surfaces fitted to the reference car (fitdata.js, tools/rb17/fit_fore.py):
//   deck   the upper skin, a height field h(s, w) (package.js upperDeckH)
//   skirt  what hangs from the deck's outer edge all the way round, as one B-spline surface P(t, p): the brow lip
//          at the nose, the cheek and leg at the front corner, the fender's roll and outer wall along the flank.
//          t runs along the plan silhouette from the nose tip aft, p from the deck edge down to the lower edge.
// The deck is bent over its last 70 mm to meet the skirt's first row in position and slope, so there is no seam.
// Over the wheel the fender crown is two layers: the upper deck stops at a lip (the gap edge) and a lower shelf
// runs on beneath it out to the skirt, which leaves the pressure-relief gap of photos 005, 010 and 011.
// Also here: suspension bay, flush headlamp, inboard louvres, nose keel, front wing, bay structure.
// Authoring Car Frame: [s, w, h] in metres (s = aft from axle midpoint, w = right, h = up).
import { TAU, clamp, lerp, sstep, sstep5, vAdd, vSub, vScale, vDot, vCross, vLen, vNorm, vLerp, linspace, pchipPts, CubicSpline1D, NurbsSurface, RailLoft, analyticSurface, sdfCapsule, sdfPolygon, sdfRoundedBox, emitSurface, emitTrimFlange, emitWing, emitThickSurface } from './cad.js';
import { PKG, GH_S0, upperDeckH, greenhouseEdge, FOREBODY_AFT_S } from './package.js';
import { FIT } from './fitdata.js';
import { ZONE } from '../../carslot.js';

const pairs = (flat, n = 2) => { const out = []; for (let i = 0; i < flat.length; i += n) out.push(flat.slice(i, i + n)); return out; };

function buildNonUniformGrid(segments) {
  const out = [];
  for (let k = 0; k < segments.length; k++) {
    const [a, b, n] = segments[k];
    const arr = linspace(a, b, n);
    for (let i = k === 0 ? 0 : 1; i < arr.length; i++) out.push(arr[i]);
  }
  return out;
}

// ---- Skirt -----------------------------------------------------------------------------------------
const _skirt = (() => {
  const { nt, np, c } = FIT.skirt;
  const grid = [];
  for (let i = 0; i < nt; i++) {
    const row = [];
    for (let j = 0; j < np; j++) { const k = (i * np + j) * 3; row.push([c[k], c[k + 1], c[k + 2]]); }
    grid.push(row);
  }
  return new NurbsSurface(grid);
})();

// Ahead of the wheel opening the skirt's last row turns under into the lip's return (same t, q from the turn inboard).
const _lipReturn = (() => {
  const { nt, np, c } = FIT.lipReturn;
  const grid = [];
  for (let i = 0; i < nt; i++) {
    const row = [];
    for (let j = 0; j < np; j++) { const k = (i * np + j) * 3; row.push([c[k], c[k + 1], c[k + 2]]); }
    grid.push(row);
  }
  return new NurbsSurface(grid);
})();

// t at which the skirt's lower edge reaches the front of the wheel opening: the leg's rear edge.
const T_LEG_END = (() => {
  const sArch = PKG.archF.s - PKG.archF.r - 0.004;
  let lo = 0.3, hi = 0.8;
  for (let it = 0; it < 30; it++) {
    const mid = 0.5 * (lo + hi);
    if (_skirt.frame(mid, 1).p[0] < sArch) lo = mid; else hi = mid;
  }
  return 0.5 * (lo + hi);
})();

// The skirt's first row is the deck's outer edge. Sampled once: plan position, height, and the slope the
// skirt leaves with (height gained per metre going inboard, square to the edge).
const EDGE_N = 480;
const _edge = (() => {
  const s = new Float64Array(EDGE_N), w = new Float64Array(EDGE_N), h = new Float64Array(EDGE_N);
  const gs = new Float64Array(EDGE_N), gw = new Float64Array(EDGE_N);
  for (let i = 0; i < EDGE_N; i++) {
    const fr = _skirt.frame(i / (EDGE_N - 1), 0);
    s[i] = fr.p[0]; w[i] = fr.p[1]; h[i] = fr.p[2];
    // A height field with this normal has the gradient (-ns / nh, -nw / nh).
    const nh = Math.max(0.25, fr.n[2]);
    gs[i] = -fr.n[0] / nh; gw[i] = -fr.n[1] / nh;
  }
  return { s, w, h, gs, gw };
})();

// Deck boundary as a closed polygon in plan (closed across the centre line and behind the forebody).
const _deckPoly = (() => {
  const poly = [];
  for (let i = 0; i < EDGE_N; i++) poly.push([_edge.s[i], _edge.w[i]]);
  const last = poly[poly.length - 1];
  poly.push([last[0] + 0.2, last[1]], [last[0] + 0.2, -0.2], [_edge.s[0], -0.2]);
  return poly;
})();

// Nearest point of the deck edge to (s, w): distance and fractional sample index. The edge is taken as a C2
// spline through the samples and the foot point found by Gauss-Newton from a coarse scan, so the distance has
// no facets (a polyline's would print a fan of creases onto the deck through the lock below).
const _edgeIndex = Array.from({ length: EDGE_N }, (_, i) => i);
const _edgeSpS = new CubicSpline1D(_edgeIndex, Array.from(_edge.s));
const _edgeSpW = new CubicSpline1D(_edgeIndex, Array.from(_edge.w));
function nearestEdge(s, w) {
  const es = _edge.s, ew = _edge.w;
  let best = 0, bd = Infinity;
  for (let i = 0; i < EDGE_N; i += 6) {
    const d = (es[i] - s) * (es[i] - s) + (ew[i] - w) * (ew[i] - w);
    if (d < bd) { bd = d; best = i; }
  }
  for (let i = Math.max(0, best - 5); i <= Math.min(EDGE_N - 1, best + 5); i++) {
    const d = (es[i] - s) * (es[i] - s) + (ew[i] - w) * (ew[i] - w);
    if (d < bd) { bd = d; best = i; }
  }
  let k = best, rx = 0, ry = 0;
  for (let it = 0; it < 4; it++) {
    rx = s - _edgeSpS.eval(k); ry = w - _edgeSpW.eval(k);
    const tx = _edgeSpS.deriv(k), ty = _edgeSpW.deriv(k);
    k = clamp(k + (rx * tx + ry * ty) / (tx * tx + ty * ty || 1), 0, EDGE_N - 1);
  }
  rx = s - _edgeSpS.eval(k); ry = w - _edgeSpW.eval(k);
  return { d: Math.hypot(rx, ry), k };
}

// ---- Fender cap and the slot along its edge ----------------------------------------------------------
// Over the wheel the fender is two layers (photos 002, 004, 005, 011). The cap is the upper one: the deck's own
// surface (package.js upperDeckH), ending in a crisp edge about 5 mm thick, the lip. The outer body carries on
// beneath it as a shoulder and runs on under the lip, in its shadow: a hairline of a step at the forward end,
// 10 mm by the wheel's crown, 15 mm at the rear corner (read off the side photograph column by column).
// The shoulder's surface is a second loft (FIT.loft.low); both were fitted to the same skin for the first and
// last 60 mm of the lip's run, so the step opens from nothing at both ends.
const [GAP_S0, GAP_S1] = FIT.gap.range;
const GAP_EASE = FIT.gap.ease;
const GAP_UNDER = 0.032;         // how far the shoulder runs on beneath the cap where the slot is closed
const GAP_REVEAL = 0.004;        // where it is open: paint ends this far outboard of the lip, then the throat
const GAP_THROAT = 0.030;        // depth the throat reaches beneath the cap
const LIP_THICK = 0.0052;        // thickness of the cap's edge where the slot is fully open (photo 004)
const _outerField = new RailLoft(FIT.loft, FIT.loft.low);
const _gapEdgeW = pchipPts(pairs(FIT.gap.edge).filter((_, i, a) => i % 3 === 0 || i === a.length - 1));
const gapEdgeW = (s) => _gapEdgeW.eval(clamp(s, GAP_S0, GAP_S1));
const inGap = (s) => s > GAP_S0 && s < GAP_S1;
const gapOpen = (s) => sstep5(GAP_S0, GAP_S0 + GAP_EASE, s) * (1 - sstep5(GAP_S1 - GAP_EASE, GAP_S1, s));
// Nothing under the lip is black (user's note on photo 004): the shoulder simply runs on beneath the cap and
// lies in the shadow it casts. So the throat is closed everywhere; this would be 1 where a vent should open.
const throatOpen = (_s) => 0;
// Inner edge of the painted shoulder, measured from the lip (negative = beneath the cap).
const shelfInner = (s) => lerp(-GAP_UNDER, GAP_REVEAL, throatOpen(s));
const deckRaw = upperDeckH;
// Along the cap's outboard side the height of its edge above the shoulder was read off the side photograph
// (FIT.gapStep). Forward of the first reading it eases to nothing where the lip starts; behind the last one
// (the rear corner) the two lofts' own difference carries on.
const _stepM = pchipPts(pairs(FIT.gapStep));
const STEP_S0 = FIT.gapStep[0], STEP_S1 = FIT.gapStep[FIT.gapStep.length - 2];
const measuredStep = (s) => (s <= STEP_S0 ? _stepM.eval(STEP_S0) * sstep5(GAP_S0, STEP_S0, s) : _stepM.eval(Math.min(s, STEP_S1)));
const stepPinned = (s) => 1 - sstep5(STEP_S1, STEP_S1 + 0.07, s);
// The lofts' own step: the lower loft, never above the cap, and nothing at both ends of the lip's run.
const loftStep = (s, w) => { const open = gapOpen(s); return open <= 0 ? 0 : Math.max(0, upperDeckH(s, w) - _outerField.eval(s, w)) * open; };
// Shoulder beneath and outboard of the cap.
function shelfRaw(s, w) {
  const inner = upperDeckH(s, w);
  if (!inGap(s)) return inner;
  let h = inner - loftStep(s, w);
  const k = stepPinned(s);
  if (k > 0) {
    // Bring the step at the lip to the measured one; the adjustment fades out over the shoulder.
    const wl = gapEdgeW(s) + 0.005;
    h -= (measuredStep(s) - loftStep(s, wl)) * k * (1 - sstep(0.005, 0.060, w - gapEdgeW(s)));
  }
  return h;
}
// Height of the cap's skin above the shoulder where it shows, just outboard of the lip.
const gapStep = (s) => { const w = gapEdgeW(s) + 0.005; return upperDeckH(s, w) - shelfRaw(s, w); };

// ---- Deck layers, bent to meet the skirt -----------------------------------------------------------
const LOCK_D = 0.07;
const _lock = (() => {
  const err = new Float64Array(EDGE_N), slope = new Float64Array(EDGE_N);
  const eps = 0.003;
  for (let i = 0; i < EDGE_N; i++) {
    const i0 = Math.max(0, i - 1), i1 = Math.min(EDGE_N - 1, i + 1);
    // inboard normal of the edge in plan (the deck lies to the left going aft along the right-hand edge)
    let tx = _edge.s[i1] - _edge.s[i0], ty = _edge.w[i1] - _edge.w[i0];
    const tl = Math.hypot(tx, ty) || 1; tx /= tl; ty /= tl;
    const nx = ty, ny = -tx;
    const here = shelfRaw(_edge.s[i], _edge.w[i]);
    const inside = shelfRaw(_edge.s[i] + nx * eps, _edge.w[i] + ny * eps);
    err[i] = _edge.h[i] - here;
    // What the skirt's own tangent plane rises by per metre going inboard, less what the fitted deck does.
    slope[i] = (_edge.gs[i] * nx + _edge.gw[i] * ny) - (inside - here) / eps;
  }
  // The slope the skirt leaves with is noisier than its position: average it along the edge (about 60 mm).
  // The position is kept exact, or the deck would part from the skirt wherever the difference changes quickly.
  const smooth = (a) => {
    const out = new Float64Array(EDGE_N), r = 6;
    for (let i = 0; i < EDGE_N; i++) {
      let sum = 0, wsum = 0;
      for (let k = -r; k <= r; k++) {
        const j = clamp(i + k, 0, EDGE_N - 1), wgt = 1 - Math.abs(k) / (r + 1);
        sum += a[j] * wgt; wsum += wgt;
      }
      out[i] = sum / wsum;
    }
    return out;
  };
  return { err: new CubicSpline1D(_edgeIndex, Array.from(err)), slope: new CubicSpline1D(_edgeIndex, Array.from(smooth(slope))) };
})();

function lockTerm(s, w) {
  const near = nearestEdge(s, w);
  if (near.d >= LOCK_D) return 0;
  return (_lock.err.eval(near.k) + _lock.slope.eval(near.k) * near.d) * (1 - sstep5(0, LOCK_D, near.d));
}

// Upper layer: the visible bonnet and fender crown. Inside the gap's span it stops at the lip, well clear of the
// skirt, and is left as fitted; elsewhere it is the whole deck and meets the skirt.
function deckUpper(s, w) {
  const sc = clamp(s, -2.66, FOREBODY_AFT_S + 0.2);
  const free = sstep5(GAP_S0, GAP_S0 + 0.02, sc) * (1 - sstep5(GAP_S1 - 0.02, GAP_S1, sc));
  return deckRaw(sc, w) + (free >= 1 ? 0 : lockTerm(sc, w) * (1 - free));
}
// Lower layer: the shelf under the gap, the same surface as the upper layer outside the gap's span.
function deckLower(s, w) {
  const sc = clamp(s, -2.66, FOREBODY_AFT_S + 0.2);
  return shelfRaw(sc, w) + lockTerm(sc, w);
}

const _deckSurf = analyticSurface((s, w) => [s, w, deckUpper(s, w)], 1.5e-3, 1.5e-3);
const _shelfSurf = analyticSurface((s, w) => [s, w, deckLower(s, w)], 1.5e-3, 1.5e-3);
const deckFrame = (s, w) => _deckSurf.frame(s, w);

// ---- Outlines traced from the reference car --------------------------------------------------------
const _bayPoly = pairs(FIT.bay);
const _bayBox = _bayPoly.reduce((b, p) => [Math.min(b[0], p[0]), Math.max(b[1], p[0]), Math.min(b[2], p[1]), Math.max(b[3], p[1])], [9, -9, 9, -9]);
function sdfBay(s, w) {
  if (s < _bayBox[0] - 0.06 || s > _bayBox[1] + 0.06 || w < _bayBox[2] - 0.06 || w > _bayBox[3] + 0.06) return 0.06;
  return sdfPolygon(s, w, _bayPoly);
}
// The opening's rim rolls in (photos 002, 010): tight along the front and along the foot of the fender's wall,
// full along the inboard side and round the aft tip, where the skin stands well above the opening's dark edge.
// The traced outline is that dark edge, so the skin is cut back from it by the roll's radius.
function bayRoll(s, w) {
  const inboard = 1 - sstep(0.22, 0.62, (w - 0.24 - 0.36 * (s + 2.07)) / 0.30);
  const aft = sstep(-2.03, -1.90, s);
  return lerp(0.0045, 0.017, Math.max(inboard * aft, sstep(-1.32, -1.20, s) * 0.8));
}

// Five slim louvres along the outboard side of the bay: centre, direction, half-length.
const _louvres = pairs(FIT.louvres, 5).map(([cs, cw, ax, ay, hl]) => {
  const len = Math.max(0.016, hl - 0.004);
  return { a: [cs - ax * len, cw - ay * len], b: [cs + ax * len, cw + ay * len], r: 0.0048 };
});
function sdfLouvres(s, w) {
  if (s < -1.80 || s > -1.14 || w < 0.55 || w > 0.74) return 0.05;
  let d = Infinity;
  for (const L of _louvres) d = Math.min(d, sdfCapsule(s, w, L.a[0], L.a[1], L.b[0], L.b[1], L.r));
  return d;
}

// Headlamp: the outline traced in the front photograph and laid on the skin (tools/rb17/onskin.py): a pod on the
// fender's front face and a slim strip running from it along the brow. Its two long sides are paired point by
// point; x runs along the lamp from the pod's head (0) to the strip's tip (1), a across it from the brow side (-1)
// to the aft side (+1).
const _lamp = (() => {
  const aft = pairs(FIT.lampOutline.aft), brow = pairs(FIT.lampOutline.brow);
  const M = aft.length;
  const centre = [], half = [];
  for (let k = 0; k < M; k++) {
    const vx = 0.5 * (aft[k][0] - brow[k][0]), vy = 0.5 * (aft[k][1] - brow[k][1]);
    centre.push([0.5 * (aft[k][0] + brow[k][0]), 0.5 * (aft[k][1] + brow[k][1])]);
    half.push([vx, vy]);
  }
  // Both ends close to a point; keep a sliver of width there so the surfaces built on it do not fold.
  for (const [end, next] of [[0, 1], [M - 1, M - 2]]) {
    const l = Math.hypot(half[next][0], half[next][1]) || 1;
    if (Math.hypot(half[end][0], half[end][1]) < 0.0012) half[end] = [half[next][0] / l * 0.0012, half[next][1] / l * 0.0012];
  }
  const poly = [];
  for (let k = 0; k < M; k++) poly.push([centre[k][0] + half[k][0], centre[k][1] + half[k][1]]);
  for (let k = M - 1; k >= 0; k--) poly.push([centre[k][0] - half[k][0], centre[k][1] - half[k][1]]);
  const box = poly.reduce((b, p) => [Math.min(b[0], p[0]), Math.max(b[1], p[0]), Math.min(b[2], p[1]), Math.max(b[3], p[1])], [9, -9, 9, -9]);
  const at = (x, a) => {
    const f = clamp(x, 0, 1) * (M - 1), i = Math.min(M - 2, Math.floor(f)), u = f - i;
    return [
      lerp(centre[i][0], centre[i + 1][0], u) + a * lerp(half[i][0], half[i + 1][0], u),
      lerp(centre[i][1], centre[i + 1][1], u) + a * lerp(half[i][1], half[i + 1][1], u),
    ];
  };
  return { poly, box, at, centre, half, M };
})();
const LAMP_M = _lamp.M;
// Along the brow the paint between the lens and the deck's edge is only a few millimetres wide, too thin for the
// deck's grid to hold, and at the pod it turns through the tight roll of the front corner. So that paint is a band
// of its own all along the lamp, lens edge to skirt, and the deck is cut back to the skirt there.
const _surround = (() => {
  const N = 180, x0 = 0;
  const foot = (x) => {
    const p = _lamp.at(x, -1), k = nearestEdge(p[0], p[1]).k;
    return [_edgeSpS.eval(k), _edgeSpW.eval(k)];
  };
  // Cut-out of the deck: the lens plus the band, the band's outer side pushed 4 mm past the deck edge.
  const cut = [];
  for (let k = 0; k < LAMP_M; k++) cut.push(_lamp.at(k / (LAMP_M - 1), 1));
  for (let i = N; i >= 0; i--) {
    const x = x0 + (1 - x0) * (i / N), p = _lamp.at(x, -1), f = foot(x);
    const dx = f[0] - p[0], dy = f[1] - p[1], dl = Math.hypot(dx, dy) || 1;
    cut.push([f[0] + dx / dl * 0.004, f[1] + dy / dl * 0.004]);
  }
  for (let k = LAMP_M - 1; k >= 0; k--) {
    const x = k / (LAMP_M - 1);
    if (x <= x0 + 1e-9) cut.push(_lamp.at(x, -1));
  }
  return { x0, foot, cut };
})();
function sdfLamp(s, w) {
  const b = _lamp.box;
  if (s < b[0] - 0.05 || s > b[1] + 0.05 || w < b[2] - 0.05 || w > b[3] + 0.05) return 0.05;
  return sdfPolygon(s, w, _surround.cut);
}

// Wheel opening and the fender tail's lower and rear edge, seen from the side: the region cut from the skirt's wall.
const _wallCut = (() => {
  const raw = pairs(FIT.wallEdge);
  const A = PKG.archF, poly = [];
  // Leg: bottom edge and its upright rear edge up to the axle line.
  for (const p of raw) if (p[0] < A.s - A.r - 0.004) poly.push(p);
  // The opening itself is the true circle, from the axle line forward of the wheel over the top to where the tail starts.
  const tailStart = raw.findIndex((p) => p[0] > A.s && p[1] < A.h + 0.075);
  const end = raw[tailStart], aEnd = Math.atan2(end[1] - A.h, end[0] - A.s);
  for (let k = 0; k <= 48; k++) {
    const a = lerp(Math.PI, aEnd, k / 48);
    poly.push([A.s + A.r * Math.cos(a), A.h + A.r * Math.sin(a)]);
  }
  // Tail: down its front edge, along the bottom, up the rear edge.
  for (let i = tailStart + 1; i < raw.length; i++) poly.push(raw[i]);
  const last = poly[poly.length - 1];
  poly.push([last[0] + 0.3, last[1] + 0.06], [last[0] + 0.3, -0.3], [poly[0][0], -0.3]);
  return poly;
})();

function cleanTrimLoop(surf, loop, minDist, keep = null) {
  const kept = [];
  let prev = null;
  for (const pt of loop.pts) {
    const p = surf.frame(pt.u, pt.v).p;
    if (keep && !keep(p)) continue;
    if (!prev || vLen(vSub(p, prev)) >= minDist) { kept.push(pt); prev = p; }
  }
  if (loop.closed && !keep && kept.length >= 3) {
    const a = surf.frame(kept[0].u, kept[0].v).p, b = surf.frame(kept[kept.length - 1].u, kept[kept.length - 1].v).p;
    if (vLen(vSub(a, b)) < minDist * 0.6) kept.pop();
  }
  return { closed: loop.closed && !keep, pts: kept };
}

function loopInfo(surf, loop) {
  let s0 = Infinity, s1 = -Infinity, w0 = Infinity, w1 = -Infinity, sc = 0, wc = 0;
  for (const pt of loop.pts) {
    const p = surf.frame(pt.u, pt.v).p;
    s0 = Math.min(s0, p[0]); s1 = Math.max(s1, p[0]); w0 = Math.min(w0, p[1]); w1 = Math.max(w1, p[1]);
    sc += p[0]; wc += p[1];
  }
  const n = loop.pts.length || 1;
  return { s0, s1, w0, w1, sc: sc / n, wc: wc / n, closed: loop.closed };
}

// ---- Section 1: painted deck, shelf and gap lip ----------------------------------------------------

function addDeck(mesh) {
  // Grid lines fall exactly on both ends of the gap's span, where the deck hands over to the shelf.
  const us = buildNonUniformGrid([
    [-2.600, -2.300, 30],
    [-2.300, GAP_S0, 36],
    [GAP_S0, GAP_S1, 98],
    [GAP_S1, FOREBODY_AFT_S, 13],
  ]);
  const ws = buildNonUniformGrid([
    [0.000, 0.540, 50],
    [0.540, 0.740, 24],      // finer across the louvres
    [0.740, 1.010, 28],
  ]);

  const trimUpper = (s, w) => {
    let d = -sdfPolygon(s, w, _deckPoly);
    d = Math.min(d, FOREBODY_AFT_S - s);
    if (s >= GH_S0) d = Math.min(d, w - greenhouseEdge(s).w);
    d = Math.min(d, sdfBay(s, w) - bayRoll(s, w), sdfLamp(s, w), sdfLouvres(s, w));
    if (inGap(s)) d = Math.min(d, gapEdgeW(s) - w);
    return d;
  };

  const { loops } = emitSurface(mesh, _deckSurf, us, ws, { trim: trimUpper, zone: ZONE.PAINT, ao: 1.0, mirror: true });

  for (const loop of loops) {
    const info = loopInfo(_deckSurf, loop);
    // Suspension bay: a deep rolled rim into the carbon bay
    if (info.closed && info.s1 - info.s0 > 0.6 && info.wc > 0.3 && info.wc < 0.56 && info.w1 < 0.66) {
      emitTrimFlange(mesh, _deckSurf, cleanTrimLoop(_deckSurf, loop, 0.010), {
        rollR: (p) => bayRoll(p[0], p[1]), depth: 0.075, rollSegs: 6, depthSegs: 2,
        zone: ZONE.PAINT, innerZone: ZONE.CARBON, aoStart: 1.0, aoEnd: 0.08, mirror: true,
      });
      continue;
    }
    // Louvres
    if (info.closed && info.s1 - info.s0 < 0.12 && info.w1 - info.w0 < 0.08 && info.wc > 0.55 && info.wc < 0.74 && info.sc > -1.80 && info.sc < -1.14) {
      emitTrimFlange(mesh, _deckSurf, cleanTrimLoop(_deckSurf, loop, 0.004), {
        rollR: 0.0018, depth: 0.012, rollSegs: 2, depthSegs: 1,
        zone: ZONE.PAINT, innerZone: ZONE.CARBON, aoStart: 0.96, aoEnd: 0.15, mirror: true,
      });
    }
  }

  // Shoulder beneath the cap, out to the skirt.
  const trimShelf = (s, w) => Math.min(-sdfPolygon(s, w, _deckPoly), w - (gapEdgeW(s) + shelfInner(s)));
  const iS0 = us.findIndex((u) => Math.abs(u - GAP_S0) < 1e-9);
  const iS1 = us.findIndex((u) => Math.abs(u - GAP_S1) < 1e-9);
  const iW0 = Math.max(0, ws.findIndex((w) => w > 0.74) - 1);
  emitSurface(mesh, _shelfSurf, us.slice(iS0, iS1 + 1), ws.slice(iW0), {
    trim: trimShelf,
    zone: ZONE.PAINT,
    ao: (s, w) => lerp(0.22, 1.0, sstep(-0.010, 0.024, w - gapEdgeW(s))),
    mirror: true,
  });

  // Rows along the lip, for the strips that follow it.
  const lipS = linspace(GAP_S0 + 0.002, GAP_S1 - 0.002, 150).filter((s) => gapStep(s) > 0.0009);

  // Throat of the vent: from the painted shoulder's inner edge down and in under the cap, black.
  const throat = analyticSurface((s, q) => {
    const sc = clamp(s, GAP_S0, GAP_S1), k = throatOpen(sc);
    const w0 = gapEdgeW(sc) + shelfInner(sc);
    const w = w0 - q * 0.034;
    return [sc, w, deckLower(sc, w) - GAP_THROAT * k * sstep(0, 1, q)];
  }, 1.5e-3, 2e-3);
  emitSurface(mesh, throat, lipS.filter((s) => throatOpen(s) > 0.02), linspace(0, 1, 8), {
    flip: true,
    zone: ZONE.CARBON,
    ao: (_s, q) => lerp(0.30, 0.04, sstep(0.0, 0.5, q)),
    mirror: true,
  });

  // Edge of the cap: a small round into a face square to the skin, then the underside running back inboard.
  const lipFrame = (s) => {
    const sc = clamp(s, GAP_S0, GAP_S1);
    const w = gapEdgeW(sc);
    const fr = deckFrame(sc, w);
    const ds = 0.004;
    const pa = [sc - ds, gapEdgeW(sc - ds), 0], pb = [sc + ds, gapEdgeW(sc + ds), 0];
    pa[2] = deckUpper(pa[0], pa[1]); pb[2] = deckUpper(pb[0], pb[1]);
    const T = vNorm(vSub(pb, pa));
    const O = vNorm(vCross(T, fr.n));            // along the skin, outboard, square to the lip
    const step = gapStep(sc);
    const thick = Math.min(LIP_THICK, 0.62 * step);
    return { p: fr.p, n: fr.n, O, thick, r: Math.min(0.0011, 0.3 * thick) };
  };
  const lipFace = analyticSurface((s, q) => {
    const f = lipFrame(s);
    if (q <= 0.5) {
      const a = q / 0.5 * 0.5 * Math.PI;
      return vAdd(f.p, vAdd(vScale(f.O, f.r * Math.sin(a)), vScale(f.n, -f.r * (1 - Math.cos(a)))));
    }
    const down = f.r + (q - 0.5) / 0.5 * Math.max(0, f.thick - f.r);
    return vAdd(f.p, vAdd(vScale(f.O, f.r), vScale(f.n, -down)));
  }, 1.5e-3, 2e-3);
  emitSurface(mesh, lipFace, lipS, [0, 0.17, 0.34, 0.5, 0.75, 1], { zone: ZONE.PAINT, ao: 1.0, mirror: true });
  const lipUnder = analyticSurface((s, q) => {
    const f = lipFrame(s);
    const back = 0.0012 + q * Math.min(0.022, 6 * f.thick);
    return vAdd(f.p, vAdd(vScale(f.O, f.r - back), vScale(f.n, -f.thick - 0.004 * q)));
  }, 1.5e-3, 2e-3);
  emitSurface(mesh, lipUnder, lipS, [0, 0.12, 0.4, 1], {
    zone: (s) => (throatOpen(s) > 0.5 ? ZONE.CARBON : ZONE.PAINT),
    ao: (_s, q) => lerp(0.40, 0.08, sstep(0.0, 0.5, q)),
    mirror: true,
  });
}

// ---- Section 2: skirt (brow lip, cheek, leg, fender roll and wall) and the intake closure ----------
// The skirt as emitted: its own geometry, but over the first tenth of p its normal eases from the deck's normal at
// the edge to its own. The two surfaces meet to within a degree or two; this takes the last trace out of the highlights.
const _skirtShaded = {
  frame(t, p) {
    const fr = _skirt.frame(t, p);
    if (p >= 0.10) return fr;
    const e = _skirt.frame(t, 0).p;
    const nd = _shelfSurf.frame(e[0], e[1]).n;
    const k = sstep(0, 0.10, p);
    return { p: fr.p, su: fr.su, sv: fr.sv, n: vNorm(vLerp(nd, fr.n, k)) };
  },
};

function addSkirt(mesh) {
  const ts = buildNonUniformGrid([
    [0.000, 0.300, 62],
    [0.300, 0.560, 84],      // lamp corner, cheek and leg
    [0.560, 1.000, 96],
  ]);
  const ps = linspace(0, 1, 33);

  const trim = (_t, _p, P) => Math.min(FOREBODY_AFT_S - P[0], sdfPolygon(P[0], P[2], _wallCut));
  const { loops } = emitSurface(mesh, _skirtShaded, ts, ps, {
    trim,
    zone: ZONE.PAINT,
    ao: (_t, _p, P, n) => clamp(1.0 + 0.55 * Math.min(0, n[2] + 0.25) - 0.12 * sstep(0.30, 0.14, P[2]), 0.42, 1.0),
    mirror: true,
  });

  // Rolled return around the wheel opening and the tail's edges
  for (const loop of loops) {
    const clean = cleanTrimLoop(_skirt, loop, 0.010, (p) => p[0] < FOREBODY_AFT_S - 0.012 && p[0] > PKG.archF.s - PKG.archF.r - 0.05);
    if (clean.pts.length < 4) continue;
    emitTrimFlange(mesh, _skirt, clean, {
      rollR: 0.0045, depth: 0.024, rollSegs: 3, depthSegs: 2,
      zone: ZONE.PAINT, innerZone: ZONE.CARBON, aoStart: 0.98, aoEnd: 0.20, mirror: true,
    });
  }

  // The lip's return under the nose, cheek and leg
  const tsFront = ts.filter((t) => t < T_LEG_END - 0.004);
  tsFront.push(T_LEG_END - 0.004);
  emitSurface(mesh, _lipReturn, tsFront, linspace(0, 1, 7), {
    zone: ZONE.PAINT,
    ao: (_t, q) => lerp(0.62, 0.40, q),
    mirror: true,
  });

  // Intake closure: from the inner edge of the under-lip return back into the mouth, dark carbon.
  const inS = pchipPts([[0.00, -2.060], [0.13, -2.052], [0.26, -2.038], [0.38, -2.005], [0.46, -1.985]]);
  const inW = pchipPts([[0.00, 0.000], [0.13, 0.290], [0.26, 0.555], [0.38, 0.690], [0.46, 0.730]]);
  const inH = pchipPts([[0.00, 0.318], [0.13, 0.330], [0.26, 0.352], [0.38, 0.368], [0.46, 0.372]]);
  const T_CLOSE = 0.455;
  const closure = analyticSurface((t, q) => {
    const tc = clamp(t, 0, T_CLOSE), qc = clamp(q, 0, 1);
    const fr = _lipReturn.frame(tc, 1);
    const fade = 1 - sstep5(0.39, T_CLOSE, tc);
    const end = [inS.eval(tc), inW.eval(tc), inH.eval(tc)];
    const span = vLen(vSub(end, fr.p));
    const dir = vNorm(fr.sv);
    const target = vLerp(vAdd(fr.p, vScale(dir, 0.012)), end, fade);
    const c1 = vAdd(fr.p, vScale(dir, lerp(0.004, span * 0.32, fade)));
    const c2 = vLerp(fr.p, target, 0.66);
    c2[2] += 0.010 * fade;
    const u = 1 - qc;
    const b0 = u * u * u, b1 = 3 * u * u * qc, b2 = 3 * u * qc * qc, b3 = qc * qc * qc;
    return [
      b0 * fr.p[0] + b1 * c1[0] + b2 * c2[0] + b3 * target[0],
      b0 * fr.p[1] + b1 * c1[1] + b2 * c2[1] + b3 * target[1],
      b0 * fr.p[2] + b1 * c1[2] + b2 * c2[2] + b3 * target[2],
    ];
  }, 5e-4, 5e-4);
  emitSurface(mesh, closure, ts.filter((t) => t <= T_CLOSE), linspace(0, 1, 9), {
    zone: (_t, q) => (q < 0.2 ? ZONE.PAINT : ZONE.CARBON),
    ao: (_t, q) => lerp(0.55, 0.18, sstep(0.0, 0.6, q)),
    mirror: true,
  });
}

// ---- Section 3: headlamp ---------------------------------------------------------------------------
// A tub sunk into the skin along the lamp's outline (photos 002, 010): a painted chamfer at the rim, gloss-black
// walls and floor, six projector blocks standing on the floor of the pod and, along the brow, a shallow channel
// with a light bar. There is no cover over it: the game has no clear material, and the tub reads the same without.
const TUB_DEPTH = 0.020;         // floor of the pod below the skin
const STRIP_DEPTH = 0.0032;      // floor of the channel along the brow
const TUB_FLOOR = 0.80;          // share of the outline's width the floor keeps: the walls lean in
const RIM_A = 0.962, RIM_DROP = 0.0011;
const BAR_A = 0.30, BAR_DEPTH = 0.0010;
// A point of the lamp: plan position from the outline's own coordinates (x along it, a across), sunk square to the skin.
function lampPoint(x, a, depth = 0) {
  const [s, w] = _lamp.at(x, a);
  if (depth === 0) return [s, w, deckUpper(s, w)];
  const fr = deckFrame(s, w);
  return [fr.p[0] - fr.n[0] * depth, fr.p[1] - fr.n[1] * depth, fr.p[2] - fr.n[2] * depth];
}
// Length along the lamp's centre line, on the skin, at 400 steps of x; and x at a given length.
const _lampArc = (() => {
  const n = 400, arc = [0];
  let prev = lampPoint(0, 0);
  for (let i = 1; i <= n; i++) { const p = lampPoint(i / n, 0); arc.push(arc[i - 1] + vLen(vSub(p, prev))); prev = p; }
  return arc;
})();
function lampXAt(length) {
  const n = _lampArc.length - 1;
  let i = 1;
  while (i < n && _lampArc[i] < length) i++;
  return (i - 1 + (length - _lampArc[i - 1]) / (_lampArc[i] - _lampArc[i - 1] || 1)) / n;
}
const lampWidth = (x) => vLen(vSub(lampPoint(x, 1), lampPoint(x, -1)));
// The pod ends, and the strip begins, where the lamp has narrowed to seven tenths of the pod's width.
const LAMP_NECK = (() => {
  let widest = 0;
  for (let i = 2; i <= 40; i++) widest = Math.max(widest, lampWidth(i / 100));
  for (let i = 10; i <= 80; i++) if (lampWidth(i / 100) < 0.7 * widest) return i / 100;
  return 0.35;
})();
const BAR_X0 = LAMP_NECK + 0.010, BAR_X1 = 0.985;
// Six blocks fill the pod from 14 mm inside its head to the neck.
const POD_LENGTH = _lampArc[Math.round(LAMP_NECK * 400)];
const BLOCK_PITCH = (POD_LENGTH - 0.026) / 6, BLOCK_FIRST = 0.014 + 0.5 * BLOCK_PITCH;
const lampDepth = (x) => lerp(TUB_DEPTH, STRIP_DEPTH, sstep5(LAMP_NECK - 0.07, LAMP_NECK + 0.01, x));
// The six projector blocks stand square to the ground (user's note on photos 002 and 010), not square to the
// skin: each is an upright box, its lit face vertical and looking straight out of the fender's front, its sides
// vertical and its top level, and they step down the pod like stairs. T is the box's level axis across, B is up,
// n is the way it faces; c is the middle of its back.
const BLOCK_HALF_W = 0.0140, BLOCK_HALF_H = 0.0100, BLOCK_HALF_D = 0.0075;
const LAMP_BLOCKS = (() => {
  const out = [];
  for (let i = 0; i < 6; i++) {
    const x = lampXAt(BLOCK_FIRST + i * BLOCK_PITCH);
    const [s, w] = _lamp.at(x, 0);
    const skin = deckFrame(s, w);
    const level = Math.hypot(skin.n[0], skin.n[1]) || 1;
    const n = [skin.n[0] / level, skin.n[1] / level, 0];
    const B = [0, 0, 1];
    const T = vCross(B, n);
    // Deep enough that the box's upper front edge stays 2 mm under the skin.
    const reach = BLOCK_HALF_D * vDot(skin.n, n) + BLOCK_HALF_H * skin.n[2];
    const depth = Math.min(TUB_DEPTH - 0.002, reach + 0.002);
    const centre = vSub(skin.p, vScale(skin.n, depth));
    out.push({ c: vSub(centre, vScale(n, BLOCK_HALF_D)), T, B, n, hl: BLOCK_HALF_W, hw: BLOCK_HALF_H, H: 2 * BLOCK_HALF_D });
  }
  return out;
})();

// Emit fn(u, v) with its normals turned toward `toward(u, v, p)`.
function emitFacing(mesh, fn, us, vs, toward, opts) {
  const surf = analyticSurface(fn, 6e-4, 4e-3);
  const um = us[us.length >> 1], vm = vs[vs.length >> 1];
  const fr = surf.frame(um, vm);
  emitSurface(mesh, surf, us, vs, { ...opts, flip: vDot(fr.n, toward(um, vm, fr.p)) < 0 });
}

// One projector block: bright-metal walls, a bevel and a flat face that are lit.
function emitLampBlock(mesh, blk) {
  const H = blk.H, bev = 0.0028, r = 0.0038, N = 6;
  const ring = (hl, hw, rr, z, tilt) => {
    const pts = [];
    const corners = [[hl - rr, hw - rr, 0], [-(hl - rr), hw - rr, 0.5 * Math.PI], [-(hl - rr), -(hw - rr), Math.PI], [hl - rr, -(hw - rr), 1.5 * Math.PI]];
    for (const [cu, cv, a0] of corners) {
      for (let k = 0; k <= N; k++) {
        const a = a0 + (k / N) * 0.5 * Math.PI, ca = Math.cos(a), sa = Math.sin(a);
        const p = vAdd(blk.c, vAdd(vAdd(vScale(blk.T, cu + rr * ca), vScale(blk.B, cv + rr * sa)), vScale(blk.n, z)));
        const out = vAdd(vScale(blk.T, ca), vScale(blk.B, sa));
        pts.push({ p, n: vNorm(vAdd(vScale(out, 1 - tilt), vScale(blk.n, tilt))) });
      }
    }
    return pts;
  };
  const band = (lo, hi, zone, ao) => {
    const m = lo.length, a = [], b = [];
    for (let k = 0; k < m; k++) { a.push(mesh.v(lo[k].p, lo[k].n, zone, ao)); b.push(mesh.v(hi[k].p, hi[k].n, zone, ao)); }
    for (let k = 0; k < m; k++) { const k2 = (k + 1) % m; mesh.quad(a[k], a[k2], b[k2], b[k]); }
  };
  const { hl, hw } = blk;
  band(ring(hl, hw, r, 0, 0), ring(hl, hw, r, H - bev, 0), ZONE.CHROME, 0.9);
  band(ring(hl, hw, r, H - bev, 0.6), ring(hl - bev, hw - bev, Math.max(0.0012, r - bev), H, 0.6), ZONE.CHROME, 1.0);
  const top = ring(hl - bev, hw - bev, Math.max(0.0012, r - bev), H, 1);
  const centre = mesh.v(vAdd(blk.c, vScale(blk.n, H)), blk.n, ZONE.HEADLIGHT, 1.0);
  const idx = top.map((q) => mesh.v(q.p, blk.n, ZONE.HEADLIGHT, 1.0));
  for (let k = 0; k < idx.length; k++) mesh.tri(centre, idx[k], idx[(k + 1) % idx.length]);
}

function addHeadlamps(mesh) {
  const xs = buildNonUniformGrid([
    [0.000, 0.030, 14],
    [0.030, LAMP_NECK - 0.06, 60],
    [LAMP_NECK - 0.06, LAMP_NECK + 0.06, 30],
    [LAMP_NECK + 0.06, 0.970, 60],
    [0.970, 1.000, 8],
  ]);
  const inward = (x, _q, p) => vSub(lampPoint(x, 0, 0.5 * lampDepth(x)), p);
  const outward = (x, _q, p) => { const [s, w] = _lamp.at(x, 0); return deckFrame(s, w).n; };
  for (const side of [1, -1]) {
    // painted chamfer at the rim
    emitFacing(mesh, (x, q) => lampPoint(clamp(x, 0, 1), side * lerp(1, RIM_A, q), RIM_DROP * q), xs, [0, 1], outward,
      { zone: ZONE.PAINT, ao: 1.0, mirror: true });
    // wall
    emitFacing(mesh, (x, q) => {
      const xc = clamp(x, 0, 1), qc = clamp(q, 0, 1);
      return lampPoint(xc, side * lerp(RIM_A, TUB_FLOOR, qc), lerp(RIM_DROP, lampDepth(xc), Math.pow(qc, 0.8)));
    }, xs, linspace(0, 1, 5), inward, { zone: ZONE.GLASS, ao: (_x, q) => lerp(0.7, 0.35, q), mirror: true });
  }
  // floor
  emitFacing(mesh, (x, a) => { const xc = clamp(x, 0, 1); return lampPoint(xc, clamp(a, -1, 1) * TUB_FLOOR, lampDepth(xc)); },
    xs, linspace(-1, 1, 9), outward, { zone: ZONE.GLASS, ao: 0.45, mirror: true });

  // Paint band between the lamp and the skirt along the brow
  const band = analyticSurface((x, q) => {
    const xc = clamp(x, _surround.x0, 1), a = _lamp.at(xc, -1), b = _surround.foot(xc);
    const s = lerp(a[0], b[0], q), w = lerp(a[1], b[1], q);
    return [s, w, deckUpper(s, w)];
  }, 8e-4, 4e-3);
  emitSurface(mesh, band, [_surround.x0, ...xs.filter((x) => x > _surround.x0 + 1e-4)], linspace(0, 1, 6), {
    flip: true,
    zone: ZONE.PAINT,
    ao: 1.0,
    mirror: true,
  });

  // Projector blocks
  const v0 = mesh.vertexCount, i0 = mesh.i.length;
  for (const blk of LAMP_BLOCKS) emitLampBlock(mesh, blk);
  mesh.mirrorRange(v0, i0);

  // Light bar in the channel: a lit face standing a little proud of the floor, bright-metal sides
  const barX = linspace(BAR_X0, BAR_X1, 90);
  // The bar tapers only at the blocks' end, where it grows out of the pod from a point (user's note); toward the
  // strip's tip it keeps its share of the channel, which narrows of itself.
  const barA = (x) => BAR_A * (0.06 + 0.94 * sstep(BAR_X0, BAR_X0 + 0.09, x));
  emitFacing(mesh, (x, a) => lampPoint(clamp(x, BAR_X0, BAR_X1), clamp(a, -1, 1) * barA(clamp(x, BAR_X0, BAR_X1)), BAR_DEPTH), barX, [-1, -0.5, 0, 0.5, 1], outward,
    { zone: ZONE.HEADLIGHT, ao: 1.0, mirror: true });
  for (const side of [1, -1]) {
    emitFacing(mesh, (x, q) => lampPoint(clamp(x, BAR_X0, BAR_X1), side * barA(clamp(x, BAR_X0, BAR_X1)) * (1 + 0.06 * q), lerp(BAR_DEPTH, STRIP_DEPTH, q)), barX, [0, 1],
      (x, _q, p) => vSub(p, lampPoint(x, 0, STRIP_DEPTH)), { zone: ZONE.CHROME, ao: 0.8, mirror: true });
  }
}

// ---- Nose panel's shut-line (photos 001, 002, 005) --------------------------------------------------
// The centre panel of the nose is outlined by a shut-line: across the nose 190 mm behind its tip, round a corner
// and aft beside each bay (measured in three photographs, FIT.shutLine). It is drawn as a dark hairline lying
// half a millimetre proud of the skin; the skin itself is not cut.
function addShutLines(mesh) {
  const pts = pairs(FIT.shutLine);
  const arc = [0];
  for (let i = 1; i < pts.length; i++) arc.push(arc[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
  const L = arc[arc.length - 1];
  const lineS = pchipPts(arc.map((a, i) => [a, pts[i][0]])), lineW = pchipPts(arc.map((a, i) => [a, pts[i][1]]));
  const HALF = 0.0012, LIFT = 0.0005;
  emitFacing(mesh, (u, q) => {
    const a = clamp(u, 0, 1) * L, e = 0.003;
    const a0 = Math.max(0, a - e), a1 = Math.min(L, a + e);
    let tx = lineS.eval(a1) - lineS.eval(a0), ty = lineW.eval(a1) - lineW.eval(a0);
    const tl = Math.hypot(tx, ty) || 1;
    // the line thins out toward its aft end
    const half = HALF * (1 - 0.85 * sstep(0.94, 1.0, u)) * clamp(q, -1, 1);
    const s = lineS.eval(a) - ty / tl * half, w = Math.max(0, lineW.eval(a) + tx / tl * half);
    const fr = deckFrame(s, w);
    return vAdd(fr.p, vScale(fr.n, LIFT));
  }, linspace(0, 1, 180), [-1, 0, 1], () => [0, 0, 1], { zone: ZONE.TRIM, ao: 0.22, mirror: true });
}

// ---- Section 4: Flared Central Carbon Nose Keel (001, 002) -----------------------------------------
function addNoseKeel(mesh) {
  // u in [0, 1]: height bottom to top (+h), v in [0, 1]: chord LE to TE (+s)
  // su = +h, sv = +s -> (+h) x (+s) = +w (OUTWARD RIGHT!) -> flip: false!
  const keelSurf = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const h = lerp(0.065, 0.365, uc);
    const sLE = lerp(-2.555, -2.525, uc) - 0.012 * Math.sin(Math.PI * uc);
    const sTE = lerp(-2.240, -2.140, uc);
    const x = 0.5 * (1 - Math.cos(vc * Math.PI));
    const s = lerp(sLE, sTE, x);
    const yt = 5 * (0.2969 * Math.sqrt(Math.max(x, 0)) - 0.1260 * x - 0.3516 * x * x + 0.2843 * x * x * x - 0.1015 * x * x * x * x);
    const flareBot = 0.036 * Math.pow(Math.max(1 - uc, 0), 4.0);
    const flareTop = 0.040 * Math.pow(Math.max(uc, 0), 4.0);
    const halfW = (0.017 + flareBot + flareTop) * (yt / 0.595) + 0.002 * x;
    return [s, halfW, h];
  }, 5e-4, 5e-4);

  emitSurface(mesh, keelSurf, linspace(0, 1, 24), linspace(0.002, 0.998, 20), {
    flip: false,
    zone: ZONE.CARBON,
    ao: (u) => lerp(0.55, 0.85, Math.sin(Math.PI * clamp(u, 0, 1))),
    mirror: true,
  });

  // Crisp trailing-edge closeout strip (normal = +s)
  const keelTeSurf = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const h = lerp(0.065, 0.365, uc);
    const sTE = lerp(-2.240, -2.140, uc);
    const wMax = 0.002 + 0.002 * (Math.pow(Math.max(1 - uc, 0), 4.0) + Math.pow(Math.max(uc, 0), 4.0));
    return [sTE, vc * wMax, h];
  }, 5e-4, 5e-4);
  emitSurface(mesh, keelTeSurf, linspace(0, 1, 14), linspace(0, 1, 2), {
    flip: true,
    zone: ZONE.CARBON,
    ao: 0.45,
    mirror: true,
  });
}

// ---- Section 5: Gull Front Wing Mainplane, Rolled S-Toe, Wheel Fences & Active Upper Flap ----------
function addFrontWing(mesh) {
  // 5A. Mainplane + Iconic Rolled S-Toe + Outboard Footplate (fitted to mainplane_w_slices & 001..004)
  const mpSLE = pchipPts([
    [0.00, -2.595], [0.08, -2.593], [0.16, -2.588], [0.24, -2.582],
    [0.32, -2.578], [0.40, -2.566], [0.48, -2.552], [0.56, -2.535],
    [0.64, -2.524], [0.72, -2.506], [0.80, -2.475], [0.88, -2.446],
    [0.95, -2.416], [0.996, -2.365],
  ]);
  const mpSTE = pchipPts([
    [0.00, -2.328], [0.08, -2.323], [0.16, -2.313], [0.24, -2.298],
    [0.32, -2.282], [0.40, -2.274], [0.48, -2.258], [0.56, -2.254],
    [0.64, -2.254], [0.72, -2.231], [0.80, -2.144], [0.88, -2.025],
    [0.95, -1.918], [0.996, -1.908],
  ]);
  const mpHLE = pchipPts([
    [0.00, 0.062], [0.12, 0.064], [0.24, 0.070], [0.36, 0.080],
    [0.48, 0.097], [0.56, 0.114], [0.63, 0.130], [0.665, 0.122],
    [0.70, 0.098], [0.735, 0.072], [0.77, 0.056], [0.82, 0.053],
    [0.90, 0.053], [0.96, 0.054], [0.996, 0.056],
  ]);
  const mpHTE = pchipPts([
    [0.00, 0.096], [0.12, 0.098], [0.24, 0.105], [0.36, 0.118],
    [0.48, 0.134], [0.56, 0.148], [0.63, 0.154], [0.665, 0.144],
    [0.70, 0.116], [0.735, 0.086], [0.77, 0.069], [0.82, 0.065],
    [0.90, 0.065], [0.96, 0.066], [0.996, 0.068],
  ]);

  const wsMP = buildNonUniformGrid([
    [0.00, 0.58, 16],
    [0.58, 0.80, 16],
    [0.80, 0.996, 12],
  ]);

  const mpStations = wsMP.map((w, i) => {
    const le = [mpSLE.eval(w), w, mpHLE.eval(w)];
    const te = [mpSTE.eval(w), w, mpHTE.eval(w)];
    const w0 = wsMP[Math.max(0, i - 1)], w1 = wsMP[Math.min(wsMP.length - 1, i + 1)];
    const spanT = vNorm(vSub([mpSLE.eval(w1), w1, mpHLE.eval(w1)], [mpSLE.eval(w0), w0, mpHLE.eval(w0)]));
    const chDir = vNorm(vSub(te, le));
    const up = vNorm(vCross(chDir, spanT));
    const thick = lerp(0.022, 0.013, sstep(0.66, 0.84, w));
    const cam = lerp(-0.009, -0.002, sstep(0.65, 0.82, w));
    return { le, te, up, thickness: thick, camber: cam, teThick: 0.003 };
  });

  emitWing(mesh, mpStations, {
    nChord: 16,
    zone: ZONE.CARBON,
    ao: (p) => lerp(0.45, 0.88, sstep(0.045, 0.14, p[2])),
    part: PKG.PART.BODY,
    mirror: true,
    capStart: false,
    capEnd: false,
  });

  // 5B. Rolled Under-Arch Vortex Scroll Strake (001, 002 under gull S-toe w = 0.66..0.75)
  const scrollSurf = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const s = lerp(-2.46, -2.02, uc);
    const a = vc * Math.PI * 0.72;
    const w = 0.745 - 0.055 * Math.sin(a) + 0.015 * uc;
    const h = 0.050 + 0.036 * (1 - Math.cos(a)) * (1 - 0.25 * uc);
    return [s, w, h];
  }, 5e-4, 5e-4);

  emitThickSurface(mesh, scrollSurf, linspace(0, 1, 14), linspace(0, 1, 8), 0.006, {
    zone: ZONE.CARBON,
    ao: 0.52,
    part: PKG.PART.BODY,
    mirror: true,
  });

  // 5C. Razor-Vertical Outer Wheel-Wake Fence / Endplate (001, 002, 003, 004, 010 & front_wing_slices)
  // Follows exact front_wing_slices planform taper (w = 0.985 at s = -2.40 sweeping smoothly out to
  // a crisp dead-vertical w = 1.012 carbon wall over s in [-2.25, -1.91], h in [0.075, 0.271] -> ZERO /\ lean!)
  const epTopS = pchipPts([
    [0.00, -2.380], [0.22, -2.295], [0.45, -2.205], [0.72, -2.104], [0.92, -2.018], [1.00, -1.995],
  ]);
  const epRearS = pchipPts([
    [0.00, -1.908], [0.35, -1.912], [0.70, -1.930], [0.92, -1.960], [1.00, -1.995],
  ]);
  const epH = pchipPts([
    [0.00, 0.056], [0.10, 0.072], [0.22, 0.102], [0.50, 0.172], [0.78, 0.240], [0.93, 0.266], [1.00, 0.271],
  ]);
  // Planform outer width w(s) matching front_wing_slices: tucked at forward corner (-2.38 -> 0.985),
  // full vertical wall width (1.012) along s in [-2.22, -1.91]!
  const epPlanW = pchipPts([
    [-2.40, 0.984], [-2.32, 1.000], [-2.22, 1.010], [-2.10, 1.012], [-1.90, 1.012],
  ]);
  // Bottom 12 mm curved footplate roll into vertical wall
  const epBaseRoll = pchipPts([
    [0.00, -0.014], [0.07, -0.004], [0.15, 0.000], [1.00, 0.000],
  ]);

  const endplateSurf = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const h = epH.eval(vc);
    const s0 = epTopS.eval(vc);
    const s1 = epRearS.eval(vc);
    const s = lerp(s0, Math.max(s0 + 0.015, s1), uc);
    const w = epPlanW.eval(s) + epBaseRoll.eval(vc);
    return [s, w, h];
  }, 5e-4, 5e-4);

  emitThickSurface(mesh, endplateSurf, linspace(0, 1, 18), linspace(0, 1, 14), 0.006, {
    flip: true,
    zone: ZONE.CARBON,
    ao: (_u, v) => lerp(0.55, 0.92, v),
    part: PKG.PART.BODY,
    mirror: true,
    capV0: false,
  });

  // 5C-2. Stay between the fender leg and the endplate, and its boss on the leg (photo 001)
  {
    const a = [-2.060, 0.928, 0.182], b = [-2.118, 0.990, 0.181];
    const axis = vNorm(vSub(b, a)), up = [0, 0, 1], side = vNorm(vCross(axis, up));
    const stay = analyticSurface((u, phi) => {
      const c = vLerp(a, b, clamp(u, 0, 1));
      return vAdd(c, vAdd(vScale(side, 0.0048 * Math.cos(phi)), vScale(up, 0.0048 * Math.sin(phi))));
    }, 5e-3, 5e-3);
    emitSurface(mesh, stay, linspace(0, 1, 5), linspace(0, TAU, 11), { flip: true, zone: ZONE.CARBON, ao: 0.7, mirror: true });
    const boss = analyticSurface((u, phi) => {
      const th = clamp(u, 0.02, 0.98) * Math.PI;
      const r = 0.015 * Math.sin(th), along = -0.010 * Math.cos(th);
      return vAdd(a, vAdd(vScale(axis, along), vAdd(vScale(side, r * Math.cos(phi)), vScale(up, r * Math.sin(phi)))));
    }, 5e-3, 5e-3);
    emitSurface(mesh, boss, linspace(0.02, 0.98, 7), linspace(0, TAU, 13), { flip: true, zone: ZONE.CARBON, ao: 0.75, mirror: true });
  }

  // 5D. Articulated Active Second Upper Gull Front Flap (flap2_w_slices, part = PKG.PART.FRONT_FLAP!)
  // Smoothly tucks outer tip (w = 0.64 -> 0.695) cleanly down into the gull S-toe wall!
  const f2SLE = pchipPts([
    [0.00, -2.354], [0.16, -2.343], [0.32, -2.313],
    [0.48, -2.281], [0.56, -2.261], [0.64, -2.244], [0.695, -2.232],
  ]);
  const f2STE = pchipPts([
    [0.00, -2.154], [0.16, -2.146], [0.32, -2.120],
    [0.48, -2.082], [0.56, -2.052], [0.64, -2.020], [0.695, -2.018],
  ]);
  const f2HLE = pchipPts([
    [0.00, 0.108], [0.16, 0.110], [0.32, 0.120],
    [0.48, 0.142], [0.56, 0.158], [0.64, 0.160], [0.695, 0.112],
  ]);
  const f2HTE = pchipPts([
    [0.00, 0.142], [0.16, 0.144], [0.32, 0.154],
    [0.48, 0.175], [0.56, 0.194], [0.64, 0.196], [0.695, 0.132],
  ]);

  const wsF2 = linspace(0.0, 0.695, 26);
  const flapStations = wsF2.map((w, i) => {
    const le = [f2SLE.eval(w), w, f2HLE.eval(w)];
    const te = [f2STE.eval(w), w, f2HTE.eval(w)];
    const w0 = wsF2[Math.max(0, i - 1)], w1 = wsF2[Math.min(wsF2.length - 1, i + 1)];
    const spanT = vNorm(vSub([f2SLE.eval(w1), w1, f2HLE.eval(w1)], [f2SLE.eval(w0), w0, f2HLE.eval(w0)]));
    const chDir = vNorm(vSub(te, le));
    const up = vNorm(vCross(chDir, spanT));
    const cam = -0.008 * (1 - sstep(0.58, 0.695, w));
    return { le, te, up, thickness: 0.015, camber: cam, teThick: 0.0025 };
  });

  emitWing(mesh, flapStations, {
    nChord: 14,
    zone: ZONE.CARBON,
    ao: 0.80,
    part: PKG.PART.FRONT_FLAP,
    mirror: true,
    capStart: false,
    capEnd: true,
  });

  // 5E. Two Crisp Front-Wing Slot-Gap Adjuster Brackets (at w = 0.28 and w = 0.54)
  for (const wb of [0.28, 0.54]) {
    const s0 = f2SLE.eval(wb) - 0.008;
    const s1 = mpSTE.eval(wb) + 0.022;
    const h0 = mpHTE.eval(wb) - 0.006;
    const h1 = f2HLE.eval(wb) + 0.010;
    const brkSurf = analyticSurface((u, v) => [lerp(s0, s1, clamp(u, 0, 1)), wb, lerp(h0, h1, clamp(v, 0, 1))], 5e-4, 5e-4);
    emitThickSurface(mesh, brkSurf, linspace(0, 1, 4), linspace(0, 1, 4), 0.005, {
      flip: true,
      zone: ZONE.METAL,
      ao: 0.62,
      part: PKG.PART.BODY,
      mirror: true,
    });
  }
}

// ---- Section 6: front monocoque, suspension bay floor and bulkheads, louvre backings ----------------
function addStructureAndLiners(mesh) {
  const sStructAft = FOREBODY_AFT_S - 0.002;
  const under = (s, w, clearance) => deckUpper(s, w) - clearance;

  // 6A. Monocoque nose tub: side wall at the inboard suspension pickups, capped top deck
  const tubW = pchipPts([
    [-2.06, 0.175], [-1.85, 0.185], [-1.58, 0.195],
    [-1.26, 0.212], [-1.14, 0.260], [-0.88, 0.340],
  ]);
  const tubHTop = pchipPts([
    [-2.06, 0.495], [-1.85, 0.535], [-1.58, 0.552],
    [-1.26, 0.570], [-1.14, 0.585], [-0.88, 0.605],
  ]);
  const tubHBot = pchipPts([
    [-2.06, 0.155], [-1.88, 0.122], [-1.58, 0.115], [-0.88, 0.115],
  ]);
  const tubTop = (s, w) => Math.min(tubHTop.eval(s), under(s, w, 0.030));

  const tubSideSurf = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const s = lerp(-2.06, sStructAft, uc);
    const w = tubW.eval(s) + 0.008 * Math.sin(Math.PI * vc);
    return [s, w, lerp(tubHBot.eval(s), tubTop(s, w), vc)];
  }, 5e-4, 5e-4);
  emitSurface(mesh, tubSideSurf, linspace(0, 1, 20), linspace(0, 1, 8), {
    flip: true, zone: ZONE.CARBON, ao: (_u, v) => lerp(0.24, 0.50, v), mirror: true,
  });

  const tubTopSurf = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const s = lerp(-2.06, sStructAft, uc);
    const w = vc * tubW.eval(s);
    return [s, w, Math.min(tubHTop.eval(s) + 0.008 * (1 - vc * vc), under(s, w, 0.024))];
  }, 5e-4, 5e-4);
  emitSurface(mesh, tubTopSurf, linspace(0, 1, 16), linspace(0, 1, 6), {
    flip: false, zone: ZONE.CARBON, ao: 0.30, mirror: true,
  });

  // 6B. Crash-box front bulkhead
  const frontBulkhead = analyticSurface((u, v) => [
    -2.06, clamp(u, 0, 1) * 0.175, lerp(0.155, 0.335, clamp(v, 0, 1)),
  ], 5e-4, 5e-4);
  emitSurface(mesh, frontBulkhead, linspace(0, 1, 5), linspace(0, 1, 5), {
    flip: true, zone: ZONE.CARBON, ao: 0.25, mirror: true,
  });

  // 6C. Suspension bay floor / forward undertray
  const bayFloorSurf = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const s = lerp(-2.05, sStructAft, uc);
    const wMax = lerp(0.54, 0.61, sstep(-2.05, -1.60, s));
    const w = vc * wMax;
    const h = 0.112 + 0.044 * Math.pow(1 - sstep(-2.05, -1.86, s), 2) + 0.010 * vc * vc;
    return [s, w, h];
  }, 5e-4, 5e-4);
  emitThickSurface(mesh, bayFloorSurf, linspace(0, 1, 16), linspace(0, 1, 8), 0.008, {
    flip: false, zone: ZONE.CARBON, ao: 0.26, mirror: true, capV0: false, capU1: false,
  });

  // 6D. Rear bay bulkhead / footwell wall
  const rearBayWall = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const w = lerp(0.25, 0.60, uc);
    const hTop = Math.min(0.585, under(-1.14, w, 0.030));
    const s = -1.14 - 0.020 * Math.sin(Math.PI * uc);
    return [s, w, lerp(0.116, hTop, vc)];
  }, 5e-4, 5e-4);
  emitSurface(mesh, rearBayWall, linspace(0, 1, 8), linspace(0, 1, 8), {
    flip: true, zone: ZONE.CARBON, ao: (_u, v) => lerp(0.20, 0.42, v), mirror: true,
  });

  // 6E. Outboard bay wall: closes the bay toward the wheelhouse below the fender's inner slope
  const bayOuterWall = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const s = lerp(-2.03, -1.15, uc);
    const w = 0.612 + 0.012 * Math.sin(Math.PI * uc);
    return [s, w, lerp(0.118, under(s, w, 0.034), vc)];
  }, 5e-4, 5e-4);
  emitSurface(mesh, bayOuterWall, linspace(0, 1, 18), linspace(0, 1, 7), {
    flip: false, zone: ZONE.CARBON, ao: (_u, v) => lerp(0.16, 0.34, v), mirror: true,
  });

  // 6F. Wheel-exit cavern: roof under the fender tail and inner wall
  const exitRoofSurf = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const s = lerp(-1.19, sStructAft, uc);
    const w = lerp(0.62, 0.945, vc);
    return [s, w, deckLower(s, w) - 0.022];
  }, 5e-4, 5e-4);
  emitSurface(mesh, exitRoofSurf, linspace(0, 1, 12), linspace(0, 1, 7), {
    flip: true, zone: ZONE.CARBON, ao: 0.20, mirror: true,
  });

  const exitWallSurf = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const s = lerp(-1.19, sStructAft, uc);
    const w = lerp(0.612, 0.64, uc);
    return [s, w, lerp(0.118, deckLower(s, w) - 0.024, vc)];
  }, 5e-4, 5e-4);
  emitSurface(mesh, exitWallSurf, linspace(0, 1, 10), linspace(0, 1, 7), {
    flip: true, zone: ZONE.CARBON, ao: 0.24, mirror: true,
  });

  // 6G. Dark backing cup under each louvre
  for (const L of _louvres) {
    const dx = L.b[0] - L.a[0], dy = L.b[1] - L.a[1];
    const len = Math.hypot(dx, dy) || 1;
    let ux = dx / len, uy = dy / len;
    if (ux < 0) { ux = -ux; uy = -uy; }
    const ox = ux === dx / len ? L.a[0] : L.b[0], oy = ux === dx / len ? L.a[1] : L.b[1];
    const pad = L.r + 0.0025;
    const cupSurf = analyticSurface((u, v) => {
      const along = lerp(-pad * 0.85, len + pad * 0.85, clamp(u, 0, 1));
      const across = (clamp(v, 0, 1) - 0.5) * (pad * 2.0);
      const s = ox + ux * along - uy * across, w = oy + uy * along + ux * across;
      const fr = deckFrame(s, w);
      return vAdd(fr.p, vScale(fr.n, -0.012));
    }, 5e-4, 5e-4);
    emitSurface(mesh, cupSurf, linspace(0, 1, 6), linspace(0, 1, 3), {
      flip: false, zone: ZONE.CARBON, ao: 0.12, mirror: true,
    });
  }
}

// ---- Master Public Builder -------------------------------------------------------------------------
function addForebody(mesh) {
  addDeck(mesh);
  addSkirt(mesh);
  addHeadlamps(mesh);
  addShutLines(mesh);
  addNoseKeel(mesh);
  addFrontWing(mesh);
  addStructureAndLiners(mesh);
}

export { addForebody };
