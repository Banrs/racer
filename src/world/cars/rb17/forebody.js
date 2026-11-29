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
import { TAU, clamp, lerp, sstep, sstep5, vAdd, vSub, vScale, vDot, vCross, vLen, vNorm, vLerp, linspace, pchipPts, cubicPts, CubicSpline1D, NurbsSurface, RailLoft, analyticSurface, sdfPolygon, emitSurface, emitTrimFlange, emitWing, emitThickSurface } from './cad.js';
import { PKG, GH_S0, upperDeckH, greenhouseEdge, FOREBODY_AFT_S, frontArchPoint } from './package.js';
import { FIT } from './fitdata.js';
import { formNoseLip } from './noseLip.js';
import { emitCutDeck } from './deckMesh.js';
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
function fittedSurface({ nt, np, c }) {
  const grid = [];
  for (let i = 0; i < nt; i++) {
    const row = [];
    for (let j = 0; j < np; j++) { const k = (i * np + j) * 3; row.push([c[k], c[k + 1], c[k + 2]]); }
    grid.push(row);
  }
  return new NurbsSurface(grid);
}
const [noseSkirt, _lipReturn] = formNoseLip(fittedSurface(FIT.skirt), fittedSurface(FIT.lipReturn));
// Seat the headlight deck and the top course of the rolled edge on one
// tangent plane. The lower course remains the measured silhouette.
const browSkirt = (() => {
  const ts = linspace(0, 1, 241), lift = [], slope = [];
  for (const t of ts) {
    const f = noseSkirt.frame(t, 0), [s, w, h] = f.p;
    const k = sstep5(0.05, 0.113, t) * (1 - sstep5(0.49, 0.555, t));
    const ds = 0.0005;
    const hs = (upperDeckH(s + ds, w) - upperDeckH(s - ds, w)) / (2 * ds);
    const hw = (upperDeckH(s, w + ds) - upperDeckH(s, w - ds)) / (2 * ds);
    lift.push(k * (upperDeckH(s, w) - h));
    const lensLand = sstep5(0.073, 0.115, t);
    slope.push(k * lensLand * (hs * f.sv[0] + hw * f.sv[1] - f.sv[2]));
  }
  const a = new CubicSpline1D(ts, lift), b = new CubicSpline1D(ts, slope);
  const fair = analyticSurface((t, p) => {
    const q = noseSkirt.frame(t, p).p;
    return [q[0], q[1], q[2] + (a.eval(t) + b.eval(t) * p) * (1 - sstep5(0, 0.54, p))];
  }, 0.00014, 0.00045);
  return { frame: (t, p) => t < 0.05 || t > 0.555 || p >= 0.54 ? noseSkirt.frame(t, p) : fair.frame(t, p) };
})();

// The outer wheel shoulder is a formed roll all the way from the cheek
// to the rear of the arch. Its maximum breadth comes from the plan outline.
// Parameterising that roll by height avoids a crease where the arch clips
// a different course of the skirt at each successive station.
const _skirt = (() => {
  const widths = cubicPts([[-2.030, 0.966], [-1.994, 0.983], [-1.947, 0.994],
    [-1.895, 1.003], [-1.845, 1.008], [-1.785, 1.014], [-1.700, 1.019],
    [-1.590, 1.020], [-1.490, 1.017], [-1.390, 1.013], [-1.290, 1.006], [-1.205, 0.997]]);
  const top = new Map();
  const roll = analyticSurface((t, p) => {
    const q = browSkirt.frame(t, p).p;
    let rim = top.get(t);
    if (!rim) {
      rim = browSkirt.frame(t, 0).p;
      if (top.size > 600) top.clear();
      top.set(t, rim);
    }
    const [s, w, h] = rim;
    const outer = widths.eval(clamp(s, -2.030, -1.205)), span = Math.max(0.006, outer - w);
    const drop = Math.max(0, h - q[2]);
    const arch = PKG.archF;
    const openH = arch.h + Math.sqrt(Math.max(0, arch.r ** 2 - (s - arch.s) ** 2));
    const depth = clamp(h - openH, 0.025, 0.095);
    const a = clamp(drop / depth, 0, 1);
    const breadth = w + span * (1 - (1 - a) ** 3);
    const seat = sstep5(0, 0.007, drop) * (1 - sstep5(0.105, 0.175, drop));
    const blend = sstep5(-2.030, -1.952, s) * (1 - sstep5(-1.315, -1.205, s)) * seat;
    return [q[0], lerp(q[1], breadth, blend), q[2]];
  }, 0.00018, 0.0005);
  return { frame: (t, p) => t < 0.482 || t > 0.855 || p <= 0 ? browSkirt.frame(t, p) : roll.frame(t, p) };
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
const LIP_THICK = 0.0052;        // thickness of the cap's edge where the slot is fully open (photo 004)
const _outerField = new RailLoft(FIT.loft, FIT.loft.low);
const _gapEdgeW = pchipPts(pairs(FIT.gap.edge).filter((_, i, a) => i % 3 === 0 || i === a.length - 1));
const gapEdgeW = (s) => _gapEdgeW.eval(clamp(s, GAP_S0, GAP_S1));
const inGap = (s) => s > GAP_S0 && s < GAP_S1;
const gapOpen = (s) => sstep5(GAP_S0, GAP_S0 + GAP_EASE, s) * (1 - sstep5(GAP_S1 - GAP_EASE, GAP_S1, s));
// The shoulder runs beneath the cap only as far as their separation allows.
const shelfInner = s => -Math.min(GAP_UNDER, 3 * Math.max(0, gapStep(s))) * gapOpen(s);
const deckRaw = upperDeckH;
// Height corrections on the fender crown from the exposed side silhouette
// in 004. The lens seat and the outer skirt meet the original section.
const archCrown = cubicPts([[-2.115, 0], [-2.065, 0.004], [-2.015, 0.0080],
  [-1.930, 0.0090], [-1.840, 0.0067], [-1.766, 0.0008], [-1.688, -0.0033],
  [-1.598, -0.0041], [-1.505, -0.0036], [-1.426, -0.0020], [-1.33, 0]]);
// Front (001) gives the whole transverse section at the wheel: a steep
// bank beside the suspension, a single large radius, then a broad shelf.
// 004 gives its rising and falling height. 005 locates the inboard seat
// and the edge of the cap as the shoulder sweeps aft under the mirror.
const fenderCross = cubicPts([[0, 0], [.034, .132], [.060, .267], [.090, .422],
  [.120, .546], [.161, .660], [.208, .741], [.271, .807], [.342, .855],
  [.446, .904], [.550, .941], [.670, .971], [.790, .991], [.908, .999], [1, 1]], 2.8, 0);
const fenderCrest = cubicPts([[-2.086, .558], [-2.025, .593], [-1.963, .633],
  [-1.900, .671], [-1.837, .705], [-1.775, .733], [-1.714, .754], [-1.652, .768],
  [-1.591, .775], [-1.551, .776], [-1.493, .773], [-1.431, .769], [-1.369, .762],
  [-1.306, .752], [-1.244, .741], [-1.181, .729], [-1.119, .716], [-1.026, .697]]);
const fenderToe = cubicPts([[-2.086, .563], [-1.970, .558], [-1.900, .553],
  [-1.810, .564], [-1.710, .574], [-1.610, .582], [-1.510, .592],
  [-1.410, .601], [-1.310, .634], [-1.210, .646], [-1.105, .650]]);
const fenderShelfW = cubicPts([[-2.086, .820], [-1.960, .887], [-1.825, .914],
  [-1.680, .929], [-1.535, .934], [-1.405, .930], [-1.275, .918], [-1.105, .906]]);
const fenderSections = new Map();
function crownHeight(s, w) {
  if (s <= -2.115 || s >= -1.105 || w <= .55 || w >= .98) return 0;
  const breadth = sstep5(0.67, 0.735, w) * (1 - sstep5(0.944, 0.980, w));
  const lensSeat = 1 - (1 - sstep5(-2.015, -1.944, s)) * sstep5(0.78, 0.847, w);
  const base = s >= -1.33 || !breadth ? 0 : archCrown.eval(s) * breadth * lensSeat * sstep5(0, .031, nearestEdge(s, w).d);
  const span = sstep5(-2.063, -1.865, s) * (1 - sstep5(-1.43, -1.13, s));
  if (!span) return base;
  let section = fenderSections.get(s);
  if (!section) {
    const toe = fenderToe.eval(s), crest = fenderShelfW.eval(s);
    const high = fenderCrest.eval(s) - .0035 * sstep5(-1.94, -1.75, s) * (1 - sstep5(-1.37, -1.18, s));
    section = { toe, crest, low: upperDeckH(s, toe), high };
    if (fenderSections.size > 256) fenderSections.clear();
    fenderSections.set(s, section);
  }
  const { toe, crest, low, high } = section;
  // The cap's seam turns sharply inboard aft of the axle in 005. The
  // shelf continues over the lower panel beneath that seam (010/011).
  const across = sstep5(toe + .002, toe + .029, w) * (1 - sstep5(crest - .006, .976, w));
  if (!across) return base;
  const t = clamp((w - toe) / (crest - toe), 0, 1);
  const formed = lerp(low, high, fenderCross.eval(t));
  return lerp(base, formed - upperDeckH(s, w), span * across * lensSeat);
}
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
  return deckRaw(sc, w) + crownHeight(sc, w) + louvreRelief(sc, w) + (free >= 1 ? 0 : lockTerm(sc, w) * (1 - free));
}
// Lower layer: the shelf under the gap, the same surface as the upper layer outside the gap's span.
function deckLower(s, w) {
  const sc = clamp(s, -2.66, FOREBODY_AFT_S + 0.2);
  return shelfRaw(sc, w) + crownHeight(sc, w) + lockTerm(sc, w);
}

const _deckSurf = analyticSurface((s, w) => [s, w, deckUpper(s, w)], 1.5e-3, 1.5e-3);
const _shelfSurf = analyticSurface((s, w) => [s, w, deckLower(s, w)], 1.5e-3, 1.5e-3);
const deckFrame = (s, w) => _deckSurf.frame(s, w);

// ---- Outlines traced from the reference car --------------------------------------------------------
const _bayPoly = pairs(FIT.bay);
// The opening's rim rolls in (photos 002, 010): tight along the front and along the foot of the fender's wall,
// full along the inboard side and round the aft tip, where the skin stands well above the opening's dark edge.
// The traced outline is that dark edge, so the skin is cut back from it by the roll's radius.
function bayRoll(s, w) {
  const inboard = 1 - sstep(0.22, 0.62, (w - 0.24 - 0.36 * (s + 2.07)) / 0.30);
  const aft = sstep(-2.03, -1.90, s);
  return lerp(0.0018, 0.0034, Math.max(inboard * aft, sstep(-1.32, -1.20, s) * 0.8));
}

// Each opening is a slit pressed around three sides of a tongue. 005
// resolves the returning inner corner; 002 shows the rise on the aft lip.
const _louvres = FIT.louvreGuides.map((points, i) => {
  const arc = [0];
  for (let j = 1; j < points.length; j++) arc.push(arc.at(-1) +
    Math.hypot(points[j][0] - points[j - 1][0], points[j][1] - points[j - 1][1]));
  const length = arc.at(-1), sCurve = new CubicSpline1D(arc, points.map(p => p[0]));
  const wCurve = new CubicSpline1D(arc, points.map(p => p[1]));
  const centre = [], left = [], right = [], reach = 0.068, slit = [0.0037, 0.0024, 0.0030, 0.0036, 0.0041][i];
  for (const t of linspace(0, 1, 46)) {
    const u = t * length, s = sCurve.eval(u), w = wCurve.eval(u);
    const ds = sCurve.deriv(u), dw = wCurve.deriv(u), d = Math.hypot(ds, dw);
    const width = slit * Math.sin(t * Math.PI) ** 0.65;
    centre.push([s, w]);
    left.push([s + width * dw / d, w - width * ds / d]);
    right.push([s - width * dw / d, w + width * ds / d]);
  }
  const x = centre.map(p => p[0]), y = centre.map(p => p[1]);
  const segments = centre.slice(1).map(([s, w], j) => {
    const [a, b] = centre[j], ds = s - a, dw = w - b, den = ds * ds + dw * dw;
    return { a, b, ds, dw, den, inv: 1 / Math.sqrt(den) };
  });
  return { centre, sCurve, wCurve, length, poly: [...left, ...right.slice(1, -1).reverse()], segments, reach, slit,
    s0: Math.min(...x) - reach, s1: Math.max(...x) + reach,
    w0: Math.min(...y) - reach, w1: Math.max(...y) + reach,
    lift: [0.0050, 0.0041, 0.0057, 0.0075, 0.0090][i] };
});
function louvreRelief(s, w) {
  if (s < -1.80 || s > -1.07 || w < 0.55 || w > 0.75) return 0;
  let lift = 0;
  for (const l of _louvres) {
    if (s < l.s0 || s > l.s1 || w < l.w0 || w > l.w1) continue;
    let best = l.reach * l.reach, at = 0, across = 0;
    for (let j = 0; j < l.segments.length; j++) {
      const seg = l.segments[j], x = s - seg.a, y = w - seg.b;
      const u = clamp((x * seg.ds + y * seg.dw) / seg.den, 0, 1);
      const dx = x - u * seg.ds, dy = y - u * seg.dw, dist = dx * dx + dy * dy;
      if (dist < best) {
        best = dist; at = (j + u) / l.segments.length;
        across = (x * seg.dw - y * seg.ds) * seg.inv;
      }
    }
    const fade = Math.sin(Math.PI * at) ** 1.1, distance = Math.sqrt(best);
    const falloff = 1 - sstep5(0, l.reach, distance);
    const press = lerp(-0.30, 1, sstep5(-l.slit, l.slit, across));
    lift += l.lift * fade * falloff * press;
  }
  return lift;
}
// Headlamp: the outline traced in the front photograph and laid on the skin (tools/rb17/onskin.py): a pod on the
// fender's front face and a slim strip running from it along the brow. Its two long sides are paired point by
// point; x runs along the lamp from the pod's head (0) to the strip's tip (1), a across it from the brow side (-1)
// to the aft side (+1).
const _lamp = (() => {
  // At the inboard tip the image trace runs across the tangent of the
  // rolled nose. Keep the complete housing on the deck with a painted land.
  function onDeck([s, w]) {
    const { k } = nearestEdge(s, w);
    const ts = _edgeSpS.deriv(k), tw = _edgeSpW.deriv(k), len = Math.hypot(ts, tw);
    const ns = tw / len, nw = -ts / len;
    const gap = (s - _edgeSpS.eval(k)) * ns + (w - _edgeSpW.eval(k)) * nw;
    const land = .0018, blend = .0006;
    if (gap >= land + blend) return [s, w];
    const inset = gap <= land - blend ? land - gap : (land + blend - gap) ** 2 / (4 * blend);
    return [s + ns * inset, w + nw * inset];
  }
  const aft = pairs(FIT.lampOutline.aft).map(onDeck), brow = pairs(FIT.lampOutline.brow).map(onDeck);
  const M = aft.length;
  const centre = [], half = [];
  for (let k = 0; k < M; k++) {
    const vx = 0.5 * (aft[k][0] - brow[k][0]), vy = 0.5 * (aft[k][1] - brow[k][1]);
    centre.push([0.5 * (aft[k][0] + brow[k][0]), 0.5 * (aft[k][1] + brow[k][1])]);
    half.push([vx, vy]);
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
// Wheel opening and the fender tail's lower and rear edge, seen from the side: the region cut from the skirt's wall.
const _wallCut = (() => {
  const raw = pairs(FIT.wallEdge);
  const A = PKG.archF, poly = [];
  // Leg: bottom edge and its upright rear edge up to the axle line.
  for (const p of raw) if (p[0] < A.s - A.r - 0.004) poly.push(p);
  for (const a of linspace(Math.PI, -4 * Math.PI / 180, 128)) poly.push(frontArchPoint(a));
  // Lower rear heel and the rising edge of the lateral wheel exit in 004.
  // The narrow shelf below the exit bends aft and inboard in 007 and 011.
  const jaw = [[-1.167, .316], [-1.163, .309], [-1.155, .305], [-1.139, .305],
    [-1.080, .308], [-1.022, .310], [-1.004, .310], [-1.002, .338], [-1.002, .349],
    [-.998, .374], [-.991, .402], [-.984, .431], [-.975, .473], [-.962, .514],
    [-.954, .537], [-.943, .559], [-.929, .576], [-.912, .591], [-.895, .600], [-.874, .606]];
  const lengths = [0];
  for (let i = 1; i < jaw.length; i++) lengths.push(lengths[i - 1] + Math.hypot(jaw[i][0] - jaw[i - 1][0], jaw[i][1] - jaw[i - 1][1]));
  const ss = new CubicSpline1D(lengths, jaw.map(p => p[0])), hh = new CubicSpline1D(lengths, jaw.map(p => p[1]));
  for (const d of linspace(0, lengths.at(-1), 92)) poly.push([ss.eval(d), hh.eval(d)]);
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

// Roll the visible aperture into a carbon reveal. A vertical drop off the
// fender and a drop normal to the bonnet are very different directions;
// construct each section in the plane perpendicular to the local rim tangent.
function addBayReveal(mesh, loop) {
  const startV = mesh.vertexCount, startI = mesh.i.length;
  const ring = loop.pts.map(pt => _deckSurf.frame(pt.u, pt.v));
  const count = ring.length, rows = [];
  for (let i = 0; i < count; i++) {
    const { p, n } = ring[i];
    const prev = ring[(i + count - 1) % count].p, next = ring[(i + 1) % count].p;
    const t = vNorm(vSub(next, prev)), into = vNorm(vCross(t, n));
    const down = [0, 0, -1];
    const wall = vNorm(vSub(vSub(down, vScale(t, vDot(down, t))), vScale(into, 0.10)));
    const turn = Math.atan2(-vDot(wall, n), vDot(wall, into));
    const r = bayRoll(p[0], p[1]), row = [];
    const roll = a => vAdd(p, vAdd(vScale(into, r * Math.sin(a)), vScale(n, r * (Math.cos(a) - 1))));
    const normal = a => vNorm(vAdd(vScale(n, Math.cos(a)), vScale(into, Math.sin(a))));
    for (let j = 0; j <= 8; j++) {
      const a = turn * j / 8;
      row.push(mesh.v(roll(a), normal(a), ZONE.PAINT, 1 - 0.09 * j / 8));
    }
    // Duplicate the paint/carbon seam for an unambiguous material boundary.
    const root = roll(turn), wallNormal = normal(turn);
    const depth = 0.092 + 0.35 * sstep5(-1.40, -1.17, p[0]);
    for (const d of [0, 0.009, 0.031, 0.064, 0.092, depth]) {
      const pt = vAdd(root, vScale(wall, d));
      pt[0] += 0.14 * Math.max(0, d - 0.092);
      row.push(mesh.v(pt, wallNormal, ZONE.CARBON, lerp(0.82, 0.34, Math.min(1, d / 0.092))));
    }
    rows.push(row);
  }
  for (let i = 0; i < count; i++) {
    const a = rows[i], b = rows[(i + 1) % count];
    for (let j = 0; j + 1 < a.length; j++) {
      if (j !== 8) mesh.quad(a[j], a[j + 1], b[j + 1], b[j]);
    }
  }
  mesh.mirrorRange(startV, startI);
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
    [0.540, 0.740, 42],
    [0.740, 1.010, 28],
  ]);

  const bay = _bayPoly.map(([s, w], i, rim) => {
    const prev = rim[(i + rim.length - 1) % rim.length], next = rim[(i + 1) % rim.length];
    const ds = next[0] - prev[0], dw = next[1] - prev[1];
    const offset = bayRoll(s, w) / Math.hypot(ds, dw);
    return [s - dw * offset, w + ds * offset];
  });
  const slots = _louvres.map(l => l.poly);
  const limits = (s, mid) => {
    const inner = s > GH_S0 ? greenhouseEdge(s).w : 0;
    if (inGap(mid)) return [inner, gapEdgeW(s)];
    let lo = 0, hi = EDGE_N - 1;
    for (let n = 0; n < 24; n++) {
      const k = (lo + hi) / 2;
      if (_edgeSpS.eval(k) < s) lo = k; else hi = k;
    }
    return [inner, Math.max(0, _edgeSpW.eval((lo + hi) / 2))];
  };
  // Extra stations around the two rounded tips prevent long radial triangles.
  const topS = [...new Set([...us.filter(s => s >= _edge.s[0]), ..._edge.s.slice(0, 62), GH_S0,
    GH_S0 + 0.0004, GH_S0 + 0.0018, GH_S0 + 0.005])].sort((a, b) => a - b);
  const [bayLoop, , ...slotLoops] = emitCutDeck(mesh, _deckSurf, topS, ws, limits,
    [bay, _lamp.poly, ...slots], ZONE.PAINT);
  addBayReveal(mesh, bayLoop);
  for (const loop of slotLoops) {
    emitTrimFlange(mesh, _deckSurf, loop, {
      rollR: 0.0008, depth: 0.015, rollSegs: 3, depthSegs: 2,
      zone: ZONE.PAINT, innerZone: ZONE.CARBON, aoStart: 0.96, aoEnd: 0.15, mirror: true,
    });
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
  const lipS = linspace(GAP_S0, GAP_S1, 190).filter(s => gapStep(s) > 0.0001);

  // Edge of the cap: a small round into a face square to the skin, then the underside running back inboard.
  const lipFrame = (s) => {
    const sc = clamp(s, GAP_S0, GAP_S1);
    const w = gapEdgeW(sc);
    const fr = deckFrame(sc, w);
    const ds = 0.004;
    const pa = [sc - ds, gapEdgeW(sc - ds), 0], pb = [sc + ds, gapEdgeW(sc + ds), 0];
    pa[2] = deckUpper(pa[0], pa[1]); pb[2] = deckUpper(pb[0], pb[1]);
    const T = vNorm(vSub(pb, pa));
    const O = vNorm(vCross(fr.n, T));            // along the skin, outboard, square to the lip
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
    const back = q * Math.min(0.022, 6 * f.thick);
    return vAdd(f.p, vAdd(vScale(f.O, f.r - back), vScale(f.n, -f.thick - 0.004 * q)));
  }, 1.5e-3, 2e-3);
  emitSurface(mesh, lipUnder, lipS, [0, 0.12, 0.4, 1], {
    zone: ZONE.PAINT,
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
    [0.560, 0.820, 84],
    [0.820, 1.000, 88],
  ]);
  const ps = linspace(0, 1, 46);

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
  return loops;
}

// ---- Section 3: headlamp ---------------------------------------------------------------------------
// Recessed pod with an optical cover, six projectors and a shallow light-guide channel.
const TUB_DEPTH = 0.036;         // floor of the pod below the skin
const STRIP_DEPTH = 0.0032;      // floor of the channel along the brow
const TUB_FLOOR = 0.80;          // share of the outline's width the floor keeps: the walls lean in
const RIM_A = 0.962, RIM_DROP = 0.0011, SEAL_A = .914;
const BAR_A = 0.30, BAR_DEPTH = 0.0010;
// A point of the lamp: plan position from the outline's own coordinates (x along it, a across), sunk square to the skin.
function lampPoint(x, a, depth = 0) {
  const [s, w] = _lamp.at(x, a);
  if (depth === 0) return [s, w, deckUpper(s, w)];
  const fr = deckFrame(s, w);
  return [fr.p[0] - fr.n[0] * depth, fr.p[1] - fr.n[1] * depth, fr.p[2] - fr.n[2] * depth];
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
const lampDepth = (x) => lerp(TUB_DEPTH, STRIP_DEPTH, sstep5(LAMP_NECK - 0.035, LAMP_NECK + 0.065, x));

// Centres of the six emitting faces. In 001 the faces are upright and step
// down the housing; 005 locates each one's station along the wheel pod.
const LAMP_BLOCKS = [
  [-2.0049, 0.8877, 0.5695], [-2.0307, 0.8772, 0.5504],
  [-2.0561, 0.8667, 0.5329], [-2.0819, 0.8562, 0.5159],
  [-2.1068, 0.8450, 0.4983], [-2.1311, 0.8345, 0.4798],
].map(face => {
  const T = vNorm([0.32, 1, 0]), B = [0, 0, 1], n = vCross(T, B).map(x => -x);
  return { c: vSub(face, vScale(n, 0.018)), T, B, n, hl: 0.0144, hw: 0.0102, H: 0.018 };
});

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
  const ring = (hl, hw, rr, z, tilt, flare = 0) => {
    const pts = [];
    const corners = [[hl - rr, hw - rr, 0], [-(hl - rr), hw - rr, 0.5 * Math.PI], [-(hl - rr), -(hw - rr), Math.PI], [hl - rr, -(hw - rr), 1.5 * Math.PI]];
    for (const [cu, cv, a0] of corners) {
      for (let k = 0; k <= N; k++) {
        const a = a0 + (k / N) * 0.5 * Math.PI, ca = Math.cos(a), sa = Math.sin(a);
        const u = cu + rr * ca, v = cv + rr * sa;
        const cheek = 1 + flare * (0.44 - v / hw);
        const p = vAdd(blk.c, vAdd(vAdd(vScale(blk.T, u * cheek), vScale(blk.B, v)), vScale(blk.n, z)));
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
  const housing = ring(hl, hw, 0.0066, H - bev, 0.28, 0.22);
  band(ring(hl * 0.66, hw * 0.84, r, 0, 0), housing, ZONE.METAL, 0.85);
  const lip = ring(hl - 0.0008, hw - 0.0006, 0.0061, H, 1, 0.22);
  band(housing, lip, ZONE.CHROME, 1);
  // Each reflector has its own recessed seat, polished shoulder and convex
  // projector. Only the smaller rectangular core emits light.
  const cup = ring(0.0090, 0.0091, 0.0033, H - 0.0022, 0.68);
  band(lip, cup, ZONE.CHROME, 0.95);
  const lens = ring(0.0076, 0.0084, 0.0028, H - 0.0006, 0.80);
  band(cup, lens, ZONE.METAL, 1);
  const face = ring(0.0067, 0.0075, 0.0022, H + 0.0008, 1);
  band(lens, face, ZONE.CHROME, 1);
  const centre = mesh.v(vAdd(blk.c, vScale(blk.n, H + 0.0014)), blk.n, ZONE.HEADLIGHT, 1);
  const idx = face.map(q => mesh.v(q.p, q.n, ZONE.HEADLIGHT, 1));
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
    // The gasket sits immediately below the clear shell. The angled metal
    // return below it belongs to the reflector carrier.
    const sealDepth = 0.0017, sealHalf = SEAL_A;
    emitFacing(mesh, (x, q) => lampPoint(clamp(x, 0, 1), side * lerp(RIM_A, sealHalf, q),
      lerp(RIM_DROP, sealDepth, q)), xs, [0, 0.5, 1], outward, { zone: ZONE.TRIM, ao: 0.86, mirror: true });
    emitFacing(mesh, (x, q) => {
      const xc = clamp(x, 0, 1), qc = clamp(q, 0, 1);
      return lampPoint(xc, side * lerp(sealHalf, TUB_FLOOR, qc), lerp(sealDepth, lampDepth(xc), Math.pow(qc, 0.8)));
    }, xs, linspace(0, 1, 7), inward, { zone: ZONE.METAL, ao: (_x, q) => lerp(0.82, 0.55, q), mirror: true });
  }
  // floor
  emitFacing(mesh, (x, a) => { const xc = clamp(x, 0, 1); return lampPoint(xc, clamp(a, -1, 1) * TUB_FLOOR, lampDepth(xc)); },
    xs, linspace(-1, 1, 9), outward, { zone: ZONE.METAL, ao: 0.62, mirror: true });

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

function addLampCovers(mesh) {
  // Keep a continuous seal around the optical pane, including the two
  // cusps where a percentage of the housing width would vanish.
  const sealWidth = .0010, seat = .5 * (RIM_A + SEAL_A);
  const halfWidth = t => {
    const a = _lamp.at(t, -1), b = _lamp.at(t, 1);
    return .5 * Math.hypot(b[0] - a[0], b[1] - a[1]);
  };
  const tip = end => {
    let outside = end, inside = end + (end === 0 ? 1 : -1) / (_lamp.M - 1);
    for (let i = 0; i < 18; i++) {
      const mid = .5 * (outside + inside);
      if (halfWidth(mid) > sealWidth) inside = mid; else outside = mid;
    }
    return outside;
  };
  const first = tip(0), last = tip(1);
  const cover = analyticSurface((x, a) => {
    const u = clamp(x, 0, 1), t = lerp(first, last, u), v = clamp(a, -1, 1);
    const extent = Math.max(0, Math.min(seat, 1 - sealWidth / halfWidth(t)));
    const p = lampPoint(t, extent * v);
    const fr = deckFrame(p[0], p[1]);
    const bow = 0.0007 * (1 - v * v) * Math.sin(u * Math.PI);
    return vAdd(fr.p, vScale(fr.n, bow - 0.0004));
  }, 0.0002, 0.001);
  // Each pointed end is a single physical tip. Both side returns meet on
  // its thickness edge, so its normal must also have a single limit.
  const start = cover.frame(0, 0), end = cover.frame(1, 0);
  const lens = { frame: (x, a) => x === 0 ? start : x === 1 ? end : cover.frame(x, a) };
  emitThickSurface(mesh, lens, linspace(0, 1, 186), linspace(-1, 1, 11), 0.0014,
    { zone: ZONE.LENS, capU0: false, capU1: false, flip: cover.frame(0.48, 0).n[2] < 0 });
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
  // Profile 004: the unpainted support sweeps aft beneath the nose, reaches
  // its narrow waist, then rakes forward to meet the wing. Its upper end
  // runs inside the return so the paint/carbon junction has no daylight.
  const leading = cubicPts([
    [0.065, -2.503], [0.155, -2.475], [0.201, -2.458], [0.247, -2.444],
    [0.276, -2.435], [0.291, -2.433], [0.310, -2.437], [0.323, -2.449],
    [0.3374, -2.473], [0.3442, -2.4865], [0.3510, -2.5021],
    [0.3577, -2.5168], [0.3611, -2.5250], [0.365, -2.5360],
  ]);
  // u in [0, 1]: height bottom to top (+h), v in [0, 1]: chord LE to TE (+s)
  // su = +h, sv = +s -> (+h) x (+s) = +w (OUTWARD RIGHT!) -> flip: false!
  const keelSurf = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const h = lerp(0.065, 0.365, uc);
    const sLE = leading.eval(h);
    const sTE = lerp(-2.240, -2.140, uc);
    const x = 0.5 * (1 - Math.cos(vc * Math.PI));
    const s = lerp(sLE, sTE, x);
    const yt = 5 * (0.2969 * Math.sqrt(Math.max(x, 0)) - 0.1260 * x - 0.3516 * x * x + 0.2843 * x * x * x - 0.1015 * x * x * x * x);
    const flareBot = 0.036 * Math.pow(Math.max(1 - uc, 0), 4.0);
    const flareTop = 0.040 * Math.pow(Math.max(uc, 0), 4.0);
    const halfW = (0.017 + flareBot + flareTop) * (yt / 0.595) + 0.002 * x;
    return [s, halfW, h];
  }, 5e-4, 5e-4);

  emitSurface(mesh, keelSurf, linspace(0, 1, 86), linspace(0, 1, 40), {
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

  // In 001 the central carbon keel opens into the nose tub, with both
  // suspension links emerging from rounded flanks. 003 sees those flanks
  // through the main inlet. A transverse plate would face that camera.
  const tubW = pchipPts([[-2.215,0],[-2.18,.026],[-2.11,.073],[-2.035,.117],
    [-1.94,.157],[-1.85,.185],[-1.58,.195],[-1.26,.212],[-1.14,.260],[-.88,.340]]);
  const tubHTop = pchipPts([[-2.215,.344],[-2.14,.387],[-2.06,.465],[-1.85,.535],
    [-1.58,.552],[-1.26,.570],[-1.14,.585],[-.88,.605]]);
  const tubHBot = pchipPts([[-2.215,.18],[-2.14,.158],[-2.06,.145],[-1.88,.122],
    [-1.58,.115],[-.88,.115]]);
  const tubPoint = (s, theta) => {
    const c = Math.max(0,Math.cos(theta)), sn = Math.sin(theta);
    const w = tubW.eval(s) * c ** .64;
    const high = Math.min(tubHTop.eval(s), under(s,w,.028)), low = tubHBot.eval(s);
    const h = lerp(low,high,.5 + .5 * Math.sign(sn) * Math.abs(sn) ** .72);
    // The foremost cross section nests in the back of the nose keel.
    const reach = .035 * sstep5(-2.10,-2.215,s) * (h - .18) / .164;
    return [s+reach,w,h];
  };
  // At the nose these sections close onto a vertical line. Run both
  // quarter-sections from the axis toward the flank so the first diagonals
  // enter the side of the tub at both ends of that line.
  for (const sign of [-1, 1]) {
    const quarter = analyticSurface((s, arc) => tubPoint(s, sign * (Math.PI / 2 - arc)), .00025, .00025);
    emitSurface(mesh, quarter, linspace(-2.215, sStructAft, 86), linspace(0, Math.PI / 2, 22),
      { flip: sign < 0, zone: ZONE.CARBON, ao: .53 });
  }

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
    const cupSurf = analyticSurface((u, v) => {
      const t = clamp(u, 0, 1), d = L.length * t;
      const ds = L.sCurve.deriv(d), dw = L.wCurve.deriv(d);
      const across = (2 * v - 1) * (0.0014 + L.slit * Math.sin(Math.PI * t) ** 0.65) / Math.hypot(ds, dw);
      const s = L.sCurve.eval(d) - dw * across, w = L.wCurve.eval(d) + ds * across;
      return [s, w, deckUpper(s, w) - 0.018];
    }, 5e-4, 5e-4);
    emitSurface(mesh, cupSurf, linspace(0, 1, 45), linspace(0, 1, 5), {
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

// The first full waist section continues the actual mould at the cutoff.
function forebodyJoin(p = 0, s = FOREBODY_AFT_S) {
  let lo = 0.8, hi = 1;
  for (let i = 0; i < 26; i++) {
    const t = (lo + hi) / 2;
    if (_skirt.frame(t, p).p[0] < s) lo = t; else hi = t;
  }
  return _skirt.frame((lo + hi) / 2, p).p;
}

const forebodyDeckHeight = deckUpper;
// Carry the wheelhouse edge outboard of the stamped fender outlets so each
// slit still has an open passage below its turned lip.
const frontLinerRail = pchipPts(_louvres.map(louvre =>
  louvre.poly.reduce((a, b) => a[1] > b[1] ? a : b)));
function frontLinerInnerWidth(s, nominal) {
  const first = _louvres[0].s0, last = _louvres.at(-1).s1;
  const fade = sstep5(first - .04, first + .04, s) * (1 - sstep5(last - .04, last + .04, s));
  return lerp(nominal, Math.max(nominal, frontLinerRail.eval(s) + .019), fade);
}
export { addForebody, addLampCovers, forebodyJoin, forebodyDeckHeight, frontLinerInnerWidth };
