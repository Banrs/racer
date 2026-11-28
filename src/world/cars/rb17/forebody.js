// Class-A procedural Forebody for the Red Bull RB17.
// Covers: Master Nose/Bonnet/Front Fenders, Front Suspension Bay Trims & Monocoque Tub,
// Front Wheel Arches & Wheel-Exit Cheeks, Crown Relief Slot & 5 Inboard Micro-Louvres,
// Boomerang Headlamp Optical Cassette & Continuous LED DRL, Nose Chin & Lower Bonnet Pressure Surface,
// Flared Central Carbon Keel, Gull Front Wing Mainplane with Rolled S-Toe, Outer Wheel-Wake Fences,
// and Articulated Active Upper Front Flap.
// Authoring Car Frame: [s, w, h] in metres (s = aft from axle midpoint, w = right, h = up).
import { TAU, clamp, lerp, sstep, sstep5, vAdd, vSub, vScale, vDot, vCross, vLen, vNorm, vLerp, linspace, Pchip1D, CubicSpline1D, pchipPts, cubicPts, analyticSurface, sdfCircle, sdfCapsule, sdfPolygon, roundPolygon2D, emitSurface, emitTrimFlange, emitWing, emitThickSurface } from './cad.js';
import { PKG, greenhouseEdge, FOREBODY_AFT_S, forebodyAftSection } from './package.js';
import { ZONE } from '../../carslot.js';

// ---- Master Planform, Shoulder & Section Guide Rails (fitted to 3.150 m RB17 package) --------------

// Exact Nose Brow planform s_brow(w) with horizontal symmetry tangent (ds/dw = 0 at w = 0)
const _sBrowOfW = cubicPts([
  [0.000, -2.567],
  [0.120, -2.561],
  [0.222, -2.548],
  [0.367, -2.500],
  [0.481, -2.450],
  [0.592, -2.400],
  [0.687, -2.350],
  [0.763, -2.300],
  [0.826, -2.250],
  [0.873, -2.200],
  [0.913, -2.150],
  [0.942, -2.100],
  [0.964, -2.050],
  [0.987, -2.000],
  [1.015, -1.920],
], 0.0, null);

// Smooth non-degenerate upper-deck outer shoulder width wDeck(s)
// Full broad 0.978 m muscular crown over front wheel (hits 0.955 exactly at FOREBODY_AFT_S = -0.88)
const _wDeck = cubicPts([
  [-2.570, 0.640],
  [-2.400, 0.728],
  [-2.250, 0.808],
  [-2.150, 0.884],
  [-2.050, 0.934],
  [-1.950, 0.962],
  [-1.800, 0.974],
  [-1.575, 0.978],
  [-1.320, 0.972],
  [-1.100, 0.962],
  [-0.880, 0.955],
], null, 0.0);

// Smooth outer fender maximum half-breadth wMax(s)
// Broad upright stance up to 1.015 m (clearing 0.9935 m front slick by ~21 mm!), hits 0.955 at -0.88
const _wMax = cubicPts([
  [-2.570, 0.678],
  [-2.400, 0.772],
  [-2.250, 0.838],
  [-2.200, 0.882],
  [-2.150, 0.922],
  [-2.100, 0.952],
  [-2.050, 0.975],
  [-2.000, 0.996],
  [-1.950, 1.007],
  [-1.900, 1.011],
  [-1.800, 1.013],
  [-1.700, 1.015],
  [-1.575, 1.015],
  [-1.400, 1.015],
  [-1.300, 1.010],
  [-1.200, 0.999],
  [-1.100, 0.991],
  [-1.000, 0.988],
  [-0.950, 0.980],
  [-0.900, 0.964],
  [-0.880, 0.955],
]);

// Lower termination height of outer fender flank / shark-nose front cheek hFlankBot(s)
const _hFlankBot = pchipPts([
  [-2.570, 0.365],
  [-2.300, 0.368],
  [-2.250, 0.348],
  [-2.200, 0.312],
  [-2.150, 0.262],
  [-2.100, 0.212],
  [-2.050, 0.174],
  [-2.000, 0.148],
  [-1.920, 0.146],
  [-1.575, 0.180],
  [-1.220, 0.280],
  [-1.100, 0.310],
  [-0.950, 0.420],
  [-0.880, 0.560],
]);

// Bottom inward tumblehome width wFlankBot(s) (fuller upright outer cheek wall matching studio 001!)
const _wFlankBot = pchipPts([
  [-2.570, 0.630],
  [-2.300, 0.735],
  [-2.250, 0.785],
  [-2.200, 0.818],
  [-2.150, 0.848],
  [-2.100, 0.880],
  [-2.050, 0.914],
  [-2.000, 0.946],
  [-1.920, 0.968],
  [-1.575, 0.994],
  [-1.220, 0.942],
  [-1.050, 0.928],
  [-0.920, 0.935],
  [-0.880, 0.945],
]);

// Graceful concave swept-up Front Wheel-Exit Arch hExitArch(s) (003, 004, 011; hits 0.635 at -0.88)
const _hExitArch = cubicPts([
  [-1.225, 0.295],
  [-1.185, 0.368],
  [-1.125, 0.460],
  [-1.050, 0.540],
  [-0.975, 0.596],
  [-0.915, 0.624],
  [-0.880, 0.635],
]);

// ---- Master Class-A C2 Upper Deck Height Surface (Fast Precomputed Cubic-Spline Tensor Grid) -------
// 11 longitudinal stations x 7 transverse stations (v in [0, 1] -> w = v * wDeck(s)).
// Columns 0 & 1 share heights + clamped d0 = 0 at v = 0 -> exact C2 mirror symmetry across w = 0!
const _deckSStations = [-2.57, -2.42, -2.28, -2.14, -2.00, -1.86, -1.68, -1.52, -1.32, -1.10, -0.88];
const _deckVParams = [0.00, 0.14, 0.28, 0.48, 0.68, 0.86, 1.00];

// Transverse heights h[iS][iV] tuned to studio 001/002 muscular broad fender crown + forebody_spec.json
const _deckHGrid = [
  // s=-2.57 (sleek low nose tip)
  [0.380, 0.380, 0.376, 0.369, 0.358, 0.348, 0.338],
  // s=-2.42 (mid-fore nose: subtle shoulder crest)
  [0.436, 0.436, 0.436, 0.433, 0.422, 0.402, 0.384],
  // s=-2.28 (dip ahead of bay scoop, fuller outboard toward headlamp corner)
  [0.481, 0.481, 0.472, 0.468, 0.478, 0.474, 0.454],
  // s=-2.14 (raised central nose bridge, sculpted bay lead-in dip, broader fender build)
  [0.525, 0.525, 0.500, 0.486, 0.522, 0.548, 0.530],
  // s=-2.00 (front of bay & fuller outboard headlamp fender corner)
  [0.563, 0.563, 0.534, 0.504, 0.564, 0.620, 0.606],
  // s=-1.86 (cowl nose tip at -1.902, bay open, fuller fender rising cleanly)
  [0.593, 0.593, 0.574, 0.550, 0.648, 0.710, 0.700],
  // s=-1.68 (approaching front axle broad crown)
  [0.619, 0.619, 0.604, 0.592, 0.716, 0.764, 0.760],
  // s=-1.52 (front axle broad muscular crown ~0.774 staying high out to w=0.978!)
  [0.623, 0.623, 0.609, 0.602, 0.730, 0.774, 0.773],
  // s=-1.32 (aft of front axle, broad tapering fender crest)
  [0.634, 0.634, 0.622, 0.614, 0.714, 0.754, 0.748],
  // s=-1.10 (behind suspension bay: sculpted concave waist valley, crisp shoulder)
  [0.672, 0.672, 0.660, 0.622, 0.665, 0.712, 0.702],
  // s=-0.88 (matches forebodyAftSection smoothly before exact 0.000 mm Coons lock)
  [0.706, 0.706, 0.696, 0.672, 0.638, 0.641, 0.635],
];

// Precompute longitudinal splines + linear transverse cardinal basis splines (ZERO per-eval allocation!)
const _deckColSplines = _deckVParams.map((_, j) => new CubicSpline1D(_deckSStations, _deckHGrid.map((row) => row[j])));
const _deckBasisV = _deckVParams.map((_, j) => {
  const unit = _deckVParams.map((__, k) => (k === j ? 1.0 : 0.0));
  return new CubicSpline1D(_deckVParams, unit, 0.0, null);
});

function evalBaseDeckH(s, vRaw) {
  const sc = clamp(s, -2.57, FOREBODY_AFT_S);
  const v = clamp(vRaw, 0, 1);
  let h = 0;
  for (let j = 0; j < _deckVParams.length; j++) {
    h += _deckColSplines[j].eval(sc) * _deckBasisV[j].eval(v);
  }

  // Refined Central Nose Twin-Ridge V-Contour (002, 010, 012):
  // Sweeps cleanly from nose tip (s=-2.53, w=0.16) along the inner edges of the suspension bays to cowl tip (-1.902)
  const ridgeEnvS = sstep5(-2.56, -2.45, sc) * (1 - sstep5(-2.02, -1.85, sc));
  if (ridgeEnvS > 1e-5) {
    const w = v * _wDeck.eval(sc);
    const wRidge = 0.165 + 0.068 * sstep5(-2.52, -1.92, sc);
    // Smooth even function in w (d/dw = 0 at w = 0!): refined central dish + crisp twin-ridge crest
    const centerDish = -0.0065 * Math.exp(-Math.pow(w / 0.105, 2));
    const ridgeCrest = 0.0110 * Math.exp(-Math.pow((w - wRidge) / 0.056, 2)) * sstep5(0.03, 0.12, w);
    h += ridgeEnvS * (centerDish + ridgeCrest);
  }
  return h;
}

const _geAft = greenhouseEdge(FOREBODY_AFT_S);
const _wAft0 = _geAft.w;
const _wAft1 = 0.955;

function evalDeckH1(s, w) {
  const sc = clamp(s, -2.57, FOREBODY_AFT_S);
  const wd = _wDeck.eval(sc);
  let h = evalBaseDeckH(sc, clamp(w / wd, 0, 1));

  // 1. Exact 0.000 mm greenhouseEdge(s) seam lock for s in [-1.902, -0.88]
  if (sc >= -1.902) {
    const ge = greenhouseEdge(sc);
    const hAtGe = evalBaseDeckH(sc, clamp(ge.w / wd, 0, 1));
    const errGH = ge.h - hAtGe;
    const wBlend = 1 - sstep5(0.0, 0.155, Math.max(0, w - ge.w));
    h += errGH * wBlend;
  }
  return h;
}

// Final Class-A upper deck height H_upper(s, w):
// Guarantees 0.000 mm accuracy on BOTH greenhouseEdge(s) AND forebodyAftSection(t)!
function evalUpperDeckH(s, w) {
  const sc = clamp(s, -2.57, FOREBODY_AFT_S);
  let h = evalDeckH1(sc, w);

  // 2. Exact 0.000 mm forebodyAftSection(t) seam lock at s = FOREBODY_AFT_S = -0.88
  const aftBlend = sstep5(-1.12, FOREBODY_AFT_S, sc);
  if (aftBlend > 1e-6) {
    const ge = greenhouseEdge(sc);
    const wd = _wDeck.eval(sc);
    const tNorm = clamp((w - ge.w) / Math.max(wd - ge.w, 1e-4), 0, 1);
    const wEquiv = _wAft0 + (_wAft1 - _wAft0) * tNorm;
    const hTarget = forebodyAftSection(tNorm)[2];
    const hCurAft = evalDeckH1(FOREBODY_AFT_S, wEquiv);
    h += (hTarget - hCurAft) * aftBlend;
  }
  return h;
}

// ---- Master Class-A Forebody Surface (Upper Deck + Broad Muscular Tight-Shoulder Outer Flank) ------
// Parameterization: u = s in [-2.567, -0.88], v in [0, V_FLANK_MAX]
//   v in [0, 1.0]: upper nose, bonnet, waist deck & broad fender crown out to w = wDeck(s)
//   v in [1.0, 1.22]: crisp G1 muscular shoulder roll reaching wMax(s) = 1.015 right at h ~ 0.735!
//   v in [1.22, 1.56]: clean upright taut outer flank sweeping smoothly down to hFlankBot(s)
const V_SHOULDER_END = 1.22;
const V_FLANK_MAX = 1.56;

function evalMasterForebody(s, v) {
  const sc = clamp(s, -2.567, FOREBODY_AFT_S);
  const wd = _wDeck.eval(sc);
  if (v <= 1.0) {
    const w = v * wd;
    return [sc, w, evalUpperDeckH(sc, w)];
  }
  const h0 = evalUpperDeckH(sc, wd);
  const eps = 2e-3;
  const dh0 = clamp((h0 - evalUpperDeckH(sc, wd - eps)) / eps, -0.75, 0.08);
  const wm = Math.max(_wMax.eval(sc), wd + 0.002);
  const dw = wm - wd;
  const hBot = Math.min(_hFlankBot.eval(sc), h0 - 0.045);
  const wBot = Math.min(_wFlankBot.eval(sc), wm - 0.002);

  // Broad muscular shoulder roll: turns cleanly out to wMax = 1.015 within ~30-35 mm drop
  const shoulderDrop = clamp(Math.max(dw * 0.85, 0.032), 0.028, Math.max(0.032, (h0 - hBot) * 0.52));
  const hMid = h0 - shoulderDrop;

  if (v <= V_SHOULDER_END) {
    // Segment 1: G1 cubic Bezier quarter-roll from (wd, h0, tangent [1, dh0]) to (wm, hMid, vertical [0, -1])
    const q = clamp((v - 1.0) / (V_SHOULDER_END - 1.0), 0, 1);
    const k0 = dw * 0.72;
    const k1 = shoulderDrop * 0.62;
    const p0w = wd, p0h = h0;
    const p1w = wd + k0, p1h = h0 + k0 * dh0;
    const p2w = wm, p2h = hMid + k1;
    const p3w = wm, p3h = hMid;
    const u1 = 1 - q;
    const w = u1 * u1 * u1 * p0w + 3 * u1 * u1 * q * p1w + 3 * u1 * q * q * p2w + q * q * q * p3w;
    const h = u1 * u1 * u1 * p0h + 3 * u1 * u1 * q * p1h + 3 * u1 * q * q * p2h + q * q * q * p3h;
    return [sc, w, h];
  }

  // Segment 2: G1 upright flank sweep from vertical (wm, hMid) cleanly down to tucked (wBot, hBot)
  const q = clamp((v - V_SHOULDER_END) / (V_FLANK_MAX - V_SHOULDER_END), 0, 1);
  const dhFlank = hMid - hBot;
  const p0w = wm, p0h = hMid;
  const p1w = wm, p1h = hMid - dhFlank * 0.44; // vertical tangent at q = 0 -> fuller upright stance!
  const p2w = lerp(wm, wBot, 0.42), p2h = lerp(hMid, hBot, 0.74);
  const p3w = wBot, p3h = hBot;
  const u1 = 1 - q;
  const w = u1 * u1 * u1 * p0w + 3 * u1 * u1 * q * p1w + 3 * u1 * q * q * p2w + q * q * q * p3w;
  const h = u1 * u1 * u1 * p0h + 3 * u1 * u1 * q * p1h + 3 * u1 * q * q * p2h + q * q * q * p3h;
  return [sc, w, h];
}

// Exact fixed-point intersection of Nose Brow s = _sBrowOfW(w) with shoulder v = 1.0 (w = _wDeck(s)),
// plus C1-continuous shark-nose front cheek edge sFrontFlank(v) sweeping cleanly down to s = -2.015!
const _sCornerAtV1 = (() => {
  let lo = -2.35, hi = -2.20;
  for (let it = 0; it < 30; it++) {
    const mid = 0.5 * (lo + hi);
    if (mid < _sBrowOfW.eval(_wDeck.eval(mid))) lo = mid; else hi = mid;
  }
  return 0.5 * (lo + hi);
})();
const _wCornerAtV1 = _wDeck.eval(_sCornerAtV1);
const _sFrontFlankEnd = -2.015;
const _dsdvCorner = (() => {
  const sbD = _sBrowOfW.deriv(_wCornerAtV1);
  const wdD = _wDeck.deriv(_sCornerAtV1);
  const raw = (sbD * _wCornerAtV1) / Math.max(0.15, 1 - sbD * wdD);
  const maxSlope = 1.65 * (_sFrontFlankEnd - _sCornerAtV1) / (V_FLANK_MAX - 1.0);
  return clamp(raw, 0.15, maxSlope);
})();

function sFrontFlank(v) {
  const dv = V_FLANK_MAX - 1.0;
  const q = clamp((v - 1.0) / dv, 0, 1);
  // Monotone C1 cubic Hermite matching exact dsdvCorner at v = 1.0 and easing gently into chin at v = V_FLANK_MAX
  const m0 = _dsdvCorner * dv;
  const m1 = 0.12 * dv;
  const q2 = q * q, q3 = q2 * q;
  return (2 * q3 - 3 * q2 + 1) * _sCornerAtV1 + (q3 - 2 * q2 + q) * m0
    + (-2 * q3 + 3 * q2) * _sFrontFlankEnd + (q3 - q2) * m1;
}

// ---- Exact Trim Definitions (Suspension Bay, Headlamp Boomerang, Crown Slot, Micro-Louvres) --------

// 1. Front Suspension Bay rounded polygon in (s, w) (cleanly inboard of the 5 micro-louvres!)
const _suspBayPoly = roundPolygon2D([
  [-1.995, 0.242],
  [-1.800, 0.268],
  [-1.580, 0.308],
  [-1.360, 0.362],
  [-1.185, 0.432],
  [-1.185, 0.562],
  [-1.360, 0.584],
  [-1.580, 0.586],
  [-1.820, 0.564],
  [-1.955, 0.532],
], [0.040, 0.020, 0.020, 0.020, 0.036, 0.038, 0.020, 0.020, 0.020, 0.044], 6);

// 2. Headlamp Boomerang Slot curves (from lamp_die_scaled)
const _lampOutRaw = [
  [-2.5144, 0.2126, 0.4019],
  [-2.5022, 0.2545, 0.3998],
  [-2.4788, 0.3232, 0.4044],
  [-2.4526, 0.3902, 0.4099],
  [-2.4246, 0.4559, 0.4153],
  [-2.3956, 0.5202, 0.4211],
  [-2.3655, 0.5833, 0.4271],
  [-2.3340, 0.6454, 0.4337],
  [-2.3008, 0.7063, 0.4403],
  [-2.2638, 0.7642, 0.4484],
  [-2.2207, 0.8171, 0.4586],
  [-2.1688, 0.8623, 0.4752],
  [-2.1001, 0.8934, 0.5173],
  [-2.0160, 0.9123, 0.5760],
];
const _lampInRaw = [
  [-2.5112, 0.2089, 0.4018],
  [-2.4819, 0.2377, 0.4142],
  [-2.4539, 0.3028, 0.4208],
  [-2.4281, 0.3699, 0.4259],
  [-2.4002, 0.4352, 0.4319],
  [-2.3712, 0.4995, 0.4378],
  [-2.3412, 0.5631, 0.4437],
  [-2.3104, 0.6260, 0.4498],
  [-2.2781, 0.6877, 0.4573],
  [-2.2415, 0.7456, 0.4655],
  [-2.1928, 0.7936, 0.4809],
  [-2.1254, 0.8263, 0.5180],
  [-2.0534, 0.8546, 0.5624],
  [-1.9973, 0.8967, 0.5920],
];

function buildHeadlampCurves() {
  const n = _lampOutRaw.length;
  const ts = linspace(0, 1, n);
  const outS = [], outW = [], inS = [], inW = [];
  for (let i = 0; i < n; i++) {
    const t = ts[i];
    const o = _lampOutRaw[i], inn = _lampInRaw[i];
    const cs = 0.5 * (o[0] + inn[0]);
    const cw = 0.5 * (o[1] + inn[1]);
    // Sleek ~17 mm DRL channel on nose blade, swelling cleanly to ~42 mm optical pod for 6 projectors
    const scale = lerp(0.54, 0.86, sstep5(0.66, 0.84, t));
    outS.push(cs + (o[0] - cs) * scale);
    outW.push(cw + (o[1] - cw) * scale);
    inS.push(cs + (inn[0] - cs) * scale);
    inW.push(cw + (inn[1] - cw) * scale);
  }
  const spOutS = new CubicSpline1D(ts, outS);
  const spOutW = new CubicSpline1D(ts, outW);
  const spInS = new CubicSpline1D(ts, inS);
  const spInW = new CubicSpline1D(ts, inW);

  const evalEdge = (t, isOut) => [
    isOut ? spOutS.eval(clamp(t, 0, 1)) : spInS.eval(clamp(t, 0, 1)),
    isOut ? spOutW.eval(clamp(t, 0, 1)) : spInW.eval(clamp(t, 0, 1)),
  ];

  const poly = [];
  const ns = 36;
  for (let i = 0; i <= ns; i++) poly.push(evalEdge(i / ns, true));
  for (let i = ns; i >= 0; i--) poly.push(evalEdge(i / ns, false));
  return { spOutS, spOutW, spInS, spInW, evalEdge, poly };
}

const _lamp = buildHeadlampCurves();

const _projectorCentres = [
  [-2.1479, 0.8327, 0.4811],
  [-2.1203, 0.8437, 0.4986],
  [-2.0967, 0.8539, 0.5170],
  [-2.0713, 0.8644, 0.5351],
  [-2.0476, 0.8746, 0.5530],
  [-2.0206, 0.8857, 0.5705],
];

// 3. Curved Front Fender Crown Relief Slot (005, 010, 011, 012)
const _crownSlotPts = [
  [-1.840, 0.892],
  [-1.700, 0.922],
  [-1.540, 0.920],
  [-1.370, 0.892],
  [-1.200, 0.852],
  [-1.045, 0.806],
];
const _crownSlotRadii = [0.0054, 0.0058, 0.0066, 0.0074, 0.0068, 0.0054];

function sdfCrownSlot(s, w) {
  let d = Infinity;
  for (let i = 0; i < _crownSlotPts.length - 1; i++) {
    const a = _crownSlotPts[i], b = _crownSlotPts[i + 1];
    const pax = s - a[0], pay = w - a[1], bax = b[0] - a[0], bay = b[1] - a[1];
    const h = clamp((pax * bax + pay * bay) / (bax * bax + bay * bay || 1), 0, 1);
    const r = lerp(_crownSlotRadii[i], _crownSlotRadii[i + 1], h);
    const segD = Math.hypot(pax - bax * h, pay - bay * h) - r;
    if (segD < d) d = segD;
  }
  return d;
}

// 4. Five Small Inboard Fender Micro-Louvres (cleanly outboard of suspension bay rolled lip!)
const _microLouvres = [
  { a: [-1.740, 0.620], b: [-1.662, 0.648], r: 0.0058 },
  { a: [-1.640, 0.628], b: [-1.592, 0.654], r: 0.0052 },
  { a: [-1.498, 0.635], b: [-1.452, 0.664], r: 0.0052 },
  { a: [-1.348, 0.642], b: [-1.308, 0.676], r: 0.0054 },
  { a: [-1.205, 0.654], b: [-1.186, 0.688], r: 0.0058 },
];

function sdfMicroLouvres(s, w) {
  let d = Infinity;
  for (let i = 0; i < _microLouvres.length; i++) {
    const L = _microLouvres[i];
    const dl = sdfCapsule(s, w, L.a[0], L.a[1], L.b[0], L.b[1], L.r);
    if (dl < d) d = dl;
  }
  return d;
}

function buildNonUniformGrid(segments) {
  const out = [];
  for (let k = 0; k < segments.length; k++) {
    const [a, b, n] = segments[k];
    const arr = linspace(a, b, n);
    for (let i = k === 0 ? 0 : 1; i < arr.length; i++) out.push(arr[i]);
  }
  return out;
}

// Deduplicate near-coincident marching-squares boundary steps before sweeping rolled flanges
// (prevents sub-millimetre kink folds on tight curved corners!).
function cleanTrimLoop(surf, loop, minDist = 0.0045, maxSClip = null) {
  const raw = loop.pts;
  const kept = [];
  let prevP = null;
  for (let i = 0; i < raw.length; i++) {
    const p = surf.frame(raw[i].u, raw[i].v).p;
    if (maxSClip !== null && p[0] > maxSClip) continue;
    if (!prevP || vLen(vSub(p, prevP)) >= minDist) {
      kept.push(raw[i]);
      prevP = p;
    }
  }
  if (loop.closed && kept.length >= 3) {
    const pFirst = surf.frame(kept[0].u, kept[0].v).p;
    const pLast = surf.frame(kept[kept.length - 1].u, kept[kept.length - 1].v).p;
    if (vLen(vSub(pFirst, pLast)) < minDist * 0.6) kept.pop();
  }
  return { closed: loop.closed && maxSClip === null, pts: kept };
}

function classifyLoop(surf, loop) {
  let sMin = Infinity, sMax = -Infinity, wMin = Infinity, wMax = -Infinity;
  let vMin = Infinity, vMax = -Infinity, sSum = 0, wSum = 0;
  for (const pt of loop.pts) {
    const p = surf.frame(pt.u, pt.v).p;
    sMin = Math.min(sMin, p[0]); sMax = Math.max(sMax, p[0]);
    wMin = Math.min(wMin, p[1]); wMax = Math.max(wMax, p[1]);
    vMin = Math.min(vMin, pt.v); vMax = Math.max(vMax, pt.v);
    sSum += p[0]; wSum += p[1];
  }
  const n = loop.pts.length || 1;
  return { sMin, sMax, wMin, wMax, vMin, vMax, sc: sSum / n, wc: wSum / n, n, closed: loop.closed };
}

// ---- Section 1: Master Painted Forebody + All Trimmed Openings & Rolled Flanges --------------------
function addMasterForebody(mesh) {
  const masterSurf = analyticSurface(evalMasterForebody, 2e-4, 2e-4);

  // Tuned ~9 mm Class-A grid (refined locally across headlamp, micro-louvres & crown relief slot)
  // Targets ~105k–115k total forebody triangles across both halves!
  const us = buildNonUniformGrid([
    [-2.567, -2.240, 38],
    [-2.240, -1.940, 38],
    [-1.940, -1.160, 84],
    [-1.160, -0.880, 28],
  ]);
  const vs = buildNonUniformGrid([
    [0.000, 0.250, 20],
    [0.250, 0.590, 24],
    [0.590, 0.740, 22],             // refined ~6 mm across 5 micro-louvres
    [0.740, 1.000, 28],             // refined across fender crown & relief slot
    [1.000, V_SHOULDER_END, 14],    // silky shoulder roll over wheel arch
    [V_SHOULDER_END, V_FLANK_MAX, 16],
  ]);

  const trimMaster = (s, v, p) => {
    const w = p[1], h = p[2];
    let d = Infinity;

    // 1. Continuous Nose Brow & Front Corner leading edge (ZERO discontinuity at v = 1.0!)
    if (s < -1.94) {
      const dFront = v <= 1.0
        ? (s - _sBrowOfW.eval(clamp(w, 0, 1.015)))
        : (s - sFrontFlank(v));
      if (dFront < d) d = dFront;
    }

    // 2. Carbon Windscreen / Cowl opening (exact 0.000 mm along greenhouseEdge(s))
    const dCowl = s <= -1.902
      ? (w + (-1.902 - s) * 0.55)
      : (w - greenhouseEdge(s).w);
    if (dCowl < d) d = dCowl;

    // 3. Front Suspension Bay opening
    if (v < 0.78 && s > -2.05 && s < -1.12) {
      const dBay = sdfPolygon(s, w, _suspBayPoly, 0);
      if (dBay < d) d = dBay;
    }

    // 4 & 5. Circular Front Wheel Arch + Swept-up Wheel-Exit Arch (with smooth 16 mm cusp fillet!)
    let dWheel = Infinity;
    if (w > 0.78 && v > 0.95 && s > -1.99 && s < -1.16) {
      dWheel = sdfCircle(s, h, PKG.archF.s, PKG.archF.h, PKG.archF.r);
    }
    if (s > -1.225 && v > 1.0) {
      const dExit = h - _hExitArch.eval(clamp(s, -1.225, FOREBODY_AFT_S));
      if (dWheel < Infinity) {
        // Smooth polynomial min rounds the sharp rear wheel-arch / wheel-exit cusp cleanly!
        const k = 0.024;
        const m = clamp(0.5 + 0.5 * (dExit - dWheel) / k, 0, 1);
        dWheel = lerp(dExit, dWheel, m) - k * m * (1 - m);
      } else {
        dWheel = dExit;
      }
    }
    if (dWheel < d) d = dWheel;

    // 6. Boomerang Headlamp Optical Pocket
    if (v <= 1.10 && s < -1.96 && s > -2.54 && w > 0.18) {
      const dLamp = sdfPolygon(s, w, _lamp.poly, 0);
      if (dLamp < d) d = dLamp;
    }

    // 7. Front Fender Crown Relief Slot (005, 010, 011, 012)
    if (v <= 1.05 && s > -1.88 && s < -1.00 && w > 0.76 && w < 0.97) {
      const dSlot = sdfCrownSlot(s, w);
      if (dSlot < d) d = dSlot;
    }

    // 8. Five Small Inboard Fender Micro-Louvres
    if (v <= 0.85 && s > -1.78 && s < -1.14 && w > 0.60 && w < 0.73) {
      const dLouvre = sdfMicroLouvres(s, w);
      if (dLouvre < d) d = dLouvre;
    }

    return d;
  };

  const paintAo = (_s, v, p) => {
    let a = 1.0;
    if (v > V_SHOULDER_END) a -= 0.11 * sstep(V_SHOULDER_END, V_FLANK_MAX, v);
    if (p[2] < 0.28) a -= 0.10 * sstep(0.28, 0.14, p[2]);
    return clamp(a, 0.74, 1.0);
  };

  const { loops } = emitSurface(mesh, masterSurf, us, vs, {
    trim: trimMaster,
    flip: false,
    zone: ZONE.PAINT,
    ao: paintAo,
    mirror: true,
  });

  // Sweep crisp G1 rolled flanges along each classified trim opening!
  for (const loop of loops) {
    const info = classifyLoop(masterSurf, loop);

    // A. Front Suspension Bay
    if (info.closed && info.sc > -1.85 && info.sc < -1.35 && info.wc > 0.30 && info.wc < 0.56 && (info.sMax - info.sMin) > 0.50) {
      const clean = cleanTrimLoop(masterSurf, loop, 0.012);
      emitTrimFlange(mesh, masterSurf, clean, {
        rollR: 0.013, depth: 0.052, rollSegs: 4, depthSegs: 2,
        zone: ZONE.PAINT, innerZone: ZONE.CARBON, aoStart: 1.0, aoEnd: 0.22, mirror: true,
      });
      continue;
    }

    // B. Boomerang Headlamp Optical Pocket
    if (info.closed && info.sMin < -2.35 && info.wMax > 0.82) {
      const clean = cleanTrimLoop(masterSurf, loop, 0.006);
      emitTrimFlange(mesh, masterSurf, clean, {
        rollR: 0.0020, depth: 0.014, rollSegs: 2, depthSegs: 2,
        zone: ZONE.PAINT, innerZone: ZONE.CARBON, aoStart: 0.96, aoEnd: 0.18, mirror: true,
      });
      continue;
    }

    // C. Front Fender Crown Relief Slot (12 mm depth stays cleanly ABOVE wheel arch liner!)
    if (info.closed && info.wc > 0.78 && info.wc < 0.96 && (info.sMax - info.sMin) > 0.50 && info.vMax < 1.08) {
      const clean = cleanTrimLoop(masterSurf, loop, 0.009);
      emitTrimFlange(mesh, masterSurf, clean, {
        rollR: 0.0020, depth: 0.012, rollSegs: 2, depthSegs: 1,
        zone: ZONE.PAINT, innerZone: ZONE.CARBON, aoStart: 0.96, aoEnd: 0.15, mirror: true,
      });
      continue;
    }

    // D. Five Small Inboard Fender Micro-Louvres
    if (info.closed && info.wc > 0.60 && info.wc < 0.72 && (info.sMax - info.sMin) < 0.16 && info.sMin > -1.78 && info.sMax < -1.14) {
      const clean = cleanTrimLoop(masterSurf, loop, 0.004);
      emitTrimFlange(mesh, masterSurf, clean, {
        rollR: 0.0018, depth: 0.012, rollSegs: 2, depthSegs: 1,
        zone: ZONE.PAINT, innerZone: ZONE.CARBON, aoStart: 0.96, aoEnd: 0.15, mirror: true,
      });
      continue;
    }

    // E. Circular Front Wheel Arch & Wheel-Exit Rear Arch (clip cleanly before aft corner so s <= -0.8800 strictly!)
    if (!info.closed && info.wMin > 0.84 && info.sMax > -1.96 && info.vMax > 1.02) {
      const reachesAft = info.sMax > -1.00;
      const clean = cleanTrimLoop(masterSurf, loop, 0.011, reachesAft ? -0.905 : null);
      if (clean.pts.length >= 3) {
        emitTrimFlange(mesh, masterSurf, clean, {
          rollR: 0.0045,
          depth: 0.025,
          rollSegs: 3, depthSegs: 2,
          zone: ZONE.PAINT, innerZone: ZONE.CARBON, aoStart: 0.98, aoEnd: 0.20, mirror: true,
        });
      }
    }
  }

  return masterSurf;
}

// ---- Section 2: Unified G1 Nose Brow Roll, Smooth Corner Cheek & Lower Bonnet Pressure Surface -----
// Single continuous C1/G1 swept surface from nose centre (w=0) seamlessly around the outer headlamp
// corner and down the front fender cheek to s = -1.935 -> ZERO corner pinch, ZERO V-notch, ZERO seams!
function addNoseChinAndLowerBonnet(mesh, masterSurf) {
  // Sample the exact continuous front leading edge of masterSurf from w = 0 around corner to s = -1.935
  const rawPts = [], rawNrm = [];
  const pushEdge = (s, v) => {
    const fr = masterSurf.frame(clamp(s, -2.567, FOREBODY_AFT_S), clamp(v, 0, V_FLANK_MAX));
    rawPts.push(fr.p);
    rawNrm.push(fr.n);
  };
  // Segment A: Horizontal nose brow w in [0, _wCornerAtV1]
  for (let i = 0; i <= 26; i++) {
    const w = (i / 26) * _wCornerAtV1;
    const s = _sBrowOfW.eval(w);
    pushEdge(s, w / _wDeck.eval(s));
  }
  // Segment B: C1 curved outer front corner cheek v in (1.0, V_FLANK_MAX]
  for (let i = 1; i <= 18; i++) {
    const v = lerp(1.0, V_FLANK_MAX, i / 18);
    pushEdge(sFrontFlank(v), v);
  }
  // Segment C: Lower front cheek bottom edge s in (_sFrontFlankEnd, -1.935]
  for (let i = 1; i <= 6; i++) {
    const s = lerp(_sFrontFlankEnd, -1.935, i / 6);
    pushEdge(s, V_FLANK_MAX);
  }

  // Arc-length reparameterize edge into t in [0, 1] for liquid-smooth C2 corner transition!
  const nRaw = rawPts.length;
  const arc = new Array(nRaw);
  arc[0] = 0;
  for (let i = 1; i < nRaw; i++) arc[i] = arc[i - 1] + vLen(vSub(rawPts[i], rawPts[i - 1]));
  const totalArc = arc[nRaw - 1] || 1;
  const tArc = arc.map((a) => a / totalArc);
  const tCorner = arc[26] / totalArc; // normalized arc position of the outer nose-brow corner

  const spPS = new CubicSpline1D(tArc, rawPts.map((p) => p[0]), 0.0, null);
  const spPW = new CubicSpline1D(tArc, rawPts.map((p) => p[1]));
  const spPH = new CubicSpline1D(tArc, rawPts.map((p) => p[2]), 0.0, null);
  const spNS = new CubicSpline1D(tArc, rawNrm.map((n) => n[0]), 0.0, null);
  const spNW = new CubicSpline1D(tArc, rawNrm.map((n) => n[1]), 0.0, null);
  const spNH = new CubicSpline1D(tArc, rawNrm.map((n) => n[2]), 0.0, null);

  // Smooth continuous inner intake-mouth / lower-bonnet trailing edge curve P_inner(t) (lower_bonnet_w_slices)
  const spInS = pchipPts([
    [0.00, -2.052], [0.22, -2.046], [0.42, -2.032], [tCorner, -1.996], [0.85, -1.964], [1.00, -1.935],
  ]);
  const spInW = pchipPts([
    [0.00, 0.000], [0.22, 0.310], [0.42, 0.590], [tCorner, 0.725], [0.85, 0.722], [1.00, 0.718],
  ]);
  const spInH = pchipPts([
    [0.00, 0.312], [0.22, 0.326], [0.42, 0.352], [tCorner, 0.366], [0.85, 0.370], [1.00, 0.372],
  ]);

  const evalNoseMouth = (t, q) => {
    const tc = clamp(t, 0, 1), qc = clamp(q, 0, 1);
    const p0 = [spPS.eval(tc), spPW.eval(tc), spPH.eval(tc)];
    const T = vNorm([spPS.deriv(tc), spPW.deriv(tc), spPH.deriv(tc)]);
    const nRawV = vNorm([spNS.eval(tc), spNW.eval(tc), spNH.eval(tc)]);
    // Orthogonalize N against edge tangent T so (T, B_out, N) is strictly orthonormal!
    const N = vNorm(vSub(nRawV, vScale(T, vDot(nRawV, T))));
    const Bout = vNorm(vCross(N, T)); // outward tangent off masterSurf edge!

    // Crisp 7.5 mm brow radius on nose, smoothly blossoming into lush 16 mm rounded fender cheek roll!
    const cornerBlend = sstep5(tCorner - 0.14, tCorner + 0.14, tc);
    const r = lerp(0.0072, 0.0165, cornerBlend);
    const aEnd = lerp(Math.PI * 0.76, Math.PI * 0.68, cornerBlend);
    const qRoll = 0.22;

    if (qc <= qRoll) {
      const a = (qc / qRoll) * aEnd;
      const sa = Math.sin(a), ca = Math.cos(a);
      return [
        p0[0] + Bout[0] * (r * sa) - N[0] * (r * (1 - ca)),
        p0[1] + Bout[1] * (r * sa) - N[1] * (r * (1 - ca)),
        p0[2] + Bout[2] * (r * sa) - N[2] * (r * (1 - ca)),
      ];
    }

    // Smooth G1 Cubic Bezier from lip roll exit into inner lower-bonnet / intake tunnel edge
    const u = (qc - qRoll) / (1 - qRoll);
    const saE = Math.sin(aEnd), caE = Math.cos(aEnd);
    const pStart = [
      p0[0] + Bout[0] * (r * saE) - N[0] * (r * (1 - caE)),
      p0[1] + Bout[1] * (r * saE) - N[1] * (r * (1 - caE)),
      p0[2] + Bout[2] * (r * saE) - N[2] * (r * (1 - caE)),
    ];
    // Unit exit tangent of circular roll at a = aEnd: Bout * cos(aEnd) - N * sin(aEnd)
    const tExit = vNorm([
      Bout[0] * caE - N[0] * saE,
      Bout[1] * caE - N[1] * saE,
      Bout[2] * caE - N[2] * saE,
    ]);
    const pEnd = [spInS.eval(tc), spInW.eval(tc), spInH.eval(tc)];
    const span = vLen(vSub(pEnd, pStart));
    const p1 = vAdd(pStart, vScale(tExit, span * 0.30));
    const p2 = vLerp(pStart, pEnd, 0.68);
    // Subtle aero pressure ceiling arch under central nose (001, 002)
    p2[2] += 0.012 * (1 - cornerBlend);

    const u1 = 1 - u;
    const b0 = u1 * u1 * u1, b1 = 3 * u1 * u1 * u, b2 = 3 * u1 * u * u, b3 = u * u * u;
    return [
      b0 * pStart[0] + b1 * p1[0] + b2 * p2[0] + b3 * pEnd[0],
      b0 * pStart[1] + b1 * p1[1] + b2 * p2[1] + b3 * pEnd[1],
      b0 * pStart[2] + b1 * p1[2] + b2 * p2[2] + b3 * pEnd[2],
    ];
  };

  const noseMouthSurf = analyticSurface(evalNoseMouth, 3e-4, 3e-4);
  const mouthTs = buildNonUniformGrid([
    [0.00, tCorner - 0.12, 34],
    [tCorner - 0.12, tCorner + 0.22, 30], // extra-dense smooth stations around outer nose-cheek corner!
    [tCorner + 0.22, 1.00, 18],
  ]);
  const mouthQs = buildNonUniformGrid([
    [0.00, 0.22, 8],
    [0.22, 1.00, 18],
  ]);

  emitSurface(mesh, noseMouthSurf, mouthTs, mouthQs, {
    flip: false,
    zone: (t, q) => {
      const paintEnd = lerp(0.32, 0.56, sstep5(tCorner - 0.12, tCorner + 0.15, t));
      return q < paintEnd ? ZONE.PAINT : ZONE.CARBON;
    },
    ao: (_t, q) => lerp(0.96, 0.34, sstep(0.14, 0.70, q)),
    mirror: true,
  });

  // 2B. Wheel-facing Rear Bulkhead of Front Cheek Pod at s = -1.935 (normal = +s aft toward tyre)
  // Bounded strictly between masterSurf outer flank and evalNoseMouth(1.0, q) inner wall -> zero protrusion!
  const cheekRearCap = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const s = -1.935;
    const pOut = evalMasterForebody(s, lerp(1.06, V_FLANK_MAX, uc));
    const pIn = evalNoseMouth(1.0, 1 - uc);
    return [s, lerp(pOut[1], pIn[1], vc), lerp(pOut[2], pIn[2], vc)];
  }, 5e-4, 5e-4);
  emitSurface(mesh, cheekRearCap, linspace(0, 0.94, 12), linspace(0, 1, 6), {
    flip: true,
    zone: ZONE.CARBON,
    ao: 0.24,
    mirror: true,
  });
}

// ---- Section 3: Boomerang Headlamp Optical Cassette, 6 Projectors & Continuous LED DRL -------------
// Designed specifically for Alpenglow's deferred G-buffer shader (ZONE.GLASS = mirror-black glossy
// smoked lens housing; ZONE.HEADLIGHT emissive DRL & 6 projectors + ZONE.METAL bezels sit cleanly
// proud of the glossy glass substrate so they blaze cleanly like 001, 002, 010!).
function addHeadlamps(mesh, masterSurf) {
  const surfFrameSW = (s, w) => {
    const sc = clamp(s, -2.567, FOREBODY_AFT_S);
    const wd = _wDeck.eval(sc);
    let v = w / wd;
    if (v > 1.0) {
      let lo = 1.0, hi = 1.18;
      for (let it = 0; it < 10; it++) {
        const vm = 0.5 * (lo + hi);
        if (evalMasterForebody(sc, vm)[1] < w) lo = vm; else hi = vm;
      }
      v = 0.5 * (lo + hi);
    }
    return masterSurf.frame(sc, clamp(v, 0, 1.18));
  };

  const lampFrame = (t, q) => {
    const tc = clamp(t, 0, 1), qc = clamp(q, 0, 1);
    const s = lerp(_lamp.spInS.eval(tc), _lamp.spOutS.eval(tc), qc);
    const w = lerp(_lamp.spInW.eval(tc), _lamp.spOutW.eval(tc), qc);
    return surfFrameSW(s, w);
  };

  // 3A. Glossy Smoked Mirror-Black Optical Lens Bed (ZONE.GLASS, recessed -4.5 mm inside trimmed pocket)
  const glassBedSurf = analyticSurface((t, q) => {
    const tc = clamp(t, 0, 1), qc = clamp(q, 0, 1);
    const fr = lampFrame(tc, qc);
    const depth = lerp(0.0042, 0.0065, sstep5(0.68, 0.86, tc));
    return vAdd(fr.p, vScale(fr.n, -depth));
  }, 5e-4, 5e-4);

  emitSurface(mesh, glassBedSurf, linspace(0.005, 0.995, 42), linspace(0, 1, 7), {
    flip: false,
    zone: ZONE.GLASS,
    ao: 0.92,
    mirror: true,
  });

  // 3B. Continuous Sculpted Glowing LED DRL Light Guide (ZONE.HEADLIGHT, proud of glass bed!)
  // Exposed upper half-cylinder: phi = 0 is top crest (+N), phi = +-PI/2 are lateral sides (+-lat).
  // Normal check: su = +tang, sv = +lat*cos(phi) - N*sin(phi) -> tang x sv = +N*cos + lat*sin (100% OUTWARD!)
  const drlSurf = analyticSurface((t, phi) => {
    const tc = clamp(t, 0, 1);
    const qCen = lerp(0.54, 0.84, sstep5(0.65, 0.85, tc));
    const fr = lampFrame(tc, qCen);
    const fr1 = lampFrame(clamp(tc + 0.004, 0, 1), qCen);
    const tang = vNorm(vSub(fr1.p, fr.p));
    const lat = vNorm(vCross(fr.n, tang));
    const env = sstep(0.015, 0.055, tc) * (1 - sstep(0.92, 0.975, tc));
    const rLat = 0.0038 * (0.35 + 0.65 * env);
    const rNorm = 0.0034 * (0.35 + 0.65 * env);
    const cen = vAdd(fr.p, vScale(fr.n, -0.0038));
    const c = Math.cos(phi), sn = Math.sin(phi);
    return vAdd(cen, vAdd(vScale(lat, rLat * sn), vScale(fr.n, rNorm * c)));
  }, 5e-4, 2e-3);

  emitSurface(mesh, drlSurf, linspace(0.015, 0.975, 48), linspace(-Math.PI * 0.52, Math.PI * 0.52, 6), {
    flip: false,
    zone: ZONE.HEADLIGHT,
    ao: 1.0,
    mirror: true,
  });

  // 3C. Six Crisp Sculpted LED Projector Optics (exact projectorCentres from forebody_spec.json)
  // Anodized metal cube bezels + brilliant superelliptic crystalline LED optics matching 010!
  for (let idx = 0; idx < _projectorCentres.length; idx++) {
    const pc = _projectorCentres[idx];
    const fr = surfFrameSW(pc[0], pc[1]);
    const N = fr.n;
    const T = vNorm(vSub([1, 0.35, 0.72], vScale(N, vDot([1, 0.35, 0.72], N))));
    const L = vNorm(vCross(N, T));
    const base = vAdd(fr.p, vScale(N, -0.0052));

    // Metallic dark anodized rectangular cube bezel shroud
    const shroudSurf = analyticSurface((u, phi) => {
      const uc = clamp(u, 0, 1);
      const c = Math.cos(phi), sn = Math.sin(phi);
      const sx = Math.sign(c) * Math.pow(Math.abs(c), 0.50);
      const sy = Math.sign(sn) * Math.pow(Math.abs(sn), 0.50);
      const rad = lerp(0.0092, 0.0076, uc);
      const dn = lerp(-0.0040, 0.0034, uc);
      return vAdd(base, vAdd(vScale(N, dn), vAdd(vScale(T, rad * 1.08 * sx), vScale(L, rad * 0.90 * sy))));
    }, 5e-4, 2e-3);

    emitSurface(mesh, shroudSurf, linspace(0, 1, 3), linspace(0, TAU, 14), {
      flip: true,
      zone: ZONE.METAL,
      ao: 0.78,
      mirror: true,
    });

    // Emissive superelliptic crystalline LED projector cube-dome (ZONE.HEADLIGHT)
    const domeSurf = analyticSurface((u, phi) => {
      const uc = clamp(u, 0.02, 1.0);
      const th = uc * Math.PI * 0.48;
      const r = 0.0068 * Math.sin(th);
      const dn = 0.0014 + 0.0038 * Math.cos(th);
      const c = Math.cos(phi), sn = Math.sin(phi);
      const sx = Math.sign(c) * Math.pow(Math.abs(c), 0.65);
      const sy = Math.sign(sn) * Math.pow(Math.abs(sn), 0.65);
      return vAdd(base, vAdd(vScale(N, dn), vAdd(vScale(T, r * 1.06 * sx), vScale(L, r * 0.90 * sy))));
    }, 5e-4, 2e-3);

    emitSurface(mesh, domeSurf, linspace(0.02, 1.0, 5), linspace(0, TAU, 14), {
      flip: false,
      zone: ZONE.HEADLIGHT,
      ao: 1.0,
      mirror: true,
    });
  }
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

// ---- Section 6: Front Monocoque Tub, Suspension Bay Floor/Bulkheads, Wheelhouse Liner & Backings ---
function addStructureAndLiners(mesh, masterSurf) {
  const sStructAft = FOREBODY_AFT_S - 0.002;

  // 6A. Front Monocoque Structural Nose Tub Side Wall & Capped Top Deck (ZONE.CARBON)
  // Side wall sits cleanly at SUSP_PTS.front inboard pickup plane (w = 0.18..0.21) and stays strictly
  // below greenhouseEdge(s).h - 0.045 so it never pokes through the windscreen/cowl!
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

  const tubSideSurf = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const s = lerp(-2.06, sStructAft, uc);
    const w = tubW.eval(s) + 0.008 * Math.sin(Math.PI * vc);
    const h = lerp(tubHBot.eval(s), tubHTop.eval(s), vc);
    return [s, w, h];
  }, 5e-4, 5e-4);

  emitSurface(mesh, tubSideSurf, linspace(0, 1, 20), linspace(0, 1, 8), {
    flip: true,
    zone: ZONE.CARBON,
    ao: (_u, v) => lerp(0.24, 0.50, v),
    mirror: true,
  });

  // Solid Carbon Monocoque Top Deck closing top of nose survival cell under the cowl/windscreen
  const tubTopSurf = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const s = lerp(-2.06, sStructAft, uc);
    const w = vc * tubW.eval(s);
    const h = tubHTop.eval(s) + 0.008 * (1 - vc * vc);
    return [s, w, h];
  }, 5e-4, 5e-4);
  emitSurface(mesh, tubTopSurf, linspace(0, 1, 16), linspace(0, 1, 6), {
    flip: false,
    zone: ZONE.CARBON,
    ao: 0.30,
    mirror: true,
  });

  // 6B. Front Monocoque Crash-Box Front Bulkhead (at s = -2.06, sealing nose underside to tub!)
  const frontBulkhead = analyticSurface((u, v) => [
    -2.06, clamp(u, 0, 1) * 0.175, lerp(0.155, 0.335, clamp(v, 0, 1)),
  ], 5e-4, 5e-4);

  emitSurface(mesh, frontBulkhead, linspace(0, 1, 5), linspace(0, 1, 5), {
    flip: true,
    zone: ZONE.CARBON,
    ao: 0.25,
    mirror: true,
  });

  // 6C. Solid 8 mm Thick Front Suspension Bay Carbon Floor / Forward Undertray (ZERO z-fighting!)
  const bayFloorSurf = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const s = lerp(-2.05, sStructAft, uc);
    const wMax = lerp(0.54, 0.61, sstep(-2.05, -1.60, s));
    const w = vc * wMax;
    const h = 0.112 + 0.044 * Math.pow(1 - sstep(-2.05, -1.86, s), 2) + 0.010 * vc * vc;
    return [s, w, h];
  }, 5e-4, 5e-4);

  emitThickSurface(mesh, bayFloorSurf, linspace(0, 1, 16), linspace(0, 1, 8), 0.008, {
    flip: false,
    zone: ZONE.CARBON,
    ao: 0.26,
    mirror: true,
    capV0: false,
    capU1: false,
  });

  // 6D. Rear Suspension Bay Bulkhead / Footwell Wall (at s = -1.14, cleanly under waist deck!)
  const rearBayWall = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const w = lerp(0.25, 0.60, uc);
    const hTop = Math.min(0.585, evalUpperDeckH(-1.14, w) - 0.025);
    const h = lerp(0.116, hTop, vc);
    const s = -1.14 - 0.020 * Math.sin(Math.PI * uc);
    return [s, w, h];
  }, 5e-4, 5e-4);
  emitSurface(mesh, rearBayWall, linspace(0, 1, 8), linspace(0, 1, 8), {
    flip: true,
    zone: ZONE.CARBON,
    ao: (_u, v) => lerp(0.20, 0.42, v),
    mirror: true,
  });

  // 6E. Front Wheelhouse Concentric Dark Carbon Arch Ceiling Liner
  // Spans w in [0.68, 0.996] and smoothly clamps strictly <= evalUpperDeckH(s, w) - 0.016
  // so it clears the 0.355 m front tyre by ~30 mm AND NEVER pokes through the inner fender slope!
  const wheelLinerSurf = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const th = lerp(0.10 * Math.PI, 1.02 * Math.PI, uc);
    const w = lerp(0.68, 0.996, vc);
    // Gently taper liner radius slightly inboard over the curved tyre shoulder (0.378 -> 0.388 m)
    const r = lerp(0.376, 0.388, sstep(0.0, 0.35, vc));
    const s = PKG.archF.s + r * Math.cos(th);
    const hArc = PKG.archF.h + r * Math.sin(th);
    const hCap = evalUpperDeckH(s, Math.min(w, _wDeck.eval(s))) - 0.016;
    const h = Math.min(hArc, hCap);
    return [s, w, h];
  }, 5e-4, 5e-4);
  emitSurface(mesh, wheelLinerSurf, linspace(0, 1, 24), linspace(0, 1, 7), {
    flip: false,
    zone: ZONE.CARBON,
    ao: 0.22,
    mirror: true,
  });

  // 6F. Rear Wheel-Exit Cavern Dark Carbon Inner Baffle Roof & Side Wall (003, 004, 011)
  const exitRoofSurf = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const s = lerp(-1.21, sStructAft, uc);
    const w = lerp(0.59, 0.935, vc);
    return [s, w, evalUpperDeckH(s, w) - 0.026];
  }, 5e-4, 5e-4);
  emitSurface(mesh, exitRoofSurf, linspace(0, 1, 12), linspace(0, 1, 7), {
    flip: true,
    zone: ZONE.CARBON,
    ao: 0.20,
    mirror: true,
  });

  const exitWallSurf = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const s = lerp(-1.21, sStructAft, uc);
    const w = lerp(0.59, 0.64, uc);
    const hTop = evalUpperDeckH(s, w) - 0.026;
    return [s, w, lerp(0.118, hTop, vc)];
  }, 5e-4, 5e-4);
  emitSurface(mesh, exitWallSurf, linspace(0, 1, 10), linspace(0, 1, 7), {
    flip: true,
    zone: ZONE.CARBON,
    ao: 0.24,
    mirror: true,
  });

  // 6G. Tight Recessed Dark Carbon Backing Channels directly beneath Crown Relief Slot & 5 Micro-Louvres
  const crownBackSurf = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const idxF = uc * (_crownSlotPts.length - 1);
    const i0 = clamp(Math.floor(idxF), 0, _crownSlotPts.length - 2);
    const f = idxF - i0;
    const s = lerp(_crownSlotPts[i0][0], _crownSlotPts[i0 + 1][0], f);
    const wCen = lerp(_crownSlotPts[i0][1], _crownSlotPts[i0 + 1][1], f);
    const w = wCen + (vc - 0.5) * 0.017;
    const wd = _wDeck.eval(s);
    const fr = masterSurf.frame(s, clamp(w / wd, 0, 1.03));
    return vAdd(fr.p, vScale(fr.n, -0.013));
  }, 5e-4, 5e-4);

  emitSurface(mesh, crownBackSurf, linspace(0.025, 0.975, 20), linspace(0, 1, 3), {
    flip: false,
    zone: ZONE.CARBON,
    ao: 0.14,
    mirror: true,
  });

  // Five individual tight recessed backing cups (each matches exact capsule contour -> zero poke-through!)
  for (let idx = 0; idx < _microLouvres.length; idx++) {
    const L = _microLouvres[idx];
    const ax = L.a[0], ay = L.a[1], bx = L.b[0], by = L.b[1];
    const dx = bx - ax, dy = by - ay;
    const len = Math.hypot(dx, dy) || 1;
    const ux = dx / len, uy = dy / len;
    const px = -uy, py = ux; // perpendicular in (s, w)
    const pad = L.r + 0.0025;
    const cupSurf = analyticSurface((u, v) => {
      const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
      const along = lerp(-pad * 0.85, len + pad * 0.85, uc);
      const across = (vc - 0.5) * (pad * 2.0);
      const s = ax + ux * along + px * across;
      const w = ay + uy * along + py * across;
      const wd = _wDeck.eval(clamp(s, -2.567, FOREBODY_AFT_S));
      const fr = masterSurf.frame(clamp(s, -2.567, FOREBODY_AFT_S), clamp(w / wd, 0, 1));
      return vAdd(fr.p, vScale(fr.n, -0.012));
    }, 5e-4, 5e-4);
    // su = +along (+s, +w), sv = +across (-w, +s) -> check: ux > 0, uy > 0, px = -uy < 0, py = ux > 0
    // su x sv in (s, w): ux*py - uy*px = ux^2 + uy^2 = +1 -> +h (UPWARD)! Exact!
    emitSurface(mesh, cupSurf, linspace(0, 1, 6), linspace(0, 1, 3), {
      flip: false,
      zone: ZONE.CARBON,
      ao: 0.12,
      mirror: true,
    });
  }
}

// ---- Master Public Builder -------------------------------------------------------------------------
function addForebody(mesh) {
  const masterSurf = addMasterForebody(mesh);
  addNoseChinAndLowerBonnet(mesh, masterSurf);
  addHeadlamps(mesh, masterSurf);
  addNoseKeel(mesh);
  addFrontWing(mesh);
  addStructureAndLiners(mesh, masterSurf);
}

export { addForebody };
