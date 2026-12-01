// Master vehicle package & shared boundary curves for the procedural Red Bull RB17.
// Locked to 3.150 m wheelbase (confirmed against Michelin 31/71-18 front & 34/73-18 rear slicks on studio plates).
// Car Frame: [s, w, h] in metres (s = aft from axle midpoint, w = right, h = up).
import { pchipPts, cubicPts, clamp, sstep5, RailLoft } from './cad.js';
import { FIT } from './fitdata.js';
import { skinHeight } from './skin.js';

const SCALE_FROM_R57 = 3.150 / 3.185;

// ---- Locked Master Dimensions (metres) -------------------------------------------------------------
const PKG = {
  wheelbase: 3.150,
  sFront: -1.575,
  sRear: 1.575,

  // True Michelin competition slick specs (designation = tread width / OD - rim inches):
  //   Front 31/71-18: 315 mm tread, 347 mm section width on 13.0 x 18 rim, 710 mm OD
  //   Rear  34/73-18: 340 mm tread, 375 mm section width on 14.0 x 18 rim, 730 mm OD
  // The sidewalls stand proud of the fenders: the rim flanges triangulate to w = 1.043 (front, 003) and 1.045 (rear,
  // 004, 006, 007), the bulge of the tyres to 1.068 (001) and 1.065 (005).
  trackF: 1.764,
  trackR: 1.744,
  halfTrackF: 0.882,
  halfTrackR: 0.872,

  tyreF: {
    radius: 0.355,        // 710 mm OD
    loadedH: 0.352,       // static loaded axle height (3 mm contact deflection)
    treadHalfW: 0.1575,   // 315 mm tread width
    sectionHalfW: 0.186,  // sidewall to sidewall
    rimBeadR: 0.2286,     // 18 inch = 457.2 mm bead seat
    rimFlangeR: 0.250,    // 500 mm external carbon rim flange OD
    rimHalfW: 0.161,
  },
  tyreR: {
    radius: 0.365,        // 730 mm OD
    loadedH: 0.362,       // static loaded axle height
    treadHalfW: 0.170,    // 340 mm tread width
    sectionHalfW: 0.1925, // sidewall to sidewall
    rimBeadR: 0.2286,     // 18 inch bead seat
    rimFlangeR: 0.252,    // 504 mm external carbon rim flange OD
    rimHalfW: 0.173,
  },

  // Wheelhouse arch openings (in Car Frame s, h)
  archF: { s: -1.575, h: 0.355, r: 0.376, rollR: 0.004 },
  archR: { s: 1.575, h: 0.364, r: 0.386, rollR: 0.004 },

  // Brake discs (carbon-carbon)
  brakeF: { outerR: 0.186, innerR: 0.114, thick: 0.034, wOffset: 0.046 },
  brakeR: { outerR: 0.174, innerR: 0.106, thick: 0.032, wOffset: 0.044 },

  // Overall envelope (metres)
  sNoseTip: -2.5486,
  sFrontWingLE: -2.595,
  sTailEnd: 2.438,
  length: 5.033,
  width: 2.040,
  height: 1.100,

  // Part IDs for Alpenglow active aero & rig channels (see src/world/carslot.js)
  PART: {
    BODY: 0,
    REAR_FLAP: 1,
    STEER_WHEEL: 2,
    FRONT_FLAP: 3,
    UPRIGHT_FL: 4, UPRIGHT_FR: 5, UPRIGHT_RL: 6, UPRIGHT_RR: 7,
    SUSP_FL: 8, SUSP_FR: 9, SUSP_RL: 10, SUSP_RR: 11,
  },
};

// ---- Shared Master Boundary Curves (0.000 mm seam guarantee across independent section modules) ----
const FOREBODY_AFT_S = -0.88;

// 1. Carbon greenhouse / roof hoop / engine coaming outer boundary: s in [GH_S0, +2.190] -> { w, h }
//    Shared by forebody (bonnet cowl), sidepod (door beltline), rear (haunch engine-cover split), and greenhouse!
//    Its front is the wiper housing (photo 005): a tongue of carbon with a half-round nose at s = -1.918,
//    46 mm wide a side there and widening to 64 mm before it flares into the windscreen's base.
// Read with the panels: the edge of the glass, the cowl tongue and the woven spine against the paint (005, 008, 013).
const GH_S0 = -1.9355, GH_S1 = 2.2320;
const _ghEdgeW = pchipPts([
  [-1.9355, 0], [-1.9345, 0.0246], [-1.932, 0.0352], [-1.926, 0.0464], [-1.915, 0.0567], [-1.9, 0.0643],
  [-1.88, 0.07], [-1.85, 0.0751], [-1.8, 0.0834], [-1.75, 0.0916], [-1.7, 0.1], [-1.65, 0.1108], [-1.6, 0.1273],
  [-1.55, 0.1508], [-1.5, 0.1795], [-1.45, 0.2086], [-1.4, 0.2335], [-1.35, 0.254], [-1.3, 0.2798], [-1.25, 0.3076],
  [-1.2, 0.3346], [-1.14, 0.3644], [-1.08, 0.3918], [-1.02, 0.4166], [-0.96, 0.4375], [-0.9, 0.4578], [-0.84, 0.4762],
  [-0.78, 0.4924], [-0.7, 0.5111], [-0.61, 0.5276], [-0.52, 0.5400], [-0.43, 0.5473], [-0.34, 0.5522],
  [-0.25, 0.5549], [-0.16, 0.5531], [-0.07, 0.5485], [0.02, 0.5397], [0.11, 0.5246], [0.2, 0.5038], [0.26, 0.4863],
  [0.32, 0.4656], [0.38, 0.4423], [0.44, 0.4169], [0.5, 0.3903], [0.56, 0.364], [0.62, 0.3392], [0.68, 0.3167],
  [0.74, 0.2975], [0.8, 0.2817], [0.86, 0.2692], [0.9, 0.2623], [1.02, 0.2456], [1.14, 0.2313], [1.26, 0.2188],
  [1.38, 0.208], [1.5, 0.1987], [1.62, 0.191], [1.74, 0.1845], [1.86, 0.179], [1.98, 0.1745], [2.1, 0.1721],
  [2.2155, 0.1699], [2.2320, 0.1696],
]);
const _ghEdgeH = pchipPts([
  [-1.9355, 0.5976], [-1.926, 0.599], [-1.9, 0.6032], [-1.85, 0.6116], [-1.8, 0.6195], [-1.75, 0.6269],
  [-1.7, 0.6342], [-1.65, 0.641], [-1.6, 0.6465], [-1.55, 0.6506], [-1.5, 0.6539], [-1.45, 0.6573], [-1.4, 0.6615],
  [-1.35, 0.6665], [-1.3, 0.6693], [-1.25, 0.6703], [-1.14, 0.6704], [-1.02, 0.6724], [-0.9, 0.6768], [-0.84, 0.6780],
  [-0.78, 0.6754], [-0.7, 0.6726], [-0.61, 0.6731], [-0.52, 0.6772], [-0.43, 0.6877], [-0.34, 0.6989],
  [-0.25, 0.7047], [-0.16, 0.7087], [-0.07, 0.7129], [0.02, 0.7186], [0.11, 0.7281], [0.2, 0.7427], [0.26, 0.7549],
  [0.32, 0.7681], [0.38, 0.7818], [0.44, 0.7952], [0.5, 0.8074], [0.56, 0.8167], [0.62, 0.822], [0.68, 0.8229],
  [0.74, 0.8199], [0.8, 0.814], [0.86, 0.8058], [0.9, 0.7994], [1.02, 0.7798], [1.14, 0.7635], [1.26, 0.7471],
  [1.38, 0.7307], [1.5, 0.7142], [1.62, 0.6984], [1.74, 0.6836], [1.86, 0.6685], [1.98, 0.6545], [2.1, 0.6430],
  [2.1700, 0.6240], [2.2155, 0.6066], [2.2320, 0.5985],
]);

// Upper skin of the forebody: a height field h(s, w) lofted through rails that follow the car's own lines, their
// heights fitted to lines and outlines measured in the photographs (tools/rb17/loft.py, fit_deck.py).
// The central panel's shut line was triangulated from 002 and 005 (tools/rb17/photo-curves.json, "shut"). The
// fitted rail under it ran up to 12 mm low between the nose and the bays, which rounded the flat-topped tongue
// into a hump; this is that difference along the rail.
const _shutLift = pchipPts([[-2.40, 0], [-2.33, 0], [-2.266, .004], [-2.175, .010], [-2.083, .012],
  [-1.992, .010], [-1.901, .005], [-1.811, .002], [-1.72, 0], [-1.50, 0]]);
const _deckLift = (s, r) => (r === 1 && s > -2.40 && s < -1.72 ? _shutLift.eval(s) : 0);
const _deckField = new RailLoft(FIT.loft, FIT.loft.cap, { shaped: true, lift: _deckLift });
const DECK_AFT_S = -0.62;   // the fitted field ends just aft of this; the hand-drawn rails take over behind it
function upperDeckH(s, w) {
  return _deckField.eval(s, w);
}

function greenhouseEdge(s) {
  const sc = clamp(s, GH_S0, GH_S1);
  return { w: Math.max(0, _ghEdgeW.eval(sc)), h: _ghEdgeH.eval(sc) };
}

// 2. Greenhouse centreline spine height h(s): windscreen -> roof crown -> engine coaming
const _ghSpineH = cubicPts([
  [GH_S0, 0.5978],
  [-1.850, 0.6130],
  [-1.750, 0.6295],
  [-1.650, 0.6455],
  [-1.560, 0.6625],
  [-1.470, 0.6945],
  [-1.375, 0.7340],
  [-1.300, 0.7678],
  [-1.180, 0.8230],
  [-1.060, 0.8720],
  [-0.830, 0.9527],
  [-0.600, 1.002],
  [-0.453, 1.013],
  [-0.220, 1.005],
  [-0.076, 0.991],
  [ 0.254, 0.958],
  [ 0.583, 0.932],
  [ 0.870, 0.899],
  [ 1.177, 0.828],
  [ 1.572, 0.663],
  [ 1.924, 0.592],
  [ GH_S1, 0.583],
]);

function greenhouseSpineH(s) {
  return _ghSpineH.eval(clamp(s, GH_S0, GH_S1));
}

// 3. Forebody-to-Sidepod join curve at s = -0.88 m (transverse section shared cleanly between forebody & sidepod)
//    Runs from greenhouseEdge(-0.88) = (w=0.452, h=0.689) across the waist deck out to the fender shoulder rail (w=0.955, h=0.640)
function forebodyAftSection(t) {
  // t in [0, 1]: 0 = greenhouse beltline, 1 = where the fender's outer roll begins
  const w0 = greenhouseEdge(FOREBODY_AFT_S).w, w1 = 0.930;
  const w = w0 + (w1 - w0) * t;
  return [FOREBODY_AFT_S, w, upperDeckH(FOREBODY_AFT_S, w)];
}

// 4. Sidepod-to-Rear Haunch rising crest rail (s in [0.35, 2.18]) — razor-crisp shoulder line!
//    Shared by sidepod upper return & rear haunch leading/outer edge.
const _rearCrestW = cubicPts([
  [0.35, 0.605],
  [0.52, 0.695],
  [0.72, 0.825],
  [0.92, 0.938],
  [1.15, 0.992],
  [1.40, 1.012],
  [1.65, 1.014],
  [1.90, 0.996],
  [2.10, 0.968],
  [2.19, 0.945],
]);
const _rearCrestH = cubicPts([
  [0.35, 0.602],
  [0.52, 0.618],
  [0.72, 0.648],
  [0.92, 0.688],
  [1.15, 0.728],
  [1.40, 0.768],
  [1.58, 0.782],
  [1.76, 0.768],
  [1.96, 0.722],
  [2.19, 0.642],
]);
function rearCrest(s) {
  const sc = clamp(s, 0.35, 2.19);
  return { w: _rearCrestW.eval(sc), h: _rearCrestH.eval(sc) };
}

// 5. Rear wheel opening contour in (s, h) — fixes R57's front-upper arc eccentricity!
//    angle theta in radians (0 = aft, PI/2 = top, PI = front): slightly broader forward upper arc matching studio 004.
function rearArchPoint(theta) {
  const c = Math.cos(theta), sn = Math.sin(theta);
  // Subtle +14 mm forward upper flare centered around theta = 135 deg (3*PI/4)
  const flare = 0.014 * Math.exp(-Math.pow((theta - 2.35) / 0.55, 2));
  const r = PKG.archR.r + flare;
  return [PKG.archR.s + r * c, PKG.archR.h + r * sn];
}

// Polar survey of the painted front arch in side view 004. The rear flank
// opens away from the tyre before it turns under the fender at the sill.
const frontOpeningRadius = cubicPts([[-4, .4068], [0, .4030], [8, .4005],
  [17, .3975], [29, .3945], [43, .3900], [54, .3864], [66, .3820],
  [78, .3790], [93, .3779], [112, .3784], [127, .3775], [143, .3760],
  [158, .3759], [170, .3747], [180, .3757]]);
function frontArchRadius(theta) {
  return frontOpeningRadius.eval(clamp(theta * 180 / Math.PI, -4, 180));
}
function frontArchPoint(theta) {
  const r = frontArchRadius(theta);
  return [PKG.archF.s + r * Math.cos(theta), PKG.archF.h + r * Math.sin(theta)];
}

// 6. Suspension pickup hardpoints (right side, Car Frame [s, w, h], scaled to 3.150 m)
const SUSP_PTS = {
  front: {
    // Visible axes of the upper wishbone and track rod from 005 and 001.
    // The mount centres under the skin are continuations of those axes.
    upperForeIn: [-1.819, 0.19, 0.577],
    upperAftIn:  [-1.273, 0.21, 0.575],
    upperOut: [-1.515, 0.790, 0.538],
    lowerForeIn: [-1.88, 0.19, 0.25],
    lowerAftIn:  [-1.26, 0.21, 0.25],
    lowerOut: [-1.600, 0.810, 0.280],
    // Centre of the diagonal strut between the upper wishbone and track
    // rod in 001 and 002. Both ends disappear behind the deck or wheel liner.
    pushIn:      [-1.550, 0.218, 0.6006],
    pushOut: [-1.555, 0.780, 0.300],
    trackRodIn:  [-1.774, 0.21, 0.520],
    trackRodOut: [-1.670, 0.790, 0.472],
  },
  rear: {
    upperForeIn: [1.144, 0.18, 0.552],
    upperAftIn:  [1.594, 0.18, 0.554],
    // The two formed branches merge inside the visible bay and continue
    // underneath the wheel-side return to the upper upright bearing.
    upperOut: [1.600, 0.740, 0.557],
    lowerForeIn: [1.18, 0.20, 0.29],
    lowerAftIn:  [1.81, 0.20, 0.30],
    lowerOut: [1.570, 0.750, 0.245],
    pushIn:      [1.53, 0.22, 0.58],
    pushOut: [1.565, 0.740, 0.270],
    toeLinkIn:   [1.70, 0.21, 0.31],
    toeLinkOut: [1.787, 0.755, 0.396],
  },
};

export { SCALE_FROM_R57, PKG, GH_S0, GH_S1, upperDeckH, greenhouseEdge, greenhouseSpineH, FOREBODY_AFT_S, forebodyAftSection, rearCrest, rearArchPoint, frontArchRadius, frontArchPoint, SUSP_PTS };
