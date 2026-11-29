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
  // The outer sidewall sits a few millimetres inside the fender lip (photos 001, 003, 009, 010):
  trackF: 1.673,          // halfTrackF = 0.8365 -> outer sidewall 1.010 m, lip of the front arch 1.014 m
  trackR: 1.643,          // halfTrackR = 0.8215 -> outer sidewall 1.009 m, lip of the rear arch 1.020 m
  halfTrackF: 0.8365,
  halfTrackR: 0.8215,

  tyreF: {
    radius: 0.355,        // 710 mm OD
    loadedH: 0.352,       // static loaded axle height (3 mm contact deflection)
    treadHalfW: 0.1575,   // 315 mm tread width
    sectionHalfW: 0.1735, // 347 mm sidewall-to-sidewall
    rimBeadR: 0.2286,     // 18 inch = 457.2 mm bead seat
    rimFlangeR: 0.250,    // 500 mm external carbon rim flange OD
    rimHalfW: 0.165,      // 13.0 inch = 330 mm rim width
  },
  tyreR: {
    radius: 0.365,        // 730 mm OD
    loadedH: 0.362,       // static loaded axle height
    treadHalfW: 0.170,    // 340 mm tread width
    sectionHalfW: 0.1875, // 375 mm sidewall-to-sidewall
    rimBeadR: 0.2286,     // 18 inch bead seat
    rimFlangeR: 0.252,    // 504 mm external carbon rim flange OD
    rimHalfW: 0.178,      // 14.0 inch = 356 mm rim width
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
const GH_S0 = -1.918, COWL_NOSE_R = 0.046;
const _ghEdgeW = pchipPts([
  [-1.918, 0.0400],
  [-1.872, 0.0470],
  [-1.830, 0.0560],
  [-1.790, 0.0630],
  [-1.740, 0.0665],
  [-1.705, 0.0700],
  [-1.663, 0.0840],
  [-1.621, 0.1020],
  [-1.582, 0.1230],
  [-1.543, 0.1450],
  [-1.504, 0.1680],
  [-1.465, 0.1910],
  [-1.426, 0.2140],
  [-1.375, 0.246],
  [-1.180, 0.340],
  [-1.060, 0.390],
  [-0.830, 0.466],
  [-0.620, 0.514],
  [-0.453, 0.534],
  [-0.220, 0.538],
  [-0.076, 0.533],
  [ 0.025, 0.522],
  [ 0.254, 0.469],
  [ 0.475, 0.381],
  [ 0.583, 0.334],
  [ 0.712, 0.290],
  [ 0.870, 0.255],
  [ 0.950, 0.243],
  [ 1.177, 0.215],
  [ 1.572, 0.183],
  [ 1.924, 0.166],
  [ 2.190, 0.141],
]);

const _ghEdgeH = cubicPts([
  [GH_S0, 0.586],
  [-1.750, 0.609],
  [-1.560, 0.614],
  [-1.375, 0.615],
  [-1.180, 0.642],
  [-1.060, 0.668],
  [-0.830, 0.693],
  [-0.453, 0.708],
  [-0.076, 0.731],
  [ 0.254, 0.769],
  [ 0.583, 0.832],
  [ 0.870, 0.817],
  [ 1.177, 0.773],
  [ 1.572, 0.632],
  [ 1.924, 0.589],
  [ 2.190, 0.580],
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

function greenhouseEdgeW(sc) {
  const d = sc - GH_S0;
  const side = _ghEdgeW.eval(sc);
  if (d >= COWL_NOSE_R) return side;
  const u = 1 - Math.max(0, d) / COWL_NOSE_R;
  return side * Math.sqrt(Math.max(0, 1 - u * u));
}

// Forward of the sidepods the greenhouse stands on the top skin (skin.js); further aft on the hand-drawn rail.
function greenhouseEdge(s) {
  const sc = clamp(s, GH_S0, 2.190);
  const w = Math.max(0, greenhouseEdgeW(sc));
  const rail = _ghEdgeH.eval(sc);
  const k = sstep5(FOREBODY_AFT_S, DECK_AFT_S - 0.03, sc);
  return { w, h: k >= 1 ? rail : skinHeight(sc, w) * (1 - k) + rail * k };
}

// 2. Greenhouse centreline spine height h(s): windscreen -> roof crown -> engine coaming
const _ghSpineH = cubicPts([
  [GH_S0, 0.589],
  [-1.750, 0.614],
  [-1.520, 0.662],
  [-1.375, 0.714],
  [-1.180, 0.808],
  [-1.060, 0.865],
  [-0.830, 0.950],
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
  [ 2.190, 0.583],
]);

// The cowl tongue lies flush in the nose skin, so its centre line is the deck's; the canopy rises from it further aft.
function greenhouseSpineH(s) {
  const sc = clamp(s, GH_S0, 2.190);
  const rail = _ghSpineH.eval(sc);
  const k = sstep5(-1.76, -1.56, sc);
  return k >= 1 ? rail : skinHeight(sc, 0) * (1 - k) + rail * k;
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
    upperOut:    [-1.505, PKG.halfTrackF - 0.090, 0.535],
    lowerForeIn: [-1.88, 0.19, 0.25],
    lowerAftIn:  [-1.26, 0.21, 0.25],
    lowerOut:    [-1.58, PKG.halfTrackF - 0.070, 0.23],
    // Centre of the diagonal strut between the upper wishbone and track
    // rod in 001 and 002. Both ends disappear behind the deck or wheel liner.
    pushIn:      [-1.550, 0.218, 0.6006],
    pushOut:     [-1.812, PKG.halfTrackF - 0.100, 0.6105 - 0.55 * (PKG.halfTrackF - 0.300)],
    trackRodIn:  [-1.774, 0.21, 0.520],
    trackRodOut: [-1.683, PKG.halfTrackF - 0.090, 0.497],
  },
  rear: {
    upperForeIn: [1.144, 0.18, 0.552],
    upperAftIn:  [1.594, 0.18, 0.554],
    // The two formed branches merge inside the visible bay and continue
    // underneath the wheel-side return to the upper upright bearing.
    upperOut:    [1.557, 0.724, 0.521],
    lowerForeIn: [1.18, 0.20, 0.29],
    lowerAftIn:  [1.81, 0.20, 0.30],
    lowerOut:    [1.58, PKG.halfTrackR - 0.058, 0.24],
    pushIn:      [1.53, 0.22, 0.58],
    pushOut:     [1.57, PKG.halfTrackR - 0.088, 0.27],
    toeLinkIn:   [1.70, 0.21, 0.31],
    toeLinkOut:  [1.70, PKG.halfTrackR - 0.078, 0.27],
  },
};

export { SCALE_FROM_R57, PKG, GH_S0, upperDeckH, greenhouseEdge, greenhouseSpineH, FOREBODY_AFT_S, forebodyAftSection, rearCrest, rearArchPoint, frontArchRadius, frontArchPoint, SUSP_PTS };
