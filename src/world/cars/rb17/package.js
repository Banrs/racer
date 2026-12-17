// Master vehicle package & shared boundary curves for the procedural Red Bull RB17.
// All measurements use the fixed 3.150 m wheelbase as the scale datum.
// Car Frame: [s, w, h] in metres (s = aft from axle midpoint, w = right, h = up).
import { cubicPts, clamp } from './cad.js';

// Dimensions in metres. Body openings come from panel trims. The arch
// datums below locate the inner wheel tubs, independent of those trims.
const PKG = {
  wheelbase: 3.150,
  sFront: -1.575,
  sRear: 1.575,

  // Michelin 31/71-18 and 34/73-18 (tread / unloaded diameter - bead seat in inches).
  // Section widths are estimates for this fitment. Front width follows the 31/71-18
  // slick on a 13-inch-wide rim in Michelin's Circuit catalogue (2017, Touring / GT).
  // The centres of the outer flanges sit at |w| ~1.042 / 1.046 in studio views 003, 004, 006 and 007.
  // Track is measured at hub height. Negative camber in radians brings the top of each tyre inboard.
  trackF: 1.756,
  trackR: 1.744,
  halfTrackF: 0.878,
  halfTrackR: 0.872,

  tyreF: {
    radius: 0.355,        // 710 mm OD
    loadedH: 0.350,       // axle height at static ride
    camber: -2.5 * Math.PI / 180,
    treadHalfW: 0.155,    // 310 mm nominal tread width
    sectionHalfW: 0.1735,
    rimBeadR: 0.2286,     // 18 inch = 457.2 mm bead seat
    rimFlangeR: 0.2515,
    rimHalfW: 0.164,
  },
  tyreR: {
    radius: 0.365,        // 730 mm OD
    loadedH: 0.360,
    camber: -1.5 * Math.PI / 180,
    treadHalfW: 0.170,    // 340 mm tread width
    sectionHalfW: 0.1875,
    rimBeadR: 0.2286,     // 18 inch bead seat
    rimFlangeR: 0.252,    // 504 mm external carbon rim flange OD
    rimHalfW: 0.174,
  },

  // Inner wheel tub datums (s, h)
  archF: { s: -1.575, h: 0.355, r: 0.376, rollR: 0.004 },
  archR: { s: 1.575, h: 0.364, r: 0.386, rollR: 0.004 },

  // Brake discs (carbon-carbon)
  brakeF: { outerR: 0.186, innerR: 0.114, thick: 0.034, wOffset: 0.046 },
  brakeR: { outerR: 0.174, innerR: 0.106, thick: 0.032, wOffset: 0.044 },

  // Model envelope in metres, rounded to the nearest millimetre at static ride.
  // Width includes the cambered slicks. The widest fixed part is the front wing.
  sNoseTip: -2.595,
  sFrontWingLE: -2.630,
  sTailEnd: 2.500,
  length: 5.130,
  bodyworkWidth: 2.100,
  width: 2.134,
  height: 1.104,

  // Part IDs for Alpenglow active aero & rig channels (see src/world/carslot.js)
  PART: {
    BODY: 0,
    REAR_FLAP: 1,
    STEER_WHEEL: 2,
    FRONT_FLAP: 3,
    UPRIGHT_FL: 4, UPRIGHT_FR: 5, UPRIGHT_RL: 6, UPRIGHT_RR: 7,
    SUSP_FL: 8, SUSP_FR: 9, SUSP_RL: 10, SUSP_RR: 11,
    LOWER_FL: 12, LOWER_FR: 13,
    TRACK_ROD_FL: 14, TRACK_ROD_FR: 15,
    PUSH_ROD_FL: 16, PUSH_ROD_FR: 17,
    DOOR_L: 18, DOOR_R: 19, WIPER_ARM: 20, WIPER_BLADE: 21,
    LOWER_RL: 22, LOWER_RR: 23, PUSH_ROD_RL: 24, PUSH_ROD_RR: 25,
    TOE_RL: 26, TOE_RR: 27, SHAFT_RL: 28, SHAFT_RR: 29,
  },
};

// Shared reference curves for the adjoining panels. Rolled edges and
// working clearances are applied on the final skins.
const FOREBODY_AFT_S = -0.88;

// Carbon greenhouse / roof hoop / engine coaming outer boundary: s in [GH_S0, +2.190] -> { w, h }
//    Shared by forebody (bonnet cowl), sidepod (door beltline), rear (haunch engine-cover split), and greenhouse!
//    Its front is the wiper housing (photo 005): a tongue of carbon with a half-round nose at s = -1.918,
//    46 mm wide a side there and widening to 64 mm before it flares into the windscreen's base.
// Read with the panels: the edge of the glass, the cowl tongue and the woven spine against the paint (005, 008, 013).
const GH_S0 = -1.9355, GH_S1 = 2.2320;
// The nose has a transverse tangent. Interpolate in the square root of the run from that point.
const _ghEdgeW = cubicPts([
  [-1.9355, 0], [-1.9345, 0.0246], [-1.932, 0.0352], [-1.926, 0.0464], [-1.915, 0.0567], [-1.9, 0.0643],
  [-1.88, 0.07], [-1.85, 0.0751], [-1.8, 0.0834], [-1.75, 0.0916], [-1.7, 0.1], [-1.65, 0.1108], [-1.6, 0.1273],
  // Outside of the carbon strip. The laminated screen edge is further inboard, particularly at the forward bonnet joint.
  [-1.55, 0.1508], [-1.5, 0.1805], [-1.45, 0.2124], [-1.4, 0.2442], [-1.35, 0.2737], [-1.3, 0.3010], [-1.25, 0.3259],
  [-1.2, 0.3486], [-1.15, 0.3695], [-1.1, 0.3889], [-1.05, 0.4070], [-1.0, 0.4240], [-0.95, 0.4402], [-0.9, 0.4558],
  [-0.85, 0.4707], [-0.8, 0.4848], [-0.75, 0.4977], [-0.7, 0.5092], [-0.65, 0.5192], [-0.6, 0.5277],
  [-0.55, 0.5347], [-0.5, 0.5405], [-0.45, 0.5451], [-0.4, 0.5488], [-0.35, 0.5516], [-0.3, 0.5536],
  [-0.25, 0.5549], [-0.16, 0.5531], [-0.07, 0.5485], [0.02, 0.5397], [0.11, 0.5246], [0.2, 0.5038], [0.26, 0.4863],
  [0.32, 0.4656], [0.38, 0.4423], [0.44, 0.4169], [0.5, 0.3903], [0.56, 0.364], [0.62, 0.3392], [0.68, 0.3167],
  [0.74, 0.2975], [0.8, 0.2817], [0.86, 0.2692], [0.9, 0.2623], [1.02, 0.2456], [1.14, 0.2313], [1.26, 0.2188],
  [1.38, 0.208], [1.5, 0.1987], [1.62, 0.191], [1.74, 0.1845], [1.86, 0.179], [1.98, 0.1745], [2.1, 0.1721],
  [2.2155, 0.1699], [2.2320, 0.1696],
].map(([s, w]) => [Math.sqrt(s - GH_S0), w]));
const _ghEdgeH = cubicPts([
  [-1.9355, 0.5976], [-1.926, 0.599], [-1.9, 0.6032], [-1.85, 0.6116], [-1.8, 0.6195], [-1.75, 0.6269],
  [-1.7, 0.6342], [-1.65, 0.641], [-1.6, 0.6465], [-1.55, 0.6506], [-1.5, 0.6538], [-1.45, 0.6566], [-1.4, 0.6586],
  [-1.35, 0.6602], [-1.3, 0.6617], [-1.25, 0.6630], [-1.2, 0.6644], [-1.15, 0.6660], [-1.1, 0.6681], [-1.05, 0.6705],
  [-1.0, 0.6731], [-0.95, 0.6756], [-0.9, 0.6778], [-0.85, 0.6799], [-0.8, 0.6819], [-0.75, 0.6839], [-0.7, 0.6858],
  [-0.65, 0.6877], [-0.6, 0.6896], [-0.55, 0.6915], [-0.5, 0.6934], [-0.45, 0.6954], [-0.4, 0.6976], [-0.35, 0.7], [-0.3, 0.7024],
  [-0.25, 0.7047], [-0.16, 0.7087], [-0.07, 0.7129], [0.02, 0.7186], [0.11, 0.7281], [0.2, 0.7427], [0.26, 0.7549],
  [0.32, 0.7681], [0.38, 0.7818], [0.44, 0.7952], [0.5, 0.8074], [0.56, 0.8167], [0.62, 0.822], [0.68, 0.8229],
  [0.74, 0.8199], [0.8, 0.814], [0.86, 0.8058], [0.9, 0.7994], [1.02, 0.7798], [1.14, 0.7635], [1.26, 0.7471],
  [1.38, 0.7307], [1.5, 0.7142], [1.62, 0.6984], [1.74, 0.6836], [1.86, 0.6685], [1.92, 0.6605], [1.98, 0.6545],
  [2.02, 0.6525], [2.06, 0.6499], [2.09, 0.6456], [2.12, 0.6384], [2.155, 0.6258], [2.185, 0.6133],
  [2.2140, 0.6012], [2.2220, 0.5990], [2.2320, 0.5985],
]);

function greenhouseEdge(s) {
  const sc = clamp(s, GH_S0, GH_S1);
  return { w: Math.max(0, _ghEdgeW.eval(Math.sqrt(sc - GH_S0))), h: _ghEdgeH.eval(sc) };
}

// Greenhouse centreline spine height h(s): windscreen -> roof crown -> engine coaming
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

// Suspension pickup hardpoints (right side, Car Frame [s, w, h], scaled to 3.150 m)
const SUSP_PTS = {
  front: {
    // Visible axes of the upper wishbone and track rod from 005 and 001.
    // The mount centres under the skin are continuations of those axes.
    upperForeIn: [-1.819, 0.19, 0.577],
    upperAftIn:  [-1.273, 0.21, 0.575],
    upperOut: [-1.515, 0.790, 0.525],
    lowerForeIn: [-1.88, 0.19, 0.25],
    lowerAftIn:  [-1.26, 0.21, 0.25],
    lowerOut: [-1.600, 0.783, 0.280],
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
    pushOut: [1.506, 0.740, 0.272],
    toeLinkIn:   [1.70, 0.21, 0.31],
    toeLinkOut: [1.766, 0.755, 0.396],
  },
};

export { PKG, GH_S0, GH_S1, greenhouseEdge, greenhouseSpineH, FOREBODY_AFT_S, SUSP_PTS };
