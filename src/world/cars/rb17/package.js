// The measurements of the RB17 that several files share, in metres and as [s, w, h]: s aft of the middle of the wheelbase, w to the right,
// h up. The wheelbase of 3.150 m sets the scale of everything.
import { clamp, cubicPts } from './cad.js';

const WHEELBASE = 3.150, TRACK = { front: 1.748, rear: 1.744 };     // the track at the height of the hubs
const NOSE = -2.630, TAIL = 2.500;                                  // foremost point of the front wing, rearmost of the car
const radians = degrees => degrees * Math.PI / 180;

const PKG = {
  wheelbase: WHEELBASE,
  sFront: -WHEELBASE / 2,
  sRear: WHEELBASE / 2,

  trackF: TRACK.front,
  trackR: TRACK.rear,
  halfTrackF: TRACK.front / 2,
  halfTrackR: TRACK.rear / 2,

  // Michelin 31/71-18 and 34/73-18: tread and unloaded diameter in cm, wheel in inches. The width of the front tyre is that of the 31/71-18
  // slick on a rim of 13 inches in Michelin's Circuit catalogue (2017, Touring / GT). The rear one is an estimate. The middles of the
  // outer flanges sit at |w| = 1.042 and 1.046 in 003, 004, 006 and 007. Negative camber brings the top of a tyre inboard.
  tyreF: {
    radius: 0.355,
    loadedH: 0.350,       // height of the axle at rest
    camber: radians(-2.5),
    sectionHalfW: 0.1735,
    rimFlangeR: 0.2515,
    rimHalfW: 0.164,
  },
  tyreR: {
    radius: 0.365,
    loadedH: 0.360,
    camber: radians(-1.5),
    sectionHalfW: 0.1875,
    rimFlangeR: 0.252,
    rimHalfW: 0.174,
  },

  brakeF: { outerR: 0.186, innerR: 0.114, thick: 0.034, wOffset: 0.046 },
  brakeR: { outerR: 0.174, innerR: 0.106, thick: 0.032, wOffset: 0.044 },

  // The whole car at rest, to the millimetre. `width` is over the cambered tyres, `bodyworkWidth` over the front wing.
  sFrontWingLE: NOSE,
  sTailEnd: TAIL,
  length: TAIL - NOSE,
  bodyworkWidth: 2.100,
  width: 2.134,
  height: 1.104,

  // Numbers of the moving parts (RIGGED PARTS in carslot.js). F and R are front and rear, L and R left and right.
  PART: {
    BODY: 0,
    REAR_FLAP: 1,
    STEER_WHEEL: 2,
    FRONT_FLAP: 3,
    UPRIGHT_FL: 4, UPRIGHT_FR: 5, UPRIGHT_RL: 6, UPRIGHT_RR: 7,
    SUSP_FL: 8, SUSP_FR: 9, SUSP_RL: 10, SUSP_RR: 11,          // the upper wishbones
    LOWER_FL: 12, LOWER_FR: 13,
    TRACK_ROD_FL: 14, TRACK_ROD_FR: 15,
    PUSH_ROD_FL: 16, PUSH_ROD_FR: 17,
    DOOR_L: 18, DOOR_R: 19, WIPER_ARM: 20, WIPER_BLADE: 21,
    LOWER_RL: 22, LOWER_RR: 23, PUSH_ROD_RL: 24, PUSH_ROD_RR: 25,
    TOE_RL: 26, TOE_RR: 27, SHAFT_RL: 28, SHAFT_RR: 29,
  },
};

// Where the carbon and glass above the shoulders meet the paint, from the round nose of the cowl at GH_S0 to the end of the engine cover
// at GH_S1: half width and height by station (005, 008, 013). Ahead of the windscreen it is the edge of the cowl's tongue, beside the
// glass the outside of the carbon strip, not the edge of the pane.
const GH_S0 = -1.9355, GH_S1 = 2.2320;
// The nose is square to the car, so the width goes by the square root of the distance from it.
const edgeWidth = cubicPts([
  [-1.9355, 0], [-1.9345, 0.0246], [-1.932, 0.0352], [-1.926, 0.0464], [-1.915, 0.0567], [-1.9, 0.0643],
  [-1.88, 0.07], [-1.85, 0.0751], [-1.8, 0.0834], [-1.75, 0.0916], [-1.7, 0.1], [-1.65, 0.1108], [-1.6, 0.1273],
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
const edgeHeight = cubicPts([
  [-1.9355, 0.5976], [-1.926, 0.599], [-1.9, 0.6032], [-1.85, 0.6116], [-1.8, 0.6195], [-1.75, 0.6269],
  [-1.7, 0.6342], [-1.65, 0.641], [-1.6, 0.6465], [-1.55, 0.6506], [-1.5, 0.6538], [-1.45, 0.6566], [-1.4, 0.6586],
  [-1.35, 0.6602], [-1.3, 0.6617], [-1.25, 0.6630], [-1.2, 0.6644], [-1.15, 0.6660], [-1.1, 0.6681], [-1.05, 0.6705],
  [-1.0, 0.6731], [-0.95, 0.6756], [-0.9, 0.6778], [-0.85, 0.6799], [-0.8, 0.6819], [-0.75, 0.6839], [-0.7, 0.6858],
  [-0.65, 0.6877], [-0.6, 0.6896], [-0.55, 0.6915], [-0.5, 0.6934], [-0.45, 0.6954], [-0.4, 0.6976], [-0.35, 0.7], [-0.3, 0.7024],
  [-0.25, 0.7047], [-0.16, 0.7087], [-0.07, 0.7129], [0.02, 0.7186], [0.11, 0.7281], [0.2, 0.7427], [0.26, 0.7549],
  [0.32, 0.7681], [0.38, 0.7818], [0.44, 0.7952], [0.5, 0.8073], [0.56, 0.8160], [0.61, 0.8201],
  // Beside the engine cover: solved from 003, 004, 005, 007, 008, 012 and 013 together.
  [0.65, 0.8213], [0.75, 0.8202], [0.85, 0.8117], [0.95, 0.7991], [1.05, 0.7854], [1.15, 0.7720], [1.25, 0.7582],
  [1.35, 0.7441], [1.45, 0.7293], [1.55, 0.7148], [1.65, 0.7006], [1.75, 0.6874], [1.85, 0.6749], [1.95, 0.6622],
  [2.0, 0.6561], [2.06, 0.6498], [2.09, 0.6456], [2.12, 0.6384], [2.155, 0.6258], [2.185, 0.6133],
  [2.2140, 0.6012], [2.2220, 0.5990], [2.2320, 0.5985],
]);

function greenhouseEdge(s) {
  const at = clamp(s, GH_S0, GH_S1);
  return { w: Math.max(0, edgeWidth.eval(Math.sqrt(at - GH_S0))), h: edgeHeight.eval(at) };
}

// Outer ball joints of the suspension links on the right. suspension.js draws the links up to them.
const SUSP_PTS = {
  front: {
    upperOut: [-1.515, 0.790, 0.525],
    lowerOut: [-1.600, 0.783, 0.280],
    pushOut: [-1.555, 0.780, 0.300],
    trackRodOut: [-1.670, 0.790, 0.472],
  },
  rear: {
    upperOut: [1.600, 0.740, 0.557],
    lowerOut: [1.570, 0.750, 0.245],
    // The push rod runs straight past the lower wishbone, through its fork, to the foot of the upright.
    pushOut: [1.595, 0.740, 0.190],
    toeLinkOut: [1.766, 0.755, 0.396],
  },
};

export { PKG, GH_S0, GH_S1, greenhouseEdge, SUSP_PTS };
