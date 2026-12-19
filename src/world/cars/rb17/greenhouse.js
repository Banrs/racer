// Procedural Greenhouse, Carbon Roof Hoop & Engine Coaming, Dorsal Roof Scoop,
// Shark Fin, Split-Oval Titanium Exhaust, Swan-Neck Mirrors, Centre Wiper, Fuel Filler,
// and Door Handle Recesses for the Red Bull RB17 (3.150 m wheelbase).
// Authoring Car Frame: [s, w, h] in metres (s = aft from axle midpoint, w = right, h = up).
import { RUBBER_HEEL, RUBBER_TIP } from './wiper.js';
import { shoulder, onShoulder, pastShoulder, beltWidth } from './shoulder.js';
import { ZONE } from '../../carslot.js';
import { TAU, clamp, lerp, sstep, sstep5, vAdd, vSub, vScale, vDot, vCross, vLen, vNorm, vLerp, linspace, pchipPts, cubicPts, CubicSpline1D, analyticSurface, sdfPolygon, emitSweep, emitRows, emitSurface, emitTrimFlange, chordLengths } from './cad.js';
import { addDoorJournals, doorPair, hingeOutline, heelEnd } from './doors.js';
import { loft, rounded } from './cabinForms.js';
import { emitSkin } from './panels.js';
import { PKG, GH_S0, GH_S1, greenhouseEdge, greenhouseSpineH } from './package.js';
import { panelFrame, panelHeight, topFrame } from './body.js';
import { addSpine, INLET, inletAt, ductStations, coverHeight, creaseEdge, sdfGill, sdfPipe } from './spine.js';

// ---- Utility: merge piecewise-dense sorted 1D sample grids -----------------------------------------
function gridRanges(segs) {
  const out = [];
  for (let k = 0; k < segs.length; k++) {
    const [a, b, n] = segs[k];
    const start = k === 0 ? 0 : 1;
    for (let i = start; i < n; i++) out.push(a + (b - a) * (i / (n - 1)));
  }
  return out;
}

function emitSmoothTube(mesh, spine, section, opts) {
  emitSweep(mesh, spine, section, { tapered: true, ...opts });
}

// One mould for the screen, the woven roof and the door windows. The arc of a section closes
// into the painted shoulder. Lower down the glass turns out into the seal. Above the hinges
// the crown becomes two shoulders feeding a shallow channel under the roof intake.
//
// Longitudinal stations and transverse height controls in mm, from the centre to the sill.
// Fair cubic rails through these stations carry a quartic B-spline section. The crown has
// two equal controls for a level tangent. Its last control comes from the shared paint joint.
// The section constraints include the screen fasteners (002/005/012), the door and intake
// joints (004/005), and the tangent lines seen looking across the car from 001, 006 and 007.
const ROOF_SECTIONS = [
  [-1745.0, 630.47, 630.43, 630.25, 629.84, 629.28, 628.65, 628.15, 627.8],
  [-1665.0, 642.7, 642.67, 642.51, 641.97, 641.27, 640.47, 639.78, 639.28],
  [-1610.0, 650.24, 650.23, 649.94, 648.87, 647.87, 647.04, 646.42, 645.83],
  [-1568.0, 658.69, 658.54, 657.59, 654.93, 652.58, 650.93, 650.37, 649.67],
  [-1505.0, 678.44, 677.81, 675.32, 669.28, 662.54, 657.03, 655.32, 654.14],
  [-1400.0, 723.6, 722.38, 717.87, 707.04, 688.89, 670.28, 663.02, 659.9],
  [-1270.0, 780.39, 779.14, 774.2, 758.28, 724.79, 686.91, 670.07, 664.39],
  [-1120.0, 841.64, 840.18, 834.68, 811.58, 762.16, 705.36, 677.74, 669.67],
  [-965.0, 899.62, 897.39, 890.44, 860.27, 798.09, 726.56, 688.51, 677.85],
  [-815.0, 947.3, 944.15, 936.64, 901.84, 830.7, 746.89, 699.02, 685.25],
  [-670.0, 983.18, 980.59, 973.32, 936.55, 859.08, 764.86, 709.9, 692.4],
  [-540.0, 1004.29, 1002.75, 996.07, 962.07, 883.51, 783.47, 721.65, 699.44],
  [-415.0, 1010.33, 1010.17, 1005.69, 975.84, 903.1, 802.08, 734.44, 707.09],
  [-290.0, 1002.25, 1005.77, 1008.64, 980.84, 916.37, 819.13, 747.85, 715.68],
  [-170.0, 986.17, 993.39, 1007.12, 976.92, 918.89, 829.22, 758.36, 723.09],
  [-60.0, 967.62, 977.61, 998.88, 966.88, 914.0, 832.68, 765.67, 729.34],
  [35.0, 952.94, 962.52, 984.35, 954.33, 905.62, 832.5, 771.18, 735.8],
  [130.0, 944.00, 949.52, 964.86, 941.53, 896.24, 832.49, 778.62, 745.96],
  [230.0, 938.00, 938.78, 946.29, 931.66, 889.71, 836.15, 791.15, 762.25],
  [345.0, 929.0, 927.8, 931.6, 924.52, 888.59, 846.2, 809.68, 785.65],
  [470.0, 913.84, 912.99, 915.17, 913.02, 890.96, 861.33, 832.15, 811.47],
];
const roofRails = Array.from({ length: 8 }, (_, i) => cubicPts(ROOF_SECTIONS.map(row => [row[0] / 1000, row[i + 1] / 1000])));
const roofKnots = [0, 0, 0, 0, 0, .20, .40, .58, .75, .885, 1, 1, 1, 1, 1];

function roofHeight(s, v, edgeH) {
  if (v <= 0) return roofRails[0].eval(s);
  if (v >= 1) return edgeH;
  // de Boor's algorithm over the five active controls.
  const t = roofKnots;
  let span = 4;
  while (v >= t[span + 1]) span++;
  const h = [];
  for (let i = span - 4; i <= span; i++) h.push(i === 9 ? edgeH : roofRails[Math.max(0, i - 1)].eval(s));
  for (let r = 1; r <= 4; r++) {
    for (let j = 4; j >= r; j--) {
      const i = span - 4 + j;
      h[j] = lerp(h[j - 1], h[j], (v - t[i]) / (t[i + 5 - r] - t[i]));
    }
  }
  return h[4];
}

// More samples per mm of width round the steep shoulders of the glass. Aft of the intake,
// the middle of the parameter follows the foot of the duct and the edge of the tail channel.
const breadth = [
  [-1.9355, 0, 0], [-1.78, 0, 0], [-1.62, .015, -.003], [-1.495, .044, -.009],
  [-1.35, .075, -.017], [-1.18, .095, -.022], [-1.015, .108, -.023], [-.84, .119, -.024],
  [-.65, .127, -.026], [-.5, .128, -.026], [-.35, .122, -.025], [-.17, .108, -.023],
  [0, .09, -.019], [.17, .073, -.014], [.34, .054, -.01], [.5, .04, -.008],
];
const firstHarmonic = cubicPts(breadth.map(([s, a]) => [s, a]));
const secondHarmonic = cubicPts(breadth.map(([s, , b]) => [s, b]));
const deckCrease = 44 / 72;
const cabinCourses = linspace(0, 1, 59);
const cabinCrease = cabinCourses[22];
const throughFoot = (v, foot) => v <= cabinCrease
  ? foot * (v / cabinCrease) : lerp(foot, 1, (v - cabinCrease) / (1 - cabinCrease));
const deckCourses = cabinCourses.map(v => throughFoot(v, deckCrease));

function widthAt(s, v, edge = greenhouseEdge(s)) {
  const cover = sstep5(.445, .64, s);
  const roof = cover === 1 ? 0 : edge.w * (v + firstHarmonic.eval(s) * Math.sin(Math.PI * v) + secondHarmonic.eval(s) * Math.sin(TAU * v));
  if (cover === 0) return roof;
  // Keep one longitudinal row on the shoulder all the way down the deck,
  // with the same section on the first row of the tail lip.
  const crease = creaseEdge(s), join = deckCrease;
  return lerp(roof, v <= join ? crease * (v / join) : lerp(crease, edge.w, (v - join) / (1 - join)), cover);
}

function ghPoint(s, v) {
  s = clamp(s, GH_S0, GH_S1);
  v = clamp(v, 0, 1);
  const edge = greenhouseEdge(s), w = widthAt(s, v, edge);
  if (onShoulder(s)) return shoulder(s, w / edge.w);
  if (pastShoulder(s)) return [s, w, coverHeight(s, w, edge)];
  // The rounded cowl follows the bonnet, with a raised lip sheltering the wiper spindle.
  let h;
  if (s < -1.675) {
    const toe = sstep5(GH_S0, -1.83, s), crown = Math.max(0, greenhouseSpineH(s) - edge.h);
    h = edge.h + crown * toe * (1 - v * v);
    if (s > -1.745) h = lerp(h, roofHeight(s, v, edge.h), sstep5(-1.745, -1.675, s));
  } else {
    h = roofHeight(s, v, edge.h);
  }
  if (s > -1.91 && s < -1.565) {
    const lip = sstep5(-1.91, -1.656, s) * (1 - sstep5(-1.646, -1.565, s));
    h += .0122 * lip * Math.max(0, 1 - (w / Math.min(.105, edge.w)) ** 2) ** 3;
  }
  return [s, w, h];
}

// Analytical surface frame on master envelope with exact symmetry at v = 0 and pole-safe nose at s = GH_S0.
const GH_SURF = {
  frame(s, v) {
    const sc = clamp(s, GH_S0, GH_S1);
    const vc = clamp(v, 0, 1);
    const p = ghPoint(sc, vc);
    const ds = 2e-4, dv = 2e-4;
    const s0 = Math.max(GH_S0, sc - ds), s1 = Math.min(GH_S1, sc + ds);
    const pS0 = ghPoint(s0, vc), pS1 = ghPoint(s1, vc);
    const invS = 1 / (s1 - s0);
    const su = [(pS1[0] - pS0[0]) * invS, (pS1[1] - pS0[1]) * invS, (pS1[2] - pS0[2]) * invS];

    // Exact centreline symmetry normal (nw = 0) at v = 0 or forward tip pole s = GH_S0
    if (vc < 1e-4 || greenhouseEdge(sc).w < 1e-3) {
      const sv = [0, 1, 0];
      const n = vNorm([-su[2], 0, 1]);
      return { p, su, sv, n };
    }
    const atFoot = sc >= .64 && sc <= legStart && Math.abs(vc - deckCrease) < 1e-8;
    const v0 = atFoot ? vc : Math.max(0, vc - dv), v1 = Math.min(1, vc + dv);
    const pV0 = ghPoint(sc, v0), pV1 = ghPoint(sc, v1);
    const invV = 1 / (v1 - v0);
    const sv = [(pV1[0] - pV0[0]) * invV, (pV1[1] - pV0[1]) * invV, (pV1[2] - pV0[2]) * invV];
    const cr = vCross(su, sv);
    const n = vLen(cr) > 1e-10 ? vNorm(cr) : vNorm([-su[2], 0, 1]);
    return { p, su, sv, n };
  },
};

// Offset surface shifted by `off` metres along the analytical outward normal of GH_SURF
function makeOffsetGhSurf(off) {
  return {
    frame(s, v) {
      const fr = GH_SURF.frame(s, v);
      return {
        p: [fr.p[0] + fr.n[0] * off, fr.p[1] + fr.n[1] * off, fr.p[2] + fr.n[2] * off],
        su: fr.su,
        sv: fr.sv,
        n: fr.n,
      };
    },
  };
}

// Invert w(s, v) = wTarget on GH_SURF (width increases monotonically across the section)
function ghEvalAtSW(s, wTarget) {
  const sc = clamp(s, GH_S0, GH_S1);
  const ge = greenhouseEdge(sc);
  const wa = Math.abs(wTarget);
  if (ge.w < 1e-5 || wa <= 0) {
    const fr = GH_SURF.frame(sc, 0);
    return { v: 0, h: fr.p[2], n: fr.n, p: fr.p };
  }
  // Invert the plan curve before evaluating the crown.
  const width = onShoulder(sc) ? beltWidth(sc) : ge.w;
  if (wa >= width) {
    const fr = GH_SURF.frame(sc, 1);
    return { v: 1, h: fr.p[2], n: fr.n, p: fr.p };
  }
  const x = wa * ge.w / width;
  let lo = 0, hi = 1;
  for (let it = 0; it < 29; it++) {
    const mid = 0.5 * (lo + hi);
    if (widthAt(sc, mid, ge) < x) lo = mid; else hi = mid;
  }
  const v = 0.5 * (lo + hi);
  const fr = GH_SURF.frame(sc, v);
  return { v, h: fr.p[2], n: fr.n, p: fr.p };
}

// ---- Outlines on the canopy -----------------------------------------------------------------------
// 004, 005 and 012 give the same joints from the side, above and ahead.
// One transverse unit corresponds to about 630 mm over the doors.
const V_SCALE = 0.63;
const toSV = (pts) => pts.map(([s, v]) => [s, v * V_SCALE]);

// A smooth line through the points, sampled every `step` metres.
function through(points, step = .008) {
  const q = toSV(points).map((p, i, all) => (i === 0 || i === all.length - 1 ? p : [0, 1].map(k => .25 * all[i - 1][k] + .5 * p[k] + .25 * all[i + 1][k])));
  const t = chordLengths(q);
  const x = cubicPts(t.map((k, i) => [k, q[i][0]])), y = cubicPts(t.map((k, i) => [k, q[i][1]]));
  return linspace(0, t.at(-1), Math.max(2, Math.ceil(t.at(-1) / step))).map(k => [x.eval(k), y.eval(k)]);
}

// 1. The door's shut line, up the screen pillar, over the roof and down to the sill.
const DOOR_PILLAR = [[-.7671, 1], [-.7655, .9800], [-.7628, .9608], [-.7590, .9360], [-.7520, .9033], [-.7425, .8632], [-.7310, .8240], [-.7150, .7805], [-.6970, .7383],
  [-.6820, .7008], [-.6665, .6579], [-.6520, .6233], [-.6395, .5929], [-.6305, .5689], [-.6190, .5397], [-.6050, .5031], [-.5950, .4699], [-.5875, .4446]];
const DOOR_ROOF = [[-.5875, .4446], [-.5790, .4152], [-.5720, .3866], [-.5650, .3590], [-.5570, .3314], [-.5460, .2973], [-.5335, .2542], [-.5195, .2138],
  [-.5000, .1765], [-.4755, .1458], [-.4490, .1302], [-.4230, .1225], [-.3700, .1205], [-.2870, .1205], [-.2050, .1225], [-.1640, .1285],
  [-.1230, .1395], [-.0900, .156], [-.0565, .177], [-.0280, .196], [-.0059, .214], [.0090, .231], [.0210, .252], [.0300, .275],
  [.0365, .300], [.0410, .324], [.0437, .350], [.0450, .390], [.0453, .430], [.0454, .6025], [.0461, .720], [.0468, .850], [.0475, .975], [.0476, 1]];
const _pillar = through(DOOR_PILLAR), _doorTop = through(DOOR_ROOF);
const _doorPath = [..._pillar, ..._doorTop.slice(1)];
const _doorPanelPoly = [[-.768, 1.25 * V_SCALE], ..._doorPath, [.048, 1.25 * V_SCALE]];
const sdfDoorPanel = (s, v) => sdfPolygon(s, v * V_SCALE, _doorPanelPoly);
const SHUT = .00165, EDGE_R = .0010;                   // half the open gap, and the radius of its carbon edges

// 2. The panes. The screen runs under the woven roof's forward edge and back to the shut line, and the side window starts there.
// There is no pillar between them on the outside: it stands behind the black border of the glass.
const paneBow = (rows, samples) => {
  const curve = pchipPts(rows);
  return linspace(rows[0][0], rows.at(-1)[0], samples).map(v => [curve.eval(v), v]);
};
const FRONT_BOW = [[0, -1.570], [.19, -1.5685], [.40, -1.5617], [.555, -1.5535], [.64, -1.5435], [.72, -1.5280],
  [.79, -1.505], [.855, -1.477], [.895, -1.449], [.915, -1.419], [.925, -1.378]];
const ROOF_BOW = [[-.5875, .4446], [-.604, .4338], [-.6225, .4207], [-.652, .3973], [-.679, .3695], [-.703, .3356], [-.7255, .3013], [-.742, .2628],
  [-.755, .2283], [-.7665, .1876], [-.7765, .1387], [-.7835, .0816], [-.788, .0408], [-.790, 0]];
const mirrored = half => [...half, ...half.slice(1, -1).reverse().map(([s, y]) => [s, -y])];
// Keep the carbon strip below the panes about 12 mm wide on the actual curved section.
// The distance represented by a unit of v changes substantially from cowl to door.
const sideOfScreen = through([[-1.378, .925], [-1.28, .934], [-1.16, .941], [-1.05, .945], [-.95, .949], [-.86, .953],
  [-.801, .9575], [-.765, .9615]]);
const _wsPoly = mirrored([...toSV(paneBow(FRONT_BOW, 55)), ...sideOfScreen.slice(1),
  ..._pillar.filter(([, y]) => y < .957 * V_SCALE), ...through(ROOF_BOW).slice(1)]);
const SEAT = .0008; // gap around a pane
const sdfWindscreen = (s, v) => sdfPolygon(s, v * V_SCALE, _wsPoly);
const windscreenTrim = (s, v) => sdfWindscreen(s, v) + SEAT;

const ROOF_SIDE = [[-.5875, .4446], [-.561, .4638], [-.538, .4782], [-.500, .5000], [-.458, .5208], [-.412, .5425], [-.370, .557], [-.329, .573],
  [-.288, .585], [-.247, .5945], [-.212, .6055], [-.185, .6215], [-.156, .650], [-.135, .673], [-.110, .706], [-.0815, .753], [-.0585, .802],
  [-.020, .882], [.010, .938], [.026, .965], [.031, .976], [.032, .9825]];
const _sideGlassPoly = [...through(ROOF_SIDE), ...through([[.032, .9825], [-.08, .982], [-.2, .9808], [-.32, .9784],
  [-.45, .9740], [-.55, .970], [-.655, .9655], [-.765, .9615]]).slice(1),
  ..._pillar.filter(([, y]) => y < .957 * V_SCALE).slice(0, -1)];
const sdfSideGlass = (s, v) => sdfPolygon(s, v * V_SCALE, _sideGlassPoly);

// The clear part of each pane inside its black border.
const _clearFront = mirrored([...toSV(paneBow(FRONT_BOW.map(([v, s]) => [v * .948, s + .035 + .027 * v * v]), 30)), ...toSV([[-1.26, .893], [-1.10, .903], [-.96, .9098]]),
  ...through([[-.905, .8983], [-.877, .8838], [-.839, .8598], [-.808, .8269], [-.775, .7784], [-.747, .7197], [-.724, .6583], [-.705, .6169], [-.6860, .5734],
    [-.6745, .5192], [-.6705, .4832], [-.6765, .4465], [-.6930, .4149], [-.7160, .3796], [-.7420, .3412], [-.7690, .2895], [-.7860, .2609], [-.8060, .2178],
    [-.8270, .1880], [-.8510, .1628], [-.8730, .1489], [-.8960, .1335], [-.9130, .1121], [-.9220, .0858], [-.9265, .0505], [-.9280, 0]])]);
const sdfClearFront = (s, v) => sdfPolygon(s, v * V_SCALE, _clearFront);
const _clearSide = through([[-.663, .895], [-.658, .875], [-.645, .835], [-.627, .779], [-.605, .708], [-.584, .638], [-.563, .581],
  [-.550, .551], [-.536, .536], [-.514, .534], [-.489, .540], [-.448, .556], [-.400, .572], [-.350, .587], [-.309, .600],
  [-.268, .614], [-.226, .632], [-.199, .651], [-.174, .674], [-.149, .705], [-.127, .745], [-.106, .788], [-.082, .833],
  [-.060, .867], [-.049, .889], [-.047, .908], [-.054, .928], [-.073, .938], [-.127, .942], [-.294, .943], [-.395, .941],
  [-.495, .936], [-.57, .928], [-.627, .920], [-.653, .914], [-.662, .906], [-.663, .895]]);
const sdfClearSide = (s, v) => sdfPolygon(s, v * V_SCALE, _clearSide);

// 3. The cover over each roof hinge, crossing the shut line, with the release lever standing on it.
const _hingePoly = through([[-.672, .2921], [-.658, .3073], [-.632, .3370], [-.592, .3738], [-.553, .4023], [-.515, .4250], [-.472, .4468], [-.4320, .4665],
  [-.4215, .4750], [-.4180, .487], [-.4225, .499], [-.4340, .5020], [-.456, .4943], [-.498, .4729], [-.540, .4495], [-.580, .4229], [-.620, .3922],
  [-.654, .3596], [-.6800, .3323], [-.6895, .3202], [-.6910, .3070], [-.6840, .2947], [-.672, .2921]], .005);
const sdfHinge = (s, v) => sdfPolygon(s, v * V_SCALE, _hingePoly);

// 4. The handle: a flush paddle in the door's rear edge, and a scoop behind the shut line to reach under it.
const _paddlePoly = [...through([[.060, .7045], [.044, .7055], [.025, .7050], [.0065, .7035], [-.0045, .7050], [-.0090, .7080], [-.0110, .7150], [-.0092, .7260], [.0030, .7530],
  [.0145, .7785], [.0245, .8020], [.0270, .8070], [.0300, .8085], [.035, .808], [.046, .808], [.060, .808]], .0010)];
function canopyTrim(s, v) {
  if (s > .008 && s < .14 && v > .21 && v < .34) return .000105;
  if (s > .007 && s < INLET && v < .32) return .00017;
  if (s > -.032 && s < .164 && v > .68 && v < .83) return .000042;
  if (s > -.8 && s < .055) return .000105;
  if (s < -1.37 || (s > .12 && s < .31)) return .00012;
  return 0;
}
const sdfPaddle = (s, v) => sdfPolygon(s, v * V_SCALE, _paddlePoly);
const _scoopTop = through([[.030, .7020], [.049, .703], [.078, .708], [.106, .7165], [.130, .7320], [.1440, .7510], [.1505, .7660], [.1520, .7730], [.1520, .7780]], .0015);
const _scoopFoot = through([[.030, .8085], [.049, .807], [.070, .802], [.090, .7985], [.120, .794], [.1400, .7910], [.1485, .7860], [.1519, .7835], [.1520, .7780]], .0015);
const _scoopPoly = [..._scoopTop, ..._scoopFoot.slice(0, -1).reverse()];
const sdfScoop = (s, v) => sdfPolygon(s, v * V_SCALE, _scoopPoly);

// The cowl ends in a lip over the wiper's root; behind it the surface drops into a lens-shaped trough (005 and 012).
const TROUGH_LIP = pchipPts([[0, -1.6466], [.029, -1.6464], [.0400, -1.6440], [.0466, -1.6403], [.0558, -1.6295], [.0625, -1.6150], [.0660, -1.6055]]);
const TROUGH_AFT = pchipPts([[0, -1.5890], [.030, -1.5895], [.040, -1.5920], [.053, -1.5995], [.0660, -1.6050]]);
const _troughHalf = [...linspace(0, .0660, 24).map(w => [TROUGH_LIP.eval(w), w]), ...linspace(.0660, 0, 24).map(w => [TROUGH_AFT.eval(w), w]).slice(1)];
const _troughPoly = [..._troughHalf, ..._troughHalf.slice(1, -1).reverse().map(([s, w]) => [s, -w])];
const sdfTrough = (s, w) => (s > -1.70 && s < -1.55 ? sdfPolygon(s, w, _troughPoly) : .05);

// 5. Flush circular fuel filler flap, placed from 004 and 005
const FUEL_S = .210, FUEL_W = .337;
const FUEL_R_DISC = 0.0780;
const FUEL_R_HOLE = 0.0804;
const _fuelCenterFr = GH_SURF.frame(FUEL_S, ghEvalAtSW(FUEL_S, FUEL_W).v);
const sdfFuelHole3D = (p) => vLen(vSub(p, _fuelCenterFr.p)) - FUEL_R_HOLE;

// The upper deck meets the duct on the crease. The separate channel
// runs underneath its foot and opens into a two-sided reveal behind it.
// Close the joint where the two pressings roll round the same tail lip.
const legStart = ductStations.at(-1);
const legGap = s => .00085 * sstep5(GH_S1, GH_S1 - .024, s);
const deckCut = (s, v) => {
  if (s < INLET) return s < .005 ? .017 - s : inletAt(s, widthAt(s, v)).distance;
  const edge = creaseEdge(s);
  const distance = s >= .64 ? (v - deckCrease) * edge / deckCrease
    : widthAt(s, v) - edge;
  return s <= legStart ? distance : widthAt(s, v) - edge - legGap(s) * sstep5(legStart, 1.76, s);
};
const channelCut = (s, v) => creaseEdge(s) - widthAt(s, v) - legGap(s);

// At the airbox the parting line continues across the trough, rounds
// the removable foot and runs into the door shut. The other three sides
// of this polygon are outside the fixed carbon skin or inside the door.
const toeLine = through([[.006, .149], [.036, .167], [.073, .178], [.102, .1815],
  [.119, .1818], [.130, .179], [.136, .175], [.137, .171], [.137, .168], [.137, .165], [.137, .161], [.137, .148], [.137, .13]]
  .map(([s, w]) => [s, w / V_SCALE]), .0014);
const inletSplit = [[-2, -.1], [-2, 1], [-.046, 1], [-.046, .164], ...toeLine, [.137, -.1]];
function splitDistance(s, w) {
  if (s < -.05) return -.10;
  if (s > .14) return .10;
  if (s > .128 && w <= .167) return s - .137;
  return sdfPolygon(s, w, inletSplit);
}
const flangeHalf = .001;
const splitMargin = (s, v) => Math.abs(splitDistance(s, widthAt(s, v))) - flangeHalf;

const GLASS_SINK = .0003;       // the glazing sits this far below the canopy's master surface

// The two optical faces share one trimmed footprint. Join them along its
// perimeter, including any edge where the trim leaves the parameter grid.
function addLaminatedPane(mesh, solid, stations, widths, aperture) {
  const { vStart, iStart } = emitSurface(mesh, makeOffsetGhSurf(-GLASS_SINK), stations, widths, {
    trim: (s, v) => -aperture(s, v), zone: ZONE.GLASS, mirror: false,
  });
  const count = mesh.vertexCount - vStart, end = mesh.i.length;
  const inner = makeOffsetGhSurf(-GLASS_SINK - .0042), edges = new Map();
  for (let i = vStart; i < vStart + count; i++) {
    const u = mesh.uv[2 * i], v = mesh.uv[2 * i + 1], f = inner.frame(u, v);
    mesh.v(f.p, vScale(f.n, -1), ZONE.GLASS, 1, u, v);
  }
  function edge(a, b) {
    const key = (Math.min(a, b) - vStart) * count + Math.max(a, b) - vStart;
    if (!edges.delete(key)) edges.set(key, [a, b]);
  }
  for (let i = iStart; i < end; i += 3) {
    const [a, b, c] = mesh.i.slice(i, i + 3);
    mesh.tri(a + count, c + count, b + count);
    edge(a, b); edge(b, c); edge(c, a);
  }
  // The blackened edge is opaque, so it does not shine through the next pane.
  const solidV = solid.vertexCount, solidI = solid.i.length;
  const p = i => [mesh.p[i * 3 + 2], mesh.p[i * 3], mesh.p[i * 3 + 1]];
  for (const [a, b] of edges.values()) {
    if (mesh.uv[2 * a + 1] === 0 && mesh.uv[2 * b + 1] === 0) continue;
    const outsideA = p(a), outsideB = p(b), insideA = p(a + count), insideB = p(b + count);
    const n = vNorm(vCross(vSub(outsideA, outsideB), vSub(insideA, outsideA)));
    solid.quad(...[outsideB, outsideA, insideA, insideB].map(point => solid.v(point, n, ZONE.TRIM, .4)));
  }
  mesh.mirrorRange(vStart, iStart);
  if (solid !== mesh) solid.mirrorRange(solidV, solidI);
}

// Reflect an asymmetric assembly in place. CarMesh stores lateral coordinates first.
function reflect(mesh, vertex, index) {
  for (let i = vertex * 3; i < mesh.p.length; i += 3) {
    mesh.p[i] = -mesh.p[i];
    mesh.n[i] = -mesh.n[i];
  }
  for (let i = index; i < mesh.i.length; i += 3) {
    const t = mesh.i[i + 1];
    mesh.i[i + 1] = mesh.i[i + 2];
    mesh.i[i + 2] = t;
  }
}

// Turn the carbon down into the sill joint, following the exact boundary
// samples of the trimmed face. A rubber seal sits under both return legs.
function sillReturn(mesh, first, keep, moving = false) {
  const stations = new Set();
  for (let i = first; i < mesh.vertexCount; i++) {
    if (mesh.uv[2 * i + 1] === 1) stations.add(mesh.uv[2 * i]);
  }
  const ordered = Array.from(stations).sort((a, b) => b - a);
  let run = [];
  const draw = () => {
    if (run.length < 2) return;
    const lipStart = mesh.vertexCount;
    emitTrimFlange(mesh, GH_SURF, { closed: false, pts: run }, {
      rollR: p => .00032 + .00028 * sstep(-1.6, -1.20, p[0]), depth: .0038,
      rollSegs: 3, depthSegs: 1, zone: ZONE.CARBON, innerZone: ZONE.TRIM, aoStart: .86, aoEnd: .22,
    });
    // The lower gasket stays seated against the fixed clam when the door lifts.
    if (moving) doorPair(mesh, lipStart);
    const vStart = mesh.vertexCount, iStart = mesh.i.length;
    const rows = run.filter(({ u }) => !moving || u > heelEnd).map(({ u }) => {
      const f = GH_SURF.frame(u, 1), side = vNorm(vCross(f.n, f.su));
      return [-.0015, .0016, .0055].map(k => mesh.v(vAdd(f.p,
        vAdd(vScale(side, k), vScale(f.n, -.0045))), f.n, ZONE.TRIM, .24));
    });
    for (let i = 1; i < rows.length; i++) {
      for (let k = 1; k < rows[i].length; k++) mesh.quad(rows[i - 1][k - 1], rows[i - 1][k], rows[i][k], rows[i][k - 1]);
    }
    mesh.mirrorRange(vStart, iStart);
  };
  for (const u of ordered) {
    if (run.length && keep((run.at(-1).u + u) * .5, 1) < 0) { draw(); run = []; }
    run.push({ u, v: 1 });
  }
  draw();
}

// ---- Assembly 1: Master Teardrop Canopy, Carbon Roof Hoop, Glazing, Door Shutline & Features -------
function addMasterCanopyAndCoaming(mesh, glazing = mesh) {
  // Run out the rows as the cowl narrows. Only the last section needs
  // the full set of courses used at the windscreen and tail.
  const cowlEnd = -1.68;
  const cowl = linspace(0, 1, 29).map(t => lerp(GH_S0, cowlEnd, t * t));
  cowl[cowl.length - 1] = cowlEnd;
  const carbonAo = (s, v) => {
    const beltFade = 1 - 0.10 * sstep5(0.88, 1.0, v);
    const rearFade = 1 - 0.08 * sstep5(1.30, 2.19, s);
    return 0.96 * beltFade * rearFade;
  };
  const GROOVE = .0015; // half of a cover's groove
  const inDoor = (s, v) => -sdfDoorPanel(s, v) - SHUT - EDGE_R, outDoor = (s, v) => sdfDoorPanel(s, v) - SHUT - EDGE_R;

  // Follow the acute corner where each side of the inlet cover meets
  // the door. Give the corner itself a station on both charts so the
  // trim cannot skip the narrow triangle between the two edges.
  const corner = side => {
    let s = .022, v = .25;
    const e = .000002;
    const f = (x, y) => side * splitDistance(x, widthAt(x, y)) - flangeHalf;
    for (let i = 0; i < 8; i++) {
      const x = f(s, v), y = outDoor(s, v);
      const a = f(s + e, v) - x, b = f(s, v + e) - x;
      const c = outDoor(s + e, v) - y, d = outDoor(s, v + e) - y;
      const scale = e / (a * d - b * c);
      s += (y * b - x * d) * scale;
      v += (x * c - y * a) * scale;
    }
    return { s, v };
  };
  const foreTip = corner(-1), aftTip = corner(1);
  const sGridMain = gridRanges([
    [cowlEnd, -1.58, 19], [-1.58, -1.52, 9], [-1.52, -.80, 35],
    [-.80, -.61, 18], [-.61, -.565, 7], [-.565, -.40, 16],
    [-.40, -.06, 16], [-.06, .008, 6], [.008, foreTip.s, 2], [foreTip.s, aftTip.s, 2],
    [aftTip.s, .036, 3], [.036, .056, 6], [.056, .122, 8], [.122, .1348, 4], [.1348, INLET, 2], [INLET, ductStations[0], 2],
  ]);
  sGridMain.push(...ductStations.slice(1), ...linspace(1.737, 1.76, 6).slice(1), ...linspace(1.76, GH_S1, 25).slice(1));

  // At a T intersection two cuts can share the same endpoint. Assign
  // each span once, to the cut containing its middle, then carry the
  // return continuously around the corner when its profile is unchanged.
  const finish = (loops, edges, opts, other = []) => {
    const error = (cuts, u, v) => Math.min(...cuts.map(f => Math.abs(f(u, v))));
    for (const loop of loops) {
      const pts = loop.pts, count = pts.length;
      const next = i => (i + 1) % count;
      const on = pts.map((a, i) => {
        if (!loop.closed && i + 1 === count) return false;
        const b = pts[next(i)];
        if (error(edges, a.u, a.v) > .0002 || error(edges, b.u, b.v) > .0002) return false;
        if (!other.length) return true;
        const u = (a.u + b.u) / 2, v = (a.v + b.v) / 2;
        return error(edges, u, v) < error(other, u, v);
      });
      if (loop.closed && on.every(Boolean)) { emitTrimFlange(mesh, GH_SURF, loop, opts); continue; }
      const start = loop.closed ? next(on.indexOf(false)) : 0;
      let run = [];
      for (let j = 0; j < count; j++) {
        const i = (start + j) % count;
        if (on[i]) {
          if (!run.length) run.push(pts[i]);
          run.push(pts[next(i)]);
        } else if (run.length) {
          emitTrimFlange(mesh, GH_SURF, { closed: false, pts: run }, opts);
          run = [];
        }
      }
    }
  };
  const shutEdge = { rollR: EDGE_R, depth: .0070, rollSegs: 3, depthSegs: 1, zone: ZONE.CARBON, innerZone: ZONE.TRIM, aoStart: .92, aoEnd: .25, mirror: true };
  const fineEdge = { rollR: .0005, depth: .0050, rollSegs: 2, depthSegs: 1, zone: ZONE.CARBON, innerZone: ZONE.TRIM, aoStart: .90, aoEnd: .25, mirror: true };

  // The fixed shell: cowl tongue, roof, belt and engine cover.
  const aroundScreen = (s, v) => sdfWindscreen(s, v) - SEAT, aroundHinge = (s, v) => sdfHinge(s, v) - GROOVE;
  const aroundScoop = (s, v) => sdfScoop(s, v);
  // A single filler in the left-hand skin. Both halves share all the remaining
  // cuts and returns, including the edge against the painted panels.
  // Follow the intake foot with a single row. The native roof parameter
  // sweeps outwards here. Keep the courses registered to the physical
  // landing, then return all trim loops to the native chart for the rolls.
  const landing = new Map();
  const nativeV = (s, v) => {
    if (s <= .056) {
      if (s <= -.04) return v;
      const near = sstep5(-.04, .016, s) * sstep5(.056, .028, s);
      const shift = (i, q) => (q - cabinCourses[i]) * Math.max(0, 1 - Math.abs(v - cabinCourses[i]) / cabinCourses[1]);
      return v + near * (shift(14, foreTip.v) + shift(15, aftTip.v + .015 * sstep5(aftTip.s, .035, s)));
    }
    if (v === 0 || v === 1) return v;
    if (s >= .64) return throughFoot(v, deckCrease);
    if (!landing.has(s)) {
      const foot = ghEvalAtSW(s, creaseEdge(s)).v;
      landing.set(s, lerp(cabinCrease, foot, Math.min(1, (s - .056) / (INLET - .056))));
    }
    // Register the first outboard course to the short flat at the
    // corner of the boot. The rest spread back out onto the cover.
    const k = landing.get(s), x = throughFoot(v, k);
    const weight = sstep5(.097, .134, s) * sstep5(.194, .146, s);
    if (v <= cabinCrease || !weight) return x;
    const first = Math.min(1, (v - cabinCrease) / cabinCourses[1]);
    return x - weight * .0071 * first * sstep5(k + .094, k + .024, x);
  };
  const fixed = filler => {
    const surface = { frame: (s, t) => GH_SURF.frame(s, nativeV(s, t)) };
    const section = (stations, side) => emitSurface(mesh, surface, stations, cabinCourses, {
      trim: (s, t, p) => {
        const v = nativeV(s, t);
        return Math.min(aroundScreen(s, v), outDoor(s, v), aroundHinge(s, v), aroundScoop(s, v),
          filler ? sdfFuelHole3D(p) : 1, sdfTrough(s, p[1]), sdfGill(s, p[1]), deckCut(s, v),
          side * splitDistance(s, p[1]) - flangeHalf);
      },
      trimError: (s, t) => canopyTrim(s, nativeV(s, t)), zone: ZONE.CARBON,
      ao: (s, t) => carbonAo(s, nativeV(s, t)), mirror: false,
    });
    const result = section(sGridMain.filter(s => s <= ductStations[0]), -1);
    const aft = section(sGridMain.filter(s => s >= -.06), 1);
    result.loops.push(...aft.loops);
    for (const loop of result.loops) for (const point of loop.pts) point.v = nativeV(point.u, point.v);
    return result;
  };
  const left = fixed(true);
  mesh.label('filler');
  addFuelFillerFlap(mesh, left.loops);
  reflect(mesh, left.vStart, left.iStart);
  mesh.label('canopy');
  const fixedRes = fixed(false);
  const edgeWidth = greenhouseEdge(cowlEnd).w;
  const courses = s => {
    if (s === GH_S0) return [1];
    if (s === cowlEnd) return cabinCourses;
    const ratio = greenhouseEdge(s).w / edgeWidth;
    const pitch = lerp(21, cabinCourses.length - 1, sstep5(-1.795, cowlEnd, s));
    return linspace(0, 1, 1 + Math.round(pitch * ratio));
  };
  emitRows(mesh, GH_SURF, cowl, courses, { zone: ZONE.CARBON, ao: carbonAo, coordinate: widthAt });
  sillReturn(mesh, fixedRes.vStart, outDoor);
  finish(fixedRes.loops, [outDoor], shutEdge, [aroundScoop, splitMargin]);
  finish(fixedRes.loops, [splitMargin], { ...fineEdge, rollR: .00039, depth: .0022 }, [outDoor, deckCut]);
  finish(fixedRes.loops, [(s, v) => sdfGill(s, widthAt(s, v))],
    { ...fineEdge, rollR: p => .00012 + .00078 * sstep5(1.444, 1.505, p[0]), depth: .003, rollSegs: 4, innerZone: ZONE.CARBON });
  const channelS = [1.50, ...sGridMain.filter(s => s > 1.50)];
  const channel = emitSurface(mesh, GH_SURF, channelS, deckCourses.filter(v => v <= deckCrease), {
    trim: (s, v, p) => Math.min(channelCut(s, v), sdfPipe(s, p[1])), zone: ZONE.CARBON, ao: carbonAo,
  });
  const leg = { ...fineEdge, rollR: .00032, depth: .0030 };
  finish(channel.loops, [channelCut], leg);
  finish(fixedRes.loops, [(s, v) => s < legStart ? 1 : deckCut(s, v)], leg);
  finish(fixedRes.loops, [aroundScreen, aroundHinge], fineEdge);
  finish(fixedRes.loops, [(s, v) => sdfTrough(s, widthAt(s, v))], { ...fineEdge, rollR: .0018, depth: .0040, rollSegs: 5, innerZone: ZONE.CARBON, aoEnd: .6 });
  finish(fixedRes.loops, [aroundScoop], { ...fineEdge, rollR: .0016, depth: .0030, rollSegs: 4, innerZone: ZONE.CARBON, aoEnd: .6 }, [outDoor]);

  // The door's woven skin.
  const aroundSide = (s, v) => sdfSideGlass(s, v) - SEAT, aroundPaddle = (s, v) => sdfPaddle(s, v) - .00155;
  mesh.label('door');
  const doorS = gridRanges([[-.80, -.61, 17], [-.61, -.565, 7], [-.565, -.40, 15],
    [-.40, -.05, 20], [-.05, -.012, 4], [-.012, .036, 8], [.036, .052, 4]]);
  const doorV = gridRanges([[.11, .362, 17], [.362, .446, 9], [.446, .696, 18],
    [.696, .712, 4], [.712, .798, 6], [.798, .814, 4], [.814, .929, 9], [.929, 1, 8]]);
  const doorRes = emitSurface(mesh, GH_SURF, doorS, doorV, {
    trim: (s, v) => Math.min(inDoor(s, v), aroundSide(s, v), aroundHinge(s, v), aroundPaddle(s, v)), trimError: canopyTrim, zone: ZONE.CARBON, ao: carbonAo, mirror: true,
  });
  doorPair(mesh, doorRes.vStart);
  sillReturn(mesh, doorRes.vStart, inDoor, true);
  const shutStart = mesh.vertexCount;
  finish(doorRes.loops, [inDoor], shutEdge, [aroundPaddle]);
  finish(doorRes.loops, [aroundSide, aroundHinge, aroundPaddle], fineEdge, [inDoor]);

  doorPair(mesh, shutStart);

  mesh.label('windowFrame');
  const screenS = gridRanges([[-1.586, -1.408, 17], [-1.408, -.89, 22], [-.89, -.618, 19], [-.618, -.56, 10]]);
  const screenV = gridRanges([[0, .37, 19], [.37, .45, 8], [.45, .824, 22], [.824, .975, 17]]);
  const sideS = gridRanges([[-.79, -.62, 17], [-.62, -.56, 11], [-.56, -.19, 21], [-.19, -.02, 14], [-.02, .045, 10]]);
  const sideV = gridRanges([[.42, .51, 8], [.51, .93, 28], [.93, .995, 9]]);
  // The panes, flush with the carbon, and the black border printed on their inner face. It hides the screen pillar.
  glazing.label('windscreen');
  addLaminatedPane(glazing, mesh, screenS, screenV, (s, v) => Math.max(windscreenTrim(s, v), -outDoor(s, v) - EDGE_R));
  const windowStart = glazing.vertexCount, edgeStart = mesh.vertexCount;
  glazing.label('sideWindow');
  addLaminatedPane(glazing, mesh, sideS, sideV, (s, v) => Math.max(sdfSideGlass(s, v) + SEAT, -inDoor(s, v) - EDGE_R));
  doorPair(glazing, windowStart);
  doorPair(mesh, edgeStart);
  const printed = makeOffsetGhSurf(-GLASS_SINK - .0046);
  const border = (us, vs, pane, clear, panel) => {
    const { loops } = emitSurface(mesh, printed, us, vs, { trim: (s, v) => Math.min(.004 - pane(s, v), clear(s, v), panel(s, v)), zone: ZONE.TRIM, ao: .80, mirror: true });
    for (const loop of loops) if (loop.pts.every(q => Math.abs(clear(q.u, q.v)) < 3e-4)) {
      emitTrimFlange(mesh, printed, loop, { rollR: .0004, depth: .0150, rollSegs: 1, depthSegs: 1, zone: ZONE.TRIM, aoStart: .6, aoEnd: .3, mirror: true });
    }
  };
  border(screenS, screenV, sdfWindscreen, sdfClearFront, outDoor);
  const frameStart = mesh.vertexCount;
  border(sideS, sideV, sdfSideGlass, sdfClearSide, inDoor);

  // Separate inner mouldings come up to the seals, leaving the whole
  // aperture clear when the butterfly door is lifted.
  const lining = makeOffsetGhSurf(-.020);
  // Bevel the inside of the door along the windscreen pillar. The
  // inner corner describes a larger forward arc than the outer edge.
  const relief = (s, v) => .018 * sstep5(-.50, -.63, s) * sstep5(.32, .54, v);
  emitSurface(mesh, lining, doorS, doorV, {
    trim: (s, v) => Math.min(inDoor(s, v) - relief(s, v), sdfClearSide(s, v), .979 - v), flip: true, zone: ZONE.CARBON, ao: .56,
  });
  doorPair(mesh, frameStart);
  mesh.label('doorJamb');
  emitSurface(mesh, lining, gridRanges([[-1.65, -.82, 24], [-.82, .07, 40], [.07, .24, 7]]), linspace(0, 1, 39), {
    trim: (s, v) => Math.min(outDoor(s, v), sdfClearFront(s, v)), flip: true, zone: ZONE.CARBON, ao: .44,
  });
  addAperture(mesh, relief);

  mesh.label('doorFurniture');
  addDoorFurniture(mesh, finish, fineEdge, shutEdge, inDoor, outDoor, GROOVE);


  // Retain each crossing in order down the return. Both panels inherit
  // the exact position and tangent plane, including the centre seam.
  const contact = new Map();
  for (const loop of fixedRes.loops) for (const { u, v } of loop.pts) {
    if (u <= .015 || u >= INLET || v > .34) continue;
    const { t, distance } = inletAt(u, widthAt(u, v));
    if (Math.abs(distance) < .000002) contact.set(v === 0 ? 1 : t, GH_SURF.frame(u, v));
  }
  return [...contact].sort(([a], [b]) => a - b);
}

// The pillar, roof rail and rear jamb follow the same shut line as the door.
// Run each section from the back of the outer return to the inside skin.
function addAperture(mesh, relief) {
  const path = _doorPath.map(([s, y]) => GH_SURF.frame(s, Math.min(y / V_SCALE, .982)));
  const belt = front => linspace(.0476, front, 45).map(s => GH_SURF.frame(s, 1));
  function rail(frames, profile, zone, moving) {
    const start = mesh.vertexCount, first = mesh.i.length;
    let prev;
    for (const [i, f] of frames.entries()) {
      const t = vNorm(vSub(frames[Math.min(frames.length - 1, i + 1)].p, frames[Math.max(i - 1, 0)].p));
      const across = vNorm(vCross(t, f.n));
      const row = profile.map(([x, y], k) => {
        if (moving && frames === path) {
          const [s, v] = _doorPath[i];
          // Taper the leading corner of the liner back to the depth
          // of the sill return where the two mouldings meet.
          if (s < -.7) y = lerp(y, Math.min(y, 6), sstep5(.926, .980, v/V_SCALE));
          x -= relief(s, v / V_SCALE) * 1000 * sstep(.004, .02, y * .001);
          x -= 2 * sstep(.004, .019, y * .001);
        }
        // Sink the front of the sill under the shoe. The jamb seal
        // keeps the same section aft of the hinge pocket.
        if (!moving && frames !== path) {
          y += 13 * sstep5(heelEnd + .045, heelEnd, f.p[0]) * sstep5(30, 6, y);
        }
        const a = profile[Math.max(0, k - 1)], b = profile[Math.min(profile.length - 1, k + 1)];
        const n = vAdd(vScale(f.n, b[0] - a[0]), vScale(across, b[1] - a[1]));
        const p = vAdd(f.p, vAdd(vScale(across, x * .001), vScale(f.n, -y * .001)));
        return mesh.v(p, n, zone, .54);
      });
      if (prev) for (let j = 1; j < row.length; j++) mesh.quad(prev[j - 1], prev[j], row[j], row[j - 1]);
      prev = row;
    }
    mesh.mirrorRange(start, first);
    if (moving) doorPair(mesh, start);
  }
  rail(path, [[-2.5, 5], [-2.5, 10], [-3, 16], [-4, 19], [-6, 20]], ZONE.CARBON, true);
  rail(belt(-.738), [[-3, 3], [-10, 8], [-16, 16], [-18, 19], [-23, 20]], ZONE.CARBON, true);
  rail(path, [[6, 20], [2, 19], [1.8, 7], [-.5, 7], [-.7, 9], [0, 22], [-6, 25], [-9, 29], [-9, 33], [0, 36], [12, 30], [15, 20]], ZONE.TRIM, false);
  // The sill rolls inboard to meet the top of the cockpit tub.
  rail(belt(-.7671), [[1, 6], [2, 23], [1, 30], [-1, 32], [-4, 38], [-7, 43], [-7, 68]], ZONE.CARBON, false);
}

// A disc lying on the canopy: a fastener through the glass, or a screw sunk in the carbon.
function addStud(mesh, s, v, rings) {
  const f = GH_SURF.frame(s, v), e1 = vNorm(f.su), e2 = vNorm(vCross(f.n, e1)), vStart = mesh.vertexCount, iStart = mesh.i.length, n = 20;
  const at = (r, h, a) => vAdd(f.p, vAdd(vScale(f.n, h), vAdd(vScale(e1, r * Math.cos(a)), vScale(e2, r * Math.sin(a)))));
  for (let k = 1; k < rings.length; k++) {
    const [r0, h0, zone] = rings[k - 1], [r1, h1] = rings[k], l = Math.hypot(r1 - r0, h1 - h0) || 1;
    const row = (r, h) => linspace(0, TAU, n + 1).map(a => mesh.v(at(r, h, a), vNorm(vAdd(vScale(f.n, (r0 - r1) / l), vScale(vAdd(vScale(e1, Math.cos(a)), vScale(e2, Math.sin(a))), (h1 - h0) / l))), zone, .85));
    const a = row(r0, h0), b = row(r1, h1);
    for (let i = 0; i < n; i++) mesh.quad(a[i], a[i + 1], b[i + 1], b[i]);
  }
  mesh.mirrorRange(vStart, iStart);
}

// The release lever on a hinge cover: a rod leaning outboard and a little forward from a low tab.
function addLever(mesh, f, zone, roof = false) {
  const aft = vNorm(vSub([1, 0, 0], vScale(f.n, f.n[0]))), out = vNorm(vCross(f.n, aft)), base = vAdd(f.p, vScale(f.n, .0008));
  const lean = vNorm(vAdd(vScale(f.n, .85), vAdd(vScale(out, roof ? .315 : .46), vScale(aft, roof ? -.105 : -.20))));
  const span = roof ? .025 : .0285, radius = roof ? .00275 : .004;
  // Constant section on the stem. Sample the end radii in angle.
  const end = [0, .34, .68, 1, 1.31, 1.48].map(a => [Math.sin(a), Math.cos(a)]);
  const tab = [-1, 1].flatMap(sign => (sign < 0 ? end.slice().reverse() : end).map(([x, r]) => [sign * (.55 + .45 * x), r]));
  const stem = [[0, 1], [.45, 1], ...end.map(([x, r]) => [.9 + .1 * x, r])];
  emitSmoothTube(mesh, tab.map(([x]) => vAdd(base, vAdd(vScale(aft, .0075 * x + .002), vScale(f.n, .0012)))),
    (_, a, i) => [.0042 * tab[i][1] * Math.cos(a), .0034 * tab[i][1] * Math.sin(a)],
    { nSect: 16, zone, ao: .75, mirror: true, refUp: f.n });
  emitSmoothTube(mesh, stem.map(([x]) => vAdd(base, vScale(lean, span * x))),
    (_, a, i) => [radius * stem[i][1] * Math.cos(a), radius * stem[i][1] * Math.sin(a)],
    { nSect: 16, zone, ao: .9, mirror: true, refUp: aft });
}

// The shoulder hinge is itself the little painted panel. Its face is
// tangent to the bonnet and clam, and its machined back shows when open.
function addShoulderCover(mesh) {
  const height = (s,w) => {
    const a = -.781, b = -.761;
    if (s <= a) return panelHeight('bonnet',s,w);
    if (s >= b) return panelHeight('clam',s,w);
    const left = panelFrame('bonnet',a,w), right = panelFrame('clam',b,w);
    const t = (s-a)/(b-a), q = 1-t;
    return lerp(left.p[2], right.p[2], t*t*(3-2*t))
      + t*q*(b-a)*(t*right.n[0]/right.n[2] - q*left.n[0]/left.n[2]);
  };
  const skin = analyticSurface((s,w) => [s,w,height(s,w)]);
  const blank = inset => ({ outer: hingeOutline(inset).map(q => [...q,0]), holes: [] });
  function emit(depth, inset, zone, ao, flip = false) {
    const surface = { frame(s,w) {
      const f = skin.frame(s,w);
      return { p: vSub(f.p,vScale(f.n,depth)), n: f.n };
    } };
    return emitSkin(mesh, surface, blank(inset), { zone, ao, flip, pitch: .006 });
  }
  const v = mesh.vertexCount, i = mesh.i.length;
  emit(.0118, -.0006, ZONE.TRIM, .29);
  mesh.mirrorRange(v,i);
  const start = mesh.vertexCount, first = mesh.i.length;
  const [edge] = emit(0, .00235, ZONE.PAINT, 1);
  emitTrimFlange(mesh, skin, edge, { rollR: .0005, depth: .003, rollSegs: 3, depthSegs: 1,
    zone: ZONE.PAINT, innerZone: ZONE.MACHINED, aoEnd: .62, mirror: false });
  emit(.0035, .00185, ZONE.MACHINED, .73, true);
  // The web under the face widens into a shoe inside the window return.
  // All stations are in mm along the sill. Nothing sits on the paint.
  const end = heelEnd * 1000 - 2;
  const web = [[-829, 16, 20], [-826, 14, 21], [-814, 13, 21], [-785, 13, 21],
    [-772, 13, 21], [-764, 12, 21], [-760, 8, 21], [-757, -3, 21],
    [-754, -6, 21], [-744, -6, 21], [-722, -6, 21], [end-2, -6, 21], [end, -5, 20]];
  const section = web.map(([s, a, b]) => {
    const edge = greenhouseEdge(s * .001);
    return rounded((a+b)/2, -5, b-a, 5, 1.2, 3).map(([d,y]) =>
      [s, 1000*edge.w + d, 1000*edge.h + y - .56*Math.max(0,d)]);
  });
  const socket = web.findIndex(([s]) => s >= -764);
  loft(mesh, section.slice(0, socket + 1), ZONE.MACHINED, .72, 'start');
  loft(mesh, section.slice(socket), ZONE.CARBON, .54, 'end');
  mesh.mirrorRange(start,first);
  addLever(mesh, skin.frame(-.703, .5262), ZONE.MACHINED);
  doorPair(mesh, start);
}

// Hinge covers with their levers, the handle, the fasteners and the panel joint on the roof.
function addDoorFurniture(mesh, finish, fineEdge, shutEdge, inDoor, outDoor, groove) {
  const darkBed = (poly, us, vs, grow, depth) => emitSurface(mesh, makeOffsetGhSurf(-depth), us, vs, { trim: (s, v) => grow - poly(s, v), zone: ZONE.TRIM, ao: .18, mirror: true });

  const coverStart = mesh.vertexCount;
  const inHinge = (s, v) => -sdfHinge(s, v) - groove;
  const hingeS = linspace(-.700, -.408, 36), hingeV = linspace(.270, .515, 25);
  const cover = emitSurface(mesh, GH_SURF, hingeS, hingeV, { trim: inHinge, zone: ZONE.CARBON, ao: .92, mirror: true });
  const thickness = .0033;
  finish(cover.loops, [inHinge], { ...fineEdge, depth: thickness - fineEdge.rollR });
  emitSurface(mesh, makeOffsetGhSurf(-thickness), hingeS, hingeV, {
    trim: (s,v) => inHinge(s,v) + fineEdge.rollR, flip: true, zone: ZONE.CARBON, ao: .54, mirror: true,
  });
  darkBed((s, v) => Math.max(sdfHinge(s, v), .004 - inDoor(s, v)), hingeS, hingeV, .004, .0044);
  addLever(mesh, GH_SURF.frame(-.4845, .4645), ZONE.TRIM, true);
  doorPair(mesh, coverStart);
  darkBed((s, v) => Math.max(sdfHinge(s, v), .004 - outDoor(s, v)), hingeS, hingeV, .004, .010);
  addShoulderCover(mesh);
  mesh.label('hingeJournal');
  addDoorJournals(mesh, ZONE.TRIM);

  mesh.label('doorHandle');
  const handleStart = mesh.vertexCount;
  const inPaddle = (s, v) => -sdfPaddle(s, v) - .00155;
  const paddleS = [-.012, -.006, -.003, .001, .006, .013, .022, .026, .030, .036, .042, .0475],
    paddleV = [.695, .707, .711, .716, .723, .734, .753, .778, .795, .801, .805, .816];
  const paddle = emitSurface(mesh, GH_SURF, paddleS, paddleV, { trim: (s, v) => Math.min(inPaddle(s, v), inDoor(s, v)), trimError: canopyTrim, zone: ZONE.CARBON, ao: .94, mirror: true });
  finish(paddle.loops, [inPaddle], fineEdge, [inDoor]);
  finish(paddle.loops, [inDoor], { ...shutEdge, depth: .0200, depthSegs: 2 }, [inPaddle]);
  emitSurface(mesh, makeOffsetGhSurf(-.0046), paddleS, paddleV, { trim: (s, v) => Math.min(.003 - sdfPaddle(s, v), inDoor(s, v)), zone: ZONE.TRIM, ao: .18, mirror: true });

  doorPair(mesh, handleStart);

  // The scoop runs from edge to edge, deepest at the shut line and under its upper lip, and shallows to the tail.
  const along = line => {
    const rails = [0, 1].map(k => cubicPts(line.map((p, i) => [i / (line.length - 1), p[k]])));
    return u => rails.map(q => q.eval(clamp(u, 0, 1)));
  };
  const upper = along(_scoopTop), foot = along(_scoopFoot);
  const sunk = (u, t) => {
    const a = upper(u), b = foot(u), s = lerp(a[0], b[0], t), v = lerp(a[1], b[1], t) / V_SCALE, f = GH_SURF.frame(s, v), k = 2 * clamp(t, 0, 1) ** .80 - 1;
    const tail = clamp((s - .046) / .106, 0, 1);
    return [s, v, f, .0016 + .0175 * (1 - tail ** 1.5) * (1 - Math.abs(k) ** 3.0)];
  };
  const scoop = analyticSurface((u, t) => { const [, , f, d] = sunk(u, t); return vAdd(f.p, vScale(f.n, -d)); }, 2e-3, 4e-3);
  // Start each run on the fixed side of the actual door cut. The upper
  // and lower curves cover different distances before reaching the jamb.
  const pocket = {
    frame(q, t) {
      let lo = 0, hi = .35;
      for (let i = 0; i < 14; i++) {
        const u = (lo + hi) / 2;
        const [s, v] = sunk(u, t);
        if (outDoor(s, v) < -EDGE_R) lo = u; else hi = u;
      }
      return scoop.frame(lerp(hi, 1, q), t);
    },
  };
  emitSurface(mesh, pocket, [...linspace(0, .84, 11), ...linspace(.84, 1, 10).slice(1)], linspace(0, 1, 13), { zone: ZONE.CARBON, ao: (u, t) => 1 - 26 * sunk(u, t)[3], mirror: true });

  mesh.label('fasteners');
  // Seven black fasteners through the screen on each side, including the
  // three ahead of the pillar. Each has a turned edge and recessed socket.
  for (const [s, v] of [[-1.5195, .524], [-1.312, .884], [-1.059, .913], [-.7885, .899], [-.705, .685], [-.637, .4575], [-.788, .178]]) {
    addStud(mesh, s, v, [[.0068, -.0014, ZONE.TRIM], [.0068, .0022, ZONE.METAL], [.0064, .0029, ZONE.METAL], [.0059, .0032, ZONE.METAL], [.00165, .0032, ZONE.TRIM], [.00125, .0025, ZONE.TRIM], [0, .0025, ZONE.TRIM]]);
  }
  for (const [s, v] of [[-.5685, .3340], [-.7200, .2730], [-.5960, .4225], [-.0180, .7700]]) {
    const studStart = mesh.vertexCount;
    addStud(mesh, s, v, [[.0046, .00005, ZONE.TRIM], [.0042, .00025, ZONE.METAL], [.0014, .0003, ZONE.TRIM], [0, .0003, ZONE.TRIM]]);
    if (inDoor(s, v) > 0 || inHinge(s, v) > 0) doorPair(mesh, studStart);
  }

  // The joint between the roof's forward corner piece and the roof.
  const joint = through([[-.5615, .3290], [-.585, .3040], [-.6090, .2860], [-.645, .2670], [-.692, .2585], [-.7395, .2625]], .010).map(([s, y]) => GH_SURF.frame(s, y / V_SCALE));
  const vStart = mesh.vertexCount, iStart = mesh.i.length;
  const rows = joint.map((f, i) => {
    const side = vNorm(vCross(f.n, vSub(joint[Math.min(i + 1, joint.length - 1)].p, joint[Math.max(i - 1, 0)].p))), p = vAdd(f.p, vScale(f.n, .00015));
    return [-1, 1].map(k => mesh.v(vAdd(p, vScale(side, k * .0006)), f.n, ZONE.TRIM, .3));
  });
  for (let i = 1; i < rows.length; i++) mesh.quad(rows[i - 1][0], rows[i][0], rows[i][1], rows[i - 1][1]);
  mesh.mirrorRange(vStart, iStart);
}

// Flush circular carbon filler cap, seen from above and from the rear-left (005, 006, 008).
function addFuelFillerFlap(mesh, fixedLoops) {
  // 1. Chamfered ring wall on the cutout loop around the fuel flap
  for (const lp of fixedLoops) {
    if (!lp.closed || lp.pts.length < 8) continue;
    const fr0 = GH_SURF.frame(lp.pts[0].u, lp.pts[0].v);
    if (vLen(vSub(fr0.p, _fuelCenterFr.p)) < FUEL_R_HOLE + 0.015) {
      emitTrimFlange(mesh, GH_SURF, lp, {
        rollR: 0.0010, depth: 0.0045, rollSegs: 2, depthSegs: 1,
        zone: ZONE.CARBON, innerZone: ZONE.TRIM, aoStart: 0.90, aoEnd: 0.22, mirror: false,
      });
    }
  }

  // Build local orthonormal tangent frame at fuel flap center on GH_SURF (e1 x e2 = +n!)
  const cFr = _fuelCenterFr;
  const e1 = vNorm(cFr.su);
  const e2 = vNorm(vCross(cFr.n, e1));

  // The point of the skin at a true distance from the centre, so the flap stays round on the slope.
  const evalOnGh = (x, y, normalOff = 0) => {
    const radius = Math.hypot(x, y);
    let k = 1, hit;
    for (let i = 0; i < 5; i++) {
      const target = vAdd(cFr.p, vAdd(vScale(e1, x * k), vScale(e2, y * k)));
      hit = ghEvalAtSW(target[0], target[1]);
      if (radius > 1e-6) k *= radius / vLen(vSub(hit.p, cFr.p));
    }
    return { p: vAdd(hit.p, vScale(hit.n, normalOff)), n: hit.n };
  };

  // 2. Annular dark recessed groove channel floor ONLY beneath the gap between cap and coaming
  const nSeg = 56;
  const gIn = [], gOut = [];
  for (let k = 0; k < nSeg; k++) {
    const a = (k / nSeg) * TAU;
    const ca = Math.cos(a), sa = Math.sin(a);
    const qi = evalOnGh((FUEL_R_DISC - 0.003) * ca, (FUEL_R_DISC - 0.003) * sa, -0.0042);
    const qo = evalOnGh((FUEL_R_HOLE + 0.003) * ca, (FUEL_R_HOLE + 0.003) * sa, -0.0042);
    gIn.push(mesh.v(qi.p, qi.n, ZONE.TRIM, 0.14));
    gOut.push(mesh.v(qo.p, qo.n, ZONE.TRIM, 0.14));
  }
  for (let k = 0; k < nSeg; k++) {
    const k2 = (k + 1) % nSeg;
    mesh.quad(gIn[k], gOut[k], gOut[k2], gIn[k2]);
  }

  // 3. Flush sculpted carbon fuel flap disc with crisp 1.2 mm rolled chamfered rim
  const rings = [0.24, 0.50, 0.76, 0.945, 0.985, 1.00, 1.00];
  const offN  = [0.000, 0.000, 0.000, 0.000, -0.0004, -0.0014, -0.0042];
  const ctrTop = evalOnGh(0, 0, 0);
  const cTopId = mesh.v(ctrTop.p, ctrTop.n, ZONE.CARBON, 0.96);
  const rGrid = [];
  for (let r = 0; r < rings.length; r++) {
    const row = [];
    const rad = FUEL_R_DISC * rings[r];
    for (let k = 0; k < nSeg; k++) {
      const a = (k / nSeg) * TAU;
      const ca = Math.cos(a), sa = Math.sin(a);
      const q = evalOnGh(rad * ca, rad * sa, offN[r]);
      const radDir = vNorm(vAdd(vScale(e1, ca), vScale(e2, sa)));
      const nrm = r <= 3 ? q.n : (r === 4 ? vNorm(vLerp(q.n, radDir, 0.35)) : (r === 5 ? vNorm(vLerp(q.n, radDir, 0.78)) : radDir));
      const z = r >= 6 ? ZONE.TRIM : ZONE.CARBON;
      const ao = r <= 3 ? 0.96 : (r === 4 ? 0.88 : (r === 5 ? 0.60 : 0.25));
      row.push(mesh.v(q.p, nrm, z, ao));
    }
    rGrid.push(row);
  }
  for (let k = 0; k < nSeg; k++) mesh.tri(cTopId, rGrid[0][k], rGrid[0][(k + 1) % nSeg]);
  for (let r = 0; r < rings.length - 1; r++) {
    for (let k = 0; k < nSeg; k++) {
      const k2 = (k + 1) % nSeg;
      mesh.quad(rGrid[r][k], rGrid[r + 1][k], rGrid[r + 1][k2], rGrid[r][k2]);
    }
  }
}

// Form the stalk and housing on sections square to the bend. The chord stays
// in the fore-aft direction and the rear-facing glass has one optical surface.
// 001/004 constrain the rise and roll, 005 the chord and sweep. 003 and 011
// show how the blade thickens into the head and how the frame carries the pane.
const MIRROR_RADIUS = 1.8;
function addSwanNeckMirrors(mesh) {
  // Centre breadth and height, half-thickness, trailing edge, leading edge (m): a flat blade up from its base on the
  // fender, bent over into a pod with a recessed glass (edges from 004 and 005, thickness and bend from 001).
  const sections = [
    [.8340, .6810, .0049, -.8926, -.9713], [.8355, .6880, .0048, -.8912, -.9680], [.8398, .7080, .0047, -.8876, -.9590],
    [.8445, .7280, .0046, -.8840, -.9500], [.8495, .7475, .0046, -.8802, -.9412], [.8545, .7635, .0050, -.8764, -.9338],
    [.8607, .7758, .0062, -.8726, -.9272], [.8693, .7852, .0082, -.8684, -.9222], [.8822, .7890, .0130, -.8636, -.9186],
    [.8998, .7915, .0197, -.8578, -.9153], [.9250, .7921, .0258, -.8497, -.9120], [.9530, .7926, .0295, -.8408, -.9092],
    [.9830, .7930, .0303, -.8314, -.9026], [1.0080, .7933, .0284, -.8243, -.8890], [1.0250, .7935, .0244, -.8203, -.8700],
    [1.0360, .7938, .0188, -.8180, -.8512], [1.0415, .7940, .0122, -.8169, -.8365], [1.0438, .7940, 0, -.8184, -.8184],
  ];
  const arc = chordLengths(sections.map(([w, h]) => [w, h]));
  // Sampling by angle at the outer tip gives the rolled end a finite radius.
  const length = arc.at(-1), uAt = d => 1 - Math.sqrt(Math.max(0, 1 - d / length));
  const distances = arc.map(uAt);
  const [breadth, elevation, radius, trailing, leading] = [0, 1, 2, 3, 4].map((axis) =>
    new CubicSpline1D(distances, sections.map(row => row[axis]), null, axis < 2 ? 0 : null));
  // Each half-section is one Bezier, with vertical tangents at the nose
  // and the rear turnover. The stalk has a closed, tapered trailing edge.
  // As it turns into the pod the same two edges separate around the glass.
  const section = u => {
    const x = Math.min(u, .99995), dw = breadth.deriv(x), dh = elevation.deriv(x), speed = Math.hypot(dw, dh);
    const w = breadth.eval(u), h = elevation.eval(u), r = Math.max(0, radius.eval(u));
    const pod = sstep5(.852, .885, w), fin = trailing.eval(u), nose = leading.eval(u);
    return { w, h, r, pod, fin, nose, d: [0, -dh / speed, dw / speed] };
  };
  const shell = (u, v) => {
    const { w, h, r, pod, fin, nose, d } = section(clamp(u, 0, 1));
    const x = Math.abs(2 * v - 1), y = 1 - x;
    const a = 6 * x * y ** 5, b = 15 * x ** 2 * y ** 4, c = 20 * x ** 3 * y ** 3;
    const e = 15 * x ** 4 * y ** 2, f = 6 * x ** 5 * y, g = x ** 6;
    const chord = .15 * b + .43 * c + .80 * e + f + g;
    const airfoil = .79 * a + 1.20 * b + 1.25 * c + .93 * e + .38 * f;
    const head = .53 * a + .905 * b + 1.023 * c + 1.045 * e + 1.05 * f + .93 * g;
    const thickness = r * lerp(airfoil, head, pod) * (v > .5 ? -1 : 1);
    return vAdd([lerp(nose, fin, chord), w, h], vScale(d, thickness));
  };
  const back = (u, y) => {
    const { w, h, r, pod, fin, d } = section(u);
    return vAdd([fin, w, h], vScale(d, r * pod * .93 * y));
  };
  const uOf = w => {
    let lo = 0, hi = 1;
    for (let k = 0; k < 35; k++) {
      const m = (lo + hi) / 2;
      if (breadth.eval(m) < w) lo = m; else hi = m;
    }
    return (lo + hi) / 2;
  };

  // Bezel centre height and opening. A square-root runout on both ends
  // turns the upper and lower rails into each other with vertical tangents.
  const shape = [[.8825, .7930, .365], [.891, .7914, .329], [.900, .7908, .310], [.925, .7917, .302],
    [.953, .7926, .320], [.983, .7932, .347], [1.008, .7940, .377], [1.025, .7944, .399],
    [1.034, .7952, .476], [1.0388, .7957, .540]];
  const centre = cubicPts(shape.map(([w, h]) => [w, h])), span = cubicPts(shape.map(([w, , k]) => [w, k]));
  const w0 = shape[0][0], w1 = shape.at(-1)[0];
  const open = (u, sign) => {
    const { w, h, d, pod, r } = section(u);
    const half = span.eval(w) * Math.sqrt(Math.max(0, (w - w0) * (w1 - w)));
    return (centre.eval(w) - h + sign * half) / (d[2] * pod * r * .93);
  };
  const start = uOf(.852), pane = linspace(0, Math.PI, 39).map(a => uOf(lerp(w0, w1, .5 - .5 * Math.cos(a))));
  const before = linspace(start, pane[0], 14), after = linspace(pane.at(-1), 1, 11);
  const stations = [...linspace(0, start, 16), ...before.slice(1), ...pane.slice(1), ...after.slice(1)];
  const meridian = linspace(0, 1, 29);
  emitSurface(mesh, analyticSurface(shell), stations, meridian, { zone: ZONE.PAINT });

  // Join the rolled shell to the opening on the very same section samples.
  const frame = (u, y) => {
    const su = vSub(back(Math.min(1, u + .0001), y), back(Math.max(0, u - .0001), y));
    return { p: back(u, y), n: vNorm(vCross(su, section(u).d)) };
  };
  for (const sign of [-1, 1]) {
    const rail = { frame: (u, t) => frame(u, lerp(open(u, sign), sign, t)) };
    const cap = end => ({ frame: (u, t) => frame(u, lerp(open(end, sign), sign, t)) });
    const steps = [0, .52, 1], opts = { zone: ZONE.PAINT, flip: sign < 0 };
    // Surface emitter flips both the winding and the supplied normal.
    for (const [face, grid] of [[cap(pane[0]), before], [rail, pane], [cap(pane.at(-1)), after]]) {
      emitSurface(mesh, { frame(u, t) {
        const { p, n } = face.frame(u, t);
        return { p, n: vScale(n, sign) };
      } }, grid, steps, opts);
    }
  }

  const first = mesh.vertexCount, indices = mesh.i.length;
  const edge = [...pane.map(u => frame(u, open(u, 1))), ...pane.slice(1, -1).reverse().map(u => frame(u, open(u, -1)))];
  const count = edge.length;
  const inside = edge.map(({ n }, i) => vNorm(vCross(vSub(edge[(i + 1) % count].p, edge.at(i - 1).p), n)));
  // The pane has its own optical surface, toed in towards the driver and
  // gently convex. The gasket follows this surface around its entire rim.
  const lens = (w, h, lift = 0) => {
    const x = w - .964, y = h - .793, R = MIRROR_RADIUS;
    const s = -.8448 + .299 * x - .045 * y - (x * x + y * y) / (2 * R);
    return { p: [s + lift, w, h], n: vNorm([1, x / R - .299, .045 + y / R]) };
  };
  const turn = .00145;
  const roll = a => edge.map(({ p, n }, i) => ({
    p: vAdd(p, vAdd(vScale(inside[i], turn * Math.sin(a)), vScale(n, turn * (Math.cos(a) - 1)))),
    n: vNorm(vAdd(vScale(n, Math.cos(a)), vScale(inside[i], Math.sin(a)))),
  }));
  const flange = roll(Math.PI / 2);
  const seat = (inset, lift) => flange.map(({ p }, i) => {
    const [, w, h] = vAdd(p, vScale(inside[i], inset));
    return lens(w, h, lift);
  });
  const wall = seat(.00015, -.00065), seal = seat(.00105, -.00065), glass = seat(.00155, 0);
  const row = (line, zone, ao) => line.map(({ p, n }) => mesh.v(p, n, zone, ao));
  const join = (a, b) => {
    for (let i = 0; i < count; i++) {
      const k = (i + 1) % count;
      mesh.quad(a[i], b[i], b[k], a[k]);
    }
  };
  let previous = row(edge, ZONE.PAINT, 1);
  for (const a of linspace(0, Math.PI / 2, 6).slice(1)) {
    const next = row(roll(a), ZONE.PAINT, .96);
    join(previous, next); previous = next;
  }
  join(previous, row(wall.map(({ p }, i) => ({ p, n: inside[i] })), ZONE.PAINT, .6));
  join(row(wall, ZONE.TRIM, .18), row(seal, ZONE.TRIM, .18));
  previous = row(glass, ZONE.MIRROR, 1);
  join(row(seal, ZONE.MIRROR, .75), previous);
  for (const f of [.80, .60, .40, .20]) {
    const next = row(glass.map(({ p }) => lens(lerp(.964, p[1], f), lerp(.793, p[2], f))), ZONE.MIRROR, 1);
    join(previous, next); previous = next;
  }
  const hub = row([lens(.964, .793)], ZONE.MIRROR, 1)[0];
  for (let i = 0; i < count; i++) mesh.tri(previous[i], hub, previous[(i + 1) % count]);
  mesh.mirrorRange(first, indices);

  // Mount the swept blade on the live bonnet. Project its tangent back to
  // the local plane and form a fillet from the egg-shaped foot into the blade.
  const feet = new Map();
  const foot = v => {
    if (feet.has(v)) return feet.get(v);
    const a = TAU * v, c = Math.cos(a), s = -.9397 + .0576 * c;
    const w = .8273 + .0045 * c - .0168 * (1 - .22 * c) * Math.sin(a);
    const { p, n } = topFrame(s, w);
    const base = vAdd(p, vScale(n, .0014)), end = shell(0, v);
    const up = vNorm(vSub(shell(.0002, v), end));
    const length = vDot(vSub(end, base), n) / vDot(up, n);
    const control = [base, vLerp(base, vSub(end, vScale(up, length)), .73), vSub(end, vScale(up, .75 * length)), end];
    feet.set(v, control);
    return control;
  };
  const skirt = patch2((t, v) => {
    const [a, b, c, d] = foot(v), q = 1 - t;
    return [0, 1, 2].map(i => q ** 3 * a[i] + 3 * t * q * q * b[i] + 3 * q * t * t * c[i] + t ** 3 * d[i]);
  });
  emitSurface(mesh, skirt, linspace(0, 1, 14), meridian, { zone: ZONE.PAINT });
  const bed = patch2((u, v) => {
    const { p, n } = skirt.frame(0, v);
    const tangent = vSub(foot(v + .0001)[0], foot(v - .0001)[0]);
    const out = vNorm(vCross(n, tangent));
    const a = u * Math.PI / 2;
    return vAdd(p, vAdd(vScale(out, .00115 * Math.cos(a)), vScale(n, -.0024 * (1 - Math.sin(a)))));
  });
  emitSurface(mesh, bed, linspace(0, 1, 8), meridian, { zone: ZONE.TRIM, ao: .34 });
}

// Frames of a patch by central differences inside u, v in [0, 1]; closed in v.
const patch2 = fn => ({
  frame(u, v) {
    const d = 1e-4, wrap = x => x < 0 ? x + 1 : x > 1 ? x - 1 : x, u0 = Math.max(0, u - d), u1 = Math.min(1, u + d);
    const p = fn(u, v), su = vSub(fn(u1, v), fn(u0, v)), sv = vSub(fn(u, wrap(v + d)), fn(u, wrap(v - d)));
    return { p, n: vNorm(vCross(su, sv)) };
  },
});

// ---- Assembly 5: Wiper housing details and the centre wiper (photos 002, 004, 005) -----------------
// The carbon cowl ahead of the windscreen carries the bonnet latch and ends in a lip over a trough, out of which the single wiper stands.
// It lies parked along the centre line of the screen, to its tip at s = -0.87.
// the joint, as s over w
const cowlJoint = pchipPts([[.0640, -1.6060], [.0745, -1.5905], [.0840, -1.5760], [.1000, -1.5580], [.1160, -1.5425]]);
function addCentreWiper(mesh) {
  const oval = (hw, hh) => (_t, phi) => [hw * Math.cos(phi), hh * Math.sin(phi)];

  // The trough: a glossy scoop under the lip, then a dark well, then the apron's front edge.
  {
    const floor = analyticSurface((w, x) => {
      const y = Math.abs(w), a = TROUGH_LIP.eval(y) - .0016, c = TROUGH_AFT.eval(y) + .0016, gap = clamp((c - a) / .058, 0, 1), s = lerp(a, c, x);
      const drop = (x < .58 ? .021 * (1 - (1 - x / .58) ** 2.2) : lerp(.021, .004, sstep5(.80, 1, x))) * gap ** .8 + .0034;
      const e = ghEvalAtSW(s, y);
      return [s, w, e.h - drop];
    }, 4e-4, 2e-3);
    const ws = linspace(-.0655, .0655, 22), up = floor.frame(0, .5).n[2] < 0;
    emitSurface(mesh, floor, ws, linspace(0, .44, 6), { zone: ZONE.CARBON, ao: .55, flip: up, mirror: false });
    emitSurface(mesh, floor, ws, linspace(.44, 1, 7), { zone: ZONE.TRIM, ao: .3, flip: up, mirror: false });
  }
  const onHousing = (s, w, lift) => {
    const e = ghEvalAtSW(s, Math.abs(w)), n = w < 0 ? [e.n[0], -e.n[1], e.n[2]] : e.n;
    return { p: vAdd([s, w, e.h], vScale(n, lift)), n };
  };
  const ribbon = (line, half, lift, closed) => {
    const n = line.length, rows = line.map((q, i) => {
      const f = onHousing(...q, lift), A = line[closed ? (i + n - 1) % n : Math.max(0, i - 1)], B = line[closed ? (i + 1) % n : Math.min(n - 1, i + 1)];
      const side = vNorm(vCross(f.n, [B[0] - A[0], B[1] - A[1], 0]));
      return [-half, half].map(k => mesh.v(vAdd(f.p, vScale(side, k)), f.n, ZONE.TRIM, .2));
    });
    for (let i = 0; i + (closed ? 0 : 1) < n; i++) { const a = rows[i], c = rows[(i + 1) % n]; mesh.quad(a[0], c[0], c[1], a[1]); }
  };
  // The joint between the cowl and the apron under the glass runs out from the trough's corners.
  for (const sign of [1, -1]) ribbon(linspace(0, 1, 16).map(t => {
    const w = lerp(.0650, .1160, t);
    return [cowlJoint.eval(w), sign * w];
  }), .0008, .0003, false);

  // The latch on the tongue: a tapered bezel round two dark wells, with the lever standing in the front one.
  const track = (s0, r0, s1, r1) => {                    // two rounded ends of different width, joined straight
    const out = [], corner = .75;
    for (const [s, r, from] of [[s0, r0, .5], [s1, r1, -.5]]) for (const k of linspace(0, 1, 15)) {
      const a = Math.PI * (from + k), c = Math.cos(a), q = Math.sin(a), e = corner;
      out.push([s + (from > 0 ? r : -r) + r * Math.sign(c) * Math.abs(c) ** e, r * Math.sign(q) * Math.abs(q) ** e]);
    }
    return out.flatMap((p, i) => { const q = out[(i + 1) % out.length], n = Math.max(1, Math.round(Math.hypot(q[0] - p[0], q[1] - p[1]) / .006)); return linspace(0, 1, n + 1).slice(0, -1).map(k => [lerp(p[0], q[0], k), lerp(p[1], q[1], k)]); });
  };
  const fill = (loop, lift, zone) => {
    const v = loop.map(q => { const f = onHousing(...q, lift); return mesh.v(f.p, f.n, zone, .3); });
    const c = loop.reduce((m, q) => [m[0] + q[0] / loop.length, m[1] + q[1] / loop.length], [0, 0]), f = onHousing(...c, lift), m = mesh.v(f.p, f.n, zone, .3);
    for (let i = 0; i < v.length; i++) mesh.tri(m, v[(i + 1) % v.length], v[i]);
  };
  const bead = (loop, r, zone) => emitSmoothTube(mesh, [...loop, loop[0]].map(q => onHousing(...q, r * .35).p), oval(r, r), { nSect: 8, zone, ao: .9, mirror: false, capStart: false, capEnd: false, refUp: [0, 0, 1] });
  ribbon(track(-1.8447, .0128, -1.7027, .0177), .0013, .0003, true);
  bead(track(-1.8421, .0106, -1.7053, .0153), .0011, ZONE.METAL);
  for (const well of [track(-1.8356, .0082, -1.7654, .0113), track(-1.7560, .0128, -1.7110, .0131)]) { fill(well, .0003, ZONE.TRIM); bead(well, .0009, ZONE.METAL); }
  const lever = (rows) => {                              // rows: s, height over the housing, depth along the arc
    const spine = rows.map(([s, h]) => { const f = onHousing(s, 0, 0); return [s, -.0015, f.p[2] + h]; });
    const depth = pchipPts(rows.map((r, i) => [i / (rows.length - 1), r[2] / 2]));
    const c = [0, 1, 2].map(k => pchipPts(spine.map((p, i) => [i / (spine.length - 1), p[k]])));
    emitSmoothTube(mesh, linspace(0, 1, 14).map(u => c.map(q => q.eval(u))), (u, phi) => [.0024 * Math.cos(phi), depth.eval(u) * Math.sin(phi)],
      { nSect: 12, zone: ZONE.TRIM, ao: .9, mirror: false, refUp: [0, 1, 0] });
  };
  lever([[-1.838, -.002, .009], [-1.829, .0065, .009], [-1.815, .0130, .0075], [-1.800, .0165, .0055], [-1.785, .0180, .0016]]);
  lever([[-1.814, -.002, .006], [-1.8105, .0055, .0055], [-1.802, .0105, .005], [-1.790, .0122, .005], [-1.779, .0102, .0055], [-1.772, .005, .006], [-1.769, -.002, .007]]);

  // Arm: from the spindle up to its ride height, then along the screen to the knuckle.
  // Seen from the side (003 and 004) both the arm and the blade are deep, thin fairings. A fairing is ruled between its upper and its lower edge.
  const fairing = (rows, half, zone, n, ao = .85) => {       // rows: u, upper s and h, lower s and h
    const c = [1, 2, 3, 4].map(k => pchipPts(rows.map(r => [r[0], r[k]]))), u0 = rows[0][0], u1 = rows.at(-1)[0];
    const surf = analyticSurface((u, phi) => {
      const x = clamp(u, u0, u1), [s1, h1, s0, h0] = c.map(q => q.eval(x)), v = Math.sin(phi), e = Math.cos(phi), y = .5 + .5 * Math.sign(v) * Math.abs(v) ** .8;
      return [lerp(s0, s1, y), half(x) * Math.sign(e) * Math.abs(e) ** .55, lerp(h0, h1, y)];
    }, 1e-3, 1e-3);
    const f = surf.frame(lerp(u0, u1, .6), .01);
    emitSurface(mesh, surf, linspace(u0, u1, n), linspace(0, TAU, 17), { zone, ao, flip: f.n[1] < 0, mirror: false });
    for (const u of [u0, u1]) {
      const ring = linspace(0, TAU, 17).slice(0, -1).map(p => surf.frame(u, p).p), m = ring.reduce((q, r) => vAdd(q, vScale(r, 1 / ring.length)), [0, 0, 0]);
      // The bent arm's ends are oblique. Use the plane of this ring,
      // oriented towards the free end, for the cap's shading normal.
      const [s1, h1, s0, h0] = c.map(q => q.eval(u));
      const inside = surf.frame(lerp(u, (u0 + u1) / 2, .01), 0).p;
      const end = vNorm([h1 - h0, 0, s0 - s1]);
      const nn = vDot(end, vSub(m, inside)) >= 0 ? end : vScale(end, -1);
      const c0 = mesh.v(m, nn, zone, ao), ids = ring.map(r => mesh.v(r, nn, zone, ao));
      for (let i = 0; i < ids.length; i++) { const q = ids[(i + 1) % ids.length]; mesh.tri(c0, u === u0 ? q : ids[i], u === u0 ? ids[i] : q); }
    }
  };
  const parked = mesh.curPart;
  mesh.curPart = PKG.PART.WIPER_ARM;
  fairing([[-.06, -1.6270, .6400, -1.5900, .6400], [0, -1.6307, .6571, -1.5844, .6612], [.06, -1.6353, .6736, -1.5768, .6715], [.11, -1.6330, .6866, -1.5652, .6833], [.16, -1.6280, .6945, -1.5520, .6930],
    [.21, -1.6198, .7007, -1.5400, .7003], [.30, -1.5685, .7233, -1.5150, .7145], [.40, -1.5086, .7490, -1.4790, .7320], [.52, -1.4248, .7845, -1.4130, .7590], [.64, -1.3404, .8172, -1.3340, .7925],
    [.76, -1.2554, .8510, -1.2483, .8278], [.86, -1.2040, .8712, -1.1937, .8506], [.90, -1.1834, .8793, -1.1851, .8529], [.93, -1.1730, .8827, -1.1765, .8505], [.96, -1.1627, .8818, -1.1690, .8465],
    [.98, -1.1524, .8760, -1.1625, .8432], [1, -1.1386, .8686, -1.1555, .8413], [1.03, -1.1172, .8590, -1.1427, .8440]], u => lerp(.0052, .0042, clamp(u / .4, 0, 1)), ZONE.CARBON, 90);
  mesh.curPart = PKG.PART.WIPER_BLADE;
  const blade = [[-1.4735, .7094], [-1.3828, .7478], [-1.3107, .7792], [-1.2471, .8062], [-1.1645, .8390], [-1.1070, .8629], [-1.0128, .8970], [-.9422, .9212], [-.8680, .9425]];
  const foot = pchipPts(blade), crown = pchipPts([[-1.4735, .7110], [-1.4651, .7227], [-1.4551, .7325], [-1.4467, .7380], [-1.4181, .7550], [-1.3777, .7728], [-1.3065, .8022], [-1.2383, .8302], [-1.1937, .8488], [-1.1382, .8691],
    [-1.0943, .8855], [-1.0408, .9050], [-.9871, .9229], [-.9331, .9399], [-.9114, .9453], [-.8978, .9466], [-.8843, .9464], [-.8740, .9452], [-.8680, .9432]]);
  fairing(linspace(-1.4735, -.8680, 60).map(s => [s, s, crown.eval(s), s, Math.min(foot.eval(s), crown.eval(s) - .0006)]), () => .0027, ZONE.CARBON, 53);
  // Extrude the rubber along the glass normal to the underside of the
  // backing strip. Both ends of a rib stay in one moving section.
  const ribs = 38;
  fairing(linspace(RUBBER_HEEL, RUBBER_TIP, ribs).map(s => {
    const { h, n } = ghEvalAtSW(s, 0);
    const lip = h - GLASS_SINK + .00016;
    let z = s, top;
    for (let i = 0; i < 5; i++) {
      top = foot.eval(clamp(z, -1.4735, -.868)) + .002;
      z = s + (top - lip) * n[0] / n[2];
    }
    return [s, z, top, s, lip];
  }), () => .0017, ZONE.TRIM, ribs, .5);
  mesh.curPart = parked;
}

// The carbon strip and fasteners around the engine cover, seen in 005, 007, 008 and 013.
function addTailJoints(mesh) {
  const on = (s, w) => ghEvalAtSW(s, w);
  const line = (points, step, half) => {
    const width = pchipPts(points), s0 = points[0][0], s1 = points.at(-1)[0];
    const path = linspace(s0, s1, Math.ceil((s1 - s0) / step) + 1).map(s => on(s, width.eval(s))), vStart = mesh.vertexCount, iStart = mesh.i.length;
    const rows = path.map((f, i) => {
      const side = vNorm(vCross(f.n, vSub(path[Math.min(i + 1, path.length - 1)].p, path[Math.max(i - 1, 0)].p)));
      return [-1, 1].map(k => mesh.v(vAdd(f.p, vAdd(vScale(side, k * half), vScale(f.n, .00022))), f.n, ZONE.TRIM, .3));
    });
    for (let i = 1; i < rows.length; i++) mesh.quad(rows[i - 1][0], rows[i][0], rows[i][1], rows[i - 1][1]);
    mesh.mirrorRange(vStart, iStart);
  };
  line([[1.300, .2050], [1.400, .1970], [1.498, .1895], [1.575, .1848], [1.660, .1788], [1.705, .1769], [1.750, .1746], [1.795, .1722], [1.846, .1692], [1.930, .1661], [1.990, .1641], [2.060, .1605], [2.140, .1553]], .012, .0007);
  line([[1.8758, .1066], [1.8800, .1120], [1.8920, .1246], [1.9056, .1378], [1.9191, .1511], [1.9335, .1658]], .004, .0006);
  for (const [s, w] of [[.042, .179], [.131, .186]]) {
    addStud(mesh, s, on(s, w).v, [[.0030, -.00035, ZONE.TRIM], [.0030, .0003, ZONE.TRIM], [.0025, .00046, ZONE.METAL], [.0012, .00046, ZONE.TRIM], [0, .00042, ZONE.TRIM]]);
  }
  for (const [s, w] of [[1.4113, .1865], [1.6630, .1692], [1.9102, .1563], [1.8757, .1222]]) {
    addStud(mesh, s, on(s, w).v, [[.0046, .00025, ZONE.TRIM], [.0042, .0004, ZONE.TRIM], [.0014, .0004, ZONE.TRIM], [.0012, -.0004, ZONE.METAL], [0, -.0004, ZONE.METAL]]);
  }
}

function addGreenhouse(mesh, glazing = mesh) {
  mesh.label('masterCanopyAndCoaming');
  const footprint = addMasterCanopyAndCoaming(mesh, glazing);
  mesh.label('spine');
  addSpine(mesh, (s, w) => ghEvalAtSW(s, w).h, footprint);
  mesh.label('tailJoints');
  addTailJoints(mesh);
  mesh.label('swanNeckMirrors');
  addSwanNeckMirrors(mesh);
  mesh.label('centreWiper');
  addCentreWiper(mesh);
}

export { MIRROR_RADIUS, addGreenhouse, ghEvalAtSW, deckCourses, windscreenTrim };
