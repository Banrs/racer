// Upper rear wing and its two rolled carbon returns, in the car's [s,w,h] frame.
import { ZONE } from '../../carslot.js';
import { PKG } from './package.js';
import { deckHeight } from './sidepod.js';
import { analyticSurface, clamp, emitSurface, emitWing, lerp, linspace, pchipPts, sstep5, vNorm } from './cad.js';

// Transverse pivot retained inside the overlap between the fixed nose and the moving element.
const REAR_WING_PIVOT = [0, .734, 2.209];

// Half span, three plan edges in 005 (fore, slot, aft), lower and upper
// projected edges in 009. The thin slotted section between them is inferred.
const upper = [
  [0,     2.153, 2.244, 2.429, .724, .819],
  [.085,  2.152, 2.242, 2.428, .720, .815],
  [.140,  2.151, 2.241, 2.427, .709, .808],
  [.240,  2.146, 2.236, 2.424, .688, .793],
  [.380,  2.141, 2.232, 2.419, .686, .786],
  [.560,  2.131, 2.222, 2.408, .686, .782],
  [.700,  2.120, 2.212, 2.396, .684, .778],
  [.773,  2.113, 2.204, 2.388, .682, .775],
  [.830,  2.108, 2.198, 2.382, .679, .771],
  [.870,  2.102, 2.190, 2.375, .677, .765],
  [.911,  2.094, 2.182, 2.365, .674, .752],
  [.942,  2.085, 2.174, 2.354, .667, .735],
];
const bySpan = upper[0].slice(1).map((_, col) => pchipPts(upper.map(row => [row[0], row[col+1]])));
function topSection(w, aft) {
  const [nose, seam, tail, low, high] = bySpan.map(curve => curve.eval(w));
  const split = lerp(low, high, .27);
  return aft ? [seam + .003, w, split + .003, tail, w, high]
    : [nose, w, low, seam - .004, w, split - .002];
}

// Each terminal course is a real longitudinal chord. In 004 the forward
// blade ends high in front of the broader, lower rear plate. The shoulder
// depth and obscured parts of the lower courses are bounded by 005 and 009.
const foreReturn = [
  [2.085,.968,.652, 2.176,.965,.678], [2.089,.990,.624, 2.180,.984,.658],
  [2.099,1.002,.582, 2.189,.994,.608], [2.103,1.007,.503, 2.189,.997,.520],
  [2.096,1.005,.418, 2.174,.995,.428], [2.076,1.000,.338, 2.155,.987,.342],
  [2.057,.993,.258, 2.133,.978,.259], [2.038,.982,.187, 2.114,.967,.195],
  [2.041,.980,.173, 2.101,.965,.176],
];
const aftReturn = [
  [2.179,.969,.685, 2.353,.964,.712], [2.183,.984,.665, 2.352,.974,.679],
  [2.189,.993,.636, 2.350,.983,.640], [2.194,1.004,.573, 2.347,.990,.558],
  [2.192,1.011,.503, 2.341,.993,.490], [2.176,1.011,.426, 2.332,.987,.414],
  [2.155,1.003,.348, 2.310,.978,.344], [2.132,.994,.269, 2.282,.970,.266],
  [2.100,.984,.181, 2.254,.962,.178], [2.077,.974,.106, 2.231,.953,.110],
  [2.071,.970,.088, 2.217,.950,.092], [2.073,.970,.083, 2.205,.950,.084],
];
const shelf = [
  [2.165,1.007,.418, 2.333,.987,.414],
  [2.134,.981,.389, 2.313,.966,.407], [2.146,.878,.365, 2.294,.871,.389],
  [2.168,.706,.334, 2.271,.677,.352],
];

function loft(mesh, rows, { part = 0, thickness, camber, capStart = true, chord = 30 }) {
  const d = [0];
  for (let i = 1; i < rows.length; i++) {
    d.push(d.at(-1) + Math.hypot(...rows[i].map((value, j) => value - rows[i-1][j])));
  }
  const rails = rows[0].map((_, j) => pchipPts(rows.map((p, i) => [d[i], p[j]])));
  const sample = t => rails.map(c => c.eval(clamp(t, 0, d.at(-1))));
  const stops = [0];
  for (let i = 1; i < rows.length; i++) stops.push(...linspace(d[i-1], d[i], Math.max(3, Math.ceil((d[i]-d[i-1])/.013))).slice(1));
  const sections = stops.map(t => {
    const r = sample(t), a = sample(t-.0005), b = sample(t+.0005);
    const centre = rows[0][1] === 0 ? sstep5(0, .075, r[1]) : 1;
    const up = vNorm([0, centre * (a[2]+a[5]-b[2]-b[5]), b[1]+b[4]-a[1]-a[4]]);
    const vertical = sstep5(.12,.90,Math.abs(up[1]));
    return { le:r.slice(0,3), te:r.slice(3), up, thickness:lerp(thickness,.009,vertical),
      camber:lerp(camber,.0015,vertical), teThick:.0023 };
  });
  emitWing(mesh, sections, { zone:ZONE.CARBON, part, capStart, nChord:chord });
}

function addSupport(mesh, outer) {
  // 005 locates the teardrop feet and the outboard cant. 004 shows the
  // tall leading shoulder of each support crossing the fixed fore element.
  const heel = outer ? [1.996,.785] : [1.921,.138];
  const toe = outer ? [2.123,.810] : [2.126,.138];
  const headW = outer ? .834 : .138;
  const forward = outer ? 2.020 : 1.948;
  const trailing = topSection(headW, false)[3] - .005;
  const top = outer ? .724 : .758;
  const halfWidth = outer ? .035 : .020;
  const pylon = analyticSurface((t, phi) => {
    const q = (1 - Math.cos(phi)) / 2, side = Math.sin(phi);
    const footS = lerp(heel[0], toe[0], q), footW = lerp(heel[1], toe[1], q);
    const width = lerp(.0045, halfWidth, (1-t)**3) * (1-.66*q);
    const w = lerp(footW, lerp(heel[1],headW,q), t) + width*side;
    const h0 = deckHeight(footS, footW + halfWidth*(1-.66*q)*side) - .0007;
    const h1 = top - .019*(1-sstep5(0,.40,q)) - .009*sstep5(.76,1,q);
    return [lerp(footS, lerp(forward,trailing,q), t), w, lerp(h0,h1,t)];
  });
  emitSurface(mesh,pylon,linspace(0,1,20),linspace(0,2*Math.PI,45),{zone:ZONE.CARBON});
  const cap = analyticSurface((u,v) => {
    const a=pylon.frame(1,Math.PI*u).p,b=pylon.frame(1,-Math.PI*u).p;
    return [a[0],lerp(a[1],b[1],v),a[2]+.0015*Math.sin(Math.PI*u)*4*v*(1-v)];
  });
  emitSurface(mesh,cap,linspace(0,1,23),linspace(0,1,7),{zone:ZONE.CARBON,flip:true});
}

function addTailWing(mesh) {
  const splitW = .773;
  const fore = upper.map(row => topSection(row[0], false));
  const aft = upper.filter(row => row[0] < splitW).map(row => topSection(row[0], true));
  const fixed = upper.filter(row => row[0] > splitW).map(row => topSection(row[0], true));
  // The joint seen in 005 and 009 is spanwise of the support. A small
  // lateral clearance keeps the rigid flap clear of its fixed return.
  aft.push(topSection(splitW-.0018,true));
  fixed.unshift(topSection(splitW+.0018,true));
  loft(mesh, [...fore,...foreReturn], {thickness:.019,camber:-.0025,capStart:false});
  loft(mesh, aft, {thickness:.016,camber:-.005,capStart:false,part:PKG.PART.REAR_FLAP});
  loft(mesh, [...fixed,...aftReturn], {thickness:.016,camber:-.005});
  loft(mesh, shelf, {thickness:.014,camber:.003});
  addSupport(mesh,false);
  addSupport(mesh,true);
}

export { addTailWing, REAR_WING_PIVOT };
