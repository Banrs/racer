// Upper rear wing and its two rolled carbon returns, in the car's [s,w,h] frame.
import { ZONE } from '../../carslot.js';
import { PKG } from './package.js';
import { deckHeight, tailStation } from './sidepod.js';
import { analyticSurface, clamp, cubicPts, emitSurface, emitSweep, emitWing, lerp, linspace, sstep5, vNorm } from './cad.js';

// Transverse pivot retained inside the overlap between the fixed nose and the moving element.
const REAR_WING_PIVOT = [0, .740, 2.240];

// Half span, stations of the nose, slot and tail, then nose and tail height.
// The centre crown in 009 flattens well before either support. Let the wing
// sweep forward continuously from there into the raked plates seen in 004.
const upper = [
  [0,     2.153, 2.244, 2.429, .724, .819],
  [.110,  2.152, 2.243, 2.428, .715, .813],
  [.265,  2.145, 2.236, 2.423, .689, .790],
  [.430,  2.139, 2.230, 2.417, .687, .786],
  [.660,  2.129, 2.220, 2.406, .685, .781],
  [.773,  2.124, 2.216, 2.400, .683, .777],
  [.865,  2.120, 2.212, 2.394, .679, .768],
  [.915,  2.117, 2.209, 2.390, .673, .754],
  [.944,  2.115, 2.207, 2.387, .664, .737],
];
const bySpan = upper[0].slice(1).map((_, col) => cubicPts(upper.map(row => [row[0], row[col + 1]]), 0));
function topSection(w, aft) {
  const [nose, seam, tail, low, high] = bySpan.map(curve => curve.eval(w));
  // The aft foil's rounded nose sits beneath the lip of the forward foil.
  // From 007 its underside is a band; there is no daylight stripe across it.
  const split = lerp(low, high, .24);
  return aft ? [seam - .002, w, split - .010, tail, w, high]
    : [nose, w, low, seam, w, split + .004];
}

// At each course: [s,w,h] of the nose and tail of one foil. Both rake
// forward as they descend in 004. The aft rim stands OUTBOARD of the
// forward blade in 009; the far end of the wing in 006 shows the open slot.
const foreReturn = [
  [2.112,.970,.644, 2.198,.966,.665], [2.106,.990,.602, 2.189,.983,.625],
  [2.092,1.000,.513, 2.174,.993,.522], [2.080,1.001,.459, 2.162,.995,.462],
  [2.067,.991,.416, 2.150,.984,.416], [2.055,.966,.363, 2.142,.963,.363],
  [2.039,.955,.257, 2.127,.955,.257], [2.027,.948,.178, 2.113,.951,.178],
];
const aftReturn = [
  [2.203,.970,.651, 2.383,.969,.714], [2.197,.991,.616, 2.374,.991,.675],
  [2.187,1.001,.558, 2.360,1.005,.616], [2.177,1.006,.501, 2.339,1.016,.527],
  [2.167,1.005,.452, 2.323,1.014,.462], [2.158,.996,.414, 2.309,1.002,.414],
  [2.151,.979,.360, 2.291,.987,.355], [2.133,.970,.257, 2.263,.980,.257],
  [2.119,.966,.178, 2.241,.974,.178],
];
const shelf = [
  [2.151,.998,.416, 2.309,1.002,.414],
  [2.134,.981,.389, 2.313,.966,.407], [2.146,.878,.365, 2.294,.871,.389],
  [2.168,.706,.334, 2.271,.677,.352],
];

// 004 sees a rounded crest ahead of the extreme aft station. 007 sees
// the face turning down behind it. A knife edge raised to the 009 skyline
// put the full height at the wrong end of the chord.
const aftCamber = cubicPts([[0,0], [.25,.011], [.55,.024], [.70,.032], [.78,.025],
  [.91,.003], [1,-.020]]);
const aftBend = (section, x) => aftCamber.eval(x) * Math.max(0, section.up[2]) ** 2
  * lerp(1, .24, sstep5(.10, .44, section.le[1]));

function loft(mesh, rows, { part = 0, thickness, camber, capStart = true, capEnd = true, sectionBend }) {
  const d = [0];
  for (let i = 1; i < rows.length; i++) {
    d.push(d.at(-1) + Math.hypot(...rows[i].map((value, j) => value - rows[i-1][j])));
  }
  const rails = rows[0].map((_, j) => cubicPts(rows.map((p, i) => [d[i], p[j]])));
  const stops = [0];
  for (let i = 1; i < rows.length; i++) stops.push(...linspace(d[i-1], d[i], Math.max(3, Math.ceil((d[i]-d[i-1])/.013))).slice(1));
  const sections = stops.map(t => {
    const r = rails.map(c => c.eval(t));
    const dh = rails[2].deriv(t) + rails[5].deriv(t);
    const dw = rails[1].deriv(t) + rails[4].deriv(t);
    const centre = rows[0][1] === 0 ? sstep5(0, .085, r[1]) : 1;
    const up = vNorm([0, -centre * dh, dw]);
    const vertical = sstep5(.12,.90,Math.abs(up[1]));
    return { le:r.slice(0,3), te:r.slice(3), up, thickness:lerp(thickness,.009,vertical),
      camber:lerp(camber,.0015,vertical), teThick:.0023 };
  });
  return emitWing(mesh, sections, { zone:ZONE.CARBON, part, capStart, capEnd, nChord:30, sectionBend });
}

// 006 and 007 see daylight all the way down the slot to a short carbon
// sill. Below it both blades form ONE rounded foot. Continue the two actual
// foil skins around its outside and close only the exposed end of the slot.
function addFoot(mesh, frontFoil, backFoil) {
  const fore = frontFoil.endRing, aft = backFoil.endRing;
  const nose = (aft.length - 1) / 2;
  const a = nose - 3, b = nose + 3;
  const joined = (f, r) => [...r.slice(0, a + 1), ...f, ...r.slice(b)];
  const rim = joined(fore, aft), previous = joined(frontFoil.previousRing, backFoil.previousRing);
  const le = fore[nose], te = aft[0];
  const leadingIndex = a + 1 + nose;
  const sections = linspace(0, 1, 23).map(t => {
    const ring = rim.map(([s, w, h], k) => {
      const x = clamp((s - le[0]) / (te[0] - le[0]), 0, 1);
      const face = k <= leadingIndex ? 1 : -1;
      const footW = lerp(.941, .969, x) + face * (.0013 * x + .0055 * Math.sin(Math.PI * Math.sqrt(x)));
      const round = t ** 6;
      const [ps, pw, ph] = previous[k], step = .088 / (ph - h);
      const ds = (s - ps) * step, dw = (w - pw) * step;
      return [s + t * lerp(ds, -lerp(.020, .031, x), t) + (.003 * (1-x) - .011 * x) * round,
        w + t * lerp(dw, footW - w, t), h - .088 * t + round * (.004 * (1-x) ** 8 + .009 * x ** 8)];
    });
    return { ring, le:ring[leadingIndex], te:ring[0] };
  });
  emitWing(mesh, sections, { zone:ZONE.CARBON, capStart:false });

  const vs = mesh.vertexCount, ix = mesh.i.length;
  const sill = [fore[0], ...aft.slice(a, b + 1), fore.at(-1)];
  const verts = sill.map(p => mesh.v(p, [0, 0, 1], ZONE.CARBON));
  // Fan from the fore trailing edge, one triangle for each exposed nose segment.
  for (let i = 1; i < verts.length - 1; i++) mesh.tri(verts[0], verts[i+1], verts[i]);
  mesh.mirrorRange(vs, ix);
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
    return [lerp(tailStation(footS, w), lerp(forward,trailing,q), t), w, lerp(h0,h1,t)];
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
  const foreFoot = loft(mesh, [...fore,...foreReturn], {thickness:.018,camber:-.003,capStart:false,capEnd:false});
  loft(mesh, aft, {thickness:.016,camber:-.012,capStart:false,part:PKG.PART.REAR_FLAP,sectionBend:aftBend});
  const aftFoot = loft(mesh, [...fixed,...aftReturn], {thickness:.016,camber:-.012,capEnd:false,sectionBend:aftBend});
  addFoot(mesh, foreFoot, aftFoot);
  loft(mesh, shelf, {thickness:.014,camber:.003});
  addSupport(mesh,false);
  addSupport(mesh,true);
  // The small stay is visible across the daylight gap in 003, 006 and 009.
  const pin = [[2.041,.971,.483], [2.061,.986,.483], [2.096,1.001,.483]];
  emitSweep(mesh, pin, (_, a) => [.0035 * Math.cos(a), .0035 * Math.sin(a)],
    { zone:ZONE.METAL, nSect:16 });
}

export { addTailWing, REAR_WING_PIVOT };
