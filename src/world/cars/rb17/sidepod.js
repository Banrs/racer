// The hollow under the door, its sill and the long blade across the slot beside it (003, 004, 006, 007, 011).
// Car frame [s aft, w right, h up] in metres; tables are in mm where they say so.
import { bezier, clamp, columns, cubicPts, emitLattice, lerp, linspace, pchipPts, sstep, sstep5, vAdd, vCross, vNorm, vScale, vSub } from './cad.js';
import { addBolt, addJoint, curveThrough, mix, mmCurve } from './carbonDetails.js';
import { panelSurface } from './body.js';
import { bar, loft, sheet, spaced } from './rearShapes.js';
import { addFence } from './fence.js';
import { addSideCarbon, insideVane } from './sideCarbon.js';
import { ZONE } from '../../carslot.js';

// ---- Hollow -------------------------------------------------------------------------------------------

// The panel `c_under` gives the outline and the lie of the hollow: u along the car, v from the painted edge down. Its wall and ledge
// really stand further in between the front wheel's vane and the fence, by the bolts and the joint in 003 and 004 and the fold in 006
// and 007, and a little further out ahead of the rear wheel. Its top row lies 1.5 mm behind the painted edge. Station, then the way
// inwards at each v of LEVELS, in mm.
const panel = panelSurface('c_under'), LEVELS = [0, .14, .26, .36, .44, .52, .60, .676];
const inward = columns([
  [-800, 1.5, 0, 0, 0, 0, 0, 0, 0], [-280, 1.5, 0, 0, 0, 0, 0, 0, 0], [-200, 1.5, 2, 3, 3, 12, 22, 16, 5],
  [-120, 1.5, 4, 7, 10, 25, 40, 28, 6], [-40, 1.5, 6, 12, 18, 38, 59, 41, 7], [40, 1.5, 7, 15, 24, 48, 66, 45, 6],
  [120, 1.5, 7, 15, 29, 57, 65, 44, 6], [220, 1.5, 7, 14, 29, 52, 58, 39, 6], [340, 1.5, 7, 12, 21, 34, 43, 31, 6],
  [480, 1.5, 6, 8, 10, 16, 27, 22, 6], [620, 1.5, 5, 4, 4, 7, 12, 11, 5], [780, 1.5, 1.2, .6, 0, 0, 0, 0, 0],
  [920, 1.5, 1.2, .6, 0, 0, 0, 0, 0], [1050, 0, -9, -20, -22, -20, -13, -6, 0], [1190, 0, -16, -35, -38, -35, -22, -10, 0],
], pchipPts, 1000);
const columnAt = s => (s + .8) / 2; // u of the station s

// Behind its front edge the hollow lies lower than the panel. Station, then how far at each v of LEVELS, in mm.
const lower = columns([
  [-800, 0, 0, 0, 0, 0, 0, 0, 0], [-560, 0, 0, 0, 0, 0, 0, 0, 0], [-500, 0, 0, 5, 8, 8, 8, 8, 8], [-430, 0, 2, 17, 25, 29, 28, 21, 15],
  [-400, 0, 2, 18, 26, 29.5, 28.5, 21.5, 15], [-360, 0, 2, 19, 27.8, 31.5, 29.8, 21.5, 13.5], [-300, 0, 2.5, 19, 29.5, 34.5, 32.5, 22.5, 11],
  [-250, 0, 2.5, 17.5, 28.8, 35, 33, 22, 9], [-200, 0, 2.5, 13.7, 23.8, 29.8, 28, 18.5, 7], [-150, 0, 1.7, 8.7, 15.8, 20, 18.7, 12, 4.3],
  [-100, 0, .8, 4, 7.4, 9.2, 8.3, 5.2, 1.8], [-50, 0, .2, 1, 1.8, 2, 1.7, 1.1, .4], [0, 0, 0, 0, 0, 0, 0, 0, 0],
], cubicPts, 1000);

const across = (curves, s, v, spline) => spline(LEVELS.map((level, k) => [level, curves[k].eval(s)])).eval(v);
function place(u, v) {
  const [s, w, h] = panel.frame(u, v).p;
  return [s, w - across(inward, s, v, pchipPts), h - across(lower, s, v, cubicPts)];
}
const hollow = {
  frame(u, v) {
    const d = 1e-3, along = vSub(place(Math.min(1, u + d), v), place(Math.max(0, u - d), v));
    const n = vNorm(vCross(along, vSub(place(u, Math.min(1, v + d)), place(u, Math.max(0, v - d)))));
    return { p: place(u, v), n: n[1] < 0 ? vScale(n, -1) : n };
  },
};

// The skin below the hollow bends down at the sill's shoulder and lands on the edge of the floor, which looks out below the blade at the
// front of the slot. Behind -210 that is a step. Ahead of it the skin runs on to the floor's free rim, which leaves the vane at its
// rear edge, and ahead of that it closes against the vane in a round (005, 006, 007, 011). Station, w and h, in mm.
const [shoulderW, shoulderH] = columns([
  [-423, 962.5, 140.5], [-405, 964.5, 141.5], [-365, 972.0, 142.5], [-319, 985.5, 136.5], [-287, 988.3, 125.8], [-246, 986.4, 116.0], [-210, 984.5, 110.0],
  [-155, 987, 101.5], [-80, 988, 85], [0, 983, 66], [90, 977, 52], [225, 976, 49], [550, 976, 50], [915, 976, 50], [1190, 976, 49],
], cubicPts, 1000);
const [footW, footH] = columns([
  [-283.6, 1013.5, 115], [-277, 1008.5, 114.6], [-270, 1004, 114], [-262, 1000.6, 113.2], [-255, 998.4, 112.3], [-247, 996.6, 111], [-238, 995.2, 109.5], [-228, 994, 107.6],
  [-210, 993, 104], [-155, 994, 88.5], [-80, 991, 67], [0, 976, 52], [90, 967, 40], [225, 964, 32], [550, 964, 30], [915, 963, 32], [1190, 962, 35],
], cubicPts, 1000);
const VANE_END = -.2836, besideVane = mmCurve([[-423, 139.5], [-405, 133], [-385, 125.5], [-360, 120], [-330, 117], [-300, 115.4], [-283.6, 115]]);
function sillFoot(s) {
  if (s >= VANE_END) return [s, footW.eval(s), footH.eval(s)];
  const h = besideVane.eval(s);
  return [s, insideVane(s, h).p[1] + .0005, h];
}

// The hollow ends on the sill along the row CUT, and at the front on a free edge: along the foot of the wall, then outwards across the
// floor to the vane. The edge is solved from 005, 006, 007 and 011, which it meets within 3 mm (006 shows all this 10 mm higher, the
// vane's lower corner too). Station in mm, v in thousandths.
const CUT = .676, SILL_START = -.4225, SILL_END = 1.19;
const frontEdge = curveThrough([[-800, 295], [-709, 304], [-625, 308], [-564, 314], [-515, 318], [-465, 319], [-427, 321], [-405, 335], [-393, 375],
  [-384.5, 440], [-386.5, 500], [-395.5, 560], [-407, 620], [-422.5, 676]]);
const sillStations = spaced(s => [...[.2, .4, .65, .85, 1].map(x => place(columnAt(s), CUT * x)), sillFoot(s)], SILL_START, SILL_END, .0002, .08);

// Section of the sill at the station s: level from the hollow to the knee, bevelled to the shoulder, and down to the foot.
const VANE_ROUND = .007; // radius of the round up the vane
function sillSection(s) {
  const [, w, h] = place(columnAt(s), CUT), [, w0, h0] = place(columnAt(s), CUT - .02), slope = (h - h0) / (w - w0);
  const width = shoulderW.eval(s), height = shoulderH.eval(s), [, footAt, low] = sillFoot(s), flat = sstep(-.21, .16, s);
  const kneeAt = lerp(w, width, lerp(.5, .55, flat)), run = kneeAt - w;
  const edge = [w, h], shoulder = [width, height], knee = [kneeAt, lerp(lerp(h, height, .39), h + run * slope - .001, flat)];
  const level = t => bezier(edge, [w + run * .4, h + run * .4 * slope], mix(knee, edge, .3), knee, t);
  const bevel = t => bezier(knee, mix(knee, edge, -.25), mix(shoulder, knee, .35), shoulder, t);
  // Ahead of the step the skin leaves the shoulder along the bevel.
  const r = VANE_ROUND * (1 - sstep(-.315, VANE_END, s)), foot = [footAt - r, low], reach = .35 * (foot[0] - width) / (width - kneeAt);
  const leave = mix([width + .0006, height - .0012], mix(shoulder, knee, -reach), 1 - sstep(-.245, -.205, s));
  const down = t => bezier(shoulder, leave, mix(shoulder, foot, .5), foot, t), up = a => [foot[0] + r * Math.sin(a), low + r * (1 - Math.cos(a))];
  const closed = r / VANE_ROUND, last = [[.62, .55], [.82, 1.05], [1, Math.PI / 2]].map(([t, a]) => mix(down(t), up(a), closed));
  return [...[0, .35, .7].map(level), ...[0, .25, .6, .92].map(bevel), ...[.04, .15, lerp(.4, .6, closed)].map(down), ...last].map(([w, h]) => [s, w, h]);
}

// Point { p, n } of the sill's upper side at (s, w).
function onSill(s, w) {
  const D = .001, at = (s, w) => {
    const row = sillSection(s), k = row.findIndex(p => p[1] > w), [a, b] = [row[k - 1], row[k]];
    return mix(a, b, (w - a[1]) / (b[1] - a[1]));
  };
  const p = at(s, w);
  return { p, n: vNorm(vCross(vSub(at(s + D, w), p), vSub(at(s, w + D), p))) };
}

// Where the hollow's wall passes the height h at the station s.
function onWall(s, h) {
  let above = .16, below = .6;
  for (let i = 0; i < 24; i++) {
    const v = (above + below) / 2;
    if (place(columnAt(s), v)[2] > h) above = v; else below = v;
  }
  return hollow.frame(columnAt(s), above);
}

// Joint of the lower moulding: station and height in mm. Ahead of -107 the vane hides it in the photos.
const seam = mmCurve([
  [-540, 263], [-400, 262], [-300, 256], [-220, 243], [-165, 222], [-130, 201], [-107, 182], [-92, 168.5], [-75, 154], [-57, 142.4],
  [-38, 132.8], [-18, 125], [3, 118.8], [24, 113.2], [46, 108.4], [70, 104.8], [102, 101.2], [140, 98.6], [177, 97.2], [215, 96.8], [428, 96],
  [543, 96], [628, 96.7], [692, 97], [753, 98.7], [803, 102], [855, 107.7], [904, 116.8], [942, 125], [980, 138],
]);

// Point of the hollow at the fraction x of the way down from the door. t runs along the front edge from -1 to 0 and along the sill from
// 0 to 1. The lines leave the front edge square to it, so they start LEAN further aft at the door than they end there.
const LEAN = .18;
function downHollow(t, x) {
  const ahead = Math.min(t, 0), along = d => frontEdge((1 + ahead + d) * frontEdge.end), [a, b] = [along(-.001), along(0)];
  const end = t < 0 ? b : [lerp(SILL_START, SILL_END, t), CUT];
  const top = t < 0 ? lerp(-.8, SILL_START + LEAN, 1 + t) : end[0] + LEAN * (1 - sstep(0, .4, t)), third = end[1] / 3;
  const square = vNorm([b[1] - a[1], a[0] - b[0], 0]), [s, v] = mix(square, [0, -1, 0], sstep(-.2, .15, t));
  const [station, level] = bezier([top, 0], [top, third], [end[0] + s * third, end[1] + v * third], end, x);
  return hollow.frame(columnAt(station), level);
}
const ALONG_EDGE = spaced(t => [0, .2, .4, .6, .75, .9, 1].map(x => downHollow(t, x).p), -1, 0, .0003, .10);
const cheekFoot = ALONG_EDGE.map(t => downHollow(t, 1));

function addHollow(mesh) {
  const down = spaced(x => [-.6, -.3, -.15, 0, .13, .24, .36, .5, .8].map(t => downHollow(t, x).p), 0, 1, .0003, .09);
  const along = [...ALONG_EDGE, ...sillStations.slice(1).map(s => (s - SILL_START) / (SILL_END - SILL_START))];
  emitLattice(mesh, along.map(t => down.map(x => downHollow(t, x))), { zone: ZONE.CARBON, ao: .9 });
  emitLattice(mesh, sillStations.map(sillSection), { zone: ZONE.CARBON, ao: (p, i, j) => (j > 7 ? .7 : .95) });
  const onSeam = s => onWall(s, seam.eval(s));
  addJoint(mesh, spaced(s => [onSeam(s).p], -.535, .980, .0002, .06).map(onSeam));
  for (const [s, h] of [[-.0455, .1511], [.1498, .1086], [.354, .1070]]) addBolt(mesh, onWall(s, h));
  addBolt(mesh, onSill(-.2974, .9472)); // 005, 007
}

// ---- Blade --------------------------------------------------------------------------------------------

// Outer edge, then inner edge. The outer one runs almost level behind the first gusset; ahead of the rear tyre the whole blade
// turns up. The inner edge lies over the lip of the sill.
const BLADE_HALF = .00145;
const [outW, outH, inW, inH] = columns([
  [-237, 1006.5, 119.8, 991, 116], [-208, 1010.5, 114.4, 992.5, 112], [-151, 1017, 101.2, 993.3, 98.5], [-94, 1024, 88, 993.5, 86],
  [-37, 1031, 75.7, 993.6, 74], [21, 1037.8, 64.1, 993.8, 61], [78, 1043, 52.5, 994.5, 52], [136, 1045.3, 41.6, 995.5, 46.5],
  [195, 1046, 34.8, 996, 45], [260, 1046.2, 32.3, 996, 45.5], [447, 1046.2, 32.2, 996, 48.4], [740, 1046.2, 32.6, 996, 48.8],
  [960, 1046.3, 33.6, 995, 49.4], [1170, 1046.3, 35, 988, 49], [1240, 1045, 36, 972, 49],
], pchipPts, 1000);
function bladeHeight(s, w) {
  const inner = inW.eval(s), outer = outW.eval(s), t = clamp((w - inner) / (outer - inner), 0, 1), crown = lerp(.00045, .0022, sstep(-.19, .21, s));
  const level = lerp(inH.eval(s), outH.eval(s), t) + 4 * crown * t * (1 - t), rise = clamp((outer - w) / .056, 0, 1);
  return lerp(level, outH.eval(s) + .046 * (1 - (1 - rise) ** 1.85), sstep5(1.165 - .035 * rise, 1.24, s));
}
const bladeTop = (s, w) => bladeHeight(s, w) + BLADE_HALF;

function addBlade(mesh) {
  const FROM = -.236, TO = 1.24, across = [0, .16, .32, .48, .64, .82, 1];
  const point = (x, t) => {
    // Both ends of the blade are cut slightly round.
    const s = x + .006 * (2 * t - 1) ** 2 * sstep(-.205, FROM, x) - .008 * (1 - t) * sstep(1.19, TO, x), w = lerp(inW.eval(s), outW.eval(s), t);
    return [s, w, bladeHeight(s, w)];
  };
  const along = spaced(x => [0, .5, 1].map(t => point(x, t)), FROM, TO, .0002, .08);
  sheet(mesh, along.map(x => across.map(t => point(x, t))), { half: BLADE_HALF });
}

// Two gussets hold the blade off the sill: bonded flat onto it, they twist upright on the short way to the sill.
function addGussets(mesh) {
  for (const aft of [0, .373]) {
    const seat = bladeTop(.18 + aft, .996) + .0002;
    const front = t => bezier([.171, .9945, seat], [.169, .989, .0505], [.163, .982, .0540], [.159, .974, .0530], t);
    const rear = t => bezier([.196, .9945, seat], [.190, .988, .0475], [.178, .982, .0470], [.170, .974, .0460], t);
    sheet(mesh, linspace(0, 1, 9).map(t => [front(t), rear(t)].map(([s, w, h]) => [s + aft, w, h])), { half: .0009 });
  }
}

// ---- Stay ---------------------------------------------------------------------------------------------

// A thin steel rod from a socket in the body down to a small fork on the blade, beside the second gusset.
function addStay(mesh) {
  const head = [.4118, .9045, .2830], base = [.5520, .9900, bladeTop(.552, .990)];
  const foot = vAdd(base, [0, 0, .0080]), length = Math.hypot(...vSub(foot, head));
  const steel = { zone: ZONE.METAL, ends: [true, true] };
  const socket = [[-.002, .0022], [0, .0034], [.0135, .0037], [.0142, .0033], [.0145, .0026]], collar = [[.0235, .0025], [.0238, .0017]];
  const endPiece = [[length - .016, .0017], [length - .0155, .0028], [length - .004, .0028], [length + .001, .0016]];
  bar(mesh, head, foot, [...socket, ...collar, ...endPiece], 12, steel);
  // The two lugs of the fork and the pin through them.
  const lug = [[-.0065, 0], [.0065, 0], [.0062, .0075], [.0040, .0112], [0, .0125], [-.0040, .0112], [-.0062, .0075], [-.0065, 0]], SUNK = .0004;
  for (const w of [foot[1] - .0045, foot[1] + .0045]) {
    const side = w => lug.map(([s, h]) => [base[0] + s, w, h]);
    loft(mesh, [-.0011, .0011].map(d => side(w + d).map(([s, across, h]) => [s, across, bladeTop(s, w) - SUNK + h])), { zone: ZONE.METAL, crease: .7 });
  }
  bar(mesh, vAdd(foot, [0, -.0072, 0]), vAdd(foot, [0, .0072, 0]), [[0, .0026], [.0006, .0032], [.0138, .0032], [.0144, .0026]], 10, steel);
}

function addSidepods(mesh) {
  addHollow(mesh);
  addBlade(mesh);
  addGussets(mesh);
  addStay(mesh);
  addFence(mesh, bladeTop);
  addSideCarbon(mesh);
}

export { VANE_END, addSidepods, cheekFoot, sillFoot, sillStations };
