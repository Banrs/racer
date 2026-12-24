// What stands in the front wheel's wake ahead of the floor: the thick lip over the mouth of each tunnel, and the tray between the
// monocoque and the vane, whose outer end sweeps up into the vane's front edge. Car frame [s aft, w right, h up]; tables in mm.
import { ZONE } from '../../carslot.js';
import { cubicPts, emitLattice, lerp, linspace, pchipPts, sstep, vAdd, vCross, vLen, vLerp, vNorm, vScale, vSub } from './cad.js';
import { curveThrough, mix } from './carbonDetails.js';
import { MOUTH, halfGauge, section } from './floorMould.js';
import { border, foilSection, loft, sheet, spaced } from './rearShapes.js';
import { insideVane, vaneFront } from './sideCarbon.js';

const metres = row => row.map(x => x / 1000);

// ---- Lip over the mouth -----------------------------------------------------------------------------------------------
// The roof of the tunnel starts as a round hump, level from the monocoque out to w 590, whose outer corner rolls down until it runs
// out into the wall; under the monocoque's chine it runs out the same way. LIP gives its height above the middle of the skin by the
// rail. 001 shows its crest from ahead and 006 its outline from behind: at s -770 the two agree within 2 mm.
const LIP = pchipPts([
  [3.2, 3.7], [3.45, 8], [3.8, 25], [4.15, 40], [4.5, 43.5], [5, 42.2], [6, 41.7], [6.75, 41.2], [7, 40.8], [7.25, 38.4], [7.5, 34.4], [7.75, 27], [8, 21],
  [8.4, 19], [8.7, 16.5], [9, 12], [9.35, 3.7],
].map(([q, h]) => [q, h / 1000]));
const NOSE = 12; // points round its front

const lipShape = q => {
  const edge = MOUTH.at.eval(q), high = LIP.eval(q), skin = halfGauge(edge);
  return { edge, high, skin, run: 2.8 * high + .004, behind: t => lerp(high, skin - .0006, sstep(0, 1, t)) };
};
const above = (s, q, height) => { const { p, n } = section(s)(q); return vAdd(p, vScale(n, height)); };

// Section of the lip at the rail q: from the tunnel's ceiling round the front to the crest, and down to the skin behind.
function lipSection(q) {
  const { edge, high, skin, run, behind } = lipShape(q), middle = (high - skin) / 2, round = (high + skin) / 2, reach = .35 * high + .0020;
  const front = linspace(-Math.PI / 2, Math.PI / 2, NOSE).map(a => above(edge - reach * Math.cos(a), q, middle + round * Math.sin(a)));
  return [above(edge + .012, q, -skin + .0004), ...front, ...[.12, .28, .46, .64, .82, 1].map(t => above(edge + run * t, q, behind(t)))];
}

// The lip's upper side at the station s behind its crest.
function onLip(s, q) {
  const { edge, run, behind } = lipShape(q);
  return above(s, q, behind(Math.max(0, (s - edge) / run)));
}

function addMouthLip(mesh) {
  const rails = spaced(q => [1, NOSE / 2, NOSE, NOSE + 3].map(k => lipSection(q)[k]), 3.2, 9.35, .0004, .06);
  emitLattice(mesh, rails.map(lipSection), { zone: ZONE.CARBON, ao: .8, flip: true });
}

// ---- Tray -------------------------------------------------------------------------------------------------------------
// Its nose and its ridge, from the inner end outwards: [nose s, w, h, ridge s, w, h, share of the section's height]. The nose runs
// aft beside the vane and up the outer corner of the vane's front edge, the ridge up the inner one, so that the tray's upper side
// becomes the front face of that edge. Solved from 001, 002 and 009; 005 gives the plan.
const TRAY = [
  [-1690, 441, 74, -1587, 443, 66, .25], [-1694, 449, 86, -1500, 454, 57, .55], [-1698, 464, 91, -1413, 470, 49, .95], [-1700, 484, 86, -1345, 485, 45.5, 1.05],
  [-1700, 512, 78, -1291, 512, 48, 1], [-1690, 548, 65, -1279, 547, 57.5, .85], [-1640, 568, 60, -1278, 564, 62, .7], [-1540, 576.5, 57.5, -1277, 573, 64.5, .55],
  [-1443, 580, 56, -1274, 579, 65.7, .42], [-1373, 585.5, 56, -1271, 583.5, 67.2, .3], [-1325, 590.5, 57, -1268, 587, 69.2, .2], [-1290, 595.7, 59.3, -1265, 588.4, 73, .12],
  [-1277, 600.7, 65, -1262.5, 588.6, 79, .08], [-1267.5, 603.7, 76, -1259.5, 588.5, 86, .08],
];
const ON_VANE = [.092, .108, .130, .170, .224, .290, .355, .420, .480, .530].map(h => { // the rows on the vane's front edge
  const { outer, inner } = vaneFront(h);
  return [...outer, ...inner, .08];
});
const TRAY_SHAPE = foilSection({ chord: 420, r: 1.6, at: [0, .004, .02, .08, .2, .38, .6, .82, 1] }, { top: [-20, -82, -48, -20, -7], bottom: [44, 110, 70, 30, 13] });
// The vane's front edge by the same points, from the inner corner over the front to the outer one and back inside the vane: mm from
// the outer corner and ahead. Its sides stand .3 mm clear of the faces that start inside them.
const WIDE = 17, EDGE_SHAPE = [
  [17.3, -1.2], [17.3, 0], [17.1, 1], [16.4, 1.9], [15.2, 2.5], [12.5, 2.9], [8.5, 3], [4.5, 2.9], [1.8, 2.5], [.6, 1.9], [-.1, 1], [-.3, 0], [-.3, -1.2],
  [.4, -3], [2, -4], [5, -4], [8.5, -4], [12, -4], [15, -4], [16.6, -3], [17.3, -1.2],
].map(([across, ahead]) => [across / WIDE, ahead / 1000]);

const tray = (() => {
  const rows = [...TRAY.map(row => [...metres(row.slice(0, 6)), row[6]]), ...ON_VANE], along = [0];
  for (let i = 1; i < rows.length; i++) along.push(along[i - 1] + [0, 3].reduce((sum, k) => sum + vLen(vSub(rows[i].slice(k, k + 3), rows[i - 1].slice(k, k + 3))) / 2, 0));
  const curves = rows[0].map((_, k) => cubicPts(rows.map((row, i) => [along[i], row[k]])));
  const flat = along[5], turned = along[13]; // between these two the section turns from the tray's into that of the vane's edge
  return { along, end: along.at(-1), line: v => curves.map(c => c.eval(v)), slope: v => curves.map(c => c.deriv(v)), turn: v => sstep(flat, turned, v) };
})();
const ridge = v => tray.line(v).slice(3, 6);

// Point j of the section at v, on the skin.
function trayPoint(v, j) {
  const line = tray.line(v), slope = tray.slope(v), nose = line.slice(0, 3), chord = vSub(line.slice(3, 6), nose), turn = tray.turn(v);
  const square = vNorm(vCross(chord, vAdd(slope.slice(0, 3), slope.slice(3, 6)))), up = vNorm(vLerp([0, 0, 1], square, turn));
  const [x, y] = mix(TRAY_SHAPE[j], EDGE_SHAPE[j], turn), high = y * lerp(line[6], 1, turn);
  return vAdd(vAdd(nose, vScale(chord, x)), vScale(up, high));
}

function trayRing(v) {
  const last = TRAY_SHAPE.length - 1, step = 1e-4, a = Math.max(0, v - step), b = Math.min(tray.end, v + step);
  const ring = TRAY_SHAPE.map((_, j) => trayPoint(v, j));
  return ring.map((p, j) => {
    const round = vSub(ring[j === last ? 1 : j + 1], ring[j ? j - 1 : last - 1]);
    return { p, n: vNorm(vCross(vSub(trayPoint(b, j), trayPoint(a, j)), round)) };
  });
}

// Behind the ridge, from the row where it leaves it, the tray falls to a rear edge that crosses to the vane and turns up in a round
// corner against its inner face (009; 005 gives the plan).
const LEAVES = 3, MEETS = 11, UPPER = [590.2, 76], LOWER = [617.5, 49.4];
const REAR = [[-1345, 485, 45.5], [-1277, 513, 45.2], [-1212, 548, 45], [-1182, 566, 44.2], [-1172, 578, 43.2], [-1167, 588, 41.4], [-1165, 597, 39.2], [-1158, 603.2, 37.8],
  [-1145, 608.2, 37.8], [-1129, 612.7, 39.6], [-1117, 616, 43.3]];

// Point on the vane's inner face at the fraction t of the way from UPPER to LOWER.
function downVane(t) {
  const [w, h] = [0, 1].map(k => lerp(UPPER[k], LOWER[k], t) / 1000);
  return [border(s => insideVane(s, h).p[1] < w, -1.275, -1.100), w, h];
}
const rearEdge = curveThrough([...REAR, downVane(1).map(x => x * 1000)]);
// Where it would run into the vane, the tray lies against it.
const besideVane = ([s, w, h]) => [s, Math.min(w, insideVane(s, h).p[1] - .0002), h];

function addTray(mesh) {
  const rings = spaced(v => [0, .4, 1].map(x => vLerp(tray.line(v).slice(0, 3), ridge(v), x)), 0, tray.end, .0004, .05);
  loft(mesh, rings.map(trayRing), { ao: .75 });
  const ends = x => [ridge(lerp(tray.along[LEAVES], tray.along[MEETS], x)), rearEdge(x * rearEdge.end)], down = linspace(0, 1, 6), last = down.length - 1;
  const rows = spaced(ends, .06, 1, .0003, .03).map(x => down.map(t => besideVane(x === 1 ? downVane(t) : vLerp(...ends(x), t))));
  sheet(mesh, rows, { half: ([, , h]) => lerp(.0013, .0006, sstep(.058, .072, h)), ao: .6, open: (i, j, k, l) => j === last && l === last });
}

export { addMouthLip, addTray, onLip };
