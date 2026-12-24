// Nose of the monocoque under the painted front: the narrow box behind the keel, the flanks that take the wishbones, and the front
// wall of the suspension bays. See 001, 002, 003 and 012. Car frame [s aft, w right, h up] in metres.
import { MOUTH, floorHeight, halfGauge, section } from './floorMould.js';
import { bezier, columns, cubicPts, emitLattice, lerp, linspace, pchipPts, sstep, sstep5, vAdd, vCross, vNorm, vScale, vSub } from './cad.js';
import { curveThrough, offset } from './carbonDetails.js';
import { greenhouseEdge } from './package.js';
import { addFrontWing } from './frontWing.js';
import { addHeadlamps } from './lamps.js';
import { addNoseKeel, bowAcross } from './noseKeel.js';
import { panelCurve, panelEdge, panelFrame } from './body.js';
import { emitSkin } from './panels.js';
import { heading, spaced } from './rearShapes.js';
import { ZONE } from '../../carslot.js';

// ---- Monocoque --------------------------------------------------------------------------------------

// Sections of the monocoque, in mm: station, half width at the lower and at the upper wishbones, belly, deck, radius of the chine.
// It is narrow at the bottom ahead of the front axle, where the lower wishbones reach far in. Ahead of the first station it grows out of the bow.
const SECTIONS = [
  [-2190, 144, 152, 259, 366, 68], [-2110, 158, 168, 251, 420, 62], [-2020, 173, 192, 247, 503, 58], [-1910, 187, 224, 246, 551, 56],
  [-1800, 200, 252, 242, 588, 54], [-1700, 213, 267, 236, 598, 56], [-1610, 236, 275, 216, 602, 60], [-1510, 264, 283, 172, 606, 66],
  [-1420, 290, 293, 112, 611, 72], [-1336, 316, 316, 61, 622, 56], [-1225, 354, 354, 67, 630, 50], [-1100, 397, 397, 86, 639, 46],
  [-980, 437, 437, 112, 644, 50], [-885, 469, 469, 135, 648, 62], [-797, 498, 498, 146, 652, 74], [-690, 532, 532, 157, 654, 88],
  [-545, 577, 577, 168, 652, 97],
];
const LOWER_ARMS = .30, UPPER_ARMS = .50;   // heights of the wishbones
const FOOTWELL = -1.336;                    // the floor carries the belly from here on, and the cabin has its own walls

const sections = columns(SECTIONS, cubicPts, 1000);

// Where the monocoque rests on the floor. Ahead of the floor's front edge its skin comes down to the floor's lower side, so that the two are
// one surface from ahead (001, 002); over UNDER behind the edge it goes through the floor to its upper side.
const UNDER = .012, floorEdge = pchipPts(linspace(0, 3.4, 35).map(q => MOUTH.at.eval(q)).map((s, i) => [section(s)(i / 10).p[1], s]));
const floorSeat = (s, w) => floorHeight(s, w) + lerp(-2 * halfGauge(FOOTWELL) - .0012, .003, sstep(0, UNDER, s - floorEdge.eval(w)));

// Outer skin of the right half of a section, from the belly round the chine and up the flank to a flange under the deck or, beside the
// cabin, under the frame of the windscreen. On the floor's ramp the chine turns up from the slope there.
function flank(s) {
  const [low, high, belly, deck, r] = sections.map(c => c.eval(s)), top = Math.min(.030, high * .6);
  const ramp = sstep5(-1.42, -1.345, s), seat = w => (ramp ? lerp(belly, floorSeat(s, w), ramp) : belly);
  const run = r * lerp(1.9, 1, sstep(-1.6, -1.42, s)); // the nose is rounded more broadly than the tub
  const chine = linspace(0, Math.PI / 2, 6).map(a => {
    const w = low - run * (1 - Math.sin(a));
    return [s, w, seat(w) + r * (1 - Math.cos(a))];
  });
  const wall = linspace(chine.at(-1)[2], deck - top, 5).slice(1).map(h => [s, lerp(low, high, sstep(LOWER_ARMS, UPPER_ARMS, h)), h]);
  const edge = [Math.PI / 4, Math.PI / 2].map(a => [s, high - top * (1 - Math.cos(a)), deck - top * (1 - Math.sin(a))]);
  const frame = greenhouseEdge(Math.max(s, FOOTWELL));
  const flange = s < FOOTWELL ? [s, Math.max(0, high - top - .020), deck] : [s, Math.min(high - top - .014, frame.w - .030), frame.h - .020];
  return [...chine, ...wall, ...edge, flange];
}

// The nose between the bow of the keel and the first section: one smooth skin, which leaves the bow in the direction that the bow has there
// (001). Each line along it starts where the bow falls most steeply, [s, w] in mm; from the last one, beside the opening in the chin, the wall
// goes up, hidden above the chin.
const LEAVES = [[-2340, 35], [-2332, 50], [-2325, 68], [-2322, 95], [-2338, 125], [-2348, 160]].map(p => p.map(x => x / 1000));
const FIRST = SECTIONS[0][0] / 1000, SUNK = .0005;   // it starts inside the bow by more than the chord error of the two
const ABOVE = .003, RISE = .08;   // the wall starts so far above the chin's edge, and with this slope; its lines run together
function noseSkin() {
  const end = flank(FIRST), next = flank(FIRST + .001), last = LEAVES.length - 1;
  const lines = end.map(([, w, h], j) => {
    const k = Math.min(j, last), [s, at] = LEAVES[k], { half, height, slope } = bowAcross(s);
    const start = j < last ? [s, at, height.eval(at) + SUNK] : [s, at + w - end[last][1], height.eval(half) + ABOVE + h - end[last][2]];
    const reach = (FIRST - s) / 3, fall = j < last ? 1.15 * Math.min(0, slope.eval(at)) : RISE, arrive = vScale(vSub(next[k], end[k]), reach / .001);
    return [start, offset(start, [1, 0, fall], reach), vSub(end[j], arrive), end[j]];
  });
  return t => lines.map(line => bezier(...line, t));
}

function addMonocoque(mesh) {
  const zone = ZONE.CARBON, to = SECTIONS.at(-1)[0] / 1000, ahead = noseSkin(), skin = s => (s < FIRST ? ahead(1 - (FIRST - s) / (FIRST - LEAVES.at(-1)[0])) : flank(s));
  const between = (from, to) => spaced(s => skin(s).filter((_, j) => j % 3 !== 1), from, to, .0007, .16), under = FOOTWELL + UNDER;
  // Ahead of the first section the rows lie close: the skin twists there where it comes out of the chin.
  const rows = [...linspace(LEAVES.at(-1)[0], FIRST, 10).slice(0, -1), ...between(FIRST, FOOTWELL), ...between(under, to)].map(skin);
  emitLattice(mesh, rows, { zone, ao: .56, flip: true });
  // Belly and deck, as far as the floor and the cabin do not cover them.
  const nose = rows.filter(([[s]]) => s < under + 1e-6);
  for (const [j, side] of [[0, -1], [rows[0].length - 1, 1]]) emitLattice(mesh, nose.map((row, i) => {
    const [ds, , dh] = heading(nose[i - 1]?.[j], row[j], nose[i + 1]?.[j]), [s, , h] = row[j], n = vNorm([-side * dh, 0, side * ds]);
    return [{ p: row[j], n }, { p: [s, 0, h], n }];
  }), { zone, ao: .5 });
}

// ---- Bay front --------------------------------------------------------------------------------------

// Wall between the rear edge of the chin and the hem of the opening in the bonnet.
function addBayFront(mesh) {
  const HEM = .039, INSIDE = .0042; // depth of the hem, and how far the wall ends inside it
  const opening = panelCurve('bonnet', 'bayRim', .004).filter(({ p }) => p[0] <= (p[1] > .38 ? -1.943 : -1.876)).reverse();
  const rim = curveThrough(opening.map(({ p, n }, i) => {
    const into = vNorm(vCross(heading(opening[i - 1]?.p, p, opening[i + 1]?.p), n));
    return offset(offset(p, n, -HEM), into, INSIDE);
  }), 1, pchipPts);
  // Height of the chin's rear edge and its lean from upright, by the width.
  const chin = panelEdge('chin', 'chinEnd'), height = pchipPts(chin.map(({ p }) => [p[1], p[2]]));
  const lean = pchipPts(chin.map(({ p, n }) => [p[1], Math.atan2(n[0], -n[2])]));
  emitLattice(mesh, spaced(t => [rim(t)], 0, rim.end, .0008, .06).map(t => {
    const k = t / rim.end, w = lerp(.147, .6154, k), a = lean.eval(w), foot = [chin[0].p[0], w, height.eval(w)], edge = rim(t);
    const leave = offset(foot, [Math.cos(a), 0, Math.sin(a)], lerp(.062, .042, Math.sin(Math.PI * k))), arrive = vAdd(edge, [0, 0, -.037]);
    return linspace(0, 1, 9).map(x => bezier(foot, leave, arrive, edge, x));
  }), { zone: ZONE.TRIM, ao: .42 });
}

// ---- Badge ------------------------------------------------------------------------------------------

// The game's own mark in a ring, a flat dark badge of 44.6 mm. Its drawing has 100 units from the middle to the ring's edge, x to the
// right and y up. It is unrolled across the join between the bonnet and the much steeper front of the nose.
const BADGE = { s: -2.5568, unit: { s: .000199, w: .000223 }, lift: .000155, square: 103 };
const RING = { outer: 100, inner: 93, sides: 96 };
// The two strokes of the logo, 65 wide with y down, and the place in them that comes to the middle of the ring: their centre of area,
// because by its box the logo looks low.
const STROKES = [[[0, 36], [28, 2], [41, 2], [13, 36]], [[20, 36], [44, 7], [65, 36], [50, 36], [43, 24], [34, 36]]];
const LOGO = { x: 33.1, y: 22.5, scale: 2.047, step: 3 };

// Skin under the badge; [u, v] span the square round it.
function badgeSkin() {
  const { s: middle, unit, lift, square } = BADGE;
  const join = pchipPts(panelEdge('bonnet', 'bonnet-fenderF').map(({ p }) => [p[1], p[0]]).filter(([w], i, all) => !i || w > all[i - 1][0] + 1e-5));
  return {
    frame(u, v) {
      const x = 2 * square * u - square, y = 2 * square * v - square, w = -x * unit.w, s = middle + unit.s * y;
      const { p, n } = panelFrame(s < join.eval(Math.abs(w)) ? 'fenderF' : 'bonnet', s, Math.abs(w)), facing = [n[0], w < 0 ? -n[1] : n[1], n[2]];
      return { p: offset([s, w, p[2]], facing, lift), n: facing };
    },
  };
}

function addNoseBadge(mesh) {
  const { square } = BADGE, skin = badgeSkin();
  const mark = (...outlines) => {
    const [outer, ...holes] = outlines.map(line => line.map(([x, y]) => [(x + square) / (2 * square), (y + square) / (2 * square)]));
    emitSkin(mesh, skin, { outer, holes }, { zone: ZONE.METAL });
  };
  const circle = r => linspace(0, 2 * Math.PI, RING.sides + 1).slice(0, -1).map(t => [r * Math.cos(t), r * Math.sin(t)]);
  mark(circle(RING.outer), circle(RING.inner));
  // Their edges are cut short enough to lie on the curved skin.
  for (const stroke of STROKES) {
    mark(stroke.flatMap(([x, y], i) => {
      const [x1, y1] = stroke[(i + 1) % stroke.length], count = Math.ceil(Math.hypot(x1 - x, y1 - y) / LOGO.step);
      return linspace(0, 1, count + 1).slice(0, -1).map(t => [LOGO.scale * (lerp(x, x1, t) - LOGO.x), LOGO.scale * (LOGO.y - lerp(y, y1, t))]);
    }));
  }
}

function addForebody(mesh, lenses) {
  addNoseKeel(mesh);
  addFrontWing(mesh);
  addHeadlamps(mesh, lenses);
  addNoseBadge(mesh);
  addMonocoque(mesh);
  addBayFront(mesh);
}

export { addForebody };
