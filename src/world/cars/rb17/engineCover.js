// The engine cover either side of the duct, the flange of the clam beside it and the hollow deck behind the tailpipe, with the
// filler flap, the outlets and the fasteners (004, 005, 007, 008, 013).
import { ZONE } from '../../carslot.js';
import { TAU, analyticSurface, clamp, emitLattice, emitTrimFlange, lerp, linspace, pchipPts, sstep5, vAdd, vCross, vNorm, vScale, vSub } from './cad.js';
import { EDGES, cut, edge, mirrored, weave } from './canopy.js';
import { JAMB, SHUT, TOE_LINE, sill, tail } from './canopyLines.js';
import { heightField, skin } from './canopySkin.js';
import { COVER_EDGE, FOOT } from './duct.js';
import { DUCT_END, WIDE, creaseEdge, creaseHeight, duct, landing, onDuct } from './ductShape.js';
import { SCREW, addRibbon, addTurned } from './fittings.js';
import { RECESS, addRecess } from './handleRecess.js';
import { back, loop, panel, rounded, split, subtract, through } from './outline.js';
import { GH_S1, greenhouseEdge } from './package.js';
import { PIPE, rimAt } from './tailpipe.js';

// ---- The form of the hollow deck ----------------------------------------------------------------------------------------
// A trough whose sides rise to the edge of the cover, a small step below it.
const floorLine = pchipPts([[1.50, .7100], [1.60, .6815], [1.70, .6530], [1.742, .6408], [1.80, .6240], [1.90, .5955], [2.03, .5595], [2.13, .5358], [2.19, .5245], [2.232, .5167]]);
const fullness = pchipPts([[1.70, 2.7], [1.90, 2.5], [2.232, 1.75]]);
const step = s => lerp(.0062, .0006, sstep5(1.70, 1.84, s)) * (1 - sstep5(2.12, 2.215, s));
const trough = heightField((s, w) => {
  const share = clamp(Math.abs(w) / creaseEdge(s), 0, 1);
  return lerp(floorLine.eval(s), creaseHeight(s) - step(s), share ** fullness.eval(s));
});

// ---- Lines ----------------------------------------------------------------------------------------------------------------
// The last station is shared with the fold that ends the deck: shares of its half width, with places at the crease and at the flange.
const END_WIDTH = greenhouseEdge(GH_S1).w, creaseShare = creaseEdge(GH_S1) / END_WIDTH, tailShare = tail(GH_S1, GH_S1).at(-1)[1] / END_WIDTH;
const deckCourses = [...linspace(0, creaseShare, 7), ...linspace(creaseShare, tailShare, 5).slice(1), 1];
const endLine = (from, to) => deckCourses.filter(q => q >= from - 1e-9 && q <= to + 1e-9).map(q => [GH_S1, q * END_WIDTH]);

const legLine = linspace(DUCT_END, GH_S1, 340).map(s => [s, creaseEdge(s)]);      // the cover's edge beside the hollow deck
const [jamb, belowTail] = split(JAMB, tail(.030, .070));                          // the door's cut, above and below the fine joint
const fineJoint = split(tail(.030, GH_S1), JAMB)[1];                              // between the cover and the clam's flange
const seam = split([...TOE_LINE.slice(0, -1), [FOOT[0], .13]], linspace(.12, FOOT[0], 60).map(s => [s, landing(s)]))[0];   // to the roof

// How far the panels stay off these lines, and the edges of the cover.
const FINE = .0018;
const CLAM = { fine: FINE / 2, end: 0 }, COVER = { fine: FINE / 2 + EDGES.groove.rollR, foot: 0, end: 0, leg: 0 };
const slotEdge = { ...edge(.0009, .0290, 3), aoEnd: .1 };
const coverEdges = { ...EDGES, fine: EDGES.groove, leg: COVER_EDGE, slot: slotEdge };

// ---- The filler flap ------------------------------------------------------------------------------------------------------
// It sits on the left only. Rings about its centre at a true distance on the slope.
const FLAP = { centre: [.207, -.338], radius: .0780, gap: .0024 };
const flapRing = (() => {
  const { p, su, n } = skin.frame(...FLAP.centre), e = vNorm(su), f = vCross(n, e);
  return (radius, tag) => linspace(0, TAU, 45).slice(1).map(a => {
    const way = vAdd(vScale(e, Math.cos(a)), vScale(f, Math.sin(a)));
    let stretch = 1, q;
    for (let i = 0; i < 5; i++) {
      const [s, w] = vAdd(p, vScale(way, radius * stretch));
      q = skin.frame(s, w).p;
      stretch *= radius / Math.hypot(...vSub(q, p));
    }
    return [q[0], q[1], tag];
  });
})();
const flapHole = flapRing(FLAP.radius + FLAP.gap / 2 + EDGES.groove.rollR, 'groove');
const flapOutline = flapRing(FLAP.radius - FLAP.gap / 2 - EDGES.groove.rollR, 'groove');

function addFlap(mesh) {
  panel(mesh, skin, { outer: flapOutline }, { ...weave, edges: coverEdges });
  // A dark bed below the gap.
  const ring = radius => flapRing(radius).map(([s, w]) => {
    const { p, n } = skin.frame(s, w);
    return { p: vSub(p, vScale(n, .0038)), n };
  });
  const rows = [ring(FLAP.radius - .004), ring(FLAP.radius + .004)].map(row => [...row, row[0]]);
  emitLattice(mesh, rows, { zone: ZONE.TRIM, ao: .14, mirror: false });
}

// ---- The outlets ------------------------------------------------------------------------------------------------------------
// Two beside the end of the duct. A tongue of the skin dips into each and leaves a slot outboard and behind.
const OUTLET_START = 1.447, OUTLET_OUT = .1762, outletIn = s => .1365 - .0761 * (s - OUTLET_START);
const OUTLET = (() => {
  // The front corners are sharp and lie on the tongue's own sides.
  const rear = rounded([[1447, 136.5, .1], [1556, 128.2, 6], [1541, 170.6, 28], [1447, 176.2, .1]], 'slot').filter(([s]) => s > OUTLET_START + .002);
  const corners = [[OUTLET_START, OUTLET_OUT, 'front'], [OUTLET_START, outletIn(OUTLET_START), 'slot'], ...rear];
  return corners.flatMap(([s, w, tag], i) => {
    const [s1, w1] = corners[(i + 1) % corners.length], pieces = Math.ceil(Math.hypot(s1 - s, w1 - w) / (tag === 'front' ? .010 : .035));
    return linspace(0, 1, pieces + 1).slice(0, -1).map(x => [lerp(s, s1, x), lerp(w, w1, x), tag]);
  });
})();

const below = (s, w, depth) => {
  const { p, n } = skin.frame(s, w);
  return vSub(p, vScale(n, depth));
};
// In plan the tongue turns in from 176 to 156 mm, then sweeps back to s=1541 at its inner tip; u runs back along it, t outwards.
// The taper and the single rolled edge are clearest in 005, 007, 008 and 013.
const tongue = analyticSurface((u, t) => {
  const s = lerp(OUTLET_START, 1.5415 - .0165 * t * t, u), outside = OUTLET_OUT - u * (.010 + .010 * u);
  return below(s, lerp(outletIn(s) - .0015 * u, outside, t), .010 * u * u * (1.5 - .5 * u));
}, .001, .001);
function addOutlets(mesh) {
  // It shares the vertices of the opening's front.
  const along = linspace(0, 1, 9), across = linspace(0, 1, OUTLET.filter(([, , tag]) => tag === 'front').length + 1);
  const rim = [...across.map(v => ({ u: 1, v })), ...back(along).slice(1).map(u => ({ u, v: 1 }))];
  const floor = linspace(1.450, 1.562, 5).map(s => linspace(.124, .180, 4).map(w => below(s, w, .030)));
  mirrored(mesh, () => {
    emitLattice(mesh, along.map(u => across.map(t => tongue.frame(u, t))), { ...weave, mirror: false });
    emitTrimFlange(mesh, tongue, { pts: rim, closed: false }, { ...slotEdge, rollR: .0012, depth: .022, mirror: false });
    emitLattice(mesh, floor, { zone: ZONE.TRIM, ao: .06, mirror: false });
  });
}

// ---- The cover --------------------------------------------------------------------------------------------------------------
// The same loop on the left, again counterclockwise. A tag belongs to the side that follows its point.
const onLeft = line => back(line).map(([s, w], i, all) => [s, -w, all[(i + 1) % all.length][2]]);

function addCover(mesh) {
  const outline = cut(loop(skin,
    [[FOOT[0], DUCT_END].map(s => [s, landing(s)]), 'foot'],
    [legLine, 'leg'],
    [endLine(creaseShare, tailShare), 'end'],
    [back(fineJoint), 'fine'],
    [back(jamb), 'shut'],
    [seam, 'seam']), skin, COVER);
  // The cover takes over the vertices of the duct along its foot.
  const foot = FOOT.map((s, i) => [s, landing(s), i < FOOT.length - 1 ? 'foot' : 'leg']), rest = outline.slice(outline.findIndex(([, , tag]) => tag === 'leg') + 1);
  const outer = subtract([...foot, ...rest], RECESS);
  panel(mesh, skin, { outer, holes: [OUTLET] }, { ...weave, edges: coverEdges });
  panel(mesh, skin, { outer: onLeft(outer), holes: [onLeft(OUTLET), flapHole] }, { ...weave, edges: coverEdges });
}

// ---- The clam's flange, outside the fine joint --------------------------------------------------------------------------------
// Where the cover begins to turn down into the door's cut, and the direction of the cut there. The beds under the two joints that run
// into the cut end here, out of sight (004, 005, 012).
const brink = JAMB.map(([s, w], i) => {
  const a = JAMB[Math.max(i - 1, 0)], b = JAMB[Math.min(i + 1, JAMB.length - 1)], along = [b[0] - a[0], b[1] - a[1]];
  const k = (SHUT / 2 + EDGES.shut.rollR) / Math.hypot(...along);
  return { at: [s + k * along[1], w - k * along[0]], along };
});
function addBed(mesh, joint, half, lift) {
  const line = split(joint, brink.map(({ at }) => at))[1], [s, w] = line[0], away = ({ at }) => Math.hypot(at[0] - s, at[1] - w);
  addRibbon(mesh, line, half, lift, { mitre: brink.reduce((a, b) => (away(b) < away(a) ? b : a)).along });
}
function addFlange(mesh) {
  const outline = loop(skin,
    [fineJoint, 'fine'],
    [endLine(tailShare, 1), 'end'],
    [sill(GH_S1, belowTail.at(-1)[0]), 'sill'],
    [back(belowTail), 'shut']);
  const edges = { ...EDGES, fine: { ...EDGES.groove, rollR: .0003, rollSegs: 1 } };
  mirrored(mesh, () => {
    panel(mesh, skin, { outer: cut(outline, skin, CLAM) }, { ...weave, pitch: .06, edges });
    addBed(mesh, fineJoint, .0035, -.0038);
    addBed(mesh, seam, .0025, -.0026);
  });
}

// ---- The hollow deck ------------------------------------------------------------------------------------------------------------
const DECK_START = 1.60, INSIDE_PIPE = .974; // the deck goes on under the pipe's rim, at this scale of its outline
function addDeck(mesh) {
  const front = PIPE.centre[0], shorter = PIPE.run / Math.hypot(PIPE.run, PIPE.rise);
  const besidePipe = linspace(DECK_START, front, 8).map(s => [s, INSIDE_PIPE * PIPE.breadth]);
  const roundPipe = linspace(Math.PI / 2, Math.PI, 40).map(rimAt).map(([u, w]) => [front - INSIDE_PIPE * u * shorter, INSIDE_PIPE * w]);
  const rim = linspace(DECK_START, GH_S1, 420).map(s => [s, creaseEdge(s)]);
  const outline = loop(trough,
    [linspace(roundPipe.at(-1)[0], GH_S1, 240).map(s => [s, 0]), 'middle'],
    [endLine(0, creaseShare), 'end'],
    [back(rim), 'leg'],
    [linspace(rim[0][1], besidePipe[0][1], 8).map(w => [DECK_START, w]), 'pipe'],
    [besidePipe, 'pipe'],
    [roundPipe, 'pipe']);
  mirrored(mesh, () => {
    panel(mesh, trough, { outer: cut(outline, trough, { leg: .0030, end: 0, pipe: 0 }) }, { ...weave, edges: { leg: edge(.0004, .0040) } });
    // The dark bed of the joint, behind the duct and along its flank.
    addRibbon(mesh, legLine, .004, -.0046);
    addRibbon(mesh, linspace(1.72, DUCT_END, 100).map(s => onDuct(s, creaseEdge(s) + .0015, WIDE)), .003, -.0046, { surface: duct });
  });
}

// ---- Fasteners and joints on the deck, mm ----------------------------------------------------------------------------------------
const FASTENERS = [
  [276, 465], [487, 377], [705, 288], [937, 237.4], [1173, 207.8], [1408, 185.7], [1662, 168.2], [1912.3, 154.2], [1881.5, 119.4],
  [58, 386.3], [45.8, 181.4], [133.3, 181.7], [2211, 107], [2214, 146],
];
const DECK_JOINTS = [
  [[1881.5, 105], [1898.8, 124], [1916.1, 143], [1934.6, 163.4]], [[2222, 100.5], [2221.5, 106], [2220, 112]], [[1840, 169.3], [1840.4, 174.6], [1840.8, 179.9]],
].map(points => through(points));
function addDeckJoint(mesh, line) {
  // It may start on the flank of the duct.
  const onDeck = line.findIndex(([s, w]) => w > landing(Math.min(s, DUCT_END))), half = .0005, lift = .00035;
  if (onDeck > 1) addRibbon(mesh, line.slice(0, onDeck).map(([s, w]) => onDuct(s, w, WIDE)), half, lift, { surface: duct });
  addRibbon(mesh, line.slice(onDeck), half, lift);
}

function addEngineCover(mesh) {
  addCover(mesh);
  addFlap(mesh);
  addFlange(mesh);
  addDeck(mesh);
  addOutlets(mesh);
  addRecess(mesh);
  mirrored(mesh, () => {
    for (const at of FASTENERS) addTurned(mesh, at, SCREW, 12);
    for (const line of DECK_JOINTS) addDeckJoint(mesh, line);
  });
}

export { addEngineCover, deckCourses, trough };
