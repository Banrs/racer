// The cowl ahead of the windscreen: a woven shell whose lip shelters the wiper's spindle and runs on beside the glass as a
// narrow strip, a recessed apron under the foot of the glass, the trough between them, and the bonnet latch (002, 005, 012).
import { ZONE } from '../../carslot.js';
import { clamp, columns, emitLattice, emitSweep, lerp, linspace, pchipPts, sdfPolygon, sstep5 } from './cad.js';
import { EDGES, cut, edge, mirrored, weave } from './canopy.js';
import { GLASS_EDGE, LIP, PILLAR_FOOT, SHUT, middle, sill } from './canopyLines.js';
import { FIRST, heightField, skin, under } from './canopySkin.js';
import { back, band, loop, panel, split, through } from './outline.js';
import { GH_S0, greenhouseEdge } from './package.js';

// ---- The form of the shell ----
// Its painted edge. The nose is round, so the stations there are even in the square root of the distance.
const NOSE = linspace(0, Math.sqrt(.035), 60).map(t => GH_S0 + t * t).map(s => [s, greenhouseEdge(s).w]);
const SIDE = [...NOSE, ...sill(NOSE.at(-1)[0], PILLAR_FOOT[0][0]).slice(1)];
// The same all round, coarser, and on past the shoulder's end.
const halfPlan = [...SIDE.filter((_, i) => i % 5 === 0), [-.7, SIDE.at(-1)[1]]], plan = [...halfPlan, ...back(halfPlan).map(([s, w]) => [s, -w])];

// The shell rises from the paint over a shoulder of this breadth to a level this far above it, mm along the car.
const [rise] = columns([[-1935.5, 0], [-1850, 5.6], [-1750, 11.5], [-1640, 16.4], [-1590, 15.2], [-1530, 15], [-1500, 13], [-1400, 12]], pchipPts, 1000);
const [shoulder] = columns([[-1935.5, 60], [-1850, 74], [-1750, 84], [-1640, 90], [-1500, 93], [-1400, 90]], pchipPts, 1000);
// Beside the glass it runs into the skin of the canopy.
function cowlHeight(s, w) {
  const at = Math.max(s, GH_S0), canopy = skin.height(at, w), join = sstep5(-1.52, -1.44, at);
  if (join === 1) return canopy;
  const inside = clamp(-sdfPolygon(at, Math.abs(w), plan) / shoulder.eval(at), 0, 1);
  return lerp(greenhouseEdge(at).h + rise.eval(at) * (1 - (1 - inside) ** 2), canopy, join);
}
const cowl = heightField(cowlHeight);

// The grooves of the latch, from the front to the back: round the plate and round its two wells.
const LATCH = through([
  [-1846, 0], [-1844.8, 4.4], [-1839.5, 8.8], [-1822, 12.9], [-1790, 15.4], [-1755, 17], [-1722, 17.4], [-1708, 13.8], [-1701.6, 6.8], [-1700, 0],
], { even: true });
const WELLS = [
  [[-1837.5, 0], [-1836.2, 4], [-1829, 7.6], [-1805, 10.2], [-1782, 11.4], [-1771.6, 9.8], [-1766.8, 5.5], [-1765.6, 0]],
  [[-1756, 0], [-1754.8, 5.5], [-1750, 9.8], [-1740, 12.1], [-1724, 12.4], [-1713.8, 10.2], [-1709.2, 5.5], [-1708, 0]],
].map(points => through(points, { even: true }));
const LATCH_CLEARANCE = .0017;

// The shoulder has faint creases where the nearest edge changes sides. Even points pass over them; cells would crowd there.
const PITCH = .006;
const lipEdge = { ...edge(.0011, .010, 3), aoEnd: .12 }, jointEdge = { ...edge(.0014, .010, 3), aoEnd: .06 };
// Beside the glass the joint behind the bonnet's centre panel goes on across the strip, up to the lip (002, 005, 012).
const JOINT = through([[-1401.1, 262], [-1391.7, 255], [-1378.2, 245], [-1366.1, 236]]);
const [frontLip, rearLip] = split(LIP, JOINT), [frontSide, rearSide] = split(SIDE, JOINT);
const [across] = split(split(JOINT, SIDE)[1], LIP);
const BED = { width: .009, depth: .0105 };        // closes the joint from below
function addShell(mesh) {
  const shell = loop(cowl,
    [middle(GH_S0, LATCH[0][0]), 'middle'],
    [LATCH, 'groove'],
    [middle(LATCH.at(-1)[0], LIP[0][0]), 'middle'],
    [frontLip, 'lip'],
    [back(across), 'joint'],
    [back(frontSide), 'sill']);
  const strip = loop(cowl, [across, 'joint'], [rearLip, 'lip'], [back(PILLAR_FOOT), 'shut'], [back(rearSide), 'sill']);
  const bed = band(cowl, across.slice(0, -1), BED.width / 2, .001, 'bed');
  mirrored(mesh, () => {
    for (const outline of [shell, strip]) {
      const outer = cut(outline, cowl, { lip: lipEdge.rollR, groove: LATCH_CLEARANCE, joint: SHUT / 2 + jointEdge.rollR });
      panel(mesh, cowl, { outer }, { ...weave, pitch: PITCH, edges: { ...EDGES, lip: lipEdge, joint: jointEdge } });
    }
    panel(mesh, under(cowl, BED.depth), { outer: bed }, { zone: ZONE.TRIM, ao: .04, pitch: .06 });
  });
}

// ---- The apron and the trough ----
// Ahead of the glass the apron falls away less steeply than the pane.
const APRON_SLOPE = .33;
const apron = heightField((s, w) => skin.height(s, w) - APRON_SLOPE * Math.max(0, FIRST - s));
// Its front: square to the car in the middle, then running out to the corners of the trough. It ends in a point between the lip and the glass.
const APRON_FRONT = through([[-1588.5, 0], [-1588.5, 14], [-1588.4, 26], [-1589.4, 31.5], [-1592.4, 37], [-1598.5, 50], [-1605.5, 66], [-1609, 74]], { even: true });
const APRON_TIP = -1.512, UNDER_LIP = .003;  // where it ends, and how far it reaches in under the lip
const apronEdge = edge(.0008, .0060);
function addApron(mesh) {
  const [front] = split(APRON_FRONT, LIP), [, lip] = split(LIP, APRON_FRONT), [glass, side] = [GLASS_EDGE, lip].map(line => line.filter(([s]) => s < APRON_TIP));
  const outline = loop(apron, [middle(front[0][0], glass[0][0]), 'middle'], [glass, 'seat'], [back(side), 'under'], [back(front), 'front']);
  const outer = cut(outline, apron, { under: -UNDER_LIP, front: apronEdge.rollR });
  mirrored(mesh, () => panel(mesh, apron, { outer }, { ...weave, ao: .8, edges: { seat: EDGES.seat, front: apronEdge } }));
}

// A woven scoop falls away behind the lip; between it and the apron opens a dark well.
const SCOOP = .034, SCOOP_DEPTH = .020, WELL = .034;
const TROUGH_WIDTHS = [0, .012, .024, .034, .042, .050, .056, .061, .066, .0712];
const stationAcross = (line, end) => pchipPts(line.filter(([, w]) => w < end).map(([s, w]) => [w, s]));
function addTrough(mesh) {
  const lip = stationAcross(LIP, .0715), front = stationAcross(APRON_FRONT, .073);
  const sections = TROUGH_WIDTHS.map(w => {
    const start = lip.eval(w) - .001, end = Math.max(start + .004, front.eval(w) + .002), middle = Math.min(start + SCOOP, lerp(start, end, .62));
    const top = cowlHeight(start, w) - .0035 - .009 * sstep5(.052, .066, w);
    const scoop = x => [lerp(start, middle, x), w, top - SCOOP_DEPTH * (1 - (1 - x) ** 2.1) * (middle - start) / SCOOP];
    const well = (x, depth) => [lerp(middle, end, x), w, top - WELL * depth];
    return { scoop: linspace(0, 1, 7).map(scoop), well: [scoop(1), well(.003, 1), well(1, 1), well(1, .35)] };
  });
  const rows = key => sections[0][key].map((_, i) => sections.map(section => section[key][i]));
  mirrored(mesh, () => {
    emitLattice(mesh, rows('scoop'), { zone: ZONE.CARBON, ao: (_, i) => lerp(.8, .5, i / 6), mirror: false });
    emitLattice(mesh, rows('well'), { zone: ZONE.TRIM, ao: .14, mirror: false });
  });
}

// ---- The bonnet latch ----
// A flush oval plate with two satin wells and a hoop standing in the front one.
const fineEdge = { ...EDGES.groove, rollR: .0007 }, wellEdge = { ...fineEdge, zone: ZONE.TRIM };
const ends = line => [line[0][0], line.at(-1)[0]];
function addLatch(mesh) {
  const trim = outline => cut(outline, cowl, { groove: LATCH_CLEARANCE, well: .0013 });
  const inside = line => loop(cowl, [middle(...ends(line)), 'middle'], [back(line), 'well']);
  const [front, rear] = WELLS, [start, end] = ends(LATCH);
  const plate = loop(cowl,
    [middle(start, front[0][0]), 'middle'],
    [front, 'well'],
    [middle(front.at(-1)[0], rear[0][0]), 'middle'],
    [rear, 'well'],
    [middle(rear.at(-1)[0], end), 'middle'],
    [back(LATCH), 'groove']);
  mirrored(mesh, () => {
    panel(mesh, cowl, { outer: trim(plate) }, { ...weave, edges: { groove: fineEdge, well: fineEdge } });
    for (const well of WELLS) panel(mesh, cowl, { outer: trim(inside(well)) }, { zone: ZONE.TRIM, ao: .3, edges: { well: wellEdge } });
    panel(mesh, under(cowl, .0040), { outer: inside(LATCH) }, { zone: ZONE.TRIM, ao: .1 });
  });
}

// The hoop, from its front foot to the rear one: s, height over the cowl, half its thickness, half its breadth; mm. 005 gives its
// length, 012 and 002 its bow. (The dark wedge ahead of the plate in 001 and 002 is the wiper, mirrored in the varnish.)
const HOOP = [
  [-1831, -3, 1.4, 1.3], [-1830.4, 2, 1.4, 1], [-1828, 8.5, 1.5, 1.6], [-1821, 14.6, 1.7, 2.4], [-1809, 17.6, 1.6, 2.3], [-1796, 17.6, 1.5, 1.9],
  [-1784, 14, 1.5, 1.7], [-1774.5, 7.6, 1.5, 1.7], [-1768.6, 1.4, 1.5, 1.6], [-1766.6, -3, 1.5, 1.6],
];
function addHoop(mesh) {
  const [station, bow, depth, half] = columns(HOOP.map((row, i) => [i, ...row.map(x => x / 1000)]));
  const at = linspace(0, HOOP.length - 1, 2 * HOOP.length - 1);
  const line = at.map(i => [station.eval(i), 0, cowlHeight(station.eval(i), 0) + bow.eval(i)]);
  const section = (_, a, i) => [half.eval(at[i]) * Math.cos(a), depth.eval(at[i]) * Math.sin(a)];
  emitSweep(mesh, line, section, { nSect: 8, zone: ZONE.TRIM, ao: .9, tapered: true, mirror: false, refUp: [0, 1, 0] });
}

function addCowl(mesh) {
  addShell(mesh);
  addApron(mesh);
  addTrough(mesh);
  addLatch(mesh);
  addHoop(mesh);
}

export { addCowl, cowl };
