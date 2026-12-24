// The seats: reclined shells, harnesses and the head restraint. From the photographs of the running car in July 2026: the
// headrest is a deep suede block with one stitched seam round its front, and suede cushions stand on either side of the
// head, one on the plate between the seats (divider.js) and one on each door, with which it swings away. Black webbing,
// pierced alloy adjusters, a silver cam lock. The lower seat was never seen empty: its shape is an estimate.
// The passenger sits beside and slightly behind the driver, for the width of the shoulders (Newey: "slightly staggered").
import { ZONE as Z } from '../../carslot.js';
import { PKG, greenhouseEdge } from './package.js';
import { ghEvalAtSW } from './greenhouse.js';
import { bisector, clamp, lerp, pchipPts, sstep, vAdd, vCross, vNorm, vScale, vSub } from './cad.js';
import { arc, beside, filleted, flat, loft, mark, metres, pad, plate, radians, rolled, rounded, sheet, stations, tube, turned } from './cabinForms.js';

// Where the two sit, in mm: right of the car's middle, and how far the passenger is behind the driver.
const DRIVER = -203, PASSENGER = 203, STAGGER = 115;

// ---- The shell --------------------------------------------------------------------------------------------------------
// Two lines in side view, from the front edge under the thighs (700 mm ahead of the wheelbase's middle in the photograph)
// through the hip to the shoulder: the shell's middle and the crest of its bolsters. [aft, up, half width, crest aft, crest up]
const LINES = stations([
  [-704, 238, 146, -707, 242], [-690, 257, 152, -693, 264], [-655, 271, 156, -658, 284], [-590, 285, 159, -593, 307], [-535, 303, 160, -541, 335],
  [-489, 306, 172, -489, 358], [-430, 280, 179, -422, 360], [-346, 252, 186, -340, 356], [-274, 234, 189, -286, 354], [-218, 238, 188, -254, 360],
  [-177, 259, 185, -237, 372], [-148, 301, 183, -227, 390], [-128, 359, 179, -216, 419], [-105, 426, 173, -195, 464], [-80, 507, 176, -162, 531],
  [-58, 575, 184, -128, 594], [-42, 632, 180, -92, 645],
], 3);
// A section across the seat: its middle, its half width, and how far and in which direction its crests rise.
function seatSection([s, h, half, crestS, crestH]) {
  const depth = Math.hypot(crestS - s, crestH - h);
  return { s, h, half, depth, up: [(crestS - s) / depth, (crestH - h) / depth] };
}
const SECTIONS = LINES.map(seatSection);
// The rise of a section from its middle (0) to a crest (1), and its slope at the crest.
const dish = x => .21 * x ** 2 + .79 * x ** 6, CREST_SLOPE = 5.16;

function addSeatShell(mesh, w) {
  // A point `out` from the middle of a section and `lift` towards its crests.
  const at = ({ s, h, up }, out, lift) => [s + lift * up[0], w + out, h + lift * up[1]];
  addShellSides(mesh, at);
  addSeatCushion(mesh, at);
  addShellEnds(mesh, at);
}

// The bare shell on either side of the cushion: up its inside, over the half-round rim and down the outside.
function addShellSides(mesh, at) {
  const RIM = 2.8;
  const outline = ({ half, depth }) => {
    const [x, z] = vNorm([half, depth * CREST_SLOPE, 0]), dished = u => [u * half, depth * dish(u)];
    const rim = [-90, -45, 0, 45, 90].map(radians).map(a =>
      [half + RIM * (z + x * Math.cos(a) + z * Math.sin(a)), depth + RIM * (-x + z * Math.cos(a) - x * Math.sin(a))]);
    const [side, top] = rim.at(-1);
    const outside = stations([[side, top], [side - 12 * x, top - 12 * z], [.92 * half, depth * dish(.92) - 32], [.76 * half, depth * dish(.76) - 44]], 3);
    return [dished(.9), dished(.97), ...rim.slice(0, -1), ...outside];
  };
  for (const hand of [-1, 1]) sheet(mesh, SECTIONS.map(p => outline(p).map(([out, lift]) => at(p, hand * out, lift))), Z.CARBON, .8, hand);
}

// Points across the seat, as parts of its half width: closer together where the cushion rounds over at its sides.
const HALF_ROW = [0, .2, .4, .57, .7, .8, .86, ...[0, 18, 36, 54, 72, 90].map(a => .9 + .1 * Math.sin(radians(a)))];
const ROW = [...HALF_ROW.slice(1).reverse().map(x => -x), ...HALF_ROW];
// A row of points across a section, out to `reach` of its half width and `height` above the shell.
const rowAcross = (at, p, reach, height) => ROW.map(x => at(p, x * reach * p.half, p.depth * dish(Math.abs(x) * reach) + height(Math.abs(x))));

// The cushion, hollowed for the belts between its middle and its sides and rounded over all round.
function addSeatCushion(mesh, at) {
  const thickness = x => (28 - 11 * x * x + 42 * x ** 6 * (1 - x * x)) * Math.sqrt(1 - Math.max(0, (x - .9) / .1) ** 2);
  const row = (p, full) => rowAcross(at, p, .93, x => 1 + thickness(x) * full);
  const rounding = (edge, inner) => [0, 15, 30, 48, 68].map(radians).map(a =>
    row(seatSection(edge.map((v, k) => lerp(v, inner[k], 1 - Math.cos(a)))), Math.sin(a)));
  sheet(mesh, [...rounding(LINES[0], LINES[2]), ...SECTIONS.slice(2, -2).map(p => row(p, 1)), ...rounding(LINES.at(-1), LINES.at(-3)).reverse()], Z.SUEDE, .8);
}

// Front and rear edge of the shell. At the front it stands on the floor on a set-back skirt.
function addShellEnds(mesh, at) {
  const FLOOR = 209;
  for (const [p, way] of [[SECTIONS[0], -1], [SECTIONS.at(-1), 1]]) {
    const above = rowAcross(at, p, 1, () => 1), below = rowAcross(at, p, 1, () => -7), out = q => vAdd(q, [way * 2.4 * p.up[1], 0, -way * 2.4 * p.up[0]]);
    sheet(mesh, [above, above.map(out), below.map(out), below], Z.CARBON, .8, way);
    if (way < 0) sheet(mesh, [below, below.map(([s, x]) => [s + 14, x, FLOOR])], Z.CARBON, .6, way);
  }
}

// ---- The harness ------------------------------------------------------------------------------------------------------
// As it lies in an empty seat. (Worn, it is the driver's own: people/gear.js.)
function addHarness(mesh, w) {
  for (const hand of [-1, 1]) {
    addShoulderBelt(mesh, w, hand);
    addLapBelt(mesh, w, hand);
    addAdjuster(mesh, w, hand);
  }
  addCrotchBelt(mesh, w);
  const lock = (x, y, z) => [-322 + y * .71 - z * .704, w + x, 318 + y * .704 + z * .71];
  addPull(mesh, lock);
  addCamLock(mesh, lock);
}

// Webbing along a path of [aft, right, up, tilt]. The width of a belt that runs along the car lies across it, and the tilt turns
// its face from forwards (0 degrees) to upwards (90). One that runs `across` the car lies with its width along it, rising by the tilt.
const THICK = 3.2;
function addBelt(mesh, path, half, across = false) {
  const section = rounded(0, 0, 2 * half, THICK, 1.5, 1);
  loft(mesh, path.map(([s, x, h, tilt]) => {
    const c = Math.cos(radians(tilt)), d = Math.sin(radians(tilt));
    return section.map(([u, v]) => across ? [s + u * c - v * d, x, h + u * d + v * c] : [s - v * c, x + u, h + v * d]);
  }), Z.WEBBING, .92);
}
const placed = (path, w, hand) => path.map(([s, x, h, tilt]) => [s, w + hand * x, h, tilt]);

// Out of the bulkhead under the headrest, over the shell's edge and down the back to the lock.
const SHOULDER_BELT = stations([
  [78, 66, 635, 90], [10, 66, 635, 90], [-34, 66, 638, 88], [-64, 66, 639, 62], [-82, 66, 620, 28], [-92, 67, 592, 15], [-108, 71, 540, 13], [-134, 75, 478, 13],
  [-158, 78, 420, 16], [-182, 79, 366, 20], [-205, 77, 326, 36], [-232, 70, 306, 62], [-258, 54, 303, 80], [-290, 32, 309, 98],
], 3);
function addShoulderBelt(mesh, w, hand) {
  addBelt(mesh, placed(SHOULDER_BELT, w, hand), 25);
}

// In through a slot in the shell's side and across to the lock.
const LAP_BELT = stations([[-300, 185, 341, 20], [-302, 138, 321, 30], [-309, 94, 306, 34], [-316, 50, 307, 38], [-321, 26, 312, 44]], 3);
function addLapBelt(mesh, w, hand) {
  addBelt(mesh, placed(LAP_BELT, w, hand), 23, true);
  // Flat on the shell's side, which leans out here by a third of its rise. Its thickness runs along the belt.
  const slot = (x, y, z) => [-300 + .925 * x - .348 * y, w + hand * (181.5 + .17 * x + .293 * y - .909 * z), 338 + .337 * x + .89 * y - .417 * z];
  pad(mesh, slot, Z.TRIM, 0, 0, 0, 56, 15, 8, 6, 2, .85, 2);
}

// Up through a slot in the cushion.
const CROTCH_BELT = stations([[-326, 0, 312, 118], [-350, 0, 299, 108], [-374, 0, 299, 80], [-386, 0, 297, 48], [-391, 0, 286, 20]], 2);
function addCrotchBelt(mesh, w) {
  addBelt(mesh, placed(CROTCH_BELT, w, 1), 22);
  pad(mesh, (x, y, z) => [-388 - .927 * y + .375 * z, w + x, 297 + .375 * y + .927 * z], Z.TRIM, 0, 0, 0, 62, 16, 6, 6, 2, .85, 2);
}

// On the shoulder belt: two pierced alloy cheeks, the webbing looped round a roller between them, and a padded strap above.
function addAdjuster(mesh, w, hand) {
  const at = (x, y, z) => [-124 + .32 * y - .947 * z, w + hand * 73 + x, 520 + .947 * y + .32 * z];
  const cheek = filleted([[-34, 0, 3], [26, 0, 4], [30, 8, 4], [6, 15, 8], [-20, 22, 7], [-34, 14, 6]], .2);
  const holes = [[[-28, 4], [-15, 4], [-26, 14]], [[-9, 4], [6, 4], [-5, 13]]];
  for (const x of [-30, 30]) {
    const side = (u, v, d) => at(x + d, u, v);
    plate(mesh, side, Z.ALLOY, cheek, -1.5, 1.5, .6, .9, true);
    for (const hole of holes) for (const face of [-1, 1]) mesh.tri(...hole.map(([u, v]) => mesh.v(metres(side(u, v, face * 1.7)), [0, face, 0], Z.TRIM, 1)));
  }
  turned(mesh, (x, y, z) => at(z, 14 + x, 7 + y), Z.WEBBING, 0, 0, [[-28.6, 6.5], [28.6, 6.5]], 12, false);      // from cheek to cheek
  pad(mesh, at, Z.ALLOY, 0, -27, 6, 57, 10, 5, 3, 1.2, .9, 1);
  pad(mesh, at, Z.WEBBING, 0, -62, 3, 50, 62, 3, 3, 1, .9, 1);
  pad(mesh, at, Z.TRIM, 0, 84, 5, 62, 118, 11, 12, 3.4, .9);
}

// The pull that opens the lock: a yellow loop, stitched flat to a tab with a slot, on a red ring.
function addPull(mesh, lock) {
  const at = (x, y, z) => lock(26 + .985 * x + .17 * y, -19 - .17 * x + .985 * y, z - 7 + .16 * x);
  const ring = Array.from({ length: 15 }, (_, i) => { const a = i * Math.PI / 7; return at(8.5 * Math.cos(a), 8.5 * Math.sin(a), 11 + 2.5 * Math.cos(a)); });
  tube(mesh, ring, 2.9, Z.TOWSTRAP, .95, 8);
  turned(mesh, (x, y, z) => at(7 + z, y, 11 + x), Z.CHROME, 0, 0, [[0, 2.6], [9, 2.6], [10, 1.8], [18, 1.8]], 10);
  // The loop on edge, 1.6 mm thick and 16 mm wide.
  const bend = Array.from({ length: 13 }, (_, i) => { const a = Math.PI * (.5 + i / 12); return [32 + 13 * Math.cos(a), 10 * Math.sin(a)]; });
  const band = [[62, 1.6], [46, 7], ...bend, [46, -7], [62, -1.6]], [inner, outer] = [beside(band, .8), beside(band, -.8)];
  loft(mesh, band.map((_, i) => [[...inner[i], 1], [...outer[i], 1], [...outer[i], 17], [...inner[i], 17]].map(p => at(...p))), Z.SWITCH_YELLOW, .95);
  pad(mesh, at, Z.SWITCH_YELLOW, 82, 0, 2.4, 46, 17, 3, 2, 1, .95, 2);
  for (let i = 0; i < 5; i++) mark(mesh, (x, y, z) => at(69 + 5.5 * i + x + .45 * y, y, z), Z.TRIM, rounded(0, 0, 1.2, 12, .5, 1), 4.1, .9);
  pad(mesh, at, Z.MACHINED, 110, 0, 2.6, 16, 20, 4, 3, 1.4, .95, 2);
  mark(mesh, at, Z.TRIM, rounded(111, 0, 5, 13, 1.6, 2), 4.8, .5);
}

// A slotted flange, a silver drum with a dark cap, and the lever that turns with it.
function addCamLock(mesh, lock) {
  turned(mesh, lock, Z.ALLOY, 0, 0, [[-10, 25], [-4, 29], [-1.5, 30], [0, 29.4], [1, 25]], 30);
  turned(mesh, lock, Z.MACHINED, 0, 0, [[0, 23], [8, 22.4], [10, 21.4], [11, 19.4], [11.4, 13]], 28, false);
  turned(mesh, lock, Z.METAL, 0, 0, [[11, 13], [12.6, 13], [13.6, 11.6]], 20);
  for (let i = 0; i < 6; i++) {
    const a = (i + .5) * Math.PI / 3, slot = (x, y, z) => lock(26 * Math.cos(a) - x * Math.sin(a), 26 * Math.sin(a) + x * Math.cos(a) + y, z);
    mark(mesh, slot, Z.TRIM, rounded(0, 0, 9, 3, 1.2, 1), 1.3, .9);
  }
  plate(mesh, (x, y, z) => lock(-.8 * y - .6 * x, .6 * y - .8 * x, z), Z.MACHINED, filleted([[-7, 14, 3], [7, 14, 3], [6, 38, 5], [-6, 38, 5]]), 6.5, 10.5, 1.2, .95, true);
  // The ends of the belts.
  for (const [x, y] of [[-30, 4], [30, 4], [-22, -22], [22, -22]]) pad(mesh, lock, Z.ALLOY, x, y, -6, 17, 20, 4, 3, 1, .9, 1);
}

// ---- The headrest -----------------------------------------------------------------------------------------------------
// The block behind the helmet: a front pad hollowed for the helmet, sewn to a deep back pad. The sides are flat, the crown falls
// away to the rear, and the seam runs up one side, over the ridge and down the other, with pale stitches along its front. Two
// photographs give its height. The real one reaches 85 mm further forward, where the game's driver has his helmet.
const HEADREST = { foot: 645, crown: 856, ridge: -26 };      // ridge: its highest line, aft
// Half of its outline from above, from the middle of the front round to the back: [aft, right].
const HEADREST_PLAN = [
  ...[15, 28, 41, 53, 65, 77].map(x => [-38 - 18 * sstep(15, 88, x), x]), ...arc(-34, 88, 22, 180, 90, 6),
  [-24, 110.4], [-20, 108], [-16, 110.6], [12, 113.5], ...arc(46, 102, 14, 90, 0, 6),
];

function addHeadrest(mesh, w) {
  const { foot, crown, ridge } = HEADREST;
  const outline = [[-38, 0], ...HEADREST_PLAN, ...HEADREST_PLAN.slice().reverse().map(([s, x]) => [s, -x])];
  // What a quarter of an ellipse `reach` mm high leaves of a side at a height below the crown, and how far the foot is drawn in.
  const left = (h, reach) => Math.sqrt(1 - clamp(1 - (crown - h) / reach, 0, 1) ** 2), drawn = h => 9 * (1 - Math.sqrt(1 - clamp(1 - (h - foot) / 9, 0, 1) ** 2));
  const at = ([s, x], h) => [
    ridge + (s - ridge) * (s < ridge ? left(h, 45) : left(h, 95)) * (1 - drawn(h) / 58),
    w + x * (1 - (drawn(h) + 18 * (1 - left(h, 18))) / 112),
    h,
  ];
  const heights = [
    ...[0, 1.2, 4, 9, 60, 116, 134, 150, 164, 176, 186].map(d => foot + d),
    ...[0, 11, 22, 33, 44, 55, 66, 77].map(a => crown - 18 + 18 * Math.sin(radians(a))), crown - .2,
  ];
  loft(mesh, heights.map(h => outline.map(q => at(q, h))), Z.SUEDE, .9);
  const up = heights.slice(3).map(h => at([ridge - .5, 110.6], h));
  addStitches(mesh, [...up, ...up.slice().reverse().map(([s, x, h]) => [s, 2 * w - x, h])]);
  // The slots in the bulkhead the shoulder belts come out of.
  for (const hand of [-1, 1]) mark(mesh, (x, y, z) => [74 - z, w + x, y], Z.TRIM, rounded(hand * 66, 637, 62, 16, 6, 2), 1, .6);
}

// Pale thread along a seam that runs in a plane across the car: a stitch of 1.9 mm every 3 mm.
function addStitches(mesh, path) {
  let run = 0;
  for (let i = 1; i < path.length; i++) {
    const a = path[i - 1], way = vSub(path[i], a), length = Math.hypot(...way), t = vScale(way, 1 / length);
    const out = vNorm(vCross(way, [1, 0, 0])), side = vScale(vNorm(vCross(t, out)), .4);
    for (; run < length; run += 3) {
      const p = vAdd(a, vScale(t, run)), q = vAdd(p, vScale(t, 1.9));
      flat(mesh, [vSub(p, side), vSub(q, side), vAdd(q, side), vAdd(p, side)].map(v => vAdd(v, vScale(out, .3))), out, Z.MACHINED);
    }
    run -= length;
  }
}

// ---- The cushions beside the head -------------------------------------------------------------------------------------
// As photographed on the open door and from both sides of the car. A ledge runs along the top; under it the front part is
// scooped out almost to the board, and an S-shaped step brings it to full depth. Beside the helmet it climbs, on a pad of its
// own. It widens from front to back. Heights are measured from the ledge's inner edge, stations from the front end.
const LEDGE = -24, FOOT = -80;                   // underside of the ledge, lower edge
const STEP = 138, FLARE = 32, JOINT = 296;       // the step under the ledge, how far it runs aft on its way down, the pads' seam
const NOSE = 9;                                  // radius of the rounded ends
const DEPTH = [[0, 49], [60, 51], [130, 56], [200, 63], [270, 71], [340, 77], [440, 86]];
// The height of its top along the board and along the outer fold.
const INNER = pchipPts([[0, 0], [240, 0], [264, 2], [283, 7], [300, 20], [319, 45], [340, 67], [361, 81], [383, 87], [410, 88], [800, 88]]);
const FOLD = pchipPts([[0, -4], [60, -6], [130, -9], [210, -13], [250, -14], [281, -5], [298, 6], [327, 30], [346, 47], [365, 63], [384, 74], [410, 79], [800, 79]]);
// How much of FLARE a station takes, and how far the back of a door's cushion follows the door's frame inwards.
const SLOPE = pchipPts([[0, 0], [35, 0], [115, 1], [180, 1], [250, 0], [800, 0]]);
const SWEEP = pchipPts([[0, 0], [245, 0], [415, 10], [475, 17], [567, 30], [620, 50], [800, 60]]);

// The outline at station x of a cushion `out` deep, [out from the board, up]: `by` draws it in for the rounded ends, `full` goes from
// scooped out (0) to full depth (1).
function cushionOutline(x, out, by, full) {
  const inner = INNER.eval(x) - by, fold = FOLD.eval(x) - by, ledge = LEDGE + .4 * by, low = FOOT + by, r = Math.min(8, fold - ledge - 4);
  const floor = h => Math.max(1, lerp(8, 21, (ledge - h) / (ledge - FOOT)) + 6 * Math.max(0, 1 - x / 30) - by);
  const top = [[.5, inner - 5], [2, inner - 1.5], [6, inner], [.55 * out, lerp(inner, fold, .55) + 1.2]];
  const roll = [80, 52, 26, 0].map(radians).map(a => [out - r + r * Math.cos(a), fold - r + r * Math.sin(a)]);
  const scooped = [
    [out, Math.min(ledge + 4, fold - r - .5)], [out - 1.2, ledge + 1.1], [out - 4, ledge], [floor(ledge) + 5, ledge + 1], [floor(ledge) + 1.4, ledge - .6],
    ...[ledge - 5, ledge - 18, ledge - 34, low + 8].map(h => [floor(h), h]), [.8 * floor(low), low + 2.3], [.4 * floor(low), low],
  ];
  const deep = [...[0, .04, .1, .17, .25, .35, .55, .75, 1].map(k => [out, lerp(fold - r - 1.5, low + 7, k)]), [out - 2, low + 2], [out - 7, low]];
  return [...top, ...roll, ...scooped.map(([o, h], i) => [lerp(o, deep[i][0], full), lerp(h, deep[i][1], full)]), [0, low]];
}

const RIDGE = [-110, -90, -74, -60, -47, -35, -24, -14, -6, 0, 6, 14, 22];   // stations about the ridge of a cushion that has one

// `place` takes [aft of the front end, out from the board, up]. With a `ridge` the cushion closes in behind the helmet there and
// slants back to its `end`; with `sweep` its back follows the door's frame inwards; `joint` shows the seam between its two pads.
function sideCushion(mesh, place, end, { ridge = 0, sweep = false, joint = false } = {}) {
  const depth = pchipPts(ridge ? [...DEPTH, [ridge - 90, 94], [ridge - 32, 114], [ridge, 128], [ridge + 9, 126], [ridge + 70, 94], [800, 94]] : [...DEPTH, [800, 86]]);
  const lean = pchipPts(ridge ? [[0, 0], [ridge - 120, 0], [ridge, 30], [ridge + 70, 22], [800, 22]] : [[0, 0], [800, 0]]);
  const section = (x, by, full, seam = 0) => {
    const out = depth.eval(x) - by - seam;
    return cushionOutline(x, out, by, full).map(([o, h]) => {
      const t = 2 * clamp((LEDGE - h) / (LEDGE - FOOT), 0, 1) - 1, aft = FLARE * SLOPE.eval(x) * .5 * (1 + Math.sign(t) * Math.abs(t) ** 2.2);
      return place(x + aft, o + (sweep ? SWEEP.eval(x) * (1 - o / out) : 0) + lean.eval(x) * o / out * (h - FOOT) / 168, h);
    });
  };
  const scooped = xs => xs.map(x => section(x, 0, 0)), deep = xs => xs.map(x => section(x, 0, 1));
  const nose = [90, 72, 54, 36, 18, 0].map(radians).map(a => [NOSE - NOSE * Math.sin(a), NOSE - NOSE * Math.cos(a)]);
  // The step: a crisp edge under the ledge, then a quarter of an ellipse. [aft, how full]
  const step = [[-2, 0], [-.6, .015], [0, .08], ...[0, 13, 26, 39, 52, 65, 78, 90].map(radians).map(a => [.5 + 16.5 * (1 - Math.cos(a)), .68 + .32 * Math.sin(a)])];
  const seam = [[-3.5, 0], [-1, 1.2], [0, 2.4], [1, 1.2], [3.5, 0]];
  loft(mesh, [
    ...nose.map(([x, by]) => section(x, by, 0)), ...scooped([35, 65, 92, 115]), ...step.map(([aft, full]) => section(STEP + aft, 0, full)),
    ...deep([185, 220, 245, 258, 270, 280, 288]), ...(joint ? seam.map(([aft, by]) => section(JOINT + aft, 0, 1, by)) : deep([JOINT])),
    ...deep([303, 310, 318, 326, 334, 342, 350, 359, 369, 381, 396, 415, 440, ...(ridge ? RIDGE.map(d => ridge + d) : [465])].filter(x => x < end - 15)),
    ...nose.slice().reverse().map(([x, by]) => section(end - x, by, 1)),
  ], Z.SUEDE, .9);
}

// The outer cushions ride on the doors. The driver's stands further forward and closes in behind his helmet. `board`: the length of the
// board, where the cushion stands proud of it.
const BOARD = 450;                               // the face of the board they stand on, right or left of the middle
const DOOR_CUSHIONS = { '-1': { tip: -645, level: 707, length: 655, ridge: 570 }, 1: { tip: -408, level: 671, length: 415, board: 408 } };
function addDoorCushion(mesh, hand) {
  const { tip, level, length, ridge } = DOOR_CUSHIONS[hand];
  mesh.curPart = hand < 0 ? PKG.PART.DOOR_L : PKG.PART.DOOR_R;
  sideCushion(mesh, (x, out, h) => [tip + x, hand * (BOARD - out), level + h], length, { ridge, sweep: true });
  addDoorBoard(mesh, hand);
  mesh.curPart = PKG.PART.BODY;
}

// The inside of the door's skin at a height: how far out it is.
function doorSkin(s, h) {
  let [low, high] = [.3, .56];
  for (let i = 0; i < 20; i++) { const w = (low + high) / 2; if (ghEvalAtSW(s / 1000, w).h * 1000 > h) low = w; else high = w; }
  return low * 1000;
}

// The carbon board behind a door's cushion, boxed in to the door's frame under the window.
function addDoorBoard(mesh, hand) {
  const { tip, level, length, board: end = length } = DOOR_CUSHIONS[hand];
  const along = [8, 70, 140, 210, 250, 268, 280, 290, 300, 310, 320, 330, 341, 353, 368, 390, 440, 500, 540, 580, 620].filter(x => x < end - 10);
  loft(mesh, [...along, end].map(x => {
    const s = tip + x, top = level - 5 + INNER.eval(x), board = BOARD - SWEEP.eval(x), skin = doorSkin(s, top);
    const edge = greenhouseEdge(s / 1000), sill = edge.w * 1000, high = edge.h * 1000;
    const upper = [skin - 12, top - 2], outer = [sill - 22, Math.min(high - 3, top - 5)], inner = [sill - 54, Math.min(high - 9, top - 8)], lower = [board + 10, level - 99];
    return [
      [board - 1, level - 98], [board - 1, top - 2], [board + 1, top], [skin - 14, top], upper,
      ...rolled(upper, outer, inner, 7), ...rolled(outer, inner, lower, 7), lower, [board + 8, level - 100],
    ].map(([w, h]) => [s, hand * w, h]);
  }), Z.CARBON, .85, true, { tangent: bisector });
}

// w: the seat's middle; aft: how far behind the driver's place it stands. Returns the vertices of its belts.
function addSeat(mesh, w, aft = 0) {
  const start = mesh.vertexCount;
  addSeatShell(mesh, w);
  const first = mesh.vertexCount;
  addHarness(mesh, w);
  const belt = { first, count: mesh.vertexCount - first };
  addHeadrest(mesh, w);
  for (let v = start; v < mesh.vertexCount; v++) mesh.p[v * 3 + 2] += aft / 1000;
  return belt;
}

export { DRIVER, PASSENGER, STAGGER, sideCushion, addSeat, addDoorCushion };
