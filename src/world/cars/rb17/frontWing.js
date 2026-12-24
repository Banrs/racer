// RB17 front wing, read from 001, 002, 003, 004 and 012. Main plane and flap end in an arch each, come down as a wall and curl in
// under the car again. The footplate runs from the walls to the front tyre and rises to a crest, which carries the end plate.
// Car frame [s aft, w right, h up] in metres; the tables are in mm.
import { TAU, bezier, chordLengths, clamp, columns, cubicPts, emitLattice, lerp, linspace, pchipPts, sstep, sstep5, vAdd, vCross, vLerp, vNorm, vScale, vSub } from './cad.js';
import { panelSurface } from './body.js';
import { addJoint, curveThrough, mmCurve, offset } from './carbonDetails.js';
import { border, loft, screw, sheet, spaced, strut } from './rearShapes.js';
import { PKG } from './package.js';
import { ZONE } from '../../carslot.js';

const FLAP_PART = PKG.PART.FRONT_FLAP;

// ---- Elements --------------------------------------------------------------------------------------

// Height of a wing section above its chord, in mm, by [fraction of the chord, height]. The nose is round: heights go with the root.
function foilSide(rows) {
  const curve = pchipPts(rows.map(([x, y]) => [Math.sqrt(x), y]));
  return q => curve.eval(q);
}

// An element of the wing through rows of [nose s, w, h, tail s, w, h, share of the wing section]; what is not wing section is an even
// sheet. The skin runs from q = -1 at the tail over the upper or outer side to 0 at the nose, and back underneath to 1.
function element(table, { upper, lower, sheet: { half, tail, nose, bow } }) {
  const rows = table.map(row => row.slice(0, 6).map(x => x / 1000));
  const along = chordLengths(rows.map(r => vLerp(r.slice(0, 3), r.slice(3), .4)));
  // The curves are smooth across the car and do not swing along it.
  const rails = rows[0].map((_, k) => (k % 3 ? cubicPts : pchipPts)(rows.map((r, i) => [along[i], r[k]])));
  const share = pchipPts(table.map((row, i) => [along[i], row[6]])), end = along.at(-1);

  // Point at t along the element and q round its section.
  const at = (t, q) => {
    const p = rails.map(r => r.eval(t)), v = rails.map(r => r.deriv(t)), front = p.slice(0, 3), chord = vSub(p.slice(3), front);
    const up = vNorm(vCross(chord, vAdd(v.slice(0, 3), v.slice(3)))), x = q * q;
    const round = Math.sqrt(1 - (1 - Math.min(1, x * Math.hypot(...chord) / nose)) ** 2), plain = lerp(half, tail, sstep5(.55, 1, x)) * round;
    const wall = 4 * bow * x * (1 - x) + (q < 0 ? plain : -plain), foil = (q < 0 ? upper : lower)(Math.abs(q)) / 1000;
    return offset(offset(front, chord, x), up, lerp(wall, foil, share.eval(t)));
  };
  const point = (t, q) => {
    const d = 2e-4, e = 2e-3, across = vSub(at(t + d, q), at(t - d, q)), over = vSub(at(t, Math.min(1, q + e)), at(t, Math.max(-1, q - e)));
    return { p: at(t, q), n: vNorm(vCross(across, over)) };
  };

  // Parameter t at which the skin along q comes down to the height h, on the wall beyond t0.
  const down = (q, h, t0) => border(t => at(t, q)[2] > h, t0, t0 + .11);
  // Point of the upper or outer side over the plan position (s, w).
  const over = (s, w) => {
    let q = -.5, t = border(t => at(t, q)[1] < w, 0, end);
    for (let i = 0; i < 12; i++) {
      q = -border(q => at(t, -q)[0] < s, 0, 1);
      t = border(t => at(t, q)[1] < w, Math.max(0, t - .05), Math.min(end, t + .05));
    }
    return point(t, q);
  };
  return { at, point, over, down, end, along };
}

// Skin through sections of an element, from tail to tail round the nose, with a flat face across the tail and on the ends asked for.
// `centre`: the first section lies on the car's centre plane.
function emitElement(mesh, sections, { part, ends: [first, final], centre = false }) {
  const last = sections[0].length - 1, opts = { zone: ZONE.CARBON, part, onAxis: centre };
  emitLattice(mesh, sections, { ...opts, ao: p => lerp(.55, 1, sstep5(.045, .1, p[2])) });
  const middle = (ring, j) => vLerp(ring[j].p, ring[last - j].p, .5);
  emitLattice(mesh, sections.map(ring => {
    const n = vNorm(vSub(middle(ring, 0), middle(ring, 1)));
    return [ring[last], ring[0]].map(({ p }) => ({ p, n }));
  }), { ...opts, ao: .8 });
  const endFace = (ring, next) => {
    const n = vNorm(vSub(ring[last / 2].p, next[last / 2].p));
    emitLattice(mesh, ring.slice(0, last / 2 + 1).map((a, j) => [a, ring[last - j]].map(({ p }) => ({ p, n }))), { zone: ZONE.TRIM, part, ao: .4 });
  };
  if (first) endFace(sections[0], sections[1]);
  if (final) endFace(sections.at(-1), sections.at(-2));
}

// Stations along an element, and places q round its section, that keep the chord error below SAG.
const SAG = .0003;
const spanwise = ({ at }, from, to, step) => spaced(t => [-.6, 0, .4, 1].map(q => at(t, q)), from, to, SAG, step);
function chordwise({ at }, stations) {
  const half = spaced(q => stations.flatMap(t => [at(t, q), at(t, -q)]), 0, 1, SAG, .06);
  return [...half.slice(1).reverse().map(q => -q), ...half];
}

// Main plane from the car's centre to the inner edge of the lip under its arch.
const main = element([
  [-2630, 0, 83.8, -2364, 0, 86, 1], [-2628, 130, 84.4, -2362, 130, 87, 1], [-2622, 230, 88.6, -2358, 230, 90.3, 1],
  [-2612, 330, 94.8, -2351, 330, 96.4, 1], [-2600.5, 420, 104.8, -2340, 420, 106, 1], [-2586.5, 510, 119, -2323, 510, 116.4, .95],
  [-2573, 580, 131.2, -2310.5, 580, 124, .87], [-2561.5, 630, 140, -2306, 625, 128.4, .8], [-2553, 661, 145.8, -2303.5, 650, 130, .78],
  [-2547.5, 685, 149, -2302, 668, 128.6, .78], [-2543.5, 704, 148.4, -2301, 681, 123.4, .72], [-2540, 720, 143.4, -2300, 690.5, 115, .3],
  [-2537, 734, 132.4, -2300, 698, 103.6, .05], [-2535, 743, 117, -2300, 702.2, 91, 0], [-2533.5, 748, 98, -2300, 704, 79, 0],
  [-2532.5, 749.5, 81, -2300, 703.8, 71, 0], [-2532.5, 746.5, 69, -2300, 701.5, 64.4, 0], [-2531.5, 739, 62.6, -2300, 697.5, 59.6, 0],
  [-2526, 727.5, 58.6, -2300, 693.5, 56.4, 0], [-2504, 713, 56, -2300, 690, 54.4, 0], [-2468, 700.8, 54.2, -2300, 687.4, 53.4, 0],
  [-2408, 691.6, 53, -2300, 685.6, 52.8, 0], [-2340, 686.4, 52.4, -2300, 684.4, 52.4, 0],
], {
  upper: foilSide([[0, 0], [.004, 2.6], [.012, 4.2], [.03, 5.2], [.07, 4.6], [.14, 1.4], [.28, -4], [.46, -8], [.66, -8.2], [.86, -3.8], [1, 1.1]]),
  lower: foilSide([[0, 0], [.004, -5.8], [.012, -10], [.03, -15.4], [.07, -21.6], [.14, -27],
    [.28, -32], [.44, -33.4], [.6, -31], [.78, -21.6], [.92, -9], [1, -1.1]]),
  sheet: { half: .004, tail: .0011, nose: .009, bow: .0115 },
});

// Flap from its running clearance beside the keel to the inner edge of its lip. Up to the split it turns about its pivot; the arch
// beyond stands on the footplate.
const flap = element([
  [-2366, 18.5, 98, -2200, 18.5, 144.6, 1], [-2364, 150, 101, -2198.5, 150, 146.4, 1], [-2360, 260, 107.6, -2194.4, 260, 150, 1],
  [-2355, 345, 116.4, -2184.5, 345, 154, 1], [-2346, 410, 123.6, -2168.5, 410, 158.8, 1], [-2334.5, 470, 131.2, -2144.8, 470, 166, 1],
  [-2323.5, 525, 138, -2121.5, 526, 175.4, 1], [-2316, 575, 143.6, -2100, 571, 183.8, 1], [-2312.5, 612, 149.2, -2085.5, 596, 187.6, 1],
  [-2312, 638, 154.2, -2068, 615, 188.8, .95], [-2313, 660, 157.4, -2050, 630, 185.8, .8], [-2312, 677, 153, -2038.5, 645.5, 178.4, .55],
  [-2308.5, 697, 145.4, -2032.5, 661, 164, .25], [-2306.5, 713, 132, -2030.5, 674.5, 145, .05], [-2306, 724.5, 115, -2030, 684.5, 124, 0],
  [-2307, 732.4, 97, -2030, 690, 102, 0], [-2309, 737.6, 80, -2030, 690.4, 84, 0], [-2310, 738.8, 69, -2030, 686.6, 72.6, 0],
  [-2310, 735, 61.4, -2030, 679.4, 63.4, 0], [-2307, 723, 56.4, -2030, 668, 57.4, 0], [-2296, 704, 54.2, -2030, 656, 54.6, 0],
  [-2272, 688, 53.2, -2030, 647, 53.4, 0], [-2210, 672.5, 52.6, -2030, 639, 52.6, 0], [-2120, 651, 52, -2030, 631, 52, 0],
  [-2070, 623, 51.6, -2030, 618, 51.6, 0],
], {
  upper: foilSide([[0, 0], [.008, 4.4], [.025, 7], [.06, 7.6], [.15, 5], [.3, -.2], [.5, -4.8], [.7, -5.8], [.86, -3.4], [1, 1]]),
  lower: foilSide([[0, 0], [.008, -5], [.025, -8.4], [.06, -12], [.15, -16.6], [.3, -19.4], [.5, -18.6], [.7, -13.6], [.86, -7.4], [1, -1]]),
  sheet: { half: .0055, tail: .0011, nose: .014, bow: .0065 },
});

// Where the walls under the two arches start.
const MAIN_WALL = main.along[11], FLAP_WALL = flap.along[12];

// The moving part of the flap ends at an upright cut, which stays clear of the arch beyond it as the flap turns: [s, w].
const SPLIT = pchipPts([[-2.33, .632], [-2.275, .6288], [-2.19, .618], [-2.079, .603], [-2.05, .599]]), RUNNING_GAP = .0005;
// Point of the skin at q, `beyond` metres outboard of the cut.
function cutFlap(q, beyond) {
  const t = border(t => { const [s, w] = flap.at(t, q); return w < SPLIT.eval(s) + beyond; }, flap.along[6], FLAP_WALL);
  return flap.point(t, q);
}

function addMainPlane(mesh) {
  const round = chordwise(main, [.2, .5, MAIN_WALL]);
  emitElement(mesh, spanwise(main, 0, main.end, .09).map(t => round.map(q => main.point(t, q))), { ends: [false, true], centre: true });
}

function addFlap(mesh) {
  const round = chordwise(flap, [.2, .55, FLAP_WALL]), sections = ts => ts.map(t => round.map(q => flap.point(t, q)));
  const [inner, outer] = [-1, 1].map(side => round.map(q => cutFlap(q, side * RUNNING_GAP / 2)));
  emitElement(mesh, [...sections(spanwise(flap, 0, flap.along[8], .09)), inner], { part: FLAP_PART, ends: [true, true] });
  emitElement(mesh, [outer, ...sections(spanwise(flap, flap.along[10], flap.end, .05))], { ends: [true, true] });
  // A seal on the moving part hides the gap; it ends just short of the arch, so that it never rubs.
  emitLattice(mesh, round.map(q => [-.0008, .0002].map(beyond => {
    const { p, n } = cutFlap(q, beyond);
    return { p: offset(p, n, .0002), n };
  })), { zone: ZONE.TRIM, ao: .25, part: FLAP_PART });
}

// ---- Footplate --------------------------------------------------------------------------------------

const PLATE = { half: .0024, top: .068, tail: -1.910 };

// Rows across the car: leading edge [s, w, h], then [w, h] at the tyre.
const plateRails = curveThrough([
  [-2527.5, 756, 65.6, 705, 65], [-2508, 830, 65.7, 825, 65], [-2488, 880, 66, 880, 65], [-2473.5, 907, 66.3, 915, 65.1],
  [-2458.5, 929, 67.4, 942, 65.6], [-2446, 947, 70.6, 961, 66.8], [-2434, 963, 77.6, 978, 68.7], [-2423, 978, 86.2, 994, 70.9],
  [-2412, 992, 93, 1009, 72.7], [-2399.5, 1005, 96.6, 1021.5, 73.6], [-2385.5, 1016, 97, 1030.5, 73.4], [-2370.5, 1025.6, 94.4, 1037, 71.6],
  [-2356.5, 1033.4, 89.4, 1040.8, 68.4], [-2343.5, 1039.6, 82, 1043, 64], [-2330.5, 1044.2, 72.4, 1044.4, 58.6],
  [-2317.5, 1047.2, 61.6, 1044.8, 53], [-2305, 1047.6, 51.2, 1044.6, 47.6], [-2296, 1046.6, 43.2, 1043.8, 43],
]);

// Inner end of the footplate in plan, inside the walls. Between them it runs under the arch of the flap.
const plateInner = (() => {
  const inWall = (wall, t0) => linspace(0, 1, 16).map(q => {
    const t = wall.down(q, .0656, t0);
    return vLerp(wall.at(t, q), wall.at(t, -q), .4);
  });
  const front = inWall(main, MAIN_WALL).filter(p => p[0] < -2.303), back = inWall(flap, FLAP_WALL).filter(p => p[0] > -2.29);
  return pchipPts([...front, [-2.299, .698], ...back, [PLATE.tail, .705]].map(([s, w]) => [s, w]));
})();

// Middle of the plate at t along its leading edge and the fraction x of the way back.
function plateMiddle(t, x) {
  const [s0, w0, h0, w1, h1] = plateRails(t), s = lerp(s0, PLATE.tail, x), w = lerp(w0, w1, x), inner = 1 - sstep5(0, .075, t);
  return [s, inner ? lerp(w, lerp(plateInner.eval(s), w, t / .075), inner) : w, lerp(h0, h1, x)];
}

// Top of the footplate over a plan position.
function plateTop(s, w) {
  const across = t => { const [s0] = plateRails(t); return (s - s0) / (PLATE.tail - s0); };
  const t = border(t => plateMiddle(t, across(t))[1] < w, 0, plateRails.end), x = across(t), d = 1e-3;
  const n = vNorm(vCross(vSub(plateMiddle(t, x + d), plateMiddle(t, x - d)), vSub(plateMiddle(t + d, x), plateMiddle(t - d, x))));
  return { p: offset(plateMiddle(t, x), n, PLATE.half), n };
}

function addFootplate(mesh) {
  // The plate is straight along x but for its inner end, which has to stay inside the walls.
  const xs = [0, .07, .20, .32, .46, .64, .82, 1], reach = plateRails.end;
  const ts = [0, .035, ...spaced(t => [plateMiddle(t, 0), plateMiddle(t, 1)], .075, reach, .0002, .06)];
  sheet(mesh, ts.map(t => xs.map(x => plateMiddle(t, x))), { half: PLATE.half, open: (i, j, k, l) => i + k > 0 && j + l < 2 * (xs.length - 1), ao: 1 });
}

// Hollow fillet between a wall and the footplate, along the skin from one place on its section to another. `size` is its radius at
// a point of the wall.
function addFoot(mesh, wall, t0, from, to, size) {
  const SUNK = .0004; // more than the chord error of the wall
  const row = q => {
    const r = size(wall.point(wall.down(q, PLATE.top, t0), q).p), { p, n } = wall.point(wall.down(q, PLATE.top + r, t0), q);
    const out = vNorm([n[0], n[1], 0]), centre = offset([p[0], p[1], PLATE.top + r], out, r - SUNK);
    return linspace(0, Math.PI / 2, 6).map(a => {
      const d = vAdd(vScale(out, Math.cos(a)), [0, 0, Math.sin(a)]);
      return { p: offset(centre, d, -r), n: d };
    });
  };
  const rows = spaced(q => { const all = row(q); return [all[0].p, all.at(-1).p]; }, from, to, .00015, .06).map(row);
  emitLattice(mesh, rows, { zone: ZONE.CARBON, ao: .85 });
  addJoint(mesh, rows.map(row => row[0]));
}

// ---- End plate --------------------------------------------------------------------------------------

// The end plate stands on the crest, leans in at the top and turns out towards the tail. Its middle by the station, its rear edge by
// the height, its upper edge by the station, in mm.
const endNose = mmCurve([[-2360, 1001], [-2299, 1006.4], [-2222, 1013.6], [-2144, 1018.4], [-2102, 1021], [-2054, 1027], [-1960, 1038.4], [-1900, 1045]]);
const endRear = mmCurve([[43, -1902], [75, -1910], [99, -1916.8], [128, -1925.6], [161, -1935], [205, -1945.5], [252, -1953.5], [259, -1954.5]]);
const endCrest = mmCurve([
  [-2362, 91.9], [-2352, 94.8], [-2340, 98], [-2327, 102.2], [-2314, 107.8], [-2300, 115.6], [-2282, 127.4], [-2245, 153], [-2182, 197.4],
  [-2144, 224.6], [-2124, 238], [-2112, 243.8], [-2098, 248.4], [-2078, 251.4], [-2040, 253.4], [-1990, 256.2], [-1953, 258.2],
]);
// Shut line of its foot, inner and outer side.
const endFoot = [
  [[-2362, 990.4], [-2356, 982.5], [-2345, 978], [-2323, 975], [-2292, 978.5], [-2246, 988.6], [-2183, 998.6], [-2105, 1006.6], [-2000, 1015], [-1910, 1020]],
  [[-2362, 990.6], [-2358, 1004.5], [-2347, 1016.6], [-2323, 1027.4], [-2277, 1035], [-2214, 1038.6], [-2105, 1041], [-2000, 1041.6], [-1910, 1041]],
].map(mmCurve);

// Its rear edge stands upright and bends in to the foot.
const endMiddle = (h, s) => endNose.eval(s) + sstep(-2.15, -1.92, s) * (.002 * sstep(.25, .2, h) - .012 * sstep(.122, .076, h));

function addEndPlate(mesh) {
  const NOSE = -2.362;
  strut(mesh, {
    nose: NOSE, heel: PLATE.tail, tip: -1.953, crest: endCrest, rear: endRear, foot: s => endFoot.map(side => side.eval(s)),
    skin: (s, w) => { const { p, n } = plateTop(s, w); return { h: p[2], n }; },
    blade: (h, s) => [endMiddle(h, s), lerp(.0040, .0018, sstep5(-2.3, -1.95, s))],
    rise: .017, sag: .0005,
  });
  for (const side of endFoot) {
    const stations = spaced(s => [[s, side.eval(s), 0]], NOSE + .0001, PLATE.tail, .0002, .05);
    addJoint(mesh, stations.map(s => plateTop(s, side.eval(s))));
  }
  // Joint across the crest ahead of it (012).
  addJoint(mesh, [[-2.3516, 1.0142], [-2.3609, 1.0192], [-2.372, 1.0232]].map(q => plateTop(...q)));
}

// ---- Joints and fittings ---------------------------------------------------------------------------

// Joint through plan points [s, w] in mm of an element's upper side.
function addPlanJoint(mesh, wing, points, part) {
  const line = curveThrough(points.map(([s, w]) => [s, w, 0]));
  addJoint(mesh, spaced(t => [line(t)], 0, line.end, .0002, .03).map(t => wing.over(...line(t))), part);
}

// Joint across the main plane, hatch over the flap's pivot, plate under the bracket (012).
function addWingJoints(mesh) {
  addPlanJoint(mesh, main, [[-2556, 639.5], [-2513, 633.5], [-2439, 623], [-2366, 612.5], [-2312, 604.5]]);
  addPlanJoint(mesh, flap, [[-2309, 604.5], [-2300, 602.5], [-2284, 601], [-2276.8, 603.5], [-2274, 608.5], [-2272.6, 616]], FLAP_PART);
  addPlanJoint(mesh, flap, [[-2270.6, 633], [-2269, 640], [-2267, 652], [-2269, 659], [-2276, 662.5], [-2295, 665.5], [-2308, 667.5]]);
  addPlanJoint(mesh, main, [[-2352, 629], [-2360, 630], [-2368, 636], [-2371.2, 646], [-2369, 656], [-2361, 663.5], [-2347, 666.5]]);
  for (const [wing, s, w] of [[flap, -2.28, .638], [flap, -2.2772, .6525], [main, -2.3585, .6365], [main, -2.357, .657]]) {
    const { p, n } = wing.over(s, w);
    screw(mesh, p, n, .0034);
  }
}

// Blade from the main plane up to the flap's pivot. At the top it bends outwards into the leading edge of the arch (002, 012).
function addPivotBracket(mesh) {
  const w = 649.3, foot = main.over(-2.345, w / 1000).p[2] * 1000, chord = [.032, 0, -.00192];
  const front = curveThrough([
    [-2354, w, foot - 3], [-2351.6, w, foot + 1], [-2340, w, 144.5], [-2328, w, 151.6], [-2319, 650.6, 156.4], [-2314.6, 655, 158.4], [-2312, 662, 158], [-2305, 672, 153],
  ]);
  const net = spaced(t => [front(t)], 0, front.end, .00025, .02).map(t => [0, .5, 1].map(x => offset(front(t), chord, x)));
  sheet(mesh, net, { half: ([, w]) => lerp(.0021, .0034, sstep(.650, .660, w)), open: (i, j, k, l) => j + l === 0, ao: .9 });
}

// ---- Stay between the fender's leg and the end plate --------------------------------------------------

// Outline of its pad on the leg as 001 shows it from ahead: [w, h] every 30 degrees, from the outer side over the top.
const PAD = [[978, 165.1], [976.3, 173.4], [969.6, 178.3], [961, 178.6], [953.3, 175.8], [947.1, 170.4], [943.6, 162.2], [944.8, 153.8], [951.1, 149.5], [959.7, 150],
  [967.9, 152.9], [974.5, 157.6]];

// Place { p, n } on the front face of the painted leg at a width and a height: Newton steps from the nearest of a few samples. A step
// that would leave the face is shortened.
const legFront = (() => {
  const leg = panelSurface('fenderF'), [u0, u1, v0, v1] = leg.domain, at = (u, v) => ({ u, v, ...leg.frame(u, v) });
  const ahead = ({ p, n }) => n[0] < -.1 && p[0] < -1.96;
  const samples = linspace(u0, u1, 60).flatMap(u => linspace(v0, v1, 30).map(v => at(u, v))).filter(f => ahead(f) && f.p[2] < .3);
  return (w, h) => {
    const miss = ({ p }) => Math.hypot(p[1] - w, p[2] - h), nearer = (a, b) => (ahead(b) && miss(b) < miss(a) ? b : a);
    let best = samples.reduce(nearer);
    for (let k = 0; k < 20 && miss(best) > 1e-6; k++) {
      const { u, v, p, su, sv } = best, dw = w - p[1], dh = h - p[2], det = su[1] * sv[2] - su[2] * sv[1];
      const du = dw * sv[2] - dh * sv[1], dv = dh * su[1] - dw * su[2];
      best = [1, .5, .25, .1, .03].map(x => at(clamp(u + x * du / det, u0, u1), clamp(v + x * dv / det, v0, v1))).reduce(nearer, best);
    }
    return best;
  };
})();

// A flat plate that spreads into a domed pad on the leg and into a fillet on the end plate.
function addStay(mesh) {
  const PLATE_H = .162, FRONT = -2.029, BACK = -1.978, HALF = .0019, SIDES = 24;
  const angles = linspace(0, TAU, SIDES + 1), power = (x, k) => Math.sign(x) * Math.abs(x) ** k;
  // Section of the plate at a width: an oval with a sharp front and rear, larger where it meets the end plate.
  const section = w => {
    const end = Math.max(0, 1 - Math.max(0, 1.026 - w) / .018) ** 3;
    return angles.map(a => [lerp(FRONT, BACK + .012 * end, .5 + .5 * power(Math.cos(a), .4)), w, PLATE_H + power(Math.sin(a), .8) * (HALF + .006 * end)]);
  };
  // The pad's rim, 1.6 mm thick. The skin bulges below the pad, so its dome is laid over places on the skin well inside the outline.
  const [padW, padH] = columns([-2, -1, ...PAD.keys(), 12, 13, 14].map(k => [k * Math.PI / 6, ...PAD.at(k % 12)]), cubicPts);
  const outline = angles.map(a => legFront(padW.eval(a) / 1000, padH.eval(a) / 1000)), rim = lift => outline.map(({ p, n }) => offset(p, n, lift));
  const dome = outline.map(({ p: [, w, h] }) => {
    const { p, n } = legFront(lerp(w, .9605, .45), lerp(h, .1635, .45));
    return offset(p, n, .0065);
  });
  const start = section(.990), top = rim(.0016);
  const spread = [.22, .44, .64, .84, 1].map(t => start.map((p, j) => bezier(p, [p[0], .9795, p[2]], dome[j], top[j], t)));
  loft(mesh, [...[1.028, 1.025, 1.021, 1.012].map(section), start, ...spread, rim(.0008), rim(-.0006)], { ends: [false, false] });
}

function addFrontWing(mesh) {
  addMainPlane(mesh);
  addFlap(mesh);
  addFootplate(mesh);
  addFoot(mesh, main, MAIN_WALL, -.12, -.995, p => .012 * lerp(.08, 1, sstep(-2.531, -2.497, p[0])));
  addFoot(mesh, flap, FLAP_WALL, .5, -.995, () => .013);
  addEndPlate(mesh);
  addPivotBracket(mesh);
  addStay(mesh);
  addWingJoints(mesh);
}


export { addFrontWing, main };
