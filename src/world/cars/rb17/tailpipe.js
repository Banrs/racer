// The tailpipe in the end of the engine cover: a rounded square cut across a bent tube, with a divider (005, 007, 008, 009,
// 013). Car frame [s aft, w right, h up], metres.
import { ZONE } from '../../carslot.js';
import { clamp, emitLattice, lerp, linspace, pchipPts, sstep, vAdd, vCross, vNorm, vScale, vSub } from './cad.js';
import { COLLAR } from './duct.js';
import { duct } from './ductShape.js';

// Normal of a lattice of points at (i, j), from the chords between its neighbours.
function chordNormal(rows, i, j) {
  const at = (i, j) => rows[clamp(i, 0, rows.length - 1)][clamp(j, 0, rows[0].length - 1)];
  return vCross(vSub(at(i + 1, j), at(i - 1, j)), vSub(at(i, j + 1), at(i, j - 1)));
}

// The mouth lies in a plane that leans back; run and rise are its half height along the car and upwards.
const PIPE = { centre: [1.6725, 0, .7073], run: .0716, rise: .0636, breadth: .0815, power: 2.415 };
const LENGTH = Math.hypot(PIPE.run, PIPE.rise), up = vNorm([-PIPE.run, 0, PIPE.rise]), out = vNorm([PIPE.rise, 0, PIPE.run]);
// The point that lies u up the mouth's plane, w to the right and d out of it.
const onPipe = (u, w, d) => vAdd([PIPE.centre[0], w, PIPE.centre[2]], vAdd(vScale(up, u), vScale(out, d)));

// Half of the mouth's outline as [u, w], by the angle a from the top to the bottom.
const rimAt = a => [LENGTH * Math.sign(Math.cos(a)) * Math.abs(Math.cos(a)) ** (2 / PIPE.power), PIPE.breadth * Math.max(0, Math.sin(a)) ** (2 / PIPE.power)];
const OUTLINE = linspace(0, Math.PI, 31).map(rimAt);

// Normals of a skin through rows that run from the centre line round one side and back to it. The mirror image of each row's
// second point from either end stands in beyond that end, so that the shading passes over the centre line.
function halfNormals(rows) {
  const across = ([s, w, h]) => [s, -w, h], whole = rows.map(row => [across(row[1]), ...row, across(row.at(-2))]);
  return (_, i, j) => chordNormal(whole, i, j + 1);
}
const emitHalf = (mesh, rows, options) => emitLattice(mesh, rows, { ...options, normal: halfNormals(rows) });

// The end of the tube, 3.5 mm across between two rounded edges, as rows of [scale of the outline, distance along the axis, shade].
const RIM = [[1.0150, -.0120, .30], [1.0150, -.0050, .72], [1.0125, -.0012, .9], [1.0070, 0, 1], [.9900, -.0002, 1], [.9805, -.0014, 1], [.9745, -.0034, .95], [.972, -.0060, .9]];
// The passage inside, a section at a time: crown and floor as station and height, half width, shade. The floor falls aft to the lip,
// and the divider's foot meets it at 650 mm in 007, 008 and 013.
const [top, bottom] = [LENGTH, -LENGTH].map(u => onPipe(u * .972, 0, -.006));
const PASSAGE = [
  [top[0], top[2], bottom[0], bottom[2], PIPE.breadth * .972, .30], [1.5920, .7622, 1.7265, .6398, .0782, .24], [1.5770, .7540, 1.6840, .6465, .0744, .17],
  [1.5580, .7480, 1.6480, .6550, .0724, .09], [1.5280, .7430, 1.5960, .6685, .0697, .05], [1.4860, .7415, 1.5360, .6800, .0669, .03], [1.3700, .7400, 1.3700, .6900, .0600, .02],
];
const END = 1.37; // the passage is closed here, in the dark
// It is black with soot. Only its floor and sides behind the lip are bare, dark metal, over the first sections and from this point of
// the outline down: from above the floor mirrors the light over the car (013), from behind the black crown (007, 008, 009).
const BARE = { sections: 5, from: 12 };

function addPassage(mesh) {
  const rows = PASSAGE.map(([s0, h0, s1, h1, width]) => OUTLINE.map(([u, w]) => {
    const rise = (1 + u / LENGTH) / 2;
    return [lerp(s1, s0, rise), w * width / PIPE.breadth, lerp(h1, h0, rise)];
  }));
  const normal = halfNormals(rows), skin = rows.map((row, i) => row.map((p, j) => ({ p, n: vNorm(normal(rows, i, j)) })));
  const part = (first, last, from, to, zone) => emitLattice(mesh, skin.slice(first, last).map(row => row.slice(from, to)), { zone, ao: (_, i) => PASSAGE[first + i][5] });
  part(0, BARE.sections, BARE.from, OUTLINE.length, ZONE.ALLOY);
  part(0, BARE.sections, 0, BARE.from + 1, ZONE.TRIM);
  part(BARE.sections - 1, rows.length, 0, OUTLINE.length, ZONE.TRIM);
  mesh.mirrored(() => mesh.fan([END, 0, .715], rows.at(-1), [1, 0, 0], ZONE.TRIM, .025));
}

// The divider runs back through the bend. Its rounded rear edge comes down in a straight line from the crown at TOP_EDGE to the floor
// at FOOT_EDGE, as [s, h] (007, 008 and 013 together); its sides and the edge run out into the floor in a fillet (005).
const TOP_EDGE = [1.5874, .7625], FOOT_EDGE = [1.6717, .6503];
const HALF = .0016, FILLET = { tall: .009, wide: .0028 }; // half its thickness, size of the fillet
const HEIGHTS = [.0090, .0058, .0034, .0017, .0006, -.0002]; // of the rows in the fillet above the floor
function addDivider(mesh) {
  const along = k => pchipPts(PASSAGE.map(row => row.slice(k, k + 2)).reverse()), crown = along(0), floor = along(2);
  const tall = s => crown.eval(Math.min(s, top[0])) - floor.eval(s);
  // Height of the passage's floor at a distance w from the centre line.
  const floorAt = (s, w) => floor.eval(s) + tall(s) * (1 - (1 - (w / PASSAGE[3][4]) ** PIPE.power) ** (1 / PIPE.power)) / 2;
  const flare = above => FILLET.wide * (1 - Math.sqrt(1 - clamp(1 - above / FILLET.tall, 0, 1) ** 2));
  const edge = share => [lerp(TOP_EDGE[0], FOOT_EDGE[0], share), lerp(TOP_EDGE[1], FOOT_EDGE[1], share)];
  const high = [0, .40, .70].map(share => { const [s, h] = edge(share); return [s, h - floor.eval(s)]; });
  const low = HEIGHTS.map(above => [edge(1 - above / (TOP_EDGE[1] - FOOT_EDGE[1]))[0], above]);
  const rows = [...high, ...low].map(([s0, above]) => {
    const wide = flare(above), half = HALF + wide, nose = HALF + 2 * wide, back = s0 + wide, part = above / tall(s0);
    const round = [0, .4, .8, 1.2, Math.PI / 2].map(q => [back - nose * (1 - Math.cos(q)), half * Math.sin(q)]);
    const side = [.2, .5, 1].map(x => [lerp(back - nose, END, x), half]);
    // Up in the passage the rows keep their share of its height, in the fillet their distance from the floor.
    return [...round, ...side].map(([s, w]) => [s, w, floorAt(s, w) + (above > FILLET.tall ? part * tall(s) : above)]);
  });
  // The mirror image of the first flank goes before the edge, so that the shading passes over it.
  const across = rows.map(([edge, next, ...rest]) => [[next[0], -next[1], next[2]], edge, next, ...rest]);
  const bright = [1, 1, .95, .8, .5, .14, .06, .02];
  emitLattice(mesh, rows, { zone: ZONE.CHROME, normal: (_, i, j) => chordNormal(across, i, j + 1), ao: (_, i, j) => bright[j] * lerp(.95, .30, clamp((i - high.length) / (low.length - 1), 0, 1)) });
}

// A sleeve round the pipe rises from the rim and fills the lower half of the gap under the edge of the engine cover; above it
// the gap is dark. Rows of [scale of the outline, distance along the axis, distance forward, shade].
const SLEEVE = [[1.0150, -.0060, 0, .55], [1.040, -.0025, .004, .85], [1.075, 0, .010, .85], [1.105, 0, .022, .55], [1.120, 0, .050, .12]];
function addGutter(mesh) {
  // Round the sides it draws in to the rim, up to the angle at which the edge of the cover leaves the pipe.
  const lastAngle = 1.95, shares = linspace(0, 1, 21), atRim = SLEEVE[0][0], cover = COLLAR.filter(([s]) => s < 1.735);
  const rows = SLEEVE.map(([k, d, forward]) => shares.map(x => {
    const [u, w] = rimAt(lastAngle * x), scale = lerp(k, atRim, .92 * x ** 5), [s, side, h] = onPipe(u * scale, w * scale, d);
    return [s - forward, side, h - .1 * forward];
  }));
  emitHalf(mesh, rows, { zone: ZONE.CARBON, ao: (_, i) => SLEEVE[i][3], flip: true });
  // The dark wall goes under the hollow deck where that comes up to the edge of the cover.
  const edge = shares.map(x => {
    const { p, n } = duct.frame(...cover[Math.round(x * (cover.length - 1))]);
    return vSub(vAdd(p, vScale(n, -.0022)), [0, 0, .014 * sstep(.66, .84, x)]);
  });
  emitHalf(mesh, [rows.at(-1), edge], { zone: ZONE.TRIM, ao: (_, i) => [.10, .35][i], flip: true });
}

function addTailpipe(mesh) {
  emitHalf(mesh, RIM.map(([k, d]) => OUTLINE.map(([u, w]) => onPipe(u * k, w * k, d))), { zone: ZONE.CHROME, ao: (_, i) => RIM[i][2] });
  addPassage(mesh);
  addDivider(mesh);
  addGutter(mesh);
}

export { PIPE, addTailpipe, rimAt };
