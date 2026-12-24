// Headlamp of the RB17 (001, 002, 010, 012): a daylight bar along the brow and a pocket with six projectors on the fender's face,
// in a black housing under one clear cover. It is laid out in plan [s, w] on the skin of the bonnet, which runs on across the
// opening, and sunk square to it. Car frame [s aft, w right, h up] in metres; tables are in mm where they say so.
import { bisector, clamp, emitLattice, lerp, linspace, pchipPts, sstep, vAdd, vCross, vDot, vLen, vLerp, vNorm, vScale, vSub } from './cad.js';
import { closeRing, curveThrough, mix, mmCurve, offset } from './carbonDetails.js';
import { panelCuts, panelSampler } from './body.js';
import { emitSkin } from './panels.js';
import { heading, spaced } from './rearShapes.js';
import { ZONE } from '../../carslot.js';

const metres = rows => rows.map(row => row.map(x => x / 1000));

// ---- Opening in the paint ---------------------------------------------------------------------------

// Skin of the bonnet over a plan position, and the point `depth` below it.
const skin = panelSampler('bonnet', { nu: 120, nv: 80, include: ({ p, n }) => n[2] > .1 && p[0] < -1.9 && p[1] > .1 });
function sunk([s, w], depth) {
  const { p, n } = skin(s, w);
  return offset(p, n, -depth);
}

// Edge of the opening by the distance from the tip: out along the brow, round the head and back along the fender's side.
const rim = (() => {
  const hole = panelCuts('bonnet').faces[0].holes[0];
  const extreme = (line, better) => line.reduce((best, q, i) => (better(q.p, line[best].p) ? i : best), 0);
  const tip = extreme(hole, (a, b) => a[1] < b[1]), loop = [...hole.slice(tip), ...hole.slice(0, tip + 1)];
  if (loop[4].p[0] < loop.at(-5).p[0]) loop.reverse();
  const at = curveThrough(loop.map(({ p, n }) => [...p, ...n]), 1, pchipPts);
  return { at, end: at.end, head: at.along[extreme(loop, (a, b) => a[0] > b[0])] };
})();
const fromTip = y => rim.end - y; // a distance from the tip along the fender's side

// Plan position `inside` metres in from the edge. At the pointed tip both sides end on the line between them.
const TIP = [[-2.5490, .2172], [-2.5376, .2331]], NEAR_TIP = .26;
function inset(l, inside) {
  const step = .001, at = rim.at(l), along = vSub(rim.at(Math.min(rim.end, l + step)), rim.at(Math.max(0, l - step)));
  const [s, w] = offset(at, vNorm(vCross(at.slice(3), along)), inside);
  if (w > NEAR_TIP) return [s, w];
  const [[s0, w0], [s1, w1]] = TIP, length = Math.hypot(s1 - s0, w1 - w0), u = [(s1 - s0) / length, (w1 - w0) / length], [a, b] = [s - s0, w - w0];
  const beyond = (a * u[1] - b * u[0]) * (l < rim.head ? 1 : -1) < 0, t = a * u[0] + b * u[1];
  return beyond ? [s0 + t * u[0], w0 + t * u[1]] : [s, w];
}

// The housing starts under the paint, leaves a black gap and rises to a thin rounded lip: [inside from the brow, from the fender,
// depth], in mm. Round the head one distance runs over into the other.
const GAP = metres([[-2.5, -2.5, 5.8], [3.9, 2.9, 6]]), LIP = metres([[3.9, 2.9, 6], [4.1, 3.1, 5], [4.8, 3.8, 4.6]]);
const [LIP_INSIDE, , LIP_DEPTH] = LIP[2];
const onBrow = l => sstep(rim.head + .012, rim.head - .012, l);
const across = profile => l => profile.map(([brow, fender, depth]) => sunk(inset(l, lerp(fender, brow, onBrow(l))), depth));

// ---- Daylight bar -----------------------------------------------------------------------------------

// Places on the brow and the fender's side that lie opposite each other, in mm from the tip.
const opposite = mmCurve([[0, 8], [10, 19], [20, 29], [30, 38.5], [55, 58.5], [120, 120.5], [300, 303], [500, 505], [600, 609], [650, 665],
  [690, 712], [729, 757],  [749, 824], [781, 856], [812, 886], [843, 916], [874, 944], [891, 962], [925, 982], [940, 990], [955, 997], [974.4, 1008.9]]);
// Distance of the bar from the fender's edge, by the place on that edge. Black housing fills the rest at the elbow.
const land = mmCurve([[0, 3.8], [690, 3.8], [709, 4.4], [735, 6], [748, 10], [757, 14.5]]);
const BAR_END = .729, NOSE = .011, GUTTER = .0044;

// The bar is a shallow gutter from lip to lip, y across from 0 at the brow. The pocket's round nose cuts into its end.
function barSides(x) {
  const far = opposite.eval(x);
  return [inset(x, LIP_INSIDE), inset(fromTip(far), land.eval(far))];
}
const barPlace = (x, y) => mix(...barSides(x - NOSE * 4 * y * (1 - y) * sstep(.62, BAR_END, x)), y);
function bar(x, y) {
  const [a, b] = barSides(x), full = sstep(.006, .030, Math.hypot(a[0] - b[0], a[1] - b[1])); // no gutter where the bar is narrow
  const rise = y < .42 ? y / .42 : (1 - y) / .58; // from the bottom of the gutter to its edges
  return sunk(barPlace(x, y), LIP_DEPTH + GUTTER * full * (1 - (1 - rise) ** 2));
}

function addBar(mesh, stations) {
  const point = (x, y) => {
    const d = .002, along = vSub(bar(Math.min(BAR_END, x + d), y), bar(Math.max(stations[0], x - d), y));
    return { p: bar(x, y), n: vNorm(vCross(along, vSub(bar(x, Math.min(1, y + .02)), bar(x, Math.max(0, y - .02))))) };
  };
  const face = (xs, ys, zone) => emitLattice(mesh, xs.map(x => ys.map(y => point(x, y))), { zone, mirror: false });
  // The lower half is lit, but ends a little before the bar does.
  const lit = stations.filter(x => x < BAR_END - .014).length, light = [.5, .6, .7, .8, .9];
  face(stations, [0, .07, .15, .24, .33, .42, .5], ZONE.MACHINED);
  face(stations.slice(0, lit), light, ZONE.DRL);
  face(stations.slice(lit - 1), light, ZONE.MACHINED);
  face(stations, [.9, 1], ZONE.MACHINED);
}

// ---- Pocket -----------------------------------------------------------------------------------------

// The row of projectors runs from the one at the head towards the elbow. The floor dives away towards the last one.
const ROW = [[-2.0318, .9121], [-2.1771, .8584]], ROW_LENGTH = Math.hypot(ROW[1][0] - ROW[0][0], ROW[1][1] - ROW[0][1]);
const ALONG = [0, 1].map(k => (ROW[1][k] - ROW[0][k]) / ROW_LENGTH), INBOARD = [ALONG[1], -ALONG[0]].map(x => -x);
const inRow = (a, b) => [0, 1].map(k => ROW[0][k] + a * ALONG[k] + b * INBOARD[k]);
// Depth of the floor in mm by the place in the row, 0 to 1.
const floorAlong = pchipPts([[-.2, 8], [0, 8.8], [.2, 9.6], [.4, 11.2], [.6, 13.8], [.8, 16.4], [1, 18.6], [1.2, 19.6]]
  .map(([q, depth]) => [q * ROW_LENGTH, depth / 1000]));
function floorPoint(s, w) {
  const [a, b] = [ALONG, INBOARD].map(e => (s - ROW[0][0]) * e[0] + (w - ROW[0][1]) * e[1]);
  return sunk([s, w], floorAlong.eval(clamp(a, -.031, .186)) + .1 * clamp(b, -.02, .02));
}
const floor = {
  frame(s, w) {
    const d = 5e-4, along = vSub(floorPoint(s + d, w), floorPoint(s - d, w));
    return { p: floorPoint(s, w), n: vNorm(vCross(along, vSub(floorPoint(s, w + d), floorPoint(s, w - d)))) };
  },
};
// Crest beside the outer ends of the projectors, between the pocket and the flat land along the fender's side: [s, w]. It leaves the
// lip on the brow's side at CORNER and ends at the outer corner of the bar.
const CREST = [[-2.0128, .9292], [-2.0190, .9314], [-2.0300, .9280], [-2.0458, .9227], [-2.0702, .9148], [-2.0997, .9045], [-2.1311, .8938], [-2.1606, .8842], [-2.1780, .8772], [-2.1905, .8690]];
const CORNER = .963;
// Outline of the pocket's floor in the row, in mm along and inboard.
const FLOOR = [[-21.5, -13.3], [10, -14.1], [66, -15.9], [130, -17.6], [158, -15], [170, -6], [176, 4],
  [175, 8.5], [168, 10.4], [100, 11.1], [40, 11.8], [0, 11.8], [-9, 10.5], [-17, 3], [-22.5, -9], [-23, -12]];
// Mouth of a projector about its middle in the row, in mm.
const MOUTH = [[-13.6, -14.4], [-20.5, -14.2], [-21.4, -11.8], [-18.1, -6.6], [-13, -.2], [-8.6, 4.9], [-4.8, 8], [1.2, 8.9], [7.6, 8.3], [14, 7.2],
  [17, 4.6], [16.6, 1.2], [13.3, -2.8], [7.9, -8.8], [4.2, -12.3], [-.2, -14.4], [-6.7, -14.8]];

// Closed smooth curve through points (a Catmull-Rom spline), with n points to each span.
function closed(points, n) {
  const m = points.length;
  return points.flatMap((_, i) => {
    const [a, b, c, d] = [-1, 0, 1, 2].map(k => points[(i + k + m) % m]);
    return linspace(0, 1, n + 1).slice(0, -1).map(t => b.map((_, k) => .5 * (2 * b[k] + (c[k] - a[k]) * t
      + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * t * t + (3 * b[k] - a[k] - 3 * c[k] + d[k]) * t ** 3)));
  });
}
const apart = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
// Nearest point to q on a closed line in plan.
function nearest(line, q) {
  const feet = line.map((a, i) => {
    const b = line[(i + 1) % line.length], [x, y] = [b[0] - a[0], b[1] - a[1]];
    const t = clamp(((q[0] - a[0]) * x + (q[1] - a[1]) * y) / (x * x + y * y), 0, 1);
    return [a[0] + t * x, a[1] + t * y];
  });
  return feet.reduce((best, p) => (apart(p, q) < apart(best, q) ? p : best));
}
// Normal of a lattice whose rows are closed rings, the last point repeating the first.
function ringNormal(rows, i, j) {
  const m = rows[0].length - 1, p = rows[i][j], at = (i, j) => rows[clamp(i, 0, rows.length - 1)][(j + m) % m];
  return vCross(bisector(at(i - 1, j), p, at(i + 1, j)), bisector(at(i, j - 1), p, at(i, j + 1)));
}

// Black wall and floor of the pocket, with the projectors in it. Returns the points of its crest.
function addPocket(mesh, lips) {
  // Border of the pocket: the end of the bar, the lip along the brow, the crest.
  const ys = linspace(1, 0, 13), nose = ys.map(y => barPlace(BAR_END, y));
  const lip = lips.filter(l => l > BAR_END && l < CORNER).map(l => inset(l, LIP_INSIDE));
  const line = curveThrough([inset(CORNER, LIP_INSIDE), ...CREST, nose[0]].map(q => [...q, 0]), 1, pchipPts), end = line.end;
  const ts = spaced(t => [line(t)], 0, end, .0002, .02).slice(0, -1), crest = ts.map(t => line(t).slice(0, 2));
  const crestDepth = t => lerp(LIP_DEPTH, .0062, sstep(0, .02, t) * sstep(end, end - .03, t));
  const border = [...nose, ...lip, ...crest];
  const top = [...ys.map(y => bar(BAR_END, y)), ...lip.map(q => sunk(q, LIP_DEPTH)), ...crest.map((q, i) => sunk(q, crestDepth(ts[i])))];

  // The wall leaves the border over a small round and stands on the floor's outline: [way down, height of the round].
  const outline = metres(FLOOR).map(q => inRow(...q)), feet = border.map(q => nearest(outline, q)), foot = feet.map(q => floorPoint(...q));
  const wall = [[0, 0], [.05, .0003], [.14, .0004], [.6, .0002], [1, 0]].map(([t, height]) =>
    closeRing(top.map((p, i) => offset(vLerp(p, foot[i], t), skin(...border[i]).n, height))));
  emitLattice(mesh, wall, { normal: ringNormal, flip: true, zone: ZONE.TRIM, ao: (p, i) => lerp(.95, .6, i / 4), mirror: false });

  const mouths = linspace(0, 1, 6).map(k => closed(MOUTH, 2).map(([a, b]) => inRow(k * ROW_LENGTH + (a + 1 - 4 * k) / 1000, (b + 1.7 - 2.7 * k) / 1000)));
  const outer = feet.filter((q, i) => apart(q, feet.at(i - 1)) > 2e-4).map(q => [...q, 0]), holes = mouths.map((ring, i) => ring.map(q => [...q, i + 1]));
  emitSkin(mesh, floor, { outer, holes }, { zone: ZONE.TRIM, ao: .7, pitch: .03 });
  mouths.forEach((mouth, i) => addProjector(mesh, mouth, vLerp(...CORES, i / 5)));
  return [...top.slice(-crest.length), top[0]];
}

// Flat black land between a line inside the housing and the lip along the fender's side.
function addLand(mesh, inner, outer) {
  const [a, b] = [inner, outer].map(line => line.map(p => mesh.v(p, skin(p[0], p[1]).n, ZONE.TRIM, .95)));
  const gap = (i, j) => vLen(vSub(inner[i], outer[j]));
  for (let i = 0, j = 0; i + 1 < a.length || j + 1 < b.length;) {
    if (j + 1 === b.length || (i + 1 < a.length && gap(i + 1, j) < gap(i, j + 1))) mesh.tri(a[i], b[j], a[++i]);
    else mesh.tri(a[i], b[j], b[++j]);
  }
}

// ---- Projectors -------------------------------------------------------------------------------------

// Centres of the lit faces of the first and the last projector, their half width, half height and direction.
const CORES = [[-2.0069, .9107, .5629], [-2.1446, .8577, .4702]], HALF_W = [.00155, .00695, 0], HALF_H = [.0007, 0, .00665];
const FACING = vNorm(vCross(HALF_H, HALF_W));

// Ring round the lit face, a rounded square of `size` times its half width, `out` in front of it. Its points lie towards those of `around`.
function squareRing(around, core, size, out) {
  const wide = vDot(HALF_W, HALF_W), high = vDot(HALF_H, HALF_H);
  return around.map(p => {
    const d = vSub(p, core), x = vDot(d, HALF_W) / wide, y = vDot(d, HALF_H) / high, r = size / (Math.abs(x) ** 5 + Math.abs(y) ** 5) ** .2;
    return offset(vAdd(core, vAdd(vScale(HALF_W, x * r), vScale(HALF_H, y * r))), FACING, out);
  });
}

// Bright rim, chrome bowl, black seat and the lit face, which has a slight dome.
function addProjector(mesh, mouth, core) {
  const edge = mouth.map(([s, w]) => floor.frame(s, w)), points = edge.map(q => q.p);
  const middle = vScale(points.reduce(vAdd, [0, 0, 0]), 1 / edge.length);
  const step = (inside, up) => edge.map(({ p, n }) => offset(offset(p, vNorm(vSub(middle, p)), inside), n, up));
  const square = (size, out) => squareRing(points, core, size, out);
  const rings = (rows, zone, ao) => emitLattice(mesh, rows.map(closeRing), { normal: ringNormal, zone, ao, mirror: false });

  const lip = step(.001, -.0002), seat = square(1.14, -.0007);
  const bowl = t => lip.map((p, i) => {
    const q = vLerp(p, seat[i], t);
    return offset(q, vNorm(vSub(q, vLerp(middle, core, t))), .0035 * t * (1 - t));
  });
  const dome = [square(1, -.0007), square(.97, .0005), square(.6, .0017)];
  rings([points, step(.0005, .0004), lip], ZONE.MACHINED, .96);
  rings([0, .5, 1].map(bowl), ZONE.CHROME, .86);
  rings([seat, dome[0]], ZONE.TRIM, .32);
  rings(dome, ZONE.HEADLIGHT, 1);
  mesh.fan(offset(core, FACING, .0021), dome[2], FACING, ZONE.HEADLIGHT, 1, { closed: true });
}

// ---- Cover ------------------------------------------------------------------------------------------

// Clear cover just below the paint, with a rounded edge: distance from the brow and from the fender's edge, depth, radius of its edge.
const COVER = { brow: .0044, fender: .0036, depth: .00055, edge: .0009 };
function addCover(mesh) {
  const sides = x => [inset(x, COVER.brow), inset(fromTip(opposite.eval(x)), COVER.fender)];
  const stations = spaced(x => sides(x).map(q => skin(...q).p), .006, rim.head, .0002, .05);
  const face = stations.map(x => linspace(0, 1, 5).map(y => {
    const q = mix(...sides(x), y);
    return { p: sunk(q, COVER.depth), n: skin(...q).n };
  }));
  emitLattice(mesh, face, { zone: ZONE.LENS });
  for (const [j, side] of [[0, -1], [4, 1]]) emitLattice(mesh, face.map((row, i) => {
    const { p, n } = row[j], out = vScale(vNorm(vCross(n, heading(face[i - 1]?.[j].p, p, face[i + 1]?.[j].p))), side);
    return [0, Math.PI / 4, Math.PI / 2].map(a => {
      const d = vAdd(vScale(n, Math.cos(a)), vScale(out, Math.sin(a)));
      return { p: offset(offset(p, n, -COVER.edge), d, COVER.edge), n: d };
    });
  }), { zone: ZONE.LENS });
}

function addHeadlamps(body, lenses) {
  // Stations of the bar along the brow, the same along the fender's side, and those round the head between them.
  const stations = spaced(x => [0, .42, 1].map(y => bar(x, y)), .005, BAR_END, .00015, .045);
  const back = stations.map(x => fromTip(opposite.eval(x))).reverse();
  const lips = spaced(l => [sunk(inset(l, .004), 0)], BAR_END, back[0], .00012, .025);
  body.mirrored(() => {
    const strip = (ls, profile, zone, ao) => emitLattice(body, ls.map(across(profile)), { zone, ao, mirror: false });
    strip([0, ...stations, ...lips.slice(1, -1), ...back, rim.end], GAP, ZONE.TRIM, .5);
    strip(stations, LIP, ZONE.MACHINED, 1);
    strip(back, LIP, ZONE.MACHINED, 1);
    strip(lips, LIP, ZONE.TRIM, 1);
    addBar(body, stations);
    const crest = addPocket(body, lips), elbow = stations.filter(x => x > .655 && x < BAR_END).reverse();
    const lipTop = [...lips.filter(l => l >= CORNER), ...elbow.map(x => fromTip(opposite.eval(x)))].map(l => across(LIP)(l)[2]);
    addLand(body, [...crest, ...elbow.map(x => bar(x, 1))], lipTop);
  });
  addCover(lenses);
}

// Centre of the pair of middle projectors, brought forward to the clear cover.
const HEADLAMP = vAdd(vLerp(...CORES, .5), vScale(FACING, .012));

export { addHeadlamps, HEADLAMP };
