// RB17 front wing, wheel-side endplates and nose keel, read from 001, 002, 003, 004, 005, 010 and 012.
//
// Both elements end in an arch: the section rises outboard, rolls over the arch, comes down as a wall and curls in again
// under the footplate. The footplate runs aft from the wall to the front tyre, rises to a crest and rolls over the free
// edge. Every element is a loft of closed rings (trailing edge, upper side, leading edge, lower side) about a camber
// surface between a leading and a trailing edge curve.
// Authoring Car Frame: [s, w, h] in metres (s = aft from axle midpoint, w = right, h = up).
import { TAU, clamp, lerp, sstep5, vAdd, vSub, vScale, vDot, vCross, vLen, vNorm, vLerp, linspace, pchipPts, cubicPts, bisector } from './cad.js';
import { panelEdge } from './body.js';
import { PKG } from './package.js';
import { ZONE } from '../../carslot.js';

// ---- Tools -----------------------------------------------------------------------------------------
// Curve through points; the parameter is the index of the point.
const curveOf = (rows, make = cubicPts) => {
  const parts = [0, 1, 2].map(j => make(rows.map((r, i) => [i, r[j]])));
  return t => parts.map(c => c.eval(t));
};

function emitGrid(mesh, grid, opts) {
  const { zone = ZONE.CARBON, ao = 1, part = PKG.PART.BODY, outward = null, mirror = true, onAxis = false, axisEdge = false, lastNormals = null } = opts;
  const nu = grid.length, nv = grid[0].length, vStart = mesh.vertexCount, iStart = mesh.i.length;
  const normals = grid.map((row, i) => row.map((_, j) => {
    const a = bisector(grid[Math.max(0, i - 1)][j], row[j], grid[Math.min(nu - 1, i + 1)][j]);
    const b = bisector(row[Math.max(0, j - 1)], row[j], row[Math.min(nv - 1, j + 1)]);
    const n = vCross(a, b);
    if ((onAxis && i === 0) || (axisEdge && Math.abs(row[j][1]) < 1e-8)) n[1] = 0;
    return vLen(n) > 1e-14 ? vNorm(n) : null;
  }));
  const im = nu >> 1, jm = nv >> 1;
  const flip = outward && vDot(normals[im][jm] || [0, 0, 1], outward(grid[im][jm])) < 0;
  for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) {
    const n = normals[i][j] || normals[i][Math.max(0, j - 1)] || normals[Math.max(0, i - 1)][j] || [0, 0, 1];
    const dir = lastNormals && i === nu - 1 ? lastNormals[j] : flip ? vScale(n, -1) : n;
    mesh.v(grid[i][j], dir, zone, typeof ao === 'function' ? ao(grid[i][j], i / (nu - 1), j / (nv - 1)) : ao,
      i / (nu - 1), j / (nv - 1), part);
  }
  for (let i = 0; i < nu - 1; i++) for (let j = 0; j < nv - 1; j++) {
    const a = vStart + i * nv + j, b = a + nv;
    if (flip) mesh.quad(a, a + 1, b + 1, b); else mesh.quad(a, b, b + 1, a + 1);
  }
  if (mirror) mesh.mirrorRange(vStart, iStart);
}

// A loft of rings. rings[i] runs trailing edge, outer side, leading edge, inner side, trailing edge.
function emitShell(mesh, rings, opts = {}) {
  const { capStart = false, capEnd = false, ao = 1, part = PKG.PART.BODY } = opts;
  emitGrid(mesh, rings, opts);
  const M = rings[0].length;
  emitGrid(mesh, rings.map(r => [r[M - 1], r[0]]), { ...opts, onAxis: false, outward: () => [1, 0, 0], ao: .7 });
  const half = M >> 1;
  const cap = (ring, next) => emitGrid(mesh, indices(half).map(k => [ring[k], ring[M - 1 - k]]),
    { part, ao, outward: () => vSub(ring[half >> 1], next[half >> 1]) });
  if (capStart) cap(rings[0], rings[1]);
  if (capEnd) cap(rings.at(-1), rings.at(-2));
}

// One ring about the chord from le to te. xs runs 0..1 from the leading edge, upper/lower are offsets along up.
function ringOf(le, te, up, xs, camber, upper, lower) {
  const chord = vSub(te, le), along = vNorm(chord), n = vNorm(vSub(up, vScale(along, vDot(up, along))));
  const at = (x, y) => vAdd(vAdd(le, vScale(chord, x)), vScale(n, camber(x) + y));
  return [...[...xs].reverse().map(x => at(x, upper(x))), ...xs.slice(1).map(x => at(x, lower(x)))];
}

const indices = n => Array.from({ length: n + 1 }, (_, i) => i);
const chordwise = (n, power) => linspace(0, 1, n + 1).map(x => x ** power);
const noseCurve = rows => { const c = pchipPts(rows.map(([x, y]) => [Math.sqrt(x), y])); return x => c.eval(Math.sqrt(clamp(x, 0, 1))); };

// Point and normal on the outer side of a shell, at ring u and place k along it.
function onShell(rings, u, k) {
  const i = clamp(Math.floor(u), 0, rings.length - 2), j = clamp(Math.floor(k), 0, rings[0].length - 2);
  const a = u - i, b = k - j;
  const p = vLerp(vLerp(rings[i][j], rings[i + 1][j], a), vLerp(rings[i][j + 1], rings[i + 1][j + 1], a), b);
  const tu = vSub(vLerp(rings[i + 1][j], rings[i + 1][j + 1], b), vLerp(rings[i][j], rings[i][j + 1], b));
  const tv = vSub(vLerp(rings[i][j + 1], rings[i + 1][j + 1], a), vLerp(rings[i][j], rings[i + 1][j], a));
  return { p, n: vNorm(vCross(tu, tv)) };
}

// The place on the outer side whose plan position is (s, w).
function underPoint(rings, s, w) {
  const half = rings[0].length >> 1;
  let best = null, score = Infinity;
  for (let i = 0; i < rings.length - 1; i++) for (let k = 0; k < half; k++) {
    const a = rings[i][k], b = rings[i + 1][k], c = rings[i][k + 1];
    const e1 = [b[0] - a[0], b[1] - a[1]], e2 = [c[0] - a[0], c[1] - a[1]], d = [s - a[0], w - a[1]];
    const det = e1[0] * e2[1] - e1[1] * e2[0];
    if (Math.abs(det) < 1e-12) continue;
    const u = (d[0] * e2[1] - d[1] * e2[0]) / det, v = (e1[0] * d[1] - e1[1] * d[0]) / det;
    const off = Math.max(0, -u, u - 1) + Math.max(0, -v, v - 1);
    if (off < score) { score = off; best = [i + clamp(u, 0, 1), k + clamp(v, 0, 1)]; }
  }
  return best;
}

// A dark line of the given width on a shell, through frames { p, n }.
function emitLine(mesh, frames, width = .0011, lift = .00035, opts = {}) {
  const grid = frames.map((f, i) => {
    const t = vSub(frames[Math.min(frames.length - 1, i + 1)].p, frames[Math.max(0, i - 1)].p);
    const side = vScale(vNorm(vCross(f.n, t)), width / 2), c = vAdd(f.p, vScale(f.n, lift));
    return [vSub(c, side), vAdd(c, side)];
  });
  const mid = frames[frames.length >> 1].n;
  emitGrid(mesh, grid, { zone: ZONE.TRIM, ao: .22, outward: () => mid, ...opts });
}
function emitPlanLine(mesh, rings, points, opts = {}) {
  const t = curveOf(points.map(([s, w]) => [s, w, 0]), opts.straight ? pchipPts : cubicPts), count = opts.count || 40;
  emitLine(mesh, linspace(0, points.length - 1, count).map(x => {
    const [s, w] = t(x), at = underPoint(rings, s, w);
    return onShell(rings, at[0], at[1]);
  }), opts.width, opts.lift, opts.part === undefined ? {} : { part: opts.part });
}
function emitBolt(mesh, rings, s, w, r, part) {
  const at = underPoint(rings, s, w), { p, n } = onShell(rings, at[0], at[1]);
  const e = vNorm(vCross([0, 1, 0], n)), f = vCross(n, e);
  const ring = (rad, lift) => linspace(0, TAU, 17).map(g => vAdd(vAdd(p, vScale(n, lift)),
    vAdd(vScale(e, rad * Math.cos(g)), vScale(f, rad * Math.sin(g)))));
  emitGrid(mesh, [ring(r, .0002), ring(r * .82, .0004)], { zone: ZONE.TRIM, ao: .2, part, outward: () => n });
  emitGrid(mesh, [ring(r * .82, .0004), ring(r * .66, .0011), ring(r * .1, .0012)], { zone: ZONE.METAL, ao: .6, part, outward: () => n });
}

// Concave blend between a foot on one surface and a wall, as a quadratic Bezier through each corner point.
const blend = (foot, corner, wall, rows = 9) => linspace(0, 1, rows).map(t => foot.map((a, k) =>
  vAdd(vAdd(vScale(a, (1 - t) ** 2), vScale(corner[k], 2 * t * (1 - t))), vScale(wall[k], t * t))));

// ---- Mainplane -------------------------------------------------------------------------------------
// Leading edge [s, w, h], trailing edge [s, w, h], share of the open span's deep section, half thickness of the wall.
// The leading edge is 012 and 005 in plan and 001 x 002 in height, the trailing edge 002 x 012. The last rows are the
// wall, its foot at the footplate and the lip that curls in below it (001 x 012, 002 x 012).
const MAIN = [
  [[-2.6300, 0, .0862], [-2.3640, 0, .0832], 1], [[-2.6292, .060, .0870], [-2.3635, .060, .0840], 1],
  [[-2.6265, .125, .0900], [-2.3620, .122, .0862], 1], [[-2.6225, .200, .0942], [-2.3590, .200, .0903], 1],
  [[-2.6165, .270, .0989], [-2.3550, .275, .0957], 1], [[-2.6090, .340, .1030], [-2.3500, .345, .1025], 1],
  [[-2.6020, .400, .1078], [-2.3440, .405, .1100], 1], [[-2.5940, .460, .1140], [-2.3360, .465, .1168], 1],
  [[-2.5855, .520, .1235], [-2.3265, .525, .1215], 1], [[-2.5745, .575, .1337], [-2.3165, .575, .1260], .92],
  [[-2.5625, .624, .1440], [-2.3075, .617, .1296], .62], [[-2.5545, .657, .1492], [-2.3035, .642, .1314], .34],
  [[-2.5485, .683, .1510], [-2.3010, .662, .1312], .14], [[-2.5455, .6985, .1508], [-2.3002, .675, .1285], .06],
  [[-2.5422, .7115, .1487], [-2.3000, .686, .1240], .02], [[-2.5395, .7225, .1437], [-2.3000, .6945, .1175], 0],
  [[-2.5375, .7315, .1362], [-2.3000, .7005, .1103], 0], [[-2.5360, .7390, .1268], [-2.3000, .7050, .1022], 0],
  [[-2.5345, .7450, .1160], [-2.3000, .7083, .0935], 0], [[-2.5330, .7495, .1045], [-2.3000, .7107, .0850], 0],
  [[-2.5315, .7530, .0920], [-2.3000, .7126, .0770], 0], [[-2.5295, .7555, .0790], [-2.3000, .7139, .0715], 0],
  [[-2.5275, .7562, .0690], [-2.3000, .7143, .0665], 0], [[-2.5290, .7538, .0640], [-2.3000, .7128, .0628], 0],
  [[-2.5305, .7480, .0614], [-2.3000, .7095, .0600], 0], [[-2.5313, .7410, .0597], [-2.3000, .7050, .0572], 0],
  [[-2.5310, .7335, .0570], [-2.3000, .7005, .0540], 0], [[-2.5230, .7225, .0522], [-2.3000, .6955, .0500], 0],
  [[-2.5000, .7115, .0485], [-2.3000, .6910, .0468], 0], [[-2.4720, .7015, .0460], [-2.3000, .6880, .0449], 0],
  [[-2.4360, .6950, .0444], [-2.3000, .6862, .0437], 0], [[-2.3900, .6900, .0435], [-2.3000, .6850, .0431], 0],
  [[-2.3400, .6865, .0430], [-2.3000, .6843, .0428], 0],
];
// Open span, in metres about the chord: nearly flat above, deep and blunt below (001 and 004: 22 mm down within 21 mm).
const mainUpper = noseCurve([[0, 0], [.004, .0026], [.012, .0043], [.03, .0055], [.07, .0052], [.14, .0022], [.28, -.0035], [.46, -.0080], [.66, -.0085], [.86, -.0042], [1, .0011]]);
const mainLower = noseCurve([[0, 0], [.004, -.0062], [.012, -.0105], [.03, -.0162], [.07, -.0228], [.14, -.0295], [.28, -.0360], [.44, -.0380], [.60, -.0352], [.78, -.0240], [.92, -.0095], [1, -.0011]]);
// Wall: an even 8 mm sheet with a round nose, thinning to the trailing edge.
const sheet = (half, chord, nose, tail = .0011) => x => {
  const d = Math.min(1, x * chord / nose);
  return lerp(half, tail, sstep5(.55, 1, x)) * Math.sqrt(1 - (1 - d) ** 2);
};

function denseRows(table, per) {
  // smooth in the section, monotone along the car
  const edge = rows => { const run = curveOf(rows, pchipPts), section = curveOf(rows); return t => [run(t)[0], ...section(t).slice(1)]; };
  const le = edge(table.map(r => r[0])), te = edge(table.map(r => r[1])), share = pchipPts(table.map((r, i) => [i, r[2]]));
  const ts = [0];
  for (let i = 1; i < table.length; i++) for (let j = 1; j <= per(i); j++) ts.push(i - 1 + j / per(i));
  const tan = (c, t) => {
    const e = .18, d = vSub(c(Math.min(table.length - 1, t + e)), c(Math.max(0, t - e)));
    return vNorm([0, d[1], d[2]]);
  };
  return ts.map(t => {
    const a = tan(le, t), b = tan(te, t), m = vNorm(vAdd(a, b)), axis = Math.min(1, le(t)[1] / .05);
    return { t, le: le(t), te: te(t), up: [0, -m[2] * axis, m[1]], share: share.eval(t) };
  });
}

// Smooth section curves: cubic in the span and through the arch, so neighbouring rings agree in slope.
const mainRings = (() => {
  const xs = chordwise(22, 1.9);
  return denseRows(MAIN, i => i < 9 ? 2 : i > 22 ? 2 : 3).map(({ t, le, te, up, share }) => {
    const chord = vLen(vSub(te, le)), wall = sstep5(12, 18, t), lip = sstep5(22, 27, t);
    const half = sheet(lerp(lerp(.0048, .0040, wall), .0026, lip), chord, .009);
    const bow = lerp(-.0035 * (1 - wall) * (1 - share), .0125, wall) * (1 - lip);
    const camber = x => 4 * bow * x * (1 - x) * (1 - .25 * (2 * x - 1));
    return ringOf(le, te, up, xs, camber, x => lerp(half(x), mainUpper(x), share), x => lerp(-half(x), mainLower(x), share));
  });
})();

// ---- Flap ------------------------------------------------------------------------------------------
// The moving part ends at row FLAP_SPLIT; the rest of the arch is fixed to the footplate.
const FLAP = [
  [[-2.3680, .0185, .1004], [-2.2030, .0185, .1478], 0], [[-2.3680, .100, .1014], [-2.2025, .105, .1482], 0],
  [[-2.3660, .170, .1045], [-2.2010, .180, .1492], 0], [[-2.3610, .245, .1088], [-2.1985, .255, .1510], 0],
  [[-2.3555, .310, .1140], [-2.1925, .320, .1537], 0], [[-2.3500, .370, .1203], [-2.1790, .385, .1575], 0],
  [[-2.3435, .430, .1280], [-2.1590, .440, .1620], 0], [[-2.3370, .485, .1362], [-2.1385, .485, .1683], 0],
  [[-2.3300, .535, .1445], [-2.1180, .530, .1762], 0], [[-2.3235, .582, .1525], [-2.1000, .567, .1833], 0],
  [[-2.3190, .6185, .1583], [-2.0850, .592, .1875], 0], [[-2.3180, .6315, .1600], [-2.0790, .603, .1886], 0],
  [[-2.3178, .6460, .1612], [-2.0620, .6155, .1886], .2], [[-2.3176, .6590, .1608], [-2.0470, .6275, .1862], .5],
  [[-2.3165, .6735, .1575], [-2.0370, .6400, .1803], .8], [[-2.3145, .6880, .1498], [-2.0320, .6520, .1718], 1],
  [[-2.3128, .7020, .1378], [-2.0300, .6640, .1595], 1], [[-2.3118, .7130, .1255], [-2.0300, .6750, .1440], 1],
  [[-2.3112, .7220, .1125], [-2.0300, .6848, .1240], 1], [[-2.3110, .7295, .0985], [-2.0300, .6930, .1020], 1],
  [[-2.3110, .7352, .0840], [-2.0300, .7000, .0820], 1], [[-2.3110, .7385, .0725], [-2.0300, .7045, .0715], 1],
  [[-2.3110, .7395, .0655], [-2.0300, .7060, .0655], 1], [[-2.3110, .7370, .0610], [-2.0300, .7045, .0610], 1],
  [[-2.3100, .7290, .0560], [-2.0300, .6990, .0552], 1], [[-2.3045, .7160, .0500], [-2.0300, .6900, .0492], 1],
  [[-2.2950, .7020, .0456], [-2.0300, .6770, .0456], 1], [[-2.2750, .6880, .0433], [-2.0300, .6640, .0441], 1],
  [[-2.2300, .6760, .0430], [-2.0300, .6530, .0440], 1], [[-2.1800, .6650, .0438], [-2.0300, .6450, .0443], 1],
  [[-2.1200, .6510, .0444], [-2.0300, .6380, .0447], 1], [[-2.0950, .6380, .0450], [-2.0300, .6290, .0453], 1],
  [[-2.0700, .6230, .0460], [-2.0300, .6180, .0461], 1],
];
const FLAP_SPLIT = 11;
const flapUpper = noseCurve([[0, 0], [.008, .0032], [.025, .0050], [.06, .0056], [.15, .0038], [.30, -.0008], [.50, -.0050], [.70, -.0060], [.86, -.0036], [1, .0010]]);
const flapLower = noseCurve([[0, 0], [.008, -.0040], [.025, -.0066], [.06, -.0095], [.15, -.0135], [.30, -.0165], [.50, -.0168], [.70, -.0128], [.86, -.0072], [1, -.0010]]);
const flapRings = (() => {
  const xs = chordwise(18, 1.9);
  return denseRows(FLAP, i => i < 8 ? 1 : i > 22 ? 2 : 3).map(({ t, le, te, up, share }) => {
    const chord = vLen(vSub(te, le)), wall = sstep5(14, 20, t), lip = sstep5(22, 26, t);
    const half = sheet(lerp(.0050, .0026, lip), chord, .012);
    const bow = lerp(.0035 * share, .0065, wall) * (1 - lip);
    const ring = ringOf(le, te, up, xs, x => 4 * bow * x * (1 - x), x => lerp(flapUpper(x), half(x), share), x => lerp(flapLower(x), -half(x), share));
    ring.t = t;
    return ring;
  });
})();

// ---- Footplate -------------------------------------------------------------------------------------
const atHeight = (rings, from, side, h) => {
  // where column `side` of a wall comes down to the height h, past ring `from`
  for (let i = from; i < rings.length - 1; i++) {
    const a = rings[i][side], b = rings[i + 1][side];
    if ((a[2] - h) * (b[2] - h) > 0 || a[2] === b[2]) continue;
    const t = (h - a[2]) / (b[2] - a[2]);
    return { p: vLerp(a, b, t), u: i + t };
  }
  return null;
};
const mainArch = mainRings.findIndex(r => r[22][1] > .74), flapArch = flapRings.findIndex(r => r[18][1] > .70);
const wallPlan = (rings, from, half, h) => pchipPts(indices(half).map(k => atHeight(rings, from, half - k, h)).filter(Boolean)
  .map(({ p }) => [p[0], p[1]]).filter((p, i, all) => i === 0 || p[0] > all[i - 1][0] + 1e-6));
const FLOOR_MID = .0656, FLOOR_HALF = .0024, FLOOR_TOP = FLOOR_MID + FLOOR_HALF;
const mainFootPlan = wallPlan(mainRings, mainArch, 22, FLOOR_MID), flapFootPlan = wallPlan(flapRings, flapArch, 18, FLOOR_MID);
// Inner edge of the footplate: inside the mainplane's wall, then inside the flap's.
const floorInner = s => lerp(mainFootPlan.eval(Math.min(s, -2.302)), flapFootPlan.eval(clamp(s, -2.300, -2.032)), sstep5(-2.302, -2.276, s)) - .0035;
// Across the footplate: leading edge [s, w, h] (001 x 012, 005), trailing edge [w, h] at the tyre (002, 004).
const PLATE = [
  [[-2.5275, .7562, .0656], [.7050, .0650]], [[-2.5190, .7930, .0656], [.7700, .0650]], [[-2.5080, .8300, .0657], [.8250, .0650]],
  [[-2.4880, .8800, .0660], [.8800, .0650]], [[-2.4735, .9070, .0663], [.9150, .0651]], [[-2.4585, .9290, .0670], [.9420, .0655]],
  [[-2.4460, .9470, .0702], [.9610, .0666]], [[-2.4345, .9625, .0775], [.9780, .0684]], [[-2.4240, .9770, .0862], [.9940, .0705]],
  [[-2.4145, .9905, .0932], [1.0090, .0722]], [[-2.4030, 1.0030, .0972], [1.0210, .0731]], [[-2.3900, 1.0140, .0982], [1.0300, .0732]],
  [[-2.3760, 1.0225, .0964], [1.0375, .0717]], [[-2.3620, 1.0297, .0918], [1.0420, .0688]], [[-2.3480, 1.0355, .0845], [1.0450, .0645]],
  [[-2.3345, 1.0405, .0742], [1.0468, .0592]], [[-2.3220, 1.0438, .0636], [1.0474, .0535]], [[-2.3090, 1.0450, .0530], [1.0465, .0478]],
  [[-2.2960, 1.0432, .0432], [1.0440, .0428]],
];
const PLATE_TE = -1.9120;
const plateMid = (() => {
  const le = curveOf(PLATE.map(r => r[0])), te = curveOf(PLATE.map(r => [0, ...r[1]]));
  return (t, x) => {
    const a = le(t), b = te(t), s = lerp(a[0], PLATE_TE, x), flat = 1 - sstep5(2.2, 4.2, t);
    const w = lerp(a[1], b[1], x);
    // the flat inner part follows the walls
    const outer = lerp(le(3)[1], te(3)[1], clamp((s - le(3)[0]) / (PLATE_TE - le(3)[0]), 0, 1));
    const inner = lerp(floorInner(Math.max(s, -2.527)), outer, t / 3);
    return [s, lerp(w, inner, t < 3 ? flat : 0), lerp(a[2], b[2], x)];
  };
})();
const plateRings = (() => {
  const xs = chordwise(20, 2.3), ts = [0, .4, .9, 1.5, 2.1, 2.6, 3, ...linspace(3, PLATE.length - 1, 34).slice(1)], e = 1e-3;
  return ts.map(t => {
    const end = sstep5(16.6, 18, t), half = lerp(FLOOR_HALF, .0021, end);
    const pair = xs.map(x => {
      const p = plateMid(t, x), a = plateMid(Math.max(0, t - .05), x), b = plateMid(Math.min(PLATE.length - 1, t + .05), x);
      const c = plateMid(t, Math.max(0, x - e)), d = plateMid(t, Math.min(1, x + e));
      const n = vNorm(vCross(vSub(b, a), vSub(c, d))), run = (p[0] - plateMid(t, 0)[0]) / .0046;
      const round = run < 1 ? Math.sqrt(1 - (1 - run) ** 2) : 1;
      return [vAdd(p, vScale(n, half * round)), vSub(p, vScale(n, half * round))];
    });
    return [...[...pair].reverse().map(q => q[0]), ...pair.slice(1).map(q => q[1])];
  });
})();
const plateTop = (s, w) => { const at = underPoint(plateRings, s, w); return onShell(plateRings, at[0], at[1]); };

// Blend from a wall down to the footplate and, at the flap's toe, around its nose.
function wallFoot(rings, from, half, reach, width, rise, around) {
  const keys = indices(half + around);
  const corner = [], wall = [], line = [];
  const size = [];
  for (const k of keys) {
    const c = atHeight(rings, from, k, FLOOR_TOP);
    if (!c) continue;
    // The nose of the mainplane runs into the rolled front of the
    // footplate. Terminate the blend before the plate falls away.
    const scale = reach(c.p);
    if (scale < .01) continue;
    size.push(scale);
    const b = atHeight(rings, from, k, FLOOR_TOP + rise), w = atHeight(rings, from, k, FLOOR_TOP + rise * scale) || c;
    corner.push(c.p); wall.push(w.p); line.push(onShell(rings, (b || c).u, k));
  }
  const foot = corner.map((c, i) => {
    const n = line[i].n, out = vNorm([n[0], n[1], 0]);
    const a = vAdd(c, vScale(out, width * size[i]));
    const f = plateTop(a[0], a[1]);
    return vAdd(f.p, vScale(f.n, -.00010));
  });
  corner.forEach((c, i) => { c[2] = Math.min(c[2], foot[i][2]); });
  return { foot, corner, wall, line };
}

// ---- Endplate --------------------------------------------------------------------------------------
const plateW = pchipPts([[-2.345, 1.0022], [-2.30, 1.0062], [-2.25, 1.0100], [-2.20, 1.0140], [-2.15, 1.0180], [-2.10, 1.0218], [-2.03, 1.0302], [-1.95, 1.0380], [-1.90, 1.0420]]);
const END_LE = [[-2.3330, .0965], [-2.3204, .1027], [-2.3010, .1145], [-2.2825, .1272], [-2.2450, .1520], [-2.2068, .1774], [-2.1670, .2055], [-2.1272, .2340], [-2.1140, .2418], [-2.1045, .2455]];
const END_TE = [[-1.9130, .0745], [-1.9140, .0800], [-1.9160, .0880], [-1.9200, .1030], [-1.9250, .1230], [-1.9310, .1470], [-1.9380, .1760], [-1.9445, .2050], [-1.9500, .2330], [-1.9542, .2572]];
const END_FOOT = 2;              // row where the blade starts above its blend
// Outline of the foot on the footplate (012, 005): a shut line round the nose, back along both sides.
const endOutline = curveOf([[-1.9120, 1.0375, 0], [-2.0000, 1.0220, 0], [-2.1050, 1.0070, 0], [-2.1830, .9998, 0], [-2.2460, .9887, 0], [-2.2920, .9785, 0], [-2.3230, .9745, 0], [-2.3480, .9785, 0], [-2.3605, .9905, 0], [-2.3560, 1.0055, 0], [-2.3430, 1.0165, 0], [-2.3230, 1.0255, 0], [-2.2770, 1.0338, 0], [-2.2146, 1.0380, 0], [-2.1050, 1.0412, 0], [-2.0000, 1.0435, 0], [-1.9120, 1.0450, 0]]);
const endRings = (() => {
  const n = 22, xs = chordwise(n, 2.0), last = END_LE.length - 1;
  const le = curveOf(END_LE.map(([s, h]) => [s, 0, h]), pchipPts), te = curveOf(END_TE.map(([s, h]) => [s, 0, h]), pchipPts);
  const blade = (t, x, side, floor = false) => {
    const a = le(t), b = te(t), s = lerp(a[0], b[0], x), chord = b[0] - a[0];
    const bow = .0030 * sstep5(last - 2.2, last, t) * (1 - (2 * x - 1) ** 4);
    const d = Math.min(1, x * chord / .013), half = lerp(.0043, .0018, sstep5(.15, 1, x)) * Math.sqrt(1 - (1 - d) ** 2);
    const w = plateW.eval(s) + side * half;
    return [s, w, floor ? plateTop(s, w).p[2] : lerp(a[2], b[2], x) + bow];
  };
  const ringAt = (t, floor) => [...[...xs].reverse().map(x => blade(t, x, -1, floor)), ...xs.slice(1).map(x => blade(t, x, 1, floor))];
  const outline = endOutline;
  const place = k => k <= n ? lerp(8, 0, ((n - k) / n) ** 1.25) : lerp(8, 16, ((k - n) / n) ** 1.25);
  const foot = indices(2 * n).map(k => {
    const [s, w] = outline(place(k));
    const f = plateTop(s, w);
    return vAdd([s, w, f.p[2]], vScale(f.n, .0003));
  });
  const rows = blend(foot, ringAt(0, true), ringAt(END_FOOT, false), 11);
  for (const t of linspace(END_FOOT, last, 15).slice(1)) rows.push(ringAt(t, false));
  return rows;
})();

// ---- Build -----------------------------------------------------------------------------------------
function addFrontWing(mesh) {
  const underLight = p => lerp(.5, .95, sstep5(.04, .10, p[2]));
  emitShell(mesh, mainRings, { onAxis: true, capEnd: true, ao: underLight });
  emitShell(mesh, plateRings, { capEnd: true, ao: underLight });

  // The flap turns as one piece between the keel and the split; its outer arch stands on the footplate.
  const split = flapRings.findIndex(r => r.t >= FLAP_SPLIT);
  // Keep a physical running clearance all the way round the profile.
  // A fraction of the next row collapses where the arch stations crowd.
  const gapIn = flapRings[split].map((p, k) => {
    const q = flapRings[split + 1][k];
    return vLerp(p, q, .0016 / vLen(vSub(q, p)));
  });
  emitShell(mesh, flapRings.slice(0, split + 1), { part: PKG.PART.FRONT_FLAP, capStart: true, capEnd: true, ao: .85 });
  emitShell(mesh, [gapIn, ...flapRings.slice(split + 1)], { capStart: true, capEnd: true, ao: underLight });

  // Feet of both walls on the footplate, with the joint line above each.
  const a = wallFoot(mainRings, mainArch, 22, c => sstep5(-2.5265, -2.5100, c[0]), .0115, .0125, 0);
  emitGrid(mesh, blend(a.foot, a.corner, a.wall), { ao: .8, outward: () => [0, .7, .7] });
  const b = wallFoot(flapRings, flapArch, 18, () => 1, .0130, .0140, 6);
  emitGrid(mesh, blend(b.foot, b.corner, b.wall), { ao: .8, outward: () => [0, .7, .7] });
  for (const f of [a, b]) emitLine(mesh, f.line, .0009, .0004);

  emitShell(mesh, endRings, { capEnd: true, ao: p => lerp(.7, 1, sstep5(.08, .14, p[2])) });
  // Shut line round the endplate's foot and from its nose to the leading edge (012).
  emitLine(mesh, linspace(0, 16, 80).map(t => { const [s, w] = endOutline(t); return plateTop(s, w); }), .0012, .0005);
  emitPlanLine(mesh, plateRings, [[-2.3500, 1.0125], [-2.3630, 1.0186], [-2.3740, 1.0214]], { count: 8 });

  // Panel joints: mainplane at the arch, hatch over the flap's pivot, foot of the pivot bracket (012).
  emitPlanLine(mesh, mainRings, [[-2.5560, .6395], [-2.5130, .6335], [-2.4390, .6230], [-2.3660, .6125], [-2.3180, .6052]], { count: 60 });
  const front = { part: PKG.PART.FRONT_FLAP };
  emitPlanLine(mesh, flapRings, [[-2.3165, .6045], [-2.3000, .6025], [-2.2840, .6010], [-2.2768, .6035], [-2.2740, .6085], [-2.2728, .6200], [-2.2722, .6262]], { count: 30, straight: true, ...front });
  emitPlanLine(mesh, flapRings, [[-2.2715, .6295], [-2.2690, .6400], [-2.2672, .6520], [-2.2690, .6590], [-2.2760, .6625], [-2.2950, .6655], [-2.3140, .6685]], { count: 30, straight: true });
  for (const [s, w] of [[-2.2800, .6350], [-2.2772, .6525]]) emitBolt(mesh, flapRings, s, w, .0034);
  emitPlanLine(mesh, mainRings, [[-2.3520, .6290], [-2.3600, .6300], [-2.3680, .6360], [-2.3712, .6460], [-2.3690, .6560], [-2.3610, .6635], [-2.3470, .6665]], { count: 30 });
  for (const [s, w] of [[-2.3585, .6365], [-2.3570, .6570]]) emitBolt(mesh, mainRings, s, w, .0032);

  // Pivot bracket: a thin blade that rises from the mainplane's top to the flap's nose (002, 003, 012).
  {
    const wb = .6493, t = .0021, foot = s => { const at = underPoint(mainRings, s, wb); return onShell(mainRings, at[0], at[1]).p[2]; };
    const top = pchipPts([[-2.3560, foot(-2.3560) - .0006], [-2.3500, foot(-2.3500) + .0032], [-2.3430, .1440], [-2.3360, .1512], [-2.3280, .1568], [-2.3200, .1598], [-2.3100, .1612]]);
    const ss = linspace(-2.3560, -2.3080, 12);
    const rings = ss.map(s => {
      const hi = top.eval(Math.min(s, -2.3160)), lo = foot(Math.min(s, -2.306)) - .004, r = Math.min(t, (hi - lo) / 2);
      return [...linspace(0, Math.PI, 9).map(g => [s, wb - t * Math.cos(g), hi - r + r * Math.sin(g)]), [s, wb + t, lo]];
    }).map(r => [[r[0][0], wb - t, r.at(-1)[2]], ...r]);
    emitGrid(mesh, rings, { ao: .8, outward: () => [0, 0, 1] });
  }

  // Stay between the fender's leg and the endplate: a flat blade that spreads at both ends (001, 010, 012).
  {
    const xs = chordwise(12, 1.7), h = .1812;
    const rings = [...linspace(.9300, .9600, 6), ...linspace(.9600, 1.0000, 5).slice(1), ...linspace(1.0000, 1.0250, 10).slice(1)].map(w => {
      const spread = sstep5(1.0020, 1.0215, w) ** 2 + .8 * sstep5(.9620, .9340, w) ** 2;
      const le = [-2.0470 - .003 * spread, w, h], te = [-1.9905 + .016 * spread, w, h - .0015], half = .0021 + .004 * spread;
      return ringOf(le, te, [0, 0, 1], xs, () => 0, x => half * Math.sqrt(clamp(x / .12, 0, 1)) * lerp(1, .25, x), x => -half * Math.sqrt(clamp(x / .12, 0, 1)) * lerp(1, .25, x));
    });
    emitShell(mesh, rings, { capStart: true, ao: .85 });
  }
}

// ---- Nose keel -------------------------------------------------------------------------------------
// Narrow, rounded pier with its heel fully on the fixed mainplane, clear
// of the moving flap. Each section runs from the centre of the nose around
// one side and back to the centre of the tapered trailing edge.
const KEEL = [ // h, leading s, trailing s, half-width
  [.0790, -2.550, -2.390, .0204], [.1010, -2.541, -2.384, .0200],
  [.1400, -2.519, -2.363, .0196], [.1930, -2.500, -2.333, .0194],
  [.2300, -2.490, -2.308, .0194], [.2580, -2.486, -2.289, .0200],
  [.2720, -2.487, -2.277, .0225], [.2820, -2.492, -2.264, .0270],
  [.2910, -2.499, -2.247, .0340], [.3010, -2.512, -2.220, .0475],
];

function addNoseKeel(mesh) {
  const lip = panelEdge('fenderF', 19, 1);
  const start = lip[0].p[0], chord = lip.at(-1).p[0] - start;
  // Preserve all shared cut stations at the roof. Below it, ease very
  // close pairs apart to keep the small elliptical rings well spaced.
  const xs = lip.map(({ p }, i) => {
    const arc = .5 - .5 * Math.cos(Math.PI * i / (lip.length - 1));
    return lerp((p[0] - start) / chord, arc, .21);
  });
  const cols = [1, 2, 3].map(j => pchipPts(KEEL.map(r => [r[0], r[j]])));
  const section = (h, le, te, w) => xs.map(x => {
    const a = Math.max(0, 1 - x / .174), b = Math.max(0, 1 - (1 - x) / .055);
    const radius = Math.sqrt(1 - a * a - b * b);
    return [lerp(le, te, x), w * radius * lerp(1, .205, sstep5(.47, 1, x)), h];
  });
  const ring = h => section(h, ...cols.map(c => c.eval(h)));
  const outward = (row, i) => {
    const t = vSub(row[Math.min(row.length - 1, i + 1)], row[Math.max(0, i - 1)]);
    return i === 0 ? [-1, 0, 0] : i === row.length - 1 ? [1, 0, 0] : vNorm([-t[1], t[0], 0]);
  };
  const upper = ([s, w]) => {
    const [i, k] = underPoint(mainRings, s, w);
    return onShell(mainRings, i, k).p[2];
  };
  const heel = ring(.079), root = ring(.099);
  const corner = heel.map(p => [p[0], p[1], upper(p)]);
  const base = heel.map((p, i) => {
    const foot = vAdd(p, vScale(outward(heel, i), lerp(.015, .005, sstep5(.50, 1, xs[i]))));
    return [foot[0], foot[1], upper(foot) - .00065];
  });
  const rows = blend(base, corner, root, 7);
  // The fine parting line is recessed into the foot itself.
  const joint = ring(.100);
  rows.push(joint.map((p, i) => vSub(p, vScale(outward(joint, i), .00052))));
  for (const h of [...linspace(.101, .244, 7), ...linspace(.248, .301, 11)]) rows.push(ring(h));

  // Curve into the nose from the last ring of the support. Each meridian
  // starts along the pylon and arrives in the tangent plane of the skin.
  const low = rows.at(-1), below = ring(.30095);
  const curves = lip.map(({ p, n }, i) => {
    const a = low[i], ab = vSub(p, a);
    const initial = vNorm(vSub(a, below[i]));
    const tangent = vNorm(vSub(ab, vScale(n, vDot(n, ab))));
    const le = sstep5(0, .23, xs[i]);
    const reach = vLen(ab);
    const c = vAdd(a, vScale(initial, reach * lerp(.34, .25, le)));
    const d = vSub(p, vScale(tangent, reach * lerp(.35, .485, le)));
    return t => {
      const m = vLerp(c, d, t);
      return vLerp(vLerp(vLerp(a, c, t), m, t), vLerp(m, vLerp(d, p, t), t), t);
    };
  });
  for (const t of linspace(0, 1, 16).slice(1)) {
    rows.push(curves.map((f, i) => t === 1 ? lip[i].p : f(t)));
  }
  // The shared lip has many more points than the slim pier. Sample
  // the elliptical front and trailing radii by chord error on each ring.
  // Keep the complete roof loop and carry its tangents through to the skin.
  const v0 = mesh.vertexCount, i0 = mesh.i.length;
  let prev;
  const connect = (a, b) => {
    let i = 0, j = 0;
    while (i + 1 < a.length || j + 1 < b.length) {
      const x = a[i], y = b[j], m = a[i + 1], n = b[j + 1];
      if (!n || (m && (m.t < n.t || (m.t === n.t && vLen(vSub(m.p, y.p)) < vLen(vSub(n.p, x.p)))))) {
        mesh.tri(x.id, m.id, y.id);
        i++;
      } else {
        mesh.tri(x.id, n.id, y.id);
        j++;
      }
    }
  };
  for (let k = 0; k < rows.length; k++) {
    const r = rows[k], nw = r.length - 1;
    const ix = [0];
    const sample = (a, b) => {
      const d = vSub(r[b], r[a]), len = vLen(d);
      let peak = 0, split = 0;
      for (let j = a + 1; j < b; j++) {
        const height = vLen(vCross(d, vSub(r[j], r[a]))) / len;
        if (height > peak) { peak = height; split = j; }
      }
      if (b > a + 1 && (len > .017 || peak > .000078)) {
        const m = peak > .000078 ? split : (a + b) >> 1;
        sample(a, m);
        sample(m, b);
      } else ix.push(b);
    };
    if (k === rows.length - 1) for (let i = 1; i <= nw; i++) ix.push(i);
    else sample(0, nw);
    const ring = ix.map(i => {
      const p = r[i];
      const along = bisector(r[Math.max(0, i - 1)], p, r[Math.min(nw, i + 1)]);
      const up = bisector(rows[Math.max(0, k - 1)][i], p, rows[Math.min(rows.length - 1, k + 1)][i]);
      const n = vCross(up, along);
      if (!i || i === nw) n[1] = 0;
      return { t: xs[i], p, id: mesh.v(p, k === rows.length - 1 ? lip[i].n : vNorm(n), ZONE.CARBON, .85) };
    });
    if (!prev) {
      // A sharp break on the buried side of the shoe. The closure has
      // its own normal field across both halves of the contact face.
      const sole = ring.map(({ p, t }, j) => {
        const a = ring[Math.max(0, j - 1)].p, b = ring[Math.min(ring.length - 1, j + 1)].p;
        const n = vNorm([b[2] - a[2], 0, a[0] - b[0]]);
        return { p, t, n, id: mesh.v(p, n, ZONE.CARBON) };
      });
      const flat = sole.map(({ p, t, n, id }, j) => {
        const q = [p[0], 0, p[2]];
        return { t, p: q, id: !j || j === sole.length - 1 ? id : mesh.v(q, n, ZONE.CARBON) };
      });
      connect(flat, sole);
    } else connect(prev, ring);
    prev = ring;
  }
  mesh.mirrorRange(v0, i0);
}

export { addFrontWing, addNoseKeel };
