// The form of the Arête GT3: a few smooth sheets, each a bicubic B-spline whose control net is drawn by a few long lines along the car.
// Points are [s, w, h] in metres, as in the RB17: s aft of the middle of the wheelbase, w to the right, h up.
//
// A line is a table of [t, s, w, h]: where the line is at station t. Along the body t is about s; round the nose the stations fan out.
// The tables are stiffened before use (`fair`): a line passes close to its points, and bends as evenly as it can between them.
import { BicubicSurface, clamp, lerp, linspace } from '../rb17/cad.js';

const PKG = {
  wheelbase: 2.70, sFront: -1.35, sRear: 1.35,
  halfTrackF: 0.858, halfTrackR: 0.858,
  tyreF: { radius: 0.340, width: 0.300 }, tyreR: { radius: 0.355, width: 0.312 },
};

// ---- Stiff lines --------------------------------------------------------------------------------------------------------

// Solves A x = b for a symmetric positive matrix of small band width (Cholesky without pivoting).
function solveBand(A, b, band) {
  const n = b.length, L = A.map(row => row.slice()), x = b.slice();
  for (let i = 0; i < n; i++) {
    for (let j = Math.max(0, i - band); j <= i; j++) {
      let sum = L[i][j];
      for (let k = Math.max(0, i - band, j - band); k < j; k++) sum -= L[i][k] * L[j][k];
      L[i][j] = i === j ? Math.sqrt(sum) : sum / L[j][j];
    }
  }
  for (let i = 0; i < n; i++) { for (let k = Math.max(0, i - band); k < i; k++) x[i] -= L[i][k] * x[k]; x[i] /= L[i][i]; }
  for (let i = n - 1; i >= 0; i--) { for (let k = i + 1; k <= Math.min(n - 1, i + band); k++) x[i] -= L[k][i] * x[k]; x[i] /= L[i][i]; }
  return x;
}

// Values at the even stations `ts` that pass close to the points (t, x) with the least change of curvature. `soft` is how much they give.
function fair(ts, points, soft) {
  const n = ts.length, pitch = ts[1] - ts[0], A = Array.from({ length: n }, () => new Float64Array(n)), b = new Float64Array(n);
  for (const [t, x, weight = 1] of points) {
    const at = clamp((t - ts[0]) / pitch, 0, n - 1), i = Math.min(n - 2, Math.floor(at)), f = at - i;
    A[i][i] += weight * (1 - f) ** 2; A[i + 1][i + 1] += weight * f * f; A[i][i + 1] += weight * f * (1 - f); A[i + 1][i] += weight * f * (1 - f);
    b[i] += weight * (1 - f) * x; b[i + 1] += weight * f * x;
  }
  // third differences, scaled so that `soft` does not depend on the number of stations
  const k = soft / pitch ** 5, d = [-1, 3, -3, 1];
  for (let i = 0; i + 3 < n; i++) for (let p = 0; p < 4; p++) for (let q = 0; q < 4; q++) A[i + p][i + q] += k * d[p] * d[q];
  for (let i = 0; i < n; i++) A[i][i] += 1e-9;
  return solveBand(A.map(row => Array.from(row)), Array.from(b), 3);
}

// Every sheet of the body has its control rows on one grid of stations, so that two sheets that share lines are the same surface where
// they overlap. A sheet needs one row more at either end than the stations it covers.
const PITCH = 0.05, START = -2.30;
const range = (from, to) => Array.from({ length: to - from + 1 }, (_, k) => from + k);      // whole numbers
const rowOf = t => Math.round((t - START) / PITCH);
const SOFT = 2.5e-6;
const stiffened = new Map();
// The control points of a line on the rows i0 to i1. The line is stiffened as a whole.
function controls(line, i0, i1) {
  let known = stiffened.get(line);
  if (!known) {
    const first = Math.min(rowOf(line[0][0]) - 2, i0), last = Math.max(rowOf(line.at(-1)[0]) + 2, i1), ts = range(first, last).map(i => START + i * PITCH);
    stiffened.set(line, known = { first, xs: [1, 2, 3].map(k => fair(ts, line.map(q => [q[0], q[k]]), SOFT)) });
  }
  return range(i0, i1).map(i => known.xs.map(x => x[i - known.first]));
}

// The sheet through its lines from station t0 to t1. Its parameter u is the station itself, v runs from 0 at the first line to 1 at the last.
function sheet(lines, t0, t1) {
  const i0 = rowOf(t0) - 1, i1 = rowOf(t1) + 1, columns = lines.map(line => controls(line, i0, i1)), rows = i1 - i0 + 1;
  const net = range(0, rows - 1).flatMap(i => columns.flatMap(column => column[i]));
  const ku = range(-2, rows + 1).map(i => START + (i0 + i) * PITCH), count = lines.length;
  const kv = [0, 0, 0, 0, ...linspace(0, 1, count - 2).slice(1, -1), 1, 1, 1, 1];
  return Object.assign(new BicubicSurface({ ku, kv, points: Float64Array.from(net) }), { lines: count });
}

// ---- The lines ----------------------------------------------------------------------------------------------------------
// The car is drawn with flat planes that meet in creases. A crease is a line with a companion close by on either side, so the skin turns within
// a few millimetres; where the companions stand further off it softens, and so a crease can fade out.

function at3(line, t) {
  let i = 0;
  while (i < line.length - 2 && t > line[i + 1][0]) i++;
  const a = line[i], b = line[i + 1], f = clamp((t - a[0]) / (b[0] - a[0]), 0, 1);
  return [1, 2, 3].map(k => lerp(a[k], b[k], f));
}
const at1 = (table, t) => { let i = 0; while (i < table.length - 2 && t > table[i + 1][0]) i++; const [a, x] = table[i], [b, y] = table[i + 1]; return lerp(x, y, clamp((t - a) / (b - a), 0, 1)); };
// The companion of a crease towards another line, at the distance the table `reach` gives.
const beside = (line, other, reach) => line.map(([t, ...p]) => {
  const q = at3(other, t), d = q.map((x, k) => x - p[k]), length = Math.hypot(...d), r = Math.min(at1(reach, t), .45 * length);
  return [t, ...p.map((x, k) => x + d[k] / length * r)];
});
const crease = (line, before, after, reach) => [beside(line, before, reach), line, beside(line, after, reach)];
const during = (line, side) => line.filter(([t]) => t > side[0][0] - .3 && t < side.at(-1)[0] + .3);

// From the middle to the ridge. The first station is the brow, the front edge of nose and fenders, from the middle of the car to the front arch.
const CENTRE = [
  [-2.30, -2.205, 0, .452], [-2.20, -2.125, 0, .486], [-2.05, -2.0, 0, .524], [-1.8, -1.79, 0, .574], [-1.5, -1.5, 0, .619], [-1.1, -1.1, 0, .661], [-.7, -.7, 0, .692], [0, 0, 0, .72],
  [.8, .8, 0, .81], [1.3, 1.3, 0, .862], [1.7, 1.7, 0, .884], [1.95, 1.955, 0, .900], [2.12, 2.140, 0, .920],
];
const FLANK = [[-2.30, .004], [-1.8, .010], [-1.1, .007], [0, 0], [2.12, 0]];       // the bonnet rises this much from the middle to its crease
const level = w => CENTRE.map(([t, s, , h]) => [t, s + .06 * w * w * clamp((-1.7 - t) / .6, 0, 1), w, h + .45 * at1(FLANK, t) * (w / .3) ** 2]);
const BONNET = [
  [-2.30, -2.196, .330, .457], [-2.20, -2.118, .348, .495], [-2.05, -1.995, .372, .535], [-1.8, -1.787, .402, .586], [-1.5, -1.5, .433, .630], [-1.1, -1.1, .468, .668], [-.7, -.7, .50, .693], [0, 0, .52, .712],
  [.8, .8, .50, .800], [1.3, 1.3, .48, .858], [1.7, 1.7, .46, .881], [1.95, 1.950, .440, .897], [2.12, 2.134, .420, .916],
];
const VALLEY = [
  [-2.30, -2.180, .520, .462], [-2.20, -2.105, .530, .486], [-2.05, -1.987, .545, .514], [-1.8, -1.78, .565, .553], [-1.5, -1.5, .585, .598], [-1.1, -1.1, .605, .646], [-.7, -.7, .620, .674], [0, 0, .625, .688],
  [.5, .5, .620, .732], [.8, .8, .60, .795], [1.3, 1.3, .575, .858], [1.7, 1.7, .555, .880], [1.95, 1.945, .530, .894], [2.12, 2.122, .505, .911],
];
const INNER = [
  [-2.30, -2.146, .695, .471], [-2.20, -2.078, .698, .507], [-2.05, -1.965, .700, .558], [-1.8, -1.765, .700, .637], [-1.5, -1.5, .712, .712], [-1.2, -1.2, .722, .722], [-.95, -.95, .732, .705], [-.6, -.6, .744, .684],
  [0, 0, .752, .684], [.5, .5, .762, .742], [.9, .9, .764, .842], [1.3, 1.3, .765, .902], [1.7, 1.7, .738, .900], [1.95, 1.930, .698, .893], [2.12, 2.090, .655, .899],
];
// The ridge: from the lamp over the front wheel, down through the door and up over the rear wheel to the tail.
const RIDGE = [
  [-2.30, -2.078, .862, .484], [-2.20, -2.020, .870, .530], [-2.05, -1.915, .878, .596], [-1.8, -1.742, .890, .683], [-1.5, -1.5, .904, .744], [-1.25, -1.25, .911, .758], [-.95, -.95, .908, .736], [-.6, -.6, .902, .697],
  [-.2, -.2, .900, .688], [.2, .2, .908, .722], [.55, .55, .926, .802], [.95, .95, .954, .904], [1.3, 1.3, .966, .944], [1.55, 1.55, .958, .941], [1.75, 1.745, .938, .928], [1.95, 1.915, .896, .905], [2.12, 2.045, .842, .884],
];
const SHARP = {
  bonnet: [[-2.30, .012], [-1.2, .012], [-.8, .05], [0, .08], [2.12, .08]],
  ridge: [[-2.30, .020], [-2.0, .010], [-1.2, .007], [1.5, .007], [2.0, .020], [2.12, .022]],
};

// The sides, from the ridge down: upper side, waist, the low crease, the plane below it and the foot. Fender, door and rear quarter each have
// their own; the door lies further in than both, and its waist runs on into the intake ahead of the rear wheel.
const FENDER = {
  lines: [
    [[-2.30, -1.985, .936, .491], [-2.20, -1.945, .944, .523], [-2.05, -1.862, .956, .573], [-1.8, -1.70, .972, .644], [-1.5, -1.5, .990, .690], [-1.25, -1.25, .998, .698], [-.95, -.95, .998, .674], [-.75, -.75, .996, .656]],
    [[-2.30, -1.890, .974, .497], [-2.20, -1.862, .980, .518], [-2.05, -1.800, .988, .545], [-1.8, -1.675, .998, .572], [-1.5, -1.5, 1.012, .585], [-1.25, -1.25, 1.018, .585], [-.95, -.95, 1.016, .572], [-.75, -.75, 1.012, .560]],
    [[-2.30, -1.800, .990, .502], [-2.20, -1.775, .994, .514], [-2.05, -1.725, .997, .532], [-1.8, -1.645, 1.004, .545], [-1.5, -1.5, 1.022, .460], [-1.25, -1.25, 1.028, .440], [-.95, -.95, 1.026, .420], [-.75, -.75, 1.022, .410]],
    [[-2.30, -1.735, .997, .506], [-2.20, -1.712, 1.000, .515], [-2.05, -1.672, 1.000, .5255], [-1.8, -1.600, 1.006, .515], [-1.5, -1.5, 1.021, .325], [-1.25, -1.25, 1.025, .285], [-.95, -.95, 1.022, .270], [-.75, -.75, 1.018, .265]],
    [[-2.30, -1.668, 1.000, .509], [-2.20, -1.650, 1.002, .5125], [-2.05, -1.620, 1.003, .513], [-1.8, -1.570, 1.007, .430], [-1.5, -1.5, 1.018, .220], [-1.25, -1.25, 1.020, .165], [-.95, -.95, 1.016, .150], [-.75, -.75, 1.012, .150]],
  ], low: [[-2.30, .03], [-.75, .05]],
};
const DOOR = {
  lines: [
    [[-1.15, -1.15, .950, .656], [-.8, -.8, .954, .632], [-.3, -.3, .950, .612], [.2, .2, .934, .642], [.6, .6, .898, .716], [.92, .92, .874, .776]],
    [[-1.15, -1.15, .908, .530], [-.8, -.8, .920, .525], [-.3, -.3, .926, .520], [.2, .2, .884, .538], [.6, .6, .802, .575], [.92, .92, .760, .600]],
    [[-1.15, -1.15, .936, .350], [-.8, -.8, .954, .338], [-.3, -.3, .974, .356], [.2, .2, .956, .412], [.6, .6, .872, .468], [.92, .92, .820, .500]],
    [[-1.15, -1.15, .915, .245], [-.8, -.8, .934, .240], [-.3, -.3, .950, .245], [.2, .2, .936, .262], [.6, .6, .880, .280], [.92, .92, .840, .280]],
    [[-1.15, -1.15, .895, .150], [-.8, -.8, .912, .150], [-.3, -.3, .925, .150], [.2, .2, .916, .150], [.6, .6, .885, .150], [.92, .92, .860, .150]],
  ], low: [[-1.15, .008], [.92, .008]],
};
const QUARTER = {
  lines: [
    [[.2, .2, .976, .664], [.55, .55, .984, .736], [.95, .95, .990, .828], [1.35, 1.35, .996, .868], [1.75, 1.740, .976, .854], [1.95, 1.895, .936, .838], [2.12, 2.018, .882, .822]],
    [[.2, .2, .998, .560], [.55, .55, 1.006, .610], [.95, .95, 1.024, .680], [1.35, 1.35, 1.032, .715], [1.75, 1.738, 1.016, .712], [1.95, 1.885, .974, .703], [2.12, 1.998, .918, .694]],
    [[.2, .2, 1.000, .428], [.55, .55, 1.010, .480], [.95, .95, 1.030, .545], [1.35, 1.35, 1.040, .590], [1.75, 1.738, 1.028, .605], [1.95, 1.882, .990, .608], [2.12, 1.990, .936, .610]],
    [[.2, .2, .988, .280], [.55, .55, .996, .295], [.95, .95, 1.018, .330], [1.35, 1.35, 1.030, .360], [1.75, 1.738, 1.018, .385], [1.95, 1.875, .974, .395], [2.12, 1.975, .914, .400]],
    [[.2, .2, .973, .150], [.55, .55, .980, .152], [.95, .95, 1.004, .165], [1.35, 1.35, 1.016, .200], [1.75, 1.738, 1.000, .235], [1.95, 1.865, .950, .262], [2.12, 1.960, .888, .285]],
  ], low: [[.2, .012], [2.12, .012]],
};

const CROWN = [CENTRE, level(.13), level(.25), ...crease(BONNET, level(.25), VALLEY, SHARP.bonnet), VALLEY, INNER, beside(RIDGE, INNER, SHARP.ridge), RIDGE];
function body({ lines: [upper, waist, low, plane, foot], low: reach }, t0, t1) {
  // From the side only the skin outside the ridge counts: the bonnet's crease has a slope that faces outward too.
  return Object.assign(sheet([...CROWN, beside(during(RIDGE, upper), upper, SHARP.ridge), upper, waist, ...crease(low, waist, plane, reach), plane, foot], t0, t1), { outboard: .74, crest: 8 / 15 });
}
const NOSE = body(FENDER, -2.30, -.75);
const DOORS = body(DOOR, -1.20, .90);
const TAIL = body(QUARTER, .20, 2.10);

// The front below the brow, from the middle of the car round the corner to the front arch: t is roughly the way along it.
const FRONT = [[0, 0, 0], [.33, .009, .330], [.52, .025, .520], [.70, .059, .695], [.87, .127, .862], [.97, .220, .934], [1.07, .315, .972], [1.16, .405, .988], [1.25, .510, .996]];      // t, how far behind the middle, half width
const face = (s, h, out, tilt = 0, turn = 1) => FRONT.map(([t, back, w]) => { const x = clamp((t - .5) / .6, 0, 1); return [t, s + back * turn, w + out * x, h + tilt * x]; });
const FASCIA = sheet([
  face(-2.190, .441, -.002, .062), face(-2.187, .420, .003, .039), face(-2.166, .380, .006, .010, .985), face(-2.120, .288, .014, 0, .950), face(-2.084, .200, .022, 0, .920), face(-2.058, .110, .032, 0, .900),
], 0, 1.25);

// The canopy: visor, roof and flying buttresses in one sheet. Its stations are swept back towards the sides, as the visor is.
const SPINE = [[-1.26, .572], [-1.06, .679], [-.65, .894], [-.40, 1.018], [-.22, 1.088], [-.05, 1.130], [.15, 1.149], [.45, 1.145], [.8, 1.112], [1.2, 1.044], [1.6, .954], [2.0, .838]];
// Each further line: how far it is swept back (at the visor, at the roof), its half width and its height below the spine, at these stations.
const STATIONS = [-1.26, -1.06, -.65, -.40, -.22, -.05, .15, .45, .8, 1.2, 1.6, 2.0];
const RIBS = [
  { sweep: [.012, 0], w: [.18, .18, .18, .18, .18, .18, .18, .18, .18, .18, .17, .16], drop: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { sweep: [.080, .008], w: [.440, .435, .422, .412, .406, .402, .400, .396, .388, .366, .340, .315], drop: [0, .002, .005, .008, .010, .012, .013, .013, .011, .008, .005, .002] },
  { sweep: [.170, .015], w: [.624, .618, .594, .573, .560, .551, .546, .537, .519, .480, .437, .397], drop: [.004, .011, .030, .042, .050, .055, .058, .057, .050, .040, .029, .016] },
  { sweep: [.205, .020], w: [.661, .651, .625, .604, .592, .584, .579, .569, .549, .505, .458, .415], drop: [.012, .024, .064, .090, .105, .115, .122, .118, .100, .079, .057, .033] },
  { sweep: [.265, .030], w: [.710, .700, .678, .661, .652, .646, .641, .629, .604, .556, .505, .462], drop: [.030, .050, .120, .172, .207, .230, .240, .227, .190, .150, .108, .068] },
  { sweep: [.300, .035], w: [.752, .748, .742, .738, .736, .734, .730, .716, .680, .620, .556, .508], drop: [.062, .108, .254, .348, .402, .432, .438, .404, .332, .242, .170, .108] },
  { sweep: [.315, .040], w: [.776, .778, .784, .788, .790, .790, .786, .770, .724, .658, .592, .542], drop: [.140, .205, .384, .492, .550, .582, .590, .548, .452, .330, .242, .168] },
];
const roofward = t => { const x = clamp((t + 1.06) / 1.11, 0, 1); return x * x * (3 - 2 * x); };
const SPINE_LINE = SPINE.map(([t, h]) => [t, t, 0, h]);
const ribs = RIBS.map(({ sweep, w, drop }) => STATIONS.map((t, i) => [t, t + lerp(...sweep, roofward(t)), w[i], SPINE[i][1] - drop[i]]));
const RAIL = [[-1.26, .05], [-.5, .014], [.6, .012], [2.0, .020]];            // the roof rail's round
const CANOPY = sheet([SPINE_LINE, ribs[0], ribs[1], ...crease(ribs[2], ribs[1], ribs[3], RAIL), ...ribs.slice(3)], -1.24, 1.95);

export { PKG, NOSE, DOORS, TAIL, FASCIA, CANOPY };
