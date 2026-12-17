// Upper rear wing: two foils that turn down into paired side blades, a beam under them, and four supports.
// Car frame [s aft, w right, h up]. Rail positions inferred from the studio views, with hidden junctions lofted between visible sections.
import { surfaceMesh } from './surfaceMesh.js';
import { ZONE } from '../../carslot.js';
import { PKG } from './package.js';
import { panelFaces, panelHeight, panelSurface } from './body.js';
import { floorRail } from './floor.js';
import { ghEvalAtSW } from './greenhouse.js';
import { clamp, cubicPts, emitRevolve, lerp, linspace, pchipPts, sstep5, vAdd, vCross, vDot, vLen, vLerp, vNorm, vScale, vSub, splineTangent, chordLengths } from './cad.js';

// Transverse pin visible end-on in the side view, below the nose of the flap
// in 006 and 009. Rig axes are x = w, y = h, z = s.
const REAR_WING_PIVOT = [0, 0.706, 2.326];
const FLAP_END = 0.7795;

// Use a common parameter distribution for the two faces of a section, or
// for several rails along a span. For a short arc the sag is length * turn / 8.
// Integrate the most demanding rail, so tight radii get more of the samples
// without a change of row count or a crack through a pressure surface.
function wingStations(at, a, b, pitch, sag, turn, count) {
  const n = 192, weights = [0];
  let p = at(a);
  for (let i = 1; i <= n; i++) {
    const q = at(lerp(a, b, (i - .5) / n)), r = at(lerp(a, b, i / n));
    let weight = 0;
    for (let j = 0; j < p.length; j++) {
      const l = vSub(q[j], p[j]), h = vSub(r[j], q[j]);
      const length = vLen(l) + vLen(h);
      const angle = 2 * Math.atan2(vLen(vCross(l, h)), vDot(l, h));
      weight = Math.max(weight, length / pitch, angle / turn, Math.sqrt(length * angle / (8 * sag)));
    }
    weights.push(weights[i - 1] + weight);
    p = r;
  }
  const steps = count ?? Math.ceil(weights[n]), stops = [a];
  for (let i = 1, j = 1; i < steps; i++) {
    const target = weights[n] * i / steps;
    while (weights[j] < target) j++;
    const f = (target - weights[j - 1]) / (weights[j] - weights[j - 1]);
    stops.push(lerp(a, b, (j - 1 + f) / n));
  }
  stops.push(b);
  return stops;
}

// Inverted two-element wing. The lower surface does most of the turning, with
// a long, nearly constant-radius pressure recovery. Sections use a square-root
// leading edge times a quartic Bernstein polynomial. Both faces share their
// first coefficient (a common nose radius) and run tangent to a round tail.
// Shape ordinates in mm, nominal chord and trailing radius in metres.
const AFT_SHAPE = { chord: .196, r: .00145, top: [48, 7, -2, -21, 1], bottom: [48, 82, 77, 108, 130] };
const FORE_SHAPE = { chord: .084, r: .00105, top: [28, 15, -4, -11, -7], bottom: [28, 21, 43, 55, 62] };

function profile({ chord, r, top, bottom }, steps) {
  const side = (coeff, sign) => {
    // The tangency point shifts aft on the steep underside.
    const slope = coeff.at(-1) * .001, run = chord - r;
    const a = Math.atan2(slope, run) - Math.asin(r / Math.hypot(slope, run));
    const height = r * Math.cos(a);
    const tail = 1 - r * (1 - Math.sin(a)) / chord;
    const face = t => {
      const x = .5 - .5 * Math.cos(t), y = 1 - x;
      const [a, b, c, d, e] = coeff;
      const h = a * y ** 4 + 4 * b * y ** 3 * x + 6 * c * (x * y) ** 2 + 4 * d * y * x ** 3 + e * x ** 4;
      return [tail * x, sign * (.001 * h * Math.sqrt(x) * y + height * x)];
    };
    return { face, a, sign };
  };
  const upper = side(top, 1), lower = side(bottom, -1);
  const course = t => [upper, lower].map(({ face }) => {
    const [x, y] = face(t);
    return [x * chord, 0, y];
  });
  const stops = wingStations(course, 0, Math.PI, .018, .00015, .19, steps);
  const half = ({ face, a, sign }) => {
    const points = stops.map(face);
    for (const g of linspace(a, Math.PI / 2, 5).slice(1)) {
      points.push([1 - r * (1 - Math.sin(g)) / chord, sign * r * Math.cos(g)]);
    }
    points[points.length - 1] = [1, 0];
    return points;
  };
  return [...half(upper).reverse(), ...half(lower).slice(1)];
}

// [nose s,w,h, tail s,w,h] from the centre line out to the corner and down the side.
// The two sides of the slot follow one bend. The width is set across the
// turn, so the rise into the shoulder also moves the short foil aft.
// The long foil takes a tighter reverse curve into the lamp carrier.
// Check the stagger in 003 and 006 and the outside return in 007 and 009.
const AFT = [
  [2.3171, 0, 0.7489, 2.5002, 0, 0.8189], [2.3169, 0.0498, 0.7472, 2.5002, 0.0499, 0.8172],
  [2.3165, 0.0996, 0.7429, 2.4999, 0.0996, 0.8129], [2.3158, 0.1494, 0.7371, 2.4994, 0.1494, 0.8071],
  [2.3148, 0.1992, 0.7307, 2.4985, 0.1991, 0.8007], [2.3133, 0.2590, 0.7239, 2.4967, 0.2587, 0.7939],
  [2.3107, 0.3386, 0.7177, 2.4935, 0.3383, 0.7877], [2.3065, 0.4382, 0.7136, 2.4883, 0.4380, 0.7835],
  [2.3013, 0.5377, 0.7117, 2.4824, 0.5379, 0.7817], [2.2946, 0.6372, 0.7101, 2.4757, 0.6379, 0.7803],
  [2.2877, 0.7172, 0.7079, 2.4700, 0.7176, 0.7782], [2.2813, 0.7764, 0.7051, 2.4642, 0.7759, 0.7755],
  [2.2761, 0.8175, 0.7025, 2.4586, 0.8163, 0.7729], [2.27048, 0.85699, 0.69985, 2.45174, 0.85607, 0.76982],
  [2.26503, 0.89053, 0.69642, 2.44390, 0.89214, 0.76562], [2.25873, 0.92277, 0.68990, 2.43410, 0.92797, 0.75715],
  [2.25239, 0.94867, 0.68038, 2.42493, 0.95540, 0.74423], [2.24477, 0.97258, 0.66597, 2.41556, 0.97849, 0.72513],
  [2.23621, 0.99215, 0.64691, 2.40598, 0.99714, 0.69982], [2.22759, 1.00582, 0.62512, 2.39644, 1.01134, 0.67048],
  [2.21905, 1.01485, 0.60124, 2.38713, 1.02182, 0.63965], [2.21068, 1.02094, 0.57592, 2.37819, 1.02938, 0.60856],
  [2.20271, 1.02568, 0.55020, 2.36989, 1.03459, 0.57802], [2.19522, 1.02998, 0.52430, 2.36210, 1.03821, 0.54712],
  [2.18835, 1.03340, 0.49846, 2.35455, 1.04081, 0.51469], [2.18212, 1.03452, 0.47274, 2.34692, 1.04229, 0.48069],
  [2.17640, 1.03163, 0.44749, 2.33905, 1.04084, 0.44752], [2.17068, 1.02353, 0.42214, 2.33079, 1.03491, 0.41721],
  [2.16426, 1.01076, 0.39548, 2.32185, 1.02657, 0.38888], [2.15676, 0.9982, 0.36705, 2.31283, 1.02041, 0.36270],
  [2.14888, 0.99174, 0.33888, 2.30374, 1.01748, 0.33685], [2.14032, 0.99040, 0.30920, 2.29457, 1.01628, 0.30995],
  [2.13160, 0.99107, 0.27920, 2.28558, 1.01496, 0.2816], [2.12328, 0.99131, 0.24942, 2.27717, 1.01264, 0.25239],
  [2.11617, 0.99097, 0.22089, 2.26940, 1.00955, 0.2227], [2.11172, 0.99099, 0.20015, 2.26378, 1.00746, 0.20001],
  [2.10800, 0.99159, 0.18055, 2.25905, 1.0063, 0.18063], [2.1044, 0.9927, 0.1600, 2.2540, 1.0056, 0.1600],
];
const FORE = [
  [2.2252, 0, 0.7422, 2.3060, 0, 0.7201], [2.2250, 0.0496, 0.7376, 2.3059, 0.0495, 0.7158],
  [2.2246, 0.0991, 0.7277, 2.3055, 0.0988, 0.7064], [2.2240, 0.1486, 0.7192, 2.3049, 0.1482, 0.6981],
  [2.2232, 0.1981, 0.7139, 2.3040, 0.1978, 0.6927], [2.2219, 0.2577, 0.7106, 2.3026, 0.2576, 0.6890],
  [2.2197, 0.3373, 0.7092, 2.3000, 0.3377, 0.6875], [2.2163, 0.4373, 0.7096, 2.2955, 0.4378, 0.6880],
  [2.2119, 0.5377, 0.7095, 2.2896, 0.5372, 0.6881], [2.2056, 0.6376, 0.7084, 2.2822, 0.6368, 0.6871],
  [2.1986, 0.7166, 0.7067, 2.2750, 0.7171, 0.6853], [2.1921, 0.7747, 0.7049, 2.2690, 0.7764, 0.6833],
  [2.1867, 0.8161, 0.7034, 2.2644, 0.8163, 0.6816], [2.18072, 0.85822, 0.70184, 2.25989, 0.85364, 0.68005],
  [2.17470, 0.89570, 0.69895, 2.25584, 0.88663, 0.67818], [2.16804, 0.92995, 0.69126, 2.25060, 0.92355, 0.67223],
  [2.16163, 0.95642, 0.67845, 2.24528, 0.95006, 0.66141], [2.15408, 0.98018, 0.65783, 2.23940, 0.96929, 0.64651],
  [2.14601, 0.99773, 0.63154, 2.23202, 0.98415, 0.62643], [2.13779, 1.00890, 0.60258, 2.22320, 0.99438, 0.60196],
  [2.1297, 1.01566, 0.57329, 2.21364, 1.00102, 0.57496], [2.12189, 1.02046, 0.54449, 2.20407, 1.00634, 0.54663],
  [2.11444, 1.02509, 0.51605, 2.19498, 1.01164, 0.51729], [2.10742, 1.02966, 0.48765, 2.18677, 1.01563, 0.48770],
  [2.10108, 1.03215, 0.45958, 2.17944, 1.01539, 0.45885], [2.09547, 1.03036, 0.43185, 2.17266, 1.00879, 0.43117],
  [2.09045, 1.02365, 0.40401, 2.16563, 0.99604, 0.40305], [2.08594, 1.01321, 0.37609, 2.15836, 0.98270, 0.37478],
  [2.08174, 1.00194, 0.34786, 2.15141, 0.97496, 0.34807], [2.07755, 0.99348, 0.31939, 2.14406, 0.97202, 0.32022],
  [2.07306, 0.98955, 0.29079, 2.13638, 0.97171, 0.29118], [2.06793, 0.98914, 0.26147, 2.12873, 0.97189, 0.26145],
  [2.06214, 0.98982, 0.23198, 2.12166, 0.97184, 0.23165], [2.0558, 0.98976, 0.20257, 2.11542, 0.97136, 0.20216],
  [2.04928, 0.98872, 0.17404, 2.11007, 0.97019, 0.17407], [2.0460, 0.9880, 0.1600, 2.1075, 0.9694, 0.1600],
];

// Rails through a table, by distance along the mid chord. `at` returns the frame of one section.
function rails(rows) {
  const mid = r => [(r[0] + r[3]) / 2, (r[1] + r[4]) / 2, (r[2] + r[5]) / 2];
  const d = chordLengths(rows.map(mid));
  const curve = rows[0].map((_, j) => cubicPts(rows.map((r, i) => [d[i], r[j]]), j % 3 === 1 ? null : 0));
  const at = t => {
    const r = curve.map(c => c.eval(t)), g = curve.map(c => c.deriv(t));
    const le = r.slice(0, 3), te = r.slice(3), span = [g[0] + g[3], g[1] + g[4], g[2] + g[5]];
    return { le, te, t, up: vNorm(vCross(vSub(te, le), span)), span: vNorm(span) };
  };
  return { d, at };
}

// Closed profiles start at the tail and share the nose at the middle index.
// The end faces are ruled from pressure side to suction side. A radial fan
// would cut through a concave section, especially at the moving joint.
function loft(mesh, rows, { centre = false, capStart = true, capEnd = true, mirror = true, convex = false, part = 0, zone = ZONE.CARBON } = {}) {
  const start = mesh.vertexCount, first = mesh.i.length, n = rows.length, m = rows[0].length - 1;
  for (let i = 0; i < n; i++) {
    const ring = rows[i];
    for (let j = 0; j < m; j++) {
      const along = i === 0 ? (centre ? [0, 1, 0] : vSub(rows[1][j], ring[j]))
        : i === n - 1 ? vSub(ring[j], rows[i - 1][j]) : splineTangent(rows[i - 1][j], ring[j], rows[i + 1][j]);
      const around = splineTangent(ring[(j + m - 1) % m], ring[j], ring[(j + 1) % m]);
      mesh.v(ring[j], vCross(along, around), zone, 1, i / (n - 1), j / m, part);
      if (!i) continue;
      const a = start + (i - 1) * m, k = (j + m - 1) % m;
      mesh.quad(a + k, a + k + m, a + j + m, a + j);
    }
  }
  for (const i of [0, n - 1]) {
    if (i ? !capEnd : centre || !capStart) continue;
    const ring = rows[i], sign = i ? 1 : -1;
    if (convex) {
      const c = vLerp(ring[0], ring[m / 2], .5);
      const normal = vScale(vCross(vSub(ring[m >> 2], c), vSub(ring[m / 2], c)), -sign);
      const middle = mesh.v(c, normal, zone, .9, 0, 0, part);
      const rim = ring.map(p => mesh.v(p, normal, zone, .9, 0, 0, part));
      for (let j = 0; j < m; j++) mesh.tri(middle, rim[i ? j + 1 : j], rim[i ? j : j + 1]);
      continue;
    }
    for (let j = 0; j < m / 2; j++) {
      const points = [ring[j], ring[j + 1], ring[m - j - 1], ring[m - j]];
      const normal = vScale(vCross(vSub(points[2], points[0]), vSub(points[3], points[1])), -sign);
      if (!i) points.reverse();
      const ids = points.map(p => mesh.v(p, normal, zone, .9, 0, 0, part)).reverse();
      if (j === 0) mesh.tri(ids[0], ids[1], ids[2]);
      else if (j === m / 2 - 1) mesh.tri(ids[0], ids[1], ids[3]);
      else mesh.quad(...ids);
    }
  }
  const mid = rows[n >> 1];
  mesh.orientOutward(start, first, vLerp(mid[0], mid[m / 2], .5));
  if (mirror) mesh.mirrorRange(start, first);
}

// Sections keep their true shape to the cut. At the moving joint the side
// faces lie in transverse planes, relieved towards the nose. Varying the
// sampling station on the rails preserves the surface right up to the slot.
function blade(mesh, rail, section, from, to, scale, foot, joint = 0, part = 0) {
  const point = (frame, x, y) => vAdd(vLerp(frame.le, frame.te, x), vScale(frame.up, y * scale(frame.le)));
  const course = t => {
    const f = rail.at(t);
    return [f.le, point(f, .5, -.12 * vLen(vSub(f.te, f.le))), f.te];
  };
  const stops = wingStations(course, from, foot ? to - .040 : to, .046, .00015, .13);
  if (foot) for (const d of [.027, .016, .009, .004, 0]) stops.push(to - d);
  const rows = stops.map(t => {
    const f = rail.at(t);
    const edge = joint < 0 ? to : from;
    const amount = joint ? 1 - sstep5(0, .065, Math.abs(t - edge)) : 0;
    return section.map(([x, y], j) => {
      const p = point(f, x, y);
      if (foot && to - t < .040) {
        const rise = to - t;
        p[2] = lerp(seatHeight(p[0]) + rise + foot.radius[j], p[2], sstep5(0, .040, rise));
      }
      if (t === 0) p[1] = 0;
      if (!amount) return p;
      const clearance = lerp(.0036, .00062, sstep5(.58, .80, x));
      const target = lerp(p[1], FLAP_END + (t - edge) + joint * clearance, amount);
      let q = t;
      for (let k = 0; k < 3; k++) q += target - point(rail.at(q), x, y)[1];
      return point(rail.at(q), x, y);
    });
  });
  if (foot) foot.ring = rows.at(-1);
  loft(mesh, rows, { centre: from === 0, part, capEnd: !foot });
}

// At the lower slot the two foils overlap in side elevation. In 003,
// 004 and 007 a shallow shelf runs from the forward blade around the
// nose of the aft blade. The two blades share their root
// sections with the shelf and its rolled edge.
const seatHeight = s => .160 + .021 * (s - 2.047);

// Arc indices run counterclockwise around each foil from the trailing
// edge. The forward blade wraps through index zero at the root.
function bladeSeat(section, start, end, radius, fade) {
  const m = section.length - 1;
  const stop = end < start ? end + m : end;
  const radiusAt = (_, j) => {
    const i = j < start ? j + m : j;
    return radius * sstep5(0, fade, i - start) * sstep5(0, 8, stop - i);
  };
  return { start, end, radius: section.map(radiusAt) };
}

function sideFoot(mesh, fore, aft) {
  // Join the two unbroken parts of the profiles. Match the leading and
  // trailing tangents at each end, on the inner and outer faces separately.
  const { ring: f, start: fi, end: fo } = fore;
  const { ring: a, start: ao, end: ai } = aft;
  const bridge = (p, q, n, side) => {
    const arc = side > 0
      ? cubicPts([[p[0], p[1]], [2.073, .9984], [2.105, 1.0010], [q[0], q[1]]], .154, -.011)
      : cubicPts([[p[0], p[1]], [2.086, .9600], [2.107, .9607], [2.125, .9776], [q[0], q[1]]], -.756, .28);
    return linspace(0, Math.PI, n + 1).map(t => {
      const u = .32 * t / Math.PI + .34 * (1 - Math.cos(t)), s = lerp(p[0], q[0], u);
      const r = .0018 * sstep5(0, side > 0 ? .016 : .022, s - p[0]) * sstep5(0, .031, q[0] - s);
      return [s, arc.eval(s), seatHeight(s) - r];
    });
  };
  // Equalise the counts on either side of the toe for the ruled bottom.
  const count = 35;
  const outer = bridge(f[fo], a[ao], count - ao - ((f.length - 1) / 2 - fo), 1);
  const inner = bridge(f[fi], a[ai], count - (a.length - 1 - ai) - (fi - (f.length - 1) / 2), -1);
  const rim = [...a.slice(0, ao), ...outer.slice().reverse(), ...f.slice(fo + 1, fi), ...inner, ...a.slice(ai + 1)];
  const start = mesh.vertexCount, first = mesh.i.length;
  // In the top view the four runs form one counterclockwise boundary.
  // The end radii run to zero exactly where the two vertical skins meet.
  const roll = (run, sign) => {
    let edge;
    const tips = [];
    const grid = linspace(0, Math.PI / 2, 6).map(t => {
      edge = run.map((p, j) => {
        if (!j || j === run.length - 1) return p;
        const u = vNorm(vSub(p, run[j - 1])), v = vNorm(vSub(run[j + 1], p));
        const inward = vNorm([-u[1] - v[1], u[0] + v[0], 0]);
        const r = Math.abs(p[2] - seatHeight(p[0]));
        const [x, y] = vAdd(p, vScale(inward, r * (1 - Math.cos(t))));
        return [x, y, seatHeight(x) + sign * r * (1 - Math.sin(t))];
      });
      return edge.map((p, i) => {
        // Each end of the return has collapsed to one point.
        const tip = !i || i === edge.length - 1;
        if (tip && tips[i] !== undefined) return tips[i];
        const d = vSub(edge[Math.min(i + 1, edge.length - 1)], edge[Math.max(i - 1, 0)]);
        const flat = vScale(vNorm([-d[1], d[0], 0]), sign * Math.cos(t));
        const n = vAdd(flat, vScale([-.021, 0, 1], Math.sin(t)));
        const id = mesh.v(p, n, ZONE.CARBON);
        if (tip) tips[i] = id;
        return id;
      });
    });
    for (let j = 1; j < grid.length; j++) for (let i = 1; i < run.length; i++) {
      const prev = grid[j - 1], row = grid[j];
      if (i > 1) mesh.tri(prev[i - 1], row[i - 1], prev[i]);
      if (i < run.length - 1) mesh.tri(prev[i], row[i - 1], row[i]);
    }
    return edge.slice(0, -1);
  };
  const contour = [
    ...roll(outer.slice().reverse(), -1),
    ...roll([...f.slice(fi, -1), ...f.slice(0, fo + 1)].reverse(), 1),
    ...roll(inner, -1),
    ...roll(a.slice(ao, ai + 1).reverse(), 1),
  ];
  // Parameterise the shelf in local coordinates for the panel mesher.
  const origin = f[(f.length - 1) / 2];
  const sample = (u, v) => {
    const s = u + origin[0];
    return { u, v, p: [s, v + origin[1], seatHeight(s)], n: [-.021, 0, 1] };
  };
  const id = pt => pt.id ??= mesh.v(pt.p, pt.n, ZONE.CARBON);
  const ring = contour.map(([x, y]) => sample(x - origin[0], y - origin[1]));
  surfaceMesh([ring], sample, (p, q, r) => mesh.tri(id(p), id(q), id(r)), false, .006);
  mesh.mirrorRange(start, first);

  // Continue the airfoil into the toe. The free edge rakes up towards
  // the trailing corner. It is almost level below the front element.
  const depth = .100, turn = .022;
  const drops = [0, .006, .016, .031, .048, .064, ...linspace(0, Math.PI / 2, 9).map(t => depth - turn * (1 - Math.sin(t)))];
  const rows = drops.map(d => rim.map((p, i) => {
    if (!d) return p;
    const x = clamp((p[0] - 2.046) / .208, 0, 1), t = d / depth;
    const round = turn - Math.sqrt(Math.max(0, turn ** 2 - Math.max(0, d - depth + turn) ** 2));
    const s = p[0] - d * lerp(.244, .268, x) - .020 * (round / turn) * x ** 2;
    // Form the free edge in its final fore-aft coordinate. On the
    // tight trailing turn the entire last section travels forward.
    const q = (s - 2.022) / .185;
    const h = lerp(p[2], .160 + .009 * q ** 3, sstep5(0, .075, d)) - d;
    const side = i < count ? 1 : -1;
    const toe = .983 + .019 * x - .006 * Math.sin(Math.PI * x)
      + side * .011 * Math.sqrt(1 - Math.max(0, 1 - x * 12) ** 2) * (1 - .90 * sstep5(.46, 1, x));
    const w = lerp(p[1] - lerp(.0038, .0025, x) * t - .13 * round * x ** 2, toe, .62 * sstep5(0, 1.11, t) * sstep5(.001, .068, x) * (1 - sstep5(.90, 1, x)));
    return [s, w, h];
  }));
  loft(mesh, rows, { capStart: false });
}

function addFoils(mesh) {
  const aftRail = rails(AFT), foreRail = rails(FORE);
  const aftSection = profile(AFT_SHAPE, 21), foreSection = profile(FORE_SHAPE, 16);
  const fore = bladeSeat(foreSection, 30, 13, .00165, 8), aft = bladeSeat(aftSection, 15, 35, .0051, 14);
  const aftScale = le => lerp(1, .44, sstep5(.84, 1, le[1]));
  const foreScale = le => lerp(1, .80, sstep5(.84, 1, le[1]));
  let joint = FLAP_END;
  for (let k = 0; k < 4; k++) joint += FLAP_END - aftRail.at(joint).te[1];
  blade(mesh, foreRail, foreSection, 0, foreRail.d.at(-1), foreScale, fore);
  blade(mesh, aftRail, aftSection, 0, joint, aftScale, null, -1, PKG.PART.REAR_FLAP);
  blade(mesh, aftRail, aftSection, joint, aftRail.d.at(-1), aftScale, aft, 1);
  sideFoot(mesh, fore, aft);
}

// The single luminous guide sits between the rolled edges of a channel.
// Coordinates here also locate the lighting anchors.
const lightBar = w => [2.2920 + .119 * (w - .710), w, .3355 + .1894 * (w - .710)];

// Slice the outer wall of the diffuser at the beam root. The axial station
// of a floor section is not s on the raked exit. First recover it on each
// streamwise rail, then interpolate across the wall to the required height.
function beamSeat() {
  const wall = linspace(6.6, 10.4, 20).map(floorRail);
  return (s, h) => {
    const sample = ([x, y, z]) => {
      let t = s + .050;
      for (let i = 0; i < 3; i++) t += (s - x.eval(t)) / x.deriv(t);
      return [y.eval(t), z.eval(t)];
    };
    let i = 0, j = wall.length - 1;
    while (i + 1 < j) {
      const k = (i + j) >> 1;
      if (sample(wall[k])[1] > h) i = k;
      else j = k;
    }
    const [a, b] = sample(wall[i]), [c, d] = sample(wall[j]);
    return lerp(a, c, (h - b) / (d - b));
  };
}

// Under each return a short transverse foil bridges the diffuser to both
// vertical elements. Its leading edge has to reach the small forward vane
// where it closes the slot. Width follows the wall at each height.
function addBeam(mesh) {
  const profile = rows => {
    const stations = rows.filter(r => r[1] > .90 && r[2] > .26 && r[2] < .49).reverse();
    const at = i => cubicPts(stations.map(r => [r[2], r[i]]));
    return [0, 1, 3, 4].map(at);
  };
  const fore = profile(FORE), aft = profile(AFT), seat = beamSeat();
  const socket = (s, h) => {
    const [a, b, c, d] = fore.map(k => k.eval(h)), [e, f, g, j] = aft.map(k => k.eval(h));
    // The slot runs obliquely in plan. Carry the beam across the
    // overlap without changing planes at either tip.
    const u = clamp((s - a) / (c - a), 0, 1), v = clamp((s - e) / (g - e), 0, 1);
    const mid = .5 * (c + e), half = .52 * Math.hypot(c - e, d - f);
    return lerp(lerp(b, d, u) - .0053 * Math.sin(Math.PI * u),
      lerp(f, j, v) - .0066 * Math.sin(Math.PI * v), sstep5(mid - half, mid + half, s));
  };
  // Section around the carrier. The carbon beam thins on the way back
  // from the front vane and beds against the curved back of the channel.
  const top = cubicPts([[0, -.0005], [.019, .0034], [.035, .00565], [.065, .0066], [.11, .0069], [.24, .0061],
    [.39, .0036], [.55, -.0010], [.72, -.0070], [.89, -.0140], [1, -.0240]]);
  const bottom = cubicPts([[0, -.0005], [.019, -.0046], [.035, -.0076], [.065, -.0118], [.11, -.0164],
    [.23, -.0239], [.45, -.0349], [.67, -.0412], [.81, -.0400], [.95, -.0320], [1, -.0240]]);
  const at = (w, x, y) => {
    const [s, , h] = lightBar(w);
    const chord = lerp(.139, .178, sstep5(.68, .985, w));
    const wrap = sstep5(.999, 1.030, w), root = sstep5(.940, .996, w);
    const flare = .07 * root * x * x + .23 * wrap * (1 - x);
    const z = h + y + flare * (y + .021) + wrap * .001;
    const tip = lerp(s - .00575, aft[2].eval(z) - .0028, wrap);
    const u = lerp(tip, s - .006 - chord, x);
    if (x < .7 || w < .94) return [u, w, z];
    // Round the four corners over the throat of the inter-vane bridge.
    const a = fore[2].eval(z), b = aft[0].eval(z);
    const c = (u - (a + b) / 2) / (.45 * Math.hypot(b - a, fore[3].eval(z) - aft[1].eval(z)));
    const shoulder = sstep5(0, .9, Math.abs(c)) * sstep5(2.4, 1, Math.abs(c));
    return [u, w, z + sstep5(-.021, -.003, w - socket(u, z)) * shoulder * (y + .022) * .27];
  };
  const span = (x, y) => {
    let inner = .68, outer = .99;
    for (let i = 0; i < 7; i++) {
      const [s, , h] = at(inner, x, y), [a, , b] = at(outer, x, y);
      inner = seat(s, h);
      outer = socket(a, b);
    }
    return q => at(lerp(inner, outer, q), x, y);
  };
  const section = (t, height) => span(.5 - .5 * Math.cos(t * Math.PI), height.eval(t));
  const ts = [...linspace(0, .7, 12), ...linspace(.716, .90, 13), .925, .95, .975, 1];
  const ring = [...ts.map(t => section(t, top)), ...ts.reverse().slice(1).map(t => section(t, bottom))];
  const stations = [...linspace(0, .84, 11), ...linspace(.87, .94, 4), ...linspace(.95, 1, 7)];
  loft(mesh, stations.map(q => ring.map(p => p(q))));
  addLampChannel(mesh);
}

function addLampChannel(mesh) {
  const stations = [...linspace(.695, .705, 4), .725, .83, .935, ...linspace(.976, 1.002, 7)];
  const rows = stations.map(w => {
    const [s, , h] = lightBar(w), r = .0067, t = .00105;
    const p = (u, z) => [s + u, w, h + z];
    const lip = (x, sign) => {
      const face = sign * r, tip = x + t;
      return linspace(0, Math.PI / 2, 5).map(a => p(tip - t * (1 - Math.cos(a)), face + sign * t * Math.sin(a)));
    };
    const back = offset => linspace(Math.PI / 2, 1.5 * Math.PI, 18).map(a =>
      p(-.0018 + (r + offset) * Math.cos(a), (r + offset) * Math.sin(a)));
    const outer = [...lip(.0044, 1), ...back(t), ...lip(.0023, -1).reverse()];
    const inner = (x, sign) => lip(x, sign).map(([a, , b]) => [a, w, 2 * (h + sign * r) - b]);
    return [...outer, ...inner(.0023, -1).slice(1), ...back(-t).reverse(), ...inner(.0044, 1).reverse()];
  });
  loft(mesh, rows);
}

// Bridge over the hot-air channel. Its two feet sit on opposite slopes of
// the deck, with a generous inside root radius. Each carries the slat and
// curves up to a fixed tongue between the two rotating hinge cheeks.
const HINGE_W = .132, DECK_END = 2.232;
function addInnerPylon(mesh) {
  const deck = (s, w) => ghEvalAtSW(Math.min(s, DECK_END), w).h;
  const nose = 1.9652, foot = .1378;
  const crest = cubicPts([[nose, deck(nose, foot) + .0016], [1.980, .665], [2.004, .691], [2.039, .7237],
    [2.0704, .7393], [2.0988, .7448], [2.1272, .7472], [2.184, .7486], [2.266, .7498], [2.280, .7496],
    [2.288, .7480], [2.292, .7452], [2.295, .7390], [2.297, .7280], [2.301, .7207], [2.309, .7166],
    [2.321, .7134], [2.326, .7123], [2.329, .7113], [2.331, .7094], [2.332, .7070]]);
  const height = deck(DECK_END, foot) - .0006;
  // Round the heel over the trailing edge. The deck-side tangent
  // comes from the cover itself, before the lower chord rises steeply.
  const heel = 2.2295;
  const underside = cubicPts([[heel, deck(heel, foot) - .0006], [2.231, height + .0018], [2.233, height + .010],
    [2.235, .599], [2.240, .6085], [2.249, .6233], [2.263, .6403], [2.288, .6628],
    [2.318, .6860], [2.326, .6947], [2.330, .7003], [2.3315, .7030], [2.332, .7050]],
    (deck(heel, foot) - deck(heel - .0001, foot)) / .0001);
  const side = (s, sign) => {
    const head = clamp((s - nose + .0001) / .086, 0, 1);
    const plan = Math.sqrt(head * (2 - head)), neck = sstep5(2.226, 2.306, s);
    const bottom = s > heel ? underside.eval(s) : deck(s, foot) - .0006;
    const ground = (w) => bottom + (deck(s, w) - deck(s, foot)) * (1 - sstep5(DECK_END, 2.270, s));
    const h = crest.eval(s), rise = h - bottom;
    const width = plan * lerp(.0158, .0044, neck), upper = plan * lerp(.0074, .0044, neck);
    const c = lerp(foot, HINGE_W, neck), top = lerp(foot, HINGE_W, sstep5(nose, 2.055, s));
    const flare = (sign > 0 ? .0062 : .0195) * sstep5(nose, 2.154, s) * (1 - sstep5(DECK_END, 2.267, s));
    const rim = Math.min(.0014, rise * .10, width * .3), turn = .5 * Math.PI * sstep5(0, .003, flare);
    const r = Math.min(upper, rise * .26), centre = c + sign * (width + flare - rim);
    const roll = Math.min(.38, (sign > 0 ? .023 : .041) / rise);
    const base = [0, .54].map(t => {
      const w = lerp(c, centre, t);
      return [s, w, ground(w) - rim];
    });
    for (const a of linspace(0, Math.PI / 2 + turn, 5)) {
      const w = centre + sign * rim * Math.sin(a);
      base.push([s, w, ground(w) - rim * Math.cos(a)]);
    }
    const wall = [...linspace(0, 1, 6).slice(1).map(q => roll * q * q), ...linspace(roll, 1, 4).slice(1)].map(t => {
      const y = 1 - Math.min(1, t / roll), fillet = (flare - rim * (1 - Math.cos(turn))) * (1 - Math.sqrt(1 - y * y));
      const w = lerp(c, top, sstep5(0, 1, t)) + sign * (lerp(width, upper, sstep5(0, 1, t)) + fillet);
      return [s, w, lerp(ground(w) + rim * Math.sin(turn), h - r, t)];
    });
    const round = linspace(0, Math.PI / 2, 6).slice(1).map(a => [s, top + sign * upper * Math.cos(a), h - r * (1 - Math.sin(a))]);
    // Sweep the two shoulders forward from the rear edge. This gives the
    // shelf a rolled return into the deck rather than a square exposed end.
    const angle = .85 * sstep5(2.222, DECK_END, s) * (1 - sstep5(DECK_END, 2.279, s));
    const setback = .0034 * sstep5(2.204, DECK_END, s) * (1 - sstep5(2.240, 2.284, s));
    return [...base, ...wall, ...round].map(([x, w, z]) => {
      const cut = setback * ((w - c) / (width + flare)) ** 2 * (1 - sstep5(.002, .095, z - bottom));
      const off = angle ? clamp(z - ground(w), -rim, rim) * (1 - sstep5(.002, .045, z - ground(w))) : 0;
      return [x - cut - off * Math.sin(angle), w, z - off * (1 - Math.cos(angle))];
    });
  };
  const ss = [nose, ...linspace(nose, 2.225, 22).slice(1), heel, 2.2302, 2.231, DECK_END, 2.233, 2.234, 2.235,
    ...linspace(2.237, 2.283, 9), ...linspace(2.287, 2.310, 8), 2.314, 2.318, 2.322, 2.326, 2.329, 2.330, 2.331, 2.3315, 2.332];
  loft(mesh, ss.map(s => [...side(s, 1), ...side(s, -1).reverse().slice(1)]), { convex: true });
  for (const [s, sign, i] of [[2.206, -1, 7], [2.255, 1, 10]]) {
    const edge = side(s, sign), along = vSub(side(s + .001, sign)[i], side(s - .001, sign)[i]);
    const up = vSub(edge[i + 1], edge[i - 1]);
    const n = vScale(vNorm(vCross(up, along)), sign);
    fastener(mesh, edge[i], n, .0042);
  }
  addHinge(mesh);
  addMounts(mesh);
}

function addHinge(mesh) {
  const [, h, s] = REAR_WING_PIVOT;
  const centre = [s, HINGE_W, h], part = PKG.PART.REAR_FLAP;
  const pin = [[0, -.0098], [.0029, -.0098], [.0035, -.0092], [.0035, -.0083], [.0025, -.0083],
    [.0025, .0083], [.0035, .0083], [.0035, .0092], [.0029, .0098], [0, .0098]];
  emitRevolve(mesh, centre, 'w', pin.map(([r, a]) => ({ r, a, sharp: true })), 24,
    { zone: ZONE.METAL, mirror: true, closedProfile: false });

  // Each cheek has a real bore, concentric with the animation axis. The
  // shoulder flares upwards to enter the underside of the moving foil.
  for (const sign of [-1, 1]) {
    const w = HINGE_W + sign * .0065;
    const profile = [[.0027, -.0010], [.0030, -.0014], [.0051, -.0014], [.0056, -.0009], [.0056, .0009],
      [.0051, .0014], [.0030, .0014], [.0027, .0010], [.0027, -.0010]];
    const angles = linspace(0, 2 * Math.PI, 33);
    const rings = profile.map(([r, t]) => angles.map(a => {
      const rise = Math.max(0, Math.sin(a)) ** 2 * sstep5(.003, .0051, r);
      return [s + (r + .006 * rise) * Math.cos(a) + .002 * rise, w + t, h + r * Math.sin(a) + .028 * rise];
    }));
    emitCheek(mesh, rings, part);
  }
}

// Open through the pin bore. The radial split keeps separate normals
// on each side of the seam, with an independent return across its width.
function emitCheek(mesh, rings, part) {
  const start = mesh.vertexCount, first = mesh.i.length;
  const last = rings.length - 1, count = rings[0].length, mid = count >> 1;
  for (const [i, row] of rings.entries()) {
    const left = rings[Math.max(i - 1, 0)], right = rings[Math.min(i + 1, last)];
    for (const [k, point] of row.entries()) {
      const across = vSub(right[k], left[k]);
      const along = vSub(row[Math.min(k + 1, count - 1)], row[Math.max(k - 1, 0)]);
      const normal = vNorm(vCross(across, along));
      const id = mesh.v(point, normal, ZONE.TRIM, 1, i / last, k / (count - 1), part);
      if (i && k) mesh.quad(id - count - 1, id - 1, id, id - count);
    }
  }
  for (const [i, row] of rings.entries()) {
    const out = vNorm(vSub(row[0], row[mid]));
    const id = mesh.v(row[0], out, ZONE.TRIM, .7, 0, 0, part);
    mesh.v(row.at(-1), out, ZONE.TRIM, .7, 0, 0, part);
    if (i) mesh.quad(id - 2, id - 1, id + 1, id);
  }
  const middle = rings[last >> 1];
  mesh.orientOutward(start, first, vLerp(middle[mid], middle[0], .5));
  mesh.mirrorRange(start, first);
}

// Blister on the moving flap and fasteners on both elements. Sample the
// foil itself so that the plate follows local twist as well as camber.
function addMounts(mesh) {
  const part = PKG.PART.REAR_FLAP;
  const upper = (rows, shape, steps) => {
    const rail = rails(rows), curve = profile(shape, steps).slice(0, steps + 5);
    return (s, w) => {
      let t = w, p;
      for (let k = 0; k < 3; k++) {
        const { le, te, up } = rail.at(t);
        const at = i => vAdd(vLerp(le, te, curve[i][0]), vScale(up, curve[i][1]));
        let i = 0, j = curve.length - 1;
        while (j - i > 1) {
          const m = (i + j) >> 1;
          if (at(m)[0] > s) i = m; else j = m;
        }
        const a = at(i), b = at(j);
        p = vLerp(a, b, (s - a[0]) / (b[0] - a[0]));
        t += w - p[1];
      }
      return p[2];
    };
  };
  const aft = upper(AFT, AFT_SHAPE, 21), fore = upper(FORE, FORE_SHAPE, 16);
  const edge = (s, sign) => {
    const end = clamp((s - 2.353) / .006, 0, 1), b = .015 + .006 * Math.sqrt(1 - end * end);
    const point = (y, z) => [s, HINGE_W + y * sign, aft(s, HINGE_W + y * sign) + z];
    const ridge = .0050 * (1 - sstep5(2.322, 2.353, s));
    return [point(0, -.0012), point(b - .0007, -.0012), point(b, -.0005), point(b, .0005), point(b - .0005, .001),
      ...linspace(b - .002, 0, 8).map(y => point(y, .001 + ridge * (1 - sstep5(0, .008, y))))];
  };
  const ss = [...linspace(2.3215, 2.353, 11), ...linspace(0, Math.PI / 2, 6).slice(1).map(a => 2.353 + .006 * Math.sin(a))];
  // The ridge on each mounting pad makes the end section concave.
  // Close across its thickness from toe to toe, including the crest.
  const rows = ss.map(s => [...edge(s, 1), ...edge(s, -1).reverse().slice(1)]);
  loft(mesh, rows, { part, capStart: false, capEnd: false });
  const capV = mesh.vertexCount, capI = mesh.i.length;
  for (const end of [0, 1]) {
    const ring = end ? rows.at(-1) : rows[0];
    const half = (ring.length - 1) / 2;
    const ids = ring.slice(0, -1).map(p => mesh.v(p, [end ? 1 : -1, 0, 0], ZONE.CARBON, .9, 0, 0, part));
    for (const sign of [1, -1]) {
      const at = i => ids.at(i * sign);
      const centre = at(0), toe = at(1);
      mesh.quad(toe, at(2), at(3), at(4));
      for (let j = 4; j < half; j++) {
        if (j === half - 3) mesh.tri(toe, at(j), centre);
        mesh.tri(j < half - 3 ? toe : centre, at(j), at(j + 1));
      }
    }
  }
  mesh.mirrorRange(capV, capI);
  const bolt = (s, w, surface, raise, radius, part) => {
    const slope = [surface(s - .001, w) - surface(s + .001, w), surface(s, w - .001) - surface(s, w + .001), .002];
    fastener(mesh, [s, w, surface(s, w) + raise], vNorm(slope), radius, part);
  };
  for (const w of [.1195, .1445]) bolt(2.351, w, aft, .001, .0046, part);
  for (const s of [2.240, 2.283]) bolt(s, .1505, fore, 0, .0028, 0);
}

function fastener(mesh, p, n, radius, part = 0) {
  const t = vNorm(vCross([1, 0, 0], n)), u = vCross(n, t);
  const profile = [[0, -.0014], [1, -.0014], [1, .0004], [.86, .0009], [.4, .0009], [.35, .00035], [0, .00035]];
  emitRevolve(mesh, [0, 0, 0], 'h', profile.map(([r, a]) => ({ r: radius * r, a, sharp: true })), 16, {
    mirror: true, closedProfile: false, zone: ZONE.TRIM, part,
    squishFn(q, normal) {
      const local = ([a, b, c]) => vAdd(vScale(n, c), vAdd(vScale(t, a), vScale(u, b)));
      q.splice(0, 3, ...vAdd(p, local(q)));
      normal.splice(0, 3, ...local(normal));
    },
  });
}

// Outer support: a thin blade that springs from a leaf-shaped pad on the rear fender, carries the fixed foil and runs on over
// it as a low fin to the moving one. Plan of the pad and the fin from 005, the heights from 004, the pad's tip and the
// tail edge from 007 and 009.
const LEAF_IN = pchipPts([[2.0642, .7932], [2.0645, .7900], [2.0650, .7882], [2.0660, .7855], [2.0680, .7820], [2.0706, .7787], [2.0750, .7750], [2.0808, .7721], [2.0953, .7702], [2.1099, .7716], [2.1274, .7766],
  [2.1451, .7842], [2.1569, .7902], [2.1674, .7972], [2.1744, .8052], [2.1785, .8120], [2.1802, .8146]]);
const LEAF_OUT = pchipPts([[2.0642, .7936], [2.0648, .7960], [2.0655, .7978], [2.0668, .8002], [2.0690, .8039], [2.0722, .8082], [2.0808, .8170], [2.0953, .8250], [2.1129, .8297], [2.1305, .8315],
  [2.1450, .8304], [2.1540, .8283], [2.1650, .8248], [2.1730, .8205], [2.1780, .8168], [2.1802, .8146]]);
const FIN_LINE = cubicPts([[2.0635, .7900], [2.0942, .7952], [2.1114, .7990], [2.1265, .8023], [2.1436, .8060], [2.1608, .8099], [2.1835, .8152], [2.2201, .8243],
  [2.2619, .8345], [2.2940, .8432], [2.3290, .8520]]);
function addOuterSupport(mesh) {
  const skin = (s, w) => panelHeight('clam', s, w);
  const start = 2.0642, end = 2.1802;
  const seat = skin(end, FIN_LINE.eval(end)) - .00065;
  const crown = cubicPts([[start, skin(start, .7934) + .00105], [2.0740, skin(2.074, .7920) + .0020],
    [2.083, .6832], [2.091, .6827], [2.1030, .6854], [2.115, .6912], [2.1265, .7030], [2.1350, .7105],
    [2.1436, .7158], [2.1608, .7202], [2.1835, .7216], [2.2201, .7225], [2.2619, .7230],
    [2.2940, .7236], [2.3130, .7240], [2.3210, .7234]]);
  const lower = cubicPts([[end, seat], [2.1808, .62445], [2.1815, .6258], [2.1822, .6290], [2.1850, .6420], [2.1882, .6560],
    [2.1925, .6662], [2.2000, .6733], [2.2090, .6800], [2.2230, .6852], [2.2400, .6815], [2.2520, .6790],
    [2.2620, .6800], [2.2700, .6870], [2.2790, .7010], [2.2900, .7080], [2.3210, .7160]]);

  // A single section from the flange, through the concave fillet and up
  // around the crown. As the leaf runs out it becomes a lenticular blade
  // with an exposed lower edge, rising to the wing in one continuous arch.
  const side = (s, sign) => {
    const line = FIN_LINE.eval(s), top = crown.eval(s);
    const head = sstep5(2.075, 2.099, s);
    const radius = (.006 + .00235 * head) * (1 - .80 * sstep5(2.246, 2.317, s));
    const mix = sstep5(2.163, end, s);
    const out = LEAF_OUT.eval(Math.min(s, end)), inside = LEAF_IN.eval(Math.min(s, end));
    const mid = (out + inside) / 2, half = (out - inside) / 2;
    const base = s < end ? skin(s, mid) - .00065 : lower.eval(s);
    const fin = t => {
      const a = t * Math.PI, c = Math.cos(a);
      return [s, line + sign * radius * Math.sin(a) * (.96 - .33 * c), lerp(base, top, .5 - .5 * c)];
    };
    const rows = [], intervals = [2, 4, 5, 2, 5], portions = [0, .050, .118, .385, .750, 1];
    const batch = (i, point) => {
      for (let k = i ? 1 : 0; k <= intervals[i]; k++) {
        const q = k / intervals[i], t = lerp(portions[i], portions[i + 1], q);
        if (s >= end) rows.push(fin(t));
        else {
          const p = point(q);
          if (head < 1 && i > 1) {
            p[1] = lerp(lerp(from, mid, (t - portions[2]) / (1 - portions[2])), p[1], head);
            p[2] = lerp(onDeck(p[1]) + 2 * roll, p[2], head);
          }
          rows.push(vLerp(p, fin(t), mix));
        }
      }
    };
    const centre = lerp(mid, line, sstep5(start, 2.083, s));
    const rise = top - base, roll = .00105;
    const rim = Math.min(roll, .4 * half), cap = .0115 * Math.tanh(.37 * rise / .0115);
    const blade = Math.min(radius, .43 * half + mix * radius);
    const knee = base + 2 * roll + .030 * Math.tanh(.69 * (rise - cap - 2 * roll) / .030);
    const from = mid + sign * (half - rim), to = centre + sign * blade;
    const onDeck = w => skin(s, w) - .00065;
    batch(0, q => {
      const w = lerp(mid, from, q);
      return [s, w, onDeck(w)];
    });
    batch(1, q => {
      const a = Math.PI * q, w = from + sign * rim * Math.sin(a);
      return [s, w, onDeck(w) + roll * (1 - Math.cos(a))];
    });
    batch(2, q => {
      const a = Math.PI / 2 * q, w = lerp(from, to, Math.sin(a));
      return [s, w, lerp(onDeck(w) + 2 * roll, knee, 1 - Math.cos(a))];
    });
    batch(3, q => [s, to, lerp(knee, top - cap, q)]);
    batch(4, q => {
      const a = Math.PI / 2 * q;
      return [s, centre + sign * blade * Math.cos(a), top - cap * (1 - Math.sin(a))];
    });
    return rows;
  };
  const ss = [2.0644, 2.0647, 2.0654, 2.0666, 2.0682, ...linspace(2.070, 2.158, 17),
    ...linspace(2.161, 2.179, 7), end, 2.1805, 2.1808, 2.1811, 2.1815, 2.1822, 2.1827, 2.1835, 2.185, 2.1865, 2.1882, 2.190,
    ...linspace(2.1925, 2.321, 22)];
  loft(mesh, ss.map(s => [...side(s, -1), ...side(s, 1).reverse().slice(1)]), { convex: true });

  const inner = (s, h) => {
    const row = side(s, -1);
    const i = row.findIndex(p => p[2] > h), a = row[i - 1], b = row[i];
    return vLerp(a, b, (h - a[2]) / (b[2] - a[2]));
  };
  for (const [s, h] of [[2.1745, .6400], [2.2640, .6905]]) {
    const along = vSub(inner(s + .001, h), inner(s - .001, h)), up = vSub(inner(s, h + .001), inner(s, h - .001));
    fastener(mesh, inner(s, h), vNorm(vCross(along, up)), .0026);
  }
}

function addSupports(mesh) {
  addInnerPylon(mesh);
  addOuterSupport(mesh);
}

// The stay crosses the daylight gap from the fixed blade to the tail of the rear fender: a flat 25 mm blade, 5.5 mm thick
// (004, 005, 008, 009). On the fender it ends in a black plate let into the flank that wraps round the rim; a smaller plate
// backs it on the wing.
// A transverse stay ties the return to the rolled edge of the rear clam.
// Both pads follow their mounting face. The inner one folds around the
// fender hem while the outer one sits on the inside of the forward blade.
function addStay(mesh) {
  const H = .4730, fender = panelSurface('fenderR');
  const cut = panelFaces('fenderR').flatMap(({ outer }) => outer.filter(p => p[2] === 5))
    .map(([u, v]) => [fender.frame(u, v).p[2], u, v])
    .filter(([h]) => h > .42 && h < .52).sort((a, b) => a[0] - b[0]);
  const edgeU = pchipPts(cut.map(([h, u]) => [h, u])), edgeV = pchipPts(cut.map(([h, , v]) => [h, v]));
  const onFlank = (s, h) => {
    let u = edgeU.eval(h), v = edgeV.eval(h);
    for (let k = 0; k < 3; k++) {
      const { p, su, sv } = fender.frame(u, v);
      const ds = s - p[0], dh = h - p[2], det = su[0] * sv[2] - su[2] * sv[0];
      u += (ds * sv[2] - dh * sv[0]) / det;
      v += (dh * su[0] - ds * su[2]) / det;
    }
    return [s, fender.frame(u, v).p[1], h];
  };
  const rail = rails(FORE), section = profile(FORE_SHAPE, 40).filter(([x, y]) => y < 0 && x > .018 && x < .94);
  const bladeWidth = h => {
    const points = section.map(([x, y]) => {
      let t = rail.d[FORE.findIndex(r => r[2] < H)], p;
      for (let i = 0; i < 3; i++) {
        const { le, te, up } = rail.at(t);
        p = vAdd(vLerp(le, te, x), vScale(up, .80 * y));
        t += p[2] - h;
      }
      return [p[0], p[1]];
    });
    const width = cubicPts(points);
    return s => width.eval(s);
  };

  const pad = side => {
    const inner = side === 1;
    const rows = linspace(-Math.PI / 2, Math.PI / 2, 15).map(a => {
      const y = Math.sin(a), z = .0162 * y, h = H + z;
      const width = inner ? s => onFlank(s, h)[1] : bladeWidth(h);
      const c = inner ? .0086 : .005;
      const corner = c - Math.sqrt(Math.max(0, c * c - Math.max(0, Math.abs(z) - (.0162 - c)) ** 2));
      const front = inner ? 2.0826 + corner : 2.1115 + .20 * z + corner;
      const trailing = inner ? fender.frame(edgeU.eval(h), edgeV.eval(h)).p[0] : 2.1388 + .20 * z - corner;
      const crown = (inner ? .0014 : .0017) - .00055 * y ** 12;
      const at = (s, lift) => [s, width(s) + side * lift, h];
      const segment = (s, r, sign, q) => {
        const angle = Math.PI * q / 2;
        return at(s + sign * r * Math.cos(angle), crown - r * (1 - Math.sin(angle)));
      };
      const r = inner ? .00335 : .00135;
      const edge = sign => [
        ...linspace(0, 1, 5).map(q => segment(trailing, r, 1, q * sign)),
        ...linspace(0, 1, 7).slice(1, -1).map(t => {
          const w = lerp(r, .00135, sstep5(.04, .68, t));
          return at(lerp(trailing, front, t), crown - w * (1 - sign));
        }),
        ...linspace(1, 0, 5).map(q => segment(front, .00135, -1, q * sign)),
      ];
      return [...edge(1), ...edge(-1).reverse().slice(1)];
    });
    loft(mesh, rows, { zone: ZONE.TRIM });
  };
  pad(1);
  pad(-1);

  const width = bladeWidth(H);
  const rows = linspace(0, 1, 12).map(q => {
    const flare = 1 + .24 * (2 * q - 1) ** 8;
    return linspace(0, 2 * Math.PI, 25).map(a => {
      const x = .5 - .5 * Math.cos(a), h = H + .00285 * flare * Math.sin(a);
      const s = lerp(2.0935, 2.1163, x), t = lerp(2.1122, 2.1378, x);
      return [lerp(s, t, q), lerp(onFlank(s, h)[1], width(t), q), h];
    });
  });
  loft(mesh, rows, { convex: true });
}

function addTailWing(mesh) {
  addFoils(mesh);
  addBeam(mesh);
  addSupports(mesh);
  addStay(mesh);
}

export { loft, addTailWing, lightBar, REAR_WING_PIVOT };
