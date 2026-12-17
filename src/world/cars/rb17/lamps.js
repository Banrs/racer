// The headlamp of the RB17 (photos 001, 002, 010 and 012): a pod of six projectors on the fender's face and the daylight
// bar that runs from it along the brow, in one black housing under one clear cover. Everything is laid out in plan on the
// skin of the bonnet panel, which carries on across the opening, and sunk square to it.
import { clamp, lerp, sstep5, pchipPts, vAdd, vSub, vScale, vDot, vCross, vLen, vNorm, vLerp, chordLengths } from './cad.js';
import { panelSampler } from './body.js';
import { emitSkin } from './panels.js';
import { ZONE } from '../../carslot.js';

// Edge of the paint, traced in the four photographs and laid on the skin: out along the brow side from the strip's tip,
// round the head of the pod, back along the fender side. [s, w]
const OUTLINE = [
  [-2.5450, 0.2152], [-2.5394, 0.2195], [-2.5327, 0.2254], [-2.5252, 0.2320], [-2.5187, 0.2382], [-2.5136, 0.2444],
  [-2.5093, 0.2511], [-2.5056, 0.2582], [-2.5014, 0.2672], [-2.4965, 0.2793], [-2.4909, 0.2942], [-2.4857, 0.3093],
  [-2.4799, 0.3253], [-2.4706, 0.3496], [-2.4595, 0.3774], [-2.4481, 0.4052], [-2.4363, 0.4327], [-2.4243, 0.4602],
  [-2.4121, 0.4876], [-2.3996, 0.5149], [-2.3869, 0.5421], [-2.3740, 0.5692], [-2.3608, 0.5961], [-2.3474, 0.6230],
  [-2.3336, 0.6496], [-2.3196, 0.6761], [-2.3050, 0.7023], [-2.2896, 0.7281], [-2.2777, 0.7465], [-2.2683, 0.7594],
  [-2.2563, 0.7751], [-2.2461, 0.7873], [-2.2364, 0.7973], [-2.2274, 0.8053], [-2.2187, 0.8119], [-2.2087, 0.8184],
  [-2.1982, 0.8241], [-2.1864, 0.8296], [-2.1717, 0.8359], [-2.1497, 0.8453], [-2.1293, 0.8535], [-2.1086, 0.8610],
  [-2.0803, 0.8710], [-2.0521, 0.8812], [-2.0400, 0.8859], [-2.0328, 0.8893], [-2.0270, 0.8931], [-2.0226, 0.8971],
  [-2.0180, 0.9024], [-2.0139, 0.9080], [-2.0106, 0.9131], [-2.0076, 0.9182], [-2.0059, 0.9218], [-2.0049, 0.9245],
  [-2.0043, 0.9282], [-2.0045, 0.9309], [-2.0055, 0.9332], [-2.0072, 0.9350], [-2.0095, 0.9363], [-2.0122, 0.9370],
  [-2.0151, 0.9371], [-2.0190, 0.9369], [-2.0230, 0.9364], [-2.0269, 0.9358], [-2.0328, 0.9348], [-2.0417, 0.9331],
  [-2.0583, 0.9296], [-2.0787, 0.9247], [-2.1048, 0.9177], [-2.1278, 0.9108], [-2.1456, 0.9043], [-2.1603, 0.8980],
  [-2.1746, 0.8909], [-2.1867, 0.8838], [-2.1982, 0.8759], [-2.2092, 0.8673], [-2.2203, 0.8573], [-2.2318, 0.8462],
  [-2.2480, 0.8300], [-2.2611, 0.8164], [-2.2714, 0.8042], [-2.2824, 0.7900], [-2.2946, 0.7729], [-2.3085, 0.7521],
  [-2.3233, 0.7284], [-2.3380, 0.7034], [-2.3526, 0.6772], [-2.3666, 0.6507], [-2.3804, 0.6240], [-2.3938, 0.5972],
  [-2.4069, 0.5702], [-2.4198, 0.5431], [-2.4325, 0.5159], [-2.4450, 0.4886], [-2.4572, 0.4612], [-2.4692, 0.4338],
  [-2.4810, 0.4061], [-2.4924, 0.3784], [-2.5034, 0.3505], [-2.5142, 0.3225], [-2.5247, 0.2944], [-2.5354, 0.2664],
  [-2.5396, 0.2541], [-2.5429, 0.2437], [-2.5460, 0.2352], [-2.5482, 0.2286], [-2.5496, 0.2240], [-2.5501, 0.2197],
  [-2.5497, 0.2171], [-2.5496, 0.2167],
];

// Use the shared plan solver with a finer seed grid on the nose. Lens
// and projector edges both measure depth along the same bonnet normal.
const sample = panelSampler('bonnet', {
  nu: 160, nv: 90, tolerance: 1e-8,
  include: ({ p, n }) => n[2] > .1 && p[0] < -1.9 && p[1] > .1,
});
// ---- Loops in plan --------------------------------------------------------------------------------------------------
function catmull(pts, closed, step) {
  const n = pts.length, at = (i) => pts[closed ? (i + n) % n : clamp(i, 0, n - 1)], out = [];
  for (let i = 0; i < (closed ? n : n - 1); i++) {
    const [a, b, c, d] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
    const k = Math.max(1, Math.round(Math.hypot(c[0] - b[0], c[1] - b[1]) / step));
    for (let j = 0; j < k; j++) {
      const t = j / k;
      out.push([0, 1].map(x => 0.5 * (2 * b[x] + (c[x] - a[x]) * t + (2 * a[x] - 5 * b[x] + 4 * c[x] - d[x]) * t * t
        + (3 * b[x] - a[x] - 3 * c[x] + d[x]) * t ** 3)));
    }
  }
  if (!closed) out.push(pts[n - 1].slice(0, 2));
  return out;
}
const EDGE = catmull(OUTLINE, true, 0.0022);
// 1 on the brow side of the outline, 0 on the fender side, changing over round the head and the tip
const BROW = EDGE.map((_, i) => {
  const a = EDGE[(i + EDGE.length - 4) % EDGE.length], b = EDGE[(i + 4) % EDGE.length];
  return sstep5(-0.4, 0.4, (b[1] - a[1]) / Math.hypot(b[0] - a[0], b[1] - a[1]));
});
function segmentDistance(p, a, b) {
  const ab = vSub(b, a), t = clamp(vDot(vSub(p, a), ab) / vDot(ab, ab), 0, 1);
  return vLen(vSub(p, vAdd(a, vScale(ab, t))));
}
// The outline moved inward along the skin by brow (brow side) and fender (fender side); negative moves it outward.
function inset(edge, brow, fender = brow) {
  const n = EDGE.length, want = BROW.map(k => lerp(fender, brow, k)), out = [];
  for (let i = 0; i < n; i++) {
    const { p, n: nrm } = edge[i];
    const t = vNorm(vSub(edge[(i + 2) % n].p, edge[(i + n - 2) % n].p));
    const q = vAdd(p, vScale(vNorm(vCross(nrm, t)), want[i]));
    let keep = true;
    for (let j = 0; j < n && keep; j++) {
      if (Math.abs(q[1] - edge[j].p[1]) > 0.03) continue;
      keep = segmentDistance(q, edge[j].p, edge[(j + 1) % n].p) > 0.96 * Math.abs(want[j]) - 1e-5;
    }
    if (keep) out.push([q[0], q[1]]);
  }
  return out;
}
// Even spacing by the chord error an outline can afford.
function thin(loop, tol = 6e-5, longest = 0.012, closed = true) {
  const n = loop.length, out = [loop[0]];
  for (let i = 0; i < n - 1;) {
    let j = i + 1;
    for (; j + 1 < n; j++) {
      const a = loop[i], b = loop[j + 1], L = Math.hypot(b[0] - a[0], b[1] - a[1]);
      if (L > longest) break;
      let worst = 0;
      for (let k = i + 1; k <= j; k++) worst = Math.max(worst, Math.abs((b[0] - a[0]) * (loop[k][1] - a[1]) - (b[1] - a[1]) * (loop[k][0] - a[0])) / Math.max(L, 1e-9));
      if (worst > tol) break;
    }
    out.push(loop[j]);
    i = j;
  }
  if (closed && Math.hypot(out[0][0] - out.at(-1)[0], out[0][1] - out.at(-1)[1]) < 1e-4) out.pop();
  return out;
}
const tagged = (loop, tag = 0) => loop.map(([s, w]) => [s, w, tag]);
// Chaikin rounding of a hand-set polygon
function rounded(loop, passes = 3) {
  let p = loop;
  for (let k = 0; k < passes; k++) p = p.flatMap((a, i) => { const b = p[(i + 1) % p.length]; return [[lerp(a[0], b[0], 0.25), lerp(a[1], b[1], 0.25)], [lerp(a[0], b[0], 0.75), lerp(a[1], b[1], 0.75)]]; });
  return p;
}

// ---- Levels below the skin ------------------------------------------------------------------------------------------
const COVER_TOP = 0.00055, COVER_BOTTOM = 0.00235, LAND = 0.0062, GAP_BROW = 0.0038, GAP_FENDER = 0.0032;

const softMin = (a, b, r) => { const h = clamp(0.5 + 0.5 * (b - a) / r, 0, 1); return lerp(b, a, h) - r * h * (1 - h); };

// The projectors stand on a floor that dives away toward the last one; the wall below them climbs to the daylight bar.
// The outboard land blends down to the recess over the narrow fillet that follows RIDGE.
const ROW_A = [-2.0318, 0.9121], ROW_B = [-2.1771, 0.8584], ROW_L = Math.hypot(ROW_B[0] - ROW_A[0], ROW_B[1] - ROW_A[1]);
const floorAlong = pchipPts([[-0.2, 0.0075], [0, 0.0088], [0.2, 0.0096], [0.4, 0.0112], [0.6, 0.0138], [0.8, 0.0164], [1, 0.0188], [1.11, 0.0190], [1.26, 0.0108], [1.5, 0.0096], [1.95, 0.0096]]);
const rowCoords = (s, w) => {
  const ds = s - ROW_A[0], dw = w - ROW_A[1], es = (ROW_B[0] - ROW_A[0]) / ROW_L, ew = (ROW_B[1] - ROW_A[1]) / ROW_L;
  return [(ds * es + dw * ew) / ROW_L, -ds * ew + dw * es]; // along, inboard
};
const floorDepth = (s, w) => {
  const [q, a] = rowCoords(s, w);
  return floorAlong.eval(clamp(q, -0.2, 1.95)) + clamp(a, -0.02, 0.02) * 0.10 * (1 - sstep5(1.12, 1.35, q));
};
const RIDGE = pchipPts([[-1.9950, 0.9370], [-2.0180, 0.9303], [-2.0300, 0.9268], [-2.0458, 0.9224], [-2.0702, 0.9148], [-2.0997, 0.9045], [-2.1311, 0.8938],
  [-2.1606, 0.8842], [-2.1850, 0.8765], [-2.2050, 0.8668], [-2.2230, 0.8540], [-2.2430, 0.8410], [-2.2600, 0.8310]].reverse());
// The reflector, light guide and lens share the same sampled skin for one build.
function lampSkin() {
  const frames = new Map();
  function skin(s, w) {
    const key = `${Math.round(s * 1e7)},${Math.round(w * 1e7)}`;
    let frame = frames.get(key);
    if (!frame) {
      const { p, n } = sample(s, w);
      frame = { p, n: vNorm(n[2] < 0 ? vScale(n, -1) : n) };
      frames.set(key, frame);
    }
    return frame;
  }
  const sunk = (s, w, depth) => { const f = skin(s, w); return vAdd(f.p, vScale(f.n, -depth)); };

  // A sheet at a depth below the skin; normals follow the depth.
  function sheet(depthAt, e = 5e-4) {
    const at = (s, w) => sunk(s, w, depthAt(s, w));
    return {
      frame(s, w) {
        const p = at(s, w), a = vSub(at(s + e, w), at(s - e, w)), b = vSub(at(s, w + e), at(s, w - e));
        return { p, n: vNorm(vCross(a, b)) };
      },
    };
  }
  const edge = EDGE.map(([s, w]) => skin(s, w));

  // Only the brow bounds the depth of the trough.
  const distances = new Map();
  function toBrow(s, w) {
    const key = `${Math.round(s * 1e6)},${Math.round(w * 1e6)}`;
    const cached = distances.get(key);
    if (cached !== undefined) return cached;
    const p = skin(s, w).p;
    let d = .06;
    for (let i = 0; i < edge.length; i++) {
      const a = edge[i].p;
      if (BROW[i] <= .5 || Math.abs(p[1] - a[1]) > d + .003) continue;
      d = Math.min(d, segmentDistance(p, a, edge[(i + 1) % edge.length].p));
    }
    distances.set(key, d);
    return d;
  }
  function basinDepth(s, w) {
    const h = softMin(floorDepth(s, w), LAND + 1.7 * Math.max(0, toBrow(s, w) - .002), .002);
    const lip = RIDGE.eval(clamp(s, -2.260, -1.995));
    const plate = sstep5(lip - .0005, lip + .005, w) * sstep5(-2.25, -2.20, s);
    return lerp(h, LAND, plate);
  }
  return { edge, skin, sunk, sheet, basinDepth };
}

// ---- Projectors -----------------------------------------------------------------------------------------------------
// Optical centres include the increasing setback behind the chrome at the shallow end.
const CORES = [[-2.0069, 0.9105, 0.5629], [-2.0349, 0.9007, 0.5447], [-2.0637, 0.8904, 0.5268], [-2.0900, 0.8793, 0.5076], [-2.1182, 0.8685, 0.4890], [-2.1442, 0.8575, 0.4702]];
const CORE_T = [0.00155, 0.00695, 0], CORE_B = [0.0007, 0, 0.00665], CORE_N = vNorm(vCross(CORE_B, CORE_T)); // half width, half height, facing
// Mouth of a projector as seen from the front: outboard and up from its core, in millimetres (001).
const MOUTH = [[-17.1, -6.9], [-16.3, -9.5], [-14.2, -10.6], [-8.7, -11.0], [1.2, -11.2], [8.1, -11.1], [11.6, -9.5], [14.0, -5.7], [16.3, -1.0], [18.2, 5.0], [18.9, 7.1], [17.6, 8.2],
  [9.1, 8.8], [0, 9.4], [-8.7, 9.2], [-11.5, 7.8], [-14.2, 3.5], [-16.1, -2.0]];
// Point of the trench floor with this w and h, in skin coordinates.
function onFloor(sunk, w, h, start) {
  let [s, y] = start;
  for (let k = 0; k < 14; k++) {
    const f = (a, b) => { const p = sunk(a, b, floorDepth(a, b)); return [p[1] - w, p[2] - h]; };
    const r = f(s, y), e = 1e-4, a = f(s + e, y), b = f(s, y + e);
    const j = [(a[0] - r[0]) / e, (b[0] - r[0]) / e, (a[1] - r[1]) / e, (b[1] - r[1]) / e], det = j[0] * j[3] - j[1] * j[2];
    const d0 = (r[0] * j[3] - j[1] * r[1]) / det, d1 = (j[0] * r[1] - r[0] * j[2]) / det;
    s -= clamp(d0, -0.02, 0.02);
    y -= clamp(d1, -0.02, 0.02);
    if (Math.abs(d0) + Math.abs(d1) < 1e-7) break;
  }
  return [s, y];
}
const RAYS = 36;
// A closed star-shaped polygon re-sampled at RAYS equal angles.
function byAngle(poly) {
  return Array.from({ length: RAYS }, (_, k) => {
    const a = k / RAYS * 2 * Math.PI, c = Math.cos(a), s = Math.sin(a);
    for (let i = 0; i < poly.length; i++) {
      const p = poly[i], q = poly[(i + 1) % poly.length], d = [q[0] - p[0], q[1] - p[1]];
      const det = c * d[1] - s * d[0];
      if (Math.abs(det) < 1e-12) continue;
      const r = (p[0] * d[1] - p[1] * d[0]) / det, t = (p[0] * s - p[1] * c) / det;
      if (r > 0 && t >= -1e-9 && t < 1 + 1e-9) return [r * c, r * s];
    }
    return [0, 0];
  });
}
const MOUTH_RING = byAngle(catmull(MOUTH, true, 0.8));
// The lit face: a square with rounded corners and barrelled sides, in half widths.
const CORE_RING = byAngle(rounded([[-0.94, -0.98], [-0.5, -1], [0.5, -1], [0.94, -0.98], [1, -0.5], [1.02, 0], [1, 0.5], [0.94, 1.12], [0.5, 1.14], [-0.5, 1.14], [-0.94, 1.12], [-1, 0.5], [-1.02, 0], [-1, -0.5]], 2).map(([x, y]) => [x * 7.8, y * 7.8])).map(([x, y]) => [x / 7.8, y / 7.8]);
function projectorRings(sunk) {
  return CORES.map((c, i) => {
    const start = [lerp(ROW_A[0], ROW_B[0], i / 5), lerp(ROW_A[1], ROW_B[1], i / 5)];
    const cut = i === 0 ? ([x, y]) => [x, y + 2.4 * sstep5(2, 9, y) * Math.max(0, 1 - (x / 16) ** 2)] : (p) => p;
    return MOUTH_RING.map(cut).map(([x, y]) => onFloor(sunk, c[1] + x * 0.903e-3, c[2] + y * 0.856e-3, start));
  });
}
// Closed rows of vertices; normals are averaged along both directions and all turned to the side `toward` faces.
function emitRows(mesh, rows, toward, zoneAt, ao) {
  const m = rows[0].length;
  let facing = 0;
  const pts = rows.map((row, r) => row.map((p, k) => {
    const up = vSub(rows[Math.min(r + 1, rows.length - 1)][k], rows[Math.max(r - 1, 0)][k]);
    const n = vNorm(vCross(vSub(row[(k + 1) % m], row[(k + m - 1) % m]), up));
    facing += vDot(n, vNorm(toward(p)));
    return { p, n };
  }));
  const ids = pts.map((row, r) => row.map(({ p, n }) => {
    const out = facing < 0 ? vScale(n, -1) : n;
    return [zoneAt(Math.max(r - 1, 0)), zoneAt(Math.min(r, rows.length - 2))].map((z, i, both) => (i && z === both[0] ? null : mesh.v(p, out, z, ao)));
  }));
  for (let r = 0; r + 1 < rows.length; r++) for (let k = 0; k < m; k++) {
    const j = (k + 1) % m, lo = (i) => ids[r][i][1] ?? ids[r][i][0], hi = (i) => ids[r + 1][i][0];
    mesh.quad(lo(k), lo(j), hi(j), hi(k));
  }
}
// Every cut in the carrier retains the interpolated edge points created by the
// panel tessellator. Map these back to fractional steps around the design polygon,
// so that the reflector and light guide share the actual edge of their recesses.
function edgeSteps(mesh, pts, loop) {
  return pts.map(({ id, n, p }) => {
    const u = mesh.uv[2 * id], v = mesh.uv[2 * id + 1];
    let step = 0, best = Infinity;
    for (let i = 0; i < loop.length; i++) {
      const a = loop[i], b = loop[(i + 1) % loop.length];
      const x = b[0] - a[0], y = b[1] - a[1], dx = u - a[0], dy = v - a[1];
      const t = clamp((x * dx + y * dy) / (x * x + y * y), 0, 1);
      const d = (dx - t * x) ** 2 + (dy - t * y) ** 2;
      if (d < best) { best = d; step = (i + t) % loop.length; }
    }
    return { step, p, n, id };
  }).sort((a, b) => a.step - b.step);
}

function emitProjector(mesh, sunk, c, ring, edge) {
  const rim = edgeSteps(mesh, edge, ring);
  const m = rim.length;
  const mid = vScale(ring.reduce((a, [s, w]) => vAdd(a, sunk(s, w, floorDepth(s, w))), [0, 0, 0]), 1 / RAYS);
  const profile = rim.map(({ step }) => {
    const j = Math.floor(step), a = CORE_RING[j], b = CORE_RING[(j + 1) % RAYS];
    return [lerp(a[0], b[0], step - j), lerp(a[1], b[1], step - j)];
  });
  const core = (x, y, z) => vAdd(vAdd(c, vAdd(vScale(CORE_T, x), vScale(CORE_B, y))), vScale(CORE_N, z));
  const led = (k, z) => profile.map(([x, y]) => core(x * k, y * k, z));
  // Round satin lip, narrow black land, chrome funnel and the black seat of the convex optic.
  const lower = (offset, depth) => rim.map(({ p, n }) => vAdd(vAdd(p, vScale(vNorm(vSub(mid, p)), offset)), vScale(n, -depth)));
  const lip = lower(.00103, .00022);
  emitRows(mesh, [rim.map(f => f.p), lower(.00024, -.00034), lower(.00068, -.00043), lower(.00094, -.00025), lip],
    () => rim[0].n, r => r === 0 ? ZONE.TRIM : ZONE.MACHINED, .96);
  const seat = led(1.133, -.0007);
  // The reflector opens out towards the mouth. Recess the upper
  // lip slightly so there is a dark break between adjacent buckets.
  const bowl = [0, .12, .28, .52, .74, .90, 1].map(t => lip.map((p, i) => {
    const axis = vLerp(mid, c, t);
    const q = vLerp(p, seat[i], t);
    return vAdd(q, vScale(vNorm(vSub(q, axis)), .00087 * t * (1 - t) * 4));
  }));
  emitRows(mesh, bowl, p => vSub(vLerp(mid, c, .5), p), r => r === 0 ? ZONE.METAL : r === 1 || r === 5 ? ZONE.MACHINED : ZONE.CHROME, .86);
  const back = led(1, -.00074);
  emitRows(mesh, [seat, back], () => CORE_N, () => ZONE.TRIM, .32);
  const rings = [back, led(.985, .00051), led(.86, .00135), led(.55, .00195)];
  emitRows(mesh, rings, () => CORE_N, () => ZONE.HEADLIGHT, 1);
  const top = mesh.v(core(0, 0, .00218), CORE_N, ZONE.HEADLIGHT), last = rings[3].map(p => mesh.v(p, CORE_N, ZONE.HEADLIGHT));
  for (let k = 0; k < m; k++) mesh.tri(top, last[k], last[(k + 1) % m]);
}

// Sweep the light guide and its reflector across the lower half of the housing.
// Each row is laid out in the tangent plane of the cover, then sunk along the local normal.
const guideSection = [
  // across from the outer edge, depth below the skin (mm), following material
  [5.15, 9.8, ZONE.TRIM], [5.57, 6.1, ZONE.TRIM], [6.1, 4.9, ZONE.METAL],
  [7.4, 4.6, ZONE.MACHINED], [9.4, 4.9, ZONE.MACHINED], [10.5, 5.45, ZONE.MACHINED],
  [10.8, 4.55, ZONE.HEADLIGHT], [11.7, 3.98, ZONE.HEADLIGHT], [13, 3.72, ZONE.HEADLIGHT],
  [14.2, 3.65, ZONE.HEADLIGHT], [15.6, 3.8, ZONE.HEADLIGHT], [16.8, 4.23, ZONE.HEADLIGHT],
  [17.4, 5, ZONE.MACHINED], [17.6, 5.7, ZONE.MACHINED], [19.4, 6.9, ZONE.MACHINED],
  [21.6, 7.05, ZONE.MACHINED], [24.4, 7.4, ZONE.MACHINED], [26.5, 8.1, ZONE.METAL],
  [27.6, 8.8, ZONE.METAL], [27.95, 9.5, ZONE.TRIM],
];

function guideLayout({ edge, skin, basinDepth }) {
  const rows = [];
  for (let i = 0; i < EDGE.length; i++) {
    const w = EDGE[i][1];
    if (BROW[i] > .02 || w < .231 || w > .857) continue;
    if (w > .285 && w < .795 && i % 3 !== 0) continue;
    const { p, n } = edge[i], along = vNorm(vSub(edge[i + 2].p, edge[i - 2].p));
    const across = vNorm(vCross(n, along));
    const tip = sstep5(.224, .265, w), elbow = clamp((w - .748) / .118, 0, 1);
    const end = sstep5(.802, .869, w);
    const mid = 10.8 + 5.05 * tip + 9.2 * elbow * elbow;
    const scale = (.13 + .87 * tip) * (1 - .55 * end);
    rows.push(guideSection.map(([d, depth]) => {
      const bow = (1 - ((d - 16.65) / 11.3) ** 2) * (.0005 * sstep5(.267, .230, w) - .0022 * sstep5(.821, .857, w));
      const q = vAdd(vAdd(p, vScale(across, .001 * (mid + (d - 14.1) * scale))), vScale(along, bow));
      return { uv: [q[0], q[1]], depth: .001 * (depth + .35 * end) };
    }));
  }
  // Form a rounded end to the light guide on the reflector. Measure the
  // run on its centreline so a change in station count cannot change the bend.
  const arc = chordLengths(rows.map(r => skin(...r[9].uv).p));
  for (const [i, row] of rows.entries()) {
    const d = Math.min(arc[i], arc.at(-1) - arc[i]);
    // Carry the machined bezel and the light guide down together. The
    // inboard tip gets correspondingly shallower as the lens narrows.
    const height = sstep5(0, .007, d) * lerp(.27, 1, sstep5(.228, .265, row[9].uv[1]));
    if (height < 1) for (const q of row) q.depth = lerp(basinDepth(...q.uv), q.depth, height);
  }
  const last = rows.at(-1), boundary = [
    ...rows.map(r => r[0]), ...last.slice(1), ...rows.slice(0, -1).reverse().map(r => r.at(-1)), ...rows[0].slice(1, -1).reverse(),
  ];
  boundary.forEach((p, i) => { p.step = i; });
  return { rows, outline: boundary.map(p => p.uv) };
}

function emitDaylightBar(mesh, sunk, { rows, outline }, edge) {
  const end = rows.length - 1, across = guideSection.length - 1;
  const split = new Map(), vertices = [];
  for (const p of edgeSteps(mesh, edge, outline)) {
    const i = Math.floor(p.step);
    if (Math.abs(p.step - Math.round(p.step)) < 1e-6) vertices[Math.round(p.step) % outline.length] = p;
    else {
      if (!split.has(i)) split.set(i, []);
      split.get(i).push(p.id);
    }
  }
  for (const row of rows) for (const q of row) {
    if (q.step !== undefined) {
      q.p = vertices[q.step].p;
      continue;
    }
    const [s, w] = q.uv;
    q.p = sunk(s, w, q.depth);
  }
  rows.forEach((r, i) => r.forEach((q, k) => {
    const a = vSub(rows[Math.min(i + 1, end)][k].p, rows[Math.max(i - 1, 0)][k].p);
    const b = vSub(r[Math.min(k + 1, across)].p, r[Math.max(k - 1, 0)].p);
    q.n = vNorm(vCross(a, b));
    const z = guideSection[k][2], prev = guideSection[Math.max(0, k - 1)][2];
    if (i > 0 && i < end) {
      if (k !== across) q.out = mesh.v(q.p, q.n, z);
      if (k !== 0) q.in = prev === z && k !== across ? q.out : mesh.v(q.p, q.n, prev);
    }
    // The downturned end is held by the ferrule. Only the diffuser above it lights up.
    if (i <= 1 || i >= end - 1) q.return = mesh.v(q.p, q.n, ZONE.METAL);
  }));
  for (let i = 1; i <= end; i++) for (let k = 1; k <= across; k++) {
    const corners = [rows[i - 1][k - 1], rows[i][k - 1], rows[i][k], rows[i - 1][k]];
    const ids = i === 1 || i === end ? corners.map(p => p.return) : [corners[0].out, corners[1].out, corners[2].in, corners[3].in];
    if (i !== 1 && i !== end && k !== 1 && k !== across) {
      mesh.quad(...ids);
      continue;
    }
    // The bounding sheet may have inserted extra vertices along a perimeter cell.
    const poly = [];
    corners.forEach((q, j) => {
      poly.push(ids[j]);
      if (q.step !== undefined && corners[(j + 1) % 4].step === (q.step + 1) % outline.length) poly.push(...(split.get(q.step) ?? []));
    });
    if (poly.length === 4) mesh.quad(...poly);
    else {
      const mean = key => vScale(corners.reduce((a, p) => vAdd(a, p[key]), [0, 0, 0]), .25);
      const centre = mesh.v(mean('p'), mean('n'), i === 1 || i === end ? ZONE.METAL : guideSection[k - 1][2]);
      for (let j = 0; j < poly.length; j++) mesh.tri(centre, poly[j], poly[(j + 1) % poly.length]);
    }
  }
}

function addProjectors(mesh, surface) {
  const { edge, sunk, sheet, basinDepth } = surface;
  const rings = projectorRings(sunk);
  const v0 = mesh.vertexCount, i0 = mesh.i.length, guide = guideLayout(surface);
  const holes = [...rings, guide.outline];
  const chains = emitSkin(mesh, sheet(basinDepth), {
    outer: tagged(thin(inset(edge, -.0025))),
    holes: holes.map((r, i) => tagged(r, i + 1)),
  }, { zone: ZONE.TRIM, ao: .72, pitch: .0041 });
  for (const { pts } of chains) {
    const j = pts.find(p => p.tag > 0)?.tag;
    if (j === holes.length) emitDaylightBar(mesh, sunk, guide, pts);
    else if (j) emitProjector(mesh, sunk, CORES[j - 1], rings[j - 1], pts);
  }
  mesh.mirrorRange(v0, i0);
}

function addLampCovers(mesh, { edge, sheet, skin }) {
  const v0 = mesh.vertexCount, i0 = mesh.i.length;
  // Make both sides from one tessellation. The half-round periphery shares its
  // top and bottom rings with the faces, including the sloping tip of the lamp.
  const radius = (COVER_BOTTOM - COVER_TOP) / 2;
  const face = thin(inset(edge, GAP_BROW + radius, GAP_FENDER + radius), 4e-5, .010);
  const edges = emitSkin(mesh, sheet(() => COVER_TOP), { outer: tagged(face), holes: [] }, { zone: ZONE.LENS, pitch: .0125 });
  const count = mesh.vertexCount - v0, end = mesh.i.length;
  for (let i = v0; i < v0 + count; i++) {
    const s = mesh.uv[2 * i], w = mesh.uv[2 * i + 1], f = skin(s, w);
    mesh.v(vAdd(f.p, vScale(f.n, -COVER_BOTTOM)), vScale(f.n, -1), ZONE.LENS, 1, s, w);
  }
  for (let i = i0; i < end; i += 3) mesh.tri(mesh.i[i] + count, mesh.i[i + 2] + count, mesh.i[i + 1] + count);
  for (const { pts } of edges) {
    const m = pts.length;
    const rings = pts.map(({ id, n, p }, i) => {
      const a = vNorm(vSub(p, pts[(i + m - 1) % m].p)), b = vNorm(vSub(pts[(i + 1) % m].p, p));
      const out = vNorm(vCross(vAdd(a, b), n));
      const row = [id];
      for (let k = 1; k < 6; k++) {
        const angle = Math.PI * k / 6;
        const normal = vAdd(vScale(n, Math.cos(angle)), vScale(out, Math.sin(angle)));
        row.push(mesh.v(vAdd(p, vScale(vSub(normal, n), radius)), normal, ZONE.LENS));
      }
      row.push(id + count);
      return row;
    });
    for (let i = 0; i < m; i++) {
      const a = rings[i], b = rings[(i + 1) % m];
      for (let k = 0; k < 6; k++) mesh.quad(a[k], a[k + 1], b[k + 1], b[k]);
    }
  }
  mesh.mirrorRange(v0, i0);
}

function addHeadlamps(body, lenses) {
  const surface = lampSkin();
  addProjectors(body, surface);
  addLampCovers(lenses, surface);
}

// Centre of the pair of middle projectors, brought forward to the clear cover.
const HEADLAMP = vAdd(vLerp(CORES[2], CORES[3], .5), vScale(CORE_N, .012));

export { addHeadlamps, HEADLAMP };
