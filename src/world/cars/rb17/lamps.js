// The headlamp of the RB17 (photos 001, 002, 010 and 012): a pod of six projectors on the fender's face and the daylight
// bar that runs from it along the brow, in one black housing under one clear cover. Everything is laid out in plan on the
// skin of the bonnet panel, which carries on across the opening, and sunk square to it.
import { clamp, lerp, sstep5, pchipPts, vAdd, vSub, vScale, vDot, vCross, vLen, vNorm, vLerp, linspace } from './cad.js';
import { panelSurface } from './body.js';
import { emitFace, rollEdges } from './panels.js';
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

// ---- The skin (lazy caches so module import does zero NURBS/Newton work) -----------------------------------------
let _skinSeeds = null;
function skinSeeds() {
  if (_skinSeeds) return _skinSeeds;
  const surf = panelSurface('bonnet'), [u0, u1, v0, v1] = surf.domain, out = [];
  for (const u of linspace(u0, u1, 160)) for (const v of linspace(v0, v1, 90)) {
    const f = surf.frame(u, v);
    if (f.n[2] > 0.1 && f.p[0] < -1.9 && f.p[1] > 0.1) out.push([u, v, f.p[0], f.p[1]]);
  }
  return _skinSeeds = out;
}
const frames = new Map();
function skin(s, w) {
  const key = `${Math.round(s * 1e7)},${Math.round(w * 1e7)}`;
  let f = frames.get(key);
  if (f) return f;
  const surf = panelSurface('bonnet'), [u0, u1, v0, v1] = surf.domain, seeds = skinSeeds();
  let best = seeds[0], bd = Infinity;
  for (const g of seeds) {
    const d = (g[2] - s) ** 2 + (g[3] - w) ** 2;
    if (d < bd) { bd = d; best = g; }
  }
  let [u, v] = best;
  f = surf.frame(u, v);
  for (let k = 0; k < 8; k++) {
    const ds = s - f.p[0], dw = w - f.p[1];
    if (Math.abs(ds) + Math.abs(dw) < 1e-8) break;
    const det = f.su[0] * f.sv[1] - f.su[1] * f.sv[0];
    u = clamp(u + (ds * f.sv[1] - dw * f.sv[0]) / det, u0, u1);
    v = clamp(v + (dw * f.su[0] - ds * f.su[1]) / det, v0, v1);
    f = surf.frame(u, v);
  }
  f = { p: f.p, n: vNorm(f.n[2] < 0 ? vScale(f.n, -1) : f.n) };
  frames.set(key, f);
  return f;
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
let _edgeData = null;
function edgeData() {
  if (_edgeData) return _edgeData;
  const EDGE = catmull(OUTLINE, true, 0.0022);
  const EDGE3 = EDGE.map(([s, w]) => skin(s, w));
  const BROW = EDGE.map(([s, w], i) => {
    const a = EDGE[(i + EDGE.length - 4) % EDGE.length], b = EDGE[(i + 4) % EDGE.length];
    return sstep5(-0.4, 0.4, (b[1] - a[1]) / Math.hypot(b[0] - a[0], b[1] - a[1]));
  });
  return _edgeData = { EDGE, EDGE3, BROW };
}
function segmentDistance(p, a, b) {
  const ab = vSub(b, a), t = clamp(vDot(vSub(p, a), ab) / vDot(ab, ab), 0, 1);
  return vLen(vSub(p, vAdd(a, vScale(ab, t))));
}
// The outline moved inward along the skin by brow (brow side) and fender (fender side); negative moves it outward.
function inset(brow, fender = brow) {
  const { EDGE, EDGE3, BROW } = edgeData(), n = EDGE.length, want = BROW.map(k => lerp(fender, brow, k)), out = [];
  for (let i = 0; i < n; i++) {
    const { p, n: nrm } = EDGE3[i];
    const t = vNorm(vSub(EDGE3[(i + 2) % n].p, EDGE3[(i + n - 2) % n].p));
    const q = vAdd(p, vScale(vNorm(vCross(nrm, t)), want[i]));
    let keep = true;
    for (let j = 0; j < n && keep; j++) {
      if (Math.abs(q[1] - EDGE3[j].p[1]) > 0.03) continue;
      keep = segmentDistance(q, EDGE3[j].p, EDGE3[(j + 1) % n].p) > 0.96 * Math.abs(want[j]) - 1e-5;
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

function emitSheet(mesh, surface, outer, holes, opts) {
  const loops = [outer, ...holes], step = opts.step ?? 0.007;
  const span = (k) => { const v = outer.map(p => p[k]), a = Math.min(...v) - 1e-4, b = Math.max(...v) + 1e-4; return linspace(a, b, Math.ceil((b - a) / step) + 1); };
  const flip = !!opts.flip;
  return emitFace(mesh, surface, span(0), span(1), { outer: loops[0], holes }, { zone: opts.zone, aoAt: opts.ao === undefined ? null : () => opts.ao, flip });
}

// ---- Levels below the skin ------------------------------------------------------------------------------------------
const COVER_TOP = 0.0003, COVER_BOTTOM = 0.0021, LAND = 0.0042, GAP_BROW = 0.0046, GAP_FENDER = 0.0029;

// Distances along the skin to the two sides of the outline.
const sides = new Map();
function toSides(s, w) {
  const key = `${Math.round(s * 1e6)},${Math.round(w * 1e6)}`;
  let d = sides.get(key);
  if (d) return d;
  const { EDGE, EDGE3, BROW } = edgeData(), p = skin(s, w).p, n = EDGE.length;
  d = [0.06, 0.06];
  for (let i = 0; i < n; i++) {
    const a = EDGE3[i].p, k = BROW[i] > 0.5 ? 0 : 1;
    if (Math.abs(p[1] - a[1]) > d[k] + 0.003) continue;
    d[k] = Math.min(d[k], segmentDistance(p, a, EDGE3[(i + 1) % n].p));
  }
  sides.set(key, d);
  return d;
}
const softMin = (a, b, r) => { const h = clamp(0.5 + 0.5 * (b - a) / r, 0, 1); return lerp(b, a, h) - r * h * (1 - h); };

// The projectors stand on a floor that dives away toward the last one; the wall below them climbs to the daylight bar.
// On the fender side a raised plate overhangs the floor along RIDGE, a straight edge (the bright line of 010).
const ROW_A = [-2.0318, 0.9121], ROW_B = [-2.1771, 0.8584], ROW_L = Math.hypot(ROW_B[0] - ROW_A[0], ROW_B[1] - ROW_A[1]);
let _floorAlong = null, _ridge = null;
const floorAlong = () => _floorAlong ??= pchipPts([[-0.2, 0.0075], [0, 0.0088], [0.2, 0.0096], [0.4, 0.0112], [0.6, 0.0138], [0.8, 0.0164], [1, 0.0188], [1.11, 0.0190], [1.22, 0.0096], [1.5, 0.0078], [1.95, 0.0046]]);
const rowCoords = (s, w) => {
  const ds = s - ROW_A[0], dw = w - ROW_A[1], es = (ROW_B[0] - ROW_A[0]) / ROW_L, ew = (ROW_B[1] - ROW_A[1]) / ROW_L;
  return [(ds * es + dw * ew) / ROW_L, -ds * ew + dw * es]; // along, inboard
};
const floorDepth = (s, w) => {
  const [q, a] = rowCoords(s, w);
  return floorAlong().eval(clamp(q, -0.2, 1.95)) + clamp(a, -0.02, 0.02) * 0.10;
};
const basinDepth = (s, w) => softMin(floorDepth(s, w), LAND + 1.7 * Math.max(0, toSides(s, w)[0] - 0.0050), 0.0030);
const ridgeLine = () => _ridge ??= catmull([[-1.9950, 0.9370], [-2.0180, 0.9303], [-2.0300, 0.9268], [-2.0458, 0.9224], [-2.0702, 0.9148], [-2.0997, 0.9045], [-2.1311, 0.8938],
  [-2.1606, 0.8842], [-2.1850, 0.8765], [-2.2050, 0.8668], [-2.2230, 0.8540], [-2.2430, 0.8410], [-2.2600, 0.8310]], false, 0.003);

// ---- Projectors -----------------------------------------------------------------------------------------------------
const CORES = [[-2.0248, 0.9105, 0.5629], [-2.0480, 0.9007, 0.5447], [-2.0745, 0.8904, 0.5268], [-2.0995, 0.8793, 0.5076], [-2.1265, 0.8685, 0.4890], [-2.1510, 0.8575, 0.4702]];
const CORE_T = [0.0059, 0.0073, 0], CORE_B = [0.0024, 0, 0.0075], CORE_N = vNorm(vCross(CORE_B, CORE_T)); // half width, half height, facing
// Mouth of a projector as seen from the front: outboard and up from its core, in millimetres (001).
const MOUTH = [[-17.1, -6.9], [-16.3, -9.5], [-14.2, -10.6], [-8.7, -11.0], [1.2, -11.2], [8.1, -11.1], [11.6, -9.5], [14.0, -5.7], [16.3, -1.0], [18.2, 5.0], [18.9, 7.1], [17.6, 8.2],
  [9.1, 8.8], [0, 9.4], [-8.7, 9.2], [-11.5, 7.8], [-14.2, 3.5], [-16.1, -2.0]];
// Point of the trench floor with this w and h, in skin coordinates.
function onFloor(w, h, start) {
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
const RAYS = 48;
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
let _proj = null;
function projData() {
  if (_proj) return _proj;
  const mouthRing = byAngle(catmull(MOUTH, true, 0.8));
  const coreRing = byAngle(rounded([[-0.94, -0.98], [-0.5, -1], [0.5, -1], [0.94, -0.98], [1, -0.5], [1.02, 0], [1, 0.5], [0.94, 1.12], [0.5, 1.14], [-0.5, 1.14], [-0.94, 1.12], [-1, 0.5], [-1.02, 0], [-1, -0.5]], 2).map(([x, y]) => [x * 7.8, y * 7.8])).map(([x, y]) => [x / 7.8, y / 7.8]);
  const projectors = CORES.map((c, i) => {
    const start = [lerp(ROW_A[0], ROW_B[0], i / 5), lerp(ROW_A[1], ROW_B[1], i / 5)];
    const cut = i === 0 ? ([x, y]) => [x, Math.min(y, 8.4)] : (p) => p;
    const ring = mouthRing.map(cut).map(([x, y]) => onFloor(c[1] + x * 0.895e-3, c[2] + y * 0.895e-3, start));
    return { c, ring };
  });
  return _proj = { coreRing, projectors };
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
function emitProjector(mesh, { c, ring }) {
  const floor = sheet(floorDepth);
  const rim = ring.map(([s, w]) => floor.frame(s, w));
  const mid = vScale(rim.reduce((a, f) => vAdd(a, f.p), [0, 0, 0]), 1 / RAYS);
  const raise = rim.map(f => vAdd(f.p, vScale(f.n, 0.0007)));
  const out = (p, r) => vAdd(p, vScale(vNorm(vSub(p, mid)), r));
  // bezel: a fine bright frame standing on the floor
  emitRows(mesh, [rim.map(f => out(f.p, 0.0011)), raise.map(p => out(p, 0.0008)), raise.map(p => out(p, 0.0002)), rim.map(f => vAdd(f.p, vScale(f.n, -0.0004)))],
    () => rim[0].n, () => ZONE.CHROME, 0.95);
  const { coreRing: CORE_RING } = projData();
  const core = (x, y, z = 0) => vAdd(vAdd(c, vAdd(vScale(CORE_T, x), vScale(CORE_B, y))), vScale(CORE_N, z));
  const lip = rim.map(f => vAdd(f.p, vScale(f.n, -0.0004)));
  // reflector: facets from the mouth down to a dark seat round the lens
  const seat = CORE_RING.map(([x, y]) => core(x * 1.075, y * 1.03, -0.0004));
  const rows = [0, 0.34, 0.7, 1].map(q => lip.map((p, k) => vLerp(p, seat[k], q)));
  emitRows(mesh, rows, (p) => vSub(vLerp(mid, c, 0.5), p), () => ZONE.CHROME, 0.7);
  emitRows(mesh, [seat, CORE_RING.map(([x, y]) => core(x, y, -0.0006))], () => CORE_N, () => ZONE.TRIM, 0.3);
  // lens: a pillow standing out of the reflector
  const rings = [[1, -0.0006], [0.985, 0.0006], [0.88, 0.0015], [0.55, 0.0021]].map(([k, z]) => CORE_RING.map(([x, y]) => core(x * k, y * k, z)));
  emitRows(mesh, rings, () => CORE_N, () => ZONE.HEADLIGHT, 1);
  const top = mesh.v(core(0, 0, 0.0023), CORE_N, ZONE.HEADLIGHT, 1), last = rings[3].map(p => mesh.v(p, CORE_N, ZONE.HEADLIGHT, 1));
  for (let k = 0; k < RAYS; k++) mesh.tri(top, last[k], last[(k + 1) % RAYS]);
}

// ---- Daylight bar ---------------------------------------------------------------------------------------------------
// Bounds of the bar: the outline drawn in along both sides, the trench end (rounded) at the pod.
function between(loop, from, to) {
  const near = (q) => loop.reduce((m, p, i) => (Math.hypot(p[0] - q[0], p[1] - q[1]) < Math.hypot(loop[m][0] - q[0], loop[m][1] - q[1]) ? i : m), 0);
  const a = near(from), b = near(to);
  return a <= b ? loop.slice(a, b + 1) : [...loop.slice(a), ...loop.slice(0, b + 1)];
}
const BAR_END = [[-2.2290, 0.8450], [-2.2200, 0.8515], [-2.2110, 0.8545], [-2.2078, 0.8505], [-2.2088, 0.8430], [-2.2092, 0.8360], [-2.2075, 0.8290]];
function barLoop(brow, fender) {
  const loop = inset(brow, fender), side = between(loop, BAR_END[0], BAR_END.at(-1));
  return [...side, ...catmull([side.at(-1), ...BAR_END.slice(1, -1).reverse(), side[0]], false, 0.002).slice(1, -1)];
}
function distanceTo(loop) {
  const pts = loop.map(([s, w]) => skin(s, w).p), n = pts.length;
  return (s, w) => {
    const p = skin(s, w).p;
    let d = Infinity;
    for (let i = 0; i < n; i++) {
      const a = pts[i], b = pts[(i + 1) % n];
      if (Math.min(Math.abs(p[1] - a[1]), Math.abs(p[1] - b[1])) > Math.min(d, 0.02)) continue;
      d = Math.min(d, segmentDistance(p, a, b));
    }
    return d;
  };
}

// Light guide: a slim lit rib along the lower half of the bar.
function emitGuide(mesh, barSheet) {
  const { EDGE, EDGE3, BROW } = edgeData(), run = [];
  for (let i = 0; i < EDGE.length; i += 3) {
    const [s, w] = EDGE[i];
    if (BROW[i] > 0.02 || w < 0.262 || w > 0.815) continue;
    const { p, n } = EDGE3[i], t = vNorm(vSub(EDGE3[i + 2].p, EDGE3[i - 2].p)), e = vNorm(vCross(n, t));
    run.push([p, e]);
  }
  const N = run.length;
  const rows = run.map(([p, e], i) => {
    const taper = sstep5(0, 7, i) * sstep5(0, 7, N - 1 - i), mid = 0.0122, half = 0.0024 * (0.12 + 0.88 * taper);
    return [-1, -0.6, 0, 0.6, 1].map(x => {
      const q = vAdd(p, vScale(e, mid + half * x)), f = barSheet.frame(q[0], q[1]);
      return { p: vAdd(f.p, vScale(f.n, 0.0007 * taper * (1 - x * x) - 0.00015)), f, x };
    });
  });
  const ids = rows.map((row, i) => row.map(({ p, f, x }, k) => {
    const along = vSub(rows[Math.min(i + 1, N - 1)][k].p, rows[Math.max(i - 1, 0)][k].p);
    const across = vSub(row[Math.min(k + 1, 4)].p, row[Math.max(k - 1, 0)].p);
    const n = vNorm(vCross(along, across));
    return mesh.v(p, vDot(n, f.n) < 0 ? vScale(n, -1) : n, ZONE.HEADLIGHT, 1);
  }));
  for (let i = 0; i + 1 < N; i++) for (let k = 0; k < 4; k++) mesh.quad(ids[i][k], ids[i][k + 1], ids[i + 1][k + 1], ids[i + 1][k]);
}

// The outline (moved) cut in two along the ridge: basin side and plate side, both anticlockwise.
function splitAtRidge(loop) {
  const RIDGE = ridgeLine(), n = loop.length, hits = [];
  for (let i = 0; i < n; i++) for (let k = 0; k + 1 < RIDGE.length; k++) {
    const a = loop[i], b = loop[(i + 1) % n], c = RIDGE[k], d = RIDGE[k + 1];
    const r = [b[0] - a[0], b[1] - a[1]], q = [d[0] - c[0], d[1] - c[1]], det = r[0] * q[1] - r[1] * q[0];
    if (Math.abs(det) < 1e-14) continue;
    const t = ((c[0] - a[0]) * q[1] - (c[1] - a[1]) * q[0]) / det, u = ((c[0] - a[0]) * r[1] - (c[1] - a[1]) * r[0]) / det;
    if (t >= 0 && t < 1 && u >= 0 && u < 1) hits.push({ i, k: k + u, p: [a[0] + r[0] * t, a[1] + r[1] * t] });
  }
  hits.sort((a, b) => a.k - b.k);
  const head = hits[0], foot = hits.at(-1), line = [head.p, ...RIDGE.slice(Math.ceil(head.k), Math.floor(foot.k) + 1), foot.p];
  const run = (from, to) => { const out = []; for (let i = (from + 1) % n; ; i = (i + 1) % n) { out.push(loop[i]); if (i === to) return out; } };
  // anticlockwise the outline passes the head before the foot: the plate lies between them
  const thinned = thin(line, 4e-5, 0.010, false);
  return {
    plate: [...tagged([head.p, ...run(head.i, foot.i)]), ...tagged([...thinned].reverse().slice(0, -1), 1)],
    basin: [...tagged([foot.p, ...run(foot.i, head.i)]), ...tagged(thinned.slice(0, -1))],
  };
}

function addHeadlamps(mesh) {
  const v0 = mesh.vertexCount, i0 = mesh.i.length;
  // housing, carried on under the paint
  const { plate, basin } = splitAtRidge(thin(inset(-0.005)));
  const chains = emitSheet(mesh, sheet(() => LAND), plate, [], { zone: ZONE.TRIM, ao: 0.8 });
  rollEdges(mesh, chains, [null, { r: 0.0007, depth: 0.018 }], { zone: ZONE.TRIM, segs: 3 });
  const { projectors: PROJECTORS } = projData();
  emitSheet(mesh, sheet(basinDepth), basin, PROJECTORS.map(p => tagged(p.ring)), { zone: ZONE.TRIM, ao: 0.6, step: 0.0046 });
  for (const p of PROJECTORS) emitProjector(mesh, p);

  // daylight bar: a bright moulding with the light guide let into its lower half
  const bar = barLoop(0.0084, 0.0070), edgeDistance = distanceTo(barLoop(0.0066, 0.0052));
  const barSheet = sheet((s, w) => {
    const [q] = rowCoords(s, w), dip = 0.0052 * (1 - sstep5(1.18, 1.95, q));
    return 0.0027 + dip + 0.0014 * (1 - Math.min(1, edgeDistance(s, w) / 0.011)) ** 2;
  }, 3e-4);
  const barChains = emitSheet(mesh, barSheet, tagged(thin(bar, 4e-5, 0.010), 1), [], { zone: ZONE.CHROME, ao: 0.9, step: 0.0055 });
  rollEdges(mesh, barChains, [null, { r: 0.0018, depth: 0.0010 }], { zone: ZONE.CHROME, segs: 4 });
  emitGuide(mesh, barSheet);
  mesh.mirrorRange(v0, i0);
}

function addLampCovers(mesh) {
  const v0 = mesh.vertexCount, i0 = mesh.i.length, r = 0.0010;
  const face = thin(inset(GAP_BROW + r, GAP_FENDER + r), 4e-5, 0.011), edge = thin(inset(GAP_BROW, GAP_FENDER), 4e-5, 0.011);
  const chains = emitSheet(mesh, sheet(() => COVER_TOP), tagged(face, 1), [], { zone: ZONE.LENS, step: 0.018 });
  rollEdges(mesh, chains, [null, { r, depth: COVER_BOTTOM - COVER_TOP - r }], { zone: ZONE.MACHINED, innerZone: ZONE.LENS, segs: 3 });
  emitSheet(mesh, sheet(() => COVER_BOTTOM), tagged(edge), [], { zone: ZONE.LENS, step: 0.018, flip: true });
  mesh.mirrorRange(v0, i0);
}

export { addHeadlamps, addLampCovers };
