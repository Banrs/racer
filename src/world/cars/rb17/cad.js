// Numbers, vectors, curves, surfaces and the mesh that the parts of the RB17 are made with.
// Points are [s, w, h] in metres: s aft of the middle of the wheelbase, w to the right, h up. The mesh stores them in the
// game's model frame, [x, y, z] = [w, h, s].

// ---- Numbers --------------------------------------------------------------------------------------------------------

const TAU = Math.PI * 2;
const clamp = (x, low, high) => (x < low ? low : x > high ? high : x);
const lerp = (a, b, t) => a + (b - a) * t;
// From 0 at a to 1 at b (a may be the larger): with level ends, and with level ends that are also straight.
const sstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const sstep5 = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * t * (10 + t * (-15 + 6 * t)); };

// `count` numbers from a to b, both included.
function linspace(a, b, count) {
  const pitch = 1 / Math.max(1, count - 1);
  return Array.from({ length: count }, (_, i) => a + (b - a) * (i * pitch));
}

// ---- Vectors --------------------------------------------------------------------------------------------------------

const vAdd = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const vSub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const vScale = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
const vDot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vCross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const vLen = (a) => Math.hypot(a[0], a[1], a[2]);
const vNorm = (a) => { const l = vLen(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const vLerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

// v turned about a unit axis (Rodrigues).
function rotated(v, axis, angle) {
  const c = Math.cos(angle), s = Math.sin(angle);
  return vAdd(vAdd(vScale(v, c), vScale(vCross(axis, v), s)), vScale(axis, vDot(axis, v) * (1 - c)));
}

// ---- Curves ---------------------------------------------------------------------------------------------------------

// Distance along a row of 2D or 3D points, at each of them.
function chordLengths(points) {
  const arc = [0];
  for (let i = 1; i < points.length; i++) arc.push(arc[i - 1] + Math.hypot(...points[i].map((x, k) => x - points[i - 1][k])));
  return arc;
}

// Directions at b of the line a, b, c. In the bisector, which has no unit length, both sides weigh the same, and one may be missing
// (a = b). In the spline tangent the shorter side weighs more, so that a long span beside a rolled edge hardly tilts the edge.
const bisector = (a, b, c) => vAdd(vNorm(vSub(b, a)), vNorm(vSub(c, b)));
function splineTangent(a, b, c) {
  const l = vSub(b, a), r = vSub(c, b);
  return vNorm(vAdd(vScale(l, vDot(r, r)), vScale(r, vDot(l, l))));
}

// The point at t of the cubic Bezier a, b, c, d.
const bezier = (a, b, c, d, t) => { const q = 1 - t; return a.map((x, k) => q ** 3 * x + 3 * t * q * (q * b[k] + t * c[k]) + t ** 3 * d[k]); };

// The last index from `low` to `high` at which the rising numbers `xs` are not above x, or `low`.
function segmentAt(xs, x, low = 0, high = xs.length - 2) {
  while (low < high) { const middle = (low + high + 1) >> 1; if (xs[middle] <= x) low = middle; else high = middle - 1; }
  return low;
}

// A curve y(x) through given points that never overshoots them: it rises only where they rise (PCHIP). Straight beyond its ends.
class Pchip1D {
  constructor(xs, ys) {
    const n = xs.length, h = new Float64Array(n - 1), chord = new Float64Array(n - 1), slope = new Float64Array(n);
    for (let i = 0; i < n - 1; i++) { h[i] = xs[i + 1] - xs[i]; chord[i] = (ys[i + 1] - ys[i]) / h[i]; }
    for (let i = 1; i < n - 1; i++) if (chord[i - 1] * chord[i] > 0) {
      const a = 2 * h[i] + h[i - 1], b = h[i] + 2 * h[i - 1];
      slope[i] = (a + b) / (a / chord[i - 1] + b / chord[i]);
    }
    slope[0] = n === 2 ? chord[0] : Pchip1D.endSlope(h[0], h[1], chord[0], chord[1]);
    slope[n - 1] = n === 2 ? chord[0] : Pchip1D.endSlope(h[n - 2], h[n - 3], chord[n - 2], chord[n - 3]);
    Object.assign(this, { xs, ys, h, slope });
  }
  // From the lengths and slopes of the two chords next to an end, the nearer first.
  static endSlope(h0, h1, chord0, chord1) {
    const slope = ((2 * h0 + h1) * chord0 - h0 * chord1) / (h0 + h1);
    if (Math.sign(slope) !== Math.sign(chord0)) return 0;
    return Math.sign(chord0) !== Math.sign(chord1) && Math.abs(slope) > Math.abs(3 * chord0) ? 3 * chord0 : slope;
  }
  eval(x) {
    const { xs, ys, slope } = this, last = xs.length - 1;
    if (x <= xs[0]) return ys[0] + slope[0] * (x - xs[0]);
    if (x >= xs[last]) return ys[last] + slope[last] * (x - xs[last]);
    const i = segmentAt(xs, x), h = this.h[i], t = (x - xs[i]) / h, t2 = t * t, t3 = t2 * t;
    return (2 * t3 - 3 * t2 + 1) * ys[i] + (t3 - 2 * t2 + t) * h * slope[i] + (-2 * t3 + 3 * t2) * ys[i + 1] + (t3 - t2) * h * slope[i + 1];
  }
  deriv(x) {
    const { xs, ys, slope } = this, last = xs.length - 1;
    if (x <= xs[0]) return slope[0];
    if (x >= xs[last]) return slope[last];
    const i = segmentAt(xs, x), h = this.h[i], t = (x - xs[i]) / h, t2 = t * t;
    return (6 * t2 - 6 * t) * (ys[i] - ys[i + 1]) / h + (3 * t2 - 4 * t + 1) * slope[i] + (3 * t2 - 2 * t) * slope[i + 1];
  }
}

// The cubic spline y(x), with continuous curvature. An end has the slope given for it, or else no curvature. Straight beyond its ends.
class CubicSpline1D {
  constructor(xs, ys, startSlope = null, endSlope = null) {
    const n = xs.length, h = new Float64Array(n - 1);
    for (let i = 0; i < n - 1; i++) h[i] = xs[i + 1] - xs[i];
    // One row [below, diagonal, above | right] of equations for each second derivative, solved from the top down and back up.
    const below = new Float64Array(n), diagonal = new Float64Array(n).fill(1), above = new Float64Array(n), right = new Float64Array(n), second = new Float64Array(n);
    if (startSlope !== null) { diagonal[0] = 2 * h[0]; above[0] = h[0]; right[0] = 6 * ((ys[1] - ys[0]) / h[0] - startSlope); }
    if (endSlope !== null) { below[n - 1] = h[n - 2]; diagonal[n - 1] = 2 * h[n - 2]; right[n - 1] = 6 * (endSlope - (ys[n - 1] - ys[n - 2]) / h[n - 2]); }
    for (let i = 1; i < n - 1; i++) {
      below[i] = h[i - 1]; diagonal[i] = 2 * (h[i - 1] + h[i]); above[i] = h[i];
      right[i] = 6 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1]);
    }
    for (let i = 1; i < n; i++) { const k = below[i] / diagonal[i - 1]; diagonal[i] -= k * above[i - 1]; right[i] -= k * right[i - 1]; }
    second[n - 1] = right[n - 1] / diagonal[n - 1];
    for (let i = n - 2; i >= 0; i--) second[i] = (right[i] - above[i] * second[i + 1]) / diagonal[i];
    Object.assign(this, { xs, ys, h, second });
  }
  eval(x) {
    const { xs, ys, second } = this, end = clamp(x, xs[0], xs.at(-1));
    if (x !== end) return ys[x < end ? 0 : ys.length - 1] + this.deriv(end) * (x - end);
    const i = segmentAt(xs, x), h = this.h[i], after = xs[i + 1] - x, before = x - xs[i];
    return (second[i] * after * after * after + second[i + 1] * before * before * before) / (6 * h)
      + (ys[i] / h - second[i] * h / 6) * after + (ys[i + 1] / h - second[i + 1] * h / 6) * before;
  }
  deriv(x) {
    const { xs, ys, second } = this, at = clamp(x, xs[0], xs.at(-1));
    const i = segmentAt(xs, at), h = this.h[i], after = xs[i + 1] - at, before = at - xs[i];
    return (-second[i] * after * after + second[i + 1] * before * before) / (2 * h) + (ys[i + 1] - ys[i]) / h - (second[i + 1] - second[i]) * h / 6;
  }
}

// Either spline through a list of [x, y].
const pchipPts = (points) => new Pchip1D(points.map(p => p[0]), points.map(p => p[1]));
const cubicPts = (points, startSlope, endSlope) => new CubicSpline1D(points.map(p => p[0]), points.map(p => p[1]), startSlope, endSlope);
// One spline per column of a table whose first column is the station. `per` is the number of table units to a metre.
const columns = (rows, spline = cubicPts, per = 1) => rows[0].slice(1).map((_, k) => spline(rows.map(r => [r[0] / per, r[k + 1] / per])));

// Distance of (x, y) from the outline of a closed polygon, negative inside it.
function sdfPolygon(x, y, polygon) {
  let nearest = Infinity, inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const [xi, yi] = polygon[i], [xj, yj] = polygon[j], ex = xj - xi, ey = yj - yi, wx = x - xi, wy = y - yi;
    const t = clamp((wx * ex + wy * ey) / (ex * ex + ey * ey || 1), 0, 1), dx = wx - ex * t, dy = wy - ey * t;
    nearest = Math.min(nearest, dx * dx + dy * dy);
    if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
  }
  return inside ? -Math.sqrt(nearest) : Math.sqrt(nearest);
}

// ---- Surfaces -------------------------------------------------------------------------------------------------------
// frame(u, v) gives the point p, the derivatives su and sv and the unit normal n.

// The four cubic B-splines that are not zero at a parameter, and their derivatives. The arrays are written over at every call.
class CubicBasis {
  constructor(knots) {
    this.knots = knots;
    for (const key of ['value', 'slope', 'left', 'right']) this[key] = new Float64Array(4);
  }
  // Returns the index of the first of the four (Cox and de Boor).
  at(u) {
    const { knots, value, slope, left, right } = this, last = knots.length - 4;
    u = clamp(u, knots[3], knots[last]);
    const span = segmentAt(knots, u, 3, last - 1);
    value[0] = 1;
    for (let j = 1; j <= 3; j++) {
      left[j] = u - knots[span + 1 - j];
      right[j] = knots[span + j] - u;
      let saved = 0, before = 0;
      for (let r = 0; r < j; r++) {
        const q = value[r] / (right[r + 1] + left[j - r]);
        value[r] = saved + right[r + 1] * q;
        saved = left[j - r] * q;
        slope[r] = 3 * (before - q);         // right in the last pass, when q belongs to the quadratics
        before = q;
      }
      value[j] = saved;
      slope[j] = 3 * before;
    }
    return span - 3;
  }
}

// A bicubic B-spline surface over knots ku and kv. `points` holds the s, w, h of the control net, row by row along v.
class BicubicSurface {
  constructor({ ku, kv, points }) {
    this.stride = 3 * (kv.length - 4);
    if (points.length !== this.stride * (ku.length - 4)) throw new Error('Invalid bicubic control grid');
    this.points = points;
    this.domain = [ku[3], ku.at(-4), kv[3], kv.at(-4)];
    this.u = new CubicBasis(ku);
    this.v = new CubicBasis(kv);
  }
  frame(u, v) {
    const first = this.u.at(u) * this.stride + 3 * this.v.at(v);
    const { points, stride, u: { value: Nu, slope: Du }, v: { value: Nv, slope: Dv } } = this;
    let s = 0, w = 0, h = 0, sum = 0, su = 0, wu = 0, hu = 0, sumU = 0, sv = 0, wv = 0, hv = 0, sumV = 0;
    for (let i = 0; i < 4; ++i) {
      let k = first + i * stride;
      for (let j = 0; j < 4; ++j, k += 3) {
        const b = Nu[i] * Nv[j], bu = Du[i] * Nv[j], bv = Nu[i] * Dv[j], ps = points[k], pw = points[k + 1], ph = points[k + 2];
        s += ps * b; w += pw * b; h += ph * b; sum += b;
        su += ps * bu; wu += pw * bu; hu += ph * bu; sumU += bu;
        sv += ps * bv; wv += pw * bv; hv += ph * bv; sumV += bv;
      }
    }
    // The weights add up to 1 and their derivatives to 0 but for rounding, which this takes out.
    const k = 1 / sum, p = [s * k, w * k, h * k];
    const along = [(su - sumU * p[0]) * k, (wu - sumU * p[1]) * k, (hu - sumU * p[2]) * k];
    const across = [(sv - sumV * p[0]) * k, (wv - sumV * p[1]) * k, (hv - sumV * p[2]) * k];
    return { p, su: along, sv: across, n: vNorm(vCross(along, across)) };
  }
}

// A surface from a function (u, v) -> [s, w, h], with derivatives over steps du and dv to both sides.
function analyticSurface(point, du = 1e-4, dv = 1e-4) {
  const derivatives = (u, v) => {
    const [a, b, c, d] = [point(u + du, v), point(u - du, v), point(u, v + dv), point(u, v - dv)];
    return [a.map((x, k) => (x - b[k]) / (2 * du)), c.map((x, k) => (x - d[k]) / (2 * dv))];
  };
  return {
    frame(u, v) {
      const p = point(u, v), [su, sv] = derivatives(u, v);
      let n = vCross(su, sv);
      // At a pointed end one derivative vanishes. The plane there is that of the widest cell beside it.
      if (vLen(n) < 1e-10) for (const i of [-1, 1]) for (const j of [-1, 1]) {
        const beside = vCross(...derivatives(u + i * du, v + j * dv));
        if (vLen(beside) > vLen(n)) n = beside;
      }
      return { p, su, sv, n: vNorm(n) };
    },
  };
}

// ---- Mesh -----------------------------------------------------------------------------------------------------------

// Vertices and triangles as they are added. The order of a triangle's corners does not matter: build() turns every face to
// the side of its normals.
class CarMesh {
  constructor() {
    this.p = [];
    this.n = [];
    this.zone = [];
    this.ao = [];
    this.part = [];
    this.uv = [];
    this.i = [];
    this.curPart = 0;
  }
  get vertexCount() { return this.zone.length; }
  // Position and normal of a vertex, as [s, w, h].
  point(id) { return [this.p[3 * id + 2], this.p[3 * id], this.p[3 * id + 1]]; }
  normal(id) { return [this.n[3 * id + 2], this.n[3 * id], this.n[3 * id + 1]]; }

  // Adds a vertex and returns its number. The normal may have any length. `u` and `v` are not built: they tell the tools where on
  // its surface a vertex lies.
  v(p, n, zone, ao = 1, u = 0, v = 0, part = this.curPart) {
    const [ns, nw, nh] = vNorm(n);
    this.p.push(p[1], p[2], p[0]);
    this.n.push(nw, nh, ns);
    this.zone.push(zone);
    this.ao.push(ao);
    this.part.push(part);
    this.uv.push(u, v);
    return this.zone.length - 1;
  }

  tri(a, b, c) {
    if (a === b || b === c || c === a) return;
    this.i.push(a, b, c);
  }
  quad(a, b, c, d) {
    this.tri(a, b, c);
    this.tri(a, c, d);
  }

  // A flat end: triangles from `centre` to the points of `rim`, all with one normal.
  fan(centre, rim, normal, zone, ao, { part, closed = false } = {}) {
    const [hub, ...ids] = [centre, ...rim].map(p => this.v(p, normal, zone, ao, 0, 0, part));
    if (closed) ids.push(ids[0]);
    for (let i = 1; i < ids.length; i++) this.tri(hub, ids[i - 1], ids[i]);
  }

  // Draws a part and its mirror image on the other side of the car.
  mirrored(draw) {
    const vStart = this.vertexCount, iStart = this.i.length;
    draw();
    this.mirrorRange(vStart, iStart);
  }
  // Adds the mirror image of everything since vertex vStart and index iStart. What lies within .02 mm of the middle of the car goes
  // onto it, so that the two halves close.
  mirrorRange(vStart, iStart) {
    const vEnd = this.vertexCount, iEnd = this.i.length;
    const offset = vEnd - vStart;
    for (let k = vStart; k < vEnd; k++) {
      if (Math.abs(this.p[k * 3]) < 2e-5) this.p[k * 3] = 0;
      this.p.push(-this.p[k * 3], this.p[k * 3 + 1], this.p[k * 3 + 2]);
      this.n.push(-this.n[k * 3], this.n[k * 3 + 1], this.n[k * 3 + 2]);
      this.zone.push(this.zone[k]);
      this.ao.push(this.ao[k]);
      this.part.push(this.part[k]);
      this.uv.push(this.uv[k * 2], this.uv[k * 2 + 1]);
    }
    for (let t = iStart; t < iEnd; t += 3) {
      this.i.push(this.i[t] + offset, this.i[t + 1] + offset, this.i[t + 2] + offset);
    }
  }

  // The triangles, facing the way their normals do. Positions `p` are those rounded for the GPU, because rounding can flatten or turn
  // over a narrow triangle. Flat ones are left out.
  indices(p, n) {
    const FLAT = 4e-20;            // square of twice an area of .0001 mm²
    const ix = this.i, out = new Uint32Array(ix.length);
    let used = 0;
    for (let t = 0; t < ix.length; t += 3) {
      const a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
      const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
      const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      if (!(nx * nx + ny * ny + nz * nz > FLAT)) continue;
      const facing = nx * (n[a] + n[b] + n[c]) + ny * (n[a + 1] + n[b + 1] + n[c + 1]) + nz * (n[a + 2] + n[b + 2] + n[c + 2]);
      out[used++] = ix[t];
      out[used++] = ix[t + (facing < 0 ? 2 : 1)];
      out[used++] = ix[t + (facing < 0 ? 1 : 2)];
    }
    return used === out.length ? out : out.slice(0, used);
  }

  // What the game draws. `parts` is there only when something moves.
  build() {
    const positions = new Float32Array(this.p), normals = new Float32Array(this.n);
    const out = {
      positions,
      normals,
      zones: new Uint8Array(this.zone),
      ao: new Float32Array(this.ao),
      indices: this.indices(positions, normals),
    };
    if (this.part.some((x) => x !== 0)) out.parts = new Uint8Array(this.part);
    return out;
  }
}

// ---- Drawing --------------------------------------------------------------------------------------------------------
// Options they share: `zone` is the material, `ao` the share of light that reaches the place (a number, or a function where it says so),
// `part` the moving part, and `mirror` draws the other side of the car too.

const asFunction = x => (typeof x === 'function' ? x : () => x);

// The cells [a, b, c, d] of a grid of vertices numbered from `first`, row after row: a in one row, b below it in the next, c and d
// one column further. A closed direction runs on from its last line to its first. `stride` is the number of vertices at each point.
function* cells(first, rows, across, { closedRows = false, closedColumns = false, stride = 1 } = {}) {
  const id = (i, j) => first + stride * (i % rows * across + j % across);
  for (let i = 0; i < (closedRows ? rows : rows - 1); i++) {
    for (let j = 0; j < (closedColumns ? across : across - 1); j++) yield [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
  }
}

// A grid over a surface at the parameters us and vs.
function emitSurface(mesh, surface, us, vs, { zone, ao = 1, flip = false, mirror = true }) {
  const vStart = mesh.vertexCount, iStart = mesh.i.length, ids = new Map();
  const vertex = (i, j) => {
    const key = i * vs.length + j;
    if (!ids.has(key)) {
      const { p, n } = surface.frame(us[i], vs[j]);
      ids.set(key, mesh.v(p, flip ? vScale(n, -1) : n, zone, ao, us[i], vs[j]));
    }
    return ids.get(key);
  };
  for (let i = 0; i + 1 < us.length; i++) for (let j = 0; j + 1 < vs.length; j++) mesh.quad(vertex(i, j), vertex(i + 1, j), vertex(i + 1, j + 1), vertex(i, j + 1));
  if (mirror) mesh.mirrorRange(vStart, iStart);
}

// Rows over a surface that need not have the same number of points: `across(u)` gives the parameters v of a row, `ao(u, v)` its shade.
function emitRows(mesh, surface, us, across, { zone, ao }) {
  const vStart = mesh.vertexCount, iStart = mesh.i.length;
  let last = [], lastFirst;
  for (const u of us) {
    const row = across(u), first = mesh.vertexCount;
    for (const v of row) {
      const { p, n } = surface.frame(u, v);
      mesh.v(p, n, zone, ao(u, v), u, v);
    }
    for (let i = 0, j = 0; last.length && (i + 1 < last.length || j + 1 < row.length);) {
      if (j + 1 === row.length || (i + 1 < last.length && last[i] + last[i + 1] < row[j] + row[j + 1])) mesh.tri(lastFirst + i, first + j, lastFirst + ++i);
      else mesh.tri(lastFirst + i, first + j, first + ++j);
    }
    last = row;
    lastFirst = first;
  }
  mesh.mirrorRange(vStart, iStart);
}

// Direction of a row of points at i: the chord between the points that lie `reach` along the row to either side.
function directionAt(points, i, reach, closed) {
  const n = points.length;
  const walk = step => {
    let left = reach, a = i;
    for (let j = 1; j < n; j++) {
      if (!closed && (a + step < 0 || a + step >= n)) break;
      const b = (a + step + n) % n, length = vLen(vSub(points[b], points[a]));
      if (length >= left) return vLerp(points[a], points[b], left / length);
      left -= length;
      a = b;
    }
    return points[a];
  };
  return vNorm(vSub(walk(1), walk(-1)));
}

// The rolled edge of a cut surface: a quarter circle of radius `rollR` in `rollSegs` steps, then `depth` straight down in `depthSegs`.
// `pts` are stations { u, v } on the surface that have it on their left. The radius may be a function of the point. The inside takes
// `innerZone`, and the shade goes from `aoStart` to `aoEnd`.
function emitTrimFlange(mesh, surface, { pts, closed }, { rollR = .008, depth = .045, rollSegs = 4, depthSegs = 2, zone = 0, innerZone = zone, aoStart = 1, aoEnd = .25, mirror = true }) {
  const vStart = mesh.vertexCount, iStart = mesh.i.length, radius = asFunction(rollR);
  // Out into the opening and down, in radii; share of the depth; how far the normal still looks up.
  const profile = [
    ...Array.from({ length: rollSegs + 1 }, (_, k) => { const a = k / rollSegs * (Math.PI / 2); return [Math.sin(a), 1 - Math.cos(a), 0, Math.cos(a)]; }),
    ...Array.from({ length: depthSegs }, (_, k) => [1, 1, (k + 1) / depthSegs, 0]),
  ];
  const frames = pts.map(({ u, v }) => surface.frame(u, v)), line = frames.map(f => f.p);
  frames.forEach(({ p, n }, i) => {
    const r = radius(p);
    // Two stations can be microns apart, so the direction is taken over a longer stretch.
    const out = vNorm(vCross(directionAt(line, i, Math.max(.002, 3.5 * r), closed), n));
    profile.forEach(([across, down, share, up], k) => {
      const at = vSub(vAdd(p, vScale(out, across * r)), vScale(n, down * r + share * depth));
      mesh.v(at, vNorm(vAdd(vScale(out, across), vScale(n, up))), k > .6 * rollSegs ? innerZone : zone, lerp(aoStart, aoEnd, k / (rollSegs + depthSegs)));
    });
  });
  for (const [a, b, c, d] of cells(vStart, pts.length, profile.length, { closedRows: closed })) mesh.quad(a, d, c, b);
  if (mirror) mesh.mirrorRange(vStart, iStart);
}

// A turned part in `segments` steps. Its profile is a list of { r, a, sharp }: r from the axis and a along it, which is 's' or 'h'.
// The normals break at a sharp point. `squishFn(p, n)` may move every point and its normal.
function emitRevolve(mesh, centre, axis, profile, segments, { zone = 0, ao = 1, part, mirror = false, closedProfile = true, squishFn }) {
  const vStart = mesh.vertexCount, iStart = mesh.i.length, path = closedProfile ? [...profile, profile[0]] : profile;
  const place = axis === 's' ? (x, y, a) => [a, x, y] : (x, y, a) => [x, y, a];
  let start = 0;
  for (let end = 1; end < path.length; end++) {
    if (!path[end].sharp && end + 1 < path.length) continue;
    const run = path.slice(start, end + 1), first = mesh.vertexCount;
    start = end;
    const normals = run.map((p, k) => {
      const before = run[k - 1] ?? p, after = run[k + 1] ?? p, dr = after.r - before.r, da = after.a - before.a, length = Math.hypot(dr, da) || 1;
      return [da / length, -dr / length];
    });
    for (let i = 0; i < segments; i++) {
      const phi = TAU * (i / segments), c = Math.cos(phi), s = Math.sin(phi);
      run.forEach(({ r, a }, k) => {
        const [nr, na] = normals[k], p = vAdd(centre, place(r * c, r * s, a)), n = place(nr * c, nr * s, na);
        squishFn?.(p, n);
        mesh.v(p, n, zone, ao, i / segments, k / (run.length - 1), part);
      });
    }
    for (const cell of cells(first, segments, run.length, { closedRows: true })) mesh.quad(...cell);
  }
  if (mirror) mesh.mirrorRange(vStart, iStart);
}

// Tangent t, and two directions n and b across it, at every point of a line. They turn with the line but not about it.
function sweepFrames(line, up) {
  const tangents = line.map((_, i) => vNorm(vSub(line[Math.min(line.length - 1, i + 1)], line[Math.max(0, i - 1)])));
  const [t] = tangents, b = vNorm(vCross(t, Math.abs(vDot(t, up)) > .92 ? [1, 0, 0] : up)), frames = [{ t, n: vNorm(vCross(b, t)), b }];
  for (const t of tangents.slice(1)) {
    const last = frames.at(-1), axis = vCross(last.t, t), sine = vLen(axis);
    if (sine < 1e-8) { frames.push({ ...last, t }); continue; }
    const n = vNorm(rotated(last.n, vScale(axis, 1 / sine), Math.atan2(sine, vDot(last.t, t))));
    frames.push({ t, n, b: vNorm(vCross(t, n)) });
  }
  return frames;
}

// A section swept along a line. `section(t, phi, i)` gives its point [x, y] at the share t of the line's points and the angle phi, which
// must run anticlockwise: x points along refUp, y to the side. `tapered` lets the normals follow a section that changes on the way.
function emitSweep(mesh, spine, section, { nSect = 16, zone = 0, ao = 1, mirror = true, tapered = false, capStart = true, capEnd = true, refUp = [0, 0, 1] }) {
  const vStart = mesh.vertexCount, iStart = mesh.i.length, last = spine.length - 1, frames = sweepFrames(spine, refUp);
  const beside = k => [(k + nSect - 1) % nSect, (k + 1) % nSect];
  const sections = spine.map((_, i) => Array.from({ length: nSect }, (_, k) => section(i / last, k / nSect * TAU, i)));
  const rings = sections.map((points, i) => points.map(([x, y]) => vAdd(vAdd(spine[i], vScale(frames[i].n, x)), vScale(frames[i].b, y))));
  const normal = (i, k) => {
    const [before, after] = beside(k);
    if (tapered) return vCross(vSub(rings[i][after], rings[i][before]), vSub(rings[Math.min(i + 1, last)][k], rings[Math.max(i - 1, 0)][k]));
    const a = sections[i][before], b = sections[i][after], length = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
    return vAdd(vScale(frames[i].n, (b[1] - a[1]) / length), vScale(frames[i].b, -(b[0] - a[0]) / length));
  };
  rings.forEach((ring, i) => ring.forEach((p, k) => mesh.v(p, vNorm(normal(i, k)), zone, ao, i / last, k / nSect)));
  for (const [a, b, c, d] of cells(vStart, spine.length, nSect, { closedColumns: true })) mesh.quad(a, d, c, b);
  const cap = (i, out) => {
    const [hub, ...rim] = [spine[i], ...rings[i]].map(p => mesh.v(p, out, zone, .85 * ao, i ? 1 : 0));
    rim.forEach((id, k) => mesh.tri(hub, id, rim[(k + 1) % nSect]));
  };
  if (capStart) cap(0, vScale(frames[0].t, -1));
  if (capEnd) cap(last, frames[last].t);
  if (mirror) mesh.mirrorRange(vStart, iStart);
}

// A turned rod from a to b. One row is [fraction along, radius].
function emitRod(mesh, a, b, rows, opts) {
  emitSweep(mesh, rows.map(([t]) => vLerp(a, b, t)), (_, phi, i) => [rows[i][1] * Math.cos(phi), rows[i][1] * Math.sin(phi)], opts);
}

// Normal at (i, j) of rows of points, from the directions of its row and its column.
function latticeNormal(rows, i, j) {
  const at = (i, j) => rows[clamp(i, 0, rows.length - 1)][clamp(j, 0, rows[0].length - 1)], p = rows[i][j];
  return vCross(bisector(at(i - 1, j), p, at(i + 1, j)), bisector(at(i, j - 1), p, at(i, j + 1)));
}

// A surface through rows of points, or of { p, n } where some normals are prescribed. `flip` turns the others over, and a
// collapsed end of the last row takes its normal from the row before. `onAxis` keeps the first row flat across w = 0. `ao` may be a
// function of the point and its row and column.
function emitLattice(mesh, rows, { normal = latticeNormal, flip = false, onAxis = false, zone, ao = 1, part, mirror = true }) {
  const vStart = mesh.vertexCount, iStart = mesh.i.length, points = rows.map(row => row.map(q => q.p ?? q)), shade = asFunction(ao);
  rows.forEach((row, i) => row.forEach((q, j) => {
    let n = q.n ?? normal(points, i, j);
    if (vLen(n) <= 1e-14) n = normal(points, i - 1, j);
    if (onAxis && i === 0) n[1] = 0;
    mesh.v(points[i][j], flip && !q.n ? vScale(n, -1) : n, zone, shade(points[i][j], i, j), 0, 0, part);
  }));
  for (const [a, b, c, d] of cells(vStart, rows.length, rows[0].length)) if (flip) mesh.quad(a, d, c, b); else mesh.quad(a, b, c, d);
  if (mirror) mesh.mirrorRange(vStart, iStart);
}

// A closed body through sections across the car, each a ring of points that runs anticlockwise in [w, h], with flat ends.
function emitStationLoft(mesh, rings, zone, ao) {
  const count = rings[0].length;
  let last;
  rings.forEach((ring, i) => {
    const side = ring.map((p, j) => {
      const along = bisector(rings[Math.max(0, i - 1)][j], p, rings[Math.min(i + 1, rings.length - 1)][j]);
      const around = bisector(ring.at(j - 1), p, ring[(j + 1) % count]);
      return mesh.v(p, vNorm(vCross(around, along)), zone, ao);
    });
    if (last) side.forEach((id, j) => mesh.quad(last.at(j - 1), last[j], id, side.at(j - 1)));
    last = side;
    if (i > 0 && i < rings.length - 1) return;
    const [hub, ...rim] = [vScale(ring.reduce(vAdd), 1 / count), ...ring].map(p => mesh.v(p, [i ? 1 : -1, 0, 0], zone, ao));
    if (i === 0) rim.reverse();
    rim.forEach((id, j) => mesh.tri(hub, rim.at(j - 1), id));
  });
}

// A plate of even thickness about a surface, with its four edges. `ao` may be a function of (u, v).
function emitThickSurface(mesh, surface, us, vs, thickness, { zone, ao = 1, mirror = true }) {
  const vStart = mesh.vertexCount, iStart = mesh.i.length, nu = us.length, nv = vs.length, shade = asFunction(ao), grid = [];
  for (const u of us) for (const v of vs) {
    const { p, n } = surface.frame(u, v), top = vAdd(p, vScale(n, thickness / 2)), bottom = vSub(p, vScale(n, thickness / 2));
    mesh.v(top, n, zone, shade(u, v), u, v);
    mesh.v(bottom, vScale(n, -1), zone, .8 * shade(u, v), u, v);
    grid.push({ top, bottom, n });
  }
  for (const [a, b, c, d] of cells(vStart, nu, nv, { stride: 2 })) {
    mesh.quad(a, b, c, d);
    mesh.quad(a + 1, d + 1, c + 1, b + 1);
  }
  // One edge: `count` points of the grid from `first`, `step` apart, with the plate on their left, or on their right if `reverse`.
  const rim = (first, step, count, reverse) => {
    const start = mesh.vertexCount, at = t => grid[first + step * clamp(t, 0, count - 1)];
    for (let t = 0; t < count; t++) {
      const { top, bottom, n } = at(t), along = vNorm(vSub(at(t + 1).top, at(t - 1).top));
      const out = vNorm(vCross(reverse ? vScale(along, -1) : along, n));
      mesh.v(top, out, zone, .85);
      mesh.v(bottom, out, zone, .75);
    }
    for (const [a, b, c, d] of cells(start, count, 2)) if (reverse) mesh.quad(a, b, c, d); else mesh.quad(a, d, c, b);
  };
  rim(0, nv, nu, false);
  rim(nv - 1, nv, nu, true);
  rim(0, 1, nv, true);
  rim((nu - 1) * nv, 1, nv, false);
  if (mirror) mesh.mirrorRange(vStart, iStart);
}

export { TAU, clamp, lerp, sstep, sstep5, linspace, vAdd, vSub, vScale, vDot, vCross, vLen, vNorm, vLerp, chordLengths, bisector, splineTangent, bezier, CubicSpline1D, pchipPts, cubicPts, columns, sdfPolygon, BicubicSurface, analyticSurface, CarMesh, emitSurface, emitRows, emitTrimFlange, emitRevolve, emitSweep, emitRod, emitLattice, emitStationLoft, emitThickSurface };
