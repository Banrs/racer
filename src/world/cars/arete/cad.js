// Numbers, vectors, curves, surfaces and the mesh that the parts of the car are made with.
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

// ---- Curves ---------------------------------------------------------------------------------------------------------

// Distance along a row of 2D or 3D points, at each of them.
function chordLengths(points) {
  const arc = [0];
  for (let i = 1; i < points.length; i++) arc.push(arc[i - 1] + Math.hypot(...points[i].map((x, k) => x - points[i - 1][k])));
  return arc;
}

function splineTangent(a, b, c) {
  const l = vSub(b, a), r = vSub(c, b);
  return vNorm(vAdd(vScale(l, vDot(r, r)), vScale(r, vDot(l, l))));
}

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
    this.i = [];
    this.curPart = 0;
  }
  get vertexCount() { return this.zone.length; }
  // Position and normal of a vertex, as [s, w, h].
  point(id) { return [this.p[3 * id + 2], this.p[3 * id], this.p[3 * id + 1]]; }
  normal(id) { return [this.n[3 * id + 2], this.n[3 * id], this.n[3 * id + 1]]; }

  // Adds a vertex and returns its number. The normal may have any length.
  v(p, n, zone, ao = 1, part = this.curPart) {
    const [ns, nw, nh] = vNorm(n);
    this.p.push(p[1], p[2], p[0]);
    this.n.push(nw, nh, ns);
    this.zone.push(zone);
    this.ao.push(ao);
    this.part.push(part);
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
    const [hub, ...ids] = [centre, ...rim].map(p => this.v(p, normal, zone, ao, part));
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

export { TAU, clamp, lerp, sstep, sstep5, linspace, vAdd, vSub, vScale, vDot, vCross, vLen, vNorm, chordLengths, splineTangent, CubicSpline1D, pchipPts, BicubicSurface, CarMesh };
