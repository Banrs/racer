// RB17 spline evaluation, trimming and mesh construction.
// Authoring Car Frame: [s, w, h] in metres (s = aft from wheelbase midpoint, w = right, h = up).
// Emits directly into Alpenglow MODEL frame: [x = w, y = h, z = s] (det = +1, right-handed).

const TAU = Math.PI * 2;
const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
const lerp = (a, b, t) => a + (b - a) * t;
const sstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const sstep5 = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * t * (10 + t * (-15 + 6 * t)); };
// ---- 3D vector helpers (Car Frame [s, w, h]) -------------------------------------------------------
const vAdd = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const vSub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const vScale = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
const vDot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vCross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const vLen = (a) => Math.hypot(a[0], a[1], a[2]);
const vNorm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const vLerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

// Cumulative chord length for a sequence of 2D or 3D stations.
function chordLengths(points) {
  const arc = [0];
  for (let i = 1; i < points.length; i++) {
    const prev = points[i - 1];
    arc.push(arc[i - 1] + Math.hypot(...points[i].map((x, k) => x - prev[k])));
  }
  return arc;
}

// Equal weight for both directions, including one-sided endpoints.
const bisector = (a, b, c) => vAdd(vNorm(vSub(b, a)), vNorm(vSub(c, b)));

// Three-point derivative for uneven spacing. A long span beside a
// rolled edge should have less influence on the edge normal.
function splineTangent(a, b, c) {
  const l = vSub(b, a), r = vSub(c, b);
  return vNorm(vAdd(vScale(l, vDot(r, r)), vScale(r, vDot(l, l))));
}

function linspace(a, b, n) {
  const out = new Array(n);
  if (n <= 1) { out[0] = a; return out; }
  const inv = 1 / (n - 1);
  for (let i = 0; i < n; i++) out[i] = a + (b - a) * (i * inv);
  return out;
}

// ---- 1D C1 PCHIP & Natural Cubic Spline interpolators ----------------------------------------------
function splineSegment(xs, x) {
  const n = xs.length;
  if (x <= xs[0]) return 0;
  if (x >= xs[n - 1]) return n - 2;
  let lo = 0, hi = n - 2;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (xs[mid] <= x) lo = mid; else hi = mid - 1; }
  return lo;
}

// PCHIP is shape-preserving (monotone on monotone segments -> zero overshoot or artificial ripples).
class Pchip1D {
  constructor(xs, ys) {
    this.xs = xs.slice();
    this.ys = ys.slice();
    const n = xs.length;
    const h = new Float64Array(n - 1);
    const d = new Float64Array(n - 1);
    for (let i = 0; i < n - 1; i++) { h[i] = xs[i + 1] - xs[i]; d[i] = (ys[i + 1] - ys[i]) / h[i]; }
    const m = new Float64Array(n);
    if (n === 2) { m[0] = m[1] = d[0]; } else {
      for (let i = 1; i < n - 1; i++) {
        if (d[i - 1] * d[i] > 0) {
          const w1 = 2 * h[i] + h[i - 1], w2 = h[i] + 2 * h[i - 1];
          m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
        } else m[i] = 0;
      }
      const endSlope = (h0, h1, d0, d1) => {
        let s = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
        if (Math.sign(s) !== Math.sign(d0)) return 0;
        if (Math.sign(d0) !== Math.sign(d1) && Math.abs(s) > Math.abs(3 * d0)) return 3 * d0;
        return s;
      };
      m[0] = endSlope(h[0], h[1], d[0], d[1]);
      m[n - 1] = endSlope(h[n - 2], h[n - 3], d[n - 2], d[n - 3]);
    }
    this.h = h; this.m = m;
  }
  eval(x) {
    const xs = this.xs, ys = this.ys;
    if (x <= xs[0]) return ys[0] + this.m[0] * (x - xs[0]);
    if (x >= xs[xs.length - 1]) return ys[ys.length - 1] + this.m[ys.length - 1] * (x - xs[xs.length - 1]);
    const i = splineSegment(xs, x), hi = this.h[i], t = (x - xs[i]) / hi, t2 = t * t, t3 = t2 * t;
    return (2 * t3 - 3 * t2 + 1) * ys[i] + (t3 - 2 * t2 + t) * hi * this.m[i]
      + (-2 * t3 + 3 * t2) * ys[i + 1] + (t3 - t2) * hi * this.m[i + 1];
  }
  deriv(x) {
    const xs = this.xs, ys = this.ys;
    if (x <= xs[0]) return this.m[0];
    if (x >= xs[xs.length - 1]) return this.m[ys.length - 1];
    const i = splineSegment(xs, x), hi = this.h[i], t = (x - xs[i]) / hi, t2 = t * t;
    return ((6 * t2 - 6 * t) * (ys[i] - ys[i + 1]) / hi) + (3 * t2 - 4 * t + 1) * this.m[i] + (3 * t2 - 2 * t) * this.m[i + 1];
  }
}

// Natural or clamped C2 cubic spline for the body rails.
class CubicSpline1D {
  constructor(xs, ys, d0 = null, d1 = null) {
    this.xs = xs.slice();
    this.ys = ys.slice();
    const n = xs.length;
    const h = new Float64Array(n - 1);
    for (let i = 0; i < n - 1; i++) h[i] = xs[i + 1] - xs[i];
    const a = new Float64Array(n), b = new Float64Array(n), c = new Float64Array(n), r = new Float64Array(n);
    if (d0 === null) { b[0] = 1; r[0] = 0; } else { b[0] = 2 * h[0]; c[0] = h[0]; r[0] = 6 * ((ys[1] - ys[0]) / h[0] - d0); }
    if (d1 === null) { b[n - 1] = 1; r[n - 1] = 0; } else { a[n - 1] = h[n - 2]; b[n - 1] = 2 * h[n - 2]; r[n - 1] = 6 * (d1 - (ys[n - 1] - ys[n - 2]) / h[n - 2]); }
    for (let i = 1; i < n - 1; i++) {
      a[i] = h[i - 1]; b[i] = 2 * (h[i - 1] + h[i]); c[i] = h[i];
      r[i] = 6 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1]);
    }
    // Thomas tridiagonal solve
    for (let i = 1; i < n; i++) { const w = a[i] / b[i - 1]; b[i] -= w * c[i - 1]; r[i] -= w * r[i - 1]; }
    const M = new Float64Array(n);
    M[n - 1] = r[n - 1] / b[n - 1];
    for (let i = n - 2; i >= 0; i--) M[i] = (r[i] - c[i] * M[i + 1]) / b[i];
    this.h = h; this.M = M;
  }
  eval(x) {
    const xs = this.xs, ys = this.ys, n = xs.length;
    if (x < xs[0]) return ys[0] + this.deriv(xs[0]) * (x - xs[0]);
    if (x > xs[n - 1]) return ys[n - 1] + this.deriv(xs[n - 1]) * (x - xs[n - 1]);
    const i = splineSegment(xs, x), hi = this.h[i], dx0 = xs[i + 1] - x, dx1 = x - xs[i];
    return (this.M[i] * dx0 * dx0 * dx0 + this.M[i + 1] * dx1 * dx1 * dx1) / (6 * hi)
      + (ys[i] / hi - this.M[i] * hi / 6) * dx0 + (ys[i + 1] / hi - this.M[i + 1] * hi / 6) * dx1;
  }
  deriv(x) {
    const xs = this.xs, ys = this.ys, n = xs.length;
    const xc = clamp(x, xs[0], xs[n - 1]);
    const i = splineSegment(xs, xc), hi = this.h[i], dx0 = xs[i + 1] - xc, dx1 = xc - xs[i];
    return (-this.M[i] * dx0 * dx0 + this.M[i + 1] * dx1 * dx1) / (2 * hi)
      + (ys[i + 1] - ys[i]) / hi - (this.M[i + 1] - this.M[i]) * hi / 6;
  }
}

// Convenience: build a 1D spline from [[x, y], ...] pairs
const pchipPts = (pts) => new Pchip1D(pts.map((p) => p[0]), pts.map((p) => p[1]));
const cubicPts = (pts, d0 = null, d1 = null) => new CubicSpline1D(pts.map((p) => p[0]), pts.map((p) => p[1]), d0, d1);

// Each parameter of a spline owns its small Cox-de Boor workspace. Only the evaluated
// frame leaves the spline. This avoids allocating a triangular table at every mesh vertex.
function basisWorkspace() {
  const vector = () => new Float64Array(4);
  return { span: 0, N: vector(), dN: vector(), left: vector(), right: vector() };
}

function cubicBasis(knots, u, basis) {
  const degree = 3;
  const n = knots.length - degree - 1;
  const u0 = knots[degree], u1 = knots[n];
  u = clamp(u, u0, u1);
  let span;
  if (u >= u1) {
    span = n - 1;
    while (span > degree && knots[span] >= u1) span--;
  } else {
    let lo = degree, hi = n;
    while (lo < hi - 1) {
      const mid = (lo + hi) >> 1;
      if (u < knots[mid]) hi = mid; else lo = mid;
    }
    span = lo;
  }
  // A single row of Cox-de Boor suffices. On the final pass the
  // derivative uses the difference of adjacent scaled quadratics.
  const { N, dN, left, right } = basis;
  N[0] = 1;
  for (let j = 1; j <= degree; j++) {
    left[j] = u - knots[span + 1 - j];
    right[j] = knots[span + j] - u;
    let saved = 0, prev = 0;
    for (let r = 0; r < j; r++) {
      const width = right[r + 1] + left[j - r];
      const q = width > 1e-14 ? N[r] / width : 0;
      N[r] = saved + right[r + 1] * q;
      saved = left[j - r] * q;
      if (j === degree) dN[r] = degree * (prev - q);
      prev = q;
    }
    N[j] = saved;
    if (j === degree) dN[j] = degree * prev;
  }
  basis.span = span;
  return basis;
}

// Tensor product of two cubic B-spline bases. The 4 x 4 neighbourhood
// reads consecutive [s, w, h] triples along v. Keep doubles up to emission.
class BicubicSurface {
  constructor({ ku, kv, points }) {
    this.ku = ku;
    this.kv = kv;
    this.stride = 3 * (kv.length - 4);
    if (points.length !== this.stride * (ku.length - 4)) throw new Error('Invalid bicubic control grid');
    this.points = points;
    this.domain = [ku[3], ku.at(-4), kv[3], kv.at(-4)];
    this._u = basisWorkspace();
    this._v = basisWorkspace();
  }
  frame(u, v) {
    const bu = cubicBasis(this.ku, u, this._u);
    const bv = cubicBasis(this.kv, v, this._v);
    const g = this.points;
    const start = (bu.span - 3) * this.stride + 3 * (bv.span - 3);
    let x = 0, y = 0, z = 0, sw = 0;
    let ux = 0, uy = 0, uz = 0, usw = 0;
    let vx = 0, vy = 0, vz = 0, vsw = 0;
    for (let i = 0; i < 4; ++i) {
      let k = start + i * this.stride;
      for (let j = 0; j < 4; ++j, k += 3) {
        const b0 = bu.N[i] * bv.N[j], bU = bu.dN[i] * bv.N[j], bV = bu.N[i] * bv.dN[j];
        const a = g[k], b = g[k + 1], c = g[k + 2];
        x += a * b0; y += b * b0; z += c * b0; sw += b0;
        ux += a * bU; uy += b * bU; uz += c * bU; usw += bU;
        vx += a * bV; vy += b * bV; vz += c * bV; vsw += bV;
      }
    }
    // Normalize the partition and its derivatives together, including at repeated knots.
    const inv = 1 / (sw || 1), px = x * inv, py = y * inv, pz = z * inv;
    const su = [(ux - usw * px) * inv, (uy - usw * py) * inv, (uz - usw * pz) * inv];
    const sv = [(vx - vsw * px) * inv, (vy - vsw * py) * inv, (vz - vsw * pz) * inv];
    const n = vNorm(vCross(su, sv));
    return { p: [px, py, pz], su, sv, n };
  }
}

// A scalar field z(x, y) as a uniform bicubic B-spline (C2 everywhere): coefficient (i, j) sits at
// (x0 + (i - 1) dx, y0 + (j - 1) dy), so the field is defined on [x0, x0 + (nx - 3) dx] x [y0, y0 + (ny - 3) dy]
// and held at the border value outside.
class UniformField {
  constructor(spec) {
    this.x0 = spec.s0; this.dx = spec.ds; this.nx = spec.ns;
    this.y0 = spec.w0; this.dy = spec.dw; this.ny = spec.nw;
    this.c = Float64Array.from(spec.c);
  }
  eval(x, y) {
    let fx = (x - this.x0) / this.dx, fy = (y - this.y0) / this.dy;
    const mx = this.nx - 3 - 1e-9, my = this.ny - 3 - 1e-9;
    fx = fx < 0 ? 0 : fx > mx ? mx : fx;
    fy = fy < 0 ? 0 : fy > my ? my : fy;
    const ix = Math.floor(fx), iy = Math.floor(fy), tx = fx - ix, ty = fy - iy;
    const ux = 1 - tx, uy = 1 - ty;
    const bx0 = ux * ux * ux / 6, bx1 = (3 * tx * tx * tx - 6 * tx * tx + 4) / 6, bx2 = (-3 * tx * tx * tx + 3 * tx * tx + 3 * tx + 1) / 6, bx3 = tx * tx * tx / 6;
    const by0 = uy * uy * uy / 6, by1 = (3 * ty * ty * ty - 6 * ty * ty + 4) / 6, by2 = (-3 * ty * ty * ty + 3 * ty * ty + 3 * ty + 1) / 6, by3 = ty * ty * ty / 6;
    const c = this.c, ny = this.ny;
    let k = ix * ny + iy;
    const r0 = c[k] * by0 + c[k + 1] * by1 + c[k + 2] * by2 + c[k + 3] * by3; k += ny;
    const r1 = c[k] * by0 + c[k + 1] * by1 + c[k + 2] * by2 + c[k + 3] * by3; k += ny;
    const r2 = c[k] * by0 + c[k + 1] * by1 + c[k + 2] * by2 + c[k + 3] * by3; k += ny;
    const r3 = c[k] * by0 + c[k + 1] * by1 + c[k + 2] * by2 + c[k + 3] * by3;
    return r0 * bx0 + r1 * bx1 + r2 * bx2 + r3 * bx3;
  }
}

// Sample tangents and normals by central differences on fn(u, v) -> [s, w, h].
function analyticSurface(fn, du = 1e-4, dv = 1e-4) {
  return {
    frame(u, v) {
      const p = fn(u, v);
      const pu1 = fn(u + du, v), pu0 = fn(u - du, v);
      const pv1 = fn(u, v + dv), pv0 = fn(u, v - dv);
      const su = [(pu1[0] - pu0[0]) / (2 * du), (pu1[1] - pu0[1]) / (2 * du), (pu1[2] - pu0[2]) / (2 * du)];
      const sv = [(pv1[0] - pv0[0]) / (2 * dv), (pv1[1] - pv0[1]) / (2 * dv), (pv1[2] - pv0[2]) / (2 * dv)];
      let cr = vCross(su, sv);
      if (vLen(cr) < 1e-10) {
        // At a collapsed end (e.g. a pointed lens) one partial vanishes.
        // Use the limiting tangent plane from an adjacent non-collapsed cell.
        let area = vLen(cr);
        for (const i of [-1, 1]) for (const j of [-1, 1]) {
          const a = u + i * du, b = v + j * dv;
          const next = vCross(vSub(fn(a + du, b), fn(a - du, b)),
            vSub(fn(a, b + dv), fn(a, b - dv)));
          const size = vLen(next) / (4 * du * dv);
          if (size > area) { cr = next; area = size; }
        }
      }
      return { p, su, sv, n: vNorm(cr) };
    },
  };
}

// Exact signed distance to an arbitrary closed 2D polygon poly = [[x0,y0], ...] (> 0 outside, < 0 inside).
function sdfPolygon(x, y, poly) {
  const n = poly.length;
  let d2 = Infinity, inside = false;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = poly[i][0], yi = poly[i][1], xj = poly[j][0], yj = poly[j][1];
    const ex = xj - xi, ey = yj - yi, wx = x - xi, wy = y - yi;
    const t = clamp((wx * ex + wy * ey) / (ex * ex + ey * ey || 1), 0, 1);
    const bx = wx - ex * t, by = wy - ey * t;
    const dist2 = bx * bx + by * by;
    if (dist2 < d2) d2 = dist2;
    if (((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi)) inside = !inside;
  }
  const d = Math.sqrt(d2);
  return inside ? -d : d;
}

// ---- CarMesh: Direct emitter into Alpenglow MODEL frame (with exact analytical normals) ------------
// build() winds every face to agree with its vertex normals; winding in `i` matters only to code reading it back first.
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
  // A vertex read back in the car frame [s, w, h].
  point(id) { return [this.p[3 * id + 2], this.p[3 * id], this.p[3 * id + 1]]; }
  normal(id) { return [this.n[3 * id + 2], this.n[3 * id], this.n[3 * id + 1]]; }

  // Add vertex in Car Frame [s, w, h] with unit normal [ns, nw, nh]
  // Converted to MODEL frame: x = w, y = h, z = s (det = +1)
  v(p, n, zone, ao = 1, u = 0, v = 0, part = this.curPart) {
    this.p.push(p[1], p[2], p[0]);
    const nl = Math.hypot(n[0], n[1], n[2]) || 1;
    this.n.push(n[1] / nl, n[2] / nl, n[0] / nl);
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

  // A flat end: a fan from `centre` to the points of `rim`, all with one normal.
  fan(centre, rim, normal, zone, ao, { part, closed = false } = {}) {
    const hub = this.v(centre, normal, zone, ao, 0, 0, part), ids = rim.map(p => this.v(p, normal, zone, ao, 0, 0, part));
    for (let i = closed ? 0 : 1; i < ids.length; i++) this.tri(hub, ids[closed ? i : i - 1], ids[closed ? (i + 1) % ids.length : i]);
  }

  mirrored(fn) { const v = this.vertexCount, i = this.i.length; fn(); this.mirrorRange(v, i); }
  // Emit a mirrored copy of triangles/vertices added since vStart / iStart across w = 0 (MODEL x = 0)
  mirrorRange(vStart, iStart) {
    const vEnd = this.zone.length, iEnd = this.i.length;
    const offset = vEnd - vStart;
    for (let k = vStart; k < vEnd; k++) {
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

  // Turn the supplied normals to face away from refSwh.
  orientOutward(vStart, iStart, refSwh) {
    const rx = refSwh[1], ry = refSwh[2], rz = refSwh[0];
    let orientation = 0, alignment = 0;
    const p = this.p, ix = this.i;
    for (let t = iStart; t < ix.length; t += 3) {
      const a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
      const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
      const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      orientation += nx * ((p[a] + p[b] + p[c]) / 3 - rx) + ny * ((p[a + 1] + p[b + 1] + p[c + 1]) / 3 - ry) + nz * ((p[a + 2] + p[b + 2] + p[c + 2]) / 3 - rz);
      alignment += nx * (this.n[a] + this.n[b] + this.n[c]) + ny * (this.n[a + 1] + this.n[b + 1] + this.n[c + 1]) + nz * (this.n[a + 2] + this.n[b + 2] + this.n[c + 2]);
    }
    if (orientation < 0 ? alignment > 0 : alignment < 0) {
      for (let k = vStart * 3; k < this.n.length; k++) this.n[k] = -this.n[k];
    }
  }

  // Round onto the GPU grid first. A narrow triangle can collapse or
  // change winding. Write valid faces directly into the index buffer.
  indices(p, n) {
    const ix = this.i, out = new Uint32Array(ix.length);
    let used = 0;
    for (let t = 0; t < ix.length; t += 3) {
      const a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
      const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
      const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      if (!(nx * nx + ny * ny + nz * nz > 4e-20)) continue;
      const facing = nx * (n[a] + n[b] + n[c]) + ny * (n[a + 1] + n[b + 1] + n[c + 1]) + nz * (n[a + 2] + n[b + 2] + n[c + 2]);
      out[used++] = ix[t];
      out[used++] = ix[t + (facing < 0 ? 2 : 1)];
      out[used++] = ix[t + (facing < 0 ? 1 : 2)];
    }
    return used === out.length ? out : out.slice(0, used);
  }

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


// A loft with variable transverse spacing. The first and last sections
// can match another part exactly without carrying every trim sample along
// the whole panel. Advance the strip in parameter order, even at a fold.
function emitRows(mesh, surf, us, section, { flip = false, zone, ao = () => 1, coordinate }) {
  const start = mesh.vertexCount, first = mesh.i.length;
  let prev, base;
  for (const u of us) {
    const samples = section(u), next = mesh.vertexCount;
    const row = coordinate ? samples.map(v => coordinate(u, v)) : samples;
    for (const v of samples) {
      const { p, n } = surf.frame(u, v);
      mesh.v(p, flip ? vScale(n, -1) : n, zone, ao(u, v), u, v);
    }
    if (prev) {
      let i = 0, j = 0;
      while (i + 1 < prev.length || j + 1 < row.length) {
        if (j + 1 === row.length || (i + 1 < prev.length && prev[i] + prev[i + 1] < row[j] + row[j + 1])) {
          mesh.tri(base + i, next + j, base + i + 1);
          i++;
        } else {
          mesh.tri(base + i, next + j, next + j + 1);
          j++;
        }
      }
    }
    prev = row;
    base = next;
  }
  mesh.mirrorRange(start, first);
}

// Sample a parameter grid and keep trim(u, v, p) >= 0. A crossing is shared
// by both cells at a cut. The ordered boundary loops drive the return flanges.
function emitSurface(mesh, surf, us, vs, opts = {}) {
  const {
    trim = null, flip = false, zone = 0, ao = 1, part = mesh.curPart, mirror = true,
  } = opts;
  const nu = us.length, nv = vs.length;
  const vStart = mesh.vertexCount, iStart = mesh.i.length;
  // Most trims ignore the position, so the bisections evaluate a frame only for those that take it.
  const cut = trim && trim.length > 2 ? (u, v) => trim(u, v, surf.frame(u, v).p) : trim;

  const evalZone = typeof zone === 'function' ? zone : () => zone;
  const evalAo = typeof ao === 'function' ? ao : () => ao;

  const frames = trim ? new Array(nu * nv) : null;
  const fval = trim ? new Float64Array(nu * nv) : null;
  const vidx = new Int32Array(nu * nv).fill(-1);

  const addUV = (u, v, fr = null) => {
    const f = fr || surf.frame(u, v);
    const n = flip ? [-f.n[0], -f.n[1], -f.n[2]] : f.n;
    return mesh.v(f.p, n, evalZone(u, v, f.p, n), evalAo(u, v, f.p, n), u, v, part);
  };

  if (trim) {
    // A crossing at a grid corner belongs to every incident cell.
    const tol = opts.trimError ? 1e-6 : 1e-10;
    for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) {
      const k = i * nv + j, f = surf.frame(us[i], vs[j]);
      const distance = trim(us[i], vs[j], f.p);
      fval[k] = Math.abs(distance) < tol ? 0 : distance;
      if (fval[k] >= 0) frames[k] = f;
    }
  }

  const getGridVert = (i, j) => {
    const k = i * nv + j;
    if (vidx[k] < 0) vidx[k] = addUV(us[i], vs[j], frames?.[k]);
    return vidx[k];
  };

  // Edge intersection cache: deterministic root between grid vertices kA and kB
  const edgeCache = new Map();
  const boundarySegs = [];

  const bisectEdge = (iA, jA, iB, jB) => {
    const kA = iA * nv + jA, kB = iB * nv + jB;
    const key = kA < kB ? `${kA}:${kB}` : `${kB}:${kA}`;
    const hit = edgeCache.get(key);
    if (hit) return hit;
    let ua = us[iA], va = vs[jA], ub = us[iB], vb = vs[jB];
    // When a cut lands on a kept vertex, use that vertex as the root.
    // Cutting a second time either side leaves a sliver at the corner.
    const corner = (i, j) => ({ idx: getGridVert(i, j), u: us[i], v: vs[j] });
    if (fval[kA] === 0) return corner(iA, jA);
    if (fval[kB] === 0) return corner(iB, jB);
    // Ensure deterministic direction (lower key = a)
    if (kA > kB) { [ua, ub] = [ub, ua]; [va, vb] = [vb, va]; }
    const keepStart = fval[Math.min(kA, kB)] >= 0;
    let t0 = 0, t1 = 1;
    for (let it = 0; it < 17; it++) {
      const tm = 0.5 * (t0 + t1);
      const um = ua + (ub - ua) * tm, vm = va + (vb - va) * tm;
      const fm = cut(um, vm);
      if ((fm >= 0) === keepStart) t0 = tm; else t1 = tm;
    }
    const tm = 0.5 * (t0 + t1);
    const u = ua + (ub - ua) * tm, v = va + (vb - va) * tm;
    const idx = addUV(u, v);
    const rec = { idx, u, v };
    edgeCache.set(key, rec);
    return rec;
  };

  // Refine just the curved edge of a clipped cell, without inserting
  // rows across the rest of the canopy. The fan apex must be able to
  // see both new segments from the retained side of the trim.
  function splitPoint(i, j, apex, a, b) {
    const error = opts.trimError?.((a.u + b.u) / 2, (a.v + b.v) / 2);
    if (!error) return null;
    const du = b.u - a.u, dv = b.v - a.v;
    const midU = (a.u + b.u) / 2, midV = (a.v + b.v) / 2;
    const e = cut(midU, midV);
    if (Math.abs(e) <= error || Math.hypot(du, dv) < 4 * error) return null;
    // Intersect the perpendicular bisector with the actual implicit
    // edge, staying in this cell. Don't displace any shared grid edge.
    const sign = e < 0 ? 1 : -1;
    let lo = 0, hi = 1;
    const x = -dv * sign, y = du * sign;
    if (x) hi = Math.min(hi, ((x > 0 ? us[i + 1] : us[i]) - midU) / x);
    if (y) hi = Math.min(hi, ((y > 0 ? vs[j + 1] : vs[j]) - midV) / y);
    const value = t => sign * cut(midU + x * t, midV + y * t);
    if (value(hi) < 0) return null;
    for (let k = 0; k < 15; k++) {
      const t = (lo + hi) / 2;
      if (value(t) < 0) lo = t; else hi = t;
    }
    const u = midU + x * hi, v = midV + y * hi;
    const dx = mesh.uv[2 * apex] - u, dy = mesh.uv[2 * apex + 1] - v;
    if ((u - a.u) * dy <= (v - a.v) * dx || (b.u - u) * dy <= (b.v - v) * dx) return null;
    return { u, v, idx: addUV(u, v) };
  }

  // Corner order in the parameter plane is lower left, lower right,
  // upper right, upper left. Edge k connects corner k to corner k+1.
  const di = [0, 1, 1, 0], dj = [0, 0, 1, 1];
  function clippedCell(i, j, mask) {
    const corner = k => getGridVert(i + di[k & 3], j + dj[k & 3]);
    const edge = k => bisectEdge(i + di[k & 3], j + dj[k & 3], i + di[(k + 1) & 3], j + dj[(k + 1) & 3]);

    // Each fan has at most four faces. Discard repeated corners first.
    // A crossing exactly on a grid vertex can put the cut on the first
    // or last radial edge instead of the edge opposite the fan centre.
    const faces = [], chords = [];
    function fan(p, ...rim) {
      for (let k = 1; k < rim.length; k++) {
        const a = rim[k - 1], b = rim[k];
        if (a !== b && p !== a && p !== b) faces.push([p, a, b]);
      }
    }
    if (mask === 5 || mask === 10) {
      // Diagonally opposite corners: one connected hexagon.
      const cuts = [edge(0), edge(1), edge(2), edge(3)];
      if (mask === 10) cuts.push(cuts.shift());
      const [a, b, c, d] = cuts;
      const k = mask === 5 ? 0 : 1, p = corner(k), q = corner(k + 2);
      fan(p, a.idx, b.idx, q, c.idx, d.idx);
      chords.push([a, b], [c, d]);
    } else {
      // All twelve other cuts keep one consecutive run of corners.
      const kept = k => mask & (1 << (k & 3));
      let start = 0;
      while (!kept(start) || kept(start - 1)) start++;
      let end = start;
      while (kept(end + 1)) end++;
      const a = edge(end), b = edge(start - 1);
      const corners = [];
      for (let k = start; k <= end; k++) corners.push(corner(k));
      fan(...corners, a.idx, b.idx);
      chords.push([a, b]);
    }

    function refine(face, apex, a, b) {
      const m = splitPoint(i, j, apex, a, b);
      if (!m) { boundarySegs.push([a, b]); return; }
      face[0] = apex; face[1] = a.idx; face[2] = m.idx;
      const right = [apex, m.idx, b.idx];
      faces.push(right);
      refine(face, apex, a, m);
      refine(right, apex, m, b);
    }
    for (const [a, b] of chords) {
      if (a.idx === b.idx) continue;
      const face = faces.find(t => t.includes(a.idx) && t.includes(b.idx));
      if (face && opts.trimError) refine(face, face.find(id => id !== a.idx && id !== b.idx), a, b);
      else boundarySegs.push([a, b]);
    }
    for (const [p, q, r] of faces) mesh.tri(p, q, r);
  }

  for (let i = 0; i + 1 < nu; i++) for (let j = 0; j + 1 < nv; j++) {
    if (trim) {
      const k = i * nv + j;
      const mask = (fval[k] >= 0 ? 1 : 0) | (fval[k + nv] >= 0 ? 2 : 0)
        | (fval[k + nv + 1] >= 0 ? 4 : 0) | (fval[k + 1] >= 0 ? 8 : 0);
      if (!mask) continue;
      if (mask !== 15) { clippedCell(i, j, mask); continue; }
    }
    const a = getGridVert(i, j), b = getGridVert(i + 1, j), c = getGridVert(i + 1, j + 1), d = getGridVert(i, j + 1);
    mesh.tri(a, b, c);
    mesh.tri(a, c, d);
  }

  if (mirror) mesh.mirrorRange(vStart, iStart);

  // Chain boundary segments into ordered polylines (closed or open)
  const loops = chainBoundarySegments(boundarySegs);
  return { loops, vStart, iStart };
}

function chainBoundarySegments(segs) {
  if (!segs.length) return [];
  const nextOf = new Map();
  const incoming = new Set(), visited = new Set(), loops = [];
  for (const [a, b] of segs) {
    if (a.idx === b.idx) continue;
    nextOf.set(a.idx, b);
    incoming.add(b.idx);
  }
  // Start open chains at their free end. The rest are closed loops.
  for (const closed of [false, true]) for (const [a] of segs) {
    if (visited.has(a.idx) || (!closed && incoming.has(a.idx))) continue;
    const pts = [];
    for (let p = a; p && !visited.has(p.idx); p = nextOf.get(p.idx)) {
      visited.add(p.idx);
      pts.push(p);
    }
    if (pts.length >= (closed ? 3 : 2)) loops.push({ closed, pts });
  }
  return loops;
}

// ---- Rolled Hem / Beveled Flange Return along any boundary loop on a surface -----------------------
// Sweeps a smooth cross-section profile `[[intoHoleDist, inwardNormalDist], ...]` off a trim loop.
// Starts at [0, 0] tangent to parent surface -> crisp G1 highlight roll into suspension bays, louvres, arches!
// rollR may be a function of the boundary point [s, w, h], for a rim that is tight on one side and full on another.
function emitTrimFlange(mesh, surf, loop, opts = {}) {
  const {
    rollR = 0.008, depth = 0.045, rollSegs = 4, depthSegs = 2,
    zone = 0, innerZone = null, aoStart = 1.0, aoEnd = 0.25, mirror = true,
  } = opts;
  const pts = loop.pts;
  const n = pts.length;
  if (n < 2) return;
  const vStart = mesh.vertexCount, iStart = mesh.i.length;

  // Build profile stations for a unit roll: [offsetAlongInwardB, offsetAlongSurfNormal] in radii, plus the wall's
  // share of the depth. Starts at (0, 0) with normal = +N, rolls around a quarter circle, then drops to depth.
  const prof = [];
  for (let k = 0; k <= rollSegs; k++) {
    const a = (k / rollSegs) * (Math.PI * 0.5);
    prof.push({
      b: Math.sin(a),
      d: -(1 - Math.cos(a)),
      w: 0,
      nb: Math.sin(a),
      nd: Math.cos(a),
      t: k / (rollSegs + depthSegs),
      inWall: k > rollSegs * 0.6,
    });
  }
  for (let k = 1; k <= depthSegs; k++) {
    prof.push({
      b: 1,
      d: -1,
      w: k / depthSegs,
      nb: 1,
      nd: 0,
      t: (rollSegs + k) / (rollSegs + depthSegs),
      inWall: true,
    });
  }
  const radiusAt = typeof rollR === 'function' ? rollR : () => rollR;

  // Evaluate surface frames & smoothed boundary tangents
  const P = new Array(n), N = new Array(n), B = new Array(n);
  for (let i = 0; i < n; i++) {
    const fr = surf.frame(pts[i].u, pts[i].v);
    P[i] = fr.p;
    N[i] = fr.n;
  }
  for (let i = 0; i < n; i++) {
    // Consecutive cut points can be microns apart when two grid
    // crossings straddle a corner. Use a balanced chord measured in
    // arc length so that the offset cannot swap sides between them.
    const span = Math.max(.002, radiusAt(P[i]) * 3.5);
    const walk = step => {
      let left = span, a = i;
      for (let j = 1; j < n; j++) {
        if (!loop.closed && (a + step < 0 || a + step >= n)) break;
        const b = (a + step + n) % n;
        const length = vLen(vSub(P[b], P[a]));
        if (length >= left) return vLerp(P[a], P[b], left / length);
        left -= length;
        a = b;
      }
      return P[a];
    };
    const T = vNorm(vSub(walk(1), walk(-1)));
    // Kept surface is to the left of T; N x T points to the left (kept), so T x N points into the hole!
    B[i] = vNorm(vCross(T, N[i]));
  }

  const m = prof.length;
  const grid = new Int32Array(n * m);
  for (let i = 0; i < n; i++) {
    const p0 = P[i], n0 = N[i], b0 = B[i], r = radiusAt(p0);
    for (let k = 0; k < m; k++) {
      const pr = prof[k];
      const ob = pr.b * r, od = pr.d * r - pr.w * depth;
      const pos = [
        p0[0] + b0[0] * ob + n0[0] * od,
        p0[1] + b0[1] * ob + n0[1] * od,
        p0[2] + b0[2] * ob + n0[2] * od,
      ];
      // Outward normal of the rolled flange (points away from material, into opening)
      const nrm = vNorm([
        b0[0] * pr.nb + n0[0] * pr.nd,
        b0[1] * pr.nb + n0[1] * pr.nd,
        b0[2] * pr.nb + n0[2] * pr.nd,
      ]);
      const z = (pr.inWall && innerZone !== null) ? innerZone : zone;
      const ao = lerp(aoStart, aoEnd, pr.t);
      grid[i * m + k] = mesh.v(pos, nrm, z, ao);
    }
  }

  const iMax = loop.closed ? n : n - 1;
  for (let i = 0; i < iMax; i++) {
    const i2 = (i + 1) % n;
    for (let k = 0; k < m - 1; k++) {
      const a = grid[i * m + k], b = grid[i2 * m + k], c = grid[i2 * m + k + 1], d = grid[i * m + k + 1];
      mesh.quad(a, d, c, b);
    }
  }
  if (mirror) mesh.mirrorRange(vStart, iStart);
}

// Radii are perpendicular to the chosen axis and a is the axial distance.
// Sharp stations belong to both adjacent segments, with separate normals.
function emitRevolve(mesh, center, axis, profile, segments, opts = {}) {
  const { zone = 0, ao = 1, part = mesh.curPart, mirror = false, closedProfile = true,
    squishFn = null, meridian = radialNormal, ccw = false } = opts;
  const vStart = mesh.vertexCount, iStart = mesh.i.length;
  // The [s,h] section plane has its positive normal along -w.
  // Account for this and the direction of the authored [a,r] profile.
  const reverse = (axis === 'w') !== ccw;
  const path = closedProfile ? [...profile, profile[0]] : profile;
  let start = 0;
  for (let end = 1; end < path.length; ++end) {
    if (!path[end].sharp && end + 1 < path.length) continue;
    const seg = path.slice(start, end + 1), count = seg.length;
    start = end;
    const normals = seg.map((p, k) => meridian(seg[k - 1], p, seg[k + 1]));
    const base = mesh.vertexCount;
    for (let i = 0; i < segments; ++i) {
      const phi = TAU * (i / segments), c = Math.cos(phi), sn = Math.sin(phi);
      for (let k = 0; k < count; k++) {
        const { r, a } = seg[k], [nr, na] = normals[k];
        let p, n;
        if (axis === 'w') {
          p = [center[0] + r * c, center[1] + a, center[2] + r * sn];
          n = [nr * c, na, nr * sn];
        } else if (axis === 's') {
          p = [center[0] + a, center[1] + r * c, center[2] + r * sn];
          n = [na, nr * c, nr * sn];
        } else {
          p = [center[0] + r * c, center[1] + r * sn, center[2] + a];
          n = [nr * c, nr * sn, na];
        }
        if (squishFn) squishFn(p, n, phi, r, a);
        mesh.v(p, n, seg[k].zone ?? zone, seg[k].ao ?? ao, i / segments, k / (count - 1), part);
      }
    }
    for (let i = 0; i < segments; ++i) {
      const a = base + i * count, b = base + ((i + 1) % segments) * count;
      for (let k = 0; k < count - 1; ++k) {
        if (reverse) mesh.quad(a + k, a + k + 1, b + k + 1, b + k);
        else mesh.quad(a + k, b + k, b + k + 1, a + k + 1);
      }
    }
  }
  if (mirror) mesh.mirrorRange(vStart, iStart);
}

function radialNormal(prev, p, next) {
  const a = prev ?? p, b = next ?? p;
  const dr = b.r - a.r, da = b.a - a.a, len = Math.hypot(dr, da) || 1;
  return [da / len, -dr / len];
}

// Parallel transport keeps a section from twisting around the centreline.
// A constant section has a normal in its own plane. A taper also needs
// the longitudinal derivative of the skin at each angular sample.
function emitSweep(mesh, spine, sectionFn, opts = {}) {
  const { nSect = 16, zone = 0, ao = 1, part = mesh.curPart, mirror = true, tapered = false,
    capStart = true, capEnd = true, capShade = .85, refUp = [0, 0, 1] } = opts;
  const n = spine.length;
  if (n < 2) return;
  const vStart = mesh.vertexCount, iStart = mesh.i.length;
  const Ts = new Array(n), Ns = new Array(n), Bs = new Array(n);
  for (let i = 0; i < n; i++) {
    const p0 = spine[Math.max(0, i - 1)], p1 = spine[Math.min(n - 1, i + 1)];
    Ts[i] = vNorm(vSub(p1, p0));
  }
  const up = Math.abs(vDot(Ts[0], refUp)) > 0.92 ? [1, 0, 0] : refUp;
  Bs[0] = vNorm(vCross(Ts[0], up));
  Ns[0] = vNorm(vCross(Bs[0], Ts[0]));
  for (let i = 1; i < n; i++) {
    const axis = vCross(Ts[i - 1], Ts[i]);
    const sinA = vLen(axis);
    if (sinA < 1e-8) { Ns[i] = Ns[i - 1]; Bs[i] = Bs[i - 1]; }
    else {
      const k = vScale(axis, 1 / sinA);
      const ang = Math.atan2(sinA, vDot(Ts[i - 1], Ts[i]));
      const c = Math.cos(ang), s = Math.sin(ang);
      const rot = (v) => vAdd(vAdd(vScale(v, c), vScale(vCross(k, v), s)), vScale(k, vDot(k, v) * (1 - c)));
      Ns[i] = vNorm(rot(Ns[i - 1]));
      Bs[i] = vNorm(vCross(Ts[i], Ns[i]));
    }
  }

  const rings = spine.map((p, i) => {
    const section = Array.from({ length: nSect }, (_, k) => sectionFn(i / (n - 1), (k / nSect) * TAU, i));
    const points = section.map(([x, y]) => vAdd(vAdd(p, vScale(Ns[i], x)), vScale(Bs[i], y)));
    return { section, points };
  });
  for (let i = 0; i < n; ++i) {
    const { section, points } = rings[i];
    for (let k = 0; k < nSect; ++k) {
      const prev = (k + nSect - 1) % nSect, next = (k + 1) % nSect;
      let normal;
      if (tapered) {
        const along = vSub(rings[Math.min(i + 1, n - 1)].points[k], rings[Math.max(i - 1, 0)].points[k]);
        normal = vNorm(vCross(vSub(points[next], points[prev]), along));
      } else {
        const x = section[next][0] - section[prev][0], y = section[next][1] - section[prev][1];
        const len = Math.hypot(x, y) || 1;
        normal = vNorm(vAdd(vScale(Ns[i], y / len), vScale(Bs[i], -x / len)));
      }
      mesh.v(points[k], normal, zone, ao, i / (n - 1), k / nSect, part);
    }
  }
  for (let i = 0; i < n - 1; ++i) {
    const a = vStart + i * nSect, b = a + nSect;
    for (let k = 0; k < nSect; ++k) {
      const next = (k + 1) % nSect;
      mesh.quad(a + k, a + next, b + next, b + k);
    }
  }
  function cap(i) {
    const normal = i === 0 ? vScale(Ts[i], -1) : Ts[i];
    const vertex = p => mesh.v(p, normal, zone, ao * capShade, i ? 1 : 0, 0, part);
    const centre = vertex(spine[i]), rim = rings[i].points.map(vertex);
    for (let k = 0; k < nSect; ++k) {
      const a = rim[k], b = rim[(k + 1) % nSect];
      if (i === 0) mesh.tri(centre, b, a);
      else mesh.tri(centre, a, b);
    }
  }
  if (capStart) cap(0);
  if (capEnd) cap(n - 1);
  mesh.orientOutward(vStart, iStart, spine[n >> 1]);
  if (mirror) mesh.mirrorRange(vStart, iStart);
}

// Normal of a lattice of points at (i, j), from the equal-weight tangents along its column and its row.
function latticeNormal(rows, i, j) {
  const at = (i, j) => rows[clamp(i, 0, rows.length - 1)][clamp(j, 0, rows[0].length - 1)], p = rows[i][j];
  return vCross(bisector(at(i - 1, j), p, at(i + 1, j)), bisector(at(i, j - 1), p, at(i, j + 1)));
}

// A surface through rows of points, or of { p, n } where some normals are prescribed. `flip` turns the others over, and a
// collapsed end of the last row takes its normal from the row before. `onAxis` keeps the first row flat across w = 0.
function emitLattice(mesh, rows, { flip = false, onAxis = false, zone, ao = 1, part, mirror = true }) {
  const start = mesh.vertexCount, first = mesh.i.length, points = rows.map(row => row.map(q => q.p ?? q)), m = rows[0].length;
  rows.forEach((row, i) => row.forEach((q, j) => {
    const p = points[i][j];
    let n = q.n ?? latticeNormal(points, i, j);
    if (vLen(n) <= 1e-14) n = latticeNormal(points, i - 1, j);
    if (onAxis && i === 0) n[1] = 0;
    mesh.v(p, flip && !q.n ? vScale(n, -1) : n, zone, typeof ao === 'function' ? ao(p, i, j) : ao, 0, 0, part);
    if (!i || !j) return;
    const d = start + i * m + j, b = d - m;
    if (flip) mesh.quad(b - 1, b, d, d - 1); else mesh.quad(b - 1, d - 1, d, b);
  }));
  if (mirror) mesh.mirrorRange(start, first);
}

// A turned rod from a to b. One row is [fraction along, radius].
function emitRod(mesh, a, b, rows, opts) {
  emitSweep(mesh, rows.map(([t]) => vLerp(a, b, t)), (_, phi, i) => [rows[i][1] * Math.cos(phi), rows[i][1] * Math.sin(phi)], opts);
}

// Closed body sections perpendicular to the car axis, counterclockwise
// in [width, height]. Include the last-to-first face in the tangent field.
// At the ends the cap is in the station plane even on a steep taper.
function emitStationLoft(mesh, rows, zone, ao) {
  const count = rows[0].length;
  let previous;
  for (let i = 0; i < rows.length; i++) {
    const ring = rows[i];
    const side = ring.map((p, j) => {
      const along = bisector(rows[Math.max(0, i - 1)][j], p, rows[Math.min(i + 1, rows.length - 1)][j]);
      const around = bisector(ring.at(j - 1), p, ring[(j + 1) % count]);
      return mesh.v(p, vNorm(vCross(around, along)), zone, ao);
    });
    if (i > 0) for (let j = 0; j < count; j++) mesh.quad(previous.at(j - 1), previous[j], side[j], side.at(j - 1));
    previous = side;
    if (i === 0 || i === rows.length - 1) {
      const n = [i === 0 ? -1 : 1, 0, 0];
      const centre = mesh.v(vScale(ring.reduce(vAdd), 1 / count), n, zone, ao);
      const cap = ring.map(p => mesh.v(p, n, zone, ao));
      if (i === 0) cap.reverse();
      for (let j = 0; j < count; j++) mesh.tri(centre, cap.at(j - 1), cap[j]);
    }
  }
}

// A constant-gauge skin with separate normals along the cut edges.
// Each grid point contributes consecutive outer and inner vertices.
function emitThickSurface(mesh, surf, us, vs, thickness, { zone, ao = 1, part = mesh.curPart, mirror = true, closed = false }) {
  const nu = us.length, nv = vs.length, half = thickness / 2;
  const start = mesh.vertexCount, first = mesh.i.length, grid = [];
  for (const u of us) for (const v of vs) {
    const { p, n } = surf.frame(u, v);
    const top = vAdd(p, vScale(n, half)), bottom = vSub(p, vScale(n, half));
    const shade = typeof ao === 'function' ? ao(u, v) : ao;
    mesh.v(top, n, zone, shade, u, v, part);
    mesh.v(bottom, vScale(n, -1), zone, shade * .8, u, v, part);
    grid.push({ top, bottom, n });
  }
  for (let i = 0; i < nu - 1; i++) for (let j = 0; j < nv - 1; j++) {
    const a = start + 2 * (i * nv + j), b = a + 2 * nv;
    mesh.quad(a, b, b + 2, a + 2);
    mesh.quad(a + 1, a + 3, b + 3, b + 1);
  }
  function rim(offset, stride, count, reverse) {
    const base = mesh.vertexCount;
    const at = t => grid[offset + stride * clamp(t, 0, count - 1)];
    for (let t = 0; t < count; t++) {
      const { top, bottom, n } = at(t);
      const along = vNorm(vSub(at(t + 1).top, at(t - 1).top));
      const out = vNorm(vCross(reverse ? vScale(along, -1) : along, n));
      mesh.v(top, out, zone, .85, 0, 0, part);
      mesh.v(bottom, out, zone, .75, 0, 0, part);
      if (!t) continue;
      const a = base + 2 * (t - 1);
      if (reverse) mesh.quad(a, a + 2, a + 3, a + 1);
      else mesh.quad(a, a + 1, a + 3, a + 2);
    }
  }
  rim(0, nv, nu, false);
  rim(nv - 1, nv, nu, true);
  if (!closed) {
    rim(0, 1, nv, true);
    rim((nu - 1) * nv, 1, nv, false);
  }
  if (mirror) mesh.mirrorRange(start, first);
}

export { TAU, chordLengths, bisector, splineTangent, clamp, lerp, sstep, sstep5, vAdd, vSub, vScale, vDot, vCross, vLen, vNorm, vLerp, linspace, CubicSpline1D, pchipPts, cubicPts, BicubicSurface, UniformField, analyticSurface, sdfPolygon, CarMesh, emitRows, emitSurface, emitTrimFlange, emitRevolve, emitSweep, emitRod, latticeNormal, emitLattice, emitStationLoft, emitThickSurface };
