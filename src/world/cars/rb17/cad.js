// Class-A procedural CAD / NURBS / trimmed B-spline surfacing kernel for Alpenglow cars.
// Authoring Car Frame: [s, w, h] in metres (s = aft from wheelbase midpoint, w = right, h = up).
// Emits directly into Alpenglow MODEL frame: [x = w, y = h, z = s] (det = +1, right-handed).

const TAU = Math.PI * 2;
const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
const lerp = (a, b, t) => a + (b - a) * t;
const sstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const sstep5 = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * t * (10 + t * (-15 + 6 * t)); };
// Section of a bank that stands on a fair surface: 0 before its foot, 1 beyond its knee, straight between. t runs
// from 0 at the foot line to 1 at the knee line; the corners are rounded over 2a and 2b of that span, C3 throughout.
const _ease = (u) => (u <= 0 ? 0 : u >= 1 ? u - 0.5 : u * u * u * u * (u * u - 3 * u + 2.5));
const bankRamp = (t, a, b) => 2 * a * _ease((t + a) / (2 * a)) - 2 * b * _ease((t - 1 + b) / (2 * b));

// ---- 3D vector helpers (Car Frame [s, w, h]) -------------------------------------------------------
const vAdd = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const vSub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const vScale = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
const vDot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vCross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const vLen = (a) => Math.hypot(a[0], a[1], a[2]);
const vNorm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const vLerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

function linspace(a, b, n) {
  const out = new Array(n);
  if (n <= 1) { out[0] = a; return out; }
  const inv = 1 / (n - 1);
  for (let i = 0; i < n; i++) out[i] = a + (b - a) * (i * inv);
  return out;
}

// ---- 1D C1 PCHIP & Natural Cubic Spline interpolators ----------------------------------------------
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
  _seg(x) {
    const xs = this.xs, n = xs.length;
    if (x <= xs[0]) return 0;
    if (x >= xs[n - 1]) return n - 2;
    let lo = 0, hi = n - 2;
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (xs[mid] <= x) lo = mid; else hi = mid - 1; }
    return lo;
  }
  eval(x) {
    const xs = this.xs, ys = this.ys;
    if (x <= xs[0]) return ys[0] + this.m[0] * (x - xs[0]);
    if (x >= xs[xs.length - 1]) return ys[ys.length - 1] + this.m[ys.length - 1] * (x - xs[xs.length - 1]);
    const i = this._seg(x), hi = this.h[i], t = (x - xs[i]) / hi, t2 = t * t, t3 = t2 * t;
    return (2 * t3 - 3 * t2 + 1) * ys[i] + (t3 - 2 * t2 + t) * hi * this.m[i]
      + (-2 * t3 + 3 * t2) * ys[i + 1] + (t3 - t2) * hi * this.m[i + 1];
  }
  deriv(x) {
    const xs = this.xs, ys = this.ys;
    if (x <= xs[0]) return this.m[0];
    if (x >= xs[xs.length - 1]) return this.m[ys.length - 1];
    const i = this._seg(x), hi = this.h[i], t = (x - xs[i]) / hi, t2 = t * t;
    return ((6 * t2 - 6 * t) * (ys[i] - ys[i + 1]) / hi) + (3 * t2 - 4 * t + 1) * this.m[i] + (3 * t2 - 2 * t) * this.m[i + 1];
  }
}

// Natural / clamped C2 cubic spline (ideal for silky-smooth macro body rails).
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
  _seg(x) {
    const xs = this.xs, n = xs.length;
    if (x <= xs[0]) return 0;
    if (x >= xs[n - 1]) return n - 2;
    let lo = 0, hi = n - 2;
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (xs[mid] <= x) lo = mid; else hi = mid - 1; }
    return lo;
  }
  eval(x) {
    const xs = this.xs, ys = this.ys, n = xs.length;
    if (x < xs[0]) return ys[0] + this.deriv(xs[0]) * (x - xs[0]);
    if (x > xs[n - 1]) return ys[n - 1] + this.deriv(xs[n - 1]) * (x - xs[n - 1]);
    const i = this._seg(x), hi = this.h[i], dx0 = xs[i + 1] - x, dx1 = x - xs[i];
    return (this.M[i] * dx0 * dx0 * dx0 + this.M[i + 1] * dx1 * dx1 * dx1) / (6 * hi)
      + (ys[i] / hi - this.M[i] * hi / 6) * dx0 + (ys[i + 1] / hi - this.M[i + 1] * hi / 6) * dx1;
  }
  deriv(x) {
    const xs = this.xs, ys = this.ys, n = xs.length;
    const xc = clamp(x, xs[0], xs[n - 1]);
    const i = this._seg(xc), hi = this.h[i], dx0 = xs[i + 1] - xc, dx1 = xc - xs[i];
    return (-this.M[i] * dx0 * dx0 + this.M[i + 1] * dx1 * dx1) / (2 * hi)
      + (ys[i + 1] - ys[i]) / hi - (this.M[i + 1] - this.M[i]) * hi / 6;
  }
}

// Convenience: build a 1D spline from [[x, y], ...] pairs
const pchipPts = (pts) => new Pchip1D(pts.map((p) => p[0]), pts.map((p) => p[1]));
const cubicPts = (pts, d0 = null, d1 = null) => new CubicSpline1D(pts.map((p) => p[0]), pts.map((p) => p[1]), d0, d1);

// ---- Clamped B-Spline & Rational NURBS Curves and Surfaces -----------------------------------------
function clampedKnots(breaks, creases = [], degree = 3) {
  const out = [];
  for (let i = 0; i <= degree; i++) out.push(breaks[0]);
  for (let i = 1; i < breaks.length - 1; i++) {
    const v = breaks[i];
    const mult = creases.some((c) => Math.abs(c - v) < 1e-9) ? degree : 1;
    for (let k = 0; k < mult; k++) out.push(v);
  }
  for (let i = 0; i <= degree; i++) out.push(breaks[breaks.length - 1]);
  return out;
}

function uniformKnots(nCtrl, degree = 3, t0 = 0, t1 = 1) {
  const m = nCtrl + degree + 1;
  const out = new Array(m);
  const inner = nCtrl - degree;
  for (let i = 0; i <= degree; i++) out[i] = t0;
  for (let i = 1; i < inner; i++) out[degree + i] = t0 + (t1 - t0) * (i / inner);
  for (let i = nCtrl; i < m; i++) out[i] = t1;
  return out;
}

// Cox-de Boor: returns { span, N, dN } (basis values & 1st derivatives of length degree+1 at u).
function bsplineBasisDeriv(knots, degree, u, fromRight = false) {
  const n = knots.length - degree - 1;
  const u0 = knots[degree], u1 = knots[n];
  u = clamp(u, u0, u1);
  let span = degree;
  if (u >= u1) {
    span = n - 1;
    while (span > degree && knots[span] >= u1) span--;
  } else if (fromRight) {
    span = degree;
    while (span < n - 1 && knots[span + 1] <= u) span++;
  } else {
    let lo = degree, hi = n;
    while (lo < hi - 1) {
      const mid = (lo + hi) >> 1;
      if (u < knots[mid]) hi = mid; else lo = mid;
    }
    span = lo;
  }
  // Compute full triangular table ndu[j][k] (Piegl & Tiller Alg A2.3)
  const p = degree;
  const ndu = Array.from({ length: p + 1 }, () => new Float64Array(p + 1));
  const left = new Float64Array(p + 1), right = new Float64Array(p + 1);
  ndu[0][0] = 1;
  for (let j = 1; j <= p; j++) {
    left[j] = u - knots[span + 1 - j];
    right[j] = knots[span + j] - u;
    let saved = 0;
    for (let r = 0; r < j; r++) {
      ndu[j][r] = right[r + 1] + left[j - r];
      const temp = ndu[j][r] > 1e-14 ? ndu[r][j - 1] / ndu[j][r] : 0;
      ndu[r][j] = saved + right[r + 1] * temp;
      saved = left[j - r] * temp;
    }
    ndu[j][j] = saved;
  }
  const N = new Float64Array(p + 1);
  const dN = new Float64Array(p + 1);
  for (let j = 0; j <= p; j++) N[j] = ndu[j][p];
  for (let r = 0; r <= p; r++) {
    let d = 0;
    if (r > 0 && ndu[p][r - 1] > 1e-14) d += ndu[r - 1][p - 1] / ndu[p][r - 1];
    if (r < p && ndu[p][r] > 1e-14) d -= ndu[r][p - 1] / ndu[p][r];
    dN[r] = d * p;
  }
  return { span, N, dN };
}

class NurbsCurve {
  // pts: [[s, w, h], ...], weights: optional [w0, ...], degree: 1..3
  constructor(pts, degree = 3, knots = null, weights = null) {
    this.pts = pts;
    this.degree = Math.min(degree, pts.length - 1);
    this.knots = knots || uniformKnots(pts.length, this.degree, 0, 1);
    this.weights = weights;
  }
  eval(u) {
    const { span, N } = bsplineBasisDeriv(this.knots, this.degree, u);
    const p = this.degree, pts = this.pts, W = this.weights;
    let x = 0, y = 0, z = 0, sw = 0;
    for (let j = 0; j <= p; j++) {
      const idx = span - p + j, c = pts[idx], w = (W ? W[idx] : 1) * N[j];
      x += c[0] * w; y += c[1] * w; z += c[2] * w; sw += w;
    }
    return sw ? [x / sw, y / sw, z / sw] : [0, 0, 0];
  }
  evalDeriv(u) {
    const { span, N, dN } = bsplineBasisDeriv(this.knots, this.degree, u);
    const p = this.degree, pts = this.pts, W = this.weights;
    let x = 0, y = 0, z = 0, sw = 0, dx = 0, dy = 0, dz = 0, dsw = 0;
    for (let j = 0; j <= p; j++) {
      const idx = span - p + j, c = pts[idx], wi = W ? W[idx] : 1;
      const bw = wi * N[j], dbw = wi * dN[j];
      x += c[0] * bw; y += c[1] * bw; z += c[2] * bw; sw += bw;
      dx += c[0] * dbw; dy += c[1] * dbw; dz += c[2] * dbw; dsw += dbw;
    }
    const inv = 1 / (sw || 1), px = x * inv, py = y * inv, pz = z * inv;
    return { p: [px, py, pz], d: [(dx - dsw * px) * inv, (dy - dsw * py) * inv, (dz - dsw * pz) * inv] };
  }
}

class NurbsSurface {
  // grid: nu x nv array of [s, w, h] control points; weights: optional nu x nv
  constructor(grid, degU = 3, degV = 3, knotsU = null, knotsV = null, weights = null) {
    this.grid = grid;
    this.nu = grid.length;
    this.nv = grid[0].length;
    this.degU = Math.min(degU, this.nu - 1);
    this.degV = Math.min(degV, this.nv - 1);
    this.knotsU = knotsU || uniformKnots(this.nu, this.degU, 0, 1);
    this.knotsV = knotsV || uniformKnots(this.nv, this.degV, 0, 1);
    this.weights = weights;
  }
  get domain() {
    return [this.knotsU[this.degU], this.knotsU[this.nu], this.knotsV[this.degV], this.knotsV[this.nv]];
  }
  frame(u, v) {
    const bu = bsplineBasisDeriv(this.knotsU, this.degU, u);
    const bv = bsplineBasisDeriv(this.knotsV, this.degV, v);
    const pu = this.degU, pv = this.degV, G = this.grid, W = this.weights;
    let x = 0, y = 0, z = 0, sw = 0;
    let ux = 0, uy = 0, uz = 0, usw = 0;
    let vx = 0, vy = 0, vz = 0, vsw = 0;
    for (let i = 0; i <= pu; i++) {
      const iu = bu.span - pu + i, row = G[iu], wrow = W ? W[iu] : null;
      const ni = bu.N[i], dni = bu.dN[i];
      for (let j = 0; j <= pv; j++) {
        const jv = bv.span - pv + j, c = row[jv], wij = wrow ? wrow[jv] : 1;
        const b0 = wij * ni * bv.N[j];
        const bU = wij * dni * bv.N[j];
        const bV = wij * ni * bv.dN[j];
        x += c[0] * b0; y += c[1] * b0; z += c[2] * b0; sw += b0;
        ux += c[0] * bU; uy += c[1] * bU; uz += c[2] * bU; usw += bU;
        vx += c[0] * bV; vy += c[1] * bV; vz += c[2] * bV; vsw += bV;
      }
    }
    const inv = 1 / (sw || 1), px = x * inv, py = y * inv, pz = z * inv;
    const su = [(ux - usw * px) * inv, (uy - usw * py) * inv, (uz - usw * pz) * inv];
    const sv = [(vx - vsw * px) * inv, (vy - vsw * py) * inv, (vz - vsw * pz) * inv];
    const n = vNorm(vCross(su, sv));
    return { p: [px, py, pz], su, sv, n };
  }
}

// A scalar field z(x, y) as a uniform bicubic B-spline (C2 everywhere): coefficient (i, j) sits at
// (x0 + (i - 1) dx, y0 + (j - 1) dy), so the field is defined on [x0, x0 + (nx - 3) dx] x [y0, y0 + (ny - 3) dy]
// and held at the border value outside. mirrorY: the stored columns start at y = 0 and the field is even in y.
// The fitted fields of fitdata.js (tools/rb17/fit_fore.py) use this basis.
class UniformField {
  constructor(spec, mirrorY = false) {
    this.x0 = spec.s0; this.dx = spec.ds; this.nx = spec.ns;
    this.y0 = spec.w0; this.dy = spec.dw;
    this.mirrorY = mirrorY;
    if (mirrorY) {
      // Stored column k is at y = k dy; add the mirrored column at -dy in front.
      this.ny = spec.nw + 1;
      this.c = new Float64Array(this.nx * this.ny);
      for (let i = 0; i < this.nx; i++) {
        for (let j = 0; j < this.ny; j++) this.c[i * this.ny + j] = spec.c[i * spec.nw + Math.abs(j - 1)];
      }
    } else {
      this.ny = spec.nw;
      this.c = Float64Array.from(spec.c);
    }
  }
  eval(x, y) {
    if (this.mirrorY) y = Math.abs(y);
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

// A height field lofted through rails (tools/rb17/loft.py). Each rail is a plan line w_k(s) and a height h_k(s),
// both uniform cubic B-splines of s with few coefficients; the section across the car at any station is the C2
// cubic spline through the rails' points, flat at the centre line and natural at the outer end. Even in w.
// spec: { s0, ds, n, k, plan: [k * n] }, heights: [k * n].
class RailLoft {
  // shaped: the section is the C1 shape-preserving cubic through the rails instead. A natural spline rings on
  // both sides of a steep bank between two close rails, which put waves into the skin beside every fitted line;
  // the shape-preserving section keeps a flat flat and a bank a bank. lift(s, r) adds to rail r's height.
  constructor(spec, heights, { shaped = false, lift = null } = {}) {
    this.shaped = shaped; this.lift = lift;
    this.s0 = spec.s0; this.ds = spec.ds; this.n = spec.n; this.k = spec.k;
    this.plan = Float64Array.from(spec.plan);
    this.h = Float64Array.from(heights);
    const k = this.k;
    this._s = NaN;
    this._x = new Float64Array(k); this._y = new Float64Array(k); this._m = new Float64Array(k);
    this._c = new Float64Array(k); this._d = new Float64Array(k);
  }
  _station(s) {
    const { n, k } = this;
    let f = (s - this.s0) / this.ds;
    const mx = n - 3 - 1e-9;
    f = f < 0 ? 0 : f > mx ? mx : f;
    const i = Math.floor(f), t = f - i, u = 1 - t;
    const b0 = u * u * u / 6, b1 = (3 * t * t * t - 6 * t * t + 4) / 6, b2 = (-3 * t * t * t + 3 * t * t + 3 * t + 1) / 6, b3 = t * t * t / 6;
    const x = this._x, y = this._y, m = this._m, c = this._c, d = this._d, P = this.plan, H = this.h;
    for (let r = 0; r < k; r++) {
      const o = r * n + i;
      x[r] = P[o] * b0 + P[o + 1] * b1 + P[o + 2] * b2 + P[o + 3] * b3;
      y[r] = H[o] * b0 + H[o + 1] * b1 + H[o + 2] * b2 + H[o + 3] * b3;
    }
    if (this.lift) for (let r = 0; r < k; r++) y[r] += this.lift(s, r);
    if (this.shaped) {
      // Slopes at the rails by the Fritsch-Carlson weighted harmonic mean; level at the centre line.
      m[0] = 0;
      for (let r = 1; r < k - 1; r++) {
        const ha = x[r] - x[r - 1], hb = x[r + 1] - x[r];
        const da = (y[r] - y[r - 1]) / ha, db = (y[r + 1] - y[r]) / hb;
        m[r] = da * db > 0 ? (3 * (ha + hb)) / ((2 * hb + ha) / da + (hb + 2 * ha) / db) : 0;
      }
      m[k - 1] = (y[k - 1] - y[k - 2]) / (x[k - 1] - x[k - 2]);
      this._s = s;
      return;
    }
    // Second derivatives by the Thomas algorithm: zero slope at x[0], zero curvature at x[k - 1].
    let h0 = x[1] - x[0];
    let beta = 2 * h0;
    c[0] = h0 / beta;
    d[0] = 6 * (y[1] - y[0]) / h0 / beta;
    for (let r = 1; r < k - 1; r++) {
      const ha = x[r] - x[r - 1], hb = x[r + 1] - x[r];
      const rhs = 6 * ((y[r + 1] - y[r]) / hb - (y[r] - y[r - 1]) / ha);
      beta = 2 * (ha + hb) - ha * c[r - 1];
      c[r] = hb / beta;
      d[r] = (rhs - ha * d[r - 1]) / beta;
    }
    m[k - 1] = 0;
    for (let r = k - 2; r >= 0; r--) m[r] = d[r] - c[r] * m[r + 1];
    this._s = s;
  }
  eval(s, w) {
    if (s !== this._s) this._station(s);
    const x = this._x, y = this._y, m = this._m, k = this.k;
    const a = w < 0 ? -w : w;
    if (this.shaped) {
      if (a >= x[k - 1]) return y[k - 1] + (a - x[k - 1]) * m[k - 1];
      let i = 0;
      while (i < k - 2 && a >= x[i + 1]) i++;
      const h = x[i + 1] - x[i], t = (a - x[i]) / h, b = 1 - t;
      return b * b * (1 + 2 * t) * y[i] + t * t * (3 - 2 * t) * y[i + 1] + h * t * b * (b * m[i] - t * m[i + 1]);
    }
    if (a >= x[k - 1]) {
      const hl = x[k - 1] - x[k - 2];
      return y[k - 1] + (a - x[k - 1]) * ((y[k - 1] - y[k - 2]) / hl + hl * m[k - 2] / 6);
    }
    let i = 0;
    while (i < k - 2 && a >= x[i + 1]) i++;
    const h = x[i + 1] - x[i], p = (x[i + 1] - a) / h, q = (a - x[i]) / h;
    return p * y[i] + q * y[i + 1] + ((p * p * p - p) * m[i] + (q * q * q - q) * m[i + 1]) * h * h / 6;
  }
  // Plan position of rail r at station s.
  rail(s, r) {
    if (s !== this._s) this._station(s);
    return this._x[r];
  }
}

// Wrap any analytical function fn(u, v) -> [s, w, h] with exact central-diff tangents & analytical normal.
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

// ---- 2D Signed Distance Field library for exact parametric trimming (> 0 = keep, < 0 = cut) --------
// Positive OUTSIDE shape (cuts the shape out as a hole). Negate to KEEP only inside shape.
const sdfCircle = (x, y, cx, cy, r) => Math.hypot(x - cx, y - cy) - r;
const sdfEllipse = (x, y, cx, cy, rx, ry) => {
  const dx = (x - cx) / rx, dy = (y - cy) / ry;
  const k = Math.hypot(dx, dy);
  return (k - 1) * Math.min(rx, ry);
};
const sdfCapsule = (x, y, ax, ay, bx, by, r) => {
  const pax = x - ax, pay = y - ay, bax = bx - ax, bay = by - ay;
  const h = clamp((pax * bax + pay * bay) / (bax * bax + bay * bay || 1), 0, 1);
  return Math.hypot(pax - bax * h, pay - bay * h) - r;
};
const sdfRoundedBox = (x, y, cx, cy, hx, hy, r = 0, angle = 0) => {
  let dx = x - cx, dy = y - cy;
  if (angle) { const c = Math.cos(-angle), s = Math.sin(-angle); const tx = dx * c - dy * s; dy = dx * s + dy * c; dx = tx; }
  const qx = Math.abs(dx) - (hx - r), qy = Math.abs(dy) - (hy - r);
  return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0) - r;
};

// Exact signed distance to an arbitrary closed 2D polygon poly = [[x0,y0], ...] (> 0 outside, < 0 inside).
// Subtracting cornerR rounds outward corners slightly; expanding poly inward by r rounds inner corners.
function sdfPolygon(x, y, poly, cornerR = 0) {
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
  return (inside ? -d : d) - cornerR;
}

// Smooth polygon corner rounding: inset then outset? Even simpler: rounded polygon via Chaikin/arc polyline!
function roundPolygon2D(pts, radii, segsPerCorner = 6) {
  const n = pts.length, out = [];
  for (let i = 0; i < n; i++) {
    const prev = pts[(i - 1 + n) % n], cur = pts[i], next = pts[(i + 1) % n];
    const r = Array.isArray(radii) ? radii[i] : radii;
    if (!(r > 1e-6)) { out.push(cur); continue; }
    const e1 = [prev[0] - cur[0], prev[1] - cur[1]], l1 = Math.hypot(e1[0], e1[1]) || 1;
    const e2 = [next[0] - cur[0], next[1] - cur[1]], l2 = Math.hypot(e2[0], e2[1]) || 1;
    const u1 = [e1[0] / l1, e1[1] / l1], u2 = [e2[0] / l2, e2[1] / l2];
    const dot = clamp(u1[0] * u2[0] + u1[1] * u2[1], -0.999, 0.999);
    const halfAng = Math.acos(dot) * 0.5;
    const tanDist = Math.min(r / Math.tan(halfAng), l1 * 0.45, l2 * 0.45);
    const actualR = tanDist * Math.tan(halfAng);
    const p1 = [cur[0] + u1[0] * tanDist, cur[1] + u1[1] * tanDist];
    const p2 = [cur[0] + u2[0] * tanDist, cur[1] + u2[1] * tanDist];
    const bis = [u1[0] + u2[0], u1[1] + u2[1]], bl = Math.hypot(bis[0], bis[1]) || 1;
    const cDist = actualR / Math.sin(halfAng);
    const ctr = [cur[0] + bis[0] / bl * cDist, cur[1] + bis[1] / bl * cDist];
    let a1 = Math.atan2(p1[1] - ctr[1], p1[0] - ctr[0]);
    let a2 = Math.atan2(p2[1] - ctr[1], p2[0] - ctr[0]);
    let da = a2 - a1;
    while (da > Math.PI) da -= TAU;
    while (da < -Math.PI) da += TAU;
    for (let k = 0; k <= segsPerCorner; k++) {
      const a = a1 + da * (k / segsPerCorner);
      out.push([ctr[0] + Math.cos(a) * actualR, ctr[1] + Math.sin(a) * actualR]);
    }
  }
  return out;
}

const sdfKeep = (a, b) => Math.min(a, b);   // intersect kept domains (i.e. union of holes)
const sdfHole = (d) => d;                   // d > 0 outside hole (keep), d < 0 inside hole (cut)

// ---- CarMesh: Direct emitter into Alpenglow MODEL frame (with exact analytical normals) ------------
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
  get triCount() { return this.i.length / 3; }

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
      this.i.push(this.i[t] + offset, this.i[t + 2] + offset, this.i[t + 1] + offset);
    }
  }

  // Flip winding & normals for range [vStart..end) if average dot((p-ref), n) < 0
  orientOutward(vStart, iStart, refSwh) {
    const rx = refSwh[1], ry = refSwh[2], rz = refSwh[0];
    let s = 0;
    const p = this.p, ix = this.i;
    for (let t = iStart; t < ix.length; t += 3) {
      const a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
      const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
      const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      s += nx * ((p[a] + p[b] + p[c]) / 3 - rx) + ny * ((p[a + 1] + p[b + 1] + p[c + 1]) / 3 - ry) + nz * ((p[a + 2] + p[b + 2] + p[c + 2]) / 3 - rz);
    }
    if (s < 0) {
      for (let t = iStart; t < ix.length; t += 3) { const k = ix[t + 1]; ix[t + 1] = ix[t + 2]; ix[t + 2] = k; }
    }
    // Ensure vertex normals agree with geometric face normals (avoid flipping already-outward analytical normals!)
    let align = 0;
    for (let t = iStart; t < ix.length; t += 3) {
      const a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
      const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
      const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      align += nx * (this.n[a] + this.n[b] + this.n[c]) + ny * (this.n[a + 1] + this.n[b + 1] + this.n[c + 1]) + nz * (this.n[a + 2] + this.n[b + 2] + this.n[c + 2]);
    }
    if (align < 0) {
      for (let k = vStart; k < this.zone.length; k++) {
        this.n[k * 3] = -this.n[k * 3]; this.n[k * 3 + 1] = -this.n[k * 3 + 1]; this.n[k * 3 + 2] = -this.n[k * 3 + 2];
      }
    }
  }

  // Drops zero-area triangles (a trimmed patch can leave slivers where two cut points coincide) and winds every
  // triangle to agree with its vertex normals.
  tidy(p = this.p, n = this.n) {
    const ix = this.i, kept = [];
    for (let t = 0; t < ix.length; t += 3) {
      const a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
      const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
      const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      if (!(nx * nx + ny * ny + nz * nz > 4e-20)) continue;
      const facing = nx * (n[a] + n[b] + n[c]) + ny * (n[a + 1] + n[b + 1] + n[c + 1]) + nz * (n[a + 2] + n[b + 2] + n[c + 2]);
      if (facing < 0) kept.push(ix[t], ix[t + 2], ix[t + 1]); else kept.push(ix[t], ix[t + 1], ix[t + 2]);
    }
    this.i = kept;
  }

  build() {
    // Rounding a narrow trimmed triangle onto the GPU grid can change its winding or collapse its area.
    const positions = new Float32Array(this.p), normals = new Float32Array(this.n);
    this.tidy(positions, normals);
    const out = {
      positions,
      normals,
      zones: new Uint8Array(this.zone),
      ao: new Float32Array(this.ao),
      indices: new Uint32Array(this.i),
    };
    if (this.part.some((x) => x !== 0)) out.parts = new Uint8Array(this.part);
    return out;
  }
}

// ---- Exact-Root Trimmed Class-A Parametric Surface Tessellator -------------------------------------
// Emits surf.frame(u, v) over grid us x vs, cleanly clipped along trim(u, v, p) = 0 with zero T-junctions
// and exact analytical surface normals. Returns chained boundary loops in (u, v) for automatic flanges!
function emitSurface(mesh, surf, us, vs, opts = {}) {
  const {
    trim = null, flip = false, zone = 0, ao = 1, part = mesh.curPart, mirror = true,
    doubleSided = false,
  } = opts;
  const nu = us.length, nv = vs.length;
  const vStart = mesh.vertexCount, iStart = mesh.i.length;

  const evalZone = typeof zone === 'function' ? zone : () => zone;
  const evalAo = typeof ao === 'function' ? ao : () => ao;

  const frames = new Array(nu * nv);
  const fval = trim ? new Float64Array(nu * nv) : null;
  const vidx = new Int32Array(nu * nv).fill(-1);

  const addUV = (u, v, fr = null) => {
    const f = fr || surf.frame(u, v);
    const n = flip ? [-f.n[0], -f.n[1], -f.n[2]] : f.n;
    return mesh.v(f.p, n, evalZone(u, v, f.p, n), evalAo(u, v, f.p, n), u, v, part);
  };

  for (let i = 0; i < nu; i++) {
    const u = us[i];
    for (let j = 0; j < nv; j++) {
      const k = i * nv + j;
      const fr = surf.frame(u, vs[j]);
      frames[k] = fr;
      if (fval) fval[k] = trim(u, vs[j], fr.p);
    }
  }

  const getGridVert = (i, j) => {
    const k = i * nv + j;
    if (vidx[k] < 0) vidx[k] = addUV(us[i], vs[j], frames[k]);
    return vidx[k];
  };

  const emitTri = (a, b, c) => {
    if (flip) mesh.tri(a, c, b); else mesh.tri(a, b, c);
  };

  // Edge intersection cache: deterministic root between grid vertices kA and kB
  const edgeCache = new Map();
  const boundarySegs = [];

  const bisectEdge = (iA, jA, iB, jB) => {
    const kA = iA * nv + jA, kB = iB * nv + jB;
    const key = kA < kB ? `${kA}:${kB}` : `${kB}:${kA}`;
    const hit = edgeCache.get(key);
    if (hit) return hit;
    let ua = us[iA], va = vs[jA], fa = fval[kA];
    let ub = us[iB], vb = vs[jB], fb = fval[kB];
    // Ensure deterministic direction (lower key = a)
    if (kA > kB) { [ua, ub] = [ub, ua]; [va, vb] = [vb, va]; [fa, fb] = [fb, fa]; }
    let t0 = 0, t1 = 1, f0 = fa;
    for (let it = 0; it < 10; it++) {
      const tm = 0.5 * (t0 + t1);
      const um = ua + (ub - ua) * tm, vm = va + (vb - va) * tm;
      const fm = trim(um, vm, surf.frame(um, vm).p);
      if ((fm >= 0) === (f0 >= 0)) { t0 = tm; f0 = fm; } else { t1 = tm; }
    }
    const tm = 0.5 * (t0 + t1);
    const u = ua + (ub - ua) * tm, v = va + (vb - va) * tm;
    const idx = addUV(u, v);
    const rec = { idx, u, v };
    edgeCache.set(key, rec);
    return rec;
  };

  const emitPoly = (ids) => {
    for (let k = 1; k + 1 < ids.length; k++) emitTri(ids[0], ids[k], ids[k + 1]);
  };

  for (let i = 0; i < nu - 1; i++) {
    for (let j = 0; j < nv - 1; j++) {
      if (!fval) {
        const a = getGridVert(i, j), b = getGridVert(i + 1, j), c = getGridVert(i + 1, j + 1), d = getGridVert(i, j + 1);
        emitTri(a, b, c); emitTri(a, c, d);
        continue;
      }
      const f0 = fval[i * nv + j], f1 = fval[(i + 1) * nv + j];
      const f2 = fval[(i + 1) * nv + (j + 1)], f3 = fval[i * nv + (j + 1)];
      const mask = (f0 >= 0 ? 1 : 0) | (f1 >= 0 ? 2 : 0) | (f2 >= 0 ? 4 : 0) | (f3 >= 0 ? 8 : 0);
      if (mask === 0) continue;
      if (mask === 15) {
        const a = getGridVert(i, j), b = getGridVert(i + 1, j), c = getGridVert(i + 1, j + 1), d = getGridVert(i, j + 1);
        emitTri(a, b, c); emitTri(a, c, d);
        continue;
      }
      // 4 edges: e0=(0->1), e1=(1->2), e2=(2->3), e3=(3->0)
      const e0 = () => bisectEdge(i, j, i + 1, j);
      const e1 = () => bisectEdge(i + 1, j, i + 1, j + 1);
      const e2 = () => bisectEdge(i + 1, j + 1, i, j + 1);
      const e3 = () => bisectEdge(i, j + 1, i, j);
      const c0 = () => getGridVert(i, j), c1 = () => getGridVert(i + 1, j);
      const c2 = () => getGridVert(i + 1, j + 1), c3 = () => getGridVert(i, j + 1);
      const seg = (A, B) => boundarySegs.push([A, B]);

      // Boundary segments oriented so KEPT region lies to the LEFT of A -> B in (u, v)
      switch (mask) {
        case 1: { const a = e0(), b = e3(); emitPoly([c0(), a.idx, b.idx]); seg(a, b); break; }
        case 2: { const a = e1(), b = e0(); emitPoly([c1(), a.idx, b.idx]); seg(a, b); break; }
        case 4: { const a = e2(), b = e1(); emitPoly([c2(), a.idx, b.idx]); seg(a, b); break; }
        case 8: { const a = e3(), b = e2(); emitPoly([c3(), a.idx, b.idx]); seg(a, b); break; }
        case 3: { const a = e1(), b = e3(); emitPoly([c0(), c1(), a.idx, b.idx]); seg(a, b); break; }
        case 6: { const a = e2(), b = e0(); emitPoly([c1(), c2(), a.idx, b.idx]); seg(a, b); break; }
        case 12: { const a = e3(), b = e1(); emitPoly([c2(), c3(), a.idx, b.idx]); seg(a, b); break; }
        case 9: { const a = e0(), b = e2(); emitPoly([c3(), c0(), a.idx, b.idx]); seg(a, b); break; }
        case 7: { const a = e2(), b = e3(); emitPoly([c0(), c1(), c2(), a.idx, b.idx]); seg(a, b); break; }
        case 14: { const a = e3(), b = e0(); emitPoly([c1(), c2(), c3(), a.idx, b.idx]); seg(a, b); break; }
        case 13: { const a = e0(), b = e1(); emitPoly([c2(), c3(), c0(), a.idx, b.idx]); seg(a, b); break; }
        case 11: { const a = e1(), b = e2(); emitPoly([c3(), c0(), c1(), a.idx, b.idx]); seg(a, b); break; }
        case 5: {
          const um = 0.5 * (us[i] + us[i + 1]), vm = 0.5 * (vs[j] + vs[j + 1]);
          const a = e0(), b = e1(), c = e2(), d = e3();
          if (trim(um, vm, surf.frame(um, vm).p) >= 0) {
            emitPoly([c0(), a.idx, b.idx, c2(), c.idx, d.idx]); seg(a, b); seg(c, d);
          } else {
            emitPoly([c0(), a.idx, d.idx]); emitPoly([c2(), c.idx, b.idx]); seg(a, d); seg(c, b);
          }
          break;
        }
        case 10: {
          const um = 0.5 * (us[i] + us[i + 1]), vm = 0.5 * (vs[j] + vs[j + 1]);
          const a = e0(), b = e1(), c = e2(), d = e3();
          if (trim(um, vm, surf.frame(um, vm).p) >= 0) {
            emitPoly([c1(), b.idx, c.idx, c3(), d.idx, a.idx]); seg(b, c); seg(d, a);
          } else {
            emitPoly([c1(), b.idx, a.idx]); emitPoly([c3(), d.idx, c.idx]); seg(b, a); seg(d, c);
          }
          break;
        }
      }
    }
  }

  if (doubleSided) {
    const vMid = mesh.vertexCount, iMid = mesh.i.length;
    const off = vMid - vStart;
    for (let k = vStart; k < vMid; k++) {
      mesh.p.push(mesh.p[k * 3], mesh.p[k * 3 + 1], mesh.p[k * 3 + 2]);
      mesh.n.push(-mesh.n[k * 3], -mesh.n[k * 3 + 1], -mesh.n[k * 3 + 2]);
      mesh.zone.push(mesh.zone[k]);
      mesh.ao.push(mesh.ao[k] * 0.7);
      mesh.part.push(mesh.part[k]);
      mesh.uv.push(mesh.uv[k * 2], mesh.uv[k * 2 + 1]);
    }
    for (let t = iStart; t < iMid; t += 3) {
      mesh.i.push(mesh.i[t] + off, mesh.i[t + 2] + off, mesh.i[t + 1] + off);
    }
  }

  if (mirror) mesh.mirrorRange(vStart, iStart);

  // Chain boundary segments into ordered polylines (closed or open)
  const loops = chainBoundarySegments(boundarySegs);
  return { loops, vStart, iStart };
}

function chainBoundarySegments(segs) {
  if (!segs.length) return [];
  const nextOf = new Map();
  const inDeg = new Map();
  for (const [a, b] of segs) {
    if (a.idx === b.idx) continue;
    nextOf.set(a.idx, b);
    inDeg.set(b.idx, (inDeg.get(b.idx) || 0) + 1);
  }
  const visited = new Set();
  const loops = [];
  // Open chains first (starts with inDeg 0)
  for (const [a] of segs) {
    if (visited.has(a.idx) || inDeg.get(a.idx)) continue;
    const chain = [];
    let cur = a;
    while (cur && !visited.has(cur.idx)) { visited.add(cur.idx); chain.push(cur); cur = nextOf.get(cur.idx); }
    if (chain.length >= 2) loops.push({ closed: false, pts: chain });
  }
  // Closed loops
  for (const [a] of segs) {
    if (visited.has(a.idx)) continue;
    const chain = [];
    let cur = a;
    while (cur && !visited.has(cur.idx)) { visited.add(cur.idx); chain.push(cur); cur = nextOf.get(cur.idx); }
    if (chain.length >= 3) loops.push({ closed: true, pts: chain });
  }
  return loops;
}

// ---- Rolled Hem / Beveled Flange Return along any boundary loop on a surface -----------------------
// Sweeps a smooth cross-section profile `[[intoHoleDist, inwardNormalDist], ...]` off a trim loop.
// Starts at [0, 0] tangent to parent surface -> crisp G1 highlight roll into suspension bays, louvres, arches!
// rollR may be a function of the boundary point [s, w, h], for a rim that is tight on one side and full on another.
function emitTrimFlange(mesh, surf, loop, opts = {}) {
  const {
    flip = false, rollR = 0.008, depth = 0.045, rollSegs = 4, depthSegs = 2,
    zone = 0, innerZone = null, aoStart = 1.0, aoEnd = 0.25, part = mesh.curPart, mirror = true,
    inwardSign = 1,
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
    N[i] = flip ? [-fr.n[0], -fr.n[1], -fr.n[2]] : fr.n;
  }
  for (let i = 0; i < n; i++) {
    const iPrev = loop.closed ? (i - 1 + n) % n : Math.max(0, i - 1);
    const iNext = loop.closed ? (i + 1) % n : Math.min(n - 1, i + 1);
    const T = vNorm(vSub(P[iNext], P[iPrev]));
    // Kept surface is to the left of T; N x T points to the left (kept), so T x N points into the hole!
    B[i] = vScale(vNorm(vCross(T, N[i])), inwardSign);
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
      grid[i * m + k] = mesh.v(pos, nrm, z, ao, 0, 0, part);
    }
  }

  const iMax = loop.closed ? n : n - 1;
  for (let i = 0; i < iMax; i++) {
    const i2 = (i + 1) % n;
    for (let k = 0; k < m - 1; k++) {
      const a = grid[i * m + k], b = grid[i2 * m + k], c = grid[i2 * m + k + 1], d = grid[i * m + k + 1];
      if (inwardSign > 0) mesh.quad(a, d, c, b); else mesh.quad(a, b, c, d);
    }
  }
  if (mirror) mesh.mirrorRange(vStart, iStart);
}

// ---- Analytical Surface of Revolution (with explicit sharp creases!) -------------------------------
// axis: 'w' (wheel axle along w!), 's', or 'h'. profile: [{ r, a, sharp? }, ...]
// For wheels: center = [0, 0, 0], axis = 'w', so r = radius in (s, h) plane, a = axial offset along w!
function emitRevolve(mesh, center, axis, profile, segments, opts = {}) {
  const { zone = 0, ao = 1, part = mesh.curPart, mirror = false, closedProfile = true,
    uRange = [0, TAU], squishFn = null } = opts;
  const vStart = mesh.vertexCount, iStart = mesh.i.length;
  const m = profile.length;
  const evalZone = typeof zone === 'function' ? zone : () => zone;
  const evalAo = typeof ao === 'function' ? ao : () => ao;

  // Split profile into smooth segments at sharp vertices
  const segs = [];
  let cur = [];
  for (let k = 0; k < m; k++) {
    cur.push(profile[k]);
    if (profile[k].sharp && cur.length >= 2) {
      segs.push(cur);
      cur = [profile[k]];
    }
  }
  if (closedProfile && cur.length >= 1) {
    cur.push(profile[0]);
    segs.push(cur);
  } else if (cur.length >= 2) {
    segs.push(cur);
  }

  const fullCircle = Math.abs((uRange[1] - uRange[0]) - TAU) < 1e-6;
  const nPhi = fullCircle ? segments : segments + 1;

  for (const seg of segs) {
    const L = seg.length;
    // Compute smooth meridian normals (nr, na) for each vertex in seg
    const nrs = new Float64Array(L), nas = new Float64Array(L);
    for (let k = 0; k < L; k++) {
      const k0 = Math.max(0, k - 1), k1 = Math.min(L - 1, k + 1);
      const dr = seg[k1].r - seg[k0].r, da = seg[k1].a - seg[k0].a;
      const len = Math.hypot(dr, da) || 1;
      // Rotate tangent (dr, da) by -90 deg -> (da, -dr)
      nrs[k] = da / len; nas[k] = -dr / len;
    }
    const base = mesh.vertexCount;
    for (let s = 0; s < nPhi; s++) {
      const phi = uRange[0] + (uRange[1] - uRange[0]) * (s / segments);
      const c = Math.cos(phi), sn = Math.sin(phi);
      for (let k = 0; k < L; k++) {
        const r = seg[k].r, a = seg[k].a;
        const nr = nrs[k], na = nas[k];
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
        const z = seg[k].zone !== undefined ? seg[k].zone : evalZone(phi, r, a, p);
        const av = seg[k].ao !== undefined ? seg[k].ao : evalAo(phi, r, a, p);
        mesh.v(p, n, z, av, s / segments, k / (L - 1), part);
      }
    }
    for (let s = 0; s < segments; s++) {
      const sNext = fullCircle ? (s + 1) % segments : s + 1;
      for (let k = 0; k < L - 1; k++) {
        const a0 = base + s * L + k, a1 = a0 + 1;
        const b0 = base + sNext * L + k, b1 = b0 + 1;
        if (axis === 'w') mesh.quad(a0, a1, b1, b0); else mesh.quad(a0, b0, b1, a1);
      }
    }
  }
  if (mirror) mesh.mirrorRange(vStart, iStart);
  return { vStart, iStart };
}

// ---- Parallel-Transport Swept Solid along a 3D spine (wishbones, struts, mirror stalk, wiper) ------
function emitSweep(mesh, spine, sectionFn, opts = {}) {
  const {
    nSect = 16, zone = 0, ao = 1, part = mesh.curPart, mirror = true,
    capStart = true, capEnd = true, refUp = [0, 0, 1],
  } = opts;
  const n = spine.length;
  if (n < 2) return;
  const vStart = mesh.vertexCount, iStart = mesh.i.length;

  // Bishop parallel-transport frame along spine (zero twist!)
  const Ts = new Array(n), Ns = new Array(n), Bs = new Array(n);
  for (let i = 0; i < n; i++) {
    const p0 = spine[Math.max(0, i - 1)], p1 = spine[Math.min(n - 1, i + 1)];
    Ts[i] = vNorm(vSub(p1, p0));
  }
  let up = Math.abs(vDot(Ts[0], refUp)) > 0.92 ? [1, 0, 0] : refUp;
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

  // Evaluate 2D section points [u_N, u_B] at each spine station
  const rings = new Array(n);
  const ringN = new Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1);
    const pts2 = new Array(nSect);
    for (let k = 0; k < nSect; k++) pts2[k] = sectionFn(t, (k / nSect) * TAU);
    const r3 = new Array(nSect), n3 = new Array(nSect);
    for (let k = 0; k < nSect; k++) {
      const p2 = pts2[k];
      r3[k] = [
        spine[i][0] + Ns[i][0] * p2[0] + Bs[i][0] * p2[1],
        spine[i][1] + Ns[i][1] * p2[0] + Bs[i][1] * p2[1],
        spine[i][2] + Ns[i][2] * p2[0] + Bs[i][2] * p2[1],
      ];
      const prev = pts2[(k - 1 + nSect) % nSect], next = pts2[(k + 1) % nSect];
      const du = next[0] - prev[0], dv = next[1] - prev[1];
      const nl = Math.hypot(du, dv) || 1;
      const nu = dv / nl, nv = -du / nl;
      n3[k] = vNorm([
        Ns[i][0] * nu + Bs[i][0] * nv,
        Ns[i][1] * nu + Bs[i][1] * nv,
        Ns[i][2] * nu + Bs[i][2] * nv,
      ]);
    }
    rings[i] = r3; ringN[i] = n3;
  }

  const base = mesh.vertexCount;
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < nSect; k++) {
      mesh.v(rings[i][k], ringN[i][k], zone, ao, i / (n - 1), k / nSect, part);
    }
  }
  for (let i = 0; i < n - 1; i++) {
    for (let k = 0; k < nSect; k++) {
      const k2 = (k + 1) % nSect;
      mesh.quad(base + i * nSect + k, base + i * nSect + k2, base + (i + 1) * nSect + k2, base + (i + 1) * nSect + k);
    }
  }
  // End caps with flat end normals
  if (capStart) {
    const n0 = vScale(Ts[0], -1);
    const c = mesh.v(spine[0], n0, zone, ao * 0.85, 0, 0, part);
    const b0 = mesh.vertexCount;
    for (let k = 0; k < nSect; k++) mesh.v(rings[0][k], n0, zone, ao * 0.85, 0, 0, part);
    for (let k = 0; k < nSect; k++) mesh.tri(c, b0 + (k + 1) % nSect, b0 + k);
  }
  if (capEnd) {
    const n1 = Ts[n - 1];
    const c = mesh.v(spine[n - 1], n1, zone, ao * 0.85, 0, 0, part);
    const b1 = mesh.vertexCount;
    for (let k = 0; k < nSect; k++) mesh.v(rings[n - 1][k], n1, zone, ao * 0.85, 0, 0, part);
    for (let k = 0; k < nSect; k++) mesh.tri(c, b1 + k, b1 + (k + 1) % nSect);
  }
  // Verify outward normal orientation on first ring
  const midRef = spine[n >> 1];
  mesh.orientOutward(vStart, iStart, midRef);
  if (mirror) mesh.mirrorRange(vStart, iStart);
  return { vStart, iStart };
}

// ---- Aerodynamic Wing / Cambered Airfoil Loft (front wing, flaps, rear wing, turning vanes) --------
// stations: [{ le: [s,w,h], te: [s,w,h], up: [s,w,h], thickness, camber, teThick? }, ...]
// Emits smooth upper/lower airfoil skins with rounded leading edge and crisp thin trailing edge!
function emitWing(mesh, stations, opts = {}) {
  const {
    nChord = 20, zone = 0, ao = 1, part = mesh.curPart, mirror = true,
    capStart = true, capEnd = true,
  } = opts;
  const ns = stations.length;
  if (ns < 2) return;
  const vStart = mesh.vertexCount, iStart = mesh.i.length;

  // Cosine spacing concentrates points at the rounded leading edge & crisp trailing edge
  const evalProfile = (st, x, upper) => {
    const ch = vSub(st.te, st.le);
    const cLen = vLen(ch) || 0.1;
    const chDir = vScale(ch, 1 / cLen);
    // Orthogonalize up against chord
    const upRaw = st.up || [0, 0, 1];
    const up = vNorm(vSub(upRaw, vScale(chDir, vDot(upRaw, chDir))));
    const t = st.thickness || 0.025;
    const cam = st.camber || 0;
    const teT = st.teThick !== undefined ? st.teThick : 0.002;
    // NACA 4-digit smooth thickness distribution with finite TE thickness
    const yt = 5 * t * (0.2969 * Math.sqrt(Math.max(x, 0)) - 0.1260 * x - 0.3516 * x * x + 0.2843 * x * x * x - 0.1015 * x * x * x * x) + 0.5 * teT * x;
    const yc = 4 * cam * x * (1 - x);
    const y = yc + (upper ? yt : -yt) + (opts.sectionBend ? opts.sectionBend(st, x) : 0);
    return [
      st.le[0] + ch[0] * x + up[0] * y,
      st.le[1] + ch[1] * x + up[1] * y,
      st.le[2] + ch[2] * x + up[2] * y,
    ];
  };

  // Build continuous closed airfoil loop around LE (TE upper -> LE -> TE lower) with smooth normals
  const ringPts = new Array(ns);
  for (let i = 0; i < ns; i++) {
    // A branching foil can carry the exact welded perimeter into the next loft.
    if (stations[i].ring) { ringPts[i] = stations[i].ring; continue; }
    const arr = new Array(nChord * 2 + 1);
    for (let k = 0; k < arr.length; k++) {
      const upper = k <= nChord;
      const idx = upper ? (nChord - k) : (k - nChord);
      const x = 0.5 * (1 - Math.cos((idx / nChord) * Math.PI));
      arr[k] = evalProfile(stations[i], x, upper);
    }
    ringPts[i] = arr;
  }
  const M = ringPts[0].length;

  // Analytical finite-difference normals on the wing skin (split cleanly at trailing edge k=0 and k=M-1!)
  const base = mesh.vertexCount;
  for (let i = 0; i < ns; i++) {
    const i0 = Math.max(0, i - 1), i1 = Math.min(ns - 1, i + 1);
    for (let k = 0; k < M; k++) {
      const k0 = Math.max(0, k - 1), k1 = Math.min(M - 1, k + 1);
      const ts = vSub(ringPts[i1][k], ringPts[i0][k]);
      const tc = vSub(ringPts[i][k1], ringPts[i][k0]);
      const n = vNorm(vCross(ts, tc));
      const av = typeof ao === 'function' ? ao(ringPts[i][k], n) : ao;
      mesh.v(ringPts[i][k], n, zone, av, i / (ns - 1), k / (M - 1), part);
    }
  }
  for (let i = 0; i < ns - 1; i++) {
    for (let k = 0; k < M - 1; k++) {
      mesh.quad(base + i * M + k, base + (i + 1) * M + k, base + (i + 1) * M + k + 1, base + i * M + k + 1);
    }
  }
  // Close crisp trailing edge strip
  const teStart = mesh.vertexCount;
  for (let i = 0; i < ns; i++) {
    const chDir = vNorm(vSub(stations[i].te, stations[i].le));
    mesh.v(ringPts[i][0], chDir, zone, 0.7, 0, 0, part);
    mesh.v(ringPts[i][M - 1], chDir, zone, 0.7, 0, 0, part);
  }
  for (let i = 0; i < ns - 1; i++) {
    const a = teStart + i * 2, b = a + 1, c = a + 3, d = a + 2;
    mesh.quad(a, b, c, d);
  }
  // Caps
  const addCap = (si, sign) => {
    const p = ringPts[si];
    const cen = vLerp(stations[si].le, stations[si].te, 0.45);
    const spanT = vNorm(vSub(stations[Math.min(ns - 1, si + 1)].le, stations[Math.max(0, si - 1)].le));
    const nCap = vScale(spanT, sign);
    const cIdx = mesh.v(cen, nCap, zone, 0.8, 0, 0, part);
    const bIdx = mesh.vertexCount;
    for (let k = 0; k < M; k++) mesh.v(p[k], nCap, zone, 0.8, 0, 0, part);
    for (let k = 0; k < M - 1; k++) {
      if (sign < 0) mesh.tri(cIdx, bIdx + k, bIdx + k + 1); else mesh.tri(cIdx, bIdx + k + 1, bIdx + k);
    }
    if (sign < 0) mesh.tri(cIdx, bIdx + M - 1, bIdx); else mesh.tri(cIdx, bIdx, bIdx + M - 1);
  };
  if (capStart) addCap(0, -1);
  if (capEnd) addCap(ns - 1, 1);

  const midSt = stations[ns >> 1];
  mesh.orientOutward(vStart, iStart, vLerp(midSt.le, midSt.te, 0.5));
  if (mirror) mesh.mirrorRange(vStart, iStart);
  return { vStart, iStart, endRing: ringPts.at(-1), previousRing: ringPts.at(-2) };
}

// ---- Thickened Shell / Carbon Plate / Vane with Smooth Faces + Beveled Rim -------------------------
function emitThickSurface(mesh, surf, us, vs, thickness, opts = {}) {
  const {
    zone = 0, ao = 1, part = mesh.curPart, mirror = true, flip = false,
    capU0 = true, capU1 = true, capV0 = true, capV1 = true,
  } = opts;
  const nu = us.length, nv = vs.length;
  const vStart = mesh.vertexCount, iStart = mesh.i.length;
  const half = thickness * 0.5;
  const topIdx = new Int32Array(nu * nv);
  const botIdx = new Int32Array(nu * nv);
  const topP = new Array(nu * nv), botP = new Array(nu * nv), nArr = new Array(nu * nv);

  for (let i = 0; i < nu; i++) {
    for (let j = 0; j < nv; j++) {
      const k = i * nv + j;
      const fr = surf.frame(us[i], vs[j]);
      const n = flip ? [-fr.n[0], -fr.n[1], -fr.n[2]] : fr.n;
      nArr[k] = n;
      topP[k] = vAdd(fr.p, vScale(n, half));
      botP[k] = vAdd(fr.p, vScale(n, -half));
      const z = typeof zone === 'function' ? zone(us[i], vs[j], fr.p, n) : zone;
      const av = typeof ao === 'function' ? ao(us[i], vs[j], fr.p, n) : ao;
      topIdx[k] = mesh.v(topP[k], n, z, av, us[i], vs[j], part);
      botIdx[k] = mesh.v(botP[k], vScale(n, -1), z, av * 0.8, us[i], vs[j], part);
    }
  }
  for (let i = 0; i < nu - 1; i++) {
    for (let j = 0; j < nv - 1; j++) {
      const a = i * nv + j, b = (i + 1) * nv + j, c = (i + 1) * nv + j + 1, d = i * nv + j + 1;
      if (flip) {
        mesh.quad(topIdx[a], topIdx[d], topIdx[c], topIdx[b]);
        mesh.quad(botIdx[a], botIdx[b], botIdx[c], botIdx[d]);
      } else {
        mesh.quad(topIdx[a], topIdx[b], topIdx[c], topIdx[d]);
        mesh.quad(botIdx[a], botIdx[d], botIdx[c], botIdx[b]);
      }
    }
  }
  const stitchEdge = (indices, rev) => {
    const L = indices.length, base = mesh.vertexCount;
    for (let t = 0; t < L; t++) {
      const k = indices[t];
      const k0 = indices[Math.max(0, t - 1)], k1 = indices[Math.min(L - 1, t + 1)];
      const tang = vNorm(vSub(topP[k1], topP[k0]));
      const outN = vNorm(vCross(rev ? vScale(tang, -1) : tang, nArr[k]));
      const z = mesh.zone[topIdx[k]];
      mesh.v(topP[k], outN, z, 0.85, 0, 0, part);
      mesh.v(botP[k], outN, z, 0.75, 0, 0, part);
    }
    for (let t = 0; t < L - 1; t++) {
      const a = base + t * 2, b = a + 1, c = a + 3, d = a + 2;
      if (rev) mesh.quad(a, d, c, b); else mesh.quad(a, b, c, d);
    }
  };
  if (capV0) stitchEdge(Array.from({ length: nu }, (_, i) => i * nv), flip);
  if (capV1) stitchEdge(Array.from({ length: nu }, (_, i) => i * nv + (nv - 1)), !flip);
  if (capU0) stitchEdge(Array.from({ length: nv }, (_, j) => j), !flip);
  if (capU1) stitchEdge(Array.from({ length: nv }, (_, j) => (nu - 1) * nv + j), flip);

  if (mirror) mesh.mirrorRange(vStart, iStart);
  return { vStart, iStart };
}

export { TAU, clamp, lerp, sstep, sstep5, bankRamp, vAdd, vSub, vScale, vDot, vCross, vLen, vNorm, vLerp, linspace, Pchip1D, CubicSpline1D, pchipPts, cubicPts, clampedKnots, uniformKnots, NurbsCurve, NurbsSurface, UniformField, RailLoft, analyticSurface, sdfCircle, sdfEllipse, sdfCapsule, sdfRoundedBox, sdfPolygon, roundPolygon2D, sdfKeep, sdfHole, CarMesh, emitSurface, emitTrimFlange, emitRevolve, emitSweep, emitWing, emitThickSurface };
