// Class-A procedural CAD / NURBS / trimmed B-spline surfacing kernel for Alpenglow cars.
// Authoring Car Frame: [s, w, h] in metres (s = aft from wheelbase midpoint, w = right, h = up).
// Emits directly into Alpenglow MODEL frame: [x = w, y = h, z = s] (det = +1, right-handed).
import { TAU, clamp, lerp, smoothstep as sstep } from '../../../core/math.js';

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

function linspace(a, b, n) {
  const out = new Array(n);
  if (n <= 1) { out[0] = a; return out; }
  const inv = 1 / (n - 1);
  for (let i = 0; i < n; i++) out[i] = a + (b - a) * (i * inv);
  return out;
}

// Index of the knot interval of sorted xs that holds x (clamped to the end intervals).
function segIndex(xs, x) {
  const n = xs.length;
  if (x <= xs[0]) return 0;
  if (x >= xs[n - 1]) return n - 2;
  let lo = 0, hi = n - 2;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (xs[mid] <= x) lo = mid; else hi = mid - 1; }
  return lo;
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
  eval(x) {
    const xs = this.xs, ys = this.ys;
    if (x <= xs[0]) return ys[0] + this.m[0] * (x - xs[0]);
    if (x >= xs[xs.length - 1]) return ys[ys.length - 1] + this.m[ys.length - 1] * (x - xs[xs.length - 1]);
    const i = segIndex(xs, x), hi = this.h[i], t = (x - xs[i]) / hi, t2 = t * t, t3 = t2 * t;
    return (2 * t3 - 3 * t2 + 1) * ys[i] + (t3 - 2 * t2 + t) * hi * this.m[i]
      + (-2 * t3 + 3 * t2) * ys[i + 1] + (t3 - t2) * hi * this.m[i + 1];
  }
  deriv(x) {
    const xs = this.xs, ys = this.ys;
    if (x <= xs[0]) return this.m[0];
    if (x >= xs[xs.length - 1]) return this.m[ys.length - 1];
    const i = segIndex(xs, x), hi = this.h[i], t = (x - xs[i]) / hi, t2 = t * t;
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
  eval(x) {
    const xs = this.xs, ys = this.ys, n = xs.length;
    if (x < xs[0]) return ys[0] + this.deriv(xs[0]) * (x - xs[0]);
    if (x > xs[n - 1]) return ys[n - 1] + this.deriv(xs[n - 1]) * (x - xs[n - 1]);
    const i = segIndex(xs, x), hi = this.h[i], dx0 = xs[i + 1] - x, dx1 = x - xs[i];
    return (this.M[i] * dx0 * dx0 * dx0 + this.M[i + 1] * dx1 * dx1 * dx1) / (6 * hi)
      + (ys[i] / hi - this.M[i] * hi / 6) * dx0 + (ys[i + 1] / hi - this.M[i + 1] * hi / 6) * dx1;
  }
  deriv(x) {
    const xs = this.xs, ys = this.ys, n = xs.length;
    const xc = clamp(x, xs[0], xs[n - 1]);
    const i = segIndex(xs, xc), hi = this.h[i], dx0 = xs[i + 1] - xc, dx1 = xc - xs[i];
    return (-this.M[i] * dx0 * dx0 + this.M[i + 1] * dx1 * dx1) / (2 * hi)
      + (ys[i + 1] - ys[i]) / hi - (this.M[i + 1] - this.M[i]) * hi / 6;
  }
}

// Convenience: build a 1D spline from [[x, y], ...] pairs
const pchipPts = (pts) => new Pchip1D(pts.map((p) => p[0]), pts.map((p) => p[1]));
const cubicPts = (pts, d0 = null, d1 = null) => new CubicSpline1D(pts.map((p) => p[0]), pts.map((p) => p[1]), d0, d1);

// A curve through points (of any dimension), one 1D spline per axis (make = cubicPts or pchipPts). Its parameter is the
// point index, or with chord = true the chord length scaled to [0, 1] (and clamped there).
function curveThrough(points, make = cubicPts, chord = false) {
  let t = points.map((_, i) => i);
  if (chord) {
    t = [0];
    for (let i = 1; i < points.length; i++) t.push(t[i - 1] + Math.hypot(...points[i].map((x, j) => x - points[i - 1][j])));
    const last = t.at(-1);
    t = t.map((x) => x / last);
  }
  const axes = points[0].map((_, j) => make(points.map((p, i) => [t[i], p[j]])));
  return chord ? (u) => axes.map((c) => c.eval(clamp(u, 0, 1))) : (u) => axes.map((c) => c.eval(u));
}

// Corner-cutting (Chaikin) rounding of a closed 2D polygon: each pass replaces an edge by its quarter points.
function chaikin(loop, passes) {
  let p = loop;
  for (let k = 0; k < passes; k++) p = p.flatMap((a, i) => { const b = p[(i + 1) % p.length]; return [0.25, 0.75].map((t) => [lerp(a[0], b[0], t), lerp(a[1], b[1], t)]); });
  return p;
}
// Grid lines along coordinate k covering a loop, about `step` apart.
function spanLines(loop, k, step) {
  const v = loop.map((p) => p[k]), a = Math.min(...v) - 1e-4, b = Math.max(...v) + 1e-4;
  return linspace(a, b, Math.ceil((b - a) / step) + 1);
}

// ---- Clamped B-Spline & Rational NURBS Surfaces ----------------------------------------------------
function uniformKnots(nCtrl, degree = 3, t0 = 0, t1 = 1) {
  const m = nCtrl + degree + 1;
  const out = new Array(m);
  const inner = nCtrl - degree;
  for (let i = 0; i <= degree; i++) out[i] = t0;
  for (let i = 1; i < inner; i++) out[degree + i] = t0 + (t1 - t0) * (i / inner);
  for (let i = nCtrl; i < m; i++) out[i] = t1;
  return out;
}

// Cox-de Boor basis and first derivative. Each surface axis owns its scratch table.
// The result is consumed by frame() before the next evaluation of that axis.
function basisEvaluator(knots, p) {
  const n = knots.length - p - 1, u0 = knots[p], u1 = knots[n];
  const ndu = Array.from({ length: p + 1 }, () => new Float64Array(p + 1));
  const left = new Float64Array(p + 1), right = new Float64Array(p + 1);
  const result = { span: p, N: new Float64Array(p + 1), dN: new Float64Array(p + 1) };
  let previous;
  ndu[0][0] = 1;
  return (u) => {
    u = clamp(u, u0, u1);
    if (u === previous) return result;
    previous = u;
    let lo = p, hi = n;
    while (lo < hi - 1) {
      const mid = (lo + hi) >> 1;
      if (u < knots[mid]) hi = mid; else lo = mid;
    }
    let span = lo;
    while (span > p && knots[span] >= u1) span--;
    result.span = span;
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
    for (let r = 0; r <= p; r++) {
      result.N[r] = ndu[r][p];
      let d = 0;
      if (r > 0 && ndu[p][r - 1] > 1e-14) d += ndu[r - 1][p - 1] / ndu[p][r - 1];
      if (r < p && ndu[p][r] > 1e-14) d -= ndu[r][p - 1] / ndu[p][r];
      result.dN[r] = d * p;
    }
    return result;
  };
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
    this.basisU = basisEvaluator(this.knotsU, this.degU);
    this.basisV = basisEvaluator(this.knotsV, this.degV);
    this.weights = weights;
  }
  get domain() {
    return [this.knotsU[this.degU], this.knotsU[this.nu], this.knotsV[this.degV], this.knotsV[this.nv]];
  }
  frame(u, v) {
    const bu = this.basisU(u);
    const bv = this.basisV(v);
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

// Wrap any analytical function fn(u, v) -> [s, w, h] with exact central-diff tangents & analytical normal.
function analyticSurface(fn, du = 1e-4, dv = 1e-4) {
  return {
    point: fn,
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
  // Vertices given a zero or NaN normal (v() falls back to +h), over all meshes; tools/rb17/audit.mjs reports it.
  static badNormals = 0;
  get vertexCount() { return this.zone.length; }

  // Add vertex in Car Frame [s, w, h] with unit normal [ns, nw, nh]
  // Converted to MODEL frame: x = w, y = h, z = s (det = +1)
  v(p, n, zone, ao = 1, part = this.curPart) {
    this.p.push(p[1], p[2], p[0]);
    const nl = Math.hypot(n[0], n[1], n[2]);
    if (nl > 1e-12) this.n.push(n[1] / nl, n[2] / nl, n[0] / nl);
    else { this.n.push(0, 1, 0); CarMesh.badNormals++; }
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

  // Emit a mirrored copy of triangles/vertices added since vStart / iStart across w = 0 (MODEL x = 0)
  mirrorRange(vStart, iStart, mirroredPart = null) {
    const vEnd = this.zone.length, iEnd = this.i.length;
    const offset = vEnd - vStart;
    for (let k = vStart; k < vEnd; k++) {
      this.p.push(-this.p[k * 3], this.p[k * 3 + 1], this.p[k * 3 + 2]);
      this.n.push(-this.n[k * 3], this.n[k * 3 + 1], this.n[k * 3 + 2]);
      this.zone.push(this.zone[k]);
      this.ao.push(this.ao[k]);
      this.part.push(mirroredPart ?? this.part[k]);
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
    const ix = this.i;
    let kept = 0;
    for (let t = 0; t < ix.length; t += 3) {
      const a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
      const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
      const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      if (!(nx * nx + ny * ny + nz * nz > 4e-20)) continue;
      const facing = nx * (n[a] + n[b] + n[c]) + ny * (n[a + 1] + n[b + 1] + n[c + 1]) + nz * (n[a + 2] + n[b + 2] + n[c + 2]);
      const second = ix[t + 1], third = ix[t + 2];
      ix[kept++] = ix[t];
      ix[kept++] = facing < 0 ? third : second;
      ix[kept++] = facing < 0 ? second : third;
    }
    ix.length = kept;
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
    trim = null, flip = false, zone = 0, ao = 1, part = mesh.curPart, mirror = true, collectUv = false,
  } = opts;
  const nu = us.length, nv = vs.length;
  const vStart = mesh.vertexCount, iStart = mesh.i.length;

  const evalZone = typeof zone === 'function' ? zone : () => zone;
  const evalAo = typeof ao === 'function' ? ao : () => ao;
  const uvs = collectUv ? [] : null;
  // Trim tests need positions only; a surface may expose point() to skip the tangent evaluations.
  const pointOf = surf.point ?? ((u, v) => surf.frame(u, v).p);

  const frames = new Array(nu * nv);
  const fval = trim ? new Float64Array(nu * nv) : null;
  const vidx = new Int32Array(nu * nv).fill(-1);

  const addUV = (u, v, fr = null) => {
    const f = fr || surf.frame(u, v);
    const n = flip ? [-f.n[0], -f.n[1], -f.n[2]] : f.n;
    if (uvs) uvs.push(u, v);
    return mesh.v(f.p, n, evalZone(u, v, f.p, n), evalAo(u, v, f.p, n), part);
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
      const fm = trim(um, vm, pointOf(um, vm));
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
          if (trim(um, vm, pointOf(um, vm)) >= 0) {
            emitPoly([c0(), a.idx, b.idx, c2(), c.idx, d.idx]); seg(a, b); seg(c, d);
          } else {
            emitPoly([c0(), a.idx, d.idx]); emitPoly([c2(), c.idx, b.idx]); seg(a, d); seg(c, b);
          }
          break;
        }
        case 10: {
          const um = 0.5 * (us[i] + us[i + 1]), vm = 0.5 * (vs[j] + vs[j + 1]);
          const a = e0(), b = e1(), c = e2(), d = e3();
          if (trim(um, vm, pointOf(um, vm)) >= 0) {
            emitPoly([c1(), b.idx, c.idx, c3(), d.idx, a.idx]); seg(b, c); seg(d, a);
          } else {
            emitPoly([c1(), b.idx, a.idx]); emitPoly([c3(), d.idx, c.idx]); seg(b, a); seg(d, c);
          }
          break;
        }
      }
    }
  }

  if (mirror) mesh.mirrorRange(vStart, iStart);

  // Chain boundary segments into ordered polylines (closed or open)
  const loops = chainBoundarySegments(boundarySegs);
  return uvs ? { loops, vStart, iStart, uvs } : { loops, vStart, iStart };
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
  const P = new Array(n), N = new Array(n), N0 = new Array(n), B = new Array(n);
  for (let i = 0; i < n; i++) {
    const fr = surf.frame(pts[i].u, pts[i].v);
    P[i] = fr.p;
    N0[i] = fr.n;
    N[i] = flip ? [-fr.n[0], -fr.n[1], -fr.n[2]] : fr.n;
  }
  for (let i = 0; i < n; i++) {
    const iPrev = loop.closed ? (i - 1 + n) % n : Math.max(0, i - 1);
    const iNext = loop.closed ? (i + 1) % n : Math.min(n - 1, i + 1);
    const T = vNorm(vSub(P[iNext], P[iPrev]));
    // The kept surface lies left of T in (u, v), which is n x T for the unflipped normal n = su x sv,
    // whichever side is shown: T x n points into the hole.
    B[i] = vNorm(vCross(T, N0[i]));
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
      grid[i * m + k] = mesh.v(pos, nrm, z, ao, part);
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

// ---- Analytical Surface of Revolution (with explicit sharp creases!) -------------------------------
// axis: 'w' (wheel axle along w!), 's', or 'h'. profile: [{ r, a, sharp? }, ...]
// For wheels: center = [0, 0, 0], axis = 'w', so r = radius in (s, h) plane, a = axial offset along w!
function emitRevolve(mesh, center, axis, profile, segments, opts = {}) {
  const { zone = 0, ao = 1, part = mesh.curPart, mirror = false, closedProfile = true,
    uRange = [0, TAU], squishFn = null, flip = false } = opts;
  const sign = flip ? -1 : 1; // flip turns the meridian normals (and the winding) round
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
    const last = cur[cur.length - 1];
    if (Math.hypot(last.r - profile[0].r, last.a - profile[0].a) > 1e-9) cur.push(profile[0]);
    if (cur.length >= 2) segs.push(cur);
  } else if (cur.length >= 2) {
    segs.push(cur);
  }

  const fullCircle = Math.abs((uRange[1] - uRange[0]) - TAU) < 1e-6;
  const nPhi = fullCircle ? segments : segments + 1;

  for (const seg of segs) {
    const L = seg.length;
    // Arc-length-weighted meridian normals (skips zero-length edges so duplicate points never emit [0,0,0])
    const nrs = new Float64Array(L), nas = new Float64Array(L);
    for (let k = 0; k < L; k++) {
      let nr = 0, na = 0;
      if (k > 0) {
        const dr = seg[k].r - seg[k - 1].r, da = seg[k].a - seg[k - 1].a, l = Math.hypot(dr, da);
        if (l > 1e-9) { nr += sign * da / l; na += -sign * dr / l; }
      }
      if (k < L - 1) {
        const dr = seg[k + 1].r - seg[k].r, da = seg[k + 1].a - seg[k].a, l = Math.hypot(dr, da);
        if (l > 1e-9) { nr += sign * da / l; na += -sign * dr / l; }
      }
      const len = Math.hypot(nr, na) || 1;
      nrs[k] = nr / len; nas[k] = na / len;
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
        mesh.v(p, n, z, av, part);
      }
    }
    for (let s = 0; s < segments; s++) {
      const sNext = fullCircle ? (s + 1) % segments : s + 1;
      for (let k = 0; k < L - 1; k++) {
        const a0 = base + s * L + k, a1 = a0 + 1;
        const b0 = base + sNext * L + k, b1 = b0 + 1;
        if ((axis === 'w') !== flip) mesh.quad(a0, a1, b1, b0); else mesh.quad(a0, b0, b1, a1);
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
    capStart = true, capEnd = true, refUp = [0, 0, 1], orient = true,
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
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1), r3 = new Array(nSect);
    for (let k = 0; k < nSect; k++) {
      const p2 = sectionFn(t, (k / nSect) * TAU);
      r3[k] = [
        spine[i][0] + Ns[i][0] * p2[0] + Bs[i][0] * p2[1],
        spine[i][1] + Ns[i][1] * p2[0] + Bs[i][1] * p2[1],
        spine[i][2] + Ns[i][2] * p2[0] + Bs[i][2] * p2[1],
      ];
    }
    rings[i] = r3;
  }

  const evalAo = typeof ao === 'function' ? ao : () => ao;
  const base = mesh.vertexCount;
  for (let i = 0; i < n; i++) {
    const i0 = Math.max(0, i - 1), i1 = Math.min(n - 1, i + 1), t = i / (n - 1);
    for (let k = 0; k < nSect; k++) {
      const kPrev = (k - 1 + nSect) % nSect, kNext = (k + 1) % nSect;
      const tSpine = vSub(rings[i1][k], rings[i0][k]);
      const tTheta = vSub(rings[i][kNext], rings[i][kPrev]);
      const cr = vCross(tTheta, tSpine);
      const nrm = vLen(cr) > 1e-14 ? vNorm(cr) : vNorm(vSub(rings[i][k], spine[i]));
      mesh.v(rings[i][k], nrm, zone, evalAo(t, k / nSect, rings[i][k], nrm), part);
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
    const c = mesh.v(spine[0], n0, zone, evalAo(0, 0, spine[0], n0) * 0.88, part);
    const b0 = mesh.vertexCount;
    for (let k = 0; k < nSect; k++) mesh.v(rings[0][k], n0, zone, evalAo(0, k / nSect, rings[0][k], n0) * 0.88, part);
    for (let k = 0; k < nSect; k++) mesh.tri(c, b0 + (k + 1) % nSect, b0 + k);
  }
  if (capEnd) {
    const n1 = Ts[n - 1];
    const c = mesh.v(spine[n - 1], n1, zone, evalAo(1, 0, spine[n - 1], n1) * 0.88, part);
    const b1 = mesh.vertexCount;
    for (let k = 0; k < nSect; k++) mesh.v(rings[n - 1][k], n1, zone, evalAo(1, k / nSect, rings[n - 1][k], n1) * 0.88, part);
    for (let k = 0; k < nSect; k++) mesh.tri(c, b1 + k, b1 + (k + 1) % nSect);
  }
  if (orient) mesh.orientOutward(vStart, iStart, spine[n >> 1]);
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
    const y = yc + (upper ? yt : -yt);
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
      mesh.v(ringPts[i][k], n, zone, av, part);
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
    mesh.v(ringPts[i][0], chDir, zone, 0.7, part);
    mesh.v(ringPts[i][M - 1], chDir, zone, 0.7, part);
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
    const cIdx = mesh.v(cen, nCap, zone, 0.8, part);
    const bIdx = mesh.vertexCount;
    for (let k = 0; k < M; k++) mesh.v(p[k], nCap, zone, 0.8, part);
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
  return { vStart, iStart };
}

// Side wall joining two offset faces along a run of grid indices: A and B hold the faces' points, N the normals of A.
// zone is a number or a function of the grid index.
function stitchRim(mesh, list, A, B, N, { zone, aoA, aoB, part = mesh.curPart, rev = false }) {
  const L = list.length, base = mesh.vertexCount, zoneAt = typeof zone === 'function' ? zone : () => zone;
  for (let t = 0; t < L; t++) {
    const k = list[t], k0 = list[Math.max(0, t - 1)], k1 = list[Math.min(L - 1, t + 1)];
    const tang = vNorm(vSub(A[k1], A[k0]));
    const outN = vNorm(vCross(rev ? vScale(tang, -1) : tang, N[k])), z = zoneAt(k);
    mesh.v(A[k], outN, z, aoA, part);
    mesh.v(B[k], outN, z, aoB, part);
  }
  for (let t = 0; t < L - 1; t++) {
    const a = base + t * 2, b = a + 1, c = a + 3, d = a + 2;
    if (rev) mesh.quad(a, d, c, b); else mesh.quad(a, b, c, d);
  }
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
      topIdx[k] = mesh.v(topP[k], n, z, av, part);
      botIdx[k] = mesh.v(botP[k], vScale(n, -1), z, av * 0.8, part);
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
  const stitchEdge = (indices, rev) => stitchRim(mesh, indices, topP, botP, nArr, { zone: (k) => mesh.zone[topIdx[k]], aoA: 0.85, aoB: 0.75, part, rev });
  if (capV0) stitchEdge(Array.from({ length: nu }, (_, i) => i * nv), flip);
  if (capV1) stitchEdge(Array.from({ length: nu }, (_, i) => i * nv + (nv - 1)), !flip);
  if (capU0) stitchEdge(Array.from({ length: nv }, (_, j) => j), !flip);
  if (capU1) stitchEdge(Array.from({ length: nv }, (_, j) => (nu - 1) * nv + j), flip);

  if (mirror) mesh.mirrorRange(vStart, iStart);
  return { vStart, iStart };
}

export { TAU, clamp, lerp, sstep, sstep5, vAdd, vSub, vScale, vDot, vCross, vLen, vNorm, vLerp, linspace, CubicSpline1D, pchipPts, cubicPts, curveThrough, chaikin, spanLines, NurbsSurface, analyticSurface, sdfPolygon, CarMesh, emitSurface, emitTrimFlange, emitRevolve, emitSweep, emitWing, emitThickSurface, stitchRim };
