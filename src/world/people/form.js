// Shapes for the driver's kit built from code (helmet.js, gear.js): smooth curves, and a mesh of grids and tubes that
// writes its thinned far version (figure.js draws it at a distance) from the same vertices.
const { PI, sin, cos, min, max, hypot } = Math;
const clamp01 = (x) => min(1, max(0, x)), lerp = (a, b, t) => a + (b - a) * t;
const ease = (a, b, x) => { const t = clamp01((x - a) / (b - a)); return t * t * (3 - 2 * t); };

// A smooth curve through [x, y] points (monotone cubic).
function curve(points) {
  const n = points.length, X = points.map((p) => p[0]), Y = points.map((p) => p[1]), m = new Array(n).fill(0);
  const d = X.slice(1).map((x, i) => (Y[i + 1] - Y[i]) / (x - X[i]));
  for (let i = 1; i < n - 1; i++) m[i] = d[i - 1] * d[i] <= 0 ? 0 : 2 / (1 / d[i - 1] + 1 / d[i]);
  m[0] = d[0]; m[n - 1] = d[n - 2];
  return (x) => {
    if (x <= X[0]) return Y[0];
    if (x >= X[n - 1]) return Y[n - 1];
    let i = 0;
    while (x > X[i + 1]) i++;
    const h = X[i + 1] - X[i], t = (x - X[i]) / h, u = 1 - t;
    return Y[i] * u * u * (1 + 2 * t) + m[i] * h * t * u * u + Y[i + 1] * t * t * (3 - 2 * t) - m[i + 1] * h * t * t * u;
  };
}

class Mesh {
  constructor() { this.p = []; this.n = []; this.uv = []; this.z = []; this.i = []; this.far = []; }

  vertex(p, n, zone, u = 0, v = 0) {
    this.p.push(p[0], p[1], p[2]); this.n.push(n[0], n[1], n[2]); this.uv.push(u, v);
    return this.z.push(zone) - 1;
  }

  // (rows + 1) x (cols + 1) points at(v, u, row, col) = [x, y, z] or [x, y, z, U, V] (their place in the shader's pattern,
  // else u and v). flip: which way it faces. step: [rows, cols] the far mesh skips, or null to leave it out of that.
  // normal(v, u): else from the faces.
  grid(rows, cols, zone, at, { flip = false, step = [2, 2], normal = null } = {}) {
    const base = this.z.length, w = cols + 1, P = [];
    for (let r = 0; r <= rows; r++) for (let c = 0; c <= cols; c++) P.push(at(r / rows, c / cols, r, c));
    const N = normal ? P.map((_, k) => normal(Math.floor(k / w) / rows, (k % w) / cols)) : faceNormals(P, rows, cols, flip);
    P.forEach((p, k) => this.vertex(p, N[k], zone, p[3] ?? (k % w) / cols, p[4] ?? Math.floor(k / w) / rows));
    const fill = (list, dr, dc) => {
      const tri = (a, b, c) => { if (a !== b && b !== c && a !== c) flip ? list.push(a, c, b) : list.push(a, b, c); };
      for (let r = 0; r < rows; r += dr) for (let c = 0; c < cols; c += dc) {
        const a = base + r * w, d = base + min(rows, r + dr) * w, e = min(cols, c + dc);
        tri(a + c, a + e, d + e); tri(a + c, d + e, d + c);
      }
    };
    fill(this.i, 1, 1);
    if (step) fill(this.far, step[0], step[1]);
    return base;
  }

  // A tube along points, `outs` the side of each that U = 0 faces; radius a number or r(t), t = 0..1 along it.
  tube(points, outs, radius, zone, { sides = 8, closed = false, step = null } = {}) {
    const n = points.length, frames = points.map((_, k) => {
      const a = points[closed ? (k + n - 1) % n : max(0, k - 1)], b = points[closed ? (k + 1) % n : min(n - 1, k + 1)];
      const d = b.map((v, j) => v - a[j]), l = hypot(...d) || 1, t = d.map((v) => v / l), o = outs[k], along = o[0] * t[0] + o[1] * t[1] + o[2] * t[2];
      const u = o.map((v, j) => v - along * t[j]), m = hypot(...u) || 1, U = u.map((v) => v / m);
      return [U, [t[1] * U[2] - t[2] * U[1], t[2] * U[0] - t[0] * U[2], t[0] * U[1] - t[1] * U[0]]];
    });
    this.grid(closed ? n : n - 1, sides, zone, (_, u, k) => {
      const q = k % n, [U, S] = frames[q], a = -u * 2 * PI, r = typeof radius === 'function' ? radius(q / (n - 1)) : radius;
      return points[q].map((v, j) => v + r * (cos(a) * U[j] + sin(a) * S[j]));
    }, { step, flip: true });
  }

  done() {
    return { positions: Float32Array.from(this.p), normals: Float32Array.from(this.n), uv: Float32Array.from(this.uv), zones: Uint8Array.from(this.z), indices: Uint32Array.from(this.i), far: Uint32Array.from(this.far) };
  }
}

// Smooth normals of a grid of points; the seam of one that closes on itself is smooth too.
function faceNormals(P, rows, cols, flip) {
  const w = cols + 1, N = P.map(() => [0, 0, 0]), same = (a, b) => hypot(P[a][0] - P[b][0], P[a][1] - P[b][1], P[a][2] - P[b][2]) < 1e-7;
  const face = (a, b, c) => {
    const ux = P[b][0] - P[a][0], uy = P[b][1] - P[a][1], uz = P[b][2] - P[a][2], vx = P[c][0] - P[a][0], vy = P[c][1] - P[a][1], vz = P[c][2] - P[a][2];
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    for (const q of [a, b, c]) { N[q][0] += x; N[q][1] += y; N[q][2] += z; }
  };
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) { const a = r * w + c; face(a, a + 1, a + w + 1); face(a, a + w + 1, a + w); }
  if (same(0, cols) && same(rows * w, rows * w + cols)) for (let r = 0; r <= rows; r++) for (let k = 0; k < 3; k++) N[r * w][k] = N[r * w + cols][k] = N[r * w][k] + N[r * w + cols][k];
  return N.map((v) => { const l = (hypot(...v) || 1) * (flip ? -1 : 1); return v.map((x) => x / l); });
}

export { clamp01, lerp, ease, curve, Mesh };
