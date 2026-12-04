// The procedural stand-in car: a simple closed-wheel prototype built from lofted rings and lathed parts.
import { TAU, smoothstep as sstep } from '../../core/math.js';
import { ZONE } from './zones.js';

class Geo {
  constructor() { this.p = []; this.zone = []; this.ao = []; this.i = []; this.parts = []; this.part = 0; }
  get count() { return this.zone.length; }
  v(x, y, z, zone, ao = 1) { this.p.push(x, y, z); this.zone.push(zone); this.ao.push(ao); this.parts.push(this.part); return this.zone.length - 1; }
  quad(a, b, c, d) { this.i.push(a, b, c, a, c, d); }
  tri(a, b, c) { this.i.push(a, b, c); }
  // Flip the triangles added since `from` if they face toward the reference point `c` (parts are built convex-ish).
  orient(from, c) {
    const p = this.p, ix = this.i;
    let s = 0;
    for (let t = from; t < ix.length; t += 3) {
      const a = ix[t] * 3, b = ix[t + 1] * 3, d = ix[t + 2] * 3;
      const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
      const vx = p[d] - p[a], vy = p[d + 1] - p[a + 1], vz = p[d + 2] - p[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      s += nx * ((p[a] + p[b] + p[d]) / 3 - c[0]) + ny * ((p[a + 1] + p[b + 1] + p[d + 1]) / 3 - c[1]) + nz * ((p[a + 2] + p[b + 2] + p[d + 2]) / 3 - c[2]);
    }
    if (s < 0) for (let t = from; t < ix.length; t += 3) { const k = ix[t + 1]; ix[t + 1] = ix[t + 2]; ix[t + 2] = k; }
  }
  // Area-weighted smooth normals; vertices are shared only where the surface should be smooth.
  build() {
    const p = this.p, ix = this.i, n = new Float32Array(p.length);
    for (let t = 0; t < ix.length; t += 3) {
      const a = ix[t] * 3, b = ix[t + 1] * 3, d = ix[t + 2] * 3;
      const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
      const vx = p[d] - p[a], vy = p[d + 1] - p[a + 1], vz = p[d + 2] - p[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      for (const k of [a, b, d]) { n[k] += nx; n[k + 1] += ny; n[k + 2] += nz; }
    }
    for (let k = 0; k < n.length; k += 3) {
      const l = Math.hypot(n[k], n[k + 1], n[k + 2]) || 1;
      n[k] /= l; n[k + 1] /= l; n[k + 2] /= l;
    }
    const out = { positions: new Float32Array(p), normals: n, zones: new Uint8Array(this.zone), ao: new Float32Array(this.ao), indices: new Uint32Array(ix) };
    if (this.parts.some((x) => x)) out.parts = new Uint8Array(this.parts);
    return out;
  }
}

// Loft of super-elliptic rings along Z. st: [{ z, cx, w, y0, y1, n }] (half-width w, bottom y0, top y1, exponent n).
// zoneOf(x, y, z) picks the zone of the quad whose first corner sits there.
function loft(g, st, K, zoneOf, split = 0.36) {
  const from = g.i.length, base = g.count;
  let ax = 0, ay = 0, az = 0;
  for (const S of st) {
    const cy = S.y0 + (S.y1 - S.y0) * split, e = 2 / S.n;
    for (let k = 0; k < K; k++) {
      const a = (k / K) * TAU, c = Math.cos(a), s = Math.sin(a);
      const x = S.cx + S.w * Math.sign(c) * Math.pow(Math.abs(c), e);
      const y = cy + (s > 0 ? S.y1 - cy : cy - S.y0) * Math.sign(s) * Math.pow(Math.abs(s), e);
      g.v(x, y, S.z, zoneOf(x, y, S.z), 0.45 + 0.55 * sstep(0.06, 0.42, y));
    }
    ax += S.cx; ay += cy; az += S.z;
  }
  for (let s = 0; s + 1 < st.length; s++) for (let k = 0; k < K; k++) {
    const a = base + s * K + k, b = base + s * K + (k + 1) % K;
    g.quad(a, b, b + K, a + K);
  }
  g.orient(from, [ax / st.length, ay / st.length, az / st.length]);
  // end caps oriented individually against their neighbouring ring centre
  for (const s of [0, st.length - 1]) {
    const S = st[s], N = st[s === 0 ? 1 : s - 1], cy = S.y0 + (S.y1 - S.y0) * split, ny = N.y0 + (N.y1 - N.y0) * split;
    const fCap = g.i.length, c = g.v(S.cx, cy, S.z, zoneOf(S.cx, cy, S.z), 0.6);
    for (let k = 0; k < K; k++) g.tri(c, base + s * K + k, base + s * K + (k + 1) % K);
    g.orient(fCap, [N.cx, ny, N.z]);
  }
}

// Convex prism: a polygon poly ([[a, b], ...]) extruded from e0 to e1, at(p, e) placing polygon point p at extrusion
// e. Hard edges. prismX: polygon in the (z, y) plane extruded along X; prismZ: in the (x, y) plane along Z.
function prism(g, poly, e0, e1, zone, ao, at) {
  const n = poly.length;
  let ca = 0, cb = 0;
  for (const q of poly) { ca += q[0] / n; cb += q[1] / n; }
  const ctr = at([ca, cb], (e0 + e1) / 2);
  for (const e of [e0, e1]) {
    const fCap = g.i.length, c = g.v(...at([ca, cb], e), zone, ao), b = g.count;
    for (const q of poly) g.v(...at(q, e), zone, ao);
    for (let k = 0; k < n; k++) g.tri(c, b + k, b + (k + 1) % n);
    g.orient(fCap, ctr);
  }
  const fSide = g.i.length;
  for (let k = 0; k < n; k++) {
    const q = poly[k], r = poly[(k + 1) % n];
    g.quad(g.v(...at(q, e0), zone, ao), g.v(...at(q, e1), zone, ao), g.v(...at(r, e1), zone, ao), g.v(...at(r, e0), zone, ao));
  }
  g.orient(fSide, ctr);
}
const prismX = (g, poly, x0, x1, zone, ao = 1) => prism(g, poly, x0, x1, zone, ao, (q, x) => [x, q[1], q[0]]);
const prismZ = (g, poly, z0, z1, zone, ao = 1) => prism(g, poly, z0, z1, zone, ao, (q, z) => [q[0], q[1], z]);
const box = (g, x0, x1, y0, y1, z0, z1, zone, ao = 1) => prismX(g, [[z0, y0], [z0, y1], [z1, y1], [z1, y0]], x0, x1, zone, ao);

// Surface of revolution about the X axis. prof: [[x, r], ...]; smooth along the profile.
function lathe(g, prof, seg, zone, ao = 1) {
  const from = g.i.length, base = g.count, m = prof.length;
  for (let s = 0; s <= seg; s++) {
    const a = (s / seg) * TAU, c = Math.cos(a), sn = Math.sin(a);
    for (const q of prof) g.v(q[0], q[1] * c, q[1] * sn, zone, ao);
  }
  for (let s = 0; s < seg; s++) for (let k = 0; k + 1 < m; k++) {
    const a = base + s * m + k;
    g.quad(a, a + 1, a + m + 1, a + m);
  }
  return from;
}

const interp = (pts, x) => {       // piecewise-linear table lookup with smooth ends: pts [[x, v], ...]
  if (x <= pts[0][0]) return pts[0][1];
  for (let i = 1; i < pts.length; i++) if (x <= pts[i][0]) {
    const t = (x - pts[i - 1][0]) / (pts[i][0] - pts[i - 1][0]);
    const s = t * t * (3 - 2 * t);
    return pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * (0.5 * t + 0.5 * s);
  }
  return pts[pts.length - 1][1];
};

const ngon = (x, y, r, n = 10) => Array.from({ length: n }, (_, k) => [x + r * Math.cos(k / n * TAU), y + r * Math.sin(k / n * TAU)]);

// Steering wheel, display and dash of the stand-in. The wheel is built in its own frame (x right, y up the wheel's
// face, z toward the driver) and laid back by `tilt` so the display faces the driver's eyes. Returns what the rig and
// the anchors need: the hub, the column axis (pointing forward) and the display rectangle, all in the MODEL frame.
function addCockpit(g, Z) {
  const hub = [0, 0.70, -0.50], tilt = 20 * Math.PI / 180, ct = Math.cos(tilt), st = Math.sin(tilt);
  const place = (x, y, z) => [hub[0] + x, hub[1] + y * ct + z * st, hub[2] - y * st + z * ct];
  // ---- dash: a carbon cowl rising toward the driver under the windscreen base (it follows the canopy's plan), with
  // a switch panel on the face behind the wheel
  {
    const from = g.i.length, sec = [[-0.93, 0.19, 0.6], [-0.76, 0.31, 0.632], [-0.6, 0.365, 0.662]];     // [z, half width, top]
    for (let k = 0; k + 1 < sec.length; k++) {
      const a = sec[k], b = sec[k + 1];
      g.quad(g.v(-a[1], a[2], a[0], Z.CARBON, 0.85), g.v(a[1], a[2], a[0], Z.CARBON, 0.85), g.v(b[1], b[2], b[0], Z.CARBON, 0.85), g.v(-b[1], b[2], b[0], Z.CARBON, 0.85));
    }
    // the face toward the driver: a short lip, then the panel falling away under it
    const e = sec[sec.length - 1], lip = [e[0] + 0.012, e[2] - 0.03], foot = [e[0] - 0.05, 0.5];
    g.quad(g.v(-e[1], e[2], e[0], Z.TRIM, 0.7), g.v(e[1], e[2], e[0], Z.TRIM, 0.7), g.v(e[1], lip[1], lip[0], Z.TRIM, 0.6), g.v(-e[1], lip[1], lip[0], Z.TRIM, 0.6));
    g.quad(g.v(-e[1], lip[1], lip[0], Z.TRIM, 0.55), g.v(e[1], lip[1], lip[0], Z.TRIM, 0.55), g.v(e[1], foot[1], foot[0], Z.TRIM, 0.3), g.v(-e[1], foot[1], foot[0], Z.TRIM, 0.3));
    g.orient(from, [0, 0.5, -0.9]);
    // switches either side of the column: paired toggles and a master switch, in the team's colours
    for (const s of [-1, 1]) for (let k = 0; k < 4; k++) {
      const x = s * (0.17 + k * 0.042), y = 0.585, z = e[0] - 0.012;
      box(g, x - 0.011, x + 0.011, y - 0.011, y + 0.011, z, z + 0.012, k === 3 ? Z.ACCENT : k === 1 ? Z.PAINT : Z.METAL, 0.8);
    }
  }
  // ---- wheel: a butterfly yoke with the screen in its centre
  const w = new Geo();
  prismZ(w, [[-0.07, -0.062], [0.07, -0.062], [0.078, -0.052], [0.078, 0.064], [0.068, 0.076], [-0.068, 0.076], [-0.078, 0.064], [-0.078, -0.052]], -0.012, 0.011, Z.CARBON);
  prismZ(w, ngon(0, 0, 0.04, 12), -0.034, -0.012, Z.METAL, 0.7);                                 // hub boss
  box(w, -0.02, 0.02, -0.02, 0.02, -0.34, -0.034, Z.METAL, 0.6);                                 // column
  for (const s of [-1, 1]) {
    const X = (x) => s * x, grip = [[0.104, -0.092], [0.128, -0.092], [0.137, -0.08], [0.137, 0.052], [0.128, 0.066], [0.104, 0.066], [0.097, 0.054], [0.097, -0.08]];
    prismZ(w, grip.map((q) => [X(q[0]), q[1]]), -0.018, 0.017, Z.TRIM);                                           // grip
    prismZ(w, grip.map((q) => [X(0.117 + (q[0] - 0.117) * 0.72), -0.013 + (q[1] + 0.013) * 0.93]), 0.017, 0.0225, Z.TRIM);   // its rounded face
    box(w, Math.min(X(0.076), X(0.1)), Math.max(X(0.076), X(0.1)), 0.036, 0.058, -0.009, 0.009, Z.CARBON);      // upper spoke
    box(w, Math.min(X(0.076), X(0.1)), Math.max(X(0.076), X(0.1)), -0.062, -0.04, -0.009, 0.009, Z.CARBON);     // lower spoke
    box(w, Math.min(X(0.034), X(0.131)), Math.max(X(0.034), X(0.131)), -0.03, 0.04, -0.047, -0.042, Z.METAL, 0.7);   // shift paddle
    for (const [y, zone] of [[0.049, Z.ACCENT], [0.023, Z.PAINT], [-0.003, Z.ACCENT]]) prismZ(w, ngon(X(0.0685), y, 0.0062, 8), 0.011, 0.0152, zone);   // thumb buttons
  }
  for (const x of [-0.048, 0, 0.048]) {                                                        // rotary switches
    prismZ(w, ngon(x, -0.04, 0.0125, 10), 0.011, 0.0165, Z.METAL);
    prismZ(w, ngon(x, -0.04, 0.0085, 10), 0.0165, 0.0225, x ? Z.TRIM : Z.ACCENT);
  }
  // display and shift lights, flush on the driver's side of the plate
  const face = (x0, x1, y0, y1, zone) => {
    const z = 0.0118, a = w.v(x0, y0, z, zone), b = w.v(x1, y0, z, zone), c = w.v(x1, y1, z, zone), d = w.v(x0, y1, z, zone);
    w.quad(a, b, c, d);
  };
  face(-0.059, 0.059, -0.014, 0.056, Z.DISPLAY);
  face(-0.056, 0.056, 0.0615, 0.0695, Z.SHIFTLED);
  // into the model frame as part 2 (rigged: turns with the steering)
  const base = g.count;
  g.part = 2;
  for (let k = 0; k < w.count; k++) { const q = place(w.p[k * 3], w.p[k * 3 + 1], w.p[k * 3 + 2]); g.v(q[0], q[1], q[2], w.zone[k], w.ao[k]); }
  g.part = 0;
  for (const k of w.i) g.i.push(base + k);
  const c = place(0, 0.021, 0.0118), o = place(0, 0, 0);
  const vec = (x, y, z) => { const q = place(x, y, z); return [q[0] - o[0], q[1] - o[1], q[2] - o[2]]; };
  return {
    hub, column: vec(0, 0, -1),
    display: { centre: c, right: vec(0.059, 0, 0), up: vec(0, 0.035, 0) },
    leds: [-0.056, 0.056],
  };
}

// A deliberately simple LMH-shaped stand-in: waisted hull, four wheel pods, bubble canopy, fin and full-width wing.
function buildStandInCar() {
  const dims = { wheelbase: 3.10, trackF: 1.66, trackR: 1.62, wheelRadius: 0.355, length: 4.9, width: 2.0, height: 1.15 };
  const Z = ZONE, g = new Geo();
  const zf = -dims.wheelbase / 2, zr = dims.wheelbase / 2;

  // ---- hull: waisted in plan so the wheel pods stand proud, low nose, engine cover falling to the tail
  const hullW = [[-2.45, 0.30], [-2.25, 0.56], [-1.55, 0.585], [-1.0, 0.70], [-0.55, 0.965], [0, 0.985], [0.55, 0.965], [1.0, 0.70], [1.55, 0.585], [2.15, 0.60], [2.42, 0.52]];
  const hullT = [[-2.45, 0.17], [-2.2, 0.30], [-1.55, 0.44], [-0.95, 0.52], [0, 0.565], [0.7, 0.58], [1.3, 0.55], [1.9, 0.48], [2.3, 0.40], [2.42, 0.33]];
  const hullB = [[-2.45, 0.10], [-2.2, 0.065], [1.9, 0.065], [2.42, 0.2]];
  const hs = [];
  for (let k = 0; k <= 44; k++) {
    const z = -2.45 + 4.87 * (k / 44);
    hs.push({ z, cx: 0, w: interp(hullW, z), y0: interp(hullB, z), y1: interp(hullT, z), n: 3.4 - 1.1 * sstep(1.9, 2.45, Math.abs(z)) });
  }
  loft(g, hs, 30, (x, y, z) => (y < 0.115 ? Z.CARBON : Z.PAINT), 0.3);

  // ---- wheel pods: arches over each wheel with the lower edge cut to the tyre
  const pod = (side, front) => {
    const zw = front ? zf : zr, x0 = side * (front ? dims.trackF : dims.trackR) / 2;
    const Ra = dims.wheelRadius + 0.05, us = [];
    // u: metres from the wheel centre along the car, negative toward the car's end, positive toward the cabin
    for (let k = 0; k <= 40; k++) us.push(-0.89 + (k / 40) * 1.89);
    us.push(-Ra - 0.004, -Ra + 0.004, Ra - 0.004, Ra + 0.004);
    us.sort((a, b) => a - b);
    const st = us.map((u) => {
      const rise = front ? 0.27 + (0.815 - 0.27) * sstep(-0.89, -0.3, u) : 0.6 + (0.815 - 0.6) * sstep(-0.89, -0.25, u);
      const top = u < 0.25 ? rise : 0.815 - (0.815 - 0.53) * sstep(0.25, 1.0, u);
      let bot = 0.09;
      if (Math.abs(u) < Ra) bot = Math.min(top - 0.045, dims.wheelRadius + Math.sqrt(Ra * Ra - u * u));
      const w = 0.2 * (0.35 + 0.65 * sstep(-0.9, -0.62, u)) * (0.55 + 0.45 * sstep(1.02, 0.7, u));
      return { z: front ? zw + u : zw - u, cx: x0, w, y0: bot, y1: top, n: 2.7 };
    });
    loft(g, st, 18, (x, y, z) => {
      if (front && z < -2.19 && z > -2.37 && y > 0.27 && Math.abs(x - x0) < 0.105) return Z.HEADLIGHT;
      return y < 0.13 ? Z.CARBON : Z.PAINT;
    }, 0.4);
  };
  for (const s of [-1, 1]) { pod(s, true); pod(s, false); }

  // ---- canopy
  const canW = [[-1.12, 0.04], [-0.95, 0.22], [-0.7, 0.36], [-0.4, 0.44], [-0.1, 0.47], [0.3, 0.45], [0.65, 0.36], [0.9, 0.22], [1.05, 0.05]];
  const canT = [[-1.12, 0.5], [-0.95, 0.66], [-0.7, 0.88], [-0.4, 1.035], [-0.1, 1.1], [0.3, 1.085], [0.65, 0.98], [0.9, 0.82], [1.05, 0.6]];
  const cs = [];
  for (let k = 0; k <= 24; k++) { const z = -1.12 + 2.17 * (k / 24); cs.push({ z, cx: 0, w: interp(canW, z), y0: 0.42, y1: interp(canT, z), n: 2.4 }); }
  loft(g, cs, 22, (x, y, z) => (z < 0.1 && y > 0.6 && !(Math.abs(x) < 0.07 && z > -0.55) ? Z.GLASS : Z.PAINT), 0.2);

  // ---- fin, wing, end plates, splitter, floor, tail
  prismX(g, [[0.5, 0.5], [0.62, 1.04], [2.16, 0.995], [2.16, 0.42]], -0.014, 0.014, Z.ACCENT);
  g.part = 1;                                                                     // rear wing element: rigged (part 1)
  prismX(g, [[2.0, 0.95], [2.02, 0.968], [2.41, 1.012], [2.42, 0.995], [2.2, 0.955]], -0.925, 0.925, Z.CARBON);
  g.part = 0;
  for (const s of [-1, 1]) {
    prismX(g, [[1.86, 0.64], [1.96, 1.05], [2.47, 1.05], [2.47, 0.6]], s * 0.915, s * 0.94, Z.ACCENT);
    box(g, s * 0.912, s * 0.943, 0.62, 1.04, 2.47, 2.482, Z.TAILLIGHT);
    box(g, s * 0.3, s * 0.34, 0.5, 0.97, 2.12, 2.2, Z.CARBON);                    // wing pylons
  }
  box(g, -0.5, 0.5, 0.345, 0.375, 2.425, 2.44, Z.TAILLIGHT);
  box(g, -0.995, 0.995, 0.045, 0.072, -2.53, -1.95, Z.CARBON, 0.6);
  box(g, -0.97, 0.97, 0.05, 0.085, -1.95, 2.3, Z.CARBON, 0.45);
  box(g, -0.72, 0.72, 0.09, 0.3, 2.3, 2.435, Z.CARBON, 0.5);

  // ---- cockpit, for the driver's-eye camera: a dash under the windscreen and a steering wheel with its display
  // (inside the canopy: from outside the glass hides it)
  const cockpit = addCockpit(g, Z);

  // ---- wheel
  const w = new Geo();
  const R = dims.wheelRadius;
  w.orient(lathe(w, [[-0.15, 0.236], [-0.162, 0.272], [-0.156, 0.325], [-0.126, R - 0.003], [0, R], [0.126, R - 0.003], [0.156, 0.325], [0.162, 0.272], [0.15, 0.236]], 36, Z.TYRE), [0, 0, 0]);
  w.orient(lathe(w, [[0.15, 0.236], [0.136, 0.226], [0.1, 0.212], [0.082, 0.07], [0.1, 0.046], [0.104, 0.0]], 36, Z.RIM), [0, 0, 0]);
  w.orient(lathe(w, [[-0.11, 0.0], [-0.11, 0.2], [-0.15, 0.236]], 36, Z.METAL, 0.5), [0, 0, 0]);

  return {
    body: g.build(), wheel: w.build(), dims,
    articulations: [
      { part: 1, channel: 'rearWing', pivot: [0, 0.98, 2.2], axis: [1, 0, 0], angle: [0.16, 0] },
      { part: 1, channel: 'airBrake', pivot: [0, 0.98, 2.2], axis: [1, 0, 0], angle: [0, -0.55] },
      // steering wheel: 8 : 1 on the road-wheel angle, about the column
      { part: 2, channel: 'steer', pivot: cockpit.hub, axis: cockpit.column, angle: [0, 8] },
    ],
    interiorCut: true,
    anchors: {
      headlights: [[-0.8, 0.36, -2.3], [0.8, 0.36, -2.3]],
      taillights: [[-0.928, 0.83, 2.48], [0.928, 0.83, 2.48]],
      exhausts: [[-0.22, 0.2, 2.44], [0.22, 0.2, 2.44]],
      chase: [0, 0.75, 0], bonnet: [0, 0.98, -1.25],
      tcam: [0, 1.185, -0.06], tcamPitch: -0.085,             // on the crown of the canopy
      cockpit: [0, 0.865, 0.0], cockpitPitch: -0.035,         // seated on the centreline under the bubble
      wheelDisplay: cockpit.display, shiftLights: cockpit.leds,
    },
  };
}

export { buildStandInCar };
