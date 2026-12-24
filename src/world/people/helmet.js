// The driver's helmet, built from code: a carbon-shelled closed helmet to the current FIA pattern (a narrow eye port behind a
// low visor, chin intakes, brow and crown vents, a rear spoiler over the exhaust, posts for the head restraint's tethers).
// Head frame in metres: x right, y up, -z forward, the origin at the middle of the head.
//
// The shell is one surface S(t, y): t the angle round the head (0 ahead, + to the right), y the height. Every part lies on
// it, so the visor, its gasket and the vents follow the shell exactly.
import { PZONE as Z } from './assets.js';
import { clamp01, lerp, ease, curve, Mesh } from './form.js';

const { PI, sin, cos, abs, min, max, hypot } = Math;
const bump = (x, w) => { const t = clamp01(1 - abs(x) / w); return t * t * (3 - 2 * t); };

const TOP = 0.126, BASE = -0.128, EYES = 0.012, POST = { t: 2.14, y: -0.062 };      // (the restraint's posts, either side)
// How far the shell reaches ahead, behind and to the side at each height up to the eyes, and the dome above them (a
// squarish quarter of an ellipse: `full` 2 would be a true one).
const ahead = curve([[BASE, 0.119], [-0.112, 0.136], [-0.090, 0.1475], [-0.064, 0.1475], [-0.040, 0.1385], [-0.014, 0.1325], [EYES, 0.1300]]);
const behind = curve([[BASE, 0.104], [-0.100, 0.1155], [-0.060, 0.128], [-0.020, 0.1375], [EYES, 0.1405]]);
const across = curve([[BASE, 0.0985], [-0.105, 0.1055], [-0.070, 0.1125], [-0.030, 0.1185], [EYES, 0.1210]]);
const dome = (y, full) => Math.pow(max(0, 1 - Math.pow(max(0, y - EYES) / (TOP - EYES), full)), 1 / full);

function shell(t, y, out = [0, 0, 0]) {
  const c = cos(t), s = sin(t), chin = ease(-0.034, -0.075, y), front = c > 0;
  const n = front ? lerp(2.12, 1.86, chin) : 2.16;
  const a = across(y) * dome(y, 2.12), b = front ? ahead(y) * dome(y, 2.02) : behind(y) * dome(y, 2.22);
  const r = 1 / Math.pow(Math.pow(abs(s) / max(a, 1e-6), n) + Math.pow(abs(c) / max(b, 1e-6), n), 1 / n);
  let g = 0;
  // the brow stands a little proud above the eye port, the jaw line runs back below it to the restraint's posts
  g += 0.0022 * bump(y - 0.069 + 0.012 * s * s, 0.014) * ease(-0.15, 0.35, c);
  g += 0.0030 * bump(y + 0.076 - 0.016 * (1 - c), 0.020) * ease(-0.55, -0.1, c) * ease(1.0, 0.72, c);
  g -= 0.0024 * bump(y + 0.104 - 0.010 * (1 - c), 0.013) * ease(-0.7, -0.2, c) * ease(1.0, 0.86, c);
  out[0] = s * (r + g); out[1] = y + 0.010 * (1 - c) * ease(-0.06, BASE, y); out[2] = -c * (r + g);
  return out;
}
function shellNormal(t, y) {
  const e = 1e-3, yy = min(y, TOP - 2 * e), a = shell(t + e, yy), b = shell(t - e, yy), c = shell(t, yy + e), d = shell(t, yy - e);
  const ux = a[0] - b[0], uy = a[1] - b[1], uz = a[2] - b[2], vx = c[0] - d[0], vy = c[1] - d[1], vz = c[2] - d[2];
  const x = uy * vz - uz * vy, z = ux * vy - uy * vx, q = uz * vx - ux * vz, l = hypot(x, q, z) || 1;
  const k = x * a[0] + q * a[1] + z * a[2] < 0 ? -1 / l : 1 / l;
  return [x * k, q * k, z * k];
}
const lifted = (t, y, h) => { const p = shell(t, y), n = shellNormal(t, y); return [p[0] + n[0] * h, p[1] + n[1] * h, p[2] + n[2] * h]; };

// The eye port: its edges at each angle, and its outline as (t, y) at u = 0..1 round it from the right pivot over the brow,
// `grow` metres outside it.
const PORT_SIDE = 1.62, roundEnd = (x) => Math.pow(max(0, 1 - Math.pow(abs(x), 9)), 1 / 2.4);
const portTop = (t) => 0.053 - 0.0145 * ease(0.35, 1.6, abs(t)), portBottom = (t) => -0.039 + 0.0200 * ease(0.30, 1.6, abs(t));
function port(u, grow) {
  const over = u < 0.5 ? 1 : -1, T = PORT_SIDE + grow / 0.125, x = over * cos(PI * 2 * (u % 0.5)), top = portTop(x * T), low = portBottom(x * T);
  return [x * T, (top + low) / 2 + over * ((top - low) / 2 + grow) * roundEnd(x)];
}

function buildHelmet() {
  const M = new Mesh();
  // ---- the shell, from the neck roll to the crown; rows gather at the eye port's edges
  const rows = 46, cols = 112;
  const heights = (v) => v < 0.5 ? lerp(BASE, EYES, v * 2) : EYES + (TOP - EYES) * sin((v - 0.5) * PI);
  M.grid(rows, cols, Z.SHELL, (v, u) => { const t = (u * 2 - 1) * PI, y = heights(v); return [...shell(t, y), t, y]; }, {
    normal: (v, u) => v === 1 ? [0, 1, 0] : shellNormal((u * 2 - 1) * PI, heights(v)), flip: true,
  });
  // the shell's lower edge turned under, to the lining
  M.grid(5, cols, Z.RUBBER, (v, u) => {
    const t = (u * 2 - 1) * PI, p = shell(t, BASE), n = shellNormal(t, BASE + 0.004), k = (0.0042 * sin(v * PI) - 0.0085 * v) / (hypot(n[0], n[2]) || 1);
    return [p[0] + n[0] * k, p[1] - 0.0021 * (1 - cos(v * PI)) - 0.004 * v + 0.001, p[2] + n[2] * k];
  }, { step: [5, 2] });
  M.grid(6, 56, Z.PAD, (v, u) => {
    const p = shell((u * 2 - 1) * PI, BASE), k = lerp(0.91, 0.60, v * v);
    return [p[0] * k, p[1] - 0.004 - 0.011 * sin(v * PI * 0.9) + 0.030 * v * v, p[2] * k + 0.004 * v];
  }, { step: [3, 2] });
  // ---- the visor: laid on the shell over the eye port, 3 mm proud, rounded over at its edge
  M.grid(20, 96, Z.VISOR, (r, u) => {
    const v = 0.5 + 0.5 * sin((r - 0.5) * PI), T = PORT_SIDE + 0.050, t = T * sin((u * 2 - 1) * PI / 2), top = portTop(t), low = portBottom(t);
    const y = (top + low) / 2 + (v * 2 - 1) * ((top - low) / 2 + 0.0065) * roundEnd(t / T), edge = min(min(v, 1 - v) * 0.105, (1 - abs(u * 2 - 1)) * 0.4);
    return [...lifted(t, y, 0.0006 + 0.0032 * Math.sqrt(clamp01(edge / 0.0035))), t, (y - low) / (top - low)];
  }, { flip: true });
  // its gasket
  const ring = Array.from({ length: 128 }, (_, k) => port(k / 128, 0.0078));
  M.tube(ring.map(([t, y]) => lifted(t, y, 0.0004)), ring.map(([t, y]) => shellNormal(t, y)), 0.0017, Z.RUBBER, { sides: 6, closed: true });
  // ---- pivots, and the catch at the chin's left
  const DISC = [[1, 0], [1, 0.72], [0.94, 0.94], [0.84, 1], [0.44, 1], [0.36, 0.72], [0, 0.72]];      // radius, height
  const disc = (t, y, r, h, zone, lift = 0.0036) => {
    const c = lifted(t, y, 0), n = shellNormal(t, y), l = hypot(n[0], n[2]), A = [n[2] / l, 0, -n[0] / l], B = [n[1] * A[2], n[2] * A[0] - n[0] * A[2], -n[1] * A[0]];
    M.grid(DISC.length - 1, 28, zone, (_, u, k) => {
      const w = u * 2 * PI, [q, e] = DISC[k];
      return c.map((x, j) => x + (A[j] * cos(w) + B[j] * sin(w)) * r * q + n[j] * (lift - 0.003 + (h + 0.003) * e));
    }, { step: [6, 4] });
  };
  for (const s of [1, -1]) {
    disc(s * 1.50, 0.0065, 0.0135, 0.0030, Z.RUBBER);
    disc(s * 1.50, 0.0065, 0.0062, 0.0046, Z.METAL);
    disc(s * POST.t, POST.y, 0.0105, 0.0022, Z.RUBBER, 0.0008);
    disc(s * POST.t, POST.y, 0.0062, 0.0105, Z.METAL, 0.0008);
  }
  // a rounded slab on the shell, for catches, tabs and vents: between angles t0..t1 and heights y0..y1, h(u, v) thick. Its
  // pattern is its place on the shell, so that the paint runs on over it
  const pad = ([t0, t1, y0, y1], h, zone, { rows = 8, cols = 16, slant = 0, round = 3 } = {}) => M.grid(rows + 2, cols + 2, zone, (_, __, r, c) => {
    const x = 2 * clamp01((c - 1) / cols) - 1, y = 2 * clamp01((r - 1) / rows) - 1, n = 2 * round, rim = r === 0 || c === 0 || r === rows + 2 || c === cols + 2;
    const k = max(abs(x), abs(y)) / (Math.pow(Math.pow(x, n) + Math.pow(y, n), 1 / n) || 1), u = (x * k + 1) / 2, v = (y * k + 1) / 2;
    const t = lerp(t0, t1, u) + slant * y * k, at = lerp(y0, y1, v);
    return [...lifted(t, at, rim ? -0.001 : h(u, v)), t, at];
  }, { flip: true, step: [4, 4] });
  pad([-0.60, -0.44, -0.0475, -0.0365], () => 0.0062, Z.RUBBER, { rows: 4, cols: 8 });
  // tear-off tabs on the visor's right edge
  pad([1.18, 1.34, -0.004, 0.010], () => 0.0046, Z.TAB, { rows: 3, cols: 6 });
  pad([1.24, 1.38, -0.007, 0.007], () => 0.0052, Z.TAB, { rows: 3, cols: 6 });
  // ---- chin: a wide lip over two dark intakes, with a bar between
  const lip = (u, v) => 0.0008 + 0.0052 * Math.pow(sin(PI * clamp01(u)), 0.35) * ease(0, 0.55, v) * ease(1.02, 0.72, v);
  pad([-0.46, 0.46, -0.0760, -0.0565], lip, Z.SHELL, { rows: 10, cols: 36, round: 2 });
  for (const s of [1, -1]) pad([s > 0 ? 0.055 : -0.36, s > 0 ? 0.36 : -0.055, -0.0905, -0.0765], (u, v) => 0.0007 + 0.0012 * v, Z.VENT, { rows: 5, cols: 18, slant: 0 });
  for (const s of [1, -1]) pad([s * 0.62 - 0.10, s * 0.62 + 0.10, -0.0905, -0.0815], () => 0.0009, Z.VENT, { rows: 4, cols: 12, slant: s * 0.03 });
  // brow intakes, hooded, and the crown's pair
  for (const s of [1, -1]) {
    pad([s * 0.30 - 0.115, s * 0.30 + 0.115, 0.0765, 0.0835], () => 0.0012, Z.VENT, { rows: 4, cols: 12 });
    pad([s * 0.30 - 0.150, s * 0.30 + 0.150, 0.0815, 0.1005], (u, v) => 0.0006 + 0.0058 * ease(1, 0, v) * Math.pow(sin(PI * clamp01(u)), 0.4), Z.SHELL, { rows: 10, cols: 20, round: 2 });
  }
  // ---- behind: exhaust slots under a spoiler that carries the crown's line on past the shell
  M.grid(16, 44, Z.SHELL, (v, u) => {
    const x = u * 2 - 1, t = PI + x * 0.78, f = Math.pow(max(0, 1 - x * x), 0.6), s = v <= 0.5 ? v * 2 : 2 - v * 2, under = v > 0.5, at = lerp(0.092, 0.060, s);
    const p = lifted(t, at - (under ? 0.010 * (1 - s) : 0), under ? -0.001 : 0.0006), out = f * 0.0165 * s * s, l = hypot(p[0], p[2]);
    return [p[0] * (1 + out / l), p[1] + f * (0.0075 * s * s - (under ? 0.0022 * s : 0)), p[2] * (1 + out / l), t, at];
  }, { step: [2, 4] });
  for (const s of [1, -1]) pad([PI + s * 0.26 - 0.17, PI + s * 0.26 + 0.17, 0.018, 0.030], () => 0.0010, Z.VENT, { rows: 4, cols: 12 });
  pad([PI - 0.34, PI + 0.34, -0.098, -0.074], (u, v) => 0.0006 + 0.0062 * Math.pow(sin(PI * clamp01(u)), 0.5) * ease(1, 0.1, v), Z.SHELL, { rows: 8, cols: 24, round: 2 });
  return M.done();
}

export { POST, lifted, buildHelmet };
