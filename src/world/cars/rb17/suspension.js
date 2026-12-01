// Suspension of the RB17 as the openings in the bodywork show it: flat carbon blades, one forked upper arm per corner, and
// moulded boots where they enter the tub. Measured in 005, 012, 002 and 001 (front) and in 005 and 013 (rear).
// Each corner is authored on the right and mirrored, with its own rig part.
import { ZONE } from '../../carslot.js';
import { clamp, pchipPts, sstep5, lerp, vNorm, linspace, emitSweep, emitSurface, analyticSurface } from './cad.js';
import { emitFace } from './panels.js';
import { PKG } from './package.js';

// ---- Blades ---------------------------------------------------------------------------------------------------------
// Half thickness along the chord: a round nose, a flat back and a fine rounded trailing edge.
function bladeProfile(x, taper = 0.70, round = 0.045) {
  const nose = x < 0.20 ? Math.sqrt(Math.max(0, 1 - (1 - x / 0.20) ** 2)) : 1;
  const back = x > 0.20 ? 1 - taper * ((x - 0.20) / 0.80) ** 1.6 : 1;
  const tail = x > 1 - round ? Math.sqrt(Math.max(0, 1 - ((x - 1 + round) / round) ** 2)) : 1;
  return nose * back * tail;
}
// A blade through rows [w, leading edge s, leading edge h, trailing edge s, trailing edge h, thickness].
function emitBlade(mesh, rows, { zone = ZONE.CARBON, ao = 0.72, spans = 16, sect = 30, profile = bladeProfile } = {}) {
  const col = [1, 2, 3, 4, 5].map(c => pchipPts(rows.map(r => [r[0], r[c]])));
  const w0 = rows[0][0], w1 = rows.at(-1)[0];
  const at = (w, phi) => {
    const y = clamp(w, w0, w1), [sl, hl, st, ht, t] = col.map(c => c.eval(y));
    const x = 0.5 * (1 - Math.cos(phi)), half = 0.5 * t * profile(x) * (Math.sin(phi) >= 0 ? 1 : -1);
    const cs = st - sl, ch = ht - hl, L = Math.hypot(cs, ch), e = 1e-3;
    // thickness is square to the blade, which may itself climb across the car
    const climb = (col[1].eval(clamp(y + e, w0, w1)) - col[1].eval(clamp(y - e, w0, w1))) / (clamp(y + e, w0, w1) - clamp(y - e, w0, w1));
    const k = half * Math.sqrt(1 + climb * climb);
    return [lerp(sl, st, x) - ch / L * k, y, lerp(hl, ht, x) + cs / L * k];
  };
  const surf = analyticSurface(at, 5e-4, 5e-4), mid = surf.frame((w0 + w1) / 2, Math.PI / 2);
  const ws = linspace(w0, w1, spans), phis = linspace(0, 2 * Math.PI, sect + 1);
  emitSurface(mesh, surf, ws, phis, { zone, ao, flip: mid.n[2] < 0, mirror: false });
  // closed outboard end
  const hub = at(w1, 0).map((_, i) => (at(w1, 0.9 * Math.PI)[i] + at(w1, 1.1 * Math.PI)[i]) / 2);
  const c = mesh.v(hub, [0, 1, 0], zone, ao), ring = phis.map(p => mesh.v(at(w1, p), [0, 1, 0], zone, ao));
  for (let i = 0; i + 1 < ring.length; i++) mesh.tri(c, ring[i], ring[i + 1]);
}
// Boot round the root of a blade: it grips the blade at w and flares into the tub at `root`.
function emitBoot(mesh, [w, sl, hl, st, ht, t], root, { slope = 0, rake = 0, grow = 0.016, depth = 0.034 } = {}) {
  const row = (y, g, thick) => {
    const d = y - w;
    return [y, sl + rake * d - g, hl + slope * d, st + rake * d + g, ht + slope * d, thick];
  };
  emitBlade(mesh, [row(root, grow, t + depth), row(lerp(root, w, 0.35), grow * 0.34, t + depth * 0.34), row(lerp(root, w, 0.7), 0.0050, t + 0.0085),
    row(w, 0.0030, t + 0.0048)], { zone: ZONE.TRIM, ao: 0.6, spans: 14, sect: 30, profile: x => Math.max(0, 1 - Math.abs(2 * x - 1) ** 3.2) ** (1 / 3.2) });
}

// ---- Forked plates ----------------------------------------------------------------------------------------------------
// A plate with a plan outline and a height field; its edge is a half ellipse `nose` deep all the way round.
function insetLoop(outline, d) {
  const n = outline.length, area = outline.reduce((s, p, i) => { const q = outline[(i + 1) % n]; return s + p[0] * q[1] - p[1] * q[0]; }, 0), side = area > 0 ? 1 : -1;
  const gap = (x, y) => {
    let m = Infinity;
    for (let i = 0; i < n; i++) {
      const a = outline[i], b = outline[(i + 1) % n], u = b[0] - a[0], v = b[1] - a[1], t = clamp(((x - a[0]) * u + (y - a[1]) * v) / (u * u + v * v || 1), 0, 1);
      m = Math.min(m, Math.hypot(x - a[0] - u * t, y - a[1] - v * t));
    }
    return m;
  };
  return outline.map((p, i) => {
    const a = outline[(i + n - 1) % n], b = outline[(i + 1) % n], L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
    return [p[0] - side * (b[1] - a[1]) / L * d, p[1] + side * (b[0] - a[0]) / L * d];
  }).filter(([x, y]) => gap(x, y) > 0.94 * d);
}
function emitPlate(mesh, outline, heightAt, { thick = 0.0140, nose = 0.0110, zone = ZONE.CARBON, ao = 0.76, step = 0.011 } = {}) {
  const half = thick / 2, e = 6e-4;
  const sheet = (sign) => ({
    frame: (s, w) => ({ p: [s, w, heightAt(s, w) + sign * half], n: vNorm([-(heightAt(s + e, w) - heightAt(s - e, w)) / (2 * e), -(heightAt(s, w + e) - heightAt(s, w - e)) / (2 * e), 1]) }),
  });
  const loop = insetLoop(outline, nose);
  const span = (k) => { const v = loop.map(p => p[k]), a = Math.min(...v) - 1e-4, b = Math.max(...v) + 1e-4; return linspace(a, b, Math.ceil((b - a) / step) + 1); };
  const us = span(0), vs = span(1), face = { outer: loop.map(([s, w]) => [s, w, 0]), holes: [] };
  const chains = emitFace(mesh, sheet(1), us, vs, face, { zone, aoAt: () => ao });
  const vStart = mesh.vertexCount;
  emitFace(mesh, sheet(-1), us, vs, face, { zone, aoAt: () => ao * 0.75 });
  for (let k = vStart; k < mesh.vertexCount; k++) for (let x = 0; x < 3; x++) mesh.n[k * 3 + x] *= -1; // the underside faces down
  const SEG = 8;
  for (const { closed, pts } of chains) {
    const n = pts.length;
    const rings = pts.map((q, i) => {
      const a = pts[(i + n - 1) % n].p, b = pts[(i + 1) % n].p, tx = b[0] - a[0], ty = b[1] - a[1], L = Math.hypot(tx, ty) || 1;
      const out = [ty / L, -tx / L], rise = -(q.n[0] * out[0] + q.n[1] * out[1]) / q.n[2]; // the plate lies to the left; `rise`: its slope outward
      return Array.from({ length: SEG + 1 }, (_, j) => {
        const f = Math.PI * j / SEG, c = Math.cos(f), s = Math.sin(f), nx = s * half / nose;
        return mesh.v([q.p[0] + out[0] * nose * s, q.p[1] + out[1] * nose * s, q.p[2] + rise * nose * s - half * (1 - c)],
          vNorm([out[0] * nx - rise * out[0] * c, out[1] * nx - rise * out[1] * c, c - rise * nx]), zone, ao);
      });
    });
    for (let i = 0; i + (closed ? 0 : 1) < n; i++) for (let j = 0; j < SEG; j++) mesh.quad(rings[i][j], rings[i][j + 1], rings[(i + 1) % n][j + 1], rings[(i + 1) % n][j]);
  }
}
// Rounds a hand-set outline without moving it far from its corners.
function soften(loop, passes = 2) {
  let p = loop;
  for (let k = 0; k < passes; k++) p = p.flatMap((a, i) => { const b = p[(i + 1) % p.length]; return [0.25, 0.75].map(t => [lerp(a[0], b[0], t), lerp(a[1], b[1], t)]); });
  return p;
}
// Least-squares plane through [s, w, h] points.
function planeThrough(pts) {
  const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], b = [0, 0, 0];
  for (const [s, w, h] of pts) { const r = [s, w, 1]; for (let i = 0; i < 3; i++) { b[i] += r[i] * h; for (let j = 0; j < 3; j++) A[i][j] += r[i] * r[j]; } }
  for (let i = 0; i < 3; i++) for (let k = i + 1; k < 3; k++) {
    const f = A[k][i] / A[i][i];
    for (let j = i; j < 3; j++) A[k][j] -= f * A[i][j];
    b[k] -= f * b[i];
  }
  const x = [0, 0, 0];
  for (let i = 2; i >= 0; i--) { x[i] = b[i]; for (let j = i + 1; j < 3; j++) x[i] -= A[i][j] * x[j]; x[i] /= A[i][i]; }
  return (s, w) => x[0] * s + x[1] * w + x[2];
}
const fork = (fore, aft, split) => (s, w) => lerp(fore(s, w), aft(s, w), sstep5(-0.045, 0.045, s - split(w)));

// ---- Front ------------------------------------------------------------------------------------------------------------
const FRONT_FORK = soften([[-1.7780, 0.272], [-1.7533, 0.3149], [-1.7273, 0.3687], [-1.6926, 0.4416], [-1.6649, 0.4936], [-1.6406, 0.5387],
  [-1.6163, 0.5734], [-1.5930, 0.6020], [-1.5740, 0.6380], [-1.5640, 0.7000], [-1.5620, 0.7600], [-1.4720, 0.7600], [-1.4690, 0.6800], [-1.4706, 0.6012], [-1.4394, 0.5214],
  [-1.4047, 0.4312], [-1.3804, 0.3670], [-1.3480, 0.2720], [-1.4160, 0.2720], [-1.4463, 0.3496], [-1.4636, 0.3930], [-1.4810, 0.4381], [-1.5053, 0.5248], [-1.5170, 0.5560],
  [-1.5190, 0.5690], [-1.5255, 0.5745], [-1.5345, 0.5745], [-1.5400, 0.5680], [-1.5480, 0.5480], [-1.5677, 0.5075], [-1.5885, 0.4624], [-1.6180, 0.4034], [-1.6545, 0.3306], [-1.6830, 0.2720]]);
const frontForkHeight = fork(
  planeThrough([[-1.7533, 0.3149, 0.5645], [-1.7100, 0.395, 0.5585], [-1.6670, 0.478, 0.5525], [-1.6030, 0.585, 0.5445], [-1.6498, 0.3274, 0.5736], [-1.6163, 0.398, 0.5668], [-1.5754, 0.481, 0.5584], [-1.54, 0.563, 0.550]]),
  planeThrough([[-1.4392, 0.3461, 0.5272], [-1.4849, 0.4584, 0.5312], [-1.5279, 0.5562, 0.541], [-1.4306, 0.4917, 0.529], [-1.3855, 0.3818, 0.520], [-1.4725, 0.5926, 0.537]]),
  (w) => lerp(-1.5462, -1.531, clamp((w - 0.35) / 0.2215, 0, 1)));

function addFrontCorner(mesh) {
  emitPlate(mesh, FRONT_FORK, frontForkHeight);
  // boots of the two legs
  emitBoot(mesh, [0.3180, -1.7530, 0.5655, -1.6600, 0.5720, 0.0155], 0.205, { rake: 0.50, slope: -0.07 });
  emitBoot(mesh, [0.3180, -1.4360, 0.5250, -1.3620, 0.5190, 0.0155], 0.205, { rake: -0.38, slope: 0.05 });
  // steering link
  const link = [[0.270, -1.7950, 0.5085, -1.7150, 0.5090, 0.0150], [0.3132, -1.7863, 0.5065, -1.7085, 0.5080, 0.0148], [0.452, -1.7620, 0.4978, -1.6838, 0.5022, 0.0145],
    [0.5214, -1.7481, 0.4915, -1.6715, 0.4968, 0.0143], [0.5838, -1.7377, 0.4850, -1.6600, 0.4920, 0.0140], [0.770, -1.7060, 0.4680, -1.6360, 0.4740, 0.0135]];
  emitBlade(mesh, link);
  emitBoot(mesh, [0.3150, -1.7860, 0.5064, -1.7080, 0.5079, 0.0148], 0.205, { rake: 0.17, slope: -0.05 });
  // push rod: pitched nose down
  emitBlade(mesh, [[0.225, -1.6480, 0.5600, -1.5600, 0.5870, 0.0190], [0.3063, -1.6336, 0.5165, -1.5540, 0.5440, 0.0185], [0.376, -1.6250, 0.4795, -1.5469, 0.5070, 0.0185],
    [0.452, -1.6150, 0.4390, -1.5400, 0.4665, 0.0180], [0.5526, -1.6000, 0.3870, -1.5278, 0.4130, 0.0175], [0.740, -1.5850, 0.2900, -1.5200, 0.3140, 0.0165]]);
  emitBoot(mesh, [0.3150, -1.6325, 0.5115, -1.5532, 0.5395, 0.0190], 0.235, { rake: 0.12, slope: -0.53, depth: 0.026 });
  // lower wishbone
  emitBlade(mesh, [[0.200, -1.7870, 0.3290, -1.6050, 0.3300, 0.0160], [0.347, -1.7600, 0.3190, -1.6050, 0.3195, 0.0158], [0.440, -1.7370, 0.3120, -1.6000, 0.3120, 0.0155], [0.560, -1.7020, 0.3030, -1.5850, 0.3020, 0.0150], [0.770, -1.6550, 0.2870, -1.5600, 0.2890, 0.0145]]);
  emitBlade(mesh, [[0.200, -1.4480, 0.3070, -1.3180, 0.2850, 0.0180], [0.342, -1.4882, 0.3040, -1.3600, 0.2830, 0.0180], [0.440, -1.5156, 0.3015, -1.3895, 0.2815, 0.0180], [0.506, -1.5363, 0.3000, -1.4085, 0.2805, 0.0180],
    [0.576, -1.5560, 0.2985, -1.4315, 0.2795, 0.0175], [0.770, -1.6100, 0.2920, -1.4950, 0.2750, 0.0165]], { profile: x => bladeProfile(x, 0.25, 0.05) });
}

// ---- Rear -------------------------------------------------------------------------------------------------------------
const REAR_FORK = soften([[1.2000, 0.2800], [1.2810, 0.3620], [1.3580, 0.4400], [1.4040, 0.4850], [1.4400, 0.5290], [1.4740, 0.5690], [1.5050, 0.6035], [1.5420, 0.6500], [1.5650, 0.7000], [1.5720, 0.7550],
  [1.6280, 0.7550], [1.6360, 0.7000], [1.6390, 0.6060], [1.6395, 0.5480], [1.6415, 0.5000], [1.6480, 0.4450], [1.6660, 0.3650], [1.6830, 0.2800], [1.6890, 0.2450], [1.5990, 0.2450],
  [1.5860, 0.2940], [1.5780, 0.3250], [1.5670, 0.3700], [1.5590, 0.4200], [1.5490, 0.4520], [1.5330, 0.4720], [1.5110, 0.4810], [1.4960, 0.4760], [1.4830, 0.4580], [1.4520, 0.4285], [1.4250, 0.4020], [1.3665, 0.3380], [1.3100, 0.2800]]);
const rearForkHeight = fork(
  planeThrough([[1.281, 0.3627, 0.581], [1.3584, 0.44, 0.581], [1.4314, 0.5188, 0.576], [1.5037, 0.6039, 0.577], [1.4828, 0.4511, 0.5586], [1.425, 0.4015, 0.5545], [1.3665, 0.3375, 0.5595]]),
  planeThrough([[1.5289, 0.4686, 0.5716], [1.5528, 0.4436, 0.5745], [1.5671, 0.3639, 0.5795], [1.5846, 0.2932, 0.5836], [1.6388, 0.6057, 0.5556], [1.6402, 0.5202, 0.5587], [1.6501, 0.4348, 0.5607], [1.6805, 0.2821, 0.5701]]),
  (w) => lerp(1.455, 1.512, clamp((w - 0.30) / 0.18, 0, 1)));

function addRearCorner(mesh) {
  emitPlate(mesh, REAR_FORK, rearForkHeight, { thick: 0.0165, nose: 0.0125 });
  emitBoot(mesh, [0.3400, 1.2590, 0.5820, 1.3690, 0.5590, 0.0175], 0.225, { rake: 0.98, slope: 0.00 });
  emitBoot(mesh, [0.2930, 1.5860, 0.5835, 1.6810, 0.5700, 0.0175], 0.205, { rake: -0.28, slope: -0.07 });
  // lower arm, ahead of the fork
  emitBlade(mesh, [[0.225, 1.0430, 0.4480, 1.1350, 0.4540, 0.0150], [0.380, 1.1901, 0.3850, 1.2830, 0.3930, 0.0150], [0.468, 1.2861, 0.3440, 1.3830, 0.3540, 0.0150], [0.558, 1.3880, 0.3040, 1.4600, 0.3130, 0.0148],
    [0.607, 1.4460, 0.2830, 1.4900, 0.2900, 0.0145], [0.740, 1.5500, 0.2420, 1.5900, 0.2460, 0.0140]]);
  // push rod
  emitBlade(mesh, [[0.258, 1.4810, 0.6380, 1.5430, 0.6420, 0.0140], [0.277, 1.4860, 0.6240, 1.5470, 0.6290, 0.0140], [0.3375, 1.4960, 0.5790, 1.5550, 0.5835, 0.0140], [0.385, 1.5020, 0.5430, 1.5630, 0.5480, 0.0140], [0.620, 1.5300, 0.3650, 1.5850, 0.3690, 0.0135]]);
  emitBoot(mesh, [0.3100, 1.4905, 0.5990, 1.5510, 0.6035, 0.0150], 0.252, { rake: 0.24, slope: -0.76, grow: 0.007, depth: 0.014 });
  // broad lower arm behind the fork
  emitBlade(mesh, [[0.205, 1.6420, 0.2790, 1.7560, 0.2850, 0.0150], [0.243, 1.6380, 0.2795, 1.7550, 0.2850, 0.0150], [0.4287, 1.5900, 0.2800, 1.7350, 0.2850, 0.0150], [0.5955, 1.5500, 0.2800, 1.6840, 0.2830, 0.0150], [0.750, 1.5250, 0.2600, 1.6350, 0.2630, 0.0145]]);
  // toe link
  emitBlade(mesh, [[0.205, 1.7590, 0.4185, 1.8400, 0.4215, 0.0155], [0.2733, 1.7580, 0.4160, 1.8353, 0.4190, 0.0155], [0.4465, 1.7575, 0.4110, 1.8300, 0.4140, 0.0152], [0.5573, 1.7570, 0.4055, 1.8263, 0.4080, 0.0150], [0.755, 1.7560, 0.3950, 1.8200, 0.3970, 0.0145]]);
  emitBoot(mesh, [0.2680, 1.7580, 0.4165, 1.8356, 0.4195, 0.0155], 0.200, { slope: -0.04 });
  // drive shaft and its gaiter
  const shaft = [1.5800, 0.360], tube = (r0, r1, a, b, zone) => emitSweep(mesh, linspace(a, b, 8).map(w => [shaft[0], w, shaft[1]]),
    (t, phi) => { const r = lerp(r0, r1, t); return [r * Math.cos(phi), r * Math.sin(phi)]; }, { nSect: 22, zone, ao: 0.7, mirror: false });
  tube(0.0292, 0.0292, 0.225, 0.750, ZONE.CARBON);
  for (let k = 0; k < 4; k++) tube(0.0440 - 0.0030 * k, 0.0360 - 0.0022 * k, 0.205 + 0.013 * k, 0.219 + 0.013 * k, ZONE.TRIM);
}

// ---- Both sides -------------------------------------------------------------------------------------------------------
function onBothSides(mesh, right, left, build) {
  const v0 = mesh.vertexCount, i0 = mesh.i.length, was = mesh.curPart;
  mesh.curPart = right;
  build(mesh);
  mesh.curPart = was;
  const v1 = mesh.vertexCount;
  mesh.mirrorRange(v0, i0);
  for (let k = v1; k < mesh.vertexCount; k++) if (mesh.part[k] === right) mesh.part[k] = left;
}

function addSuspension(mesh) {
  const P = PKG.PART;
  onBothSides(mesh, P.SUSP_FR, P.SUSP_FL, addFrontCorner);
  onBothSides(mesh, P.SUSP_RR, P.SUSP_RL, addRearCorner);
}

export { addSuspension };
