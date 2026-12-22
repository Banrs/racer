// The driver's boots, head restraint and harness, built from code in the body's rest pose (metres, x right, y up, -z forward).
import { PZONE as Z } from './assets.js';
import { BONE } from './skeleton.js';
import { clamp01, lerp, ease, curve, Mesh } from './form.js';

const { PI, sin, cos, abs, min, max, pow } = Math;
const MIDDLE = 0.0019;                         // the figure's middle plane

// ---------------------------------------------------------------- boots
// A boot is one sleeve, from the toe back along the instep and up the ankle: rings that lean from upright at the toe to
// level at the top, turning about the crease of the ankle, so that their lower sides sweep out the heel.
// Each row: x ahead of the ankle joint and y of the ring's middle, its lean (degrees), half width, reach up, reach down.
const RINGS = [
  [0.2075, 0.0230, 0, 0.0010, 0.0010, 0.0010], [0.2050, 0.0236, 0, 0.0130, 0.0095, 0.0120], [0.1985, 0.0248, 0, 0.0232, 0.0160, 0.0190], [0.1840, 0.0270, 0, 0.0335, 0.0215, 0.0225],
  [0.1610, 0.0300, 0, 0.0415, 0.0255, 0.0260], [0.1330, 0.0335, 0, 0.0452, 0.0300, 0.0300], [0.1030, 0.0385, 3, 0.0448, 0.0365, 0.0350], [0.0740, 0.0450, 8, 0.0415, 0.0430, 0.0420],
  [0.0480, 0.0530, 18, 0.0378, 0.0470, 0.0520], [0.0270, 0.0630, 33, 0.0350, 0.0470, 0.0690], [0.0110, 0.0745, 52, 0.0340, 0.0455, 0.1010], [0.0010, 0.0880, 71, 0.0338, 0.0440, 0.0775],
  [-0.0030, 0.1040, 84, 0.0336, 0.0400, 0.0605], [-0.0035, 0.1150, 90, 0.0318, 0.0360, 0.0450], [-0.0030, 0.1240, 90, 0.0308, 0.0340, 0.0395], [-0.0025, 0.1310, 90, 0.0304, 0.0335, 0.0375], [-0.0025, 0.1350, 90, 0.0304, 0.0335, 0.0372],
];
const RING = RINGS[0].map((_, k) => curve(RINGS.map((row, i) => [i / (RINGS.length - 1), row[k]])));
const SOLE = 0.0062, OUTLINE = curve([[-0.0740, 0], [-0.0720, 0.0105], [-0.0650, 0.0195], [-0.0520, 0.0260], [-0.0250, 0.0290], [0.0200, 0.0302], [0.0650, 0.0345], [0.1050, 0.0412], [0.1400, 0.0428], [0.1700, 0.0378], [0.1920, 0.0268], [0.2040, 0.0143], [0.2095, 0]]);
// The last's sweep: feet are not straight, the toes lie toward the middle.
const sweep = (x) => 0.0035 * ease(-0.02, 0.10, x) - 0.0095 * ease(0.09, 0.21, x);

function addBoot(M, side, ankle, skin) {
  const place = (x, y, across) => [ankle[0] + side * (across + sweep(x)), y, ankle[2] - x];
  const from = M.z.length;
  M.grid(56, 40, Z.BOOT, (s, u) => {
    const [x, y, lean, wide, up, down] = RING.map((f) => f(s)), a = u * 2 * PI, c = cos(a), q = sin(a), t = lean * PI / 180;
    const n = lerp(c > 0 ? 2.2 : 4.6, 2.05, ease(0.4, 0.75, s)), r = pow(pow(abs(c), n) + pow(abs(q), n), -1 / n), h = c * r * (c > 0 ? up : down);
    // (the upper leans in over the outer toes; its underside lies flat on the sole)
    const X = x - sin(t) * -h, Y = y + cos(t) * h, across = q * r * wide * (1 - 0.10 * clamp01(c) * ease(0.6, 0.2, s));
    return [...place(X, max(Y, SOLE - 0.001), across), u, s];
  }, { step: [4, 4], flip: side > 0 });
  // the padded collar, rolled over at the top
  M.grid(6, 40, Z.BOOT, (v, u) => {
    const [x, y, , wide, up, down] = RING.map((f) => f(1)), a = u * 2 * PI, c = cos(a), q = sin(a), b = v * PI, k = 0.0032 * sin(b) - 0.0075 * v;
    return [...place(x + c * ((c > 0 ? up : down) + k), y + 0.0034 * sin(b) - 0.012 * max(0, v - 0.6), q * (wide + k)), u, 1.02];
  }, { step: [6, 4], flip: side > 0 });
  // the sole: thin and flat, its edge drawn up round the heel for the pedals
  const EDGE = [[-0.0160, 1.30], [-0.0024, 1.22], [0.0004, 1.02], [0.0010, 0.66], [0.0006, 0.24], [-0.0016, 0.02], [-0.010, 0], [-0.0200, 0], [-0.0300, 0], [-0.0400, 0], [-0.0500, 0]];
  M.grid(EDGE.length - 1, 72, Z.SOLE, (_, u, r) => {
    const a = u * 2 * PI, x = 0.0678 + 0.1417 * cos(a), w = OUTLINE(x) * Math.sign(sin(a) || 1), [out, h] = EDGE[r], heel = ease(-0.040, -0.073, x), toe = ease(0.175, 0.207, x);
    const l = 1 + out / 0.05, y = h * SOLE * (1 + 0.95 * heel * (h > 0.5 ? 1 : 0) + 0.45 * toe * (h > 0.5 ? 1 : 0)) + 0.0045 * toe * toe * (1 - ease(0, 0.03, -out));
    return [...place(0.0678 + (x - 0.0678) * (1 + out / 0.1417), max(0, y), w * l), u, h];
  }, { step: [2, 4], flip: side < 0 });
  // the foot carries it, the toes bend at the ball, the ankle's top goes with the shin
  const [foot, toe, shin] = side < 0 ? [BONE.footL, BONE.toeL, BONE.shinL] : [BONE.footR, BONE.toeR, BONE.shinR];
  for (let v = from; v < M.z.length; v++) {
    const x = ankle[2] - M.p[v * 3 + 2], y = M.p[v * 3 + 1], bend = ease(0.105, 0.155, x), leg = ease(0.082, 0.150, y) * (1 - bend);
    skin[v] = [[foot, 1 - bend - leg], [toe, bend], [shin, leg]];
  }
}

// ---------------------------------------------------------------- the head restraint
// A carbon yoke: two legs down the chest under the belts, over the shoulders into a collar that stands behind the helmet.
// The middle line of the right leg and half the collar: x, y, z, half width, how far the plate stands on edge (degrees).
const YOKE = [
  [0.0660, 1.3420, -0.0690, 0.0190, 0], [0.0665, 1.3560, -0.0655, 0.0245, 0], [0.0700, 1.4000, -0.0455, 0.0265, 0], [0.0770, 1.4400, -0.0240, 0.0265, 0], [0.0870, 1.4780, 0.0020, 0.0260, 2],
  [0.0960, 1.5080, 0.0290, 0.0255, 4], [0.1010, 1.5290, 0.0590, 0.0255, 10], [0.1000, 1.5400, 0.0900, 0.0275, 26], [0.0900, 1.5500, 0.1190, 0.0340, 50], [0.0700, 1.5620, 0.1430, 0.0420, 72], [0.0400, 1.5700, 0.1590, 0.0470, 82], [0, 1.5730, 0.1650, 0.0485, 85],
];
const PLATE = [[-1, 0], [-0.96, 0.7], [-0.86, 1], [-0.45, 1], [0, 1], [0.45, 1], [0.86, 1], [0.96, 0.7], [1, 0], [0.96, -0.7], [0.86, -1], [0, -1], [-0.86, -1], [-0.96, -0.7], [-1, 0]];

function addRestraint(M, skin) {
  const f = [0, 1, 2, 3, 4].map((k) => curve(YOKE.map((row, i) => [i / (YOKE.length - 1), row[k]]))), from = M.z.length;
  const at = (q) => { const v = f.map((g) => g(clamp01(q))); if (q > 1) { v[0] = -f[0](2 - q); for (let k = 1; k < 5; k++) v[k] = f[k](2 - q); } return v; };
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], unit = (v) => { const l = Math.hypot(...v) || 1; return v.map((x) => x / l); };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  M.grid(84, PLATE.length - 1, Z.CARBON, (s, _, r, c) => {
    // the right half, and the left as its mirror
    const right = s <= 0.5, q = right ? s * 2 : 2 - s * 2, [x, y, z, half, stand] = at(q), t = unit(sub(at(q + 0.008), at(q - 0.008)));
    // flat on the shoulder, its width level and away from the neck; the collar stands it on edge
    const out = unit(cross(cross(t, unit([x, 0, z - 0.05])), t)), up = cross(t, out), a = (up[1] > 0 ? 1 : -1) * stand * PI / 180;
    const wide = out.map((v, k) => v * cos(a) + up[k] * sin(a)), face = cross(t, wide), [w, h] = PLATE[c], end = ease(0, 0.06, q);
    const W = w * half * lerp(0.72, 1, end), H = h * 0.0036 * lerp(0.35, 1, end), p = [x, y, z].map((v, k) => v + wide[k] * W + face[k] * H);
    return [MIDDLE + (right ? p[0] : -p[0]), p[1], p[2], s, w];
  }, { step: [4, 2], flip: true });
  for (let v = from; v < M.z.length; v++) skin[v] = [[BONE.upperChest, 1]];
}

// ---------------------------------------------------------------- the harness
// Six belts to a cam lock below the waist, worn in every car once the driver has buckled up. Each is laid on the overall:
// a guide of points near the body and the way out from it there; the belt rests on the furthest thing on that line (cloth
// or restraint) and spans the hollows as a taut strap does. `cloth` is one of the overall's two shapes, so that the belts
// lie on it standing or seated.
const LOCK = 1.112;
const GUIDES = [
  // half width, then rows of: x, y, z of a point inside the body, and the way out
  { half: 0.0240, rows: [[0.014, LOCK + 0.014, 0.06, 0.05, 0.05, -1], [0.036, 1.160, 0.06, 0.10, 0, -1], [0.056, 1.215, 0.06, 0.15, 0, -1], [0.065, 1.280, 0.06, 0.12, 0, -1], [0.067, 1.342, 0.06, 0.10, 0.1, -1],
    [0.070, 1.400, 0.05, 0.05, 0.5, -1], [0.079, 1.440, 0.05, 0, 0.9, -1], [0.092, 1.400, 0.010, 0, 1, -0.35], [0.103, 1.400, 0.045, 0, 1, 0], [0.108, 1.400, 0.090, 0, 1, 0.3], [0.104, 1.400, 0.120, 0, 0.8, 0.8], [0.098, 1.400, 0.130, 0, 0.45, 1]] },
  { half: 0.0240, rows: [[0.014, LOCK - 0.002, 0.06, 0.05, 0, -1], [0.055, LOCK - 0.020, 0.07, 0.3, 0, -1], [0.050, LOCK - 0.045, 0.075, 0.75, 0, -0.75], [0.040, LOCK - 0.072, 0.085, 1, 0, -0.3], [0.030, LOCK - 0.095, 0.095, 1, 0, 0.15], [0.020, LOCK - 0.108, 0.105, 0.8, 0, 0.7]] },
  { half: 0.0200, rows: [[0.010, LOCK - 0.012, 0.06, 0, 0, -1], [0.016, LOCK - 0.050, 0.06, 0, 0, -1], [0.019, LOCK - 0.090, 0.06, 0, 0, -1], [0.020, LOCK - 0.125, 0.06, 0, 0, -1]] },
];
const WEB = [[-1, -0.6], [-1, 0.5], [-0.93, 1], [-0.4, 1], [0, 1], [0.4, 1], [0.93, 1], [1, 0.5], [1, -0.6]];
const THICK = 0.0011;

// How far out the surface lies from p along d: the furthest crossing, the triangle it is on, or null.
function outermost(meshes, p, d) {
  let best = null;
  for (const { P, F } of meshes) for (let t = 0; t < F.length; t += 3) {
    const a = F[t] * 3, b = F[t + 1] * 3, c = F[t + 2] * 3, ax = P[a] - p[0], ay = P[a + 1] - p[1], az = P[a + 2] - p[2];
    if (ax * d[0] + ay * d[1] + az * d[2] < 0) continue;
    const ex = P[b] - P[a], ey = P[b + 1] - P[a + 1], ez = P[b + 2] - P[a + 2], fx = P[c] - P[a], fy = P[c + 1] - P[a + 1], fz = P[c + 2] - P[a + 2];
    const hx = d[1] * fz - d[2] * fy, hy = d[2] * fx - d[0] * fz, hz = d[0] * fy - d[1] * fx, det = ex * hx + ey * hy + ez * hz;
    if (abs(det) < 1e-12) continue;
    const u = -(ax * hx + ay * hy + az * hz) / det, qx = -(ay * ez - az * ey), qy = -(az * ex - ax * ez), qz = -(ax * ey - ay * ex), v = (d[0] * qx + d[1] * qy + d[2] * qz) / det;
    if (u < 0 || v < 0 || u + v > 1) continue;
    const k = (fx * qx + fy * qy + fz * qz) / det;
    if (k > 0 && k < 0.26 && !(best && best.k >= k)) best = { k, on: P, at: F[t] };
  }
  return best;
}

// rides: how each belt moves with the body. A list per belt of its rows: the cloth's vertex beneath, and how far the row lies
// over the shoulder, where it goes with the restraint. skin: each vertex's belt and row.
function addHarness(M, cloth, yoke, skin, rides) {
  const unit = (v) => { const l = Math.hypot(...v) || 1; return v.map((x) => x / l); }, cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  // (the trunk's triangles only)
  const things = [cloth, yoke].map(({ P, F }) => {
    const near = [];
    for (let t = 0; t < F.length; t += 3) { const v = F[t] * 3; if (abs(P[v]) < 0.23 && P[v + 1] > 0.86 && P[v + 1] < 1.6) near.push(F[t], F[t + 1], F[t + 2]); }
    return { P, F: near };
  });
  let lock = null;
  for (const side of [1, -1]) GUIDES.forEach(({ half, rows }, g) => {
    const f = [0, 1, 2, 3, 4, 5].map((k) => curve(rows.map((r, i) => [i / (rows.length - 1), r[k]]))), n = g === 0 ? 72 : g === 1 ? 32 : 12;
    // lay the middle and both edges, then draw each taut
    const line = Array.from({ length: n + 1 }, (_, i) => { const r = f.map((c) => c(i / n)); return { p: [MIDDLE + side * r[0], r[1], r[2]], d: unit([side * r[3], r[4], r[5]]) }; });
    const along = line.map((_, i) => unit(line[min(n, i + 1)].p.map((v, k) => v + 0.12 * line[min(n, i + 1)].d[k] - line[max(0, i - 1)].p[k] - 0.12 * line[max(0, i - 1)].d[k])));
    const touch = [];
    const edges = [-1, -0.5, 0, 0.5, 1].map((w) => {
      const course = line.map(({ p, d }, i) => {
        const out = cross(d, along[i]), from = p.map((v, k) => v + w * half * out[k]), hit = outermost(things, from, d);
        if (w === 0) touch[i] = hit && hit.on === cloth.P ? hit.at : null;
        return hit && from.map((v, k) => v + d[k] * (hit.k + (hit.on === cloth.P ? 0.0015 : 0.0032)));
      });
      for (let i = 0; i <= n; i++) course[i] ??= course[i - 1]?.map((v, k) => v + line[i].p[k] - line[i - 1].p[k]) ?? line[i].p.slice();
      for (let it = 0; it < 160; it++) for (let i = 1; i < n; i++) {
        const q = course[i], d = line[i].d, up = ((course[i - 1][0] + course[i + 1][0]) / 2 - q[0]) * d[0] + ((course[i - 1][1] + course[i + 1][1]) / 2 - q[1]) * d[1] + ((course[i - 1][2] + course[i + 1][2]) / 2 - q[2]) * d[2];
        if (up > 0) for (let k = 0; k < 3; k++) q[k] += d[k] * up;
      }
      return course;
    });
    // a belt is stiff across: the straight line over all five
    const middle = [], across = [];
    for (let i = 0; i <= n; i++) {
      const d = line[i].d, h = edges.map((c) => c[i][0] * d[0] + c[i][1] * d[1] + c[i][2] * d[2]), tilt = (h[4] + h[3] - h[1] - h[0]) / 3;
      const lift = max(...h.map((v, k) => v - tilt * (k - 2) / 2)) - h[2];
      middle.push(edges[2][i].map((v, k) => v + d[k] * lift));
      const o = cross(d, along[i]);
      across.push(o.map((v, k) => v * half + d[k] * tilt));
    }
    for (let it = 0; it < 6; it++) for (const list of [middle, across]) { const old = list.map((v) => v.slice()); for (let i = 1; i < n; i++) for (let k = 0; k < 3; k++) list[i][k] = old[i][k] * 0.5 + (old[i - 1][k] + old[i + 1][k]) * 0.25; }
    const belt = rides.push(touch.map((at, r) => ({ at, high: g === 0 ? ease(0.20, 0.33, r / n) : 0 }))) - 1;
    M.grid(n, WEB.length - 1, Z.BELT, (v, _, r, c) => {
      const w = unit(across[r]), up = unit(cross(along[r], w)), s = up[0] * line[r].d[0] + up[1] * line[r].d[1] + up[2] * line[r].d[2] < 0 ? -1 : 1;
      return [...middle[r].map((m, k) => m + w[k] * half * WEB[c][0] + s * up[k] * THICK * WEB[c][1]), WEB[c][0] * half, v];
    }, { step: [3, 4], flip: true });
    for (let r = 0; r <= n; r++) for (let c = 0; c < WEB.length; c++) skin.push([belt, r]);
    // an alloy slide on the chest
    if (g === 0) {
      const slot = 0.30, r = Math.round(slot * n), w = unit(across[r]), t = along[r], up = unit(cross(t, w)), s = up[0] * line[r].d[0] + up[1] * line[r].d[1] + up[2] * line[r].d[2] < 0 ? -1 : 1;
      const box = (l, wide, high, base, zone, shift) => {
        M.grid(4, 24, zone, (v, u) => {
          const a = u * 2 * PI, k = pow(pow(abs(cos(a)), 5) + pow(abs(sin(a)), 5), -0.2), [size, h] = [[1, 0], [1, 0.75], [0.93, 1], [0.5, 1], [0, 1]][Math.round(v * 4)];
          return [...middle[r].map((m, j) => m + w[j] * wide * k * cos(a) * size + t[j] * (shift + l * k * sin(a) * size) + s * up[j] * (base + high * h)), 0, slot];
        }, { step: [2, 4], flip: s * (up[0] * line[r].d[0] + up[1] * line[r].d[1] + up[2] * line[r].d[2]) > 0 });
        for (let i = 0; i < 125; i++) skin.push([belt, r]);
      };
      box(0.0165, half + 0.0055, 0.0034, 0.0004, Z.METAL, 0); box(0.0035, half + 0.0005, 0.0060, 0.0004, Z.METAL, 0.0045);
    }
    if (g === 1 && side === 1) lock = { p: middle[0].map((v, k) => k === 0 ? MIDDLE : v), belt };
  });
  // the cam lock: a round alloy body, its handle a bar across the middle
  const { p, belt } = lock, tilt = 0.10, place = (a, r, h) => [p[0] + r * cos(a), p[1] + r * sin(a) * cos(tilt) + h * sin(tilt), p[2] - h * cos(tilt) + r * sin(a) * sin(tilt)];
  const turned = (profile, zone, shape) => {
    M.grid(profile.length - 1, 40, zone, (_, u, r) => { const a = u * 2 * PI; return [...place(a, profile[r][0] * shape(a), profile[r][1]), 0, 0.02]; }, { step: [1, 4], flip: true });
    for (let i = 0; i < profile.length * 41; i++) skin.push([belt, 0]);
  };
  turned([[0.0305, -0.004], [0.0305, 0.0105], [0.0290, 0.0125], [0.0215, 0.0130], [0.0205, 0.0118], [0, 0.0118]], Z.METAL, () => 1);
  turned([[0.0195, 0.0100], [0.0195, 0.0165], [0.0180, 0.0182], [0.0090, 0.0186], [0, 0.0186]], Z.LOCK, (a) => 1 / pow(pow(abs(cos(a)), 6) + pow(abs(sin(a)) * 2.1, 6), 1 / 6));
}

export { addBoot, addRestraint, addHarness };
