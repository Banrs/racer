// Cabin tooling is dimensioned in millimetres. A placement maps local
// coordinates to [aft, right, up]. Scale only when emitting a vertex.
import { ZONE as Z } from '../../carslot.js';
import { TAU, vNorm, vSub, vCross, vDot, vScale, vAdd, splineTangent } from './cad.js';

const metres = p => vScale(p, .001);
const circle = (x, y, r, n) => Array.from({ length: n }, (_, i) =>
  [x + r * Math.cos(i * TAU / n), y + r * Math.sin(i * TAU / n)]);

// Equal indexing at every station, even where the corner radius changes.
function rounded(x, y, w, h, radius, steps = 4) {
  const points = [], r = Math.min(radius, .49 * w, .49 * h);
  for (let k = 0; k < 4; k++) {
    const cx = x + (k === 0 || k === 3 ? 1 : -1) * (w / 2 - r);
    const cy = y + (k < 2 ? 1 : -1) * (h / 2 - r);
    for (let i = 0; i <= steps; i++) {
      const t = Math.PI * .5 * (k + i / steps);
      points.push([cx + r * Math.cos(t), cy + r * Math.sin(t)]);
    }
  }
  return points;
}

const mean = row => vScale(row.reduce(vAdd), 1 / row.length);

// A flat end across a ring, wound by `sign`: a fan about its middle or, where the ring bends round that (a cushion on a
// curved wall, a cover folded over an edge), its ears cut off one by one.
function closeEnd(mesh, row, sign, zone, ao) {
  const centre = mean(row), n = row.length;
  const area = row.reduce((sum, p, i) => vAdd(sum, vCross(vSub(p, centre), vSub(row[(i + 1) % n], centre))), [0, 0, 0]);
  const up = vNorm(area), normal = vScale(up, sign), turn = (a, b, c) => vDot(vCross(vSub(b, a), vSub(c, a)), up);
  if (row.every((p, i) => turn(centre, p, row[(i + 1) % n]) > 1e-6)) return mesh.fan(metres(centre), row.map(metres), normal, zone, ao, { closed: true });
  const ids = row.map(p => mesh.v(metres(p), normal, zone, ao)), left = row.map((_, i) => i);
  while (left.length > 2) {
    let best = -1, most = -Infinity;
    for (let k = 0; k < left.length; k++) {
      const [a, b, c] = [-1, 0, 1].map(d => left[(k + d + left.length) % left.length]), t = turn(row[a], row[b], row[c]);
      const free = t > 0 && left.every(q => q === a || q === b || q === c ||
        turn(row[a], row[b], row[q]) < 0 || turn(row[b], row[c], row[q]) < 0 || turn(row[c], row[a], row[q]) < 0);
      const worth = free ? t / (Math.hypot(...vSub(row[c], row[a])) + 1) : t - 1e6;
      if (worth > most) { most = worth; best = k; }
    }
    const [a, b, c] = [-1, 0, 1].map(d => left[(best + d + left.length) % left.length]);
    if (Math.abs(turn(row[a], row[b], row[c])) > 1e-6) mesh.tri(...(sign > 0 ? [ids[a], ids[b], ids[c]] : [ids[a], ids[c], ids[b]]));
    left.splice(best, 1);
  }
}

function loft(mesh, rows, zone, ao = .8, caps = true, tangent = splineTangent) {
  const n = rows[0].length, end = rows.length - 1;
  const startCentre = mean(rows[0]), axis = vSub(mean(rows[1]), startCentre);
  const outward = vSub(rows[0][0], startCentre);
  const sign = vDot(outward, vCross(vSub(rows[0][1], rows[0][n - 1]), axis)) < 0 ? -1 : 1;
  let last;
  for (let j = 0; j <= end; ++j) {
    const row = rows[j];
    const indices = row.map((p, i) => {
      const along = j === 0 ? vSub(rows[1][i], p) : j === end ? vSub(p, rows[j - 1][i])
        : splineTangent(rows[j - 1][i], p, rows[j + 1][i]);
      const around = tangent(row[(i + n - 1) % n], p, row[(i + 1) % n]);
      return mesh.v(metres(p), vScale(vCross(around, along), sign), zone, ao);
    });
    for (let i = 0; last && i < n; ++i) {
      const k = (i + 1) % n;
      mesh.quad(last[i], last[k], indices[k], indices[i]);
    }
    last = indices;
    // At a material change the adjoining loft shares this ring.
    if ((j === 0 && caps && caps !== 'end') || (j === end && caps && caps !== 'start')) {
      closeEnd(mesh, row, j ? sign : -sign, zone, ao);
    }
  }
}

// Map a rounded, lightly bevelled blank into an arbitrary local plane.
function pad(mesh, frame, zone, x, y, z, w, h, depth, radius, bevel, ao = .8, steps = 4) {
  const r = Math.min(bevel, .45 * depth, .9 * radius), d = depth / 2;
  const edge = [[-d, r], [r * .29 - d, r * .29], [r - d, 0], [d - r, 0], [d - r * .29, r * .29], [d, r]];
  loft(mesh, edge.map(([dz, roll]) =>
    rounded(x, y, w - 2 * roll, h - 2 * roll, radius - roll, steps).map(([u, v]) => frame(u, v, z + dz))), zone, ao);
}

// Turned controls, retaining hardware and the steering shaft all use
// the same lathe profile. One row is [axial distance, radius].
function turned(mesh, frame, zone, x, y, profile, n) {
  loft(mesh, profile.map(([z, r]) => circle(x, y, r, n).map(([u, v]) => frame(u, v, z))), zone, .84);
}

// C1 station splines. Widths and thicknesses are sampled with the path.
function stations(rows, divisions = 3) {
  const out = [];
  for (let i = 0; i < rows.length - 1; ++i) {
    const a = rows[Math.max(0, i - 1)], b = rows[i], c = rows[i + 1], d = rows[Math.min(i + 2, rows.length - 1)];
    for (let k = 0; k < divisions; k++) {
      const t = k / divisions, u = 1 - t;
      out.push(b.map((p, j) => p + (c[j] - p) * t * t * (3 - 2 * t)
        + .5 * t * u * (u * (c[j] - a[j]) - t * (d[j] - p))));
    }
  }
  return [...out, rows[rows.length - 1]];
}

// A closed outline through hand-placed corners, `steps` points to a span.
function spline(points, steps = 4) {
  const n = points.length, out = [];
  for (let i = 0; i < n; i++) {
    const a = points[(i + n - 1) % n], b = points[i], c = points[(i + 1) % n], d = points[(i + 2) % n];
    for (let k = 0; k < steps; k++) {
      const t = k / steps;
      out.push(b.map((p, j) => .5 * (2 * p + (c[j] - a[j]) * t + (2 * a[j] - 5 * p + 4 * c[j] - d[j]) * t * t
        + (3 * p - a[j] - 3 * c[j] + d[j]) * t * t * t)));
    }
  }
  return out;
}

// Move a closed outline inwards along its own normals.
function inset(outline, by) {
  const n = outline.length;
  let area = 0;
  outline.forEach(([x, y], i) => { const q = outline[(i + 1) % n]; area += x * q[1] - q[0] * y; });
  const turn = Math.sign(area);
  return outline.map(([x, y], i) => {
    const a = outline[(i + n - 1) % n], b = outline[(i + 1) % n], dx = b[0] - a[0], dy = b[1] - a[1], l = Math.hypot(dx, dy) || 1;
    return [x - turn * by * dy / l, y + turn * by * dx / l];
  });
}

// A flat part cut to any outline seen whole from its middle, with rolled edges, standing from z0 to z1.
function plate(mesh, frame, zone, outline, z0, z1, bevel, ao = .8) {
  loft(mesh, [[z0, bevel], [z0 + bevel * .29, bevel * .29], [z0 + bevel, 0], [z1 - bevel, 0], [z1 - bevel * .29, bevel * .29], [z1, bevel]]
    .map(([z, by]) => inset(outline, by).map(([x, y]) => frame(x, y, z))), zone, ao);
}

// A cable, hose or rail: a round section carried along the path without twisting.
function tube(mesh, path, radius, zone, ao = .8, sides = 8) {
  let side = null;
  loft(mesh, path.map((p, i) => {
    const t = vNorm(vSub(path[Math.min(i + 1, path.length - 1)], path[Math.max(0, i - 1)]));
    const seed = side || (Math.abs(t[2]) < .8 ? [0, 0, 1] : [0, 1, 0]);
    side = vNorm(vSub(seed, vScale(t, vDot(seed, t))));
    const up = vCross(t, side);
    return circle(0, 0, radius, sides).map(([u, v]) => vAdd(p, vAdd(vScale(side, u), vScale(up, v))));
  }), zone, ao);
}

// Engraved legends. Each character is a few strokes on a grid two wide and four high.
const STROKES = {
  A: [[0, 0, 1, 4], [1, 4, 2, 0], [.4, 1.5, 1.6, 1.5]], B: [[0, 0, 0, 4], [0, 4, 1.7, 3.6], [1.7, 3.6, 1.7, 2.4], [0, 2.1, 1.7, 2.4], [1.7, 2.1, 2, .6], [2, .6, 0, 0]],
  D: [[0, 0, 0, 4], [0, 4, 1.4, 3.7], [1.4, 3.7, 2, 2], [2, 2, 1.4, .3], [1.4, .3, 0, 0]], E: [[2, 0, 0, 0], [0, 0, 0, 4], [0, 4, 2, 4], [0, 2, 1.6, 2]],
  F: [[0, 0, 0, 4], [0, 4, 2, 4], [0, 2, 1.6, 2]], G: [[2, 3.4, 1, 4], [1, 4, 0, 3], [0, 3, 0, 1], [0, 1, 1, 0], [1, 0, 2, .6], [2, .6, 2, 1.8], [2, 1.8, 1.1, 1.8]],
  I: [[1, 0, 1, 4]], L: [[0, 4, 0, 0], [0, 0, 2, 0]], M: [[0, 0, 0, 4], [0, 4, 1, 2], [1, 2, 2, 4], [2, 4, 2, 0]], N: [[0, 0, 0, 4], [0, 4, 2, 0], [2, 0, 2, 4]],
  P: [[0, 0, 0, 4], [0, 4, 1.8, 3.8], [1.8, 3.8, 1.8, 2], [1.8, 2, 0, 1.8]], R: [[0, 0, 0, 4], [0, 4, 1.8, 3.8], [1.8, 3.8, 1.8, 2.1], [1.8, 2.1, 0, 1.9], [.9, 1.9, 2, 0]],
  T: [[1, 0, 1, 4], [0, 4, 2, 4]], U: [[0, 4, 0, .6], [0, .6, 1, 0], [1, 0, 2, .6], [2, .6, 2, 4]], W: [[0, 4, .5, 0], [.5, 0, 1, 2.6], [1, 2.6, 1.5, 0], [1.5, 0, 2, 4]],
  1: [[1, 0, 1, 4], [1, 4, .3, 3.2]], 7: [[0, 4, 2, 4], [2, 4, .7, 0]],
  '+': [[1, .8, 1, 3.2], [-.2, 2, 2.2, 2]], '-': [[-.2, 2, 2.2, 2]], '<': [[2, 3.6, 0, 2], [0, 2, 2, .4]], '>': [[0, 3.6, 2, 2], [2, 2, 0, .4]],
};
// Flat strokes facing +z of the frame, `height` tall and centred on (x, y).
function legend(mesh, frame, zone, text, x, y, z, height, weight = .14) {
  const unit = height / 4, half = weight * height / 2, pitch = 2.9 * unit, normal = vNorm(vSub(frame(0, 0, 1), frame(0, 0, 0)));
  let left = x - (text.length * pitch - .9 * unit) / 2;
  for (const letter of text) {
    for (const [ax, ay, bx, by] of STROKES[letter] || []) {
      const a = [left + ax * unit, y + (ay - 2) * unit], b = [left + bx * unit, y + (by - 2) * unit];
      const l = Math.hypot(b[0] - a[0], b[1] - a[1]), dx = (b[0] - a[0]) / l * half, dy = (b[1] - a[1]) / l * half;
      mesh.quad(...[[a[0] - dx + dy, a[1] - dy - dx], [b[0] + dx + dy, b[1] + dy - dx], [b[0] + dx - dy, b[1] + dy + dx], [a[0] - dx - dy, a[1] - dy + dx]]
        .map(([u, v]) => mesh.v(metres(frame(u, v, z)), normal, zone, 1)));
    }
    left += pitch;
  }
}

// A socket-headed screw with its washer, driven along -z of the frame.
function screw(mesh, frame, x, y, z, radius) {
  turned(mesh, frame, Z.METAL, x, y, [[z - 1, radius], [z + .8, radius], [z + 1.2, .86 * radius]], 16);
  turned(mesh, frame, Z.ALLOY, x, y, [[z + 1, .68 * radius], [z + 3, .68 * radius], [z + 3.5, .56 * radius]], 16);
  turned(mesh, frame, Z.TRIM, x, y, [[z + 3.2, .33 * radius], [z + 3.65, .33 * radius]], 6);
}

export { loft, pad, turned, rounded, stations, metres, spline, plate, tube, legend, screw };
