// Cabin tooling is dimensioned in millimetres. A placement maps local
// coordinates to [aft, right, up]. Scale only when emitting a vertex.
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

function loft(mesh, rows, zone, ao = .8, caps = true) {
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
      const around = splineTangent(row[(i + n - 1) % n], p, row[(i + 1) % n]);
      return mesh.v(metres(p), vScale(vCross(around, along), sign), zone, ao);
    });
    for (let i = 0; last && i < n; ++i) {
      const k = (i + 1) % n;
      mesh.quad(last[i], last[k], indices[k], indices[i]);
    }
    last = indices;
    // At a material change the adjoining loft shares this ring.
    if ((j === 0 && caps && caps !== 'end') || (j === end && caps && caps !== 'start')) {
      const centre = mean(row);
      const normal = vScale(vNorm(vCross(vSub(row[1], row[0]), vSub(centre, row[0]))), j ? sign : -sign);
      const mid = mesh.v(metres(centre), normal, zone, ao);
      const cap = row.map(p => mesh.v(metres(p), normal, zone, ao));
      for (let i = 0; i < n; ++i) mesh.tri(mid, cap[i], cap[(i + 1) % n]);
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
function turned(mesh, frame, zone, x, y, profile, n = 20, ao = .84) {
  loft(mesh, profile.map(([z, r]) => circle(x, y, r, n).map(([u, v]) => frame(u, v, z))), zone, ao);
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

export { loft, pad, turned, rounded, stations, metres };
