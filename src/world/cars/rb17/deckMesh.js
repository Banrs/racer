// Tessellate a height field between its two breadth limits. Each aperture is
// a real polygon in plan. Slicing at its vertices preserves even a lens tip
// narrower than one mesh cell, and returns the actual edge of the cut.
import { lerp } from './cad.js';

function simplify(line, tolerance) {
  if (line.length < 3) return line;
  const [s, w] = line[0], last = line[line.length - 1];
  const ds = last[0] - s, dw = last[1] - w, den = ds * ds + dw * dw;
  let worst = tolerance * tolerance, split = -1;
  for (let i = 1; i + 1 < line.length; i++) {
    const x = line[i][0] - s, y = line[i][1] - w;
    const t = den ? Math.max(0, Math.min(1, (x * ds + y * dw) / den)) : 0;
    const d = (x - ds * t) ** 2 + (y - dw * t) ** 2;
    if (d > worst) { worst = d; split = i; }
  }
  if (split < 0) return [line[0], last];
  return [...simplify(line.slice(0, split + 1), tolerance).slice(0, -1), ...simplify(line.slice(split), tolerance)];
}

function emitCutDeck(mesh, surface, longitudes, widths, limits, holes, zone) {
  const vStart = mesh.vertexCount, iStart = mesh.i.length;
  const polygons = holes.map(points => simplify([...points, points[0]], 0.00012).slice(0, -1));
  const first = longitudes[0], last = longitudes.at(-1);
  const stations = [...new Set([...longitudes, ...polygons.flat().map(p => p[0])])]
    .filter(s => s >= first && s <= last).sort((a, b) => a - b);
  const sectionWidths = stations.map(s => typeof widths === 'function' ? widths(s) : widths);
  const ordered = polygons.map(poly => poly.map(() => []));
  const meshRows = stations.map(() => new Map());
  const vertex = (i, w) => {
    const row = meshRows[i], key = Math.round(w * 1e8);
    if (row.has(key)) return row.get(key);
    const s = stations[i], f = surface.frame(s, w);
    const id = mesh.v(f.p, f.n, zone, 1, s, w);
    row.set(key, id);
    return id;
  };
  const strip = (i, a0, a1, b0, b1, boundaryA, boundaryB) => {
    // At a hole's birth its tip splits a row. Include that vertex on BOTH
    // adjacent slabs so the paint shares the same edge through the transition.
    const row = (lo, hi, boundary, lanes) => {
      const ws = [...new Set([lo, ...lanes.filter(w => lo < w && w < hi),
        ...boundary.filter(w => lo < w && w < hi), hi])].sort((a, b) => a - b);
      return ws.filter((w, j) => !j || w - ws[j - 1] > 1e-8);
    };
    const a = row(a0, a1, boundaryA, sectionWidths[i]);
    const b = row(b0, b1, boundaryB, sectionWidths[i + 1]);
    let j = 0, k = 0;
    while (j + 1 < a.length || k + 1 < b.length) {
      const left = vertex(i, a[j]), right = vertex(i + 1, b[k]);
      if (k + 1 < b.length && (j + 1 === a.length || b[k + 1] - a[j] <= a[j + 1] - b[k])) {
        mesh.tri(left, right, vertex(i + 1, b[++k]));
      } else {
        mesh.tri(left, right, vertex(i, a[++j]));
      }
    }
  };
  const atStation = stations.map(() => []);
  const stationId = new Map(stations.map((s, i) => [s, i]));
  for (const poly of polygons) for (const [s, w] of poly) {
    if (stationId.has(s)) atStation[stationId.get(s)].push(w);
  }
  for (let i = 0; i + 1 < stations.length; i++) {
    const a = stations[i], b = stations[i + 1], mid = (a + b) / 2;
    const [left0, left1] = limits(a, mid), [right0, right1] = limits(b, mid);
    const cuts = [];
    for (let n = 0; n < polygons.length; n++) {
      const poly = polygons[n];
      for (let j = 0; j < poly.length; j++) {
        const p = poly[j], q = poly[(j + 1) % poly.length];
        if ((p[0] > mid) === (q[0] > mid)) continue;
        const span = q[0] - p[0];
        const wa = lerp(p[1], q[1], (a - p[0]) / span), wb = lerp(p[1], q[1], (b - p[0]) / span);
        cuts.push([wa, wb]);
        ordered[n][j].push({ u: a, v: wa }, { u: b, v: wb });
      }
    }
    cuts.sort((p, q) => (p[0] + p[1]) - (q[0] + q[1]));
    let wa = left0, wb = right0;
    for (let j = 0; j < cuts.length; j += 2) {
      strip(i, wa, cuts[j][0], wb, cuts[j][1], atStation[i], atStation[i + 1]);
      [wa, wb] = cuts[j + 1];
    }
    strip(i, wa, left1, wb, right1, atStation[i], atStation[i + 1]);
  }
  mesh.mirrorRange(vStart, iStart);
  return polygons.map((poly, n) => {
    const pts = [];
    for (let j = 0; j < poly.length; j++) {
      const p = poly[j], q = poly[(j + 1) % poly.length];
      const segment = ordered[n][j];
      if (p[0] > q[0]) segment.reverse();
      pts.push({ u: p[0], v: p[1] });
      for (const pt of segment) {
        const prev = pts.at(-1);
        if (Math.abs(pt.u - prev.u) > 1e-8 && Math.abs(pt.u - q[0]) > 1e-8) pts.push(pt);
      }
    }
    const area = poly.reduce((sum, p, j) => {
      const q = poly[(j + 1) % poly.length];
      return sum + p[0] * q[1] - p[1] * q[0];
    }, 0);
    if (area > 0) pts.reverse(); // kept paint on the left, aperture on the right
    return { closed: true, pts };
  });
}

export { emitCutDeck };
