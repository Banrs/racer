// Shared tools for the RB17's wheels, brakes and suspension.
// Turned parts are given in millimetres from the centre of the hub: r from the axle, a along it (positive outboard),
// phi in radians from aft towards the top.
import { vNorm } from './cad.js';

const MM = 1e-3;
const polar = (r, phi, a) => [r * Math.cos(phi) * MM, a * MM, r * Math.sin(phi) * MM];
const evenly = count => Array.from({ length: count }, (_, k) => 2 * Math.PI * k / count);

// A section through the axle as a polyline of [r, a, corner radius, segments in the corner].
// Rounded corners become arcs with exact normals. A corner without a radius stays sharp.
// The left side of the direction of travel is the outside of the material.
function section(points) {
  const at = (p, q, d) => [p[0] + (q[0] - p[0]) * d, p[1] + (q[1] - p[1]) * d];
  const length = (p, q) => Math.hypot(q[0] - p[0], q[1] - p[1]);
  const left = (p, q) => { const l = length(p, q); return [-(q[1] - p[1]) / l, (q[0] - p[0]) / l]; };
  const rows = [], push = ([r, a], [nr, na]) => rows.push({ r, a, nr, na });
  push(points[0], left(points[0], points[1]));
  for (let i = 1; i < points.length - 1; i++) {
    const [p, q, s] = [points[i - 1], points[i], points[i + 1]], n0 = left(p, q), n1 = left(q, s);
    const [, , radius = 0, steps = 1] = q;
    if (!radius) { push(q, n0); rows.at(-1).sharp = n1; continue; }
    const cos = n0[0] * n1[0] + n0[1] * n1[1], turn = Math.acos(Math.min(1, Math.max(-1, cos)));
    const cut = radius * Math.tan(turn / 2), start = at(q, p, cut / length(p, q));
    const convex = n0[0] * (s[0] - q[0]) + n0[1] * (s[1] - q[1]) < 0 ? 1 : -1;
    const centre = [start[0] - convex * radius * n0[0], start[1] - convex * radius * n0[1]];
    for (let k = 0; k <= steps; k++) {
      const f = k / steps, w0 = Math.sin((1 - f) * turn) / Math.sin(turn), w1 = Math.sin(f * turn) / Math.sin(turn);
      const n = [n0[0] * w0 + n1[0] * w1, n0[1] * w0 + n1[1] * w1];
      push([centre[0] + convex * radius * n[0], centre[1] + convex * radius * n[1]], n);
    }
  }
  push(points.at(-1), left(points.at(-2), points.at(-1)));
  return rows;
}

// Height and slope of a section that runs outwards from the axle without turning back.
function heightOf(rows) {
  return r => {
    let i = 1;
    while (i < rows.length - 1 && rows[i].r < r) i++;
    const p = rows[i - 1], q = rows[i], t = Math.min(1, Math.max(0, (r - p.r) / (q.r - p.r)));
    const [nr0, na0] = p.sharp ?? [p.nr, p.na], nr = nr0 + (q.nr - nr0) * t, na = na0 + (q.na - na0) * t;
    return { a: p.a + (q.a - p.a) * t, slope: -nr / na };
  };
}

// Vertices that agree in place and direction are one vertex, so that separately built surfaces join up.
function welder(mesh, zone) {
  const seen = new Map();
  return (p, n, ao = 1) => {
    const u = vNorm(n), key = [...p.map(x => Math.round(x * 5e5)), ...u.map(x => Math.round(x * 100))].join();
    if (!seen.has(key)) seen.set(key, mesh.v(p, u, zone, ao));
    return seen.get(key);
  };
}

// Turn a section about the axle. `ao` may be a function of the row. Sharp corners get a second ring.
function turn(mesh, rows, angles, { zone, ao = 1, vertex = welder(mesh, zone) }) {
  const ring = (row, [nr, na], shade) => angles.map(phi =>
    vertex(polar(row.r, phi, row.a), [nr * Math.cos(phi), na, nr * Math.sin(phi)], shade));
  let last;
  rows.forEach(row => {
    const shade = typeof ao === 'function' ? ao(row) : ao, next = ring(row, [row.nr, row.na], shade);
    if (last) angles.forEach((_, k) => { const j = (k + 1) % angles.length; mesh.quad(last[k], last[j], next[j], next[k]); });
    last = row.sharp ? ring(row, row.sharp, shade) : next;
  });
}

// Fill the band between two rows of vertices. Each row lists { id, at } in the same direction, where `at` is the
// position along the band. The rows may have different numbers of points.
function band(mesh, a, b) {
  let i = 0, j = 0;
  while (i + 1 < a.length || j + 1 < b.length) {
    if (j + 1 === b.length || (i + 1 < a.length && a[i].at + a[i + 1].at <= b[j].at + b[j + 1].at)) {
      mesh.tri(a[i].id, b[j].id, a[i + 1].id);
      i++;
    } else {
      mesh.tri(a[i].id, b[j].id, b[j + 1].id);
      j++;
    }
  }
}

// Build a part on the right and mirror it to the left, where it goes by the name `left`.
function onBothSides(mesh, right, left, build) {
  const before = mesh.curPart, start = mesh.vertexCount, first = mesh.i.length;
  mesh.curPart = right;
  build();
  mesh.curPart = before;
  const end = mesh.vertexCount;
  mesh.mirrorRange(start, first);
  mesh.part.fill(left, end);
}

export { MM, polar, evenly, section, heightOf, welder, turn, band, onBothSides };
