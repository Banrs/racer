// The shapes the cabin's parts are made of. Lengths are in millimetres. A `frame` places a part: it turns its own [x, y, z] into
// [aft, right, up] in the car. Only `metres` changes the unit, where a vertex is written.
import { ZONE as Z } from '../../carslot.js';
import { TAU, vNorm, vSub, vCross, vDot, vScale, vAdd, splineTangent } from './cad.js';

const metres = p => vScale(p, .001);
const radians = degrees => degrees * Math.PI / 180;

// ---- Outlines and paths -----------------------------------------------------------------------------------------------

const circle = (x, y, r, n) => Array.from({ length: n }, (_, i) => [x + r * Math.cos(i * TAU / n), y + r * Math.sin(i * TAU / n)]);

// Part of a circle, in `n` steps between two angles in degrees.
const arc = (x, y, r, from, to, n) => Array.from({ length: n + 1 }, (_, i) => {
  const a = radians(from + (to - from) * i / n);
  return [x + r * Math.cos(a), y + r * Math.sin(a)];
});

// A rectangle with round corners. It has the same number of points at every size and radius, so that rings of it join up.
function rounded(x, y, w, h, radius, steps = 4) {
  const r = Math.min(radius, .49 * w, .49 * h);
  return [[1, 1], [-1, 1], [-1, -1], [1, -1]].flatMap(([right, up], corner) => {
    const cx = x + right * (w / 2 - r), cy = y + up * (h / 2 - r);
    return Array.from({ length: steps + 1 }, (_, i) => {
      const a = Math.PI * .5 * (corner + i / steps);
      return [cx + r * Math.cos(a), cy + r * Math.sin(a)];
    });
  });
}

// Straight sides and true corner radii: each corner is [x, y, radius]. One without a radius stays a point of a curve.
function filleted(corners, error = .12) {
  const n = corners.length;
  const unit = ([x, y]) => { const l = Math.hypot(x, y); return [x / l, y / l, l]; }, toward = (a, b) => unit([b[0] - a[0], b[1] - a[1]]);
  return corners.flatMap((corner, i) => {
    const [x, y, radius] = corner;
    if (!radius) return [[x, y]];
    const p = toward(corner, corners[(i + n - 1) % n]), q = toward(corner, corners[(i + 1) % n]);
    const half = Math.acos(Math.max(-1, Math.min(1, p[0] * q[0] + p[1] * q[1]))) / 2;
    const back = Math.min(radius / Math.tan(half), .49 * p[2], .49 * q[2]), r = back * Math.tan(half);      // where the arc meets the sides
    const middle = unit([p[0] + q[0], p[1] + q[1]]), cx = x + middle[0] * r / Math.sin(half), cy = y + middle[1] * r / Math.sin(half);
    const from = Math.atan2(y + p[1] * back - cy, x + p[0] * back - cx), turn = -Math.sign(p[0] * q[1] - p[1] * q[0]) * (Math.PI - 2 * half);
    const steps = Math.max(1, Math.ceil(Math.abs(turn) / (2 * Math.acos(1 - Math.min(.5, error / r)))));
    return Array.from({ length: steps + 1 }, (_, k) => [cx + r * Math.cos(from + turn * k / steps), cy + r * Math.sin(from + turn * k / steps)]);
  });
}

// The corner b between a and c, rounded over from `reach` before it to `reach` behind: always four points.
function rolled(a, b, c, reach) {
  const [p, q] = [a, c].map(end => {
    const x = end[0] - b[0], y = end[1] - b[1], k = Math.min(reach / Math.hypot(x, y), .45);
    return [b[0] + k * x, b[1] + k * y];
  });
  return [0, 1 / 3, 2 / 3, 1].map(t => b.map((mid, k) => (1 - t) ** 2 * p[k] + 2 * t * (1 - t) * mid + t * t * q[k]));
}

// A closed outline moved inwards along its own normals.
function inset(outline, by) {
  const n = outline.length, next = i => outline[(i + 1) % n];
  const turn = Math.sign(outline.reduce((area, [x, y], i) => area + x * next(i)[1] - next(i)[0] * y, 0));
  return outline.map(([x, y], i) => {
    const a = outline[(i + n - 1) % n], b = next(i), dx = b[0] - a[0], dy = b[1] - a[1], l = Math.hypot(dx, dy) || 1;
    return [x - turn * by * dy / l, y + turn * by * dx / l];
  });
}

// The points before and after one of an open path, or the point itself at its ends.
const neighbours = (path, i) => [path[Math.max(0, i - 1)], path[Math.min(path.length - 1, i + 1)]];

// An open line in a plane moved sideways, to its right.
const beside = (path, by) => path.map(([x, y], i) => {
  const [a, b] = neighbours(path, i), l = Math.hypot(b[0] - a[0], b[1] - a[1]);
  return [x + by * (b[1] - a[1]) / l, y - by * (b[0] - a[0]) / l];
});

// A smooth curve through rows of any length, with `divisions` steps from each to the next: a width sampled with a path fits it.
function stations(rows, divisions = 3) {
  const between = rows.slice(1).flatMap((c, i) => {
    const a = rows[Math.max(0, i - 1)], b = rows[i], d = rows[Math.min(i + 2, rows.length - 1)];
    return Array.from({ length: divisions }, (_, k) => {
      const t = k / divisions, u = 1 - t;
      return b.map((p, j) => p + (c[j] - p) * t * t * (3 - 2 * t) + .5 * t * u * (u * (c[j] - a[j]) - t * (d[j] - p)));
    });
  });
  return [...between, rows.at(-1)];
}

// ---- Surfaces ---------------------------------------------------------------------------------------------------------

const mean = ring => vScale(ring.reduce(vAdd), 1 / ring.length);
// Twice the area a ring encloses, along its normal: towards the viewer who sees it run anticlockwise.
const ringArea = (ring, centre = mean(ring)) => ring.reduce((sum, p, i) =>
  vAdd(sum, vCross(vSub(p, centre), vSub(ring[(i + 1) % ring.length], centre))), [0, 0, 0]);

// Closes a ring with a flat end, wound by `sign`: a fan about its middle or, where the ring bends round that (a cushion on a
// curved wall, a cover folded over an edge), its ears cut off one by one.
function closeEnd(mesh, ring, sign, zone, ao) {
  const centre = mean(ring), up = vNorm(ringArea(ring, centre)), normal = vScale(up, sign);
  const turn = (a, b, c) => vDot(vCross(vSub(b, a), vSub(c, a)), up);
  if (ring.every((p, i) => turn(centre, p, ring[(i + 1) % ring.length]) > 1e-6)) return mesh.fan(metres(centre), ring.map(metres), normal, zone, ao, { closed: true });
  const ids = ring.map(p => mesh.v(metres(p), normal, zone, ao)), left = ring.map((_, i) => i);
  const corner = k => [-1, 0, 1].map(d => left[(k + d + left.length) % left.length]);
  // The larger and the less drawn out an ear, the better. One that turns inwards or holds another point comes last.
  const worth = ([a, b, c]) => {
    const [p, q, r] = [a, b, c].map(i => ring[i]), area = turn(p, q, r);
    const outside = i => i === a || i === b || i === c || [[p, q], [q, r], [r, p]].some(([u, v]) => turn(u, v, ring[i]) < 0);
    return area > 0 && left.every(outside) ? area / (Math.hypot(...vSub(r, p)) + 1) : area - 1e6;
  };
  while (left.length > 2) {
    const values = left.map((_, k) => worth(corner(k))), best = values.indexOf(Math.max(...values)), [a, b, c] = corner(best);
    if (Math.abs(turn(ring[a], ring[b], ring[c])) > 1e-6) mesh.tri(...(sign > 0 ? [ids[a], ids[b], ids[c]] : [ids[a], ids[c], ids[b]]));
    left.splice(best, 1);
  }
}

// A closed surface through rings of points. It faces out of the volume the rings sweep, or into it if it is `hollow`.
// `caps` closes both ends, only the 'start' or the 'end', or none. `tangent` gives the direction of a ring at a point.
function loft(mesh, rings, zone, ao = .8, caps = true, { tangent = splineTangent, hollow = false } = {}) {
  const n = rings[0].length, end = rings.length - 1, middles = rings.map(mean), areas = rings.map((ring, j) => ringArea(ring, middles[j]));
  const volume = middles.slice(1).reduce((sum, m, j) => sum + vDot(vSub(m, middles[j]), vAdd(areas[j], areas[j + 1])), 0);
  const sign = (volume < 0) === hollow ? 1 : -1;
  const along = (j, i) => j === 0 ? vSub(rings[1][i], rings[0][i]) : j === end ? vSub(rings[end][i], rings[end - 1][i])
    : splineTangent(rings[j - 1][i], rings[j][i], rings[j + 1][i]);
  let last;
  rings.forEach((ring, j) => {
    const ids = ring.map((p, i) => mesh.v(metres(p), vScale(vCross(tangent(ring[(i + n - 1) % n], p, ring[(i + 1) % n]), along(j, i)), sign), zone, ao));
    if (last) for (let i = 0, k = 1; i < n; i++, k = (i + 1) % n) mesh.quad(last[i], last[k], ids[k], ids[i]);
    last = ids;
    if (j === 0 && (caps === true || caps === 'start')) closeEnd(mesh, ring, -sign, zone, ao);
    if (j === end && (caps === true || caps === 'end')) closeEnd(mesh, ring, sign, zone, ao);
  });
}

// An open surface through rows of points, for what is seen from one side only: from above when the points of a row run to
// the right and the rows aft. `way` -1 turns it over.
function sheet(mesh, rows, zone, ao = .8, way = 1) {
  const slope = (at, i, last) => i === 0 ? vSub(at(1), at(0)) : i === last ? vSub(at(last), at(last - 1)) : splineTangent(at(i - 1), at(i), at(i + 1));
  const ids = rows.map((row, j) => row.map((p, i) => {
    const along = slope(k => rows[k][i], j, rows.length - 1), across = slope(k => row[k], i, row.length - 1);
    return mesh.v(metres(p), vScale(vCross(along, across), way), zone, ao);
  }));
  for (let j = 1; j < ids.length; j++) for (let i = 1; i < ids[j].length; i++) mesh.quad(ids[j - 1][i - 1], ids[j - 1][i], ids[j][i], ids[j][i - 1]);
}

// A small flat face with four corners.
const flat = (mesh, corners, normal, zone, ao = 1) => mesh.quad(...corners.map(p => mesh.v(metres(p), normal, zone, ao)));

// A straight bar of one section between two placements [x, y] => [aft, right, up]. Its faces are flat and its edges crisp;
// only where the outline turns by less than 40 degrees do two faces share a normal, so rounded corners stay round.
function bar(mesh, section, from, to, zone, ao = .85) {
  const a = section.map(from), b = section.map(to), n = section.length, middle = mean(a), axis = vNorm(vSub(mean(b), middle));
  const raw = a.map((p, i) => vCross(vSub(a[(i + 1) % n], p), axis));
  const out = Math.sign(raw.reduce((sum, v, i) => sum + vDot(v, vSub(a[i], middle)), 0)), faces = raw.map(v => vNorm(vScale(v, out)));
  faces.forEach((face, i) => {
    const j = (i + 1) % n, join = other => vDot(face, other) > .77 ? vAdd(face, other) : face;
    const [u, v] = [join(faces[(i + n - 1) % n]), join(faces[j])];
    mesh.quad(mesh.v(metres(a[i]), u, zone, ao), mesh.v(metres(a[j]), v, zone, ao), mesh.v(metres(b[j]), v, zone, ao), mesh.v(metres(b[i]), u, zone, ao));
  });
  const turn = vDot(ringArea(a), axis) > 0 ? 1 : -1;
  closeEnd(mesh, a, -turn, zone, ao);
  closeEnd(mesh, b, turn, zone, ao);
}

// ---- Parts ------------------------------------------------------------------------------------------------------------

// A block in any local plane, its front edge rolled over by `bevel`. What stands on something else has no back: ask for
// one where it shows.
function pad(mesh, frame, zone, x, y, z, w, h, depth, radius, bevel, ao = .8, steps = 3, back = false) {
  const r = Math.min(bevel, .45 * depth, .9 * radius), d = depth / 2;
  // [height, how far the edge is drawn in]
  const edge = [...(back ? [[-d, r], [r * .29 - d, r * .29], [r - d, 0]] : [[-d, 0]]), [d - r, 0], [d - r * .29, r * .29], [d, r]];
  loft(mesh, edge.map(([height, by]) =>
    rounded(x, y, w - 2 * by, h - 2 * by, radius - by, steps).map(([u, v]) => frame(u, v, z + height))), zone, ao, back || 'end');
}

// A flat part cut to an outline, its front edge rolled over by `bevel`, standing from z0 to z1. `back`: true rolls the edge there
// as well, 'flat' only closes it.
function plate(mesh, frame, zone, outline, z0, z1, bevel, ao = .8, back = false) {
  const steps = Math.max(2, Math.ceil(Math.PI / 4 / Math.acos(1 - Math.min(.5, .12 / bevel))));
  // [depth below the face, how far the edge is drawn in]
  const roll = Array.from({ length: steps + 1 }, (_, i) => { const a = Math.PI / 2 * i / steps; return [bevel * (1 - Math.sin(a)), bevel * (1 - Math.cos(a))]; });
  const edge = [...(back === true ? roll.slice().reverse().map(([depth, by]) => [z0 + depth, by]) : [[z0, 0]]), ...roll.map(([depth, by]) => [z1 - depth, by])];
  loft(mesh, edge.map(([z, by]) => inset(outline, by).map(([x, y]) => frame(x, y, z))), zone, ao, back ? true : 'end');
}

// How many sides a round of this radius needs to stay within `error` of a circle.
const sides = (radius, error = .1) => Math.max(8, Math.min(48, 2 * Math.ceil(Math.PI / (2 * Math.acos(1 - Math.min(.5, error / radius))))));

// A turned part about the frame's z at (x, y): rows of [distance along the axis, radius], from the foot to the face.
function turned(mesh, frame, zone, x, y, profile, n = sides(Math.max(...profile.map(p => p[1]))), caps = 'end') {
  loft(mesh, profile.map(([z, r]) => circle(x, y, r, n).map(([u, v]) => frame(u, v, z))), zone, .84, caps);
}

// A cable, hose or rail: a round section carried along the path without twisting.
function tube(mesh, path, radius, zone, ao = .8, n = 8) {
  let side = null;
  loft(mesh, path.map((p, i) => {
    const [a, b] = neighbours(path, i), t = vNorm(vSub(b, a)), seed = side || (Math.abs(t[2]) < .8 ? [0, 0, 1] : [0, 1, 0]);
    side = vNorm(vSub(seed, vScale(t, vDot(seed, t))));
    const up = vCross(t, side);
    return circle(0, 0, radius, n).map(([u, v]) => vAdd(p, vAdd(vScale(side, u), vScale(up, v))));
  }), zone, ao);
}

// The direction a frame's z points in.
const outward = frame => vNorm(vSub(frame(0, 0, 1), frame(0, 0, 0)));

// A flat mark on a face, at height z: a label, a slot or the dark bottom of a socket. Its outline is convex.
function mark(mesh, frame, zone, outline, z, ao = .84) {
  const ring = outline.map(([x, y]) => frame(x, y, z));
  mesh.fan(metres(mean(ring)), ring.map(metres), outward(frame), zone, ao, { closed: true });
}

// A socket-headed screw, driven along -z of the frame.
function screw(mesh, frame, x, y, z, radius) {
  turned(mesh, frame, Z.METAL, x, y, [[z - 1, radius], [z + .7 * radius, radius], [z + radius, .72 * radius]], 10);
  mark(mesh, frame, Z.TRIM, circle(x, y, .42 * radius, 6), z + radius + .15);
}

// A dark counterbore in a flat face, with the head of its screw deep inside.
function recess(mesh, frame, x, y, z, radius) {
  mark(mesh, frame, Z.TRIM, circle(x, y, radius, 16), z + .15, .12);
  mark(mesh, frame, Z.METAL, circle(x, y, .5 * radius, 8), z + .3, .3);
}

// The characters of the legends, each a few lines on a grid two wide and four high: x, y, x, y …
const LINES = {
  A: [[0, 0, 1, 4, 2, 0], [.4, 1.5, 1.6, 1.5]], B: [[0, 0, 0, 4, 1.7, 3.6, 1.7, 2.4], [0, 2.1, 1.7, 2.4], [1.7, 2.1, 2, .6, 0, 0]],
  D: [[0, 0, 0, 4, 1.4, 3.7, 2, 2, 1.4, .3, 0, 0]], E: [[2, 0, 0, 0, 0, 4, 2, 4], [0, 2, 1.6, 2]], F: [[0, 0, 0, 4, 2, 4], [0, 2, 1.6, 2]],
  G: [[2, 3.4, 1, 4, 0, 3, 0, 1, 1, 0, 2, .6, 2, 1.8, 1.1, 1.8]], I: [[1, 0, 1, 4]], L: [[0, 4, 0, 0, 2, 0]], M: [[0, 0, 0, 4, 1, 2, 2, 4, 2, 0]],
  N: [[0, 0, 0, 4, 2, 0, 2, 4]], P: [[0, 0, 0, 4, 1.8, 3.8, 1.8, 2, 0, 1.8]], R: [[0, 0, 0, 4, 1.8, 3.8, 1.8, 2.1, 0, 1.9], [.9, 1.9, 2, 0]],
  T: [[1, 0, 1, 4], [0, 4, 2, 4]], W: [[0, 4, .5, 0, 1, 2.6, 1.5, 0, 2, 4]],
  '+': [[1, .8, 1, 3.2], [-.2, 2, 2.2, 2]], '-': [[-.2, 2, 2.2, 2]], '<': [[2, 3.6, 0, 2, 2, .4]], '>': [[0, 3.6, 2, 2, 0, .4]],
};

// Engraved text: flat strokes facing +z of the frame, `height` tall and centred on (x, y).
function legend(mesh, frame, zone, text, x, y, z, height, weight = .14) {
  const unit = height / 4, half = weight * height / 2, pitch = 2.9 * unit, left = x - (text.length * pitch - .9 * unit) / 2, normal = outward(frame);
  [...text].forEach((letter, k) => {
    const place = (u, v) => [left + k * pitch + u * unit, y + (v - 2) * unit];
    for (const line of LINES[letter]) for (let i = 0; i + 3 < line.length; i += 2) {
      const a = place(line[i], line[i + 1]), b = place(line[i + 2], line[i + 3]), l = Math.hypot(b[0] - a[0], b[1] - a[1]);
      const dx = (b[0] - a[0]) / l * half, dy = (b[1] - a[1]) / l * half;      // half a stroke's width, along it
      flat(mesh, [[a[0] - dx + dy, a[1] - dy - dx], [b[0] + dx + dy, b[1] + dy - dx], [b[0] + dx - dy, b[1] + dy + dx], [a[0] - dx - dy, a[1] - dy + dx]]
        .map(([u, v]) => frame(u, v, z)), normal, zone);
    }
  });
}

export { metres, radians, circle, arc, rounded, filleted, rolled, inset, neighbours, beside, stations, loft, sheet, flat, bar, pad, plate, turned, tube, mark, screw, recess, legend };
