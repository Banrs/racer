// What the RB17's tests share to look at finished meshes: { positions, normals, zones, parts, indices } in the model frame [x, y, z].
import { ZONE } from '../src/world/carslot.js';

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const length = a => Math.hypot(...a);
const unit = a => { const l = length(a); return a.map(x => x / l); };
const corner = (mesh, i) => Array.from(mesh.positions.subarray(3 * i, 3 * i + 3));
// A place as the notes give it: [aft, right, up] in whole millimetres.
const inCar = ([x, y, z]) => [z, x, y].map(q => Math.round(1000 * q)).join(', ');

// Points no more than about `step` apart over the triangles whose first corner passes keep(vertex number).
function pointsOver(mesh, step, keep = () => true) {
  const out = [];
  for (let t = 0; t < mesh.indices.length; t += 3) {
    if (!keep(mesh.indices[t])) continue;
    const [a, b, c] = [0, 1, 2].map(k => corner(mesh, mesh.indices[t + k])), u = sub(b, a), v = sub(c, a);
    const n = Math.ceil(Math.max(length(u), length(v), length(sub(c, b))) / step);
    for (let i = 0; i <= n; i++) for (let j = 0; i + j <= n; j++) out.push(a.map((x, k) => x + u[k] * i / n + v[k] * j / n));
  }
  return out;
}

// Finds the distance from a point to the nearest of many, up to `reach`.
function nearestOf(points, reach) {
  const cells = new Map(), key = (i, j, k) => (i + 2000) * 4000 * 4000 + (j + 2000) * 4000 + k + 2000, cell = p => p.map(x => Math.floor(x / reach));
  for (const p of points) { const k = key(...cell(p)); if (cells.has(k)) cells.get(k).push(p); else cells.set(k, [p]); }
  return p => {
    const [i, j, k] = cell(p);
    let best = reach;
    for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) for (let c = -1; c < 2; c++) {
      for (const q of cells.get(key(i + a, j + b, k + c)) ?? []) best = Math.min(best, length(sub(p, q)));
    }
    return best;
  };
}

// The car as it stands: [body, glazing, lamp covers, four wheels], the wheels turned over for the left side and leaning by their camber.
function standingCar(car) {
  const { dims: d } = car, wheels = [];
  for (const [mesh, track, height, camber, z] of [[car.wheel, d.trackF, d.wheelRadius, d.camberF, -d.wheelbase / 2], [car.wheelRear, d.trackR, d.wheelRadiusR, d.camberR, d.wheelbase / 2]]) {
    const c = Math.cos(camber), s = Math.sin(camber);
    for (const side of [-1, 1]) {
      const positions = mesh.positions.slice();
      for (let i = 0; i < positions.length; i += 3) {
        const [x, y, along] = mesh.positions.subarray(i, i + 3);
        positions.set([side * (track / 2 + c * x + s * y), height + c * y - s * x, z + side * along], i);
      }
      wheels.push({ ...mesh, positions });
    }
  }
  return [car.body, car.glazing, car.lampCovers, ...wheels];
}

// Pieces of a mesh whose triangles hang together by their vertices: the number of the piece of every vertex.
function piecesOf({ positions, indices }) {
  const parent = Int32Array.from({ length: positions.length / 3 }, (_, i) => i);
  const root = i => { while (parent[i] !== i) i = parent[i] = parent[parent[i]]; return i; };
  for (let t = 0; t < indices.length; t += 3) for (const k of [1, 2]) parent[root(indices[t + k])] = root(indices[t]);
  return parent.map((_, i) => root(i));
}

// Looks at meshes from far away along `direction` (from the car to the eye), one line of sight every `pitch` metres, and calls
// hit(mesh, first corner, fromBehind, point) for the first triangle on each line.
function look(meshes, direction, pitch, hit) {
  const f = unit(direction), r = unit(cross(Math.abs(f[1]) > .99 ? [0, 0, 1] : [0, 1, 0], f)), u = cross(f, r);
  const size = Math.ceil(6.4 / pitch), depth = new Float64Array(size * size).fill(-Infinity), seen = new Int32Array(size * size).fill(-1), faces = [];
  meshes.forEach((mesh, m) => {
    const flat = new Float64Array(mesh.positions.length);
    for (let i = 0; i < flat.length; i += 3) {
      const p = mesh.positions.subarray(i, i + 3);
      flat[i] = dot(p, r) / pitch + size / 2; flat[i + 1] = dot(p, u) / pitch + size / 2; flat[i + 2] = dot(p, f);
    }
    for (let t = 0; t < mesh.indices.length; t += 3) {
      const [a, b, c] = [0, 1, 2].map(k => 3 * mesh.indices[t + k]), ax = flat[a], ay = flat[a + 1], bx = flat[b] - ax, by = flat[b + 1] - ay, cx = flat[c] - ax, cy = flat[c + 1] - ay;
      const area = bx * cy - cx * by;
      if (!area) continue;
      const x0 = Math.ceil(ax + Math.min(0, bx, cx)), x1 = Math.floor(ax + Math.max(0, bx, cx)), y0 = Math.ceil(ay + Math.min(0, by, cy)), y1 = Math.floor(ay + Math.max(0, by, cy));
      let id = -1;
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
        const v = ((x - ax) * cy - cx * (y - ay)) / area, w = (bx * (y - ay) - (x - ax) * by) / area;
        if (v < 0 || w < 0 || v + w > 1) continue;
        const d = flat[a + 2] + v * (flat[b + 2] - flat[a + 2]) + w * (flat[c + 2] - flat[a + 2]), k = y * size + x;
        if (d <= depth[k]) continue;
        if (id < 0) id = faces.push([m, mesh.indices[t], area < 0]) - 1;
        depth[k] = d;
        seen[k] = id;
      }
    }
  });
  for (const id of seen) if (id >= 0) { const [m, i, behind] = faces[id]; hit(m, i, behind, corner(meshes[m], i)); }
}

// What of a mesh lies on the vertical through a place (x, z): every triangle there whose first corner passes keep(vertex number), from the
// top down, as { y, n }, its height and its normal between those of its corners.
function vertical(mesh, keep = () => true) {
  const CELL = .02, cells = new Map(), key = (i, k) => (i + 500) * 1000 + k + 500, at = x => Math.floor(x / CELL);
  for (let t = 0; t < mesh.indices.length; t += 3) {
    const ids = [0, 1, 2].map(k => mesh.indices[t + k]);
    if (!keep(ids[0])) continue;
    const [x0, x1, z0, z1] = [0, 2].flatMap(k => [Math.min, Math.max].map(f => at(f(...ids.map(i => mesh.positions[3 * i + k])))));
    for (let i = x0; i <= x1; i++) for (let k = z0; k <= z1; k++) { const c = key(i, k); if (cells.has(c)) cells.get(c).push(ids); else cells.set(c, [ids]); }
  }
  return (x, z) => (cells.get(key(at(x), at(z))) ?? []).flatMap(ids => {
    const [a, b, c] = ids.map(i => corner(mesh, i)), bx = b[0] - a[0], bz = b[2] - a[2], cx = c[0] - a[0], cz = c[2] - a[2], area = bx * cz - cx * bz;
    const v = ((x - a[0]) * cz - cx * (z - a[2])) / area, w = (bx * (z - a[2]) - (x - a[0]) * bz) / area, share = [1 - v - w, v, w];
    if (!area || share.some(q => q < -1e-9)) return [];
    return [{ y: share[0] * a[1] + v * b[1] + w * c[1], n: unit([0, 1, 2].map(k => share.reduce((s, q, i) => s + q * mesh.normals[3 * ids[i] + k], 0))) }];
  }).sort((p, q) => q.y - p.y);
}

// The rotation by `angle` about an axis through `pivot`, as a function of a point.
function turnAbout(pivot, axis, angle) {
  const k = unit(axis), c = Math.cos(angle), s = Math.sin(angle);
  return p => {
    const v = sub(p, pivot), x = cross(k, v), d = dot(k, v) * (1 - c);
    return pivot.map((o, i) => o + v[i] * c + x[i] * s + k[i] * d);
  };
}

// The outline of a tyre's section, [across, radius], as a closed polygon.
function tyreSection(mesh) {
  const points = new Map();
  mesh.zones.forEach((zone, i) => {
    if (zone !== ZONE.TYRE) return;
    const [x, y, z] = corner(mesh, i), r = Math.hypot(y, z);
    points.set([x, r].map(q => Math.round(q * 2e4)).join(), [x, r]);
  });
  const around = ([x, r]) => Math.atan2(r - .29, x);      // about the middle of the section
  return [...points.values()].sort((a, b) => around(a) - around(b));
}

// Distance from [x, r] to a closed polygon, below zero inside it.
function toPolygon(polygon, x, r) {
  let best = Infinity, inside = false;
  polygon.forEach((a, i) => {
    const b = polygon[(i + 1) % polygon.length], dx = b[0] - a[0], dr = b[1] - a[1];
    const t = Math.max(0, Math.min(1, ((x - a[0]) * dx + (r - a[1]) * dr) / (dx * dx + dr * dr || 1)));
    best = Math.min(best, Math.hypot(x - a[0] - t * dx, r - a[1] - t * dr));
    if ((a[1] > r) !== (b[1] > r) && x < a[0] + dx * (r - a[1]) / dr) inside = !inside;
  });
  return inside ? -best : best;
}

// The least distance between a tyre and what stands near it, for a steering angle and a travel of the suspension (+ up), in
// metres: { gap, at }. Below zero the point lies inside the tyre. `near` holds points of the car's right half.
function tyreGap({ wheel, wheelRear, dims: d }, rear, near, steer, travel) {
  const section = tyreSection(rear ? wheelRear : wheel);
  const [hubX, hubY, hubZ, camber] = rear ? [d.trackR / 2, d.wheelRadiusR, d.wheelbase / 2, d.camberR] : [d.trackF / 2, d.wheelRadius, -d.wheelbase / 2, d.camberF];
  const hub = [hubX, hubY + travel, hubZ], back = turnAbout(hub, [0, 1, 0], steer), c = Math.cos(camber), s = Math.sin(camber);
  const box = [0, 1].map(k => [Math.min(...section.map(q => q[k])), Math.max(...section.map(q => q[k]))]), clear = (q, [lo, hi]) => Math.max(lo - q, q - hi, 0);
  let gap = Infinity, at;
  for (const p of near) {
    const [x, y, z] = sub(back(p), hub), across = c * x - s * y, r = Math.hypot(c * y + s * x, z);
    // (a point farther from the section's box than the nearest so far is farther from the section too)
    if (Math.max(clear(across, box[0]), clear(r, box[1])) >= Math.max(gap, 1e-9)) continue;
    const free = toPolygon(section, across, r);
    if (free < gap) [gap, at] = [free, p];
  }
  return { gap, at };
}

export { sub, dot, cross, length, unit, corner, inCar, pointsOver, nearestOf, standingCar, turnAbout, tyreGap, piecesOf, look, vertical };
