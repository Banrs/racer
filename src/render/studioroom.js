// The garage's studio: a round room with a coved wall and light panels, as car studios are built, and the light in it.
// Everything about it comes from this one description: the mesh the camera sees and the reflection rays meet, and the
// picture of the room that lights the car on every tier (atmosphere.js setRoom).
//
// The light on floor and wall is worked out here, once: each vertex adds up the panels it faces (their area, distance and
// slant) and one bounce between the pale surfaces. The renderer lights standing things evenly, by the room as it is
// seen from the middle; the vertex colours carry what each place has more or less than that.
// Lengths in metres. The car stands at the origin on the floor, its nose toward -z.
import { MeshBuilder } from './common.js';
import { SM } from './static.js';

const FLOOR = 7, COVE = 5, WALL = FLOOR + COVE, HEIGHT = 10;      // the flat floor's radius, the cove's, the wall's, the ceiling
const EYE = 0.8;                                                    // where the room is seen from: the middle of a car
const FLOOR_PAINT = 0.08, WALL_PAINT = 0.42, BOUNCE = 0.30;          // how much light they return; of the floor's light, what comes back everywhere
const GREY = [0.97, 1, 1.03], KNEE = 140;

// Light panels: middle, half extents along two directions at right angles, luminance (nits) and colour. They shine to
// the side cross(u, v) points to. A long bank over the car draws its shoulders and roof, the strips along the walls its
// flanks, and the two at the ends its nose and tail.
const PANELS = [
  { at: [0, 5.6, 0], u: [1.7, 0, 0], v: [0, 0, 4.2], nits: 2100, colour: [1, 0.985, 0.96] },
  { at: [-9.6, 5.3, 0], u: [0, 0, 5], v: [-0.62, 1.05, 0], nits: 3700, colour: [0.93, 0.965, 1] },
  { at: [9.6, 5.3, 0], u: [0, 0, -5], v: [0.62, 1.05, 0], nits: 3700, colour: [0.93, 0.965, 1] },
  { at: [0, 5.4, -9.8], u: [-3.2, 0, 0], v: [0, 0.85, -0.6], nits: 3000, colour: [1, 0.97, 0.93] },
  { at: [0, 5.4, 9.8], u: [3.2, 0, 0], v: [0, 0.85, 0.6], nits: 3000, colour: [1, 0.97, 0.93] },
  // the light behind the door (below), which is off unless the door is open
  { at: [0, 1.62, -12.3], u: [2.7, 0, 0], v: [0, 1.62, 0], nits: 7000, colour: [1, 0.985, 0.96] },
];
const DOOR = PANELS.length - 1;                          // the lit panels come before it
// The way out, for the car leaving for its race (roomMeshes' exit): an opening in the cove ahead of the nose, half its width
// and its height, a shutter of slats across it and the light of the day behind.
const GATE = { half: 2.5, height: 3.2, shutter: -11.75, slats: 80 };

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const panels = PANELS.map((p) => {
  const n = cross(p.u, p.v), l = Math.hypot(...n);
  return { ...p, n: n.map((x) => x / l), area: 4 * l, uu: dot(p.u, p.u), vv: dot(p.v, p.v) };
});

// What a surface at p facing n gets straight from each panel: irradiance / pi, in nits a white surface would show.
const CUTS = 5, N = PANELS.length;
function direct(px, py, pz, nx, ny, nz, out) {
  for (let q = 0; q < N; q++) {
    const { at, u, v, n, area, nits } = panels[q];
    let sum = 0;
    for (let i = 0; i < CUTS; i++) for (let j = 0; j < CUTS; j++) {
      const a = (i + 0.5) / CUTS * 2 - 1, b = (j + 0.5) / CUTS * 2 - 1;
      const x = at[0] + u[0] * a + v[0] * b - px, y = at[1] + u[1] * a + v[1] * b - py, z = at[2] + u[2] * a + v[2] * b - pz, r2 = Math.max(x * x + y * y + z * z, 0.05);
      const here = x * nx + y * ny + z * nz, there = -(x * n[0] + y * n[1] + z * n[2]);
      if (here > 0 && there > 0) sum += here * there / (r2 * r2);
    }
    out[q] = sum * area / (CUTS * CUTS) / Math.PI * nits;
  }
  return out;
}
const bounce = direct(0, 0, 0, 0, 1, 0, new Float64Array(N)).map((x) => x * BOUNCE);
const tinted = (e, c) => { let x = 0; for (let q = 0; q < DOOR; q++) x += e[q] * PANELS[q].colour[c]; return x; };
const lightAt = (p, n) => { const e = direct(...p, ...n, new Float64Array(N)).map((x, q) => x + bounce[q]); return [0, 1, 2].map((c) => tinted(e, c)); };

// The room's outline from the middle of the floor up the wall, by the length t along it: place (radius, height), normal
// and paint. The floor is polished, the rest matt. round: how far its light is evened out round the room, so the wall is
// one calm gradient with nothing to say where the panels hang.
const FLOOR_END = FLOOR, COVE_END = FLOOR + COVE * Math.PI / 2, WALL_END = COVE_END + HEIGHT - COVE;
function outline(t) {
  if (t <= FLOOR_END) return { r: t, y: 0, nr: 0, ny: 1, paint: FLOOR_PAINT, round: 0 };
  if (t <= COVE_END) {
    const a = (t - FLOOR_END) / COVE, k = (t - FLOOR_END) / (COVE_END - FLOOR_END);
    return { r: FLOOR + COVE * Math.sin(a), y: COVE * (1 - Math.cos(a)), nr: -Math.sin(a), ny: Math.cos(a), paint: FLOOR_PAINT + (WALL_PAINT - FLOOR_PAINT) * Math.min(1, k * 5), round: Math.min(1, k * 3) };
  }
  return { r: WALL, y: COVE + t - COVE_END, nr: -1, ny: 0, paint: WALL_PAINT, round: 1 };
}
// The light that floor, cove and wall send back over (t, angle), on a grid that the mesh and the picture share: colour,
// then the share each panel has in it (the door's on top: the colour is that of the room with the door shut).
const ROWS = 60, SPOKES = 96, CELL = 3 + N;
let grid = null;
function lit() {
  if (grid) return grid;
  grid = new Float32Array((ROWS + 1) * SPOKES * CELL);
  const row = new Float64Array(SPOKES * N), e = new Float64Array(N);
  for (let i = 0; i <= ROWS; i++) {
    const o = outline(i / ROWS * WALL_END), mean = new Float64Array(N);
    for (let j = 0; j < SPOKES; j++) {
      const a = j / SPOKES * 2 * Math.PI, c = Math.cos(a), s = Math.sin(a);
      direct(o.r * c, o.y, o.r * s, o.nr * c, o.ny, o.nr * s, e);
      for (let q = 0; q < N; q++) { row[j * N + q] = (e[q] + bounce[q]) * o.paint; mean[q] += row[j * N + q] / SPOKES; }
    }
    for (let j = 0; j < SPOKES; j++) {
      const at = (i * SPOKES + j) * CELL;
      let all = 0;
      for (let q = 0; q < N; q++) { e[q] = row[j * N + q] + (mean[q] - row[j * N + q]) * o.round; if (q < DOOR) all += e[q]; }
      // (right by a panel the wall would burn out: it levels off)
      for (let c = 0; c < 3; c++) { const x = tinted(e, c) * GREY[c]; grid[at + c] = x / Math.sqrt(1 + (x / KNEE) ** 2); }
      for (let q = 0; q < N; q++) grid[at + 3 + q] = e[q] / all;
    }
  }
  return grid;
}
function litAt(t, angle, out) {
  const g = lit(), x = Math.min(ROWS - 1e-6, Math.max(0, t / WALL_END * ROWS)), y = (angle / (2 * Math.PI) % 1 + 1) % 1 * SPOKES;
  const i = Math.floor(x), j = Math.floor(y) % SPOKES, u = x - i, v = y - Math.floor(y), j1 = (j + 1) % SPOKES;
  const a = (i * SPOKES + j) * CELL, b = (i * SPOKES + j1) * CELL, c = a + SPOKES * CELL, d = b + SPOKES * CELL;
  for (let k = 0; k < CELL; k++) out[k] = (g[a + k] * (1 - v) + g[b + k] * v) * (1 - u) + (g[c + k] * (1 - v) + g[d + k] * v) * u;
}

// What is seen from the middle of the room along the unit vector (dx, dy, dz): colour (nits), then the panels' shares.
const ceiling = [0, 1, 2].map((c) => tinted(bounce, c) * 0.1), bounced = bounce.reduce((a, b, q) => (q < DOOR ? a + b : a), 0);
function look(dx, dy, dz, out) {
  let best = Infinity, seen = -1, door = false;
  for (let q = 0; q < N; q++) {
    const { at, u, v, n, uu, vv } = panels[q], facing = dx * n[0] + dy * n[1] + dz * n[2];
    if (facing >= 0) continue;                           // (from behind: the wall's side of it)
    const qy = at[1] - EYE, t = (at[0] * n[0] + qy * n[1] + at[2] * n[2]) / facing;
    if (!(t > 0) || t >= best) continue;
    const x = dx * t - at[0], y = dy * t - qy, z = dz * t - at[2];
    if (Math.abs(x * u[0] + y * u[1] + z * u[2]) > uu || Math.abs(x * v[0] + y * v[1] + z * v[2]) > vv) continue;
    if (q === DOOR) door = seen < 0; else { best = t; seen = q; }
  }
  if (seen >= 0) {
    for (let c = 0; c < 3; c++) out[c] = PANELS[seen].colour[c] * PANELS[seen].nits;
    for (let q = 0; q < N; q++) out[3 + q] = q === seen ? 1 : 0;
    return out;
  }
  around(dx, dy, dz, out);
  if (door) out[3 + DOOR] += PANELS[DOOR].nits / out[1];
  return out;
}
// the same without the panels: floor, cove, wall and ceiling
function around(dx, dy, dz, out) {
  const flat = Math.hypot(dx, dz), angle = Math.atan2(dz, dx);
  if (dy < 0 && EYE / -dy * flat <= FLOOR) { litAt(EYE / -dy * flat, angle, out); return; }
  // (the cove: a circle of radius COVE about (FLOOR, COVE))
  const b = flat * FLOOR + dy * (COVE - EYE), c = FLOOR * FLOOR + (COVE - EYE) ** 2 - COVE * COVE, t = b + Math.sqrt(Math.max(0, b * b - c));
  const r = flat * t, y = EYE + dy * t, up = EYE + dy * WALL / Math.max(flat, 1e-6);
  if (y < COVE && r > FLOOR) litAt(FLOOR_END + COVE * Math.atan2(r - FLOOR, COVE - y), angle, out);
  else if (up <= HEIGHT) litAt(COVE_END + up - COVE, angle, out);
  else {                                                 // the ceiling: black cloth
    for (let k = 0; k < 3; k++) out[k] = ceiling[k];
    for (let q = 0; q < N; q++) out[3 + q] = bounce[q] / bounced;
  }
}
const radiance = (d) => Array.from(look(...d, new Float64Array(CELL)).subarray(0, 3));
// What the renderer lights a surface facing n with, wherever it stands: all that is seen from the middle, by its slant.
function evenLight(n) {
  const side = Math.abs(n[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0], x = cross(side, n), l = Math.hypot(...x), u = x.map((v) => v / l), v = cross(n, u);
  const sum = [0, 0, 0], K = 400, out = new Float64Array(CELL);
  for (let k = 0; k < K; k++) {
    const s = (k + 0.5) / K, r = Math.sqrt(s), h = Math.sqrt(1 - s), a = k * 2.399963, c = r * Math.cos(a), q = r * Math.sin(a);
    look(u[0] * c + v[0] * q + n[0] * h, u[1] * c + v[1] * q + n[1] * h, u[2] * c + v[2] * q + n[2] * h, out);
    for (let i = 0; i < 3; i++) sum[i] += out[i] / K;
  }
  return sum;
}

// The room from its middle as the six faces of a cube, n x n, RGBA (nits, and alpha 2: a room, not a sky), and for every
// texel the panels' shares, so that any of them can be dimmed (relit). dirOf: the direction of (face, u, v), as the probe's
// shader has it (atmosphere.js cubeDir).
function dirOf(face, u, v) {
  const a = u * 2 - 1, b = 1 - v * 2;
  const d = [[1, b, -a], [-1, b, a], [a, 1, -b], [a, -1, b], [a, b, 1], [-a, b, -1]][face], l = Math.hypot(...d);
  return d.map((x) => x / l);
}
function roomCube(n) {
  const cell = new Float64Array(CELL), faces = [], shares = [];
  for (let face = 0; face < 6; face++) {
    const out = new Float32Array(n * n * 4), of = new Float32Array(n * n * N);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const [x, y, z] = dirOf(face, (i + 0.5) / n, (j + 0.5) / n), k = j * n + i;
      look(x, y, z, cell);
      for (let c = 0; c < 3; c++) out[k * 4 + c] = cell[c];
      out[k * 4 + 3] = 2;
      for (let q = 0; q < N; q++) of[k * N + q] = cell[3 + q];
    }
    faces.push(out); shares.push(of);
  }
  return { faces, shares };
}
// The same picture with panel q at the level w[q], written into out (six arrays like its faces).
function relit({ faces, shares }, w, out) {
  for (let f = 0; f < 6; f++) {
    const from = faces[f], of = shares[f], to = out[f];
    for (let k = 0, i = 0, s = 0; k < from.length; k += 4, s += N) {
      let level = 0;
      for (i = 0; i < N; i++) level += of[s + i] * w[i];
      to[k] = from[k] * level; to[k + 1] = from[k + 1] * level; to[k + 2] = from[k + 2] * level; to[k + 3] = 2;
    }
  }
  return out;
}

// The part of a polygon (vertices as arrays, place first) where side(v) >= 0
function cut(poly, side) {
  const out = [];
  poly.forEach((a, i) => {
    const b = poly[(i + 1) % poly.length], x = side(a), y = side(b);
    if (x >= 0) out.push(a);
    if (x >= 0 !== y >= 0) { const t = x / (x - y); out.push(a.map((v, k) => v + (b[k] - v) * t)); }
  });
  return out;
}
// What of a cove triangle is left round the gate: beside it on either hand, and over it
function roundGate(tri) {
  const { half, height } = GATE;
  if (tri.every((v) => v[2] > -FLOOR * 0.9) || tri.every((v) => v[0] >= half) || tri.every((v) => v[0] <= -half) || tri.every((v) => v[1] >= height)) return [tri];
  const mid = cut(cut(tri, (v) => half - v[0]), (v) => v[0] + half);
  return [cut(tri, (v) => v[0] - half), cut(tri, (v) => -half - v[0]), cut(mid, (v) => v[1] - height)].filter((p) => p.length > 2);
}
// The passage from the floor's edge to the light: its floor, cheeks and lintel follow the cove they are cut into.
function gateMeshes(o) {
  const { half, height, shutter, slats } = GATE, end = PANELS[DOOR].at[2] - 1, way = new MeshBuilder(512, 1024), blind = new MeshBuilder(slats * 4, slats * 6);
  const grey = (v) => [v, v, v], cell = new Float64Array(CELL);
  litAt(FLOOR - 0.1, -Math.PI / 2, cell);
  const e = evenLight([0, 1, 0]), floor = [0, 1, 2].map((k) => Math.sqrt(cell[k] / e[k]));
  const put = (mb, x, y, z, n, tint) => mb.vertex(o[0] + x, o[1] + y, o[2] + z, ...n, x, z, ...tint, SM.STUDIO / 255);
  const coveAt = (z, x) => { const r = Math.min(Math.hypot(x, z), WALL); return r <= FLOOR ? 0 : COVE - Math.sqrt(Math.max(0, COVE * COVE - (r - FLOOR) ** 2)); };
  const rim = FLOOR + Math.sqrt(COVE * COVE - (COVE - height) ** 2), K = 14;
  for (let i = 0; i < K; i++) {
    const x = [i, i + 1].map((k) => (k / K * 2 - 1) * half), up = [0, 1, 0], down = [0, -1, 0];
    const near = x.map((v) => -Math.sqrt(FLOOR * FLOOR - v * v) + 0.12),      // (under the floor's last ring, which ends a little short of it)
       over = x.map((v) => -Math.sqrt(rim * rim - v * v));
    way.quadN(put(way, x[0], -0.002, near[0], up, floor), put(way, x[1], -0.002, near[1], up, floor), put(way, x[1], -0.002, end, up, floor), put(way, x[0], -0.002, end, up, floor));
    way.quadN(put(way, x[0], height, over[0], down, grey(0.3)), put(way, x[1], height, over[1], down, grey(0.3)), put(way, x[1], height, end, down, grey(0.3)), put(way, x[0], height, end, down, grey(0.3)));
  }
  for (const s of [-1, 1]) {
    const from = -Math.sqrt(FLOOR * FLOOR - half * half), to = -Math.sqrt(rim * rim - half * half), n = [-s, 0, 0], t = grey(0.55);
    const zs = [...Array.from({ length: 25 }, (_, k) => from + (to - from) * k / 24), end];
    for (let k = 0; k + 1 < zs.length; k++) {
      const [a, b] = [zs[k], zs[k + 1]], [p, q] = [a, b].map((z) => Math.min(height, z === end ? height : coveAt(z, half)));
      way.quadN(put(way, s * half, 0, a, n, t), put(way, s * half, 0, b, n, t), put(way, s * half, q, b, n, t), put(way, s * half, p, a, n, t));
    }
  }
  // (from the top down, so that drawing fewer of them lifts the shutter; each slat leans out a little and catches the light)
  for (let k = 0; k < slats; k++) {
    const top = height * (1 - k / slats), low = height * (1 - (k + 1) / slats), lean = k % 4 / 3, n = [0, 0.5 - lean, Math.sqrt(1 - (0.5 - lean) ** 2)], t = grey(0.34 + 0.1 * lean);
    blind.quadN(put(blind, -half, top, shutter, n, t), put(blind, half, top, shutter, n, t), put(blind, half, low, shutter, n, t), put(blind, -half, low, shutter, n, t));
  }
  return { way, blind };
}

// The mesh with the floor's middle at o: { room, panels } as MeshBuilders for a StaticScene; with exit, the gate is open
// in the cove, and { way, blind, day } are its passage, its shutter and the light behind it.
function roomMeshes(o, exit = false) {
  const room = new MeshBuilder((ROWS + 1) * (SPOKES + 1) + 200, ROWS * SPOKES * 6 + 600), lamps = new MeshBuilder(64, 128);
  const g = lit(), slants = new Map();
  const even = Array.from({ length: ROWS + 1 }, (_, i) => {
    // (round the room the four sides' mean: the wall is evened out as well)
    const { nr, ny } = outline(i / ROWS * WALL_END), key = ny.toFixed(4);
    if (!slants.has(key)) slants.set(key, [[1, 0], [0, 1], [-1, 0], [0, -1]].map(([c, s]) => evenLight([nr * c, ny, nr * s])).reduce((a, b) => a.map((x, k) => x + b[k] / 4), [0, 0, 0]));
    return slants.get(key);
  });
  const ids = [];
  for (let i = 0; i <= ROWS; i++) {
    const p = outline(i / ROWS * WALL_END);
    for (let j = 0; j <= SPOKES; j++) {
      const a = j / SPOKES * 2 * Math.PI, c = Math.cos(a), s = Math.sin(a), q = (i * SPOKES + j % SPOKES) * CELL;
      const tint = [0, 1, 2].map((k) => Math.min(1, Math.sqrt(g[q + k] / even[i][k])));
      ids.push(room.vertex(o[0] + p.r * c, o[1] + p.y, o[2] + p.r * s, p.nr * c, p.ny, p.nr * s, p.r * c, p.r * s, ...tint, SM.STUDIO / 255));
    }
  }
  const w = SPOKES + 1;
  for (let i = 0; i < ROWS; i++) for (let j = 0; j < SPOKES; j++) {
    const a = ids[i * w + j], b = ids[i * w + j + 1], c = ids[(i + 1) * w + j + 1], d = ids[(i + 1) * w + j];
    if (!i) room.triN(a, c, d);
    else if (!exit || i / ROWS * WALL_END < FLOOR - 0.3 || Math.abs(((j + 0.5) / SPOKES - 0.75) * 2 * Math.PI) > 0.5) room.quadN(a, b, c, d);
    else for (const tri of [[a, b, c], [a, c, d]]) {
      const at = tri.map((v) => [...[0, 1, 2].map((k) => room.f32[v * 8 + k] - o[k]), ...[6, 7, 8].map((k) => room.i16[v * 16 + k] / 32767), room.f32[v * 8 + 5], room.f32[v * 8 + 6], ...[0, 1, 2].map((k) => room.u8[v * 32 + 28 + k] / 255)]);
      for (const poly of roundGate(at)) {
        const v = poly.map(([x, y, z, ...rest]) => room.vertex(o[0] + x, o[1] + y, o[2] + z, ...rest, SM.STUDIO / 255));
        for (let k = 2; k < v.length; k++) room.triN(v[0], v[k - 1], v[k]);
      }
    }
  }
  const top = room.vertex(o[0], o[1] + HEIGHT, o[2], 0, -1, 0, 0, 0, 0.02, 0.02, 0.02, SM.STUDIO / 255), rim = [];
  for (let j = 0; j <= SPOKES; j++) { const a = j / SPOKES * 2 * Math.PI; rim.push(room.vertex(o[0] + WALL * Math.cos(a), o[1] + HEIGHT, o[2] + WALL * Math.sin(a), 0, -1, 0, 0, 0, 0.02, 0.02, 0.02, SM.STUDIO / 255)); }
  for (let j = 0; j < SPOKES; j++) room.triN(top, rim[j], rim[j + 1]);
  const day = exit ? new MeshBuilder(8, 12) : null;
  panels.forEach((p, q) => {                             // (the second coordinate, 1 and up: which panel it is, and always lit)
    if (q === DOOR && !exit) return;
    const mb = q === DOOR ? day : lamps;
    const at = (a, b) => mb.vertex(...[0, 1, 2].map((k) => o[k] + p.at[k] + p.u[k] * a + p.v[k] * b), ...p.n, p.nits, 1 + q, ...p.colour, SM.LAMP / 255);
    mb.quadN(at(-1, -1), at(1, -1), at(1, 1), at(-1, 1));
  });
  return exit ? { room, panels: lamps, day, ...gateMeshes(o) } : { room, panels: lamps };
}

export { FLOOR, WALL, HEIGHT, PANELS, DOOR, GATE, lightAt, radiance, roomCube, relit, roomMeshes };
