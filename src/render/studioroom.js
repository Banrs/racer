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
];

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const panels = PANELS.map((p) => {
  const n = cross(p.u, p.v), l = Math.hypot(...n);
  return { ...p, n: n.map((x) => x / l), area: 4 * l, uu: dot(p.u, p.u), vv: dot(p.v, p.v) };
});

// What a surface at p facing n gets straight from the panels: irradiance / pi, in nits a white surface would show.
const CUTS = 5;
function direct(p, n) {
  const out = [0, 0, 0];
  for (const k of panels) {
    let sum = 0;
    for (let i = 0; i < CUTS; i++) for (let j = 0; j < CUTS; j++) {
      const a = (i + 0.5) / CUTS * 2 - 1, b = (j + 0.5) / CUTS * 2 - 1;
      const d = [0, 1, 2].map((c) => k.at[c] + k.u[c] * a + k.v[c] * b - p[c]), r2 = Math.max(dot(d, d), 0.05), r = Math.sqrt(r2);
      sum += Math.max(0, dot(d, n) / r) * Math.max(0, -dot(d, k.n) / r) / r2;
    }
    const e = sum * k.area / (CUTS * CUTS) / Math.PI * k.nits;
    for (let c = 0; c < 3; c++) out[c] += e * k.colour[c];
  }
  return out;
}
const bounce = direct([0, 0, 0], [0, 1, 0]).map((x) => x * BOUNCE);
const lightAt = (p, n) => direct(p, n).map((x, c) => x + bounce[c]);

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
// The radiance of floor, cove and wall over (t, angle), on a grid that the mesh and the picture share.
const ROWS = 60, SPOKES = 96;
let grid = null;
function lit() {
  if (grid) return grid;
  grid = new Float32Array((ROWS + 1) * SPOKES * 3);
  for (let i = 0; i <= ROWS; i++) {
    const o = outline(i / ROWS * WALL_END);
    for (let j = 0; j < SPOKES; j++) {
      const a = j / SPOKES * 2 * Math.PI, c = Math.cos(a), s = Math.sin(a);
      const e = lightAt([o.r * c, o.y, o.r * s], [o.nr * c, o.ny, o.nr * s]);
      // (right by a panel the wall would burn out: it levels off)
      for (let k = 0; k < 3; k++) { const x = e[k] * o.paint * GREY[k]; grid[(i * SPOKES + j) * 3 + k] = x / Math.sqrt(1 + (x / KNEE) ** 2); }
    }
    for (let k = 0; k < 3; k++) {
      let mean = 0;
      for (let j = 0; j < SPOKES; j++) mean += grid[(i * SPOKES + j) * 3 + k] / SPOKES;
      for (let j = 0; j < SPOKES; j++) grid[(i * SPOKES + j) * 3 + k] += (mean - grid[(i * SPOKES + j) * 3 + k]) * o.round;
    }
  }
  return grid;
}
function litAt(t, angle) {
  const g = lit(), x = Math.min(ROWS - 1e-6, Math.max(0, t / WALL_END * ROWS)), y = (angle / (2 * Math.PI) % 1 + 1) % 1 * SPOKES;
  const i = Math.floor(x), j = Math.floor(y) % SPOKES, u = x - i, v = y - Math.floor(y), j1 = (j + 1) % SPOKES;
  return [0, 1, 2].map((k) => {
    const at = (a, b) => g[(a * SPOKES + b) * 3 + k];
    return (at(i, j) * (1 - v) + at(i, j1) * v) * (1 - u) + (at(i + 1, j) * (1 - v) + at(i + 1, j1) * v) * u;
  });
}

// What the renderer lights a surface facing n with, wherever it stands: all that is seen from the middle, by its slant.
function evenLight(n) {
  const side = Math.abs(n[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0], x = cross(side, n), l = Math.hypot(...x), u = x.map((v) => v / l), v = cross(n, u);
  const sum = [0, 0, 0], K = 400;
  for (let k = 0; k < K; k++) {
    const s = (k + 0.5) / K, r = Math.sqrt(s), h = Math.sqrt(1 - s), a = k * 2.399963, c = r * Math.cos(a), q = r * Math.sin(a);
    const L = radiance([0, 1, 2].map((i) => u[i] * c + v[i] * q + n[i] * h));
    for (let i = 0; i < 3; i++) sum[i] += L[i] / K;
  }
  return sum;
}
// What is seen from the middle of the room along the unit vector d (nits).
function radiance(d) {
  let best = Infinity, seen = null;
  for (const k of panels) {
    const facing = dot(d, k.n);
    if (facing >= 0) continue;                           // (from behind: the wall's side of it)
    const q = [k.at[0], k.at[1] - EYE, k.at[2]], t = dot(q, k.n) / facing;
    if (!(t > 0) || t >= best) continue;
    const h = d.map((x, c) => x * t - q[c]);
    if (Math.abs(dot(h, k.u)) <= k.uu && Math.abs(dot(h, k.v)) <= k.vv) { best = t; seen = k; }
  }
  if (seen) return seen.colour.map((c) => c * seen.nits);
  const flat = Math.hypot(d[0], d[2]), angle = Math.atan2(d[2], d[0]);
  if (d[1] < 0 && EYE / -d[1] * flat <= FLOOR) return litAt(EYE / -d[1] * flat, angle);
  // (the cove: a circle of radius COVE about (FLOOR, COVE))
  const b = flat * FLOOR + d[1] * (COVE - EYE), c = FLOOR * FLOOR + (COVE - EYE) ** 2 - COVE * COVE, t = b + Math.sqrt(Math.max(0, b * b - c));
  const r = flat * t, y = EYE + d[1] * t;
  if (y < COVE && r > FLOOR) return litAt(FLOOR_END + COVE * Math.atan2(r - FLOOR, COVE - y), angle);
  const up = EYE + d[1] * WALL / Math.max(flat, 1e-6);
  if (up <= HEIGHT) return litAt(COVE_END + up - COVE, angle);
  return bounce.map((x) => x * 0.1);                     // the ceiling: black cloth
}

// The room from its middle as the six faces of a cube, n x n, RGBA (nits, and
// alpha 2: a room, not a sky). dirOf: the direction of (face, u, v), as the
// probe's shader has it (atmosphere.js cubeDir).
function dirOf(face, u, v) {
  const a = u * 2 - 1, b = 1 - v * 2;
  const d = [[1, b, -a], [-1, b, a], [a, 1, -b], [a, -1, b], [a, b, 1], [-a, b, -1]][face], l = Math.hypot(...d);
  return d.map((x) => x / l);
}
function roomCube(n) {
  return Array.from({ length: 6 }, (_, face) => {
    const out = new Float32Array(n * n * 4);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) out.set([...radiance(dirOf(face, (i + 0.5) / n, (j + 0.5) / n)), 2], (j * n + i) * 4);
    return out;
  });
}

// The mesh with the floor's middle at o: { room, panels } as MeshBuilders for a StaticScene.
function roomMeshes(o) {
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
      const a = j / SPOKES * 2 * Math.PI, c = Math.cos(a), s = Math.sin(a), q = (i * SPOKES + j % SPOKES) * 3;
      const tint = [0, 1, 2].map((k) => Math.min(1, Math.sqrt(g[q + k] / even[i][k])));
      ids.push(room.vertex(o[0] + p.r * c, o[1] + p.y, o[2] + p.r * s, p.nr * c, p.ny, p.nr * s, p.r * c, p.r * s, ...tint, SM.STUDIO / 255));
    }
  }
  const w = SPOKES + 1;
  for (let i = 0; i < ROWS; i++) for (let j = 0; j < SPOKES; j++) {
    const a = ids[i * w + j], b = ids[i * w + j + 1], c = ids[(i + 1) * w + j + 1], d = ids[(i + 1) * w + j];
    if (i) room.quadN(a, b, c, d); else room.triN(a, c, d);
  }
  const top = room.vertex(o[0], o[1] + HEIGHT, o[2], 0, -1, 0, 0, 0, 0.02, 0.02, 0.02, SM.STUDIO / 255), rim = [];
  for (let j = 0; j <= SPOKES; j++) { const a = j / SPOKES * 2 * Math.PI; rim.push(room.vertex(o[0] + WALL * Math.cos(a), o[1] + HEIGHT, o[2] + WALL * Math.sin(a), 0, -1, 0, 0, 0, 0.02, 0.02, 0.02, SM.STUDIO / 255)); }
  for (let j = 0; j < SPOKES; j++) room.triN(top, rim[j], rim[j + 1]);
  for (const p of panels) {
    const at = (a, b) => lamps.vertex(...[0, 1, 2].map((k) => o[k] + p.at[k] + p.u[k] * a + p.v[k] * b), ...p.n, p.nits, 1, ...p.colour, SM.LAMP / 255);
    lamps.quadN(at(-1, -1), at(1, -1), at(1, 1), at(-1, 1));
  }
  return { room, panels: lamps };
}

export { FLOOR, WALL, HEIGHT, PANELS, lightAt, radiance, roomCube, roomMeshes };
