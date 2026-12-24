// Close trackside detail. All positions are in the local pit / marshal post frame
// (a along the lap, l away from the track). Packed in short culled runs, like the stands.
import { SM } from '../../render/static.js';
import { hash, lin, pt } from '../geom.js';
import { TEAMS } from '../../game/teams.js';

const BLACK = [0.013, 0.016, 0.022], NAVY = [0.024, 0.036, 0.057], WHITE = [0.73, 0.75, 0.74];
const ORANGE = lin('#f55713'), STEEL = [0.33, 0.35, 0.39], SKIN = ['#c18462', '#865237', '#cb886e', '#965f45', '#643720'].map(lin);

// An upright sweep of elliptical sections (height, half width, half depth, centre along/across).
// Share ring vertices, with a smooth radial normal. Sleeves and boots use the same sweep as
// the jacket, and the silhouette works from either side of a corner.
function sweep(B, F, sides, sections, col, mat = SM.UNIFORM) {
  const M = B.mb;
  let prev = 0;
  for (let j = 0; j < sections.length; j++) {
    const [h, w, d, a = 0, l = 0] = sections[j];
    const lo = sections[j ? j - 1 : 0], hi = sections[Math.min(j + 1, sections.length - 1)];
    const base = M.vcount;
    for (let i = 0; i < sides; ++i) {
      const q = i * Math.PI * 2 / sides, x = Math.cos(q), z = Math.sin(q);
      const [px, py, pz] = pt(F, a + x * w, l + z * d, h);
      const nx = x * d, nz = z * w;
      const ny = -(nx * (x * (hi[1] - lo[1]) + (hi[3] || 0) - (lo[3] || 0)) +
                   nz * (z * (hi[2] - lo[2]) + (hi[4] || 0) - (lo[4] || 0))) / (hi[0] - lo[0]);
      const n = 1 / Math.hypot(nx, ny, nz);
      M.vertex(px, py, pz, (F.tx * nx + F.lx * nz) * n, ny * n, (F.tz * nx + F.lz * nz) * n,
        i / sides, h, ...col, mat / 255);
      if (j) {
        const k = (i + 1) % sides;
        M.tri(prev + i, base + i, base + k);
        M.tri(prev + i, base + k, prev + k);
      }
    }
    prev = base;
  }
  for (let i = 1; i < sides - 1; ++i) M.tri(prev, prev + i, prev + i + 1);
}

function official(B, F, a, l, height, yaw, seed, team, radio) {
  const [x, y, z] = pt(F, a, l, height), c = Math.cos(yaw), s = Math.sin(yaw);
  const scale = 0.94 + hash(seed * 2.73) * 0.1;
  const R = { x, y, z, tx: F.tx * c + F.lx * s, tz: F.tz * c + F.lz * s,
    lx: F.lx * c - F.tx * s, lz: F.lz * c - F.tz * s };
  const uniform = team ? lin(team.primary) : ORANGE, trim = team ? lin(team.accent) : WHITE;
  const skin = SKIN[Math.floor(hash(47 + seed) * SKIN.length)];
  const body = (n, rings, color) => {
    for (const p of rings) p[0] *= scale;
    sweep(B, R, n, rings, color);
  };
  const box = (a, b, l, r, lo, hi, color) => B.box(R, a, b, l, r, lo * scale, hi * scale, SM.UNIFORM, color, '');
  const lean = hash(seed - 17) * 0.085 + 0.009;
  // Fold at the knee, cargo trousers, boots, sleeve cuffs and the radio hand.
  for (const side of [-1, 1]) {
    const foot = side * (0.16 + 0.05 * hash(seed + 5)), step = side * (hash(seed) - 0.5) * 0.25;
    body(9, [[0.058, 0.073, 0.077, foot, step], [0.48, 0.10, 0.106, side * 0.134, step * 0.35 - 0.026],
      [0.94, 0.102, 0.13, side * 0.092]], team ? NAVY : uniform);
    body(9, [[0, 0.081, 0.168, foot, step - 0.06], [0.104, 0.072, 0.141, foot, step - 0.056]], BLACK);
    const shoulder = 0.218 * side, elbow = side * (radio ? 0.272 : 0.295);
    body(9, [[1.11, 0.07, 0.084, elbow, -0.053 - lean], [1.388, 0.084, 0.096, shoulder, -lean],
      [1.454, 0.048, 0.06, shoulder * 0.9, -lean]], uniform);
    const up = radio && side < 0, hand = side * (up ? 0.12 : 0.17), reach = up ? -0.124 - lean : -0.22;
    if (up) {
      body(9, [[1.12, 0.076, 0.075, elbow, -lean - 0.06], [1.55, 0.052, 0.06, hand, reach]], trim);
    } else {
      body(9, [[0.974, 0.055, 0.062, hand, reach], [1.163, 0.066, 0.086, elbow, -lean - 0.06]], uniform);
    }
    const wrist = up ? 1.55 : 0.926;
    body(7, [[wrist - 0.038, 0.046, 0.049, hand, reach], [wrist + 0.085, 0.045, 0.06, hand, reach]], team ? skin : BLACK);
  }
  body(12, [[0.884, 0.193, 0.154], [1.055, 0.171, 0.14, 0, -0.016],
    [1.374, 0.23, 0.144, 0, -lean], [1.465, 0.213, 0.115, 0, -lean], [1.51, 0.091, 0.086, 0, -lean]], uniform);
  body(12, [[1.105, 0.193, 0.152, 0, -lean * 0.44], [1.155, 0.2, 0.157, 0, -lean * 0.52]], trim);
  box(-0.119, -0.025, -lean - 0.155, -lean - 0.129, 1.313, 1.367, WHITE);
  // Collar, shadow under the cap, dark goggles, peaked cap and ear defenders.
  body(10, [[1.456, 0.086, 0.087, 0, -lean], [1.594, 0.067, 0.073, 0, -lean]], trim);
  body(12, [[1.524, 0.055, 0.068, 0, -lean - 0.072], [1.604, 0.094, 0.104, 0, -lean - 0.041],
    [1.716, 0.096, 0.111, 0, -lean - 0.037]], skin);
  body(12, [[1.676, 0.109, 0.128, 0, -lean - 0.036], [1.75, 0.103, 0.114, 0, -lean - 0.031],
    [1.793, 0.054, 0.061, 0, -lean - 0.023]], team ? uniform : WHITE);
  box(-0.087, 0.087, -lean - 0.21, -lean - 0.116, 1.677, 1.691, team ? trim : NAVY);
  box(-0.084, 0.084, -lean - 0.149, -lean - 0.107, 1.611, 1.654, BLACK);
  for (const ear of [-0.11, 0.11]) box(ear - 0.027, ear + 0.027, -lean - 0.068, -lean + 0.029, 1.56, 1.696, NAVY);
}

function marshalCrew(B, F, s) {
  const h = 0.35;
  official(B, F, -0.55, 0.57, h, -0.76, s, null, true);
  if (hash(s + 91) > 0.22) official(B, F, 0.56, 0.65, h, -0.13, s * 5, null, false);
}

// Three at a timing stand (pitwall.js), l metres into its frame on a deck h up; not every stool is taken.
function perchCrew(B, F, l, h, id, k) {
  for (const u of [-1.05, 0, 1.05]) if (u || hash(k) < 0.61) official(B, F, u, l, h, 0.18 * u + 0.25 * (hash(91 * k + u) - 0.5), 91 * k + u, TEAMS[id], u > 0);
}

// n tyres in their blankets, one on another: round shoulders, a shadow gap between two of them, a closed top, a strap
// round each.
function tyreStack(B, F, a, l, h0, n, color) {
  for (let i = 0; i < n; i++) {
    const h = h0 + i * 0.34, ring = (dh, r) => [h + dh, r, r, a, l];
    sweep(B, F, 12, [ring(0, 0.33), ring(0.03, 0.36), ring(0.285, 0.36), ring(0.318, 0.325), ring(0.322, 0.2)], BLACK);
    sweep(B, F, 12, [ring(0.135, 0.368), ring(0.185, 0.368)], i === 1 ? color : NAVY);
  }
}

// The open end of a working garage.
function garageCrew(B, F, a, bw, id, k) {
  const team = TEAMS[id], color = lin(team.primary);
  // A wheeled tool chest, brushed metal drawer pulls, tyre blankets and compound tape.
  const c = a + bw - 1.37;
  B.box(F, c - 0.62, c + 0.62, 26.84, 27.56, 0.12, 1.08, SM.PAINT, color);
  B.box(F, c - 0.65, c + 0.65, 26.81, 27.59, 1.08, 1.136, SM.GALV, STEEL, 'b');
  for (let j = 0; j < 4; j++) {
    const h = 0.29 + j * 0.2;
    B.box(F, c - 0.57, c + 0.57, 26.815, 26.845, h, h + 0.036, SM.UNIFORM, BLACK, 'bf');
  }
  for (const x of [c - 0.5, c + 0.5]) B.box(F, x - 0.064, x + 0.064, 26.92, 27.46, 0.03, 0.15, SM.RUBBER, BLACK);
  const sets = 1 + Math.floor(hash(k - 67.5) * 2);
  for (let n = 0; n < sets; n++) {
    const x = a + 1.01 + n * 0.83, l = 26.7 - n * 0.2;
    tyreStack(B, F, x, l, 0.04, n ? 2 : 4, color);
  }
  // the next sets along the bay's side wall
  for (const [i, n] of [4, 3, 4].entries()) tyreStack(B, F, a + 0.68, 29.6 + i * 0.95, 0.035, n, color);
  const watchers = Math.floor(0.61 + hash(9.8 * k) * 2.65);
  for (let i = 0; i < watchers; ++i) {
    official(B, F, a + 2.77 + i * 0.91, 26.65 + hash(k * 53 + i) * 1.8, 0.035, -1.1 + 1.88 * hash(46 * k + i),
      k * 37 + i, team, !i);
  }
}

export { marshalCrew, perchCrew, garageCrew };
