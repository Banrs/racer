// Close trackside detail. All positions are in the local pit / marshal post frame
// (a along the lap, l away from the track). Packed in short culled runs, like the stands.
import { SM, GEAR } from '../../render/static.js';
import { hash, lin, pt } from '../geom.js';
import { TEAMS } from '../../game/teams.js';

const BLACK = [0.013, 0.016, 0.022], NAVY = [0.024, 0.036, 0.057], WHITE = [0.73, 0.75, 0.74];
const ORANGE = lin('#f55713'), STEEL = [0.33, 0.35, 0.39], SKIN = ['#c18462', '#865237', '#cb886e', '#965f45', '#643720'].map(lin);

// Keep the boxes and signs between the sweeps unchanged in the second index range.
function coarse(B) {
  const M = B.mb, a = B.coarse ??= [];
  for (let i = B.cursor ?? 0; i < M.icount; i++) a.push(M.idx[i]);
  return a;
}

// Halving the sides of the largest sweep (a 36 cm tyre) moves the rim by at most 4.8 cm.
// Use the shorter list once that fits inside a pixel. Both lists share the same animated vertices.
function crewLod(B, near) {
  return { near, distant: B.coarse && coarse(B), detail: 0.055 };
}

// An upright sweep of elliptical sections (height, half width, half depth, centre along/across).
// Share ring vertices, with a smooth radial normal. Sleeves and boots use the same sweep as
// the jacket, and the silhouette works from either side of a corner.
function sweep(B, F, sides, sections, col, part = -1) {
  const wrap = part < 0, mat = wrap ? SM.BLANKET : SM.UNIFORM, scale = wrap ? 1 : F.scale;
  const M = B.mb, far = coarse(B), count = Math.max(4, Math.ceil(sides / 2));
  // At most one vertex falls between two retained ones. It approaches their chord
  // before the switch (Hoppe, Progressive Meshes). Store its offset in 1/512 m.
  const chord = (Math.cos(2 * Math.PI / sides) - 1) * 512;
  let prev = 0;
  for (let j = 0; j < sections.length; j++) {
    const [h, w, d, a = 0, l = 0] = sections[j];
    const lo = sections[j ? j - 1 : 0], hi = sections[Math.min(j + 1, sections.length - 1)];
    const base = M.vcount;
    for (let i = 0; i < sides; ++i) {
      const q = i * Math.PI * 2 / sides, x = Math.cos(q), z = Math.sin(q);
      const [px, py, pz] = pt(F, a + x * w, l + z * d, h * scale);
      const nx = x * d, nz = z * w;
      const ny = -(nx * (x * (hi[1] - lo[1]) + (hi[3] || 0) - (lo[3] || 0)) +
                   nz * (z * (hi[2] - lo[2]) + (hi[4] || 0) - (lo[4] || 0))) / ((hi[0] - lo[0]) * scale);
      const n = 1 / Math.hypot(nx, ny, nz);
      const move = Math.round(Math.round(i * count / sides) * sides / count) === i ? 0 : chord;
      // Two six-bit chord displacements share UV with the facing and sub-metre
      // offsets from the neck or wheel axis. Reserve ±32 for rounding the facing.
      const dx = Math.max(-31, Math.min(31, Math.round(move * (F.tx * x * w + F.lx * z * d))));
      const dz = Math.max(-31, Math.min(31, Math.round(move * (F.tz * x * w + F.lz * z * d))));
      const u = wrap ? x * w : F.ax + px - F.neck[0], t = wrap ? z * d : F.az + pz - F.neck[2];
      const v = M.vertex(px, py, pz, (F.tx * nx + F.lx * nz) * n, ny * n, (F.tz * nx + F.lz * nz) * n,
        2 * dx + u, 2 * dz + t, ...col, mat / 255);
      M.i16[16 * v + 9] = Math.round(wrap ? (h - sections[0][0]) * 100000 : (part * 2 + h) * 2048);
      if (j) {
        const k = (i + 1) % sides;
        M.tri(prev + i, base + i, base + k);
        M.tri(prev + i, base + k, prev + k);
      }
    }
    if (j) for (let i = 0; i < count; i++) {
      const u = Math.round(i * sides / count), v = Math.round((i + 1) * sides / count) % sides;
      far.push(prev + u, base + u, base + v, prev + u, base + v, prev + v);
    }
    prev = base;
  }
  for (let i = 1; i < sides - 1; ++i) M.tri(prev, prev + i, prev + i + 1);
  for (let i = 1; i < count - 1; i++) far.push(prev, prev + Math.round(i * sides / count), prev + Math.round((i + 1) * sides / count));
  B.cursor = M.icount;
}

function official(B, F, a, l, height, yaw, seed, team, radio, blockers) {
  const [x, y, z] = pt(F, a, l, height), c = Math.cos(yaw), s = Math.sin(yaw);
  const scale = 0.94 + hash(seed * 2.73) * 0.1;
  const R = { x, y, z, tx: F.tx * c + F.lx * s, tz: F.tz * c + F.lz * s,
    lx: F.lx * c - F.tx * s, lz: F.lz * c - F.tz * s };
  const dye = hex => lin(hex).map(v => 0.56 * v + 0.008);
  const uniform = team ? dye(team.primary) : ORANGE, trim = team ? dye(team.accent) : WHITE;
  const pants = team ? (hash(seed + 7) < 0.74 ? NAVY : BLACK) : ORANGE;
  const skin = SKIN[Math.floor(hash(47 + seed) * SKIN.length)], gear = team && !radio;
  const lean = hash(seed - 17) * 0.085 + 0.009, jaw = -lean - 0.052;
  R.scale = scale; R.neck = pt(R, 0, jaw, 0);
  R.ax = Math.round(R.lx * 64) * 128; R.az = Math.round(R.lz * 64) * 128;
  const body = (n, rings, color, part = GEAR.TRIM) => sweep(B, R, n, rings, color, part);
  // Fold at the knee, cargo trousers, boots, sleeve cuffs and the radio hand.
  for (const side of [-1, 1]) {
    const foot = side * (0.119 + 0.087 * hash(seed + side)), step = side * (hash(seed) - 0.5) * 0.32;
    if (blockers) {
      for (const toe of [step, step - 0.13]) blockers.push([a + c * foot - s * toe, l + s * foot + c * toe, 0.088, 0.088]);
      blockers.push([a + c * foot - s * step, l + s * foot + c * step, 0.106, 0.23]);
    }
    const knee = (foot + side * 0.1) * 0.5, bend = step * 0.37 - 0.042;
    body(7, [[0.079, 0.071, 0.078, foot, step], [0.21, 0.083, 0.09, foot, step],
      [0.48, 0.084, 0.094, knee, bend], [0.53, 0.079, 0.09, knee, bend],
      [0.73, 0.103, 0.125, side * 0.105], [0.932, 0.101, 0.124, side * 0.092]], pants, GEAR.PANTS);
    body(7, [[0, 0.076, 0.163, foot, step - 0.065], [0.063, 0.079, 0.161, foot, step - 0.065],
      [0.125, 0.062, 0.094, foot, step]], BLACK);
    const up = radio && side < 0, hip = !up && hash(seed + side) < 0.42;
    const shoulder = 0.19 * side, elbow = side * (hip ? 0.329 : up ? 0.278 : 0.238);
    const back = (hip ? 0.068 : up ? -0.19 : 0.027) - lean;
    const hand = side * (up ? 0.126 : hip ? 0.195 : 0.243), reach = up ? -lean - 0.074 : hip ? -0.049 : -0.096;
    const wrist = up ? 1.515 : hip ? 1.024 : 0.832;
    // Sleeves run continuously over a downturned elbow. The raised arm
    // doubles back, meeting the radio at the side of the helmet.
    const sleeve = [[1.298, 0.071, 0.08, shoulder * 1.09, -lean],
      [1.414, 0.077, 0.086, shoulder, -lean], [1.457, 0.042, 0.061, shoulder * 0.88, -lean]];
    const cuff = [wrist, 0.044, 0.052, hand, reach];
    if (up) {
      body(7, [[1.111, 0.028, 0.034, elbow, back], [1.168, 0.074, 0.098, elbow, back], ...sleeve], uniform, GEAR.SLEEVE);
      body(7, [[1.151, 0.063, 0.091, elbow, back], [1.29, 0.064, 0.062, side * 0.212, back + 0.014], cuff], uniform, GEAR.RADIO);
    } else {
      body(7, [cuff, [1.09, 0.065, 0.075, elbow, back - 0.019], [1.158, 0.067, 0.076, elbow, back], ...sleeve], uniform, GEAR.SLEEVE);
    }
    body(6, [[wrist - 0.025, 0.05, 0.058, hand, reach], [wrist + 0.027, 0.05, 0.056, hand, reach]], trim, up ? GEAR.RADIO : GEAR.TRIM);
    const palm = wrist + (up ? 0.077 : -0.06);
    body(6, [[palm - 0.057, 0.028, 0.036, hand, reach - 0.017], [palm, 0.041, 0.056, hand, reach],
      [palm + 0.059, 0.027, 0.037, hand, reach]], BLACK, up ? GEAR.RADIO : GEAR.TRIM);
  }
  blockers?.push([a, l, 0.221, 1.14 * scale]);
  body(10, [[0.888, 0.188, 0.146], [1.01, 0.162, 0.126, 0, -0.016],
    [1.102, 0.187, 0.148, 0, -lean * 0.45], [1.15, 0.18, 0.136, 0, -lean * 0.55],
    [1.36, 0.222, 0.146, 0, -lean], [1.45, 0.209, 0.111, 0, -lean], [1.504, 0.091, 0.086, 0, -lean]], uniform, GEAR.JACKET);
  body(10, [[0.938, 0.19, 0.149], [0.981, 0.188, 0.142, 0, -0.012]], BLACK);
  body(10, [[1.097, 0.189, 0.15, 0, -lean * 0.45], [1.128, 0.19, 0.15, 0, -lean * 0.52]], trim);
  body(8, [[1.462, 0.094, 0.091, 0, -lean], [1.55, 0.069, 0.077, 0, -lean]], NAVY);
  if (gear) {
    body(12, [[1.498, 0.079, 0.089, 0, jaw], [1.535, 0.112, 0.148, 0, jaw - 0.018],
      [1.615, 0.13, 0.15, 0, jaw], [1.704, 0.122, 0.137, 0, jaw], [1.774, 0.086, 0.091, 0, jaw + 0.016],
      [1.792, 0.04, 0.056, 0, jaw + 0.01]], hash(seed) > 0.34 ? uniform : WHITE, GEAR.SHELL);
  } else {
    body(10, [[1.519, 0.041, 0.046, 0, jaw - 0.047], [1.552, 0.068, 0.086, 0, jaw - 0.018],
      [1.607, 0.088, 0.11, 0, jaw], [1.706, 0.09, 0.107, 0, jaw]], skin, GEAR.SKIN);
    body(6, [[1.586, 0.017, 0.017, 0, jaw - 0.11], [1.62, 0.009, 0.01, 0, jaw - 0.107]], skin);
    body(10, [[1.668, 0.104, 0.124, 0, jaw], [1.734, 0.095, 0.112, 0, jaw],
      [1.77, 0.064, 0.078, 0, jaw]], team ? uniform : WHITE, GEAR.CAP);
    body(8, [[1.667, 0.097, 0.074, 0, jaw - 0.116], [1.684, 0.091, 0.073, 0, jaw - 0.11]], team ? trim : NAVY);
    for (const ear of [-0.101, 0.101]) body(6, [[1.565, 0.021, 0.04, ear, jaw], [1.63, 0.035, 0.06, ear, jaw],
      [1.689, 0.025, 0.04, ear, jaw]], BLACK);
  }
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
function tyreStack(B, F, a, l, n, color, blockers) {
  blockers.push([a, l, 0.36, 0.36], [a, l, 0.36, n * 0.34 - 0.16]);
  for (let i = 0; i < n; i++) {
    const h = 0.035 + i * 0.34, ring = (dh, r) => [h + dh, r, r, a, l];
    sweep(B, F, 12, [ring(0, 0.33), ring(0.03, 0.36), ring(0.285, 0.36), ring(0.318, 0.325), ring(0.322, 0.2)],
      i === 1 ? color : NAVY);
  }
}

// The open end of a working garage.
function garageCrew(B, F, a, bw, id, k, blockers) {
  const team = TEAMS[id], color = lin(team.primary);
  // A wheeled tool chest, brushed metal drawer pulls, tyre blankets and compound tape.
  const c = a + bw - 1.37;
  blockers.push([c, 27.2, 0.36, 0.39, 0.33], [c, 27.2, 0.36, 1.03, 0.33]);
  B.box(F, c - 0.62, c + 0.62, 26.84, 27.56, 0.12, 1.08, SM.PAINT, color);
  B.box(F, c - 0.65, c + 0.65, 26.81, 27.59, 1.08, 1.136, SM.GALV, STEEL, 'b');
  for (let j = 0; j < 4; j++) {
    const h = 0.29 + j * 0.2;
    B.box(F, c - 0.57, c + 0.57, 26.815, 26.845, h, h + 0.036, SM.PAINT, BLACK, 'bf');
  }
  for (const x of [c - 0.5, c + 0.5]) B.box(F, x - 0.064, x + 0.064, 26.92, 27.46, 0.03, 0.15, SM.RUBBER, BLACK);
  const sets = 1 + Math.floor(hash(k - 67.5) * 2);
  for (let n = 0; n < sets; n++) {
    const x = a + 1.01 + n * 0.83, l = 26.7 - n * 0.2;
    tyreStack(B, F, x, l, n ? 2 : 4, color, blockers);
  }
  // the next sets along the bay's side wall
  for (const [i, n] of [4, 3, 4].entries()) tyreStack(B, F, a + 0.68, 29.6 + i * 0.95, n, color, blockers);
  const watchers = Math.floor(0.61 + hash(9.8 * k) * 2.65);
  for (let i = 0; i < watchers; ++i) {
    official(B, F, a + 2.77 + i * 0.91, 26.65 + hash(k * 53 + i) * 1.8, 0.035, -1.1 + 1.88 * hash(46 * k + i),
      k * 37 + i, team, !i, blockers);
  }
}

export { crewLod, marshalCrew, perchCrew, garageCrew };
