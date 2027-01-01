// The driver's figure as world/people/assets.js loads it: the near and far lists of figure.js, and a distant one.
import { MeshoptSimplifier } from 'meshoptimizer/simplifier';
import { octahedral, writeLevel, writeWalk } from './meshcode.mjs';
import { readDriverBody } from './driverbody.mjs';
import { BUILD_RANGE, COLUMNS, PATTERN_RANGE, PZONE, SEAT_RANGE } from '../../src/world/people/assets.js';
import { buildFigure } from '../../src/world/people/figure.js';

await MeshoptSimplifier.ready;

// Keep belts first and every small fitting. Score collapses on both shapes of the cloth so
// folds and joints remain visible as the figure climbs into the car.
const DISTANT = new Map([[PZONE.SUIT, 1900], [PZONE.GLOVE, 640], [PZONE.BALACLAVA, 160], [PZONE.SHELL, 1100]]);
function distantFigure(M) {
  const { indices, belts } = M.far, out = Array.from(indices.subarray(0, belts));
  const groups = new Map([...DISTANT.keys()].map(z => [z, []]));
  for (let t = belts; t < indices.length; t += 3) {
    const v = indices[t];
    (groups.get(M.zones[v]) ?? out).push(v, indices[t + 1], indices[t + 2]);
  }
  const pose = new Float32Array(M.count * 9);
  for (let i = 0; i < M.count; i++) for (let k = 0; k < 3; k++) {
    const j = 3 * i + k;
    pose[i * 9 + k] = M.normals[j]; pose[i * 9 + k + 3] = M.seat[j]; pose[i * 9 + k + 6] = M.seatNormals[j];
  }
  for (const [zone, list] of groups) {
    const [level] = MeshoptSimplifier.simplifyWithAttributes(Uint32Array.from(list), M.positions, 3, pose, 9,
      [0.15, 0.15, 0.15, 0.7, 0.7, 0.7, 0.15, 0.15, 0.15], null, DISTANT.get(zone) * 3, 1,
      ['Sparse', 'Permissive', 'PreserveFolds']);
    for (const i of level) out.push(i);
  }
  return { indices: Uint32Array.from(out), belts };
}

// Its description and streams. The vertices lie on a grid of 1/32 mm; the other channels are COLUMNS, in its order.
function bakeDriver() {
  const M = buildFigure(readDriverBody()), { near, far, zones } = M, distant = distantFigure(M), step = 2 ** -15;
  const base = [0, 1, 2].map((k) => Math.floor(M.positions.reduce((m, v, i) => (i % 3 === k ? Math.min(m, v) : m), 0) / step) * step);
  const snorm = (list, range) => (i, k) => Math.max(-1, Math.min(1, list[i * 3 + k] / range)) * 32767;
  const NORMAL = COLUMNS[3][3], normal = (N, i, k) => octahedral(N[i * 3], N[i * 3 + 1], N[i * 3 + 2], 32767 / NORMAL)[k] * NORMAL;
  const values = [
    snorm(M.build, BUILD_RANGE), (i) => M.side[i] / 127 * 32767, snorm(M.seat, SEAT_RANGE), (i, k) => normal(M.normals, i, k), (i, k) => normal(M.seatNormals, i, k) - normal(M.normals, i, k),
    snorm(M.pattern, PATTERN_RANGE), (i, k) => M.joints[i * 4 + k], (i, k) => M.weights[i * 4 + k], (i) => zones[i], (i, k) => (k ? M.seatHollow : M.hollow)[i] * 255, (i, k) => M.flex[i * 4 + k],
  ];
  const channel = (value, k, scale) => Int32Array.from(zones, (_, i) => Math.round(value(i, k) / scale));
  const channels = [0, 1, 2].map((k) => Int32Array.from(zones, (_, i) => Math.round((M.positions[i * 3 + k] - base[k]) / step)));
  COLUMNS.forEach(([, , count, scale], c) => { for (let k = 0; k < count; k++) channels.push(channel(values[c], k, scale)); });
  // (a few vertices are the far mesh's alone: its triangles there follow the near ones in the walk)
  const own = new Set(near.indices), more = [];
  for (let t = 0; t < far.indices.length; t += 3) { const tri = far.indices.subarray(t, t + 3); if (tri.some((v) => !own.has(v))) more.push(...tri); }
  const walked = writeWalk(Uint32Array.from([...near.indices, ...more]), zones, channels, { runs: [near.belts, near.own, near.indices.length, Infinity] });
  const [a, b] = [far, distant].map(({ indices, belts }) => writeLevel(indices, zones, walked.id, [belts, indices.length]));
  return {
    head: { ...walked.head, base, step, near: near.indices.length, own: near.own, belts: near.belts, far: { ...a.head, belts: far.belts }, distant: { ...b.head, belts: distant.belts } },
    streams: [...walked.streams, ...a.streams, ...b.streams],
  };
}

export { bakeDriver, distantFigure };
