// The large opening behind the front wheel: the painted lip round it and the dark roof behind the lip (003, 004, 006, 011).
// Car frame [s aft, w right, h up] in metres.
import { emitLattice, lerp, pchipPts, sstep, sstep5, vAdd, vCross, vDot, vLerp, vNorm, vScale, vSub } from './cad.js';
import { panelEdge, panelSurface } from './body.js';
import { thinned } from './carbonDetails.js';
import { heading } from './rearShapes.js';
import { ZONE } from '../../carslot.js';

// ---- Lip ----------------------------------------------------------------------------------------------

// Shares of the way round the lip: it rolls through half a turn up to ROUND and runs on straight inside.
const TURN = [0, .10, .20, .32, .43, .54, .65, .82, 1], ROUND = .65;

// Edge of the paint on the front leg and the arch above, with the directions of its lip.
function mouthEdge() {
  const edge = thinned([...panelEdge('fenderF', 'mouthFront'), ...panelEdge('hook', 'mouthTop').slice(1)], 6e-5);
  return edge.map(({ p, n }, i) => {
    const out = vNorm(vCross(n, heading(edge[i - 1]?.p, p, edge[i + 1]?.p)));
    return { p, axes: [vCross(out, n), n, out] };
  });
}

// The painted panel's own section at the door, in the axes of the last point of the edge.
function doorSection({ p: end, axes }) {
  const line = panelEdge('mouth', 'mouthEnd'), panel = panelSurface('mouth'), local = v => axes.map(axis => vDot(v, axis));
  return TURN.map(t => {
    const { p, n } = panel.frame(line[0].u, lerp(line[0].v, line.at(-1).v, t));
    return { p: local(vSub(p, end)), n: local(n) };
  });
}

// The paint rolls round a small radius and goes on for a few millimetres inside. At the door it takes on the panel's section.
const lip = (() => {
  const edge = mouthEdge(), door = doorSection(edge.at(-1));
  return edge.map(({ p, axes: [along, n, out] }) => {
    const world = ([a, b, c]) => vAdd(vScale(along, a), vAdd(vScale(n, b), vScale(out, c)));
    const toDoor = sstep(-.90, -.79, p[0]), high = sstep(.30, .41, p[2]), r = lerp(.0022, .0030, high), deep = lerp(.003, .011, high);
    return TURN.map((t, j) => {
      const a = Math.PI * Math.min(1, t / ROUND), roll = [0, r * (Math.cos(a) - 1), r * Math.sin(a) - deep * Math.max(0, t - ROUND) / .35];
      return { p: vAdd(p, world(vLerp(roll, door[j].p, toDoor))), n: vNorm(world(vLerp([0, Math.cos(a), Math.sin(a)], door[j].n, toDoor))) };
    });
  });
})();

// ---- Roof ---------------------------------------------------------------------------------------------

// Roof of the opening: from the lip inboard over the suspension. It leaves the lip along the paint's own slope and runs aft into the
// edge of the door jamb. Its free front border hangs lowest beside the tyre and rises again over the front edge of the vane (006),
// where it runs close behind the wall of the wheel recess. `forward` is its way ahead of the lip by the fraction of the way inboard.
const forward = pchipPts([[0, 0], [.42, .070], [.66, .155], [.80, .220], [.87, .259], [.925, .279], [.96, .274], [1, .247]]);
const roofRows = (() => {
  const ARCH = .563, INNER_H = .612; // the lip is the arch's above this height; height of the free border's inner end
  const edge = [...lip.filter(row => row[0].p[2] > ARCH).map(row => row.at(-1)), ...panelEdge('mouth', 'podLip').slice(1)];
  const jamb = thinned(panelEdge('jamb', 'linerEnd'), .0003), outer = jamb[0].p, inner = jamb.at(-1).p, front = edge[0].p[0];
  const rows = edge.slice(0, -1).map(({ p, n }) => {
    const x = (p[0] - front) / (outer[0] - front), ahead = (1 - x) ** 2, end = [p[0], lerp(.585, .668, x), INNER_H];
    const across = vSub(end, p), slope = vScale(n, -vDot(across, n));
    return jamb.map((q, j) => {
      if (!j) return { p, n };
      const t = (q.p[1] - outer[1]) / (inner[1] - outer[1]), free = vAdd(vLerp(p, end, t), vScale(slope, t * (1 - t) ** 6));
      free[0] -= ahead * forward.eval(t);
      free[2] -= .006 * ahead * Math.sin(Math.PI * t);
      // The jamb's section, slid forward in its own tangent plane.
      const back = p[0] - outer[0], side = (p[1] - outer[1]) * (1 - sstep5(0, .88, t));
      const slid = vAdd(q.p, [back, side, -(back * q.n[0] + side * q.n[1]) / q.n[2]]);
      return vLerp(free, slid, sstep5(.78, 1, x));
    });
  });
  return [...rows, jamb];
})();

const roofFaces = roofRows.slice(1).flatMap((row, i) => row.slice(1).flatMap((_, j) => {
  const [a, b, c, d] = [roofRows[i][j], roofRows[i][j + 1], row[j + 1], row[j]].map(q => q.p ?? q);
  return [[a, b, c], [a, c, d]];
}));

// Height and downward normal of the roof over a place in plan. The jamb carries it on aft at the same height.
function roofAt(s, w) {
  const x = Math.min(s, roofRows.at(-1)[0].p[0] - 1e-4);
  for (const [a, b, c] of roofFaces) {
    const n = vCross(vSub(b, a), vSub(c, a));
    const inside = (p, q) => ((q[0] - p[0]) * (w - p[1]) - (q[1] - p[1]) * (x - p[0])) / n[2] >= -1e-6;
    if (inside(a, b) && inside(b, c) && inside(c, a)) {
      return { h: a[2] - ((x - a[0]) * n[0] + (w - a[1]) * n[1]) / n[2], n: vNorm(vScale(n, -Math.sign(n[2]))) };
    }
  }
  throw new Error(`no roof over s ${s}, w ${w}`);
}

function addMouth(mesh) {
  emitLattice(mesh, lip, { zone: ZONE.PAINT });
  emitLattice(mesh, roofRows, { zone: ZONE.CARBON, ao: .85 });
}

export { addMouth, lip, roofAt };
