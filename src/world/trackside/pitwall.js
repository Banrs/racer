// The pit wall's command line: one canopy along the whole row of garages, in the language of the building across the
// lane (pitbuilding.js). A folded ribbon over the clear screens carries the teams' names toward the track; behind it a
// thin roof rises over the working lane, on slim leaning blades; under it every team has its console and screens.
//
// It is laid out from the wall's own cross-sections, at(a) → { front, back, y } or null: where the strip between the
// screens and the lane begins and ends (l, metres) and how high its deck lies, `a` metres along the garages.
import { SM } from '../../render/static.js';
import { UP, DOWN, lin, pt } from '../geom.js';
import { SIGNS } from './signs.js';
import { TEAMS } from '../../game/teams.js';
import { perchCrew } from './crew.js';
import { wingStyle, wrapSign } from './kit.js';

const GRAPHITE = [0.03, 0.033, 0.038], ALLOY = [0.42, 0.43, 0.45];
const STEP = 3.75;                                          // metres between the canopy's cross-sections

// The canopy's section over a strip `w` deep: [l from its front, h over the deck], from the ribbon's foot up its face,
// over the roof to its thin rear edge, and back underneath. k: 1, less toward an end, where the roof draws in.
const over = (w, k) => [[-0.02, 2.56], [-0.2, 2.98], [-0.14, 3.05], [w * 0.42, 3.0], [w * 0.42 + (w * 0.58 + 1.0) * k, 3.0 + 0.34 * k]];
const under = (w, k) => [[w * 0.42 + (w * 0.58 + 1.0) * k, 2.96 + 0.33 * k], [w * 0.42, 2.84], [0.1, 2.8], [0.06, 2.56], [-0.02, 2.56]];

// shell: always drawn, detail: near only, glass: see-through. o: { id: circuit, display: the ribbon's material, bays, bw,
// clear: [a, metres] kept free (a gantry's foot), flush(): called between lengths of the wall }.
function commandWall(F, at, a0, a1, B, o) {
  const style = wingStyle(o.id), n = [-F.lx, 0, -F.lz], lane = [F.lx, 0, F.lz];
  // cross-sections, the strip's edges smoothed over some 20 m: the canopy is one straight line where the wall is nearly so
  const raw = [];
  for (let a = a0; a <= a1 + 0.01; a += STEP) { const s = at(a); raw.push(s && s.back - s.front > 1.7 && !(o.clear && Math.abs(a - o.clear[0]) < o.clear[1]) ? { ...s, a } : null); }
  const runs = [];
  for (const s of raw) { if (!s) runs.push([]); else (runs.at(-1) || runs[runs.push([]) - 1]).push(s); }
  for (const run of runs) {
    if (run.length < 4) continue;
    const m = run.length, R = run.map((s, i) => {
      const near = run.slice(Math.max(0, i - 3), i + 4), avg = (k) => near.reduce((t, q) => t + q[k], 0) / near.length;
      const end = Math.min(i, m - 1 - i), k = Math.min(1, 0.3 + 0.35 * end);
      return { a: s.a, front: avg('front') + 0.36, w: Math.min(2.6, avg('back') - avg('front') - 0.5), y: avg('y'), k, deck: s };
    });
    // a point on the canopy's section of station i, its deck level read along the strip
    const P = (i, l, h) => { const q = R[i]; return pt({ ...F, y: q.y, gy: 0 }, q.a, q.front + l, h); };
    const face = (pts, i, mat, col, hint) => {
      // one strip of the section over the whole run: rows across, so that each long edge stays crisp
      B.shell.skin(R.map((q, j) => pts(q.w, q.k).slice(i, i + 2).map(([l, h]) => P(j, l, h))), mat, col, hint);
    };
    face(over, 0, SM.PAINT, GRAPHITE, n);
    face(over, 1, SM.PAINT, style.shell, [n[0], 1, n[2]]);
    face(over, 2, SM.WING, style.shell, UP);
    face(over, 3, SM.WING, style.shell, UP);
    face(under, 0, style.mat, style.soffit, DOWN);
    face(under, 1, style.mat, style.soffit, DOWN);
    face(under, 2, SM.PAINT, GRAPHITE, lane);
    face(under, 3, SM.PAINT, GRAPHITE, DOWN);
    // the rear edge, a hand's breadth of light metal, and the two ends
    B.shell.skin(R.map((q, j) => [over(q.w, q.k)[4], under(q.w, q.k)[0]].map(([l, h]) => P(j, l, h))), SM.PAINT, style.shell, lane);
    for (const [j, sg] of [[0, -1], [m - 1, 1]]) {
      const sec = [...over(R[j].w, R[j].k), ...under(R[j].w, R[j].k)].map(([l, h]) => P(j, l, h));
      for (let i = 1; i + 1 < sec.length; i++) B.shell.tri(sec[2], sec[i], sec[i + 1], SM.PAINT, style.shell, [F.tx * sg, 0, F.tz * sg]);
    }
    // the blades that carry it: from the back of the deck up and forward to the fold, leaning along the wall in pairs
    for (let j = 1; j + 1 < m; j += 2) {
      const q = R[j], w = q.w, foot = Math.max(q.deck.back - q.front - 0.42, w * 0.7), lean = (j >> 1) % 2 ? 0.7 : -0.7;
      const G = { ...F, y: q.y, gy: 0 }, X = (a, l, h) => pt(G, q.a + a, q.front + l, h);
      const low = [[-0.05, foot - 0.17], [0.05, foot - 0.17], [0.05, foot + 0.17], [-0.05, foot + 0.17]], top = [[-0.04, w * 0.42 - 0.32], [0.04, w * 0.42 - 0.32], [0.04, w * 0.42 + 0.3], [-0.04, w * 0.42 + 0.3]];
      for (let i = 0; i < 4; i++) {
        const [p, r] = [low[i], low[(i + 1) & 3]], [s, t] = [top[i], top[(i + 1) & 3]], h = [(p[0] + r[0]) / 2 / 0.05, (p[1] + r[1]) / 2 - foot];
        B.shell.quad(X(...p, 0.02), X(...r, 0.02), X(lean + t[0], t[1], 2.93), X(lean + s[0], s[1], 2.93), SM.PAINT, style.strut, [F.tx * h[0] + F.lx * h[1] * 6, 0, F.tz * h[0] + F.lz * h[1] * 6]);
      }
    }
    // a team to every second garage: its name on the ribbon, its console and screens in the middle of its length
    for (let k = 0; k + 1 < o.bays; k += 2) {
      const a = (k + 1) * o.bw + o.start, j = Math.round((a - R[0].a) / STEP);
      if (j < 1 || j > m - 2) continue;
      const q = R[j], id = (k >> 1) % TEAMS.length, G = { ...F, y: q.y, gy: 0 }, c = pt(G, q.a, q.front, 0), S = { ...G, x: c[0], z: c[2] };
      wrapSign(B.shell, (x, l, h) => pt(S, x, l, h), over(q.w, 1).slice(0, 2), 2.58, 2.96, 3.2, SIGNS.team(id), o.display, 1, n);
      console_(B.shell, B.detail, S, id, style);
      perchCrew(B.detail, S, Math.min(1.32, q.w - 0.42), 0.02, id, k);
      if (k % 8 === 6) o.flush();
    }
  }
}

// A console, 4.4 m of folded front under a slim worktop, team colour in its cheeks, with a run of screens on one rail:
// each a little turned toward the middle. Stools behind it (crew.js).
function console_(shell, detail, F, id, style) {
  const team = lin(TEAMS[id].primary).map((v) => 0.72 * v + 0.015), n = [-F.lx, 0, -F.lz], lane = [F.lx, 0, F.lz], W = 2.2;
  const skin = (sec, m, c, hint) => shell.skin([-W, W].map((u) => sec.map(([l, h]) => pt(F, u, l, h))), m, c, hint);
  skin([[0.22, 0], [0.12, 0.5], [0.16, 0.98]], SM.PAINT, style.shell, n);
  skin([[0.5, 0], [0.42, 0.9], [0.8, 1.0]], SM.PAINT, GRAPHITE, lane);
  shell.box(F, -W - 0.03, W + 0.03, 0.12, 0.84, 1.0, 1.04, SM.PAINT, GRAPHITE, '');
  for (const sg of [-1, 1]) shell.skin([[[0.22, 0], [0.12, 0.5], [0.16, 1.0]], [[0.62, 0], [0.62, 0.5], [0.82, 1.0]]].map((L) => L.map(([l, h]) => pt(F, sg * W, l, h))), SM.PAINT, team, [F.tx * sg, 0, F.tz * sg]);
  detail.box(F, -W + 0.2, W - 0.2, 0.3, 0.34, 1.52, 1.57, SM.PAINT, GRAPHITE, '');
  for (const u of [-1.3, 0, 1.3]) detail.box(F, u - 0.02, u + 0.02, 0.29, 0.35, 1.04, 1.9, SM.GALV, ALLOY, 'bt');
  for (const u of [-1.62, -0.54, 0.54, 1.62]) for (const h of [1.34, 1.78]) {
    const turn = 0.12 * u, X = (du, dl, dh) => pt(F, u + du, 0.37 + dl + Math.abs(u) * 0.06 - turn * du * 0.8, h + dh);
    const pane = (d, w, t, m, c, hint, uv) => detail.quad(X(-w, d, -t), X(w, d, -t), X(w, d, t), X(-w, d, t), m, c, hint, uv);
    pane(-0.025, 0.51, 0.2, SM.PAINT, GRAPHITE, n); pane(0.005, 0.51, 0.2, SM.PAINT, GRAPHITE, lane);
    pane(0.011, 0.495, 0.185, SM.SCREEN, [(id * 5 + Math.round(u * 3 + h * 7) + 9) / 255, Math.round(Math.abs(u) * 2 + h) % 4 / 255, 0], lane, [1, 1, 0, 0]);
  }
}

export { commandWall };
