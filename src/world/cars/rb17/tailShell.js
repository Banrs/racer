// The inside of the tail: a skin behind the painted hems, the carbon tray that carries the painted corner on to the
// diffuser, and the fold at the end of the carbon deck. Car frame [s aft, w right, h up].
import { ZONE } from '../../carslot.js';
import { panelEdges, panelSurface } from './body.js';
import { clamp, columns, emitLattice, emitRows, lerp, linspace, pchipPts, sstep, sstep5, vAdd, vCross, vLen, vLerp, vNorm, vScale, vSub } from './cad.js';
import { creaseEdge } from './ductShape.js';
import { deckCourses, ghEvalAtSW } from './greenhouse.js';
import { GH_S1, greenhouseEdge } from './package.js';
import { border, sheet, spaced } from './rearShapes.js';

const clam = panelSurface('clam'), fender = panelSurface('fenderR');
const onFender = ([u, v]) => fender.frame(u, v).p;

// Points [u, v] along the edges of one name on a panel, behind station `from`, in order of v.
const edge = (name, key, from) => panelEdges(name, key).flat().filter(({ p }) => p[0] > from).sort((a, b) => a.v - b.v)
  .filter(({ v }, i, all) => !i || v - all[i - 1].v > 1e-6).map(({ u, v }) => [u, v]);
const HEM = 'tailHem', JOINT = 'clam-fenderR', ARCH = 'rearArch', ROOT = 'trayFlange';
const FOLD = .0018; // radius of the hem

// ---- Tray -------------------------------------------------------------------------------------------------------------
// The middle of the painted hem's fold under the corner, as a line by width, and its inner end, where the tray takes over.
const lowerHem = (() => {
  const points = edge('fenderR', HEM, 2.09).map(onFender).filter(p => p[2] < .412).sort((a, b) => a[1] - b[1]);
  const [s, h] = [0, 2].map(k => pchipPts(points.map(p => [p[1], p[k]])));
  return { at: w => [s.eval(w), w, h.eval(w) + FOLD], end: points[0] };
})();
// The paint ends on the tray in one straight cut, further out towards the front (007, 008, 009): its width at station s.
const cut = s => lowerHem.end[1] + .07 * (lowerHem.end[0] - s);

// Trailing edge and crest of the front roll from the corner inwards, in mm, solved from 006, 007, 008 and 009. The trailing edge
// turns down before it meets the diffuser's outer skin; the last row lies inside that skin.
const TRAY = [
  [2118.3, 668, 348.6, 2014, 664, 359.7], [2118.7, 650, 344.8, 2016.5, 648, 356.5], [2120.6, 632, 341.4, 2018, 626, 352.2], [2122.8, 620, 337.7, 2019, 610, 349.0],
  [2124.2, 613, 333.0, 2019.5, 598, 346.6], [2125.3, 608, 327.0, 2020, 586, 344.2], [2126.0, 604, 319.0, 2020.5, 572, 341.5],
].map(row => row.map(x => x / 1000));
const RISE = .0070, RUN = .120, ROLL = .009; // from the hem forward it climbs by RISE over RUN, then rolls down
const climb = x => x * (2 - x);              // share of the climb at the share x of the run: the crest is level (007)
const HALF = .0009, TUCK = .003;             // half its thickness, and how far it reaches in under the paint

// Net of the tray's middle surface, from the corner inwards and from the trailing edge forward. The trailing edge goes on from the
// middle of the painted hem's fold.
const trayNet = (() => {
  const corner = lowerHem.at(lowerHem.end[1]), inner = TRAY[0], wide = cut(corner[0] - RUN), lean = lowerHem.at(wide)[2] - corner[2];
  // Straight part from the corner to the table's first row, as [w of the trailing edge, w of the crest, shift of the crest aft, rise].
  const outer = [[corner[1] + TUCK, wide + TUCK, 0, RISE + lean], [.870, .877, .003, .0092], [.800, .806, .012, .0105], [.717, .720, .019, .0115]].map(([w, front, back, rise]) => {
    const [s, , h] = vLerp(corner, inner, (corner[1] - w) / (corner[1] - inner[1]));
    return [s, w, h, corner[0] - RUN + back, front, h + rise];
  });
  return [...outer, ...TRAY].map(row => {
    const from = row.slice(0, 3), to = row.slice(3), ahead = vNorm(vSub(to, from));
    const flat = [0, .2, .4, .6, .8, 1].map(t => [...vLerp(from, to, t).slice(0, 2), lerp(from[2], to[2], climb(t))]);
    return [...flat, ...[.4, .8, 1.15, 1.45].map(a => vAdd(to, [ahead[0] * ROLL * Math.sin(a), ahead[1] * ROLL * Math.sin(a), -ROLL * (1 - Math.cos(a))]))];
  });
})();

function addTray(mesh) {
  const last = trayNet.length - 1;
  sheet(mesh, trayNet, { half: HALF, open: (i, j, k, l) => j === l || i + k > 0 && i + k < 2 * last });
}

// Height of the tray's middle at (s, w) between its first two rows; ahead of its roll, that of the roll's end.
function trayHeight(s, w) {
  const [a, b] = trayNet.slice(0, 2).map(row => {
    const x = Math.max(s, row.at(-1)[0]), k = Math.max(1, row.findIndex(p => p[0] <= x)), [p, q] = [row[k - 1], row[k]];
    return vLerp(p, q, (p[0] - x) / (p[0] - q[0]));
  });
  return lerp(a[2], b[2], (a[1] - w) / (a[1] - b[1]));
}

// The painted flange under the corner reaches further in than the cut. Carbon covers it from below, from the cut to its root, and
// closes the space up to the tray at the root and along the trailing edge.
function addTrayFoot(mesh) {
  const under = .0005, tail = lowerHem.end[0] + HALF, inward = [0, -1, 0], aft = vNorm([.4, 0, -1]); // the trailing edge is shaded like the underside
  const roots = edge('fenderR', ROOT, 1.9).sort((a, b) => onFender(a)[0] - onFender(b)[0]);
  const [front, ...rest] = roots.filter((_, i, all) => i % 2 === 0 || i === all.length - 1).map(([u, v]) => {
    const outer = border(x => onFender([u, x])[1] < cut(onFender([u, x])[0]), v, v - .03), [s, w, h] = onFender([u, v]), root = w - .0022; // round the flange's own roll
    const below = [0, .5, 1].map(t => { const { p, n } = fender.frame(u, lerp(v, outer, t)); return { p: vAdd(p, vScale(n, under)), n }; });
    return [{ p: [s, root, trayHeight(s, root)], n: inward }, { p: [s, root, h], n: inward }, { p: [s, root, h - under], n: below[0].n }, ...below];
  });
  const rows = [front.map(({ p, n }) => ({ p: vSub(p, [.0025, 0, 0]), n })), front, ...rest]; // and round the flange's front corner
  emitLattice(mesh, rows, { zone: ZONE.CARBON });
  emitLattice(mesh, rows.at(-1).slice(2).map(({ p, n }) => [{ p, n }, { p: [tail, p[1], p[2]], n: aft }, { p: [tail, p[1], trayHeight(tail, p[1])], n: aft }]), { zone: ZONE.CARBON });
}

// Ahead of the tray's roll the flange turns up into the arch. Carbon goes on over that edge and down round its front. It starts at
// NOSE, in the middle of the roll; `ROUND_EDGE` holds the points round the edge as [ahead, up, normal].
const NOSE = trayNet[0][7][0], ROUND_EDGE = [[.0045, .0095, [-.2, 0, 1]], [.0056, .0060, [-1, 0, 0]], [.0040, .0010, [-1, 0, -.4]], [0, -.0006, [0, 0, -1]]];
const archFoot = (() => {
  const points = edge('fenderR', ARCH, 1.9).map(onFender).filter(p => p[2] < .42).sort((a, b) => a[1] - b[1]);
  const [s, h] = [0, 2].map(k => pchipPts(points.map(p => [p[1], p[k]])));
  return { points, at: w => [s.eval(w), w, h.eval(w)] };
})();
function addTrayNose(mesh) {
  const end = cut(archFoot.at(lowerHem.end[1])[0]);
  const rows = [...archFoot.points.filter(p => p[1] < end - .001 && p[0] < NOSE), archFoot.at(end)].map(([s, w, h]) => [
    { p: [NOSE, w, trayHeight(NOSE, w) + HALF], n: vNorm([-.2, 0, 1]) },
    ...ROUND_EDGE.map(([ahead, up, n]) => ({ p: [s - ahead, w, h + up], n: vNorm(n) })),
  ]);
  const inner = rows[0].map(q => q.p);
  emitLattice(mesh, rows, { zone: ZONE.CARBON });
  mesh.mirrored(() => mesh.fan(vLerp(inner[0], inner[3], .5), [...inner, [NOSE, ...inner[4].slice(1)]], [0, -1, 0], ZONE.CARBON, .9));
}

// Height of the carbon's upper side beside the paint, from the trailing edge over the crest and down the nose.
function carbonTop(s, w) {
  if (s >= NOSE) return trayHeight(s, w) + HALF;
  const [s0, , h0] = archFoot.at(w), nose = [[NOSE, trayHeight(NOSE, w) + HALF], ...ROUND_EDGE.slice(0, 3).map(([ahead, up]) => [s0 - ahead, h0 + up])];
  const k = Math.max(1, nose.findIndex(p => p[0] <= s)), [a, b] = [nose[k - 1], nose[k]];
  return lerp(a[1], b[1], clamp((a[0] - s) / (a[0] - b[0]), 0, 1));
}

// ---- Skins behind the paint -------------------------------------------------------------------------------------------
const FOLDED = [.0033, .0041]; // the first two points of a row lie at these depths below the paint, in the hem's fold

// The skin under the engine cover runs forward, just below the paint, to the station where the joint with the fender begins.
const jointEnd = name => edge(name, JOINT, 2.108)[0];
const uByV = points => { const c = pchipPts(points.map(([u, v]) => [v, u])); return v => c.eval(v); };
function addDeckSkin(mesh) {
  const hem = edge('clam', HEM, 2.09), at = uByV(hem), [first, last] = [hem[0][1], hem.at(-1)[1]], [end, turn] = jointEnd('clam');
  emitLattice(mesh, spaced(v => [clam.frame(at(v), v).p], first, last, .00015, .05).map(v => {
    const from = [at(v), v], to = [end, v + (turn - last) * sstep5(.69, last, v)], length = vLen(vSub(clam.frame(...to).p, clam.frame(...from).p));
    return [0, .006 / length, .30, .62, .9256, .97, 1].map((t, k) => {
      const { p, n } = clam.frame(lerp(from[0], to[0], t), lerp(v, to[1], t));
      return { p: vSub(p, vScale(n, FOLDED[k] ?? lerp(.0050, .0006, sstep(.6, 1, t)))), n: vScale(n, -1) };
    });
  }), { zone: ZONE.CARBON, flip: true });
}

// The fender is a shell with a thick, round lip along the wheel arch: its thickness there by the height of the arch's edge. Solved
// from the border of the paint against the tyre in 006 and 007 (the far corner), 008 and 009.
const LIP_DEPTH = pchipPts([[.30, .0178], [.392, .0178], [.397, .0172], [.4035, .0158], [.407, .0147], [.413, .0136], [.4215, .0127], [.4315, .0121], [.451, .012],
  [.475, .011], [.50, .0097], [.53, .009], [1.2, .009]]);
const FROM_HEM = [[0, .0030], [.006, .0045]]; // the first two points of a row, as [distance from the hem, depth]: inside its fold and just clear of it
const LIP_AHEAD = .0050, LIP_FOOT = .0046; // the lip's front lies this far ahead of the arch's edge and ends this far above the paint
// Its inner side in one surface from the joint with the engine cover down the side, round the corner and on to the cut.
function addFenderSkin(mesh) {
  const hem = edge('fenderR', HEM, 2.09), atHem = uByV(hem), atArch = uByV(edge('fenderR', ARCH, 1.78));
  const top = hem[0][1], bottom = hem.at(-1)[1], [u0, v0] = jointEnd('fenderR'), out = v => sstep5(top, .45, v);
  const front = v => [lerp(u0, atArch(Math.max(v, .36)), out(v)), lerp(v0, v, out(v))];
  // The rows bend into the cut.
  const alongCut = u => border(v => { const [s, w] = onFender([u, v]); return w > cut(s); }, .97, 1);
  const course = (u, v) => v + (alongCut(u) - bottom) * sstep5(.93, bottom, v);
  // Beside the cut the skin lies level with the carbon, over a width that grows from the hem to the front: the hem soon rises.
  const beside = ([s, w, h]) => {
    const run = lowerHem.end[0] - s, reach = lerp(.922, .970, sstep5(.005, .070, run));
    return [s, w, lerp(h, carbonTop(s, w) + .0006, sstep5(reach, .913, w) * sstep5(.006, .030, run) * sstep5(.50, .45, h))];
  };
  const onLip = v => { const { p, n } = fender.frame(...front(v)); return vSub(p, vScale(n, LIP_DEPTH.eval(p[2]))); }; // the border against the tyre
  const rows = spaced(v => [onFender([atHem(v), v]), onLip(v)], top, bottom, .0001, .009).map(v => {
    const from = [atHem(v), v], to = front(v), end = fender.frame(to[0], course(...to)), length = vLen(vSub(end.p, onFender(from)));
    const lipped = lerp(.05, 1, out(v)), lipDepth = LIP_DEPTH.eval(end.p[2]), depth = lerp(.0006, lipDepth, out(v)); // the lip dies away towards the joint
    const round = Math.min(.0065, lipDepth - LIP_FOOT) * lipped, foot = Math.max(.0065, lipDepth - LIP_FOOT) * lipped, run = length + LIP_AHEAD * lipped - round;
    // The point under the paint x behind the hem. Beside the hem the skin is shaded like the fold it comes out of.
    const inside = (x, below) => {
      const t = x / length, u = lerp(from[0], to[0], t), { p, n } = fender.frame(u, course(u, lerp(v, to[1], t)));
      return { p: beside(vSub(p, vScale(n, below))), n: x > FROM_HEM[1][0] ? undefined : vScale(n, -1) };
    };
    const flat = [...FROM_HEM, ...[.2, .4, .6, .8, .9, .95, 1].map(t => [t * run, lerp(FROM_HEM[1][1], depth, climb(t))])].map(([x, below]) => inside(x, below));
    const ahead = vNorm(vScale(end.su, -1)), crest = vSub(fender.frame(lerp(from[0], to[0], run / length), course(to[0], to[1])).p, vScale(end.n, depth));
    const lip = [...[.35, .7, 1.05, 1.4].map(a => [round * Math.sin(a), round * (1 - Math.cos(a))]), [round, foot]];
    return [...flat, ...lip.map(([forward, down]) => ({ p: beside(vAdd(crest, vAdd(vScale(ahead, forward), vScale(end.n, down)))) }))];
  });
  emitLattice(mesh, rows, { zone: ZONE.PAINT, flip: true });
  addPaintEnd(mesh, rows.at(-1).map(q => q.p));
}

// The edge of the paint at the cut, from its upper side down into the tray, and the end of the hem's fold.
function addPaintEnd(mesh, line) {
  const inward = [0, -1, 0], [s, w, h] = lowerHem.end, fold = linspace(-Math.PI / 2, Math.PI / 2, 7).map(a => [s + FOLD * Math.cos(a), w, h + FOLD + FOLD * Math.sin(a)]);
  emitLattice(mesh, line.map(p => [0, .003].map(drop => ({ p: [p[0], p[1], p[2] - drop], n: inward }))), { zone: ZONE.PAINT });
  mesh.mirrored(() => mesh.fan([s - 2 * FOLD, w, h + FOLD], [[s - 2 * FOLD, w, h], ...fold, [s - 2 * FOLD, w, h + 2 * FOLD]], inward, ZONE.PAINT, .9));
}

// ---- Deck -------------------------------------------------------------------------------------------------------------
// The carbon deck runs on over a narrow lip, ends in a fold and runs back under itself. The lip's end as [w, distance behind the
// deck's last row, how far it bends down on the way]: one even arc, traced in 006, 007, 008 and 009. Outside the joint of the engine
// cover it draws in under the foot of the wing's neck, whose edge carries the line on to the painted hem.
const LIP = columns([[0, .0052, .0002], [.025, .0053, .0006], [.050, .0052, .0006], [.075, .0048, .0006], [.0995, .0041, .0010], [.112, .0024, .0006], [.126, .0008, .0001], [.170, .0008, 0]], pchipPts);
// The joint cuts through it: half its width at the top and at the bottom, and its depth.
const CUT = { top: .0008, bottom: .0005, depth: .0011 };
const HEM_R = .00135;                        // radius of the fold
function addDeckFold(mesh) {
  const width = greenhouseEdge(GH_S1).w, onDeck = (s, q) => {
    const w = greenhouseEdge(s).w * q, { h, n } = ghEvalAtSW(s, w);
    return { p: [s, w, h], n };
  };
  const joint = creaseEdge(GH_S1) / width, inCut = q => Math.abs(q - joint) * width < (CUT.top + CUT.bottom) / 2;
  // The lip goes on in the deck's own direction.
  const height = (run, w) => {
    const [end, drop] = LIP.map(line => line.eval(Math.abs(w))), at = s => ghEvalAtSW(s, w).h, e = .004;
    return at(GH_S1) + run * (at(GH_S1) - at(GH_S1 - e)) / e - drop * (run / end) ** 2;
  };
  const onLip = (share, q) => {
    const w = q * width, run = share * LIP[0].eval(w), e = 1e-4;
    const slope = (height(run + e, w) - height(run - e, w)) / (2 * e), across = (height(run, w + e) - height(run, w - e)) / (2 * e);
    // The shading passes over from the deck's.
    return { p: [GH_S1 + run, w, height(run, w)], n: vNorm(vLerp(onDeck(GH_S1, q).n, vNorm([-slope, -across, 1]), share)) };
  };
  const onFold = (a, q) => {
    const { p, n } = onLip(1, q), out = vNorm(vSub([1, 0, 0], vScale(n, n[0]))), around = vAdd(vScale(n, Math.cos(a)), vScale(out, Math.sin(a)));
    return { p: vAdd(p, vScale(vSub(around, n), HEM_R)), n: around };
  };
  const below = ([back, drop], q) => {
    const { p, n } = onDeck(GH_S1 - back, q);
    return { p: vSub(p, vScale(n, 2 * HEM_R + drop)), n: vScale(n, -1) };
  };
  // Rows from the deck round the fold to the underside. The first takes over the deck's vertices.
  const rows = [q => onDeck(GH_S1, q), ...[.35, .7].map(share => q => onLip(share, q)), ...linspace(0, Math.PI, 6).map(a => q => onFold(a, q)),
    ...[[0, .0003], [.035, .0012], [.110, .0035]].map(place => q => below(place, q))];
  const last = rows.length - 1, coarse = i => i === 0 || i > last - 2;
  // The other rows have a point every 6 mm for an even arc, and four across the joint.
  const close = deckCourses.flatMap((q, i, all) => (i ? linspace(all[i - 1], q, Math.ceil((q - all[i - 1]) * width / .006) + 1).slice(1) : [q]));
  const fine = [...close.filter(q => !inCut(q)), ...[-CUT.top, -CUT.bottom, CUT.bottom, CUT.top].map(d => joint + d / width)].sort((a, b) => a - b);
  const frame = (i, q) => {
    const { p, n } = rows[i](q);
    return { p: !coarse(i) && inCut(q) ? vSub(p, vScale(n, CUT.depth)) : p, n };
  };
  emitRows(mesh, { frame }, rows.map((_, i) => last - i), i => (coarse(i) ? deckCourses : fine), { zone: ZONE.CARBON, ao: (i, q) => (!coarse(i) && inCut(q) ? .08 : 1) });
  // The side of the fold, as rungs between its two halves and on forward between the deck and its underside.
  const side = rows.map(row => row(1).p), n = vNorm(vCross(onDeck(GH_S1, 1).n, [1, 0, 0]));
  const rungs = [[side[5], side[6]], [side[4], side[7]], [side[3], side[8]], [side[0], side[9]], [onDeck(GH_S1 - .035, 1).p, side[10]], [onDeck(GH_S1 - .110, 1).p, side[11]]];
  emitLattice(mesh, rungs.map(rung => rung.map(p => ({ p, n }))), { zone: ZONE.CARBON });
}

function addTailShell(mesh) {
  addTray(mesh);
  addTrayNose(mesh);
  addTrayFoot(mesh);
  addDeckSkin(mesh);
  addFenderSkin(mesh);
  addDeckFold(mesh);
}

export { addTailShell };
