// The recess in the engine cover behind the door handle: a woven bowl that ends in a point aft and runs out, with a rolled lip, into the
// cut of the door. Its section at the lip is the same in 006 and 007; 004, 005 and 012 give the depth behind it, 016 the open end.
import { ZONE } from '../../carslot.js';
import { chordLengths, emitLattice, lerp, linspace, pchipPts, sstep, vAdd, vCross, vNorm, vScale, vSub } from './cad.js';
import { EDGES, LINING, mirrored } from './canopy.js';
import { HANDLE, JAMB, SHUT } from './canopyLines.js';
import { skin, under } from './canopySkin.js';
import { back, inset } from './outline.js';

// ---- The outline ----
// The brightest line of the rolled edge is HANDLE; the edge begins to roll a little outside it.
const OUTWARD = .0007, edgeLine = inset(skin, HANDLE.slice(0, -1), -OUTWARD).map(([s, w]) => [s, w]);
const STEP = .001, inward = inset(skin, edgeLine, STEP).map(([s, w], i) => [(s - edgeLine[i][0]) / STEP, (w - edgeLine[i][1]) / STEP]);

// One side of it from the lip, where the cover begins to turn down into the door's cut, to the tip, by the share of the way: the place
// and the way across the edge into the recess.
const jamb = pchipPts(JAMB.map(([s, w]) => [w, s])), beyondLip = ([s, w]) => s - jamb.eval(w) - SHUT / 2 - EDGES.shut.rollR;
function side(way) {
  const n = edgeLine.length, fromTip = edgeLine.map((_, i) => [...edgeLine[way * i + (way < 0 && i ? n : 0)], ...inward[way * i + (way < 0 && i ? n : 0)]]);
  const end = fromTip.findIndex(p => beyondLip(p) < 0), [a, b] = [fromTip[end - 1], fromTip[end]], t = beyondLip(a) / (beyondLip(a) - beyondLip(b));
  const line = [a.map((x, k) => lerp(x, b[k], t)), ...back(fromTip.slice(0, end))], arc = chordLengths(line.map(([s, w]) => [s, w]));
  const [s, w, ds, dw] = [0, 1, 2, 3].map(k => pchipPts(line.map((p, i) => [arc[i] / arc.at(-1), p[k]])));
  return v => ({ at: [s.eval(v), w.eval(v)], way: [ds.eval(v), dw.eval(v)] });
}
const outboard = side(1), inboard = side(-1);

// ---- The form ----
// Sections run from side to side, half an oval each; `a` goes round it from the inboard end. The bowl rises aft almost evenly and keeps
// a crisp edge round the tip, where it is END deep (004, 006, 007, 012).
const DEEPEST = .0218, END = .0030, OVAL = 1.8, sink = v => END * Math.sqrt(1 - v ** 8) + (DEEPEST - END) * (1 - v) ** 1.35;
// The edge is rounder inboard than outboard. It rolls in until it has the slope of the bowl, in radians.
const roll = w => lerp(.0024, .0008, sstep(.434, .452, w)), slope = v => lerp(.6, 1, (1 - v) ** 2);
function rolled({ at, way }, angle) {
  const r = roll(at[1]);
  return { at: at.map((x, k) => x + way[k] * r * Math.sin(angle)), depth: r * (1 - Math.cos(angle)) };
}
function bowl(v, a) {
  const [from, to] = [inboard, outboard].map(line => rolled(line(v), slope(v))), t = (1 - Math.cos(a)) / 2;
  return { at: from.at.map((x, k) => lerp(x, to.at[k], t)), depth: lerp(from.depth, to.depth, t) + sink(v) * Math.sin(a) ** OVAL };
}
const place = ({ at, depth }) => under(skin, depth).frame(...at).p;

const ALONG = linspace(0, 1, 22).map(x => 1 - (1 - x) ** 1.15), ROUND = linspace(0, Math.PI, 17), TURN = [0, 1 / 3, 2 / 3];
function section(v) {
  const edge = line => TURN.map((share, i) => {
    const p = place(rolled(line(v), share * slope(v)));
    return i ? p : { p, n: skin.frame(...line(v).at).n };
  });
  return [...edge(inboard), ...ROUND.map(a => place(bowl(v, a))), ...back(edge(outboard))];
}

// The opening in the cover [s, w, tag] has the vertices of the sections at their ends and goes on forward across the cut.
const RECESS = (() => {
  const ahead = ([s, w]) => [s - .010, w], [out, into] = [outboard, inboard].map(line => ALONG.map(v => line(v).at));
  return [...back(out), ahead(out[0]), ahead(into[0]), ...into.slice(0, -1)].map(p => [...p, 'recess']);
})();

// ---- What the parts around it make room for ----
// Depth of the lip under the skin at the distance w from the centre line, 0 beside the recess.
function lipDepth(w) {
  const [from, to] = [0, Math.PI].map(a => bowl(0, a).at[1]), t = (w - from) / (to - from);
  return t > 0 && t < 1 ? bowl(0, Math.acos(1 - 2 * t)).depth : 0;
}
// The outline [s, w, tag] of the part of the bowl that reaches the lining of the shell, drawn on forward across the cut.
const CLEAR = .0006;
function throughLining(tag) {
  const pass = (depth, above, below) => {
    for (let i = 0; i < 30; i++) {
      const middle = (above + below) / 2;
      if (depth(middle) < LINING - CLEAR) above = middle; else below = middle;
    }
    return above;
  };
  const middle = Math.PI / 2, along = linspace(0, pass(v => bowl(v, middle).depth, 1, 0), 8);
  const [inner, outer] = [0, Math.PI].map(edge => along.map(v => bowl(v, pass(a => bowl(v, a).depth, edge, middle)).at));
  const ahead = ([s, w]) => [s - .010, w];
  return [ahead(inner[0]), ...inner, ...back(outer.slice(0, -1)), ahead(outer[0])].map(p => [...p, tag]);
}

// ---- The mesh ----
// The lip turns down like the edge of the cover beside it, seen in 006 and 007 as a bright line bowed aft.
const LIP_TURN = linspace(0, Math.PI / 2, 4).slice(1), LIP_RETURN = .0050;
function lipRows(first, second) {
  const r = EDGES.shut.rollR, [here, behind] = [first, second].map(row => row.map(q => q.p ?? q)), last = here.length - 1;
  const frames = here.map((p, j) => {
    const ahead = vNorm(vSub(p, behind[j])), across = vSub(here[Math.min(j + 1, last)], here[Math.max(j - 1, 0)]);
    return { p, ahead, n: first[j].n ?? vNorm(vCross(across, ahead)) };
  });
  const turned = LIP_TURN.map(x => frames.map(({ p, ahead, n }) => ({
    p: vAdd(p, vAdd(vScale(ahead, r * Math.sin(x)), vScale(n, -r * (1 - Math.cos(x))))), n: vAdd(vScale(ahead, Math.sin(x)), vScale(n, Math.cos(x))),
  })));
  const down = frames.map(({ ahead, n }, j) => ({ p: vSub(turned.at(-1)[j].p, vScale(n, LIP_RETURN)), n: ahead }));
  return [down, ...back(turned)];
}

function addRecess(mesh) {
  const rows = ALONG.map(section), lip = lipRows(rows[0], rows[1]);
  const shade = (i, j) => lerp(.95, .65, (1 - ALONG[i]) * Math.sin(Math.PI * j / (rows[0].length - 1)));
  const ao = (_, i, j) => (i === 0 ? .3 : shade(Math.max(0, i - lip.length), j));
  mirrored(mesh, () => emitLattice(mesh, [...lip, ...rows], { zone: ZONE.CARBON, ao, mirror: false }));
}

export { RECESS, addRecess, lipDepth, throughLining };
