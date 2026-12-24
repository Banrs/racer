// The painted skins of the RB17: stiff bicubic nets fitted to the studio photographs, cut along the measured shut lines and openings.
import { ZONE } from '../../carslot.js';
import { clamp, emitLattice, lerp, linspace, pchipPts, sstep5, vLerp, vScale, vSub } from './cad.js';
import { cutPanels, emitSkin, openPanel, stretches } from './panels.js';
import { EDGES, rollEdges } from './edges.js';
import { doorPair } from './doors.js';
import { PANEL_DATA } from './panelData.js';
import { linerHeight } from './wheelArches.js';

const PANELS = Object.fromEntries(Object.entries(PANEL_DATA).map(([name, data]) => [name, openPanel(data)]));
const panelSurface = name => PANELS[name].surface;

// ---- Edges --------------------------------------------------------------------------------------------------------------------

let cut;
// The sampled loops of a panel: { faces, doorFaces }, each a list of { outer, holes }. A station is { u, v, p, n, tag, … }, `tag` the
// name of the edge that starts there.
function panelCuts(name) {
  cut ??= cutPanels(PANELS, EDGES);
  return cut[name];
}
// The frames { u, v, p, n } along every edge of a name, one list for each stretch, in the order of the outlines.
const panelEdges = (name, edge) => panelCuts(name).faces.flatMap(({ outer, holes }) => [outer, ...holes])
  .flatMap(loop => stretches(loop).filter(({ tag }) => tag === edge).map(({ stations }) => stations));
function panelEdge(name, edge) {
  const [first] = panelEdges(name, edge);
  if (!first) throw new Error(`No edge ${edge} on ${name}`);
  return first.slice();
}

// Frames of an edge every `pitch` metres, for parts that follow it without sharing its vertices.
function panelCurve(name, edge, pitch) {
  const { length, at } = PANELS[name].faces.flat(2).find(e => e.name === edge);
  return linspace(0, length, Math.ceil(length / pitch) + 1).map(at);
}

// ---- Places in plan -----------------------------------------------------------------------------------------------------------

// The start closest to (s, w) in plan, of equals the first on the grid. The starts are sorted by s: a search outwards from there may stop
// where the distance along s alone is too large.
function nearest(starts, s, w) {
  let low = 0, high = starts.length, best = null, least = Infinity;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (starts[middle].s < s) low = middle + 1; else high = middle;
  }
  const search = (from, step) => {
    for (let k = from; k >= 0 && k < starts.length; k += step) {
      const q = starts[k], along = (q.s - s) ** 2, distance = along + (q.w - w) ** 2;
      if (along > least) return;
      if (distance < least || (distance === least && q.index < best.index)) { least = distance; best = q; }
    }
  };
  search(low, 1);
  search(low - 1, -1);
  return best;
}

// The frame of a surface at (s, w) in plan, by Newton's method from a start close by.
function frameAt(surface, { u, v }, s, w) {
  const [u0, u1, v0, v1] = surface.domain;
  let f = surface.frame(u, v);
  for (let round = 0; round < 14; round++) {
    const ds = s - f.p[0], dw = w - f.p[1], det = f.su[0] * f.sv[1] - f.su[1] * f.sv[0];
    if (Math.abs(ds) + Math.abs(dw) < 1e-7 || Math.abs(det) < 1e-9) break;
    const du = (ds * f.sv[1] - dw * f.sv[0]) / det, dv = (dw * f.su[0] - ds * f.su[1]) / det;
    // The spacing of the net changes quickly across a rolled shoulder: a step that would overshoot onto the other face is halved.
    let next = null;
    for (let share = 1; share >= 1 / 64 && !next; share /= 2) {
      const x = clamp(u + du * share, u0, u1), y = clamp(v + dv * share, v0, v1), at = surface.frame(x, y);
      if ((s - at.p[0]) ** 2 + (w - at.p[1]) ** 2 < ds * ds + dw * dw) next = { x, y, at };
    }
    if (!next) break;
    ({ x: u, y: v, at: f } = next);
  }
  return f;
}

// Finds the frame of a panel at a place (s, w) in plan. The search starts from a grid of nu by nv places on the net, of which it takes only
// those on the exposed sheet, by `include`: so it cannot jump across the return of a rolled lip.
function panelSampler(name, { nu = 64, nv = 28, include = f => f.n[2] > .12 } = {}) {
  const surface = panelSurface(name), [u0, u1, v0, v1] = surface.domain, starts = [];
  for (const u of linspace(u0, u1, nu)) for (const v of linspace(v0, v1, nv)) {
    const f = surface.frame(u, v);
    if (include(f)) starts.push({ u, v, s: f.p[0], w: f.p[1], index: starts.length });
  }
  if (!starts.length) throw new Error(`No exposed surface on ${name}`);
  starts.sort((a, b) => a.s - b.s);
  return (s, w) => frameAt(surface, nearest(starts, s, w), s, w);
}

function panelFrame(name, s, w) {
  const panel = PANELS[name];
  panel.sample ??= panelSampler(name);
  return panel.sample(s, w);
}

// Height of one panel over a plan position, or null where the panel does not reach.
function panelHeight(name, s, w) {
  const { p } = panelFrame(name, s, w);
  return Math.hypot(p[0] - s, p[1] - w) < 2e-4 ? p[2] : null;
}

// ---- Struts -----------------------------------------------------------------------------------------------------------------

// The thin carbon struts in the wheel outlets, moulded into both skins: the place of the head (s, w), the half lengths of the oval, its
// turn in plan, how far the foot stands off the head, and what it stands on, a panel or the liner of the arch. Both ends reach a little into
// the skins, but not through the liner: the tyre comes close to it.
const STRUTS = [
  { at: [-1.454, .944], oval: [.0043, .0017], turn: .735, lean: [.0010, .0004], foot: 'liner', head: 'bonnet' },
  { at: [-1.395, .864], oval: [.0059, .0020], turn: .505, lean: [.0010, .0004], foot: 'liner', head: 'bonnet' },
  { at: [1.2418, .9622], oval: [.0058, .0021], turn: .03, lean: [.0006, .0008], foot: 'fenderR', head: 'clam' },
  { at: [1.5669, .9551], oval: [.0071, .0024], turn: -.39, lean: [.0048, .0043], foot: 'fenderR', head: 'clam' },
  { at: [1.6406, .8689], oval: [.0076, .0025], turn: -.32, lean: [.0047, .0059], foot: 'fenderR', head: 'clam' },
];
const FLARE = [[0, 1], [.04, .895], [.13, .806], [.31, .777], [.68, .776], [.88, .803], [.96, .857], [1, .91]];   // height, width
function addStruts(mesh) {
  for (const { at: [s, w], oval, turn, lean, foot, head } of STRUTS) {
    const c = Math.cos(turn), d = Math.sin(turn);
    // The line up the strut at angle a of its oval, which is a little fuller at one end.
    const line = (a, wide) => {
      const x = oval[0] * wide * Math.cos(a), y = oval[1] * wide * Math.sin(a) * (1 - .14 * Math.cos(a));
      const top = [s + c * x - d * y, w + d * x + c * y], base = [top[0] + lean[0], top[1] + lean[1]];
      const low = foot === 'liner' ? linerHeight(base[0]) : panelHeight(foot, ...base) - .009;
      return [[...base, low], [...top, panelFrame(head, ...top).p[2] - .003]];
    };
    const rows = FLARE.map(([t, wide]) => linspace(2 * Math.PI, 0, 13).map(a => vLerp(...line(a, wide), t)));
    emitLattice(mesh, rows, { zone: ZONE.CARBON, ao: .79 });
  }
}

// ---- Laminate behind the paint ----------------------------------------------------------------------------------------------

// Seen from below only, through the outlets of the arches: `inner` and `outer` give its width along the car, `across` the shares of that
// width at which it has points, and `gap` how far it lies under the paint. It stops short of the returned hems.
function addRoof(mesh, name, stations, { inner, outer, across, gap }) {
  emitLattice(mesh, stations.map(s => across.map(t => {
    const w = lerp(inner.eval(s), outer.eval(s), t), { p, n } = panelFrame(name, s, w);
    return { p: vSub(p, vScale(n, gap(s, w))), n: vScale(n, -1) };
  })), { zone: ZONE.CARBON, ao: .72 });
}

// The front one goes on down the nose inside the lamp bowl. Over the front of the bay it lies closer to the paint.
const FRONT_ROOF = {
  inner: pchipPts([[-2.31, .546], [-2.20, .515], [-2.045, .521], [-1.94, .562], [-1.884, .601], [-1.84, .608], [-1.743, .610], [-1.68, .632],
    [-1.606, .640], [-1.518, .650], [-1.44, .660], [-1.324, .683], [-1.205, .707], [-1.101, .729], [-1.006, .730]]),
  outer: pchipPts([[-2.31, .653], [-2.245, .741], [-2.163, .808], [-2.071, .842], [-2.01, .862], [-1.948, .892], [-1.84, .914], [-1.68, .942],
    [-1.523, .943], [-1.465, .927], [-1.432, .893], [-1.391, .844], [-1.332, .813], [-1.26, .810], [-1.11, .827], [-1.006, .848]]),
  across: linspace(0, 1, 9), gap: (s, w) => .00125 + .00267 * sstep5(.08, .94, ((s + 1.675) / .134) ** 2 + ((w - .779) / .082) ** 2),
};
const REAR_ROOF = {
  inner: pchipPts([[.765, .639], [.9, .632], [1.17, .644], [1.302, .667], [1.39, .686], [1.54, .694], [1.669, .704], [1.81, .717]]),
  outer: pchipPts([[.765, .844], [.853, .897], [.963, .918], [1.091, .934], [1.197, .946], [1.35, .953], [1.52, .952], [1.56, .931],
    [1.64, .838], [1.71, .813], [1.81, .803]]),
  across: [0, .1, .26, .45, .66, .85, 1], gap: () => .0042,
};
function addRoofs(mesh) {
  // The rows lie closer where the edge rounds the front of the bay.
  addRoof(mesh, 'bonnet', [...linspace(-2.31, -2.01, 9), ...linspace(-1.99, -1.85, 15), ...linspace(-1.82, -1.006, 26)], FRONT_ROOF);
  // The rear one breaks at the shut line across the deck.
  for (const stations of [linspace(.773, 1.297, 14), linspace(1.313, 1.810, 16)]) addRoof(mesh, 'clam', stations, REAR_ROOF);
}

// ---- Skins --------------------------------------------------------------------------------------------------------------------

const CARBON = ['c_tail', 'chin'];
// Panels that lie in the dark behind an opening, or under the car, may be this many times coarser.
const COARSE = { chin: 2, mouth: 2, jamb: 2, gillFRB: 4 };
const coarseness = name => COARSE[name] ?? (name.startsWith('gillFR') ? 5 : name.startsWith('gill') ? 2 : 1);

function addSkins(mesh) {
  for (const [name, { surface }] of Object.entries(PANELS)) {
    if (name === 'c_under') continue;       // drawn with the floor in sidepod.js
    const { faces, doorFaces } = panelCuts(name), zone = CARBON.includes(name) ? ZONE.CARBON : ZONE.PAINT, coarse = coarseness(name);
    const draw = face => rollEdges(mesh, emitSkin(mesh, surface, face, { zone, coarse }), EDGES, { zone });
    mesh.mirrored(() => faces.forEach(draw));
    if (!doorFaces.length) continue;
    const start = mesh.vertexCount;
    mesh.mirrored(() => doorFaces.forEach(draw));
    doorPair(mesh, start);
  }
  addStruts(mesh);
  addRoofs(mesh);
}

export { addSkins, panelCuts, panelCurve, panelEdge, panelEdges, panelSurface, panelSampler, panelFrame, panelHeight };
