// Central monocoque under the forward opening. The lower skin follows the
// footwell down to the plank. The sides rise to take the wishbone clevises,
// then widen into the sills. Dimensions in metres [s,w,belly,deck,chines].
import { emitStationLoft, lerp, linspace, pchipPts, sstep5, vAdd, vCross, vLen, vNorm, vScale, vSub, chordLengths } from './cad.js';
import { floorHeight } from './floor.js';
import { greenhouseEdge } from './package.js';
import { addNoseKeel, addFrontWing } from './frontWing.js';
import { addHeadlamps } from './lamps.js';
import { panelFaces, panelFrame, panelSurface } from './body.js';
import { carbonPlate } from './sideCarbon.js';
import { emitInlay } from './panels.js';
import { ZONE } from '../../carslot.js';

const bulkhead = -1.420;
const tubSections = [
  [-2.106, .008, .328, .351, .005, .005],
  [-2.091, .047, .316, .397, .022, .018],
  [-2.066, .096, .278, .457, .042, .032],
  [-2.020, .165, .215, .503, .064, .035],
  [-1.980, .188, .205, .526, .072, .035],
  [-1.910, .218, .192, .551, .079, .029],
  [-1.845, .239, .179, .575, .085, .021],
  [-1.790, .254, .166, .589, .090, .018],
  [-1.725, .264, .148, .597, .094, .019],
  [-1.625, .273, .121, .601, .097, .024],
  [-1.515, .282, .093, .606, .090, .031],
  [bulkhead, .292, .073, .611, .075, .036],
  [-1.336, .315, .060, .622, .052, .040],
  [-1.225, .355, .067, .630, .047, .044],
  [-1.100, .394, .086, .639, .043, .041],
  [ -.980, .439, .112, .644, .049, .038],
  [ -.885, .467, .135, .648, .061, .035],
  [ -.797, .498, .146, .652, .074, .032],
  [ -.690, .543, .157, .654, .088, .038],
  [ -.545, .579, .168, .652, .097, .048],
];
const tub = [1, 2, 3, 4, 5].map(k => pchipPts(tubSections.map(row => [row[0], row[k]])));
function flank(s, seat) {
  const [w, low, high, rb, rt] = tub.map(c => c.eval(s));
  const point = (y, h) => [s, y, h];
  const bottom = linspace(0, Math.PI / 2, 8).map(a => {
    const y = w - rb * (1 - Math.sin(a));
    return point(y, (seat ? seat(y) : low) + rb * (1 - Math.cos(a)));
  });
  const body = linspace(0, 1, 4).slice(1, -1).map(t =>
    point(w + .018 * rb * Math.sin(Math.PI * t), lerp(bottom.at(-1)[2], high - rt, t)));
  const top = linspace(0, Math.PI / 2, 6).map(a =>
    point(w - rt * (1 - Math.cos(a)), high - rt * (1 - Math.sin(a))));
  return [...bottom, ...body, ...top];
}

function addStructure(mesh) {
  // The front face nests in the heel of the keel. Keep the aft closing
  // panel forward of the driver's feet, clear of the inside of the tub.
  const stations = [...linspace(tubSections[0][0], -2.03, 10), ...linspace(-2.03, bulkhead, 23).slice(1)];
  const sections = stations.map(s => {
    const half = flank(s);
    const ring = [...half, ...half.slice().reverse().map(([x, w, h]) => [x, -w, h])];
    return ring;
  });
  emitStationLoft(mesh, sections, ZONE.CARBON, .56);

  // Behind the front bulkhead the sidewalls are open on the cockpit side.
  // The belly of the tub continues into the tunnel entrance. Use a single
  // U-section round the cockpit. Place its lower skin along the floor mould
  // and turn the flanks up from the local slope of the ramp.
  const half = .0022;
  const sill = linspace(bulkhead + half, tubSections.at(-1)[0], 32).map(s => {
    const low = tub[1].eval(s), edge = greenhouseEdge(s);
    const seat = w => {
      const angle = (floorHeight(s, w + .001) - floorHeight(s, w - .001)) / .002;
      const base = floorHeight(s, w) + half * Math.hypot(1, angle) + .00068;
      return lerp(low, base, sstep5(bulkhead, -1.345, s));
    };
    const row = flank(s, seat), end = row.at(-1);
    const inner = [s, Math.min(end[1] - .014, edge.w - .030), edge.h - .020];
    const bottom = linspace(0, 1, 9).slice(0, -1).map(t => {
      const w = row[0][1] * t * (1.53 - .53 * t);
      return [s, w, seat(w)];
    });
    const right = [...bottom, ...row, inner];
    return [...right.slice(1).reverse().map(([x, w, h]) => [x, -w, h]), ...right];
  });
  carbonPlate(mesh, sill, { half, mirror: false, zone: ZONE.TRIM, ao: .44 });
}

// The roll around the suspension aperture terminates just under the
// bonnet. Read its inner edge from the trim on the actual upper panel.
function ductUpper() {
  const surface = panelSurface('bonnet'), loop = panelFaces('bonnet')[0].outer;
  const path = loop.filter(([u, v, tag]) => {
    if (tag !== 2) return false;
    const [s, w] = surface.frame(u, v).p;
    return s <= (w > .38 ? -1.943 : -1.876);
  }).reverse().map(([u, v]) => surface.frame(u, v));
  return path.map(({ p, n }, i) => {
    const tan = vSub(path[Math.min(i + 1, path.length - 1)].p, path[Math.max(0, i - 1)].p);
    const into = vNorm(vCross(tan, n));
    return vAdd(vSub(p, vScale(n, .039)), vScale(into, .006));
  });
}

function addDuctRoof(mesh) {
  // A smooth return off the back of the overhanging nose. The centre
  // tucks into the tub; the other end carries on to the wheelhouse liner.
  const rim = ductUpper();
  // The far edge sits under the bonnet. Keep the bends in that edge
  // but stop propagating the pitch of the trim down every roof course.
  const high = [rim[0]];
  function span(a, b) {
    const d = vSub(rim[b], rim[a]), length = vLen(d);
    let split = 0, worst = -.001;
    for (let i = a + 1; i < b; i++) {
      const height = vLen(vCross(vSub(rim[i], rim[a]), d)) / length;
      if (height > worst) { worst = height; split = i; }
    }
    if (split && (worst > .00021 || length > .025)) {
      span(a, split);
      span(split, b);
    } else high.push(rim[b]);
  }
  span(0, rim.length - 1);
  const roof = panelSurface('fenderF');
  const arc = chordLengths(high);
  const rows = high.map((d, i) => {
    const t = arc[i] / arc.at(-1);
    const w = lerp(.147, .6154, t);
    const { p: a, sv } = roof.frame(w / 2.325, 1);
    const b = vAdd(a, vScale(vNorm(sv), lerp(.062, .042, Math.sin(Math.PI * t))));
    const c = vSub(d, [0, 0, .037]);
    return linspace(0, 1, 16).map(u => {
      const v = 1 - u;
      return a.map((x, j) => v ** 3 * x + 3 * u * v * (v * b[j] + u * c[j]) + u ** 3 * d[j]);
    });
  });
  carbonPlate(mesh, rows, { half: .0017, zone: ZONE.TRIM, ao: .42 });
}

// Monochrome roundel. Unroll the mark across the join between the bonnet
// and the much steeper nose return. Coordinates span a 44.6 mm diameter.
function addNoseBadge(mesh) {
  const face = {
    frame(x, y) {
      const w = -x * .000223, s = -2.5568 + .000199 * y;
      const edge = panelSurface('fenderF').frame(Math.abs(w) / 2.325, 0).p[0];
      const f = panelFrame(s < edge ? 'fenderF' : 'bonnet', s, Math.abs(w));
      const n = [f.n[0], w < 0 ? -f.n[1] : f.n[1], f.n[2]];
      return { p: vAdd([s, w, f.p[2]], vScale(n, .000155)), n };
    },
  };
  const grid = linspace(-103, 103, 9);
  const mark = (...outlines) => emitInlay(mesh, face, grid, outlines, ZONE.METAL);
  const arc = (r, a, b, count) => linspace(a, b, count + 1).map(t => [r * Math.cos(t), r * Math.sin(t)]);
  const mirror = poly => poly.map(([x, y]) => [-x, y]).reverse();
  // The flanks of the two charging bulls run into the rim. Cut both
  // silhouettes and their highlights from one annulus.
  const head = [[-75, 55], [-69, 51], [-59, 41], [-50, 35], [-44, 29], [-37, 22], [-33, 15],
    [-30, 6], [-27, -6], [-24, -18], [-21, -26], [-16, -34], [-11, -40], [-6, -43],
    [-10, -44], [-15, -42], [-20, -37], [-26, -29], [-23, -36], [-19, -43], [-12, -50],
    [-17, -49], [-23, -46], [-31, -41], [-35, -43], [-44, -43], [-54, -46],
    [-64, -50], [-68, -49], [-70, -45], [-67, -41], [-69, -38], [-62, -29], [-59, -23],
    [-66, -26], [-73, -27], [-80, -25], [-78, -16], [-78, -10], [-82, -18], [-85, -23],
    [-92, -25], [-90, -31], [-83, -42], [-84, -46]];
  const cuts = [
    [[-50, -13], [-48, -7], [-44, -4], [-40, -6], [-36, -11], [-35, -20], [-40, -13], [-45, -10]],
    [[-51, -41], [-49, -36], [-44, -34], [-45, -39]],
    [[-82, 28], [-77, 20], [-77, 13], [-80, 17]],
    [[-88, -28], [-81, -29], [-77, -38], [-81, -42]],
  ];
  const pi = Math.PI;
  mark(arc(100, 0, 2 * pi, 96).slice(0, -1),
    [...arc(96.2, .64, pi - .64, 28), ...head, ...arc(96.2, pi + .53, 2 * pi - .53, 32), ...mirror(head)],
    ...cuts, ...cuts.map(mirror));

  mark([[-68, 52], [-68, 66], [-58, 65], [-53, 63], [-51, 59], [-51, 54], [-54, 50], [-57, 49], [-50, 41],
    [-57, 41], [-63, 51], [-63, 47]],
    [[-63, 61], [-59, 61], [-56, 59], [-56, 55], [-59, 53], [-63, 53]]);
  mark([[-43, 48], [-41, 45], [-38, 44], [-34, 46], [-30, 44], [-33, 41], [-39, 40], [-45, 42],
    [-48, 46], [-48, 52], [-45, 57], [-40, 59], [-35, 59], [-30, 56], [-28, 52], [-28, 48]],
    [[-43, 52], [-41, 55], [-37, 55], [-34, 54], [-33, 52]]);
  mark([[-11, 69], [-5, 69], [-5, 41], [-11, 41], [-11, 43], [-15, 40], [-20, 41], [-24, 44],
    [-26, 49], [-25, 54], [-22, 58], [-16, 59], [-11, 57]],
    arc(4.9, 0, 2 * pi, 13).slice(0, -1).map(([x, y]) => [x - 15.6, y + 49.7]));
  mark([[5, 68], [16, 68], [22, 66], [24, 62], [24, 58], [21, 55], [25, 52], [26, 48], [24, 44], [20, 41], [5, 41]],
    [[11, 63.5], [15, 63.5], [18, 62], [18, 59], [16, 57], [11, 57]],
    [[11, 52], [17, 52], [20, 50], [20, 47], [18, 45], [11, 45]]);
  mark([[29, 59], [35, 59], [35, 47], [37, 45], [40, 45], [42, 47], [42, 59], [48, 59],
    [48, 47], [45, 42], [39, 40], [34, 41], [30, 44], [29, 47]]);
  mark([[52, 41], [52, 68], [57.5, 68], [57.5, 42]]);
  mark([[62, 46], [62, 68], [67.5, 68], [67.5, 52]]);
}

function addForebody(mesh, lenses) {
  mesh.label('noseKeel');
  addNoseKeel(mesh);
  mesh.label('frontWing');
  addFrontWing(mesh);
  mesh.label('headlamps');
  addHeadlamps(mesh, lenses);
  mesh.label('noseBadge');
  addNoseBadge(mesh);
  mesh.label('structure');
  addStructure(mesh);
  mesh.label('ductRoof');
  addDuctRoof(mesh);
}

export { addForebody };
