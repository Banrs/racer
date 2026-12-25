// Cut lines drawn in a view of the car (from above, the side or the front) and laid on a sheet. The result is what the panel tools of the
// RB17 (panels.js, edges.js) cut and roll: loops of named edges, each with its curve on the sheet.
import { CubicSpline1D, chordLengths, clamp, linspace, vAdd, vNorm, vScale } from '../rb17/cad.js';
import { cutPanels, emitSkin } from '../rb17/panels.js';
import { rollEdges } from '../rb17/edges.js';

const VIEWS = {
  plan: { axes: [0, 1], shows: n => n[2] > .08 },
  side: { axes: [0, 2], shows: n => n[1] > .08 },
  front: { axes: [1, 2], shows: n => n[0] < -.05 },
};

// A grid of places on a sheet, those that show in a view, sorted into square cells of that view (about four to a cell).
function startsOn(surface, view) {
  const { axes, shows } = VIEWS[view], [u0, u1, v0, v1] = surface.domain;
  const places = linspace(u0, u1, 90).flatMap(u => linspace(v0, v1, 60).map(v => ({ u, v, ...surface.frame(u, v) }))).filter(f => shows(f.n) && (view !== 'side' || f.p[1] > (surface.outboard ?? 0)));
  const from = axes.map(k => places.reduce((least, f) => Math.min(least, f.p[k]), Infinity)), long = axes.map((k, i) => places.reduce((most, f) => Math.max(most, f.p[k]), -Infinity) - from[i]);
  const size = Math.max(Math.sqrt(long[0] * long[1] * 4 / places.length), Math.max(...long) / 200, 1e-6), [across, up] = long.map(l => Math.floor(l / size) + 1);
  const cells = Array.from({ length: across * up }, () => []), at = (value, i) => Math.floor((value - from[i]) / size);
  for (const [i, f] of places.entries()) cells[at(f.p[axes[1]], 1) * across + at(f.p[axes[0]], 0)].push(i);
  return { places, cells, size, across, up, at };
}
// The one nearest to (a, b), of those up to v = top: ring by ring of cells round it, until the next ring is farther away
// than what is found. (Of places equally near, the first of the grid.)
function nearest({ places, cells, size, across, up, at }, [x, y], a, b, top) {
  const i0 = at(a, 0), j0 = at(b, 1), last = Math.max(Math.abs(i0), Math.abs(i0 - across + 1), Math.abs(j0), Math.abs(j0 - up + 1));
  let best = -1, least = Infinity;
  for (let r = Math.max(0, -i0, i0 - across + 1, -j0, j0 - up + 1); r <= last && (r < 2 || least > ((r - 1.001) * size) ** 2); r++) {
    for (let j = Math.max(0, j0 - r); j <= Math.min(up - 1, j0 + r); j++) for (let i = i0 - r; i <= i0 + r; i += Math.abs(j - j0) === r ? 1 : 2 * r) {
      if (i < 0 || i >= across) continue;
      for (const k of cells[j * across + i]) {
        const { p, v } = places[k];
        if (v > top) continue;
        const d = (p[x] - a) ** 2 + (p[y] - b) ** 2;
        if (d < least || (d === least && k < best)) { least = d; best = k; }
      }
    }
  }
  return places[best];
}

// The place (u, v) on a sheet that lies at (a, b) in a view, by Newton's method from the nearest of a grid of starts.
function place(surface, view, a, b) {
  const { axes: [x, y] } = VIEWS[view], [u0, u1, v0, end] = surface.domain;
  // From above, a place inside the ridge lies on the top, not on the side that tucks in below it.
  const v1 = view === 'plan' && surface.crest && b <= surface.frame(clamp(a, u0, u1), surface.crest).p[1] ? surface.crest : end;
  let f = nearest((surface.starts ??= {})[view] ??= startsOn(surface, view), VIEWS[view].axes, a, b, v1), { u, v } = f;
  for (let k = 0; k < 20; k++) {
    const da = a - f.p[x], db = b - f.p[y], det = f.su[x] * f.sv[y] - f.su[y] * f.sv[x];
    if (Math.hypot(da, db) < 1e-8 || Math.abs(det) < 1e-9) break;
    const du = (da * f.sv[y] - db * f.sv[x]) / det, dv = (db * f.su[x] - da * f.su[y]) / det, cut = Math.min(1, .15 / Math.hypot(du, dv));
    u = clamp(u + du * cut, u0, u1); v = clamp(v + dv * cut, v0, v1); f = surface.frame(u, v);
  }
  return [u, v];
}

// A smooth curve through points [a, b], as points no further apart than `step`.
function curve(points, step = .02) {
  if (points.length === 2) { const n = Math.max(1, Math.ceil(Math.hypot(points[1][0] - points[0][0], points[1][1] - points[0][1]) / step)); return linspace(0, 1, n + 1).map(t => points[0].map((x, k) => x + (points[1][k] - x) * t)); }
  const arc = chordLengths(points), [x, y] = [0, 1].map(k => new CubicSpline1D(arc, points.map(p => p[k])));
  return linspace(0, arc.at(-1), Math.ceil(arc.at(-1) / step) + 1).map(t => [x.eval(t), y.eval(t)]);
}

// An edge of a loop: its name, which decides how it is rolled, and its points.
const drawn = (name, view, points, step) => surface => [name, curve(points, step).map(([a, b]) => place(surface, view, a, b))];
const along = (name, points) => () => [name, points];                     // points given as (u, v)
// A straight run on the sheet's own lines, such as the middle of the car (v = 0).
const straight = (name, [u0, v0], [u1, v1], count = 12) => along(name, linspace(0, 1, count).map(t => [u0 + (u1 - u0) * t, v0 + (v1 - v0) * t]));

// A closed outline with rounded corners, [a, b, radius] each, as edges between the middles of its rounds. All have one name.
function rounded(name, view, corners) {
  const n = corners.length, unit = (p, q) => { const d = [q[0] - p[0], q[1] - p[1]], l = Math.hypot(...d); return d.map(x => x / l); };
  const points = corners.flatMap((c, i) => {
    const [a, b, r] = c, to = unit(c, corners.at(i - 1)), on = unit(c, corners[(i + 1) % n]), turn = Math.PI - Math.acos(clamp(to[0] * on[0] + to[1] * on[1], -1, 1));
    const leg = r * Math.tan(turn / 2), way = unit([0, 0], [to[0] + on[0], to[1] + on[1]]), centre = [a + way[0] * r / Math.cos(turn / 2), b + way[1] * r / Math.cos(turn / 2)];
    const start = [a + to[0] * leg - centre[0], b + to[1] * leg - centre[1]], sign = Math.sign(-to[0] * on[1] + to[1] * on[0]), steps = Math.max(2, Math.ceil(turn / .3));
    const arc = linspace(0, turn, steps + 1).map(x => [centre[0] + start[0] * Math.cos(sign * x) - start[1] * Math.sin(sign * x), centre[1] + start[0] * Math.sin(sign * x) + start[1] * Math.cos(sign * x)]);
    const next = corners[(i + 1) % n], far = Math.hypot(next[0] - a, next[1] - b), steps2 = Math.ceil(far / .03), end = arc.at(-1);
    const back = unit(next, c), turn2 = Math.PI - Math.acos(clamp(back[0] * unit(next, corners[(i + 2) % n])[0] + back[1] * unit(next, corners[(i + 2) % n])[1], -1, 1)), leg2 = next[2] * Math.tan(turn2 / 2);
    const goal = [next[0] + back[0] * leg2, next[1] + back[1] * leg2];
    return [...arc, ...linspace(0, 1, steps2 + 1).slice(1, -1).map(t => [end[0] + (goal[0] - end[0]) * t, end[1] + (goal[1] - end[1]) * t])];
  });
  // Four pieces, so that no edge closes on itself.
  const cut = [0, 1, 2, 3, 4].map(k => Math.round(points.length * k / 4)), ring = [...points, points[0]];
  return [0, 1, 2, 3].map(k => surface => [name, ring.slice(cut[k], cut[k + 1] + 1).map(([a, b]) => place(surface, view, a, b))]);
}

// The smooth curve on the sheet through the points of one edge, as panels.js wants it: at(x) is the frame x metres from its start.
function edgeCurve(surface, [name, uv]) {
  const arc = chordLengths(uv.map(q => surface.frame(...q).p)), [u, v] = [0, 1].map(k => new CubicSpline1D(arc, uv.map(q => q[k])));
  const [u0, u1, v0, v1] = surface.domain;
  const at = x => {
    const a = clamp(u.eval(x), u0, u1), b = clamp(v.eval(x), v0, v1), { p, n, su, sv } = surface.frame(a, b);
    return { u: a, v: b, p, n, t: vNorm(vAdd(vScale(su, u.deriv(x)), vScale(sv, v.deriv(x)))) };
  };
  return { name, surface, length: arc.at(-1), at };
}

// The ends of neighbouring edges are made to meet: each edge starts where the one before it ends.
function close(edges) {
  edges.forEach(([, points], i) => { const last = edges.at(i - 1)[1]; points[0] = last[last.length - 1]; });
  return edges;
}

// A panel: a sheet and its faces, each an outline followed by its holes, each a list of edges.
function panel(surface, faces) {
  return { surface, faces: faces.map(face => face.map(loop => close(loop.map(edge => edge(surface))).map(edge => edgeCurve(surface, edge)))), doorFaces: [] };
}

// Cuts all panels at once, so that joints between them close, and draws them on both sides of the car.
function drawPanels(mesh, panels, styles) {
  const cut = cutPanels(panels, styles);
  for (const [name, { surface, zone, part = 0, coarse = 1 }] of Object.entries(panels)) {
    const before = mesh.curPart; mesh.curPart = part || before;
    mesh.mirrored(() => cut[name].faces.forEach(face => rollEdges(mesh, emitSkin(mesh, surface, face, { zone, coarse }), styles, { zone })));
    mesh.curPart = before;
  }
  return cut;
}

export { along, curve, drawn, drawPanels, panel, place, rounded, straight, nearest, startsOn };
