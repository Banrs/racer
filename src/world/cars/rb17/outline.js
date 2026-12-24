// Outlines on a moulded skin: smooth lines through a few measured points, joints of an even width on the slope, and panels
// cut to them with rolled edges. A surface has frame(s, w); a line is a list of [s, w] in metres, a loop has a tag on every
// segment as well: [s, w, tag].
import { chordLengths, clamp, cubicPts, emitTrimFlange, linspace, sdfPolygon, vAdd, vCross, vDot, vLen, vNorm, vScale, vSub } from './cad.js';
import { emitSkin } from './panels.js';

const SAG = .00013, LONGEST = .045;      // how far a chord may leave the line it stands for, and its greatest length
const CRUMB = .0012;                     // points closer than this to a crossing of two loops are left out
const flat = ([s, w], [t, x]) => Math.hypot(t - s, x - w);

// A smooth line through points in mm. An `even` line goes on across the centre line of the car, a `closed` one ends where it starts.
// It is drawn on past its ends, by the points that follow there, so that it has the right direction at them.
const BEYOND = 4;
function through(points, { even = false, closed = false, step = .0015 } = {}) {
  const line = points.map(p => p.map(x => x / 1000)), mirrored = part => part.reverse().map(([s, w]) => [s, -w]);
  const before = closed ? line.slice(-BEYOND) : even && line[0][1] === 0 ? mirrored(line.slice(1, BEYOND + 1)) : [];
  const after = closed ? line.slice(0, BEYOND + 1) : even && line.at(-1)[1] === 0 ? mirrored(line.slice(-BEYOND - 1, -1)) : [];
  const all = [...before, ...line, ...after], arc = chordLengths(all), curve = [0, 1].map(k => cubicPts(all.map((p, i) => [arc[i], p[k]])));
  const from = arc[before.length], to = arc[before.length + line.length - (closed ? 0 : 1)];
  return linspace(from, to, Math.max(3, Math.ceil((to - from) / step))).map(x => curve.map(c => c.eval(x)));
}

// Only the points a line needs, by its curvature on the surface.
function thin(surface, line, sag = SAG, longest = LONGEST) {
  const at = line.map(([s, w]) => surface.frame(s, w).p), keep = [0];
  const fits = (a, b) => {
    const chord = vSub(at[b], at[a]), length = vLen(chord);
    if (length > longest) return false;
    for (let k = a + 1; k < b; k++) {
      const d = vSub(at[k], at[a]);
      if (vLen(vCross(d, chord)) > sag * length) return false;
    }
    return true;
  };
  for (let a = 0; a < line.length - 1;) {
    let b = a + 1;
    while (b + 1 < line.length && fits(a, b + 1)) b++;
    // No crumb at the end of the line.
    if (b < line.length - 1 && line.length - 1 - b < (b - a) / 3) b = Math.ceil((a + line.length - 1) / 2);
    keep.push(b);
    a = b;
  }
  return keep.map(i => line[i]);
}

// A closed loop out of lines that follow one another, [line, tag] each.
function loop(surface, ...runs) {
  return runs.flatMap(([line, tag]) => thin(surface, line).slice(0, -1).map(p => [...p, tag]));
}

// Where the straight pieces a b and c d cross, or null.
function crossing(a, b, c, d) {
  const u = [b[0] - a[0], b[1] - a[1]], v = [d[0] - c[0], d[1] - c[1]], w = [c[0] - a[0], c[1] - a[1]], area = u[0] * v[1] - u[1] * v[0];
  if (Math.abs(area) < 1e-18) return null;
  const x = (w[0] * v[1] - w[1] * v[0]) / area, y = (w[0] * u[1] - w[1] * u[0]) / area;
  return x >= 0 && x <= 1 && y >= 0 && y <= 1 ? [a[0] + x * u[0], a[1] + x * u[1]] : null;
}
// A line cut in two where it first meets another.
function split(line, other) {
  for (let i = 0; i + 1 < line.length; i++) for (let j = 0; j + 1 < other.length; j++) {
    const p = crossing(line[i], line[i + 1], other[j], other[j + 1]);
    if (p) return [[...line.slice(0, i + 1), p], [p, ...line.slice(i + 1)]];
  }
  throw new Error('The lines do not meet');
}
const back = line => line.slice().reverse();

// Move every side of a counterclockwise loop inwards by its own distance along the surface: a number or a function of the tag and the point.
function inset(surface, outline, distance) {
  const by = typeof distance === 'function' ? distance : () => distance, n = outline.length;
  const frames = outline.map(([s, w]) => surface.frame(s, w));
  return outline.map((point, i) => {
    const { p, n: up } = frames[i], last = (i + n - 1) % n, tag = point[2];
    const inward = (from, to) => vNorm(vCross(up, vSub(frames[to].p, frames[from].p)));
    // The sides before and after the point, and how far each moves.
    const a = inward(last, i), b = inward(i, (i + 1) % n), da = by(outline[last][2], point), db = by(tag, point);
    const c = vDot(a, b), q = 1 - c * c;
    const move = q > .02 ? vAdd(vScale(a, (da - c * db) / q), vScale(b, (db - c * da) / q)) : vScale(vNorm(vAdd(a, b)), (da + db) / 2);
    const [s, w] = vAdd(p, move);
    return [s, w, tag];
  });
}

// Two loops that cross in two places: where `a` enters `b` and where it leaves it again, each as the place `at` and how far along the
// loops it lies, `i` and `j`, counted in sides.
function crossings(a, b) {
  const cuts = [], next = (line, i) => line[(i + 1) % line.length], along = (line, i, at) => i + flat(line[i], at) / flat(line[i], next(line, i));
  a.forEach((p, i) => b.forEach((q, j) => {
    const at = crossing(p, next(a, i), q, next(b, j));
    if (at) cuts.push({ at, i: along(a, i, at), j: along(b, j, at) });
  }));
  if (cuts.length !== 2) throw new Error(`Two crossings expected, not ${cuts.length}`);
  // Is `a` inside just after the first?
  const { at, i } = cuts[0], to = next(a, Math.floor(i)), step = 1e-6 / flat(at, to);
  return sdfPolygon(...[0, 1].map(k => at[k] + step * (to[k] - at[k])), b) < 0 ? cuts : cuts.reverse();
}
// The vertices of a loop between two places, without crumbs beside the crossings.
function walk(line, from, to, ends) {
  const n = line.length, last = to > from ? to : to + n, out = [];
  for (let k = Math.floor(from) + 1; k <= last; k++) out.push(line[k % n]);
  return out.filter(p => ends.every(({ at }) => flat(at, p) > CRUMB));
}
const tagAt = (line, place) => line[Math.floor(place)][2];
// Loop `a` without what lies under loop `b`, whose tag the new edge takes.
function subtract(a, b) {
  const ends = crossings(a, b), [enter, leave] = ends, tag = b[0][2];
  const along = back(walk(b, leave.j, enter.j, ends)).map(([s, w]) => [s, w, tag]);
  return [[...leave.at, tagAt(a, leave.i)], ...walk(a, leave.i, enter.i, ends), [...enter.at, tag], ...along];
}
// The part that two loops share.
function intersect(a, b) {
  const ends = crossings(a, b), [enter, leave] = ends;
  return [[...enter.at, tagAt(a, enter.i)], ...walk(a, enter.i, leave.i, ends), [...leave.at, tagAt(b, leave.j)], ...walk(b, leave.j, enter.j, ends)];
}

// A polygon in mm with rounded corners [s, w, radius], tagged all round.
function rounded(corners, tag) {
  const n = corners.length;
  return corners.flatMap(([s, w, r], i) => {
    const toward = ([t, x]) => { const d = [t - s, x - w], length = Math.hypot(...d); return d.map(y => y / length); };
    const a = toward(corners[(i + n - 1) % n]), b = toward(corners[(i + 1) % n]), turn = Math.PI - Math.acos(clamp(a[0] * b[0] + a[1] * b[1], -1, 1));
    const middle = [a[0] + b[0], a[1] + b[1]], length = Math.hypot(...middle), leg = r * Math.tan(turn / 2);
    const centre = [s, w].map((x, k) => x + middle[k] / length * r / Math.cos(turn / 2));
    const start = Math.atan2(w + a[1] * leg - centre[1], s + a[0] * leg - centre[0]), way = Math.sign(-a[0] * b[1] + a[1] * b[0]);
    return linspace(0, turn, 2 + Math.ceil(turn * Math.sqrt(r) * 1.1)).map(x => {
      const angle = start + way * x;
      return [(centre[0] + r * Math.cos(angle)) / 1000, (centre[1] + r * Math.sin(angle)) / 1000, tag];
    });
  });
}

// A band along a line, `half` its width to either side, its ends square with rounded corners.
function band(surface, line, half, radius, tag) {
  const arc = chordLengths(line.map(([s, w]) => surface.frame(s, w).p)), length = arc.at(-1);
  const [s, w] = [0, 1].map(k => cubicPts(line.map((p, i) => [arc[i], p[k]])));
  // Drawn straight first, [along, aside]: the two corners at the start and at the end, and points every 20 mm on the sides between them.
  const corners = rounded([[0, -half], [length, -half], [length, half], [0, half]].map(c => [...c, radius].map(x => 1000 * x)), tag), quarter = corners.length / 4;
  const side = linspace(0, length, Math.ceil(length / .02)).slice(1, -1).filter(x => x > radius && x < length - radius);
  const straight = [...corners.slice(0, quarter), ...side.map(x => [x, -half]), ...corners.slice(quarter, 3 * quarter),
    ...back(side).map(x => [x, half]), ...corners.slice(3 * quarter)];
  return straight.map(([x, y]) => {
    const f = surface.frame(s.eval(x), w.eval(x)), ahead = vAdd(vScale(f.su, s.deriv(x)), vScale(f.sv, w.deriv(x)));
    const to = vAdd(f.p, vScale(vNorm(vCross(f.n, ahead)), y));
    return [to[0], to[1], tag];
  });
}

// The stretches of a loop with one edge style, each with the point that ends it. `edges` gives the style of a tag.
function* runs(points, edges) {
  const n = points.length, style = i => edges[points[i % n].tag];
  const start = points.findIndex((_, i) => style(i) !== style(i + n - 1));
  if (start < 0) {
    if (style(0)) yield { closed: true, pts: points, style: style(0) };
    return;
  }
  for (let from = start, to = from; from < start + n; from = to) {
    while (to < start + n && style(to) === style(from)) to++;
    if (style(from)) yield { closed: false, pts: Array.from({ length: to - from + 1 }, (_, k) => points[(from + k) % n]), style: style(from) };
  }
}

// One half of a panel cut to its outlines, with rolled edges by tag. Returns its loops.
function panel(mesh, surface, { outer, holes = [] }, { zone, ao, flip, pitch, edges = {} }) {
  const loops = emitSkin(mesh, surface, { outer, holes }, { zone, ao, flip, pitch });
  for (const { pts } of loops) for (const { style, ...run } of runs(pts, edges)) emitTrimFlange(mesh, surface, run, { ...style, mirror: false });
  return loops;
}

export { back, band, inset, intersect, loop, panel, rounded, runs, split, subtract, thin, through };
