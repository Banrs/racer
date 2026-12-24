// Curves and fine details for the carbon parts of the car's front and sides. Car frame [s aft, w right, h up], metres.
import { TAU, chordLengths, columns, cubicPts, emitLattice, lerp, linspace, pchipPts, vAdd, vCross, vLen, vNorm, vScale, vSub } from './cad.js';
import { heading } from './rearShapes.js';
import { ZONE } from '../../carslot.js';

// The point at the distance d from p along n.
const offset = (p, n, d) => vAdd(p, vScale(n, d));
// Between two lists of numbers of the same length.
const mix = (a, b, t) => a.map((x, k) => lerp(x, b[k], t));
const closeRing = ring => [...ring, ring[0]];

// The curve y(x), in metres, through a table of [x, y] in mm.
const mmCurve = rows => columns(rows, pchipPts, 1000)[0];

// A curve through rows of numbers whose first three are a place. The parameter is the length along those places; `per` is the
// number of table units to a metre.
function curveThrough(rows, per = 1000, spline = cubicPts) {
  const points = rows.map(row => row.map(x => x / per)), along = chordLengths(points.map(p => p.slice(0, 3)));
  const parts = points[0].map((_, k) => spline(points.map((p, i) => [along[i], p[k]])));
  return Object.assign(t => parts.map(c => c.eval(t)), { along, end: along.at(-1) });
}

// Joint between two mouldings: a dark line along points { p, n } of a skin, 1 mm wide and just clear of it.
function addJoint(mesh, line, part) {
  const HALF = .0005, CLEAR = .0008;
  emitLattice(mesh, line.map(({ p, n }, i) => {
    const across = vNorm(vCross(n, heading(line[i - 1]?.p, p, line[i + 1]?.p))), middle = offset(p, n, CLEAR);
    return [-HALF, HALF].map(d => ({ p: offset(middle, across, d), n }));
  }), { zone: ZONE.TRIM, ao: .25, part });
}

// Flat dark head of 8.5 mm on the skin at { p, n }.
function addBolt(mesh, { p, n }) {
  const RADIUS = .00425, CLEAR = .0009, SIDES = 18;
  const u = vNorm(vCross(n, [0, 0, 1])), v = vCross(n, u), centre = offset(p, n, CLEAR);
  const rim = linspace(0, TAU, SIDES + 1).slice(0, -1).map(a => vAdd(centre, vAdd(vScale(u, RADIUS * Math.cos(a)), vScale(v, RADIUS * Math.sin(a)))));
  mesh.mirrored(() => mesh.fan(centre, rim, n, ZONE.TRIM, .15, { closed: true }));
}

// Fewest points { p, n } of a line that stay within `sag` of the whole of it.
function thinned(line, sag) {
  const kept = (a, b) => {
    const chord = vSub(line[b].p, line[a].p);
    let worst = sag, at = 0;
    for (let i = a + 1; i < b; i++) {
      const away = vLen(vCross(vSub(line[i].p, line[a].p), chord)) / vLen(chord);
      if (away > worst) { worst = away; at = i; }
    }
    return at ? [...kept(a, at), at, ...kept(at, b)] : [];
  };
  return [0, ...kept(0, line.length - 1), line.length - 1].map(i => line[i]);
}

export { addBolt, addJoint, closeRing, curveThrough, mix, mmCurve, offset, thinned };
