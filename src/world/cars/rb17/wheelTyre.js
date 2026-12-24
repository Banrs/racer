// Slick tyres of the RB17. The half section is a chain of arcs fitted to the rings on the side wall in studio views 003
// and 004 and to the outline above the ground in 001 and 009. Millimetres in the frame of wheelLathe.js.
import { ZONE } from '../../carslot.js';
import { lerp, vNorm } from './cad.js';
import { PKG } from './package.js';
import { evenly, polar, turn } from './wheelLathe.js';

const SEGMENTS = 96;
const BULGE = 65, SHOULDER = 37.5;   // radii of the wall at its widest and of the shoulder
// Radius at the widest point, lean of the straight wall above the bulge (radians), radius of the tread across the car,
// and radii of the mould lines round the outer side.
const TYRE = {
  front: { middle: 282, lean: .384, tread: 1500, lines: [266.3, 311.5, 315.9, 320.9] },
  rear: { middle: 284, lean: .297, tread: 1950, lines: [258.6, 284.8, 308.9, 314.3, 320.7] },
};
// Segments along the lower wall, bulge, straight, shoulder and tread.
const OUTSIDE = [2, 2, 1, 5, 2], INSIDE = [1, 1, 1, 3, 1];
const LINE = { half: .8, tilt: .45 };   // a mould line is a shallow groove; turn of the normal at its edges
// Seams of the mould run from the last line across the shoulder: soft ribs sunk into the rubber at their edges and both ends.
const SEAM = { count: 60, reach: 45, half: 1.1, height: .2, sunk: .25, tilt: .8 };

// Pieces from the rim to the crown, each tangent to the next. Angles are those of the outward normal, from the axle
// towards the tread. A place is the distance along the section from the rim.
function halfSection({ middle, lean, tread }, { sectionHalfW, radius, rimFlangeR, rimHalfW }) {
  const widest = sectionHalfW * 1e3, crown = radius * 1e3, bead = { a: rimHalfW * 1e3 - 4.6, r: rimFlangeR * 1e3 - .4, na: .6, nr: -.8, ao: .45 };
  const arc = (a, r, size, from, to) => ({ span: size * (to - from), at: f => {
    const q = lerp(from, to, f), na = Math.cos(q), nr = Math.sin(q);
    return { a: a + size * na, r: r + size * nr, na, nr, ao: Math.min(.97, .97 + .16 * q) };
  } });
  const tuck = widest - bead.a - 2.5, drop = middle - bead.r - 1.4, lower = (tuck ** 2 + drop ** 2) / (2 * tuck);
  const na = Math.cos(lean), nr = Math.sin(lean), foot = [widest - BULGE * (1 - na), middle + BULGE * nr], hub = crown - tread;   // hub: centre of the tread's arc
  // The shoulder touches the straight wall and, from inside, the tread, whose centre lies in the middle of the tyre.
  const a = foot[0] - SHOULDER * na, r = foot[1] - SHOULDER * nr - hub, back = r * na - a * nr;
  const straight = Math.sqrt(back ** 2 - a ** 2 - r ** 2 + (tread - SHOULDER) ** 2) - back;
  const centre = [a - straight * nr, r + straight * na], edge = Math.atan2(centre[1], centre[0]);
  const pieces = [
    arc(widest - lower, middle, lower, -Math.asin(drop / lower), 0),
    arc(widest - BULGE, middle, BULGE, 0, lean),
    { span: straight, at: f => ({ a: foot[0] - straight * f * nr, r: foot[1] + straight * f * na, na, nr, ao: .97 }) },
    arc(centre[0], centre[1] + hub, SHOULDER, lean, edge),
    arc(0, hub, tread, edge, Math.PI / 2),
  ];
  const ends = pieces.reduce((sum, { span }) => [...sum, sum.at(-1) + span], [0]);
  const at = t => { const i = Math.max(0, ends.findIndex(end => t <= end) - 1); return pieces[i].at((t - ends[i]) / pieces[i].span); };
  const stations = steps => [0, ...steps.flatMap((n, i) => Array.from({ length: n }, (_, k) => lerp(ends[i], ends[i + 1], (k + 1) / n)))];
  const placeOf = level => {
    let lo = 0, hi = ends.at(-1);
    for (let k = 0; k < 30; k++) { const t = (lo + hi) / 2; if (at(t).r < level) lo = t; else hi = t; }
    return lo;
  };
  return { at, bead, stations, placeOf };
}

// The whole section from the outer to the inner bead.
function tyreSection({ at, bead, stations }, lines) {
  const turned = ({ nr, na }, q) => [nr * Math.cos(q) - na * Math.sin(q), na * Math.cos(q) + nr * Math.sin(q)];
  const groove = t => {
    const p = at(t - LINE.half), q = at(t + LINE.half), [nr, na] = turned(q, -LINE.tilt);
    return [{ ...p, sharp: turned(p, LINE.tilt) }, { ...q, nr, na, sharp: [q.nr, q.na] }];
  };
  const smooth = stations(OUTSIDE).filter(t => lines.every(line => Math.abs(t - line) > 3)).map(t => [t, [at(t)]]);
  const outside = [...smooth, ...lines.map(t => [t, groove(t)])].sort((p, q) => p[0] - q[0]).flatMap(([, rows]) => rows);
  const inner = p => ({ ...p, a: -p.a, na: -p.na, ao: p.ao * .92 });
  return [bead, ...outside, ...stations(INSIDE).slice(0, -1).reverse().map(t => inner(at(t))), inner(bead)];
}

function addSeams(mesh, places) {
  const facet = 2 * Math.PI / SEGMENTS, { half, height, sunk, tilt } = SEAM;
  // The turned tyre is a polygon: its flats lie up to 0.2 mm inside the circle.
  const flat = phi => Math.cos(facet / 2) / Math.cos(phi % facet - facet / 2);
  for (const middle of evenly(SEAM.count).map(phi => phi + Math.PI / SEAM.count)) {
    const c = Math.cos(middle), s = Math.sin(middle), rows = places.map(({ a, r, nr, na, ao }, i) => [-1, 0, 1].map(side => {
      const phi = middle + side * half / r, lift = side || i % (places.length - 1) === 0 ? -sunk : height;
      return mesh.v(polar(r * flat(phi) + nr * lift, phi, a + na * lift), vNorm([nr * c - s * side * tilt, na, nr * s + c * side * tilt]), ZONE.TYRE, ao);
    }));
    for (let i = 1; i < rows.length; i++) for (const k of [0, 1]) mesh.quad(rows[i - 1][k], rows[i - 1][k + 1], rows[i][k + 1], rows[i][k]);
  }
}

function addTyre(mesh, isRear) {
  const tyre = isRear ? TYRE.rear : TYRE.front, half = halfSection(tyre, isRear ? PKG.tyreR : PKG.tyreF), lines = tyre.lines.map(half.placeOf);
  turn(mesh, tyreSection(half, lines), evenly(SEGMENTS), { zone: ZONE.TYRE, ao: row => row.ao });
  const last = lines.at(-1) + LINE.half, across = half.stations(OUTSIDE).filter(t => t > last && t < last + SEAM.reach);
  addSeams(mesh, [last, ...across].map(half.at));
}

export { addTyre };
