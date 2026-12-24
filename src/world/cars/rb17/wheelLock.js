// Centre lock of the RB17's wheels, read from studio views 003, 004 and 006: a flush cap in a toothed ring,
// a conical nut with eighteen drive pockets, and a dished collar with ten pads behind a rounded outer ring.
// Millimetres in the frame of wheelLathe.js.
import { ZONE } from '../../carslot.js';
import { linspace, vCross, vSub } from './cad.js';
import { MM, band, evenly, heightOf, polar, section, turn, welder } from './wheelLathe.js';

// Levels of the outer ring and of the cap.
const LOCK = {
  front: { ring: 118, cap: 123 },
  rear: { ring: 104.5, cap: 112.5 },
};
const TEETH = 28, POCKETS = 18, PADS = 10;

// Slope of the nut from the cap out to its edge, and the dish of the collar from the seat out to the ring.
const nutSection = cap => section([[35.9, cap - 3.9], [42, cap - 6.2, 16, 1], [49, cap - 11.4, 9, 2], [52.6, cap - 16.4]]);
const collarSection = ring => section([[52.4, ring - 15.7], [59, ring - 13.4, 12, 1], [69.2, ring - 3.9]]);

// Outline of a pocket of the nut: [across, distance from the axle].
const POCKET = [[4.2, 51.2], [-4.2, 51.2], [-5.9, 49.4], [-6, 45], [-5.1, 42.1], [-2.9, 40.8], [2.9, 40.8], [5.1, 42.1], [6, 45], [5.9, 49.4]];

function pointOn(section) {
  const height = heightOf(section);
  return (r, phi) => {
    const { a, slope } = height(r);
    return { p: polar(r, phi, a), n: [-slope * Math.cos(phi), 1, -slope * Math.sin(phi)] };
  };
}

// Closed row of vertices round a spot at radius `r0`. The points are [r, angle from that spot].
function loopRound(r0, points, put) {
  const row = points.map(([r, phi]) => {
    const at = Math.atan2(r * Math.cos(phi) - r0, r * Math.sin(phi)) / (2 * Math.PI);
    return { id: put(r, phi), at: at < -1e-6 ? at + 1 : Math.max(0, at) };
  }).sort((a, b) => a.at - b.at);
  return [...row, { id: row[0].id, at: row[0].at + 1 }];
}

function capAndTeeth(mesh, cap, metal) {
  const up = [0, 1, 0], dark = welder(mesh, ZONE.TRIM), pitch = 2 * Math.PI / TEETH;
  const row = (points, vertex, ao) => points.map(([r, turns]) => ({ id: vertex(polar(r, turns * pitch, cap), up, ao), at: turns }));
  const circle = (r, count) => linspace(.12, .12 + TEETH, count + 1).map(turns => [r, turns]);
  // The gap round the inner disc is toothed on its outer side. It lies in the plane of the cap.
  const disc = circle(26.7, TEETH);
  const saw = [...disc.slice(1).flatMap(([, q]) => [[27.1, q - 1], [29.3, q - .5]]), [27.1, disc.at(-1)[1]]];
  mesh.fan([0, cap * MM, 0], disc.slice(1).map(([r, q]) => polar(r, q * pitch, cap)), up, ZONE.METAL, .95, { closed: true });
  band(mesh, row(disc, dark, .06), row(saw, dark, .06));
  band(mesh, row(saw, metal, .95), row(circle(35.4, 40), metal, .95));
  turn(mesh, section([[35.4, cap], [36.2, cap, .8], [36.2, cap - 5]]), evenly(40), { ao: .93, vertex: metal });
}

function nut(mesh, cap, seat, metal) {
  const rows = nutSection(cap), cone = pointOn(rows), pitch = 2 * Math.PI / POCKETS;
  for (let k = 0; k < POCKETS; k++) pocket(mesh, cone, (k + .25) * pitch, pitch, seat + .5, metal);
  turn(mesh, section([[52.6, rows.at(-1).a], [52.6, seat - .5]]), evenly(36), { ao: .4, vertex: metal });
}

// One share of the cone, `pitch` wide about the angle `middle`, with its pocket sunk to the level `floor`.
function pocket(mesh, cone, middle, pitch, floor, metal) {
  const cell = [[35.9, -.5], [35.9, 0], [35.9, .5], [44, .5], [52.6, .5], [52.6, 0], [52.6, -.5], [44, -.5]].map(([r, f]) => [r, f * pitch]);
  const spots = POCKET.map(([x, y]) => [Math.hypot(x, y), Math.atan2(x, y)]), count = spots.length;
  const face = (r, phi) => { const { p, n } = cone(r, middle + phi); return metal(p, n, .9); };
  band(mesh, loopRound(46, cell, face), loopRound(46, spots, face));
  const top = spots.map(([r, phi]) => cone(r, middle + phi).p), foot = spots.map(([r, phi]) => polar(r, middle + phi, floor));
  const wall = (points, i, ao) => metal(points[i], vCross([0, 1, 0], vSub(foot[(i + 1) % count], foot[(i + count - 1) % count])), ao);
  spots.forEach((_, i) => { const j = (i + 1) % count; mesh.quad(wall(top, i, .7), wall(top, j, .7), wall(foot, j, .2), wall(foot, i, .2)); });
  mesh.fan(polar(46, middle, floor), foot, [0, 1, 0], ZONE.TRIM, .12, { closed: true });
}

// Outline of a pad that fills its share of the collar but for a gap, `grow` wider all round. Points [r, angle from its middle].
function padOutline(grow) {
  const lo = 55.4 - grow, hi = 67.8 + grow, corner = 2 + grow, side = r => Math.PI / PADS - (1.5 - grow) / r;
  // A rounded corner: the end it lies at (1 outside), the side it lies on, and the angle where it starts, in degrees.
  const round = (r, end, hand, from) => [0, 45, 90].map(q => {
    const t = (from + q) * Math.PI / 180, at = r - end * corner + corner * Math.sin(t);
    return [at, hand * (side(at) - corner / at) + corner * Math.cos(t) / at];
  });
  return [
    ...round(hi, 1, 1, 0), ...[.5, 0, -.5].map(f => [hi, f * side(hi)]), ...round(hi, 1, -1, 90),
    ...round(lo, -1, -1, 180), ...[-.4, .4].map(f => [lo, f * side(lo)]), ...round(lo, -1, 1, 270),
  ];
}

// Ten pads lie in the collar, each in a dark gap of just under a millimetre.
function pads(mesh, ring, metal) {
  const dish = pointOn(collarSection(ring)), dark = welder(mesh, ZONE.TRIM), half = Math.PI / PADS, r0 = 61.5;
  const wide = padOutline(.45), narrow = padOutline(-.45);
  const cell = [[r0, 1], [69.2, 1], [69.2, .5], [69.2, 0], [69.2, -.5], [69.2, -1], [r0, -1], [52.4, -1], [52.4, -1 / 3], [52.4, 1 / 3], [52.4, 1]].map(([r, f]) => [r, f * half]);
  for (let k = 0; k < PADS; k++) {
    const middle = -Math.PI / 2 + 2 * half * k;
    const on = (vertex, ao) => (r, phi) => { const { p, n } = dish(r, middle + phi); return vertex(p, n, ao); };
    band(mesh, loopRound(r0, cell, on(metal, .82)), loopRound(r0, wide, on(metal, .82)));
    band(mesh, loopRound(r0, wide, on(dark, .08)), loopRound(r0, narrow, on(dark, .08)));
    const chain = keep => narrow.filter(([r]) => keep(r)).sort((a, b) => a[1] - b[1]).map(([r, phi]) => ({ id: on(metal, .86)(r, phi), at: phi }));
    band(mesh, chain(r => r < r0), chain(r => r > r0));
  }
}

function addCentreLock(mesh, isRear) {
  const { ring, cap } = isRear ? LOCK.rear : LOCK.front, metal = welder(mesh, ZONE.METAL);
  capAndTeeth(mesh, cap, metal);
  nut(mesh, cap, ring - 15.6, metal);
  pads(mesh, ring, metal);
  turn(mesh, section([[68.9, ring - 4.6], [70.2, ring, 1.4, 2], [73.2, ring - .3, 1.4, 2], [73.8, ring - 8.4]]), evenly(60), { ao: .95, vertex: metal });
  // A dark gap separates the ring from the web of the wheel.
  turn(mesh, section([[73.6, ring - 8], [76.6, ring - 8]]), evenly(40), { zone: ZONE.TRIM, ao: .2 });
}

export { addCentreLock };
