// The mirrors on their swan necks (001 to 008, 011, 012): a flat blade with a round back stands on the bonnet, bends outboard and
// opens into a pod. Its back widens into the pod's flat rear face, and the glass sits deep in that. Car frame [s aft, w right, h up]
// in metres.
import { ZONE } from '../../carslot.js';
import { TAU, analyticSurface, chordLengths, clamp, columns, cubicPts, emitLattice, emitSurface, lerp, linspace, sstep5, vAdd, vCross, vDot, vLerp, vNorm, vScale, vSub } from './cad.js';
import { closeRing, mix, offset } from './carbonDetails.js';
import { panelFrame } from './body.js';

// From the foot to the tip, mm: breadth and height of the middle, half thickness, aft edge, front edge, and how far the aft edge
// stands outboard of the front one. Solved together from the outlines in 001 to 007, 011 and 012, which they meet within 1 mm.
// Below h 710 both edges run on straight, and as far apart seen from ahead, down to the hollow of the foot (002, 003, 004, 007, 012).
const SECTIONS = [
  [828.9, 681.0, 5.7, -893.6, -972.3, 10.3], [830.6, 688.0, 5.8, -892.4, -968.7, 10.1], [835.9, 707.9, 5.9, -888.3, -958.5, 9.6],
  [840.3, 723.8, 5.9, -885.2, -950.1, 9.1], [845.5, 743.4, 5.7, -881.4, -940.0, 8.1], [851.6, 761.9, 5.5, -876.7, -930.6, 6.5],
  [859.3, 774.2, 7.0, -872.9, -923.8, 5.8], [868.8, 781.5, 10.5, -869.6, -919.3, 4.0], [882.4, 787.0, 15.3, -865.4, -915.3, 1.1],
  [904.1, 790.2, 21.3, -858.6, -913.3, 0], [921.8, 791.0, 25.2, -853.0, -912.3, 0], [952.5, 791.8, 29.2, -843.2, -909.3, 0],
  [985.2, 792.2, 30.2, -832.9, -904.0, 0], [1014.9, 793.6, 26.6, -823.7, -888.3, 0], [1026.1, 794.8, 23.3, -820.6, -874.8, 0],
  [1033.4, 795.3, 19.8, -818.6, -863.1, 0], [1042.6, 795.1, 9.4, -816.3, -836.3, 0], [1044.4, 795.1, 0, -815.9, -815.9, 0],
];
// u runs along the middle line; its steps shrink towards the tip, which so gets a round end.
const spine = (() => {
  const rows = SECTIONS.map(row => row.map(x => x / 1000)), along = chordLengths(rows.map(row => row.slice(0, 2)));
  const us = along.map(d => 1 - Math.sqrt(Math.max(0, 1 - d / along.at(-1))));
  return rows[0].map((_, k) => cubicPts(rows.map((row, i) => [us[i], row[k]]), null, k < 2 ? 0 : null));
})();
const [breadth, height] = spine;
const TIP = .99995; // the middle line has no direction beyond it
// The two corners of the aft end are rounds: of radius EDGE in the pod, with the flat rear face between them. Down through the bend
// they grow together into the back of the blade, which is crowned over its whole breadth (006, 007, 011) and so deep that 003 and 004
// show 2 to 3 mm of it from the side: shares of the half thickness that a corner takes across the blade and along the car.
const EDGE = .0018, BACK = { wide: .94, deep: .7 };

// The section at u: the numbers of SECTIONS there, the size of its aft corners across the blade and along the car, and the direction
// across the blade.
function section(u) {
  const x = Math.min(u, TIP), dw = breadth.deriv(x), dh = height.deriv(x), l = Math.hypot(dw, dh);
  const [w, h, r, fin, nose, toe] = spine.map(q => q.eval(u));
  const pod = sstep5(.846, .885, w), corner = share => lerp(share * r, Math.min(EDGE, .45 * r), pod);
  return { w, h, r: Math.max(0, r), fin, nose, toe, wide: corner(BACK.wide), deep: corner(BACK.deep), across: [0, -dh / l, dw / l] };
}

// The two faces of a section from the front edge to the corner of the aft end, as control points: share of the chord, share of the
// half thickness. The front edge of the pod lies high, and the pod is leaner below than above: 004 and 012 see its lower front
// from the side and from ahead. Its front edge is narrow inboard, where it runs on from the blade's, and round outboard.
const NOSE = .233, SOFT = [.19, .30];
const BLADE = [[0, 0], [0, .75], [.15, 1.08], [.45, 1.04], [.80, 1], [1, 1]];
const ABOVE = [[.10, .823], [.42, 1.119], [.80, 1.061], [1, 1]], BELOW = [[.10, .677], [.42, .758], [.80, 1.001], [1, 1]];
// Bezier curve through any number of control points.
const curve = (points, t) => (points.length === 1 ? points[0] : curve(points.slice(1).map((p, i) => mix(points[i], p, t)), t));

function face(w, side, t) {
  const pod = sstep5(.841, .897, w), soft = lerp(...SOFT, sstep5(.930, 1.010, w));
  const podFace = [[0, side * NOSE], [0, side * NOSE + soft], ...(side > 0 ? ABOVE : BELOW)];
  return curve(BLADE.map((p, i) => mix(p, podFace[i], pod)), t);
}

// The skin at u. q runs round the section, negative on the upper and inboard side: to 1 along the face, to 2 round the corner, to
// 3 across the rear face up to the opening, or to the middle where there is none.
function shell(u, q) {
  const { w, h, r, fin, nose, toe, wide, deep, across } = section(clamp(u, 0, 1)), side = q > 0 ? -1 : 1, t = Math.abs(q);
  const [x, y] = face(w, side, Math.min(t, 1)), turn = clamp(t - 1, 0, 1) * Math.PI / 2;
  const s = Math.min(lerp(nose, fin - deep, x) + deep * Math.sin(turn), fin);
  const up = t > 2 ? lerp(side * (r - wide), seam(u, side), t - 2) : side * (r * y - wide * (1 - Math.cos(turn)));
  return offset([s, w + toe * ((s - nose) / Math.max(fin - nose, 1e-6) - .45), h], across, up);
}

// ---- Opening ----------------------------------------------------------------------------------------------------------
// Along the pod's middle line: height of the opening's middle above that line, and the shape of its half height, from 006, 007 and
// 011. Both ends close with an upright tangent.
const FROM = .8834, TO = 1.0406;
const [middle, fullness] = columns([
  [FROM, 0, .360], [.8865, 0, .385], [.8913, 0, .368], [.8991, -.0004, .340], [.9117, -.0004, .325], [.9305, .0003, .327],
  [.9541, .0007, .338], [.9777, .0006, .362], [1.0013, .0007, .388], [1.0186, .0013, .422], [1.0311, .0017, .475], [TO, .0020, .545],
]);
// Place u along the middle line at the breadth w.
function uAt(w) {
  let low = 0, high = 1;
  for (let i = 0; i < 35; i++) {
    const u = (low + high) / 2;
    if (breadth.eval(u) < w) low = u; else high = u;
  }
  return (low + high) / 2;
}
const MOUTH = [uAt(FROM), uAt(TO)];

// Distance of the opening's edge from the middle of the section. Beyond its two ends both halves of the rear face meet in a line.
function seam(u, side) {
  const w = breadth.eval(clamp(u, ...MOUTH)), half = fullness.eval(w) * Math.sqrt(Math.max(0, (w - FROM) * (TO - w)));
  return (middle.eval(w) + side * half) * (u > MOUTH[1] ? section(u).r / section(MOUTH[1]).r : 1);
}

// The rear face at the edge of the opening.
function brim(u, side) {
  const d = 1e-4, along = vSub(shell(Math.min(u + d, 1), -2 * side), shell(u - d, -2 * side));
  return { p: shell(u, -3 * side), n: vNorm(vCross(along, section(u).across)) };
}

// The glass is one convex face, turned towards the driver. `lift`: this far in front of it.
const MIRROR_RADIUS = 1.8, GLASS = { s: -.8527, w: .964, h: .793, toe: .280, tilt: .10 };
function glass(w, h, lift = 0) {
  const x = w - GLASS.w, y = h - GLASS.h;
  return {
    p: [GLASS.s + GLASS.toe * x - GLASS.tilt * y - (x * x + y * y) / (2 * MIRROR_RADIUS) + lift, w, h],
    n: vNorm([1, x / MIRROR_RADIUS - GLASS.toe, GLASS.tilt + y / MIRROR_RADIUS]),
  };
}

// From the opening inwards: the rolled lip, its wall, a dark joint and the glass. (The second frame that 006, 007 and 011 seem to
// show inside the joint is the wall, mirrored in the glass: the patch of light on it in 011 has its image there.)
function addOpening(mesh) {
  const edge = [...PANE.map(u => brim(u, 1)), ...PANE.slice(1, -1).reverse().map(u => brim(u, -1))], count = edge.length, LIP = .0013;
  const inward = edge.map(({ n }, i) => vNorm(vCross(vSub(edge[(i + 1) % count].p, edge.at(i - 1).p), n)));
  // The lip where it has turned by the angle a.
  const roll = a => edge.map(({ p, n }, i) => ({
    p: vAdd(p, vAdd(vScale(inward[i], LIP * Math.sin(a)), vScale(n, LIP * (Math.cos(a) - 1)))),
    n: vAdd(vScale(n, Math.cos(a)), vScale(inward[i], Math.sin(a))),
  }));
  const lip = roll(Math.PI / 2);
  // A ring in front of the glass, `inset` inside the lip.
  const ring = (inset, lift) => lip.map(({ p }, i) => { const [, w, h] = offset(p, inward[i], inset); return glass(w, h, lift); });
  const band = (from, to, zone, ao) => emitLattice(mesh, [from, to].map(closeRing), { zone, ao: (_, i) => ao[i], flip: true, mirror: false });

  const turns = [0, .55, 1.1, Math.PI / 2];
  for (let i = 1; i < turns.length; i++) band(roll(turns[i - 1]), roll(turns[i]), ZONE.PAINT, [1, .97]);
  const wallEnd = ring(.0009, .0004);
  band(lip, wallEnd.map(({ p }, i) => ({ p, n: inward[i] })), ZONE.PAINT, [.97, .85]);
  band(wallEnd, ring(.0017, .0002), ZONE.TRIM, [.15, .15]);

  const pane = ring(.0016, 0), scaled = k => pane.map(({ p }) => glass(lerp(GLASS.w, p[1], k), lerp(GLASS.h, p[2], k)));
  for (const [outer, inner] of [[1, .7], [.7, .35]]) band(scaled(outer), scaled(inner), ZONE.MIRROR, [1, 1]);
  const [hub, ...rim] = [glass(GLASS.w, GLASS.h), ...scaled(.35)].map(({ p, n }) => mesh.v(p, n, ZONE.MIRROR, 1));
  rim.forEach((id, i) => mesh.tri(hub, id, rim[(i + 1) % count]));
}

const HALF = [...linspace(0, 1, 10), 1.25, 1.5, 1.75, 2, 3], MERIDIAN = [...HALF.slice(1).reverse().map(q => -q), ...HALF];
const PANE = linspace(0, Math.PI, 31).map(a => uAt(lerp(FROM, TO, .5 - .5 * Math.cos(a))));
const STATIONS = [...linspace(0, PANE[0], 21), ...PANE.slice(1), ...linspace(PANE.at(-1), 1, 7).slice(1)];
function addPod(mesh) {
  emitSurface(mesh, analyticSurface(shell), STATIONS, MERIDIAN, { zone: ZONE.PAINT });
  mesh.mirrored(() => addOpening(mesh));
}

// ---- Foot -------------------------------------------------------------------------------------------------------------

// An egg on the bonnet, from which a hollow leads up into the blade. a: angle from its aft end, over the inboard side.
const EGG = { s: -.9403, w: .8273, length: .0567, breadth: .0168, taper: .22, lean: .0045 }, RISE = .0007;
function egg(a, grow = 0) {
  const c = Math.cos(a);
  return [EGG.s + (EGG.length + grow) * c, EGG.w + EGG.lean * c - (EGG.breadth + grow) * (1 - EGG.taper * c) * Math.sin(a)];
}
function onBonnet([s, w], lift) {
  const { p, n } = panelFrame('bonnet', s, w);
  return { p: offset(p, n, lift), n };
}

// The angle, from the aft end over one side (1 outboard, -1 inboard), at which the way out from a point on the bonnet crosses the egg.
function crossing([s, w], n, side) {
  let low = -.5, high = Math.PI / 2;
  for (let i = 0; i < 30; i++) {
    const a = (low + high) / 2, [x, y] = egg(-side * a);
    if (side * ((x - s) * n[1] - (y - w) * n[0]) > 0) low = a; else high = a;
  }
  return low;
}

// The blade's line q where it starts, at u = 0: its point p, normal n and own direction up, and where that leads on the bonnet.
const BLADE_SKIN = analyticSurface(shell);
function bladeLine(q) {
  const { p, n } = BLADE_SKIN.frame(0, q), up = vNorm(vSub(shell(2e-4, q), p));
  return { q, p, n, up, foot: offset(p, up, (onBonnet(p, 0).p[2] - p[2]) / up[2]) };
}

// The angle at which a line of the blade reaches the egg. From the round back it goes there straight out from the blade, so that the
// back ends in the egg's round end; from the faces abreast of its start, and further ahead the nearer it is to the front edge.
function reach({ q, p, n, foot }) {
  const side = q < 0 ? -1 : 1, { nose, fin, deep } = section(0), corner = bladeLine(side);
  const share = Math.acos(clamp((fin - deep - p[0]) / (fin - deep - nose), 0, 1)) / (Math.PI / 2);
  const a = Math.abs(q) > 1 ? crossing(foot, n, side) : lerp(Math.PI, crossing(corner.foot, corner.n, side), share);
  return side < 0 ? a : TAU - a;
}

// All lines of the foot, each with its angle a and its seat { p, n } on the blade's edge. There are more than the blade has, most of
// them round its back, where the egg is tightest; the seats of the added ones lie on the straight edges of the blade's triangles.
function footLines() {
  const complete = (line, seat) => ({ ...line, a: reach(line), seat });
  return MERIDIAN.flatMap((q, j) => {
    const to = bladeLine(q);
    if (!j) return [complete(to, to)];
    const from = bladeLine(MERIDIAN[j - 1]), part = Math.max(Math.abs(q), Math.abs(from.q)), pieces = part > 2 ? 1 : part > 1 ? 4 : 2;
    return linspace(0, 1, pieces + 1).slice(1).map(t => {
      const seat = { p: vLerp(from.p, to.p, t), n: vNorm(vLerp(from.n, to.n, t)) };
      return complete(bladeLine(lerp(from.q, q, t)), seat);
    });
  });
}

function addFoot(mesh) {
  const lines = footLines();
  const hollows = lines.map(({ a, up, p: end }) => {
    const { p, n } = onBonnet(egg(a), RISE), length = vDot(vSub(end, p), n) / vDot(up, n);
    return [p, vLerp(p, offset(end, up, -length), .73), offset(end, up, -.75 * length), end];
  });
  const levels = [0, .10, .22, .34, .46, .58, .72, .86].map(t => hollows.map(points => curve(points, t)));
  emitLattice(mesh, [...levels, lines.map(line => line.seat)], { zone: ZONE.PAINT });
  // Its edge, and the fine joint round it.
  const outline = (grow, lift) => lines.map(({ a }) => onBonnet(egg(a, grow), lift));
  const edge = [[0, RISE], [.0003, RISE - .0003], [.0003, -.0008]].map(([grow, lift]) => outline(grow, lift).map(q => q.p));
  emitLattice(mesh, edge, { zone: ZONE.PAINT, ao: (_, i) => [1, .8, .4][i], flip: true });
  emitLattice(mesh, [.0002, .0009].map(grow => outline(grow, .00022)), { zone: ZONE.TRIM, ao: .25 });
}

function addMirrors(mesh) {
  addPod(mesh);
  addFoot(mesh);
}

export { MIRROR_RADIUS, addMirrors };
