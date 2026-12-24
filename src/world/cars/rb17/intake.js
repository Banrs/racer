// The roof intake: the front of the duct with its lip, down to where it runs out on the roof. It is one moulding with the roof;
// the engine cover follows behind the joint. Car frame [s aft, w right, h up] in metres.
import { ZONE } from '../../carslot.js';
import { chordLengths, clamp, cubicPts, emitLattice, lerp, linspace, sstep, sstep5, vAdd, vCross, vDot, vLen, vLerp, vNorm, vScale, vSub } from './cad.js';
import { skin } from './canopySkin.js';
import { JOINT, WAIST, WIDE, crown, duct, landing, rise, run } from './ductShape.js';
import { back } from './outline.js';

const GAP = .0011, EDGE = .0004;             // open joint between the roof and the engine cover, and the radius of its edges
const FRONT = JOINT - GAP / 2 - EDGE;

// ---- The mouth -----------------------------------------------------------------------------------------------------------
// It is cut off by a plane that leans back (004). Inside its lip it measures 219 by 79 mm (002, 003, 012).
const MOUTH = { s: .0366, h: 1.0195, rise: .0407, half: .1108, lean: .555, power: 2.16 }, LIP = .00145;
const mouthS = h => MOUTH.s + MOUTH.lean * (h - MOUTH.h);
const LOW = MOUTH.h - MOUTH.rise - LIP;      // the lowest point of the lip

// Its rim from the crown to the middle of the lower lip, a from 0 to 1.
function rim(a, grow = 0) {
  const x = Math.sin(a * Math.PI), y = Math.cos(a * Math.PI), n = MOUTH.power, r = (Math.abs(x) ** n + Math.abs(y) ** n) ** (-1 / n);
  const h = MOUTH.h + (MOUTH.rise + grow) * r * y;
  return [mouthS(h), a === 1 ? 0 : (MOUTH.half + grow) * r * x, h];
}
// The rolled lip, from the outer skin at t = 0 to the throat at t = 1.
function rollLip(a, { p, n }) {
  const along = vNorm(vSub(rim(a + .0001), rim(a - .0001))), inside = vNorm(vCross(along, [1, 0, 0])), ahead = vNorm(vCross(n, along));
  const turn = Math.atan2(vDot(inside, ahead), vDot(inside, n)), centre = vSub(p, vScale(n, LIP));
  return t => {
    const angle = t * (turn < 0 ? turn + 2 * Math.PI : turn), normal = vAdd(vScale(n, Math.cos(angle)), vScale(ahead, Math.sin(angle)));
    return { p: vAdd(centre, vScale(normal, LIP)), n: normal };
  };
}

// ---- The form -----------------------------------------------------------------------------------------------------------
// Behind the rim a closed tube with full cheeks swells to the duct. Its underside rolls under and sinks into the hollow of the
// roof (004), on to a narrower neck with upright walls that runs back into the wall of the duct (002, 006, 007). Every body is a
// field: 0 on its skin and about the distance outside it.

// The duct's half width, the height where it is widest and the half width of its wall, carried on ahead of the joint in straight lines.
const widest = s => linspace(.10, WAIST, 116).map(v => duct.frame(s, v).p).reduce((a, b) => (b[1] > a[1] ? b : a));
function carriedOn(pointAt, k) {
  const a = pointAt(JOINT), b = pointAt(JOINT + .03);
  return s => a[k] + (s - JOINT) * (b[k] - a[k]) / (b[0] - a[0]);
}
const width = carriedOn(widest, 1), side = carriedOn(widest, 2), waist = carriedOn(s => duct.frame(s, WAIST).p, 1);

// How soon the tube swells, the powers of its lower half across and down at the joint, how far and how steeply it sinks. In 006 the
// cheek stands 23 mm ahead of the joint from h 1015 to h 1000, then rolls under on a radius of about 25 mm to a corner with the neck at h 985.
const CHEEK = { swell: 4.8, across: 1.6, down: 3.3, sink: .018, slope: .85 };
const NECK = { length: .063, power: 3.4, top: .990, bend: .040 };   // from its front to the joint; above `top` it curves inwards inside the tube
const MEET = .3;                             // share of the way at which the tube begins to draw up to the wall of the duct
const COVE = .036;                           // size of the hollow in the corner between tube and neck; it runs out at the joint

// About how far a point lies outside a superellipse with the half axes a and b and the powers m and n along them.
function offEllipse(x, y, a, b, m, n = m) {
  const u = Math.abs(x) / a, v = Math.abs(y) / b, sum = Math.max(1e-9, u ** m + v ** n), k = 2 / (m + n);
  return (sum ** k - 1) / Math.max(.5 / Math.max(a, b), k * sum ** (k - 1) * Math.hypot(m * u ** (m - 1) / a, n * v ** (n - 1) / b));
}
// Two bodies in one, the corner between them filled where a point lies less than 1 outside both. Power 2 fills it with an arc.
const hollow = (a, b, power) => (a < 1 && b < 1 ? 1 - ((1 - a) ** power + (1 - b) ** power) ** (1 / power) : Math.min(a, b));

// The tube beside a point: t, the share of the way from the rim to the joint, its half width, and the heights of its crown and middle.
function tubeBeside([s, , h]) {
  const over = h - LOW, start = mouthS(LOW + (over + Math.hypot(over, .004)) / 2), t = clamp((s - start) / (JOINT - start), -.02, 1);
  const swell = (toDuct, atLip, power) => toDuct(s) + (atLip - toDuct(start)) * (1 - t) ** power;
  return {
    t, half: swell(width, MOUTH.half + LIP, CHEEK.swell), middle: swell(side, MOUTH.h, 2), top: swell(x => crown.eval(x), MOUTH.h + MOUTH.rise + LIP, 5),
  };
}
// The lowest line of the tube: from the lip it sinks at `slope` by up to `sink` and stays there, hidden in the neck.
const belly = s => LOW - CHEEK.sink * (1 - Math.exp(-Math.max(0, s - mouthS(LOW)) * CHEEK.slope / CHEEK.sink));
function offSwelling([s, w, h], { t, half, middle, top }) {
  if (h > middle) return offEllipse(w, h - middle, half, top - middle, lerp(MOUTH.power, 2.06, t));
  const full = sstep(0, 1, t);
  return offEllipse(w, h - middle, half, middle - belly(s), lerp(MOUTH.power, CHEEK.across, full), lerp(MOUTH.power, CHEEK.down, full));
}
const WALL = duct.frame(JOINT, WAIST).p, ABOVE = duct.frame(JOINT, WAIST - .02).p, LEAN = (ABOVE[1] - WALL[1]) / (ABOVE[2] - WALL[2]);
function offNeck([s, w, h]) {
  const inwards = Math.max(0, h - NECK.top) ** 3 / NECK.bend ** 2;
  return offEllipse(w, Math.max(0, JOINT - s), waist(s) + LEAN * (h - WALL[2]), NECK.length, NECK.power) + inwards;
}

// How far the swelling misses the duct's own section at the joint, by the angle round its middle: along the arch and the wall, the wall
// drawn on down to the deck. Under the tube it stays the same.
const angleRound = ([, w, h], { middle }) => Math.atan2(middle - h, Math.abs(w));
const miss = (() => {
  const section = [...linspace(0, WAIST, 80).map(v => duct.frame(JOINT, v).p), ...linspace(1.2, 2.4, 7).map(k => vLerp(ABOVE, WALL, k))];
  const points = section.map(p => { const beside = tubeBeside(p); return [angleRound(p, beside), offSwelling(p, beside)]; });
  return cubicPts([...points, ...[.8, 1.2, 1.6].map(angle => [angle, points.at(-1)[1]])]);
})();

// Tube and neck in one. The tube draws up to the duct's wall as far down as the fillet leaves it free, so that the corner dies out at the joint.
const aboveRoof = ([s, w, h]) => h - skin.height(s, w);
function offTube(p) {
  const beside = tubeBeside(p), { t } = beside, cove = Math.max(.0005, COVE * (1 - t) ** 2);
  const near = sstep(MEET, 1, t) * sstep(0, 1, aboveRoof(p) / filletRise(p[0]));
  return cove * hollow((offSwelling(p, beside) - near * miss.eval(angleRound(p, beside))) / cove, offNeck(p) / cove, 2.4);
}
// The fillet on to the roof goes on round the front of the tube, under the mouth: its width and height at station s.
const toJoint = (from, spline) => s => lerp(from, spline.eval(JOINT), sstep(.075, JOINT, s));
const filletRun = toJoint(.012, run), filletRise = toJoint(.012, rise);
const form = p => hollow(offTube(p) / filletRun(p[0]), aboveRoof(p) / filletRise(p[0]), 2);
function slope(p) {
  const e = 8e-5;
  return [0, 1, 2].map(i => {
    const a = p.slice(), b = p.slice();
    a[i] += e;
    b[i] -= e;
    return (form(a) - form(b)) / (2 * e);
  });
}
// A point of the form with its normal, which lies in the plane of the centre line there.
function onForm(p) {
  const n = vNorm(slope(p));
  return { p, n: p[1] === 0 ? vNorm([n[0], 0, n[2]]) : n };
}
// Moves a point on to the form, at most 10 mm at a time.
function settle(p, times) {
  for (let i = 0; i < times; i++) {
    const g = slope(p), size = Math.hypot(...g), step = clamp(form(p) / size, -.01, .01);
    p = vSub(p, vScale(g, step / size));
  }
  return p;
}
// Up the fillet from its outer edge, in the upright plane that runs into the tube along the plan direction [ds, dw].
function climb([s, w], [ds, dw]) {
  // The slope in that plane, inwards and upwards.
  const gradient = p => { const g = slope(p); return [g[0] * ds + g[1] * dw, g[2]]; };
  const move = (p, inwards, up) => [p[0] + ds * inwards, p[1] + dw * inwards, p[2] + up];
  const onwards = p => { const [a, b] = gradient(p), step = .001 / Math.sqrt(a * a + b * b); return move(p, b * step, -a * step); };
  const pullBack = p => { const [a, b] = gradient(p), off = form(p) / (a * a + b * b); return move(p, -a * off, -b * off); };
  const left = p => filletRise(p[0]) - aboveRoof(p);
  const line = [[s, w, skin.height(s, w)]];
  while (left(line.at(-1)) > 0 && line.length < 100) line.push(pullBack(pullBack(onwards(line.at(-1)))));
  const [a, b] = line.slice(-2);
  return [...line.slice(0, -1), vLerp(a, b, left(a) / (left(a) - left(b)))];
}

// ---- The net ------------------------------------------------------------------------------------------------------------
// Points on a polyline at given shares of its length, to which every bend adds `bend` metres a radian.
function pointsOn(line, shares, bend = 0) {
  const t = chordLengths(line), direction = i => vNorm(vSub(line[i], line[i - 1]));
  if (bend) for (let i = 2, turned = 0; i < line.length; i++) {
    turned += Math.acos(clamp(vDot(direction(i), direction(i - 1)), -1, 1));
    t[i] += bend * turned;
  }
  const splines = line[0].map((_, k) => cubicPts(line.map((p, i) => [t[i], p[k]])));
  return shares.map(x => splines.map(spline => spline.eval(x * t.at(-1))));
}

const JOINT_STEPS = 28, FRONT_STEPS = 26, ROWS = 15, FILLET_STEPS = 11;
// Places round the rim: up to TURN they face the joint, the others the roof.
const TURN = .56, rimAt = [...linspace(0, TURN, JOINT_STEPS), ...linspace(TURN, 1, FRONT_STEPS).slice(1)];

// Round the front of the tube the fillet ends on the roof along this line, from the joint to the centre.
function filletEnd(angle) {
  const at = r => [FRONT - r * Math.sin(angle), r * Math.cos(angle)];
  let low = .02, high = .20;
  for (let i = 0; i < 30; i++) {
    const r = (low + high) / 2, [s, w] = at(r);
    if (offTube([s, w, skin.height(s, w)]) - filletRun(s) > 0) high = r; else low = r;
  }
  return at(high);
}
const foot = pointsOn(linspace(0, Math.PI / 2, 60).map(filletEnd), linspace(0, 1, FRONT_STEPS));
foot[0] = [FRONT, landing(FRONT)];
foot[FRONT_STEPS - 1][1] = 0;

// The fillet in columns square to that line, from the roof up to the tube. The first is the duct's own at the joint.
const fillet = foot.map((p, i) => {
  if (!i) return linspace(WIDE, WAIST, FILLET_STEPS).map(v => duct.frame(FRONT, v).p);
  const a = foot[i - 1], b = foot[Math.min(FRONT_STEPS - 1, i + 1)], l = Math.hypot(b[0] - a[0], b[1] - a[1]);
  const inwards = i === FRONT_STEPS - 1 ? [1, 0] : [(a[1] - b[1]) / l, (b[0] - a[0]) / l];
  return pointsOn(climb(p, inwards), linspace(0, 1, FILLET_STEPS), .012);
});

// Above it a net is drawn tight over the tube, from the rim to the joint and to the upper edge of the fillet. It gathers where
// the tube bends: every thread pulls as if a radian added BEND metres to its length.
const BEND = .05, PASSES = 40;
const knot = p => ({ p, n: vNorm(slope(p)) });
const pull = (a, b) => Math.hypot(1, BEND * vLen(vSub(a.n, b.n)) / Math.max(1e-5, vLen(vSub(a.p, b.p))));
const acrossCentre = ({ p, n }) => ({ p: [p[0], -p[1], p[2]], n: [n[0], -n[1], n[2]] });
function drawTight(net) {
  const last = net[0].length - 1;
  for (let pass = 0; pass < PASSES; pass++) for (let i = 1; i < net.length - 1; i++) for (let j = 0; j <= last; j++) {
    const before = j ? net[i][j - 1] : acrossCentre(net[i][1]), after = j < last ? net[i][j + 1] : acrossCentre(net[i][last - 1]);
    const threads = [before, after, net[i - 1][j], net[i + 1][j]], pulls = threads.map(q => pull(net[i][j], q)), sum = pulls.reduce((a, b) => a + b);
    const p = settle([0, 1, 2].map(k => threads.reduce((a, q, m) => a + pulls[m] * q.p[k], 0) / sum), 1);
    if (j === 0 || j === last) p[1] = 0;
    net[i][j] = knot(p);
  }
}
const net = (() => {
  const upper = linspace(0, WAIST, 120).map(v => duct.frame(FRONT, v).p);
  const start = rimAt.map(a => rim(a, LIP)), end = [...pointsOn(upper, linspace(0, 1, JOINT_STEPS), .016), ...fillet.slice(1).map(column => column.at(-1))];
  const rows = linspace(0, 1, ROWS).map(u => start.map((p, j) => knot(u === 0 ? p : u === 1 ? end[j] : settle(vLerp(p, end[j], u), 6))));
  drawTight(rows);
  return rows.map(row => row.map(({ p }) => p));
})();

// ---- Drawing --------------------------------------------------------------------------------------------------------------
const BLACK = { zone: ZONE.CARBON, mirror: true };

// The edge at the joint, along a row of points with their normals, and a dark bed below the gap.
function addJointEdge(mesh, joint) {
  const aft = joint.map(({ n }) => vNorm(vSub([1, 0, 0], vScale(n, n[0]))));
  const moved = (i, back, up) => vAdd(joint[i].p, vAdd(vScale(aft[i], back), vScale(joint[i].n, up)));
  const roll = (angle, down = 0) => joint.map(({ n }, i) => ({
    p: moved(i, EDGE * Math.sin(angle), EDGE * (Math.cos(angle) - 1) - down), n: vAdd(vScale(aft[i], Math.sin(angle)), vScale(n, Math.cos(angle))),
  }));
  emitLattice(mesh, [roll(0), roll(.8), roll(Math.PI / 2), roll(Math.PI / 2, .0022)], { ...BLACK, ao: (_, i) => [.9, .8, .6, .2][i] });
  emitLattice(mesh, [-.0012, .0030].map(d => joint.map(({ n }, i) => ({ p: moved(i, d, -.0024), n }))), { zone: ZONE.TRIM, ao: .12, mirror: true });
}

// The lip rolls over from the skin's front row and leads into the throat, which narrows and falls away to a dark end.
const THROAT = { end: .27, narrower: .12, lower: .2, drop: .008, rows: [0, 1 / 6, 1 / 3, 1 / 2, 2 / 3, 1] };
function addThroat(mesh, front) {
  const lips = rimAt.map((a, j) => rollLip(a, front[j]));
  emitLattice(mesh, linspace(0, 1, 6).map(t => lips.map(lip => lip(t))), { ...BLACK, flip: true, ao: .95 });
  const throat = THROAT.rows.map(u => lips.map(lip => {
    const [s, w, h] = lip(1).p, k = sstep5(0, 1, u);
    return [lerp(s, THROAT.end, u), w * (1 - THROAT.narrower * k), lerp(h, MOUTH.h + (h - MOUTH.h) * (1 - THROAT.lower), k) - THROAT.drop * k];
  }));
  emitLattice(mesh, throat, { ...BLACK, flip: true, ao: (_, i) => lerp(.72, .06, sstep5(0, .66, THROAT.rows[i])) });
  mesh.mirrored(() => mesh.fan([THROAT.end, 0, MOUTH.h - THROAT.drop], throat.at(-1), [-1, 0, 0], ZONE.TRIM, .06));
}

function addIntake(mesh) {
  const tube = net.map(row => row.map(onForm));
  const corner = fillet.map(column => column.map((p, i) => (i ? onForm(p) : { p, n: skin.frame(p[0], p[1]).n })));
  emitLattice(mesh, tube, { ...BLACK, ao: (_, i) => lerp(.98, .94, i / ROWS) });
  emitLattice(mesh, corner, { ...BLACK, ao: .92 });
  addJointEdge(mesh, [...tube.at(-1).slice(0, JOINT_STEPS), ...back(corner[0].slice(0, -1))]);
  addThroat(mesh, tube[0]);
}

// The vertices it shares with the roof, from the centre to the joint.
const FOOT = back(foot);

export { EDGE, FOOT, GAP, addIntake };
