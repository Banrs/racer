// How the cut edges of the painted panels are rolled over and returned, so that a shut line is a real gap between two formed edges.
import { ZONE } from '../../carslot.js';
import { chordLengths, clamp, lerp, pchipPts, sstep5, vAdd, vCross, vDot, vLen, vNorm, vScale, vSub } from './cad.js';
import { stretches } from './panels.js';

// The direction at an angle from the normal, towards the way out of the cut.
const tilted = (n, out) => angle => vAdd(vScale(n, Math.cos(angle)), vScale(out, Math.sin(angle)));

// ---- The edges ------------------------------------------------------------------------------------------------------------

// The inner walls of the suspension openings end at these heights (s, h), clear of the boots. From 002, 007, 008, 012 and 013.
const frontWall = pchipPts([
  [-1.816, .551], [-1.799, .554], [-1.792, .565], [-1.782, .5765], [-1.765, .5828],
  [-1.726, .5863], [-1.684, .585], [-1.665, .581], [-1.656, .569], [-1.643, .565],
]);
const rearWall = pchipPts([
  [1.156, .566], [1.198, .570], [1.217, .5707], [1.23, .5865], [1.244, .5946],
  [1.26, .5964], [1.285, .5928], [1.316, .5841], [1.345, .576], [1.384, .580],
  [1.433, .585], [1.533, .594], [1.568, .5963], [1.582, .6057], [1.601, .6076],
  [1.642, .601], [1.686, .592], [1.749, .5904], [1.831, .589],
]);
const besideBoot = ([s, w]) => s < 0
  ? sstep5(-1.84, -1.795, s) * sstep5(-1.596, -1.647, s) * sstep5(.40, .33, w)
  : sstep5(1.088, 1.165, s) * sstep5(1.838, 1.744, s) * sstep5(.415, .360, w);
const BAY_ROLL = .006;
// Where the front tyre at full lock comes close behind the rim of the opening and the louvres beside it (0 to 1).
const besideTyre = s => sstep5(-1.780, -1.700, s) * sstep5(-1.39, -1.44, s);
const bayTurn = ({ p, n, out }) => lerp(Math.PI / 2, Math.atan2(n[2], -out[2]) + .105, besideBoot(p));
function bayDepth(q) {
  const [s, w] = q.p, beside = besideBoot(q.p);
  const plain = .034 - .0235 * sstep5(1.137, 1.226, s) * sstep5(1.41, 1.319, s) * sstep5(.515, .587, w) - .028 * besideTyre(s) * sstep5(.50, .56, w);
  if (!beside) return plain;
  const at = tilted(q.n, q.out), turn = bayTurn(q), down = at(turn + Math.PI / 2), wall = s < 0 ? frontWall : rearWall;
  const top = vAdd(q.p, vScale(vSub(at(turn), q.n), BAY_ROLL));
  // The wall leans, so the height at which it ends depends on its depth.
  let depth = plain;
  for (let i = 0; i < 3; i++) depth = Math.max(.0016, (wall.eval(top[0] + down[0] * depth) - top[2]) / down[2]);
  return lerp(plain, depth, beside);
}

// A wheel arch returns into its tub across the car, and over the wheel `rise` steeper, along the shoulder of the tyre at full travel.
// A right angle from the sloping fender would hang a shelf into the tyre.
const intoTub = (low, high, rise) => ({ p, n, out }) => lerp(Math.PI / 2, Math.atan2(n[1], -out[1]) + rise, sstep5(low, high, p[2]));
const rearArchDepth = ({ p: [s] }) => .013 - .011 * sstep5(1.80, 1.90, s); // behind the wheel it ends inside the lip of the tail's inner skin
// At the front of the slot behind the lamp the crown's edge runs across a face with the same round as its lip; only at the very start
// the lip gets thin.
const slotStart = s => 1 - .7 * sstep5(-1.9211, -1.9224, s);
// Over the front of the wheel the round of its lip is this much larger (003, 010, 012).
const slotRound = s => 1 + .45 * sstep5(-1.915, -1.860, s) * sstep5(-1.300, -1.420, s);
// At its rear end (011, 012) the two edges meet in one round section and do not fade.
const slotHalf = s => sstep5(-1.25, -1.10, s), slotEnd = s => sstep5(-.975, -.9412, s);
const slotFade = ({ p: [s] }) => s < -1.5 ? .0025 : 0;
// The outlet above the rear wheel opens from a shut line into a vent, and closes again over the tail.
// Its first piece, beside the bar over the side opening, is a wider round.
const outletSize = ({ p: [s] }) => .556 + .394 * sstep5(.790, .655, s) + .125 * sstep5(.716, .897, s) + .319 * sstep5(1.031, 1.153, s);
const outletDepth = ({ p: [s] }) => .0065 + .0065 * sstep5(.94, 1.10, s);
// Ahead of the rear wheel the fender laps under the thin front of the crown.
const seated = s => sstep5(.823, .897, s) * sstep5(1.078, 1.061, s);

// The inner side of the long line on bonnet, door and lid: a wide light line (001, 002, 003, 005, 007, 012, 013). Where a short gap leaves
// it between panel and strip, the round goes on round the corners and dies away to a shut line's. Ahead of the door the short gap crosses the
// pocket of the hinge, whose middle runs along the strip: outboard of it the round is wide as well (005, 012), inboard a shut line's.
const LID_ROLL = .0030, LID_WALL = .0100;
function lidTurn({ p: [s, w] }) {
  if (s < -1.1) return lerp(.0011, .0020, sstep5(.272, .286, w)) / LID_ROLL;
  return w - .248 * (s + .775) > .512 ? 1 : .0011 / LID_ROLL;
}

// Lengths in metres, angles in radians. The skin rolls round `r` through `turn` (a right angle unless given) and runs straight on for
// `depth`, in zone `inner` (the skin's own unless given), `ao` dark. `size` scales both. `lap`: before it rolls, the skin steps down by
// `drop` and runs on that far under its neighbour. `hollow`: it first turns up by the angle `lean`, in a hollow of this radius. `fade`: the
// length over which the roll dies away at an end where no other roll goes on. `shade`: how much darker the skin gets round the roll.
// `step`: longest distance between two stations. `rim`: a large roll that a `seam` crosses. A function gets { p, n, out, share }: the
// station, its normal, the way out of the cut and the share of the edge up to there; that of `fade` gets the station with its direction
// of travel `t`. An edge that is not listed is only cut.
const { TRIM, CARBON } = ZONE;
const GAP_TURN = 1.28;
const EDGES = {
  // Black gap round the lid and the doors. Only the round is painted, a light edge of one width (002, 005, 007, 012); the dark sides below it
  // lean together and meet, as there is nothing behind them to stop the light.
  shutLine: { seam: true, r: .0011, turn: GAP_TURN, depth: .0085, inner: TRIM },
  lidRoll: { seam: true, r: LID_ROLL, turn: GAP_TURN, depth: LID_WALL - LID_ROLL, step: .020, inner: TRIM },
  lidTurn: { seam: true, r: LID_ROLL, turn: GAP_TURN, depth: q => LID_WALL / lidTurn(q) - LID_ROLL, size: lidTurn, inner: TRIM },
  hairline: { seam: true, r: .00045, depth: .005 },                                         // between two fixed panels
  archSeam: { seam: true, r: .00068, depth: .006, inner: TRIM },                            // across the rear arch
  serviceLine: { r: .00052, depth: .0065 },                                                 // in the carbon of the sill
  intakeSeam: { r: .00068, depth: .00085, inner: TRIM },                                    // round the rolled intake
  sill: { r: .0012, depth: ({ p: [s] }) => .012 - .0105 * sstep5(2.120, 2.225, s), inner: TRIM },   // against the glass and the carbon spine
  carbonHem: { r: .002, depth: .012 },                                                      // of the undercut, above the floor
  hingeCut: { r: .00055, depth: .012, inner: TRIM },                                        // pocket of the door hinge

  bayRim: { rim: true, r: BAY_ROLL, turn: bayTurn, depth: bayDepth, step: .015, inner: TRIM, ao: .22 },   // openings over the suspension
  louvreStep: { r: .00142, turn: 2.27, depth: .0029, inner: TRIM },                         // step down to the louvres beside them
  // Lip of a louvre, with a dark wall down behind it. The front edge of the louvre's floor (its way out is forward) has a small roll, and a dark
  // sheet runs on from it to meet that wall. The two louvres in the middle are deeper.
  louvreLip: {
    r: .0040, turn: ({ out }) => out[0] < -.5 ? .12 : 1.75, depth: ({ out, p: [s] }) => out[0] < -.5 ? (s < -1.52 ? .016 : .036) : .020 - .010 * besideTyre(s),
    size: ({ out }) => out[0] < -.5 ? .4 : lerp(.55, 1, sstep5(-.45, .1, out[1])),        // a full cup at the low end, a thinner lip along the opening
    fade: ({ t }) => Math.abs(t[0]) < .8 ? .001 : .008, inner: TRIM, ao: .3,
  },
  rearLouvreStep: { r: .0020, turn: 2.1, depth: .0026, inner: TRIM },                       // the same round the slot over the rear wheel, softer
  rearLouvreLip: { r: .0032, turn: 1.8, depth: .0024, fade: .060, inner: TRIM, ao: .3 },    // louvres over the rear wheel: the side walls die away aft
  lampCut: { r: .0012, depth: .0035, inner: TRIM },

  frontArch: { r: .00255, turn: intoTub(.39, .53, .3), depth: .010, inner: CARBON },
  archToe: { r: .0022, turn: Math.PI, depth: .00155, inner: CARBON },                       // foot of the front arch
  rearArch: { r: .0044, turn: intoTub(.44, .55, 1.1), depth: rearArchDepth, inner: CARBON },
  archFoot: { r: .0017, depth: .0045, inner: CARBON },                                      // of the rear arch, over the floor
  // Crown over the slot behind the lamp: ahead of the mirror a full hem of 6 mm, farther back a round that turns into a dark wall (004, 011, 012).
  slotLip: {
    r: .0031, turn: ({ p: [s] }) => Math.PI - 1.5 * sstep5(-1.500, -1.545, s) - 1.45 * slotHalf(s) - .54 * sstep5(-1.10, -.96, s),
    // The wall ends at one height, however large the round above it: the tyre comes close.
    depth: ({ p: [s] }) => (.0211 - .014 * sstep5(-1.880, -1.910, s) - .006 * slotHalf(s) - .0053 * sstep5(-1.10, -.96, s)) / slotRound(s) - .0031,
    size: ({ p: [s] }) => slotRound(s) * (slotStart(s) - .12 * sstep5(-1.40, -1.28, s) - .235 * slotEnd(s)),
    fade: slotFade, shade: ({ p: [s] }) => .35 - .25 * slotHalf(s), inner: TRIM, ao: ({ p: [s] }) => .3 - .2 * slotHalf(s),
  },
  // Panel below it. Its bright roll is widest at the slot's start (010, 012) and at the rear end as small as the lip's.
  slotEdge: {
    r: .0046, turn: ({ p: [s] }) => 1.75 - .60 * slotEnd(s), depth: .010, fade: slotFade,
    size: ({ p: [s] }) => .4 + .35 * sstep5(-1.78, -1.90, s) + .6 * sstep5(-1.52, -1.42, s) - .565 * slotEnd(s),
  },
  outletHem: { rim: true, r: .0021, turn: Math.PI, depth: outletDepth, fade: .012, size: outletSize },      // crown over the outlet
  outletLead: { r: .0021, turn: Math.PI, depth: outletDepth, size: outletSize, inner: CARBON },             // its thin front
  // The fender along the outlet. In the slot over the wheel it rolls away under the crown. Behind the bend it turns up in a hollow, the bright band in
  // 007 and 013, to a thin rim just outside the crown's edge, and slopes away under it. The two meet at s 2.05, and the hollow ends round at 2.107.
  outletEdge: {
    r: ({ p: [s] }) => lerp(.0012, .0060, sstep5(1.770, 1.632, s)),
    turn: ({ p: [s] }) => lerp(Math.PI / 2, .92, sstep5(1.680, 1.770, s)),
    depth: ({ p: [s] }) => .003 + .012 * sstep5(1.680, 1.770, s) * sstep5(2.060, 2.030, s),
    hollow: () => .0178,
    // By this angle from the panel, which itself leans inward, the hollow comes to stand at about 45 degrees.
    lean: ({ p: [s] }) => .03 + .77 * sstep5(1.680, 1.790, s) + .19 * sstep5(1.740, 1.880, s) - .07 * sstep5(1.930, 2.020, s)
      - .12 * sstep5(2.030, 2.107, s) - .07 * sstep5(2.070, 2.107, s),
    size: ({ p: [s] }) => sstep5(1.505, 1.585, s) * (1 - clamp((s - 2.060) / .047, 0, 1) ** 3),
  },
  outletSeat: {                                                                             // and ahead of the wheel
    r: .00064, turn: 1.9, depth: .0025, inner: CARBON, size: ({ p: [s] }) => sstep5(1.088, 1.062, s),
    lap: ({ p: [s] }) => seated(s) * (.0033 + .0009 * sstep5(.967, 1.049, s)),
    drop: ({ p: [s] }) => seated(s) ** 2 * (.0010 - .0004 * sstep5(.905, 1.035, s)),
  },

  longGillLip: { r: .0023, turn: 2.3, depth: .004, fade: .042,
    size: ({ p: [s] }) => 1 - .56 * sstep5(.05, .16, s) - .22 * sstep5(.16, .42, s), inner: CARBON, ao: .53 },
  // Bead round the front of a slot. On gills 2 to 6 it goes on round the top and dies away slowly along the rear side.
  gillLip: { r: .0030, turn: 1.8, depth: .004, fade: ({ p: [s, w] }) => s < .45 && Math.abs(w) < .78 ? .045 : .030, inner: CARBON, ao: .53 },
  bladeFront: { r: .0040, turn: 1.0, depth: .0090, fade: .015, shade: .15, ao: .95 },       // the free edge of the slot's floor, in the dark
  inletRim: { r: .00118, turn: 1.67, depth: .0135, inner: CARBON, ao: .41 },                // air inlet in the arch
  tunnelRim: { rim: true, r: .0051, depth: .008, ao: .6 },                                  // tunnel behind the side pod
  bore: { r: .0004, depth: .0026, inner: TRIM, ao: .45 },                                   // under the arch
  trayFlange: { r: .0010, depth: .0002 },                                                   // under the rear tray
  tailHem: { rim: true, r: .0018, turn: Math.PI, depth: .0036 },                            // over the rear wing
};

// ---- Rolling --------------------------------------------------------------------------------------------------------------

const CHORD = .00014;            // most that a facet of a roll may cut across its round, in metres
const EASE = .010;               // two different rolls grow into each other over this length
const LEAN = .2;                 // the sides of a seam in a rim lean together by this angle
const call = (x, q) => typeof x === 'function' ? x(q) : x;
const wayOut = (along, n) => vNorm(vCross(along, n));

const STEP = [[0, 0, 0], [.09, .07, 1.6], [.24, .48, 3], [.39, .93, 1.6], [.49, 1, 0]];   // down to a lap: share of `lap` and of `drop`, slope
const HOLLOW = 7;                // facets across a hollow

// The step under a neighbour or the hollow before a roll, if any: its points, and where and at what angle the roll goes on.
function approach({ p, n }, out, at, { lap, drop, hollow, lean }) {
  if (hollow !== undefined) {
    const points = Array.from({ length: HOLLOW + 1 }, (_, k) => {
      const a = lean * k / HOLLOW;
      return { p: vAdd(p, vAdd(vScale(out, hollow * Math.sin(a)), vScale(n, hollow * (1 - Math.cos(a))))), n: at(-a), dark: 0 };
    });
    return { points, end: points.at(-1).p, start: -lean };
  }
  if (lap === undefined) return { points: [], end: p, start: 0 };
  const under = (x, y) => vAdd(p, vSub(vScale(out, x * lap), vScale(n, y * drop)));
  return { points: STEP.map(([x, y, tilt]) => ({ p: under(x, y), n: at(Math.atan2(tilt * drop, lap)), dark: 0 })), end: under(1, 1), start: 0 };
}

// One section of a roll: a row of points from station q out and round, each with its normal and its way on down the roll.
// `skew` slides the section along the edge, into the plane of a seam; `slope` is the change of the radius along the edge.
function profile(q, out, { r, turn, depth, lap, drop, hollow, lean, skew = [0, 0, 0], slope = 0 }, segs) {
  const along = vCross(q.n, out), at = tilted(q.n, out), { points, end, start } = approach(q, out, at, { lap, drop, hollow, lean });
  const centre = vSub(end, vScale(at(start), r));
  const round = Array.from({ length: segs + 1 }, (_, k) => {
    const a = lerp(start, turn, k / segs), n = at(a);
    return {
      p: vAdd(centre, vScale(vAdd(n, vScale(skew, Math.sin(a))), r)), n: vNorm(vSub(n, vScale(along, slope * (1 - Math.cos(a))))),
      way: vAdd(at(a + Math.PI / 2), vScale(skew, Math.cos(a))), dark: k / segs,
    };
  });
  const last = round.at(-1);
  return [...points, ...round, { ...last, wall: true, dark: 0 }, { ...last, p: vAdd(last.p, vScale(last.way, depth)), wall: true, dark: 1 }];
}

// The vertices of a section. The first is the station itself.
function drawSection(mesh, q, out, section, segs, { inner, ao = .6, shade = .35 }, zone) {
  const at = { p: q.p, n: q.n, out }, wallAo = call(ao, at), rollShade = call(shade, at);
  return profile(q, out, section, segs).map(({ p, n, wall, dark }, k) => !k ? q.id
    : wall ? mesh.v(p, n, inner ?? zone, wallAo * (1 - .74 * dark)) : mesh.v(p, n, zone, 1 - rollShade * dark));
}

// Joins the sections. The round and the wall below it are two strips: each has its own vertices where they meet.
function stitch(mesh, rows) {
  rows.slice(1).forEach((b, i) => {
    const a = rows[i];
    for (let k = 1; k < b.length; k++) if (k !== b.length - 2) mesh.quad(a[k - 1], a[k], b[k], b[k - 1]);
  });
}

// Rolls the edges of the loops that emitSkin has drawn, each by the style with its name.
function rollEdges(mesh, loops, styles, { zone }) {
  for (const { pts } of loops) {
    const runs = stretches(pts).filter(run => styles[run.tag]).map(run => measure(run, styles[run.tag]));
    for (const run of runs) {
      const before = runs.find(other => other !== run && other.stations.at(-1) === run.stations[0]);
      const after = runs.find(other => other !== run && other.stations[0] === run.stations.at(-1));
      fitEnds(run, before, after);
    }
    for (const run of runs) drawRun(mesh, run, zone);
  }
}

function drawRun(mesh, { style, stations, outs, sections, segs, seams }, zone) {
  const rows = stations.map((q, i) => drawSection(mesh, q, outs[i], sections[i], segs, style, zone));
  seams.forEach((seam, atEnd) => {
    if (!seam) return;
    // The seam goes on down the rolled rim: its own roll follows the points of the rim's section.
    const end = atEnd ? stations.length - 1 : 0, down = profile(stations[end], outs[end], sections[end], segs).map((f, k) => ({ ...f, id: rows[end][k] }));
    const follow = (points, skin) => stitch(mesh, points.map(f =>
      drawSection(mesh, f, wayOut(vScale(f.way, atEnd ? -1 : 1), f.n), seam.section, seam.segs, seam.style, skin)));
    follow(down.filter(f => !f.wall), zone);
    follow(down.filter(f => f.wall), style.inner ?? zone);
  });
  stitch(mesh, rows);
}

// A run of one style with its own sections, before its neighbours have a say. `ends` keeps the first and last of them as they are here.
// `seams`: those that run down over its start and its end.
function measure({ stations }, style) {
  const closed = stations[0] === stations.at(-1), last = stations.length - 1, arc = chordLengths(stations.map(q => q.p));
  const outs = stations.map((q, i) => wayOut(closed || (i && i < last) ? vAdd(q.before, q.after) : i ? q.before : q.after, q.n));
  const { r, turn = Math.PI / 2, depth, lap, drop, hollow, lean = 0 } = style;
  const sections = stations.map(({ p, n }, i) => {
    const at = { p, n, out: outs[i], share: arc[i] / arc[last] }, size = call(style.size ?? 1, at);
    return {
      r: call(r, at) * size, turn: call(turn, at), depth: call(depth, at) * size, lap: call(lap, at), drop: call(drop, at),
      hollow: hollow && call(hollow, at) * size, lean: call(lean, at),
    };
  });
  const largest = Math.max(...sections.map(s => s.r)), widest = Math.max(...sections.map(s => s.turn + s.lean));
  const segs = Math.max(1, Math.ceil(widest / (2 * Math.acos(1 - Math.min(.5, CHORD / largest))) - .1));
  const ends = [{ ...sections[0] }, { ...sections[last] }], skews = stations.map(() => [0, 0, 0]);
  return { style, stations, closed, arc, outs, sections, segs, ends, skews, seams: [null, null] };
}

// Fits the ends of a run to what is there: another roll, or none.
function fitEnds(run, before, after) {
  const { style, stations, closed, arc, sections } = run, last = arc.length - 1;
  const fit = (other, end, distance) => {
    const reach = other ? EASE : call(style.fade ?? 0, stations[end]), goal = other ? meet(run, other, end) : reach ? { r: 0, depth: 0 } : null;
    if (goal) sections.forEach((s, i) => {
      const f = sstep5(0, reach, distance(arc[i]));
      for (const key in goal) s[key] = lerp(goal[key], s[key], f);
    });
  };
  if (!closed) {
    fit(before, 0, x => x);
    fit(after, last, x => arc[last] - x);
  }
  sections.forEach((s, i) => {
    const a = Math.max(i - 1, 0), b = Math.min(i + 1, last);
    s.skew = run.skews[i];
    s.slope = (sections[b].r - sections[a].r) / Math.max(arc[b] - arc[a], 1e-6);
  });
}

// What of its section a run changes where another roll starts.
function meet(run, other, end) {
  const { style, stations, arc, outs, sections, seams } = run, q = stations[end], first = end === 0;
  const mine = sections[end], theirs = other.ends[first ? 1 : 0];
  const pocket = other.style === EDGES.hingeCut && mine.r > LID_ROLL / 2;      // the pocket of the hinge crosses the wide round
  if (style.rim && other.style.seam || pocket) {
    // The rim ends in the plane of the seam, which then runs down over it.
    const seam = first ? q.before : vScale(q.after, -1), out = outs[end], across = vDot(seam, out), share = Math.max(across, .5);
    const skew = vSub(vScale(seam, 1 / share), vScale(out, across / share)), reach = 3 * (mine.r + mine.depth) * vLen(skew);
    run.skews = run.skews.map((s, i) => vAdd(s, vScale(skew, 1 - sstep5(0, reach, Math.abs(arc[i] - arc[end])))));
    // There is nothing behind it to stop the light, so its two sides lean together and meet inside.
    const section = { ...theirs, turn: theirs.turn - LEAN, depth: Math.min(theirs.depth, mine.r) };
    seams[first ? 0 : 1] = { section, style: other.style, segs: other.segs };
    return null;
  }
  if (style.seam && other.style.rim) return { depth: Math.min(mine.depth, theirs.r) };
  if (style === EDGES.hingeCut && theirs.r > LID_ROLL / 2) return null;
  outs[end] = wayOut(vAdd(q.before, q.after), q.n);
  return theirs.r < mine.r ? { r: theirs.r, turn: theirs.turn, depth: theirs.depth } : null;
}

export { EDGES, rollEdges };
