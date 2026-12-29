// How the cut edges of the painted panels are rolled over and returned, so that a shut line is a real gap between two formed edges.
import { chordLengths, lerp, sstep5, vAdd, vCross, vDot, vLen, vNorm, vScale, vSub } from './cad.js';
import { stretches } from './panels.js';

// The direction at an angle from the normal, towards the way out of the cut.
const tilted = (n, out) => angle => vAdd(vScale(n, Math.cos(angle)), vScale(out, Math.sin(angle)));

// ---- The styles -----------------------------------------------------------------------------------------------------------
// Lengths in metres, angles in radians. The skin rolls round `r` through `turn` (a right angle unless given) and runs straight on for
// `depth`, in zone `inner` (the skin's own unless given), `ao` dark. `size` scales both. `lap`: before it rolls, the skin steps down by
// `drop` and runs on that far under its neighbour. `hollow`: it first turns up by the angle `lean`, in a hollow of this radius. `fade`: the
// length over which the roll dies away at an end where no other roll goes on. `shade`: how much darker the skin gets round the roll.
// `step`: longest distance between two stations. `rim`: a large roll that a `seam` crosses. A function gets { p, n, out, share }: the
// station, its normal, the way out of the cut and the share of the edge up to there; that of `fade` gets the station with its direction
// of travel `t`. An edge without a style is only cut.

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
  if (style.rim && other.style.seam) {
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
  outs[end] = wayOut(vAdd(q.before, q.after), q.n);
  return theirs.r < mine.r ? { r: theirs.r, turn: theirs.turn, depth: theirs.depth } : null;
}

export { rollEdges };
