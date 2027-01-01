// The painted panels: each a stiff bicubic net and the loops that cut it. Where two panels meet they share one row of stations.
import { surfaceMesh, turn, vertex } from './surfaceMesh.js';
import { BicubicSurface, CubicSpline1D, chordLengths, clamp, sstep5, vAdd, vDot, vLen, vNorm, vScale, vSub } from './cad.js';

// ---- Reading a panel ----------------------------------------------------------------------------------------------------

function openPanel({ u, v, net, faces, doorFaces = [] }) {
  const ends = k => [0, 0, 0, 0, ...k, 1, 1, 1, 1];
  const points = new Float64Array(net.length * net[0].length);
  let k = 0;
  for (const row of net) for (let i = 0; i < row.length; i++) points[k++] = row[i] / 1000;
  const surface = new BicubicSurface({ ku: ends(u), kv: ends(v), points });
  const open = face => face.map(loop => loop.map(([name, ...uv]) => edgeCurve(surface, name, uv)));
  return { surface, faces: faces.map(open), doorFaces: doorFaces.map(open) };
}

// The smooth curve through the points of one edge. at(x) gives a frame and the direction of travel, x metres from its start.
function edgeCurve(surface, name, uv) {
  const points = [];
  for (let i = 0; i < uv.length; i += 2) points.push([uv[i], uv[i + 1]]);
  const arc = chordLengths(points.map(q => surface.frame(...q).p));
  const [u, v] = [0, 1].map(k => new CubicSpline1D(arc, points.map(q => q[k])));
  const at = x => {
    const a = u.eval(x), b = v.eval(x), { p, n, su, sv } = surface.frame(a, b);
    return { u: a, v: b, p, n, t: vNorm(vAdd(vScale(su, u.deriv(x)), vScale(sv, v.deriv(x)))) };
  };
  return { name, surface, length: arc.at(-1), at };
}

// ---- Stations -------------------------------------------------------------------------------------------------------------

// How closely an edge is sampled: distance from the curve and longest step in metres, turn of the normal between stations in radians.
const EDGE = { chord: .00012, normal: .006, step: .06 };

// How many stations a metre an edge needs at even places `dx` apart: more where it bends, where the skin beside it bends unevenly, and
// where its roll dies away. `ends` are the frames at its two ends.
function density({ length, at }, style) {
  const count = clamp(Math.ceil(length / .002), 8, 600), dx = length / count;
  const frames = Array.from({ length: count + 1 }, (_, i) => at(i * dx)), ends = [frames[0], frames[count]];
  const fades = ends.map(f => typeof style?.fade === 'function' ? style.fade(f) : style?.fade);
  const need = frames.map((f, i) => {
    const a = frames[Math.max(i - 1, 0)], b = frames[Math.min(i + 1, count)], inner = i > 0 && i < count;
    const bend = vLen(vSub(b.t, a.t)) / (inner ? 2 * dx : dx);
    const second = inner ? vScale(vSub(vAdd(a.n, b.n), vScale(f.n, 2)), 1 / dx ** 2) : [0, 0, 0];
    const uneven = vLen(vSub(second, vScale(f.n, vDot(second, f.n))));
    const fade = fades[2 * i < count ? 0 : 1], dying = Math.min(i, count - i) * dx < fade ? Math.sqrt(style.r / (8 * EDGE.chord)) / fade : 0;
    return Math.max(1 / (style?.step ?? EDGE.step), Math.sqrt(bend / (8 * EDGE.chord)), Math.sqrt(uneven / (8 * EDGE.normal)), dying);
  });
  return { count, dx, need, ends };
}

// Stations of one edge, `finer` times as many as it needs.
function stationsOf(edge, style) {
  const { count, dx, need, ends } = edge.density ??= density(edge, style), sum = [0];
  for (let i = 0; i < count; i++) sum.push(sum[i] + dx * (edge.finer * Math.max(...need.slice(Math.max(0, i - 1), i + 3))));
  const pieces = Math.max(1, Math.ceil(sum[count] - .1)), stations = [{ ...ends[0] }];
  for (let k = 1, i = 0; k < pieces; k++) {
    const goal = sum[count] * k / pieces;
    while (sum[i + 1] < goal) i++;
    stations.push(edge.at((i + (goal - sum[i]) / (sum[i + 1] - sum[i])) * dx));
  }
  return [...stations, { ...ends[1] }];
}

// The point of a surface nearest to p, from a start close by.
function footPoint(surface, p, u, v) {
  const [u0, u1, v0, v1] = surface.domain;
  let f = surface.frame(u, v);
  for (let k = 0; k < 12; k++) {
    const d = vSub(p, f.p), a = vDot(f.su, f.su), b = vDot(f.su, f.sv), c = vDot(f.sv, f.sv), x = vDot(d, f.su), y = vDot(d, f.sv), D = a * c - b * b;
    // on a border and pushed outwards: slide along it
    const fixU = (u <= u0 && x < 0) || (u >= u1 && x > 0), fixV = (v <= v0 && y < 0) || (v >= v1 && y > 0);
    if (fixU && fixV) break;
    const du = fixU ? 0 : fixV ? x / a : (x * c - y * b) / D, dv = fixV ? 0 : fixU ? y / c : (y * a - x * b) / D;
    let step = 1, next;
    do {
      next = [clamp(u + du * step, u0, u1), clamp(v + dv * step, v0, v1)];
      f = surface.frame(...next);
      step /= 2;
    } while (vLen(vSub(p, f.p)) > vLen(d) && step > .001);
    const moved = Math.abs(next[0] - u) + Math.abs(next[1] - v);
    [u, v] = next;
    if (moved < 1e-10) break;
  }
  return { u, v, p: f.p, n: f.n };
}

// The second panel at a joint takes the stations of the first, the other way round.
function follow({ surface, length, at }, first) {
  return first.stations.map((q, i) => {
    const near = at(length * (1 - first.share[i]));
    return { ...footPoint(surface, q.p, near.u, near.v), t: vScale(q.t, -1) };
  }).reverse();
}

// ---- Cutting ----------------------------------------------------------------------------------------------------------------

// Stations at one point of the car become one place, with one normal unless the skins meet in a crease. `own` stays the panel's own frame.
const CREASE = Math.cos(.12);
function weld(stations) {
  const sum = key => stations.reduce((s, q) => vAdd(s, q[key]), [0, 0, 0]);
  const p = vScale(sum('p'), 1 / stations.length), n = vNorm(sum('n'));
  for (const q of stations) {
    q.own ??= { p: q.p, n: q.n };
    q.p = p;
    if (vDot(n, q.n) > CREASE) q.n = n;
  }
}

const SAME = 5e-4;               // ends of edges closer than this are one corner, in metres

// The edges of a face that run so close together that their straight pieces cross.
function crossed(face) {
  const pieces = face.flat().flatMap(edge => edge.stations.slice(1).map((b, i) => {
    const a = edge.stations[i];
    return { edge, a, b, low: Math.min(a.u, b.u), high: Math.max(a.u, b.u) };
  })).sort((p, q) => p.low - q.low);
  const found = new Set(), apart = ({ a, b }, q) => turn(a, b, q.a) * turn(a, b, q.b) >= 0;
  pieces.forEach((p, i) => {
    for (let k = i + 1; k < pieces.length && pieces[k].low <= p.high; k++) {
      const q = pieces[k];
      if (!apart(p, q) && !apart(q, p) && vLen(vSub(p.b.p, q.a.p)) > SAME && vLen(vSub(q.b.p, p.a.p)) > SAME) found.add(p.edge).add(q.edge);
    }
  });
  return found;
}

// Moves one end of an edge to the end of the joint beside it, and what lies near that end by less and less.
function pull({ surface, stations }, end, { u, v, p }) {
  const from = stations.at(end), du = u - from.u, dv = v - from.v, reach = 12 * vLen(vSub(p, from.p)), arc = chordLengths(stations.map(q => q.p));
  if (reach < 1e-5) return;
  stations.forEach((q, i) => {
    const f = 1 - sstep5(0, reach, end ? arc.at(-1) - arc[i] : arc[i]);
    if (!f) return;
    const moved = surface.frame(q.u + f * du, q.v + f * dv);
    Object.assign(q, { u: q.u + f * du, v: q.v + f * dv, p: moved.p, n: moved.n });
  });
}

// Puts the stations on every edge. The second panel at a joint takes those of the first.
function placeStations(faces, styles) {
  const edges = faces.flat(2), joints = new Map(), leader = edge => edge.first ?? edge, isJoint = edge => edge.name && !styles[edge.name];
  // `first` is the edge of the other panel, `share` how far along the edge each station lies.
  const place = edge => {
    edge.stations = edge.first ? follow(edge, edge.first) : stationsOf(edge, styles[edge.name]);
    for (const q of edge.stations) { q.tag = edge.name; q.before = q.after = q.t; }
    edge.share = chordLengths(edge.stations.map(q => q.p)).map((x, _, arc) => x / arc.at(-1));
  };
  for (const edge of edges) {
    edge.finer = 1;
    if (isJoint(edge)) { if (joints.has(edge.name)) edge.first = joints.get(edge.name); else joints.set(edge.name, edge); }
    place(edge);
  }
  const closeCorners = () => faces.flat().forEach(loop => loop.forEach((edge, i) => {
    const last = loop.at(i - 1);
    if (isJoint(last) && !isJoint(edge)) pull(edge, 0, last.stations.at(-1));
    if (isJoint(edge) && !isJoint(last)) pull(last, -1, edge.stations[0]);
  }));
  closeCorners();
  // Where edges cross, more stations on both bring them back to their curves.
  for (const finer of [1.5, 2, 3, 4]) {
    const tight = new Set(faces.flatMap(face => [...crossed(face)].map(leader)));
    for (const edge of edges) if (tight.has(leader(edge))) { edge.finer = finer; place(edge); }
    if (tight.size) closeCorners();
  }
}

// The stations of one loop in a row, each corner once. A corner lies where the joint says.
function chain(loop) {
  return loop.flatMap((edge, i) => {
    const last = loop.at(i - 1), end = last.stations.at(-1), start = edge.stations[0];
    if (last.first && !edge.first) Object.assign(start, { u: end.u, v: end.v, p: end.p });
    Object.assign(start, { before: end.t, from: last.name });
    last.stations[last.stations.length - 1] = start;
    return edge.stations.slice(0, -1);
  });
}

// Makes the stations of both panels at every joint one. Where joints meet, all panels there share the corner.
function weldJoints(edges, styles) {
  const corners = new Map();
  const meet = (a, b) => {
    const all = [...new Set([...corners.get(a) ?? [a], ...corners.get(b) ?? [b]])];
    for (const q of all) corners.set(q, all);
  };
  for (const { first, stations } of edges) if (first) {
    const other = first.stations.toReversed(), last = stations.length - 1;
    for (let i = 1; i < last; i++) weld([stations[i], other[i]]);
    meet(stations[0], other[0]);
    meet(stations[last], other[last]);
  }
  for (const all of new Set(corners.values())) {
    weld(all);
    // A rolled edge that runs on across the joint has one direction there.
    for (const a of all) for (const b of all) if (a !== b && a.tag === b.from && styles[a.tag]) a.after = b.before = vNorm(vAdd(a.after, b.before));
  }
}

// Samples every loop once: for each panel { faces, doorFaces }, lists of { outer, holes }. A station is { u, v, p, n, t, tag, before, after }:
// a frame with the direction of travel, the name of the edge that starts there, and the directions in which the outline arrives and leaves.
function cutPanels(panels, styles) {
  placeStations(Object.values(panels).flatMap(({ faces, doorFaces }) => [...faces, ...doorFaces]), styles);
  const sample = face => {
    const [outer, ...holes] = face.map(chain);
    return { outer, holes };
  };
  const cut = Object.fromEntries(Object.entries(panels).map(([name, { faces, doorFaces }]) =>
    [name, { faces: faces.map(sample), doorFaces: doorFaces.map(sample) }]));
  weldJoints(Object.values(panels).flatMap(({ faces }) => faces.flat(2)), styles);
  return cut;
}

// The stretches of a loop with one name, each with the station that ends it.
function stretches(loop) {
  const n = loop.length, first = Math.max(0, loop.findIndex((q, i) => q.tag !== loop.at(i - 1).tag)), out = [];
  for (let k = 0; k < n; k++) {
    const q = loop[(first + k) % n];
    if (!k || q.tag !== out.at(-1).tag) out.push({ tag: q.tag, stations: [q] });
    out.at(-1).stations.push(loop[(first + k + 1) % n]);
  }
  return out;
}

// ---- Drawing ----------------------------------------------------------------------------------------------------------------

const area = loop => loop.reduce((s, q, i) => { const r = loop[(i + 1) % loop.length]; return s + q.u * r.v - q.v * r.u; }, 0) / 2;

// The same loop the other way round. The name of an edge stays with the edge.
const reversed = loop => loop.map(({ u, v, p, n, t, own, before, after }, i) =>
  vertex(u, v, p, n, { tag: loop.at(i - 1).tag, t, own, before: after && vScale(after, -1), after: before && vScale(before, -1) })).reverse();

// Facets of one face { outer, holes }, whose loops hold stations or plain [u, v, tag]. Returns its loops, the outline
// anticlockwise and the holes clockwise, as { closed, pts }, every station with the `id` of its vertex.
function emitSkin(mesh, surface, { outer, holes = [] }, { zone, ao = 1, flip = false, pitch, coarse }) {
  const sample = (u, v, tag) => {
    const { p, n } = surface.frame(u, v);
    return vertex(u, v, p, flip ? vScale(n, -1) : n, { tag });
  };
  const loops = [outer, ...holes].map((loop, i) => {
    const stations = loop.map(q => q.p ? vertex(q.u, q.v, q.p, q.n, q) : sample(...q));
    return (area(stations) > 0) === !i ? stations : reversed(stations);
  });
  const id = q => q.id ??= mesh.v(q.p, q.n, zone, ao, q.u, q.v);
  surfaceMesh(loops, sample, (a, b, c) => mesh.tri(id(a), id(b), id(c)), { pitch, coarse });
  return loops.map(pts => ({ closed: true, pts }));
}

export { openPanel, cutPanels, stretches, emitSkin };
