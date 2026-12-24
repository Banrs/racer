// Carbon blades of the RB17's suspension: single links, and wishbones whose two legs run into one stem.
// A blade is given by its edges as the photographs show them. One row of an edge is [half width, aft, height] in
// millimetres, from the body to the ball joint. The front edge is round, the rear edge 2.6 mm thick. The fullness of a
// blade is how far its [upper, lower] face bulges beyond the straight line between the edges.
import { ZONE } from '../../carslot.js';
import { bisector, columns, lerp, linspace, sstep, vAdd, vCross, vDot, vLerp, vNorm, vScale, vSub } from './cad.js';
import { MM } from './wheelLathe.js';

const UP = [0, 0, 1], RAD = Math.PI / 180;
const NOSE = linspace(-90, 90, 7), THIN_NOSE = [-90, 0, 90], TAIL = [90, 0, -90];   // angles of the points round an edge, THIN_NOSE for one below 4 mm
const finer = angles => (angles[0] < 0 ? NOSE : NOSE.toReversed());   // for a rear edge where it grows thick
const ABOVE = [0, .2, .42, .64, .84, 1], BELOW = [1, .6, .28, 0];   // shares of the chord between the two edges
const THIN = 1.3;   // half the thickness of a rear edge
// Shares of the chord at which the faces of a wishbone have their points: SHARES for a face that bulges by more than FULL mm and
// beside the slot, FEWER for the others. Where a leg dives under the rim of the throat there is a dark slot between the two, a
// narrow lens in plan. It is open at the inner edge and closes at the share TIP. RIM is how far the rim bends inboard of a
// straight line, and SHADE darkens the wall under it, from the bottom up.
const TIP = .42, SHARES = [0, .07, .14, .21, .28, .35, TIP, .5, .6, .72, .86, 1], FEWER = [0, .12, .27, .42, .62, .85, 1], FULL = 6;
const RIM = 3.3, DARK = .1, SHADE = [DARK, .12, .2, .4, .6, .66];
// The sleeve in front of the body wall: [distance from the end of the root, how far it flares]. The first 20 mm lie behind the wall.
const SLEEVE = [[0, 8.5], [27, 7], [33, 4], [41, 1.4], [52, .2]];
const TONGUE = { half: 5.5, side: 9, short: 8, length: 75 };   // end of a blade inside the boss of its ball joint

// A skin gathered in strips. Points in the same place share one normal, the mean of the faces round them weighted by
// area, so that a wide face beside a small rolled edge stays flat. A point may bring its own shade as a fourth number.
// It then shares its normal only with points of the same shade. A corner far off the shared normal keeps that of its face.
// A point may also know its normal, as its property `n`.
class Skin {
  constructor() { this.faces = []; }

  // Fill between two rows of points that run the same way. They may have different numbers of points.
  strip(a, b, zone) {
    for (let i = 0, j = 0; i + 1 < a.length || j + 1 < b.length;) {
      const next = j + 1 === b.length || (i + 1 < a.length && (i + .5) / (a.length - 1) <= (j + .5) / (b.length - 1));
      this.faces.push({ zone, points: next ? [a[i], a[++i], b[j]] : [a[i], b[j + 1], b[j++]] });
    }
  }

  // Highest point of the skin at one place in plan, with the direction it faces.
  top(s, w) {
    let best = null;
    for (const { points: [a, b, c] } of this.faces) {
      const n = vCross(vSub(b, a), vSub(c, a)), side = (p, q) => (q[0] - p[0]) * (w - p[1]) - (q[1] - p[1]) * (s - p[0]);
      if (n[2] <= 0 || side(a, b) < 0 || side(b, c) < 0 || side(c, a) < 0) continue;
      const h = a[2] - (n[0] * (s - a[0]) + n[1] * (w - a[1])) / n[2];
      if (!best || h > best.p[2]) best = { p: [s, w, h], n: vNorm(n) };
    }
    return best;
  }

  emit(mesh) {
    const place = p => p.slice(0, 3).map(x => Math.round(x * 50)).join(), key = p => `${place(p)} ${p[3]}`, normals = new Map(), ids = new Map();
    const faces = this.faces.filter(({ points }) => new Set(points.map(place)).size === 3);
    for (const face of faces) {
      const [a, b, c] = face.points, n = face.normal = vCross(vSub(b, a), vSub(c, a));
      for (const p of face.points) normals.set(key(p), vAdd(normals.get(key(p)) ?? [0, 0, 0], n));
    }
    const vertex = (p, zone, faceNormal) => {
      const shared = vNorm(normals.get(key(p))), own = vNorm(faceNormal), n = p.n ?? (vDot(shared, own) > .25 ? shared : own), id = `${key(p)} ${zone} ${n}`;
      if (!ids.has(id)) ids.set(id, mesh.v(vScale(p, MM), n, zone, p[3] ?? .68 + .1 * n[2]));
      return ids.get(id);
    };
    for (const { points, zone, normal } of faces) mesh.tri(...points.map(p => vertex(p, zone, normal)));
  }
}

// A point of a rounded edge at an angle above the level, in degrees.
const onEdge = ({ p, out, half, depth }, angle) => vAdd(p, vAdd(vScale(out, depth * (Math.cos(angle * RAD) - 1)), vScale(UP, half * Math.sin(angle * RAD))));
// Where the rounding of an edge is highest.
const crest = ({ p, out, depth }) => vSub(p, vScale(out, depth));
// The angle at which the rounding of an edge has the slope of the face that leaves it.
const leaves = ({ half, depth }, slope) => slope > 0 ? Math.atan2(half, depth * slope) / RAD : 90;

// One cut through a link: up round the front edge, back over the upper face, down the rear edge and forwards below.
// `front` and `rear` are its edges there: the outermost point, the direction out of the blade in plan, half the thickness,
// how far the rounding reaches back into the blade, and the angles of its points.
// The faces are parabolas. Where the blade is full, a face leaves the front edge before the top of the rounding, at the
// angle where both have the same slope.
function cut(front, rear, full) {
  const chord = vSub(crest(rear), crest(front)), length = Math.hypot(chord[0], chord[1]);
  const [above, below] = [1, -1].map((sign, side) => {
    const slope = (sign * chord[2] + rear.half - front.half + 4 * full[side]) / length, angle = leaves(front, slope);
    const [a, b] = [onEdge(front, sign * angle), onEdge(rear, sign * 90)], rise = slope * Math.hypot(b[0] - a[0], b[1] - a[1]) - sign * (b[2] - a[2]);
    return { angle, at: u => vAdd(vLerp(a, b, u), vScale(UP, sign * rise * u * (1 - u))) };
  });
  return [
    front.angles.map(a => onEdge(front, a * (a > 0 ? above : below).angle / 90)), ABOVE.map(above.at),
    rear.angles.map(a => onEdge(rear, a)), BELOW.map(below.at),
  ];
}

// Fill between cuts that follow each other. A cut may lack some of its four rows. There the ones beside it are joined.
function join(skin, cuts, zoneOf) {
  for (const k of [0, 1, 2, 3]) {
    let last;
    cuts.forEach((rows, i) => {
      if (rows[k] && last) skin.strip(last, rows[k], zoneOf(i));
      last = rows[k] ?? last;
    });
  }
}

// Directions in plan that point away from the blade along its rear edge (side 1) or its front edge (side -1).
const outward = (path, side) => path.map((p, i) => {
  const along = bisector(path[Math.max(0, i - 1)], p, path[Math.min(path.length - 1, i + 1)]);
  return vNorm([side * along[1], -side * along[0], 0]);
});

// An outer edge as a curve that ends beside the ball joint.
function edge(rows, joint, side) {
  const [s, w, h] = joint.map(x => x / MM), curve = columns([...rows, [w - TONGUE.short, s + side * TONGUE.side, h]]);
  return at => [curve[0].eval(at), at, curve[1].eval(at)];
}

// The two outer edges of a blade that is twice `half` thick behind its rounded front edge. The rounding is `nose` times
// `half` deep. Towards the ball joint both edges become the edge of the tongue; `free` falls from 1 to 0 there.
function rims(half, nose, joint) {
  const end = joint[1] / MM - TONGUE.short, free = w => sstep(end, end - TONGUE.length, w);
  return {
    end, free,
    front: (p, out) => { const f = free(p[1]), y = lerp(TONGUE.half, half, f); return { p, out, half: y, depth: y * lerp(1.1, nose, f), angles: NOSE }; },
    rear: (p, out) => { const y = lerp(TONGUE.half, THIN, free(p[1])); return { p, out, half: y, depth: y, angles: TAIL }; },
  };
}

// The sleeve at the body has the section of the blade and flares where it meets the wall. There its rear edge is round too.
function sleeve(sides, full, along, length) {
  return SLEEVE.map(([d, size]) => cut(...sides.map(e =>
    ({ ...e, p: vAdd(vAdd(e.p, vScale(along, d - length)), vScale(e.out, size)), half: e.half + size, depth: e.depth + .6 * size, angles: finer(e.angles) })), full));
}

const direction = (a, b) => vNorm(vAdd(vSub(a[1], a[0]), vSub(b[1], b[0])));
const level = half => [(half - THIN) / 4, (half - THIN) / 4];   // the fullness with which the faces leave the front edge level

// A single link. `cuts` are pairs of half widths, on the front and on the rear edge. The first pair is the end of the
// sleeve, which reaches `root` further in. Outboard of `fitting` the blade is a dark end piece.
function addLink(mesh, { half, nose = 1.1, full = level(half), front, rear, cuts, root, fitting = Infinity }, joint) {
  const skin = new Skin(), rim = rims(half, nose, joint), pairs = [...cuts, [rim.end, rim.end]];
  const paths = [edge(front, joint, -1), edge(rear, joint, 1)].map((at, k) => pairs.map(pair => at(pair[k])));
  const outs = [outward(paths[0], -1), outward(paths[1], 1)];
  const sides = pairs.map((_, i) => [rim.front(paths[0][i], outs[0][i]), rim.rear(paths[1][i], outs[1][i])]);
  join(skin, [...sleeve(sides[0], full, direction(...paths), root), ...sides.map(pair => cut(...pair, full.map(x => x * rim.free(pair[0].p[1]))))],
    i => i <= SLEEVE.length || pairs[i - SLEEVE.length][1] > fitting ? ZONE.TRIM : ZONE.CARBON);
  skin.emit(mesh);
}

// ---- Wishbones ---------------------------------------------------------------------------------------------------------
const REACH = 60, BLEND = 110;   // mm: how far from its edges a face is full, and how long the diving leg takes to part from the stem
const smooth = t => sstep(0, 1, t);

// The edge of a face in plan is a line of points { at: [s, w], top, hold, soft }. A field is a smooth face hung between such lines. Close to
// a line it has the height `top`; between them the lines share it by the inverse of their distance, and it bulges by up
// to `full(w)` where all of them are REACH or further away. So a leg, the throat and the stem are one surface without a seam.
// Distance and height come from integrals along the line, over 1 / distance cubed, so that no corner of it shows in the face. A line
// lets go of the face where its `hold` falls from 1 to 0, and pulls only from `soft` millimetres on.
function field(lines, full) {
  const spans = lines.map(line => line.slice(1).map((b, i) => {
    const a = line[i], ds = b.at[0] - a.at[0], dw = b.at[1] - a.at[1], length = Math.hypot(ds, dw), [p, q] = [a, b].map(x => x.hold ?? 1);
    return {
      at: a.at, s: ds / length, w: dw / length, length, hold: p, less: (q - p) / length,
      top: a.top * p, rise: (b.top * q - a.top * p) / length, soft: (((a.soft ?? 0) + (b.soft ?? 0)) / 2) ** 2,
    };
  }));
  return (s, w) => {
    let pull = 0, sum = 0;
    for (const line of spans) {
      let near = 0, height = 0;
      for (const span of line) {
        const x = s - span.at[0], y = w - span.at[1], foot = x * span.s + y * span.w, off = Math.max((x * span.w - y * span.s) ** 2 + span.soft, 1e-6);
        const from = -foot, to = span.length - foot, r0 = Math.sqrt(off + from * from), r1 = Math.sqrt(off + to * to);
        const even = (to / r1 - from / r0) / off, tilt = 1 / r0 - 1 / r1;
        near += (span.hold + span.less * foot) * even + span.less * tilt;
        height += (span.top + span.rise * foot) * even + span.rise * tilt;
      }
      const share = Math.sqrt(Math.max(near, 1e-12) / 2);
      pull += share;
      sum += share * height / Math.max(near, 1e-12);
    }
    return sum / pull + full(w) * (1 - (1 - Math.min(1, 1 / (pull * REACH))) ** 2);
  };
}

// A line that runs on straight beyond its first point, its last or both.
function longer(line, first, last) {
  const on = (a, b) => {
    const x = 150 / Math.hypot(b.at[0] - a.at[0], b.at[1] - a.at[1]);
    return { at: [0, 1].map(i => b.at[i] + x * (b.at[i] - a.at[i])), top: b.top + x * (b.top - a.top) };
  };
  return [...(first ? [on(line[1], line[0])] : []), ...line, ...(last ? [on(line.at(-2), line.at(-1))] : [])];
}

// Points [i, s, w, top] of an edge as a line twice as dense.
function fine(rows) {
  const curve = columns(rows);
  return linspace(0, rows.length - 1, 2 * rows.length - 1).map(i => { const [s, w, top] = curve.map(c => c.eval(i)); return { at: [s, w], top }; });
}

// Rows [half width, aft, ...] as a smooth curve, sampled every `step(distance to the last row)` millimetres.
function sampled(rows, step) {
  const along = [0];
  rows.slice(1).forEach((row, i) => along.push(along[i] + Math.hypot(row[0] - rows[i][0], row[1] - rows[i][1])));
  const curve = columns(rows.map((row, i) => [along[i], ...row])), total = along.at(-1), at = [total];
  while (at[0] > 0) { const next = at[0] - step(total - at[0]); at.unshift(next < .5 * step(total) ? 0 : next); }
  return at.map(x => curve.map(c => c.eval(x)));
}

// The edges of a wishbone. `front` and `rear` are its outer edges from the body to the ball joint. The inner edges of the
// legs meet in the throat. Their rows, [half width, aft, height, half thickness, depth of the rounding, half width on the
// outer edge], start at the end of the sleeve, and both legs end in the row `throat`. The leg `under` (0 front) dives under
// the rim there. Outboard of the throat the two halves share a middle line.
// A leg is { outer, inner, last }: the stations of its edges and the index of the throat. Its outer edge runs on along the stem.
function wishboneShape({ half, front, rear, fore, aft, throat, under: dive, full = [2, 2] }, joint) {
  const rim = rims(half, 1.1, joint), outer = [edge(front, joint, -1), edge(rear, joint, 1)], stay = dive === undefined ? 1 : 1 - dive;
  const legStep = left => Math.min(38, 3.2 + .26 * left), stemStep = w => Math.min(28, 4 + .24 * (w - throat[5]));
  const legs = [fore, aft].map((rows, k) => k === dive ? [...sampled(rows, legStep), throat] : sampled([...rows, throat], legStep));
  const widths = [];
  for (let w = throat[5] + 4; w < rim.end - 6; w += stemStep(w)) widths.push(w);
  widths.push(rim.end);

  const outerEdges = legs.map((leg, k) => {
    const path = [...leg.map(row => row[5]), ...widths].map(outer[k]), away = outward(path, k ? 1 : -1);
    return path.map((p, i) => [rim.front, rim.rear][k](p, away[i]));
  });
  const stations = rows => {
    const path = rows.map(([w, s, h]) => [s, w, h]), out = outward(path, 1);
    return rows.map((row, i) => ({ p: path[i], out: out[i], half: row[3], depth: row[4], angles: row[3] < 2 ? THIN_NOSE : NOSE }));
  };
  const innerEdges = () => {
    if (dive !== undefined) return legs.map((leg, k) => { const rows = k === dive ? leg.slice(0, -1) : leg; return k ? stations(rows.toReversed()).reverse() : stations(rows); });
    // Without a diving leg one edge runs round the throat from leg to leg.
    const round = stations([...legs[0], ...legs[1].slice(0, -1).reverse()]), turn = legs[0].length;
    return [round.slice(0, turn), round.slice(turn - 1).reverse()];
  };
  const inner = innerEdges(), apex = inner[stay].at(-1);
  const [frontS, rearS] = outer.map(at => at(throat[5])[0]), share = (crest(apex)[0] - frontS) / (rearS - frontS);
  const middle = widths.map((w, i) => {
    const [a, b] = outerEdges.map((edges, k) => edges[legs[k].length + i].p);
    return vLerp(a, b, lerp(share, .5, smooth((w - throat[0]) / (rim.end - throat[0]))));
  });
  return { legs: legs.map((leg, k) => ({ outer: outerEdges[k], inner: inner[k], last: leg.length - 1 })), dive, stay, apex, middle, full, free: rim.free };
}

// The rim over the slot runs from the throat (u = 0) to the outer edge of the diving leg (u = 1).
function slotRim({ legs, dive, apex }, u) {
  const { outer, last } = legs[dive], p = vLerp(crest(apex), crest(outer[last]), u), bow = RIM * Math.sin(Math.PI * Math.min(1, u / (1.6 * TIP))) ** 2;
  return [p[0] + bow * apex.out[0], p[1] + bow * apex.out[1]];
}

// Height of a face over the place [s, w] of leg k, at the share u of the chord from its inner edge. `outside` and `inside`
// are the lines the face hangs from. The diving leg has a face of its own that passes into the stem.
function hang(shape, outside, inside, swell, upper) {
  const { dive, stay } = shape, edges = outside.map(line => longer(line, true, true));
  if (dive === undefined) {
    const whole = field([...edges, longer([...inside[0], ...inside[1].slice(0, -1).reverse()], true, true)], swell);
    return (k, s, w) => whole(s, w);
  }
  // The rim over the slot is a cut through the stem, held by the throat only at its beginning.
  const hem = linspace(.05, 1, 20).map(x => ({ at: slotRim(shape, x * TIP), top: inside[stay].at(-1).top, hold: 1 - smooth(x), soft: 45 * x ** 1.6 }));
  const whole = field([...edges, [...longer(inside[stay], true, false), ...hem]], swell);
  const alone = field([edges[dive], longer(inside[dive], true, true)], swell);
  return (k, s, w, u) => {
    const stem = whole(s, w), before = k === dive ? slotRim(shape, u)[1] - w : 0;
    if (before <= 0) return stem;
    const leg = alone(s, w), joins = upper ? smooth(u / TIP) : 1;
    return leg + (stem - leg) * joins * (1 - smooth(before / BLEND));
  };
}

// The upper (sign 1) or the lower face (sign -1): its height, and how steeply it climbs from the stations of each edge.
// A rounding ends where it has the slope of the face, and the face starts at the height of that end. A few rounds settle both.
function wishboneFace(shape, sign) {
  const { legs, free, full } = shape, bulge = full[sign > 0 ? 0 : 1], swell = w => bulge * free(w);
  const line = (edges, slopes) => fine(edges.map((e, i) => {
    const [s, w] = crest(e), slope = Math.max(0, slopes?.[i] ?? 2 * bulge / REACH);
    return [i, s, w, sign * e.p[2] + Math.hypot(e.half, slope * e.depth)];
  }));
  let outer = [], inner = [], height;
  for (let round = 0; round < 3; round++) {
    height = hang(shape, legs.map((leg, k) => line(leg.outer, outer[k])), legs.map((leg, k) => line(leg.inner, inner[k])), swell, sign > 0);
    const climb = (k, e, u) => { const c = crest(e), at = d => { const [s, w] = vSub(c, vScale(e.out, d)); return height(k, s, w, u); }; return (at(4) - at(.01)) / 3.99; };
    outer = legs.map((leg, k) => leg.outer.map(e => climb(k, e, 1)));
    inner = legs.map((leg, k) => leg.inner.map(e => climb(k, e, 0)));
  }
  return { sign, outer, inner, height: (k, s, w, u) => sign * height(k, s, w, u) };
}

// A point of a rounded edge that knows its normal.
const onRim = (e, a) => Object.assign(onEdge(e, a), { n: vNorm(vAdd(vScale(e.out, Math.cos(a * RAD) / e.depth), vScale(UP, Math.sin(a * RAD) / e.half))) });
// The rounding of an edge, squeezed so that it ends with the slopes [upper, lower] of the two faces.
const rounding = (e, slopes) => e.angles.map(a => onRim(e, a * leaves(e, slopes[a > 0 ? 0 : 1]) / 90));

// A point of a face, with its normal, at the share u of a chord.
function onFace(face, k, [s, w], u, chord) {
  const long = chord[0] ** 2 + chord[1] ** 2, h = (ds, dw) => face.height(k, s + ds, w + dw, u + (ds * chord[0] + dw * chord[1]) / long);
  return Object.assign([s, w, h(0, 0)], { n: vNorm(vScale([h(-1, 0) - h(1, 0), h(0, -1) - h(0, 1), 2], face.sign)) });
}

// Cut i through one half of a wishbone, from the middle line or the inner edge of the leg to the outer edge. The rows are those
// of `cut`. With `round` both edges have the points of a thick one, for the sleeve that grows out of the cut.
function wishboneCut({ legs, dive, stay, apex, middle, full }, faces, k, i, round = false) {
  const leg = legs[k], shaped = e => e && (round ? { ...e, angles: finer(e.angles) } : e);
  const outer = shaped(leg.outer[i]), inner = shaped(leg.inner[i] ?? (i === leg.last ? apex : undefined));
  const outerSlopes = faces.map(face => face.outer[k][i]), innerSlopes = inner && faces.map(face => face.inner[k][i] ?? face.inner[stay].at(-1));
  const across = (side, shares) => {
    const face = faces[side], to = onRim(outer, face.sign * leaves(outer, outerSlopes[side]));
    const from = inner ? onRim(inner, face.sign * leaves(inner, innerSlopes[side])) : middle[i - leg.last - 1], chord = vSub(to, from);
    return shares.map(u => u === 1 ? to : !u && inner ? from : onFace(face, k, vLerp(from, to, u), u, chord));
  };
  const shares = full[0] > FULL || (k === dive && i === leg.last) ? SHARES : FEWER;
  const above = across(0, shares), below = across(1, BELOW), outside = rounding(outer, outerSlopes), inside = inner && rounding(inner, innerSlopes);
  return k ? [inside, above, outside, below] : [outside, above.toReversed(), inside?.toReversed(), below.toReversed()];
}

// The diving leg ends under the rim. After its last cut, `before`, follow its end, the dark foot of the slot, the wall up to
// the rim and the rim, which carries on into the cut `stem`.
function slotCuts(shape, [upper], before, stem) {
  const { legs, dive, stay, apex } = shape, rimAt = u => slotRim(shape, u), gap = vSub(crest(legs[dive].inner.at(-1)), crest(apex));
  const open = SHARES.map(u => u < TIP ? 1 - (u / TIP) ** 2.2 : 0), chord = vSub(rimAt(1), rimAt(0));
  const crown = leaves(apex, upper.inner[stay].at(-1)), start = onRim(apex, crown);
  // Rows run from the inner edge out, roundings from the top down.
  const outwards = row => dive ? row : row.toReversed(), down = row => dive ? row.toReversed() : row, inner = dive ? 0 : 2;
  const rim = outwards(stem[1]).map((p, i) => !i ? start : SHARES[i] < 1 ? onFace(upper, stay, rimAt(SHARES[i]), SHARES[i], chord) : p);
  const end = rim.map((p, i) => open[i] ? onFace(upper, dive, vAdd(p, vScale(gap, open[i])), SHARES[i], chord) : p);
  const edge = down(before[inner]).map((p, _, all) => vAdd(p, vSub(end[0], all[0]))), shut = edge.map((p, i) => [...edge[Math.max(i, edge.length >> 1)], DARK]);
  const foot = end.map((p, i) => !i ? shut[0] : open[i] ? [p[0], p[1], p[2] - 2 * THIN * open[i], DARK] : p);
  const wall = NOSE.slice(1, -1).map((a, j) => {
    const drop = vSub(onEdge(apex, a > 0 ? a * crown / 90 : a), start);
    return rim.map((p, i) => open[i] ? [...vAdd(p, vScale(drop, open[i])), SHADE[j]] : p);
  });
  const under = [-60, -90].map(a => [...onEdge(apex, a), DARK]), edges = [edge, shut, under].map(down);
  return [end, foot, ...wall, rim].map((row, i) => {
    const cut = i ? [] : [...stem];
    cut[1] = outwards(row);
    cut[inner] = edges[i];
    return cut;
  });
}

// A wishbone as `wishboneShape` describes it. At the body each leg ends in a root that reaches `length` further in and has the form
// `collar`: rows of [distance from its end, how far it flares, how far its upper side rises]. Its front edge flares only by the
// part `flare`. `full` holds how far the upper and the lower face bulge at most.
function addWishbone(mesh, { roots, screws = [], boss, ...blade }, joint) {
  const skin = new Skin(), shape = wishboneShape(blade, joint), faces = [1, -1].map(sign => wishboneFace(shape, sign));
  shape.legs.forEach(({ outer, inner, last }, k) => {
    const cuts = outer.map((_, i) => wishboneCut(shape, faces, k, i));
    if (k === shape.dive) cuts.splice(last, 1, ...slotCuts(shape, faces, cuts[last - 1], cuts[last]));
    const along = direction(...[outer.slice(0, inner.length), inner].map(edges => edges.map(e => e.p))), wall = wishboneCut(shape, faces, k, 0, true);
    const { length, collar = SLEEVE, flare = 1 } = roots[k];
    const root = collar.map(([d, size, lift]) => grown(wall, vScale(along, d - length), size, flare, lift));
    join(skin, [...root, ...cuts], i => i <= collar.length ? ZONE.TRIM : ZONE.CARBON);
  });
  skin.emit(mesh);
  for (const [s, w] of screws) addScrew(mesh, skin.top(s, w));
  if (boss) addBoss(mesh, skin, boss);
}

// A cut moved by `shift` and grown by `size` along its normals, at the front edge by the part `flare` of it. So the faces and
// the edges stay joined, and a thin rear edge becomes the round end of the collar at the wall (006, 007, 008, 013). Its upper side
// rises by `lift`, which fades out round the edges.
function grown(cut, shift, size, flare, lift = 0) {
  const [front, , rear] = cut, a = front[Math.floor(front.length / 2)], b = rear[Math.floor(rear.length / 2)], chord = vSub(b, a), length = vDot(chord, chord);
  return cut.map(row => row.map(p => {
    const u = Math.min(1, Math.max(0, vDot(vSub(p, a), chord) / length));
    return vAdd(vAdd(p, shift), vAdd(vScale(p.n, size * lerp(flare, 1, u)), vScale(UP, lift * (1 + p.n[2]) / 2)));
  }));
}

// A round form under the skin that stands out of the upper face: its middle in plan, its radius at the foot, its height.
function addBoss(mesh, skin, { at: [s0, w0], radius, height }) {
  const profile = [[1, -.05], [.9, .2], [.76, .62], [.56, .93], [.3, 1]], angles = linspace(0, 2 * Math.PI, 21).slice(0, -1);
  const point = (r, z, slope, a) => {
    const side = [Math.cos(a), Math.sin(a), 0], base = skin.top(s0 + radius * r * side[0], w0 + radius * r * side[1]);
    const n = vNorm(vAdd(base.n, vScale(side, -slope * height / radius)));
    return mesh.v(vScale(vAdd(base.p, vScale(UP, height * z)), MM), n, ZONE.CARBON, .68 + .1 * n[2]);
  };
  const rings = profile.map(([r, z], i) => {
    const [a, b] = [profile[i - 1], profile[i + 1]], slope = a && b ? (b[1] - a[1]) / (b[0] - a[0]) : 0;
    return angles.map(angle => point(r, z, slope, angle));
  });
  const next = i => (i + 1) % angles.length, middle = point(0, 1, 0, 0);
  for (let k = 1; k < rings.length; k++) angles.forEach((_, i) => mesh.quad(rings[k - 1][i], rings[k - 1][next(i)], rings[k][next(i)], rings[k][i]));
  angles.forEach((_, i) => mesh.tri(rings.at(-1)[i], rings.at(-1)[next(i)], middle));
}

// A flat screw head with a chamfered edge.
function addScrew(mesh, { p, n }, r = 3.6) {
  const t = vNorm(vCross([0, 1, 0], n)), b = vCross(n, t), angles = linspace(0, 2 * Math.PI, 11).slice(0, -1);
  const ring = (radius, lift, tilt) => angles.map(a => {
    const side = vAdd(vScale(t, Math.cos(a)), vScale(b, Math.sin(a)));
    return mesh.v(vScale(vAdd(p, vAdd(vScale(side, radius), vScale(n, lift))), MM), vAdd(vScale(n, 1 - tilt), vScale(side, tilt)), ZONE.TRIM, .7);
  });
  const foot = ring(r, -.4, .5), rim = ring(r - .5, .35, .5), head = ring(r - .5, .35, 0);
  for (let i = 0; i < angles.length; i++) { const j = (i + 1) % angles.length; mesh.quad(foot[i], foot[j], rim[j], rim[i]); }
  for (let i = 2; i < angles.length; i++) mesh.tri(head[0], head[i - 1], head[i]);
}

export { addLink, addWishbone, addScrew };
