// Skins and small fittings shared by the floor, the tail and the wings. Car frame [s aft, w right, h up], metres.
import { ZONE } from '../../carslot.js';
import { bisector, chordLengths, clamp, cubicPts, emitLattice, emitRevolve, lerp, linspace, pchipPts, splineTangent, sstep, sstep5, vAdd, vCross, vDot, vLen, vLerp, vNorm, vScale, vSub } from './cad.js';

// ---- Lines ------------------------------------------------------------------------------------------------------------
// Rows of a skin hold plain points, or { p, n } where a point brings its own outward normal.
const pointOf = q => q.p ?? q;
const angle = (u, v) => Math.atan2(vLen(vCross(u, v)), vDot(u, v));

// How many chords the short piece of curve a, b, c takes, if none may stray more than `sag` or be longer than `step`.
function chordsOver(a, b, c, sag, step) {
  const u = vSub(b, a), v = vSub(c, b), length = vLen(u) + vLen(v), turn = 2 * angle(u, v);
  return Math.max(length / step, Math.sqrt(length * turn / (8 * sag)));
}

// Parameters from a to b, closer together where the curves bend. `curves(t)` gives points that are followed together: no
// chord strays more than `sag` from any of them, and none is longer than `step`.
function spaced(curves, a, b, sag, step) {
  const pieces = 240, at = i => lerp(a, b, i / pieces), chords = [0];
  let from = curves(a);
  for (let i = 1; i <= pieces; i++) {
    const half = curves(at(i - .5)), to = curves(at(i));
    chords.push(chords[i - 1] + Math.max(...half.map((p, k) => chordsOver(from[k], p, to[k], sag, step))));
    from = to;
  }
  let i = 1;
  return linspace(0, chords[pieces], Math.ceil(chords[pieces]) + 1).map(x => {
    while (i < pieces && chords[i] < x) i++;
    return at(i - 1 + (x - chords[i - 1]) / (chords[i] - chords[i - 1]));
  });
}

// The number between low and high up to which `holds` is true.
function border(holds, low, high) {
  for (let i = 0; i < 26; i++) {
    const x = (low + high) / 2;
    if (holds(x)) low = x; else high = x;
  }
  return low;
}

// Direction at b of the line a, b, c. A neighbour that is missing or coincides with b does not count.
function heading(a, b, c) {
  const back = a ? vSub(b, a) : [0, 0, 0], ahead = c ? vSub(c, b) : [0, 0, 0];
  if (vLen(back) < 1e-7) return vNorm(ahead);
  return vLen(ahead) < 1e-7 ? vNorm(back) : splineTangent(a, b, c);
}

// ---- Skins ------------------------------------------------------------------------------------------------------------
// Of a closed ring, whose last point repeats the first: its middle, and a vector square to it, twice its area long.
const middle = ring => vScale(ring.slice(1).reduce(vAdd), 1 / (ring.length - 1));
const area = ring => ring.slice(1).reduce((sum, p, j) => vAdd(sum, vCross(vSub(ring[j], ring[0]), vSub(p, ring[0]))), [0, 0, 0]);

// Skin through closed rings, with a flat face on each end named in `ends`. Where the rings turn by more than `crease` the
// skin has an edge. `centre` marks a first ring that lies on the car's centre plane.
function loft(mesh, rows, { zone = ZONE.CARBON, ao = 1, part = 0, mirror = true, centre = false, crease = Math.PI, ends = [!centre, true] } = {}) {
  const start = mesh.vertexCount, first = mesh.i.length;
  const rings = rows.map(row => row.map(pointOf)), mids = rings.map(middle), count = rings.length, m = rings[0].length - 1;
  const before = j => (j + m - 1) % m; // the column before j, round the ring
  const k = Math.min(count >> 1, count - 2), side = vDot(area(rings[k]), vSub(mids[k + 1], mids[k])) > 0 ? -1 : 1;
  const sharp = rings[0].slice(1).map((_, j) => rings.some(ring => angle(vSub(ring[j], ring[before(j)]), vSub(ring[j + 1], ring[j])) > crease));
  let last;
  rings.forEach((ring, i) => {
    // The vertices that column j shares with the column before it and with the one after it.
    const row = sharp.map((edge, j) => {
      const p = ring[j], along = centre && !i ? [0, 1, 0] : heading(rings[i - 1]?.[j], p, rings[i + 1]?.[j]);
      const put = around => mesh.v(p, rows[i][j].n ?? vScale(vCross(along, around), side), zone, ao, 0, 0, part);
      if (edge) return [put(heading(ring[before(j)], p)), put(heading(null, p, ring[j + 1]))];
      const id = put(heading(ring[before(j)], p, ring[j + 1]));
      return [id, id];
    });
    if (i) for (let j = 0; j < m; j++) mesh.quad(last[before(j)][1], row[before(j)][1], row[j][0], last[j][0]);
    last = row;
  });
  [[0, 1], [count - 1, count - 2]].forEach(([i, inside], e) => {
    if (!ends[e]) return;
    const n = area(rings[i]), away = vDot(n, vSub(mids[i], mids[inside])) > 0 ? 1 : -1;
    endFace(mesh, rings[i], vScale(n, away), { zone, ao, part });
  });
  if (mirror) mesh.mirrorRange(start, first);
}

// Flat face inside a closed ring, laid as rungs between its two halves so that a bent foil section stays covered.
function endFace(mesh, ring, normal, { zone, ao, part }) {
  const m = ring.length - 1, ids = ring.slice(0, m).map(p => mesh.v(p, normal, zone, ao * .9, 0, 0, part));
  for (let j = 0; 2 * j < m - 1; j++) mesh.quad(ids[j], ids[j + 1], ids[m - j - 1], ids[(m - j) % m]);
}

// A plate cut to a closed outline in the [s, h] plane, `half` thick on either side of w.
const CREASE = .7; // turn in radians that makes an edge
function plate(mesh, outline, w, half, opts) {
  loft(mesh, [-1, 1].map(side => outline.map(([s, h]) => [s, w + side * half, h])), { crease: CREASE, ...opts });
}

// Thin sheet about a net of points on its middle surface, `half` thick (a length, or a function of the point) on either side.
// `open(i, j, k, l)` tells whether the border between the neighbouring points (i, j) and (k, l) is a free edge, which gets a
// round rim. `hidden(i, j, upper)`: other parts cover that side of the cell which ends at point (i, j), and it is left out.
function sheet(mesh, net, { half, open = () => true, hidden = () => false, zone = ZONE.CARBON, ao = .85, part = 0, mirror = true }) {
  const start = mesh.vertexCount, first = mesh.i.length, points = net.map(row => row.map(pointOf));
  const nodes = net.map((row, i) => row.map((q, j) => {
    const p = points[i][j], along = () => heading(points[i - 1]?.[j], p, points[i + 1]?.[j]), across = () => heading(points[i][j - 1], p, points[i][j + 1]);
    const normal = vNorm(q.n ?? vCross(along(), across())), g = typeof half === 'function' ? half(p) : half;
    const upper = mesh.v(vAdd(p, vScale(normal, g)), normal, zone, ao, 0, 0, part);
    const lower = mesh.v(vSub(p, vScale(normal, g)), vScale(normal, -1), zone, ao * .9, 0, 0, part);
    return { p, normal, g, upper, lower, place: [i, j] };
  }));
  for (let i = 1; i < net.length; i++) for (let j = 1; j < net[0].length; j++) {
    const a = nodes[i - 1][j - 1], b = nodes[i][j - 1], c = nodes[i][j], d = nodes[i - 1][j];
    if (!hidden(i, j, true)) mesh.quad(a.upper, b.upper, c.upper, d.upper);
    if (!hidden(i, j, false)) mesh.quad(a.lower, d.lower, c.lower, b.lower);
  }
  sheetRim(mesh, nodes, open, { zone, ao, part });
  if (mirror) mesh.mirrorRange(start, first);
}

// Half round along the free edges of a sheet.
function sheetRim(mesh, nodes, open, { zone, ao, part }) {
  const column = j => nodes.map(row => row[j]);
  const around = [column(0), nodes.at(-1), column(-1 + nodes[0].length).reverse(), nodes[0].toReversed()].flatMap(side => side.slice(0, -1));
  const next = k => (k + 1) % around.length, free = around.map(({ place }, k) => open(...place, ...around[next(k)].place));
  const rim = around.map(({ p, normal, g, upper, lower }, k) => {
    const [before, after] = [free.at(k - 1) && around.at(k - 1).p, free[k] && around[next(k)].p];
    if (!before && !after) return null;
    const out = vNorm(vCross(before && after ? bisector(before, p, after) : heading(before, p, after), normal));
    return [upper, ...[Math.PI / 3, 2 * Math.PI / 3].map(a => {
      const d = vAdd(vScale(normal, Math.cos(a)), vScale(out, Math.sin(a)));
      return mesh.v(vAdd(p, vScale(d, g)), d, zone, ao, 0, 0, part);
    }), lower];
  });
  free.forEach((edge, k) => {
    const a = rim[k], b = rim[next(k)];
    if (edge) for (let j = 1; j < a.length; j++) mesh.quad(a[j - 1], a[j], b[j], b[j - 1]);
  });
}

// ---- Fittings ---------------------------------------------------------------------------------------------------------
// Round bar through `rows` of [distance along, radius] from a towards b. Each row is shaded along the chord between its
// neighbours, so that a small chamfer does not bend the look of the long face beside it.
function bar(mesh, a, b, rows, sides, opts) {
  const along = vNorm(vSub(b, a)), u = vNorm(vCross(along, Math.abs(along[2]) > .9 ? [1, 0, 0] : [0, 0, 1])), v = vCross(along, u);
  loft(mesh, rows.map(([t, r], i) => {
    const [t0, r0] = rows[Math.max(i - 1, 0)], [t1, r1] = rows[Math.min(i + 1, rows.length - 1)];
    return linspace(0, 2 * Math.PI, sides + 1).map(q => {
      const out = vAdd(vScale(u, Math.cos(q)), vScale(v, Math.sin(q)));
      return { p: vAdd(vAdd(a, vScale(along, t)), vScale(out, r)), n: vNorm(vAdd(vScale(out, t1 - t0), vScale(along, r0 - r1))) };
    });
  }), opts);
}

// Box over the ranges [from, to] along s, w and h. Its edges are bevelled and shaded as rounds.
function block(mesh, extent, bevel, { zone = ZONE.MACHINED, mirror = false } = {}) {
  const start = mesh.vertexCount, first = mesh.i.length;
  // Bit k of a corner's number says on which side of axis k it lies. It has one vertex on every face that meets there.
  const corners = [0, 1, 2, 3, 4, 5, 6, 7].map(c => [0, 1, 2].map(axis => {
    const far = k => c >> k & 1, n = [0, 0, 0];
    n[axis] = far(axis) ? 1 : -1;
    return mesh.v(extent.map((range, k) => range[far(k)] + (k === axis ? 0 : far(k) ? -bevel : bevel)), n, zone);
  }));
  for (const axis of [0, 1, 2]) {
    const [u, v] = [(axis + 1) % 3, (axis + 2) % 3], a = 1 << u, b = 1 << v, up = 1 << axis;
    for (const c of [0, up]) mesh.quad(corners[c][axis], corners[c + a][axis], corners[c + a + b][axis], corners[c + b][axis]);
    for (const c of [0, a, b, a + b]) mesh.quad(corners[c][u], corners[c + up][u], corners[c + up][v], corners[c][v]);
  }
  for (const [x, y, z] of corners) mesh.tri(x, y, z);
  if (mirror) mesh.mirrorRange(start, first);
}

// Flush screw with a recessed socket at p, its head facing n. The head's rows are [share of the radius, height in metres].
const SCREW = [[1, -.0008], [1, .0004], [.86, .0008], [.42, .0008], [.34, .0001], [0, .0001]];
function screw(mesh, p, n, radius, part = 0) {
  const t = vNorm(vCross([1, 0, 0], n)), u = vCross(n, t), turned = ([a, b, c]) => vAdd(vScale(n, c), vAdd(vScale(t, a), vScale(u, b)));
  emitRevolve(mesh, [0, 0, 0], 'h', SCREW.map(([r, a]) => ({ r: radius * r, a, sharp: true })), 10, {
    mirror: true, closedProfile: false, zone: ZONE.TRIM, part,
    squishFn(q, normal) { q.splice(0, 3, ...vAdd(p, turned(q))); normal.splice(0, 3, ...turned(normal)); },
  });
}

// ---- Foils ------------------------------------------------------------------------------------------------------------
// One face of a foil's section, from the nose back: a square-root nose under a quartic with the coefficients c in mm, tangent to
// a round tail of radius r. `sign` is 1 for the upper face.
function foilFace(c, sign, hooked, { chord, r, at }) {
  const run = chord - r, lean = Math.atan2(c[4], run) - Math.asin(r / Math.hypot(c[4], run)), end = 1 - r * (1 - Math.sin(lean)) / chord;
  const height = x => {
    const y = 1 - x, quartic = c[0] * y ** 4 + 4 * c[1] * y ** 3 * x + 6 * c[2] * (x * y) ** 2 + 4 * c[3] * y * x ** 3 + c[4] * x ** 4;
    return sign * (quartic * Math.sqrt(x) * y + r * Math.cos(lean) * x);
  };
  const noseWay = hooked ? [1, .25] : [0, sign];
  const skin = at.map(x => [end * x, height(x) / 1000, ...x ? [end * chord, (height(x + 1e-5) - height(x - 1e-5)) / 2e-5] : noseWay]);
  const tail = linspace(lean, Math.PI / 2, 3).slice(1).map(a => [1 - r * (1 - Math.sin(a)) / chord, sign * r * Math.cos(a) / 1000, Math.cos(a), -sign * Math.sin(a)]);
  return [...skin, ...tail];
}

// Section of a foil, closed: from the tail over the top to the nose and back underneath, as [fraction of the chord, height in
// metres] with the direction of travel [along the chord, up]. `shape` holds the chord and the tail's radius r in mm, and the
// stations `at` as fractions of the chord. A `blunt` one starts and ends in the middle of its tail.
function foilSection(shape, { top, bottom }) {
  // Where the upper face falls from the nose, the nose is a hook, and its tip faces up and a little forward.
  const hooked = top[0] < 0, end = shape.blunt ? [[1, 0, 0, 1]] : [];
  const over = foilFace(top, 1, hooked, shape).reverse().map(([x, y, dx, dy]) => [x, y, -dx, -dy]);
  return [...end, ...over, ...foilFace(bottom, -1, hooked, shape).slice(1), ...end];
}

// A foil by distance t along its span, through `table` rows of [nose s, w, h, tail s, w, h] in mm. A seventh number scales the
// heights of the section there, an eighth is the width of a flat face across a blunt tail. `shape.wing` turns into
// `shape.vane` where the foil turns down, and into `shape.middle` towards the middle of the car, if there are any. `centre`:
// the first row lies on the car's centre plane.
function foil(table, shape, centre = false) {
  const rows = table.map(row => row.slice(0, 6).map(x => x / 1000)), wing = foilSection(shape, shape.wing);
  const [vane, inner] = [shape.vane, shape.middle].map(other => foilSection(shape, other ?? shape.wing).map((q, j) => q.map((x, k) => x - wing[j][k])));
  const along = chordLengths(rows.map(r => vLerp(r.slice(0, 3), r.slice(3), .5))), end = along.at(-1);
  const rails = rows[0].map((_, k) => cubicPts(rows.map((r, i) => [along[i], r[k]]), centre && k % 3 !== 1 ? 0 : null));
  const depth = cubicPts(table.map((row, i) => [along[i], row[6] ?? 1])), face = pchipPts(table.map((row, i) => [along[i], (row[7] ?? 0) / 2]));
  const half = (wing.length - 1) / 2, side = j => (j % (2 * half) ? Math.sign(half - j) : 0); // the ring's first half is the upper side

  const at = t => {
    const p = rails.map(r => r.eval(t)), v = rails.map(r => r.deriv(t)), nose = p.slice(0, 3), tail = p.slice(3);
    const back = vNorm(vSub(tail, nose)), up = vNorm(vCross(vSub(tail, nose), vAdd(v.slice(0, 3), v.slice(3)))), scale = depth.eval(t);
    const turned = sstep5(.84, 1, nose[1]), inside = sstep(.25, .04, nose[1]);
    // Point j of the section here, as in foilSection.
    const sectionPoint = j => {
      const [x, y, dx, dy] = wing[j].map((x, k) => x + turned * vane[j][k] + inside * inner[j][k]);
      const wedge = side(j) * face.eval(t); // half the blunt tail, in mm
      return [x, y + wedge * x / 1000, dx, dy + wedge * dx / shape.chord];
    };
    return { back, up: vScale(up, scale), sectionPoint, place: ([x, y]) => vAdd(vLerp(nose, tail, x), vScale(up, y * scale)) };
  };
  const corner = ({ sectionPoint, place }, j) => place(sectionPoint(j));
  // Point j of the section at t with its normal, square to the section and to the line that the point draws along the span.
  const point = (t, j) => {
    const frame = at(t), [, , dx, dy] = frame.sectionPoint(j), span = vSub(corner(at(t + 1e-4), j), corner(at(t - 1e-4), j));
    return { p: corner(frame, j), n: vNorm(vCross(span, vAdd(vScale(frame.back, dx), vScale(frame.up, dy)))) };
  };
  const ring = t => wing.map((_, j) => point(t, j));
  // The section where the skin meets a cut. `past(p, j)` is the distance from point j on to the cut along the span.
  const cut = (t, past) => wing.map((_, j) => {
    for (let i = 0; i < 4; i++) t += past(corner(at(t), j), j);
    return point(t, j);
  });
  const stations = (a, b, sag = .00022) => spaced(t => [0, .4, 1].map(x => at(t).place([x, 0])), a, b, sag, .055);
  return { end, at, ring, cut, stations };
}

// ---- Struts -----------------------------------------------------------------------------------------------------------
// Point at t of a conic that leaves (0, 0) level and ends at (1, 1), its run and its rise scaled to 1. Its end tangent meets the
// level at `knee`; at 1 it ends upright. `weight` 1 makes it a parabola, the cosine of half its turn an arc of a circle.
function conic(knee, weight, t) {
  const pull = 2 * weight * t * (1 - t), all = (1 - t) ** 2 + pull + t * t;
  return [(pull * knee + t * t) / all, t * t / all];
}

// Points of the quarter round that crowns or foots a flank: near a circle as far as its run, its height and the slope it ends
// with allow. `turn` is its angle.
function quarterRound(run, height, slope, turn, count) {
  const knee = clamp(1 - height / (slope * run), .5, 1), weight = lerp(1, Math.cos(turn / 2), 2 * knee - 1);
  return linspace(0, 1, count).map(t => conic(knee, weight, t));
}

// Height of a strut's foot across its width at station s: a parabola through three points of the skin, `lip` above it.
function footHeight(skin, s, inner, outer, lip) {
  const middle = (inner + outer) / 2, wide = Math.max(outer - inner, 1e-6), [a, b, c] = [inner, middle, outer].map(w => skin(s, w).h + lip);
  return w => {
    const x = 2 * (w - middle) / wide;
    return b + x * (c - a) / 2 + x * x * ((a + c) / 2 - b);
  };
}

// The skin of a strut (see there) as a function of q, the fraction of the way from its nose to its rear edge: a column of
// points from the outboard edge of the foot over the crest to the inboard one.
const FILLET = 9, CROWN = 4; // points on either round of a flank
function strutColumn({ nose, heel, tip, skin, crest, rear, foot, blade, rise, lip, crown, corner, sag }) {
  const heelH = skin(heel, foot(heel)[0]).h, tipH = crest.eval(tip), up = t => lerp(heelH, tipH, t);
  // Points on the flank between fillet and crown, as fractions of its height.
  const low = rise / (tipH - heelH), levels = spaced(t => [[rear.eval(up(t)), 0, up(t)]], low, 1, sag, .06).slice(1, -1).map(t => (t - low) / (1 - low));

  return q => {
    const atFoot = lerp(nose, heel, q), atCrest = lerp(nose, tip, q), [inner, outer] = foot(atFoot), wide = outer - inner;
    const ground = footHeight(skin, atFoot, inner, outer, lip), middle = ground((inner + outer) / 2);
    const height = Math.max(1e-6, (crest.eval(atCrest) - middle) * sstep(0, .003, atCrest - nose));
    // Middle and half thickness at the height z above the foot. The blade's middle moves inside the foot's edges as it comes down.
    const [free] = blade(middle, atFoot), shift = clamp(free, inner + .4 * wide, outer - .4 * wide) - free;
    const cut = z => {
      const t = z / height, h = up(t), s = lerp(atFoot, atCrest, t) + q ** 3 * (rear.eval(h) - lerp(heel, tip, t));
      const [w, half] = blade(middle + z, s), left = Math.max(0, rear.eval(middle + z) - s);
      const round = !corner && left < half ? Math.sqrt(half * half - (half - left) ** 2) : half;
      return { s, w: w + shift * (1 - sstep(0, rise, z)), half: Math.max(1e-6, Math.min(round, .38 * wide)) };
    };
    // Crown and fillet of a blade that is high enough for both. A lower one is softer: they still meet at the blade's flank,
    // but at a slope that falls with its height.
    const top = Math.min(blade(middle + height, atCrest)[1], crown(atCrest)), full = rise + top, steep = Math.min(1, height / full) ** 2;
    const flank = sign => {
      const edge = sign > 0 ? outer : inner, { w, half } = cut(0), reach = Math.max(sign * (edge - w), half + 1e-6), slope = 2 * height / (reach * (1 - steep));
      const hollow = height < full ? height * lerp(1 - half / reach, rise / full, steep) : rise, round = Math.min(top, height - hollow);
      const lean = Math.atan2(ground(edge) - ground(w + sign * half), reach - half); // how far the skin rises away from the blade
      // The fillet lies on the skin, however it leans; up a wall of 20 mm or more that lean fades out.
      const wall = height - round - hollow, level = z => 1 - Math.min(1, wall / .020) * sstep(0, 1, (z - hollow) / Math.max(wall, 1e-6));
      // Points as [share of the way from the flank out to the foot's edge, share of the thickness, height].
      const section = [
        ...quarterRound(reach - half, hollow, slope, Math.PI / 2 + lean, FILLET).map(([u, z]) => [1 - u, 1, hollow * z]),
        ...levels.map(t => [0, 1, lerp(hollow, height - round, t)]),
        ...quarterRound(half, round, slope, Math.PI / 2, CROWN).reverse().map(([u, z]) => [0, u, height - round * z]),
      ].map(([out, share, z]) => {
        const { s, w, half } = cut(z), across = lerp(w + sign * share * half, edge, out);
        return [lerp(s, atFoot, out), across, middle + z + (ground(across) - middle) * level(z)];
      });
      return [{ p: section[0], n: skin(atFoot, edge).n }, ...section.slice(1)];
    };
    return [...flank(1), ...flank(-1).reverse().slice(1)];
  };
}

// A blade that grows out of a skin with a hollow fillet round its foot. Its columns lean from the foot line [nose, heel] to
// the crest line [nose, tip]; the last one is the rear edge, which passes through heel and tip.
//   skin(s, w) -> { h, n }     crest, rear: curves h of s and s of h     foot(s) -> [inboard w, outboard w]
//   blade(h, s) -> [w, half thickness]     rise: height of the fillet
//   lip: height of the foot's own edge; if negative, how deep the foot lies in the skin
//   crown(s): greatest height of the round top; a wide blade gets a flat one that way
//   corner: radius of the corners of a flat rear edge, which reaches down `base` below the foot; without it the edge is round
//   sag: chord error allowed
function strut(mesh, { lip = 0, crown = () => 1, corner = 0, base = 0, ...form }) {
  const { skin, rear, sag } = form, column = strutColumn({ ...form, lip, crown, corner }), points = q => column(q).map(pointOf);
  const stations = spaced(q => points(q).filter((_, j) => j % 3 === 0), 0, 1, sag, .035), rows = stations.map(column);
  // At the blunt nose neighbouring columns lie too far apart to show how the skin runs, so it is measured with a small step.
  const [behind, ahead] = [-1e-4, 1e-4].map(d => stations.map(q => points(clamp(q + d, 0, 1))));
  // Points of a low section coincide where a taller one has its wall.
  const beside = (row, j, step) => {
    let k = j + step;
    while (row[k] && vLen(vSub(row[k], row[j])) < 1e-6) k += step;
    return row[k];
  };
  const normal = (row, i, j) => {
    const p = row[j];
    if (!i) return skin(p[0], p[1]).n;
    const along = vSub(ahead[i][j], behind[i][j]), across = heading(beside(row, j, -1), p, beside(row, j, 1));
    const n = vCross(across, vScale(along, 1 / Math.max(vLen(along), 1e-12)));
    return vLen(n) > 1e-6 ? n : skin(p[0], p[1]).n;
  };
  if (corner) {
    const last = rows.at(-1).map(pointOf), end = rows.length - 1;
    rows[end] = strutRear(mesh, last.map((p, j) => ({ p, n: normal(last, end, j) })), rear, corner, base);
  }
  emitLattice(mesh, rows, { zone: ZONE.CARBON, normal: (points, i, j) => normal(points[i], i, j) });
  if (lip > 0) strutLip(mesh, rows, lip);
}

// Flat rear edge of a strut with round corners, from the last column { p, n } of its skin. Returns the line where the skin has to end.
function strutRear(mesh, column, rear, radius, base) {
  const rounds = column.map(({ p, n }) => {
    const back = vNorm([1, 0, -rear.deriv(p[2])]), out = vNorm(vSub(n, vScale(back, vDot(n, back))));
    return [0, Math.PI / 4, Math.PI / 2].map(a => {
      const n = vAdd(vScale(out, Math.cos(a)), vScale(back, Math.sin(a)));
      return { p: vAdd(vSub(p, vScale(vAdd(out, back), radius)), vScale(n, radius)), n };
    });
  });
  const [skinEnd, turn, face] = [0, 1, 2].map(k => rounds.map(round => round[k]));
  const rungs = face.slice(0, (face.length - 1) / 2).map((q, j) => [q, face.at(-1 - j)]);
  if (base) rungs.unshift(rungs[0].map(({ p, n }) => ({ p: vSub(p, [0, 0, base]), n })));
  emitLattice(mesh, [skinEnd, turn, face], { zone: ZONE.CARBON });
  emitLattice(mesh, rungs, { zone: ZONE.CARBON });
  return skinEnd;
}

// The upright edge of a strut's foot, from its top down into the skin.
function strutLip(mesh, rows, lip) {
  for (const [column, side] of [[0, 1], [-1, -1]]) {
    const top = rows.map(row => row.at(column).p);
    emitLattice(mesh, top.map(p => [p, vSub(p, [0, 0, lip + .0005])]), { zone: ZONE.CARBON, normal: (_, i) => {
      const [s, w] = heading(top[i - 1], top[i], top[i + 1]);
      return [-side * w, side * s, 0];
    } });
  }
}

export { CREASE, spaced, border, heading, loft, plate, sheet, bar, block, screw, foilSection, foil, strut };
