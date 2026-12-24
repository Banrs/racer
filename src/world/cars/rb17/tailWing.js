// Rear wing: a short fixed foil with a long one behind it. Both turn down at the tips into paired vanes that stand on one
// plate, and the middle of the rear foil is the moving flap. Car frame [s aft, w right, h up]; edges traced in photos
// 003 to 009 and 013.
import { ZONE } from '../../carslot.js';
import { bezier, clamp, cubicPts, emitLattice, lerp, linspace, pchipPts, sstep, vAdd, vCross, vDot, vLen, vLerp, vNorm, vScale, vSub } from './cad.js';
import { PKG } from './package.js';
import { foil, foilSection, heading, loft, screw } from './rearShapes.js';
import { HINGE, addWingMounts } from './wingMounts.js';

const REAR_WING_PIVOT = [0, HINGE.h, HINGE.s]; // [w, h, s] on the axis of the flap's pins

// Edges of the foils in mm, [nose s, w, h, tail s, w, h], from the centre line out, round the corner and down to the ledge.
// The middle rises 30 mm between the swan necks, the front foil's nose most of all.
const FRONT = [
  [2219.5, 0, 743, 2328, 0, 722.4, 1.15], [2218, 55, 738, 2328, 55, 718.7, 1.1], [2218.3, 120, 724.6, 2327.2, 120, 705.6, 1.1], [2218.6, 180, 713.6, 2326, 180, 694.3],
  [2217.6, 240, 708.9, 2324, 240, 689.7], [2216, 310, 709.2, 2321.5, 310, 689.6], [2211, 447, 711.6, 2315, 447, 691.2], [2198.5, 637, 709.3, 2306, 637, 689.2],
  [2184.5, 807.5, 705, 2284, 809.5, 683.6], [2176.8, 871, 701.5, 2274.4, 871.1, 681.2], [2160.7, 958.1, 679.8, 2254.8, 949.3, 664.8],
  [2154.1, 981.6, 663.3, 2246.9, 967.6, 651.6], [2136.7, 1020.7, 604.4, 2226.2, 995.8, 600.8], [2115.5, 1035.5, 515, 2202.5, 1009, 515],
  [2101.5, 1039, 455, 2187.5, 1012, 455], [2093.5, 1033.5, 415, 2176, 1004.5, 415], [2084.5, 1011.5, 375, 2165.5, 982, 375],
  [2071.5, 1003, 330, 2155.5, 972.5, 330], [2051.5, 998.5, 250, 2136.5, 967.5, 250], [2028.5, 993, 156, 2111.5, 963.5, 156],
];
const REAR = [
  [2315, 0, 746.8, 2499.5, 0, 820.5], [2314.9, 60, 740.6, 2499.2, 60, 818], [2314.9, 120, 728.2, 2498.7, 120, 811.2], [2314.8, 180, 719, 2498, 180, 802.2],
  [2313.8, 240, 713.6, 2497, 240, 793.9], [2311.4, 310, 712.4, 2495.1, 310, 787.8], [2308.3, 400, 713.4, 2491.7, 400, 784.3], [2304.2, 500, 713.2, 2486.8, 500, 782.8],
  [2291, 711.5, 709, 2470.5, 711.5, 777], [2272.9, 851.2, 703.8, 2459.2, 856.8, 772.1], [2257.7, 935.2, 689, 2438.9, 940.9, 753.7], [2246.4, 977.1, 667.8, 2421.9, 979.8, 722.7],
  [2236.7, 1001.5, 642.1, 2407.6, 1003, 684.4], [2215.4, 1023.3, 565.1, 2378.7, 1030.8, 575.4], [2200, 1030, 510, 2363, 1038, 510],
  [2186, 1032.5, 455, 2347.5, 1040, 455], [2175, 1025, 415, 2336, 1033.5, 415], [2165, 1003, 375, 2322.5, 1019.5, 375],
  [2153.5, 993.5, 330, 2307.5, 1013.5, 330], [2133.5, 989, 250, 2282.5, 1009.5, 250], [2108.5, 985, 156, 2253, 1004, 156],
];

// Sections, mm: a square-root nose under a quartic for each face, tangent to a round tail of radius r. Stations are fractions
// of the chord, close together round the nose. The vanes keep the wing's stations with flatter faces of their own; there the
// upper face is the outer one. Between the swan necks the rear foil is a third thinner.
const REAR_SECTION = { chord: 196, r: 1.45, at: [0, .0035, .014, .04, .09, .18, .32, .5, .7, .86, 1],
  wing: { top: [46, 6, -2, -21, 1], bottom: [46, 77, 80, 105, 127] }, middle: { top: [46, 10, -2, -21, 1], bottom: [46, 68, 43, 65, 93] },
  vane: { top: [37, 0, 3, 3, 2], bottom: [37, 67, 43, 51, 61] } };
const FRONT_SECTION = { chord: 105, r: 1.05, at: [0, .006, .025, .08, .19, .4, .65, .85, 1],
  wing: { top: [31, 15, -4, -11, -7], bottom: [31, 21, 43, 55, 62] }, vane: { top: [34, 7, 8, 8, 5], bottom: [33, 22, 20, 16, 11] } };

// ---- Foils ------------------------------------------------------------------------------------------------------------
// The slots between the vanes end on a ledge that rises slightly towards the back.
const ledge = s => .1555 + .03 * (s - 2.08);
const onLedge = p => [p[0], p[1], ledge(p[0])];

// A foil with its vane down to the ledge: `inside` is the vane's inner skin at the fraction x of the chord and height h.
function withVane(table, shape) {
  const f = foil(table, shape, true), foot = ledge(table.at(-1)[0] / 1000), section = foilSection(shape, shape.vane);
  const under = pchipPts(section.slice((section.length - 1) / 2, -2).map(([x, y]) => [x, y])); // without the round tail
  const inside = (x, h) => {
    const point = [clamp(x, 0, 1), under.eval(clamp(x, 0, 1))];
    let t = f.end - (h - foot);
    for (let i = 0; i < 5; i++) t += f.at(t).place(point)[2] - h;
    return f.at(t).place(point);
  };
  const insideNormal = (x, h) => {
    const [a, b] = [-.02, .02].map(d => inside(Math.min(x, .98) + d, h)), [c, d] = [-.008, .008].map(d => inside(x, h + d));
    return vNorm(vCross(vSub(b, a), vSub(d, c)));
  };
  const around = h => f.cut(f.end - (h - foot), p => p[2] - h); // the whole section where the vane passes height h
  return { ...f, inside, insideNormal, around };
}
const front = withVane(FRONT, FRONT_SECTION), rear = withVane(REAR, REAR_SECTION);

const SAG = .00006; // chord error along the span: the corners stand as outlines against the paint (006, 007, 009)
// Rings of a foil between two distances along its span. One given for either end takes the place of the ring there.
function rings(f, from, to, { first, last }) {
  const all = f.stations(from, to, SAG).map(f.ring);
  if (first) all[0] = first;
  if (last) all[all.length - 1] = last;
  return all;
}
const cutAt = (f, w) => f.cut(w, p => w - p[1]); // section in the plane w, where the foil runs across the car

const PYLON = { inner: .1241, outer: .1425 }; // the front foil ends in the sides of the swan neck
function addFrontFoil(mesh, root) {
  const { inner, outer } = PYLON, reach = .011;
  loft(mesh, rings(front, 0, inner, { last: cutAt(front, inner) }), { centre: true });
  const flares = [0, .001, .003, .006].map(u => flare(cutAt(front, outer + u), 1 - Math.sqrt(1 - (1 - u / reach) ** 2)));
  loft(mesh, [...flares, ...rings(front, outer + reach, front.end, { last: root })], { ends: [true, false] });
  const beside = front.ring(.1503).map(q => q.p);
  for (const [j, share] of [[4, .42], [6, .62]]) { // two screws beside the neck (005), between two points of the upper face
    const [behind, ahead] = beside.slice(j, j + 2), [ds, , dh] = vNorm(vSub(behind, ahead));
    screw(mesh, vLerp(behind, ahead, share), [-dh, 0, ds], .0047);
  }
}

// The front foil's nose runs 13 mm further out along the neck that carries it.
function flare(ring, amount) {
  const nose = ring[(ring.length - 1) / 2].p, chord = vSub(ring[0].p, nose), size = vDot(chord, chord);
  return ring.map(({ p }) => vAdd(p, vScale(chord, -.125 * amount * (1 - vDot(vSub(p, nose), chord) / size) ** 3)));
}

const FLAP_END = .7805, SEAM = .0007; // w of the seam between the flap and the fixed tip, and half its width
function addRearFoil(mesh, base) {
  loft(mesh, rings(rear, 0, FLAP_END, { last: rear.cut(FLAP_END, p => FLAP_END - SEAM - p[1]) }), { centre: true, part: PKG.PART.REAR_FLAP });
  loft(mesh, rings(rear, FLAP_END, rear.end, { first: rear.cut(FLAP_END, p => FLAP_END + SEAM - p[1]), last: base }), { ends: [true, false] });
  // A seal on the fixed tip fills the seam to just below the skin.
  const seal = w => rear.cut(FLAP_END, p => w - p[1]).map(({ p, n }) => vSub(p, vScale(n, .0006)));
  loft(mesh, [seal(FLAP_END - SEAM + .0002), seal(FLAP_END + SEAM)], { zone: ZONE.TRIM, ends: [false, false] });
}

// ---- Foot of the vanes ------------------------------------------------------------------------------------------------
// Both vanes stand on one thick plate, flush with the front vane on the inside and with the rear vane on the outside. The
// ledge between them shows on both faces and has a rolled edge, which widens into the rounding of the rear vane's nose (003).
//
// The ledge sweeps up into the rear vane's nose with radius COVE, and round its inner side with less and less. RISE is the
// height of that hollow above the ledge by point of the rear section, from the one SHOULDER points outside the nose, where its
// rounding ends, to the fourth on the inner skin.
const COVE = .0175, climb = z => [.26 * z, .05 * z, z]; // the vanes lean aft and outboard as they rise
const SHOULDER = 5, RISE = [...Array(SHOULDER + 1).fill(COVE), .0165, .0140, .0095, .0045];
const ROLL = .0018;             // radius of the ledge's edge
const HEEL = .028, LIP = .0012; // radius of the plate's lower rear corner, bevel of its lower edge
// Lower edge of the plate's outer face, w by s.
const LOWER = cubicPts([[2.010, .9943], [2.035, .9898], [2.060, .9859], [2.085, .9823], [2.108, .9812], [2.130, .9824], [2.155, .9855], [2.195, .9895]]);

const FLAT = [0, 0, 1], quarter = count => linspace(0, Math.PI / 2, count);
// Number of the point at the nose. Both sections start at the tail and run forward outside, then back inside.
const noseOf = section => (section.length - 1) / 2;

// The sections on which the front vane and the rear one end.
const vaneRoot = () => front.cut(front.end, p => p[2] - ledge(p[0]));
const vaneBase = () => {
  const nose = REAR_SECTION.at.length + 1;
  return rear.cut(rear.end, (p, j) => p[2] - ledge(p[0]) - (RISE[j - nose + SHOULDER] ?? 0));
};

// The corner that the rear vane would have without its round nose: `seam` on the ledge and `corner` at the top of the hollow.
// `ahead` points from there along the outer edge to its `start` at the front vane, `side` outboard.
function noseCorner(root, base) {
  const start = root[noseOf(root) - 3].p, tip = base[noseOf(base)].p, shoulder = base[noseOf(base) - SHOULDER].p;
  const ahead = vNorm([start[0] - shoulder[0], start[1] - shoulder[1], 0]), side = [ahead[1], -ahead[0], 0];
  const seam = onLedge(vSub(vAdd(tip, vScale(side, vDot(vSub(shoulder, tip), side))), climb(COVE)));
  return { start, shoulder, ahead, side, seam, corner: vAdd(seam, climb(COVE)) };
}

// Edge of the ledge from the front vane at p, leaving along u, to the rear vane at q, arriving along v.
function ledgeEdge(p, u, q, v) {
  const reach = Math.hypot(q[0] - p[0], q[1] - p[1]) * .4;
  return t => onLedge(bezier(p, vAdd(p, vScale(u, reach)), vSub(q, vScale(v, reach)), q, t));
}

// The plate's rim, once round from the rear vane's tail, forward outside and back inside. `roll` is the radius of the edge
// there, `turn` the angle by which the ledge has turned up into the vane, `nose` how far the edge has become the vane's nose.
// `spans` gives the first and the last column of each stretch, counted as in slice().
function plateRim(root, base, { start, seam, ahead, side }) {
  const F = noseOf(root), B = noseOf(base), flush = ({ p, n }) => ({ p, n }), length = Math.hypot(seam[0] - start[0], seam[1] - start[1]);
  const outer = ledgeEdge(start, [1, .1, 0], seam, vScale(ahead, -1));
  const inner = ledgeEdge(root.at(-3).p, heading(root.at(-4).p, root.at(-3).p), base[B + 6].p, heading(null, base[B + 6].p, base[B + 7].p));
  const stretches = {
    behind: base.slice(0, B - SHOULDER).map(flush),
    cove: quarter(5).map(turn => ({
      p: vAdd(outer(1 - COVE * (1 - Math.sin(turn)) / length), climb(COVE * (1 - Math.cos(turn)))), n: side, roll: ROLL, turn, nose: lerp(.4, 1, Math.sin(turn)),
    })).reverse(),
    outer: [.64, .50, .35, .20, 0].map(t => ({ p: outer(t), n: side, roll: ROLL * sstep(0, .25, t), nose: .4 * sstep(.25, .8, t) })),
    before: root.slice(F - 2, -3).map(flush),
    inner: linspace(0, 1, 7).map(t => ({ p: inner(t), roll: ROLL * sstep(0, .25, t) * sstep(1, .75, t) })),
    inside: base.slice(B + 7).map(flush),
  };
  const spans = {};
  let count = 0;
  for (const [name, stretch] of Object.entries(stretches)) spans[name] = [count, count += stretch.length];
  return { rim: Object.values(stretches).flat(), spans };
}

// The plate below `points` of its rim, a function of the fraction q of the way down for each. It runs forward and inboard, and its
// tail rounds into the lower edge, bending inboard further. The points up to `outside` lie on the outer face.
const plateDepth = base => base[0].p[2] - .0655;
function hang(points, outside, root, base) {
  const front = root[noseOf(root)].p, tail = base[0].p, depth = plateDepth(base);
  return points.map((p, i) => {
    const x = clamp((p[0] - front[0]) / (tail[0] - front[0]), 0, 1), fall = p[2] - (.0605 + .0111 * Math.max(0, x - .33) ** 2), sweep = lerp(.24, .33, x);
    const outer = i && i < outside, aside = .38 * x ** (outer ? 2 : 8); // the inner side only follows at the tail
    const lean = outer ? (p[1] - LOWER.eval(p[0] - sweep * fall - HEEL * x ** 3) - aside * HEEL) / fall : .055;
    return q => {
      const low = Math.max(0, q * depth - depth + HEEL), cut = HEEL - Math.sqrt(HEEL * HEEL - low * low);
      return vSub(p, [sweep * q * fall + cut * x ** 3, lean * q * fall + aside * cut, q * fall]);
    };
  });
}

// Outward normals of the hanging plate at the fraction q of the way down, where `ring` holds its points. The last column repeats the first.
function outward(columns, ring, q) {
  const n = ring.length - 1;
  return ring.map((_, i) => vNorm(vCross(vSub(columns[i](Math.min(1, q + .02)), columns[i](Math.max(0, q - .02))), vSub(ring[i % n + 1], ring[(i + n - 1) % n]))));
}

// Rows of the rolled edge from the ledge to the plate's face, along the whole rim: a quarter round that becomes the vane's nose.
function rolledEdge(rim, out, spans, base, { start, shoulder, ahead, side, corner }) {
  const B = noseOf(base);
  // Steps of [inward, back from the edge, height, share of the normal that points out], each for the round and for the nose.
  const steps = quarter(SHOULDER + 1).map((a, k) => {
    const { p, n } = base[B - k], d = vSub(corner, p);
    return [[ROLL * (1 - Math.sin(a)), vDot(d, side)], [ROLL * (1 - Math.cos(a)), vDot(d, ahead)], [0, -d[2]], [Math.sin(a), vDot(n, side)]];
  });
  // Below the outer edge the face turns towards the rear vane's.
  const turned = ([s]) => vNorm(vLerp(side, base[B - SHOULDER].n, clamp((s - start[0]) / (shoulder[0] - start[0]), 0, 1) ** 2));
  return steps.map((step, k) => rim.map(({ p, roll = 0, turn = 0, nose = 0 }, i) => {
    if (!roll) return { p, n: out[i] };
    const [inward, down, rise, facing] = step.map(([round, vane], j) => lerp(j < 2 ? round * roll / ROLL : round, vane, nose));
    const back = vAdd(vScale(ahead, down * Math.sin(turn)), climb(down * Math.cos(turn)));
    const up = vNorm(vAdd(vScale(ahead, Math.sin(turn)), vScale(FLAT, Math.cos(turn) + climb(1)[0] * Math.sin(turn))));
    const at = vAdd(vSub(p, vAdd(vScale(out[i], inward), back)), [0, 0, rise]), face = i < spans.outer[1] ? turned(at) : out[i];
    return { p: at, n: nose === 1 ? base[B - k].n : vAdd(vScale(face, facing), vScale(up, Math.sqrt(1 - facing * facing))) };
  }));
}

function addFoot(mesh, root, base) {
  const corner = noseCorner(root, base), { rim, spans } = plateRim(root, base, corner), columnsBelow = points => hang(points, spans.outer[1], root, base);
  const top = rim.map(q => q.p), normals = outward(columnsBelow(top), top, 0);
  const rolled = rolledEdge(rim, rim.map((q, i) => q.n ?? normals[i]), spans, base, corner);
  for (const span of [[spans.cove[0], spans.outer[1]], spans.inner]) emitLattice(mesh, rolled.map(row => row.slice(...span)), { zone: ZONE.CARBON });

  // Beside the hollow the face keeps the lean of the vane down to the height of the ledge.
  const belt = rolled.at(-1).map(({ p, n }) => ({ p: vSub(p, climb(Math.max(0, p[2] - ledge(p[0])))), n })), columns = columnsBelow(belt.map(q => q.p));
  const wall = quarter(7).map(a => 1 - HEEL / plateDepth(base) * (1 - Math.sin(a))).map(q => {
    const ring = columns.map(at => at(q)), normals = outward(columns, ring, q);
    return ring.map((p, i) => ({ p, n: normals[i] }));
  });
  const edge = wall.at(-1), tail = edge[0].p[0];
  const bevel = edge.map(({ p, n }) => ({ p: vSub(p, vScale(vAdd(n, FLAT), LIP * sstep(0, .04, tail - p[0]))), n: [0, 0, -1] }));
  loft(mesh, [rolled.at(-1), belt, ...wall, bevel], { ends: [false, true] });

  const lid = rolled[0], foot = addHollow(mesh, lid.slice(...spans.cove), rim.slice(...spans.cove), base, corner.ahead);
  const outerEdge = lid.slice(spans.cove[1] - 1, spans.outer[1]), innerEdge = lid.slice(...spans.inner);
  addLedge(mesh, [...outerEdge.reverse(), ...foot, ...innerEdge.reverse(), root.at(-2), ...root.slice(0, noseOf(root) - 4)].map(q => q.p));
}

// The hollow round the rear vane's nose, from the rolled edge `first` to the inner skin. Returns the line where it meets the ledge.
function addHollow(mesh, first, cove, base, ahead) {
  const B = noseOf(base), rows = [first];
  for (let j = 1; j < 5; j++) {
    const { p, n } = base[B + j], [s, w] = heading(base[B + j - 1].p, p, base[B + j + 1].p), r = RISE[j + SHOULDER], spread = vNorm(vLerp(ahead, [w, -s, 0], sstep(0, 3.5, j)));
    rows.push(cove.map(({ turn }) => ({
      p: vAdd(vAdd(p, vScale(spread, r * (1 - Math.sin(turn)))), climb(-r * Math.cos(turn))),
      n: vAdd(vScale(n, Math.sin(turn)), vScale(FLAT, Math.cos(turn))),
    })));
  }
  rows.push(cove.map(() => ({ p: base[B + 5].p, n: FLAT })));
  emitLattice(mesh, rows, { zone: ZONE.CARBON });
  return rows.slice(1).map(row => row.at(-1));
}

// Flat of the ledge inside `outline`. Its corners are cut off one by one, each time the one with the shortest cut.
function addLedge(mesh, outline) {
  const start = mesh.vertexCount, first = mesh.i.length, ids = outline.map(p => mesh.v(p, [-.03, 0, 1], ZONE.CARBON, .8)), left = [...ids.keys()];
  const turn = (a, b, c) => (c[0] - a[0]) * (b[1] - a[1]) - (b[0] - a[0]) * (c[1] - a[1]);
  const corner = k => [-1, 0, 1].map(d => left[(k + d + left.length) % left.length]);
  const cut = k => { const [a, , c] = corner(k); return vLen(vSub(outline[a], outline[c])); };
  const free = k => { // no other point of the outline lies in the corner
    const [a, b, c] = corner(k).map(i => outline[i]), others = left.map(i => outline[i]).filter(p => p !== a && p !== b && p !== c);
    return turn(a, b, c) > 0 && others.every(p => turn(a, b, p) < 0 || turn(b, c, p) < 0 || turn(c, a, p) < 0);
  };
  while (left.length > 2) {
    const next = [...left.keys()].filter(free).reduce((a, b) => cut(b) < cut(a) ? b : a);
    mesh.tri(...corner(next).map(i => ids[i]));
    left.splice(next, 1);
  }
  mesh.mirrorRange(start, first);
}

function addTailWing(mesh) {
  const root = vaneRoot(), base = vaneBase();
  addFrontFoil(mesh, root);
  addRearFoil(mesh, base);
  addFoot(mesh, root, base);
  addWingMounts(mesh, { front, rear });
}

export { addTailWing, REAR_WING_PIVOT };
