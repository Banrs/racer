// Carbon rims of the RB17: hub web, ten spokes with a shelf between their roots, lip, barrel and valve.
// Measured in studio views 003 and 004 with the ten sectors laid over one another, and checked in 006, 007, 010 and 011.
// Millimetres in the frame of wheelLathe.js. Half a sector runs from the middle of a window to the middle of a spoke.
// Its coordinates are [across, a, along the middle of the window].
import { ZONE } from '../../carslot.js';
import { bisector, clamp, lerp, linspace, sstep, vAdd, vCross, vScale } from './cad.js';
import { MM, band, evenly, heightOf, polar, section, turn, welder } from './wheelLathe.js';

const SPOKES = 10, HALF = Math.PI / SPOKES;
const WINDOWS = Array.from({ length: SPOKES }, (_, k) => -Math.PI / 2 + 2 * HALF * k);   // angles of their middles
const HUB_BORE = 76;

const RIM = {
  front: {
    // Front of the web and the spokes from the centre lock to the lip: [r, a, corner radius, segments]. The spokes run on
    // straight to the level of the lip, which a groove of 2.6 mm parts from them (003, 004).
    face: [[HUB_BORE, 111.3], [80.2, 111.8, 3, 2], [90.5, 124.4, 13], [97.8, 129.5, 15], [227.4, 162.2, .7], [227.8, 159.2], [230, 159.2]],
    groove: { from: 226, floor: 159.2, shade: .3 },
    lip: [[230, 159.2], [230.1, 162.8, .8], [251, 167.2, 2.2, 2], [251.7, 164.4], [251.3, 159]],
    // The window where the flat face ends, and the back edge of its wall. Half a spoke is `land` + `taper` * r wide.
    window: { inner: 84.6, outer: 230, innerFillet: 19, outerFillet: 18.5, land: 4, taper: .0275 },
    back: { inner: 117, outer: 213.8, innerFillet: 8, outerFillet: 24, land: 14, taper: .031 },
    edge: 1.6,           // reach of the rolled edge on either side of the corner
    depth: [15.5, 15.5], // of the wall along a spoke and at the rim, along the axle
    // Between two spokes the web runs out into the window as a shelf: level of its end, and the half widths of its flat
    // floor at the root and at the end. The walls of the spokes flow into it.
    shelf: { a: 117.4, root: 10.4, end: 7.4 },
    // From the inner bead towards the windows, seen from the axle.
    barrel: [[251.3, -159], [251.5, -161.4], [249.2, -164, 2.2], [246.5, -164], [226, -154], [221, -134], [213, -88]],
    valve: { a: 153.5, r: 202.7, lean: .65 },   // centre of its tip and lean of its axis towards the hub
  },
  rear: {
    // The spokes run on straight to a narrow ring round the windows (003, 006, 007). Beyond a fine joint the barrel steps out to the lip.
    face: [[HUB_BORE, 99.5], [80, 100.1, 3, 2], [89.3, 115.1, 13], [98, 120.3, 16], [218, 140.6]],
    lip: [[218, 140.6], [221.4, 141.2], [221.7, 140.4], [222.3, 141.5], [226, 147.8, .8], [228.4, 169.2, 1], [230.4, 171.2, 1], [249.9, 176.4, 2.2, 2], [252.2, 173.6], [251.8, 169]],
    window: { inner: 86.2, outer: 218, innerFillet: 19, outerFillet: 30, land: 3.7, taper: .045 },
    back: { inner: 117, outer: 210.5, innerFillet: 6, outerFillet: 28, land: 11.5, taper: .05 },
    edge: 2.4,
    depth: [14, 13],
    shelf: { a: 109, root: 16, end: 12 },
    barrel: [[251.8, -169], [252, -171.4], [249.7, -174, 2.2], [247, -174], [226, -163], [220, -140], [211, -88]],
    valve: { a: 161.5, r: 201.5, lean: .64 },
  },
};

const polarPoint = (r, phi, a) => [r * Math.sin(phi), a, r * Math.cos(phi)];
const radius = ([x, , y]) => Math.hypot(x, y), angle = ([x, , y]) => Math.atan2(x, y);
const mirror = ([x, a, y]) => [-x, a, y];

// Outline of a window from its middle at the hub to its middle at the rim, as five pieces: arc about the hub, corner,
// straight side along the spoke, corner, arc about the hub. A place is [piece, share of its length].
// `into` points into the window.
function windowOutline({ inner, outer, innerFillet, outerFillet, land, taper }) {
  const lean = HALF - Math.atan(taper), side = [Math.cos(lean), -Math.sin(lean)];
  const corner = (reach, fillet) => {
    const phi = lean - Math.asin((land / Math.hypot(1, taper) + fillet) / reach);
    return { phi, fillet, x: reach * Math.sin(phi), y: reach * Math.cos(phi) };
  };
  const low = corner(inner + innerFillet, innerFillet), high = corner(outer - outerFillet, outerFillet);
  const down = [-Math.sin(low.phi), -Math.cos(low.phi)], up = [Math.sin(high.phi), Math.cos(high.phi)];
  const arc = (r, phi, sign) => ({ x: r * Math.sin(phi), y: r * Math.cos(phi), into: [sign * Math.sin(phi), sign * Math.cos(phi)] });
  const round = ({ x, y, fillet }, from, to, t) => {
    const span = Math.acos(clamp(from[0] * to[0] + from[1] * to[1], -1, 1));
    const p = Math.sin((1 - t) * span) / Math.sin(span), q = Math.sin(t * span) / Math.sin(span);
    const d = [from[0] * p + to[0] * q, from[1] * p + to[1] * q];
    return { x: x + fillet * d[0], y: y + fillet * d[1], into: [-d[0], -d[1]] };
  };
  const straight = t => {
    const p = round(low, down, side, 1), q = round(high, side, up, 0);
    return { x: lerp(p.x, q.x, t), y: lerp(p.y, q.y, t), into: [-side[0], -side[1]] };
  };
  const pieces = [
    t => arc(inner, low.phi * t, 1),
    t => round(low, down, side, t),
    straight,
    t => round(high, side, up, t),
    t => arc(outer, high.phi * (1 - t), -1),
  ];
  // First share of a piece where a condition holds.
  const where = (piece, holds) => {
    let lo = 0, hi = 1;
    for (let k = 0; k < 30; k++) { const t = (lo + hi) / 2; if (holds(pieces[piece](t))) hi = t; else lo = t; }
    return hi;
  };
  return { at: ([piece, t]) => pieces[piece](t), where, start: low.phi, end: high.phi };
}

// Where the walls come down: [place on the window, share of the way along the side of the shelf's floor] or
// [place on the window, place on the back edge, rise from the level of the shelf to that of a spoke's back edge, share of the
// way from the depth along a spoke to the depth at the rim].
const CORNER = 6, TO_SHELF = [[[2, .07], .8], [[2, .14], 1]];
const ALONG_SPOKE = [[[2, .18], [0, 1], .15, 0], [[2, .22], [1, .5], .5, 0], [[2, .27], [1, 1], 1, 0], [[2, .88], [2, 1], 1, 0]];
const AT_ROOT = 3;   // sections of ALONG_SPOKE in the hollow corner between the shelf and a spoke
const ALONG_RIM = [[[4, .5], [4, .5], 1, 1], [[4, 1], [4, 1], 1, 1]];
const ON_RING = 2;   // sections at either end of a window that lie on a turned ring

const FACE_SHADE = .97;
const faceShade = ({ groove }, a) => groove && a < groove.floor + .1 ? groove.shade : FACE_SHADE;

// Rolled edge and wall between a place on the flat face and its foot: points with their direction of travel, their shade
// and `at`, the position by which neighbouring rows are joined. A foot given as a length is that much level shelf behind the
// edge. `sag` is the slope under the edge over the mean slope: at 2 the wall runs out level. `spans` divide it below the edge.
// The wall starts lower than the edge by the `sink` that `height` may give.
function wallRows(edge, height, top, foot, sag = 1, spans = 3) {
  const r = Math.hypot(top.x, top.y), { a, slope, sink = 0 } = height(r), [ix, iy] = top.into, rise = slope * (ix * top.x + iy * top.y) / r;
  const cut = edge / Math.hypot(1, rise), start = [top.x, a, top.y], crest = [top.x + ix * cut, a + rise * cut, top.y + iy * cut];
  const level = typeof foot === 'number', goal = level ? { x: crest[0] + ix * foot, y: crest[2] + iy * foot, a: crest[1] } : foot;
  const run = Math.hypot(goal.x - crest[0], goal.y - crest[2]), head = crest[1] - sink, fall = Math.max(0, head - goal.a);
  const u = [(goal.x - crest[0]) / run, (goal.y - crest[2]) / run];
  const wall = f => ({
    p: [crest[0] + u[0] * run * f, head - fall * f * (sag - (sag - 1) * f), crest[2] + u[1] * run * f],
    along: [u[0], -fall * (sag - 2 * (sag - 1) * f) / run, u[1]],
  });
  const landing = level ? 1 : Math.min(.3, edge / Math.hypot(run, sag * fall)), end = wall(landing);
  const roll = { p: start.map((q, k) => (q + 2 * crest[k] + end.p[k]) / 4), along: start.map((q, k) => end.p[k] - q) };
  const steps = level ? [] : linspace(1 / spans, 1, spans);
  return [
    { p: start, n: polarPoint(-slope, angle(start), 1), ao: FACE_SHADE, at: 0 }, { ...roll, ao: .9, at: 1 }, { ...end, ao: .8, at: 2 },
    ...steps.map(t => ({ ...wall(lerp(landing, 1, t)), ao: lerp(.8, .5, t), at: 2 + 3 * t })),
  ];
}

// Shares of the corner at the rim where a section lies. A groove in the face needs one at each of its edges.
function cornerStations({ face, groove }, window) {
  if (!groove) return [...linspace(0, .8, 6), 1];
  const edges = section(face).slice(0, -1).filter(q => q.r > groove.from).map(q => window.where(3, p => Math.hypot(p.x, p.y) > q.r));
  return [...linspace(0, .48, 4), ...edges, lerp(edges.at(-1), 1, .5), 1];
}

// All sections of half a window from the middle of the shelf round to the middle of the rim: `level` where the edge rolls
// on to the shelf, `beside` where the wall ends on it, `spoke` beyond. The back edge runs from the middle of the shelf's
// end, `tip`, along the feet of the spoke, `back`.
function windowSections(shape, height, window, backOutline) {
  const { shelf, depth, edge, groove, back: { inner: reach } } = shape;
  // The groove runs out level into the window. The walls lead down to its floor before it comes, so that they have no step.
  const top = r => {
    const { a, slope } = height(r);
    if (!groove) return { a, slope };
    return { a, slope: r > groove.from ? 0 : slope, sink: (a - groove.floor) * sstep(groove.from - 12, groove.from + 1, r) };
  };
  const rows = ([place, foot, sag, spans]) => wallRows(edge, top, window.at(place), foot, sag, spans);
  const root = window.where(1, q => q.x > shelf.root);
  const level = [[[0, 0], 1.6], [[0, 1], 1.6], [[1, root / 2], 1], [[1, root], .3]].map(rows);

  // Side of the floor from its root to its end.
  const [, rootA, rootY] = level.at(-1).at(-1).p, endY = Math.sqrt(reach ** 2 - shelf.end ** 2);
  const side = f => ({ x: lerp(shelf.root, shelf.end, f), y: lerp(rootY, endY, f), a: lerp(rootA, shelf.a, f) });
  const roundCorner = linspace(1 / CORNER, 1, CORNER).map(f => [[1, lerp(root, 1, f)], .06 + .54 * f]);
  const beside = [...roundCorner, ...TO_SHELF].map(([place, f]) => [place, side(f), 2]);

  const corner = cornerStations(shape, window).map(t => [[3, t], [3, lerp(.17, 1, t)], 1, t]), beyond = [...ALONG_SPOKE, ...corner, ...ALONG_RIM];
  const back = beyond.map(([, place, rise, atRim]) => {
    const p = backOutline.at(place), full = height(Math.hypot(p.x, p.y)).a - lerp(...depth, atRim);
    return { ...p, a: lerp(shelf.a, full, rise), rise };
  });
  const spoke = beyond.map(([place, , rise], i) => [place, back[i], 2 - .7 * rise, i < AT_ROOT ? 3 : 2]);
  const tip = [0, .5, 1].map(f => {
    const x = f * shelf.end, y = Math.sqrt(reach ** 2 - x * x);
    return { x, y, into: [x / reach, y / reach], a: shelf.a, rise: 0 };
  });
  return { level, beside: beside.map(rows), spoke: spoke.map(rows), tip, back };
}

// Normals of the rolled edges and walls from the direction down the wall and the neighbours along the edge. The first point of
// a row has that of the face.
function withNormals(sections) {
  const last = sections.length - 1;
  const near = (i, j) => {
    if (i < 0) return mirror(sections[1][j].p);
    if (i > last) return mirror(sections[last - 1][j].p);
    return (sections[i][j] ?? sections[i].at(-1)).p;
  };
  return sections.map((row, i) => row.map(({ along, ...q }, j) => ({ ...q, n: q.n ?? vCross(along, bisector(near(i - 1, j), q.p, near(i + 1, j))) })));
}

// Behind the back edge a round and a skirt give the shelf and the spokes their thickness. The skirt runs out towards the rim.
function skirtRows(edge, feet) {
  return edge.map(({ x, y, into: [ix, iy], a, rise }, i) => {
    const round = lerp(1.8, .8, rise), deep = clamp(2 * (edge.length - ON_RING - 1 - i), 0, 5), n = [ix, 0, iy];
    const p = [x + ix * round, a - 1.1, y + iy * round];
    return [{ ...feet[i], ao: .64, at: 0 }, { p, n, ao: .55, at: 1 }, { p: [p[0], p[1] - deep, p[2]], n, ao: .35, at: 2 }];
  });
}

// Bore of the rim behind the feet of the windows, from the middle of a spoke, where it starts lower, to the middle of a window.
// It lies in the dark beside the brake drum.
function boreRows([r, a], back, rimFeet) {
  const [first] = rimFeet, behindSpoke = [HALF, (angle(first) + HALF) / 2].map(phi => polarPoint(radius(first), phi, first[1] - 6));
  const stations = rimStations(back).reverse();
  return [...behindSpoke, ...rimFeet].map((p, i) => [p, polarPoint(r, stations[i], a)].map((q, at) => ({ p: q, n: polarPoint(-1, angle(q), 0), ao: [.42, .12][at], at })));
}

function addSpokes(mesh, shape, vertex) {
  const height = heightOf(section(shape.face)), window = windowOutline(shape.window), back = windowOutline(shape.back);
  const onFace = (r, phi) => { const { a, slope } = height(r); return { p: polarPoint(r, phi, a), n: polarPoint(-slope, phi, 1), ao: faceShade(shape, a) }; };

  const sections = windowSections(shape, height, window, back), { level, beside } = sections;
  const rows = withNormals([...level, ...beside, ...sections.spoke]);
  const spoke = rows.slice(level.length + beside.length), across = rows.slice(ON_RING, -ON_RING).map(row => row[0].p);
  const flat = (p, ao) => ({ p, n: [0, 1, 0], ao }), foot = row => row.at(-1);
  const tip = sections.tip.map(({ x, a, y }) => flat([x, a, y], .85)), floor = rows.slice(0, -spoke.length).map(row => flat(foot(row).p, .9));
  const skirt = skirtRows([...sections.tip, ...sections.back], [...tip, ...spoke.map(foot)]);
  const bore = boreRows(shape.barrel.at(-1), back, skirt.slice(-ON_RING - 1).map(row => row[1].p));

  // One half of a spoke with the half window beside it, `hand` 1 or -1 from the middle of the window.
  const addHalf = (middle, hand) => {
    const c = Math.cos(middle), s = Math.sin(middle);
    const place = ([x, a, y]) => [y * c - hand * x * s, a, y * s + hand * x * c];
    const put = ({ p, n, ao }) => vertex(vScale(place(p), MM), place(n), ao);
    const fill = rows => {
      const ids = rows.map(row => row.map(q => ({ id: put(q), at: q.at })));
      for (let i = 1; i < ids.length; i++) band(mesh, ids[i], ids[i - 1]);   // in this order the diagonals run along the hollow at the root of a spoke
    };
    const chain = (points, span = 1) => points.map((q, i) => ({ id: put(q), at: span * i / (points.length - 1) }));

    // Flat of the spoke: rows of constant radius from the window to the middle of the spoke.
    const land = (r, angles) => angles.map(phi => ({ id: put(onFace(r, phi)), at: (phi - angles[0]) / (HALF - angles[0]) }));
    const lands = [
      land(shape.window.inner, hubStations(window).slice(1)),
      ...across.map(p => land(radius(p), linspace(angle(p), HALF, radius(p) < 130 ? 3 : 2))),
      land(shape.window.outer, rimStations(window).slice(2)),
    ];
    for (let i = 1; i < lands.length; i++) band(mesh, lands[i - 1], lands[i]);

    fill(rows);   // rolled edges and walls, which start from nothing at the root of the shelf
    band(mesh, chain(floor, .7), chain(tip));
    fill(skirt);
    fill(bore);
  };
  for (const middle of WINDOWS) for (const hand of [1, -1]) addHalf(middle, hand);
}

// Angles of the turned rings within half a sector. They meet the outlines of the windows vertex for vertex.
const hubStations = window => [0, ...linspace(window.start, HALF, 3)];
const rimStations = window => [0, window.end / 2, window.end, (window.end + HALF) / 2, HALF];
const fullTurn = half => WINDOWS.flatMap(middle => [...half.slice(1).reverse().map(q => middle - q), ...half.slice(0, -1).map(q => middle + q)]);

// The web around the centre lock, the lip, and the barrel from the inner bead to the windows.
function addTurnedParts(mesh, shape, vertex) {
  const window = windowOutline(shape.window), back = windowOutline(shape.back), face = section(shape.face), inner = shape.window.inner;
  const { a, slope } = heightOf(face)(inner), l = Math.hypot(1, slope);
  const web = [...face.filter(p => p.r < inner - .1), { r: inner, a, nr: -slope / l, na: 1 / l }];
  turn(mesh, web, fullTurn(hubStations(window)), { ao: .9, vertex });
  turn(mesh, section(shape.lip), fullTurn(rimStations(window)), { ao: row => faceShade(shape, row.a), vertex });
  turn(mesh, section(shape.barrel), fullTurn(rimStations(back)), { ao: .4, vertex });
}

// Valve at the bottom of the wheel: a collar on the rim and a stem with a rounded, open end.
// [distance from its axis, from its tip, corner radius, segments]
const STEM = [[1.8, 0], [5.9, 0, 1.8, 2], [6.1, -11], [7.7, -11, .8], [7.7, -28]];

function addValve(mesh, { a, r, lean }) {
  const c = Math.cos(lean), s = Math.sin(lean), metal = welder(mesh, ZONE.ALLOY), round = evenly(12);
  const tilt = ([x, along, y]) => [x, along * c - y * s, along * s + y * c], place = p => vAdd(tilt(p), [0, a * MM, -r * MM]);
  turn(mesh, section(STEM), round, { ao: .9, vertex: (p, n, ao) => metal(place(p), tilt(n), ao) });
  mesh.fan(place([0, 0, 0]), round.map(phi => place(polar(STEM[0][0], phi, 0))), tilt([0, 1, 0]), ZONE.TRIM, .2, { closed: true });
}

function addRim(mesh, isRear) {
  const shape = isRear ? RIM.rear : RIM.front, vertex = welder(mesh, ZONE.CARBON);
  addSpokes(mesh, shape, vertex);
  addTurnedParts(mesh, shape, vertex);
  addValve(mesh, shape.valve);
}

export { addRim };
