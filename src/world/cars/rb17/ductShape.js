// The form of the duct that runs from the roof intake to the tailpipe. Across the car it is an arch, a side wall that leans and a
// fillet on to the deck. Car frame [s aft, w right, h up] in metres.
import { analyticSurface, columns, cubicPts, lerp, pchipPts } from './cad.js';
import { skin } from './canopySkin.js';

const JOINT = .137;                          // the engine cover meets the roof in this plane
// How far round the section the arch, the wall and the fillet end, in about metres from the crown.
const SHOULDER = .165, WAIST = .215, WIDE = .265;

// Station, crown, distance of the wall's foot from the centre (mm), its lean inwards (degrees), how far down the wall the arch ends (mm),
// power of the arch, height and width of the fillet (mm). The joint is seen edge on in 003, 006, 007 and 012 and the outline of the
// arch in 009. Behind it the section follows the lines that the lamps draw on the shoulder and again on the fillet: 004, 005, 006,
// 007, 008, 012 and 013. The wall stands upright as far as s = 600, then lies down to 34 degrees, and the fillet tightens.
const SECTIONS = [
  [137, 1073.6, 128.0, -4.8, 64.0, 2.08, 43.0, 26.8],
  [180, 1072.2, 133.0, -3.1, 63.0, 2.12, 44.8, 24.4],
  [230, 1068.9, 138.7, -2.1, 64.0, 2.16, 44.8, 23.0],
  [290, 1063.2, 145.3, -1.0, 68.0, 2.20, 42.8, 21.6],
  [360, 1053.7, 151.6, 0.0, 74.0, 2.24, 38.0, 19.0],
  [440, 1040.8, 155.2, 0.1, 80.5, 2.24, 31.2, 16.2],
  [530, 1023.7, 156.2, 0.8, 84.0, 2.21, 26.0, 14.2],
  [640, 1001.1, 154.6, 4.6, 81.5, 2.17, 25.0, 13.3],
  [780, 970.8, 149.8, 12.5, 74.5, 2.11, 27.2, 12.9],
  [950, 932.8, 146.0, 22.5, 68.0, 2.09, 27.4, 11.4],
  [1140, 889.9, 140.6, 29.5, 61.5, 2.09, 28.4, 10.4],
  [1330, 847.1, 132.4, 33.5, 52.8, 2.06, 27.6, 9.4],
  [1500, 807.9, 124.0, 34.5, 41.6, 2.04, 24.6, 8.4],
  [1580, 786.8, 118.4, 32.0, 35.0, 2.02, 20.0, 7.0],
  [1670, 761.0, 115.4, 34.0, 27.0, 2.02, 11.0, 6.2],
  [1755, 736.8, 113.6, 37.0, 21.0, 2.00, 7.0, 6.6],
  [1800, 724.5, 112.6, 37.0, 19.0, 2.00, 6.5, 7.0],
  [1845, 712.0, 110.6, 36.0, 17.0, 2.00, 6.0, 7.4],
  [1890, 699.5, 106.6, 34.0, 15.0, 2.00, 5.5, 7.8],
  [1950, 683.0, 96.4, 32.0, 14.0, 2.00, 5.0, 8.0],
];
const [crown, foot, drop, rise, run] = columns(SECTIONS.map(([s, top, side, , down, , ...fillet]) => [s, top, side, down, ...fillet]), cubicPts, 1000);
const [lean, power] = columns(SECTIONS.map(([s, , , angle, , n]) => [s / 1000, angle, n]));
// Where the fillet lands on the deck.
const landing = s => foot.eval(s) + run.eval(s);

// Where the parts of the section at station s meet, as [w, h]: the tangents of the arch cross at `eave`, those of the fillet at `toe`.
function cornersAt(s) {
  const side = foot.eval(s), out = landing(s), angle = lean.eval(s) * Math.PI / 180, up = [-Math.sin(angle), Math.cos(angle)];
  const base = [side, skin.height(s, side)], end = [out, skin.height(s, out)];
  const upWall = ([w, h], d) => [w + d * up[0], h + d * up[1]];
  const e = .001, deckSlope = (skin.height(s, out + e) - skin.height(s, out - e)) / (2 * e);
  const toe = upWall(base, (base[1] - end[1] - deckSlope * (base[0] - end[0])) / (deckSlope * up[0] - up[1]));
  const top = crown.eval(s), height = (top - base[1]) / up[1];
  return {
    top: [0, top], eave: upWall(base, height), shoulder: upWall(base, height - drop.eval(s)), waist: upWall(toe, rise.eval(s)), toe, end,
    power: power.eval(s),
  };
}
// Points of the duct are asked for many to a station.
const known = new Map(), MANY = 4000;
function knownCorners(s) {
  let corners = known.get(s);
  if (!corners) {
    if (known.size > MANY) known.clear();
    corners = cornersAt(s);
    known.set(s, corners);
  }
  return corners;
}

// A bend from `a` to `b`, tangent to the lines that meet at `apex`: a quarter of a superellipse, t from 0 to 1.
function bend(a, apex, b, t, n) {
  const x = Math.sin(t * Math.PI / 2), y = Math.cos(t * Math.PI / 2), r = (Math.abs(x) ** n + y ** n) ** (-1 / n);
  return apex.map((c, k) => c + (1 - r * x) * (a[k] - c) + (1 - r * y) * (b[k] - c));
}
function section(s, v) {
  const { top, eave, shoulder, waist, toe, end, power } = knownCorners(s);
  if (v <= SHOULDER) return [s, ...bend(top, eave, shoulder, v / SHOULDER, power)];
  if (v > WAIST) return [s, ...bend(waist, toe, end, (v - WAIST) / (WIDE - WAIST), 2)];
  const t = (v - SHOULDER) / (WAIST - SHOULDER);
  return [s, lerp(shoulder[0], waist[0], t), lerp(shoulder[1], waist[1], t)];
}
const duct = analyticSurface(section, 1e-4, 1e-5);

// Where a point of the plan lies on the arch or, with `end`, as far down as the wall leans out: the parameters of `duct`.
function onDuct(s, w, end = SHOULDER) {
  let low = 0, high = end;
  for (let i = 0; i < 30; i++) {
    const v = (low + high) / 2;
    if (section(s, v)[1] < w) low = v; else high = v;
  }
  return [s, (low + high) / 2];
}

// Behind the tailpipe the flank of the duct runs on as a low rim beside the hollow deck, 8 mm high at s = 1755, and sinks into the
// deck at its end. The edge of the engine cover along the hollow, met by the rays of 005, 007, 008 and 013 within 2 mm.
const DUCT_END = 1.950;
const [hollow] = columns([
  [1600, 106], [1695, 106.9], [1725, 107.7], [1755, 107.8], [1800, 107.6], [1845, 106.9], [1880, 106.1],
  [1920, 105.1], [1950, 104.4], [2000, 103.4], [2050, 102.6], [2139, 101.1], [2208, 99.9], [2240, 99.4],
], pchipPts, 1000);
const creaseEdge = s => hollow.eval(s);
function creaseHeight(s) {
  const w = creaseEdge(s);
  return s < DUCT_END ? section(...onDuct(s, w, WIDE))[2] : skin.height(s, w);
}

export { DUCT_END, JOINT, WAIST, WIDE, creaseEdge, creaseHeight, crown, duct, landing, onDuct, rise, run };
