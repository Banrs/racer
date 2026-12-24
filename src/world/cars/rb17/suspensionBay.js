// Fixed parts round the suspension of the RB17. In front the plate under the links; at the rear the powertrain cover that
// carries the links, the mouth of the duct ahead of the bay, the skin under the links and the retainers on the bay's wall.
// Millimetres [aft, half width, height] unless noted.
import { floorHeight } from './floorMould.js';
import { ZONE } from '../../carslot.js';
import { bezier, columns, emitLattice, emitStationLoft, lerp, linspace, pchipPts, sstep, sstep5, vAdd, vNorm, vScale } from './cad.js';
import { sheet } from './rearShapes.js';
import { MM } from './wheelLathe.js';
import { addScrew } from './suspensionBlade.js';

// [station, half width, belly, crown]. Between the floor tunnels the cover is narrow. Its upper part widens to `SHELF`,
// [station, half width], where the upper links are carried under the edge of the removable body.
const COVER = [
  [302, 408, 151, 555], [480, 374, 144, 555], [675, 309, 128, 562], [854, 222, 114, 574], [968, 200, 106, 585], [1036, 236, 102, 602], [1166, 242, 109, 623],
  [1390, 244, 114, 631], [1575, 236, 117, 624], [1736, 224, 142, 599], [1845, 205, 197, 566], [1936, 179, 260, 535], [2033, 147, 319, 510], [2078, 119, 343, 489],
];
const SHELF = [
  [923, 196], [1042, 232], [1118, 284], [1171, 322], [1229, 333], [1275, 323], [1343, 305], [1431, 285], [1533, 267], [1605, 256], [1720, 240], [1839, 216], [1898, 190], [1971, 161],
];
const STATIONS = [302, 480, 675, 854, 968, 1036, 1080, 1118, 1150, 1185, 1229, 1275, 1343, 1431, 1533, 1640, 1736, 1800, 1868, 1936, 2010, 2078];

function addPowertrainCover(mesh) {
  const at = columns(COVER, pchipPts), [shelf] = columns(SHELF, pchipPts);
  const arc = (from, w, h, r) => linspace(from, from + Math.PI / 2, 3).map(a => [w + r * Math.cos(a), h + r * Math.sin(a)]);
  emitStationLoft(mesh, STATIONS.map(s => {
    const [w, keel, crown] = at.map(c => c.eval(s)), belly = Math.max(keel, floorHeight(s * MM, w * MM) / MM + 2), wide = sstep5(980, 1114, s) * sstep5(1956, 1811, s);
    const seat = lerp(w, shelf.eval(s), wide), top = crown - 15 * wide, r = Math.min(.154 * (top - belly), lerp(32, 12, wide));
    const side = [
      ...arc(-Math.PI / 2, w - 31, belly + 31, 31),
      ...[.25, .55, .85].map(t => [lerp(w, seat, sstep(0, 1, t)), lerp(belly, top, .5 + .32 * t)]),
      ...arc(0, seat - r, top - r, r),
    ];
    return [...side, ...side.toReversed().map(([w, h]) => [-w, h])].map(p => [s, ...p].map(x => x * MM));
  }), ZONE.TRIM, .42);
}

// Views 008 and 013 look over the lip of the duct into the dark, and under it to the flank of the body. Outboard the lip
// widens into the smooth end of the duct wall. A row is the upper edge of the lip, its lower edge and the point where the
// dark back of the duct meets the body.
const LIP = [
  [[1034, 330, 428], [1034, 330, 421], [1090, 330, 552]],
  [[1052, 400, 433], [1053, 400, 426], [1040, 400, 553]],
  [[1074, 455, 442], [1075, 455, 435], [1010, 450, 546]],
  [[1096, 509, 457], [1095, 509, 450], [1045, 509, 546]],
  [[1121, 541, 471], [1119, 541, 463], [1072, 541, 545]],
  [[1147, 571, 485], [1141, 567, 474], [1103, 567, 540]],
  [[1167, 594, 507], [1163, 598, 481], [1132, 588, 546]],
  [[1181, 607, 530], [1177, 622, 477], [1160, 605, 560]],
  [[1191, 611, 554], [1184, 645, 463], [1184, 616, 578]],
  [[1199, 614, 580], [1182, 664, 446], [1198, 623, 592]],
  [[1204, 617, 598], [1176, 682, 424], [1203, 627, 603]],
];

function addDuctMouth(mesh) {
  const skin = (rows, ao) => emitLattice(mesh, rows, { flip: true, zone: ZONE.TRIM, ao, mirror: false });
  skin(LIP.map(([upper, , back]) => [0, .3, .6, 1].map(t => vScale(bezier(back, vAdd(back, [-8, 0, -60]), vAdd(upper, [-60, 0, -14]), upper, t), MM))), .14);
  skin(LIP.map(([upper, lower]) => {
    // The lip is rounded aft and carries on forwards under the duct.
    const out = [.3 * Math.hypot(lower[1] - upper[1], lower[2] - upper[2]), 0, 0];
    return [...[0, .25, .5, .75, 1].map(t => bezier(upper, vAdd(upper, out), vAdd(lower, out), lower, t)), vAdd(lower, [-70, 0, 4])].map(p => vScale(p, MM));
  }), .8);
}

// The woven skin below the links as 013 shows it, one surface from the gap under the duct to the crest of the floor
// tunnel. It covers the open inner edge of the sidepod's tail and keeps clear of the lower wishbone at full droop.
const SKIN = {
  s: [985, 1030, 1090, 1150, 1210, 1290, 1370, 1450],
  reach: [0, 0, 0, 0, 0, 8, 8, 8],   // the outer edge runs this much farther out under the rim of the bay (005); ahead of it is the wheel
  // half width: heights at the stations above
  rows: [
    [612, 327, 313, 298, 286, 278, 268, 258, 244], [598, 331, 319, 305, 293, 285, 274, 263, 248], [570, 328, 324, 315, 307, 297, 284, 271, 254], [540, 327, 325, 318, 314, 304, 290, 275, 257],
    [505, 327, 325, 320, 314, 306, 292, 277, 258], [470, 327, 325, 320, 314, 306, 293, 278, 258], [440, 326, 324, 319, 313, 305, 292, 277, 257], [412, 320, 318, 313, 307, 299, 286, 271, 251],
    [390, 304, 302, 297, 291, 283, 270, 255, 235], [376, 270, 268, 263, 257, 249, 236, 221, 201],
  ],
};

function addTunnelSkin(mesh) {
  const outward = (row, i) => row ? 0 : SKIN.reach[i];
  emitLattice(mesh, SKIN.rows.map(([w, ...heights], row) => heights.map((h, i) => [SKIN.s[i], w + outward(row, i), h].map(x => x * MM))), { zone: ZONE.CARBON, ao: .5, mirror: false });
}

// The thin plate under the front links. It carries on from the lip of the wing, sweeps back and inwards while it climbs, and runs
// into the nose of the foil in the tunnel's mouth, so that both have one lower contour (009). 005 gives its two edges in plan, 001
// the height of both, 009 that of the rear one, and 004 looks along its upper side.
// A row is its inner edge [aft, half width, height], the height half way across, and its outer edge, which turns into the rear one.
const PLATE = [
  [[-2030, 600, 50.5], 52.3, [-2030, 672, 58.5]], [[-2000, 583, 50.8], 53.2, [-1976, 686, 60.5]], [[-1969, 565, 52.8], 57, [-1912, 692, 65]], [[-1940, 536, 59], 66.5, [-1850, 690, 77.5]],
  [[-1924, 521, 62.8], 69, [-1855, 660, 74.5]], [[-1908, 507, 66.5], 70, [-1860, 626, 71]], [[-1874, 488, 72.3], 72, [-1856, 583, 69.5]], [[-1840, 476, 76.6], 75.5, [-1836, 551, 71]],
  [[-1795, 465, 80.2], 79.5, [-1797, 533, 75]], [[-1745, 455, 83.2], 82.5, [-1745, 531, 74.2]], [[-1692, 449.5, 86], 85, [-1693, 531, 72]],
];

function addPlate(mesh) {
  const edges = columns(PLATE.map(([inner, middle, outer], i) => [i, ...inner, middle, ...outer]));
  sheet(mesh, linspace(0, PLATE.length - 1, 21).map(u => {
    const [s0, w0, h0, middle, s1, w1, h1] = edges.map(edge => edge.eval(u));
    return [0, .15, .38, .68, 1].map(x => [lerp(s0, s1, x), lerp(w0, w1, x), lerp(h0, h1, x) + 4 * x * (1 - x) * (middle - (h0 + h1) / 2)].map(q => q * MM));
  }), { half: .0012, ao: .6, mirror: false, open: (i, j, k, l) => j === l });
}

const RETAINERS = [[[1206.1, 348.6, 578.7], [.288, .952, -.104]], [[1429.5, 293.2, 595.7], [.208, .972, -.105]], [[1554.8, 269.6, 604.1], [.171, .980, -.105]]];

function addBayParts(mesh) {
  addPowertrainCover(mesh);
  mesh.mirrored(() => {
    addDuctMouth(mesh);
    addTunnelSkin(mesh);
    addPlate(mesh);
    for (const [p, n] of RETAINERS) addScrew(mesh, { p, n: vNorm(n) }, 2.4);
  });
}

export { addBayParts };
