// Shape of the floor: one mould for both ground-effect tunnels, from their mouth beside the driver's feet to the diffuser's
// edge, and the lines along which it is cut into panels. Car frame [s aft, w right, h up]. Behind s = 1.4 the
// sections are solved from 006, 007, 008 and 009, and the outer wall also from the lamp's mirror image on it in 003. Ahead of
// that 009 shows, through the tunnel, the inner face of the outer wall: its front edge, its lower edge all the way back and the crease
// where the roof meets it. 003 and 004 give the height of the lower edge. At s 1.27 the wall hides the lower corner of the rear wheel's
// liner, which ends at w .563, h .147.
import { chordLengths, clamp, columns, cubicPts, pchipPts, vCross, vNorm } from './cad.js';
import { border } from './rearShapes.js';

// Middle of the skin across the right half, in mm: station, then [w, h] of rails 0 to 12. Rail 0 is the centre line, 2 the
// corner of the keel, 6 to 8 the crown of the tunnel, 9 the crease over the outer wall, 11 the bend where the wall curls in and 12
// its lower edge.
const SECTIONS = [
  [-1336, 0, 56, 115, 57, 286, 70.5, 356, 109.5, 411, 162, 455.5, 181.5, 495, 184.5, 533, 183.5, 560, 177.5, 568, 169.5, 573, 160, 576.5, 152, 582, 148],
  [-1200, 0, 56, 121, 56.5, 293.5, 69.2, 363.5, 107.8, 419.5, 160, 468.5, 179.5, 510, 181.5, 548, 179.5, 568, 168, 576, 150, 580, 131, 583, 117, 589, 112.5],
  [-1090, 0, 56, 127, 56.5, 299.5, 68.5, 369, 106, 426, 157.5, 478, 176.5, 520.5, 178.5, 562, 173.5, 586, 148, 593, 123, 597, 102.5, 601.5, 90, 609, 87.5],
  [-870, 0, 56, 131, 56.5, 296.5, 66.5, 368.5, 103, 429.5, 161, 497, 174.5, 546, 175, 597, 169.5, 649, 140.5, 656.5, 131.5, 659, 100, 650, 58, 626, 22],
  [-760, 0, 55.9, 130.1, 56.4, 288.8, 65.1, 363.4, 101.7, 431.5, 159.6, 500.4, 173, 550.4, 173.5, 603.5, 170.4, 649, 140.5, 656.5, 131.5, 660, 98, 651.5, 57, 637, 22],
  [-700, 0, 56, 129.1, 56.5, 284.5, 64.5, 360, 101.1, 431.6, 158.2, 500.2, 172.5, 550.2, 173.4, 603.3, 171.3, 649, 140.5, 657, 131.5, 661, 97, 656, 56, 652, 22],
  [-650, 0, 56.2, 128.5, 56.7, 282.2, 64.4, 357.5, 100.5, 430.7, 156.9, 499, 172.5, 548.9, 174, 601.4, 172.1, 649, 141, 657.5, 131.5, 661.5, 96, 659.5, 55, 661, 22],
  [-560, 0, 56.9, 127.2, 57.4, 278.9, 64.2, 353, 99.1, 427.9, 153.7, 495.5, 172.6, 545, 175.9, 595.6, 173.7, 645, 147, 658.5, 132, 662.5, 96, 662, 54, 664.5, 22],
  [-400, 0, 58.5, 125, 59, 274, 65, 345.5, 98, 421.5, 150, 487.5, 174, 536, 180, 583, 176.5, 637, 154.5, 659, 132, 662, 95, 659.5, 53, 657, 22],
  [100, 0, 65.5, 119, 66, 258.5, 73.5, 325, 106.5, 398.5, 157, 460.5, 185, 507.5, 192, 553, 188.5, 609, 167, 641.5, 129, 653, 90.5, 647, 56, 623.5, 22],
  [400, 0, 71.6, 113.9, 72.1, 246.9, 79.3, 311.4, 112.5, 383.2, 162.6, 442.1, 191, 486.8, 200.1, 527, 200, 575, 184.5, 607.5, 157, 637.5, 99, 635, 58.5, 602, 22],
  [700, 0, 79, 108.5, 79.5, 235, 86.5, 298, 119, 368.5, 169, 424.5, 197.5, 466.5, 208.5, 510.5, 206, 563, 190.5, 588, 162, 618.5, 105, 619, 66.5, 581, 22],
  [1050, 0, 91, 103, 92.5, 223.5, 100.5, 285.5, 127.5, 356, 179, 411.5, 208, 450.5, 218.5, 497.5, 214, 535, 201.5, 563, 174, 591, 114, 596.5, 81, 555, 22.5],
  [1180, 0, 96, 98, 97, 213, 104.5, 274.5, 133, 344, 182, 395, 211.5, 430.5, 223, 469, 221.5, 517.5, 208, 548.5, 186.5, 579.5, 122.5, 587, 83.5, 546.5, 24],
  [1310, 0, 99, 98, 101, 207, 110, 269.5, 136, 333, 185.5, 382.5, 216, 423, 225.5, 463.5, 223, 512, 209, 541.5, 188, 570.5, 124, 577, 80.5, 538, 26.5],
  [1400, 0, 98.7, 100.8, 103.1, 210.9, 111.9, 275.5, 130.1, 326.2, 168.4, 366, 201.7, 405.4, 215.6, 451.5, 222, 502.5, 211, 540, 185.5, 566, 123.5, 569.5, 72, 530.1, 28.7],
  [1500, 0, 98, 100, 106, 205.5, 116.5, 269.5, 128, 307, 152.5, 336.5, 187, 375, 206.5, 430.5, 216, 490, 213.5, 536, 184.5, 562, 122, 555.5, 58.5, 523, 29],
  [1700, 0, 110.5, 71.5, 125.5, 129, 149, 171.5, 173, 206.5, 201, 245.5, 227, 300, 244.5, 378, 246, 463.5, 243, 543, 215.5, 606.5, 156, 579, 74, 530.5, 22.5],
  [1850, 0, 148, 45, 167, 79, 191, 96.5, 222.5, 123.5, 256.5, 168, 284.5, 228.5, 307.5, 313.5, 316, 409.5, 313, 504.5, 283.5, 577, 192, 596.5, 77, 560.5, 26.5],
  [1950, 0, 185, 33.5, 207, 62, 228.5, 68, 257, 100.5, 295.5, 147, 324.5, 209.5, 349, 297.5, 361.5, 402, 353, 502.5, 316.5, 599, 220, 615.5, 85, 592, 29.5],
  [2080, 0, 241, 31, 267, 59, 287, 62.5, 301, 126, 347, 176.5, 370, 244, 389.5, 339, 394, 463.5, 369, 566.5, 316, 642.5, 217.5, 665, 92, 647.5, 29],
  [2195, 0, 286, 33, 311, 62.5, 330, 69, 333.5, 146, 378.5, 196.5, 398.5, 268, 416, 369, 417.5, 504.5, 385.5, 612.5, 321.5, 693.5, 235.5, 705, 99.5, 689.5, 29],
  [2280, 0, 310.5, 33, 330, 62, 347, 70, 350.5, 127, 385.5, 173.5, 409.5, 245.5, 434, 348.5, 444, 480, 421.5, 598.5, 378.5, 721.5, 270.5, 750, 106.5, 742.5, 29],
  [2365, 0, 330, 32, 341.5, 59, 356.5, 68, 364, 88.5, 384.5, 129, 415.5, 200.5, 451.5, 304, 476.5, 425, 471, 561.5, 432, 708, 306.5, 782, 118, 776, 29],
];
const TOE = 12, FRONT = -1.336, BACK = 2.365;

// Cuts across the mould as [rail, station in mm]. The panel behind a slot starts outside the mould, by `gap`, and falls back
// onto it over `fade`, both as [rail, mm].
const metres = rows => pchipPts(rows.map(([q, mm]) => [q, mm / 1000]));
const SLOT_END = [8.79, 8.89]; // the rear slot closes between these rails
// The mouth: the floor's front edge follows the foot of the monocoque aft and crosses the tunnel at right angles (001,
// 005, 006); the outer wall stands upright there, and its lower corner is cut back (003, 004, 009).
const MOUTH = {
  at: metres([[0, -1336], [1.95, -1336], [2.42, -1225], [3, -1100], [3.55, -980], [3.95, -885], [4.25, -800], [4.6, -774], [5.2, -770], [8.6, -768], [9.3, -762],
    [11, -760], [11.27, -752], [11.43, -735], [11.64, -700], [11.77, -680], [11.90, -668], [11.97, -655], [TOE, -640]]),
};
const FRONT_SLOT = {
  at: metres([[0, 1974], [7.1, 1974], [7.9, 1970], [8.5, 1962], [9, 1951.5], [9.42, 1942], [9.71, 1932], [9.95, 1925], [10.25, 1920], [10.64, 1908], [11.05, 1891], [11.5, 1899],
    [TOE, 1897]]),
  gap: metres([[0, 12], [9.5, 12], [9.9, 13], [10.3, 13.4], [10.7, 10.2], [11.1, 9.7], [11.35, 16], [11.65, 21.5], [TOE, 22]]),
  fade: metres([[0, 85], [10.9, 85], [11.5, 150], [TOE, 150]]),
};
const REAR_SLOT = {
  at: metres([[0, 2196], [7.7, 2195.5], [8.5, 2192.5], [8.98, 2189.5], [9.79, 2150], [10.64, 2105], [TOE, 2081]]),
  gap: metres([[0, 6], [3.2, 6], [4, 6.6], [7, 6.8], [7.8, 8.4], [SLOT_END[0], 8.6], [SLOT_END[1], 0], [TOE, 0]]),
  fade: metres([[0, 85], [TOE, 85]]),
};
const RIM = { // the diffuser's edge
  at: metres([[0, 2365], [7.8, 2365], [8.49, 2358], [9.09, 2345], [9.51, 2321], [9.77, 2309], [10.05, 2287], [10.31, 2268.5], [10.58, 2250.5], [10.89, 2234.5], [11.38, 2218],
    [11.6, 2209], [11.66, 2205], [11.71, 2199.5], [11.745, 2192], [11.79, 2178]]),
};

// The panels between the cuts. `toe(t)` is a panel's last rail at the fraction t of its length: the lower edge of the outer wall
// rises towards the front slot on the middle panel (008, 009) and is higher on the last one (004).
const PANELS = [
  { from: MOUTH, to: FRONT_SLOT, toe: () => TOE },
  { from: FRONT_SLOT, to: REAR_SLOT, toe: t => 11.95 - .33 * Math.max(0, 1 - t / .62) ** 1.4 },
  { from: REAR_SLOT, to: RIM, toe: () => 11.79 },
];

// Where the panels ahead of a cut and behind it end: at a slot both stop short of it by this share of the gap, which leaves a
// slit between their rims.
const edges = ({ at, gap }, q) => [-.3, .3].map(k => at.eval(q) + (gap ? k * gap.eval(q) : 0));

// How far the panel behind a cut stands off the mould at station s, and its slope there.
function lift(cut, q, s) {
  if (!cut.gap) return [0, 0];
  const gap = cut.gap.eval(q), fade = cut.fade.eval(q), left = clamp(1 - (s - edges(cut, q)[1]) / fade, 0, 1);
  return [gap * left * left, -2 * gap * left / fade];
}
const rise = (q, s) => lift([RIM, REAR_SLOT, FRONT_SLOT].find(cut => cut.at.eval(q) <= s) ?? MOUTH, q, s)[0];

// The mould at station s, as a function of the rail number: point p and outward normal n.
const curves = columns(SECTIONS, cubicPts, 1000), rails = Array.from({ length: TOE + 1 }, (_, k) => [curves[2 * k], curves[2 * k + 1]]);
function section(s) {
  const across = use => rails.map(([w, h]) => [w[use](s), h[use](s)]);
  const points = across('eval'), arc = chordLengths(points), run = pchipPts(arc.map((a, k) => [k, a]));
  const join = rows => [0, 1].map(j => cubicPts(rows.map((p, k) => [arc[k], p[j]])));
  const [w, h] = join(points), [dw, dh] = join(across('deriv'));
  return q => {
    const a = run.eval(q);
    return { p: [s, w.eval(a), h.eval(a)], n: vNorm(vCross([1, dw.eval(a), dh.eval(a)], [0, w.deriv(a), h.deriv(a)])) };
  };
}

// Half the thickness of the skin.
const gauge = pchipPts([[1.35, .0033], [1.85, .0024], [2.32, .0016]]);
const halfGauge = s => gauge.eval(clamp(s, 1.35, 2.32));

// Height of the upper skin above (s, w), from the centre line to the crown of the tunnel.
function floorHeight(s, w) {
  const x = clamp(s, FRONT, BACK), at = section(x), rail = border(q => at(q).p[1] < Math.abs(w), 0, 7), { p, n } = at(rail);
  return p[2] + (halfGauge(x) + rise(rail, x)) / Math.max(n[2], .35);
}

export { TOE, FRONT, MOUTH, FRONT_SLOT, REAR_SLOT, RIM, SLOT_END, PANELS, section, edges, lift, rise, halfGauge, floorHeight };
