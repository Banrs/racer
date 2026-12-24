// The one moulded skin of the canopy, the roof and the engine cover, and the lines drawn on it.
// Car frame [s aft, w right, h up] in metres; the skin is even in w.
import { clamp, columns, cubicPts, vNorm, vScale, vSub } from './cad.js';
import { GH_S1, greenhouseEdge } from './package.js';

// Station s and the heights there of eight rails, mm. The rails are the controls of a cubic B-spline from the centre line to the
// painted edge, which is the ninth. Solved from lines and fasteners seen in 001 to 005, 007, 008, 012 and 013: the edges of the
// glass, the shut lines, the hinge covers, the handle, the filler flap and the screws along the engine cover. From -950 to -80 they
// follow the outline of roof and side glass against the background in 001 to 004 and 006 to 008.
// Under the intake and its duct the rails only carry the deck on.
const HEIGHTS = [
  [-1570, 655.8, 654.9, 653.1, 650.3, 647.6, 646.2, 647.1, 657.2],
  [-1440, 710.2, 708.9, 704.6, 698.9, 690.3, 679.2, 663.2, 660.6],
  [-1310, 764.6, 763.2, 757.5, 748.2, 732.2, 709.5, 680.7, 665.7],
  [-1190, 813.7, 812.3, 805.8, 794.2, 773.6, 743.1, 698.3, 669.7],
  [-1070, 861.3, 859.5, 852, 837.7, 812.6, 774.2, 720.4, 675.4],
  [-950, 905.1, 903, 894.3, 878.2, 849.5, 806.6, 743.9, 685.8],
  [-840, 940.2, 938.1, 928.5, 911.8, 881.7, 837.7, 766.8, 695.6],
  [-740, 967, 965.5, 954.8, 938.5, 909.2, 865.4, 787, 705.5],
  [-640, 988.3, 987.3, 975.8, 960.8, 934.1, 889.1, 806.7, 715.7],
  [-540, 1002.7, 1002.2, 990.8, 977.4, 953.4, 906.9, 825, 720.8],
  [-430, 1009.3, 1009.8, 1000, 988.4, 965.5, 919.6, 838.7, 730.6],
  [-310, 1005.7, 1008.1, 1003, 990.7, 969.1, 923.3, 847.7, 742.6],
  [-190, 993.4, 996.3, 1000.9, 984.9, 964.8, 919.3, 848, 748.8],
  [-80, 975.5, 975.5, 994.2, 974.1, 955, 910.7, 842.1, 751.6],
  [20, 954.3, 950.7, 980.5, 962.4, 942, 900, 834.2, 753.2],
  [120, 933.7, 929.3, 957.5, 952.9, 929.9, 891, 829.8, 759.4],
  [230, 916.5, 912.8, 933.5, 940.9, 916.7, 885.1, 830.3, 772.7],
  [350, 904.4, 903.3, 915.8, 926.6, 905.8, 880.7, 835.5, 791.8],
  [480, 896.9, 896.8, 906, 907.9, 897.5, 875, 844, 817],
  [620, 891.5, 894, 894.1, 891.1, 884.9, 871.5, 850.8, 830.6],
  [780, 872.7, 874.3, 871.4, 867.7, 863.1, 854.4, 839.6, 824.7],
  [960, 842.9, 843.2, 842.4, 840.1, 835.6, 826.7, 811.5, 797.6],
  [1150, 810.2, 810.7, 810.6, 808.6, 804.4, 796.5, 782.8, 770.4],
  [1350, 775.6, 776.1, 775.9, 774.2, 770.9, 763.8, 752.5, 744.1],
  [1560, 733, 733.6, 733.4, 732.7, 731.1, 727.6, 722.7, 718.1],
  [1780, 677.6, 680.2, 683.8, 686.1, 687.6, 688.2, 687.2, 685.2],
  [2000, 609.2, 615.4, 618.8, 623.6, 632.3, 643.2, 651, 655.4],
  [2110, 568.6, 577, 582.3, 588.2, 599.8, 614.4, 626.9, 635.2],
  [2232, 519.7, 532.2, 541.8, 552.4, 564, 576.4, 589.2, 598.2],
];
const KNOTS = [0, 0, 0, 0, .18, .34, .5, .64, .77, .88, 1, 1, 1, 1];
const rails = columns(HEIGHTS, cubicPts, 1000);
const FIRST = HEIGHTS[0][0] / 1000;          // the skin begins here, ahead of the foot of the windscreen

const DEGREE = 3;
// The four cubic basis functions that act at v and the index of the first.
function basis(v) {
  let span = DEGREE;
  while (span < KNOTS.length - DEGREE - 2 && v >= KNOTS[span + 1]) span++;
  const N = [1, 0, 0, 0];
  for (let j = 1; j <= DEGREE; j++) {
    let saved = 0;
    for (let r = 0; r < j; r++) {
      const right = KNOTS[span + r + 1], left = KNOTS[span + 1 - j + r], x = N[r] / (right - left);
      N[r] = saved + (right - v) * x;
      saved = (v - left) * x;
    }
    N[j] = saved;
  }
  return { first: span - DEGREE, N };
}

// Beside the duct the rails are too far apart for the gutter that runs along its foot and for the edge of the cheek outside it, which
// is sharpest behind the intake. Heights added there, mm, at the foot of the duct and 30, 60 and 90 mm outside it. Solved from the
// roof's rear joint, the ring of the filler flap and the lines the lamps draw on the deck in 006, 007, 008 and 012.
const BESIDE_DUCT = [
  [20, 0, 0, 0, 0], [70, .2, .8, .6, 0], [137, .2, 1.8, 2, .2], [200, 2, 3.2, 3.8, .9], [270, 3.6, 4, 4.4, 1.2], [350, 4.2, 2.9, 3, .9],
  [440, 3.9, 1.1, 1.5, .5], [560, 2.8, -.4, .6, .2], [720, 1.4, -.8, .3, .1], [900, .5, -.4, .2, 0], [1100, 0, 0, 0, 0],
];
const withoutCrease = points => cubicPts(points, 0, 0);     // level where they begin and end
const PITCH = .030, beside = columns(BESIDE_DUCT, withoutCrease, 1000), [START, END] = [BESIDE_DUCT[0], BESIDE_DUCT.at(-1)].map(([s]) => s / 1000);
const [ductFoot] = columns([
  [0, 150], [60, 150], [137, 154], [200, 160], [300, 168], [400, 174], [500, 178], [620, 177], [780, 172], [960, 164], [1150, 156], [1330, 146],
], cubicPts, 1000);
// The cubic B-spline with even knots, 1 apart, about its middle.
function hump(x) {
  const a = Math.abs(x);
  if (a < 1) return 2 / 3 - a * a + a ** 3 / 2;
  return a < 2 ? (2 - a) ** 3 / 6 : 0;
}
function besideDuct(s, w) {
  if (s < START || s > END) return 0;
  const x = (w - ductFoot.eval(s)) / PITCH;
  if (x < -3 || x > 5) return 0;
  // The height at the foot goes on one step inwards.
  const inner = beside[0].eval(s) * hump(x + 1);
  return beside.reduce((sum, height, k) => sum + height.eval(s) * hump(x - k), inner);
}

function skinHeight(s, w) {
  const at = clamp(s, FIRST, GH_S1), out = Math.abs(w), edge = greenhouseEdge(at), { first, N } = basis(clamp(out / edge.w, 0, 1));
  // Two equal controls at the centre keep the crown level there.
  const control = i => rails[Math.max(0, i - 1)]?.eval(at) ?? edge.h;
  return besideDuct(s, out) + N.reduce((h, k, i) => h + k * control(first + i), 0);
}

// A surface given by its height over the plan, with frames by central differences.
const E = 2e-4;
const heightField = height => ({
  height,
  frame(s, w) {
    const ds = (height(s + E, w) - height(s - E, w)) / (2 * E), dw = (height(s, w + E) - height(s, w - E)) / (2 * E);
    return { p: [s, w, height(s, w)], su: [1, 0, ds], sv: [0, 1, dw], n: vNorm([-ds, -dw, 1]) };
  },
});
const skin = heightField(skinHeight);

// The same surface `depth` further in.
const under = (surface, depth) => ({
  frame(s, w) {
    const f = surface.frame(s, w);
    return { ...f, p: vSub(f.p, vScale(f.n, depth)) };
  },
});

export { FIRST, heightField, skin, under };
