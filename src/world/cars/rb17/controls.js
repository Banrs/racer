// The steering wheel of the running car, from the July 2026 photographs of its cabin: a carbon face with the rev lights
// under a peaked cap, a landscape screen, six lit keys down a raised strip on each side and four rotaries around the
// bottom corner. The hidden parts (quick release, clutch paddles, the functions of the keys) are interpreted.
import { ZONE as Z } from '../../carslot.js';
import { PKG } from './package.js';
import { TAU } from './cad.js';
import { loft, pad, turned, rounded, stations, metres, spline, plate, tube, legend, screw } from './cabinForms.js';

const angle = 18 * Math.PI / 180;
const cs = Math.cos(angle), sn = Math.sin(angle);
const hub = [-579, -203, 634];
// Millimetres from the hub: right, up the face, towards the driver.
const wheel = (x, y, z) => [hub[0] - y * sn + z * cs, hub[1] + x, hub[2] + y * cs + z * sn];
const model = ([s, w, h]) => [w, h, s];

const FACE = 10;            // front of the carbon
const RIGHT = [[0, 85], [38, 84], [68, 79], [86, 69], [92, 53], [87, 32], [82, 10], [81, -12], [84, -36], [82, -60], [68, -82], [42, -95]];
const OUTLINE = spline([...RIGHT, [0, -98], ...RIGHT.slice(1).reverse().map(([x, y]) => [-x, y])], 3);

// The screen, 96 x 57 mm: the shape of the picture drawn on it.
const halfW = 48, halfH = 28.5, centreY = 19, screenZ = 14;
const lightSpan = 56, lightY = x => 72.5 - 4.6 * (x / lightSpan) ** 2;

// Down each side of the screen, top to bottom, and what they do on the left and on the right.
const KEYS = [[72, 57], [64.5, 44], [61, 28.5], [60.5, 12], [62, -4.5], [65, -21]];
const LABELS = { '-1': ['<', 'L', 'N', '-', 'M', 'P'], 1: ['>', 'W', 'R', '+', 'B', 'T'] };
// The rotaries, from the hub: down the outside, round the corner and in under the screen.
const DIALS = [[49, -35], [59, -64], [30, -77], [17, -47]];
const COLLARS = [Z.SWITCH_YELLOW, Z.SWITCH_GREEN, Z.SWITCH_CYAN, Z.SWITCH_RED];

function grip(mesh, hand) {
  // One moulding runs from the upper bridge round the hand to the lower one, thumb rests standing proud of the face.
  const path = stations([
    [70, 62, -3, 11, 12], [94, 68, -2, 13, 15], [117, 70, 1, 16, 18],
    [134, 58, 4, 17.5, 20], [142.5, 38, 5, 18, 21.5], [143, 22, 6, 17, 21], [141.5, 8, 7, 18.4, 22],
    [140, -8, 6, 15.7, 19.5], [139, -28, 5, 17.4, 20.5], [134, -52, 3, 17.5, 19.5],
    [120, -70, 0, 16.5, 17], [98, -76, -1, 13.5, 15], [70, -70, -2, 11, 12],
  ], 5);
  const ring = (j, swell) => {
    const [x, y, z, r, depth] = path[j], a = path[Math.max(0, j - 1)], b = path[Math.min(j + 1, path.length - 1)];
    const t = Math.atan2(b[1] - a[1], b[0] - a[0]);
    return Array.from({ length: 24 }, (_, i) => {
      const phi = i * TAU / 24, q = (r + swell) * Math.cos(phi);
      return wheel(hand * (x - q * Math.sin(t)), y + q * Math.cos(t), z + (depth + swell) * Math.sin(phi));
    });
  };
  // Carbon horns at both ends, the rubber moulded over them from one lip to the other.
  const [first, last] = [9, path.length - 10];
  loft(mesh, path.slice(0, first + 1).map((_, j) => ring(j, -1.1)), Z.CARBON, .9);
  loft(mesh, path.slice(last).map((_, j) => ring(last + j, -1.1)), Z.CARBON, .9);
  loft(mesh, path.slice(first, last + 1).map((_, j) => ring(first + j, j === 0 || first + j === last ? -.7 : 0)), Z.TRIM, .95);
  // A thumbwheel and a push button set into the top of the grip.
  turned(mesh, wheel, Z.METAL, hand * 113, 71, [[15, 8.5], [19.4, 8.5], [20.2, 7.6]], 20);
  turned(mesh, wheel, Z.TRIM, hand * 113, 71, [[19.8, 5.8], [22.6, 5.8], [23.2, 5.1]], 20);
  const thumb = (x, y, z) => wheel(hand * (97 + z), 70 + x, 13 + y);
  turned(mesh, thumb, Z.METAL, 0, 0, [[-4.2, 7.4], [-3.6, 8.2], [3.6, 8.2], [4.2, 7.4]], 18);
  for (let i = 0; i < 18; i++) {
    const a = i * TAU / 18;
    pad(mesh, (x, y, z) => thumb(Math.cos(a) * (8.2 + z) - Math.sin(a) * y, Math.sin(a) * (8.2 + z) + Math.cos(a) * y, x), Z.TRIM, 0, 0, .3, 6.6, 1.2, 1.2, .5, .3, .8, 1);
  }

  // Shift paddle above, clutch paddle below: ribbed magnesium blades in reach of the fingers behind the grip.
  for (const [rows, ribs] of [
    [[[36, 8, -36, 30], [62, 15, -40, 40], [90, 22, -43, 60], [112, 26, -44, 68], [124, 27, -43, 58]], [70, 82, 94, 106]],
    [[[36, -30, -33, 22], [60, -42, -36, 27], [86, -52, -38, 34], [106, -56, -38, 36], [116, -57, -37, 29]], [74, 88, 102]],
  ]) {
    const blade = stations(rows);
    loft(mesh, blade.map(([x, y, z, height]) =>
      rounded(y, z, height, 4.2, 1.9, 3).map(([h, d]) => wheel(x * hand, h, d))), Z.ALLOY, .85);
    for (const x of ribs) {
      const [, y, z, height] = blade.reduce((a, b) => (Math.abs(b[0] - x) < Math.abs(a[0] - x) ? b : a));
      pad(mesh, wheel, Z.ALLOY, hand * x, y, z + 3, 2.2, height - 12, 3, 1, .7, .8, 2);
    }
  }
  pad(mesh, wheel, Z.METAL, hand * 44, 4, -26, 28, 60, 23, 6, 2);
}

function keyStrip(mesh, hand) {
  // The keys sit on a raised strip that bows in towards the screen.
  const path = stations([[78, 65.5], ...KEYS, [67.5, -31]], 3);
  loft(mesh, path.map(([x, y], j) => {
    const a = path[Math.max(0, j - 1)], b = path[Math.min(j + 1, path.length - 1)], l = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const nx = -(b[1] - a[1]) / l, ny = (b[0] - a[0]) / l, end = Math.min(j, path.length - 1 - j);
    return rounded(0, FACE, [9, 14.2][end] ?? 16.4, [6, 8.6][end] ?? 9.6, 3.4, 3).map(([u, z]) => wheel(hand * (x + nx * u), y + ny * u, z));
  }), Z.TRIM, .92);
  KEYS.forEach(([x, y], i) => {
    turned(mesh, wheel, Z.METAL, hand * x, y, [[12.5, 6.5], [15.9, 6.5], [16.5, 5.9]], 20);
    turned(mesh, wheel, Z.SWITCH_BLUE, hand * x, y, [[15.8, 5.7], [17.6, 5.6], [18.2, 5]], 20);
    turned(mesh, wheel, Z.TRIM, hand * x, y, [[17.4, 4.1], [18.5, 4.1], [18.8, 3.7]], 20);
    legend(mesh, wheel, Z.MACHINED, LABELS[hand][i], hand * x, y, 18.95, 4, .15);
  });
}

function rotary(mesh, x, y, collar, tilt) {
  turned(mesh, wheel, Z.METAL, x, y, [[9, 14], [11.4, 14], [12.2, 13.1]], 32);
  turned(mesh, wheel, collar, x, y, [[11.8, 12.8], [13.4, 12.8], [14.6, 11.6]], 32);
  turned(mesh, wheel, Z.METAL, x, y, [[12.6, 10.4], [15.2, 10.4], [15.8, 9.7]], 28);
  // A knurled skirt under a waisted finger grip.
  const c = Math.cos(tilt), s = Math.sin(tilt), knob = (u, v, d) => wheel(x + c * u - s * v, y + s * u + c * v, d);
  const teeth = [];
  for (let i = 0; i < 32; i++) { const a = i * TAU / 32, r = i % 2 ? 8.9 : 8.2; teeth.push([r * Math.cos(a), r * Math.sin(a)]); }
  plate(mesh, knob, Z.TRIM, teeth, 15.4, 20.5, .5, .9);
  plate(mesh, knob, Z.TRIM, spline([[0, 8], [3.1, 6.8], [2.7, 0], [3.1, -6.8], [0, -8], [-3.1, -6.8], [-2.7, 0], [-3.1, 6.8]], 3), 20, 28, 1.1, .95);
  pad(mesh, knob, Z.MACHINED, 0, 4.4, 28, 1.3, 5.4, .5, .5, .13, 1, 2);
}

function instruments(mesh) {
  // The screen is flush in its bezel, and only its front face shows the picture.
  pad(mesh, wheel, Z.METAL, 0, centreY, 11.2, 2 * halfW + 11, 2 * halfH + 11, 5.2, 6, 1.6);
  pad(mesh, wheel, Z.TRIM, 0, centreY, 13.4, 2 * halfW + 5, 2 * halfH + 5, 1, 3.4, .4);
  const rim = [[-halfW, -halfH], [halfW, -halfH], [halfW, halfH], [-halfW, halfH]];
  loft(mesh, [13.55, screenZ].map(z => rim.map(([x, y]) => wheel(x, centreY + y, z))), Z.METAL, .89, false);
  const corner = (x, y) => mesh.v(metres(wheel(x * halfW, centreY + y * halfH, screenZ)), [cs, 0, sn], Z.DISPLAY, 1, (1 + x) / 2, (1 - y) / 2);
  mesh.quad(corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1));

  // Rev lights in a dark bar that follows the top of the face, under a cap that keeps the sun off them.
  const course = Array.from({ length: 25 }, (_, i) => -72 + 6 * i);
  loft(mesh, course.map((x, i) => rounded(lightY(x), 11, i === 0 || i === 24 ? 5 : 8.6, 4, 1.8, 3).map(([y, z]) => wheel(x, y, z))), Z.TRIM, .8);
  loft(mesh, course.map((x, i) => {
    const end = Math.min(i, 24 - i), reach = [9, 13, 15.5][end] ?? 17;
    return rounded(lightY(x) + 8.8, reach / 2 + 5, 5.4, reach, 2.2, 3).map(([y, z]) => wheel(x, y, z));
  }), Z.CARBON, .95);
  // The same 15 cell centres as the live rev counter in render/cars.js.
  for (let i = 0; i < 15; i++) {
    const x = lightSpan * ((2 * i + 1) / 15 - 1);
    turned(mesh, wheel, Z.SHIFTLED, x, lightY(x), [[12.4, 2.3], [13.4, 2.3], [14, 1.9]], 14);
  }
  for (const hand of [-1, 1]) for (const [x, y] of [[76, -46], [8, -90]]) screw(mesh, wheel, hand * x, y, FACE - 1, 2.6);
}

function addSteering(mesh) {
  // Column, its bearing and the wheel's own cable.
  turned(mesh, wheel, Z.METAL, 0, 0, [[-238, 24], [-190, 24], [-187, 18], [-78, 18], [-75, 23], [-65, 23]], 28);
  mesh.curPart = PKG.PART.STEER_WHEEL;
  turned(mesh, wheel, Z.ALLOY, 0, 0, [[-65, 23], [-62, 29], [-51, 29], [-48, 24], [-30, 24], [-21, 38], [-12, 38]], 36);
  turned(mesh, wheel, Z.METAL, 0, 0, [[-61, 29], [-60, 30], [-54, 30], [-53, 29]], 36);
  tube(mesh, stations([[26, -14, -14], [32, -20, -34], [30, -24, -52], [20, -22, -62]], 5).map(p => wheel(...p)), 3.4, Z.TRIM);

  plate(mesh, wheel, Z.CARBON, OUTLINE, -16, FACE, 3.2, .95);
  for (const hand of [-1, 1]) {
    grip(mesh, hand);
    keyStrip(mesh, hand);
    DIALS.forEach(([x, y], i) => rotary(mesh, hand * x, y, COLLARS[i], hand * [.43, -.31, .1, -.66][i]));
  }
  instruments(mesh);
  mesh.curPart = PKG.PART.BODY;
  return {
    hub: model(metres(hub)), column: [0, -sn, -cs],
    display: {
      centre: model(metres(wheel(0, centreY, screenZ))),
      dials: DIALS.map(([x, y]) => [x, y - centreY]),
      right: [halfW * .001, 0, 0],
      up: [0, cs * halfH * .001, -sn * halfH * .001],
    },
    shiftLights: [(hub[1] - lightSpan) * .001, (hub[1] + lightSpan) * .001],
  };
}

export { addSteering };
