// The steering wheel of the running car. Its layout is measured in three photographs of July 2026, taken through the
// driver's door from different sides: a dark panel with the lamps and the screen, set into a raised frame that carries six
// lit keys down each side and four rotaries below; gloss carbon over the top; and at each hand a thumb rest, a scooped
// thumb well, two ribbed thumbwheels and a grip strutted back to the face. The legends and the parts behind are interpreted.
import { ZONE as Z } from '../../carslot.js';
import { PKG } from './package.js';
import { TAU, clamp, lerp } from './cad.js';
import { circle, filleted, inset, legend, loft, mark, metres, neighbours, pad, plate, radians, rounded, screw, stations, turned } from './cabinForms.js';

const TILT = radians(18), COS = Math.cos(TILT), SIN = Math.sin(TILT), HUB = [-579, -203, 634];
// Millimetres from the hub: right, up the face, towards the driver.
const wheel = (x, y, z) => [HUB[0] - y * SIN + z * COS, HUB[1] + x, HUB[2] + y * COS + z * SIN];

const BACK = -16, PANEL = 10, FRAME = 16;       // the body's two faces, and the raised frame's

// ---- Outlines ---------------------------------------------------------------------------------------------------------
const flipped = points => points.slice().reverse().map(([x, y, r]) => [-x, y, r]);
const crown = x => 102.5 - x * x / 512;         // the top edge, an arc of 256 mm radius
// Round the right ear, down past the keys and along the foot: [right, up, corner radius].
const EDGE = [[103, 94.5, 14], [124.5, 92.5, 14], [132.5, 77.5, 8], [112.5, 66, 4], [101, 55, 14], [86, 40, 18], [85.5, -13, 12], [75, -28, 6], [48, -69.5, 8]];
const RIGHT = [...[17, 34, 51, 68, 84].map(x => [x, crown(x)]), [92, 89.5, 8], ...EDGE];
const BODY = filleted([[0, crown(0)], ...RIGHT, ...flipped(RIGHT)], .1);
// The raised frame runs from one ear round the foot to the other, and back along the screen.
const INNER = [[93.5, 87.5, 3], [91, 82.5, 20], [76, 72, 30], [64, 57, 40], [61, 30, 80], [62, 1, 7]];
const RAISED = inset(filleted([...EDGE, ...flipped(EDGE), ...INNER.map(([x, y, r]) => [-x, y, r]), ...INNER.slice().reverse()], .1), .6);

// ---- The face ---------------------------------------------------------------------------------------------------------
// The picture is 512 x 304 pixels.
const SCREEN = { halfW: 29.5 * 512 / 304, halfH: 29.5, up: 37, z: 11.2 };
// The live rev counter in render/cars.js divides this span into 15 equal cells.
const LAMPS = 15, LAMP_SPAN = 58, lampUp = x => 92 - 5 * (x / 54) ** 2;
// Three more lamps at each end of the row, unlit.
const STATUS_LAMPS = [[71, 82], [78.5, 80.5], [71.5, 74.5]];
// Down each side of the screen: [out, up, legend on the left, on the right].
const KEYS = [[110, 79, '<', '>'], [90, 68, 'L', 'WP'], [74.5, 53, 'N', 'R'], [72.5, 32, '-', '+'], [72.5, 10.5, 'M', 'B'], [74, -11, 'P', 'T']];
const ROTARIES = [[-42.5, -20.5, Z.SWITCH_RED, 'BAL'], [-19.5, -45, Z.SWITCH_CYAN, 'DIF'], [42.5, -20.5, Z.SWITCH_YELLOW, 'MAP'], [19.5, -45, Z.SWITCH_GREEN, 'REG']];

// One dark panel under lamps, screen and frame alike; the screen's front face alone shows the picture.
function addInstruments(mesh) {
  const { halfW, halfH, up, z } = SCREEN;
  const right = [...[17, 34, 51, 68, 83].map(x => [x, crown(x) - 2.6]), [82, 76], [68, 56], [66, -3]];
  plate(mesh, wheel, Z.TRIM, [[0, crown(0) - 2.6], ...right, ...flipped(right)], PANEL - .5, PANEL + .6, .3, .95);
  // The glass goes 6 mm further out than the picture on both sides.
  pad(mesh, wheel, Z.METAL, 0, up, PANEL + .5, 2 * halfW + 13.4, 2 * halfH + 2.6, .8, 2, .2, .95, 2);
  const corner = (x, y) => mesh.v(metres(wheel(x * halfW, up + y * halfH, z)), [COS, 0, SIN], Z.DISPLAY, 1, (1 + x) / 2, (1 - y) / 2);
  mesh.quad(corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1));
  for (let i = 0; i < LAMPS; i++) { const x = LAMP_SPAN * ((2 * i + 1) / LAMPS - 1); addLamp(mesh, Z.SHIFTLED, x, lampUp(x)); }
  for (const hand of [-1, 1]) for (const [x, y] of STATUS_LAMPS) addLamp(mesh, Z.ALLOY, hand * x, y);
}

function addLamp(mesh, zone, x, y) {
  turned(mesh, wheel, Z.METAL, x, y, [[PANEL + .4, 2.3], [PANEL + 1.1, 2.2], [PANEL + 1.1, 1.6]], 10, false);
  turned(mesh, wheel, zone, x, y, [[PANEL + .6, 1.7], [PANEL + 1.3, 1.5], [PANEL + 1.6, .8]], 10);
}

// A lit collar with a dark cap in it.
function addKey(mesh, x, y, name) {
  turned(mesh, wheel, Z.SWITCH_BLUE, x, y, [[FRAME - .5, 6.8], [FRAME + 2, 6.8], [FRAME + 2.7, 6.1], [FRAME + 2.7, 4.7], [FRAME + 2.2, 4.6]], 20, false);
  mark(mesh, wheel, Z.TRIM, circle(x, y, 4.6, 20), FRAME + 2.4);
  legend(mesh, wheel, Z.MACHINED, name, x, y, FRAME + 2.7, 3.6, .17);
}

// A tall lit collar, and in it a plain black knob with an index on its skirt and a bright ring round the label on top.
function addRotary(mesh, x, y, collar, name) {
  turned(mesh, wheel, collar, x, y, [[FRAME - .5, 15.2], [FRAME + 3.4, 15.2], [FRAME + 4, 14.7], [FRAME + 4, 13.9], [FRAME + 3.5, 13.4], [FRAME + .3, 13.4]], 28, false);
  turned(mesh, wheel, Z.TRIM, x, y, [[FRAME + .4, 13.6], [FRAME + .8, 9.6], [FRAME + 1.6, 9], [FRAME + 10.6, 8.6], [FRAME + 11.5, 7.7]], 22);
  turned(mesh, wheel, Z.MACHINED, x, y, [[FRAME + 11.4, 7.3], [FRAME + 12, 7], [FRAME + 12, 6.1], [FRAME + 11.6, 5.9]], 22, false);
  pad(mesh, wheel, Z.MACHINED, x, y + 10.9, FRAME + 1, 1.8, 2.6, .9, .3, .1, .9, 1);
  legend(mesh, wheel, Z.MACHINED, name, x, y, FRAME + 11.7, 3.2, .18);
}

// ---- At each hand -----------------------------------------------------------------------------------------------------
// The frame `at` of these parts is the wheel's, mirrored for the left hand.
function addHand(mesh, hand) {
  const at = (x, y, z) => wheel(hand * x, y, z);
  addGrip(mesh, at);
  addThumbRest(mesh, at);
  addThumbWell(mesh, at);
  turned(mesh, at, Z.METAL, 104, 3, [[0, 4.6], [9.5, 4.6], [10.3, 3.8]]);
  addThumbwheel(mesh, at, [121.8, 65.6, 5.6], .5, 11, 5.4, Z.SWITCH_RED);
  addThumbwheel(mesh, at, [90.5, 0, -2.5], Math.PI / 2 + .09, 13.5, 5.4, hand < 0 ? Z.SWITCH_YELLOW : Z.SWITCH_BLUE);
  addStrut(mesh, at);
  addPaddles(mesh, at);
}

// Out of the ear, round the hand and in to its foot: [right, up, middle in depth, half width, half depth].
const GRIP = stations([
  [112, 80, 0, 10, 9], [125, 66, 0, 13, 12], [133, 50, 1, 14.5, 15], [138.5, 33, 3.5, 15.5, 18.5], [141.5, 14, 6, 15.5, 20.5], [141.5, -7, 6.5, 15.5, 20.5],
  [139, -28, 6, 15.5, 20], [133.5, -49, 5, 15.5, 19], [125, -68, 3.5, 15, 17], [115, -82, 2, 13, 14], [107, -90, 1, 8.5, 9], [103, -93, 1, 3, 3.5],
], 2);
function addGrip(mesh, at) {
  const SIDES = 24;
  loft(mesh, GRIP.map(([x, y, z, half, depth], j) => {
    const [a, b] = neighbours(GRIP, j), lie = Math.atan2(b[1] - a[1], b[0] - a[0]);
    return Array.from({ length: SIDES }, (_, i) => {
      const phi = i * TAU / SIDES, out = half * Math.cos(phi);
      return at(x - out * Math.sin(lie), y + out * Math.cos(lie), z + depth * Math.sin(phi));
    });
  }), Z.TRIM, .95, 'end');
}

// A flat pad on the head of the grip, following its swell, with a round button in it.
function addThumbRest(mesh, at) {
  const rest = (x, y, z) => at(x, y, z + .2 * (62 - y));
  plate(mesh, rest, Z.METAL, filleted([[108.5, 56.5, 3], [136, 71.5, 5], [146, 54, 18], [141.5, 38, 8], [127, 34.5, 9], [115.5, 43, 9]]), 4, 17, 1.4, .95, true);
  mark(mesh, rest, Z.TRIM, circle(130, 52.5, 6.2, 18), 17.2);
  turned(mesh, rest, Z.METAL, 130, 52.5, [[17.1, 5.4], [17.8, 5.4], [18.2, 5]]);
}

// A scoop in the web between keys and grip, deepest under the thumb rest, that runs out over a raised lip.
function addThumbWell(mesh, at) {
  // The web's outline, with a point every 15 mm along its straight sides.
  const web = rounded(107, 30, 54, 82, 12, 5).flatMap(([x, y], i, all) => {
    const [u, v] = all[(i + 1) % all.length], n = Math.max(1, Math.round(Math.hypot(u - x, v - y) / 15));
    return Array.from({ length: n }, (_, k) => [lerp(x, u, k / n), lerp(y, v, k / n)]);
  });
  const face = y => 1 + 12 * clamp((y + 10) / 32, 0, 1);
  // A ring of the oval scoop, seen from its middle in the same directions as the web's points: `scale` of its size, `dip` of its depth.
  const [cx, cy, rx, ry] = [104, 41, 17, 19];
  const scoop = (scale, dip) => web.map(([x, y]) => {
    const u = (x - cx) / rx, v = (y - cy) / ry, l = Math.hypot(u, v), up = v / l;
    return at(cx + rx * scale * u / l, cy + ry * scale * up, 14 - 3 * up + dip * (3 - 8 * scale * up - 14));
  });
  const wall = [web.map(([x, y]) => at(x, y, -9)), web.map(([x, y]) => at(x, y, face(y) - 2)), inset(web, 2).map(([x, y]) => at(x, y, face(y)))];
  loft(mesh, [...wall, scoop(1.07, .05), scoop(1, 0), scoop(.94, .08), scoop(.84, .34)], Z.CARBON, .85, 'start');
  loft(mesh, [scoop(.84, .34), scoop(.68, .72), scoop(.45, .95), scoop(.2, 1)], Z.TRIM, .7, 'end', { hollow: true });
}

// The rim of a ribbed wheel standing out of its slot. `turn` lays it over in the plane of the face.
function addThumbwheel(mesh, at, [x, y, z], turn, radius, width, zone) {
  const c = Math.cos(turn), s = Math.sin(turn);
  const rim = Array.from({ length: 15 }, (_, i) => { const a = 1.15 * (i / 7 - 1), r = radius - (i % 2) * .9; return [r * Math.sin(a), r * Math.cos(a)]; });
  plate(mesh, (u, out, v) => at(x + c * u - s * v, y + s * u + c * v, z + out), zone, rim, -width / 2, width / 2, .7, .95, true);
}

// A deep strut, ribbed along its upper side, joins the foot of the grip to the corner of the face.
function addStrut(mesh, at) {
  const ends = [[116, -83], [58, -46]], length = Math.hypot(58, 37), across = [37 / length, 58 / length];
  const ribbed = [[6, 6], [6, .5], [3.6, -.6], [3.6, -3.4], [6, -4.5], [6, -9.5], [3.6, -10.6], [3.6, -13.4], [6, -14.5], [6, -15]];
  const section = [[-6, -15], [-6, 6], [-4.5, 7.5], [4.5, 7.5], ...ribbed];
  loft(mesh, ends.map(([x, y]) => section.map(([v, z]) => at(x + across[0] * v, y + across[1] * v, z))), Z.CARBON, .9);
}

// The shift paddle above and the clutch paddle below, in reach of the fingers behind the grip: [right, up, depth, height].
const SHIFT_PADDLE = [[40, 22, -36, 30], [70, 30, -40, 44], [98, 36, -43, 58], [118, 38, -43, 56], [127, 37, -41, 44]];
const CLUTCH_PADDLE = [[40, -22, -33, 22], [68, -31, -36, 36], [96, -36, -38, 46], [116, -34, -38, 40], [127, -29, -36, 26]];
function addPaddles(mesh, at) {
  for (const [zone, path] of [[Z.CARBON, SHIFT_PADDLE], [Z.ALLOY, CLUTCH_PADDLE]])
    loft(mesh, stations(path, 2).map(([x, y, z, height]) => rounded(y, z, height, 4, 1.7, 2).map(([h, d]) => at(x, h, d))), zone, .85);
}

// ---- The whole wheel --------------------------------------------------------------------------------------------------
function addSteering(mesh) {
  // The column does not turn; everything from the quick release on does.
  turned(mesh, wheel, Z.METAL, 0, 0, [[-330, 24], [-328, 33], [-292, 33], [-290, 24], [-284, 24], [-281, 18], [-78, 18], [-75, 23], [-65, 23]], 20);
  mesh.curPart = PKG.PART.STEER_WHEEL;
  const release = [[-65, 23], [-62, 29], [-51, 29], [-48, 24], [-33, 24], [-30, 24.8], [-28, 27], [-23.5, 34.4], [-21.5, 37], [-19, 38], [BACK, 38]];
  turned(mesh, wheel, Z.ALLOY, 0, 0, release, 28, 'start');
  plate(mesh, wheel, Z.CARBON, BODY, BACK, PANEL, 2, .95, true);
  plate(mesh, wheel, Z.CARBON, RAISED, PANEL - .5, FRAME, 1.8, .95);
  addInstruments(mesh);
  for (const hand of [-1, 1]) {
    addHand(mesh, hand);
    for (const [x, y, left, right] of KEYS) addKey(mesh, hand * x, y, hand < 0 ? left : right);
    screw(mesh, wheel, hand * 78, -21, FRAME, 1.9);
  }
  for (const rotary of ROTARIES) addRotary(mesh, ...rotary);
  mesh.curPart = PKG.PART.BODY;
  return anchors();
}

// What moves the wheel and draws on it, in the model's own frame [right, up, aft] and in metres. The dials are in mm from the
// middle of the screen, those on the right; the left ones mirror them.
function anchors() {
  const model = p => { const [s, w, h] = metres(p); return [w, h, s]; }, { halfW, halfH, up, z } = SCREEN;
  return {
    hub: model(HUB), column: [0, -SIN, -COS],
    display: {
      centre: model(wheel(0, up, z)),
      dials: ROTARIES.filter(([x]) => x > 0).map(([x, y]) => [x, y - up]),
      right: [halfW * .001, 0, 0],
      up: [0, COS * halfH * .001, -SIN * halfH * .001],
    },
    shiftLights: [(HUB[1] - LAMP_SPAN) * .001, (HUB[1] + LAMP_SPAN) * .001],
  };
}

export { addSteering };
