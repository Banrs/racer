// The driver's place: the seat with its head restraint, the harness, the pedals and the wheel. The driver sits as in the RB17 (whose pose
// people/rb17.js knows), moved as a whole by STATION: this file draws in the RB17's millimetres [aft, right, up] and `here` puts it in its place.
import { ZONE as Z } from '../../carslot.js';
import { CarMesh, clamp, lerp, linspace, pchipPts } from '../rb17/cad.js';
import { DRIVER, addSeat } from '../rb17/seats.js';
import { circle, filleted, loft, mark, metres, neighbours, pad, plate, radians, rounded, screw, sheet, stations, tube, turned } from '../rb17/cabinForms.js';
import { PART } from './parts.js';

const SEAT_W = -360, STATION = [100, SEAT_W - DRIVER, 80];                // mm: aft, right, up
const here = ([s, w, h]) => [s + STATION[0], w + STATION[1], h + STATION[2]];

// ---- The seat ---------------------------------------------------------------------------------------------------------------
// The cushion and the harness are the RB17's; the shell round them is a homologated one with wings beside head and shoulders.

// Copies the vertices first to last of another mesh, moved into place.
function adopt(mesh, source, last) {
  const base = mesh.vertexCount, by = STATION.map(x => x * .001);
  for (let k = 0; k < last; k++) mesh.v(source.point(k).map((x, a) => x + by[a]), source.normal(k), source.zone[k], source.ao[k]);
  for (let k = 0; k < source.i.length; k += 3) { const t = source.i.slice(k, k + 3); if (t.every(id => id < last)) mesh.tri(...t.map(id => base + id)); }
  return base;
}

// The shell seen from above at a height: how far out it stands, how far aft its back is, and how far forward its wings reach.
const [HALF, BACK, TIP] = [
  [[330, 204], [430, 214], [520, 238], [590, 250], [640, 244], [675, 212], [715, 186], [800, 180], [870, 172], [905, 156]],
  [[330, -128], [430, -78], [520, -40], [590, -16], [640, -4], [675, 4], [715, 10], [800, 22], [870, 26], [905, 20]],
  [[330, -400], [430, -342], [520, -286], [590, -262], [640, -226], [675, -206], [715, -262], [800, -318], [870, -292], [905, -214]],
].map(rows => pchipPts(rows));
// A U that is open to the front: down the left wing, round the back, up the right one; `by` further in.
function shellLine(h, by) {
  const half = HALF.eval(h) - by, back = BACK.eval(h) - by, tip = TIP.eval(h) + .55 * by, r = 74 - .6 * by, side = linspace(0, 1, 9).slice(0, -1);
  const half_ = [...side.map(t => [lerp(tip, back - r, t), half - (1 - t) ** 3 * 9]), ...linspace(0, 90, 7).map(radians).map(a => [back - r + r * Math.sin(a), half - r + r * Math.cos(a)]), [back + 1, (half - r) * .5]];
  return [...half_.map(([s, x]) => [s, -x]), [back + 1.5, 0], ...half_.toReversed()];
}
function addShell(mesh) {
  const at = h => ([s, x]) => here([s, DRIVER + x, h]), heights = [330, 370, 420, 470, 520, 555, 590, 620, 645, 665, 685, 710, 745, 780, 815, 850, 878, 895, 905];
  const THICK = 24, ring = (h, by = 0) => [...shellLine(h, by).map(at(h)), ...shellLine(h, THICK - by).toReversed().map(at(h))];
  loft(mesh, [ring(326, 7), ...heights.map(h => ring(h)), ring(910, 3), ring(913, 8)], Z.CARBON, .9);
  // Pads on the inside of the wings and behind the head.
  for (const [low, high] of [[700, 890], [455, 640]]) {
    const inner = (h, k) => shellLine(h, THICK + k * (low > 600 ? 26 : 15)), rows = [[low, 0], [low + 4, .6], [low + 12, 1], ...linspace(low + 30, high - 30, 6).map(h => [h, 1]), [high - 12, 1], [high - 4, .6], [high, 0]];
    for (const [from, to] of low > 600 ? [[2, 31]] : [[1, 13], [20, 32]]) {
      const cut = rows.map(([h, k]) => { const p = inner(h, k).slice(from, to), q = inner(h, 0).slice(from, to); return p.map((x, i) => (i === 0 || i === p.length - 1 ? q[i] : x)).map(at(h)); });
      sheet(mesh, cut.toReversed(), Z.SUEDE, .85);
    }
  }
  // The slots for the shoulder belts, and the brackets the seat stands on.
  for (const x of [-66, 66]) pad(mesh, (u, v, z) => here([-30 - z, DRIVER + x + u, 640 + v]), Z.TRIM, 0, 0, 0, 70, 24, 14, 8, 3, .7, 2);
  for (const x of [-205, 205]) plate(mesh, (u, v, z) => here([u, DRIVER + x + z, v]), Z.ALLOY, filleted([[-560, 38 + 4, 8], [-80, 38 + 4, 8], [-92, 74, 20], [-150, 300, 26], [-230, 330, 26], [-300, 210, 60], [-470, 180, 60], [-540, 74, 20]]), -3, 3, .8, .7, true);
}
function addDriverSeat(mesh) {
  const theirs = new CarMesh(), belt = addSeat(theirs, DRIVER), base = adopt(mesh, theirs, belt.first + belt.count);
  addShell(mesh);
  return { first: base + belt.first, count: belt.count };
}

// ---- The pedals ----------------------------------------------------------------------------------------------------------------
// Hung where the RB17's are, on a raised tray. Returns what the rig needs to move them.
const PEDALS = [{ x: -207, tread: 74, travel: 4 }, { x: -123, tread: 48, travel: 9 }], HINGE = { s: -1113, h: 266 };
function addPedals(mesh) {
  const moving = PEDALS.map(({ x, tread, travel }) => {
    const first = mesh.vertexCount, at = (u, v, d) => here([-1145 - .35 * v + .937 * d, x + u, 345 + .937 * v + .35 * d]);
    for (const side of [-9, 9]) plate(mesh, (u, v, d) => at(side + d, v, u), Z.ALLOY, filleted([[-22, -96, 8], [-2, -96, 8], [2, 60, 10], [-10, 66, 6], [-26, -20, 40]]), -2.5, 2.5, .6, .8, true);
    pad(mesh, at, Z.ALLOY, 0, 14, 5, tread, 108, 7, 9, 2.4);
    for (let i = 0; i < 5; i++) for (let j = 0; j < (tread > 60 ? 4 : 3); j++) turned(mesh, at, Z.METAL, (j - (tread > 60 ? 1.5 : 1)) * 15, -24 + 19 * i, [[8, 3.4], [10.6, 3]], 8);
    return { first, count: mesh.vertexCount - first, pivot: metres([here([0, x, 0])[1], HINGE.h + STATION[2], HINGE.s + STATION[0]]), travel: radians(-travel) };
  });
  for (const { x } of PEDALS) turned(mesh, (u, v, d) => here([HINGE.s + u, x + d, HINGE.h + v]), Z.METAL, 0, 0, [[-25, 7], [-24, 10], [24, 10], [25, 7]], 16);
  // The tray: ribbed where the heels stand, with a rest for the left foot.
  const tray = [[-1190, 520], [-1168, 400], [-1150, 268], [-1120, 246], [-930, 243], [-900, 240], [-700, 96], [-660, 60]];
  sheet(mesh, stations(tray, 3).map(([s, h]) => linspace(-400, -28, 8).map(x => here([s, x, h]))), Z.CARBON, .55);
  for (let i = 0; i < 7; i++) pad(mesh, (x, y, z) => here([y, x, z]), Z.ALLOY, -165, -1085 + 22 * i, 245, 190, 8, 5, 3, 1.2, .8, 2);
  pad(mesh, (x, y, z) => here([-1118 - .5 * y + .866 * z, -330 + x, 322 + .866 * y + .5 * z]), Z.ALLOY, 0, 0, 0, 84, 150, 8, 10, 3, .8);
  return moving;
}

// ---- The wheel -------------------------------------------------------------------------------------------------------------------
const TILT = radians(18), COS = Math.cos(TILT), SIN = Math.sin(TILT), HUB = here([-579, DRIVER, 634]);
// Millimetres from the hub: right, up the face, towards the driver.
const wheel = (x, y, z) => [HUB[0] - y * SIN + z * COS, HUB[1] + x, HUB[2] + y * COS + z * SIN];
const flipped = points => points.toReversed().map(([x, y, r]) => [-x, y, r]);
// A flat-topped body between two grips: [right, up, corner radius].
const RIM = [[52, 58, 26], [104, 66, 12], [124, 58, 10], [118, 40, 12], [97, 28, 16], [95, -26, 16], [112, -48, 12], [104, -68, 12], [58, -74, 22]];
const BODY = filleted([...RIM, ...flipped(RIM)], .1), FACE = 12;
const KEYS = [[-84, 48, Z.SWITCH_RED], [-60, 40, Z.SWITCH_YELLOW], [-80, 22, Z.SWITCH_BLUE], [-80, -4, Z.SWITCH_GREEN], [-52, 14, Z.SWITCH_CYAN], [84, 48, Z.SWITCH_GREEN], [60, 40, Z.SWITCH_BLUE], [80, 22, Z.SWITCH_YELLOW], [80, -4, Z.SWITCH_RED], [52, 14, Z.SWITCH_CYAN]];
const KNOBS = [[-66, -42, Z.SWITCH_YELLOW], [0, -48, Z.SWITCH_RED], [66, -42, Z.SWITCH_BLUE]];
// Round each hand, where the RB17's grips are: [right, up, depth, half width, half depth].
const GRIP = stations([[104, 62, 0, 8, 9], [124, 57, 1, 13, 14], [135, 44, 3, 15, 18], [140, 26, 5, 15.5, 20], [141, 0, 6, 15.5, 20.5], [139, -28, 6, 15.5, 20], [131, -50, 5, 15, 18], [118, -64, 3, 12, 13], [104, -68, 1, 8, 9]], 3);
function addWheel(mesh) {
  tube(mesh, [-330, -200, -70].map(z => wheel(0, 0, z)), 21, Z.METAL, .7, 18);
  mesh.curPart = PART.STEER_WHEEL;
  turned(mesh, wheel, Z.ALLOY, 0, 0, [[-68, 22], [-64, 30], [-50, 30], [-46, 25], [-34, 25], [-30, 28], [-24, 40], [-12, 42]], 32, 'start');
  plate(mesh, wheel, Z.CARBON, BODY, -13, FACE, 3.2, .95, true);
  for (const [x, y, zone] of KEYS) {
    turned(mesh, wheel, zone, x, y, [[FACE - .5, 9], [FACE + 3, 9], [FACE + 4, 8.2], [FACE + 4, 6.4], [FACE + 3.4, 6.2]], 20, false);
    turned(mesh, wheel, Z.TRIM, x, y, [[FACE, 6.3], [FACE + 4.8, 6.1], [FACE + 5.4, 5.2]], 18);
  }
  for (const [x, y, zone] of KNOBS) {
    turned(mesh, wheel, zone, x, y, [[FACE - .5, 15.4], [FACE + 2, 15.4], [FACE + 2.6, 14.6], [FACE + 2.6, 13]], 26, false);
    turned(mesh, wheel, Z.TRIM, x, y, [[FACE, 13.2], [FACE + 2, 10], [FACE + 12, 9.4], [FACE + 13, 8.4]], 22);
    pad(mesh, wheel, Z.MACHINED, x, y + 5, FACE + 13.2, 1.8, 7, .6, .5, .2, .95, 1);
  }
  turned(mesh, wheel, Z.CARBON, 0, 10, [[FACE - .5, 25], [FACE + 3, 25], [FACE + 5, 23], [FACE + 5.6, 18]], 32);
  for (let i = 0; i < 6; i++) { const a = (i + .5) * Math.PI / 3; screw(mesh, wheel, 20 * Math.cos(a), 10 + 20 * Math.sin(a), FACE + 4.6, 1.8); }
  for (const hand of [-1, 1]) {
    const at = (x, y, z) => wheel(hand * x, y, z);
    loft(mesh, GRIP.map(([x, y, z, half, depth], j) => {
      const [a, b] = neighbours(GRIP, j), lie = Math.atan2(b[1] - a[1], b[0] - a[0]);
      return circle(0, 0, 1, 24).map(([c, d]) => at(x - half * c * Math.sin(lie), y + half * c * Math.cos(lie), z + depth * d));
    }), Z.SUEDE, .95);
    // The paddles behind: gears above, a small lever below.
    for (const [zone, path] of [[Z.CARBON, [[34, 14, -30, 34], [66, 24, -36, 52], [98, 30, -40, 62], [126, 30, -38, 52]]], [Z.ALLOY, [[40, -30, -30, 18], [72, -38, -34, 26], [100, -42, -35, 30], [118, -40, -33, 24]]]])
      loft(mesh, stations(path, 3).map(([x, y, z, tall]) => rounded(y, z, tall, 4, 1.7, 2).map(([h, d]) => at(x, h, d))), zone, .85);
  }
  mesh.curPart = 0;
}
const STEERING = { hub: metres([HUB[1], HUB[2], HUB[0]]), column: [0, -SIN, -COS] };
void [clamp, mark];

export { SEAT_W, STATION, STEERING, addDriverSeat, addPedals, addWheel, here };
