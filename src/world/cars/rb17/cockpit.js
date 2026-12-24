// The two-seat cabin of the running RB17: a bare carbon tub with navy suede wherever the occupants touch it.
// Read from photographs of July 2026 (Newey and Tsunoda in the car, and the empty car through the driver's door). Measured
// in two or more of them: the tub's sloping sides, the shelf under the screen, the alloy bracket with its narrow column of
// switches and the stop button on the far side. The floor, the pedals, the steering column and the switches' functions are
// interpreted. The studio car's cabin was a mock-up and is not a source.
import { ZONE as Z } from '../../carslot.js';
import { greenhouseEdge } from './package.js';
import { ghEvalAtSW } from './greenhouse.js';
import { columns, lerp, pchipPts, sstep, vCross, vLerp } from './cad.js';
import { arc, beside, circle, filleted, legend, loft, mark, metres, pad, plate, radians, rounded, screw, sheet, stations, tube, turned } from './cabinForms.js';
import { addSteering } from './controls.js';
import { DRIVER, PASSENGER, STAGGER, addSeat, addDoorCushion } from './seats.js';
import { SPINE, centre, addCentreRest } from './divider.js';

// ---- Frames: millimetres to [aft, right, up] --------------------------------------------------------------------------
const lyingFlat = (x, y, z) => [y, x, z];

// A plane through `at`, its normal turned by yaw (towards the driver) and tipped up by pitch, both in degrees.
function facing(at, yaw, pitch) {
  const a = radians(yaw), b = radians(pitch);
  const n = [Math.cos(b) * Math.cos(a), -Math.cos(b) * Math.sin(a), Math.sin(b)], right = [Math.sin(a), Math.cos(a), 0], up = vCross(n, right);
  return (x, y, z) => at.map((c, k) => c + right[k] * x + up[k] * y + n[k] * z);
}

// A point on the inside of the roof and pillars, `drop` below the lining, which lies 20 mm inside the skin.
function lining(s, w, drop) {
  const { p, n } = ghEvalAtSW(s / 1000, w / 1000), k = .0205 + drop / 1000, side = Math.sign(w) || 1;
  return [p[0] - n[0] * k, side * (p[1] - n[1] * k), p[2] - n[2] * k].map(v => v * 1000);
}

// ---- The tub ----------------------------------------------------------------------------------------------------------
// Its side in section: from the foot, 290 mm up, it leans out to the shoulder and stands upright above it, up to the inner
// end of the door opening's return. [aft, foot, shoulder, height of the shoulder, floor, return's end, its height]
const [FOOT, SHOULDER, HEIGHT, FLOOR, SILL, SILL_TOP] = columns([
  [-1350, 232, 288, 505, 240, 288, 640], [-1230, 268, 340, 490, 231, 340, 650], [-1080, 290, 392, 470, 218, 392, 658], [-940, 294, 438, 500, 212, 438, 666],
  [-845, 303, 470, 550, 210, 456, 671], [-800, 322, 486, 566, 210, 454, 674], [-775, 332, 482, 573, 210, 450, 668], [-750, 342, 471, 578, 210, 446.5, 656],
  [-725, 352, 461, 582, 210, 450, 645], [-700, 361, 458, 587, 210, 455.5, 639], [-660, 376, 457, 592, 210, 465, 640], [-580, 403, 463, 598, 210, 475, 648],
  [-500, 422, 471, 602, 210, 482, 656], [-420, 432, 478, 605, 210, 487, 663], [-300, 436, 485, 606, 210, 491, 673], [-180, 437, 484, 606, 210, 490, 681],
  [-60, 434, 478, 606, 210, 484, 686], [20, 428, 470, 606, 210, 476, 691], [70, 424, 466, 606, 210, 498, 716], [262, 372, 410, 606, 212, 440, 738],
], pchipPts);
const KNEE = 290, BEND = 12;
// How far out the inside of the side stands at height y. The bend at the shoulder is rounded, BEND mm up and down.
function wallAt(s, y) {
  const foot = FOOT.eval(s), shoulder = SHOULDER.eval(s), height = HEIGHT.eval(s), t = (y - height) / BEND;
  const slope = h => lerp(foot, shoulder, Math.max(0, (h - KNEE) / (height - KNEE)));
  const upright = h => lerp(SILL.eval(s), shoulder, Math.max(0, 1 - (h - height) / (SILL_TOP.eval(s) - height)) ** 2);
  if (t <= -1) return slope(y);
  if (t >= 1) return upright(y);
  return ((1 - t) ** 2 * slope(height - BEND) + 2 * (1 - t * t) * shoulder + (1 + t) ** 2 * upright(height + BEND)) / 4;
}

// Stations along the tub, closest together where the front of the door opening swings out.
const ALONG = [
  -1350, -1290, -1230, -1192, -1155, -1118, -1080, -1010, -940, -890, -845, -822, -804, -790, -776, -763, -750, -738, -725, -709, -692, -675, -655,
  -620, -580, -540, -500, -460, -420, -300, -180, -60, -20, 4, 20, 36, 53, 70, 88, 110, 140, 176, 216, 262,
];

function addTub(mesh) {
  addTubShell(mesh);
  for (const hand of [-1, 1]) {
    addSillEdge(mesh, hand);
    addSideCushion(mesh, hand);
  }
  addBulkheads(mesh);
}

// Floor and sides in one sheet, from under the left sill's seal to under the right one's.
function addTubShell(mesh) {
  const R = 34;                                  // of the corner between side and floor
  sheet(mesh, ALONG.map(s => {
    const [foot, height, floor, sill, brim] = [FOOT, HEIGHT, FLOOR, SILL, SILL_TOP].map(c => c.eval(s));
    const bend = [1, .5, 0, -.5, -1].map(k => height + k * BEND);
    const heights = [brim - 6, lerp(height, brim, .6), lerp(height, brim, .32), ...bend, (KNEE + height) / 2, KNEE + 12, KNEE - 12, floor + R];
    const corner = [15, 30, 45, 60, 75, 90].map(radians).map(a => [foot - R * (1 - Math.cos(a)), floor + R * (1 - Math.sin(a))]);
    const side = [[sill + 14, brim + 3], [sill + 1, brim], ...heights.map(y => [wallAt(s, y), y]), ...corner];
    return [...side, ...[.5, 0, -.5].map(u => [u * foot, floor]), ...side.slice().reverse().map(([w, y]) => [-w, y])].map(([w, y]) => [s, w, y]);
  }), Z.CARBON, .75, -1);
}

// The door opening's inner edge is rolled over; a loom is clipped along the inside of it.
function addSillEdge(mesh, hand) {
  const at = (s, inwards, down) => [s, hand * (SILL.eval(s) - inwards), SILL_TOP.eval(s) - down];
  tube(mesh, ALONG.filter(s => s >= -845 && s <= 20).map(s => at(s, -2, -1)), 3, Z.CARBON, .9, 8);
  tube(mesh, ALONG.filter(s => s >= -890 && s <= -180).map(s => at(s, 2.5, 13)), 3, Z.TRIM, .8, 8);
  for (const s of [-690, -588, -545, -440, -330]) pad(mesh, (x, y, z) => at(s + x, 3 + z, 8 - y), Z.ALLOY, 0, 0, 1, 9, 15, 6, 2, 1, .9, 1);
}

// The suede cushion on the slope of the tub's side, from the pedals to the front of the seat.
function addSideCushion(mesh, hand) {
  const FRONT = -1100, BACK = -492, THICK = 24, ROLL = 16, CORNER = 44;
  const ends = [0, 1.6, 5, 11, 20, 32, 46];
  const along = [
    ...ends.map(d => FRONT + d),
    -1026, -998, -969, -940, -915, -890, -868, -850, -825, -805, -785, -766, -750, -735, -719, -700, -680, -655, -625, -580,
    ...ends.slice().reverse().map(d => BACK - d),
  ];
  sheet(mesh, along.map(s => {
    const toEnd = Math.min(s - FRONT, BACK - s), cut = toEnd < CORNER ? CORNER - Math.sqrt(CORNER ** 2 - (CORNER - toEnd) ** 2) : 0;
    const low = KNEE + 8 + cut, high = HEIGHT.eval(s) - 1 - cut;
    const heights = [
      low, low + 1.6, low + 5, low + 15, lerp(low, high, .3), lerp(low, high, .6), Math.max(high - 34, lerp(low, high, .7)),
      high - 16, high - 9, high - 4, high - 1.4, high,
    ];
    return heights.map(y => {
      const toEdge = Math.min(toEnd, y - low, high - y), thick = THICK * Math.sqrt(1 - Math.max(0, 1 - toEdge / ROLL) ** 2);
      return [s, hand * (wallAt(s, y) + 1 - thick), y];
    });
  }), Z.SUEDE, .85, hand);
}

// The rear bulkhead's edge, behind the driver and behind the passenger: up to the inside of the skin, which draws in towards the
// tail. [height, half width]
const HOOPS = {
  '-1': [
    [195, 424], [455, 455], [620, 474], [690, 498], [730, 500], [760, 483], [790, 463], [812, 446], [840, 421], [868, 390], [885, 366], [897, 344], [908, 262], [912, 135],
  ],
  1: [
    [200, 410], [460, 441], [625, 478], [695, 494], [735, 490], [765, 467], [795, 445], [817, 425], [845, 397], [873, 362], [890, 335], [902, 311], [909, 236], [916, 135],
  ],
};
// The rear bulkhead, stepped back behind the passenger with a rounded corner, and the front one the pedals hang from.
function addBulkheads(mesh) {
  const THICK = 64, CORNER = 15, back = y => 61 + (865 - y) * .06;
  const wall = (hand, inner, aft) => plate(mesh, (x, y, z) => [back(y) + THICK + aft - z, hand * x, y - .04 * aft], Z.CARBON,
    [[inner, 195], ...stations(HOOPS[hand], 2).map(([y, half]) => [half, y]), [inner, 912]], 0, THICK, 14, .78, 'flat');
  wall(-1, -CORNER, 0);
  wall(1, 0, STAGGER);
  sheet(mesh, [THICK, STAGGER + 8].map(aft => [195, 905].map(y => [back(y) + aft, CORNER, y])), Z.CARBON, .78, -1);
  sheet(mesh, [655, 205].map(h => [-295, 295].map(w => [-1330, w, h])), Z.CARBON, .6);
}

// ---- The deck behind the seats ----------------------------------------------------------------------------------------
const DECK = 628;
// Twill, under the headrest; beside the outer shoulder it comes further forward.
function addDeck(mesh, hand) {
  const aft = hand > 0 ? STAGGER : 0, wall = s => Math.min(wallAt(s + aft, DECK), hand > 0 ? 440 : 500) + 2, inner = hand > 0 ? SPINE + 20 : 20 - SPINE;
  plate(mesh, (x, y, z) => [y + aft, hand * x, DECK + z], Z.CARBON,
    filleted([[wall(-96), -96, 0], [404, -96, 26], [388, -38, 18], [inner, -38, 0], [inner, 72, 0], [wall(72), 72, 0]]), -16, 0, 3, .85, true);
}

// What stands on the deck at the driver's left shoulder.
function addShoulderFittings(mesh) {
  addIsolator(mesh);
  addHoseElbow(mesh);
  for (const [s, w, yaw] of [[14, -338, 172], [2, -386, 164]]) addConnector(mesh, facing([s, w, DECK + 17], yaw, 24));
}

// The battery isolator on its red and green plate.
function addIsolator(mesh) {
  const at = facing([16, -434, 678], 164, 10);
  pad(mesh, at, Z.TRIM, 0, -17, -9, 40, 74, 14, 4, 1.5, .85, 2);
  pad(mesh, at, Z.SWITCH_RED, 0, 9.5, -1, 38, 19, 3, 3, .8, .95, 2);
  pad(mesh, at, Z.SWITCH_GREEN, 0, -9.5, -1, 38, 19, 3, 3, .8, .95, 2);
  turned(mesh, at, Z.TRIM, 0, 0, [[0, 14], [5, 13], [6, 11.6], [12, 10.6], [13, 9]], 22);
  pad(mesh, (x, y, z) => at(.8 * x - .6 * y, .6 * x + .8 * y, z), Z.METAL, 0, 0, 15, 7, 27, 6, 3, 1.4, .95, 2);
}

// An oval alloy flange, its elbow, and a hose with a red collar that runs aft under the sill.
function addHoseElbow(mesh) {
  const [s, w] = [-68, -414], at = (x, y, z) => [y, x, DECK + z];
  const oval = (k, z) => Array.from({ length: 26 }, (_, i) => { const a = i * Math.PI / 13; return at(w + 15 * k * Math.sin(a), s + 24 * k * Math.cos(a), z); });
  loft(mesh, [oval(1, 0), oval(1, 2.6), oval(.94, 3.6)], Z.ALLOY, .95, 'end');
  for (const d of [-17, 17]) turned(mesh, at, Z.METAL, w, s + d, [[3.6, 3], [5.4, 3], [5.8, 2.4]], 8);
  const path = points => points.map(([aft, out, up]) => [s + aft, w - out, DECK + up]);
  tube(mesh, stations(path([[0, 0, 3], [0, 0, 11], [5, 4, 17], [16, 13, 19]]), 3), 6.4, Z.ALLOY, .95, 12);
  tube(mesh, path([[15, 12, 19], [23, 19, 19]]), 8.2, Z.TOWSTRAP, .95, 14);
  tube(mesh, stations(path([[23, 19, 19], [40, 34, 16], [64, 47, 11], [100, 52, 8], [138, 52, 8]]), 3), 6.8, Z.TRIM, .85, 12);
}

// A round connector: nickel ring, black insert.
function addConnector(mesh, at) {
  turned(mesh, at, Z.METAL, 0, 0, [[-26, 9], [-4, 9], [-3, 11.6], [4, 11.6]], 18, false);
  turned(mesh, at, Z.MACHINED, 0, 0, [[4, 12.2], [9, 12.2], [10, 11.4], [10, 9.6], [5, 9.2]], 20, false);
  mark(mesh, at, Z.TRIM, circle(0, 0, 9.2, 14), 5.5);
}

// ---- Under the windscreen ---------------------------------------------------------------------------------------------
// The shelf follows the canopy's own edge to the pillars and levels out towards its rear edge, which two photographs put 266 mm
// ahead of the wheel's hub.
const LIP = -845;
const shelfHalf = s => greenhouseEdge(s / 1000).w * 1000 - 13;
// Its height; u runs from -1 at the left side to 1 at the right.
function shelfTop(s, u) {
  const level = sstep(-1250, LIP, s);
  return greenhouseEdge(s / 1000).h * 1000 - 9 + 13 * (1 - level) * (1 - u * u) + 33 * level * (1 - u ** 4);
}

function addDash(mesh) {
  const across = Array.from({ length: 19 }, (_, i) => Math.sin(Math.PI / 2 * (i / 9 - 1)));
  const row = s => across.map(u => [s, shelfHalf(s) * u, shelfTop(s, u)]), edge = row(LIP);
  // Its rear edge is a woven flange, rounded into the top: [aft, up] from the corner.
  const flange = [[-9, 0], [-5, 0], [-2.5, -.7], [-.7, -2.5], [0, -5], [0, -19], [-.9, -21.1], [-3, -22], [-16, -22]];
  sheet(mesh, [
    ...[-1490, -1420, -1340, -1250, -1160, -1070, -990, -920, -870].map(row),
    ...flange.map(([aft, up]) => edge.map(([s, w, h]) => [s + aft, w, h + up])),
  ], Z.CARBON, .9);
  // The beam under it, which carries the column and the bracket.
  const beam = [[-15, -14], [-15, -81], [-16.5, -88], [-20.5, -93], [-27, -95]], middle = shelfTop(LIP, 0);
  sheet(mesh, beam.map(([aft, up]) => edge.map(([s, w]) => [s + aft, w * .985, middle + up])), Z.CARBON, .7);
  // Two machined cheeks hang the column's bearing from the beam.
  const cheek = filleted([[-34, 74, 2], [-30, 0, 30], [-20, -34, 20], [24, -34, 20], [32, 0, 30], [34, 74, 2]]);
  for (const x of [-33, 27]) plate(mesh, (u, v, d) => [LIP - 24 + u, DRIVER + x + d, 540 + v], Z.ALLOY, cheek, 0, 6, 1, .75, true);
}

// Two taped hoses along the foot of the screen and up the far pillar.
function addHoses(mesh) {
  const run = stations([
    [-1180, 332], [-1080, 372], [-980, 407], [-900, 431], [-840, 444], [-790, 449], [-750, 436], [-710, 408], [-670, 374], [-630, 330], [-596, 288],
  ], 3);
  const along = (aside, drop) => beside(run, aside).map(([s, w]) => lining(s, w, drop)), hose = along(0, 9);
  tube(mesh, hose, 7.5, Z.TRIM, .85, 14);
  tube(mesh, along(15, 6), 3.6, Z.TRIM, .85, 10);
  for (const i of [5, 11, 16, 22]) tube(mesh, [hose[i], vLerp(hose[i], hose[i + 1], .55)], 8.1, Z.ALLOY, .85, 14);
}

// ---- The switches -----------------------------------------------------------------------------------------------------
// [right of the spine, up, aft of the shelf's edge]
const atBracket = (x, y, z) => [LIP + z, SPINE + x, y];

function addSwitches(mesh) {
  addBracket(mesh);
  addSwitchColumn(mesh);
  addSpineStrut(mesh);
  addLeads(mesh);
}

// A threaded sleeve in a rubber ring.
function addRubberMount(mesh, frame, x, y) {
  turned(mesh, frame, Z.TRIM, x, y, [[-14, 10.5], [4.5, 10.5], [6, 9]], 20);
  turned(mesh, frame, Z.MACHINED, x, y, [[5.5, 6.4], [8.4, 6.4], [9, 5.8], [9, 3.7]], 18, false);
  mark(mesh, frame, Z.METAL, circle(x, y, 3.7, 8), 7.6);
}

// The bracket that ties the dash beam to the spine: a wide plate under the shelf's flange, cut away round two rubber mounts,
// with a neck between them.
function addBracket(mesh) {
  const [left, right, up] = [-20, 29, 645];
  plate(mesh, atBracket, Z.MACHINED, filleted([
    [37, 657, 2], [37, 687, 12], [-70, 687, 10], [-70, 657, 6], ...arc(left, up, 12, 90, -25, 5), [-9, 635, 3], [17, 635, 3], ...arc(right, up, 12, 205, 90, 5),
  ]), 1, 7, 1.2, .95);
  for (const x of [-51, -15, 20]) screw(mesh, atBracket, x, 669, 7, 5);
  for (const x of [left, right]) addRubberMount(mesh, atBracket, x, up);
}

// The narrow column: a hood over its head, leaning out towards the driver, and the switches under it.
function addSwitchColumn(mesh) {
  const at = atBracket, slice = (y, width, front) => rounded(21.5, (front - 16) / 2, width, front + 16, 3.5, 2).map(([x, z]) => at(x, y, z));
  loft(mesh, [slice(543, 53, 8), slice(545, 55, 9), slice(604, 55, 9)], Z.TRIM, .85, 'start');
  loft(mesh, [slice(601.5, 55, 19), slice(603, 57, 21), slice(606, 57, 21), slice(632.5, 49, 12.5), slice(635, 46, 10)], Z.METAL, .9);
  // In the hood a lever, turned a third of a radian.
  const lever = facing(at(17, 620, 17), 0, 17.5), c = Math.cos(.33), s = -Math.sin(.33);
  turned(mesh, lever, Z.TRIM, 0, 0, [[-2, 8], [3, 8], [3.8, 7.2]], 16);
  pad(mesh, (x, y, z) => lever(c * x - s * y, s * x + c * y, z), Z.ALLOY, 0, 0, 7, 32, 7, 8, 3, 1.6);
  // On the left two labels and a push button.
  for (const [y, w] of [[596, 7], [567, 9]]) pad(mesh, at, Z.MACHINED, 9 + w / 2, y, 9.4, w, 5, 1, .6, .3, .95, 1);
  turned(mesh, at, Z.METAL, 16, 582, [[8, 9.4], [11, 9.4], [11.8, 8.6]], 20, false);
  turned(mesh, at, Z.TOWSTRAP, 16, 582, [[9, 7.6], [13, 7.6], [15, 6.4], [15.8, 3.6]], 18);
  // On the right a guarded switch with its lamp, and a rocker below.
  pad(mesh, at, Z.ALLOY, 37, 588, 15, 13, 25, 13, 2.5, 1.2);
  turned(mesh, at, Z.SWITCH_RED, 37, 590, [[21, 2.4], [22.2, 2.2], [22.8, 1.2]], 10);
  pad(mesh, at, Z.METAL, 36, 561, 11, 25, 25, 5, 2.5, 1);
  for (const [y, z, pitch] of [[555, 13, -10], [566.5, 12.4, 14]]) pad(mesh, facing(at(36, y, z), 0, pitch), Z.TRIM, 0, 0, 0, 20, 11, 6, 1.5, .8, .85, 1);
}

// The flat strut from the column down to the head of the spine.
function addSpineStrut(mesh) {
  const strut = facing(atBracket(0, 560, 17), 0, -5);
  plate(mesh, strut, Z.MACHINED, filleted([[7, 14, 6], [-6, 14, 6], [-5, -43, 1.5], [17, -43, 1.5], [8, -10, 20]]), 0, 5, 1, .95, true);
  addRubberMount(mesh, strut, 0, 0);
}

// A bunch of coloured connectors right of the bracket, and their lead along the beam.
function addLeads(mesh) {
  const at = atBracket;
  pad(mesh, at, Z.TRIM, 76, 664, -3, 58, 27, 22, 6, 2);
  mark(mesh, at, Z.METAL, circle(58, 661, 7, 16), 10);
  turned(mesh, at, Z.MACHINED, 58, 661, [[7, 9], [12, 9], [13, 8], [13, 6.6], [9, 6.4]], 20, false);
  const plugs = [[Z.SWITCH_GREEN, 51, 674, 10, 11, 8], [Z.SWITCH_RED, 67, 679, 9, 19, 6], [Z.SWITCH_YELLOW, 81, 662, 10, 15, 12], [Z.SWITCH_BLUE, 96, 675, 10, 20, 14]];
  for (const [zone, x, y, z, w, h] of plugs) pad(mesh, at, zone, x, y, z, w, h, 10, 2.5, 1, .85, 1);
  const lead = stations([[98, 672, 14], [112, 664, 19], [136, 654, 14], [180, 649, 6], [240, 655, -4], [320, 652, -8], [380, 640, -10]], 3);
  tube(mesh, lead.map(p => at(...p)), 2.4, Z.ALLOY, .85, 6);
}

// The emergency stop on the far side ahead of the passenger's door, turned to the driver: a tapered yellow cover on a thin
// dark base half sunk in the wall, and a red mushroom on a yellow collar.
function addStopBox(mesh) {
  const at = facing([-817, 443, 597], 71.5, 0);
  pad(mesh, at, Z.TRIM, 0, 0, -31, 70, 70, 8, 8, 1.5, .85, 3, true);      // deeper, it would show in the bonnet's slot
  const cover = [[-27, 36.2, 9], [-4, 32, 8], [-1.2, 31, 7.4], [0, 28.6, 6]];      // [out of the wall, half width, corner radius]
  loft(mesh, cover.map(([z, half, r]) => rounded(0, 0, 2 * half, 2 * half, r, 4).map(([x, y]) => at(x, y, z))), Z.SWITCH_YELLOW, .95, 'end');
  for (const x of [-24.5, 24.5]) mark(mesh, at, Z.TRIM, circle(x, x, 3.2, 12), .2);
  turned(mesh, at, Z.SWITCH_YELLOW, 0, 0, [[-1, 15], [13, 15]], 28, false);
  turned(mesh, at, Z.SWITCH_RED, 0, 0, [[12.4, 19.4], [14, 21], [19.5, 21], [21, 20], [21.4, 17.6], [26, 17], [28.4, 15], [29.4, 9]], 32);
  // The gland on its aft side, which its lead leaves by.
  turned(mesh, (x, y, z) => at(33 + z, 1 + y, -29 + x), Z.TRIM, 0, 0, [[-1, 12], [13, 12], [14.5, 10.6], [23, 9], [24, 7]], 18);
}

// ---- The footwell -----------------------------------------------------------------------------------------------------
const PEDALS = [{ x: -207, tread: 68, travel: 4 }, { x: -123, tread: 46, travel: 9 }];      // brake and throttle: right, width, degrees
const HINGE = { s: -1113, h: 266 };

// Returns what the rig needs to move them. The tread and its arm turn together; the clevis and its pin stay put.
function addPedals(mesh) {
  pad(mesh, lyingFlat, Z.METAL, -167, -1060, 239, 244, 281, 24, 12, 4);
  const moving = PEDALS.map(({ x, tread, travel }) => {
    const first = mesh.vertexCount, at = (u, v, d) => [-1145 - .35 * v + .937 * d, x + u, 345 + .937 * v + .35 * d];
    pad(mesh, at, Z.METAL, 0, -22, -8, 24, 177, 18, 11, 4, .8, 1);
    pad(mesh, at, Z.ALLOY, 0, 14, 5, tread, 114, 9, 12, 3);
    for (const y of [-26, -6, 14, 34, 54]) pad(mesh, at, Z.TRIM, 0, y, 10, 37, 5, 2.4, 2, .7, .6, 2);
    return { first, count: mesh.vertexCount - first, pivot: metres([x, HINGE.h, HINGE.s]), travel: radians(-travel) };
  });
  for (const { x } of PEDALS) {
    pad(mesh, lyingFlat, Z.TRIM, x, HINGE.s, 256, 57, 62, 17, 8, 3);
    turned(mesh, (u, v, d) => [HINGE.s + u, x + d, HINGE.h + v], Z.ALLOY, 0, 0, [[-24, 7], [-23, 9], [23, 9], [24, 7]], 16);
  }
  return moving;
}

// The passenger's braced footrest.
function addFootrest(mesh) {
  const at = (x, y, z) => [-1040 + STAGGER - .52 * y + .854 * z, PASSENGER + x, 327 + .854 * y + .52 * z];
  pad(mesh, at, Z.CARBON, 0, 0, 0, 226, 246, 12, 16, 4, .9);
  for (let i = 0; i < 6; i++) pad(mesh, at, Z.TRIM, 0, -84 + 34 * i, 7, 176, 10, 3, 3, 1.2, .85, 2);
  for (const x of [-98, 98]) for (const y of [-108, 108]) screw(mesh, at, x, y, 6, 4.5);
}

// ---- Under the roof ---------------------------------------------------------------------------------------------------
// As Tsunoda's picture and one from the paddock place it.
function addOverhead(mesh) {
  addRoofStrap(mesh);
  addFirePull(mesh);
  addRoofFixings(mesh);
  addHeaderBox(mesh);
}

// A slotted strap on two posts: two bars, joined at the eyes round the posts.
function addRoofStrap(mesh) {
  const front = [-700, 78], rear = [-536, 37], length = Math.hypot(rear[0] - front[0], rear[1] - front[1]);
  const [ds, dw] = [(rear[0] - front[0]) / length, (rear[1] - front[1]) / length], [hFront, hRear] = [front, rear].map(post => lining(...post, 30)[2]);
  // [along the strap from its front post, across it to the right, up from its underside], and the same seen from below.
  const above = (x, y, z) => [front[0] + ds * x - dw * y, front[1] + dw * x + ds * y, lerp(hFront, hRear, x / length) + z], below = (x, y, z) => above(x, -y, -z);
  for (const hand of [-1, 1]) pad(mesh, below, Z.METAL, length / 2, hand * 10.5, -2.5, length - 26, 7, 5, 2, 1, .85, 2);
  for (const x of [0, length]) {
    plate(mesh, below, Z.METAL, arc(x, 0, 21, 0, 345, 23), -5.5, .5, 1, .9, true);
    turned(mesh, above, Z.TRIM, x, 0, [[5, 8.5], [36, 8.5]], 14, false);
    turned(mesh, below, Z.ALLOY, x, 0, [[0, 10], [1.4, 10], [1.8, 9.4]], 18);
    turned(mesh, below, Z.METAL, x, 0, [[1.8, 6.4], [6, 6.4], [6.8, 5.6]], 6);
  }
}

// The fire pull hangs from a clamp under the strap's rear eye: a red block with a white label towards the driver.
function addFirePull(mesh) {
  const at = (x, y, z) => [-516 + x, 37 + z, 912 + y], left = (x, y, z) => at(x, y, -z);
  pad(mesh, at, Z.TRIM, -26, 10, -2, 34, 48, 26, 9, 2.4, .85, 3, true);
  turned(mesh, left, Z.ALLOY, -30, 18, [[10, 5], [15.6, 5], [16.4, 4.2]], 6);
  pad(mesh, left, Z.TOWSTRAP, 0, 0, 0, 25, 27, 21, 3, 1.8, .95, 2, true);
  const label = 1.5;                             // aft of the block's middle: centred on what the clamp leaves free
  mark(mesh, left, Z.MACHINED, rounded(label, 0, 18, 12, .8, 1), 10.9, 1);
  legend(mesh, left, Z.METAL, 'FIRE', label, 0, 11.2, 5.6, .2);
  // Its cable runs forward under the strap to the box; a second one hugs the roof.
  tube(mesh, stations([[-548, 38, 906], [-590, 47, 905], [-650, 63, 904], [-705, 78, 902], [-760, 90, 899], [-820, 98, 893]], 2), 3.4, Z.TRIM, .85, 8);
  const underRoof = [[-840, 52, 3], [-782, 40, 3], [-720, 34, 3], [-668, 52, 3], [-636, 62, 6]].map(p => lining(...p));
  tube(mesh, stations([...underRoof, [-606, 58, 945], [-582, 50, 920], [-549, 40, 911]], 3), 2.4, Z.TRIM, .85, 7);
}

// Loose fixings in the lining.
function addRoofFixings(mesh) {
  for (const [s, w] of [[-757, 128], [-690, 22], [-610, 118]]) {
    const at = (x, y, z) => lining(s + y, w + x, z);
    turned(mesh, at, Z.ALLOY, 0, 0, [[-.5, 12], [1.2, 12], [1.6, 11.4]], 18);
    turned(mesh, at, Z.METAL, 0, 0, [[1.6, 6.4], [7, 6.4], [7.8, 5.6]], 6);
  }
}

// A black box behind the screen's header, cut to the slope of the screen on top, its lid with a wire handle, and three wires in
// a loop to the side of the header.
function addHeaderBox(mesh) {
  const at = (x, y, z) => [-856 + y, 100 + x, 884 - z], outline = by => rounded(0, 0, 62 - 2 * by, 76 - 2 * by, 5 - by, 2);
  const top = outline(0).map(([x, y]) => { const [s, w] = at(x, y, 0); return [s, w, ghEvalAtSW(s / 1000, w / 1000).h * 1000 - 10]; });
  loft(mesh, [top, ...[[19, 0], [20.4, .6], [21, 2]].map(([z, by]) => outline(by).map(([x, y]) => at(x, y, z)))], Z.TRIM, .85);
  pad(mesh, at, Z.METAL, 0, 0, 22, 56, 68, 5, 4, 1.4, .9, 2);
  for (const x of [-22, 22]) for (const y of [-29, 29]) screw(mesh, at, x, y, 24.5, 2.6);
  tube(mesh, stations([[-32, 12, 4], [-36, 14, 6], [-38, 20, 7], [-36, 26, 6], [-34, 28, 0], [-32, 27, -4]], 2).map(p => at(...p)), 1.4, Z.CHROME, .95, 6);
  for (const [zone, x, sag] of [[Z.ALLOY, 4, 0], [Z.TRIM, 11, 5], [Z.MACHINED, 18, -4]]) tube(mesh, stations([
    [-820, 98 + x, 870 + x * .4], [-794, 104 + x, 866 + sag], [-768, 122 + x, 874 + sag], [-752, 146 + x, 893 + sag], lining(-742, 176 + x, 3), lining(-728, 200 + x, -4),
  ], 3), 1.7, zone, .9, 6);
}

function addCockpit(mesh) {
  addTub(mesh);
  addDash(mesh);
  addHoses(mesh);
  addSwitches(mesh);
  addStopBox(mesh);
  for (const hand of [-1, 1]) addDeck(mesh, hand);
  addShoulderFittings(mesh);
  centre(mesh);
  addOverhead(mesh);
  const pedals = addPedals(mesh);
  addFootrest(mesh);
  const belt = addSeat(mesh, DRIVER);
  addSeat(mesh, PASSENGER, STAGGER);
  addCentreRest(mesh);
  for (const hand of [-1, 1]) addDoorCushion(mesh, hand);
  return { ...addSteering(mesh), driverRig: { pedals, belt } };
}

export { addCockpit };
