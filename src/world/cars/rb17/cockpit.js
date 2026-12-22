// The two-seat cabin of the running RB17: a bare carbon tub with blue-grey suede wherever the occupants touch it.
// Read from the photographs of 9 and 10 July 2026 (Newey and Tsunoda in the car): the woven door frame and pillars, the
// shelf under the screen with equipment hung beneath its lip, the switch panel beside the wheel, the box section that
// climbs from the dash to the head surrounds between the seats, the suede along the sides and the bracketry on the roof
// with the red fire pull. The floor, the pedals and the switches' functions are interpreted. The studio car's cabin was
// a mock-up and is not a source.
import { ZONE as Z } from '../../carslot.js';
import { greenhouseEdge } from './package.js';
import { ghEvalAtSW } from './greenhouse.js';
import { bisector, vAdd, vCross, vNorm, vScale, vSub } from './cad.js';
import { loft, rounded, pad, plate, tube, legend, screw, stations, turned, metres } from './cabinForms.js';
import { addSteering } from './controls.js';
import { STAGGER, addSeat, addCentreRestraint } from './seats.js';

// Local frames, millimetres: [across, up, towards the driver], [across, forward, up] and [across, up, forward].
const face = (x, y, z) => [z, x, y];
const top = (x, y, z) => [y, x, z];

// A plane through `at`, its normal turned by yaw (towards the driver) and tipped up by pitch, both in degrees.
function facing(at, yaw, pitch) {
  const a = yaw * Math.PI / 180, b = pitch * Math.PI / 180;
  const n = [Math.cos(b) * Math.cos(a), -Math.cos(b) * Math.sin(a), Math.sin(b)];
  const right = vNorm([Math.sin(a), Math.cos(a), 0]), up = vCross(n, right).map(v => -v);
  const rise = up[2] < 0 ? up.map(v => -v) : up;
  return (x, y, z) => at.map((c, k) => c + right[k] * x + rise[k] * y + n[k] * z);
}

const RAIL = stations([
  [-1350, 244, 240], [-1230, 288, 231], [-1080, 341, 218], [-830, 407, 210],
  [-635, 432, 210], [-400, 441, 210], [-90, 443, 210], [148, 423, 213], [262, 402, 215],
], 4);
// The inside of the tub's wall at station s: how far out it stands at height y (car frame, mm).
function wallAt(s, y) {
  let i = 0;
  while (i < RAIL.length - 2 && RAIL[i + 1][0] < s) i++;
  const [a, b] = [RAIL[i], RAIL[i + 1]], t = (s - a[0]) / (b[0] - a[0]);
  const w = a[1] + (b[1] - a[1]) * t, h = a[2] + (b[2] - a[2]) * t;
  const edge = greenhouseEdge(s / 1000), belt = edge.h * 1000 - 30, width = edge.w * 1000 - 67;
  return w - 31.5 + (width - w) * (Math.max(0, y - h) / (belt - h)) ** 2;
}

function tub(mesh) {
  loft(mesh, RAIL.map(([s, w, h]) => rounded(0, h - 10, 2 * w, 22, 8).map(([x, y]) => face(x, y, s))), Z.CARBON, .72);
  for (const hand of [-1, 1]) {
    loft(mesh, RAIL.map(([s, w, h]) => {
      const edge = greenhouseEdge(s / 1000), belt = edge.h * 1000 - 30, width = edge.w * 1000 - 67;
      return rounded(0, (h + belt) / 2, 41, belt - h + 17, 18).map(([x, y]) =>
        face(hand * (x + w - 11 + (width - w) * ((y - h) / (belt - h)) ** 2), y, s));
    }), Z.CARBON, .8);
    // Sill roll, with its clamped seal.
    loft(mesh, RAIL.slice(7).map(([s]) => {
      const edge = greenhouseEdge(s / 1000);
      return rounded(edge.w * 1000 - 81, edge.h * 1000 - 27, 50, 23, 11).map(([x, y]) => face(hand * x, y, s));
    }), Z.CARBON, .9);
    sidePad(mesh, hand, [[-1090, 338, 520], [-1040, 330, 566], [-900, 322, 594], [-770, 318, 598], [-726, 322, 594]], 9);
    sidePad(mesh, hand, [[-700, 322, 594], [-660, 314, 600], [-520, 308, 604], [-380, 308, 606], [-260, 316, 608], [-214, 330, 600]], 15);
    // The door's catch and its cable, and the strap that pulls it down.
    const side = (x, y, z) => [x, hand * (wallAt(x, y) - 4 - z), y];
    pad(mesh, side, Z.METAL, -664, 634, 6, 74, 22, 9, 6, 2);
    pad(mesh, side, Z.TOWSTRAP, -676, 634, 14, 34, 13, 7, 4, 2);
    for (const x of [-694, -634]) screw(mesh, side, x, 634, 10, 3);
    tube(mesh, stations([[-626, 632], [-560, 628], [-420, 634], [-260, 642], [-190, 648]], 5).map(([s, h]) => side(s, h, 8)), 3.1, Z.TRIM);
    for (const x of [-560, -420, -300]) pad(mesh, side, Z.METAL, x, 631, 8, 13, 12, 9, 3, 1);
  }
  // Rear bulkhead, stepped back behind the passenger, and the front one the pedals hang from.
  const hoop = stations([[195, 419], [455, 441], [667, 462], [717, 460],
    [801, 425], [868, 375], [897, 315], [908, 249], [912, 135]], 3);
  const wall = (hand, aft, inset) => loft(mesh, hoop.map(([h, half]) =>
    rounded((half - inset) / 2, 93 + aft + (865 - h) * .06, half - inset, 64, 21).map(([x, s]) => face(hand * x, h - .04 * aft, s))), Z.CARBON, .78);
  wall(-1, 0, 0);
  wall(1, STAGGER, 14);
  loft(mesh, stations([[195, 0], [560, 0], [905, 0]], 6).map(([h]) =>
    rounded(0, 93 + STAGGER / 2 + (865 - h) * .06, 32, STAGGER + 64, 12).map(([x, s]) => face(x, h, s))), Z.CARBON, .78);
  pad(mesh, face, Z.CARBON, 0, 448, -1330, 466, 406, 44, 64, 13, .6);
  // Moulded steps in the floor under each pair of heels.
  for (const w of [-203, 203]) for (let i = 0; i < 5; i++) pad(mesh, top, Z.TRIM, w, -960 + 34 * i + (w > 0 ? STAGGER : 0), 222, 178, 9, 4, 3, 1.4, .7, 2);
}

// Upholstery on the tub's side: a cushion that follows the wall, quilted by one seam along its length.
function sidePad(mesh, hand, rows, thick) {
  const path = stations(rows, 6), last = path.length - 1, COURSES = 11;
  const at = (j, t, lift) => {
    const [s, lo, hi] = path[j], y = lo + (hi - lo) * t, e = Math.min(j, last - j) / 3;
    const crown = Math.min(1, 1.25 * (4 * t * (1 - t)) ** .3) * (.3 + .7 * Math.sqrt(1 - Math.max(0, 1 - e) ** 2));
    const quilt = 1 - .22 * Math.exp(-((((t - .66) * (hi - lo)) / 5) ** 2));
    return [s, hand * (wallAt(s, y) - lift * crown * quilt), y];
  };
  loft(mesh, path.map((_, j) => {
    const front = Array.from({ length: COURSES * 2 + 1 }, (_, i) => at(j, .5 - .5 * Math.cos(Math.PI * i / (COURSES * 2)), thick));
    const back = [1, .75, .5, .25, 0].map(t => { const p = at(j, t, 0); return [p[0], p[1] + hand * 3, p[2]]; });
    return [...front, ...back];
  }), Z.SUEDE, .9, true, bisector);
  stitches(mesh, path.slice(2, -2).map((_, j) => at(j + 2, .66, thick + .3)), [0, -hand, 0]);
}

// Pale thread along a seam, a stitch every 7 mm.
function stitches(mesh, path, normal) {
  let run = 0;
  for (let i = 1; i < path.length; i++) {
    const a = path[i - 1], b = path[i], d = vSub(b, a), l = Math.hypot(...d), t = vScale(d, 1 / l), side = vScale(vNorm(vCross(t, normal)), .55);
    for (; run < l; run += 7) {
      const p = vAdd(a, vScale(t, run)), q = vAdd(p, vScale(t, 4.4));
      mesh.quad(...[vSub(p, side), vSub(q, side), vAdd(q, side), vAdd(p, side)].map(v => mesh.v(metres(vAdd(v, vScale(normal, .35))), normal, Z.WEBBING, 1)));
    }
    run -= l;
  }
}

// The shelf under the windscreen. It follows the canopy's own edge, so it meets the pillars all the way round.
const shelf = s => { const e = greenhouseEdge(s / 1000); return { half: e.w * 1000 - 30, edge: e.h * 1000 - 9, crown: 13 }; };
const shelfTop = (s, x) => { const { half, edge, crown } = shelf(s); return edge + crown * (1 - (x / half) ** 2); };
const LIP = -742;

function dash(mesh) {
  const S = [-1490, -1450, -1400, -1340, -1270, -1190, -1110, -1030, -960, -900, -850, -810, -780, -760, LIP];
  const section = (s, u0, u1, lift, drop, n = 24) => {
    const { half } = shelf(s), xs = Array.from({ length: n + 1 }, (_, i) => half * (u0 + (u1 - u0) * i / n));
    return [...xs.map(x => face(x, shelfTop(s, x) + lift, s)), ...xs.reverse().map(x => face(x, shelfTop(s, x) + lift - drop, s))];
  };
  loft(mesh, S.map(s => section(s, -1, 1, 0, 14)), Z.CARBON, .85);
  // Flocked panels either side of a bare spine keep the shelf's reflection out of the glass.
  for (const hand of [-1, 1]) {
    loft(mesh, S.slice(2).map((s, i, all) => section(Math.min(s, LIP - 14), hand * (.07 + (i ? 0 : .2)), hand * (.9 - (i ? 0 : .12)), i && i < all.length - 1 ? 2.2 : .4, 3, 16)), Z.FLOCK, .8);
    // Demister slots along the foot of the glass.
    for (let k = 0; k < 9; k++) {
      const x = hand * (56 + 27 * k), s = -1376 + 250 * (Math.abs(x) / 300) ** 2, a = hand * (8 + 3.6 * k) * Math.PI / 180;
      const slot = (u, v, d) => [s + u * Math.sin(a) + v * Math.cos(a), x + u * Math.cos(a) - v * Math.sin(a), shelfTop(s, x) + 1 + d];
      pad(mesh, slot, Z.METAL, 0, 0, 0, 23, 9, 6, 3, 1.2, .5, 2);
      pad(mesh, slot, Z.TRIM, 0, 0, 1.6, 18, 4.4, 4, 2, .8, .2, 2);
    }
  }
  // The rear lip, rolled under, and the woven beam behind it that carries the column.
  const across = Array.from({ length: 41 }, (_, i) => -1 + i / 20);
  loft(mesh, across.map(u => {
    const x = u * shelf(LIP).half;
    return rounded(LIP + 2, shelfTop(LIP, x) - 11, 25, 27, 9, 4).map(([s, h]) => face(x, h, s));
  }), Z.CARBON, .95);
  loft(mesh, across.map(u => {
    const x = u * (shelf(LIP).half - 8);
    return rounded(LIP - 34, 592 + 9 * u * u, 62, 78, 24, 5).map(([s, h]) => face(x, h, s));
  }), Z.CARBON, .75);

  // Column bracket: two machined cheeks off the beam and a clamp round the bearing.
  for (const x of [-34, 34]) plate(mesh, (u, v, d) => [LIP - 2 + u, -203 + x + d, 592 + v], Z.ALLOY,
    [[-30, -34], [6, -40], [52, -40], [62, -26], [60, -6], [34, 8], [10, 34], [-22, 36]], -3, 3, 1, .75);
  turned(mesh, (x, y, z) => [LIP + 24 + y * -.309 + z * .951, -203 + x, 576 + y * .951 + z * .309], Z.METAL, 0, 0, [[-22, 29], [-20, 33], [16, 33], [18, 30]], 28);

  // Equipment on the lip in front of the passenger: the logger, its connectors and loom, and a grab handle.
  const front = facing([LIP + 14, 262, 611], 0, 0);
  pad(mesh, front, Z.CARBON, 0, 0, 0, 232, 86, 12, 14, 3);
  for (const x of [-104, 104]) for (const y of [-32, 32]) screw(mesh, front, x, y, 6, 4);
  pad(mesh, front, Z.METAL, -42, 0, 15, 112, 62, 24, 6, 2.5);
  for (let i = 0; i < 7; i++) pad(mesh, front, Z.METAL, -84 + 14 * i, 0, 28, 4, 54, 6, 1.6, 1);
  for (const [x, y] of [[38, 16], [38, -16], [70, 16]]) {
    turned(mesh, front, Z.ALLOY, x, y, [[6, 11], [11, 11], [12, 9.5], [24, 9.5], [25, 8]], 20);
    tube(mesh, stations([[x, y, 24], [x + 6, y - 3, 44], [x + 22, y - 22, 52], [x + 30, y - 62, 40], [x + 20, y - 92, 6], [x - 40, y - 96, -30]], 5).map(p => front(...p)), 4.6, Z.TRIM);
  }
  for (const x of [330, 420]) pad(mesh, face, Z.METAL, x, 640, LIP + 26, 16, 20, 40, 5, 2);
  tube(mesh, Array.from({ length: 13 }, (_, i) => face(326 + 100 * i / 12, 640, LIP + 46 + 5 * Math.sin(Math.PI * i / 12))), 8.5, Z.TRIM, .9, 14);
}

function switchPanel(mesh) {
  // Beside the wheel, turned towards the driver: guarded toggles above, rotaries and the start button below.
  const at = facing([-690, 62, 596], 10, 9);
  pad(mesh, at, Z.CARBON, 0, 0, 0, 238, 112, 10, 15, 3, .95, 6);
  pad(mesh, at, Z.METAL, 0, 0, -20, 214, 90, 34, 10, 3);
  for (const x of [-110, 110]) for (const y of [-47, 47]) screw(mesh, at, x, y, 5, 3.2);
  ['IGN', 'ERS', 'FUEL', 'PIT', 'RAIN', 'FAN', 'DATA'].forEach((name, i) => {
    const x = -84 + 28 * i, on = i % 3 !== 2;
    turned(mesh, at, Z.ALLOY, x, 22, [[4, 6.6], [7, 6.6], [7.6, 5.8]], 6);
    turned(mesh, at, Z.METAL, x, 22, [[7, 4.4], [10.5, 4.2], [11.5, 3]], 16);
    const lean = (on ? 1 : -1) * .36, bat = (u, v, d) => at(x + u, 22 + v * Math.cos(lean) + d * Math.sin(lean), 9 + d * Math.cos(lean) - v * Math.sin(lean));
    turned(mesh, bat, Z.ALLOY, 0, 0, [[0, 1.9], [14, 2.7], [19, 3.1], [21, 2.4]], 14);
    for (const u of [-10.5, 10.5]) pad(mesh, at, Z.METAL, x + u, 22, 13, 1.8, 25, 19, .9, .6);
    turned(mesh, at, Z.METAL, x, 41, [[4.6, 3.2], [6.4, 3.2], [6.8, 2.7]], 12);
    turned(mesh, at, on ? Z.SWITCH_GREEN : Z.TRIM, x, 41, [[6.4, 2.1], [7.4, 1.9], [7.8, 1.2]], 12);
    legend(mesh, at, Z.MACHINED, name, x, 3.6, 5.2, 4.2);
  });
  [[-84, 'BIAS', .5], [-44, 'MAP', -.7], [-4, 'DIFF', 1.1]].forEach(([x, name, tilt]) => {
    turned(mesh, at, Z.METAL, x, -20, [[4, 14], [6, 14], [6.8, 13]], 28);
    const c = Math.cos(tilt), s = Math.sin(tilt), knob = (u, v, d) => at(x + c * u - s * v, -20 + s * u + c * v, d);
    turned(mesh, knob, Z.TRIM, 0, 0, [[6, 11.4], [18, 10.6], [20, 9.2]], 28);
    pad(mesh, knob, Z.TRIM, 0, 0, 22, 5, 19, 7, 2, 1);
    pad(mesh, knob, Z.MACHINED, 0, 5.4, 25.8, 1.2, 7, .5, .5, .13);
    legend(mesh, at, Z.MACHINED, name, x, -42, 5.2, 4.2);
  });
  turned(mesh, at, Z.ALLOY, 42, -20, [[4, 17], [8, 17], [9.5, 15.4]], 32);
  turned(mesh, at, Z.TOWSTRAP, 42, -20, [[8, 14], [13, 14], [14.4, 12.6]], 32);
  legend(mesh, at, Z.MACHINED, 'START', 42, -42, 5.2, 4.2);
  // The battery isolator: a red key across a black boss.
  turned(mesh, at, Z.METAL, 88, -20, [[4, 15], [11, 15], [12, 14]], 28);
  pad(mesh, (x, y, z) => at(88 + .8 * x - .6 * y, -20 + .6 * x + .8 * y, z), Z.TOWSTRAP, 0, 0, 16, 10, 34, 13, 4, 2);
  legend(mesh, at, Z.MACHINED, 'BATT', 88, -42, 5.2, 4.2);
}

function centre(mesh) {
  // Tunnel between the seats, and the box section climbing from its front end to the head surrounds.
  loft(mesh, stations([[-1010, 330], [-890, 338], [-730, 330], [-590, 318], [-467, 300], [-352, 284], [-170, 267], [115, 297]], 3).map(([s, h]) =>
    rounded(0, (h + 210) / 2, 46, h - 210, 17, 5).map(([x, y]) => face(x, y, s))), Z.CARBON, .75);
  loft(mesh, stations([[-742, 604, 74], [-756, 520, 78], [-762, 420, 86], [-764, 316, 100]], 4).map(([s, h, d]) =>
    rounded(0, s, 58, d, 16, 5).map(([x, y]) => face(x, h, y))), Z.CARBON, .75);
  const arm = stations([[-726, 392, 62, 74], [-664, 432, 60, 70], [-560, 499, 57, 66], [-450, 570, 56, 70], [-366, 624, 60, 84], [-306, 662, 66, 92]], 5);
  loft(mesh, arm.map(([s, h, w, d]) => {
    const t = .575;             // square to the climb
    return rounded(0, 0, w, d, 13, 5).map(([x, y]) => [s - y * Math.sin(t), x, h + y * Math.cos(t)]);
  }), Z.CARBON, .9);
  // The bracket at its foot.
  for (const x of [-34, 34]) {
    plate(mesh, (u, v, d) => [-726 + u, x + d, 392 + v], Z.ALLOY, [[-26, -40], [18, -44], [44, 0], [52, 34], [34, 48], [6, 34], [-26, 20]], -3, 3, 1, .85);
    const cheek = (u, v, d) => [-726 + u, x + Math.sign(x) * d, 392 + v];
    for (const [u, v] of [[-10, -26], [6, 2], [34, 30]]) screw(mesh, cheek, u, v, 3, 5);
  }
}

function footwell(mesh) {
  const pedals = [];
  pad(mesh, top, Z.METAL, -167, -1060, 239, 244, 281, 24, 12, 4);
  for (const x of [-207, -123]) {
    const first = mesh.vertexCount;
    const pedal = (u, v, d) => [-1145 - .35 * v + .937 * d, x + u, 345 + .937 * v + .35 * d];
    pad(mesh, pedal, Z.METAL, 0, -22, -8, 24, 177, 18, 11, 4);
    pad(mesh, pedal, Z.ALLOY, 0, 14, 5, x < -170 ? 68 : 46, 114, 9, 12, 3);
    for (const y of [-26, -6, 14, 34, 54]) pad(mesh, pedal, Z.TRIM, 0, y, 10, 37, 5, 2.4, 2, .7, .6, 2);
    // Only the tread and arm rotate. The clevis and steel pin stay put.
    pedals.push({ first, count: mesh.vertexCount - first, pivot: [x * .001, .266, -1.113], travel: (x < -170 ? -4 : -9) * Math.PI / 180 });
  }
  for (const x of [-207, -123]) {
    pad(mesh, top, Z.TRIM, x, -1113, 256, 57, 62, 17, 8, 3);
    turned(mesh, (u, v, d) => [-1113 + u, x + d, 266 + v], Z.ALLOY, 0, 0,
      [[-24, 7], [-23, 9], [23, 9], [24, 7]], 16);
  }
  // The passenger's braced footrest.
  const rest = (x, y, z) => [-1040 + STAGGER - .52 * y + .854 * z, x + 178, 327 + .854 * y + .52 * z];
  pad(mesh, rest, Z.CARBON, 0, 0, 0, 226, 246, 12, 16, 4, .9);
  for (let i = 0; i < 6; i++) pad(mesh, rest, Z.TRIM, 0, -84 + 34 * i, 7, 176, 10, 3, 3, 1.2, .85, 2);
  for (const x of [-98, 98]) for (const y of [-108, 108]) screw(mesh, rest, x, y, 6, 4.5);
  return pedals;
}

// Fittings on the inside of the roof. `under` maps [aft, right, drop] onto the lining, which lies 20 mm inside the skin.
function overhead(mesh) {
  const under = (s, w, drop) => {
    const { p, n } = ghEvalAtSW(s / 1000, w / 1000), k = .0205 + drop / 1000, side = Math.sign(w) || 1;
    return [p[0] - n[0] * k, side * (p[1] - n[1] * k) , p[2] - n[2] * k].map(v => v * 1000);
  };
  const flat = (s, w) => (x, y, z) => under(s + y, w + x, z);
  // Bracket across the middle of the roof, its cable, and the fire pull at the driver's end.
  loft(mesh, Array.from({ length: 25 }, (_, i) => -132 + 11 * i).map(w =>
    rounded(0, 5, 34, 7, 2.6, 2).map(([y, z]) => under(-372 + y, w, z))), Z.METAL, .9);
  for (const w of [-112, -40, 40, 112]) screw(mesh, flat(-372, w), 0, 0, 8.5, 7);
  tube(mesh, Array.from({ length: 41 }, (_, i) => i / 40).map(t =>
    under(-372 - 24 + 30 * Math.sin(t * 5), -128 + 256 * t, 11 + 2 * Math.sin(t * 9))), 3.2, Z.TRIM);
  tube(mesh, Array.from({ length: 33 }, (_, i) => i / 32).map(t => under(-396 - 112 * t, 128 - 40 * t + 6 * Math.sin(t * 6), 5)), 3.2, Z.TRIM);
  const pull = flat(-372, -138);
  pad(mesh, pull, Z.METAL, 0, 0, 10, 30, 42, 18, 8, 3);
  pad(mesh, pull, Z.TOWSTRAP, 0, 8, 31, 40, 14, 26, 4, 2);
  legend(mesh, (x, y, z) => { const f = pull(0, 8, 31); return [f[0] + 7.2 + z, f[1] + x, f[2] + y]; }, Z.MACHINED, 'FIRE', 0, 0, .3, 7, .17);
  for (const w of [-84, 88]) {
    turned(mesh, flat(-508, w), Z.METAL, 0, 0, [[-1, 24], [5, 24], [7, 21]], 28);
    turned(mesh, flat(-508, w), Z.ALLOY, 0, 0, [[6, 10], [16, 10], [17, 8.6]], 24);
  }
}

function addCockpit(mesh) {
  tub(mesh);
  dash(mesh);
  switchPanel(mesh);
  centre(mesh);
  overhead(mesh);
  const pedals = footwell(mesh);
  const belt = addSeat(mesh, -203);
  addSeat(mesh, 203, STAGGER);
  addCentreRestraint(mesh);
  return { ...addSteering(mesh), driverRig: { pedals, belt } };
}

export { addCockpit };
