// What stands between the two seats of the running car: a padded spine with a slotted rail, and clamped to it the rest that
// separates the two heads. Measured in photographs of July 2026, taken through the driver's door and over the passenger's
// sill. All of it stands 55 mm right of the car's middle, which leaves the driver more room than the passenger. Car frame
// [s aft, w right, h up] in millimetres.
import { ZONE as Z } from '../../carslot.js';
import { bar, filleted, pad, plate, recess, screw, turned } from './cabinForms.js';
import { sideCushion } from './seats.js';

const SPINE = 55;

// Places on the rail along the spine's rear edge: [right, up the rail, out of its face], from the upper bolt of the clamp.
const LEAN = 24.6 * Math.PI / 180;
const onRail = (x, y, z) => [-738 - Math.sin(LEAN) * y + Math.cos(LEAN) * z, SPINE + x, 508 + Math.cos(LEAN) * y + Math.sin(LEAN) * z];

function centre(mesh) {
  addSpine(mesh);
  addRail(mesh);
}

// A wall from the front bulkhead to the seats with a woven flat on top. It is flocked: lacquer would mirror the sky down in the
// footwell. The two thick cushions on it stand proud of the rail and the flat; the driver's is cut away over his heels.
function addSpine(mesh) {
  const box = [[-1332, 430], [-1180, 480], [-1060, 505], [-1010, 513], [-960, 516], [-747, 516], [-627, 254], [-627, 212], [-1332, 212]];
  bar(mesh, box, ([s, y]) => [s, SPINE - 19.5, y], ([s, y]) => [s, SPINE + 19.5, y], Z.FLOCK, .7);      // the rail's sides stand proud
  pad(mesh, (x, y, z) => [y, SPINE + x, z], Z.CARBON, 0, -784, 518, 38, 78, 5, 2, 1, .95, 2);
  const cushion = (hand, outline) => plate(mesh, (s, y, z) => [s, SPINE + hand * (22 + z), y], Z.SUEDE, filleted(outline, .3), 0, 19, 11, .9, true);
  cushion(-1, [[-1010, 412, 14], [-925, 400, 40], [-812, 364, 50], [-782, 344, 36], [-694, 214, 14], [-600, 214, 14], [-618, 266, 40], [-741, 535, 26], [-1010, 531, 16]]);
  cushion(1, [[-905, 384, 14], [-672, 384, 14], [-741, 535, 26], [-905, 533, 16]]);
}

// The slotted rail, the foot it stands on, and what is bolted to it.
function addRail(mesh) {
  const slot = [[-20, -40], [-20, -1.5], [-18.5, 0], [-6, 0], [-5, -2.6], [5, -2.6], [6, 0], [18.5, 0], [20, -1.5], [20, -40]];
  bar(mesh, slot, ([x, z]) => onRail(x, -258, z), ([x, z]) => onRail(x, 11, z), Z.MACHINED, .9);
  pad(mesh, onRail, Z.METAL, 0, -264, -6, 46, 30, 44, 5, 2);
  screw(mesh, onRail, -4, -264, 16, 5);
  // Two angles clamp the rest's arm between them, square to the rail: [bolt, side the arm lies on].
  for (const [bolt, way] of [[0, -1], [-100, 1]]) {
    const inner = bolt + way * 19, outer = bolt - way * 13;
    plate(mesh, onRail, Z.MACHINED, filleted([[-15, inner, 1], [15, inner, 1], [15, outer, 7], [-15, outer, 7]]), 0, 4, 1, .95);
    pad(mesh, (x, y, z) => onRail(x, inner - way * (1.5 + z), y), Z.MACHINED, 0, 13, 0, 30, 26, 4, 6, 1, .95, 3, true);
    screw(mesh, onRail, 0, bolt, 4, 5.5);
  }
  // A ribbed alloy block on the passenger's side of the rail.
  const ribs = Array.from({ length: 13 }, (_, i) => -174 - 6 * i).flatMap(y => [[y - .6, 0], [y - 3, 0], [y - 3.6, -3], [y - 5.4, -3]]);
  bar(mesh, [[-172, -30], [-172, -3], ...ribs, [-252, -3], [-252, -30]], ([y, z]) => onRail(24, y, z), ([y, z]) => onRail(62, y, z), Z.MACHINED, .9);
  for (const y of [-211, -223]) turned(mesh, onRail, Z.TRIM, 43, y, [[-1, 3.4], [.3, 3.4]], 6);
  pad(mesh, onRail, Z.ALLOY, 26, -162, -8, 18, 18, 22, 4, 1.5);
  screw(mesh, onRail, 26, -158, 3, 4);
}

// The rest: one thick carbon plate on edge, level ahead of the helmets and higher beside them, with a cushion on either face.
// Its lower front runs down into a thinner arm, held by the clamp on the rail; the corner between them is rounded.
// The passenger's cushion hangs 26 mm lower and stands 220 mm further aft.
function addCentreRest(mesh) {
  const near = 45, thick = 21, board = (s, y, z) => [s, near + z, y];
  plate(mesh, board, Z.CARBON, filleted([[-633, 616, 5], [-89, 616, 4], [-89, 725, 5], [-116, 788, 8], [-238, 788, 16], [-337, 697, 36], [-629, 697, 6]]), 0, thick, 2.4, .95, true);
  for (const [s, y] of [[-224, 761], [-176, 684], [-591, 662]]) recess(mesh, board, s, y, thick, 7.5);
  const beside = (y, z) => { const [s, , h] = onRail(0, y, z); return [s, h]; };
  const arm = [beside(-81, 1), beside(-19, 1), beside(-19, 184), [-555, 573], [-550, 581], [-549, 590], [-552, 600], [-558, 609], [-568, 617], [-572, 632], [-320, 632], beside(-81, 430)];
  plate(mesh, (s, y, z) => [s, SPINE + z, y], Z.CARBON, arm, -7, 7, 1.6, .9, true);
  // Behind it a plain panel closes the gap to the bulkhead.
  pad(mesh, board, Z.CARBON, -12, 690, 10, 216, 166, 14, 8, 2, .7, 2, true);
  sideCushion(mesh, (x, out, h) => [x - 628, near - out, 697 + h], 638, { ridge: 553 });
  sideCushion(mesh, (x, out, h) => [x - 408, near + thick + out, 671 + h], 502, { joint: true });
}

export { SPINE, centre, addCentreRest };
