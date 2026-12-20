// Two-seat cockpit of the running RB17. Source photographs and the limits
// of what can be seen in them are listed in tools/rb17/reference-2026.json.
import { ZONE as Z } from '../../carslot.js';
import { greenhouseEdge } from './package.js';
import { loft, rounded, pad, stations, turned } from './cabinForms.js';
import { addSteering } from './controls.js';
import { addSeat } from './seats.js';

const face = (x, y, z) => [z, x, y];
const top = (x, y, z) => [y, x, z];
const front = (x, y, z) => [-z, x, y];

function cell(mesh) {
  mesh.label('Cockpit well');
  // The sill follows the canopy line. Its inboard radius widens as it
  // clears the footwell and meets the top flange of the tub.
  const rail = stations([
    [-1350, 244, 240], [-1230, 288, 231], [-1080, 341, 218], [-830, 407, 210],
    [-635, 432, 210], [-400, 441, 210], [-90, 443, 210], [148, 423, 213],
  ], 4);
  loft(mesh, rail.map(([s, w, h]) => rounded(0, h - 10, 2 * w, 22, 8).map(([x, y]) => face(x, y, s))), Z.CARBON, .48);
  for (const hand of [-1, 1]) {
    loft(mesh, rail.map(([s, w, h]) => {
      const edge = greenhouseEdge(s / 1000), belt = edge.h * 1000 - 30, width = edge.w * 1000 - 67;
      return rounded(0, (h + belt) / 2, 41, belt - h + 17, 18).map(([x, y]) =>
        face(hand * (x + w - 11 + (width - w) * ((y - h) / (belt - h)) ** 2), y, s));
    }), Z.CARBON, .61);
    loft(mesh, rail.slice(7).map(([s]) => {
      const edge = greenhouseEdge(s / 1000);
      return rounded(edge.w * 1000 - 81, edge.h * 1000 - 27, 50, 23, 11).map(([x, y]) => face(hand * x, y, s));
    }), Z.TRIM);
    const wall = (x, y, z) => [x, hand * (430 - z), y];
    pad(mesh, wall, Z.SUEDE, -373, 530, 9, 366, 90, 48, 42, 17, .75, 6);
    for (const x of [-474, -256]) {
      turned(mesh, wall, Z.METAL, x, 530, [[32, 8], [34, 8], [35, 7]], 16);
      turned(mesh, wall, Z.TRIM, x, 530, [[34, 4], [35.3, 4]], 6);
    }
  }
  mesh.label('Bulkheads');
  loft(mesh, stations([[195, 419], [455, 441], [667, 462], [717, 460],
    [801, 425], [868, 375], [897, 315], [908, 249], [912, 135]], 3).map(([h, half]) =>
    rounded(0, 93 + (865 - h) * .06, 2 * half, 64, 21).map(([x, s]) => face(x, h, s))), Z.CARBON, .62);
  pad(mesh, face, Z.TRIM, 0, 448, -1330, 466, 406, 44, 64, 13, .53);
  // Narrow central reinforcement between the seat shells.
  loft(mesh, stations([[-890, 425], [-730, 403], [-590, 363], [-467, 306], [-352, 284], [-170, 267], [115, 297]]).map(([s, h]) =>
    rounded(0, (h + 210) / 2, 25, h - 210, 10).map(([x, y]) => face(x, y, s))), Z.CARBON);
}

function scuttle(mesh) {
  mesh.label('Dashboard and coaming');
  const hood = stations([
    [-1280, 252, 615, 34], [-1186, 306, 626, 58], [-1010, 367, 645, 83],
    [-866, 404, 665, 94], [-776, 419, 679, 104], [-741, 425, 680, 107],
    [-723, 424, 673, 99], [-713, 419, 655, 71],
  ], 4);
  loft(mesh, hood.map(([s, w, y, h]) =>
    rounded(0, y - h / 2, 2 * w, h, h * .36, 6).map(([x, z]) => face(x, z, s))), Z.TRIM, .67);
  // Instrument rail and the small camera on the scuttle seen at Goodwood.
  pad(mesh, face, Z.CARBON, 0, 600, -712, 839, 84, 29, 34, 10);
  pad(mesh, face, Z.METAL, -203, 583, -711, 118, 102, 42, 29, 9);
  const mount = (x, y, z) => [y - 786, x - 31, z + 673];
  pad(mesh, mount, Z.METAL, 0, 0, 7, 72, 60, 11, 12, 3);
  turned(mesh, mount, Z.TRIM, 0, 0, [[12, 17], [18, 17], [21, 10], [32, 10]], 20);
  pad(mesh, mount, Z.METAL, 0, 0, 32, 65, 32, 10, 5, 2);
  turned(mesh, (x, y, z) => [-785 + x, -31 + z, 699 + y], Z.ALLOY, 0, 0,
    [[-17, 6.5], [-12, 6.5], [-11, 5], [11, 5], [12, 6.5], [17, 6.5]], 16);
  pad(mesh, face, Z.METAL, -31, 734, -783, 90, 53, 44, 9, 5);
  pad(mesh, face, Z.TRIM, -31, 734, -760, 80, 44, 4, 6, 1.5);
  turned(mesh, front, Z.TRIM, -47, 734, [[804, 19], [812, 19], [815, 17]], 24);
  turned(mesh, front, Z.METAL, -47, 734, [[814, 13], [817, 12]], 24);
  for (const x of [-370, -84, 73, 325, 368]) {
    turned(mesh, face, Z.ALLOY, x, 604, [[-700, 5], [-696, 4]], 16);
    turned(mesh, face, Z.TRIM, x, 604, [[-697, 2.5], [-695.8, 2.5]], 6);
  }
}

function footwell(mesh) {
  mesh.label('Footwell');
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
  const rest = (x, y, z) => [-1140 - .52 * y + .854 * z, x + 160, 321 + .854 * y + .52 * z];
  pad(mesh, rest, Z.METAL, 0, 0, 0, 212, 233, 14, 16, 4);
  return pedals;
}

function addCockpit(mesh) {
  cell(mesh);
  scuttle(mesh);
  const pedals = footwell(mesh);
  const belt = addSeat(mesh, -203);
  addSeat(mesh, 203);
  return { ...addSteering(mesh), driverRig: { pedals, belt } };
}

export { addCockpit };
