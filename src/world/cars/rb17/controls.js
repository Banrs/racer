// The July running car has a flat display and coloured control collars.
// The obscured half of the wheel follows the exposed bank. The paddle
// linkage, release and switch functions are interpreted.
import { ZONE as Z } from '../../carslot.js';
import { PKG } from './package.js';
import { TAU } from './cad.js';
import { loft, pad, turned, rounded, stations, metres } from './cabinForms.js';

const angle = 18 * Math.PI / 180;
const cs = Math.cos(angle), sn = Math.sin(angle);
const hub = [-579, -203, 634];
const wheel = (x, y, z) => [hub[0] - y * sn + z * cs, hub[1] + x, hub[2] + y * cs + z * sn];
const model = ([s, w, h]) => [w, h, s];

function grip(mesh, hand) {
  // Each grip runs continuously through both bridges. The end stations
  // enter the plate and leave an open finger slot behind the thumbs.
  const path = stations([
    [73, 65, -3, 11, 11], [94, 72, -2, 14, 15], [117, 76, 2, 16, 18],
    [136, 64, 4, 17, 19], [144, 46, 5, 17, 21], [142.8, 27, 5, 17, 22], [141, 12, 7, 18, 22],
    [140, -5, 6, 15, 19], [138, -24, 5, 17, 20], [133, -50, 3, 17, 19],
    [120, -65, 0, 16, 16], [100, -68, -1, 13, 14], [67, -61, -2, 11, 10],
  ], 4);
  loft(mesh, path.map(([x, y, z, r, depth], j) => {
    const a = path[Math.max(0, j - 1)], b = path[Math.min(j + 1, path.length - 1)];
    const t = Math.atan2(b[1] - a[1], b[0] - a[0]);
    return Array.from({ length: 20 }, (_, i) => {
      const phi = i * TAU / 20, q = r * Math.cos(phi);
      return wheel(hand * (x - q * Math.sin(t)), y + q * Math.cos(t), z + depth * Math.sin(phi));
    });
  }), Z.TRIM, .9);

  // Two spring paddles sit forward of the grip, in reach of the fingers.
  const paddle = stations([[38, 3, -36, 31], [65, 7, -40, 43], [94, 14, -43, 76],
    [117, 17, -44, 86], [124, 19, -43, 78]]);
  loft(mesh, paddle.map(([x, y, z, height]) =>
    rounded(y, z, height, 4.5, 2, 3).map(([h, d]) => wheel(x * hand, h, d))), Z.CARBON);
  pad(mesh, wheel, Z.METAL, hand * 46, 3, -26, 28, 29, 23, 6, 2);
}

// Millimetres from the wheel hub. Also used to place the printed scale
// around each dial, which turns with the wheel face.
const dialCentres = [[75, 31], [82, 3], [81, -25], [72, -53]];
function switchBank(mesh, hand) {
  const colours = [Z.SWITCH_YELLOW, Z.SWITCH_GREEN, Z.SWITCH_CYAN, Z.SWITCH_RED];
  for (let i = 0; i < 4; i++) {
    const x = hand * dialCentres[i][0], y = dialCentres[i][1];
    turned(mesh, wheel, Z.METAL, x, y, [[9, 11.8], [11.6, 11.8], [12.4, 11]], 24);
    turned(mesh, wheel, colours[i], x, y, [[12, 10.5], [12.9, 10.5], [13.5, 9.9]], 28);
    turned(mesh, wheel, Z.TRIM, x, y, [[13, 8.8], [14.2, 8.8], [15, 7.8]], 24);
    const tilt = hand * [.43, -.31, .1, -.66][i];
    const key = (u, v, d) => wheel(x + Math.cos(tilt) * u - Math.sin(tilt) * v,
      y + Math.sin(tilt) * u + Math.cos(tilt) * v, d);
    pad(mesh, key, Z.METAL, 0, 0, 18.4, 8.6, 15.6, 8, 3.6, 1.25);
    pad(mesh, key, Z.MACHINED, 0, 3.8, 22.4, 1.3, 4.2, .5, .5, .13, .95, 2);
  }
  for (const [x, y] of [[11, 51], [30, 52], [48, 53], [65, 57], [79, 65]]) {
    turned(mesh, wheel, Z.METAL, hand * x, y, [[9.4, 7.3], [11.1, 7.3], [12.1, 6.5]], 16);
    turned(mesh, wheel, Z.SWITCH_BLUE, hand * x, y, [[12, 5.9], [13.2, 5.9], [13.8, 5.5]], 16);
    turned(mesh, wheel, Z.TRIM, hand * x, y, [[13.5, 4.35], [15.6, 4.35], [16.2, 3.7]], 16);
    pad(mesh, wheel, Z.MACHINED, hand * x, y, 16.2, 1.1, 4.1, .48, .44, .13, .92, 2);
  }
}

const halfW = 51, halfH = 43, centreY = -7, face = 14;
const lightSpan = 52;
function instruments(mesh) {
  pad(mesh, wheel, Z.METAL, 0, centreY, 11, 117, 98, 5, 9, 1.6);
  pad(mesh, wheel, Z.TRIM, 0, centreY, 13.4, 108, 91, 1, 3.8, .4);
  // The screen is flush with the bezel. Its four edges return to the
  // backing plate. Only the front face is sampled as a display.
  const rim = [[-halfW, -halfH], [halfW, -halfH], [halfW, halfH], [-halfW, halfH]];
  loft(mesh, [13.55, face].map(z => rim.map(([x, y]) => wheel(x, centreY + y, z))), Z.METAL, .89, false);
  const corner = (x, y) => mesh.v(metres(wheel(x * halfW, centreY + y * halfH, face)),
    [cs, 0, sn], Z.DISPLAY, 1, (1 + x) / 2, (1 - y) / 2);
  mesh.quad(corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1));
  // Use the same 15 cell centres as the live rev counter in cars.js.
  pad(mesh, wheel, Z.METAL, 0, 70, 10.8, 109, 8.4, 2.6, 4, 1);
  for (let i = 0; i < 15; i++) {
    const x = lightSpan * ((2 * i + 1) / 15 - 1);
    turned(mesh, wheel, Z.SHIFTLED, x, 70, [[11.9, 2.12], [12.9, 2.12], [13.45, 1.8]], 12);
  }
  for (const hand of [-1, 1]) {
    for (const y of [-47, 33]) {
      turned(mesh, wheel, Z.ALLOY, hand * 54, y, [[12.6, 1.9], [13.7, 1.65]], 12);
      turned(mesh, wheel, Z.TRIM, hand * 54, y, [[13.5, .92], [13.8, .92]], 6);
    }
    for (let i = 0; i < 3; i++) {
      const x = hand * (13 + 18 * i);
      turned(mesh, wheel, Z.METAL, x, -65, [[9, 7.1], [12, 7.1], [13, 6.2]], 16);
      turned(mesh, wheel, Z.TRIM, x, -65, [[12.5, 5.6], [16.5, 5.6], [17, 5.2]], 16);
      turned(mesh, wheel, Z.ALLOY, x, -65, [[16.8, 2.3], [17.2, 2.3]], 12);
    }
  }
}

function addSteering(mesh) {
  mesh.label('Steering column');
  turned(mesh, wheel, Z.METAL, 0, 0, [[-238, 24], [-190, 24], [-187, 18], [-78, 18], [-75, 23], [-65, 23]], 28);
  mesh.curPart = PKG.PART.STEER_WHEEL;
  mesh.label('Release and paddles');
  turned(mesh, wheel, Z.ALLOY, 0, 0, [[-65, 23], [-62, 29], [-51, 29], [-48, 24], [-30, 24], [-21, 38], [-12, 38]], 36);
  turned(mesh, wheel, Z.METAL, 0, 0, [[-61, 29], [-60, 30], [-54, 30], [-53, 29]], 36);

  mesh.label('Wheel body and grips');
  pad(mesh, wheel, Z.CARBON, 0, 0, -4, 202, 164, 28, 24, 4, .9, 8);
  for (const hand of [-1, 1]) grip(mesh, hand);
  mesh.label('Backlit switch banks');
  for (const hand of [-1, 1]) switchBank(mesh, hand);
  mesh.label('Instruments');
  instruments(mesh);
  mesh.curPart = PKG.PART.BODY;
  return {
    hub: model(metres(hub)), column: [0, -sn, -cs],
    display: {
      centre: model(metres(wheel(0, centreY, face))),
      dials: dialCentres.map(([x, y]) => [x, y - centreY]),
      right: [halfW * .001, 0, 0],
      up: [0, cs * halfH * .001, -sn * halfH * .001],
    },
    shiftLights: [(hub[1] - lightSpan) * .001, (hub[1] + lightSpan) * .001],
  };
}

export { addSteering };
