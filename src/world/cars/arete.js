// The Arête GT3, the house car of Alpenglow Works: a mid-engined V8 for the GT3 class, drawn and shaped in its own wind tunnel for
// this game (docs/ARETE.md). Its meshes, moving parts, dimensions and viewpoints, as a CarModel (carslot.js).
import { CarMesh, vAdd } from './rb17/cad.js';
import { AERO, STANCE, addDiffuser, addDivePlanes, addFloor, addWing } from './arete/aero.js';
import { addBody, bodyHeight, skinWidth } from './arete/body.js';
import { addCabin } from './arete/cabin.js';
import { MIRROR, addFittings } from './arete/fittings.js';
import { PKG } from './arete/form.js';
import { PART } from './arete/parts.js';
import { EXHAUST_TIP, RAIN_LAMP, addRear, lampFace } from './arete/rear.js';
import { STATION } from './arete/seat.js';
import { HEADLAMP, addShell } from './arete/shell.js';
import { addBrakes, addWheelHouses, buildWheel } from './arete/wheels.js';
import { partPanes } from './glass.js';

const ARETE_META = {
  id: 'alpenglow_arete_gt3',
  name: 'Alpenglow Arête GT3',
  shortName: 'Arête GT3',
  class: 'gt3',
  primary: '#d8d3c8',
  accent: '#d2452a',
  pattern: 0,
  livery: { regions: true, colors: [[.045, .05, .06], [.87, .86, .83], [.055, .075, .15], [.95, .27, .13]] },
  dims: {
    useForPhysics: true, wheelbase: PKG.wheelbase, trackF: 2 * PKG.halfTrackF, trackR: 2 * PKG.halfTrackR, wheelRadius: PKG.tyreF.radius, wheelRadiusR: PKG.tyreR.radius,
    length: AERO.wing.s + AERO.wing.chord - AERO.splitter.front, width: 2.22, bodyworkWidth: 2.05, height: AERO.wing.h + .120,
  },
};

// The body is drawn level and stands on its wheels a little nose down, by STANCE at the two axles.
const settle = s => STANCE[0] + (STANCE[1] - STANCE[0]) * (s - PKG.sFront) / PKG.wheelbase;
const lowered = ([x, y, z]) => [x, y + settle(z), z];
function stand(mesh) {
  const { p, part } = mesh;
  for (let v = 0; v < part.length; v++) if (part[v] < PART.UPRIGHT_FL || part[v] > PART.UPRIGHT_RR) p[3 * v + 1] += settle(p[3 * v + 2]);
}

// ---- Moving parts (positions in the model frame [w, h, s]) -----------------------------------------------------------------------

const upright = (corner, side, front) => {
  const channel = 'comp' + corner, part = PART['UPRIGHT_' + corner], hub = [side * (front ? PKG.halfTrackF : PKG.halfTrackR), (front ? PKG.tyreF : PKG.tyreR).radius, front ? PKG.sFront : PKG.sRear];
  return [...(front ? [{ part, channel: 'steer', pivot: hub, axis: [0, 1, 0], angle: [0, -1] }] : []), { part, channel, offset: [0, 1, 0] }];
};
const articulations = steering => [
  { part: PART.STEER_WHEEL, channel: 'steer', pivot: lowered(steering.hub), axis: steering.column, angle: [0, 8.5] },
  ...upright('FL', -1, true), ...upright('FR', 1, true), ...upright('RL', -1, false), ...upright('RR', 1, false),
];

// ---- The car ---------------------------------------------------------------------------------------------------------------------

const mirror = side => ({ box: [[side * MIRROR.w - .15, MIRROR.h - .09, MIRROR.s - .10], [side * MIRROR.w + .15, MIRROR.h + .09, MIRROR.s + .10]], radius: 1.4, aim: [side * 3.0, .55, 14] });
// A point on the right and its mirror image, left first.
const pair = ([s, w, h]) => [[-w, h, s], [w, h, s]].map(lowered);

function buildAreteCar() {
  const body = new CarMesh();
  addBody(body); addShell(body, body); addRear(body);
  addFloor(body); addDiffuser(body); addDivePlanes(body); addWing(body);
  addWheelHouses(body, skinWidth, bodyHeight); addBrakes(body);
  const { steering, display, shiftLights, driverRig } = addCabin(body);
  addFittings(body);
  stand(body);

  return {
    ...ARETE_META,
    ...partPanes(body.build()),
    wheel: buildWheel(false),
    wheelRear: buildWheel(true),
    interiorCut: true,
    lampsModelled: true,
    mirrorOptics: [mirror(-1), mirror(1)],
    wiper: null,
    articulations: articulations(steering),
    // The driver sits as in the RB17, moved by `station`.
    driverRig: { belt: driverRig.belt, pedals: driverRig.pedals.map(q => ({ ...q, pivot: lowered(q.pivot) })), station: vAdd([STATION[1] * .001, STATION[2] * .001, STATION[0] * .001], [0, settle(-.5), 0]) },
    anchors: {
      headlights: pair(HEADLAMP),
      taillights: pair([lampFace(.812, .832) + .01, .812, .832]),
      rainLight: lowered([0, RAIN_LAMP[2], RAIN_LAMP[0] + .01]),
      exhausts: pair(EXHAUST_TIP),
      chase: [0, .72, 0],
      bonnet: [0, .95, -1.02],
      nose: [0, .42, -2.36],
      tcam: [0, 1.36, .05],
      tcamPitch: -.12,
      driverEye: lowered([-.36, .892, -.166]),
      cockpitPitch: -.07,
      cockpitFov: 74,
      wheelDisplay: { ...display, centre: lowered(display.centre) },
      shiftLights,
      shiftLamps: 15,
    },
  };
}

export { ARETE_META, buildAreteCar };
