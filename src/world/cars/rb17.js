// The Red Bull RB17, built from code after the silver studio car of July 2026: its meshes, moving parts, dimensions and
// viewpoints, as a CarModel (carslot.js). Dimensions and shared curves are in rb17/package.js.
import { lightBar } from './rb17/wingMounts.js';
import { addSkins } from './rb17/body.js';
import { CarMesh } from './rb17/cad.js';
import { addCockpit } from './rb17/cockpit.js';
import { doorHinge } from './rb17/doors.js';
import { addForebody } from './rb17/forebody.js';
import { MIRROR_RADIUS, addGreenhouse, ghEvalAtSW } from './rb17/greenhouse.js';
import { HEADLAMP } from './rb17/lamps.js';
import { addLiners } from './rb17/liners.js';
import { PKG, SUSP_PTS } from './rb17/package.js';
import { RAIN_LENS, addRear } from './rb17/rear.js';
import { addSidepods } from './rb17/sidepod.js';
import { addSuspension } from './rb17/suspension.js';
import { REAR_WING_PIVOT } from './rb17/tailWing.js';
import { addWheelhouseAndBrakes, buildWheelMesh } from './rb17/wheels.js';
import { makeWiper } from './rb17/wiper.js';

const RB17_META = {
  id: 'redbull_rb17',
  name: 'Red Bull RB17',
  shortName: 'RB17',
  class: 'track',
  primary: '#c4cad4',
  accent: '#0c1c3d',
  pattern: 5,
};

// ---- Moving parts (carslot.js explains the entries; positions in the model frame [w, h, s]) ---------------------------------

const P = PKG.PART;

const flap = (part, channel, pivot, angle) => ({ part, channel, pivot, axis: [1, 0, 0], angle });
const FLAPS = [
  flap(P.REAR_FLAP, 'rearWing', REAR_WING_PIVOT, [0.16, 0]),
  flap(P.REAR_FLAP, 'airBrake', REAR_WING_PIVOT, [0, -0.52]),
  flap(P.FRONT_FLAP, 'frontFlap', [0, 0.145, -2.24], [0.14, 0]), // modelled at maximum attack; trimmed, its trailing edge comes down
];

// The links of one corner: name of the part, where along w its shear begins and where it ends. It begins outside both inner eyes, so that
// they stay in their sockets, and ends short of the ball joint, so that the whole tip follows the upright.
const FRONT_LINKS = [
  ['SUSP', 0.230, SUSP_PTS.front.upperOut], ['LOWER', 0.200, SUSP_PTS.front.lowerOut],
  ['TRACK_ROD', 0.205, SUSP_PTS.front.trackRodOut], ['PUSH_ROD', 0.235, SUSP_PTS.front.pushOut],
];
const REAR_LINKS = [
  ['SUSP', 0.315, SUSP_PTS.rear.upperOut[1]], ['LOWER', 0.241, SUSP_PTS.rear.lowerOut[1]], ['PUSH_ROD', 0.268, SUSP_PTS.rear.pushOut[1]],
  ['TOE', 0.213, SUSP_PTS.rear.toeLinkOut[1]], ['SHAFT', 0.222, 0.752],
];
const FRONT_TIP = 0.040, REAR_TIP = 0.015;
const RISE = [0, 1, 0];

// Upright and links rise with the wheel. In front they also steer about the hub, each link by its own lever arm.
function frontCorner(side) {
  const corner = side < 0 ? 'FL' : 'FR', channel = 'comp' + corner, upright = P['UPRIGHT_' + corner];
  const hub = [side * PKG.halfTrackF, PKG.tyreF.loadedH, PKG.sFront];
  return [
    { part: upright, channel, offset: RISE },
    { part: upright, channel: 'steer', pivot: hub, axis: [0, 1, 0], angle: [0, -1] },
    ...FRONT_LINKS.flatMap(([name, root, [s, w]]) => {
      const link = { part: P[`${name}_${corner}`], from: [side * root, 0, 0], to: [side * (w - FRONT_TIP), 0, 0] };
      const x = side * w - hub[0], z = s - hub[2];
      return [
        { ...link, channel, offset: RISE },
        // The turn of the joint about the hub by -steer, to the second order.
        { ...link, channel: 'steer', offset: [-z, 0, x] },
        { ...link, channel: 'steer', power: 2, offset: [-x / 2, 0, -z / 2] },
      ];
    }),
  ];
}

function rearCorner(side) {
  const corner = side < 0 ? 'RL' : 'RR', channel = 'comp' + corner;
  return [
    { part: P['UPRIGHT_' + corner], channel, offset: RISE },
    ...REAR_LINKS.map(([name, root, w]) => ({
      part: P[`${name}_${corner}`], channel, offset: RISE, from: [side * root, 0, 0], to: [side * (w - REAR_TIP), 0, 0],
    })),
  ];
}

function articulations(steering) {
  return [
    doorHinge(-1), doorHinge(1), ...FLAPS,
    ...(steering ? [{ part: P.STEER_WHEEL, channel: 'steer', pivot: steering.hub, axis: steering.column, angle: [0, 8.5] }] : []),
    ...[-1, 1].flatMap(side => [...frontCorner(side), ...rearCorner(side)]),
  ];
}

// ---- The car --------------------------------------------------------------------------------------------------------------

const DIMS = {
  useForPhysics: true,
  wheelbase: PKG.wheelbase,
  trackF: PKG.trackF,
  trackR: PKG.trackR,
  // The simulation adds the deflection of the tyre at rest to these.
  wheelRadius: PKG.tyreF.loadedH,
  wheelRadiusR: PKG.tyreR.loadedH,
  camberF: PKG.tyreF.camber,
  camberR: PKG.tyreR.camber,
  tyreContact: true,
  length: PKG.length,
  width: PKG.width,
  height: PKG.height,
  bodyworkWidth: PKG.bodyworkWidth,
};

// The glass of each mirror is found in the mesh by the box round it. It is set for the driver's eye, on a car alongside the slipstream
// a little below the horizon.
const mirror = side => ({
  box: [[side * 0.964 - 0.13, 0.725, -0.91], [side * 0.964 + 0.13, 0.865, -0.78]],
  radius: MIRROR_RADIUS, aim: [side * 2.55, 0.38, 14],
});

// A point on the right and its mirror image, left first.
const pair = ([s, w, h]) => [[-w, h, s], [w, h, s]];

// `sections` builds only the parts of the car that are named: tests and tools use it.
function buildRB17Car({ sections } = {}) {
  const wanted = section => !sections || sections.includes(section);
  const body = new CarMesh(), lenses = new CarMesh(), glazing = new CarMesh();
  if (wanted('body')) { addSkins(body); addLiners(body); }
  if (wanted('forebody')) addForebody(body, lenses);
  if (wanted('greenhouse')) addGreenhouse(body, glazing);
  if (wanted('wheels')) addWheelhouseAndBrakes(body);
  if (wanted('suspension')) addSuspension(body);
  const cockpit = wanted('cockpit') ? addCockpit(body) : null;
  if (wanted('sidepod')) addSidepods(body);
  if (wanted('rear')) addRear(body);
  const wheel = isRear => (wanted('wheels') ? buildWheelMesh(isRear) : new CarMesh().build());

  return {
    ...RB17_META,
    body: body.build(),
    lampCovers: lenses.build(),
    glazing: glazing.build(),
    wheel: wheel(false),
    wheelRear: wheel(true),
    dims: { ...DIMS },
    interiorCut: true,
    mirrorOptics: [mirror(-1), mirror(1)],
    wiper: wanted('greenhouse') ? makeWiper(ghEvalAtSW) : null,
    articulations: articulations(cockpit),
    driverRig: cockpit?.driverRig,
    anchors: {
      headlights: pair(HEADLAMP),
      taillights: pair(lightBar(0.850)),
      rainLight: [0, RAIN_LENS.h, RAIN_LENS.s],
      exhausts: [[0, 0.71, 1.66]],
      chase: [0, 0.68, 0],
      bonnet: [0, 0.86, -1.25],
      tcam: [0, 1.15, 0.12],
      tcamPitch: -0.10,
      driverEye: [-0.203, 0.812, -0.266],
      cockpitPitch: -0.154,
      cockpitFov: 72,
      ...(cockpit && { wheelDisplay: cockpit.display, shiftLights: cockpit.shiftLights }),
    },
  };
}

export { RB17_META, buildRB17Car };
