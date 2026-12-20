// Procedural Red Bull RB17, fitted to the silver final-design studio car on a 3.150 m model wheelbase.
// Trimmed bicubic control nets and analytic sections, generated in JavaScript.
import { CarMesh } from './rb17/cad.js';
import { doorHinge } from './rb17/doors.js';
import { PKG, SUSP_PTS } from './rb17/package.js';
import { buildFrontWheel, buildRearWheel, addWheelhouseAndBrakes } from './rb17/wheels.js';
import { addSkins } from './rb17/body.js';
import { addLiners } from './rb17/liners.js';
import { addForebody } from './rb17/forebody.js';
import { HEADLAMP } from './rb17/lamps.js';
import { makeWiper } from './rb17/wiper.js';
import { MIRROR_RADIUS, addGreenhouse, ghEvalAtSW } from './rb17/greenhouse.js';
import { addSuspension } from './rb17/suspension.js';
import { addCockpit } from './rb17/cockpit.js';
import { addSidepods } from './rb17/sidepod.js';
import { addRear, RAIN_LENS } from './rb17/rear.js';
import { REAR_WING_PIVOT, lightBar } from './rb17/tailWing.js';

const RB17_META = {
  id: 'redbull_rb17',
  name: 'Red Bull RB17',
  shortName: 'RB17',
  class: 'track',
  primary: '#c4cad4',
  accent: '#0c1c3d',
  pattern: 5,
};

// Build Alpenglow suspension slide/steer articulations from SUSP_PTS hardpoints
function buildArticulations(cockpitAnchors) {
  const P = PKG.PART;
  const arts = [
    doorHinge(-1), doorHinge(1),
    // Active rear wing trailing flap + airbrake (part 1)
    { part: P.REAR_FLAP, channel: 'rearWing', pivot: REAR_WING_PIVOT, axis: [1, 0, 0], angle: [0.16, 0] },
    { part: P.REAR_FLAP, channel: 'airBrake', pivot: REAR_WING_PIVOT, axis: [1, 0, 0], angle: [0, -0.52] },
    // Active front wing upper gull flap (part 3)
    { part: P.FRONT_FLAP, channel: 'frontFlap', pivot: [0, 0.145, -2.24], axis: [1, 0, 0], angle: [-0.14, 0] },
  ];
  if (cockpitAnchors) {
    arts.push({
      part: P.STEER_WHEEL, channel: 'steer',
      pivot: cockpitAnchors.hub, axis: cockpitAnchors.column, angle: [0, 8.5],
    });
  }
  // The fixed brakes rise and steer about the same hub as the spinning wheel.
  // Each front link has its own lever arm about that hub. Shear from the boot
  // to just inside the clevis, leaving the tip free to follow the ball joint.
  const front = SUSP_PTS.front;
  for (const side of [-1, 1]) {
    const left = side < 0, channel = left ? 'compFL' : 'compFR';
    const part = left ? P.UPRIGHT_FL : P.UPRIGHT_FR;
    const pivot = [side * PKG.halfTrackF, PKG.tyreF.loadedH, PKG.sFront];
    arts.push({ part, channel, offset: [0, 1, 0] });
    arts.push({ part, channel: 'steer', pivot, axis: [0, 1, 0], angle: [0, -1] });
    const links = [
      [left ? P.SUSP_FL : P.SUSP_FR, front.upperOut, .230],
      [left ? P.LOWER_FL : P.LOWER_FR, front.lowerOut, .200],
      [left ? P.TRACK_ROD_FL : P.TRACK_ROD_FR, front.trackRodOut, .205],
      [left ? P.PUSH_ROD_FL : P.PUSH_ROD_FR, front.pushOut, .235],
    ];
    for (const [id, [s, w], root] of links) {
      const link = { part: id, from: [side * root, 0, 0], to: [side * (w - .040), 0, 0] };
      const x = side * w - pivot[0], z = s - pivot[2];
      arts.push({ ...link, channel, offset: [0, 1, 0] });
      // First and second order terms of a yaw of -steer about +Y.
      arts.push({ ...link, channel: 'steer', offset: [-z, 0, x] });
      arts.push({ ...link, channel: 'steer', power: 2, offset: [-x / 2, 0, -z / 2] });
    }
    const rear = left ? 'compRL' : 'compRR';
    arts.push({ part: left ? P.UPRIGHT_RL : P.UPRIGHT_RR, channel: rear, offset: [0, 1, 0] });
    // Begin travel beyond both inboard eyes on each fork. A shared ramp
    // would pull the pushrod boot and the upper arm out of their sockets.
    const r = SUSP_PTS.rear;
    for (const [id, root, end] of [
      [left ? P.SUSP_RL : P.SUSP_RR, .315, r.upperOut[1]],
      [left ? P.LOWER_RL : P.LOWER_RR, .241, r.lowerOut[1]],
      [left ? P.PUSH_ROD_RL : P.PUSH_ROD_RR, .268, r.pushOut[1]],
      [left ? P.TOE_RL : P.TOE_RR, .213, r.toeLinkOut[1]],
      [left ? P.SHAFT_RL : P.SHAFT_RR, .222, .752],
    ]) {
      arts.push({ part: id, channel: rear, offset: [0, 1, 0],
        from: [side * root, 0, 0], to: [side * (end - .015), 0, 0] });
    }
  }
  return arts;
}

function buildRB17Car(opts = {}) {
  const sec = opts.sections ? new Set(opts.sections) : null;
  const want = (k) => !sec || sec.has('all') || sec.has(k);

  const body = new CarMesh();
  let cockpitAnchors = null;

  const lenses = new CarMesh();
  const glazing = new CarMesh();
  if (want('body')) { addSkins(body); addLiners(body); }
  if (want('forebody')) addForebody(body, lenses);
  if (want('greenhouse')) addGreenhouse(body, glazing);
  if (want('wheels') || want('brakes')) addWheelhouseAndBrakes(body);
  if (want('suspension')) addSuspension(body);
  if (want('cockpit')) cockpitAnchors = addCockpit(body);
  if (want('sidepod')) addSidepods(body);
  if (want('rear')) addRear(body);

  const wheel = want('wheels') ? buildFrontWheel() : new CarMesh().build();
  const wheelRear = want('wheels') ? buildRearWheel() : new CarMesh().build();

  const dims = {
    useForPhysics: true,
    wheelbase: PKG.wheelbase,
    trackF: PKG.trackF,
    trackR: PKG.trackR,
    // Vehicle adds the static tyre deflection to this loaded rolling radius at full droop.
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

  const pair = ([s, w, h]) => [[-w, h, s], [w, h, s]];
  return {
    ...RB17_META,
    body: body.build(),
    lampCovers: lenses.build(),
    glazing: glazing.build(),
    wheel,
    wheelRear,
    dims,
    interiorCut: true,
    // Set the adjustable glass from the nominal driving position. Aim
    // at a car alongside the slipstream, a little below the horizon.
    mirrorOptics: [-1, 1].map(side => ({
      box: [[side * 0.964 - 0.13, 0.725, -0.91], [side * 0.964 + 0.13, 0.865, -0.78]],
      radius: MIRROR_RADIUS, aim: [side * 2.55, 0.38, 14],
    })),
    wiper: want('greenhouse') ? makeWiper(ghEvalAtSW) : null,
    articulations: buildArticulations(cockpitAnchors),
    driverRig: cockpitAnchors?.driverRig,
    anchors: {
      headlights: pair(HEADLAMP),
      taillights: pair(lightBar(.850)),
      rainLight: [0, RAIN_LENS.h, RAIN_LENS.s],
      exhausts: [[0, 0.71, 1.66]],
      chase: [0, 0.68, 0],
      bonnet: [0, 0.86, -1.25],
      tcam: [0, 1.15, 0.12],
      tcamPitch: -0.10,
      driverEye: [-0.203, 0.812, -0.266],
      cockpitPitch: -0.154,
      cockpitFov: 72,
      ...(cockpitAnchors ? { wheelDisplay: cockpitAnchors.display, shiftLights: cockpitAnchors.shiftLights } : {}),
    },
  };
}

export { RB17_META, buildRB17Car };
