// Procedural Red Bull RB17, fitted to the silver final-design studio car on a 3.150 m model wheelbase.
// Pure JavaScript NURBS / trimmed B-spline / analytical CAD generator — zero external binary meshes.
import { CarMesh } from './rb17/cad.js';
import { PKG } from './rb17/package.js';
import { buildFrontWheel, buildRearWheel, addWheelhouseAndBrakes } from './rb17/wheels.js';
import { addSkins, loadPanels, resetBodyCaches } from './rb17/body.js';
import { addForebody } from './rb17/forebody.js';
import { addLampCovers, resetLampCaches } from './rb17/lamps.js';
import { addGreenhouse } from './rb17/greenhouse.js';
import { addSuspension } from './rb17/suspension.js';
import { addCockpit } from './rb17/cockpit.js';
import { addSideCarbon, addLiners } from './rb17/sideCarbon.js';
import { addRear, RAIN_LENS, resetRearCaches } from './rb17/rear.js';
import { REAR_WING_PIVOT } from './rb17/tailWing.js';

const RB17_META = {
  id: 'redbull_rb17',
  name: 'Red Bull RB17',
  shortName: 'RB17',
  class: 'track',
  primary: '#c4cad4',
  accent: '#0c1c3d',
  pattern: 5,
};

// Rig: front flap/rear flap hinges, steering wheel, upright heave/steer and suspension shear slides from the tub
// (|w| 0.20) to the uprights (|w| 0.74)
function buildArticulations(cockpitAnchors) {
  const P = PKG.PART;
  const toModel = (p, side = 1) => [p[1] * side, p[2], p[0]];
  const arts = [
    // Active rear wing trailing flap + airbrake (part 1)
    { part: P.REAR_FLAP, channel: 'rearWing', pivot: REAR_WING_PIVOT, axis: [1, 0, 0], angle: [0.16, 0] },
    { part: P.REAR_FLAP, channel: 'airBrake', pivot: REAR_WING_PIVOT, axis: [1, 0, 0], angle: [0, -0.52] },
    // Active front wing upper gull flap (part 3): modelled at maximum attack, it flattens (trailing edge down) when trimmed
    { part: P.FRONT_FLAP, channel: 'frontFlap', pivot: [0, 0.145, -2.24], axis: [1, 0, 0], angle: [0.14, 0] },
  ];
  if (cockpitAnchors) {
    arts.push({
      part: P.STEER_WHEEL, channel: 'steer',
      pivot: cockpitAnchors.hub, axis: cockpitAnchors.column, angle: [0, 8.5],
    });
  }
  // Per-corner upright heave/steer + wishbone linear shear slides
  const corners = [
    { ch: 'compFL', side: -1, upPart: P.UPRIGHT_FL, suspPart: P.SUSP_FL, s: PKG.sFront, halfT: PKG.halfTrackF, h: PKG.tyreF.radius, steer: true },
    { ch: 'compFR', side:  1, upPart: P.UPRIGHT_FR, suspPart: P.SUSP_FR, s: PKG.sFront, halfT: PKG.halfTrackF, h: PKG.tyreF.radius, steer: true },
    { ch: 'compRL', side: -1, upPart: P.UPRIGHT_RL, suspPart: P.SUSP_RL, s: PKG.sRear,  halfT: PKG.halfTrackR, h: PKG.tyreR.radius, steer: false },
    { ch: 'compRR', side:  1, upPart: P.UPRIGHT_RR, suspPart: P.SUSP_RR, s: PKG.sRear,  halfT: PKG.halfTrackR, h: PKG.tyreR.radius, steer: false },
  ];
  for (const c of corners) {
    arts.push({ part: c.upPart, channel: c.ch, offset: [0, 1, 0] });
    if (c.steer) {
      arts.push({ part: c.upPart, channel: 'steer', pivot: [c.side * c.halfT, c.h, c.s], axis: [0, 1, 0], angle: [0, -1] });
    }
    const fromPt = toModel([c.s, 0.20, c.h], c.side);
    const toPt = toModel([c.s, 0.74, c.h], c.side);
    arts.push({ part: c.suspPart, channel: c.ch, offset: [0, 1, 0], from: fromPt, to: toPt });
  }
  return arts;
}

// opts.sections: subset of sections to build (default all). opts.keepCaches keeps the panel and skin lookup caches
// for another build (tools that build section by section); by default they are dropped, since the app builds once.
// opts.panels: the bytes of rb17_panels.bin, where they cannot be read as an asset (the car worker).
async function buildRB17Car(opts = {}) {
  await loadPanels(opts.panels);
  const sec = opts.sections ? new Set(opts.sections) : null;
  const want = (k) => !sec || sec.has('all') || sec.has(k);

  const body = new CarMesh();
  let cockpitAnchors = null;

  const lenses = new CarMesh();
  const glazing = new CarMesh();
  if (want('body')) { addSkins(body); addLiners(body); }
  if (want('forebody')) { addForebody(body); addLampCovers(lenses); }
  if (want('greenhouse')) addGreenhouse(body, glazing);
  if (want('wheels') || want('brakes')) addWheelhouseAndBrakes(body);
  if (want('suspension')) addSuspension(body);
  if (want('cockpit')) cockpitAnchors = addCockpit(body);
  if (want('sidepod')) addSideCarbon(body);
  if (want('rear')) addRear(body);

  const wheel = want('wheels') ? buildFrontWheel() : new CarMesh().build();
  const wheelRear = want('wheels') ? buildRearWheel() : new CarMesh().build();
  if (!opts.keepCaches) { resetBodyCaches(); resetLampCaches(); resetRearCaches(); }

  const dims = {
    useForPhysics: true,
    wheelbase: PKG.wheelbase,
    trackF: PKG.trackF,
    trackR: PKG.trackR,
    wheelRadius: PKG.tyreF.radius,
    wheelRadiusR: PKG.tyreR.radius,
    length: PKG.length,
    width: PKG.width,
    height: PKG.height,
    bodyworkWidth: PKG.width,
  };

  return {
    ...RB17_META,
    body: body.build(),
    lampCovers: lenses.build(),
    glazing: glazing.build(),
    wheel,
    wheelRear,
    dims,
    interiorCut: true,
    articulations: buildArticulations(cockpitAnchors),
    anchors: {
      headlights: [[-0.84, 0.52, -2.08], [0.84, 0.52, -2.08]],
      taillights: [[-0.824, .373, 2.288], [0.824, .373, 2.288]],
      rainLight: [0, RAIN_LENS.h, RAIN_LENS.s],
      exhausts: [[0, 0.71, 1.66]],
      chase: [0, 0.68, 0],
      bonnet: [0, 0.86, -1.25],
      tcam: [0, 1.15, 0.12],
      tcamPitch: -0.10,
      cockpit: [-0.203, 0.76, -0.22],
      cockpitPitch: -0.03,
      cockpitFov: 76,
      ...(cockpitAnchors ? { wheelDisplay: cockpitAnchors.display, shiftLights: cockpitAnchors.shiftLights } : {}),
    },
  };
}

export { RB17_META, buildRB17Car };
