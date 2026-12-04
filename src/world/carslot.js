// CAR SLOT — where the real car model plugs in.
//
// Each car is drawn from a CarModel picked from the catalog (setCarModels: the imported models of world/carassets.js,
// when the build has them, then the prototype). Until the real model is ready, the simple stand-in built by
// buildStandInCar() is the prototype.
//
// CarModel — lengths in metres, MODEL frame: origin at the midpoint of the wheelbase, on the ground at static ride
// height; +X right, +Y up, -Z forward (the same frame the physics uses, see src/sim/params.js):
// {
//   body:  { positions: Float32Array [x,y,z, ...], normals: Float32Array [x,y,z, ...], zones: Uint8Array (one ZONE per
//            vertex; a triangle takes the zone of its FIRST vertex), ao: Float32Array (0..1 per vertex, optional),
//            indices: Uint32Array, uvs: Float32Array [u,v, ...] (optional) },
//   wheel: { ...same fields... }   one wheel, centred on its axle: axle along X, outer face toward +X. The renderer
//                                  turns it around for the left side and spins/steers it.
//   wheelRear: { ...same fields... } OPTIONAL rear wheel; defaults to wheel
//   dims:  { wheelbase, trackF, trackR, wheelRadius, wheelRadiusR, length, width, height }
//          Set dims.useForPhysics to take the simulation's wheelbase, tracks and tyre radii from these dimensions.
//   anchors: {
//     headlights: [[x,y,z], ...],      lamp positions (light is cast along -Z); empty on F1
//     taillights: [[x,y,z], [x,y,z]],
//     exhausts:   [[x,y,z], ...],       backfire flashes
//     chase:  [x,y,z],                  point the chase camera looks at
//     bonnet: [x,y,z],                  eye point of the bonnet camera (optional: without it the view is skipped)
//     tcam:   [x,y,z],                  OPTIONAL eye point on the F1 centreline roll-hoop pod or the Le Mans roof;
//                                       tcamPitch (rad), tcamFov (deg)
//     wingcam: [x,y,z],                 OPTIONAL F1 nose/front-wing mount, ahead of the front axle;
//                                       wingcamPitch (rad), wingcamFov (deg)
//     cockpit: [x,y,z],                 OPTIONAL driver's eye point; F1 derives a fallback from the dimensions.
//                                       cockpitPitch (rad), cockpitFov (deg)
//     neck: [x,y,z],                    OPTIONAL F1 driver's head rotation pivot at the top of the neck
//     wheelDisplay: { centre, right, up }   OPTIONAL the steering wheel's screen: its centre and its half extents to
//                                       the right and up (vectors, metres). Triangles of ZONE.DISPLAY inside that
//                                       rectangle show the live display image (ui/onboard.js draws it).
//     shiftLights: [x0, x1],            OPTIONAL span of the ZONE.SHIFTLED strip along X (they fill left to right)
//   }
//   articulations: [ ... ]              OPTIONAL rigged parts driven by the active aero or the rig channels, see below
//   interiorHide: [partId, ...]         OPTIONAL parts hidden from the cockpit camera
//   headPart, haloPart                  OPTIONAL F1 part ids (4 = head, 5 = halo)
//   textures: { livery, detail }       OPTIONAL ImageBitmaps: linear RGBA weights and sRGB detail albedo
//   interiorCut: true                   OPTIONAL closed-cockpit model: for the car the cockpit camera sits in, ZONE.GLASS
//                                       is not drawn and the shell is shaded from the inside (dark trim)
// }
// ZONE picks the material of a triangle; the two livery colours of each team are applied to PAINT and ACCENT.
//
// AERO CHANNELS — the car's active aerodynamics, published per car every frame (the sim's Car.aero, interpolated into
// the render state as rs.aero by Car.sampleRender(); the renderer copies them into each car's instance data):
//   frontFlap  0..1  front wing flap angle. 1 = maximum attack (high downforce: rest, cornering, braking),
//                    0 = fully trimmed flat. Above 240 km/h it falls progressively so the downforce stays at 1,700 kg.
//   rearWing   0..1  rear wing flap angle, same meaning (1 = maximum attack, 0 = flat / low drag).
//   airBrake   0..1  rear flap swung up past maximum attack to its stall angle under heavy braking at speed
//                    (1 = fully deployed). Add it on top of rearWing for the rear flap's angle.
//   lowDrag    0..1  how much of the current trim is the straight-line low-drag mode (flat out on a straight above
//                    200 km/h). For an indicator or a DRS-style slot gap; the flap angles above already include it.
//   (also in rs.aero: trim 0..1, the common wing trim, = 1 - frontFlap.)
// The actuators are rate-limited in the sim (full travel in ~0.35 s), so the channels are smooth; map them linearly.
//
// RIGGED PARTS: tag the vertices of each moving part in body.parts (Uint8Array, one PART ID per vertex: 0 = rigid
// body, 1..255 = a part), and describe how each part moves:
//   articulations: [{ part, channel, pivot: [x,y,z], axis: [x,y,z], angle: [atZero, atOne] }, ...]
// The renderer rotates the part's vertices (and normals) about `axis` through `pivot` (MODEL frame, metres) by
//   mix(angle[0], angle[1], channel value)  radians, right-handed about the axis;
// several entries on the same part are applied in order (their angles add when they share an axis). `channel` is one of
// AERO_CHANNELS or RIG_CHANNELS (below). Rotation about +X (axis [1,0,0]) by a positive angle lowers a point that lies behind the pivot (+Z).
// Example (the stand-in below: rear wing element pivoting at mid-chord, flattening by 0.16 rad when trimmed and
// swinging its trailing edge up 0.55 rad as an air brake):
//   body.parts: 1 on the wing element's vertices, 0 elsewhere
//   articulations: [
//     { part: 1, channel: 'rearWing', pivot: [0, 0.98, 2.2], axis: [1, 0, 0], angle: [0.16, 0] },
//     { part: 1, channel: 'airBrake', pivot: [0, 0.98, 2.2], axis: [1, 0, 0], angle: [0, -0.55] },
//   ]
// A front flap would be the same with channel 'frontFlap' and its own part id and pivot. Without articulations the
// body is drawn rigid, as before.
// SLIDES (the suspension rig): an entry with `offset` instead of pivot/axis/angle moves the part's vertices by
//   offset * channel value   (offset per unit of the channel; with power: 2 by offset * value^2)
// and, given `from` and `to` (MODEL frame), only by that times w = saturate(dot(p - from, to - from) / |to - from|^2):
// 0 at the inboard mounting, 1 at the outboard joint, a straight shear in between (normals corrected). The wheel
// is drawn rising straight up by comp and turning about the vertical through its centre, so each corner's upright
// group slides by [0, 1, 0] * compXX (and turns by angle [0, -1] about [0, 1, 0] through the hub with steer), and
// every member is sheared so its outboard joint follows the upright exactly while its chassis end stays put:
//   { part, channel: 'compFR', offset: [0, 1, 0], from: [inboard pivot or hinge foot], to: [outboard joint] }
//   { part, channel: 'steer', offset: [-rz, 0, rx], from, to }  and  { ..., power: 2, offset: [-rx / 2, 0, -rz / 2] }
// with r = joint - hub, the first two terms of the wheel's turn at the joint.

import { buildStandInCar } from './cars/standin.js';

function partBounds(mesh, part) {
  if (!(part > 0) || !mesh?.parts) return null;
  const { positions, parts } = mesh;
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < parts.length; i++) {
    if (parts[i] !== part) continue;
    for (let k = 0; k < 3; k++) {
      const x = positions[i * 3 + k];
      min[k] = Math.min(min[k], x); max[k] = Math.max(max[k], x);
    }
  }
  return min[0] < Infinity ? { min, max } : null;
}

function driverHeadRig(model) {
  if (model.class !== 'f1') return null;
  const part = model.headPart ?? 4, neck = model.anchors?.neck;
  if (part > 0 && neck) return { part, neck };
  // The first F1 imports tag the helmet but have no neck anchor. Use the base of that helmet.
  const bounds = partBounds(model.body, part);
  if (!bounds) return null;
  const { min, max } = bounds;
  return { part, neck: [(min[0] + max[0]) * 0.5, min[1], (min[2] + max[2]) * 0.5] };
}

let current = null;
function getCarModel() { return current || (current = buildStandInCar()); }
// The procedural stand-in, offered as a selectable car alongside the imported models.
const PROTOTYPE = { id: 'prototype', name: 'Alpenglow Prototype', shortName: 'Prototype', primary: '#d8d2c4', accent: '#ff8a5b', pattern: 1 };
function prototypeCar() {
  return { ...getCarModel(), ...PROTOTYPE };
}
function setCarModels(models) { if (models && models.length) current = models[0]; }

export { partBounds, driverHeadRig, getCarModel, PROTOTYPE, prototypeCar, setCarModels };
