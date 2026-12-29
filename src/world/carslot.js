// CAR SLOT — where the real car model plugs in.
//
// Each car is drawn from a CarModel (world/carassets.js loads them all). The models come from the files in tools/cars/, scans
// and the finished model of the RB17, or from the generator world/cars/arete.js, and tools/bake.mjs adds what the renderer needs.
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
//          Optional camberF / camberR in radians (negative = top inboard). wheelRadius / wheelRadiusR: the hub's
//          height over the road at rest; render/tyreshape.js presses the tyre's mesh flat there.
//   anchors: {
//     headlights: [[x,y,z], ...],      lamp positions (light is cast along -Z); empty on F1
//     taillights: [[x,y,z], [x,y,z]],
//     exhausts:   [[x,y,z], ...],       backfire flashes
//     chase:  [x,y,z],                  point the chase camera looks at
//     bonnet: [x,y,z],                  eye point of the bonnet camera (optional: without it the view is skipped)
//     nose:   [x,y,z],                  OPTIONAL eye point of the nose camera (default [0, 0.5, -2.48])
//     tcam:   [x,y,z],                  REQUIRED eye point on the F1 centreline roll-hoop pod or the Le Mans roof;
//                                       tcamPitch (rad), tcamFov (deg)
//     wingcam: [x,y,z],                 OPTIONAL F1 nose/front-wing mount, ahead of the front axle;
//                                       wingcamPitch (rad), wingcamFov (deg)
//     driverEye: [x,y,z],               OPTIONAL fitted neutral eye shared by the camera and driver.
//                                       cockpitPitch (rad) and cockpitFov (deg) apply directly.
//     cockpit: [x,y,z],                 Legacy seat reference with a class-specific sightline offset.
//     neck: [x,y,z],                    F1 driver's head rotation pivot at the top of the neck
//     haloGuide: [[x,y,z], ...],        OPTIONAL F1 halo: the hoop's left and right flanks, then points down the
//                                       underside of its pillar. The T-cam HUD sits below them.
//     wheelDisplay: { centre, right, up }   OPTIONAL the steering wheel's screen: its centre and its half extents to
//                                       the right and up (vectors, metres). Triangles of ZONE.DISPLAY inside that
//                                       rectangle show the live display image (ui/onboard.js draws it).
//     shiftLights: [x0, x1],            OPTIONAL span of the ZONE.SHIFTLED strip along X (they fill left to right)
//     shiftLamps: n,                    OPTIONAL the strip is n separate lamps in the mesh, not a plain band the shader cuts into 15
//   }
//   articulations: [ ... ]              OPTIONAL rigged parts driven by the active aero or the rig channels, see below
//   bakedDriver: [partId, ...]          OPTIONAL parts of the source model's own driver, left out when it is baked
//   haloPart                            OPTIONAL F1 part id of the halo (5)
//   textures: { livery, detail }       OPTIONAL ImageBitmaps: linear RGBA weights and sRGB detail albedo
//   lampsModelled: true                 OPTIONAL each LED of the headlamps is its own mesh (without it the shader draws a matrix)
//   clearGlass: true                    OPTIONAL embedded model whose GLASS and LENS triangles are clear panes: the baker moves
//                                       them into `glazing` and `lampCovers`, meshes of their own drawn after the body
//   interiorCut: true                   OPTIONAL closed-cockpit model: for the car the cockpit camera sits in, ZONE.GLASS
//                                       is not drawn and the shell is shaded from the inside (dark trim)
//   baked (tools/bake.mjs):
//   body.levels, wheel.levels           coarser index lists over the same vertices: medium, far, and a dense body's for the pack
//   cabin                               the closed cockpit's box, its windscreen and its wiper (tools/bake/cabin.mjs); null: open
//   tree                                how to part the medium body's hierarchy for rays (render/bvh.js)
//   shade                               the sky the car hides from the road (render/carshade.js)
// }
// ZONE picks the material of a triangle; the two livery colours of each team are applied to PAINT and ACCENT.
//
// AERO CHANNELS — the car's active aerodynamics, published per car every frame (rs.aero, from the sim's
// Car.aero by Car.sampleRender(), both flaps from its one wing trim; the renderer copies them into each car's instance data):
//   frontFlap  0..1  front wing flap angle. 1 = maximum attack (high downforce: rest, cornering, braking),
//                    0 = fully trimmed flat. Above 240 km/h it falls progressively so the downforce stays at 1,700 kg.
//   rearWing   0..1  rear wing flap angle, same meaning (1 = maximum attack, 0 = flat / low drag).
//   airBrake   0..1  rear flap swung up past maximum attack to its stall angle under heavy braking at speed
//                    (1 = fully deployed). Add it on top of rearWing for the rear flap's angle.
//   lowDrag    0..1  how much of the current trim is the straight-line low-drag mode (flat out on a straight above
//                    200 km/h). For an indicator or a DRS-style slot gap; the flap angles above already include it.
// The actuators are rate-limited in the sim (full travel in ~0.35 s), so the channels are smooth; map them linearly.
//
// RIGGED PARTS: tag the vertices of each moving part in body.parts (Uint8Array, one PART ID per vertex: 0 = rigid
// body, 1..255 = a part), and describe how each part moves:
//   articulations: [{ part, channel, pivot: [x,y,z], axis: [x,y,z], angle: [atZero, atOne] }, ...]
// The renderer rotates the part's vertices (and normals) about `axis` through `pivot` (MODEL frame, metres) by
//   mix(angle[0], angle[1], channel value)  radians, right-handed about the axis;
// several entries on the same part are applied in order (their angles add when they share an axis). `channel` is one of
// AERO_CHANNELS or RIG_CHANNELS (below). Rotation about +X (axis [1,0,0]) by a positive angle lowers a point that lies behind the pivot (+Z).
// Example (a rear wing element pivoting at mid-chord, flattening by 0.16 rad when trimmed and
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

const AERO_CHANNELS = ['frontFlap', 'rearWing', 'airBrake', 'lowDrag'];

// RIG CHANNELS — per-car values beside the aero channels, for parts that follow the driver, the engine and the
// suspension (three vectors in each car's instance data, see render/cars.js):
//   steer     road-wheel angle (rad, + right): a steering wheel turns by a ratio of it (angle: [0, ratio])
//   rpm       rs.rpmN: engine speed / redline (shift lights); Car.sampleRender sets the shift point rs.rpmShiftN
//             (shiftUpRpm / redline) on this scale
//   interior  1 on the car the cockpit camera sits in, else 0
//   lamp      rs.lamp: 0 off, 1 steady, 3 one flash every second, 4 two flashes every second
//   compFL, compFR, compRL, compRR   suspension compression from static (m, + = wheel up toward the body); used
//             unscaled in metres (a slide's offset is per metre)
//   passengerDoor   rs.passengerDoor: right door 0 shut .. 1 open
//   mode      rs.mode, or signed sweep [-1,1] on a car with a windscreen wiper
//   wiper     windscreen wiper phase (rad), integrated by Cars.prepare; not for model rigs
//   x0        rs.hazard: 0 mirror lights off, 1 amber flash (~2 Hz)
//   door      rs.door: 0 shut .. 1 fully open (the driver's door in the Le Mans start, see race.doorOpen)
const RIG_CHANNELS = ['steer', 'rpm', 'interior', 'lamp', 'compFL', 'compFR', 'compRL', 'compRR', 'passengerDoor', 'wiper', 'x0', 'door'];


const ZONE = {
  PAINT: 0,       // main body colour (clear-coated; the livery pattern may tint parts of it with the accent colour)
  ACCENT: 1,      // secondary livery colour (clear-coated)
  CARBON: 2,      // bare carbon: splitter, floor, wing
  GLASS: 3,       // dark canopy glazing
  HEADLIGHT: 4,   // emissive white
  TAILLIGHT: 5,   // emissive red, brightens under braking
  TYRE: 6,
  RIM: 7,         // wheel face: spokes are drawn procedurally between radius 0.07 and 0.21 m, brake glow shows through
  METAL: 8,       // dark anodised metal
  DISC: 9,        // 3D carbon-ceramic brake rotor behind real wheel spokes (glows incandescent orange under braking)
  ALLOY: 10,      // real 3D forged alloy wheel rim & spokes
  TRIM: 12,       // matte black interior trim (dash, grips)
  DISPLAY: 13,    // steering-wheel screen: shows the live display image inside anchors.wheelDisplay, dim elsewhere
  SHIFTLED: 14,   // shift lights: a strip that fills left to right with rpm (green, red, blue), flashing at the limiter
  TEX: 15,        // detail atlas, dielectric
  TEXMETAL: 16,   // detail atlas, metallic
  RAINLIGHT: 17,  // red rear safety LED
  STATUSLED: 18,  // green marshal status LED
  CHROME: 19,
  MIRRORLIGHT: 21, // amber lateral safety LED
  LENS: 22,        // clear optical cover, submitted in the forward transparent pass
  TOWSTRAP: 23,    // dyed red recovery webbing
  MACHINED: 24,    // unpainted machined aluminium
  MIRROR: 11,      // the reflective face of a rear-view mirror: silvered glass (render/mirrors.js renders what it shows)
  REARVIEW: 25,    // the screen of a rear-view camera (render/mirrors.js shows the camera's picture on it)
  SUEDE: 26,       // blue-grey seat pads
  WEBBING: 27,     // woven restraint straps
  SWITCH_BLUE: 28,
  SWITCH_YELLOW: 29,
  SWITCH_GREEN: 30,
  SWITCH_CYAN: 31,
  SWITCH_RED: 32,
  DRL: 33,         // diffuse running-light guide, separate from the projection LEDs
  FLOCK: 34,       // black flocking on top of a dash: next to no reflection, even at a glancing angle
};
// The optics of a model's mirrors (CarModel.mirrorOptics, OPTIONAL; without it every ZONE.MIRROR face is flat):
//   [{ box: [[x0,y0,z0], [x1,y1,z1]], turn: [across, up], camera }]  the entry whose MODEL-frame box holds a mirror
//   face's centre gives that face its convexity: `turn`, the radians its normal turns across its width and up its
//   height. Alternatively radius (m) specifies spherical glass. Optional aim (model-space point in metres)
//   adjusts the centre ray for the driving position. A REARVIEW face takes a camera: { pos: [x,y,z], hfov (deg), lcd: [w, h] (pixels), active: [w, h] (m), nits (peak cd/m2), contrast }.

export { AERO_CHANNELS, RIG_CHANNELS, ZONE };
