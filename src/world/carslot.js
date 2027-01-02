// CarModel contract for scanned and generated cars. See tools/bake.mjs and docs/ARCHITECTURE.md section 7.
// All positions use metres from ground level at mid-wheelbase, +X right, +Y up, −Z forward.
// body and wheel have Float32 positions/normals (xyz), Uint8 zones, Uint32 indices,
// optional Float32 ao and uvs. The first vertex selects the triangle's zone.
// wheel faces +X at the hub. Reverse for the left side. wheelRear defaults to wheel.
// dims carries wheelbase, trackF/R, wheelRadius/R (loaded height), camberF/R
// (radians, negative inward), length, width, height and useForPhysics.
//
// Model anchors are positions in this same frame.
// • headlights, taillights and exhausts are arrays. rainLight is one position.
// • chase is a target. bonnet, nose, tcam, wingcam and driverEye are eyes.
//   Camera Pitch is in radians, Fov in degrees. cockpit is the legacy seat.
//   neck is the head pivot. haloGuide traces the hoop sides and pillar underside.
// • wheelDisplay uses centre plus right/up half-extent vectors in the rest pose.
//   shiftLights is the X range of shiftLamps LEDs. See world/instruments.js.
//
// The bake omits bakedDriver parts, segments clearGlass into glazing/lampCovers,
// and adds levels, cabin, hierarchy (tree) and road occlusion (shade).
// interiorCut hides the inside pane. lampsModelled supplies individual diodes.
// Textures use linear livery weights and sRGB detail. haloPart names the halo.
//
// body.parts tags each vertex with a Uint8 part ID, normally 0 for rigid.
// articulations run in array order, including multiple terms for one part.
//   {part, channel, pivot, axis, angle} rotates by mix(angle[0], angle[1], value)
//   in right-handed radians. Positive about X lowers the trailing edge.
//   {part, channel, offset, power, from, to} translates by offset × value^power
//   (power 1 or 2). Optional endpoints ramp displacement from zero to full along
//   the link, so the upright can move without shifting its chassis attachment.
// See articulationWgsl in render/cars.js and the suspension links in world/cars/.
//
// Flaps go from flat (0) to maximum attack (1). Add airBrake to rearWing.
// lowDrag is an indicator. The rate-limited flap commands already include trim.
const AERO_CHANNELS = ['frontFlap', 'rearWing', 'airBrake', 'lowDrag'];

// Three instance vectors, in upload order (Cars.set, render/cars.js).
// • steer in radians (+right), rpm / redline, interior signal (0 exterior,
//   1 inside, 2/3 caution, 4 blue), rear lamp mode with fractional flash phase
//   or 296 lock bits / 16. Articulation clamps interior to 1.
// • Wheel compression in metres from static, positive toward the chassis.
// • Passenger door, reserved wiper phase or mode, mirror hazard, driver door.
//   Doors run 0 shut to 1 open. Only the dedicated wiper code uses its phase.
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
  SHIFTLED: 14,   // shift lights: a strip that fills left to right with rpm (sequence depends on the car)
  TEX: 15,        // detail atlas, dielectric
  TEXMETAL: 16,   // detail atlas, metallic
  RAINLIGHT: 17,  // red rear safety LED
  STATUSLED: 18,  // in-car warning from the track signal system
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
  GRILLE: 35,      // open cooling screens, including the engine bay cover
  MARKER: 36,      // matte contrast targets on an aerofoil
  CAGE: 37,        // the painted steel tube of a roll cage
};
// mirrorOptics entries select faces by centre inside a model-space box.
// MIRROR defaults to flat. Set turn [across, up] in radians or radius in metres,
// optionally aim at a point. REARVIEW takes camera {pos, hfov (degrees), lcd
// [width,height] (pixels), active [width,height] (metres), nits, contrast}.

export { AERO_CHANNELS, RIG_CHANNELS, ZONE };
