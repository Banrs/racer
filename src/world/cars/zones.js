// Shared car-model ids: the material zones of a mesh and the per-car aero/rig channels the renderer reads.
const AERO_CHANNELS = ['frontFlap', 'rearWing', 'airBrake', 'lowDrag'];

// RIG CHANNELS — per-car values beside the aero channels, for parts that follow the driver, the engine and the
// suspension (three vectors in each car's instance data, see render/cars.js):
//   steer     road-wheel angle (rad, + right): a steering wheel turns by a ratio of it (angle: [0, ratio])
//   rpm       rs.rpmN: engine speed / redline (shift lights); rs.rpmShiftN can set the shift point on this scale
//   interior  1 on the car the cockpit camera sits in, else 0
//   lamp      rs.lamp: 0 off, 1 steady, 2 rapid flash (~6 Hz), 3 single flash every second
//   compFL, compFR, compRL, compRR   suspension compression from static (m, + = wheel up toward the body); used
//             unscaled in metres (a slide's offset is per metre)
//   mode      straight-line aero mode (rs.mode); hide: per-car switch (always 0 for now)
//   x0        rs.x0: 0 mirror lights off, 1 amber flash (~2 Hz); accepts rs.hazard as a fallback
//   door      rs.door: 0 shut .. 1 fully open (the driver's door in the Le Mans start, see race.doorOpen)
const RIG_CHANNELS = ['steer', 'rpm', 'interior', 'lamp', 'compFL', 'compFR', 'compRL', 'compRR', 'mode', 'hide', 'x0', 'door'];

// ZONE picks the material of a triangle; the two livery colours of each team are applied to PAINT and ACCENT.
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
  HELMET: 20,     // primary livery colour modulated by the detail atlas
  MIRRORLIGHT: 21, // amber lateral safety LED
  LENS: 22,        // clear optical cover, submitted in the forward transparent pass
  TOWSTRAP: 23,    // dyed red recovery webbing
  MACHINED: 24,    // unpainted machined aluminium
};

export { AERO_CHANNELS, RIG_CHANNELS, ZONE };
