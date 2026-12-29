// The Red Bull RB17 after the silver studio car, the final design (docs/RB17.md): its names, dimensions, viewpoints and moving
// parts. Its meshes are in tools/cars/redbull_rb17.bin, which tools/bake.mjs makes into the asset. Metres and radians, in the
// model's frame [right, up, aft] (carslot.js, which also explains the entries of `articulations`).

// The numbers of the moving parts in the mesh. F and R are front and rear, L and R left and right.
const PART = {
  REAR_FLAP: 1, STEER_WHEEL: 2, FRONT_FLAP: 3,
  UPRIGHT_FL: 4, UPRIGHT_FR: 5, UPRIGHT_RL: 6, UPRIGHT_RR: 7,
  UPPER_FL: 8, UPPER_FR: 9, UPPER_RL: 10, UPPER_RR: 11,
  LOWER_FL: 12, LOWER_FR: 13,
  TRACK_ROD_FL: 14, TRACK_ROD_FR: 15,
  PUSH_ROD_FL: 16, PUSH_ROD_FR: 17,
  DOOR_L: 18, DOOR_R: 19, WIPER_ARM: 20, WIPER_BLADE: 21,
  LOWER_RL: 22, LOWER_RR: 23, PUSH_ROD_RL: 24, PUSH_ROD_RR: 25,
  TOE_RL: 26, TOE_RR: 27, SHAFT_RL: 28, SHAFT_RR: 29,
};

const DIMS = {
  useForPhysics: true,
  wheelbase: 3.150, trackF: 1.748, trackR: 1.744,
  wheelRadius: 0.350, wheelRadiusR: 0.360,       // at rest: the simulation adds the tyre's deflection
  camberF: -2.5 * Math.PI / 180, camberR: -1.5 * Math.PI / 180,
  length: 5.130, width: 2.134, height: 1.104, bodyworkWidth: 2.100,
};

// The doors swing up and forward about the line between their two journals, one in the sill and one in the roof.
const door = (side) => {
  const axis = [side * (0.209 - 0.490), 0.958 - 0.672, 0.839 - 0.682], length = Math.hypot(...axis);
  return {
    part: side < 0 ? PART.DOOR_L : PART.DOOR_R, channel: side < 0 ? 'door' : 'passengerDoor',
    pivot: [side * 0.490, 0.672, -0.839], axis: axis.map((x) => x / length), angle: [0, side * 96 * Math.PI / 180],
  };
};

const flap = (part, channel, pivot, angle) => ({ part, channel, pivot, axis: [1, 0, 0], angle });
const REAR_WING_PIVOT = [0, 0.7087, 2.327];
const FLAPS = [
  flap(PART.REAR_FLAP, 'rearWing', REAR_WING_PIVOT, [0.16, 0]),
  flap(PART.REAR_FLAP, 'airBrake', REAR_WING_PIVOT, [0, -0.52]),
  flap(PART.FRONT_FLAP, 'frontFlap', [0, 0.145, -2.24], [0.14, 0]),     // modelled at maximum attack; trimmed, its trailing edge comes down
];

// The links of one corner: name of the part, how far out its shear begins, outside both inner eyes so that they stay in their sockets, and
// its outer joint: [right, up, aft], or behind only how far out it is.
const FRONT_LINKS = [
  ['UPPER', 0.230, [0.790, 0.525, -1.515]], ['LOWER', 0.200, [0.783, 0.280, -1.600]],
  ['TRACK_ROD', 0.205, [0.790, 0.472, -1.670]], ['PUSH_ROD', 0.235, [0.780, 0.300, -1.555]],
];
const REAR_LINKS = [
  ['UPPER', 0.315, 0.740], ['LOWER', 0.241, 0.750], ['PUSH_ROD', 0.268, 0.740], ['TOE', 0.213, 0.755], ['SHAFT', 0.222, 0.752],
];
const FRONT_TIP = 0.040, REAR_TIP = 0.015;       // the shear ends this far short of the joint, so that the whole tip follows the upright
const RISE = [0, 1, 0];

// Upright and links rise with the wheel. In front they also steer about the hub, each link by its own lever arm.
function frontCorner(side) {
  const corner = side < 0 ? 'FL' : 'FR', channel = 'comp' + corner, upright = PART['UPRIGHT_' + corner];
  const hub = [side * DIMS.trackF / 2, DIMS.wheelRadius, -DIMS.wheelbase / 2];
  return [
    { part: upright, channel, offset: RISE },
    { part: upright, channel: 'steer', pivot: hub, axis: [0, 1, 0], angle: [0, -1] },
    ...FRONT_LINKS.flatMap(([name, root, [w, , s]]) => {
      const link = { part: PART[`${name}_${corner}`], from: [side * root, 0, 0], to: [side * (w - FRONT_TIP), 0, 0] };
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
    { part: PART['UPRIGHT_' + corner], channel, offset: RISE },
    ...REAR_LINKS.map(([name, root, w]) => ({
      part: PART[`${name}_${corner}`], channel, offset: RISE, from: [side * root, 0, 0], to: [side * (w - REAR_TIP), 0, 0],
    })),
  ];
}

// The glass of each mirror is found in the mesh by the box round it. It is set for the driver's eye, on a car alongside the slipstream
// a little below the horizon.
const mirror = (side) => ({
  box: [[side * 0.964 - 0.13, 0.725, -0.91], [side * 0.964 + 0.13, 0.865, -0.78]],
  radius: 1.8, aim: [side * 2.55, 0.38, 14],
});

const STEERING = { pivot: [-0.203, 0.634, -0.579], axis: [0, -Math.sin(Math.PI / 10), -Math.cos(Math.PI / 10)] };   // the column leans by 18°

const CAR_REDBULL_RB17 = {
  id: 'redbull_rb17',
  name: 'Red Bull RB17',
  shortName: 'RB17',
  class: 'track',
  primary: '#c4cad4',
  accent: '#0c1c3d',
  pattern: 5,
  asset: 'redbull_rb17.bin',
  dims: DIMS,
  interiorCut: true,
  mirrorOptics: [mirror(-1), mirror(1)],
  articulations: [
    door(-1), door(1), ...FLAPS,
    { part: PART.STEER_WHEEL, channel: 'steer', ...STEERING, angle: [0, 8.5] },
    ...[-1, 1].flatMap((side) => [...frontCorner(side), ...rearCorner(side)]),
  ],
  // The pedals, brake first, turn about their feet.
  driverRig: { pedals: [{ pivot: [-0.207, 0.266, -1.113], travel: -4 * Math.PI / 180 }, { pivot: [-0.123, 0.266, -1.113], travel: -9 * Math.PI / 180 }] },
  anchors: {
    headlights: [[-0.8868, 0.5178, -2.0874], [0.8868, 0.5178, -2.0874]],
    taillights: [[-0.85, 0.3615, 2.3076], [0.85, 0.3615, 2.3076]],
    rainLight: [0, 0.4346, 2.491],
    exhausts: [[0, 0.71, 1.66]],
    chase: [0, 0.68, 0],
    bonnet: [0, 0.9, -1.45],                     // (ahead of the fin on the centre line)
    tcam: [0, 1.15, 0.12],
    tcamPitch: -0.10,
    driverEye: [-0.203, 0.812, -0.266],
    cockpitPitch: -0.154,
    cockpitFov: 60,
    wheelDisplay: {
      centre: [-0.203, 0.6726501, -0.5797818], right: [0.0496842, 0, 0], up: [0, 0.0280562, -0.0091160],
      dials: [[42.5, -57.5], [19.5, -82]],         // mm from the middle of the screen; those on the left mirror them
    },
    shiftLights: [-0.261, -0.145],
  },
};

export { CAR_REDBULL_RB17, PART, FRONT_LINKS };
