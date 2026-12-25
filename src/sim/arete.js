// The Arête GT3: what sets it apart from the GT3 class it races in (params.js GT3: the tyres, brakes, springs and the driver's aids are the
// class's). Where each value comes from; docs/ARETE.md has the workings:
//   Weight, its place and the inertias: a budget of the parts (tools/arete/mass.mjs). No ballast, as the class runs without a balance of
//     performance.
//   Engine: a 5.0 l V8 without turbos, 102 x 76.4 mm (4,994 cc). A mean effective pressure of 14.6 bar at 6,500 rpm and 13.2 bar at 8,500 is
//     what racing engines of its kind reach (Porsche's 4.2 l flat six: 565 hp and 505 N m, 15.1 bar), and gives 580 N m and 467 kW, 635 CV.
//     At 9,000 rpm its pistons move at 22.9 m/s in the mean, as a Corvette Z06's do.
//   Aero: the wind tunnel's (tools/arete/tunnel): ClA 2.62, CdA 1.14, 44 % on the front, rounded up to 2.7 and 1.15. A rough estimate: the same tunnel
//     reads the 296's drag right and its downforce 45 % low. The front's share is that of the weight too. How
//     it all changes with ride height is the class's, for the tunnel does not settle it.
const cc = 4.994e-3, torque = bar => Math.round(bar * 1e5 * cc / (4 * Math.PI));      // N m from a mean effective pressure
const ARETE = {
  vehicleMass: 1245, driverMass: 80, fuelMass: 15,   // 1,340 kg running with 80 kg driver and ~20 L short-run fuel
  width: 2.05, halfExtents: [1.02, 0.575, 2.33], wheelInertia: 1.6,
  inertia: [1610, 1840, 360], frontWeight: 0.439, cgHeight: 0.415,
  arbF: 52e3, arbR: 56e3,      // the class's rule for its own weight: 49 % of the load transfer in front
  aero: { ClA: 2.7, CdA: 1.15, balance: 0.44 }, activeAero: { ClALow: 2.7, CdALow: 1.15 },
  cylinders: 8, turbo: null,
  torqueCurve: [[0, 4.5], [2000, 8.6], [3000, 10.8], [4000, 12.4], [5000, 13.7], [6000, 14.45], [6500, 14.6], [7000, 14.5], [7500, 14.15], [8000, 13.7], [8500, 13.2], [8750, 12.6], [9000, 11.8]].map(([rpm, bar]) => [rpm, torque(bar)]),
  idleRpm: 1900, launchRpm: 5600, clutchLockRpm: 2700, redline: 8900, limiterRpm: 9000,
  engineInertia: 0.12, engineBrake: [38, 0.0105],
  // First to 110 km/h at 8,800 rpm, sixth to 305: room above the still-air top speed for a tow.
  gears: [2.60, 1.93, 1.537, 1.27, 1.078, 0.937], finalDrive: 4.1,
  shiftUpRpm: 8750, shiftDownBrakeRpm: 8300, shiftDownCoastRpm: 6900, shiftDownPowerRpm: 5900, gearHoldRpm: 8000,
};

export { ARETE };
