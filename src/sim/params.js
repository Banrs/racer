// Car parameter sets: unified fastest-slick specs for the track-only hybrid hypercar (RB17 / LMH)
// and the 2030 Formula 1 car. Both share the same rigid-body, tyre and active-aero physics model.
// Frames: MODEL frame has its origin at the wheelbase midpoint on the ground at static ride height,
// +X right, +Y up, -Z forward. The physics BODY frame has the same axes with its origin at the CG.

import { lerp, saturate, PI, DEG } from '../core/math.js';

const G = 9.81;
const AIR_DENSITY = 1.2;
const SIM_HZ = 360;          // fixed physics rate
// Tyre friction on the track as a share of the dry, per Weather setting (Race's grip option; wet tyres in the rain)
const WEATHER_GRIP = { clear: 1, drying: 0.93, rain: 0.78 };
const RAD_TO_RPM = 30 / PI;

// Estimated full-throttle curve [rpm, N m] for the 4.5 l naturally aspirated V10.
// It produces 546 N m at 13,000 rpm and 756 kW at 14,500 rpm before the electronic cutoff.
// (545 N m from 4.5 l is a bmep of ~15 bar, normal for a naturally aspirated race engine.)
const TORQUE_CURVE = [
  [0, 150], [2000, 215], [4000, 300], [6000, 375], [8000, 440], [10000, 500], [11000, 523], [12000, 540],
  [13000, 546], [14000, 515], [14500, 498], [15000, 472], [15500, 420], [16000, 300],
];

// Car classes. Each class is a list of overrides on the base set below (the base IS the unified fastest-slick
// Le Mans / RB17 hypercar class). classParams(cls) -> override list for makeCarParams(...).
//   lmh: the hybrid hypercar (RB17, Le Mans cars and the prototype)
//   f1:  2030-style Formula 1 car (2026 geometry, 2.1 l turbo V8 + 200 kW MGU-K, 700 kg with driver)
const F1_FLOW_KNEE_RPM = 10500;
const F1_FUEL_POWER = 4500 * 1e6 / 3600;  // 4,500 MJ/h in watts
const F1_PEAK_POWER = F1_FUEL_POWER * 0.4768;

const F1_2030 = {
  carClass: 'f1',
  vehicleMass: 613, driverMass: 82, fuelMass: 5, // operating fluids included, short qualifying run
  inertia: [810, 920, 135], wheelInertia: 1.35,
  length: 5.5, width: 1.9, height: 1.05, halfExtents: [0.95, 0.525, 2.75],
  wheelbase: 3.40, trackF: 1.58, trackR: 1.52, wheelRadius: 0.349,
  frontWeight: 0.45, cgHeight: 0.275,
  // dampers: ~0.4-0.45 of critical in body heave on the 500 kN/m tyre (digressive above 0.09 m/s for kerbs)
  springF: 390e3, springR: 450e3, damperF: 18000, damperR: 21000, damperHigh: 0.35,
  arbF: 85e3, arbR: 55e3, activeSuspension: null,
  bumpF: 0.036, bumpR: 0.042, bumpStopK: 650e3, droop: 0.055,
  rideF: 0.038, rideR: 0.052, tyreRate: 500e3, tyreDamp: 3000,
  tire: {
    treadF: 0.280, treadR: 0.375,
    // Degressive load sensitivity, mu = 2.24 (Fz / 3 kN)^-0.29: crisp low/mid agility while holding 300 km/h
    // to ~6.4g (strictly inside +15-25% vs IRL).
    mu: 2.24, muLongRatio: 1.6625 / 1.7125, rearGrip: 1.02, loadExp: 0.29, slipLoadExp: 0.2, refLoad: 3000,
    peakSlipRatio: 0.10, peakSlipAngle: 0.095, shapeC: 1.32, relaxLat: 0.32,
  },
  aero: {
    // Corner mode: higher DF/mass than 2025 F1 on a 700 kg chassis (~1,338 kg @ 240, ~2,090 kg @ 300; L/D ~3.97).
    ClA: 4.92, CdA: 1.24, balance: 0.445,
    rideSens: 0, pitchSens: 1.2, dragHeight: 0.065,
  },
  activeAero: {
    // FIA straight mode: ~375 km/h solo in normal running (596 kW ICE + 100 kW continuous nominal MGU-K);
    // +100 kW Push-to-Pass reaches ~393 km/h solo and ~402 km/h in a tow.
    ClALow: 2.0, CdALow: 0.91,
    airBrake: false, airBrakeCdA: 0, airBrakeBalance: 0, rate: 5, tau: 0.045,
  },
  // Brake torque at full line pressure: 290 -> 100 km/h in ~80 m with a ~5.7 g peak.
  brakeTorqueF: 4250, brakeTorqueR: 2800, brakeLowPressure: 0.30, brakeFullSpeed: 300 / 3.6,
  handbrakeTorque: 0,
  cylinders: 8,
  turbo: { timeConstant: 0.065, minTorqueFraction: 0.68 },
  // Below the fuel-flow knee the torque knots represent increasing boost and effective BTE.
  powerPlateauRpm: F1_FLOW_KNEE_RPM, powerPlateauWatts: F1_PEAK_POWER,
  torqueCurve: [
    [0, 100], [2700, 153], [4000, 239], [5500, 342], [7000, 430], [8500, 496], [9500, 527],
    [F1_FLOW_KNEE_RPM, F1_PEAK_POWER * RAD_TO_RPM / F1_FLOW_KNEE_RPM],
  ],
  idleRpm: 2700, launchRpm: 7800, clutchLockRpm: 3500, redline: 15000, limiterRpm: 15200,
  engineInertia: 0.045, engineBrake: [12, 0.0026],
  // eighth: the limiter sits just above the Push-to-Pass-in-a-tow speed (~401 km/h at 15,000 rpm)
  gears: [4.48, 3.43, 2.72, 2.25, 1.93, 1.70, 1.51, 1.30], finalDrive: 3.75,
  shiftUpTime: 0.018, shiftDownTime: 0.036, shiftCooldown: 0.08,
  shiftUpRpm: 14800, shiftDownBrakeRpm: 13800, shiftDownCoastRpm: 12100, shiftDownPowerRpm: 11200,
  gearHoldRpm: 13800,
  // 200 kW MGU-K = 100 kW continuous instant nominal PU + 100 kW Push-to-Pass from the 4.0 MJ usable delta-SoC store (40 s P2P).
  // Auto P2P focuses on corner exits & mid-speed acceleration up to 315 km/h (manual Shift / fighting overrides for Vmax overtakes).
  boostPower: 200e3, autoBoostPower: 100e3, autoBoostCutSpeed: 315 / 3.6, motorTorque: 330, motorReduction: 8, boostCapacity: 4.0e6,
  boostReserve: 0.25, regenPower: 200e3,
  partThrottleHarvest: 1,
  liftRegen: 0.60, liftRegenTorque: 430, liftRegenMinSpeed: 10,
  coastFrictionCircle: true,          // engine braking and coast regen yield to the rear tyres' cornering load
  steerLock: 16 * DEG, crawlLock: 0.42, steerRate: 1,
};
const CAR_CLASSES = {
  lmh: { name: 'Le Mans Hypercar', base: { carClass: 'lmh' } },
  f1: { name: 'Formula 1', base: F1_2030 },
};
function classParams(cls) {
  const C = CAR_CLASSES[cls] || CAR_CLASSES.lmh;
  return [C.base];
}

function makeCarParams(...settings) {
  const p = {
    // ---- body
    vehicleMass: 875,                   // kg with operating fluids, before driver and fuel (estimate)
    driverMass: 75, fuelMass: 10,        // kg, solo short-run assumptions
    inertia: [1227, 1344, 352],         // kg m² about X (pitch), Y (yaw), Z (roll), estimated at solo running mass
    length: 4.9, width: 2.0, height: 1.15,
    halfExtents: [1.0, 0.575, 2.45],    // collision box half sizes (x, y, z), centred on the model origin + [0, 0.575, 0]
    wheelbase: 3.10,
    frontWeight: 0.43,                  // static front axle load fraction (mid-engined, rear-drive)
    trackF: 1.66, trackR: 1.62,
    wheelRadius: 0.355,
    cgHeight: 0.30,
    wheelInertia: 1.1,                  // kg m^2 per wheel (tyre, rim, disc)
    // ---- suspension (wheel rates)
    springF: 300e3, springR: 320e3,     // N/m (stiff: the aero load at 360 km/h is ~3x the car's weight)
    damperF: 23750, damperR: 25000,     // N s/m (low-speed): ~0.45 of critical in body heave on the tyres
    damperKnee: 0.09, damperHigh: 0.34, // digressive above the knee (m/s), high-speed ratio
    arbF: 65e3, arbR: 60e3,             // balanced anti-roll stiffness for the unified fastest-slick setup
    // Estimated hydraulic settings. The actuator supports aero load and controls body motion relative to the road.
    activeSuspension: {
      aeroSupport: 0.65, heightGain: 90e3, maxHeave: 4200, // aero fraction, N/m and N per corner
      rollGain: 150e3, maxRollMoment: 2800,                // Nm/rad and Nm across both axles
      // Shift the active roll moment forward during trail braking to preserve rear lateral grip.
      // The passive bars continue to support both axles even at full brake demand.
      rollFront: 0.43, brakeFrontShift: 0.55, driveFrontShift: 0.08, responseTime: 0.09,
    },
    bumpF: 0.032, bumpR: 0.040,         // travel to the bump stop (m)
    bumpStopK: 700e3,
    droop: 0.07,
    strut: 0.25,
    rideF: 0.045, rideR: 0.055,         // static floor clearance (m)
    tyreRate: 500e3,                    // slick radial stiffness (N/m): low-profile racing slicks ~400-550 kN/m
    tyreDamp: 3000,                     // carcass radial damping (N s/m)
    // ---- tyres (unified fastest slick)
    tire: {
      mu: 2.28,                         // fastest warm dry slick, peak at the reference load
      muLongRatio: 1.00,                // longitudinal / lateral peak
      rearGrip: 1.03,                   // wider rear tyres
      loadExp: 0.24,                    // degressive load sensitivity: mu ~ (Fz / refLoad)^-0.24
      slipLoadExp: 0.16,                // peak slip grows with load (cornering stiffness grows less than load)
      refLoad: 3200,
      peakSlipRatio: 0.09,
      peakSlipAngle: 0.098,
      shapeC: 1.32,
      relaxLong: 0.16, relaxLat: 0.36,  // relaxation lengths (m)
      stillDampLong: 18000, stillDampLat: 11000, // standstill bristle damping (N s/m at ref load)
      stillSpeed: 4.0,                  // damping fades out by this contact speed (m/s)
    },
    // ---- aero (real v² closed-wheel ground-effect aero: ~2,080 kg @ 240 km/h, +22% vs RBAT 1,700 kg; L/D ~6.17)
    aero: {
      CdA: 1.24, ClA: 7.65,
      balance: 0.44,                    // front share, calibrated for the solo running mass
      CsA: 3.0,                         // side-force area
      rideSens: 1.2,                    // downforce gain per metre of mean compression
      pitchSens: 0.6,                   // balance shift per metre of front-minus-rear compression
      dragHeight: 0.06,                 // centre of drag above the CG
      sideZ: 0.3, sideHeight: 0.05,     // centre of side force (behind / above the CG)
      draftDrag: 0.32,                  // slipstream: drag lost at full tow
    },
    // ---- active aero (front wing flaps, rear wing, diffuser flaps), one controller per car; see Car._activeAero().
    // trim: 0 = maximum attack (ClA / CdA above), 1 = low-drag straight trim (ClALow / CdALow).
    activeAero: {
      ClALow: 1.9, CdALow: 0.94,        // clean closed-wheel low-drag trim: ~381 km/h ICE, ~401 km/h with manual boost
      lowDragSpeed: 200 / 3.6,          // low-drag trim on straights above this speed
      lowDragTrim: 1.0,
      lowDragLatG: 0.65,                // entry threshold (filtered lateral g)
      lowDragSteerAngle: 0.020,         // entry threshold (physical road-wheel angle, ~1.15 deg)
      lowDragExitLatG: 1.45,            // exit threshold (filtered lateral g) — tolerates straight-line nudges
      lowDragExitSteerAngle: 0.030,     // exit threshold (physical road-wheel angle, ~1.7 deg)
      lowDragEnterTime: 0.12,           // sustained straight condition required to enter low-drag (s)
      lowDragExitTime: 0.14,            // grace window before lateral/steer excursion exits low-drag (s)
      airBrakeSpeed: 120 / 3.6,         // air brake (rear wing to its stall angle) under heavy braking above this speed
      airBrakePedal: 0.45,              //   brake input that starts it (full at 1.0)
      airBrakeCdA: 0.55,                //   extra drag at full air brake
      airBrakeBalance: -0.03,           //   front-share shift at full air brake (rearward: stable under braking)
      rate: 3.0,                        // actuator slew limit (full travel per second): no instant jumps
      tau: 0.05,                        // actuator smoothing time constant (s)
    },
    // ---- brakes
    brakeTorqueF: 5250, brakeTorqueR: 3600,   // N m per wheel at maximum line pressure
    brakeLowPressure: 0.32, brakeFullSpeed: 350 / 3.6, // pedal-force schedule for the simcade driver
    handbrakeTorque: 2600,
    // ---- powertrain
    cylinders: 10,
    torqueCurve: TORQUE_CURVE,
    idleRpm: 3000, launchRpm: 9000, clutchLockRpm: 3600,
    redline: 15000, limiterRpm: 15000,   // Cosworth's published electronic engine-speed limit
    engineInertia: 0.06,
    engineBrake: [25, 0.0075],          // closed-throttle torque: a + b * rpm (N m)
    // Six forward gears. Sixth leaves room for hybrid deployment and a tow above the still-air maximum.
    gears: [5.577, 4.183, 3.264, 2.58, 2.015, 1.62],
    reverseSpeed: 25 / 3.6,             // electric reverse manoeuvring speed, m/s
    finalDrive: 3.0,
    efficiency: 0.93,
    shiftUpTime: 0.024, shiftDownTime: 0.052, shiftCooldown: 0.08,
    shiftUpRpm: 14700, shiftDownBrakeRpm: 13600, shiftDownCoastRpm: 12000, shiftDownPowerRpm: 10000,
    gearHoldRpm: 13000,                 // gearForSpeed(): highest gear that keeps the engine below this
    // Estimated hydraulic clutch capacity (Nm). The axle can differentiate freely through a rolling corner.
    activeDiff: { preload: 45, brakeLock: 210, driveRamp: 0.12, slipLock: 850, responseTime: 0.06 },
    diffViscous: 170,
    // Effective e-motor reduction to the rear axle models low/mid-speed torque fill and electric reverse.
    // Auto deployment focuses on corner exits & mid-speed acceleration up to 315 km/h (manual Shift / fighting overrides for overtakes).
    boostPower: 149e3, autoBoostCutSpeed: 315 / 3.6, // W (~200 hp): 756 kW + 149 kW = ~1,214 hp combined
    motorTorque: 400, motorReduction: 8, // N m on the motor shaft, motor speed / rear axle speed
    boostCapacity: 4.0e6,               // J usable (= 27 s of full deployment)
    boostReserve: 0.25,                 // normal auto strategy preserves this fraction, manual deploy can spend it
    reverseReserve: 0.01,               // protect electric manoeuvring energy when boost is held until empty
    regenPower: 220e3, regenEff: 0.85,
    partThrottleHarvest: 0.9,           // harvests unused V10 capacity on part throttle so hybrid sustains full pace per lap
    // Lift-off regeneration (the coast map): off both pedals the motor harvests at up to this fraction of the
    // generator's power, capped at a rear-axle torque that feels like firm engine braking (~0.1 g); none at a crawl.
    liftRegen: 0.5, liftRegenTorque: 340, liftRegenMinSpeed: 7,
    // ---- steering
    steerLock: 18 * DEG,                // max road-wheel angle: 18 degrees of front lock (rad)
    crawlLock: 0.55,                    // steering help below ~4 m/s: recovery lock (turning circle ~10 m)
    steerSlipGain: 0.2,                 // steering help: full input = grip-limited kinematic angle + this x the peak slip angle
    steerRate: 0.8,                     // the driver's hands: max road-wheel rate (rad/s; ~460 deg/s at a 10:1 steering wheel)
    steerTau: 0.05,                     // and their smoothing lag (s)
    steerTauAI: 0.035,                  // steering lag of the AI drivers' cars (ai.js has its own steering model)
    reverseThrottle: 0.4,               // throttle available in reverse (the brake key at rest selects it)
    tcGain: 5,                          // traction control slip controller: integral gain (per s)
    absGain: 8,                         // ABS slip controller: integral gain (per s)
    absSplit: 1.2,                      // ABS on a split surface: front high-side brake torque at most this x the low side
  };
  for (const overrides of settings) {
    if (!overrides) continue;
    for (const k of Object.keys(overrides)) {
      const v = overrides[k];
      if (v && typeof v === 'object' && !Array.isArray(v)) {
        p[k] = p[k] && typeof p[k] === 'object' && !Array.isArray(p[k]) ? Object.assign(p[k], v) : { ...v };
      } else p[k] = v;
    }
  }
  // ---- unsprung masses and tyre carcass (defaults: wheel, tyre, upright, brakes and half the links per corner)
  p.tire.patchHalf ??= 0.09;                        // half the contact-patch length (m): the tyre envelopes over it
  p.tire.treadF ??= 0.31; p.tire.treadR ??= 0.36;   // tread widths (m) for the envelope across the patch
  // ---- derived
  p.dryTireMu = p.tire.mu;                         // Race scales the live tyre coefficient for weather
  p.mass ??= p.vehicleMass + p.driverMass + p.fuelMass;
  p.unsprungF ??= 0.045 * p.mass; p.unsprungR ??= 0.05 * p.mass;   // kg per corner (~32-48 kg for these cars)
  p.a = p.wheelbase * (1 - p.frontWeight);          // CG to front axle
  p.b = p.wheelbase * p.frontWeight;                // CG to rear axle
  p.cgLocal = [0, p.cgHeight, p.a - p.wheelbase / 2];   // CG in the model frame
  p.wheelRadiusR ??= p.wheelRadius;
  p.wheelLocal = [                                  // wheel centres in the model frame: FL, FR, RL, RR
    [-p.trackF / 2, p.wheelRadius, -p.wheelbase / 2], [p.trackF / 2, p.wheelRadius, -p.wheelbase / 2],
    [-p.trackR / 2, p.wheelRadiusR, p.wheelbase / 2], [p.trackR / 2, p.wheelRadiusR, p.wheelbase / 2],
  ];
  p.staticLoadF = p.mass * G * p.frontWeight / 2;
  p.staticLoadR = p.mass * G * (1 - p.frontWeight) / 2;
  p.ratios = p.gears.map((g) => g * p.finalDrive);
  return p;
}

// Full-throttle engine torque (N m) at rpm.
function engineTorque(p, rpm) {
  if (rpm >= p.powerPlateauRpm) return p.powerPlateauWatts * RAD_TO_RPM / rpm;
  const c = p.torqueCurve;
  if (rpm <= c[0][0]) return c[0][1];
  for (let i = 1; i < c.length; i++) {
    if (rpm <= c[i][0]) {
      const a = c[i - 1], b = c[i];
      return lerp(a[1], b[1], (rpm - a[0]) / (b[0] - a[0]));
    }
  }
  return c[c.length - 1][1];
}

// Full e-motor torque referred to the axle before transmission losses, at axle speed in rad/s.
function motorAxleTorque(p, axleSpeed, power = p.boostPower) {
  return Math.min(p.motorTorque * p.motorReduction, power / Math.max(1, Math.abs(axleSpeed)));
}

// The virtual driver releases line pressure as speed and aerodynamic loading fall. The pedal
// requests a fraction of this envelope. Physical wheel slip and caliper limits still apply.
function brakePressureAt(p, speed) {
  return p.brakeLowPressure + (1 - p.brakeLowPressure) * saturate((speed / p.brakeFullSpeed) ** 2);
}

// A half pedal requests 65% pressure, leaving travel for trail braking on keys or an analogue pedal.
function brakePedalDemand(pedal) {
  return pedal * (1 + 0.6 * (1 - pedal));
}

// Best full-throttle drive force at the rear wheels for a road speed (N), over all gears, plus the electric motor at
// motorPower (W). Used by speed profiles.
function driveForceAt(p, v, motorPower) {
  const radius = p.wheelRadiusR ?? p.wheelRadius;
  let best = 0;
  for (let g = 0; g < p.ratios.length; g++) {
    let rpm = (v / radius) * p.ratios[g] * RAD_TO_RPM;
    if (rpm > p.redline || rpm >= p.limiterRpm) continue;
    if (rpm < p.launchRpm && g === 0) rpm = p.launchRpm;      // slipping clutch off the line
    const T = engineTorque(p, rpm);
    const f = T * p.ratios[g] * p.efficiency / radius;
    if (f > best) best = f;
  }
  return best + (motorPower ? motorAxleTorque(p, v / radius, motorPower) * p.efficiency / radius : 0);
}

// Lift and drag areas (m^2) at active-aero trim 0..1 (0 = corner / attack, 1 = straight / low-drag).
const aeroClA = (p, trim) => p.activeAero.ClALow + (1 - trim) * (p.aero.ClA - p.activeAero.ClALow);
// Profile drag changes with actuator angle; induced component falls faster as load trims off.
const aeroCdA = (p, trim) => p.activeAero.CdALow + (p.aero.CdA - p.activeAero.CdALow) * (1 - trim) * (1 - 0.6 * trim);
// Steady-state corner-mode downforce (N) and drag (N) at speed v. Used by speed profiles and assists.
function aeroDownforce(p, v) { return 0.5 * AIR_DENSITY * v * v * p.aero.ClA; }
function aeroDrag(p, v) { return 0.5 * AIR_DENSITY * v * v * p.aero.CdA; }

// Lowest gear (1-based) that keeps the engine below p.gearHoldRpm at a road speed.
function gearForSpeed(p, v) {
  const radius = p.wheelRadiusR ?? p.wheelRadius;
  for (let g = 0; g < p.ratios.length; g++) {
    const rpm = (v / radius) * p.ratios[g] * RAD_TO_RPM;
    if (rpm < p.gearHoldRpm) return g + 1;
  }
  return p.ratios.length;
}

export { G, AIR_DENSITY, SIM_HZ, WEATHER_GRIP, RAD_TO_RPM, F1_2030, classParams, makeCarParams, engineTorque, motorAxleTorque, brakePressureAt, brakePedalDemand, driveForceAt, aeroClA, aeroCdA, aeroDownforce, aeroDrag, gearForSpeed };
