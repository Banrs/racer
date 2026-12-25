// Car parameter set: the RB17, a track-only hybrid hypercar on its qualifying slick (a race's other sets of
// tyres scale it: compound.js).
// 875 kg vehicle before driver and fuel (965 kg running), naturally aspirated 4.5 l V10 (1,000 hp, 746 kW,
// 15,000 rpm) plus a 200 hp (149 kW) electric motor inside the gearbox, rear-wheel drive through a six-speed
// sequential box, 1,200 hp combined as published; ground-effect aero with active trim: over its own 965 kg running weight by
// 120 mph (optimistically 1,280 kg there), 1,800 kg at 240 km/h (real car: ~1,700 kg), then the fixed wing setting carries it
// to 2,000 kg at ~253 km/h, held there above that (see activeAero).
// Frames: MODEL frame has its origin at the wheelbase midpoint on the ground at static ride height,
// +X right, +Y up, -Z forward. The physics BODY frame has the same axes with its origin at the CG.

import { lerp, saturate, PI, DEG } from '../core/math.js';

const G = 9.81;
const AIR_DENSITY = 1.2;
const SIM_HZ = 360;          // fixed physics rate
const RAD_TO_RPM = 30 / PI;

// Estimated full-throttle curve [rpm, N m] for the 4.5 l naturally aspirated V10.
// It produces 538 N m at 13,000 rpm and the published 1,000 hp (746 kW) at 14,500 rpm before the electronic cutoff.
// (538 N m from 4.5 l is a bmep of ~15 bar, normal for a naturally aspirated race engine.)
const TORQUE_CURVE = [
  [0, 148], [2000, 212], [4000, 296], [6000, 370], [8000, 434], [10000, 493], [11000, 516], [12000, 532],
  [13000, 538], [14000, 508], [14500, 491], [15000, 465], [15500, 414], [16000, 296],
];

// Car classes. Each class is a set of overrides on the base set below (the base IS the track hypercar, the RB17).
// classParams(cls) -> the class's overrides for makeCarParams(base, ...).
//   track: the track hypercar on its qualifying slick, the base set as it is
//   lmh: the Ferrari 499P without Balance of Performance. Values in LMH.
//   f1:  2030 Formula 1 car — values in F1_2030. Dimensions come from the 3D model (the 2026 SF-26); the rest follows
//        the FIA's 2030 framework (Nov 2026: 2.1 l turbo V8 on sustainable fuel, limited hybrid, a lighter car) with
//        the 2026 active-aero principles. Simcade-optimistic: 850 hp ICE, a 200 kW MGU-K (100 kW always, +100 kW
//        push-to-pass), 625 kg without the driver (715 kg running), as the FIA hoped, a little under 2025 downforce; it
//        laps Spa in ~1:36.6 race trim (~1:34.9 hotlap), ~0.9 s quicker than the RB17, lighter but with less downforce for its weight below ~270 km/h.
//   gt3: a GT3 car at its homologated power and weight, no balance of performance. Values in GT3.
const F1_FLOW_KNEE_RPM = 10500;
// Automatic deployment thresholds (Car._autoDeploy): a spot must buy this lap time (s/MJ) to get energy. The line
// ranks the lap's full-throttle spots by that value and takes the best ones for the budget: raceHarvest is the steady
// harvest (battery joules per metre of the line's braking), hotlapRegen the whole one-lap store plus harvest.
// deploy.value and lap are the fallback feedback thresholds when a line is not available.
const DEPLOY_VALUE = 0.5, DEPLOY_LAP = 0.02;
const F1_FUEL_POWER = 4787 * 1e6 / 3600;  // 4,787 MJ/h in watts
const F1_PEAK_POWER = F1_FUEL_POWER * 0.4768;  // 634 kW (850 hp) above the fuel-flow knee

const F1_2030 = {
  carClass: 'f1',
  vehicleMass: 625, driverMass: 80, fuelMass: 10, // operating fluids included: 715 kg running; ~13 L short qualifying fuel
  inertia: [810, 920, 135], wheelInertia: 1.35,
  width: 1.9, halfExtents: [0.95, 0.525, 2.75],
  wheelbase: 3.40, trackF: 1.58, trackR: 1.52, wheelRadius: 0.349,
  frontWeight: 0.45, cgHeight: 0.275,
  // dampers: ~0.4-0.45 of critical in body heave on the 500 kN/m tyre (digressive above 0.09 m/s for kerbs)
  springF: 390e3, springR: 450e3, damperF: 18000, damperR: 21000, damperHigh: 0.35,
  arbF: 85e3, arbR: 55e3, activeSuspension: null,
  bumpF: 0.036, bumpR: 0.042, bumpStopK: 650e3, droop: 0.055,
  rideF: 0.038, rideR: 0.052, tyreRate: 500e3, tyreDamp: 3000,
  tire: {
    treadF: 0.280, treadR: 0.375,
    // Degressive load sensitivity, mu = 2.32 (Fz / 3 kN)^-0.26. Calibrated against the 2020 and 2025 Spa pole laps
    // (TracingInsights acceleration channel, sustained peak per limit corner, each corner's speed and LiDAR camber):
    // the real cars' corner g scales with speed the way this tyre and aero do, so one multiplier holds everywhere; the
    // car is ~5% over the faster of the two at each corner. Flat-road steady limit: 2.65 g at 80 km/h, 3.6 g at 150,
    // 4.55 g at 200, 5.7 g at 250, 6.85 g at 300. On track camber adds to it (La Source's ~5 deg: ~+30%).
    // Longitudinal/lateral ratio from the Oxford slick at 3 kN.
    mu: 2.32, muLongRatio: 1.6625 / 1.7125, rearGrip: 1.02, loadExp: 0.26, slipLoadExp: 0.2, refLoad: 3000,
    // Traction peak at launch loads (see tire.js driveRatio): 0-100 km/h 1.90 s from rest, 1.68 s with 1 ft rollout
    // (real estimates 2.4-2.8 s; grip-limited, so a simcade-quick launch that stays traction-bound).
    muDriveRatio: 0.885, driveLoad: [2900, 3300],
    peakSlipRatio: 0.10, peakSlipAngle: 0.095, shapeC: 1.32, relaxLat: 0.32,
  },
  aero: {
    // Corner mode. The 2025 car's lift area is ~5.0 m² and the 2026 rules cut downforce ~30 % (~3.5 m²); the 2030 car
    // is 10 % under the 2025 level, 4.32 m² (5 % off the 4.56 of the last pass), after four years of development
    // (simcade-optimistic) and cleaner, at L/D 3.6. Below ~270 km/h it carries less for its weight than the RB17; with no
    // tyre-protection cap it keeps building load above that, so it out-corners the RB17 in the fastest corners.
    ClA: 4.32, CdA: 1.2, balance: 0.445,
    rideSens: 0, pitchSens: 1.2, dragHeight: 0.065,
  },
  activeAero: {
    // Straight mode at 0.95 m², ClA 3.2 (~26 % less downforce and ~21 % less drag than corner mode): terminal speed
    // ~376 km/h solo in normal running (634 kW ICE + 100 kW nominal MGU-K; ~358 on the engine alone), ~393 with
    // push-to-pass (+100 kW); a tow adds.
    holdKg: null, ClALow: 3.2, CdALow: 0.95,
    airBrakeCdA: 0, rate: 5, tau: 0.045,
  },
  // Brake torque at full line pressure: 300 -> 120 km/h in ~66 m and 300 -> 100 km/h in ~72 m in a straight line
  // (simulation, ABS and full downforce): ~4.5 g average, softened to 4800/3200 from 5300/3495 so it is under 70 m,
  // not near 60 (still optimistic beside the 2025 Spa poles' 77-84 m into the Bus Stop, which includes trail braking).
  // The driver's pressure follows the grip available, mu (mg + q ClA): at rest that is ~0.3 of the 300 km/h value.
  brakeTorqueF: 4800, brakeTorqueR: 3200, brakeLowPressure: 0.30, brakeFullSpeed: 300 / 3.6,
  handbrakeTorque: 0,
  // AI braking: the share of the tyres' peak the best AI plans with (RacingLine profiles), well under 0.9: past it the
  // light car steps out turning in under brakes (the Bus Stop), more so in traffic. In traffic it keeps its brakes up to near full lock (it
  // needs them not to run into the car ahead, and stays straight).
  aiLimit: { brake: 0.85, trafficLockTaper: 0, grip: 1 },
  cylinders: 8,
  turbo: { timeConstant: 0.065, minTorqueFraction: 0.68 },
  // Below the fuel-flow knee the torque knots represent increasing boost and effective BTE.
  powerPlateauRpm: F1_FLOW_KNEE_RPM, powerPlateauWatts: F1_PEAK_POWER,
  torqueCurve: [
    [0, 106], [2700, 163], [4000, 254], [5500, 364], [7000, 457], [8500, 528], [9500, 561],
    [F1_FLOW_KNEE_RPM, F1_PEAK_POWER * RAD_TO_RPM / F1_FLOW_KNEE_RPM],
  ],
  idleRpm: 2700, launchRpm: 7800, clutchLockRpm: 3500, redline: 15000, limiterRpm: 15200,
  engineInertia: 0.045, engineBrake: [12, 0.0026],
  // eighth: the limiter sits just above the Overtake-in-a-tow speed (~401 km/h at 15,000 rpm), so it never caps the car
  gears: [4.48, 3.43, 2.72, 2.25, 1.93, 1.70, 1.51, 1.30], finalDrive: 3.75,
  shiftUpTime: 0.018, shiftDownTime: 0.036, shiftCooldown: 0.08,
  shiftUpRpm: 14800, shiftDownBrakeRpm: 13800, shiftDownCoastRpm: 12100, shiftDownPowerRpm: 11200,
  gearHoldRpm: 13800,
  // Store: 5.5 MJ usable, between the pre-2026 cars (4 MJ, 120 kW MGU-K) and the 2026 rules (~9 MJ a lap through a
  // 350 kW MGU-K), interpolated for this car's 200 kW. No reserve: the automatic map (deploy) manages the charge.
  boostPower: 200e3, autoBoostPower: 100e3, motorTorque: 330, motorReduction: 8, boostCapacity: 5.5e6,
  regenPower: 200e3,
  // Part-throttle harvesting: below full throttle the MGU-K (200 kW) charges from the ICE power the driver leaves
  // unused (capped by the MGU-K rating and the store). The auto map deploys only near full throttle.
  partThrottleHarvest: true,
  deploy: { value: DEPLOY_VALUE, lap: DEPLOY_LAP, reserve: 0.12, hotlapRegen: 1.82, raceHarvest: 5350 },
  liftRegen: 0.60, liftRegenTorque: 430, liftRegenMinSpeed: 10,
  coastFrictionCircle: true,          // engine braking and coast regen yield to the rear tyres' cornering load
  steerLock: 16 * DEG, crawlLock: 0.42, steerRate: 1,
};
// A GT3 car as homologated, before any balance of performance: the Ferrari 296 GT3 with no ballast, power cut or
// ride-height limit. Where each value comes from:
//   Published (Ferrari): 1,250 kg dry; 2,992 cc 120-degree twin-turbo V6, no hybrid; 600 CV at 7,250 rpm, 710 N m at
//     5,500 rpm; six-speed transverse sequential, rear-wheel drive; 2,660 mm wheelbase; 400 / 332 mm discs; 30/68-18, 31/71-18 tyres.
//   Rules (FIA Group GT3): a mechanical limited-slip differential only; fixed wings.
//   Aero (CFD of a 3D-scanned 296 GT3: Uderzo and Ugolini, Politecnico di Milano, 2025, figures 8, 12 and 13, half the
//     car, doubled here): SCz 3.1 to 3.2 m2 and SCx 1.15 to 1.2 m2 at 65 mm ride height front and rear, and about 6 % more
//     downforce per 10 mm lower; the top of both ranges is used. The authors put the uncertainty at ~10 % on lift and warn against real-world prediction.
//   Tyre: no measured data for a GT3 slick is public, so its grip is worked out from real laps. This car in balance-of-
//     performance trim (1,345 to 1,360 kg, 540 to 600 CV) matches the real 296 GT3's best laps with mu 1.77 to 1.88 at Spa
//     (2:15.8, 2025 24 Hours) and 1.66 to 1.75 on the 24-hour Nuerburgring (8:10.3, 2026 qualifiers). mu 1.76 is where the
//     two meet, inside the 1.4 to 1.8 usually given for racing slicks.
//   Estimates: gear ratios, spring and damper rates, weight split, centre of gravity, inertias, aero balance, brakes.
const GT3 = {
  carClass: 'gt3',
  vehicleMass: 1275, driverMass: 80, fuelMass: 15,      // (dry plus oil and water) 1,370 kg running; ~20 L short-run fuel (104 L tank)
  inertia: [1750, 1900, 480], wheelInertia: 1.6,
  width: 2.05, halfExtents: [1.025, 0.575, 2.36],
  wheelbase: 2.66, trackF: 1.68, trackR: 1.67, wheelRadius: 0.340, wheelRadiusR: 0.3515,
  frontWeight: 0.425, cgHeight: 0.40,
  // Passive springs and dampers: ~4 Hz on the wheel rates, ~0.4 of critical in heave on the tyres.
  springF: 185e3, springR: 195e3, damperF: 12500, damperR: 13500, damperHigh: 0.38,
  // Roll bars by the usual set-up rule: the front takes 5 points more of the load transfer than its share of the weight (47.5 %). Stiffer
  // in front (66 / 42) it lifted its inside front wheel and understeered.
  arbF: 48e3, arbR: 60e3, activeSuspension: null,
  bumpF: 0.040, bumpR: 0.050, bumpStopK: 450e3, droop: 0.075,
  rideF: 0.065, rideR: 0.065, tyreRate: 330e3, tyreDamp: 2600,
  unsprungF: 50, unsprungR: 55,
  tire: {
    treadF: 0.30, treadR: 0.31,
    mu: 1.76, muLongRatio: 1.00, rearGrip: 1.02, loadExp: 0.12, slipLoadExp: 0.15, refLoad: 3400,
    muDriveRatio: 0.88, driveLoad: [5200, 6000],
    peakSlipRatio: 0.10, peakSlipAngle: 0.105, shapeC: 1.30, relaxLat: 0.42,
  },
  // ~940 kg of downforce at 250 km/h, about 290 km/h flat out on the level. The front's share is its share of the weight, so the balance
  // stays the same as the speed rises.
  aero: { ClA: 3.2, CdA: 1.2, balance: 0.425, rideSens: 6, pitchSens: 0.8, dragHeight: 0.10, sideHeight: 0.10 },
  activeAero: { holdKg: null, ClALow: 3.2, CdALow: 1.2, lowDragTrim: 0, lowDragLatG: 0, airBrakeCdA: 0 },
  // Steel discs and ABS. The downforce is a smaller share of the grip than a prototype's, so less pressure comes off.
  // 300->120 km/h takes ~110 m and 300->100 ~118 m on a straight (~2.6 g average); the Arete inherits this package (~112 m).
  // 66 % in front, for the load there while it stops at 1.9 to 2.5 g (69 to 71 %): without ABS the fronts just lock first.
  brakeTorqueF: 4750, brakeTorqueR: 2500, brakeLowPressure: 0.58, brakeFullSpeed: 280 / 3.6,
  handbrakeTorque: 2400,
  // (a little less than the prototype's: planned at 0.90 the rivals turn in on tyres past their peak, and are slower)
  aiLimit: { brake: 0.85, trafficLockTaper: 0.4, grip: 1.0 },
  cylinders: 6,
  turbo: { timeConstant: 0.18, minTorqueFraction: 0.55 },
  // 710 N m at 5,500 rpm and 600 CV (441 kW) at 7,250 rpm; the points between are estimates.
  torqueCurve: [
    [0, 150], [2000, 330], [3000, 490], [4000, 630], [4750, 695], [5500, 710], [6000, 680], [6500, 640], [7000, 601],
    [7250, 581.3], [7500, 555], [8000, 490],
  ],
  idleRpm: 1700, launchRpm: 5000, clutchLockRpm: 2400, redline: 7900, limiterRpm: 8000,
  engineInertia: 0.13, engineBrake: [35, 0.010],
  // First to ~105 km/h, sixth to ~300: room above the still-air top speed for a tow.
  gears: [2.50, 1.85, 1.47, 1.21, 1.03, 0.895], finalDrive: 3.9, efficiency: 0.92,
  shiftUpTime: 0.05, shiftDownTime: 0.085, shiftCooldown: 0.11,
  shiftUpRpm: 7650, shiftDownBrakeRpm: 7300, shiftDownCoastRpm: 6000, shiftDownPowerRpm: 5200, gearHoldRpm: 7000,
  // A ramp-and-plate limited-slip differential: preload and torque sensing, nothing electronic.
  activeDiff: { preload: 80, brakeLock: 150, driveRamp: 0.35, slipLock: 0, responseTime: 0.02 }, diffViscous: 100,
  // No hybrid: no motor, nothing harvested, and the store is never used (boostCapacity only keeps its share a number).
  boostPower: 0, motorTorque: 0, regenPower: 0, liftRegen: 0, liftRegenTorque: 0, boostCapacity: 1,
  steerLock: 22 * DEG, crawlLock: 0.5,
};
// The Ferrari 499P without Balance of Performance: the race car, body and tyres as homologated, with what the balance holds back
// given free. Nothing is taken from another car. Stated figures (weight, engine, motor) stand as they are; the unknown ones are rounded up a
// little: 4.8 m2 at 1.02, mu 2.0, the store. That is some 3 % of a lap of Spa (1:51.8 as below, 1:48 to 1:49 as set). Where each comes from:
//   Check: held to its trim for Spa 2025 (1,057 kg, 489 kW, no motor below 190 km/h) this car laps Spa in 1:59.7; its pole was 1:59.617.
//   Weight: 1,030 kg without driver and fuel, the class minimum, with no balance weight on top.
//   Engine: the 2,992 cc twin-turbo 120-degree V6 without its power cap, as Ferrari sells it in the F80: 900 cv (662 kW) at
//     8,750 rpm, 850 N m at 5,500, revving to 9,000 with the limiter at 9,200. (The race car may put down 500 kW, motor included;
//     Ferrari's own 499P outside the rules, the Modificata, gives customers 520 kW and 640 kW for seven seconds.)
//   Motor: the race car's 200 kW and 373 N m on the front axle, at any speed, as on the Modificata.
//   Aero: 4.25 m2 of downforce area at a lift-to-drag ratio of about 4.1, the top of the rules' window (Racecar Engineering). The body
//     is homologated, not balanced, and the class allows no moving wings.
//   Tyre: Michelin's, 29/71-18 in front and 34/71-18 behind; mu 1.91 by the check above.
//   Store: 8 MJ, what the highest hybrid class at Le Mans (LMP1) could spend in a lap, and about the F80's battery (2.28 kWh); the
//     499P's own is not published. Braking refills some 3 MJ of it a lap.
//   Estimates: weight split, centre of gravity, inertias, springs, dampers, aero balance, brakes, gear ratios.
const LMH = {
  carClass: 'lmh',
  vehicleMass: 1030, driverMass: 80, fuelMass: 14,     // 1,124 kg running; ~19 L short-run fuel (90 L tank)
  inertia: [1380, 1510, 395], wheelInertia: 1.25,
  frontWeight: 0.48, cgHeight: 0.31,
  springF: 330e3, springR: 345e3, damperF: 23500, damperR: 24500, damperHigh: 0.34,
  arbF: 85e3, arbR: 56e3, activeSuspension: null,
  bumpF: 0.036, bumpR: 0.044, rideF: 0.050, rideR: 0.055, tyreRate: 500e3,
  tire: {
    treadF: 0.29, treadR: 0.34,
    mu: 2.00, muLongRatio: 1.00, rearGrip: 1.00, loadExp: 0.13, slipLoadExp: 0.15, refLoad: 3200,
    muDriveRatio: 0.895, driveLoad: [4200, 4800],
    peakSlipRatio: 0.087, peakSlipAngle: 0.096, shapeC: 1.32, relaxLat: 0.37,
  },
  aero: { ClA: 4.8, CdA: 1.02, balance: 0.465, rideSens: 2, pitchSens: 0.6, dragHeight: 0.08 },
  activeAero: { holdKg: null, ClALow: 4.8, CdALow: 1.02, lowDragTrim: 0, lowDragLatG: 0, airBrakeCdA: 0 },
  // Carbon discs, by wire on all four wheels beside the motor's harvest. The pressure follows the grip, mu (mg + q ClA).
  // Tyre-limited: 300 -> 120 km/h in ~80 m and 300 -> 100 km/h in ~87 m on a straight (~3.6 g average), optimistic
  // beside the real Hypercars' ~3 g peak; more caliper torque does not shorten it. (Checked; no flag.)
  brakeTorqueF: 6900, brakeTorqueR: 4400, brakeLowPressure: 0.33, brakeFullSpeed: 300 / 3.6,
  aiLimit: { brake: 0.90, trafficLockTaper: 0.4, grip: 1.0 },
  cylinders: 6,
  turbo: { timeConstant: 0.16, minTorqueFraction: 0.55 },
  torqueCurve: [
    [0, 150], [2000, 350], [3500, 640], [4500, 780], [5500, 850], [6500, 838], [7500, 800], [8250, 760], [8750, 722], [9000, 690], [9200, 640],
  ],
  idleRpm: 2000, launchRpm: 5400, clutchLockRpm: 2800, redline: 9000, limiterRpm: 9200,
  engineInertia: 0.10, engineBrake: [32, 0.010],
  // First to ~118 km/h, seventh to ~370.
  gears: [2.75, 2.03, 1.605, 1.325, 1.13, 0.99, 0.88], finalDrive: 3.7, efficiency: 0.93,
  shiftUpTime: 0.04, shiftDownTime: 0.085, shiftCooldown: 0.10,
  shiftUpRpm: 8850, shiftDownBrakeRpm: 8200, shiftDownCoastRpm: 6800, shiftDownPowerRpm: 6100, gearHoldRpm: 7900,
  activeDiff: { preload: 80, brakeLock: 150, driveRamp: 0.30, slipLock: 0, responseTime: 0.02 }, diffViscous: 110,
  motorAxle: 'front', boostPower: 200e3, regenPower: 200e3, motorTorque: 373, motorReduction: 8, boostCapacity: 8.0e6,
  deploy: { value: DEPLOY_VALUE, lap: DEPLOY_LAP, reserve: 0.12, hotlapRegen: 1.44, raceHarvest: 2000 },
  liftRegenTorque: 300,
  steerLock: 19 * DEG,
};
const CLASS_PARAMS = { track: { carClass: 'track' }, lmh: LMH, f1: F1_2030, gt3: GT3 };
const classParams = (cls) => CLASS_PARAMS[cls] || CLASS_PARAMS.lmh;

function makeCarParams(...settings) {
  const p = {
    // ---- body
    vehicleMass: 875,                   // kg before driver and fuel (claimed: under 900 kg); 965 kg running
    driverMass: 80, fuelMass: 10,        // kg, solo short-run assumptions (~13 L)
    inertia: [1227, 1344, 352],         // kg m² about X (pitch), Y (yaw), Z (roll), estimated at solo running mass
    width: 2.0,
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
    arbF: 75e3, arbR: 55e3,             // anti-roll coupling in N per metre of differential travel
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
    // ---- tyres: the qualifying slick (Michelin's supervised fastest compound, the one the car is tuned around: the
    // Soft of compound.js)
    tire: {
      // Chosen for the pace Red Bull's own simulation gives the car: more than two seconds under the McLarens' 1:40.5 at Spa (2025);
      // the AI's race lap here is ~1:37.4 (hotlap ~1:35.4). At the same load it is 15 % more than Michelin's Hypercar slick (LMH race trim, 1.91), which
      // this one is said to be close to. The F1 tyre's 2.32 falls off faster with load: at 7.6 kN it has 1.84, this one 1.98.
      mu: 2.22,                         // warm dry quali slick, lateral peak at the reference load
      muLongRatio: 1.00,                // estimated longitudinal / lateral peak
      // traction peak at launch loads: 0-100 km/h 2.0 s from rest (RB17 claim: under 2.3 s)
      muDriveRatio: 0.895, driveLoad: [4450, 5000],
      rearGrip: 1.03,                   // wider rear tyres
      loadExp: 0.13,                    // degressive load sensitivity: mu ~ (Fz / refLoad)^-0.13
      slipLoadExp: 0.15,                // peak slip grows with load (cornering stiffness grows less than load)
      refLoad: 3200,
      treadF: 0.31, treadR: 0.36,       // tread widths, and half the contact patch's length (m): the tyre envelopes over them
      patchHalf: 0.09,
      peakSlipRatio: 0.085,
      peakSlipAngle: 0.095,
      shapeC: 1.32,                     // a sharper limit than a race slick
      relaxLong: 0.16, relaxLat: 0.36,  // relaxation lengths (m)
      stillDampLong: 18000, stillDampLat: 11000, // standstill bristle damping (N s/m at ref load)
      stillSpeed: 4.0,                  // damping fades out by this contact speed (m/s)
    },
    // ---- aero: 1,800 kg downforce at 240 km/h, extrapolated to 2,000 kg at ~253 km/h; L/D 5.1 full attack, 16:1 marginal lift/drag over low-drag trim
    aero: {
      CdA: 1.44, ClA: 7.36,
      balance: 0.425,                   // estimated front share, calibrated for the solo running mass
      CsA: 3.0,                         // side-force area (m^2: per radian of sideslip, and flat sideways)
      rideSens: 1.2,                    // downforce gain per metre of mean compression
      pitchSens: 0.6,                   // balance shift per metre of front-minus-rear compression
      dragHeight: 0.06,                 // centre of drag above the CG
      sideZ: 0.3, sideHeight: 0.05,     // centre of side force (behind / above the CG)
      draftDrag: 0.32,                  // slipstream: drag lost at full tow
    },
    // ---- active aero (front wing flaps, rear wing, diffuser flaps); trim 0 = max attack, 1 = low drag (Car._activeAero)
    activeAero: {
      // Reports (Newey, 2024; Gray, 2026): the wings start to give way at about 150 km/h, it carries its own weight by 120 mph
      // (193 km/h) and peaks at about 1.7 t at 150 mph. Optimistically we keep a third more than the 965 kg running mass, 1,280 kg,
      // at 120 mph (the full wing gives 1,295 kg there), reach 1,800 kg at 235 km/h (1,869 kg by 240), and cap at the original
      // 2,000 kg at ~253 km/h. The lift area is a monotone cubic Hermite curve through those anchors, flat at the start of trim
      // and tangent to the 1/v² hold at the cap, as a real continuous aero map is; below 150 km/h the full wing gives 782 kg at 150.
      trimFrom: 150 / 3.6, trimAt: 120 * 0.44704, trimKg: 1280,
      holdKg: 1800, holdSpeed: 235 / 3.6, holdMaxKg: 2000, capSpeed: 240 / 3.6 * Math.sqrt(2000 / 1800),
      ClALow: 1.9, CdALow: 1.10,        // low-drag trim (~365 km/h V10 alone, ~389 km/h with motor)
      lowDragSpeed: 200 / 3.6,          // low-drag trim on straights: above this speed, flat out, wheel straight
      lowDragTrim: 1.0,                 //   how far the straight-line trim goes
      // lateral g above which the wings stay at (or return to) the hold trim. Even fully trimmed the car holds over twice
      // this at 300 km/h, so the gentle kinks (Kemmel, the run to Blanchimont) are taken in low drag
      lowDragLatG: 1.5,
      lowDragSteer: 0.12,               //   steering input above which likewise
      airBrakeSpeed: 120 / 3.6,         // air brake (rear wing to its stall angle) under heavy braking above this speed
      airBrakePedal: 0.45,              //   brake input that starts it (full at 1.0)
      airBrakeCdA: 0.55,                //   extra drag at full air brake (0: the car has none)
      airBrakeBalance: -0.03,           //   front-share shift at full air brake (rearward: stable under braking)
      rate: 3.0,                        // actuator slew limit (full travel per second): no instant jumps
      tau: 0.05,                        // actuator smoothing time constant (s)
    },
    // ---- brakes
    // N m per wheel at maximum line pressure, with full pressure down to 300 km/h: 300-120 km/h takes ~76 m in a
    // straight line and 300-100 ~83 m (~3.9 g average), optimistic beside the 2025 Spa F1 poles' 77-84 m into the Bus Stop.
    brakeTorqueF: 5300, brakeTorqueR: 3620,
    brakeLowPressure: 0.32, brakeFullSpeed: 300 / 3.6, // estimated pedal-force schedule for the simcade driver
    handbrakeTorque: 2600,
    // AI braking/cornering limits for RacingLine profiles and traffic lock taper.
    aiLimit: { brake: 0.90, trafficLockTaper: 0.4, grip: 1.02 },
    // ---- powertrain
    cylinders: 10,
    torqueCurve: TORQUE_CURVE,
    idleRpm: 3000, launchRpm: 9000, clutchLockRpm: 3600,
    redline: 15000, limiterRpm: 15000,   // Cosworth's published electronic engine-speed limit
    engineInertia: 0.06,
    engineBrake: [25, 0.0075],          // closed-throttle torque: a + b * rpm (N m)
    // Six forward gears. Sixth leaves room for tyre slip and a tow above the still-air maximum.
    gears: [5.577, 4.183, 3.264, 2.58, 2.015, 1.70],
    reverseSpeed: 25 / 3.6,             // reverse: throttle fades out as the car reaches this (m/s)
    finalDrive: 3.0,
    efficiency: 0.93,
    shiftUpTime: 0.05, shiftDownTime: 0.085, shiftCooldown: 0.09,
    shiftUpRpm: 14700, shiftDownBrakeRpm: 13600, shiftDownCoastRpm: 12000, shiftDownPowerRpm: 10000,
    gearHoldRpm: 13000,                 // gearForSpeed(): highest gear that keeps the engine below this
    // Estimated hydraulic clutch capacity (Nm). The axle can differentiate freely through a rolling corner.
    activeDiff: { preload: 45, brakeLock: 210, driveRamp: 0.12, slipLock: 850, responseTime: 0.06 },
    diffViscous: 170,
    // Effective e-motor reduction to the rear axle models torque fill.
    // Reduction, torque envelope and store capacity are estimates. Motor speed follows the axle during shifts.
    motorAxle: 'rear',                  // the axle the motor drives and harvests from: 'rear' (in the gearbox) or 'front'
    boostPower: 149.1e3,                // W (200 hp): 1,200 hp with the V10
    motorTorque: 400, motorReduction: 8, // N m on the motor shaft, motor speed / rear axle speed
    boostCapacity: 5.0e6,               // J usable (= 34 s of full deployment; derived, not published)
    // Automatic deployment (Car._autoDeploy): spends a joule where it buys the most lap time, more freely the fuller the
    // store (value: the s/MJ a spot must be worth with the store half full). No reserve; manual boost can empty it.
    deploy: { value: DEPLOY_VALUE, lap: DEPLOY_LAP, reserve: 0.12, hotlapRegen: 1.27, raceHarvest: 1700 },
    regenPower: 149.1e3, regenEff: 0.82,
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
    for (const [k, v] of Object.entries(overrides || {})) p[k] = v && typeof v === 'object' && !Array.isArray(v) ? { ...p[k], ...v } : v;
  }
  // ---- derived
  p.mass = p.vehicleMass + p.driverMass + p.fuelMass;
  // (kg per corner, ~32-48 for these cars: wheel, tyre, upright, brakes and half the links)
  p.unsprungF ??= 0.045 * p.mass; p.unsprungR ??= 0.05 * p.mass;
  p.a = p.wheelbase * (1 - p.frontWeight);          // CG to front axle
  p.b = p.wheelbase * p.frontWeight;                // CG to rear axle
  p.cgLocal = [0, p.cgHeight, p.a - p.wheelbase / 2];   // CG in the model frame
  p.wheelRadiusR ??= p.wheelRadius;
  p.wheelLocal = [                                  // wheel centres in the model frame: FL, FR, RL, RR
    [-p.trackF / 2, p.wheelRadius, -p.wheelbase / 2], [p.trackF / 2, p.wheelRadius, -p.wheelbase / 2],
    [-p.trackR / 2, p.wheelRadiusR, p.wheelbase / 2], [p.trackR / 2, p.wheelRadiusR, p.wheelbase / 2],
  ];
  p.reach = Math.hypot(p.halfExtents[0], p.halfExtents[2]);   // of its box in plan
  p.staticLoadF = p.mass * G * p.frontWeight / 2;
  p.staticLoadR = p.mass * G * (1 - p.frontWeight) / 2;
  p.ratios = p.gears.map((g) => g * p.finalDrive);
  p.reverseRatio = -p.gears[0] * p.finalDrive;      // < 0: mechanical reverse (as short as first)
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

// Drive force (N) of the electric motor at motorPower (W) at a road speed, at the tyres of its own axle.
function motorForceAt(p, v, motorPower) {
  const radius = p.motorAxle === 'front' ? p.wheelRadius : p.wheelRadiusR;
  return motorPower ? motorAxleTorque(p, v / radius, motorPower) * p.efficiency / radius : 0;
}

// Best full-throttle drive force of the car for a road speed (N): the engine's over all gears, plus the electric motor's
// at motorPower (W). Used by speed profiles.
function driveForceAt(p, v, motorPower) {
  const radius = p.wheelRadiusR;
  let best = 0;
  for (let g = 0; g < p.ratios.length; g++) {
    let rpm = (v / radius) * p.ratios[g] * RAD_TO_RPM;
    if (rpm > p.redline || rpm >= p.limiterRpm) continue;
    if (rpm < p.launchRpm && g === 0) rpm = p.launchRpm;      // slipping clutch off the line
    const T = engineTorque(p, rpm);
    const f = T * p.ratios[g] * p.efficiency / radius;
    if (f > best) best = f;
  }
  return best + motorForceAt(p, v, motorPower);
}

// Target cornering trim: full wings up to trimFrom; above it a smooth, monotone cubic Hermite lift-area curve through the
// measured anchors (trimAt/trimKg, holdSpeed/holdKg, capSpeed/holdMaxKg). Its slope is zero when trim starts and matches the
// 1/v² cap tangent at the top, so downforce is continuous and smooth up to and through the cap. Above capSpeed the lift area
// follows the cap exactly (rideK = downforce gain from ride height).
function aeroHoldTrim(p, v, rideK = 1.012) {
  const full = p.aero.ClA, X = p.activeAero;
  if (X.holdKg == null || v <= X.trimFrom) return 0;
  const area = (u, kg) => kg * G / (0.5 * AIR_DENSITY * u * u * rideK);      // the lift area that makes kg of downforce at speed u
  const cap = X.holdMaxKg ?? X.holdKg;
  const top = X.capSpeed ?? X.holdSpeed * Math.sqrt(cap / X.holdKg);
  const trimOf = (need) => need >= full ? 0 : saturate((full - need) / (full - X.ClALow));
  if (v >= top) return trimOf(area(v, cap));
  // Hermite knots in lift area against speed: (speed, area), from full wings to the cap.
  const xs = [X.trimFrom], ys = [full];
  if (X.trimAt != null) { xs.push(X.trimAt); ys.push(area(X.trimAt, X.trimKg)); }
  xs.push(X.holdSpeed); ys.push(area(X.holdSpeed, X.holdKg));
  if (top > X.holdSpeed + 1e-9) { xs.push(top); ys.push(area(top, cap)); }
  const n = xs.length, h = [], s = [], m = new Array(n);
  for (let i = 0; i < n - 1; i++) { h[i] = xs[i + 1] - xs[i]; s[i] = (ys[i + 1] - ys[i]) / h[i]; }
  m[0] = 0;                                                                   // wings at full attack: no trim rate yet
  for (let i = 1; i < n - 1; i++) {                                           // monotone (PCHIP) interior slopes
    const w1 = 2 * h[i] + h[i - 1], w2 = h[i] + 2 * h[i - 1];
    m[i] = s[i - 1] * s[i] <= 0 ? 0 : (w1 + w2) / (w1 / s[i - 1] + w2 / s[i]);
  }
  m[n - 1] = -2 * ys[n - 1] / xs[n - 1];                                      // tangent to the 1/v² hold at the cap
  let i = 0;
  while (i < n - 2 && v > xs[i + 1]) i++;
  const t = (v - xs[i]) / h[i], t2 = t * t, t3 = t2 * t;
  const need = (2 * t3 - 3 * t2 + 1) * ys[i] + (t3 - 2 * t2 + t) * h[i] * m[i]
    + (-2 * t3 + 3 * t2) * ys[i + 1] + (t3 - t2) * h[i] * m[i + 1];
  return trimOf(need);
}
// Lift and drag areas (m^2) at a trim 0..1.
const aeroClA = (p, trim) => p.activeAero.ClALow + (1 - trim) * (p.aero.ClA - p.activeAero.ClALow);
// Profile drag changes with actuator angle; induced drag falls with the square of load.
const aeroCdA = (p, trim) => p.activeAero.CdALow + (p.aero.CdA - p.activeAero.CdALow) * (1 - trim) * (1 - 0.6 * trim);
// Steady-state downforce (N) and drag (N) at speed v at a wing trim (0: the hold trim). Used by speed profiles and
// assists.
function aeroDownforce(p, v, trim = 0) { return 0.5 * AIR_DENSITY * v * v * aeroClA(p, trim || aeroHoldTrim(p, v, 1)); }
function aeroDrag(p, v, trim = 0) { return 0.5 * AIR_DENSITY * v * v * aeroCdA(p, trim || aeroHoldTrim(p, v, 1)); }

// Lowest gear (1-based) that keeps the engine below p.gearHoldRpm at a road speed.
function gearForSpeed(p, v) {
  const radius = p.wheelRadiusR;
  for (let g = 0; g < p.ratios.length; g++) {
    const rpm = (v / radius) * p.ratios[g] * RAD_TO_RPM;
    if (rpm < p.gearHoldRpm) return g + 1;
  }
  return p.ratios.length;
}

export { G, AIR_DENSITY, SIM_HZ, RAD_TO_RPM, classParams, makeCarParams, engineTorque, motorAxleTorque, brakePressureAt, brakePedalDemand, driveForceAt, motorForceAt, aeroHoldTrim, aeroClA, aeroCdA, aeroDownforce, aeroDrag, gearForSpeed };
