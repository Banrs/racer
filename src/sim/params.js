// Car parameter set: a track-only hybrid hypercar on its qualifying slick (the only tyre).
// 875 kg vehicle before driver and fuel (960 kg running), naturally aspirated 4.5 l V10 (756 kW, ~1,014 hp,
// 15,000 rpm) plus a 151 kW (~203 hp) electric motor inside the gearbox, rear-wheel drive through a six-speed
// sequential box, 907 kW (~1,217 hp) combined; ground-effect aero with active trim: 2,000 kg of downforce at 241 km/h
// (real car: ~1,700 kg), held there above that speed by trimming the wings (see activeAero). The "stand-in" and the
// user's car share it.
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
// It produces 546 N m at 13,000 rpm and 756 kW (~1,014 hp) at 14,500 rpm before the electronic cutoff.
// (546 N m from 4.5 l is a bmep of ~15 bar, normal for a naturally aspirated race engine.)
const TORQUE_CURVE = [
  [0, 150], [2000, 215], [4000, 300], [6000, 375], [8000, 440], [10000, 500], [11000, 523], [12000, 540],
  [13000, 546], [14000, 515], [14500, 498], [15000, 472], [15500, 420], [16000, 300],
];

// Car classes. Each class is a set of overrides on the base set below (the base IS the Le Mans/hypercar class).
// classParams(cls) -> override list for makeCarParams(...).
//   lmh: the hybrid hypercar on its qualifying slick (Le Mans cars and the stand-in prototype)
//   f1:  2030 Formula 1 car — values in F1_2030. Dimensions come from the 3D model (the 2026 SF-26); the rest follows
//        the FIA's 2030 framework (Nov 2026: 2.1 l turbo V8 on sustainable fuel, limited hybrid, a lighter car) with
//        the 2026 active-aero principles. Simcade-optimistic: 850 hp ICE, a 200 kW MGU-K (100 kW always, +100 kW
//        push-to-pass), under 700 kg, near 2025 downforce; it laps Spa ~0.4 s quicker than the RB17 (~1:34), lighter
//        but with less downforce below ~240 km/h.
const F1_FLOW_KNEE_RPM = 10500;
// Automatic deployment threshold (energy.js): the lap time (s/MJ) a spot must buy to get energy with the store half
// full. The charge settles where deployment matches harvesting whatever this is (the steady lap time barely changes);
// 2 keeps both cars near half charge (F1 ~45-60 %, LMH ~40-55 % at Spa and Arvenne), with room for Overtake / boost
// and for the next braking zone's harvest.
const DEPLOY_VALUE = 2;
const F1_FUEL_POWER = 4787 * 1e6 / 3600;  // 4,787 MJ/h in watts
const F1_PEAK_POWER = F1_FUEL_POWER * 0.4768;  // 634 kW (850 hp) above the fuel-flow knee

const F1_2030 = {
  carClass: 'f1',
  vehicleMass: 608, driverMass: 82, fuelMass: 5, // operating fluids included: 690 kg with driver, short qualifying run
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
    // is near the 2025 level, 4.8 m², after four years of development (simcade-optimistic), and cleaner, at L/D 4.0.
    // Below ~240 km/h it still carries less than the RB17's envelope; with no tyre-protection cap it keeps building
    // load above that, so it out-corners the RB17 in the fastest corners.
    ClA: 4.8, CdA: 4.8 / 4.0, diffuserAssistClA: 0, balance: 0.445,
    rideSens: 0, pitchSens: 1.2, dragHeight: 0.065,
  },
  activeAero: {
    // Straight mode at 0.95 m²: terminal speed ~381 km/h solo in normal running (634 kW ICE + 100 kW nominal MGU-K;
    // ~363 on the engine alone), ~397 with push-to-pass (+100 kW); a tow adds to that.
    holdKg: null, ClALow: 2.0, CdALow: 0.95,
    airBrake: false, airBrakeCdA: 0, airBrakeBalance: 0, rate: 5, tau: 0.045,
  },
  // Brake torque at full line pressure: 300 -> 120 km/h in ~76 m in a straight line, a little shorter than the 2025
  // Spa poles' 77-84 m into the Bus Stop (OpenF1): ~110 kg lighter than a 2025 car with a little more load per
  // kilogram. ~10 m shorter than the heavier RB17, ~6 m above the tyres' own limit. The driver's pressure follows the
  // grip available, mu (mg + q ClA): at rest that is ~0.3 of the 300 km/h value.
  brakeTorqueF: 5300, brakeTorqueR: 3495, brakeLowPressure: 0.30, brakeFullSpeed: 300 / 3.6,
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
  // unused (share of it taken; capped by the MGU-K rating and the store). The auto map deploys only near full throttle.
  partThrottleHarvest: 1,
  deploy: { value: DEPLOY_VALUE },
  liftRegen: 0.60, liftRegenTorque: 430, liftRegenMinSpeed: 10,
  coastFrictionCircle: true,          // engine braking and coast regen yield to the rear tyres' cornering load
  steerLock: 16 * DEG, crawlLock: 0.42, steerRate: 1,
};
const CAR_CLASSES = {
  lmh: { name: 'Le Mans Hypercar', base: { carClass: 'lmh' } },
  f1: { name: 'Formula 1', base: F1_2030 },
};
function classParams(cls) {
  return [(CAR_CLASSES[cls] || CAR_CLASSES.lmh).base];
}

function makeCarParams(...settings) {
  const p = {
    // ---- body
    vehicleMass: 875,                   // kg before driver and fuel (claimed: under 900 kg); 960 kg running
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
    arbF: 75e3, arbR: 55e3,             // anti-roll coupling in N per metre of differential travel (was 90/40: a little more
                                        // rear roll stiffness keeps the front biting through Pouhon flat out)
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
    // ---- tyres: the qualifying slick (Michelin's supervised fastest compound, the one the car is tuned around)
    tire: {
      // A qualifying-only compound (2.07 at 7.6 kN, Pouhon's tyre load) with a racing slick's load sensitivity. Physics
      // stays honest: the car carries less load per kilogram than an F1 car, so it brakes a touch longer (see
      // brakeTorqueF). Design choices (downforce envelope, the compound, the active-aero strategy) set the pace: the AI's
      // Spa lap is ~1:34.2, ~0.4 s off the F1 (real car ~1:38 est.), and every corner's minimum is above the 2025 pole
      // laps (OpenF1).
      mu: 2.32,                         // warm dry quali slick, lateral peak at the reference load
      muLongRatio: 1.00,                // estimated longitudinal / lateral peak
      // traction peak at launch loads: 0-100 km/h 1.80 s from rest, 1.59 s with 1 ft rollout (RB17 claim: under 2.3 s)
      muDriveRatio: 0.895, driveLoad: [4450, 5000],
      rearGrip: 1.03,                   // wider rear tyres
      loadExp: 0.13,                    // degressive load sensitivity: mu ~ (Fz / refLoad)^-0.13
      slipLoadExp: 0.15,                // peak slip grows with load (cornering stiffness grows less than load)
      refLoad: 3200,
      peakSlipRatio: 0.085,
      peakSlipAngle: 0.095,
      shapeC: 1.32,                     // a sharper limit than a race slick
      relaxLong: 0.16, relaxLat: 0.36,  // relaxation lengths (m)
      stillDampLong: 18000, stillDampLat: 11000, // standstill bristle damping (N s/m at ref load)
      stillSpeed: 4.0,                  // damping fades out by this contact speed (m/s)
    },
    // ---- aero
    aero: {
      // Effective maximum-attack map includes the low-speed diffuser assistance. The active surfaces
      // progressively unload it from 150 km/h. The manufacturer's force and drag maps are unpublished.
      // 2,000 kg at 241 km/h (the real car: ~1,700 kg at 150 mph), +18 % at every speed up to there (no extra low-speed
      // diffuser load), where the hold trim caps it. Whole-car L/D 5.1 at full attack (F1 ~4). The downforce the active
      // surfaces add over the low-drag trim costs drag at 16:1 (5.46 m² of lift for 0.34 m² of drag; Newey is reported to
      // have quoted 16:1, read here as that marginal ratio: as a whole-car figure it would mean a Cd of ~0.23).
      CdA: 1.44, ClA: 7.36, diffuserAssistClA: 0,
      balance: 0.425,                   // estimated front share, calibrated for the solo running mass
      CsA: 3.0,                         // side-force area
      rideSens: 1.2,                    // downforce gain per metre of mean compression
      pitchSens: 0.6,                   // balance shift per metre of front-minus-rear compression
      dragHeight: 0.06,                 // centre of drag above the CG
      sideZ: 0.3, sideHeight: 0.05,     // centre of side force (behind / above the CG)
      draftDrag: 0.32,                  // slipstream: drag lost at full tow
    },
    // ---- active aero (front wing flaps, rear wing, diffuser flaps), one controller per car; see Car._activeAero().
    // trim: 0 = maximum attack (ClA / CdA above), 1 = fully trimmed (ClALow / CdALow). Balance is held through the trim.
    activeAero: {
      holdKg: 2000,                     // tyre load envelope in kg-equivalent, reached at ~241 km/h (real car: ~1,700 kg)
                                        // (kneeSpeed / holdSpeed would ease onto it instead: see aeroHoldTrim)
      trimStartSpeed: 150 / 3.6,        // onset of aero bleed described by Rob Gray
      // Low-drag bodywork, an optimistic estimate of the real car: ~1.7 m² frontal area at Cd ~0.65 (a closed-wheel
      // prototype that still carries ~1.9 m² of lift trimmed; an LMH in Le Mans trim is ~0.96 m², an F1 car with DRS
      // ~1.1-1.2). Terminal speed ~365 km/h on the V10 alone (Red Bull: over 350 km/h); with the motor deploying it
      // would be ~389, but the store cannot sustain that (power balance in driveForceAt)
      ClALow: 1.9, CdALow: 1.10,
      lowDragSpeed: 200 / 3.6,          // low-drag trim on straights: above this speed, flat out, wheel straight
      lowDragTrim: 1.0,                 //   how far the straight-line trim goes
      // lateral g above which the wings stay at (or return to) the hold trim. Even fully trimmed the car holds over twice
      // this at 300 km/h, so the gentle kinks (Kemmel, the run to Blanchimont) are taken in low drag
      lowDragLatG: 1.5,
      lowDragSteer: 0.12,               //   steering input above which likewise
      airBrakeSpeed: 120 / 3.6,         // air brake (rear wing to its stall angle) under heavy braking above this speed
      airBrakePedal: 0.45,              //   brake input that starts it (full at 1.0)
      airBrakeCdA: 0.55,                //   extra drag at full air brake
      airBrakeBalance: -0.03,           //   front-share shift at full air brake (rearward: stable under braking)
      rate: 3.0,                        // actuator slew limit (full travel per second): no instant jumps
      tau: 0.05,                        // actuator smoothing time constant (s)
    },
    // ---- brakes
    // N m per wheel at maximum line pressure, with full pressure down to 300 km/h: 300-120 km/h takes ~85 m in a
    // straight line and ~83 m into the Bus Stop, in line with the 2025 Spa F1 poles' 77-84 m (OpenF1) and a touch
    // longer, as the heavier car with less load per kilogram must be (the tyres alone could stop it in ~65 m)
    brakeTorqueF: 5300, brakeTorqueR: 3620,
    brakeLowPressure: 0.32, brakeFullSpeed: 300 / 3.6, // estimated pedal-force schedule for the simcade driver
    handbrakeTorque: 2600,
    // AI braking: the share of the tyres' peak the best AI plans with (RacingLine profiles). Braking for traffic in a
    // corner eases off from half lock (trafficLockTaper: the lock range it eases over), as the heavier car steps out
    // braking with the wheel turned. grip: the AI's cornering plan over the shared skill scale (race.js aiLimits). The
    // planted, heavier car holds more cleanly (2.5 % was still clean, 4 % starts sliding at Le Mans); it plans 2 %
    // more. The F1 gains nothing consistent (Spa's Bus Stop limits it), so it keeps 1.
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
    reverseSpeed: 25 / 3.6,             // reverse: the throttle fades out as the car reaches this (m/s)
    reverseGear: null,                  // mechanical reverse in the gearbox (ratio estimated: as short as first)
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
    boostPower: 151.4e3,                // W (~203 hp): 756 kW + 151 kW = 907 kW (~1,217 hp) combined
    motorTorque: 400, motorReduction: 8, // N m on the motor shaft, motor speed / rear axle speed
    boostCapacity: 4.0e6,               // J usable (= 27 s of full deployment; derived, not published)
    // Automatic deployment (energy.js): spends a joule where it buys the most lap time, more freely the fuller the
    // store (value: the s/MJ a spot must be worth with the store half full). No reserve; manual boost can empty it.
    deploy: { value: DEPLOY_VALUE },
    regenPower: 151.4e3, regenEff: 0.82,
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
  p.tire.muDriveRatio ??= p.tire.muLongRatio;     // traction peak (see the classes): the braking one unless set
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
  p.reverseRatio = -(p.reverseGear ?? p.gears[0]) * p.finalDrive;    // < 0: the engine drives the car backwards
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

// Effective diffuser increment to lift area in m². Below bleed onset it augments the floor.
// Above bleed onset the incremental floor force plateaus. The active diffuser unloads with trim.
function diffuserAssistArea(p, v) {
  const start2 = p.activeAero.trimStartSpeed ** 2;
  return p.aero.diffuserAssistClA * start2 / Math.max(start2, v * v);
}

// Target cornering trim. The same tyre envelope applies during braking.
// rideK: the downforce gain from the current ride height (1 = static).
// With activeAero.kneeSpeed and holdSpeed the envelope is approached through a knee rather than a corner: the untrimmed
// downforce up to kneeSpeed, then a cubic in speed that leaves it with the same slope and arrives at the envelope with
// none at holdSpeed, so the grip's growth with speed eases off instead of stopping dead, and the trim never steps.
function aeroHoldTrim(p, v, rideK = 1.012) {
  const A = p.aero, X = p.activeAero, qd = 0.5 * AIR_DENSITY * v * v;
  if (X.holdKg == null || qd < 1) return 0;
  const full = A.ClA + diffuserAssistArea(p, v);
  const fullN = qd * rideK * full, capN = X.holdKg * G;
  let target = capN;
  if (X.kneeSpeed != null && v < X.holdSpeed) {
    if (v <= X.kneeSpeed) return 0;
    const v0 = X.kneeSpeed, h = X.holdSpeed - v0, t = (v - v0) / h;
    const F0 = 0.5 * AIR_DENSITY * v0 * v0 * rideK * (A.ClA + diffuserAssistArea(p, v0)), m0 = 2 * F0 / v0;
    target = (2 * t * t * t - 3 * t * t + 1) * F0 + (t * t * t - 2 * t * t + t) * h * m0 + (3 * t * t - 2 * t * t * t) * capN;
  }
  const need = Math.min(fullN, target) / (qd * rideK);
  return need >= full ? 0 : saturate((full - need) / (full - X.ClALow));
}
// Lift and drag areas (m^2) at a trim 0..1.
const aeroClA = (p, trim, v = Infinity) => p.activeAero.ClALow + (1 - trim) * (p.aero.ClA + diffuserAssistArea(p, v) - p.activeAero.ClALow);
// Profile drag changes with actuator angle. The induced component falls with the square of the load.
const aeroCdA = (p, trim) => p.activeAero.CdALow + (p.aero.CdA - p.activeAero.CdALow) * (1 - trim) * (1 - 0.6 * trim);
// Steady-state downforce (N) and drag (N) at speed v with the hold trim. Used by speed profiles and assists.
function aeroDownforce(p, v) { return 0.5 * AIR_DENSITY * v * v * aeroClA(p, aeroHoldTrim(p, v, 1), v); }
function aeroDrag(p, v) { return 0.5 * AIR_DENSITY * v * v * aeroCdA(p, aeroHoldTrim(p, v, 1)); }

// Lowest gear (1-based) that keeps the engine below p.gearHoldRpm at a road speed.
function gearForSpeed(p, v) {
  const radius = p.wheelRadiusR ?? p.wheelRadius;
  for (let g = 0; g < p.ratios.length; g++) {
    const rpm = (v / radius) * p.ratios[g] * RAD_TO_RPM;
    if (rpm < p.gearHoldRpm) return g + 1;
  }
  return p.ratios.length;
}

export { G, AIR_DENSITY, SIM_HZ, WEATHER_GRIP, RAD_TO_RPM, F1_2030, classParams, makeCarParams, engineTorque, motorAxleTorque, brakePressureAt, brakePedalDemand, driveForceAt, aeroHoldTrim, aeroClA, aeroCdA, aeroDownforce, aeroDrag, gearForSpeed };
