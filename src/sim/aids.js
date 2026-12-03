// Driving aids of the HUMAN player's car: one preset (Off / Medium / Full) over four individual levels.
//
// DESIGN NOTE - techniques adopted from how racing games make a car drivable on digital input, and why:
//  1. Per-level key filtering (src/game/input.js KEY_PROFILES): the raw car keeps a slow, speed-sensitive key ramp
//     (a key is a full-lock request there); the aided levels use a fast ramp with a soft start, because the car side
//     already scales the request to the grip, so the ramp no longer has to hide the lock.
//  2. Lock limiting to the grip-optimal slip angle: the front wheels are never turned further from the direction the
//     front axle travels than the tyre's peak slip angle on its surface. Past the peak a tyre only loses force, so this
//     never takes authority away: the fronts always push the way the key asks, at most at their peak. It is also why a
//     sliding car's wheels follow the slide by themselves (the "wheels point where the car goes" self-alignment).
//  3. Steering as a command (Full): a held key asks for a share of the lateral grip available at this speed on this
//     surface, as a yaw-rate target (path curvature x speed). A feed-forward kinematic angle plus yaw-rate feedback
//     (P + slow integral, stronger while the yaw still lags a turn-in) tracks it, through a fast road-wheel rate limit
//     and a short wheel lag. Speed sensitivity comes for free: full key is the grip limit at any speed, a tap is a small
//     share of it.
//  4. The player keeps authority: the stabilising part (yaw-rate excess, rear slip past its peak) only ever opposes
//     rotation BEYOND what the player asks for, with a dead band, so a car pointing where the keys steer is left
//     alone. While a key is held the steering may countersteer against it only a little (a damping moment); the rest of
//     the catch is a yaw moment from the brakes (one-wheel braking, as a real stability system does) and a drive trim.
//     Every aid works through the tyres (steering, brakes, drive torque): none adds a force the tyres could not make,
//     so an aid can match a skilled driver's use of the grip but never beat it. Nothing ever steers toward a place the
//     keys are not asking for.
//  5. Sideslip envelope protection (Full): the yaw-rate target is pulled back when the rear axle slides out toward its
//     peak slip angle (a reference-yaw-rate modification, as in sideslip-constrained yaw control), and capped at the yaw
//     rate the grip can hold, so a request beyond the grip does not turn into a spin; with the stability control on, a
//     yaw rate beyond the request also takes steering off at once (a kerb or a lift setting the rear loose).
//  6. Traction control on the friction ellipse (Full): the drive torque is capped at what the rear tyres have left
//     after their cornering force, plus a slip-ratio feedback; on a straight without slip there is no cut at all.
//     From rest on the keys a launch control brings the drive up to that cap at once (smoothly, ~0.15 s). Torque-based
//     (applyTc): both limits are drive forces in units of the tyres' capacity, so a car that asks twice its grip (the
//     F1 in the low gears, a turbo spooling, the motor deploying) is held at the limit as cleanly as one that asks
//     about as much (the LMH).
//  7. Brake assist: hydraulic fronts and rear brake-by-wire with ABS holding peak slip (Full), cornering brake control and
//     trail-braking share of the front ellipse; split-surface yaw-moment limitation. Medium: a realistic ABS.
//  Every intervention is first-order filtered and slew-limited: nothing steps or chatters.
//  Each car carries its own calibration of these (params aidTune, overrides per level on AIDS below; see aid()).
//
// Levels (car.assists.steerHelp / tc / abs / sc, each 0 Off, 1 Medium, 2 Full; car.assists.aids names the preset).
//  OFF     raw car: the key ramp (input.js) and a plain steering rack with the hands' rate limit.
//  MEDIUM  realistic electronic aids: ABS, traction and stability control through the brakes and engine only, a grip-
//          scaled lock with the peak-slip limit, loose hands following the slide, and hands that catch a slide (past the
//          rear's peak or the grip's yaw rate the fronts stop adding to the rotation, whatever the key: MEDIUM_CATCH).
//  FULL    the car goes where the keys ask: yaw-rate command steering, envelope protection, firmer stability control.
// AI cars come here too, with AI_ASSISTS (race.js); their steering skips the hands' rate limit and uses steerTauAI.
import { clamp, saturate, lerp } from '../core/math.js';
import { SURFACE, tireMu, driveRatio, slipLoadScale } from './tire.js';

const AID_PRESETS = {
  off: { abs: 0, tc: 0, sc: 0, steerHelp: 0 },
  medium: { abs: 1, tc: 1, sc: 1, steerHelp: 1 },
  full: { abs: 2, tc: 2, sc: 2, steerHelp: 2 },
};
// Preset name for a set of individual levels ('custom' when they do not match a preset).
function aidsPreset(a) {
  for (const k in AID_PRESETS) { const p = AID_PRESETS[k]; if (p.abs === a.abs && p.tc === a.tc && p.sc === a.sc && p.steerHelp === steerLevel(a)) return k; }
  return 'custom';
}
const steerLevel = (A) => (A.steerHelp === true ? 2 : A.steerHelp === false ? 0 : (A.steerHelp | 0));

// Tuning, per level (index 1 = Medium, 2 = Full).
const AIDS = {
  steer: [null,
    { rate: 1.6, band: 1.15, follow: 0.5 },
    { rate: 3.0, band: 1.0, grip: 0.95, kp: 0.6, kUnder: 0.8, kOver: 2, ovDb: 0.1, counter: 0.3, rear: [1.1, 2], rearSC: [0.75, 6], tau: 0.025, kpF: 0.3, use: 0.95 }],
  tc: [null,
    { slip: 1.3, combo: 1.25, over: 6, under: 0, ff: 1.35, ellipse: false, spinUp: 0, hold: 0, launch: 0 },
    { slip: 1.05, combo: 1.08, over: 10, under: 1.3, ff: 1.0, ellipse: true, spinUp: 1, hold: 0.03, launch: 6.6 }],
  abs: [null, { slip: 0.95, corner: 1, trail: 0, combo: false }, { slip: 0.95, corner: 1, trail: 0.5, combo: true }],
  sc: [null,
    { db: 0.25, rear: 1.15, kR: 9, kB: 45, cut: 5, cutMin: 0.1 },
    { db: 0.1, rear: 1.1, kR: 12, kB: 60, torqueOff: 8000, cut: 1.2, cutMin: 0.6 }],   // torqueOff: an idealised yaw torque (N m) beyond the brakes', off the track only
};
// A car's own calibration of the aids: the tuning above with the car's overrides (params aidTune, e.g.
// { abs: { 2: { trail: 0.8 } } }), as a road car's ECU carries a calibration per model. Cached on the car.
function aid(car, kind, level) {
  const C = car._aidCal || (car._aidCal = {}), key = kind + level;
  return C[key] || (C[key] = { ...AIDS[kind][level], ...car.p.aidTune?.[kind]?.[level] });
}

// Lateral grip available now (m/s^2), filtered so a wheel touching the grass does not step the command.
function availGrip(car, au, dt) {
  const a = car._latGrip(Math.max(au, 1)) * car._surfMu();
  car._aAvail = car._aAvail > 0 ? car._aAvail + (a - car._aAvail) * (1 - Math.exp(-dt / 0.12)) : a;
  return car._aAvail;
}
// Low-speed lock (spin recovery opens it up to a road car's lock at a crawl).
const crawlLock = (p, au) => lerp(p.steerLock, p.crawlLock, saturate((10 - au) / 6));

// Road-wheel angle equivalent of full key at forward speed u (what the player's full input means), per level.
function aidSteerLimit(car, u) {
  const p = car.p, L = steerLevel(car.assists);
  if (L === 0) return p.steerLock;
  if (u <= 3) return crawlLock(p, u);
  if (L === 1) return mediumLock(car, u);
  const k = Math.min((car._aAvail || car._latGrip(u) * car._surfMu()) * aid(car, 'steer', 2).grip / (u * u), Math.tan(crawlLock(p, u)) / p.wheelbase);
  return Math.atan(p.wheelbase * k);
}
// Medium's slide catch (the hands on a real car, not a controller): once the rear axle is past rearPk x its peak slip
// angle sliding the way the car rotates, or the yaw rate is past yawPk x what the grip holds, the front slip that adds
// to the rotation is cut back over rearSpan / yawSpan of that excess, down to nothing and then to counter x the peak
// the other way, whatever the key asks; the wheels move there at up to catchRate rad/s instead of the usual rate.
const MEDIUM_CATCH = { rearPk: 0.85, rearSpan: 0.6, yawPk: 1.3, yawSpan: 0.5, counter: 0.3, catchRate: 4 };
function mediumLock(car, u) {
  const p = car.p, W = car.wheels;
  const f0 = SURFACE[W[0].surface || 0], f1 = SURFACE[W[1].surface || 0];
  const mu = Math.min(f0.mu * (f0.cornerEase || 1), f1.mu * (f1.cornerEase || 1)), slip = Math.min(f0.slip, f1.slip);
  const need = Math.atan(p.wheelbase * car._latGrip(u) * mu / (u * u)) + p.tire.peakSlipAngle * (slip * p.steerSlipGain + (slip - 1) * 0.5);
  return Math.min(crawlLock(p, u), need);
}

// The tyre's peak slip grows with its load (tire.js slipLoadExp): each axle's peak at its mean load now, so the aids
// (lock limit, slip band, catch thresholds) use the peak the tyre actually has, not the one at the reference load.
const peakLoadScale = (T, a, b) => slipLoadScale(T, 0.5 * (Math.max(a.load, 0) + Math.max(b.load, 0)));

const looseRear = (W) => SURFACE[W[2].surface || 0].mu < 0.8 || SURFACE[W[3].surface || 0].mu < 0.8;

// Traction control is torque-based, as an engine ECU's torque structure is: the slip controller and the feed-forward
// each set a limit on the drive force at the rear contact patches, in units of what the rear tyres can transmit now
// (cap), and the delivered share of the driver's request is that limit over the request, worked out fresh every step.
// So a request that changes at once (a throttle step, a turbo spooling up, the motor deploying, a gear change) is met
// at once, and the controller's own states move at the same rate on every car, whatever its power over its grip (the
// F1 asks for twice what its rears take in the low gears, the LMH for about as much). Spark-cut style: the cut acts on
// the delivered torque, never on the driver's throttle, so a turbo keeps its boost through it.
function applyTc(car, dt, thr, demand, limB, limFF, scale) {
  const E = car._e, cap = car._tcCap;
  // (slew rates per second in units of full throttle's request, scale = that in units of cap: the same as a share of
  // the driver's request on every car)
  car._tcB += clamp((limB - car._tcB) * E.k80, -7 * scale * dt, 4 * scale * dt);
  car._tcFF = limFF;
  car.tcF = demand > 1 && cap > 0 ? saturate(Math.min(car._tcB, car._tcFF) * cap / demand) : 1;
  car.tcActive = car.tcF < 0.9 && thr > 0.05;
}

function runAbs(car, dt, au, st, brk, dir, Q, aidBrk, splitLimit) {
  const p = car.p, T = car.tire, W = car.wheels, E = car._e;
  let absOn = false;
  for (let i = 0; i < 4; i++) {
    const w = W[i];
    if (Q && (brk > 0.02 || aidBrk) && au > 2 && w.onGround) {
      const ls = slipLoadScale(T, w.load);
      let kt = p.tire.peakSlipRatio * w.slipScale * ls * Q.slip;
      if (i >= 2) kt *= Math.max(0.35, 1 - Q.corner * Math.abs(Math.tan(w.slipAngle)) / (T.bPeak * w.slipScale * ls));
      else kt *= 1 - Q.trail * Math.abs(st);
      const vDir = Math.abs(w.vl) > 0.2 ? Math.sign(w.vl) : dir;
      const rollingSpeed = w.vl * vDir;
      const k = (rollingSpeed - w.omega * vDir * w.radius) / Math.max(rollingSpeed, 3);
      let e = (kt - k) / kt;
      if (Q.combo) e = Math.min(e, (1.0 - w.slip) * 3);
      e = clamp(e, -2, 1);
      w.absI = clamp(w.absI + e * p.absGain * dt, 0.03, 1);
      w.absF += (saturate(w.absI + 0.1 * e) - w.absF) * E.k80;
    } else { w.absI = 1; w.absF += (1 - w.absF) * E.k16; }
    if (w.absF < 0.88) absOn = true;
  }
  if (splitLimit && brk > 0.02) car._limitSplitBraking(brk);
  car.absActive = absOn && brk > 0.02;
}

// Unified driving aids layer for one step (human and AI): steering, stability control, traction control, ABS.
// Writes the car's applied steering (steerAngle, steer), tcF, scCut, wheels' absF, per-wheel aid brake torque (_aidB)
// and yaw torque (_aidMz).
function applyAids(car, dt, u, vbx, st, thr, brk, dir, shifting) {
  const p = car.p, A = car.assists, W = car.wheels, E = car._e;
  const au = Math.abs(u), uu = au > 1 ? au : 1, wy = car.angVelB[1], L = p.wheelbase;
  const sl = steerLevel(A);
  const aAvail = availGrip(car, au, dt);
  const thF = Math.atan2(vbx - p.a * wy, uu);                                   // front axle's travel (+ right)
  const aRear = Math.atan2(vbx + p.b * wy, uu);                                 // rear axle's slip angle (+ right)
  const aPkF = p.tire.peakSlipAngle * Math.min(W[0].slipScale || 1, W[1].slipScale || 1) * peakLoadScale(car.tire, W[0], W[1]);
  const aPkR = p.tire.peakSlipAngle * Math.min(W[2].slipScale || 1, W[3].slipScale || 1) * peakLoadScale(car.tire, W[2], W[3]);
  const fwd = u > 0.5 && dir > 0;

  // ---------------------------------------------------------------- steering
  let target, rate, rRef = 0;
  if (sl === 0) { target = st * p.steerLock; rate = p.steerRate; rRef = -u * Math.tan(target) / L; }   // (the stability control's reference: the yaw rate the applied lock asks)
  else if (sl === 1) {
    const S = aid(car, 'steer', 1), w = fwd ? saturate((au - 3) / 7) : 0;
    rate = S.rate;
    const cl = crawlLock(p, au), lock = au > 3 ? lerp(cl, mediumLock(car, au), w) : cl;
    let d = st * lock;
    rRef = -u * d / L;
    // loose hands: a released key lets the wheels follow the front axle's travel part of the way
    d += (1 - Math.abs(st)) * S.follow * clamp(thF, -p.steerLock, p.steerLock) * w;
    // never further from the front axle's travel than the tyre's peak (past it the tyre only loses force)
    if (w > 0) { const lim = aPkF * S.band; d += (clamp(d - thF, -lim, lim) - (d - thF)) * w; }
    // the rear axle past its peak sliding the way the car rotates, or a yaw rate beyond the grip: the fronts stop pulling
    // the car further round (their slip that way shrinks to nothing, then a little the other way), whatever the key asks
    // (MEDIUM_CATCH). A steady corner at the grip limit stays below it.
    if (w > 0) {
      const K = MEDIUM_CATCH, sg = wy >= 0 ? 1 : -1, rLim = aAvail / uu;
      const ov = Math.min(1, Math.max((aRear * sg - aPkR * K.rearPk) / (aPkR * K.rearSpan), (wy * sg - rLim * K.yawPk) / (rLim * K.yawSpan)));
      if (ov > 0) {
        const into = -(d - thF) * sg, cap = aPkF * S.band * (1 - ov * (1 + K.counter));
        if (into > cap) d += (into - cap) * sg * w;
        rate = S.rate + (K.catchRate - S.rate) * ov;                            // a slide is caught quicker than a turn-in
      }
    }
    target = d;
  } else {
    const S = aid(car, 'steer', 2), w = fwd ? saturate((au - 4) / 4) : 0;
    const lockLow = crawlLock(p, au);
    const kMax = Math.min(aAvail * S.grip / (uu * uu), Math.tan(lockLow) / L);
    const rReq = -st * kMax * uu;                                               // the player's yaw-rate request (+ left)
    // envelope: the rear axle past its peak slip angle pulls the target back, only while it slides out the way the car
    // rotates (an oversteer; the rear still out from the last turn while the car already rotates the other way must
    // not push the new turn, which set a high-speed weave going); with the stability control on, from 3/4 of the
    // peak and firmly (the steering's share of catching the rear)
    const [rOn, kR] = A.sc > 0 ? S.rearSC : S.rear, exR = Math.abs(aRear) - aPkR * rOn;
    rRef = rReq - (exR > 0 && aRear * wy > 0 ? Math.sign(aRear) * kR * exR : 0);
    const rLim = aAvail * 1.05 / uu;
    rRef = clamp(rRef, -rLim, rLim);
    const e = wy - rRef;                                                        // > 0: rotating more to the left than asked
    let d = -Math.atan(L * rRef / uu) + S.kp * L / uu * e;
    // The feedback is asymmetric. Turning less than asked (the yaw still building at turn-in) adds kUnder: the wheels
    // lead the yaw, so a held key has the car rotating at once. Turning more than asked (its own way, past a dead band)
    // adds kOver with the stability control on: a kerb or a lift that sets the rear loose is met at once with less
    // steering, before the slide grows (the front slip band below still keeps the wheels from fighting the key).
    const under = -e * Math.sign(rRef), over = e * Math.sign(wy) - S.ovDb * rLim;
    if (under > 0) d -= Math.sign(rRef) * S.kUnder * L / uu * under;
    if (over > 0 && A.sc > 0) d += Math.sign(wy) * S.kOver * L / uu * over;
    // At high speed the geometric lock can be smaller than the front slip needed to make the requested turn.
    // Invert the tyre's lateral force curve on its rising branch using the load at each front contact.
    // A shaped key needs proportional response throughout its travel. Analogue
    // steering progressively adds the slip correction over the upper input range.
    const keys = car.input.keyboardSteer;
    const blend = keys ? 1 : saturate((Math.abs(st) - 0.4) / 0.4);
    if (au > 40 && st !== 0 && blend > 0) {
      let capacity = 0;
      for (let i = 0; i < 2; i++) {
        const wheel = W[i], surface = SURFACE[wheel.surface];
        capacity += Math.max(0, wheel.load) * tireMu(car.tire, wheel.load) * surface.mu
          * (surface.cornerEase || 1) * wheel.gripScale * car.gripScale;
      }
      // (filtered over ~0.1 s: a kerb or a bump moving the load between the fronts must not shake the steering)
      capacity = car._fcap = car._fcap > 0 ? car._fcap + (capacity - car._fcap) * (1 - Math.exp(-dt / 0.1)) : capacity;
      if (capacity > 0) {
        const sign = Math.sign(rRef);
        // (the force the requested turn needs, with only part of the yaw-rate feedback, kpF < kp: that is already in d,
        // and passed in full through the steep inverse below, near the peak it turned every kerb bump into steering)
        const frontForce = sign * (rRef - S.kpF * e) * u * p.mass * p.frontWeight;
        const usage = clamp(frontForce / capacity, 0, keys ? S.use : 1);
        const slip = Math.atan(Math.tan(aPkF) * Math.tan(Math.asin(usage) / car.tire.C) / car.tire.B);
        const extra = Math.max(0, sign * (d - thF) + slip);
        d -= sign * extra * saturate((au - 40) / 20) * blend;
      }
    } else car._fcap = 0;
    // front slip band: up to the peak the way the key asks, only a little the other way while a key is held
    const cs = aPkF * S.band * (S.counter + (1 - S.counter) * (1 - Math.abs(st)));
    const hi = st > 0 ? aPkF * S.band : cs, lo = st < 0 ? -aPkF * S.band : -cs;
    d = thF + clamp(d - thF, lo, hi);
    target = lerp(st * lockLow, d, w);
    rate = S.rate;
  }
  const maxLock = sl > 0 ? p.crawlLock : p.steerLock;
  const hands = car.isPlayer && !car.aiActive;
  if (hands || sl > 0) car._steerCmd += clamp(target - car._steerCmd, -rate * dt, rate * dt);
  else car._steerCmd = target;
  target = clamp(car._steerCmd, -maxLock, maxLock);
  // (Full: a quicker wheel lag than the hands' steerTau; AI uses steerTauAI since ai.js has its own smoothing)
  car.steerAngle += (target - car.steerAngle) * (sl === 2 ? 1 - Math.exp(-dt / aid(car, 'steer', 2).tau) : hands ? E.steer : E.steerAI);
  car.steer = clamp(car.steerAngle / p.steerLock, -1, 1);

  // ---------------------------------------------------------------- stability control (yaw moment)
  let Mz = 0, cutT = 1;
  if (A.sc > 0 && u > 8) {
    const C = aid(car, 'sc', A.sc), rLim = aAvail / uu;
    // the reference: Full uses the steering command; otherwise the yaw rate the applied angle asks (lagged like the car)
    const sgn = wy >= 0 ? 1 : -1;
    car._rRef += (clamp(rRef, -rLim, rLim) - car._rRef) * (1 - Math.exp(-dt / 0.15));
    let ref = sl !== 2 ? car._rRef : rRef;
    if (sl === 2) {
      // Full: the car's yaw follows the command a little late, so while the driver unwinds or
      // reverses (a lane change, a flick) it still turns the way the keys asked a moment ago. With the rear tyres well
      // inside their grip that is the driver's own rotation, not a slide: the command lagged like the car counts too
      // (no brake, no power cut). The allowance fades as the rear axle nears its peak slip angle on the side that adds
      // to the rotation (from 50 % of it, gone at 70 %), so a real slide is caught exactly as before.
      const lag = car._rRef * (1 - saturate((aRear * sgn / aPkR - 0.5) / 0.2));
      if (lag * sgn > ref * sgn) ref = lag;
    }
    const exYaw = (wy - ref) * sgn - C.db * rLim;                               // rotating faster than asked (its own way)
    const exRear = Math.abs(aRear) - C.rear * aPkR;                             // rear axle past its peak sideways
    if (exYaw > 0) Mz -= sgn * p.inertia[1] * C.kR * exYaw;
    if (exRear > 0) Mz -= Math.sign(aRear) * p.inertia[1] * C.kB * exRear;
    const ex = Math.max(exYaw / rLim, exRear / aPkR, 0);
    cutT = clamp(1 - ex * C.cut, C.cutMin, 1);
  }
  car._mzT += (Mz - car._mzT) * E.k30;
  const mz = car._mzT;
  let mzT = 0, mzB = mz;
  // (the idealised torque only off the road, where it catches a spin on the grass but cannot buy lap time: on the track
  // the catch is the brakes' and the power trim's alone, so the aid never holds the car beyond its tyres' grip)
  const tqMax = A.sc > 0 && car._surfMu() < 0.8 ? aid(car, 'sc', A.sc).torqueOff || 0 : 0;
  if (tqMax > 0) { mzT = clamp(mz, -tqMax, tqMax); mzB = mz - mzT; }
  car._aidMz = mzT;
  // the rest from one-wheel braking: a negative moment (yaw right) brakes the right side, mostly the front
  const B = car._aidB;
  B[0] = B[1] = B[2] = B[3] = 0;
  if (Math.abs(mzB) > 1) {
    const F = Math.abs(mzB) / (0.5 * p.trackF), side = mzB < 0 ? 1 : 0;
    B[side] = Math.min(F * 0.75 * p.wheelRadius, p.brakeTorqueF * 0.6);
    B[side + 2] = Math.min(F * 0.25 * p.wheelRadiusR, p.brakeTorqueR * 0.4);
  }
  car.scCut += clamp((cutT - car.scCut) * E.k30, -5 * dt, 2 * dt);
  car.scActive = Math.abs(mz) > 400;

  // ---------------------------------------------------------------- traction control
  // launch control (keys, standing start in 1st): the throttle key's soft ramp is meant for feeding power in on the
  // move; from rest the held key asks for everything the tyres take, so the drive rises at T.launch per second (0.11 of
  // full per frame) and the cap below holds it at the traction limit. Ends on lifting, braking, a shift or by 20 m/s.
  const TL = A.tc > 0 ? aid(car, 'tc', A.tc).launch : 0;
  if (TL > 0 && car.input.keyboardSteer && car.gear === 1 && !shifting && thr > 0.02 && brk < 0.02 && au < 20 && (car._launchL >= 0 || au < 1)) {
    car._launchL = Math.min(1, Math.max(0, car._launchL) + TL * dt);
    thr = Math.max(thr, car._launchL);
  } else car._launchL = -1;
  // What the rear tyres can transmit now (N): their longitudinal peak (on Full: what they have left after their cornering
  // force), filtered over ~12 ms so a single sample of a kerb does not step the limit.
  if (A.tc > 0) {
    let cap = 0;
    const T = aid(car, 'tc', A.tc);
    for (let i = 2; i < 4; i++) {
      const w = W[i]; if (!(w.load > 0)) continue;
      const lim = tireMu(car.tire, w.load) * SURFACE[w.surface].mu * w.gripScale * car.gripScale * driveRatio(car.tire, 0.5 * (Math.max(0, W[2].load) + Math.max(0, W[3].load))) * w.load;
      if (T.ellipse) { const ce = SURFACE[w.surface].cornerEase || 1, fs = (w.Fs || 0) / ce; cap += Math.sqrt(Math.max(lim * lim * 0.04, lim * lim - fs * fs)); }
      else cap += lim;
    }
    // (it falls at up to 6 /s (7 on a loose surface) and rises at up to 4 /s of itself: a wheel dropping onto the grass
    // phases the cut in over a few hundredths, not one step)
    const c0 = car._tcCap;
    car._tcCap = c0 > 0 ? c0 + clamp((cap - c0) * E.k80, -(looseRear(W) ? 7 : 6) * c0 * dt, 4 * c0 * dt) : cap;
  } else car._tcCap = 0;
  const cap = car._tcCap, demand = A.tc > 0 ? car._driveDemand(thr) : 0;
  const full = cap > 0 ? car._driveDemand(1) / cap : 0;                        // full throttle's request, in units of cap
  if (A.tc > 0 && thr > 0.02 && car.gear !== 0 && shifting) applyTc(car, dt, thr, demand, car._tcB, car._tcFF, Math.max(1, full));
  else if (A.tc > 0 && thr > 0.02 && car.gear !== 0 && cap > 0) {
    const T = aid(car, 'tc', A.tc);
    const kt = p.tire.peakSlipRatio * Math.max(W[2].slipScale || 1, W[3].slipScale || 1) * peakLoadScale(car.tire, W[2], W[3]) * T.slip;
    const sv = Math.max((W[2].omega * p.wheelRadiusR - W[2].vl) * dir, (W[3].omega * p.wheelRadiusR - W[3].vl) * dir), svT = kt * Math.max(au, 4);
    let e = (svT - sv) / svT;
    if (au > 6 && Math.abs(W[2].slipAngle) + Math.abs(W[3].slipAngle) > 0.03) {
      const rho = Math.max(W[2].onGround ? W[2].slip : 0, W[3].onGround ? W[3].slip : 0);
      e = Math.min(e, ((looseRear(W) ? Math.min(0.95, T.combo) : T.combo) - rho) * 3);
      const over = Math.abs(aRear) - aPkR * 1.05;
      if (over > 0 && Math.sign(aRear) === (wy >= 0 ? 1 : -1)) e = Math.min(e, -over * T.over);
      if (T.under > 0) {
        const rhoF = Math.max(W[0].onGround ? W[0].slip : 0, W[1].onGround ? W[1].slip : 0);
        if (rhoF > T.under && Math.abs(st) > 0.3) e = Math.min(e, (T.under - rhoF) * 2);
      }
    }
    e = clamp(e, -2, 1);
    // feed-forward limit: the tyres' capacity x T.ff, plus what spins up the driven wheels and, with the clutch engaged,
    // the engine (in 1st that is ~15 % of the car's mass): budget for it, or the limit leaves the tyres short
    const ratio = car._locked && car.gear > 0 ? p.ratios[car.gear - 1] : 0, r2 = p.wheelRadiusR * p.wheelRadiusR;
    const limFF = T.ff * (1 + T.spinUp * (2 * p.wheelInertia + p.engineInertia * ratio * ratio) / r2 / p.mass);
    // slip loop (units of cap), never above full throttle's request (no wind-up past "no cut"); anti-windup: while the
    // feed-forward is what limits the drive, it waits just above it, so a tyre that starts to spin is trimmed at once
    const hi = Math.max(full, 0.03);
    car._tcI = clamp(Math.min(car._tcI, hi, T.hold > 0 ? car._tcFF + T.hold : Infinity) + e * p.tcGain * dt, 0.03, hi);
    applyTc(car, dt, thr, demand, Math.max(0, car._tcI + 0.12 * e), limFF, Math.max(1, full));
  } else {
    // off the throttle (or no aid): the limits relax back to "no cut"
    const hi = Math.max(full, 1);
    car._tcI = Math.min(hi, car._tcI + 4 * dt);
    car._tcB = Math.min(hi, car._tcB + 4 * hi * dt);
    car.tcF = Math.min(1, car.tcF + 4 * dt);
    car.tcActive = false;
  }

  // ---------------------------------------------------------------- ABS + stability inside-brake release
  runAbs(car, dt, au, st, brk, dir, A.abs > 0 ? aid(car, 'abs', A.abs) : null, B[0] + B[1] + B[2] + B[3] > 1, A.abs >= 1);
  if (Math.abs(mzB) > 1 && brk > 0.05 && A.sc > 0) {
    // braking while unstable: ease the brakes on the inside wheels pulling the car round (applied after ABS so it persists)
    const rel = clamp(1 - Math.abs(mzB) / 4000, 0.2, 1), o = mzB < 0 ? 0 : 1;
    W[o].absF = Math.min(W[o].absF, rel); W[o + 2].absF = Math.min(W[o + 2].absF, rel);
  }
  return thr;
}

export { AID_PRESETS, aidsPreset, steerLevel, crawlLock, aidSteerLimit, applyAids };
