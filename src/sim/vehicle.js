// Vehicle dynamics: 6-DOF rigid body, raycast suspension, relaxed combined-slip tyres, implicit wheel
// spin solver, engine + hybrid motor in the gearbox + sequential gearbox + limited-slip diff, active aero, assists.
// Pure JS, allocation-free per step. Body frame: +X right, +Y up, -Z forward, origin at the CG.
// World: +Y up, X east, Z south. Wheel order: FL, FR, RL, RR. Steering angle is positive to the RIGHT.
import { clamp, saturate, smoothstep, lerp, sign, quat, mulberry32 } from '../core/math.js';
import { SURF } from '../world/track/track.js';
import { G, AIR_DENSITY, RAD_TO_RPM, engineTorque, motorAxleTorque, brakePressureAt, brakePedalDemand, gearForSpeed, aeroClA, aeroCdA, aeroDownforce } from './params.js';
import { SURFACE, makeTire, tireForce, tireMu, surfaceSink } from './tire.js';
import { applyAids, aidSteerLimit } from './aids.js';

const RPM = 1 / RAD_TO_RPM;      // rpm -> rad/s
const KAPPA_MAX = 2.5, BETA_MAX = 3.0;

class Wheel {
  constructor(i, p) {
    this.front = i < 2;
    this.radius = this.front ? p.wheelRadius : p.wheelRadiusR;
    this.left = (i & 1) === 0;
    const wl = p.wheelLocal[i], cg = p.cgLocal;
    this.bx = wl[0] - cg[0]; this.by = wl[1] - cg[1]; this.bz = wl[2] - cg[2];   // hub, body frame, static
    this.spring = this.front ? p.springF : p.springR;
    this.damper = this.front ? p.damperF : p.damperR;
    this.bump = this.front ? p.bumpF : p.bumpR;
    this.staticLoad = this.front ? p.staticLoadF : p.staticLoadR;
    this.preload = this.staticLoad - (this.front ? p.unsprungF : p.unsprungR) * G;   // spring preload: sprung share only
    this.tyreStatic = this.staticLoad / p.tyreRate;   // static tyre deflection (m)
    this.defl = 0; this.tyreF = 0;
    this.brakeMax = this.front ? p.brakeTorqueF : p.brakeTorqueR;
    this.gripScale = this.front ? 1 : p.tire.rearGrip;
    // ---- state
    this.omega = 0;        // spin rate (rad/s), + = rolling forward
    this.spin = 0;         // accumulated spin angle (rad)
    this.kappa = 0;        // relaxed slip ratio
    this.beta = 0;         // relaxed tan(slip angle)
    this.comp = 0;         // suspension compression from static (m), + = compressed
    this.compVel = 0;
    this.contact = false;
    this.absF = 1;
    this.absI = 1;         // ABS slip controller: integral state
    this.brakeTemp = 430;  // disc bulk temperature (deg C)
    this.brakeFlash = 0;   // friction-surface excess over the bulk (K)
    this.hint = -1;
    this.slipScale = 1;
    // ---- per-step scratch
    this.rawLoad = 0;
    this.cx = 0; this.cy = 0; this.cz = 0;          // contact point (world)
    this.nx = 0; this.ny = 1; this.nz = 0;          // ground normal
    this.fx = 0; this.fy = 0; this.fz = -1;         // rolling direction on the ground
    this.lx = -1; this.ly = 0; this.lz = 0;         // left direction on the ground
    this.Fa = 0; this.Bw = 0; this.Fs = 0; this.lim = 0; this.Fres = 0; this.FresLat = 0;
    // ---- public outputs
    this.load = 0;                 // N
    this.onGround = false;
    this.surface = SURF.ASPHALT;
    this.slipRatio = 0;            // longitudinal slip ratio (+ = wheelspin, - = braking/lock)
    this.vl = 0;                   // ground speed of the contact patch along the rolling direction (m/s)
    this.slipAngle = 0;            // rad
    this.slip = 0;                 // combined slip, normalised so 1 = peak grip
    this.steer = 0;                // rad, + right
    this.brakeGlow = 0;            // 0..1
    this.px = 0; this.py = 0; this.pz = 0;          // wheel centre (world)
    this.surf = { s: 0, d: 0, i: 0, u: 0, y: 0, nx: 0, ny: 1, nz: 0, type: 0, edge: 0, side: 0, wallDist: 0 };
    // ---- previous fixed-step values (render interpolation)
    this.pComp = 0; this.pSpin = 0; this.pSteer = 0;
  }
}

class Car {
  constructor(track, params, index = 0, events = null) {
    this.track = track;
    this.p = params;
    this.index = index;
    this.events = events || [];
    this.overtakeEligible = params.carClass === 'f1';
    this.startPhase = false;
    this.lampPhase = (index * 0.6180339887) % 1;      // each car's light controller runs on its own clock
    this.tire = makeTire(params.tire);
    // ---- rigid body state
    this.pos = new Float64Array(3);        // CG, world
    this.vel = new Float64Array(3);        // world
    this.quat = new Float64Array([0, 0, 0, 1]);   // body -> world
    this.angVelB = new Float64Array(3);    // body frame
    this.angVel = new Float64Array(3);     // world (derived each step)
    this.fwd = new Float64Array([0, 0, -1]);      // unit forward (world)
    this.up = new Float64Array([0, 1, 0]);
    this.right = new Float64Array([1, 0, 0]);
    this.accel = new Float64Array(3);      // world acceleration of the CG (last step, incl. gravity)
    this.wheels = [new Wheel(0, params), new Wheel(1, params), new Wheel(2, params), new Wheel(3, params)];
    this.heaveForce = new Float64Array(2);   // extra support per wheel, N, one command per axle
    this.rollForce = new Float64Array(2);    // opposing left/right actuator forces, N
    this._aidB = new Float64Array(4);        // per-wheel aid brake torque (aids.js)
    // ---- controls
    this.input = { steer: 0, keyboardSteer: false, throttle: 0, brake: 0, handbrake: 0, boost: null, straightHit: false };
    this.assists = { abs: 2, tc: 2, sc: 1, steerHelp: 0, autoGears: true, autoBoost: true };
    this.allowReverse = false;
    this.boostUnlimited = false;
    this.gripScale = 1;
    this.boostEnergy = 1;
    // active aero actuators and their public, normalised state (see AERO CHANNELS at the top of src/world/carslot.js)
    this.aero = { trim: 0, frontFlap: 1, rearWing: 1, airBrake: 0, lowDrag: 0, straightMode: 0, zoneAvailable: 0, downforce: 0 };
    this._rand = mulberry32(index * 2654435761 + 12345);
    this.s = 0; this.d = 0; this.trackHint = -1;
    // ---- scratch
    this._dt = 0; this._e = null;
    this._tf = { fx: 0, fy: 0, dfx: 0, rho: 0, lim: 0 };
    this._loc = { s: 0, d: 0, i: 0, u: 0 };
    this._psurf = { s: 0, d: 0, i: 0, u: 0, y: 0, nx: 0, ny: 1, nz: 0, type: 0, edge: 0, side: 0, wallDist: 0 };
    this._esf = { s: 0, d: 0, i: 0, u: 0, y: 0, nx: 0, ny: 1, nz: 0, type: 0, edge: 0, side: 0, wallDist: 0 };   // tyre envelope samples
    this._frame = {};
    // ---- previous fixed-step pose (render interpolation)
    this.pPos = new Float64Array(3); this.pQuat = new Float64Array([0, 0, 0, 1]);
    this._resetDynamics(0);
  }

  _resetDynamics(speed) {
    const p = this.p;
    this.accel.fill(0);
    this.heaveForce.fill(0); this.rollForce.fill(0); this.diffCapacity = p.activeDiff.preload;
    this.draft = 0; this.dirtyAir = 0;
    this.gear = speed < 0 ? -1 : gearForSpeed(p, Math.abs(speed));
    this.pendingGear = this.gear; this.shiftTimer = 0; this.shiftCool = 0; this._shiftReq = 0;
    this.engW = Math.max(p.idleRpm * RPM, (speed / p.wheelRadiusR) * (this.gear > 0 ? p.ratios[this.gear - 1] : 0));
    this.rpm = this.engW / RPM;
    this._locked = false; this.turboSpool = 0;
    this.tcF = 1; this._tcI = 1; this._tcB = 1; this._tcFF = 1; this._launchL = -1; this.scCut = 1; this._rRef = 0;
    this._aidB.fill(0); this._aidMz = 0; this._mzT = 0; this._aAvail = 0; this._fcap = 0;
    this._iceSpare = 0; this._coastShare = 1; this.boostLevel = 0; this.boostActive = false; this.motorPower = 0; this.regenPower = 0; this.liftRegen = 0;
    this.overtake = 0; this.lamp = 0; this._lampNext = 0; this._lampPend = 0; this._lampHeld = 0;
    this._brakePressure = brakePressureAt(p, speed);
    const ae = this.aero;
    ae.trim = 0; ae.frontFlap = ae.rearWing = 1; ae.airBrake = 0; ae.lowDrag = 0; ae.straightMode = 0; ae.zoneAvailable = 0; ae.downforce = 0;
    this._ldT = 0; this._ldExitT = 0; this._ldActive = false; this._latGFilt = 0; this._straightOn = false; this._rideK = 1;
    this._thr = 0; this._brk = 0; this._hb = 0; this._thrSlow = 0; this._popArmed = true; this._pops = 0; this._popT = 0; this._revT = 0;
    this.speed = Math.abs(speed); this.forwardSpeed = speed; this.lateralSpeed = 0;
    this.throttle = 0; this.brake = 0; this.steer = 0; this.steerAngle = 0; this._steerCmd = 0;
    this.tcActive = false; this.absActive = false; this.scActive = false;
    this.kerbRumble = 0; this.offTrack = 0; this.airborne = false;
    this._bottomT = 0; this._scrapeT = 0;
  }

  _emit(ev) { ev.car = this.index; this.events.push(ev); }

  // Places the car on the track surface at track coords (s, d) pointing along the track (plus yaw, rad, + left).
  reset(s, d, speed = 0, yaw = 0) {
    const tr = this.track, p = this.p;
    const f = tr.frame(s, this._frame);
    const x = f.x + f.lx * d, z = f.z + f.lz * d;
    const sf = this._psurf;
    tr.surface(x, z, f.i, sf);
    const nx = sf.nx, ny = sf.ny, nz = sf.nz;
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    let fx = f.tx * cy + f.lx * sy, fy = 0, fz = f.tz * cy + f.lz * sy;
    const dn = fx * nx + fy * ny + fz * nz;
    fx -= nx * dn; fy -= ny * dn; fz -= nz * dn;
    const fl = Math.hypot(fx, fy, fz); fx /= fl; fy /= fl; fz /= fl;
    const rx = fy * nz - fz * ny, ry = fz * nx - fx * nz, rz = fx * ny - fy * nx;   // right = forward x up
    quat.fromBasis(this.quat, [rx, ry, rz], [nx, ny, nz], [-fx, -fy, -fz]);
    this.pos[0] = x + nx * p.cgHeight; this.pos[1] = sf.y + ny * p.cgHeight; this.pos[2] = z + nz * p.cgHeight;
    this.vel[0] = fx * speed; this.vel[1] = fy * speed; this.vel[2] = fz * speed;
    this.angVelB[0] = this.angVelB[1] = this.angVelB[2] = 0;
    this.angVel[0] = this.angVel[1] = this.angVel[2] = 0;
    for (const w of this.wheels) {
      w.omega = speed / w.radius; w.vl = speed; w.kappa = 0; w.beta = 0; w.comp = 0; w.compVel = 0; w.defl = w.tyreStatic; w.tyreF = w.staticLoad;
      w.contact = false; w.absF = 1; w.absI = 1; w.hint = sf.i; w.load = w.staticLoad; w.onGround = true; w.slip = 0; w.slipRatio = 0; w.slipAngle = 0;
      w.steer = 0; w.slipScale = 1; w.Fa = 0; w.Bw = 0; w.Fs = 0; w.lim = 0; w.Fres = 0; w.FresLat = 0;
      w.surface = sf.type;
    }
    this._resetDynamics(speed);
    this.s = tr.wrapS(s); this.d = d; this.trackHint = sf.i;
    this.fwd[0] = fx; this.fwd[1] = fy; this.fwd[2] = fz;
    this.up[0] = nx; this.up[1] = ny; this.up[2] = nz;
    this.right[0] = rx; this.right[1] = ry; this.right[2] = rz;
    this._updateWheelCentres();
    this.savePrev();
  }

  savePrev() {
    const a = this.pPos, b = this.pos, c = this.pQuat, d = this.quat;
    a[0] = b[0]; a[1] = b[1]; a[2] = b[2];
    c[0] = d[0]; c[1] = d[1]; c[2] = d[2]; c[3] = d[3];
    for (let i = 0; i < 4; i++) { const w = this.wheels[i]; w.pComp = w.comp; w.pSpin = w.spin; w.pSteer = w.steer; }
  }

  // Manual gearbox request: +1 up, -1 down (consumed on the next step).
  requestShift(dir) { this._shiftReq = dir; }

  // Both front calipers receive the same pedal pressure before ABS. Full assist modulates rear
  // brake-by-wire demand with the load available at each rear wheel.
  _brakeTorque(w, brk) {
    const demand = brakePedalDemand(brk);
    const limit = w.brakeMax * this._brakePressure;
    return demand * (w.front || this.assists.abs < 2 ? limit : Math.min(limit, w.lim * w.radius * 1.08));
  }

  _driveDemand(throttle) {
    const p = this.p, axle = (this.wheels[2].omega + this.wheels[3].omega) * 0.5;
    let engine = 0;
    if (this.gear > 0 && this.rpm < p.limiterRpm) {
      engine = throttle * engineTorque(p, this.rpm);
      if (p.turbo) engine *= lerp(p.turbo.minTorqueFraction, 1, this.turboSpool);
      if (this.rpm > p.redline) engine *= (p.limiterRpm - this.rpm) / (p.limiterRpm - p.redline);
      engine *= p.ratios[this.gear - 1];
    }
    let elec = 0;
    if (p.carClass === 'f1') {
      const nom = this.gear > 0 ? throttle * motorAxleTorque(p, axle, p.autoBoostPower) : 0;
      const p2p = this.boostLevel * motorAxleTorque(p, axle, Math.max(0, p.boostPower - p.autoBoostPower));
      elec = Math.min(p.motorTorque * p.motorReduction, nom + p2p);
    } else {
      elec = this.boostLevel * motorAxleTorque(p, axle);
    }
    return (engine + elec) * p.efficiency / p.wheelRadiusR;
  }

  _limitSplitBraking(brk) {
    // Only limit yaw from different surfaces. In a normal corner the loaded outside wheel can brake harder.
    for (let i = 0; i < 4; i += 2) {
      const l = this.wheels[i], r = this.wheels[i + 1];
      if (SURFACE[l.surface].mu * l.gripScale === SURFACE[r.surface].mu * r.gripScale) continue;
      const k = l.front ? this.p.absSplit : 1;
      const tl = this._brakeTorque(l, brk) * l.absF, tr = this._brakeTorque(r, brk) * r.absF;
      if (tl > k * tr + 1) l.absF *= k * tr / tl;
      else if (tr > k * tl + 1) r.absF *= k * tl / tr;
    }
  }

  steerLimit(u) { return aidSteerLimit(this, u); }

  _latGrip(v) { const p = this.p, df = aeroDownforce(p, v); return tireMu(this.tire, (p.mass * G + df) / 4) * 0.96 * (G + df / p.mass); }
  // Grip multiplier of the surface under the car (mean over the wheels on the ground; 1 = asphalt), cornering ease included.
  _surfMu() {
    let s = 0, n = 0;
    for (const w of this.wheels) if (w.onGround) { const sp = SURFACE[w.surface || 0]; s += sp.mu * (sp.cornerEase || 1); n++; }
    return n ? s / n : 1;
  }

  // Active aero controller: picks the wing trim and air brake for this step and moves the actuators toward them
  // (first-order with a slew-rate limit, so the downforce never jumps). Writes this.aero (normalised channels).
  //   F1        FIA straight mode: zone-gated, disabled in rain, shortened in drying conditions; AI opens automatically
  //             in zone at throttle, human toggles per zone via inp.straightHit (auto-clears on brake/lift/zone exit).
  //   LMH/RB17  asymmetric-hysteresis low-drag on straights using filtered lateral g and physical road-wheel angle so
  //             small lane-adjustment taps stay in low drag while corner entry or braking immediately restores downforce.
  _activeAero(dt, u, thr, brk, st, wy) {
    const p = this.p, X = p.activeAero, ae = this.aero, au = Math.abs(u);
    const rawLatG = Math.abs(au * wy) / G;
    this._latGFilt += (rawLatG - this._latGFilt) * (1 - Math.exp(-dt / 0.12));
    const f1 = p.carClass === 'f1';
    const rain = p.tire.mu < p.dryTireMu * 0.85;
    const lowGrip = p.tire.mu < p.dryTireMu * 0.95;
    const inZone = f1 && !rain && !!this.track.straightModeAt?.(this.s, lowGrip);
    ae.zoneAvailable = inZone ? 1 : 0;
    let ldT = 0;
    if (f1) {
      if (this.aiActive) {
        this._straightOn = inZone && u > 0 && this.gear > 0 && thr >= 0.90 && brk < 0.02 && !this.airborne;
      } else {
        if (this.input.straightHit) {
          this.input.straightHit = false;
          if (inZone && this.gear > 0 && thr >= 0.85 && brk < 0.02 && !this.airborne) {
            this._straightOn = !this._straightOn;
          }
        }
        if (!inZone || brk >= 0.02 || thr < 0.85 || this.airborne || this.gear <= 0) {
          this._straightOn = false;
        }
      }
      ldT = this._straightOn ? 1 : 0;
    } else {
      const enterSteer = X.lowDragSteerAngle ?? 0.016;
      const exitSteer = X.lowDragExitSteerAngle ?? 0.028;
      const enterLatG = X.lowDragLatG ?? 0.45;
      const exitLatG = X.lowDragExitLatG ?? 1.25;
      const enterTime = X.lowDragEnterTime ?? 0.20;
      const exitTime = X.lowDragExitTime ?? 0.12;
      const absWheel = Math.abs(this.steerAngle);
      if (!this._ldActive) {
        const canEnter = u > X.lowDragSpeed && thr > 0.95 && brk < 0.02
          && this._latGFilt < enterLatG && absWheel < enterSteer && !this.airborne;
        this._ldT = canEnter ? this._ldT + dt : 0;
        if (this._ldT >= enterTime) { this._ldActive = true; this._ldExitT = 0; }
      } else {
        const hardExit = brk >= 0.02 || thr < 0.90 || this.airborne || u < X.lowDragSpeed - 4;
        if (hardExit) {
          this._ldActive = false; this._ldT = 0; this._ldExitT = 0;
        } else {
          const softExit = this._latGFilt > exitLatG || absWheel > exitSteer;
          this._ldExitT = softExit ? this._ldExitT + dt : 0;
          if (this._ldExitT >= exitTime) { this._ldActive = false; this._ldT = 0; this._ldExitT = 0; }
        }
      }
      ldT = this._ldActive ? 1 : 0;
    }
    const abT = X.airBrake !== false && u > 2 ? saturate((brk - X.airBrakePedal) / (1 - X.airBrakePedal)) * saturate((u - X.airBrakeSpeed) / 8) : 0;
    const trimT = ldT * X.lowDragTrim;
    const k = 1 - Math.exp(-dt / X.tau), lim = X.rate * dt;
    const mv = (x, t) => x + clamp((t - x) * k, -lim, lim);
    ae.trim = mv(ae.trim, trimT);
    ae.airBrake = mv(ae.airBrake, abT);
    ae.lowDrag = saturate(ae.trim) * (ldT || ae.lowDrag > 0.01 ? 1 : 0);
    ae.straightMode = ldT && X.lowDragTrim > 0 ? 1 : 0;
    ae.frontFlap = ae.rearWing = 1 - ae.trim;
  }

  _setDt(dt) {
    this._dt = dt;
    const e = (k) => 1 - Math.exp(-k * dt);
    this._e = { steer: 1 - Math.exp(-dt / this.p.steerTau), steerAI: 1 - Math.exp(-dt / this.p.steerTauAI), k80: e(80), k16: e(16), k30: e(30), k12: e(12), k7: e(7), k25: e(25) };
    this._e.suspension = this.p.activeSuspension ? e(1 / this.p.activeSuspension.responseTime) : 0;
    this._e.turbo = this.p.turbo ? e(1 / this.p.turbo.timeConstant) : 0;
    this._e.diff = e(1 / this.p.activeDiff.responseTime);
  }

  // Suspension forces and the unsprung masses (one step). Per wheel: spring (with its static preload), damper
  // (digressive above the knee, implicit), bump stop, plus the axle's anti-roll bar and heave element and the active
  // suspension when the car has one. Writes w.load (tyre normal load, for grip) and w.rawLoad (the force the wheel
  // passes to the body along the suspension axis = tyre force - unsprung inertia).  gAx: gravity along the axis.
  _suspensionLoads(dt, gAx) {
    const p = this.p, cfg = p.activeSuspension, w = this.wheels;
    const frontPair = w[0].contact && w[1].contact, rearPair = w[2].contact && w[3].contact;
    const roll = frontPair && rearPair
      ? 0.5 * ((w[0].comp - w[1].comp) / p.trackF + (w[2].comp - w[3].comp) / p.trackR) : 0;
    const moment = cfg ? clamp(roll * cfg.rollGain, -cfg.maxRollMoment, cfg.maxRollMoment) : 0;
    const frontShare = cfg ? saturate(cfg.rollFront + this._brk * cfg.brakeFrontShift + this._thr * cfg.driveFrontShift) : 0;
    const k = this._e.suspension;
    for (let axle = 0; axle < 2; axle++) {
      const left = w[2 * axle], right = w[2 * axle + 1], pair = left.contact && right.contact;
      if (cfg) {
        const aeroShare = axle === 0 ? p.aero.balance : 1 - p.aero.balance;
        const heave = cfg.heightGain * (left.comp + right.comp) / 2 + cfg.aeroSupport * this.aero.downforce * aeroShare / 2;
        this.heaveForce[axle] += ((pair ? clamp(heave, -cfg.maxHeave, cfg.maxHeave) : 0) - this.heaveForce[axle]) * k;
        const targetRoll = moment * (axle === 0 ? frontShare : 1 - frontShare) / (axle === 0 ? p.trackF : p.trackR);
        this.rollForce[axle] += (targetRoll - this.rollForce[axle]) * k;
      }
      const bar = (axle === 0 ? p.arbF : p.arbR) * (left.comp - right.comp);
      const common = this.heaveForce[axle];
      const roll2 = bar + this.rollForce[axle];
      this._corner(left, dt, gAx, common + roll2);
      this._corner(right, dt, gAx, common - roll2);
    }
  }

  _corner(w, dt, gAx, extra) {
    const p = this.p, mu = w.front ? p.unsprungF : p.unsprungR;
    const c = w.comp, v = w.compVel, av = Math.abs(v);
    let Fsp = w.preload + w.spring * c + extra;
    const over = c - w.bump;
    if (over > 0) Fsp += p.bumpStopK * over * (1 + over / 0.01);
    // digressive damper, linearised about the current velocity for an implicit step
    const knee = p.damperKnee, cl = w.damper, ch = w.damper * p.damperHigh;
    const Fd = av <= knee ? cl * v : sign(v) * (cl * knee + ch * (av - knee));
    const ce = av <= knee ? cl : ch;
    const ct = w.contact ? p.tyreDamp : 0;
    const Fnet = w.tyreF - Fsp - Fd - mu * gAx;
    let v1 = (mu * v + dt * (Fnet + ce * v + ct * v)) / (mu + dt * (ce + ct));
    let c1 = c + v1 * dt;
    const hi = w.bump + 0.03;
    if (c1 < -p.droop) { c1 = -p.droop; if (v1 < 0) v1 = 0; }
    else if (c1 > hi) { c1 = hi; if (v1 > 0) v1 = 0; }
    const a = (v1 - v) / dt;
    w.comp = c1; w.compVel = v1;
    w.load = w.tyreF;
    w.rawLoad = w.tyreF - mu * a;          // what the wheel passes to the body (its weight is in the body's mass)
  }

  _startShift(dir) {
    const p = this.p, g0 = this.gear;
    let g = g0 + dir;
    if (g0 === -1) g = dir > 0 ? 1 : -1;
    else if (g <= 0) g = (this.allowReverse && Math.abs(this.forwardSpeed) < 2.5) ? -1 : 1;
    if (g > p.ratios.length) g = p.ratios.length;
    if (g === g0) return;
    if (g > 0 && g0 > 0 && dir < 0) {
      const rpmNew = Math.abs(this.forwardSpeed) / p.wheelRadiusR * p.ratios[g - 1] / RPM;
      if (rpmNew > p.limiterRpm + 250) return;          // refuse a money shift
    }
    this.pendingGear = g;
    this.shiftTimer = dir > 0 ? p.shiftUpTime : p.shiftDownTime;
    this._emit({ type: 'shift', gear: g, up: dir > 0 });
  }

  // Driver aids, gearbox logic, steering: turns raw inputs into applied controls.
  _driver(dt, u, vbx) {
    const p = this.p, A = this.assists, inp = this.input, W = this.wheels, E = this._e;
    let thr = clamp(+inp.throttle || 0, 0, 1), brk = clamp(+inp.brake || 0, 0, 1);
    const hb = clamp(+inp.handbrake || 0, 0, 1);
    const au = Math.abs(u);
    const shifting = this.shiftTimer > 0;
    // ---- reverse: hold the brake at rest to select R, throttle to return to 1st (auto gearbox)
    if (this.allowReverse && A.autoGears && !shifting) {
      if (this.gear > 0) {
        if (u < 1.2 && brk > 0.4 && thr < 0.1) { this._revT += dt; if (this._revT > 0.4) { this._revT = 0; this._startShift(-1); } } else this._revT = 0;
      } else if (this.gear < 0) {
        if (thr > 0.25 && brk < 0.1 && u > -1.5) { this._revT += dt; if (this._revT > 0.12) { this._revT = 0; this._startShift(1); } } else this._revT = 0;
      }
    }
    if (this.gear < 0) {
      if (A.autoGears) { const t = thr; thr = Math.min(brk, p.reverseThrottle); brk = t; }
      else thr = Math.min(thr, p.reverseThrottle);
    }
    if (au < 0.5 && thr < 0.03) brk = Math.max(brk, 0.3);            // hold at rest
    const dir = this.gear < 0 ? -1 : 1;

    const wy = this.angVelB[1];                              // yaw rate, + = turning left
    const st = clamp(+inp.steer || 0, -1, 1);
    const ksRear = Math.max(W[2].kappa, W[3].kappa) * dir;
    thr = applyAids(this, dt, u, vbx, st, thr, brk, dir, shifting);

    // ---- gearbox
    if (shifting) {
      this.shiftTimer -= dt;
      if (this.shiftTimer <= 0) { this.gear = this.pendingGear; this.shiftCool = p.shiftCooldown; }
    } else {
      if (this.shiftCool > 0) this.shiftCool -= dt;
      let req = this._shiftReq;
      this._shiftReq = 0;
      if (req === 0 && A.autoGears && this.gear > 0 && this.shiftCool <= 0) {
        // Downshifts go by road speed, so a locked or spinning axle cannot fool the gearbox.
        const g = this.gear, rpm = this.rpm;
        const rpmDown = au / p.wheelRadiusR * (g > 1 ? p.ratios[g - 2] : 0) / RPM;
        const roadRpm = au * p.ratios[g - 1] / (p.wheelRadiusR * RPM);
        if (g < p.ratios.length && this._locked && rpm > p.shiftUpRpm && thr > 0.15 &&
            (ksRear < 0.3 || roadRpm >= p.shiftUpRpm * 0.98)) req = 1;
        else if (g > 1) {
          const lim = brk > 0.05 ? p.shiftDownBrakeRpm : thr > 0.5 ? p.shiftDownPowerRpm : p.shiftDownCoastRpm;
          if (rpmDown < lim) req = -1;
        }
      }
      if (req !== 0) this._startShift(req);
    }

    // Push-to-Pass (F1 +100 kW delta) and hybrid boost (LMH/RB17 +149 kW) share the same request contract:
    // explicit inp.boost from Race/player/AI, or standalone fallback above boostReserve when autoBoost is on.
    const f1 = p.carClass === 'f1';
    this.overtakeEligible = f1 && (!this.ai || this.ai.mode === 'race');
    const requested = inp.boost ?? (A.autoBoost !== false && this.boostEnergy > p.boostReserve);
    const reverse = this.gear < 0 && !shifting;
    const hasCharge = this.boostUnlimited || this.boostEnergy > (reverse ? 0 : p.reverseReserve);
    const deploy = ((requested && this.gear > 0 && (!f1 || this.overtakeEligible)) || reverse) && thr > 0 && brk < 0.03 && !hb && hasCharge;
    const demand = deploy ? thr : 0;
    if (deploy) {
      this.boostLevel += (demand - this.boostLevel) * E.k12;
      if (!demand && this.boostLevel < 0.001) this.boostLevel = 0;
    } else this.boostLevel = 0;
    this._activeAero(dt, u, thr, brk, st, wy);

    // ---- exhaust pops on lift-off
    this._thrSlow += (thr - this._thrSlow) * E.k7;
    if (thr > 0.3) this._popArmed = true;
    if (this._popArmed && this._thrSlow > 0.55 && thr < 0.1 && this.rpm > p.redline * 0.64) {
      this._popArmed = false; this._pops = 1 + ((this._rand() * 3) | 0); this._popT = 0.03 + this._rand() * 0.08;
    }
    if (this._pops > 0) {
      this._popT -= dt;
      if (this._popT <= 0) { this._pops--; this._popT = 0.05 + this._rand() * 0.13; this._emit({ type: 'backfire' }); }
    }

    this._thr = thr; this._brk = brk; this._hb = hb;
    this.throttle = thr; this.brake = brk;
  }

  // fwd / up / right, the world angular velocity, speed and the wheel centres, from the pose and body rates
  // (each step; and for a car whose state arrives over the network)
  updateBasis() {
    const q = this.quat, wb = this.angVelB, vel = this.vel;
    const qx = q[0], qy = q[1], qz = q[2], qw = q[3];
    const R00 = 1 - 2 * (qy * qy + qz * qz), R01 = 2 * (qx * qy - qw * qz), R02 = 2 * (qx * qz + qw * qy);
    const R10 = 2 * (qx * qy + qw * qz), R11 = 1 - 2 * (qx * qx + qz * qz), R12 = 2 * (qy * qz - qw * qx);
    const R20 = 2 * (qx * qz - qw * qy), R21 = 2 * (qy * qz + qw * qx), R22 = 1 - 2 * (qx * qx + qy * qy);
    this.right[0] = R00; this.right[1] = R10; this.right[2] = R20;
    this.up[0] = R01; this.up[1] = R11; this.up[2] = R21;
    this.fwd[0] = -R02; this.fwd[1] = -R12; this.fwd[2] = -R22;
    this.angVel[0] = R00 * wb[0] + R01 * wb[1] + R02 * wb[2];
    this.angVel[1] = R10 * wb[0] + R11 * wb[1] + R12 * wb[2];
    this.angVel[2] = R20 * wb[0] + R21 * wb[1] + R22 * wb[2];
    this.speed = Math.sqrt(vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]);
    this._updateWheelCentres();
  }

  _updateWheelCentres() {
    const pos = this.pos, R = this.right, U = this.up, F = this.fwd;
    for (let i = 0; i < 4; i++) {
      const w = this.wheels[i], bx = w.bx, by = w.by + w.comp, bz = w.bz;
      w.px = pos[0] + R[0] * bx + U[0] * by - F[0] * bz;
      w.py = pos[1] + R[1] * bx + U[1] * by - F[1] * bz;
      w.pz = pos[2] + R[2] * bx + U[2] * by - F[2] * bz;
    }
  }

  // Advances the car by one fixed step.
  step(dt) {
    if (dt !== this._dt) this._setDt(dt);
    const p = this.p, track = this.track, T = this.tire, tt = p.tire, tf = this._tf;
    const pos = this.pos, vel = this.vel, q = this.quat, wb = this.angVelB, W = this.wheels;
    const qx = q[0], qy = q[1], qz = q[2], qw = q[3];
    const r00 = 1 - 2 * (qy * qy + qz * qz), r01 = 2 * (qx * qy - qw * qz), r02 = 2 * (qx * qz + qw * qy);
    const r10 = 2 * (qx * qy + qw * qz), r11 = 1 - 2 * (qx * qx + qz * qz), r12 = 2 * (qy * qz - qw * qx);
    const r20 = 2 * (qx * qz - qw * qy), r21 = 2 * (qy * qz + qw * qx), r22 = 1 - 2 * (qx * qx + qy * qy);
    const wx = r00 * wb[0] + r01 * wb[1] + r02 * wb[2];
    const wy = r10 * wb[0] + r11 * wb[1] + r12 * wb[2];
    const wz = r20 * wb[0] + r21 * wb[1] + r22 * wb[2];
    const vx = vel[0], vy = vel[1], vz = vel[2];
    const vbx = r00 * vx + r10 * vy + r20 * vz;      // right
    const vbz = r02 * vx + r12 * vy + r22 * vz;      // back
    const u = -vbz;
    this.forwardSpeed = u; this.lateralSpeed = vbx;
    this._brakePressure = brakePressureAt(p, u);

    this._driver(dt, u, vbx);

    const m = p.mass, Ls = p.strut;
    let Fx = 0, Fy = -m * G, Fz = 0, Tx = 0, Ty = 0, Tz = 0;
    const px = pos[0], py = pos[1], pz = pos[2];
    const hsp = Math.hypot(vx, vz);
    const dnx = -r01, dny = -r11, dnz = -r21;       // suspension travel direction (body down)

    // ---------------------------------------------------------------- 1. contacts: tyre springs on unsprung masses
    // Each wheel is an unsprung mass moving along the suspension axis. The tyre (radial spring and damper, enveloping
    // the road over its contact patch) pushes it up; the suspension (spring, damper, bump stop, anti-roll bar, heave
    // element) joins it to the body. The tyre's load sets its grip, the body feels what the wheel passes on, so a kerb
    // strike loads the tyre and moves the wheel first and reaches the chassis through the spring and damper.
    let airWheels = 0;
    const hp = p.tire.patchHalf, fh0 = -r02, fh2 = -r22, fhl = 1 / (Math.hypot(fh0, fh2) || 1);
    const ex = fh0 * fhl * hp, ez = fh2 * fhl * hp, esf = this._esf;
    for (let i = 0; i < 4; i++) {
      const w = W[i], Rw = w.radius, reach = Ls + Rw;
      const mbx = w.bx, mby = w.by + Ls, mbz = w.bz;
      const Mx = px + r00 * mbx + r01 * mby + r02 * mbz;
      const My = py + r10 * mbx + r11 * mby + r12 * mbz;
      const Mz = pz + r20 * mbx + r21 * mby + r22 * mbz;
      const gxw = Mx + dnx * reach, gzw = Mz + dnz * reach;
      const sf = w.surf;
      track.surface(gxw, gzw, w.hint, sf);
      w.hint = sf.i;
      // The patch is ~2 x patchHalf long: a kerb edge or a crest lifts the effective road progressively as the
      // tread rolls over it (tyre enveloping) instead of as a step under a single point.
      // Across the tread (~a third of the tread width either side) the same holds for a kerb's sloping edge.
      // (Mid-road the surface is planar at the patch's scale, where the envelope equals the centre sample: it is only
      // taken near the edges and kerbs.)
      let gy = sf.y;
      if (hp > 0 && hsp > 0.5 && (sf.edge > -0.8 || sf.type !== 0)) {
        const tw = (w.front ? tt.treadF : tt.treadR) / 3, lx = -ez / hp * tw, lz = ex / hp * tw;
        track.surface(gxw + ex, gzw + ez, sf.i, esf); let ys = esf.y;
        track.surface(gxw - ex, gzw - ez, sf.i, esf); ys += esf.y;
        track.surface(gxw + lx, gzw + lz, sf.i, esf); ys += esf.y;
        track.surface(gxw - lx, gzw - lz, sf.i, esf); ys += esf.y;
        gy = 0.4 * gy + 0.15 * ys;
      }
      const nx = sf.nx, ny = sf.ny, nz = sf.nz;
      const denom = dnx * nx + dny * ny + dnz * nz;
      let t = 1e9;
      if (denom < -0.25) t = ((gxw - Mx) * nx + (gy - My) * ny + (gzw - Mz) * nz) / denom;
      // tyre deflection: the free tyre reaches Rw + its static deflection below the hub (ride heights as specified)
      const defl = Ls - w.comp + Rw + w.tyreStatic - t;
      const dRate = w.contact ? clamp((defl - w.defl) / dt, -8, 8) : 0;
      w.defl = defl;
      w.contact = defl > 0;
      w.tyreF = w.contact ? Math.max(0, p.tyreRate * defl + p.tyreDamp * dRate) : 0;
      const tc = w.contact ? t : Ls - w.comp + Rw;
      w.cx = Mx + dnx * tc; w.cy = My + dny * tc; w.cz = Mz + dnz * tc;
      w.nx = nx; w.ny = ny; w.nz = nz;
      w.surface = sf.type;
    }
    this._suspensionLoads(dt, -dny * G);

    // ---------------------------------------------------------------- 2. tyre slip states and forces
    const sd = Math.sin(this.steerAngle), cd = Math.cos(this.steerAngle);
    const sxL = tt.relaxLong, sxS = tt.relaxLat;
    let rumble = 0, off = 0;
    for (let i = 0; i < 4; i++) {
      const w = W[i], Rw = w.radius;
      const load = w.load;
      w.onGround = load > 0;
      w.steer = w.front ? this.steerAngle : 0;
      if (load <= 0) {
        airWheels++;
        w.Fa = 0; w.Bw = 0; w.Fs = 0; w.lim = 0; w.Fres = 0; w.FresLat = 0;
        w.kappa *= 0.9; w.beta *= 0.9; w.slip = 0; w.slipRatio = 0; w.slipAngle = 0;
        continue;
      }
      const nx = w.nx, ny = w.ny, nz = w.nz;
      let fxw, fyw, fzw;
      if (w.front) { fxw = r00 * sd - r02 * cd; fyw = r10 * sd - r12 * cd; fzw = r20 * sd - r22 * cd; }
      else { fxw = -r02; fyw = -r12; fzw = -r22; }
      const dfn = fxw * nx + fyw * ny + fzw * nz;
      fxw -= nx * dfn; fyw -= ny * dfn; fzw -= nz * dfn;
      const fl = 1 / Math.sqrt(fxw * fxw + fyw * fyw + fzw * fzw);
      fxw *= fl; fyw *= fl; fzw *= fl;
      const lxw = ny * fzw - nz * fyw, lyw = nz * fxw - nx * fzw, lzw = nx * fyw - ny * fxw;   // left = n x f
      const rx = w.cx - px, ry = w.cy - py, rz = w.cz - pz;
      const vcx = vx + wy * rz - wz * ry, vcy = vy + wz * rx - wx * rz, vcz = vz + wx * ry - wy * rx;
      const vl = vcx * fxw + vcy * fyw + vcz * fzw;          // along the rolling direction
      w.vl = vl;
      const vs = vcx * lxw + vcy * lyw + vcz * lzw;          // to the left
      const sx = w.omega * Rw - vl, sy = -vs;
      const av = vl < 0 ? -vl : vl;
      const sp = SURFACE[w.surface];
      w.slipScale = sp.slip;
      // relaxed slip states (exact exponential; a pure spring at rest)
      const Ex = Math.exp(-av * dt / sxL), Gx = av > 1e-3 ? (1 - Ex) / av : dt / sxL;
      const Ey = Math.exp(-av * dt / sxS), Gy = av > 1e-3 ? (1 - Ey) / av : dt / sxS;
      let kappa = clamp(w.kappa * Ex + sx * Gx, -KAPPA_MAX, KAPPA_MAX);
      let beta = clamp(w.beta * Ey + sy * Gy, -BETA_MAX, BETA_MAX);
      w.kappa = kappa; w.beta = beta;
      tireForce(T, kappa, beta, load, sp.mu * w.gripScale * this.gripScale, sp.slip, tf);
      const ce = sp.cornerEase || 1;                       // extra cornering grip on loose surfaces (tire.js)
      let Fl = tf.fx, Fs = tf.fy * ce, cdw = 0;
      const cs = Math.sqrt(vl * vl + vs * vs);
      if (cs < tt.stillSpeed) {
        // low-speed bristle damping so a stopped car settles instead of ringing
        const wgt = smoothstep(tt.stillSpeed, 0.8, cs);
        if (wgt > 0) {
          const ls = load / tt.refLoad;
          cdw = tt.stillDampLong * ls * wgt;
          Fl += cdw * sx; Fs += tt.stillDampLat * ls * wgt * sy;
        }
      }
      const lim = tf.lim, latScale = tt.muLongRatio / ce;
      const mag = Math.hypot(Fl, Fs * latScale);
      if (mag > lim) {
        // saturated: the force no longer stiffens with wheel speed, so the spin solve is explicit here
        const k = lim / mag; Fl *= k; Fs *= k;
        w.Bw = 0;
      } else w.Bw = Rw * (tf.dfx * Gx + cdw);
      w.Fa = Fl; w.Fs = Fs;
      // The implicit wheel-speed update changes longitudinal force after this point. Reserve
      // the part of the friction ellipse already used by lateral force, including during trail braking.
      w.lim = Math.sqrt(Math.max(0, lim * lim - (Fs * latScale) ** 2));
      // rolling resistance + plough drag on loose surfaces
      w.Fres = -sp.rr * load * clamp(vl * 2, -1, 1);
      w.FresLat = 0;
      if (sp.sink > 0 && cs > 0.05) {
        // (viscous below 0.5 m/s, so a stopped car does not chatter against a Coulomb-like dig-in force)
        const Fp = surfaceSink(sp, cs) * load * Math.min(1, cs / 0.5) / cs;
        w.Fres -= Fp * vl; w.FresLat = -Fp * vs;
      }
      w.fx = fxw; w.fy = fyw; w.fz = fzw; w.lx = lxw; w.ly = lyw; w.lz = lzw;
      w.slipRatio = kappa; w.slipAngle = Math.atan(beta); w.slip = tf.rho;
      if (sp.rumble > rumble) rumble = sp.rumble;
      if (w.surface === SURF.GRASS || w.surface === SURF.GRAVEL) off++;
    }
    this.offTrack = off;
    this.airborne = airWheels === 4;
    this.kerbRumble = rumble * saturate((hsp - 3) / 22);

    // ---------------------------------------------------------------- 3. powertrain and wheel spin (implicit)
    const wFL = W[0], wFR = W[1], wRL = W[2], wRR = W[3];
    const gear = this.gear, shifting = this.shiftTimer > 0;
    const ratio = gear > 0 ? p.ratios[gear - 1] : 0;
    const axle = 0.5 * (wRL.omega + wRR.omega);
    const lockW = axle * ratio;
    const idleW = p.idleRpm * RPM;
    let engW, locked = false;
    if (shifting) {
      const pr = this.pendingGear > 0 ? p.ratios[this.pendingGear - 1] : 0;
      const tgt = Math.max(idleW, axle * pr);
      engW = this.engW + (tgt - this.engW) * this._e.k25;
    } else {
      // The clutch slips (engine held at the launch speed) until the wheels catch up with it.
      const launch = idleW + (gear > 0 ? this._thr : 0) * (p.launchRpm * RPM - idleW);
      if (ratio !== 0 && lockW >= p.clutchLockRpm * RPM && lockW >= launch * 0.985) { engW = lockW; locked = true; }
      else {
        const tgt = lockW > launch ? lockW : launch;
        engW = this.engW + (tgt - this.engW) * this._e.k16;
      }
    }
    this.engW = engW; this._locked = locked;
    const rpm = engW / RPM;
    this.rpm = rpm;
    const turbo = p.turbo;
    // Exhaust energy builds boost over several engine cycles. Ignition cuts during a shift
    // retain spool, and traction-control cuts still act on the delivered combustion torque.
    if (turbo && !shifting) this.turboSpool += (this._thr - this.turboSpool) * this._e.turbo;
    let Te = 0;
    // Off-throttle drag on the rear axle (engine braking, lift-off regen) as a share of what the rear tyres have left
    // beside their cornering force (friction circle): an F1 engine-braking map and brake-by-wire hold the coast torque
    // back while the rear tyres are working laterally, so lifting mid-corner does not pull the rear round.
    if (p.coastFrictionCircle) {
      const aPk = tt.peakSlipAngle, rl = Math.abs(Math.atan(wRL.beta)) / (aPk * wRL.slipScale), rr = Math.abs(Math.atan(wRR.beta)) / (aPk * wRR.slipScale);
      const use = Math.max(rl, rr);
      this._coastShare = Math.sqrt(saturate(1 - use * use));
    } else this._coastShare = 1;
    // slipper: engine braking and lift-off regen ease off when they start to drag the rear tyres past their peak
    const kr = -Math.min(wRL.kappa, wRR.kappa), k0 = tt.peakSlipRatio * 0.8;
    const slipper = kr > k0 ? saturate(1 - (kr - k0) / (k0 * 0.75)) : 1;
    if (!shifting && ratio !== 0) {
      const thr = this._thr * this.tcF * this.scCut;
      let full = engineTorque(p, rpm);
      if (turbo) full *= lerp(turbo.minTorqueFraction, 1, this.turboSpool);
      if (rpm >= p.limiterRpm) full = 0; else if (rpm > p.redline) full *= (p.limiterRpm - rpm) / (p.limiterRpm - p.redline);
      let eb = locked ? (p.engineBrake[0] + p.engineBrake[1] * rpm) * (1 - this._thr) : 0;
      if (eb > 0) eb = eb * slipper * this._coastShare;
      Te = thr * full - eb;
      // ICE power the driver (or traction control) leaves unused: the fuel-flow-limited engine can still make it,
      // and a hybrid with part-throttle harvesting turns it into charge through the MGU-K (energy store permitting)
      this._iceSpare = locked && gear > 0 ? Math.max(0, (1 - thr) * full) * engW : 0;
    } else this._iceSpare = 0;
    const f1 = p.carClass === 'f1';
    const available = Math.max(0, this.boostEnergy - (gear > 0 ? p.reverseReserve : 0));
    const storePowerMax = f1 ? Math.max(0, p.boostPower - p.autoBoostPower) : p.boostPower;
    const powerBudget = this.boostUnlimited ? storePowerMax : Math.min(storePowerMax, available * p.boostCapacity / dt);
    const reverseDrive = gear < 0 && !shifting;
    let nomDrive = 0, p2pDrive = 0;
    if (f1) {
      const thrEff = this._thr * this.tcF * this.scCut;
      if (gear > 0 && this.pendingGear > 0 && this._brk < 0.03 && !(this._hb > 0)) {
        nomDrive = thrEff * motorAxleTorque(p, axle, p.autoBoostPower);
        const p2pRaw = this.boostLevel * this.tcF * this.scCut * motorAxleTorque(p, axle, powerBudget);
        p2pDrive = Math.min(p2pRaw, Math.max(0, p.motorTorque * p.motorReduction - nomDrive));
      } else if (reverseDrive) {
        p2pDrive = -this.boostLevel * this.tcF * this.scCut * motorAxleTorque(p, axle, powerBudget) * saturate((p.reverseSpeed + u) / 1.5);
      }
    } else {
      const electric = this.boostLevel * this.tcF * this.scCut * motorAxleTorque(p, axle, powerBudget);
      p2pDrive = gear > 0 && this.pendingGear > 0 ? electric :
        reverseDrive ? -electric * saturate((p.reverseSpeed + u) / 1.5) : 0;
    }
    const motorDrive = nomDrive + p2pDrive;
    const storePower = Math.abs(p2pDrive * axle);
    this.motorPower = Math.abs(motorDrive * axle);
    this.boostActive = storePower > 1000 && gear > 0;
    if (f1) {
      this.overtake = !this.overtakeEligible ? 0 : storePower > 1000 && gear > 0 ? 2 : 0;
    }
    if (!this.boostUnlimited) this.boostEnergy = Math.max(0, this.boostEnergy - storePower * dt / p.boostCapacity);
    // Lift-off regeneration: off both pedals the motor harvests against the rear axle, as a hybrid's coast map
    // does. Eased in and out, faded away at low speed, backed off (like the engine braking above) when it starts
    // to drag the rear tyres towards their slip peak, and absent once the store is full.
    const liftWant = gear > 0 && this._thr < 0.02 && this._brk < 0.01 && !(this._hb > 0) && storePower < 1000 && wRL.onGround && wRR.onGround ? 1 : 0;
    this.liftRegen += (liftWant - this.liftRegen) * this._e.k12;
    let liftTorque = 0;
    if (p.liftRegen > 0 && this.liftRegen > 0.01 && u > p.liftRegenMinSpeed) {
      const budget = Math.min(p.regenPower * p.liftRegen, (1 - this.boostEnergy) * p.boostCapacity / (dt * p.regenEff));
      liftTorque = Math.min(motorAxleTorque(p, axle, budget), p.liftRegenTorque) * this.liftRegen * saturate((u - p.liftRegenMinSpeed) / 8)
        * slipper * this._coastShare;
    }
    const Taxle = (Te * ratio + motorDrive) * p.efficiency - liftTorque;
    const J = locked ? p.engineInertia * ratio * ratio : 0;
    const Iw = p.wheelInertia;
    // Command hydraulic clutch pressure using excess rear-wheel slip. Free-rolling tyres already
    // have different path speeds in a turn. Only slip beyond that difference calls for extra locking.
    const dW = wRL.omega - wRR.omega;
    const diff = p.activeDiff;
    const pathSplit = wRL.onGround && wRR.onGround ? wRL.vl - wRR.vl : 0;
    const rearRadius = p.wheelRadiusR, frontRadius = p.wheelRadius;
    const slipSplit = Math.abs(dW * rearRadius - pathSplit) / Math.max(Math.abs(u), 4);
    const spin = saturate(slipSplit / tt.peakSlipRatio);
    const targetLock = diff.preload + diff.brakeLock * this._brk
      + diff.driveRamp * Math.max(0, reverseDrive ? -Taxle : Taxle) + diff.slipLock * this._thr * spin;
    this.diffCapacity += (targetLock - this.diffCapacity) * this._e.diff;
    const lockMax = this.diffCapacity;
    let cvis = p.diffViscous, Tl = 0;
    if (Math.abs(cvis * dW) > lockMax) { Tl = dW > 0 ? -lockMax : lockMax; cvis = 0; }
    const hbT = this._hb * p.handbrakeTorque;
    const drive = hbT > 0 ? 0 : Taxle * 0.5;
    const a11 = Iw + dt * rearRadius * wRL.Bw + J * 0.25 + dt * cvis, a22 = Iw + dt * rearRadius * wRR.Bw + J * 0.25 + dt * cvis, a12 = J * 0.25 - dt * cvis;
    const b1 = dt * (drive + Tl - cvis * dW - rearRadius * wRL.Fa), b2 = dt * (drive - Tl + cvis * dW - rearRadius * wRR.Fa);
    const det = a11 * a22 - a12 * a12;
    const dRL = (b1 * a22 - a12 * b2) / det, dRR = (a11 * b2 - a12 * b1) / det;
    // front axle: free rolling
    const aF0 = Iw + dt * frontRadius * wFL.Bw, aF1 = Iw + dt * frontRadius * wFR.Bw;
    const dFL = -dt * frontRadius * wFL.Fa / aF0, dFR = -dt * frontRadius * wFR.Fa / aF1;
    // brakes (Coulomb friction on the wheel, may lock it)
    const brk = this._brk;
    // One generator on the rear axle. Allocate only the torque both rear brakes can actually
    // supply after ABS, and credit the resulting wheel work after the spin solve.
    const regenBudget = Math.min(p.regenPower, (1 - this.boostEnergy) * p.boostCapacity / (dt * p.regenEff));
    const regenTorque = brk > 0 && u > 0 && gear > 0 && storePower < 1000 && wRL.onGround && wRR.onGround
      ? Math.min(this._brakeTorque(wRL, brk) * wRL.absF, this._brakeTorque(wRR, brk) * wRR.absF,
          motorAxleTorque(p, axle, regenBudget) * 0.5) : 0;
    // Rear calipers slow a coupled axle. Project the two brake impulses onto their torque
    // limits, allowing either wheel to lock. Using the diagonal alone adds spurious braking
    // at each rear wheel when the clutch or differential transmits angular momentum.
    const leftBound = dt * ((this._brakeTorque(wRL, brk) + this._aidB[2]) * wRL.absF + hbT);
    const rightBound = dt * ((this._brakeTorque(wRR, brk) + this._aidB[3]) * wRR.absF + hbT);
    const freeL = wRL.omega + dRL, freeR = wRR.omega + dRR;
    let impulseL = clamp(a11 * freeL + a12 * freeR, -leftBound, leftBound);
    const impulseR = clamp((det * freeR + a12 * impulseL) / a11, -rightBound, rightBound);
    impulseL = clamp((det * freeL + a12 * impulseR) / a22, -leftBound, leftBound);
    this.regenPower = 0;
    for (let i = 0; i < 4; i++) {
      const w = W[i];
      const w0 = w.omega;
      let w1, impulse;
      if (w.front) {
        const eff = i === 0 ? aF0 : aF1, free = w0 + (i === 0 ? dFL : dFR);
        const bound = dt * (this._brakeTorque(w, brk) + this._aidB[i]) * w.absF;
        impulse = clamp(free * eff, -bound, bound);
        w1 = free - impulse / eff;
      } else {
        impulse = i === 2 ? impulseL : impulseR;
        w1 = i === 2 ? freeL - (a22 * impulseL - a12 * impulseR) / det
                     : freeR - (a11 * impulseR - a12 * impulseL) / det;
      }
      if (impulse !== 0) {
        // disc heat: slow bulk plus a fast friction-surface flash that drives the visible glow
        const actualTorque = Math.abs(impulse) / dt;
        const meanOmega = (w0 + w1) * 0.5;
        const recovered = i >= 2 ? Math.min(regenBudget - this.regenPower,
          Math.min(regenTorque, actualTorque) * Math.max(0, meanOmega)) : 0;
        this.regenPower += recovered;
        const pw = actualTorque * Math.abs(meanOmega) - recovered;
        w.brakeTemp += dt * pw / 7800;
        w.brakeFlash += dt * pw * 6.9e-4;
      }
      w.brakeTemp -= dt * (w.brakeTemp - 60) * (0.004 + 0.00016 * hsp);
      w.brakeFlash -= dt * w.brakeFlash / 0.9;
      w.brakeGlow = saturate((w.brakeTemp + w.brakeFlash - 560) / 330);
      w.omega = w1;
      w.spin += w1 * dt;
      // the unsprung mass's inertia along the suspension axis (dn = body down): the body feels the tyre's force less
      // what accelerated the wheel (w.rawLoad = tyre force - m_u a)
      const inert = w.load - w.rawLoad;
      if (w.load <= 0) {
        if (inert !== 0) {
          const rx = w.cx - px, ry = w.cy - py, rz = w.cz - pz, fwx = dnx * inert, fwy = dny * inert, fwz = dnz * inert;
          Fx += fwx; Fy += fwy; Fz += fwz;
          Tx += ry * fwz - rz * fwy; Ty += rz * fwx - rx * fwz; Tz += rx * fwy - ry * fwx;
        }
        continue;
      }
      // tyre forces on the chassis (consistent with the implicit wheel solve)
      const lim = w.lim;
      const Fl = clamp(w.Fa + w.Bw * (w1 - w0), -lim, lim) + w.Fres;
      const Fs = w.Fs + w.FresLat, N = w.load;
      const fwx = w.nx * N + dnx * inert + w.fx * Fl + w.lx * Fs, fwy = w.ny * N + dny * inert + w.fy * Fl + w.ly * Fs,
        fwz = w.nz * N + dnz * inert + w.fz * Fl + w.lz * Fs;
      const rx = w.cx - px, ry = w.cy - py, rz = w.cz - pz;
      Fx += fwx; Fy += fwy; Fz += fwz;
      Tx += ry * fwz - rz * fwy; Ty += rz * fwx - rx * fwz; Tz += rx * fwy - ry * fwx;
    }

    if (liftTorque > 0) this.regenPower = Math.min(p.regenPower, this.regenPower + liftTorque * Math.max(0, axle));
    // Part-throttle harvesting (F1): on the pedal but short of full throttle, not braking and not deploying P2P, the
    // MGU-K generates from the ICE's spare power into the P2P store. The wheels see the torque the driver asked for.
    if (p.partThrottleHarvest && this._thr > 0.05 && this._thr < 0.95 && this._brk < 0.02 && storePower < 1000 && gear > 0) {
      const room = (1 - this.boostEnergy) * p.boostCapacity / (dt * p.regenEff);
      this.regenPower = Math.min(p.regenPower, room, this.regenPower + this._iceSpare * p.partThrottleHarvest);
    }
    this.boostEnergy = Math.min(1, this.boostEnergy + this.regenPower * p.regenEff * dt / p.boostCapacity);
    if (p.carClass === 'f1') this._rearLights(dt, gear);

    // ---------------------------------------------------------------- 4. aero (body frame)
    const A = p.aero;
    const qd = 0.5 * AIR_DENSITY * u * u;
    const cf = 0.5 * (wFL.comp + wFR.comp), cr = 0.5 * (wRL.comp + wRR.comp);
    let tbx = 0, tby = 0, tbz = 0, fbx = 0, fby = 0, fbz = 0;
    const ae = this.aero;
    let DF = 0;
    if (u > 1) {
      const yawK = 1 / (1 + 8 * (vbx * vbx) / (u * u + 100));
      this._rideK = clamp(1 + A.rideSens * (cf + cr) * 0.5, 0.92, 1.1);          // downforce gain from the ride height
      DF = qd * aeroClA(p, ae.trim, u) * this._rideK * (1 - (this.dirtyAir || 0)) * yawK;   // dirty air: share of downforce lost in the wake of cars ahead (race.js wake())
      const bal = clamp(A.balance + A.pitchSens * (cf - cr) + ae.airBrake * p.activeAero.airBrakeBalance, 0.3, 0.6);
      fby = -DF;
      tbx += DF * (p.b * (1 - bal) - p.a * bal);
    }
    const Fd = 0.5 * AIR_DENSITY * (aeroCdA(p, ae.trim) + ae.airBrake * p.activeAero.airBrakeCdA) * u * Math.abs(u) * (1 - A.draftDrag * this.draft);
    ae.downforce = DF;
    fbz = Fd;                                   // +Z is backward
    tbx += A.dragHeight * Fd;
    const Fside = -0.5 * AIR_DENSITY * A.CsA * vbx * Math.abs(vbx);
    fbx = Fside;
    tby += A.sideZ * Fside; tbz += -A.sideHeight * Fside;
    Fx += r00 * fbx + r01 * fby + r02 * fbz; Fy += r10 * fbx + r11 * fby + r12 * fbz; Fz += r20 * fbx + r21 * fby + r22 * fbz;

    // ---------------------------------------------------------------- 5. underbody (plank) contact
    this._bottomT -= dt;
    for (let j = 0; j < 4; j++) {
      const w = W[j];
      const ride = w.front ? p.rideF : p.rideR;
      const est = ride - w.comp * 1.1;
      if (est > 0.016 && airWheels === 0 && r11 > 0.96) continue;
      const bxp = w.left ? -0.7 : 0.7, byp = -(p.cgHeight - ride), bzp = w.front ? -(p.a + 0.72) : p.b + 0.5;
      const Px = px + r00 * bxp + r01 * byp + r02 * bzp, Py = py + r10 * bxp + r11 * byp + r12 * bzp, Pz = pz + r20 * bxp + r21 * byp + r22 * bzp;
      const sf = this._psurf;
      // Floor contact may go unchecked for kilometres. Start on the road under the car this step.
      track.surface(Px, Pz, this.trackHint, sf);
      const pen = (sf.y - Py) * sf.ny;
      if (pen <= 0) continue;
      const rx = Px - px, ry = Py - py, rz = Pz - pz;
      const vcx = vx + wy * rz - wz * ry, vcy = vy + wz * rx - wx * rz, vcz = vz + wx * ry - wy * rx;
      const vn = vcx * sf.nx + vcy * sf.ny + vcz * sf.nz;
      let N = 420e3 * pen - (vn < 0 ? 7000 * vn : 0);
      if (N > 60000) N = 60000;
      // sliding friction of the skid block
      const vtx = vcx - sf.nx * vn, vty = vcy - sf.ny * vn, vtz = vcz - sf.nz * vn;
      const vt = Math.sqrt(vtx * vtx + vty * vty + vtz * vtz);
      const fr = vt > 0.3 ? -0.3 * N / vt : 0;
      const fwx = sf.nx * N + vtx * fr, fwy = sf.ny * N + vty * fr, fwz = sf.nz * N + vtz * fr;
      Fx += fwx; Fy += fwy; Fz += fwz;
      Tx += ry * fwz - rz * fwy; Ty += rz * fwx - rx * fwz; Tz += rx * fwy - ry * fwx;
      if (N > 1200 && vt > 18 && this._bottomT <= 0) {
        this._bottomT = 0.05;
        this._emit({ type: 'bottom', x: Px, y: sf.y, z: Pz, load: N });
      }
    }

    // ---------------------------------------------------------------- 6. integrate
    const ax = Fx / m, ay = Fy / m, az = Fz / m;
    this.accel[0] = ax; this.accel[1] = ay; this.accel[2] = az;
    vel[0] = vx + ax * dt; vel[1] = vy + ay * dt; vel[2] = vz + az * dt;
    pos[0] = px + vel[0] * dt; pos[1] = py + vel[1] * dt; pos[2] = pz + vel[2] * dt;
    // torque to body frame, add aero moments, Euler's equations
    const I = p.inertia;
    const tx = r00 * Tx + r10 * Ty + r20 * Tz + tbx, ty = r01 * Tx + r11 * Ty + r21 * Tz + tby + this._aidMz, tz = r02 * Tx + r12 * Ty + r22 * Tz + tbz;
    const ox = wb[0], oy = wb[1], oz = wb[2];
    wb[0] = ox + dt * (tx - oy * oz * (I[2] - I[1])) / I[0];
    wb[1] = oy + dt * (ty - oz * ox * (I[0] - I[2])) / I[1];
    wb[2] = oz + dt * (tz - ox * oy * (I[1] - I[0])) / I[2];
    const hx = 0.5 * dt * wb[0], hy = 0.5 * dt * wb[1], hz = 0.5 * dt * wb[2];
    let nqx = qx + qw * hx + qy * hz - qz * hy;
    let nqy = qy + qw * hy + qz * hx - qx * hz;
    let nqz = qz + qw * hz + qx * hy - qy * hx;
    let nqw = qw - qx * hx - qy * hy - qz * hz;
    const ql = 1 / Math.sqrt(nqx * nqx + nqy * nqy + nqz * nqz + nqw * nqw);
    nqx *= ql; nqy *= ql; nqz *= ql; nqw *= ql;
    q[0] = nqx; q[1] = nqy; q[2] = nqz; q[3] = nqw;

    // ---------------------------------------------------------------- 7. derived public state
    this.updateBasis();
    const loc = this._loc;
    track.locate(pos[0], pos[2], this.trackHint, loc);
    this.trackHint = loc.i; this.s = loc.s; this.d = loc.d;
  }

  // Barrier collision: the four body corners against the continuous wall lines. Yaw-plane impulses at CG
  // height, so a hit bleeds speed and turns the car but never launches it. Returns true on contact.
  collideWalls(dt) {
    const tr = this.track, p = this.p, pos = this.pos, vel = this.vel;
    const hx = p.halfExtents[0], hz = p.halfExtents[2];
    const i0 = this.trackHint, n = tr.n;
    // cheap reject: the whole car is clear of both walls
    const reachD = Math.hypot(hx, hz + Math.abs(p.cgLocal[2]));
    if (i0 >= 0) {
      const wl = tr.wall[0][i0], wr = tr.wall[1][i0];
      if (this.d + reachD < wl - 0.6 && -this.d + reachD < wr - 0.6) return false;
    }
    const R = this.right, F = this.fwd;
    const loc = this._loc;
    const m = p.mass, Iy = p.inertia[1];
    const zc = p.cgLocal[2];     // body origin is the CG; the box is centred on the model origin
    let hit = false, maxPen = 0, pnx = 0, pnz = 0;
    for (let c = 0; c < 4; c++) {
      const cxl = (c & 1) ? hx : -hx, czl = (c & 2) ? hz - zc : -hz - zc;       // body coords (z back)
      const rx = R[0] * cxl - F[0] * czl, rz = R[2] * cxl - F[2] * czl;
      const Px = pos[0] + rx, Pz = pos[2] + rz;
      tr.locate(Px, Pz, i0, loc);
      const a = loc.i, b = a + 1 === n ? 0 : a + 1, uu = loc.u;
      const side = loc.d >= 0 ? 0 : 1;
      const wall = tr.wall[side];
      const pen = Math.abs(loc.d) - (wall[a] + (wall[b] - wall[a]) * uu);
      if (pen <= 0) continue;
      // inward wall normal (pointing back onto the circuit)
      const ws = tr.wallSlope[side][a], sgn = side === 0 ? -1 : 1;
      let nx = sgn * tr.lx[a] + ws * tr.tx[a], nz = sgn * tr.lz[a] + ws * tr.tz[a];
      const nl = 1 / Math.hypot(nx, nz); nx *= nl; nz *= nl;
      if (pen > maxPen) { maxPen = pen; pnx = nx; pnz = nz; }
      const soft = tr.barType[side][a] === 3;       // tyre wall
      const wy = this.angVel[1];
      const vpx = vel[0] + wy * rz, vpz = vel[2] - wy * rx;
      const vn = vpx * nx + vpz * nz;
      const tx = -nz, tz = nx;
      const vt = vpx * tx + vpz * tz;
      hit = true;
      if (vn < 0) {
        const rn = rz * nx - rx * nz;
        const kn = 1 / m + rn * rn / Iy;
        const jn = -(1 + (soft ? 0.04 : 0.16)) * vn / kn;
        const rt = rz * tx - rx * tz;
        const kt = 1 / m + rt * rt / Iy;
        const mu = soft ? 0.55 : 0.32;
        const jt = clamp(-vt / kt, -mu * jn, mu * jn);
        vel[0] += (nx * jn + tx * jt) / m; vel[2] += (nz * jn + tz * jt) / m;
        this._yawImpulse((rn * jn + rt * jt) / Iy);
        const dv = jn / m;
        if (dv > 1.2) this._emit({ type: 'wallHit', x: Px, y: pos[1], z: Pz, impulse: jn, speed: dv, side });
      }
      // sustained scraping costs speed
      if (vn < 1.0 && Math.abs(vt) > 1) {
        const k = Math.min(Math.abs(vt), (soft ? 11 : 6.5) * dt) * (vt > 0 ? -1 : 1);
        vel[0] += tx * k; vel[2] += tz * k;
        this._scrapeT -= dt;
        if (this._scrapeT <= 0 && Math.abs(vt) > 6) {
          this._scrapeT = 0.045;
          this._emit({ type: 'wallScrape', x: Px, y: pos[1] - 0.1, z: Pz, speed: Math.abs(vt), side });
        }
      }
    }
    if (hit) {
      pos[0] += pnx * maxPen; pos[2] += pnz * maxPen;
    }
    return hit;
  }

  // Adds a yaw-rate change about the world vertical (rad/s).
  _yawImpulse(dwy) {
    const X = this.right, Y = this.up, F = this.fwd, wb = this.angVelB;
    // world (0, dwy, 0) into the body frame: dot with each body axis (+Z is backward = -fwd)
    wb[0] += X[1] * dwy; wb[1] += Y[1] * dwy; wb[2] += -F[1] * dwy;
    this.angVel[1] += dwy;
  }

  _wetSafetyLight() {
    return this.p.tire.mu / this.p.dryTireMu * this.gripScale < 0.95;
  }

  // F1 rear safety lights (FIA C14.3 / B1.5.5; research/f1/specs.md §4). The main light and both endplate LEDs show
  // one state. Steady: wet tyres/conditions, below 20 km/h on track, pit limiter. The energy patterns are about
  // the car slowing unexpectedly at FULL THROTTLE, so they only run with the pedal flat: rapid flashing while the
  // MGU-K recharges (superclipping), two flashes when it neither deploys nor recharges, one flash when it deploys
  // less than currently permitted (the 100 kW nominal map, or 200 kW with Overtake). Off otherwise, including
  // lifting and braking. A new energy state must persist for 0.3 s before the light changes (no flicker from the
  // throttle/shift transients), and a flash pattern keeps running at least one full cycle.
  _rearLights(dt, gear) {
    const p = this.p;
    const onTrack = this.wheels.some(wheel => wheel.surf.edge <= 0);
    const slow = !this.startPhase && onTrack && this.speed < 20 / 3.6;
    let want = 0;
    if (this._wetSafetyLight() || slow) want = 1;
    else if (gear > 0 && this.input.throttle > 0.95 && this.shiftTimer <= 0) {
      const permitted = this.overtake === 2 ? p.boostPower : p.autoBoostPower;
      if (this.regenPower > 1000) want = 2;
      else if (this.motorPower < 1000) want = 4;
      else if (this.motorPower < permitted * 0.95) want = 3;
    }
    this._lampHeld += dt;
    if (want === this.lamp) { this._lampNext = want; this._lampPend = 0; return; }
    if (want !== this._lampNext) { this._lampNext = want; this._lampPend = 0; }
    this._lampPend += dt;
    const settle = want === 1 || this.lamp === 1 ? 0.05 : 0.3;
    if (this._lampPend >= settle && (this.lamp <= 1 || this._lampHeld >= 1)) { this.lamp = want; this._lampHeld = 0; this._lampPend = 0; }
  }

  // Interpolated render state between the previous and current fixed step (alpha in [0, 1]).
  // out.pos / out.quat: MODEL frame (origin at the wheelbase midpoint on the ground at static ride height).
  // out.wheels[i]: { pos: [x, y, z] world centre, steer (rad, + right), spin (rad), comp (m) }.
  sampleRender(alpha, out) {
    const a = this.pPos, b = this.pos, qa = this.pQuat, qb = this.quat;
    let bx = qb[0], by = qb[1], bz = qb[2], bw = qb[3];
    if (qa[0] * bx + qa[1] * by + qa[2] * bz + qa[3] * bw < 0) { bx = -bx; by = -by; bz = -bz; bw = -bw; }
    let x = qa[0] + (bx - qa[0]) * alpha, y = qa[1] + (by - qa[1]) * alpha, z = qa[2] + (bz - qa[2]) * alpha, w = qa[3] + (bw - qa[3]) * alpha;
    const l = 1 / Math.sqrt(x * x + y * y + z * z + w * w);
    x *= l; y *= l; z *= l; w *= l;
    const cx = lerp(a[0], b[0], alpha), cy = lerp(a[1], b[1], alpha), cz = lerp(a[2], b[2], alpha);
    const r00 = 1 - 2 * (y * y + z * z), r01 = 2 * (x * y - w * z), r02 = 2 * (x * z + w * y);
    const r10 = 2 * (x * y + w * z), r11 = 1 - 2 * (x * x + z * z), r12 = 2 * (y * z - w * x);
    const r20 = 2 * (x * z - w * y), r21 = 2 * (y * z + w * x), r22 = 1 - 2 * (x * x + y * y);
    const g = this.p.cgLocal;
    const q = out.quat, p = out.pos;
    q[0] = x; q[1] = y; q[2] = z; q[3] = w;
    p[0] = cx - (r00 * g[0] + r01 * g[1] + r02 * g[2]);
    p[1] = cy - (r10 * g[0] + r11 * g[1] + r12 * g[2]);
    p[2] = cz - (r20 * g[0] + r21 * g[1] + r22 * g[2]);
    for (let i = 0; i < 4; i++) {
      const wh = this.wheels[i], o = out.wheels[i];
      const comp = lerp(wh.pComp, wh.comp, alpha);
      const hx = wh.bx, hy = wh.by + comp, hz = wh.bz;
      o.pos[0] = cx + r00 * hx + r01 * hy + r02 * hz;
      o.pos[1] = cy + r10 * hx + r11 * hy + r12 * hz;
      o.pos[2] = cz + r20 * hx + r21 * hy + r22 * hz;
      o.steer = lerp(wh.pSteer, wh.steer, alpha);
      o.spin = lerp(wh.pSpin, wh.spin, alpha);
      o.comp = comp;
    }
    // actuators are slew-limited (activeAero.rate), so the latest step's value is smooth enough to draw
    const ao = out.aero, ae = this.aero;
    if (ao) { ao.frontFlap = ae.frontFlap; ao.rearWing = ae.rearWing; ao.airBrake = ae.airBrake; ao.lowDrag = ae.lowDrag; ao.trim = ae.trim; ao.straightMode = ae.straightMode; ao.zoneAvailable = ae.zoneAvailable; }
    out.lamp = out.lampPhase = out.hazard = out.mode = out.overtake = 0;
    if (this.p.carClass === 'f1') {
      out.mode = ae.straightMode;
      out.overtake = this.overtake;
      const onTrack = this.wheels.some(wheel => wheel.surf.edge <= 0);
      const slow = onTrack && this.speed < 20 / 3.6;
      const starting = !!this.startPhase || this.ai?.mode === 'formation';
      const spun = this.speed > 20 / 3.6 && (this.wrongWay || Math.abs(this.lateralSpeed) > Math.abs(this.forwardSpeed));
      out.hazard = Number(spun || (slow && !starting));
      out.lamp = this.lamp; out.lampPhase = this.lampPhase;
    } else if (this.model?.anchors?.rainLight) {
      out.lamp = Number(this._wetSafetyLight());
    }
    out.rpmN = this.rpm / this.p.redline;       // rig: shift lights
    return out;
  }
}

// Convenience: an output object for Car.sampleRender().
function makeRenderState() {
  return {
    pos: new Float32Array(3), quat: new Float32Array(4),
    wheels: [0, 1, 2, 3].map(() => ({ pos: new Float32Array(3), steer: 0, spin: 0, comp: 0 })),
    // active aero channels (normalised; see AERO CHANNELS in src/world/carslot.js)
    aero: { frontFlap: 1, rearWing: 1, airBrake: 0, lowDrag: 0, trim: 0, straightMode: 0, zoneAvailable: 0 },
    rpmN: 0, lamp: 0, lampPhase: 0, hazard: 0, mode: 0, overtake: 0,
  };
}

export { Car, makeRenderState };
