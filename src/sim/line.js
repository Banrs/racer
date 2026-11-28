// Racing line and speed profiles.
// The line is a lateral offset d(s) from the centreline found by curvature equalisation (after
// R. Coulom's K1999): coarse-to-fine passes that pull each point toward the average curvature of its
// neighbours inside the usable track width. Speed profiles come from the car's real grip, aero,
// power and brakes with a forward (traction) and backward (braking) pass.
import { clamp, lerp, saturate, mod, boxSmooth } from '../core/math.js';
import { G, AIR_DENSITY, RAD_TO_RPM, driveForceAt, aeroDownforce, aeroDrag, aeroClA, aeroCdA, brakePressureAt, brakePedalDemand, gearForSpeed } from './params.js';
import { makeTire, SURFACE, tireMu } from './tire.js';

const STEPS = [64, 32, 16, 8, 4, 2, 1];

function curv(x0, z0, x1, z1, x2, z2) {
  const ax = x1 - x0, az = z1 - z0, bx = x2 - x1, bz = z2 - z1, ex = x2 - x0, ez = z2 - z0;
  const den = Math.sqrt((ax * ax + az * az) * (bx * bx + bz * bz) * (ex * ex + ez * ez));
  return den > 1e-12 ? -2 * (ax * bz - az * bx) / den : 0;      // + = left (world Z points south)
}

class RacingLine {
  // opts: { margin (m from the white line to the car's side), kerbUse (m of kerb the car may take), iterations }
  constructor(track, p, opts = {}) {
    this.track = track;
    this.p = p;
    if (p.carClass === 'f1') {
      // Axle roll stiffness from the wheel rates and anti-roll coupling, in Nm/rad.
      const front = (p.springF / 2 + p.arbF) * p.trackF ** 2;
      const rear = (p.springR / 2 + p.arbR) * p.trackR ** 2;
      this.frontRollShare = front / (front + rear);
      this.f1SpeedRange = p.limiterRpm / RAD_TO_RPM * p.wheelRadius / p.ratios.at(-1);
    }
    const L = this.length = track.length;
    const M = this.m = Math.max(64, Math.round(L / 64) * 64);
    const ds = this.ds = L / M;
    const margin = opts.margin ?? 0.4, kerbUse = opts.kerbUse ?? 0.75, iterations = opts.iterations ?? 60;
    const half = p.width / 2;

    // ---- centreline frames and lateral limits for the car centre
    const cx = new Float64Array(M), cz = new Float64Array(M), lx = new Float64Array(M), lz = new Float64Array(M);
    const rawMax = new Float64Array(M), rawMin = new Float64Array(M);
    const fr = {};
    for (let i = 0; i < M; i++) {
      track.frame(i * ds, fr);
      cx[i] = fr.x; cz[i] = fr.z; lx[i] = fr.lx; lz[i] = fr.lz;
      const j = fr.i;
      const kerb = (side) => track.surveyRoad ? Math.min(kerbUse, track.surveyRoad.kerbReach[2 * j + side]) : track.kerb[side][j] ? kerbUse : 0;
      rawMax[i] = fr.edgeShift + fr.hw - half - margin + kerb(0);
      rawMin[i] = fr.edgeShift - fr.hw + half + margin - kerb(1);
    }
    const dMax = boxSmooth(rawMax, 5, 2), dMin = boxSmooth(rawMin, 5, 2);

    // ---- curvature equalisation
    const d = new Float64Array(M), px = Float64Array.from(cx), pz = Float64Array.from(cz);
    const adjust = (prev, i, next, target, security) => {
      const x0 = px[prev], z0 = pz[prev], x2 = px[next], z2 = pz[next];
      const vx = x2 - x0, vz = z2 - z0;
      const den = lx[i] * vz - lz[i] * vx;
      if (Math.abs(den) < 1e-9) return;
      let dd = ((x0 - cx[i]) * vz - (z0 - cz[i]) * vx) / den;         // on the chord prev -> next
      const eps = 0.01;
      const k1 = curv(x0, z0, cx[i] + lx[i] * (dd + eps), cz[i] + lz[i] * (dd + eps), x2, z2);
      if (Math.abs(k1) > 1e-12) dd += eps * target / k1;
      let hi = dMax[i] - security, lo = dMin[i] + security;
      if (hi < lo) hi = lo = (dMax[i] + dMin[i]) * 0.5;
      dd = clamp(dd, lo, hi);
      d[i] = dd; px[i] = cx[i] + lx[i] * dd; pz[i] = cz[i] + lz[i] * dd;
    };
    const securityR = 100;
    for (const step of STEPS) {
      const passes = Math.round(iterations * Math.sqrt(step));
      for (let it = 0; it < passes; it++) {
        for (let i = 0; i < M; i += step) {
          const prev = (i - step + M) % M, pp = (i - 2 * step + M) % M, next = (i + step) % M, nn = (i + 2 * step) % M;
          const k0 = curv(px[pp], pz[pp], px[prev], pz[prev], px[i], pz[i]);
          const k1 = curv(px[i], pz[i], px[next], pz[next], px[nn], pz[nn]);
          const lPrev = Math.hypot(px[i] - px[prev], pz[i] - pz[prev]), lNext = Math.hypot(px[next] - px[i], pz[next] - pz[i]);
          adjust(prev, i, next, (lNext * k0 + lPrev * k1) / (lNext + lPrev), lPrev * lNext / (8 * securityR));
        }
      }
      if (step > 1) {
        // fill the points in between with linearly varying curvature
        for (let i0 = 0; i0 < M; i0 += step) {
          const i1 = (i0 + step) % M, prev = (i0 - step + M) % M, next = (i0 + 2 * step) % M;
          const k0 = curv(px[prev], pz[prev], px[i0], pz[i0], px[i1], pz[i1]);
          const k1 = curv(px[i0], pz[i0], px[i1], pz[i1], px[next], pz[next]);
          for (let k = i0 + step - 1; k > i0; k--) {
            const x = (k - i0) / step;
            adjust(i0, k, i1, x * k1 + (1 - x) * k0, 0);
          }
        }
      }
    }
    const ds2 = boxSmooth(d, 2, 2);
    for (let i = 0; i < M; i++) { d[i] = clamp(ds2[i], dMin[i], dMax[i]); px[i] = cx[i] + lx[i] * d[i]; pz[i] = cz[i] + lz[i] * d[i]; }

    // ---- line geometry
    this.d = Float32Array.from(d);
    this.x = Float32Array.from(px); this.z = Float32Array.from(pz);
    this.dMin = Float32Array.from(dMin); this.dMax = Float32Array.from(dMax);
    this.hx = new Float32Array(M); this.hz = new Float32Array(M);
    this.dl = new Float32Array(M);
    const kRaw = new Float64Array(M);
    for (let i = 0; i < M; i++) {
      const a = (i - 2 + M) % M, b = (i + 2) % M, nx = (i + 1) % M;
      const tx = px[b] - px[a], tz = pz[b] - pz[a], tl = Math.hypot(tx, tz) || 1;
      this.hx[i] = tx / tl; this.hz[i] = tz / tl;
      this.dl[i] = Math.hypot(px[nx] - px[i], pz[nx] - pz[i]);
      const a3 = (i - 3 + M) % M, b3 = (i + 3) % M;
      kRaw[i] = curv(px[a3], pz[a3], px[i], pz[i], px[b3], pz[b3]);
    }
    this.k = Float32Array.from(boxSmooth(kRaw, 2, 2));

    // ---- per-sample track data the profiles need
    this.grade = new Float32Array(M); this.bank = new Float32Array(M); this.vcurv = new Float32Array(M);
    const g = new Float64Array(M);
    const contact = {};
    for (let i = 0; i < M; i++) {
      track.frame(i * ds, fr);
      let grade = fr.grade, slope = fr.slope;
      if (track.surveyRoad) {
        track.surveyRoad.sample(px[i], pz[i], contact);
        grade = contact.dx * this.hx[i] + contact.dz * this.hz[i];
        slope = contact.dx * this.hz[i] - contact.dz * this.hx[i];
      }
      g[i] = grade;
      this.grade[i] = grade;
      this.bank[i] = -slope * Math.sign(this.k[i] || 1);
    }
    const gs = boxSmooth(g, 4, 2);
    for (let i = 0; i < M; i++) this.vcurv[i] = (gs[(i + 3) % M] - gs[(i - 3 + M) % M]) / (6 * ds);   // d2y/ds2: + in a dip, - over a crest

    this.tire = makeTire(p.tire);
    this.v = this.makeProfile();                 // reference profile (full skill)
    this.lapTime = this.estimateLapTime(this.v);
  }

  // ---- lookups by track distance s (linear interpolation, periodic)
  _lerp(arr, s) {
    const f = mod(s, this.length) / this.ds, i = Math.floor(f) % this.m, j = (i + 1) % this.m;
    return lerp(arr[i], arr[j], f - Math.floor(f));
  }
  index(s) { return Math.floor(mod(s, this.length) / this.ds) % this.m; }
  offsetAt(s) { return this._lerp(this.d, s); }
  curvatureAt(s) { return this._lerp(this.k, s); }
  speedAt(s, profile) { return this._lerp(profile || this.v, s); }
  minAt(s) { return this._lerp(this.dMin, s); }
  maxAt(s) { return this._lerp(this.dMax, s); }

  // Normal acceleration available to the tyres (m/s^2 per unit mass) at speed v on sample i.
  _normal(v, i, df = 1, trim = 0) {
    const gz = Math.max(2.5, G + v * v * this.vcurv[i]);
    const load = trim > 0 ? 0.5 * AIR_DENSITY * v * v * aeroClA(this.p, trim, v) : aeroDownforce(this.p, v);
    return gz + load * df / this.p.mass;
  }

  _latAccel(v, i, grip, trim = 0, curvature = this.k[i]) {
    // On a banked road the cornering acceleration also presses the car into it: its share along the road normal
    // (v^2 |k| sin(bank)) adds tyre load, as the share of gravity along the slope adds lateral force (below).
    const an = Math.max(2.5, this._normal(v, i, 1, trim) + v * v * Math.abs(curvature) * this.bank[i]);
    const p = this.p;
    if (p.carClass === 'f1') {
      const q = 0.5 * AIR_DENSITY * v * v;
      const df = q * aeroClA(p, trim, v);
      const normal = an * p.mass - df;
      const fzF = normal * p.frontWeight + df * p.aero.balance;
      const fzR = normal + df - fzF;
      // In steady yaw equilibrium the front axle supplies b/L of the lateral force.
      // Split the lateral roll moment by axle stiffness before evaluating each tyre.
      const lateral = Math.max(0, v * v * Math.abs(curvature) - G * this.bank[i]);
      const moment = p.mass * lateral * p.cgHeight;
      const transferF = Math.min(fzF / 2, moment * this.frontRollShare / p.trackF);
      const transferR = Math.min(fzR / 2, moment * (1 - this.frontRollShare) / p.trackR);
      const capacity = (total, transfer) => {
        const inside = total / 2 - transfer, outside = total / 2 + transfer;
        return inside * tireMu(this.tire, inside) + outside * tireMu(this.tire, outside);
      };
      const front = capacity(fzF, transferF) / p.frontWeight;
      const rear = capacity(fzR, transferR) * p.tire.rearGrip / (1 - p.frontWeight);
      return (Math.min(front, rear) / p.mass + G * this.bank[i]) * grip;   // grip: the share of the whole limit used
    }
    return (tireMu(this.tire, an * this.p.mass / 4) * 1.012 * an * 0.915 + G * this.bank[i]) * grip;
  }

  _solveCornerSpeed(k, i, grip, vInit) {
    const ak = Math.abs(k);
    if (this.p.carClass === 'f1') {
      // The wheel-speed range brackets the useful root of m v² |k| = available lateral force.
      let lo = 0, hi = this.f1SpeedRange;
      for (let it = 0; it < 14; it++) {
        const v = (lo + hi) / 2;
        if (v * v * ak > this._latAccel(v, i, grip, 0, k)) hi = v;
        else lo = v;
      }
      return lo;
    }
    if (ak < 1e-5) return 112;
    let v = vInit;
    for (let it = 0; it < 8; it++) {
      const nv = Math.sqrt(Math.max(1, this._latAccel(v, i, grip, 0, k)) / ak);
      v = nv > 112 ? 112 : 0.5 * v + 0.5 * nv;
    }
    return v;
  }

  // Speed profile (Float32Array, m/s per line sample).
  //  grip: lateral utilisation scale (1 = the car's limit as driven by the best AI)
  //  brake: braking utilisation scale; power: engine scale used for the drive limit
  //  optimistic: if true the acceleration pass assumes full boost + tow, so the profile never asks a
  //              car to lift on a straight; set false for a realistic lap-time estimate.
  makeProfile(o = {}) {
    const p = this.p, T = this.tire, M = this.m, k = this.k, dl = this.dl;
    const grip = o.grip ?? 1, brake = o.brake ?? 1, power = o.power ?? 1, optimistic = o.optimistic ?? true;
    const f1 = p.carClass === 'f1', lowGrip = p.tire.mu < p.dryTireMu * 0.95;
    const brakeUtil = f1 ? brake : 0.86 * brake, m = p.mass, rot = 1.08;
    const vc = new Float32Array(M);
    for (let i = 0; i < M; i++) vc[i] = this._solveCornerSpeed(k[i], i, grip, 45);
    const drag = (v, trim, normal) => {
      const force = trim > 0 ? 0.5 * AIR_DENSITY * v * v * aeroCdA(p, trim) : aeroDrag(p, v);
      const dragScale = optimistic ? (f1 ? 1 - p.aero.draftDrag : 0.72) : 1;
      return force * dragScale + (f1 ? SURFACE[0].rr * normal : 0.012 * m * G);
    };
    const driveAccel = (v, i, trim, longitudinalShare) => {
      const normal = this._normal(v, i, 1, trim) * m;
      const resistance = drag(v, trim, normal);
      const force = driveForceAt(p, v, f1 ? p.autoBoostPower : optimistic) * power;
      if (f1) {
        const df = 0.5 * AIR_DENSITY * v * v * aeroClA(p, trim, v);
        const rearStatic = (normal - df) * (1 - p.frontWeight) + df * (1 - p.aero.balance);
        const ratio = p.ratios[gearForSpeed(p, v) - 1];
        const effectiveMass = m + (4 * p.wheelInertia + p.engineInertia * ratio * ratio) / p.wheelRadius ** 2;
        let push = force;
        for (let it = 0; it < 3; it++) {
          const rear = Math.min(normal, rearStatic + Math.max(0, push) * p.cgHeight / p.wheelbase);
          const cap = rear * tireMu(T, rear / 2) * T.muLongRatio * p.tire.rearGrip;
          push = Math.min(force, cap * longitudinalShare) - resistance;
        }
        return push / effectiveMass;
      }
      const cap = tireMu(T, normal / 4) * p.tire.muLongRatio * normal * 0.62;
      return Math.min(force, cap) * 0.96 * longitudinalShare / (m * rot) - resistance / m;
    };
    const v = Float32Array.from(vc);
    for (let lap = 0; lap < 2; lap++) {
      for (let i = 0; i < M; i++) {
        const j = (i + 1) % M, vi = v[i];
        // Full-throttle forward pass can use authorised zones. Corner and braking
        // passes use the closed-wing envelope because those speed limits may require a lift.
        const trim = f1 && this.track.straightModeAt?.(i * this.ds, lowGrip) ? p.activeAero.lowDragTrim : 0;
        const lf = Math.min(1, vi * vi * Math.abs(k[i]) / Math.max(1, this._latAccel(vi, i, grip, trim)));
        const a = driveAccel(vi, i, trim, Math.sqrt(1 - lf * lf)) - G * this.grade[i];
        const nv = Math.sqrt(Math.max(1, vi * vi + 2 * a * dl[i]));
        if (nv < v[j]) v[j] = nv;
      }
    }
    for (let lap = 0; lap < 2; lap++) {
      for (let i = M - 1; i >= 0; i--) {
        const j = (i + 1) % M, vj = v[j];
        const an = this._normal(vj, j);
        const lf = Math.min(1, vj * vj * Math.abs(k[j]) / Math.max(1, this._latAccel(vj, j, grip)));
        const dragForce = this._brakeDrag(vj, brake);
        const wheel = this._wheelBraking(an, Math.sqrt(1 - lf * lf) * brakeUtil, vj, brake, dragForce);
        const a = wheel + dragForce / m + G * this.grade[j];
        const nv = Math.sqrt(Math.max(1, vj * vj + 2 * a * dl[i]));
        if (nv < v[i]) v[i] = nv;
      }
    }
    return v;
  }

  // ---- point estimates for the AI (same tyre / aero model as the profiles), at track distance s
  // Grip-limited speed (m/s) on a path of curvature k (1/m, either sign) at s; grip as in makeProfile.
  cornerSpeed(k, s, grip = 1) {
    return this._solveCornerSpeed(k, this.index(s), grip, 40);
  }
  // Axles saturate separately. Braking transfers normal load forward, so unused rear hydraulic
  // capacity cannot compensate for front saturation. Iterate the load transfer with the resulting force.
  _wheelBraking(normalAccel, longitudinalShare, speed, pedal, drag) {
    const p = this.p, total = normalAccel * p.mass;
    const frontStatic = Math.min(total, G * p.mass) * p.frontWeight + Math.max(0, total - G * p.mass) * p.aero.balance;
    const pressure = brakePressureAt(p, speed) * brakePedalDemand(saturate(pedal));
    const ratio = p.ratios[gearForSpeed(p, speed) - 1], rpm = speed * ratio / p.wheelRadius * RAD_TO_RPM;
    const engineBrake = rpm >= p.clutchLockRpm ? (p.engineBrake[0] + p.engineBrake[1] * rpm) * ratio * p.efficiency : 0;
    const frontLimit = pressure * 2 * p.brakeTorqueF / p.wheelRadius;
    const rearLimit = (pressure * 2 * p.brakeTorqueR + engineBrake) / p.wheelRadius;
    // Some caliper torque slows the rotating wheels and the engaged V10. Deduct that torque
    // from the axle's hydraulic force budget before comparing it with the contact-patch limit.
    const frontInertia = 2 * p.wheelInertia / (p.wheelRadius ** 2);
    const rearInertia = frontInertia + (engineBrake > 0 ? p.engineInertia * (ratio / p.wheelRadius) ** 2 : 0);
    const share = p.tire.muLongRatio * longitudinalShare;
    let force = Math.min(total * this.tire.mu * share, frontLimit + rearLimit);
    for (let i = 0; i < 2; i++) {
      const front = Math.min(total, frontStatic + force * p.cgHeight / p.wheelbase), rear = total - front;
      const decel = (force + drag) / p.mass;
      force = Math.min(Math.max(0, frontLimit - frontInertia * decel), front * tireMu(this.tire, front / 2) * share)
        + Math.min(Math.max(0, rearLimit - rearInertia * decel), rear * tireMu(this.tire, rear / 2) * share * p.tire.rearGrip);
    }
    return force / p.mass;
  }

  _brakeDrag(speed, pedal) {
    const p = this.p, wing = p.activeAero;
    const angle = wing.airBrake === false ? 0 : saturate((pedal - wing.airBrakePedal) / (1 - wing.airBrakePedal)) * saturate((speed - wing.airBrakeSpeed) / 8);
    const rolling = p.carClass === 'f1' ? SURFACE[0].rr * (p.mass * G + aeroDownforce(p, speed)) : 0.012 * p.mass * G;
    return aeroDrag(p, speed) + 0.5 * AIR_DENSITY * speed * speed * wing.airBrakeCdA * angle + rolling;
  }

  // Straight-line braking deceleration (m/s^2) at speed v and s. util = share of the tyres' peak used
  // (the profiles use 0.86 * brake skill); df = downforce scale (e.g. reduced in a tow).
  brakeDecel(v, s, util = 0.86, df = 1) {
    const i = this.index(s), m = this.p.mass;
    const an = this._normal(v, i, df);
    const drag = this._brakeDrag(v, util);
    return this._wheelBraking(an, util, v, util, drag) + drag / m + G * this.grade[i];
  }

  estimateLapTime(profile) {
    let t = 0;
    for (let i = 0; i < this.m; i++) t += this.dl[i] / Math.max(1, profile[i]);
    return t;
  }
}

function buildRacingLine(track, params, opts) { return new RacingLine(track, params, opts); }

export { buildRacingLine };
