// AI driver. Drives the same physics as the player through car.input, and races like a driver:
//  - follows the racing line (plus a lateral offset for traffic) with a feed-forward + Stanley steering law built on
//    the actual target path, tracks its own speed profile and eases the throttle on the friction circle,
//  - follows closely (a few tenths) in the tow, perceiving the car ahead with a human reaction delay; when that car
//    does something unexpected it pulls out and goes round, braking only as far as needed,
//  - attacks when it is quicker: closes up in the tow, pulls out on the side with room, out-brakes on the inside,
//    goes round the outside when the inside is covered, cuts back under a car that runs wide; commits only when
//    substantially alongside at turn-in (front axle to the other car's mirrors) and backs out decisively otherwise,
//  - holds its lane and leaves a car's width to any car alongside, never leans on it, never squeezes it off the road,
//  - defends with one move before the braking zone, never under braking, never against a much faster car,
//  - has stable traits (aggression, patience, consistency, late-braking confidence) and makes occasional small,
//    recoverable errors under pressure (runs deep, misses an apex, runs wide on exit),
//  - deploys its hybrid energy by hand in a fight (the automatic map, Car._autoDeploy, runs it in clear air),
//  - flags when it is stuck / reversed so the race can put it back on the road.
// Distances, braking and grip all come from the car (RacingLine.brakeDecel / cornerSpeed and the collision box), so
// the behaviour follows a retune of the car.

import { clamp, saturate, lerp, PI, mulberry32 } from '../core/math.js';
import { G, aeroDownforce } from './params.js';
import { curv } from './line.js';
import { crawlLock, aidSteerLimit } from './aids.js';

const MISTAKE_CFG = { deep: [1.1, 0.5], apex: [1.6, 0.9], exit: [1.6, 1.3] };

// The AI's manual deployment (LMH: the boost button, F1: Overtake) in a fight: at full throttle, out of traction
// trouble, with room to use it before the next braking zone, down to an empty store. In clear air the automatic
// map (Car._autoDeploy) deploys instead.
function hybridWanted(car, line) {
  const av = car.forwardSpeed;
  if (car.gear <= 0 || car.throttle < 0.95 || car.brake > 0.03 || car.tcF < 0.8 || car.airborne) return false;
  if (!(car.p.boostPower > 0 && car.boostEnergy > 0)) return false;
  return line.speedAt(car.s + clamp(av * 1.25, 30, 150)) >= av - 3;
}

const REST = 2;      // a car slower than this is at rest, for the cars that come up on it (m/s)

class AIDriver {
  // opts: { skill 0..1, aggression 0..1, grip, brake, seed,
  //         traits: { patience, consistency, lateBrake } (0..1, optional; drawn from the seed otherwise) }
  constructor(car, line, opts = {}) {
    this.car = car;
    this.line = line;
    this.track = line.track;
    this.skill = opts.skill ?? 0.6;
    this.aggression = opts.aggression ?? 0.5;
    this.profile = this.late = null;             // speed plans: the usual one and that of a late-braking push (setPlan)
    this.gripK = this._grip0 = opts.grip ?? 1;   // grip / braking utilisation (as in RacingLine.makeProfile) for off-line estimates
    this.brakeK = this._brake0 = opts.brake ?? 1;
    this._rand = mulberry32((opts.seed ?? 1) * 2246822519 + 374761393);
    const t = opts.traits || {}, r = this._rand;
    this.traits = {
      aggression: this.aggression,
      patience: t.patience ?? r(),                                                         // waits for a mistake vs lunges
      consistency: t.consistency ?? clamp(0.3 + 0.55 * this.skill + 0.3 * (r() - 0.5), 0, 1),  // error rate
      lateBrake: t.lateBrake ?? clamp(0.2 + 0.6 * this.aggression + 0.3 * (r() - 0.5), 0, 1),   // braking confidence when attacking
    };
    this.react = 0.15 + 0.1 * (1 - this.skill) + 0.04 * r();        // perception delay for the car ahead (s)
    this.tGap = 0.15 + 0.15 * this.traits.patience;                 // following gap (bumper to bumper, s) when not attacking
    this.mode = 'race';            // 'race' | 'formation' | 'cooldown'
    this.pace = 1;                 // multiplier on the speed profile (cool-down lap)
    this.tyrePace = 1;             // and another, for tyres with less grip than any plan covers (setTyres)
    this.wetPace = 1;              // and the driver's own way with a wet track (race.js opts.drivers)
    this.low = 0;                  // how far the plans in use stand from the most grip of the race to the least (setPlan)
    this.offset = 0;               // lateral offset from the racing line (m, + left)
    this.formD = 0;                // formation: lateral position (m from the centreline)
    this.formSpeed = 0;            // formation: target speed (m/s)
    this.reaction = 0;             // seconds left before reacting to the green flag
    this.launch = 0;               // seconds of standing-start urgency left after the green (pedal goes down at once)
    this.launching = false;        // true while holding staggered launch lane after lights out
    this.caution = 0;              // 0..1 extra margin in traffic (the race raises it for the opening corners)
    this.passSide = 0; this.passTarget = -1; this.passT = 0; this.passCool = 0; this.stalkOf = -1;
    this.committed = false; this.evading = false;     // pass state: committed alongside at turn-in / avoiding
    this.edge = 0; this.edgeOf = -1; this.weave = 0;                  // how much quicker than the car ahead this car has been (m/s, smoothed)
    this.defendMoved = false; this.defendWant = 0;
    this.chaserOf = -1; this.chaserT = 0; this.chaserEdge = 0; this._chaserOver = 0;
    this.concedeTo = -1; this._liftFor = false; this._liftT = 0; this._settle = 0; this._wide = false;
    this.err = null; this.errCool = 5;                // current small mistake, and time until the next may start
    this.stuckT = 0; this.wrongT = 0; this.waitT = 0; this.wantsRespawn = false;
    this.steerOut = 0; this.thrOut = 0; this.brkOut = 0;
    this._mistake = 1; this._mistakeTarget = 1; this._mistakeT = 0;
    this._laneMin = -1e9; this._laneMax = 1e9; this._formation = false; this._round = false;
    this._seen = new Map();        // perceived state of cars ahead: index -> { v, a, t }
    this._clock = 0;
    this._fr = {}; this._fo = {}; this._tri = { d0: 0, hx: 0, hz: 0, lab: 1 };
    this._trailV = new Float32Array(64); this._trailS = new Float64Array(64).fill(-1e9);   // this car's speed over the last 256 m (4 m bins)
  }

  // Call when the car has been re-placed (respawn) or control is handed over.
  syncToCar() {
    const car = this.car;
    this.offset = car.d - this.line.offsetAt(car.s);
    this.passSide = 0; this.passTarget = -1; this.passT = 0; this.committed = false; this.evading = false;
    this.defendMoved = false; this.err = null; this.launching = false;
    this.chaserOf = -1; this.chaserT = 0; this.chaserEdge = 0; this._chaserOver = 0;
    this.concedeTo = -1; this._liftFor = false; this._liftT = 0; this._settle = 0;
    this.edge = 0; this.edgeOf = -1; this.weave = 0; this.stalkOf = -1; this._seen.clear();
    this.stuckT = 0; this.wrongT = 0; this.waitT = 0; this.wantsRespawn = false; this._round = false;
    this.steerOut = car.input.steer || 0; this.thrOut = car.input.throttle || 0; this.brkOut = car.input.brake || 0;
  }

  // This driver's plans with the grip low (0..1) of the way from the race's most to its least.
  setPlan(low) {
    const line = this.line, M = line.m;
    this.low = low;
    this.profile = line.plan(this.profile || new Float32Array(M), this._grip0, this._brake0, low);
    this.late = line.plan(this.late || new Float32Array(M), this._grip0, this._brake0 * this.lateK, low);
  }
  get lateK() { return 1.03 + 0.09 * this.traits.lateBrake; }      // how much harder than usual a late push brakes

  // The car's tyres at a share k of the grip its plans count on (sim/compound.js: cold, worn or the wrong ones for the
  // weather). The estimates this driver makes off its line follow; pace (0..1) slows the whole plan, for tyres with
  // less grip than the slowest plan the race built covers.
  setTyres(k, pace) { this.gripK = this._grip0 * k; this.brakeK = this._brake0 * k; this.tyrePace = pace; }

  // Lateral target (m from the centreline) at track distance sq, inside lane and track limits.
  _targetD(sq, laneClamp = true) {
    const line = this.line;
    let off = this.offset;
    // an offset toward an edge that the racing line itself runs out to just ahead (a corner exit) tapers off
    // early and gradually, so the path merges back instead of kinking into the white line at speed (not on the way
    // round a car at rest: the offset is what takes this car past it)
    if (!this._formation && !this._round && (off > 0.3 || off < -0.3)) {
      for (let x = 12; x <= 36; x += 12) {
        const sx = sq + x, lx = line.offsetAt(sx);
        if (off > 0) { const r = line.maxAt(sx) - lx - 0.3 + x * 0.04; if (off > r) off = r > 0 ? r : 0; }
        else { const r = line.minAt(sx) - lx + 0.3 - x * 0.04; if (off < r) off = r < 0 ? r : 0; }
      }
    }
    let dT = this._formation ? this.formD : line.offsetAt(sq) + off;
    let hi = line.maxAt(sq), lo = line.minAt(sq);
    if (laneClamp) {
      if (dT > this._laneMax) dT = this._laneMax;
      if (dT < this._laneMin) dT = this._laneMin;
      // squeezed against the edge by a car alongside: use the margin to the white line (and a wheel over) as well
      if (this._laneMin > hi) hi += 0.7;
      if (this._laneMax < lo) lo -= 0.7;
    }
    return clamp(dT, lo, hi);
  }

  // Signed curvature (1/m, + = left) of the target path across three samples spaced by h starting at s0.
  _pathTriplet(s0, h, out, laneClamp = true) {
    const tr = this.track, fr = this._fr;
    tr.frame(s0, fr); const d0 = this._targetD(s0, laneClamp);
    const ax = fr.x + fr.lx * d0, az = fr.z + fr.lz * d0;
    tr.frame(s0 + h, fr); const d1 = this._targetD(s0 + h, laneClamp);
    const bx = fr.x + fr.lx * d1, bz = fr.z + fr.lz * d1;
    tr.frame(s0 + 2 * h, fr); const d2 = this._targetD(s0 + 2 * h, laneClamp);
    const cx = fr.x + fr.lx * d2, cz = fr.z + fr.lz * d2;
    if (out) { const x = bx - ax, z = bz - az, lab = Math.hypot(x, z) || 1; out.d0 = d0; out.hx = x / lab; out.hz = z / lab; out.lab = lab; }
    return curv(ax, az, bx, bz, cx, cz);
  }

  // Signed curvature (1/m, + = left) of the target path around track distance sq, from three points h metres apart.
  _pathCurv(sq, h, laneClamp = true) { return this._pathTriplet(sq - h, h, null, laneClamp); }

  // Direction of the next real corner within `reach` metres (+1 left, -1 right, 0 none) and the distance to it.
  _nextCorner(s, reach) {
    const line = this.line;
    for (let x = 10; x <= reach; x += 10) {
      const k = line.curvatureAt(s + x);
      if (Math.abs(k) > 0.004) return { side: k > 0 ? 1 : -1, dist: x };
    }
    return { side: 0, dist: 1e9 };
  }

  // Perceived speed / longitudinal acceleration of car o, lagging the truth by the driver's reaction time.
  _perceive(o, vl, aLong, dt) {
    let m = this._seen.get(o.index);
    if (!m || this._clock - m.t > 1) { m = { v: vl, a: aLong > 0 ? aLong : 0, t: this._clock }; this._seen.set(o.index, m); }
    const k = Math.min(1, dt / this.react);
    m.v += (vl - m.v) * k; m.a += (aLong - m.a) * k; m.t = this._clock;
    return m;
  }

  // Half the room car o takes across the road: half its width, or more of its length when it sits at an angle to
  // the road (spun, parked askew). Only a car that is all but at rest is looked at that closely.
  _halfAcross(o) {
    const hx = o.p.halfExtents[0];
    if (o.speed > 8) return hx;
    const fo = this._fo, F = o.fwd;
    this.track.frame(o.s, fo);
    const ca = Math.abs(F[0] * fo.tx + F[2] * fo.tz) / (Math.hypot(F[0], F[2]) || 1);
    return ca > 0.985 ? hx : hx * ca + o.p.halfExtents[2] * Math.sqrt(1 - ca * ca);
  }

  // dt: seconds since the previous update; cars: every car in the race.
  update(dt, cars) {
    const car = this.car, tr = this.track, line = this.line, p = car.p, inp = car.input;
    const s = car.s, d = car.d, v = car.forwardSpeed, av = Math.abs(v);
    this._clock += dt;

    if (this.reaction > 0) this.reaction -= dt;
    const formation = this._formation = this.mode === 'formation' || this.reaction > 0 || this.launching;
    const racing = this.mode === 'race' && !formation;

    // ---------------------------------------------------------------- traffic
    const W = 2 * p.halfExtents[0], Lc = 2 * p.halfExtents[2];
    const fr = this._fr;
    tr.frame(s, fr);
    const dfLoss = car.dirtyAir || 0;   // downforce lost in the wake (race.js wake())
    const latCap = Math.max(1, line.latAccelAt(av, s, 1 - dfLoss) * (this.gripK / this._grip0));   // (on its own tyres: setTyres)
    const latUse = clamp(Math.abs(av * car.angVel[1]) / latCap, 0, 0.95);
    const longK = Math.sqrt(1 - latUse * latUse);
    // the deceleration this car can count on right now: a little under the limit, less in a tow, less while cornering
    const aMe = line.brakeDecel(av, s, 0.92 * this.brakeK, 1 - dfLoss) * longK;
    const sideGap = 0.45 + 0.005 * av + 0.35 * this.caution; // body-to-body room left to a car alongside (m)
    const keepFor = (o) => p.halfExtents[0] + this._halfAcross(o) + sideGap;
    const pace = this.pace * this.tyrePace * this.wetPace;
    const vHere = line.speedAt(s + av * 0.12, this.profile) * pace;
    const kHere = line.curvatureAt(s);
    const cornerNow = Math.abs(kHere) > 0.004;
    const kTurn = line.curvatureAt(s + clamp(av * 0.6, 12, 70));
    const turnInSoon = Math.abs(kTurn) > 0.005 && !cornerNow;
    const brakingZone = line.speedAt(s + clamp(av * 0.9, 15, 120), this.profile) < av - 4;
    let laneMin = -1e9, laneMax = 1e9, lead = null, leadGap = 1e9, chaser = null, chaserGap = 1e9, hold = false, yieldV = 1e9;
    let followCap = 1e9, sideL = null, sideR = null, unexpected = false, crawl = false, alongsideAny = false, nearBehind = null, nbGap = 1e9;
    let restAhead = null, restGap = 1e9;
    const lineD = line.offsetAt(s);
    const isLapping = (o) => o.raceDist - car.raceDist > tr.length * 0.5;   // (behind on the road, ahead in the race)
    const look = clamp(14 + av * 1.1 + av * av / (2 * aMe), 25, 260);
    const myLat = car.vel[0] * fr.lx + car.vel[2] * fr.lz;   // + = moving left
    // how far this car's nose is off the racing line here (where it points takes it further, as a car running wide out
    // of a corner keeps doing), and how far across the road this car can still move it in the distance x: in the time
    // that takes (at the pace its path moves over, and on half its grip) and, at a crawl, on the steering lock
    const noseOff = d + p.halfExtents[2] * (car.fwd[0] * fr.lx + car.fwd[2] * fr.lz) / (Math.hypot(car.fwd[0], car.fwd[2]) || 1) - lineD;
    const sideways = (x) => { const t = x / Math.max(av, 1); return Math.min(5 * t, 0.125 * latCap * t * t, x * x / 30); };
    for (let i = 0; i < cars.length; i++) {
      const o = cars[i];
      if (o === car) continue;
      const ds = tr.deltaS(s, o.s);      // + = ahead
      if (o.ghost > 0 || !(ds <= look) || ds < -90) continue;
      // (a car at rest off the road, well clear of the white line: passed as a wall is, with no more room than the road
      // gives; one just touching the edge, or tilted onto it by the verge, is still in the way)
      const vl = o.forwardSpeed > 0 ? o.forwardSpeed : 0, still = o.speed < REST, hA = this._halfAcross(o);
      const offRoad = still && (o.d - hA > line.maxAt(o.s) + 0.5 || o.d + hA < line.minAt(o.s) - 0.5);
      const wPair = p.halfExtents[0] + hA, lPair = p.halfExtents[2] + o.p.halfExtents[2], keepO = wPair + (offRoad ? 0.3 : sideGap);
      // (just put back on the road and not solid yet: a car at rest that this car reaches before it is solid again
      // is driven through)
      if (car.ghost > 0 && still && ds - lPair < Math.max(av, 5) * car.ghost) continue;
      const dd = o.d - d, add = Math.abs(dd);
      if (ds < 0 && -ds < nbGap && -ds < Math.max(av, 10) * 1.2) { nearBehind = o; nbGap = -ds; }
      const closing = av - vl;
      // its lateral speed across the road where IT is (in this car's frame, a car ahead in a corner would seem to slide sideways)
      const fo = this._fo;
      tr.frame(o.s, fo);
      const oLat = o.vel[0] * fo.lx + o.vel[2] * fo.lz;
      // "alongside" stretches forward/back with the closing speed, so the gap is there before the overlap is
      const reachF = lPair + 1.3 + (closing > 0 && !offRoad ? closing * 0.7 : 0), reachB = lPair + 1.3 + (closing < 0 ? -closing * 0.7 : 0);
      const alongside = ds > -reachB && ds < reachF && add >= wPair * 0.62;
      if (alongside) {
        alongsideAny = alongsideAny || (ds > -lPair && ds < lPair);
        // its lateral position a moment from now if it is coming this way (never squeeze; get out of the way)
        const toward = dd > 0 ? -(oLat - myLat) : oLat - myLat;
        let od = o.d + (toward > 0 ? (dd > 0 ? -1 : 1) * Math.min(toward * 0.3, 1) : 0);
        // and never less than a car's room to the edge of the road: a car pushed wide still gets its lane back (one at
        // rest beyond the edge has none on the road). One at rest that this car is going round is on the side the plan
        // has it, wherever this car is for the moment: a car inside its path through a hairpin is not sent through the
        // gap on the other side.
        if (this.evading && still && this.passSide !== 0 && this.passTarget === o.index ? this.passSide < 0 : dd > 0) {
          const edge = Math.min(line.maxAt(s), line.maxAt(s + 15), line.maxAt(s + 30));
          if (od > edge && !still) od = edge;
          if (od - keepO < laneMax) { laneMax = od - keepO; sideL = o; }
        } else {
          const edge = Math.max(line.minAt(s), line.minAt(s + 15), line.minAt(s + 30));
          if (od < edge && !still) od = edge;
          if (od + keepO > laneMin) { laneMin = od + keepO; sideR = o; }
        }
        // not substantially alongside as the corner arrives (and not committed to it): back out, go in behind
        const mine = this.passSide !== 0 && this.passTarget === o.index && this.committed;
        if (!mine && !still && turnInSoon && ds > lPair * 0.55 && ds < lPair + 0.8 && !formation && vl - 1.5 < yieldV) yieldV = vl - 1.5;
      }
      if (ds > (alongside ? lPair * 0.9 : 0)) {
        // will this car's path run through where that car is, or where it is heading?
        // (going past it: the point aimed for, beside it - not the offset carried along a line that sweeps across)
        const passing = this.passSide !== 0 && this.passTarget === o.index;
        let myD = formation ? this.formD : this._targetD(o.s);
        if (passing && !formation) {
          // (round one at rest: as wide of it as this car steers past it, wider the faster it comes, where the road and
          // the cars alongside leave that much; or on the line, if that passes it wider still)
          const lo = line.offsetAt(o.s), round = this.evading && still;
          const bd = o.d + this.passSide * (keepO + (round ? 0.04 * Math.max(0, closing) : 0));
          const hi = Math.min(line.maxAt(o.s), round ? this._laneMax : 1e9), low = Math.max(line.minAt(o.s), round ? this._laneMin : -1e9);
          myD = clamp(this.evading && !round ? bd : this.passSide > 0 ? Math.max(bd, lo) : Math.min(bd, lo), low, hi);
        }
        const tArr = closing > 0.5 ? Math.min(1.2, Math.max(0, ds - lPair) / closing) : 0;
        // (where it will be when this car gets there: on the road if it is on it now; a car off the road is where it
        // is, or as far back toward the road as it is heading)
        const oPred = clamp(o.d + oLat * tArr, Math.min(o.d, line.minAt(o.s) - 0.5), Math.max(o.d, line.maxAt(o.s) + 0.5));
        const kM = offRoad ? 0 : 0.04, wPath = wPair + 0.3 + kM * (closing > 0 ? closing : 0);     // more room the faster this car comes past
        // (still in line with it: where this car is now; for one at rest, where this car's nose will be when it gets
        // there: on its path, or as far off that (along the line) as it is now less what it can still close of that)
        let inLine = add < wPair + 0.2;
        if (still && !formation) {
          const off = noseOff - (myD - line.offsetAt(o.s)), left = Math.abs(off) - sideways(Math.max(0, ds - lPair));
          inLine = Math.abs(o.d - myD - (left > 0 ? Math.sign(off) * left : 0)) < wPair + 0.2;
        }
        const inPath = Math.abs(o.d - myD) < wPath || Math.abs(oPred - myD) < wPath || inLine;
        if (!inPath) continue;
        // (going round one at rest, clear of it but by less than this car likes at this speed: past it no faster than
        // that room allows)
        const clear = Math.abs(o.d - myD) - wPair - 0.3;
        if (passing && still && !inLine && clear > 0 && !formation) { if (vl + clear / kM < followCap) followCap = vl + clear / kM; continue; }
        if (ds < leadGap) { lead = o; leadGap = ds; }
        if (formation) continue;
        // Follow closely, trusting the car ahead to brake at a normal braking point: what limits this car is what
        // the driver has SEEN it do (perceived with the reaction delay), not the worst it could do. A small time gap,
        // shorter still when attacking it (to take the tow and pull out).
        const aLong = o.accel[0] * o.fwd[0] + o.accel[1] * o.fwd[1] + o.accel[2] * o.fwd[2];
        const m = this._perceive(o, vl, aLong, dt);
        // what it has been seen doing it is expected to keep doing: its speed now is what was seen plus what it has
        // gained or shed since (otherwise the perception lag would be counted twice)
        const bP = m.a < 0 ? -m.a : 0, vP = Math.max(0, m.v + m.a * this.react);
        const attackingIt = (this.passTarget === o.index && this.passSide !== 0) || this.stalkOf === o.index;
        const standoff = (0.8 + 3 * this.caution) * clamp(av / 15, 0.3, 1) + av * (attackingIt ? 0.08 : this.tGap);
        // a stopped car gets a proper margin, and one rolling backwards toward this car eats into the gap
        const back = o.forwardSpeed < -0.3 ? -o.forwardSpeed : 0;
        // (behind one at rest, the room to steer out from a standstill and go round it)
        const gap = ds - lPair - standoff - (vP < 3 ? 2.5 + 4 * saturate(1.5 - vP) : 0) - back * 1.5;
        const tauP = 0.06;                                  // pedal travel
        // this car's braking as it will be once both have slowed (less downforce lower down), not as it is now
        const aF = Math.min(aMe, line.brakeDecel(av * 0.65, s, 0.92 * this.brakeK) * longK);
        const k = aF - bP;
        let cap;
        if (k > 0.5) cap = gap > 0 ? vP + (-k * tauP + Math.sqrt(k * k * tauP * tauP + 2 * k * gap)) : vP + gap * 0.6;
        else {
          // it is braking at least as hard as this car can count on: it stops braking where its corner is (most of the
          // corner speed there, from the profile), not at a standstill, as long as it is going at its usual pace
          // into a braking zone of its own; anything else (a stop on the straight, a crawl) it may take to a stop
          let vF = 0;
          const bD = clamp(vP * vP / (2 * Math.max(bP, 1)), 10, 250);
          if (vP > 0.85 * line.speedAt(o.s, this.profile) * pace && line.speedAt(o.s + bD, this.profile) < vP - 3) {
            vF = 1e9;
            for (let q = 1; q <= 4; q++) { const vq = line.speedAt(o.s + bD * q / 4, this.profile); if (vq < vF) vF = vq; }
            vF *= 0.8 * pace;
            if (vF > vP) vF = vP;
          }
          const D = gap + (vP * vP - vF * vF) / (2 * Math.max(bP, 1));
          // (braking only down to that speed, this car's deceleration is the mean over that range, not the one at the bottom)
          const aR = vF > 0 ? Math.min(aMe, line.brakeDecel(Math.max(av * 0.65, Math.sqrt((av * av + vF * vF) / 2)), s, 0.92 * this.brakeK) * longK) : aF;
          cap = D > 0 ? -aR * tauP + Math.sqrt(aR * aR * tauP * tauP + vF * vF + 2 * aR * D) : vF * 0.9;
        }
        // steering round a stopped car: keep creeping so the wheels can take this car out of line (stoppable in the room left)
        if (this.passSide !== 0 && vl < 2 && back === 0 && ds - lPair > 1.5 && Math.abs(o.d - myD) > wPair + 0.3) cap = Math.max(cap, Math.min(4, Math.sqrt(4 * (ds - lPair - 1.2))));
        if (cap < followCap) followCap = cap;
        // unexpected: braking or crawling where this car would not (no braking point of its own here) -> go round it
        // (hard braking where this car has no braking point of its own for a good second and a half)
        // (crawling is judged against the speed where IT is: a car on the brakes for the chicane this car is about to
        // brake for too is not crawling, however fast this car is still going on the straight)
        const vThere = Math.min(vHere, line.speedAt(o.s, this.profile) * pace);
        if (still && ds < restGap) { restAhead = o; restGap = ds; }
        if (o === lead) {
          crawl = vP < vThere * 0.6;
          unexpected = crawl || (bP > 0.45 * aMe && !brakingZone && line.speedAt(s + clamp(av * 1.6, 25, 220), this.profile) > av - 2);
        }
      } else if (!alongside && ds <= 0) {
        const gT = -ds / Math.max(av, 10);
        if (gT < 1.2 && -ds < chaserGap) { chaser = o; chaserGap = -ds; }
        if (closing < -4 && -ds / -closing < 2.4) hold = true;          // a much faster car is about to arrive
      }
    }
    // forget cars not seen for a while
    if (this._seen.size > 8) for (const [k, m] of this._seen) if (this._clock - m.t > 2) this._seen.delete(k);
    const lLead = lead ? p.halfExtents[2] + lead.p.halfExtents[2] : Lc;
    this._laneMin = laneMin; this._laneMax = laneMax;
    // Overlapped with no room left between that car and the edge of the road somewhere ahead: back out (drop in
    // behind it) instead of holding on round the outside or diving for a gap that is closing.
    if (!formation && (sideL || sideR)) {
      const reach = clamp(av * 1.4, 20, 120);
      for (let q = 0; q <= 3; q++) {
        const sq = s + reach * q / 3;
        // (the car alongside follows the racing line's shape: where the line sweeps across toward this car's side of the road,
        // so does it - into a chicane, say - and the room there is what is left between it and the edge)
        // (one at rest stays where it is)
        const sh = line.offsetAt(sq) - line.offsetAt(s), shL = sideL && sideL.speed < REST ? 0 : sh, shR = sideR && sideR.speed < REST ? 0 : sh;
        const hi = Math.min(laneMax + shL, line.maxAt(sq) + 0.3), lo = Math.max(laneMin + shR, line.minAt(sq) - 0.3);
        if (hi < lo) {
          const o = laneMin - (line.minAt(sq) - 0.3) > (line.maxAt(sq) + 0.3) - laneMax ? sideR : sideL;   // the car doing the squeezing
          const ods = o ? tr.deltaS(s, o.s) : 0;
          // If both cars stop alongside at a narrowing, only the trailing car yields.
          // Grid order breaks an exact tie so the leading car can pull clear.
          const bothSlow = o && av < 2 && o.speed < 2;
          const yields = bothSlow ? (ods > .1 || (Math.abs(ods) <= .1 && o.index < car.index)) : ods > -Lc * .8;
          if (o && yields) { const vy = Math.max(0, o.forwardSpeed) - 3 - 0.06 * av; if (vy < yieldV) yieldV = vy; }
          break;
        }
      }
    }

    // ---------------------------------------------------------------- racecraft (lateral plan)
    const dLo = line.minAt(s), dHi = line.maxAt(s);
    const vCap = followCap;
    let fight = false, latePush = false;
    if (!formation) {
      if (this.passCool > 0) this.passCool -= dt;
      const T = this.traits;
      let want = 0, rate = 1.6, whole = false;
      // room beside car o on side `side` (+1 left) over the next stretch: >= 0 means this car fits with the side gap
      // (follow: assume it keeps following the racing line's shape, for a car that is not racing this one)
      const roomBeside = (o, side, n, follow = false) => {
        const keepO = keepFor(o);
        let r = 1e9;
        for (let q = 0; q <= n; q++) {
          const sq = o.s + q * clamp(av * 0.6, 10, 40);
          const od = follow ? o.d + line.offsetAt(sq) - line.offsetAt(o.s) : o.d;
          const vv = side > 0 ? line.maxAt(sq) - (od + keepO) : (od - keepO) - line.minAt(sq);
          if (vv < r) r = vv;
        }
        return r;
      };
      // the same beside a car at rest, over the whole stretch this car is beside it (a road that narrows just past it
      // shuts the gap as surely as one narrow at it)
      const roomPast = (o, side) => {
        const keepO = keepFor(o), lO = p.halfExtents[2] + o.p.halfExtents[2];
        let r = 1e9;
        for (let q = -2; q <= 2; q++) {
          const sq = o.s + q * 0.5 * lO, vv = side > 0 ? line.maxAt(sq) - (o.d + keepO) : (o.d - keepO) - line.minAt(sq);
          if (vv < r) r = vv;
        }
        return r;
      };
      const sideFree = (side) => (side > 0 ? laneMax > 1e8 : laneMin < -1e8);
      const startPass = (o, side, evade) => {
        this.passSide = side; this.passTarget = o.index; this.passT = 0; this.committed = false; this.evading = evade;
      };
      const endPass = (cool) => {
        this.passSide = 0; this.committed = false; this.evading = false; this.passCool = cool;
        // given up on the brakes or in the corner: no swerve back to the line with the car loaded up (that is how
        // a car with this much power and so little weight swaps ends); ease back over the corner instead
        if (brakingZone || cornerNow) this._settle = 1.5;
      };

      // how much quicker than the car ahead is this car? (judged in the corners, where the profile is honest)
      if (lead) {
        if (this.edgeOf !== lead.index) { this.edgeOf = lead.index; this.edge = 0; this.weave = 0; }
        // weaving on the straights (lateral speed with no corner to explain it)
        if (!cornerNow) {
          const fo = this._fo; tr.frame(lead.s, fo);
          const ol = Math.abs(lead.vel[0] * fo.lx + lead.vel[2] * fo.lz - (line.offsetAt(lead.s + 1) - line.offsetAt(lead.s)) * lead.forwardSpeed);
          this.weave += (ol - this.weave) * Math.min(1, dt / 2);
        }
        if (cornerNow || brakingZone) this.edge += (clamp(vHere - lead.forwardSpeed, -6, 12) - this.edge) * Math.min(1, dt / 2.5);
      } else if (this.edge > 0) this.edge -= dt * 0.2;

      // (the distance this car pulls out at for a car at rest on its path, bumper to bumper)
      const restLook = 4 + av * 0.3 + Math.max(av, vHere) * 2.2, restNear = restAhead !== null && restGap - p.halfExtents[2] - restAhead.p.halfExtents[2] < restLook;
      this.stalkOf = -1;
      if (racing && lead && this.passSide === 0) {
        const gapB = leadGap - lLead, lv = lead.forwardSpeed, leadClose = av - lv;
        const slow = this.edge > 3 || (cornerNow && lv < vHere * 0.85) || this.weave > 0.9;   // clearly slower, or weaving
        // braking well before this car's braking point for the corner ahead: not a hazard but a chance to out-brake it
        const early = unexpected && !crawl && this._nextCorner(s, clamp(av * 2, 60, 300)).side !== 0;
        // something unexpected ahead (brakes or lifts on a straight, crawls, spun): pull out and go round it
        // (a car crawling or stopping: pull out early, while there is still the room and the speed to steer round it)
        // (judged on the closing speed this car would have at its own pace, not the one left after braking for it: braking
        // to hold the gap would otherwise never let it get close enough to go round)
        const pClose = Math.max(leadClose, vHere - lv);
        // (where across the road this car goes past o on a side, or null with that side shut: there must be room for it
        // beside o there, and beside any other car at rest in that gap, which it then goes past as well; a car alongside
        // this one on that side shuts it, unless the car to go round is at rest and the gap between the two takes this
        // car)
        const open = (o, side, room) => {
          if (!sideFree(side) && (o.speed >= REST || (side > 0 ? laneMax - (o.d + keepFor(o)) : o.d - keepFor(o) - laneMin) <= -0.4)) return null;
          if (room <= -0.4) return null;
          let gapD = o.d + side * keepFor(o);
          for (const c of cars) {
            if (c === car || c === o || c.ghost > 0 || c.speed >= REST) continue;
            const cs = tr.deltaS(s, c.s);
            if (!(cs > -Lc && cs < Lc + restLook && Math.abs(c.d - gapD) < keepFor(c))) continue;
            if (roomPast(c, side) <= -0.4) return null;
            gapD = c.d + side * keepFor(c);
          }
          return gapD;
        };
        // (of two open sides the one with more room. Round a car at rest with room to spare on both: the one this car's
        // path already runs past it on, if there is one; and the only one its nose can still get across to, if just one)
        const goRound = (o, follow) => {
          const rest = o.speed < REST;
          const sL = rest ? roomPast(o, 1) : roomBeside(o, 1, 2, follow), sR = rest ? roomPast(o, -1) : roomBeside(o, -1, 2, follow);
          const gL = open(o, 1, sL), gR = open(o, -1, sR);
          let side = gL === null ? (gR === null ? 0 : -1) : gR === null ? 1 : sL >= sR ? 1 : -1;
          if (rest && gL !== null && gR !== null) {
            const mine = this._targetD(o.s) - o.d;
            if (Math.min(sL, sR) > 0.5 && Math.abs(mine) > 0.5) side = mine > 0 ? 1 : -1;
            const at = noseOff + line.offsetAt(o.s), can = sideways(Math.max(0, tr.deltaS(s, o.s) - p.halfExtents[2] - o.p.halfExtents[2]));
            const canL = Math.abs(at - gL) <= can, canR = Math.abs(at - gR) <= can;
            if (canL !== canR) side = canL ? 1 : -1;
          }
          if (side !== 0) startPass(o, side, true);
        };
        // (a car at rest on this car's path: pulled out for at that distance whether or not this car is braking for it yet,
        // or is itself at rest behind it, and whether or not there is another car between the two)
        if (restNear) goRound(restAhead, false);
        else if (unexpected && !early && vCap < av - 0.5 && gapB < 4 + av * (crawl ? 0.3 : 0.1) + Math.max(0, pClose) * (crawl ? 2.2 : 1.2)) {
          goRound(lead, !crawl);
        } else if (this.passCool <= 0 && (this.caution < 0.6 || slow || early)) {
          // attack when quicker (closing, or simply faster through the corners): first close right up in its
          // tow, then pull out a few metres behind it, or alongside it on the brakes
          const want2 = leadClose > 0.3 + 0.8 * T.patience || this.edge > 0.4 + T.patience * (1.2 - 0.8 * T.aggression) || slow || early;
          if (want2 && gapB < 30 + av) this.stalkOf = lead.index;
          // pull out when the tow has brought this car right up to it (about to run into its gearbox), or a few metres
          // behind it with its braking point coming up (further back the more this car out-brakes it), or alongside on
          // the brakes
          const brakeSoon = line.speedAt(s + clamp(av * 2.5, 40, 400), this.profile) < av - 4;
          // the tow: while it is strong it is still pulling this car up, so stay tucked in until it has brought it right
          // up to its gearbox; with little tow there is nothing to wait for, so a quicker car pulls out sooner
          const tow = saturate(car.draft || 0);
          const near = gapB < 2 + 2 * (1 - tow) + Math.max(0, leadClose) * (1.0 + 0.6 * (1 - tow)) || (slow && gapB < 3 + av * 0.25) || (brakeSoon && gapB < 2.5 + av * (0.12 + 0.025 * clamp(this.edge, 0, 8))) || (brakingZone && gapB < Lc)
            || (early && gapB < 4 + av * 0.12 + Math.max(0, leadClose) * 0.8);
          if (near && want2) {
            const nc = this._nextCorner(s, clamp(av * 4, 120, 450));
            const inside = nc.side;
            let side = 0;
            if (cornerNow) {
              // it is running wide on the exit: cut back underneath
              const wide = lead.d - line.offsetAt(lead.s);
              if (Math.abs(wide) > 1.2) { const cb = wide > 0 ? -1 : 1; if (roomBeside(lead, cb, 0) >= 0 && sideFree(cb)) side = cb; }
            } else if (inside !== 0) {
              const rIn = roomBeside(lead, inside, 1), rOut = roomBeside(lead, -inside, 1);
              if (rIn >= 0 && sideFree(inside)) side = inside;                // out-brake on the inside
              else if (rOut >= 0 && sideFree(-inside) && (T.aggression > 0.35 || slow)) side = -inside;   // inside covered: around the outside
            } else {
              // (where it is heading along the racing line, not just where it is: never pull out into the side it is drifting to)
              const rL = roomBeside(lead, 1, 2, true), rR = roomBeside(lead, -1, 2, true);
              if (rL >= 0 && sideFree(1) && rL >= rR) side = 1; else if (rR >= 0 && sideFree(-1)) side = -1;   // straight: tow pass
            }
            if (side !== 0) startPass(lead, side, false);
          }
        }
      }
      // close behind into a braking zone without a pass on: show it a nose on the inside (pressure, a look),
      // half a car to the side, back in line by the turn-in unless it leaves the door open
      if (racing && lead && this.passSide === 0 && !cornerNow && !turnInSoon && leadGap - Lc < av * 0.7 && T.aggression > 0.3
        && line.speedAt(s + clamp(av * 2.4, 40, 400), this.profile) < av - 4) {
        const nc = this._nextCorner(s, clamp(av * 3, 80, 400));
        if (nc.side !== 0 && sideFree(nc.side)) { want = clamp(lead.d + nc.side * (1.0 + 0.8 * T.aggression), dLo, dHi) - lineD; rate = 2.5; }
      }

      if (this.passSide !== 0) {
        const o = cars[this.passTarget];
        const ods = o ? tr.deltaS(s, o.s) : 1e9;
        const lO = o ? p.halfExtents[2] + o.p.halfExtents[2] : Lc, keepO = o ? keepFor(o) : W + sideGap;
        this.passT += dt;
        // (going round a car at rest: it has not got away while it is within the distance this car pulled out for it at)
        const round = this.evading && o && o.speed < REST;
        if (!o || o.ghost > 0 || ods > lO + 10 + (round ? restLook : av * 0.3)) endPass(0.5);   // it got away
        // (one at rest coming up on this car's path: going round that comes first, and the nearest one first)
        else if (restNear && restAhead !== o && (restGap < ods || !round)) endPass(0);
        else if (ods < -(lO + 2.5)) endPass(0.3);                                  // done: past it
        else {
          const overlap = ods < lO * 0.55;            // this car's front axle up to its mirrors or better
          // the turn-in point itself (a quarter of a second ahead): overlapped by then, or out of it
          const kIn = line.curvatureAt(s + clamp(av * 0.25, 5, 25));
          if (!this.evading && !this.committed && Math.abs(kIn) > 0.005 && !overlap) {
            endPass(0.8 + 1.5 * T.patience);                                   // not overlapped at the turn-in
          } else {
            if (!this.evading && !this.committed && Math.abs(kIn) > 0.005) this.committed = true;
            if (this.committed && ods > lO * 0.95) endPass(1);              // lost the overlap: tuck in
            else if (!this.committed && !this.evading && ods > lO * 0.6 && roomBeside(o, this.passSide, 1) < -0.4) endPass(1);   // door closed
            else if (this.evading && !unexpected && !round && this.passT > 2.5 && ods > lO) endPass(0.5);   // gone round it
            else if (round && ods > lO * 0.6 && roomPast(o, this.passSide) < -0.6) endPass(0.3);   // no way round it on this side
            else if (this.passT > 14) endPass(2);                                    // taking too long
            else {
              let wd = o.d + this.passSide * (keepO + 0.04 * Math.max(0, av - o.forwardSpeed));
              // (beside it, or on this car's own line if that already leaves the room: a car drifting away from it across the
              // road is not followed across it, and one at rest is given no wider a berth than the line gives it. Round one
              // at rest up the road, that is where it is, and the line there may be on the other side of the road)
              const lineO = round && ods > 0 ? line.offsetAt(o.s) : lineD;
              if (!this.evading || round) wd = this.passSide > 0 ? Math.max(wd, lineO) : Math.min(wd, lineO);
              // going round a stopped or crawling car: past any other one sitting in that gap too
              if (this.evading) for (const c of cars) {
                if (c === car || c === o || c.ghost > 0 || c.forwardSpeed > 0.6 * vHere) continue;
                const cs = tr.deltaS(s, c.s), keepC = keepFor(c);
                if (cs > -Lc && cs < 40 + av && Math.abs(c.d - wd) < keepC) wd = c.d + this.passSide * keepC;
              }
              want = clamp(wd, dLo, dHi) - lineD;
              // (round a car at rest up the road: the offset that takes this car past it there, kept whole until then)
              if (round && ods > 0) want = clamp(wd, line.minAt(o.s), line.maxAt(o.s)) - lineO;
              whole = round;
              rate = this.evading ? 5 : 3 + 0.02 * av;
              fight = !this.evading;
              // out-brake on the inside: brake a little later than usual with this driver's confidence
              const nc = this._nextCorner(s, clamp(av * 2, 60, 250));
              // (on the outside the wider line carries the speed: the same confidence on the brakes)
              latePush = !this.evading && nc.side !== 0 && ods > -lO && ods < lO + av * 0.35;
            }
          }
        }
      } else if (racing && chaser && !lead) {
        // defend: one move toward the inside of the next corner before the braking zone, only against a car that
        // is not much faster, never under braking, never if it is already alongside
        const cl = chaser.forwardSpeed - av, gT = chaserGap / Math.max(av, 10);
        const yields = this.concedeTo === chaser.index || isLapping(chaser);
        fight = gT < 0.6 && !yields;
        const nc = this._nextCorner(s, clamp(av * 3, 80, 350));
        if (!this.defendMoved && !yields && !cornerNow && !brakingZone && gT < 0.8 && cl > -1 && cl < 4 && nc.side !== 0
          && nc.dist < av * 2.5 && Math.abs(chaser.d - d) < W) {
          this.defendMoved = true;
          this.defendWant = clamp(lineD + nc.side * W * 0.9 * (0.5 + 0.5 * T.aggression), dLo, dHi) - lineD;
        }
      }
      // a car glued to this car's gearbox that is clearly quicker through the corners (it keeps closing in where this
      // car brakes and turns): stop holding it up corner after corner. No more defending against it, and on the next
      // straight a lift (part throttle, never the brakes) so it can get by.
      // (its pace is judged against this car's at the same place: the speed it carries where this car was a moment
      // ago, from this car's speed trail, in the braking zones and corners; a car stuck on this car's gearbox through a
      // corner shows nothing, one that keeps arriving with more speed into every braking zone shows its edge)
      const tb = ((s / 4) | 0) & 63;
      this._trailV[tb] = av; this._trailS[tb] = s;
      if (racing && nearBehind && nbGap < p.halfExtents[2] + nearBehind.p.halfExtents[2] + Math.max(av, 10) * 0.7) {
        if (this.chaserOf !== nearBehind.index) { this.chaserOf = nearBehind.index; this.chaserT = 0; this.chaserEdge = 0; this._chaserOver = 0; }
        this.chaserT += dt;
        // (how long it has shown a clear edge: a car that is only a little quicker shows it now and then, one that is
        // much quicker shows it corner after corner)
        const e0 = 2.2 + 1.0 * T.aggression;
        this._chaserOver = Math.max(0, (this._chaserOver || 0) + (this.chaserEdge > e0 ? dt : -0.25 * dt));
        const cb = ((nearBehind.s / 4) | 0) & 63;
        const sd = tr.deltaS(this._trailS[cb], nearBehind.s);
        if ((cornerNow || brakingZone) && sd > -6 && sd < 6) {
          // (and it is doing it in this car's dirty air, with that much less downforce: what it carries there it would carry
          // with more in clean air)
          const np = nearBehind.p, vc = nearBehind.forwardSpeed, dfc = aeroDownforce(np, vc) / np.mass, dirty = nearBehind.dirtyAir || 0;
          const vEq = vc * Math.sqrt((G + dfc) / (G + dfc * (1 - dirty)));
          this.chaserEdge += (clamp(vEq - this._trailV[cb], -6, 10) - this.chaserEdge) * Math.min(1, dt / 3);
        }
        // (a car about to lap this one is let by at once: blue flags)
        if (isLapping(nearBehind) || (this.chaserT > 8 + 6 * T.aggression && this._chaserOver > 5 + 4 * T.aggression)) { this.concedeTo = nearBehind.index; }
      } else if (!nearBehind || nearBehind.index !== this.chaserOf) { this.chaserOf = -1; this.chaserT = 0; this.concedeTo = -1; this._liftT = 0; }
      if (this.concedeTo >= 0 && nearBehind && nearBehind.index === this.concedeTo) {
        if (this.defendMoved) this.defendMoved = false;
        // the lift on the straights, for a few seconds at most (then it has to earn it again: no lifting down a
        // whole long straight for a car that cannot get by)
        this._liftFor = !cornerNow && !brakingZone && !turnInSoon;
        if (this._liftFor) { this._liftT = (this._liftT || 0) + dt; if (this._liftT > 5) { this.concedeTo = -1; this.chaserT = 0; this._chaserOver = 0; this._liftT = 0; this._liftFor = false; } }
      } else this._liftFor = false;
      if (this.defendMoved) {
        if (cornerNow) this.defendMoved = false;                   // the corner resets it; after that, the racing line
        else if (this.passSide === 0) want = this.defendWant;
      }
      // small mistakes under pressure
      want += this._mistakes(dt, chaser, alongsideAny, brakingZone, cornerNow, kHere, racing);
      // move the offset toward the plan at a bounded lateral speed; freeze it while a faster car comes through,
      // and no moving about under braking with a car close behind
      if (hold && this.passSide === 0) rate = 0.2;
      if (this._settle > 0) { this._settle -= dt; if (this.passSide === 0 && (brakingZone || cornerNow) && rate > 0.8) rate = 0.8; }
      if (chaser && brakingZone && this.brkOut > 0.15 && this.passSide === 0) rate = 0.15;
      this.offset += clamp(want - this.offset, -rate * dt, rate * dt);
      // (what the road and the cars alongside leave of it here; going round a car at rest up the road, the offset is
      // what it takes there, and stays whole)
      this._round = whole;
      if (!whole) this.offset = this._targetD(s) - lineD;
    }

    // ---------------------------------------------------------------- speed target
    let vt, traffic = false;
    if (formation) vt = this.formSpeed;
    else {
      // slow drift in pace (small imperfections), larger for weaker drivers
      this._mistakeT -= dt;
      if (this._mistakeT <= 0) { this._mistakeT = 5 + this._rand() * 6; this._mistakeTarget = 1 - this._rand() * 0.012 * (1.15 - this.skill); }
      this._mistake += (this._mistakeTarget - this._mistake) * Math.min(1, dt * 0.8);
      vt = line.speedAt(s + av * 0.12, latePush ? this.late : this.profile) * pace * this._mistake;
      // brakes a touch late (eased in and out: a step up would put it back on the throttle for a moment)
      if (this.err && this.err.type === 'deep' && this.err.on) vt *= 1 + 0.045 * Math.sin(PI * this.err.t / MISTAKE_CFG.deep[0]);
      // dirty air: following closely through a fast corner the car has less downforce, so less grip and less speed
      // (exactly what the car model applies)
      const kA = line.curvatureAt(s + av * 0.3), v0 = vt;
      if (Math.abs(kA) > 0.002 && dfLoss > 0.005) { const dfa = aeroDownforce(p, av) / p.mass; vt *= Math.sqrt((G + dfa * (1 - dfLoss)) / (G + dfa)); }
      // (and braked for in time: from the plan's speed there less that loss, back over the road to it; from v0, the
      // speed before the line above, so the loss is not taken twice)
      if (dfLoss > 0.02) {
        const plan = latePush ? this.late : this.profile;
        for (let t = 0.45; t < 1.1; t += 0.25) {
          const sx = s + av * t;
          if (Math.abs(line.curvatureAt(sx)) < 0.002) continue;
          const vp = line.speedAt(sx, plan) * pace, dfa = aeroDownforce(p, vp) / p.mass, vq2 = vp * vp * (G + dfa * (1 - dfLoss)) / (G + dfa), vq = Math.sqrt(vq2);
          const aD = line.brakeDecel(vq, sx, this.brakeK, 1 - dfLoss), share = Math.min(1, aD / line.brakeDecel(vp, sx, this.brakeK));
          const allow = Math.sqrt(vq2 + Math.max(0, 2 * aD * av * (t - 0.12), (v0 * v0 - vp * vp) * share));
          if (allow < vt) vt = allow;
        }
      }
      const off = this.offset;
      if (Math.abs(off) > 0.4 || laneMin > -1e8 || laneMax < 1e8 || this.caution > 0.05) {
        // Off the ideal line (or squeezed by a neighbour) the path ahead is tighter than the profile assumes:
        // take the real curvature of the path this car is about to drive and brake for it in time, with the same grip
        // and braking model the profiles use.
        const grip = this.gripK * ((latePush ? 0.9 : 0.86) - 0.1 * this.caution);
        const aB = line.brakeDecel(av, s, 0.6 * this.brakeK);
        const horizon = clamp(av * av / (2 * aB) * 1.4 + 15, 40, 300);
        // (an offset that is not a pass or a defensive line - a look up the inside, the way back after a pass - is
        // on its way back to the racing line: the corner ahead is taken on the line, not on the offset)
        const back = this.passSide === 0 && !this.defendMoved && !(this.err && this.err.on), off0 = this.offset;
        for (let q = 1; q <= 8; q++) {
          const dist = 6 + horizon * (q / 8) * (q / 8);
          if (back) this.offset = off0 * saturate(1 - dist / (av * 0.8 + 10));
          const kq = this._pathCurv(s + dist, clamp(av * 0.18, 9, 18), dist < 35);   // (only apply current side-by-side lane clamp near overlap)
          this.offset = off0;
          if (line.holds(vt, kq, s + dist, grip)) continue;
          const vq = line.cornerSpeed(kq, s + dist, grip);
          if (vq >= vt) continue;
          // braking from here to there, with the (lower) deceleration available at the slower end
          const allow = Math.sqrt(vq * vq + 2 * line.brakeDecel(vq, s + dist, (latePush ? 0.85 : 0.75) * this.brakeK) * dist);
          if (allow < vt) vt = allow;
        }
      }
      // running wide of this car's path in a corner (understeering at the lock, or left out there when a pass ended):
      // the speed for the tighter arc back onto it, taken off with a lift and a dab of brake, not by stamping on them
      this._wide = false;
      const hW = clamp(av * 0.18, 9, 18);
      const kWs = this._pathTriplet(s + clamp(av * 0.3, 4, 20) - hW, hW, null), kW = Math.abs(kWs);
      if (kW > 0.004) {
        const eOut = (kWs > 0 ? -1 : 1) * (d - this._targetD(s));
        if (eOut > 0.8) {
          const Lr = clamp(av * 1.1, 12, 50), kReq = kW + 2 * (eOut - 0.8) / (Lr * Lr);
          const vr = line.cornerSpeed(kWs < 0 ? -kReq : kReq, s, this.gripK * 0.92);
          if (vr < vt) { vt = Math.max(vr, av - 6); this._wide = true; }
        }
      }
      // going round a car ahead: only brake for it while still in line with it
      if (vCap < vt) { vt = vCap; traffic = true; }
      if (yieldV < vt) { vt = yieldV; traffic = true; }
      // on the grass: no harder than the grip there allows, but no stamping on the brakes either (keep rolling, steer back)
      if (car.offTrack >= 3) { const lim = Math.max(line.speedAt(s, this.profile) * 0.45, Math.min(av, line.speedAt(s, this.profile) * 0.8)); if (vt > lim) vt = lim; }
    }
    if (vt < 0) vt = 0;

    // ---------------------------------------------------------------- steering (feed-forward + Stanley on the real target path)
    const La = clamp(4 + av * 0.22, 6, 24);
    const tri = this._tri;
    const kPath = this._pathTriplet(s + 1, La, tri);
    const F = car.fwd;
    const fl = Math.hypot(F[0], F[2]) || 1;
    const fx = F[0] / fl, fz = F[2] / fl;
    const psi = Math.atan2(fx * tri.hz - fz * tri.hx, fx * tri.hx + fz * tri.hz) + kPath * tri.lab * 0.5;   // + = nose left of the path tangent
    const e = d - tri.d0;                                                                // + = car left of the path
    const yaw = car.angVel[1];                                                           // + = turning left
    // (the cross-track term is bounded so a car far off its path at low speed does not haul itself into a slide)
    // (yaw damping grows with speed: a light, powerful car loaded up on the brakes or in traffic must not be
    // steered into a tank-slapper by its own corrections)
    const xtB = clamp(0.3 + (10 - av) * 0.035, 0.3, 0.6);                              // (wider at a crawl: steer round a stopped car)
    let dL = Math.atan(p.wheelbase * kPath) - 1.15 * psi - clamp(Math.atan(1.9 * e / (av + 4)), -xtB, xtB) - (0.05 + 0.1 * saturate((av - 10) / 20)) * (yaw - av * kPath);
    if (v < -0.5) dL = -dL;
    // (flat out on a straight, a lane change or a kink in the path is driven gently enough to keep the low-drag trim
    // the car model gives only below its lateral-g limit - what a driver does by feel; not when avoiding a car, nor
    // when well off the path or near the edge of the road: getting back onto it comes first)
    const XA = p.activeAero;
    if (XA.lowDragLatG && av > XA.lowDragSpeed && !this.evading && v > 0 && Math.abs(e) < 0.5 && d < line.maxAt(s) + 0.4 && d > line.minAt(s) - 0.4) {
      const kLim = 0.8 * XA.lowDragLatG * G / (av * av);
      const kR = line.curvatureAt(s + La), kRoad = Math.max(Math.abs(line.curvatureAt(s)), Math.abs(kR), Math.abs(line.curvatureAt(s + 2 * La)));
      // (the allowance opens up again smoothly as the road itself starts to bend: no step into the corner)
      const dR = Math.atan(p.wheelbase * kR), aLim = Math.atan(p.wheelbase * (Math.max(0, kLim - kRoad) + 1.5 * Math.max(0, kRoad - 0.5 * kLim)));
      dL = clamp(dL, dR - aLim, dR + aLim);
    }
    // the input that gives that road-wheel angle on this car: plain lock, or (steering help on) grip-scaled lock
    let sc = p.steerLock;
    if (car.assists.steerHelp && av > 2) {
      const crawl = crawlLock(p, av), wgt = saturate((av - 3) / 7);
      sc = Math.max(0.02, lerp(crawl, aidSteerLimit(car, av), wgt));
    }
    const steer = clamp(-dL / sc, -1, 1);
    this.steerOut += (steer - this.steerOut) * Math.min(1, dt / 0.045);

    // ---------------------------------------------------------------- pedals
    const err = vt - av;
    let thr, brk;
    if (formation) {
      if (err < -0.6) { brk = clamp(-err * 0.22 - 0.08, 0, 0.9); thr = 0; } else { thr = clamp(0.28 + err * 0.4, 0, 1); brk = 0; }
    } else if (err < -0.35) {
      // traffic: being over the following speed means braking now, not gently
      brk = clamp(-err * (traffic ? 0.9 : 0.34), 0, 1); thr = 0;
      if (this._wide && !traffic && brk > 0.3) brk = 0.3;
      // near full lock the front tyres have nothing left to give: braking there only unloads the rear and turns the
      // car round (a light car in a chicane), so the speed comes off with a lift and no more than a dab, under the
      // gearbox's braking threshold so it does not drop a gear mid-corner (a little more for a car ahead; a car that
      // steps out braking off the plan eases it in as the lock winds on: aiLimit)
      const lock = Math.abs(this.steerOut), taper = p.aiLimit.trafficLockTaper;
      const lockBrk = !traffic ? (lock > 0.8 ? 0.04 : 1) : taper > 0 ? 0.3 + 0.7 * saturate((0.8 - lock) / taper) : lock > 0.8 ? 0.3 : 1;
      if (brk > lockBrk) brk = lockBrk;
      // trail-braking: keep some grip for the corner when the tyres are already working hard sideways
      if (traffic) {
        const use = Math.abs(av * yaw) / latCap;
        if (use > 0.75) { const lim = Math.max(0.5, 1 - (use - 0.75) * 1.6); if (brk > lim) brk = lim; }
      }
    } else if (vt < 1) { thr = 0; brk = 0.5; }                 // told to stop: hold it, do not creep
    else {
      thr = clamp(0.4 + err * 0.5, 0, 1); brk = 0;
      // friction circle: ease the throttle while the tyres are busy cornering
      const use = Math.abs(av * yaw) / latCap;
      const lim = clamp(1 - (use - 0.5) * (1.7 - 0.5 * this.skill), 0.22, 1);
      if (thr > lim) thr = lim;
      if (car.offTrack >= 2 && thr > 0.6) thr = 0.6;
    }
    // the lift to let a much quicker car by: part throttle, never the brakes
    if (this._liftFor) thr = Math.min(thr, 0.6);
    // catch a slide: with the car yawing past its path (a nudge, a kerb, a hard stop mid-corner) come off the
    // brakes and the throttle until the rear is back in line, as a driver would
    if (!formation && av > 10) {
      const beta = Math.abs(Math.atan2(car.lateralSpeed, av));
      if (beta > 0.07) {
        const k = clamp(1 - (beta - 0.07) * 7, 0.2, 1);
        if (brk > k) brk = k;
        if (thr > 0.15 + 0.6 * k) thr = 0.15 + 0.6 * k;
      }
    }
    // pedals move at human speed
    if (this.launch > 0 && this.reaction <= 0) this.launch -= dt;
    this.thrOut += clamp(thr - this.thrOut, -dt * 12, dt * (this.launch > 0 && (this.launching || !formation) ? 20 : 7));
    this.brkOut += clamp(brk - this.brkOut, -dt * 14, dt * 16);
    inp.steer = this.steerOut;
    inp.throttle = this.thrOut;
    inp.brake = this.brkOut;
    inp.handbrake = 0;
    // hybrid: the driver manages its own energy, under exactly the human car's limits
    // (deploying to attack: closing up in the tow of a car it wants to pass, or alongside it)
    // (only where it can buy the place: close enough in the tow to pull out and get alongside before the next braking
    // zone; trailing a car at half a second the whole lap on full deployment just empties the battery)
    const attackBoost = lead !== null && !brakingZone && leadGap - lLead < av * 0.45 + 3
      && (this.stalkOf === lead.index || av - lead.forwardSpeed > 0.5) && line.speedAt(s + clamp(av * 1.2, 30, 200), this.profile) > av - 2;
    inp.boost = racing && (car.p.carClass === 'f1'
      ? car.overtakeEligible && (attackBoost || fight && lead !== null) && hybridWanted(car, line)
      : (fight || attackBoost) && hybridWanted(car, line));

    // ---------------------------------------------------------------- trouble detection
    tr.frame(s, fr);
    const along = fx * fr.tx + fz * fr.tz;
    if (along < -0.25 && av > 1.5) this.wrongT += dt; else this.wrongT = Math.max(0, this.wrongT - dt * 2);
    if (av < 1.2 && vt > 4) this.stuckT += dt; else this.stuckT = Math.max(0, this.stuckT - dt * 2);
    // at rest behind a car that is not moving, with no way round it: put back after a wait (and driven through it then)
    if (racing && traffic && av < 1.2 && lead && lead.speed < 1.2) this.waitT += dt; else this.waitT = Math.max(0, this.waitT - dt * 2);
    if (this.wrongT > 1.6 || this.stuckT > 2.6 || this.waitT > 6 || car.up[1] < 0.35) this.wantsRespawn = true;
  }

  // Occasional small mistakes, more likely under pressure and for less consistent drivers. Each is bounded (a
  // little deep on the brakes, a missed apex, a wide exit) and recovers by itself. Returns a lateral offset bias.
  _mistakes(dt, chaser, alongside, brakingZone, cornerNow, k, racing) {
    if (!racing) { this.err = null; return 0; }
    const c = this.traits.consistency;
    if (!this.err) {
      if (this.errCool > 0) { this.errCool -= dt; return 0; }
      const press = Math.max(chaser ? 0.8 : 0, alongside ? 1 : 0, this.passSide !== 0 && !this.evading ? 0.7 : 0);
      const rate = (0.0012 + 0.007 * press) * (1.3 - c);            // per second
      if (this._rand() < rate * dt) {
        const r = this._rand();
        this.err = { type: r < 0.4 ? 'deep' : r < 0.7 ? 'apex' : 'exit', on: false, t: 0, side: 0 };
      }
      return 0;
    }
    const E = this.err;
    if (!E.on) {
      // wait for the place the mistake happens
      if ((E.type === 'deep' && brakingZone && this.brkOut > 0.1) || (E.type === 'apex' && cornerNow) || (E.type === 'exit' && cornerNow && !brakingZone)) {
        const kSide = Math.abs(k) > 0.002 ? k : this._nextCorner(this.car.s, 300).side;
        E.on = true; E.t = 0; E.side = kSide >= 0 ? -1 : 1;           // toward the outside of the corner
      } else return 0;
    }
    E.t += dt;
    const [dur, amp] = MISTAKE_CFG[E.type];
    if (E.t > dur) { this.err = null; this.errCool = 8 + 10 * c; return 0; }
    return E.side * amp * Math.sin(PI * E.t / dur);
  }
}

export { AIDriver };
