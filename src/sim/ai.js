// AI driver. Drives the same physics as the player, through car.input, in three stages:
//  - _look:  the cars around it: whom it has alongside (a lane is left for them), whom it follows, what stands in the
//            way, who is behind. Cars are read as a driver reads them, a reaction time late (show).
//  - _race:  what it wants to do about them: pass, go round, defend one move, let a car by that laps it.
//  - _drive: steers the path (the racing line, moved over by `offset`) and works the pedals.
// The first two run at 30 Hz, a third of the field at a time; the last on every call.
// Distances, braking and grip all come from the car (RacingLine.brakeDecel / cornerSpeed and the collision box), so
// the behaviour follows a retune of the car.

import { clamp, saturate, lerp, mulberry32 } from '../core/math.js';
import { G, aeroDownforce } from './params.js';
import { curv } from './line.js';

const PLAN_EVERY = 3;     // calls of update per plan
const REACT = 0.2;        // how late a driver reads the car ahead (s)
const REST = 2;           // a car slower than this (m/s) for longer than STANDS (s) stands: the others go round it
const STANDS = 0.8;
const CLEAR = 0.04;       // room (m) a driver wants beside a car for each m/s of speed past it, on top of side by side
// How briskly a driver moves over (m/s^2 across the road, at the most): back to the line, with the car loaded up or a
// car close behind, to pass, and round a car that stands in the way.
const EASY = 2, STEADY = 0.5, PASS = 8, DODGE = 12;
const FRAME = {}, CHORD = { d0: 0, hx: 0, hz: 0, lab: 0 };      // (scratch)
const length = (x, z) => Math.sqrt(x * x + z * z);              // (Math.hypot is many times slower)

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
      patience: t.patience ?? r(),                                                         // waits for a mistake vs lunges
      consistency: t.consistency ?? clamp(0.3 + 0.55 * this.skill + 0.3 * (r() - 0.5), 0, 1),  // how alike its laps are (_nextErrors)
      lateBrake: t.lateBrake ?? clamp(0.2 + 0.6 * this.aggression + 0.3 * (r() - 0.5), 0, 1),   // braking confidence when attacking
    };
    this.tGap = 0.25 + 0.25 * this.traits.patience;                 // following gap (bumper to bumper, s) when not attacking
    this.mode = 'race';            // 'race' | 'formation' | 'cooldown'
    this.pace = 1;                 // multiplier on the speed profile (cool-down lap)
    this.tyrePace = 1;             // and another, for tyres with less grip than any plan covers (setTyres)
    this.wetPace = 1;              // and the driver's own way with a wet track (race.js opts.drivers)
    this.low = 0;                  // how far the plans in use stand from the most grip of the race to the least (setPlan)
    // set by the race
    this.lane = Infinity;          // a place across the road to hold (m from the centreline); Infinity: none, the racing line
    this.limit = Infinity;         // a speed not to exceed (m/s)
    this.reaction = 0;             // seconds left before reacting to the green flag
    this.caution = 0;              // 0..1 extra margin in traffic (the opening corners)
    // what the others see of this car (show)
    this.off = this.drift = this.nose = 0; this.across = car.p.halfExtents[0]; this.seenV = this.seenA = this.soonV = this.restT = 0;
    // the path: from `offset` (m from the racing line, + left), moving over at offV m/s, to `want` within time offT
    this.offset = this.offV = this.want = 0; this.offT = 1; this._s0 = 0; this._v0 = 10;
    this._laneMin = -Infinity; this._laneMax = Infinity;      // the room cars alongside leave (m from the racing line)
    this._room = 0; this._sideGap = 0.45;            // the road left beside the car to be passed (_laneBy), and the room between two side by side (m)
    this._giveMin = this._giveMax = 0;               // and what this car leaves of the road on its right and left for one level with it (m)
    this.latCap = 1; this.spare = 0;                 // the lateral grip here (m/s^2), and what the corner leaves of it
    // the cars around it: the one to follow, the one in the way, the one behind (and the gaps to them, m), those alongside
    this.lead = this.block = this.chaser = this.left = this.right = null;
    this.leadGap = this.blockGap = this.chaserGap = Infinity;
    // the pass or the way round that is on (null: none): the car, the side (+1 left), whether the corner is shared
    this.pass = null; this.side = 0; this.round = false; this.committed = false; this.passT = 0; this.passCool = 0;
    this.edge = 0; this.edgeOf = null;               // how much quicker than the car ahead this car has been (m/s, smoothed)
    this.defending = 0; this.defended = false;       // the side covered, and the one move made before this corner
    this.fight = this.push = false;                  // spend the hybrid, brake late
    this.hunt = false;                               // in the tow on a straight, or pulling out of it: right up to the car ahead
    this.sharp = 1; this.lateBy = 0; this._corner = false;       // this corner's errors (_nextErrors)
    this.follow = Infinity;                          // the speed the traffic allows (m/s)
    this._capV = Infinity; this._capS = 0; this._capA = 0;       // the slowest place ahead off the plan: its speed, station and braking to it
    this.stuckT = 0; this.wantsRespawn = false;
    this.steerOut = 0; this.thrOut = 0; this.brkOut = 0;
    this._askew = this._yawV = 0;                    // how far the car points off its course, and how fast that grows (rad, rad/s)
    this._n = car.index; this._fresh = true;
  }

  // Call when the car has been re-placed (respawn) or control is handed over.
  syncToCar() {
    const car = this.car;
    this.offset = this.off = car.d - this.line.offsetAt(car.s); this.offV = this.want = this.drift = 0;
    this.pass = null; this.side = 0; this.passCool = 0; this.defending = 0; this.defended = false;
    this.edge = 0; this.edgeOf = null; this.sharp = 1; this.lateBy = 0;
    this.seenV = this.soonV = Math.max(0, car.forwardSpeed); this.seenA = 0; this.restT = 0;
    this.stuckT = 0; this.wantsRespawn = false; this._fresh = true; this._askew = this._yawV = 0;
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

  // What the other drivers go by of this car (the race asks it of every car before any plans): how it moves off the line,
  // half the room it takes there, more when it stands askew, where its nose is, and its speed and braking as read REACT late,
  // with what the braking has done to the speed since counted in.
  show(dt) {
    const c = this.car, F = c.fwd, f = this.track.frame(c.s, FRAME), hx = c.p.halfExtents[0], hz = c.p.halfExtents[2];
    const along = Math.min(1, Math.abs(F[0] * f.tx + F[2] * f.tz) / (length(F[0], F[2]) || 1));
    this.across = hx * along + hz * Math.sqrt(1 - along * along);
    this.nose = c.d + hz * (F[0] * f.lx + F[2] * f.lz);
    const k = Math.min(1, dt / REACT), off = c.d - this.line.offsetAt(c.s);
    if (dt > 0) this.drift += (clamp((off - this.off) / dt, -8, 8) - this.drift) * k;
    this.off = off;
    this.seenV += (Math.max(0, c.forwardSpeed) - this.seenV) * k;
    this.seenA += (c.accel[0] * F[0] + c.accel[1] * F[1] + c.accel[2] * F[2] - this.seenA) * k;
    this.soonV = Math.max(0, this.seenV + this.seenA * REACT);
    this.restT = c.speed < REST ? this.restT + dt : 0;
  }
  get stands() { return this.restT > STANDS; }

  // ---------------------------------------------------------------- the path
  // The offset at track distance sq: a cubic from where the car is moving over now to where it wants to be.
  _offsetAt(sq) {
    const u = (sq - this._s0) / (this._v0 * this.offT);
    if (u >= 1) return this.want;
    if (u <= 0) return this.offset;
    return this.offset + this.offV * this.offT * u * (1 - u) * (1 - u) + (this.want - this.offset) * u * u * (3 - 2 * u);
  }

  // Lateral target (m from the centreline) at track distance sq, inside the lane left by cars alongside and the road.
  // Cars side by side follow the road as the racing line does: a lane goes along with it. One held on the grid does not.
  _pathD(sq) {
    const { line, lane } = this, held = lane < Infinity, lineD = line.offsetAt(held ? this.car.s : sq);
    const d = lineD + clamp(held ? lane - lineD : this._offsetAt(sq), this._laneMin, this._laneMax);
    // (squeezed against the edge by a car alongside: the margin to the white line, and a wheel over, as well; less on a
    // narrow road, which has its rails close by)
    const right = line.minAt(sq), left = line.maxAt(sq), over = Math.min(0.7, 0.07 * (left - right));
    const min = right + (this._giveMin || (this._laneMax < Infinity ? -over : 0)), max = left - (this._giveMax || (this._laneMin > -Infinity ? -over : 0));
    return min > max ? (min + max) / 2 : clamp(d, min, max);
  }

  // Moves the start of the path to the car's station, then turns it toward `want`, at most `haste` m/s^2 across the road.
  _moveOver(want, haste, s, v) {
    const line = this.line, lineD = line.offsetAt(s);
    const u = saturate((s - this._s0) / (this._v0 * this.offT)), x = this.want - this.offset, w = this.offV * this.offT;
    // (an offset toward an edge that the racing line itself runs out to ends there)
    const at = clamp(u < 1 ? this.offset + w * u * (1 - u) * (1 - u) + x * u * u * (3 - 2 * u) : this.want, Math.min(0, line.minAt(s) - lineD), Math.max(0, line.maxAt(s) - lineD));
    const rate = (w * (1 - u) * (1 - 3 * u) + 6 * x * u * (1 - u)) / this.offT;
    this.offset = at; this.offV = rate; this.want = want;
    this._s0 = s; this._v0 = Math.max(v, 10);
    const T = Math.max(0.7, Math.sqrt(6 * Math.abs(want - at) / haste));
    this.offT = rate * (want - at) > 0 ? Math.min(T, Math.max(0.3, 3 * (want - at) / rate)) : T;       // (longer, and it would swing past)
  }

  // Signed curvature (1/m, + = left) of the path through three points h metres apart, the first at s0. CHORD: the first
  // point's lateral position and the way to the second.
  _curvature(s0, h) {
    const tr = this.track, fr = FRAME;
    tr.frame(s0, fr); const d0 = this._pathD(s0);
    const ax = fr.x + fr.lx * d0, az = fr.z + fr.lz * d0;
    tr.frame(s0 + h, fr); const d1 = this._pathD(s0 + h);
    const bx = fr.x + fr.lx * d1, bz = fr.z + fr.lz * d1;
    tr.frame(s0 + 2 * h, fr); const d2 = this._pathD(s0 + 2 * h);
    CHORD.lab = length(bx - ax, bz - az); CHORD.hx = (bx - ax) / CHORD.lab; CHORD.hz = (bz - az) / CHORD.lab; CHORD.d0 = d0;
    return curv(ax, az, bx, bz, fr.x + fr.lx * d2, fr.z + fr.lz * d2);
  }

  // The curvature this car's path will have at sq: the racing line's, tighter on the inside of it, and that of moving over.
  _bend(sq) {
    const k = this.line.curvatureAt(sq), side = this._pathD(sq) - this.line.offsetAt(sq), T = this.offT, u = (sq - this._s0) / (this._v0 * T);
    const over = u > 0 && u < 1 ? (this.offV * T * (6 * u - 4) + (this.want - this.offset) * (6 - 12 * u)) / (this._v0 * T) ** 2 : 0;
    return k / Math.max(0.3, 1 - k * side) + over;
  }

  // Side of the next real corner within `reach` metres (+1 left, -1 right, 0 none).
  _nextCorner(s, reach) {
    for (let x = 10; x <= reach; x += 10) {
      const k = this.line.curvatureAt(s + x);
      if (Math.abs(k) > 0.004) return Math.sign(k);
    }
    return 0;
  }

  // The usual speed of this driver at sq (m/s).
  _speed(sq) { return this.line.speedAt(sq, this.profile) * this.pace * this.tyrePace * this.wetPace; }

  // The way past car o on a side: the lane beside it, and beside any car at rest in the way there. _room: what is left
  // there to the edge of the road (m; negative: shut).
  _laneBy(o, side, cars) {
    let lane = 0, last = o;
    this._room = Infinity;
    for (let k = 0; k < 3 && last; k++) {
      const c = last; last = null;
      lane = c.d + side * this._keep(c);
      // (a car at rest: along it; one on its way: where the racing line takes it while this one goes by, up to the next
      // corner, which is shared with whoever is alongside there)
      const line = this.line, half = c.p.halfExtents[2] + this.car.p.halfExtents[2], v = Math.max(0, c.forwardSpeed), go = v > REST;
      const from = go ? v * clamp((this.track.deltaS(this.car.s, c.s) - half) / Math.max(1, Math.abs(this.car.forwardSpeed) - v), 0, 2.5) : -half;
      for (let q = 0; q <= 3; q++) {
        let sx = c.s + from + (go ? half + v : 2 * half) * q / 3;
        if (go && Math.abs(line.curvatureAt(sx)) > 0.005) { if (q) break; sx = c.s; }
        const d = go ? lane + line.offsetAt(sx) - line.offsetAt(c.s) : lane;
        this._room = Math.min(this._room, side > 0 ? line.maxAt(sx) - d : d - line.minAt(sx));
      }
      for (const e of cars) {
        if (e === this.car || e === c || e.ghost > 0 || !e.ai.stands) continue;
        const ds = this.track.deltaS(c.s, e.s);
        if (ds > -2 * half && ds < 2 * half + (go ? from + v : 0) && side * (e.d - c.d) > 0 && Math.abs(e.d - lane) < this._keep(e)) last = e;
      }
    }
    return lane;
  }
  // The way along the road to car o (m, + = ahead), at the place across it where the two are: on the inside of a hairpin
  // it is a third of the centreline's.
  _ahead(o) {
    const { track: tr, car } = this, ds = tr.deltaS(car.s, o.s);
    if (Math.abs(ds) > 40) return ds;
    let k = 0;
    for (let q = 0; q <= 2; q++) k += tr.curv[Math.floor(tr.wrapS(car.s + ds * q / 2) / tr.ds) % tr.n] / 3;
    return ds * clamp(1 - k * 0.5 * (car.d + o.d), 0.2, 2);
  }
  // Distance across the road between the middles of this car and one beside it.
  _keep(o) { return this.car.p.halfExtents[0] + o.ai.across + this._sideGap; }

  // ---------------------------------------------------------------- the cars around
  _look(dt, cars) {
    const { car, line } = this, p = car.p, s = car.s, lineD = line.offsetAt(s), d = this.off, av = Math.abs(car.forwardSpeed);
    const hx = p.halfExtents[0], hz = p.halfExtents[2], dirty = car.dirtyAir;
    this.latCap = Math.max(1, line.latAccelAt(av, s, 1 - dirty) * (this.gripK / this._grip0));   // (on its own tyres: setTyres)
    const use = Math.min(0.95, Math.abs(av * car.angVel[1]) / this.latCap), straight = Math.sqrt(1 - use * use);
    this.spare = this.latCap * (1 - use);
    this._sideGap = 0.45 + 0.005 * av + 0.35 * this.caution;            // room between two cars side by side (m)
    const here = this._speed(s + av * 0.12), stop = av * av / (2 * line.brakeDecel(av * 0.7, s, 0.92 * this.brakeK, 1 - dirty));
    const curve = Math.abs(line.curvatureAt(s)), noseD = this.nose - line.offsetAt(s + hz);
    const turnIn = Math.abs(line.curvatureAt(s + clamp(av * 0.6, 12, 70))) > 0.005 && curve < 0.004;
    const reach = clamp(14 + av * 1.1 + stop, 25, 260);
    let curbL = 0, curbR = 0;
    let laneMin = -Infinity, laneMax = Infinity, cap = Infinity, giveMin = 0, giveMax = 0;
    this.lead = this.block = this.chaser = this.left = this.right = null; this.leadGap = this.blockGap = this.chaserGap = Infinity;
    for (const o of cars) {
      const ds = this._ahead(o);
      if (o === car || o.ghost > 0 || ds > reach || ds < -90) continue;
      const oa = o.ai, v = Math.max(0, o.forwardSpeed), rest = oa.stands, closing = av - v;
      // Compare both cars in this driver's line, including where different classes converge.
      const same = oa.line === line, oOff = same ? oa.off : o.d - line.offsetAt(o.s), dd = oOff - d;
      const long = hz + o.p.halfExtents[2], wide = (rest ? hx : this.across) + oa.across, gap = Math.abs(ds) - long;
      // (just put back on the road and not solid yet: a car at a crawl that this car reaches before it is solid is driven through)
      if (car.ghost > 0 && v < 6 && gap < Math.max(closing, 5) * car.ghost) continue;
      // A stopped car beyond the line takes away the verge that two rivals might use, even in a bend.
      // Treat a partial obstruction on a wide exit the same way if nobody can fit on its outside. On a
      // narrow road or with a choice of sides, leave the decision to _goRound and the normal braking plan.
      const bend = rest && Math.abs(line.curvatureAt(o.s)) > 0.005;
      if (rest) {
        const l = line.maxAt(o.s), r = line.minAt(o.s), left = o.d > (l + r) * 0.5;
        const outside = left ? o.d - l : r - o.d, clear = outside > oa.across + 0.5;
        if (clear || (bend && outside > -wide - 0.45 && l - r + outside > 5 * wide)) {
          if (ds > -1.4 * long && gap < 24 + 1.3 * av) {
            const inset = Math.max(0.05, wide - outside + (clear ? 0.95 : 2.6));
            if (left) curbL = Math.max(curbL, inset); else curbR = Math.max(curbR, inset);
          }
          if (clear || ds <= 0) continue;
          // Slow on approach while aiming at it, and keep the stop available if still in its way up close.
          const room = (left ? 1 : -1) * (o.d - this.nose) - wide;
          if (gap > 0 && room < 4 && gap < 15 + av) cap = Math.min(cap, Math.sqrt(200 + 13 * gap));
          if (room > 0.25 || gap > 11) continue;
        }
      }
      const mine = this.pass === o;
      // alongside, or about to be at the closing speed: its lane is its own
      const beside = Math.abs(dd) > 0.62 * wide && gap < 1.3 + 0.7 * Math.max(0, ds > 0 ? closing : -closing);
      if (beside) {
        const left = mine && rest ? this.side < 0 : dd > 0, sgn = left ? 1 : -1, keep = wide + this._sideGap;
        // where it will be in a moment if it is coming this way; but a car run wide still gets its lane on the road back
        let od = oOff - sgn * Math.min(1, 0.3 * Math.max(0, sgn * (this.drift - oa.drift)));
        if (!rest) od = left ? Math.min(od, line.maxAt(o.s) - line.offsetAt(o.s)) : Math.max(od, line.minAt(o.s) - line.offsetAt(o.s));
        if (left && od - keep < laneMax) { laneMax = od - keep; this.left = o; }
        if (!left && od + keep > laneMin) { laneMin = od + keep; this.right = o; }
        // level with it: the corner is shared, and each leaves the other a lane there for as long as they overlap
        if (!rest && Math.abs(ds) < ((left ? this._giveMax : this._giveMin) > 0 ? 0.95 : 0.55) * long) { if (left) giveMax = keep; else giveMin = keep; }
        // less than its front axle at the other car's mirrors as the corner comes, and no corner of its own: back out
        if (!(mine && this.committed) && !rest && turnIn && ds > long * 0.55 && gap < 0.8) cap = Math.min(cap, v - 1.5);
      }
      if (ds <= (beside ? long * 0.9 : 0)) {
        if (ds < 0 && !beside && gap < this.chaserGap) { this.chaser = o; this.chaserGap = gap; }
        continue;
      }
      // Where this car will be across the road when it gets there: on its path, or as far off it as it is now, less what
      // it can still move over in that time (at a crawl, on the steering lock). And how far clear of the other that is,
      // where it stands now and where it is heading (one off the road: no further onto it than it is)
      const room = Math.max(0, gap), t = room / Math.max(closing, 1), soon = Math.min(t, 1.2), sm = o.s + v * soon, on = line.offsetAt(sm);
      const onPath = this._pathD(sm) - on;
      // Across a hairpin the line can move a metre from the centre to the front bumper.
      const stray = bend || curve > 0.005 ? noseD - 0.5 * (d + onPath) : this.nose - lineD - onPath;
      const at = onPath + Math.sign(stray) * Math.max(0, Math.abs(stray) - Math.min(5 * t, 0.125 * this.latCap * t * t, (av * t) ** 2 / 30));
      const path = same ? oOff : oa.off + oa.line.offsetAt(sm) - on;
      const then = clamp(path + oa.drift * soon, Math.min(oOff, line.minAt(sm) - 0.5 - on), Math.max(oOff, line.maxAt(sm) + 0.5 - on));
      // Signed distance to the whole interval swept by the other car. Two clear ends can still straddle our path.
      const clear = Math.max(Math.min(oOff, then) - at, at - Math.max(oOff, then)) - wide - 0.3;
      if (clear > CLEAR * Math.max(0, closing)) continue;
      if (clear > 0 && mine) { cap = Math.min(cap, v + clear / CLEAR); continue; }      // (past it no faster than that room allows)
      if (gap < this.leadGap) { this.lead = o; this.leadGap = gap; }
      // Gipps' following speed (1981): what still lets this car stop behind it if it goes on braking as it is seen to, a
      // time tau later. A car at its usual pace into a braking zone stops braking where its corner is, not at a standstill.
      const vo = oa.soonV, usual = Math.min(here, this._speed(o.s)), standing = saturate(1.5 - vo);
      let vEnd = 0;
      if (vo > 0.85 * this._speed(o.s)) { vEnd = vo; for (let x = 0; x <= 150; x += 30) vEnd = Math.min(vEnd, 0.8 * this._speed(o.s + x)); }
      // (closer behind one that is pulling away: off the grid and out of a corner nobody lifts to open the gap)
      const tau = this.hunt ? 0 : mine || (this.edgeOf === o && this.edge > 1) ? 0.08 : this.tGap * (1 - 0.6 * saturate(oa.seenA / 5));
      const b = line.brakeDecel(Math.max(av * 0.65, (av + vo) / 2), s, 0.92 * this.brakeK, 1 - dirty) * straight;
      const bo = b * Math.max(1, -oa.seenA / line.brakeDecel(vo, o.s, 0.92 * this.brakeK, 1));     // (braking harder than this car can at that speed)
      // (behind one at rest: the room to steer out from a standstill and go round it)
      const g = gap - (0.8 + 3 * this.caution) * clamp(av / 15, 0.3, 1) - (vo < 3 ? 2.5 + 4 * standing : 0) + 1.5 * Math.min(0, o.forwardSpeed);
      const vv = 2 * b * Math.max(0, g) + 2 * vEnd * Math.max(0, av - vo) + vEnd * vEnd + (vo * vo - vEnd * vEnd) * b / bo;
      // (a gap that is safe but shorter than this driver likes is opened by a lift, not on the brakes)
      let vf = Math.max(Math.sqrt((b * tau) ** 2 + vv) - b * tau, Math.min(av - 0.3, Math.sqrt(vv) - Math.max(1.5, 0.35 * closing))) + 0.6 * Math.min(0, g);
      // (steering round a car at rest: creep, so that the wheels can take this car out of line)
      if (mine && rest && gap > 1.5 && Math.abs(oOff - this.want) > wide + 0.1) vf = Math.max(vf, Math.min(4, Math.sqrt(4 * (gap - 1.2))));
      cap = Math.min(cap, vf);
      // (in the way: at rest, or far too slow and not itself on its way round something: that one is followed through)
      if ((rest || (vo < (0.6 - 0.25 * this.caution) * usual && closing > 5 && !(oa.pass && oa.round))) && gap < this.blockGap) { this.block = o; this.blockGap = gap; }
    }
    // overlapped, with no room left between that car and the edge of the road somewhere ahead: the one behind drops in
    if (this.left || this.right) for (let q = 0; q <= 3; q++) {
      const sq = s + clamp(av * 1.4, 20, 120) * q / 3, on = line.offsetAt(sq), max = line.maxAt(sq) - on, min = line.minAt(sq) - on;
      if (Math.min(laneMax, max + 0.3) >= Math.max(laneMin, min - 0.3)) continue;
      const o = this.right && (!this.left || laneMin - min > max - laneMax) ? this.right : this.left, ds = this._ahead(o);
      if (o.ai.stands) break;                                   // (its room was judged on choosing the way round it: _laneBy)
      // (side by side at a standstill, the car further down the grid)
      const long = hz + o.p.halfExtents[2];
      if (av < REST && o.speed < REST) { if (ds > 0.1 || (ds > -0.1 && o.index < car.index)) cap = 0; }
      else if (ds > 0 && !(o === this.right ? giveMin : giveMax)) {
        // On the inside, matching the other car's speed still runs into its rear quarter.
        // Match progress along the bend first (the shorter arc), then open the gap.
        const speed = Math.max(0, o.forwardSpeed);
        const shorten = speed * clamp(line.curvatureAt(sq) * (car.d - o.d), 0, 0.28);
        cap = Math.min(cap, speed - shorten - clamp((long + 1 - ds) / Math.max(0.3, (sq - s) / Math.max(av, 5)), 1, 8));
      }
      break;
    }
    this._giveMin = Math.max(giveMin, curbR); this._giveMax = Math.max(giveMax, curbL);
    // (a lane that closes on this car moves it over, it does not throw it across)
    this._laneMin = Math.min(laneMin, d + 0.5); this._laneMax = Math.max(laneMax, d - 0.5);
    this.follow = Math.max(0, cap);
  }

  // ---------------------------------------------------------------- racecraft
  _race(dt, cars) {
    const { car, line, traits: T } = this, s = car.s, av = Math.abs(car.forwardSpeed);
    const here = this._speed(s + av * 0.12), hz = car.p.halfExtents[2];
    const corner = Math.abs(line.curvatureAt(s)) > 0.004, turnIn = Math.abs(line.curvatureAt(s + clamp(av * 0.25, 5, 25))) > 0.005;
    const braking = this._speed(s + clamp(av * 0.9, 15, 120)) < av - 4, brakeSoon = this._speed(s + clamp(av * 1.7, 30, 250)) < av - 4;
    const { lead, leadGap: gap, block, chaser } = this;
    if (this._corner && !corner) this._nextErrors(chaser !== null && this.chaserGap < 0.6 * av);
    this._corner = corner;

    // how much quicker than the car ahead (judged where the plan is honest: on the brakes and in the corners; nothing to
    // be had from one that is itself held up)
    const held = lead !== null && lead.ai.lead !== null && lead.ai.leadGap < 0.5 * av;
    if (lead !== this.edgeOf) { this.edgeOf = lead; this.edge = 0; }
    if (lead && (corner || braking)) this.edge += ((held ? 0 : clamp(this._speed(lead.s) - lead.forwardSpeed, -6, 12)) - this.edge) * Math.min(1, dt / 2.5);

    // is the pass that is on still on?
    const pull = 4 + av * 0.3 + Math.max(av, here) * 2.2;            // the distance to pull out at for a car in the way (m)
    this.passCool -= dt; this.passT += dt;
    if (this.pass) {
      const o = this.pass, ds = this._ahead(o), long = hz + o.p.halfExtents[2], overlap = ds < long * 0.55;
      if (o.ghost > 0 || ds < -long - 2.5 || ds > long + (this.round ? 10 + pull : 10 + av * 0.3)) this._endPass(0.3);     // done, or it got away
      else if (this.round) {
        if (block && block !== o && this.blockGap < pull && this.blockGap < ds) this._endPass(0);               // another one in the way first
        else if (!o.ai.stands && this.passT > 2.5 && block !== o && ds > long) this._endPass(0.5);          // no longer in the way
      } else if (block && this.blockGap < pull) this._endPass(0);
      else if (this.committed) { if (ds > long * 0.95) this._endPass(1); }                                    // lost the overlap: tuck in
      else if (turnIn && !overlap) this._endPass(0.8 + 1.5 * T.patience);                                     // not alongside at the turn-in
      else if (turnIn) this.committed = true;                                                           // the corner is shared
      else if (this.passT > 14) this._endPass(2);
    }
    // a new one: round a car in the way whenever there is one, past a quicker car's lead when the tow has brought this
    // car up to it or it can be out-braked
    if (block && this.blockGap < pull && (!this.pass || this.pass === block && this.round)) this._goRound(block, cars);
    this.hunt = this.pass !== null && !this.round;
    if (!this.pass && lead && this.passCool <= 0) {
      const rise = av - lead.forwardSpeed, slow = this.edge > 3;
      const quicker = slow || rise > 0.3 + 0.8 * T.patience || this.edge > 0.4 + T.patience * (1.2 - 0.8 * this.aggression);
      const near = gap < 2 + Math.max(0, rise) * 2.5 || (brakeSoon && gap < 2.5 + av * (0.04 + 0.01 * clamp(this.edge, 0, 8)));
      this.hunt = quicker;
      if (quicker && near) this._startPass(lead, corner, brakeSoon ? this._nextCorner(s, clamp(av * 4, 120, 450)) : 0, slow, cars);
    }

    this.hunt = this.hunt && !corner && !turnIn && !(this.pass ? braking : brakeSoon);
    let want = 0, haste = EASY;
    this.fight = this.push = false;
    if (this.pass) {
      const o = this.pass, ds = this._ahead(o), long = hz + o.p.halfExtents[2], at = ds > 0 ? o.s : s, lineO = line.offsetAt(at);
      const lane = this._laneBy(o, this.side, cars) + this.side * CLEAR * Math.max(0, av - o.forwardSpeed);
      if (!this.committed && ds > long * 0.6 && this._room < -0.5) this._endPass(this.round ? 0.3 : 1);       // the door is shut
      else {
        // (beside it, or on this car's own line if that already leaves the room)
        want = clamp(this.side > 0 ? Math.max(lane, lineO) : Math.min(lane, lineO), line.minAt(at), line.maxAt(at)) - lineO;
        haste = this.round ? DODGE : PASS;
        this.fight = !this.round;
        this.push = this.fight && ds > -long && ds < long + av * 0.35;            // out-brake it: later than usual, with this driver's confidence
      }
    } else if (chaser && !lead && !this._lapping(chaser)) {
      // defend: one move toward the inside of the next corner before the braking zone, only against a car that is not
      // much faster, never under braking, never once it is alongside (FIA International Sporting Code, app. L ch. IV)
      const t = this.chaserGap / Math.max(av, 10), closing = chaser.forwardSpeed - av;
      this.fight = t < 0.6;
      if (!this.defended && !corner && !braking && t < 0.5 && closing > 0 && closing < 4 && Math.abs(chaser.d - car.d) < 2 * this.across) {
        this.defending = this._nextCorner(s, clamp(av * 2.5, 60, 350)); this.defended = this.defending !== 0;
      }
    }
    if (corner) { this.defending = 0; this.defended = false; }                    // back to the line; the next corner is another
    if (!this.pass) {
      want = this.defending * 1.8 * (0.5 + 0.5 * this.aggression);
      // (no moving about with a car close behind on the brakes, or a much faster one arriving)
      if (chaser && ((braking && this.chaserGap < 0.25 * av) || (chaser.forwardSpeed - av > 4 && this.chaserGap < 2.4 * (chaser.forwardSpeed - av)))) haste = STEADY;
    }
    // what the cars alongside leave of it, and the road for the next moment: an offset toward an edge that the racing
    // line itself runs out to is given up early, not in a kink at the white line
    let hi = this._laneMax, lo = this._laneMin;
    if (want > hi || want < lo) haste = Math.max(haste, PASS);
    const at = this._offsetAt(s);
    if (!this.round || !this.pass) for (let t = 0; t <= 1.6; t += 0.4) {
      const sx = s + t * Math.max(av, 20), lx = line.offsetAt(sx), more = 0.8 * t * t - 0.2;
      hi = Math.min(hi, Math.max(0, line.maxAt(sx) - lx + more)); lo = Math.max(lo, Math.min(0, line.minAt(sx) - lx - more));
    }
    if (at > hi + 0.3 || at < lo - 0.3) haste = Math.max(haste, PASS);
    this._moveOver(lo > hi ? (lo + hi) / 2 : clamp(want, lo, hi), Math.min(haste, Math.max(STEADY, this.spare)), s, av);
  }

  // Round a car in the way, on the side with room and the shorter way across, sticking to the side once chosen. (One
  // that a moving car shuts for now is worth a wait; one shut by a car at rest is not.)
  _goRound(o, cars) {
    const { car, line } = this, at = car.d - line.offsetAt(car.s) + line.offsetAt(o.s);
    let best = -Infinity, side = 0;
    for (const k of [1, -1]) {
      const lane = this._laneBy(o, k, cars), by = k > 0 ? this.left : this.right, shut = by && by !== o && k * ((k > 0 ? this._laneMax : this._laneMin) + line.offsetAt(o.s) - lane) < -0.2;
      if (this._room < -0.2 || (shut && by.ai.stands)) continue;
      // (what it would have to cut across: a car needs its length and more to steer over by a lane)
      const over = Math.abs(at - lane), cut = Math.max(0, over - this.blockGap ** 2 / 30);
      const score = 4 * Math.min(this._room, 0.5 + CLEAR * Math.abs(car.forwardSpeed)) - over - 3 * cut + (this.pass === o && this.side === k ? 2 : 0) - (shut ? 4 : 0);
      if (score > best) { best = score; side = k; }
    }
    if (side && (this.pass !== o || this.side !== side)) this._begin(o, side, true);
  }

  _startPass(o, corner, inside, slow, cars) {
    const free = (k) => (k > 0 ? this._laneMax === Infinity : this._laneMin === -Infinity) && (this._laneBy(o, k, cars), this._room) >= 0;
    const wide = o.d - this.line.offsetAt(o.s);
    let side = 0;
    if (corner) { if (Math.abs(wide) > 1.2 && free(-Math.sign(wide))) side = -Math.sign(wide); }       // it runs wide: cut back underneath
    else if (inside) side = free(inside) ? inside : (this.aggression > 0.35 || slow) && free(-inside) ? -inside : 0;     // out-brake it, else round the outside
    else {
      const l = free(1) ? this._room : -1, r = free(-1) ? this._room : -1;                             // out of the tow, where there is more road
      side = Math.max(l, r) < 0 ? 0 : l > r ? 1 : -1;
    }
    if (side) this._begin(o, side, false);
  }

  _begin(o, side, round) { this.pass = o; this.side = side; this.round = round; this.committed = false; this.passT = 0; }

  _endPass(cool) { this.pass = null; this.passCool = cool; }

  // A car behind on the road and ahead in the race: blue flags.
  _lapping(o) { return o.raceDist - this.car.raceDist > this.track.length * 0.5; }

  // No two corners are driven alike. Real drivers' laps vary by 0.5 to 0.9 % (Heilmeier et al., Appl. Sci. 2020, 10,
  // 4229), out of a little speed left in most corners and a braking point a few metres out. Now and then, more often
  // with a car on their tail, one brakes far too late and runs wide.
  _nextErrors(pressed) {
    const r = this._rand, loose = 1.3 - this.traits.consistency;
    this.sharp = 1 - 0.02 * loose * Math.abs(r() + r() + r() - 1.5);                                  // (a standard deviation of 0.5)
    this.lateBy = r() < 0.006 * loose * (pressed ? 2.5 : 1) ? 0.12 : 0.03 * loose * (r() + r() + r() - 1.5);
  }

  // ---------------------------------------------------------------- the speed ahead
  // The plan's speeds are for its own line in clean air. With this car off it, squeezed by a neighbour or in the dirty
  // air of a car ahead: the slowest place ahead for the path it will drive with the downforce it has.
  _scan() {
    const { car, line } = this, s = car.s, av = Math.abs(car.forwardSpeed), dirty = car.dirtyAir;
    this._capV = Infinity;
    const off = this.lane < Infinity || Math.abs(this.offset) > 0.4 || Math.abs(this.want) > 0.4 || this._laneMin > -Infinity || this._laneMax < Infinity;
    if (!off && dirty < 0.02) return;
    const plan = this.push ? this.late : this.profile, pace = this.pace * this.tyrePace * this.wetPace, less = 0.14 + 0.1 * this.caution;
    const h = clamp(av * 0.25, 6, 18), horizon = clamp(av * av / (1.2 * line.brakeDecel(av, s, 0.6 * this.brakeK)) * 1.4 + 15, 40, 300);
    let least = Infinity;
    for (let q = 0; q <= 8; q++) {
      const x = horizon * (q / 8) ** 2, sq = s + x, planned = line.speedAt(sq, plan) * pace;
      let v = planned;
      if (off) {
        // (the further from the line's own curve, the less of the grip a driver trusts)
        const k = x < 1.2 * av ? this._curvature(sq - h, h) : this._bend(sq), tighter = Math.abs(k) - Math.abs(line.curvatureAt(sq));
        const grip = this.gripK * (1 - less * saturate(tighter / (0.15 * Math.abs(k) + 1e-6)));
        if (tighter > 0 && !line.holds(v, k, sq, grip)) v = line.cornerSpeed(k, sq, grip);
      }
      if (dirty > 0.02 && Math.abs(line.curvatureAt(sq)) > 0.002) { const df = aeroDownforce(car.p, v) / car.p.mass; v *= Math.sqrt((G + df * (1 - dirty)) / (G + df)); }
      if (v >= planned) continue;
      const a = line.brakeDecel(v, sq, 0.78 * this.brakeK, 1 - dirty), allow = Math.sqrt(v * v + 2 * a * x);
      if (allow < least) { least = allow; this._capV = v; this._capS = sq; this._capA = a; }
    }
  }

  // ---------------------------------------------------------------- driving
  // dt: seconds since the previous update; cars: every car in the race.
  update(dt, cars) {
    if (this.reaction > 0) this.reaction -= dt;
    if (this._fresh || ++this._n % PLAN_EVERY === 0) {
      const step = this._fresh ? 0 : dt * PLAN_EVERY;
      this._fresh = false;
      this._look(step, cars);
      if (this.block?.ai.stands && this.mode === 'race') this.lane = Infinity;                         // (off the grid: a car that has not got away)
      if (this.lane === Infinity && this.mode === 'race') this._race(step, cars);
      else { this.pass = null; if (this.lane === Infinity) this._moveOver(0, EASY, this.car.s, Math.abs(this.car.forwardSpeed)); }
      this._scan();
    }
    this._drive(dt);
  }

  _drive(dt) {
    const { car, line } = this, p = car.p, inp = car.input, s = car.s, d = car.d, v = car.forwardSpeed, av = Math.abs(v);
    // ---- the speed
    const lift = this.lateBy, free = line.speedAt(s + av * (0.12 - lift), this.push ? this.late : this.profile) * this.pace * this.tyrePace * this.wetPace * this.sharp;
    const ahead = Math.sqrt(this._capV * this._capV + 2 * this._capA * Math.max(0, this._capS - s));
    let vt = Math.min(free, ahead);
    if (this.reaction > 0) vt = Math.min(vt, av);
    vt = Math.min(vt, this.limit);
    const traffic = this.follow < vt;
    if (traffic) vt = this.follow;
    // (on the grass: no harder than the grip there allows, but rolling, to steer back)
    if (car.offTrack >= 3) vt = Math.min(vt, Math.max(free * 0.45, Math.min(av, free * 0.8)));

    // ---- steering: the path's curvature ahead, and what brings the car back onto it, gentler the faster it goes, for
    // the same steering turns the car's course faster (a constant gain had it swing at 4 to 6 Hz above 40 m/s)
    const La = clamp(4 + av * 0.18, 6, 24), sample = 0.8, k = this._curvature(s + sample, La);
    const F = car.fwd, fl = length(F[0], F[2]) || 1, fx = F[0] / fl, fz = F[2] / fl;
    const psi = Math.atan2(fx * CHORD.hz - fz * CHORD.hx, fx * CHORD.hx + fz * CHORD.hz) + k * CHORD.lab * 0.5;   // + = nose left of the path
    // the car yawing past its course, as it will be a tenth of a second on, for a slide caught late is a spin: opposite lock
    const askew = av > 10 ? Math.abs(Math.atan2(car.lateralSpeed, av)) : 0;
    this._yawV += (clamp((askew - this._askew) / dt, -2, 2) - this._yawV) * 0.3; this._askew = askew;
    const slide = askew + 0.1 * Math.max(0, this._yawV);
    // (and firmer again the more of the grip the path asks for: near their limit the tyres answer less)
    const load = Math.abs(k) * av * av / this.latCap;
    // Anticipate the loss of support coming out of a steep bank. Near the lateral limit a small
    // lift as the trajectory opens up is more effective than asking the loaded front for more lock.
    const bank = Math.abs(line.slope[line.index(s + 0.4 * av)]);
    if (bank > 0.09) vt = Math.min(vt, free * (1 - 0.085 * saturate((bank - 0.09) / 0.115)));
    const cross = d - CHORD.d0, drift = v * (psi + k * sample) - car.lateralSpeed;
    const wide = -Math.sign(k) * (cross + 0.12 * drift);
    vt = Math.min(vt, free - 2 * saturate(wide - 0.15) * saturate((load - 0.65) * 4));
    const gain = lerp(Math.min(1, 22 / av), 1, Math.max(saturate((slide - 0.05) / 0.05), 0.7 * saturate((load - 0.4) / 0.5))), most = clamp(0.3 + (10 - av) * 0.035, 0.3, 0.6);                 // (wider at a crawl: round a stopped car)
    // (on its path the nose points out of the corner by half the wheelbase and into it by the rear tyres' slip, the more the harder they work)
    const nose = psi + k * (0.5 * p.wheelbase - 0.04 * av * av / this.latCap);
    const lock = Math.atan(p.wheelbase * k) - gain * 1.15 * nose - clamp(Math.atan(2.15 * gain * cross / (av + 4)), -most, most)
      - 0.08 * gain * gain * (car.angVel[1] - av * k);
    const turn = (clamp((v < -0.5 ? lock : -lock) / p.steerLock, -1, 1) - this.steerOut) * Math.min(1, dt / 0.045);
    this.steerOut += clamp(turn, -4 * dt, 4 * dt);                    // (hands: lock to lock in half a second)

    // ---- pedals
    const err = vt - av, use = Math.max(Math.abs(av * car.angVel[1]) / this.latCap, 1.1 * load), steer = Math.abs(this.steerOut);
    let thr = 0, brk = 0;
    if (err < -0.35) {
      brk = clamp(-err * (traffic ? 0.5 : 0.34), 0, 1);
      // near full lock the front tyres have nothing left to give: braking there only unloads the rear and turns the car
      // round, so the speed comes off with a lift and a dab (a little more for a car ahead; at a crawl it does no harm)
      brk = Math.min(brk, traffic ? 0.3 + 0.7 * saturate(Math.max((0.8 - steer) / 0.4, (12 - av) / 4)) : steer > 0.8 ? 0.04 : 1, traffic ? Math.max(0.5, 1 - (use - 0.75) * 1.6) : 1);
    } else if (vt < 1) brk = 0.5;                     // told to stop: hold it, do not creep
    else {
      // friction circle: ease the throttle while the tyres are busy cornering
      thr = Math.min(clamp(0.4 + err * 0.5, 0, 1), clamp(1 - (use - 0.5) * (1.7 - 0.5 * this.skill), 0.22, 1), car.offTrack >= 2 ? 0.6 : 1);
      // (a lift on the straight for a car about to lap this one)
      if (this.chaser && this._lapping(this.chaser) && use < 0.3 && this.chaserGap < av) thr = Math.min(thr, 0.6);
    }
    // in a slide (a nudge, a kerb, a hard stop mid-corner) come off the pedals until the rear is back in line
    if (slide > 0.07) { const ease = clamp(1 - (slide - 0.07) * 10, 0.1, 1); brk = Math.min(brk, ease); thr = Math.min(thr, ease); }
    this.thrOut += clamp(thr - this.thrOut, -dt * 12, dt * 7);
    this.brkOut += clamp(brk - this.brkOut, -dt * 14, dt * 16);
    inp.steer = this.steerOut; inp.throttle = this.thrOut; inp.brake = this.brkOut; inp.handbrake = 0;
    inp.boost = this._boost(av);

    // ---- stuck: facing something, or behind a car that does not move and that there is no way round (longer)
    const held = traffic && this.lead && this.lead.ai.stands;
    this.stuckT = av < 1.2 && this.limit > 4 && (free > 4) ? this.stuckT + dt * (held ? 0.45 : 1) : Math.max(0, this.stuckT - dt * 2);
    if (this.stuckT > 2.6) this.wantsRespawn = true;
  }

  // The hybrid by hand (LMH: the boost button, F1: Overtake) in a fight, and closing up in the tow of a car it can pass
  // before the next braking zone, at full throttle with room to use it. In clear air the automatic map (Car._autoDeploy)
  // deploys instead, and trailing a car at half a second for a whole lap on full deployment would only empty the store.
  _boost(av) {
    const { car, lead } = this;
    const reserve = car.p.deploy?.reserve ?? 0.1;                  // keep the last of the store for the next braking zone
    if (this.mode !== 'race' || car.p.boostPower <= 0 || car.boostEnergy <= reserve || car.gear <= 0 || car.throttle < 0.95 || car.brake > 0.03 || car.tcF < 0.8 || car.airborne) return false;
    const closing = lead !== null && this.edge > 0.4 && this.leadGap < av * 0.45 + 3;
    if (!closing && !(this.fight && (car.p.carClass !== 'f1' || lead !== null))) return false;
    return this.line.speedAt(car.s + clamp(av * 1.25, 30, 200)) >= av - 3;
  }
}

export { AIDriver };
