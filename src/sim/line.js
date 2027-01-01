// Racing line and speed profiles.
// The line is a lateral offset d(s) from the centreline found by curvature equalisation (after
// R. Coulom's K1999): coarse-to-fine passes that pull each point toward the average curvature of its
// neighbours inside the usable track width. Speed profiles come from the car's real grip, aero,
// power and brakes with a forward (traction) and backward (braking) pass.
import { clamp, lerp, saturate, mod, boxSmooth } from '../core/math.js';
import { finish } from '../core/pieces.js';
import { G, AIR_DENSITY, RAD_TO_RPM, driveForceAt, motorForceAt, aeroDownforce, aeroDrag, brakePressureAt, brakePedalDemand, gearForSpeed } from './params.js';
import { makeTire, SURFACE, tireMu, driveRatio, MOTOR_GRIP } from './tire.js';

const STEPS = [64, 32, 16, 8, 4, 2, 1];
const PIECE = 256;               // samples worked out at a stretch (core/pieces.js)
const WHOLE_SLIDE = 0.12;        // the slip at which a slick slides over its whole patch
const RUBBERED = 550;            // J/m of a car's sliding on the line that fill the stone to 63 % over the season

function curv(x0, z0, x1, z1, x2, z2) {
  const ax = x1 - x0, az = z1 - z0, bx = x2 - x1, bz = z2 - z1, ex = x2 - x0, ez = z2 - z0;
  const den = Math.sqrt((ax * ax + az * az) * (bx * bx + bz * bz) * (ex * ex + ez * ez));
  return den > 1e-12 ? -2 * (ax * bz - az * bx) / den : 0;      // + = left (world Z points south)
}

// track -> the shapes of its lines by the car's width and wheelbase, for the next race there. (Nothing writes to them.)
const shapes = new WeakMap();
const dist = (x, z) => Math.sqrt(x * x + z * z);        // (Math.hypot is many times slower)
// What an axle's two tyres hold, each at the load `half` with `transfer` moved from the inside to the outside.
const axleGrip = (tire, half, transfer) => (half - transfer) * tireMu(tire, half - transfer) + (half + transfer) * tireMu(tire, half + transfer);

class RacingLine {
  constructor(track, p, wet = 1) {
    this.track = track;
    this.p = p;
    // Axle roll stiffness from the wheel rates and anti-roll coupling, in Nm/rad.
    const rollF = (p.springF / 2 + p.arbF) * p.trackF ** 2;
    const rollR = (p.springR / 2 + p.arbR) * p.trackR ** 2;
    this.frontRollShare = rollF / (rollF + rollR);
    this.speedRange = p.limiterRpm / RAD_TO_RPM * p.wheelRadiusR / p.ratios.at(-1);
    this.length = track.length;
    this.m = Math.max(64, Math.round(this.length / 64) * 64);
    this.ds = this.length / this.m;
    this.tire = makeTire(p.tire, wet);
    this._vc = new Map();                        // corner speeds by grip and the tyres' share (profiling)
  }
  // Its shape and its speeds: a job (core/pieces.js), to be done before anything is asked of the line.
  *building() {
    const { track, p } = this, key = p.width + ':' + p.wheelbase;
    if (!shapes.get(track)?.has(key)) {
      const shape = yield* this._shape();
      shapes.set(track, (shapes.get(track) ?? new Map()).set(key, shape));
    }
    Object.assign(this, shapes.get(track).get(key));
    this.v = yield* this.profiling();            // reference profile (full skill)
    this.run = this._runLengths(this.v);         // m to the next braking point (Car._autoDeploy)
  }

  // The line at each sample: its offset d and limits dMin, dMax from the centreline, the length dl to the next, its
  // curvature k, grade and slope across, and vertical curvature vcurv.
  *_shape() {
    const { track, p, m: M, ds } = this;
    // margin: m from the white line to the car's side; kerbUse: m of kerb the car may take; bareRoom: m more kept
    // where a surveyed circuit has no kerb to take
    const margin = 0.4, kerbUse = 0.75, bareRoom = 0.6, iterations = 60;
    const half = p.width / 2;

    // ---- centreline frames and lateral limits for the car centre
    const cx = new Float64Array(M), cz = new Float64Array(M), lx = new Float64Array(M), lz = new Float64Array(M);
    const rawMax = new Float64Array(M), rawMin = new Float64Array(M);
    const fr = {};
    for (let i = 0; i < M; i++) {
      if (i % PIECE === 0) yield;
      track.frame(i * ds, fr);
      cx[i] = fr.x; cz[i] = fr.z; lx[i] = fr.lx; lz[i] = fr.lz;
      const j = fr.i;
      const beyond = (side) => {
        if (!track.surveyRoad) return track.kerb[side][j] ? kerbUse : 0;
        // A low painted apron will take a tyre. A raised kerb at speed
        // can lift it just as the driver needs to brake for the next turn.
        const road = track.surveyRoad, idx = 2 * j + side;
        // With little or no kerb the line keeps off the white line, which a driver
        // runs half a metre and more off their line to at speed: beyond is grass.
        const kerb = Math.min(kerbUse, road.kerbReach[idx]) * saturate((0.07 - road.data.heightK[idx]) / 0.04);
        return kerb - bareRoom * saturate(1 - kerb / 0.4);
      };
      rawMax[i] = fr.edgeShift + fr.hw - half - margin + beyond(0);
      rawMin[i] = fr.edgeShift - fr.hw + half + margin - beyond(1);
      if (track.surveyRoad) {
        // Where a rail is close to the line the swept corners of a
        // yawing car need more room than the static half-width. Keep a
        // tracking allowance even at full kerb use (especially T13).
        const clearance = half + 1.55;
        rawMax[i] = Math.min(rawMax[i], Math.max(1.5,track.wall[0][j]-clearance));
        rawMin[i] = Math.max(rawMin[i], Math.min(-1.5,clearance-track.wall[1][j]));
      }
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
        yield;
        for (let i = 0; i < M; i += step) {
          const prev = (i - step + M) % M, pp = (i - 2 * step + M) % M, next = (i + step) % M, nn = (i + 2 * step) % M;
          const k0 = curv(px[pp], pz[pp], px[prev], pz[prev], px[i], pz[i]);
          const k1 = curv(px[i], pz[i], px[next], pz[next], px[nn], pz[nn]);
          const lPrev = dist(px[i] - px[prev], pz[i] - pz[prev]), lNext = dist(px[next] - px[i], pz[next] - pz[i]);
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
    const hx = new Float32Array(M), hz = new Float32Array(M), dl = new Float32Array(M);
    const kRaw = new Float64Array(M);
    for (let i = 0; i < M; i++) {
      const a = (i - 2 + M) % M, b = (i + 2) % M, nx = (i + 1) % M;
      const tx = px[b] - px[a], tz = pz[b] - pz[a], tl = dist(tx, tz) || 1;
      hx[i] = tx / tl; hz[i] = tz / tl;
      dl[i] = dist(px[nx] - px[i], pz[nx] - pz[i]);
      const a3 = (i - 3 + M) % M, b3 = (i + 3) % M;
      kRaw[i] = curv(px[a3], pz[a3], px[i], pz[i], px[b3], pz[b3]);
    }

    // ---- per-sample track data the profiles need
    const g = new Float64Array(M), slope = new Float32Array(M), vcurv = new Float32Array(M), contact = {};
    for (let i = 0; i < M; i++) {
      if (i % PIECE === 0) yield;
      track.frame(i * ds, fr);
      g[i] = fr.grade; slope[i] = fr.slope;
      if (track.surveyRoad) {
        track.surveyRoad.sample(px[i], pz[i], contact);
        g[i] = contact.dx * hx[i] + contact.dz * hz[i];
        slope[i] = contact.dx * hz[i] - contact.dz * hx[i];
      }
    }
    const gs = boxSmooth(g, 4, 2);
    for (let i = 0; i < M; i++) vcurv[i] = (gs[(i + 3) % M] - gs[(i - 3 + M) % M]) / (6 * ds);   // d2y/ds2: + in a dip, - over a crest
    if (track.surveyRoad) {
      // Unloading begins at the front axle. Leave braking room for
      // suspension travel as the car comes out of a banked depression.
      // Share the loss across the approach, never the compression gain.
      const ahead = Math.round(3 * p.wheelbase / ds), vertical = vcurv.slice();
      for (let i = 0; i < M; i++) {
        const loss = vertical[i] - vertical[(i + ahead) % M];
        vcurv[i] -= 0.5 * Math.max(0, loss);
      }
    }
    const f32 = (a) => Float32Array.from(a);
    return { d: f32(d), dMin: f32(dMin), dMax: f32(dMax), dl, k: f32(boxSmooth(kRaw, 2, 2)), grade: f32(g), slope, vcurv };
  }

  // Distance from each sample to the next braking point of a speed profile: the start of a fall of more than 3 m/s
  // (smaller dips, a lift through a kink, count as part of the straight). 0 inside the braking zones.
  _runLengths(v) {
    const M = this.m, ds = this.ds, run = new Float32Array(M), brake = new Uint8Array(M);
    for (let i = 0; i < M; i++) {
      if (!(v[(i + 1) % M] < v[i]) || (i > 0 && v[i] < v[i - 1]) || (i === 0 && v[0] < v[M - 1])) continue;
      let j = i, n = 0;                        // a fall starts at i: follow it to its bottom
      while (n < M && v[(j + 1) % M] < v[j]) { j = (j + 1) % M; n++; }
      if (v[i] - v[j] > 3) for (let k = 0, x = i; k < n; k++, x = (x + 1) % M) brake[x] = 1;
    }
    let start = brake.indexOf(1);
    if (start < 0) return run.fill(this.length);
    let d = 0;
    for (let k = 0; k < M; k++) {
      const i = (start - k + M) % M;
      d = brake[i] ? 0 : d + ds;
      run[i] = d;
    }
    return run;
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
  // The time (s) a lap takes at the speeds of a profile: a plan holds the limit everywhere, so a driver's own lap is a
  // few per cent longer (game/trial.js MEDAL_PACE).
  lapTime(profile = this.v) {
    let t = 0;
    for (let i = 0, M = profile.length; i < M; i++) t += this.dl[i] / (0.5 * (profile[i] + profile[(i + 1) % M]));
    return t;
  }
  // Allow for braking and turn-in losses between ideal profile samples
  // (the Pro pace in game/trial.js). Used for stint and event duration.
  plannedLap(profile) { return 1.09 * this.lapTime(profile); }
  runAt(s) { return this._lerp(this.run, s); }
  // Hybrid deployment: rank the full-throttle spots of the reference profile by the lap time a joule buys,
  // V = run / (m v^3), and take the best ones until the budget is committed. The marginal V is the map's threshold,
  // so a lap spreads its energy over the fastest gains of the whole lap instead of emptying in the first sector.
  _deployThreshold(budget, cache) {
    const p = this.p;
    if (p.boostPower <= 0) return Infinity;
    if (this[cache] != null) return this[cache];
    const { m: M, v, run, k, dl } = this, rows = [];
    for (let i = 0; i < M; i++) {
      const vi = v[i], vn = v[(i + 1) % M];
      if (vi < 12 || vn < vi * 0.995) continue;                         // braking or slow apex
      if (vi * vi * Math.abs(k[i]) > 0.85 * this._latAccel(vi, i, 1, 0, k[i])) continue;
      const force = motorForceAt(p, vi, p.boostPower);
      if (force <= 0) continue;
      rows.push([run[i] * 1e6 / (p.mass * vi * vi * vi), force * dl[i] / p.efficiency]);   // battery joules
    }
    rows.sort((a, b) => b[0] - a[0]);
    let used = 0, threshold = p.deploy?.lap ?? 0.02;
    for (const [val, joule] of rows) {
      if (used >= budget) break;
      used += joule; threshold = val;
    }
    return (this[cache] = threshold);
  }
  hotlapDeployThreshold() {
    const p = this.p;
    return this._deployThreshold(p.boostCapacity * (p.deploy?.hotlapRegen ?? 1.18), '_deployLap');
  }
  // One race lap's sustainable harvest: estimated from the reference profile's braking distance (metres where the
  // profile slows), so it follows each circuit's actual braking content rather than a fraction per lap. Spent on that
  // lap's best spots; the battery then stays charged instead of dumping the initial store, so every race lap is alike.
  raceDeployThreshold() {
    const p = this.p, D = p.deploy;
    if (D?.raceHarvest == null) return this._deployThreshold(p.boostCapacity * (D?.raceRegen ?? 0.5), '_deployRace');
    if (this._brakeDist == null) {
      let d = 0;
      for (let i = 0, M = this.m; i < M; i++) if (this.v[(i + 1) % M] < this.v[i] * 0.995) d += this.dl[i];
      this._brakeDist = d;
    }
    return this._deployThreshold(D.raceHarvest * this._brakeDist, '_deployRace');
  }
  minAt(s) { return this._lerp(this.dMin, s); }
  maxAt(s) { return this._lerp(this.dMax, s); }

  // The rubber the field has laid along the line: laid (0..1, how full the stone is of it) and braked (0..1, the share the
  // braking left), per metre of the track. Rubber comes off a tyre as the friction works on it (Schallamach and Turner
  // 1960; Grosch 1963), the force times the slip over each metre. The forces are those that hold the car to the line at
  // its speeds; the slip under them is the brush model's (Pacejka), that of a tyre sliding whole at its friction's limit.
  get rubber() {
    if (this._rubber) return this._rubber;
    const { p, v, k, dl, m: M, track, tire } = this, raw = new Float32Array(M), stop = new Float32Array(M);
    for (let i = 0; i < M; i++) {
      const u = v[i], ax = (v[(i + 1) % M] ** 2 - u * u) / (2 * dl[i]) + G * this.grade[i] + aeroDrag(p, u, 0) / p.mass;
      const ay = u * u * k[i] + G * this.slope[i], load = aeroDownforce(p, u, 0), hold = this._normal(u, i, 1, load) * p.mass;
      const front = clamp((hold - load) * p.frontWeight + load * p.aero.balance - p.mass * ax * p.cgHeight / p.wheelbase, 0.1 * hold, 0.9 * hold);
      for (const [fz, share, drive] of [[front, p.frontWeight, 0], [hold - front, 1 - p.frontWeight, 1]]) {
        const along = p.mass * ax * (ax < 0 ? fz / hold : drive), force = Math.hypot(along, p.mass * ay * share);
        const work = force * WHOLE_SLIDE * (1 - Math.cbrt(1 - Math.min(0.98, force / axleGrip(tire, fz / 2, 0))));
        raw[i] += work; if (ax < 0) stop[i] += work * (along / Math.max(force, 1)) ** 2;
      }
    }
    // (a season's drivers turn in some metres apart, and brake up to 100 m before the fastest of them)
    const trail = (a) => { for (let i = 2 * a.length - 2; i >= 0; i--) a[i % a.length] = Math.max(a[i % a.length], a[(i + 1) % a.length] * (1 - this.ds / 40)); return boxSmooth(a, 6, 2); };
    const all = trail(raw), braking = trail(stop), at = (a, j) => this._lerp(a, j * track.ds);
    return this._rubber = {
      laid: Float32Array.from({ length: track.n }, (_, j) => 1 - Math.exp(-at(all, j) / RUBBERED)),
      braked: Float32Array.from({ length: track.n }, (_, j) => 1 - Math.exp(-at(braking, j) / RUBBERED)),
    };
  }

  // Normal acceleration available to the tyres (m/s^2 per unit mass) at speed v on sample i.
  _normal(v, i, df = 1, load = aeroDownforce(this.p, v)) {
    const gz = G + v * v * this.vcurv[i];
    // On a sharp crest the road can fall away faster than gravity alone
    // would pull the car down. That unloads the springs even with aero.
    return Math.max(2.5, gz + load * df / this.p.mass);
  }

  _latAccel(v, i, grip, trim = 0, curvature = this.k[i], dfScale = 1, slope = this.slope[i]) {
    // Bank angle signed against the queried curvature (not baked from the racing line) so off-line paths get true camber.
    const bank = curvature ? -slope * Math.sign(curvature) : 0;
    const ak = Math.abs(curvature);
    const p = this.p, load = aeroDownforce(p, v, trim), df = load * dfScale;
    const an = Math.max(2.5, this._normal(v, i, dfScale, load) + v * v * ak * bank);
    const normal = an * p.mass - df;
    const fzF = normal * p.frontWeight + df * p.aero.balance;
    const fzR = normal + df - fzF;
    // Steady yaw equilibrium: front axle supplies b/L of lateral force; split roll moment by axle stiffness.
    const lateral = Math.max(0, v * v * ak - G * bank);
    const moment = p.mass * lateral * p.cgHeight;
    const transferF = Math.min(fzF / 2, moment * this.frontRollShare / p.trackF);
    const transferR = Math.min(fzR / 2, moment * (1 - this.frontRollShare) / p.trackR);
    const front = axleGrip(this.tire, fzF / 2, transferF) / p.frontWeight;
    const rear = axleGrip(this.tire, fzR / 2, transferR) * p.tire.rearGrip / (1 - p.frontWeight);
    return (Math.min(front, rear) / p.mass + G * bank) * grip;
  }

  _solveCornerSpeed(k, i, grip, slope = this.slope[i]) {
    // The wheel-speed range brackets the useful root of m v² |k| = available lateral force.
    const ak = Math.abs(k);
    let lo = 0, hi = this.speedRange;
    for (let it = 0; it < 14; it++) {
      const v = (lo + hi) / 2;
      if (v * v * ak > this._latAccel(v, i, grip, 0, k, 1, slope)) hi = v;
      else lo = v;
    }
    return lo;
  }

  // A flying lap can start halfway into a steep bank. Unlike a car arriving
  // under brakes it has no entry history. Count only the banking available
  // across its footprint and through the turn-in, with 5% lateral reserve.
  flyingSpeed(s, profile) {
    const speed = Math.min(this.speedAt(s, profile), 310 / 3.6), i = this.index(s);
    // Braking zones assume pressure already at the callipers. Leave 80 ms
    // for a driver update and pedal travel from rest (AIDriver._drive).
    const v = Math.min(speed, this.speedAt(s + 0.08 * speed, profile));
    const k = this.curvatureAt(s), sign = Math.sign(k), { p, track } = this;
    let bank = -sign * this.slope[i];
    if (bank < 0.09) return v;
    const centre = track.frame(s), d = this.offsetAt(s), at = {}, ground = {};
    for (const [x, , z] of p.wheelLocal) {
      track.frame(s + p.cgLocal[2] - z, at);
      track.ground(at.x + (d - x) * at.lx, at.z + (d - x) * at.lz, at.i, ground);
      bank = Math.min(bank, sign * (ground.nx * centre.lx + ground.nz * centre.lz) / ground.ny);
    }
    let bend = Math.abs(k);
    for (let ds = 2; ds < 0.45 * v; ds += 2) {
      bank = Math.min(bank, Math.max(0, -sign * this.slope[this.index(s + ds)]));
      if (ds < 0.4 * v) bend = Math.max(bend, sign * this.curvatureAt(s + ds));
    }
    return Math.min(v, this._solveCornerSpeed(sign * bend, i, 0.95, -sign * bank));
  }

  // The car's own low-drag rule (vehicle.js _activeAero): F1 in the FIA's straight-mode zones, the hypercar flat out
  // above its low-drag speed while cornering under its lateral-g limit.
  _lowDragAt(v, i, lowGrip) {
    const p = this.p, X = p.activeAero;
    if (p.carClass === 'f1') return !!this.track.straightModeAt?.(i * this.ds, lowGrip);
    return !!X.lowDragLatG && v > X.lowDragSpeed && v * v * Math.abs(this.k[i]) < X.lowDragLatG * G;
  }

  // Speed profile (Float32Array, m/s per line sample).
  //  grip: lateral utilisation scale (1 = the car's limit as driven by the best AI)
  //  brake: braking utilisation scale
  // The acceleration pass assumes full boost (F1: the automatic deployment) and a tow, so the profile never asks a
  // car to lift on a straight.
  makeProfile(o) { return finish(this.profiling(o)); }
  *profiling(o = {}) {
    const p = this.p, T = this.tire, M = this.m, k = this.k, dl = this.dl;
    const grip = o.grip ?? 1, brake = o.brake ?? 1;
    const lowGrip = T.wet < 0.95;
    // (a late-braking push may ask for a little over the limit, never much: past it the car steps out on turn-in)
    const brakeUtil = p.aiLimit.brake * Math.min(brake, 1.03), m = p.mass;
    // (the automatic map may deploy the whole motor: the F1's push-to-pass too on Auto; below the plan where it holds
    // back)
    const motor = p.boostPower;
    // (the corner speeds do not depend on the braking: every profile at a grip on the same tyres shares them)
    const key = grip + ':' + T.wet;
    let vc = this._vc.get(key);
    if (!vc) {
      vc = new Float32Array(M);
      for (let i = 0; i < M; i++) { if (i % PIECE === 0) yield; vc[i] = this._solveCornerSpeed(k[i], i, grip); }
      this._vc.set(key, vc);
    }
    // (drag in a tow, rolling resistance on the tyres' load)
    const drag = (v, trim, normal) => aeroDrag(p, v, trim) * (1 - p.aero.draftDrag) + SURFACE[0].rr * normal;
    // The driven tyres' traction with the load moved onto the rear, through the rotating inertia: the engine drives the rear
    // wheels, the motor whichever axle it is on
    const driveAccel = (v, i, trim, longitudinalShare) => {
      const df = aeroDownforce(p, v, trim), normal = this._normal(v, i, 1, df) * m;
      const resistance = drag(v, trim, normal);
      const ahead = p.motorAxle === 'front' ? motorForceAt(p, v, motor) : 0, force = driveForceAt(p, v, motor) - ahead;
      const rearStatic = (normal - df) * (1 - p.frontWeight) + df * (1 - p.aero.balance);
      const ratio = p.ratios[gearForSpeed(p, v) - 1];
      const wheelInertiaAtRear = 2 * p.wheelInertia * (1 + (p.wheelRadiusR / p.wheelRadius) ** 2);
      const effectiveMass = m + (wheelInertiaAtRear + p.engineInertia * ratio * ratio) / p.wheelRadiusR ** 2;
      let push = force;
      for (let it = 0; it < 3; it++) {
        const rear = Math.min(normal, rearStatic + Math.max(0, push) * p.cgHeight / p.wheelbase);
        const cap = rear * tireMu(T, rear / 2) * driveRatio(T, rear / 2) * p.tire.rearGrip;
        const front = normal - rear, capF = ahead && front * tireMu(T, front / 2) * driveRatio(T, front / 2) * MOTOR_GRIP;
        push = Math.min(force, cap * longitudinalShare) + Math.min(ahead, capF * longitudinalShare) - resistance;
      }
      return push / effectiveMass;
    };
    const v = Float32Array.from(vc);
    // (each pass goes once round, then on past the line for as long as a speed still changes)
    for (let n = 0, moved = true; n < M || (moved && n < 2 * M); n++) {
      if (n % PIECE === 0) yield;
      const i = n % M, j = (i + 1) % M, vi = v[i];
      // Full-throttle forward pass can use authorised zones. Corner and braking
      // passes use the closed-wing envelope because those speed limits may require a lift.
      const trim = this._lowDragAt(vi, i, lowGrip) ? p.activeAero.lowDragTrim : 0;
      const lf = Math.min(1, vi * vi * Math.abs(k[i]) / Math.max(1, this._latAccel(vi, i, grip, trim)));
      const a = driveAccel(vi, i, trim, Math.sqrt(1 - lf * lf)) - G * this.grade[i];
      const nv = Math.sqrt(Math.max(1, vi * vi + 2 * a * dl[i]));
      moved = nv < v[j];
      if (moved) v[j] = nv;
    }
    for (let n = 0, moved = true; n < M || (moved && n < 2 * M); n++) {
      if (n % PIECE === 0) yield;
      const i = M - 1 - n % M, j = (i + 1) % M, vj = v[j];
      const an = this._normal(vj, j);
      const lf = Math.min(1, vj * vj * Math.abs(k[j]) / Math.max(1, this._latAccel(vj, j, grip)));
      const dragForce = this._brakeDrag(vj, brake);
      const wheel = this._wheelBraking(an, Math.sqrt(1 - lf * lf) * brakeUtil, vj, brake, dragForce);
      const a = wheel + dragForce / m + G * this.grade[j];
      const nv = Math.sqrt(Math.max(1, vj * vj + 2 * a * dl[i]));
      moved = nv < v[i];
      if (moved) v[i] = nv;
    }
    return v;
  }

  // The field's plans. Its drivers differ in two numbers only, the share of the grip and of the braking they use, and the
  // race moves the tyres' share of the dry friction between two values: a plan is blended from the profiles at the ends
  // of the three ranges, in v^2, as a corner's speed squared goes with its friction and a braking zone's with its
  // braking. (Within 0.2 % of the lap of the profile made for the driver.)
  setRange(grips, brakes, wets) {
    this.range = [[Math.min(...grips), Math.max(...grips)], [Math.min(...brakes), Math.max(...brakes)], wets];
    this.ends = [];
  }
  // The profiles at the ends its plans are blended from: a job. low: at the least grip as well.
  *ending(low) {
    const [grips, brakes] = this.range;
    for (let k = 0; k < (low ? 8 : 4); k++) if (!(k & 1 && grips[0] === grips[1]) && !(k & 2 && brakes[0] === brakes[1])) this.ends[k] ||= yield* this._end(k);
  }
  *_end(k) {
    const [grips, brakes, wets] = this.range, { p, tire } = this, { mu, wet } = tire;
    tire.wet = wets[k >> 2]; tire.mu = p.tire.mu * tire.wet;
    const v = yield* this.profiling({ grip: grips[k & 1], brake: brakes[k >> 1 & 1] });
    tire.wet = wet; tire.mu = mu;
    return v;
  }
  // Writes the plan at grip and brake into out. low: how far the tyres have gone from the first of wets to the second.
  plan(out, grip, brake, low) {
    const at = ([a, b], x) => (b > a ? saturate((x - a) / (b - a)) : 0), u = at(this.range[0], grip), w = at(this.range[1], brake);
    out.fill(0);
    for (let k = 0; k < 8; k++) {
      const part = (k & 1 ? u : 1 - u) * (k & 2 ? w : 1 - w) * (k & 4 ? low : 1 - low);
      if (!part) continue;
      const v = this.ends[k] ||= finish(this._end(k));
      for (let i = 0; i < out.length; i++) out[i] += part * v[i] * v[i];
    }
    for (let i = 0; i < out.length; i++) out[i] = Math.sqrt(out[i]);
    return out;
  }

  // ---- point estimates for the AI (same tyre / aero model as the profiles), at track distance s
  // Grip-limited speed (m/s) on a path of signed curvature k (1/m, + left) at s; grip as in makeProfile.
  cornerSpeed(k, s, grip = 1) {
    return this._solveCornerSpeed(k, this.index(s), grip);
  }
  // True when a car at speed v holds a path of curvature k at s: its corner speed there is no lower.
  holds(v, k, s, grip) { return v * v * Math.abs(k) <= this._latAccel(v, this.index(s), grip, 0, k); }
  latAccelAt(v, s, dfScale = 1) {
    const i = this.index(s);
    return this._latAccel(v, i, 1, 0, this.k[i], dfScale);
  }
  // Axles saturate separately. Braking transfers normal load forward, so unused rear hydraulic
  // capacity cannot compensate for front saturation. Iterate the load transfer with the resulting force.
  _wheelBraking(normalAccel, longitudinalShare, speed, pedal, drag, dfScale = 1) {
    const p = this.p, total = normalAccel * p.mass;
    const df = aeroDownforce(p, speed) * dfScale;
    const frontStatic = (total - df) * p.frontWeight + df * p.aero.balance;
    const pressure = brakePressureAt(p, speed) * brakePedalDemand(saturate(pedal));
    const ratio = p.ratios[gearForSpeed(p, speed) - 1], rpm = speed * ratio / p.wheelRadiusR * RAD_TO_RPM;
    const engineBrake = rpm >= p.clutchLockRpm ? (p.engineBrake[0] + p.engineBrake[1] * rpm) * ratio * p.efficiency : 0;
    const frontLimit = pressure * 2 * p.brakeTorqueF / p.wheelRadius;
    const rearLimit = (pressure * 2 * p.brakeTorqueR + engineBrake) / p.wheelRadiusR;
    // Some caliper torque slows the rotating wheels and the engaged V10. Deduct that torque
    // from the axle's hydraulic force budget before comparing it with the contact-patch limit.
    const frontInertia = 2 * p.wheelInertia / (p.wheelRadius ** 2);
    const rearInertia = 2 * p.wheelInertia / (p.wheelRadiusR ** 2) + (engineBrake > 0 ? p.engineInertia * (ratio / p.wheelRadiusR) ** 2 : 0);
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
    const angle = saturate((pedal - wing.airBrakePedal) / (1 - wing.airBrakePedal)) * saturate((speed - wing.airBrakeSpeed) / 8);
    const rolling = SURFACE[0].rr * (p.mass * G + aeroDownforce(p, speed));
    return aeroDrag(p, speed) + 0.5 * AIR_DENSITY * speed * speed * wing.airBrakeCdA * angle + rolling;
  }

  // Straight-line braking deceleration (m/s^2) at speed v and s. util = share of the tyres' peak used
  // (the profiles use aiLimit.brake * brake skill); df = downforce scale (e.g. reduced in a tow).
  brakeDecel(v, s, util = 0.86, df = 1) {
    const i = this.index(s), m = this.p.mass;
    const an = this._normal(v, i, df);
    const drag = this._brakeDrag(v, util);
    return this._wheelBraking(an, util, v, util, drag, df) + drag / m + G * this.grade[i];
  }
}

export { curv, RacingLine };
