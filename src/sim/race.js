// Race manager: the 20-car field, starts, laps/sectors/positions, collisions and events.
//
// ---------------------------------------------------------------------------------------- API
// const race = new Race({
//   track,            // optional Track (defaults to getTrack())
//   laps: 3, carCount: 20,
//   playerSlot: 15,   // 0-based grid slot of the car this machine drives (0 = pole); -1 = none (all AI, or a server)
//   humanSlots: [...], // grid slots driven by people (default: [playerSlot]); the others are AI
//   role: 'solo',     // 'solo' | 'host' | 'client' (network races; see NETWORK ROLES below)
//   ghostHumans: false, // no contact between a human car and any other car
//   difficulty: 0.6,  // 0..1 field pace (1 = AI at the car's limit)
//   rubberBand: 0,    // 0..1 optional catch-up (AI ahead ease off, AI behind push)
//   entries: [{ skill, aggression }, ...],   // optional, per grid slot, both 0..1
//   assists: { abs: 0|1|2, tc: 0|1|2, sc: 0|1|2, steerHelp: bool, autoGears: bool, autoBoost: bool },   // human car
//   formationDistance: 560,                  // metres before the line where the leader starts the rolling lap
//   models: [...],    // optional CarModel metadata per grid slot, with class and dims
//   start: 'standing', // 'standing' (grid and lights) | 'rolling' (run-up to the line) | 'formation' (a lap behind the
//                      // pace first, then the class's own start: the grid for F1, rolling for the others) | 'lemans'
//                      // (LE MANS START below; fields with an F1 car take the grid instead). Default: 'standing' for
//                      // a field with an F1 car, else 'rolling'.
//   skipFormationLap: true, // the older form of `start` (false = 'formation'), used when start is not given
//   seed, simHz, car: { ...param overrides }, // optional overrides for simulations
// });
// race.step(dt, input)   // dt = real frame time; fixed 1/360 s substeps inside. input (human car):
//                        //   { steer: -1..1 (+ = RIGHT), throttle: 0..1, brake: 0..1, handbrake: 0..1,
//                        //     shiftUp: bool, shiftDown: bool (edge-detected here), boost: bool }
// race.phase             // 'formation' -> 'grid' (standing start only) -> 'racing' -> 'finished'
// race.timeToGreen       // seconds until the green flag (formation only)
// race.startLights       // number of red lights lit, 0..5 (standing start)
// race.time              // seconds since the green flag
// race.alpha             // 0..1 blend between the last two fixed steps, for car.sampleRender(race.alpha, out)
// race.cars[i]           // Car objects (index = grid slot); race.player / race.playerIndex
// race.order             // car indices by position, leader first
// race.events            // queue of plain objects (see below); read it each frame then call race.clearEvents()
// race.start             // the start in use: 'standing' | 'rolling' | 'formation' | 'lemans'
// race.respawnPlayer()   // put the human car back on the road (rolling, briefly ghosted)
// race.skipFormation()   // fast-forward to the rolling green flag or to the standing grid
// race.setAssists({...}) // change human assists on the fly
// race.getClassification()  // [{ car, place, laps, time, gap, bestLap, finished, provisional }]
// race.line              // RacingLine: .d/.k/.v arrays per sample (m = samples, ds = spacing), offsetAt(s), speedAt(s)
// race.complete          // every car classified
// race.humans            // the human cars (race.player is the one this machine drives, if any)
//
// ---------------------------------------------------------------------------------------- network roles
// Each human car is simulated by its driver's machine; the host runs the AI cars and race control.
//  - A REMOTE car (car.remote) is never stepped: its state is written from outside, then race.remoteMoved(car, t)
//    gives the race time the state is for, which the host's timing uses (so lap times do not depend on latency).
//  - 'host': race control as in 'solo', with no player. Human cars turn remote at the green and go back to the AI
//    (race.takeOver) when they finish or their driver leaves. Contact with a remote car moves the local car only.
//  - 'client': follows a host. Only race.player is simulated here, and only while it is not remote; phase, time,
//    order and timing are written from the host's snapshots. race.giveControl(car) hands the car to the driver.
//
// ---------------------------------------------------------------------------------------- Le Mans start
// The cars stand in echelon along the right-hand edge (the pit wall), noses out toward the road; each driver stands on
// a mark at the far edge, straight across from the car's left door. The lights count as for a standing start; when
// they go out (the flag: race.time runs from there) the drivers run across, get in and drive off. Nothing is drawn
// here: the game animates each driver from the car's timetable, which depends only on the seed and the track, so it
// is the same on every machine of a network race.
//   car.board = { s, d (the driver's mark, track coordinates), react, run, enter, fire (seconds for each stage: the
//                 reaction to the flag, the sprint, opening the door and getting in, shutting it and firing the
//                 engine), end (their sum) }
//   race.boardStage(car) -> { stage: 'wait' | 'react' | 'run' | 'enter' | 'fire' | 'away', t: 0..1 through it }
//   race.doorOpen(car)   -> 0 shut .. 1 open: the driver's door (the 'door' rig channel, see world/cars/zones.js)
// A car does not move before race.time reaches its board.end. Then its driver (AI or human) has it; an AI driver
// waits for a gap in the cars already going by before pulling out.
//
// ---------------------------------------------------------------------------------------- per-car state (read-only for the game)
// pose        car.pos [x,y,z] CG world · car.quat [x,y,z,w] body->world · car.vel · car.angVel (world rad/s)
//             car.fwd / car.up / car.right (unit world vectors) · car.accel (world m/s^2, incl. gravity)
// motion      car.speed (m/s) · car.forwardSpeed (signed) · car.lateralSpeed (body, + right)
// powertrain  car.rpm · car.gear (-1 R, 1..7) · car.shiftTimer (> 0 while the gear is changing)
// controls    car.throttle · car.brake (0..1, as applied) · car.steer (-1..1 of full lock, + right) · car.steerAngle (rad)
//             car.tcActive · car.absActive · car.scActive
// hybrid      car.boostEnergy (0..1) · car.boostActive · car.boostLevel (0..1 ramped deployment)
// wheels      car.wheels[i] (FL, FR, RL, RR): surface (SURF code) · slipRatio · slipAngle (rad) · slip (combined, 1 = peak)
//             load (N) · onGround · omega (rad/s) · comp (suspension travel, m) · brakeGlow (0..1) · brakeTemp (deg C)
//             px/py/pz (world centre, current step) · steer (rad)
// feel        car.kerbRumble (0..1) · car.offTrack (wheels on grass/gravel) · car.airborne · car.draft (0..1 tow)
//             car.dirtyAir (0..1 share of downforce lost in the wake of cars ahead; see wake() below)
// track       car.s (m along the lap) · car.d (m left of the centreline)
// race        car.lap (1-based current lap, 0 before the line) · car.lapsDone · car.place (1-based) · car.raceDist (m)
//             car.lastLap · car.bestLap · car.lapTimes[] · car.lapStart (race time the current lap began)
//             car.sector (0..2 current) · car.sectorTimes[3] (this lap) · car.lastSectors[3] · car.bestSectors[3]
//             car.gapAhead · car.gapLeader (s) · car.finished · car.finishTime · car.finishPlace
//             car.wrongWay · car.ghost (> 0 while collisions with other cars are off) · car.isPlayer (a human car) · car.aiActive
//             car.remote (state written from the network; see NETWORK ROLES)
//             car.topSpeed (m/s) · car.entry { skill, aggression }
// render      car.sampleRender(alpha, out)  ->  out.pos / out.quat in the MODEL frame (origin: wheelbase midpoint on
//             the ground, +X right, +Y up, -Z forward), out.wheels[i] { pos (world centre), steer, spin, comp }.
//             makeRenderState() (from vehicle.js) builds a suitable `out`.
//
// ---------------------------------------------------------------------------------------- events (race.events)
// { type: 'phase', phase }                                   race phase changed
// { type: 'green' }                                          green flag
// { type: 'jumpStart', car, penalty }                        seconds added to the car's classification
// { type: 'collision', a, b, x, y, z, impulse }              car-to-car contact (indices a, b; impulse in N s)
// { type: 'wallHit', car, x, y, z, impulse, speed, side }    barrier impact (speed = normal speed change, m/s)
// { type: 'wallScrape', car, x, y, z, speed, side }          sliding along a barrier (rate-limited)
// { type: 'bottom', car, x, y, z, load }                     underbody strike (sparks)
// { type: 'shift', car, gear, up }                           gear change started
// { type: 'backfire', car }                                  exhaust pop on lift-off
// { type: 'sector', car, sector, time, best, overallBest }   sector completed (sector 0..2; flags = personal / overall best)
// { type: 'lap', car, lap, time, best, overallBest }         lap completed
// { type: 'overtake', by: 'player' | 'ai', car, other, place }   the human gained (car = human) or lost (other = human) a place
// { type: 'finish', car, place, time }                       car took the chequered flag
// { type: 'respawn', car }
import { clamp, lerp, smoothstep, wrapAngle, mulberry32 } from '../core/math.js';
import { MAX_CARS } from '../core/limits.js';
import { getTrack, SURF } from '../world/track/track.js';
import { makeCarParams, classParams, SIM_HZ, RAD_TO_RPM } from './params.js';
import { Car } from './vehicle.js';
import { buildRacingLine } from './line.js';
import { AIDriver } from './ai.js';
import { AID_PRESETS, aidsPreset } from './aids.js';
import { ARRIVAL, doorOpenAt, strideLength } from '../world/people/boarding.js';

// aids: the driving-aids preset ('off' | 'medium' | 'full' | 'custom', src/sim/aids.js); abs / tc / sc / steerHelp are its levels 0..2
const DEFAULT_ASSISTS = { aids: 'full', abs: 2, tc: 2, sc: 2, steerHelp: 2, autoGears: true, autoBoost: true };   // autoBoost: hybrid deploys by itself (Shift still boosts by hand)

// ---------------------------------------------------------------------------------------- wake (slipstream / dirty air)
// The wake of one car as felt by a car behind it. x: gap from the leader's tail to the follower's nose (m), y: lateral
// offset of the two centres (m), vLead / vFollow (m/s), W / Lc: car width / length (m). Writes out.tow (0..1, scales
// the car's draftDrag: 1 = the full drag reduction, about 30 %, right behind) and out.dirty (fraction of downforce lost
// in the disturbed air). Shapes, after wind-tunnel / CFD data for following race cars:
//  - drag deficit: about half strength at 2.5 car lengths, decaying as 1/(1 + x/x0); ~10 % less drag still at ~6 car
//    lengths, fading out by ~30 car lengths (several tens of metres at speed),
//  - laterally a Gaussian about a car wide right behind, widening with distance (the wake spreads), so pulling out
//    loses the tow progressively,
//  - dirty air: downforce loss up to ~40 % one length behind, falling off faster (e-folding ~5 car lengths) and in a
//    narrower core,
//  - both negligible at low speed (the wake needs flow), nothing while the cars overlap side by side.
const WAKE = { x0: 2.5, reach: 32, sigma0: 0.55, spread: 0.03, dirtyMax: 0.4, dirtyLen: 3, dirtySigma0: 0.5, dirtySpread: 0.02, vLow: 12, vFull: 42 };
function wake(out, x, y, vLead, vFollow, W, Lc) {
  out.tow = 0; out.dirty = 0;
  const reach = WAKE.reach * Lc;
  if (x <= 0 || x >= reach) return out;
  const sv = smoothstep(WAKE.vLow, WAKE.vFull, Math.min(vLead, vFollow));
  if (sv <= 0) return out;
  const end = smoothstep(reach, 0, x);         // smooth to zero at the far end
  const near = Math.min(1, x / (0.2 * Lc));    // fades in over the last metre of overlap
  const sig = WAKE.sigma0 * W + WAKE.spread * x;
  out.tow = sv * end * near * Math.exp(-0.5 * (y * y) / (sig * sig)) / (1 + x / (WAKE.x0 * Lc));
  const sd = WAKE.dirtySigma0 * W + WAKE.dirtySpread * x;
  out.dirty = sv * near * WAKE.dirtyMax * Math.exp(-x / (WAKE.dirtyLen * Lc)) * Math.exp(-0.5 * (y * y) / (sd * sd));
  return out;
}
const AI_ASSISTS = { abs: 2, tc: 2, sc: 1, steerHelp: 0, autoGears: true };
const MARK = 25;       // metres between timing marks used for live gaps
const ROW_GAP = 14;    // formation: metres between rows (room for a flat-out launch at the green)
const GRID_LAT = 2.9;  // formation: metres either side of the centreline
const LAUNCH_DISTANCE = 300;

const START_GRID_SIZE = { slots: MAX_CARS, width: 3, bracket: 0.55, stroke: 0.12 };
// Le Mans start: echelon angle (rad, nose toward the road), metres between cars along the wall, clearance of the tail
// from the wall, how far inside the far edge the drivers stand, and the lane (m left of a parked car's centre) that
// clears the noses of the cars still standing.
const LEMANS = { angle: 0.61, gap: 7.4, wallClear: 0.45, mark: 0.9, lane: 4.1 };
// A parked car's footprint for the runners (m, car frame): its half width plus a body's clearance, and half length.
const HULL = { x: 1.20, z: 2.74 };
const STARTS = ['standing', 'rolling', 'formation', 'lemans'];

// Signed lap coordinate of the white front bar and the lateral centre of a marked grid box.
function startGridSlot(track, slot) {
  const { poleBar = -10.3, rowGap = 16, poleSide = 1, lateral = 2.9 } = track.def?.startGrid || {};
  return { bar: poleBar - slot * rowGap / 2, d: (slot % 2 === 0 ? poleSide : -poleSide) * lateral };
}

// A preset named in a.aids first, then any individual levels a sets; h.aids names the preset the result matches.
function mergeAssists(h, a) {
  Object.assign(h, a.aids && AID_PRESETS[a.aids] ? AID_PRESETS[a.aids] : null, a);
  h.aids = aidsPreset(h);
}

function modelClass(model) { return model?.class === 'f1' ? 'f1' : 'lmh'; }

function physicsDims(model) {
  const source = model?.dims;
  if (!source || (!source.useForPhysics && modelClass(model) !== 'f1')) return null;
  const dims = {};
  const keys = ['wheelbase', 'trackF', 'trackR', 'wheelRadius'];
  if (source.useForPhysics) keys.push('wheelRadiusR');
  for (const key of keys) {
    const value = source[key];
    if (Number.isFinite(value) && value > 0) dims[key] = value;
  }
  return dims;
}

// Maps driver skill (0..1) and field difficulty (0..1) to the AI's limits: the share of the car's cornering limit and
// of its AI braking limit (params aiLimit) it uses. Every car has the same engine, so skill shows there only.
// Difficulty sets the field's pace against the best AI lap (Legend, 0.92): Ace (0.78) is ~2 % slower, Pro (0.62)
// ~5 %, Rookie (0.45) ~12 %, for a beginner. Skill spreads a field over ~2 % at any difficulty.
function aiLimits(skill, difficulty) {
  const x = 0.92 - difficulty;
  const grip = Math.min(1.02, 1 - 0.45 * x - 0.5 * x * Math.abs(x)), brake = Math.min(1.02, 1 - x - 0.25 * x * Math.abs(x));
  return { grip: grip * (0.96 + 0.04 * skill), brake: brake * (0.94 + 0.06 * skill) };
}

class Race {
  constructor(opts = {}) {
    const track = this.track = opts.track || getTrack();
    this.laps = opts.laps ?? 3;
    const n = this.carCount = opts.carCount ?? MAX_CARS;
    this.playerIndex = opts.playerSlot === undefined ? Math.min(15, n - 1) : opts.playerSlot;
    if (this.playerIndex >= n) this.playerIndex = n - 1;
    this.role = opts.role || 'solo';
    this.control = this.role !== 'client';      // runs race control: phases, the AI field, timing
    this.ghostHumans = !!opts.ghostHumans;
    const humanSlots = new Set((opts.humanSlots || []).filter((k) => k >= 0 && k < n));
    if (this.playerIndex >= 0) humanSlots.add(this.playerIndex);
    this.difficulty = opts.difficulty ?? 0.6;
    this.rubberBand = opts.rubberBand ?? 0;
    this.seed = opts.seed ?? 20261121;
    this.h = 1 / (opts.simHz || SIM_HZ);
    this.aiDecim = 4;
    this.paceSpeed = opts.paceSpeed ?? 33;
    this.formationDistance = opts.formationDistance ?? track.formationDistance ?? 560;
    this.events = [];
    const models = Array.from({ length: n }, (_, k) => opts.models?.[k] ?? (typeof opts.car === 'object' && opts.car?.class ? opts.car : null));
    const classes = models.map(modelClass);
    const overrides = typeof opts.car === 'object' && !opts.car?.class ? opts.car : null;
    const ownSlot = Math.max(this.playerIndex, 0);
    // flyingStart: { distance } (m before the line): a hotlap run-up at speed, no grid and no formation
    const f1Field = classes.includes('f1');
    let start = STARTS.includes(opts.start) ? opts.start : !f1Field ? 'rolling' : opts.skipFormationLap === false ? 'formation' : 'standing';
    if (start === 'lemans' && f1Field) start = 'standing';     // (open cockpits on a grid: nobody runs to a Formula 1 car)
    if (opts.flyingStart) start = 'rolling';
    this.start = start;
    this.lemans = start === 'lemans';
    // a grid (or the echelon) with lights; 'formation' ends on the grid only for a field with an F1 car
    this.standingStart = start === 'standing' || this.lemans || (start === 'formation' && f1Field);
    // a formation lap ahead of a rolling start: the field sets off just past the line and comes round to it
    if (start === 'formation' && !this.standingStart) this.formationDistance = Math.max(this.formationDistance, track.length - (Math.ceil(n / 2) - 1) * ROW_GAP - 30);
    this.startLights = 0;
    this.startContacts = 0;         // includes overlaps too light to emit a collision event
    this.lines = new Map();
    // Weather: the tyres' friction on this track as a share of the dry (1 = dry, about 0.8 = wet tyres in the rain).
    // It scales the tyre itself, so the racing line, the rivals' limits and the driving aids all follow it.
    const grip = this.grip = opts.grip ?? 1;
    const wet = (p) => { p.tire.mu *= grip; return p; };
    const rnd = mulberry32(this.seed);
    this._lightsOut = 5 + 0.2 + 2.8 * mulberry32(this.seed ^ 0x574a8f25)();
    const L = track.length;

    this.phase = 'formation';
    this.time = 0; this.clock = 0; this.tick = 0; this.acc = 0; this.alpha = 0;
    this.timeToGreen = 0;
    this.complete = false;
    this.finishCount = 0; this.leaderFinishTime = -1;
    this.bestLap = 0; this.bestLapCar = -1; this.bestSectors = [0, 0, 0];
    this._input = null; this._prevUp = false; this._prevDown = false;
    this._gapT = 0; this._prevPlace = 0; this._overtakeT = 0;
    this.order = [];

    // ---- field
    this.cars = [];
    this.entries = [];
    for (let k = 0; k < n; k++) {
      const e = (opts.entries && opts.entries[k]) || {};
      const isPlayer = humanSlots.has(k);
      const skill = e.skill ?? clamp(1 - k / Math.max(1, n - 1) + (rnd() - 0.5) * 0.1, 0, 1);
      const aggression = e.aggression ?? 0.35 + rnd() * 0.55;
      const entry = { skill, aggression };
      this.entries.push(entry);
      const lim = aiLimits(isPlayer ? 0.6 : skill, this.difficulty);
      const cls = classes[k], dims = physicsDims(models[k]), settings = classParams(cls);
      const cp = wet(makeCarParams(...settings, overrides, dims));
      // Use the player's model as its class representative, and the first grid entry of each other class.
      let line = this.lines.get(cls);
      if (!line) {
        const ownClass = cls === classes[ownSlot];
        const representative = ownClass && k !== ownSlot ? wet(makeCarParams(...settings, overrides, physicsDims(models[ownSlot]))) : cp;
        line = (ownClass && opts.line) || buildRacingLine(track, representative);
        this.lines.set(cls, line);
      }
      const car = new Car(track, cp, k, this.events);
      car.model = models[k];
      car.class = cls;
      car.line = line;
      car.isPlayer = isPlayer;
      car.entry = entry;
      car.slot = k;
      car._humanAssists = Object.assign({}, DEFAULT_ASSISTS);
      if (isPlayer && opts.assists) mergeAssists(car._humanAssists, opts.assists);
      car.assists = isPlayer ? car._humanAssists : Object.assign({}, AI_ASSISTS);
      const aiGrip = lim.grip * (cp.aiLimit.grip ?? 1);         // (the class's own cornering plan: params aiLimit)
      car.ai = new AIDriver(car, line, {
        skill: isPlayer ? 0.6 : skill, aggression, seed: this.seed + k * 7919, grip: aiGrip, brake: lim.brake,
        profile: line.makeProfile({ grip: aiGrip, brake: lim.brake }),
      });
      car.aiActive = true;
      car.remote = !this.control;     // a client simulates no car until the host hands it one
      car._tPrev = car._tNow = 0;     // race times of a remote car's previous and latest states
      car.ai.mode = 'formation';
      this._initRaceState(car);
      this.cars.push(car);
      this.order.push(k);
    }
    this.player = this.playerIndex >= 0 ? this.cars[this.playerIndex] : null;
    this.humans = this.cars.filter((c) => c.isPlayer);
    this.params = this.cars[ownSlot].p;
    this.line = this.cars[ownSlot].line;

    if (this.lemans) this.grid = this._echelon(rnd);
    else if (this.standingStart) {
      this.grid = this.cars.map((c, k) => {
        const box = startGridSlot(track, k);
        const bar = track.frame(box.bar), x = bar.x + bar.lx * box.d, z = bar.z + bar.lz * box.d;
        const clearance = START_GRID_SIZE.stroke / 2 + 0.16;
        let s = box.bar - c.p.a - c.p.wheelRadius - clearance, yaw = 0;
        // Allow for the shape and crossfall of a curved grid (notably T13).
        for (let i = 0; i < 3; i++) {
          const f = track.frame(s);
          yaw = Math.atan2(bar.tx * f.lx + bar.tz * f.lz, bar.tx * f.tx + bar.tz * f.tz);
          c.reset(s, box.d, 0, yaw);
          const edge = Math.max(...c.wheels.slice(0, 2).map((w) => (w.px - x) * bar.tx + (w.pz - z) * bar.tz)) + c.p.wheelRadius;
          s -= edge + clearance;
        }
        return { ...box, s, yaw };
      });
    }
    if (this.standingStart) {
      // Stop staggered launch lanes before the first corner (e.g. Spa La Source) while keeping up to LAUNCH_DISTANCE on long straights.
      let lDist = LAUNCH_DISTANCE;
      for (let d = 30; d < LAUNCH_DISTANCE; d += 10) {
        if (Math.abs(this.line.curvatureAt(this.grid[0].s + d)) > 0.006) { lDist = Math.max(80, d - 40); break; }
      }
      this._launchDist = lDist;
      this._gridElapsed = 0;
      this._formationProgress = 0;
      this._formationSpeed = 0;
      this._placeOnGrid();
      if (start !== 'formation') this.phase = 'grid';
      else this._buildPace();
      return;
    }

    // ---- rolling start
    this._buildPace();
    this._placeRolling(this.formationDistance);
    if (opts.flyingStart) {
      // the run-up: on the racing line at the profile speed (at most 310 km/h, a Blanchimont arrival); timed from the line
      for (const car of this.cars) {
        const s = track.wrapS(L - (opts.flyingStart.distance ?? 1000) - car.index * 60), line = car.line;
        car.reset(s, line.offsetAt(s), Math.min(line.speedAt(s, car.ai.profile), 310 / 3.6));
        car._sPrev = car.s; car.raceDist = car.s - L;
      }
      this._updateOrder();
      this._green(0);
    }
  }

  // Le Mans start: every car's place in the echelon (as a grid slot: { s, d, yaw }) and its driver's timetable.
  _echelon(rnd) {
    const track = this.track, fr = {}, { poleBar = -10.3 } = track.def?.startGrid || {};
    const sin = Math.sin(LEMANS.angle), cos = Math.cos(LEMANS.angle);
    return this.cars.map((c, k) => {
      const s = poleBar - 3 - k * LEMANS.gap, f = track.frame(s, fr), i = f.i;
      // tail toward the wall: out on the paved apron where there is one, otherwise just inside the road's edge
      const edgeR = f.hw - f.edgeShift, apron = track.runType[1][i] === SURF.RUNOFF && track.wall[1][i] - edgeR > 1.2;
      const reach = c.p.halfExtents[2] * sin + c.p.halfExtents[0] * cos;
      const d = -((apron ? track.wall[1][i] - LEMANS.wallClear : edgeR - 0.3) - reach);
      // the driver's mark: across the road from the left door (about 1.3 m out from the car's centreline)
      const mark = { s: s - 1.3 * sin, d: f.hw + f.edgeShift - LEMANS.mark };
      // the timetable. Quicker drivers react, sprint and strap in a little sooner; the human's driver is one of the
      // good ones, every time (nothing to practise here yet)
      const skill = c.isPlayer ? 0.85 : c.ai.skill, luck = c.isPlayer ? 0.5 : rnd();
      const dist = Math.max(3, mark.d - d - 1.3 * cos);
      const vMax = 5.6 + 1.0 * skill + 0.4 * (luck - 0.5), acc = 4.4, dAcc = vMax * vMax / (2 * acc);
      const run = (dist > dAcc ? vMax / acc + (dist - dAcc) / vMax : Math.sqrt(2 * dist / acc)) + 0.3;      // (+ pulling up at the door)
      const board = { ...mark, react: 0.42 - 0.2 * skill + 0.1 * luck, run, enter: 3.9 - 0.7 * skill + 0.5 * luck, fire: 1.3 - 0.2 * skill, end: 0 };
      board.end = board.react + board.run + board.enter + board.fire;
      c.board = board;
      return { s, d, yaw: LEMANS.angle, bar: s };
    });
  }

  // Where a car's driver is in the Le Mans start (see LE MANS START above).
  boardStage(car, out = {}) {
    const b = car.board, r = car.runner;
    out.stage = 'away'; out.t = 1;
    if (!b) return out;
    if (r) {
      if (this.phase === 'formation' || this.phase === 'grid') {
        out.stage = r.dsq ? 'dsq' : 'wait'; out.t = 0; return out;
      }
      out.stage = r.state;
      if (r.state === 'enter') out.t = clamp(r.enterT, 0, 1);
      else if (r.state === 'fire') out.t = clamp(r.fireT, 0, 1);
      else if (r.state === 'run') out.t = clamp(1 - r.dDoor / Math.max(1, r.totalDist), 0, 1);
      else out.t = r.state === 'away' ? 1 : 0;
      return out;
    }
    if (this.phase === 'formation' || this.phase === 'grid') { out.stage = 'wait'; out.t = 0; return out; }
    let t = this.time;
    for (const stage of ['react', 'run', 'enter', 'fire']) {
      if (t < b[stage]) { out.stage = stage; out.t = t / b[stage]; return out; }
      t -= b[stage];
    }
    return out;
  }

  // How far the driver's door stands open in the Le Mans start: shut until the driver at the door pulls it up (early
  // in 'enter'), open while climbing in, pulled shut from inside before the engine fires (see world/people/boarding.js).
  doorOpen(car) {
    if (car.runner) return car.runner.doorOpen;
    if (!car.board) return 0;
    const st = this.boardStage(car, this._stage || (this._stage = {}));
    return doorOpenAt(st.stage, st.t);
  }

  // A spot given in the car's MODEL frame (x right, y up, -z forward) in world x, z. The body's position is its CG, not
  // the model origin the car and its driver are drawn from (vehicle.js sampleRender), so the CG offset comes off first.
  _modelXZ(c, mx, mz, out) {
    const g = c.p.cgLocal, ax = mx - g[0], ay = -g[1], az = mz - g[2];
    out[0] = c.pos[0] + c.right[0] * ax + c.up[0] * ay - c.fwd[0] * az;
    out[1] = c.pos[2] + c.right[2] * ax + c.up[2] * ay - c.fwd[2] * az;
    return out;
  }

  // Where the driver pulls up at the left door (world x, z; see ARRIVAL), and the heading that faces the car.
  _doorAnchor(c, r) {
    const q = this._modelXZ(c, ARRIVAL.x, ARRIVAL.z, this._xz || (this._xz = [0, 0]));
    r.doorX = q[0]; r.doorZ = q[1];
    r.doorFaceYaw = Math.atan2(-c.right[0], -c.right[2]);
    return r;
  }

  // Initialize live kinematic Le Mans runner state for every car from its placed echelon pose and start circle.
  _initLeMansRunners() {
    if (!this.lemans) return;
    for (const c of this.cars) {
      const b = c.board;
      if (!b) continue;
      const mp = this.track.toWorld(b.s, b.d);
      const { doorX, doorZ, doorFaceYaw } = this._doorAnchor(c, {});
      const dx = doorX - mp[0], dz = doorZ - mp[2];
      const totalDist = Math.hypot(dx, dz) || 1;
      const runYaw = Math.atan2(-dx / totalDist, -dz / totalDist);
      c.disqualified = false;
      c.runner = {
        x: mp[0], z: mp[2],
        startX: mp[0], startZ: mp[2],
        doorX, doorZ,
        totalDist, dDoor: totalDist,
        vx: 0, vz: 0, speed: 0, accel: 0, turnRate: 0,
        yaw: runYaw, runYaw, doorFaceYaw,
        phase: 0, dist: 0,
        state: 'wait', enterT: 0, fireT: 0,
        doorOpen: 0, doorReach: 0, nearDoor: false, doorPrompted: false, auto: false, autoBrake: 6, autoCruise: 2.4,
        dsq: false, dsqClock: 0,
        entryX: doorX, entryZ: doorZ, entryYaw: doorFaceYaw,
      };
    }
  }

  // Step all live Le Mans runners (human player controlled live with WASD + E to open door; AI runs same kinematics).
  _stepLeMansRunners(h) {
    const src = this._input;
    for (const c of this.cars) {
      const r = c.runner, b = c.board;
      if (!r || !b || r.state === 'away') continue;
      if (c.remote && (c.speed > 0.5 || Math.hypot(c.pos[0] - (c._gridX ?? c.pos[0]), c.pos[2] - (c._gridZ ?? c.pos[2])) > 0.6)) {
        r.state = 'away'; r.doorOpen = 0; r.speed = 0; r.accel = 0; r.turnRate = 0;
        continue;
      }
      this._doorAnchor(c, r);      // (in case the car was nudged)

      if (r.dsq) {
        r.dsqClock += h;
        r.speed = Math.max(0, r.speed - 10 * h);
        r.accel = 0; r.turnRate = 0;
        if (c.isPlayer && !c.finished && r.dsqClock > 2.8) {
          c.finished = true; c.finishTime = Infinity;
          this._setPhase('finished');
        }
        continue;
      }

      const humanLive = c.isPlayer && !c.aiActive && !c.remote && src !== null;
      if (r.state === 'enter') {
        r.speed = 0; r.accel = 0; r.turnRate = 0;
        r.enterT = Math.min(1, r.enterT + h / Math.max(0.5, b.enter));
        r.doorOpen = doorOpenAt('enter', r.enterT);
        if (r.enterT >= 1) { r.state = 'fire'; r.fireT = 0; }
        continue;
      }
      if (r.state === 'fire') {
        r.speed = 0; r.accel = 0; r.turnRate = 0;
        r.fireT = Math.min(1, r.fireT + h / Math.max(0.3, b.fire));
        r.doorOpen = doorOpenAt('fire', r.fireT);
        if (r.fireT >= 1) {
          r.doorOpen = 0; r.state = 'away';
          if (c.aiActive) c.ai.reaction = 0;      // (an AI's launch clock: go now)
        }
        continue;
      }

      // On foot: 'wait' or 'run'
      const prevSpeed = r.speed;
      r.dDoor = Math.hypot(r.doorX - r.x, r.doorZ - r.z);

      if (humanLive && r.auto) {
        // E pressed near the door: brake into the last steps (evenly, as hard as the distance left needs: see r.autoBrake),
        // squaring up to the car, and come to rest at the door, then open it. The velocity is turned toward the door at
        // a runner's grip (past it, the driver plants and comes back), never swung round at once, and never a dead stop.
        const dx = r.doorX - r.x, dz = r.doorZ - r.z, d = r.dDoor;
        const ux = d > 1e-6 ? dx / d : 0, uz = d > 1e-6 ? dz / d : 0;
        const want = Math.min(r.autoCruise, Math.sqrt(2 * r.autoBrake * d));
        let ex = ux * want - r.vx, ez = uz * want - r.vz;
        const el = Math.hypot(ex, ez), lim = clamp(1.2 * r.autoBrake, 8, 12) * h;      // (a hard stop on foot: ~1.2 g)
        if (el > lim) { ex *= lim / el; ez *= lim / el; }
        r.vx += ex; r.vz += ez;
        r.speed = Math.hypot(r.vx, r.vz);
        // the last slow step lands on the spot (E pressed too late to stop in time: past it, and back)
        if (r.speed < 1.2 && (r.vx * ux + r.vz * uz) * h >= d) { r.x = r.doorX; r.z = r.doorZ; }
        else { r.x += r.vx * h; r.z += r.vz * h; this._pushOutOfCars(r); }
        const moveYaw = r.speed > 0.4 ? Math.atan2(-r.vx / r.speed, -r.vz / r.speed) : d > 0.05 ? Math.atan2(-ux, -uz) : r.doorFaceYaw;
        const aim = moveYaw + wrapAngle(r.doorFaceYaw - moveYaw) * smoothstep(1.1, 0.1, d);
        const turn = clamp(wrapAngle(aim - r.yaw), -5 * h, 5 * h);
        r.turnRate = turn / h; r.yaw += turn;
        r.dDoor = Math.hypot(r.doorX - r.x, r.doorZ - r.z);
        r.doorReach = Math.max(r.doorReach, smoothstep(1.2, 0.05, r.dDoor));
        r.doorOpen = 0;
        if (r.dDoor < 0.01 && r.speed < 1.2 && Math.abs(wrapAngle(r.doorFaceYaw - r.yaw)) < 0.03) {
          this._beginEnter(r);
          continue;
        }
      } else if (humanLive) {
        // WASD / arrows / gamepad: the player starts the sprint, and presses E at the door to open it and climb in
        const fwd = clamp(+src.throttle || 0, 0, 1);
        const rev = clamp(+src.brake || 0, 0, 1);
        const steer = clamp(+src.steer || 0, -1, 1);
        if (r.state === 'wait' && (fwd > 0.05 || Math.abs(steer) > 0.15)) r.state = 'run';
        if (r.state === 'run') {
          const vMax = 7.0;
          r.turnRate = -steer * 2.7;
          r.yaw += r.turnRate * h;
          const targetSpeed = fwd * vMax;
          let a = 0;
          if (rev > 0.05) a = -9.5 * rev;
          else if (targetSpeed > r.speed) a = Math.min(6.6, (targetSpeed - r.speed) / Math.max(0.05, h));
          else a = Math.max(-6.2, (targetSpeed - r.speed) / Math.max(0.05, h));
          r.speed = clamp(r.speed + a * h, 0, vMax);
          const fx = -Math.sin(r.yaw), fz = -Math.cos(r.yaw);
          r.vx = fx * r.speed; r.vz = fz * r.speed;
          r.x += r.vx * h; r.z += r.vz * h;
          this._pushOutOfCars(r);
          r.dDoor = Math.hypot(r.doorX - r.x, r.doorZ - r.z);
          const ownCarX = (r.x - c.pos[0]) * c.right[0] + (r.z - c.pos[2]) * c.right[2];
          r.nearDoor = r.dDoor < 2.5 && ownCarX < -1.05;
          r.doorReach = smoothstep(1.85, 0.75, r.dDoor) * r.nearDoor;
          r.doorOpen = 0;      // shut until the player opens it
          if (r.nearDoor && !r.doorPrompted) {
            r.doorPrompted = true;
            this.events.push({ type: 'doorPrompt', car: c.index });
          } else if (!r.nearDoor) {
            r.doorPrompted = false;
          }
          if (r.nearDoor && this._interactHit) {
            this._interactHit = false;
            r.auto = true; r.nearDoor = false;
            r.entryX = r.x; r.entryZ = r.z; r.entryYaw = r.yaw;
            // the even braking that stops the runner at the door (a jog's at least, a hard sprint stop at most), and
            // the pace walked up to it from a standstill
            r.autoBrake = clamp(r.speed * r.speed / (2 * Math.max(0.1, r.dDoor - 0.02)), 3.5, 10);
            r.autoCruise = Math.max(2.4, r.speed);
          }
        }
      } else if (this.time >= b.react) {
        // AI runner (or a headless run without live input): on the timetable, accelerating off the mark and pulling up
        // at the door, squaring up to the car over the last few strides
        r.state = 'run';
        const u = clamp((this.time - b.react) / Math.max(0.4, b.run), 0, 1);
        const sPos = u * u * (3 - 2 * u);
        const nx = r.startX + (r.doorX - r.startX) * sPos;
        const nz = r.startZ + (r.doorZ - r.startZ) * sPos;
        const stepX = nx - r.x, stepZ = nz - r.z;
        r.x = nx; r.z = nz;
        r.speed = Math.hypot(stepX, stepZ) / h;
        r.vx = stepX / h; r.vz = stepZ / h;
        const nextYaw = r.runYaw + wrapAngle(r.doorFaceYaw - r.runYaw) * smoothstep(0.62, 1.0, u);
        r.turnRate = wrapAngle(nextYaw - r.yaw) / h;
        r.yaw = nextYaw;
        r.dDoor = Math.hypot(r.doorX - r.x, r.doorZ - r.z);
        r.doorReach = smoothstep(0.80, 0.99, u);
        r.doorOpen = 0;
        if (u >= 1) {
          this._beginEnter(r);
          continue;
        }
      }
      const instAcc = (r.speed - prevSpeed) / h;
      r.accel += (instAcc - r.accel) * Math.min(1, h * 12);
      const stepDist = r.speed * h;
      r.dist += stepDist;
      r.phase += stepDist / strideLength(r.speed);
    }
  }

  // The runner at the door, square to the car, the left hand on the door: the climb-in starts.
  _beginEnter(r) {
    r.state = 'enter'; r.enterT = 0; r.doorOpen = 0; r.auto = false; r.nearDoor = false;
    r.x = r.doorX; r.z = r.doorZ; r.yaw = r.doorFaceYaw; r.doorReach = 1;
    r.speed = 0; r.accel = 0; r.turnRate = 0; r.vx = 0; r.vz = 0;
  }

  // Keep a runner out of every parked car's footprint (pushed out across the nearest side).
  _pushOutOfCars(r) {
    const o = this._xz || (this._xz = [0, 0]);
    for (const oc of this.cars) {
      this._modelXZ(oc, 0, 0, o);          // (the hull is centred on the model origin)
      const rx = r.x - o[0], rz = r.z - o[1];
      const carX = rx * oc.right[0] + rz * oc.right[2];
      const carZ = -(rx * oc.fwd[0] + rz * oc.fwd[2]);
      if (Math.abs(carX) >= HULL.x || Math.abs(carZ) >= HULL.z) continue;
      if (HULL.x - Math.abs(carX) < HULL.z - Math.abs(carZ)) {
        const p = Math.sign(carX || -1) * HULL.x - carX;
        r.x += oc.right[0] * p; r.z += oc.right[2] * p;
      } else {
        const p = Math.sign(carZ || 1) * HULL.z - carZ;
        r.x -= oc.fwd[0] * p; r.z -= oc.fwd[2] * p;
      }
    }
  }

  // The field two by two at the formation pace, its leader `distance` metres before the line.
  _placeRolling(distance) {
    const track = this.track, L = track.length, s0 = L - distance;
    for (let k = 0; k < this.cars.length; k++) {
      const car = this.cars[k];
      const row = k >> 1, left = (k & 1) === 0;
      const s = track.wrapS(s0 - row * ROW_GAP);
      car.ai.formD = left ? GRID_LAT : -GRID_LAT;
      car.reset(s, car.ai.formD, this.paceAt(s));
      if (car.aiActive) car.assists = AI_ASSISTS;
      car._sPrev = car.s;
      car.crossings = 0;
      car.raceDist = car.s - L;
    }
    this._updateOrder();
    this.timeToGreen = this._timeToLine(this.cars[0].s);
  }

  _initRaceState(car) {
    car.crossings = 0; car._maxCross = 0;
    car.lap = 0; car.lapsDone = 0; car.raceDist = 0;
    car.lapStart = 0; car.lastLap = 0; car.bestLap = 0; car.lapTimes = [];
    car.sector = 0; car.sectorTimes = [0, 0, 0]; car.lastSectors = [0, 0, 0]; car.bestSectors = [0, 0, 0];
    car.place = car.slot + 1; car.finished = false; car.finishTime = 0; car.finishPlace = 0;
    car.gapAhead = 0; car.gapLeader = 0; car.wrongWay = false; car.ghost = 0; car.topSpeed = 0;
    car._sPrev = 0; car._wrongT = 0; car._flipT = 0; car._markIdx = -1; car._markStart = 0;
    car.penalty = 0;
    car._marks = new Float32Array(Math.ceil((this.laps * this.track.length + 400) / MARK) + 4);
    car.bcx = 0; car.bcz = 0;
  }

  // Formation pace along the lap: slow enough for the whole two-wide pack wherever any of it is cornering.
  _buildPace() {
    const line = this.line, M = line.m, ds = line.ds, n = this.carCount;
    const base = new Float32Array(M);
    for (let i = 0; i < M; i++) {
      const s = i * ds;
      base[i] = this.paceSpeed;
      for (const l of this.lines.values()) base[i] = Math.min(base[i], 0.6 * l.speedAt(s));
    }
    const pack = this.standingStart ? this.grid[0].s - this.grid.at(-1).s : (Math.ceil(n / 2) - 1) * ROW_GAP;
    const back = Math.ceil((pack + 8) / ds), fwd = Math.ceil(8 / ds);
    const pace = new Float32Array(M);
    for (let i = 0; i < M; i++) {
      let m = 1e9;
      for (let j = -back; j <= fwd; j++) { const v = base[(i + j + M) % M]; if (v < m) m = v; }
      pace[i] = m;
    }
    for (let lap = 0; lap < 2; lap++) {
      for (let i = 0; i < M; i++) { const j = (i + 1) % M; const v = Math.sqrt(pace[i] * pace[i] + 2 * 1.6 * ds); if (v < pace[j]) pace[j] = v; }
      for (let i = M - 1; i >= 0; i--) { const j = (i + 1) % M; const v = Math.sqrt(pace[j] * pace[j] + 2 * 2.0 * ds); if (v < pace[i]) pace[i] = v; }
    }
    this.pace = pace;
    const t = this._paceTime = new Float32Array(M + 1);
    for (let i = M - 1; i >= 0; i--) t[i] = t[i + 1] + ds / pace[i];
  }
  paceAt(s) { return this.line._lerp(this.pace, s); }
  _timeToLine(s) { const f = this.track.wrapS(s) / this.line.ds, i = Math.min(this.line.m - 1, Math.floor(f)); return lerp(this._paceTime[i], this._paceTime[i + 1], f - i); }

  _placeOnGrid() {
    for (const c of this.cars) {
      const slot = this.grid[c.index];
      c.reset(slot.s, slot.d, 0, slot.yaw);
      c.raceDist = slot.s;
      c._sPrev = c.s;
      c._gridX = c.pos[0]; c._gridZ = c.pos[2];
      c.ai.formD = slot.d;
      c.ai.formSpeed = 0;
      c.ai.thrOut = c.ai.brkOut = c.ai.steerOut = 0;
      c.input.throttle = c.input.brake = c.input.steer = 0;
    }
    this._initLeMansRunners();
    this._updateOrder();
  }

  _standingFormation(h) {
    // The pace train preserves the stagger while gathering onto the line. In the last
    // 75 m each driver fans out towards their assigned box as the whole field slows.
    const L = this.track.length, remain = L - this._formationProgress;
    const lead = this.grid[0].s + this._formationProgress;
    const speed = this._formationSpeed = Math.min(this.paceAt(lead), this._formationSpeed + 1.8 * h, Math.sqrt(4 * remain));
    const ds = Math.min(speed * h, remain);
    this._formationProgress += ds;
    if (L - this._formationProgress < 0.005) {
      this._placeOnGrid();
      this._setPhase('grid');
      return;
    }
    const gridBlend = 1 - smoothstep(0, 75, Math.min(this._formationProgress, L - this._formationProgress));
    for (const c of this.cars) {
      const box = this.grid[c.index], s = box.s + this._formationProgress;
      const d = lerp(c.line.offsetAt(s), box.d, gridBlend);
      const px = c.pos[0], py = c.pos[1], pz = c.pos[2];
      const qx = c.quat[0], qy = c.quat[1], qz = c.quat[2], qw = c.quat[3];
      c.reset(s, d, speed);
      c.startPhase = true;
      c.pPos[0] = px; c.pPos[1] = py; c.pPos[2] = pz;
      c.pQuat[0] = qx; c.pQuat[1] = qy; c.pQuat[2] = qz; c.pQuat[3] = qw;
      for (const w of c.wheels) { w.pSpin = w.spin; w.spin += ds / w.radius; }
      c.raceDist = s;
    }
  }

  _gridStep(h) {
    const pl = this.player, input = this._input;
    for (const c of this.cars) { c.startPhase = true; c.savePrev(); }
    if (pl && this.control && this.lemans && pl.runner) {
      // Le Mans start: pressing W (throttle) off the start circle before lights out is a Jump-Start DSQ!
      const r = pl.runner;
      if (!r.dsq && input && (+input.throttle || 0) > 0.08) {
        r.dsq = true; r.state = 'dsq'; r.dsqClock = 0;
        const fx = -Math.sin(r.yaw), fz = -Math.cos(r.yaw);
        r.x += fx * 0.35; r.z += fz * 0.35;
        pl.disqualified = true; pl.penalty = 9999;
        this.events.push({ type: 'jumpStart', car: pl.index, dsq: true, penalty: pl.penalty });
      }
      if (r.dsq) {
        r.dsqClock += h;
        if (!pl.finished && r.dsqClock > 2.8) {
          pl.finished = true; pl.finishTime = Infinity;
          this._setPhase('finished');
        }
      }
    }
    if (pl && !this.lemans) {            // (Le Mans start: nobody is in the car yet)
      // Holding throttle primes the automatic clutch. Shift-up can release it early.
      pl.throttle = clamp(+input?.throttle || 0, 0, 1);
      if (this._earlyRelease) {
        pl.aiActive = false;
        pl.assists = pl._humanAssists;
        pl.input.keyboardSteer = !!input?.keyboardSteer;
        pl.input.throttle = pl.throttle;
        pl.input.brake = clamp(+input?.brake || 0, 0, 1);
        pl.input.steer = clamp(+input?.steer || 0, -1, 1);
        pl.input.handbrake = clamp(+input?.handbrake || 0, 0, 1);
        pl.input.boost = !!input?.boost;
        pl.step(h);
        pl.collideWalls(h);
        this._collideCars();
        for (const c of this.cars) if (c !== pl) { c.vel[0] = c.vel[1] = c.vel[2] = 0; c.angVelB[0] = c.angVelB[1] = c.angVelB[2] = 0; }
      } else {
        const target = lerp(pl.p.idleRpm, pl.p.launchRpm, pl.throttle);
        pl.rpm += (target - pl.rpm) * Math.min(1, h * 9);
        pl.engW = pl.rpm / RAD_TO_RPM;
      }
      if (!pl.penalty && Math.hypot(pl.pos[0] - pl._gridX, pl.pos[2] - pl._gridZ) > 0.08) {
        pl.penalty = 5;
        this.events.push({ type: 'jumpStart', car: pl.index, penalty: pl.penalty });
      }
    }
    if (!this.control) return;      // a client's lights and green come from the host
    this._gridElapsed += h;
    this.startLights = Math.min(5, Math.floor(this._gridElapsed));
    this.timeToGreen = this._lightsOut - this._gridElapsed;
    if (this._gridElapsed >= this._lightsOut) this._green(h);
  }

  clearEvents() { this.events.length = 0; }
  setAssists(a) { if (this.player) mergeAssists(this.player._humanAssists, a); }

  get playerControl() { const p = this.player; return !!p && this.phase === 'racing' && !p.finished; }

  // Advances the race by real time dt (seconds), applying the human input.
  step(dt, input) {
    if (dt > 0.1) dt = 0.1;
    if (this.phase === 'grid' && this.control && !this.lemans) {
      const up = !!input?.shiftUp;
      if (up && !this._prevUp && input.throttle > 0) this._earlyRelease = true;
      this._prevUp = up;
    }
    if (input && this.playerControl) {
      const onFoot = this.lemans && this.player.runner && (this.player.runner.state === 'wait' || this.player.runner.state === 'run');
      if (onFoot) {
        if (input.interact || input.shiftUp) this._interactHit = true;
      } else {
        const up = !!input.shiftUp, down = !!input.shiftDown;
        if (up && !this._prevUp) this.player.requestShift(1);
        if (down && !this._prevDown) this.player.requestShift(-1);
        this._prevUp = up; this._prevDown = down;
      }
    }
    this._input = input || null;
    this.acc += dt;
    const h = this.h;
    let steps = 0;
    while (this.acc >= h) {
      this._fixed(h);
      this.acc -= h;
      if (++steps >= 48) { this.acc = 0; break; }
    }
    this._interactHit = false;
    this.alpha = this.acc / h;
  }

  skipFormation() {
    if (this.standingStart) {
      if (this.phase === 'formation') {
        this._placeOnGrid();
        this._setPhase('grid');
        this.acc = 0; this.alpha = 0;
      }
      return;
    }
    const evStart = this.events.length;
    // (a formation lap ahead of a rolling start: straight to its last stretch, the usual run-up to the line)
    if (this.phase === 'formation' && this.start === 'formation') { this._placeRolling(560); for (const c of this.cars) c.ai.syncToCar(); }
    let guard = 0;
    while (this.phase === 'formation' && guard++ < 200000) this._fixed(this.h);
    this.events.length = evStart;
    if (this.phase === 'racing') this.events.push({ type: 'green' }, { type: 'phase', phase: 'racing' });
    this.acc = 0; this.alpha = 0;
  }

  _fixed(h) {
    if (this.standingStart && (this.phase === 'formation' || this.phase === 'grid')) {
      if (this.phase === 'grid') this._gridStep(h);
      else if (this.control) this._standingFormation(h);
      this.clock += h;
      return;
    }
    const cars = this.cars, n = cars.length;
    for (let i = 0; i < n; i++) if (!cars[i].remote) cars[i].savePrev();
    if (this.tick % this.aiDecim === 0) this._aiTick(h * this.aiDecim);
    const pl = this.player;
    if (pl && !pl.aiActive && !pl.remote) {
      const inp = pl.input, src = this._input;
      inp.keyboardSteer = !!src?.keyboardSteer;
      if (src) {
        inp.steer = +src.steer || 0; inp.throttle = +src.throttle || 0; inp.brake = +src.brake || 0; inp.handbrake = +src.handbrake || 0;
        // Shift / pad button boosts by hand; with the automatic mode on, the hybrid also deploys by itself (Car, with
        // the automatic map the AI drivers use in clear air: energy.js)
        inp.boost = !!src.boost;
      }
      else { inp.steer = 0; inp.throttle = 0; inp.brake = 0; inp.handbrake = 0; inp.boost = false; }
    }
    const sp = this.phase === 'formation' || this.phase === 'grid' || (this.standingStart && this.time < 2.5);
    if (this.lemans) this._stepLeMansRunners(h);
    for (let i = 0; i < n; i++) {
      const c = cars[i];
      if (c.remote) continue;
      c.startPhase = sp;
      if (this.lemans && c.board) {
        // the car stands until its driver is seated and fires the engine (or permanently if jump-start DSQ!)
        const inCar = c.runner ? (!c.disqualified && c.runner.state === 'away') : (this.time >= c.board.end);
        if (!inCar) { c.vel[0] = c.vel[1] = c.vel[2] = 0; c.angVelB[0] = c.angVelB[1] = c.angVelB[2] = 0; continue; }
        c.startPhase = this.time < c.board.end + 2.5;
      }
      if (this.standingStart && c.aiActive && c.ai.reaction > 0) {
        if (this.time < c.ai.reaction) continue;
        c.ai.reaction = 0;
        if (this.lemans) this._lemansDriver(c, h * this.aiDecim); else this._launchDriver(c, h * this.aiDecim);
      }
      c.step(h);
      c.collideWalls(h);
      if (c.ghost > 0) c.ghost -= h;
    }
    this._collideCars();
    if (this.control) this._timing(h);          // (a client's timing and race clock come from the host)
    this.tick++;
    this.clock += h;
    if (this.control && this.phase !== 'formation') this.time += h;
  }

  // ------------------------------------------------------------------------------------ AI / pack bookkeeping
  get _launching() {
    return this.standingStart && !this.lemans && this.phase === 'racing'
      && this.cars[this.order[0]].raceDist < this.grid[0].s + this._launchDist;
  }

  // Le Mans start, an AI driver from its place in the echelon: out of the slot on the diagonal it stands on, into the
  // lane that clears the noses of the cars still standing, and onto the racing line once the echelon is behind. It
  // does not pull out into a car already coming by, and follows whoever is ahead in the lane.
  _lemansDriver(car, dt) {
    const ai = car.ai, track = this.track, slot = this.grid[car.index], s = car.s, v = car.speed;
    const past = car.raceDist - this.grid[0].s;                     // metres beyond the front of the echelon
    if (past > 110) { car._away = true; ai.syncToCar(); ai.update(dt, this.cars); return; }
    const lane = slot.d + LEMANS.lane, inSlot = car.raceDist - slot.s < 1.5;
    ai.formD = lerp(lane, car.line.offsetAt(s), smoothstep(15, 110, past));
    let target = 0.88 * car.line.speedAt(s + v * 0.6, ai.profile);
    const lo = Math.min(car.d, ai.formD), hi = Math.max(car.d, ai.formD);
    for (const o of this.cars) {
      if (o === car) continue;
      const moving = !o.board || (o.runner ? (!o.disqualified && o.runner.state === 'away') : this.time >= o.board.end) ? Math.max(0, o.forwardSpeed) : -1;      // (-1: still standing in its slot)
      const ds = track.deltaS(s, o.s), reach = (car.p.width + o.p.width) * 0.5 + 0.45;
      if (inSlot && moving > 2 && ds < 6 && ds > -(12 + 1.4 * moving) && o.d > slot.d + 1.2 && o.d < lane + 3.2) { target = 0; break; }
      if (moving < 0 || ds <= 0 || ds > 90 || o.d < lo - reach || o.d > hi + reach) continue;
      const gap = ds - car.p.halfExtents[2] - o.p.halfExtents[2] - 2;
      target = Math.min(target, moving + Math.min(gap * 1.8, 9));
    }
    ai.formSpeed = Math.max(0, target);
    ai.launching = true;
    ai.update(dt, this.cars);
    ai.launching = false;
  }

  _launchDriver(car, dt) {
    // Hold the staggered lanes through the dense launch. Use the class speed profile
    // and leave room for the next car in the lane to brake, including a human still on the grid.
    const ai = car.ai, track = this.track, s = car.s, v = car.speed;
    let target = 0.88 * car.line.speedAt(s + v * 0.6, ai.profile);
    for (const ahead of this.cars) {
      const ds = track.deltaS(s, ahead.s);
      if (ds <= 0 || ds > 90 || Math.abs(ahead.d - ai.formD) > (car.p.width + ahead.p.width) * 0.5 + 0.45) continue;
      const gap = ds - car.p.halfExtents[2] - ahead.p.halfExtents[2] - 2;
      const aheadSpeed = Math.max(0, ahead.forwardSpeed);
      target = Math.min(target, aheadSpeed + Math.min(gap * 1.8, 9));
    }
    ai.formSpeed = Math.max(0, target);
    ai.launching = true;
    ai.update(dt, this.cars);
    ai.launching = false;
  }

  _aiTick(dt) {
    const cars = this.cars, n = cars.length, tr = this.track;
    if (this.control) this._updateOrder();
    // (remote cars are skipped throughout: their own machine drives them, and works out their tow and flags)
    // slipstream and dirty air: every car ahead within reach contributes; deficits combine as 1 - prod(1 - w)
    // (two cars ahead tow more than one, never more than the full effect); smoothed over ~0.25 s so it never steps
    const wk = this._wake || (this._wake = { tow: 0, dirty: 0 });
    for (let i = 0; i < n; i++) {
      const a = cars[i];
      if (a.remote) continue;
      let keepT = 1, keepD = 1;
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const b = cars[j];
        const noseToTail = a.p.halfExtents[2] + b.p.halfExtents[2];
        const Lc = 2 * b.p.halfExtents[2], Wc = 2 * b.p.halfExtents[0];
        const ds = tr.deltaS(a.s, b.s);
        if (ds <= noseToTail || ds > WAKE.reach * Lc + noseToTail) continue;
        wake(wk, ds - noseToTail, b.d - a.d, b.speed, a.speed, Wc, Lc);
        keepT *= 1 - wk.tow; keepD *= 1 - wk.dirty;
      }
      const kf = Math.min(1, dt / 0.25);
      a.draft += (1 - keepT - a.draft) * kf;
      a.dirtyAir = (a.dirtyAir || 0) + (1 - keepD - (a.dirtyAir || 0)) * kf;
      if (a.speed > a.topSpeed) a.topSpeed = a.speed;
    }
    // formation targets
    if (this.control && this.phase === 'formation') {
      const lead = cars[0];
      this.timeToGreen = this._timeToLine(lead.s);
      for (let k = 0; k < n; k++) {
        const c = cars[k], ai = c.ai;
        const pace = this.paceAt(c.s);
        if (k === 0) { ai.formSpeed = pace; continue; }
        const err = tr.deltaS(c.s, tr.wrapS(lead.s - (k >> 1) * ROW_GAP));       // + = behind its slot
        ai.formSpeed = clamp(pace + 0.8 * err, 0, pace + 7);
      }
    }
    // rubber band (optional)
    const pl = this.player;
    const rb = this.rubberBand;
    const launching = this._launching;
    // drivers
    for (let k = 0; k < n; k++) {
      const c = cars[k];
      if (!c.aiActive || c.remote) continue;
      const ai = c.ai;
      if (this.standingStart && ai.reaction > 0) continue;
      if (rb > 0 && pl && ai.mode === 'race') ai.pace = clamp(1 - rb * 0.03 * clamp((c.raceDist - pl.raceDist) / 400, -1, 1), 0.96, 1);   // never past the driver's own limit
      // opening corners: the pack is two-wide, so everyone leaves extra margin for the first half minute
      ai.caution = this.phase === 'racing' ? clamp(1 - (this.time - 12) / 22, 0, 1) : 0;
      if (this.lemans && !c._away) this._lemansDriver(c, dt);
      else if (launching) this._launchDriver(c, dt);
      else ai.update(dt, cars);
      if (ai.wantsRespawn && this.phase !== 'formation') this.respawn(c);
    }
    // flags and failsafes
    const fr = this._fr || (this._fr = {});
    for (let k = 0; k < n; k++) {
      const c = cars[k];
      if (c.remote) continue;
      tr.frame(c.s, fr);
      const along = c.fwd[0] * fr.tx + c.fwd[2] * fr.tz;
      if (along < -0.3 && c.speed > 3) c._wrongT += dt; else c._wrongT = 0;
      c.wrongWay = c._wrongT > 1.0;
      if (c.up[1] < 0.3) c._flipT += dt; else c._flipT = 0;
      const bad = !(c.pos[0] === c.pos[0]) || !(c.speed === c.speed) || c.pos[1] < fr.y - 6 || c.pos[1] > fr.y + 30;
      if (bad || c._flipT > 1.2) this.respawn(c);
    }
    // human position changes
    if (pl && this.phase === 'racing') {
      this._overtakeT -= dt;
      const place = pl.place;
      if (this._prevPlace && place !== this._prevPlace && this._overtakeT <= 0) {
        this._overtakeT = 0.35;
        if (place < this._prevPlace) this.events.push({ type: 'overtake', by: 'player', car: pl.index, other: this.order[place] ?? -1, place });
        else this.events.push({ type: 'overtake', by: 'ai', car: this.order[place - 2] ?? -1, other: pl.index, place });
      }
      this._prevPlace = place;
    }
    if (!this.control) return;
    // live gaps (10 Hz)
    this._gapT -= dt;
    if (this._gapT <= 0) { this._gapT = 0.1; this._updateGaps(); }
    // everyone home?
    if (!this.complete && this.finishCount > 0) {
      if (this.finishCount === n || (this.leaderFinishTime >= 0 && this.time > this.leaderFinishTime + 120)) {
        this.complete = true;
        if (this.phase !== 'finished') this._setPhase('finished');
      }
    }
  }

  _updateOrder() {
    const cars = this.cars, order = this.order;
    order.sort((a, b) => {
      const A = cars[a], B = cars[b];
      if (A.finished || B.finished) {
        if (A.finished && B.finished) return A.finishPlace - B.finishPlace;
        return A.finished ? -1 : 1;
      }
      return B.raceDist - A.raceDist;
    });
    for (let i = 0; i < order.length; i++) cars[order[i]].place = i + 1;
  }

  _timeAtDist(car, dist) {
    const f = dist / MARK, i = Math.floor(f);
    if (i < car._markStart || i + 1 > car._markIdx) return this.time - (car.raceDist - dist) / Math.max(car.speed, 15);
    const m = car._marks;
    return m[i] + (m[i + 1] - m[i]) * (f - i);
  }
  _gap(ahead, behind) {
    if (ahead.finished && behind.finished) return behind.finishTime - ahead.finishTime;
    if (behind.raceDist < 0) return (ahead.raceDist - behind.raceDist) / Math.max(behind.speed, 15);
    if (ahead.finished) return this.time - this._timeAtDist(ahead, behind.raceDist);
    return Math.max(0, this.time - this._timeAtDist(ahead, behind.raceDist));
  }
  _updateGaps() {
    const cars = this.cars, order = this.order;
    const lead = cars[order[0]];
    lead.gapAhead = 0; lead.gapLeader = 0;
    for (let i = 1; i < order.length; i++) {
      const c = cars[order[i]];
      c.gapAhead = this._gap(cars[order[i - 1]], c);
      c.gapLeader = this._gap(lead, c);
    }
  }

  // ------------------------------------------------------------------------------------ car-to-car contact
  _collideCars() {
    const cars = this.cars, n = cars.length;
    for (let i = 0; i < n; i++) {
      const c = cars[i], zc = c.p.cgLocal[2];
      c.bcx = c.pos[0] + c.fwd[0] * zc; c.bcz = c.pos[2] + c.fwd[2] * zc;
    }
    for (let i = 0; i < n; i++) {
      const A = cars[i];
      if (A.ghost > 0) continue;
      for (let j = i + 1; j < n; j++) {
        const B = cars[j];
        if (B.ghost > 0) continue;
        // a remote car is moved by its own machine; this one resolves the contact for its own car only
        if ((A.remote && B.remote) || (this.ghostHumans && (A.isPlayer || B.isPlayer))) continue;
        const dx = B.bcx - A.bcx, dz = B.bcz - A.bcz;
        const reach = Math.hypot(A.p.halfExtents[0], A.p.halfExtents[2]) + Math.hypot(B.p.halfExtents[0], B.p.halfExtents[2]);
        if (dx * dx + dz * dz > reach * reach) continue;
        const dy = B.pos[1] - A.pos[1];
        if (dy > 1.4 || dy < -1.4) continue;
        this._boxContact(A, B, dx, dz);
      }
    }
  }

  _boxContact(A, B, dx, dz) {
    const hx = A.p.halfExtents[0], hz = A.p.halfExtents[2], bx = B.p.halfExtents[0], bz = B.p.halfExtents[2];
    // horizontal axes of both boxes
    let l = Math.hypot(A.fwd[0], A.fwd[2]) || 1;
    const afx = A.fwd[0] / l, afz = A.fwd[2] / l, arx = -afz, arz = afx;
    l = Math.hypot(B.fwd[0], B.fwd[2]) || 1;
    const bfx = B.fwd[0] / l, bfz = B.fwd[2] / l, brx = -bfz, brz = bfx;
    // separating axis test over the four face normals
    let minO = 1e9, nx = 0, nz = 0;
    const axes = [afx, afz, arx, arz, bfx, bfz, brx, brz];
    for (let k = 0; k < 8; k += 2) {
      const ax = axes[k], az = axes[k + 1];
      const ra = hz * Math.abs(afx * ax + afz * az) + hx * Math.abs(arx * ax + arz * az);
      const rb = bz * Math.abs(bfx * ax + bfz * az) + bx * Math.abs(brx * ax + brz * az);
      const dist = dx * ax + dz * az;
      const o = ra + rb - Math.abs(dist);
      if (o <= 0) return;
      if (o < minO) { minO = o; const sgn = dist >= 0 ? 1 : -1; nx = sgn * ax; nz = sgn * az; }
    }
    if (this._launching) this.startContacts++;
    // contact point: mean of the corners of each box that lie inside the other
    let cx = 0, cz = 0, cnt = 0;
    for (let k = 0; k < 4; k++) {
      const sx = (k & 1) ? hx : -hx, sz = (k & 2) ? hz : -hz;
      let vx = A.bcx + arx * sx + afx * sz, vz = A.bcz + arz * sx + afz * sz;
      let rx = vx - B.bcx, rz = vz - B.bcz;
      if (Math.abs(rx * bfx + rz * bfz) <= bz + 0.02 && Math.abs(rx * brx + rz * brz) <= bx + 0.02) { cx += vx; cz += vz; cnt++; }
      const sbx = (k & 1) ? bx : -bx, sbz = (k & 2) ? bz : -bz;
      vx = B.bcx + brx * sbx + bfx * sbz; vz = B.bcz + brz * sbx + bfz * sbz;
      rx = vx - A.bcx; rz = vz - A.bcz;
      if (Math.abs(rx * afx + rz * afz) <= hz + 0.02 && Math.abs(rx * arx + rz * arz) <= hx + 0.02) { cx += vx; cz += vz; cnt++; }
    }
    if (cnt > 0) { cx /= cnt; cz /= cnt; } else { cx = A.bcx + dx * 0.5; cz = A.bcz + dz * 0.5; }
    // impulses in the yaw plane (n points from A to B)
    const mA = A.p.mass, mB = B.p.mass, IA = A.p.inertia[1], IB = B.p.inertia[1];
    const rAx = cx - A.pos[0], rAz = cz - A.pos[2], rBx = cx - B.pos[0], rBz = cz - B.pos[2];
    const wA = A.angVel[1], wB = B.angVel[1];
    const vax = A.vel[0] + wA * rAz, vaz = A.vel[2] - wA * rAx, vbx = B.vel[0] + wB * rBz, vbz = B.vel[2] - wB * rBx;
    const rvx = vax - vbx, rvz = vaz - vbz;
    const vn = rvx * nx + rvz * nz;
    if (vn > 0) {
      const rnA = rAz * nx - rAx * nz, rnB = rBz * nx - rBx * nz;
      const kn = 1 / mA + 1 / mB + rnA * rnA / IA + rnB * rnB / IB;
      const jn = 1.18 * vn / kn;
      const tx = -nz, tz = nx;
      const vt = rvx * tx + rvz * tz;
      const rtA = rAz * tx - rAx * tz, rtB = rBz * tx - rBx * tz;
      const kt = 1 / mA + 1 / mB + rtA * rtA / IA + rtB * rtB / IB;
      const mu = 0.3, jt = clamp(vt / kt, -mu * jn, mu * jn);
      const jx = nx * jn + tx * jt, jz = nz * jn + tz * jt;
      if (!A.remote) { A.vel[0] -= jx / mA; A.vel[2] -= jz / mA; A._yawImpulse(-(rnA * jn + rtA * jt) / IA); }
      if (!B.remote) { B.vel[0] += jx / mB; B.vel[2] += jz / mB; B._yawImpulse((rnB * jn + rtB * jt) / IB); }
      if (jn / mA > 0.7) this.events.push({ type: 'collision', a: A.index, b: B.index, x: cx, y: A.pos[1] + 0.25, z: cz, impulse: jn });
    }
    // push apart
    const pushA = minO * 0.85 * mB / (mA + mB), pushB = minO * 0.85 * mA / (mA + mB);
    if (!A.remote) { A.pos[0] -= nx * pushA; A.pos[2] -= nz * pushA; }
    if (!B.remote) { B.pos[0] += nx * pushB; B.pos[2] += nz * pushB; }
  }

  // ------------------------------------------------------------------------------------ timing
  _timing(step) {
    const cars = this.cars, n = cars.length, tr = this.track, L = tr.length;
    const S1 = tr.sectors[0], S2 = tr.sectors[1];
    for (let i = 0; i < n; i++) {
      const car = cars[i];
      const sPrev = car._sPrev, sNow = car.s;
      car._sPrev = sNow;
      // the race-time span of this movement: this step, or for a remote car the stamps of its last two states
      const t0 = car.remote ? car._tPrev : this.time, h = car.remote ? car._tNow - car._tPrev : step;
      car._tPrev = car._tNow;
      let ds = sNow - sPrev, crossed = 0;
      if (ds < -L * 0.5) { ds += L; crossed = 1; } else if (ds > L * 0.5) { ds -= L; crossed = -1; }
      if (crossed === 1) {
        const frac = ds > 1e-9 ? clamp((L - sPrev) / ds, 0, 1) : 0;
        if (this.phase === 'formation') {
          // The outside front-row car can cross a curved timing line just before pole at T13.
          // Keep its crossing until the leader gives the green.
          if (i !== 0) {
            car.crossings++;
            car.raceDist = (car.crossings - 1) * L + sNow;
            continue;
          }
          this._green(h * frac);
        }
        const t = Math.max(0, t0 + h * frac);
        car.crossings++;
        if (car.crossings > car._maxCross) {
          car._maxCross = car.crossings;
          if (car.crossings === 1) { car.lap = 1; if (!this.standingStart) car.lapStart = t; car.sector = 0; }
          else if (!car.finished) this._lapDone(car, t);
        }
      } else if (crossed === -1) car.crossings--;
      else if (ds > 0 && car.lap >= 1 && !car.finished) {
        if (car.sector === 0 && sPrev < S1 && sNow >= S1) this._sectorDone(car, 0, t0 + h * (S1 - sPrev) / ds);
        else if (car.sector === 1 && sPrev < S2 && sNow >= S2) this._sectorDone(car, 1, t0 + h * (S2 - sPrev) / ds);
      }
      car.raceDist = (car.crossings - 1) * L + sNow;
      if (this.phase !== 'formation') {
        const m = Math.floor(car.raceDist / MARK);
        if (m > car._markIdx && m < car._marks.length) {
          const t = t0 + h;
          for (let k = car._markIdx + 1; k <= m; k++) if (k >= 0) car._marks[k] = t;
          car._markIdx = m;
        }
      }
    }
  }

  _recordSector(car, k, st) {
    car.sectorTimes[k] = st;
    const best = !car.bestSectors[k] || st < car.bestSectors[k];
    if (best) car.bestSectors[k] = st;
    const overall = !this.bestSectors[k] || st < this.bestSectors[k];
    if (overall) this.bestSectors[k] = st;
    this.events.push({ type: 'sector', car: car.index, sector: k, time: st, best, overallBest: overall });
  }

  _sectorDone(car, k, t) {
    let st = t - car.lapStart;
    if (k === 1) st -= car.sectorTimes[0];
    this._recordSector(car, k, st);
    car.sector = k + 1;
  }

  _lapDone(car, t) {
    const lt = t - car.lapStart;
    if (car.sector === 2) this._recordSector(car, 2, lt - car.sectorTimes[0] - car.sectorTimes[1]);
    car.lastSectors[0] = car.sectorTimes[0]; car.lastSectors[1] = car.sectorTimes[1]; car.lastSectors[2] = car.sectorTimes[2];
    car.lastLap = lt; car.lapTimes.push(lt);
    const best = !car.bestLap || lt < car.bestLap;
    if (best) car.bestLap = lt;
    const overall = !this.bestLap || lt < this.bestLap;
    if (overall) { this.bestLap = lt; this.bestLapCar = car.index; }
    car.lapsDone++;
    car.lapStart = t; car.sector = 0;
    car.sectorTimes[0] = car.sectorTimes[1] = car.sectorTimes[2] = 0;
    this.events.push({ type: 'lap', car: car.index, lap: car.lapsDone, time: lt, best, overallBest: overall });
    if (car.lapsDone >= this.laps) this._finish(car, t); else car.lap = car.lapsDone + 1;
  }

  _green(dtIntoStep) {
    this.time = this.standingStart ? 0 : -dtIntoStep;
    this.timeToGreen = 0;
    this.startLights = 0;
    for (const c of this.cars) {
      if (this.standingStart) {
        const box = this.grid[c.index], tr = this.track;
        c.raceDist = box.s + tr.deltaS(box.s, c.s);
        c.crossings = c._maxCross = c.raceDist >= 0 ? 1 : 0;
        c._sPrev = c.s;
        c._markIdx = Math.floor(c.raceDist / MARK);
        c._markStart = Math.max(0, c._markIdx + 1);
      }
      if (c.crossings > 0) c._maxCross = c.crossings;
      if (this.standingStart || c.crossings > 0) { c.lap = 1; c.lapStart = 0; }
      const ai = c.ai;
      ai.mode = 'race';
      ai.syncToCar();
      // the field goes at the green as promptly as a human on the throttle can: a few hundredths, not tenths
      ai.reaction = this.lemans ? (c.isPlayer ? 0 : c.board.end)       // (the driver's timetable: see _echelon)
        : this.standingStart ? (c.isPlayer ? 0 : clamp(0.15 + 0.17 * (1 - ai.skill) + 0.06 * (ai._rand() - 0.5), 0.15, 0.35))
          : c.index === 0 ? 0 : 0.02 + ai._rand() * 0.05 * (1.25 - ai.skill);
      ai.launch = 1.5;
      if (c === this.player) this.giveControl(c);
      else if (c.isPlayer) this.setRemote(c);       // (host) its driver's machine takes it from here
    }
    this.events.push({ type: 'green' });
    this._setPhase('racing');
    this._prevPlace = this.player ? this.player.place : 0;
  }

  _finish(car, t) {
    car.finished = true; car.finishTime = t; car.finishPlace = ++this.finishCount;
    car.lap = this.laps;
    if (this.leaderFinishTime < 0) this.leaderFinishTime = t;
    this.events.push({ type: 'finish', car: car.index, place: car.finishPlace, time: t });
    car.ai.mode = 'cooldown'; car.ai.pace = 0.72;
    if (car.isPlayer) {
      this.takeOver(car);
      if (this.humans.every((c) => c.finished)) this._setPhase('finished');
    }
  }

  _setPhase(p) { if (this.phase !== p) { this.phase = p; this.events.push({ type: 'phase', phase: p }); } }

  // ------------------------------------------------------------------------------------ who drives (see NETWORK ROLES)
  // The car's state now arrives from outside: its driver's machine (host), or the host (client).
  setRemote(car) { car.remote = true; car._tPrev = car._tNow = this.time; }
  // A remote car's state was just written; t is the race time it is for. A respawned car crosses no timing lines.
  remoteMoved(car, t, respawned = false) {
    car._tNow = t;
    if (respawned) car._sPrev = car.s;
  }
  // This machine's AI drives the car (a finished car's cooldown lap, a driver who left).
  takeOver(car) {
    car.remote = false; car.aiActive = true; car.assists = AI_ASSISTS; car.allowReverse = false;
    car.ai.syncToCar();
  }
  // The person at this machine drives the car.
  giveControl(car) { car.remote = false; car.aiActive = false; car.assists = car._humanAssists; car.allowReverse = true; }

  // ------------------------------------------------------------------------------------ respawn
  respawnPlayer() { if (this.player && (this.phase === 'racing' || this.phase === 'finished')) this.respawn(this.player); }

  respawn(car) {
    const tr = this.track, line = car.line, cars = this.cars;
    let s = car.s === car.s ? car.s : 0;
    let d = 0;
    for (let attempt = 0; attempt < 9; attempt++) {
      const base = line.offsetAt(s);
      const cand = attempt % 3 === 0 ? base : attempt % 3 === 1 ? base + 3 : base - 3;
      d = clamp(cand, line.minAt(s), line.maxAt(s));
      let free = true;
      for (let j = 0; j < cars.length; j++) {
        const o = cars[j];
        if (o === car) continue;
        const ds = tr.deltaS(s, o.s);
        if (ds > -30 && ds < 14 && Math.abs(o.d - d) < 2.7) { free = false; break; }
      }
      if (free) break;
      if (attempt % 3 === 2) s = tr.wrapS(s - 14);
    }
    const v = Math.min(15, line.speedAt(s) * 0.5);
    car.reset(s, d, v);
    car._sPrev = car.s;
    car.ghost = 2.5;
    car.respawns = (car.respawns || 0) + 1;      // (so a host sees a remote car's jump as a respawn)
    car.ai.syncToCar();
    car.ai.thrOut = 0; car.ai.brkOut = 0; car.ai.steerOut = 0;
    this.events.push({ type: 'respawn', car: car.index });
  }

  // ------------------------------------------------------------------------------------ results
  // Finished cars carry real times; cars still running get a projected finish (provisional: true).
  getClassification() {
    const cars = this.cars, L = this.track.length, total = this.laps * L;
    const rows = [];
    for (const c of cars) {
      let time = c.finishTime, provisional = false;
      if (!c.finished) {
        provisional = true;
        const avg = c.raceDist > 200 && this.time > 5 ? c.raceDist / this.time : 55;
        time = this.time + Math.max(0, total - c.raceDist) / Math.max(20, avg);
      }
      rows.push({ car: c.index, laps: c.finished && !c.disqualified ? this.laps : c.lapsDone, time: c.disqualified ? Infinity : time + c.penalty, bestLap: c.bestLap, finished: c.finished && !c.disqualified, provisional, dsq: !!c.disqualified, place: 0, gap: 0 });
    }
    rows.sort((a, b) => (a.dsq !== b.dsq ? (a.dsq ? 1 : -1) : a.finished !== b.finished ? (a.finished ? -1 : 1) : a.time - b.time));
    for (let i = 0; i < rows.length; i++) { rows[i].place = i + 1; rows[i].gap = rows[i].dsq ? Infinity : rows[i].time - rows[0].time; }
    return rows;
  }
}

export { DEFAULT_ASSISTS, START_GRID_SIZE, LEMANS, startGridSlot, modelClass, Race };
