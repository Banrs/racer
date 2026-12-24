// Race manager: field setup, starts (standing, rolling, formation, Le Mans), laps/sectors/positions, collisions, events.
//
// Roles ('solo' | 'host' | 'client'):
//  - Remote cars (car.remote) are written externally; race.remoteMoved(car, t) stamps host timing.
//  - 'host': runs AI + race control; human cars turn remote at green and return to AI via takeOver() on finish/leave.
//  - 'client': simulates only race.player after giveControl(car); snapshots supply phase, clock, order, and timing.
//
// Key inputs/outputs:
//  - race.step(dt, input): fixed 1/360 s substeps; input { steer, throttle, brake, handbrake, shiftUp, shiftDown, boost, interact }.
//  - race.phase: 'formation' -> 'grid' (standing/lemans) -> 'racing' -> 'finished'; race.startLights (0..5), race.time, race.alpha.
//  - Per-car state: pose/vel/accel, rpm/gear (-1 R, 1..8), assists ({ abs, tc, sc, steerHelp: 0|1|2, autoGears, autoBoost }),
//    boostEnergy/boostActive, wheels[4], s/d, lap/lapsDone/place/raceDist/sector/gaps/finished/disqualified/ghost/remote,
//    outside (out of the circuit, beyond the barrier line) and outLeft (seconds before it is put back),
//    Le Mans board/runner (race.boardStage(car), race.doorOpen(car)).
//  - Events (race.events): phase, green, jumpStart ({ car, penalty: seconds added to its time in all, dsq? }), doorPrompt,
//    collision, wallHit, wallScrape, bottom, shift, backfire, sector, lap, overtake, finish,
//    respawn ({ car, limits: put back by the track limits }),
//    and in a timed race timeUp (the time is up: the lap the leader is on is the last) and flag ({ car, laps }).
//  - opts.tyres ({ compound: 'auto' | a compound's id, for the human cars }): every car runs the race on one set of
//    tyres that warms, wears and suits the weather or does not (sim/compound.js; car.tyres). Without it every tyre is
//    the same and stays as new.
//  - opts.drivers (per grid slot, null for none: { aggression, patience, consistency, lateBrake (0..1), wet, tyres
//    (-1..1) }, game/rivals.js): the rival at that slot races to a style of their own in place of traits drawn from
//    the seed (car.driver): how they attack and defend, how they go in the rain, how long their tyres last.
import { clamp, saturate, lerp, smoothstep, wrapAngle, mulberry32 } from '../core/math.js';
import { getTrack } from '../world/track/track.js';
import { makeCarParams, classParams, SIM_HZ, RAD_TO_RPM } from './params.js';
import { ARETE } from './arete.js';
import { Car } from './vehicle.js';
import { RacingLine } from './line.js';
import { AIDriver } from './ai.js';
import { Weather } from './weather.js';
import { COMPOUND_IDS, TYRE_FLOOR, pickCompound, fitTyres, updateTyres } from './compound.js';
import { AID_PRESETS, aidsPreset } from './aids.js';
import { ARRIVAL, doorOpenAt, strideLength } from '../world/people/rigmath.js';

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
const AI_ASSISTS = Object.freeze({ abs: 2, tc: 2, sc: 1, steerHelp: 0, autoGears: true });
const SAT_AXES = new Float64Array(8);
const SAT_DEPTH = new Float64Array(8);  // per axis of SAT_AXES: how deep the two boxes overlap along it (m), and the side B is on (+-1)
const CORNER_R = 0.2;                   // radius of a car's corners in plan (m; the bodies' own are 0.2 to 0.5)
// How much of the closing speed vn (m/s) two cars part with again: about a quarter in a nudge, where the bodywork
// springs back, under a tenth in a crash, which crushes it, and nothing while they lean on each other.
const rebound = (vn) => Math.min(1, vn / 0.3) * (0.07 + 0.18 * Math.exp(-vn / 5));
const MARK = 25;       // metres between timing marks used for live gaps
const WET_SKILL = [0.006, 0.014];   // pace a driver at home in the rain finds on a track wet through, and one who is not gives away
const TYRE_CARE = 0.15;             // how much longer a set lasts under the gentlest driver, and how much shorter under the hardest
const ROW_GAP = 14;    // formation: metres between rows (room for a flat-out launch at the green)
const GRID_LAT = 2.9;  // formation: metres either side of the centreline
const LAUNCH_DISTANCE = 300;

const START_GRID_SIZE = { slots: 20, width: 3, bracket: 0.55, stroke: 0.12 };
// Le Mans start: echelon angle (rad, nose toward the road), metres between cars along the wall, clearance of the tail
// from the wall, how far inside the far edge the drivers stand, and the lane (m left of a parked car's centre) that
// clears the noses of the cars still standing.
const LEMANS = { angle: 0.61, gap: 7.4, wallClear: 0.45, mark: 0.9, lane: 4.1 };
// A parked car's footprint for the runners (m, car frame): its half width plus a body's clearance, and half length.
const HULL = { x: 1.20, z: 2.74 };
// A driver's sprint over `dist` metres to the door: off the mark at OFF (m/s^2), the push fading toward the top speed vMax,
// then braking at HALT into the last step, still moving at ARRIVE (m/s) when the hand takes the car.
const SPRINT = { off: 7.6, halt: 6.8, arrive: 1.1 };
function sprintPlan(dist, vMax) {
  const { off, halt, arrive } = SPRINT, tau = vMax / off;
  const speed = (t) => vMax * (1 - Math.exp(-t / tau)), far = (t) => vMax * t - tau * speed(t);
  let lo = 0, hi = 20;
  for (let i = 0; i < 40; i++) {
    const t = (lo + hi) / 2, v = speed(t);
    if (far(t) + Math.max(0, v * v - arrive * arrive) / (2 * halt) < dist) lo = t; else hi = t;
  }
  return { dist, vMax, tau, peak: lo, time: lo + Math.max(0, speed(lo) - arrive) / halt };
}
// How far along it is at t (0..1).
function sprintAt(plan, t) {
  const { vMax, tau, peak, dist } = plan, on = Math.min(t, peak), v = vMax * (1 - Math.exp(-on / tau)), left = Math.min(t, plan.time) - on;
  return t >= plan.time ? 1 : clamp((vMax * on - tau * v + v * left - 0.5 * SPRINT.halt * left * left) / dist, 0, 1);
}
const STARTS = ['standing', 'rolling', 'formation', 'lemans'];
// Track limits. A car is out of the circuit once its centre is LIMIT_OUT (m) beyond the barrier line (through an
// opening onto the open ground) and back once within LIMIT_IN of it. Where a barrier stands at the car's station
// (track.barLink) the line is the barrier itself: the car is out once its centre is LIMIT_WALL_OUT beyond it (it
// went out through an opening and runs on behind the barrier; the centre of a car in front of one stays half a width
// inside) and back once LIMIT_WALL_IN inside it. Out for more than LIMIT_TIME (s) it is put back where it left; it
// may rejoin elsewhere only if that gains it no more than LIMIT_SLACK (m) over the distance it drove out there.
const LIMIT_OUT = 2, LIMIT_IN = 1, LIMIT_WALL_OUT = 0.5, LIMIT_WALL_IN = -0.5, LIMIT_TIME = 10, LIMIT_SLACK = 20;
const STALL_TIME = 0.8;    // standing start: a car still at rest this long after the green has stalled (s)
const JUMP_PENALTY = 5;      // seconds a jump start costs beyond the head start it took
// The session stays open after the winner for END_WINDOW seconds, or END_LAPS of the winner's best lap if that is longer.
const END_WINDOW = 120, END_LAPS = 1.6;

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

// The physics class (params.js) a model races in: 'f1', 'gt3', or 'lmh' for everything else.
function modelClass(model) { const c = model?.class; return c === 'f1' || c === 'gt3' ? c : 'lmh'; }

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
// The parameters a model drives with alone (the garage's figures).
const carParams = (model) => makeCarParams(classParams(modelClass(model)), physicsDims(model));

// Cars that are not their class's own have values of their own on top of it.
const OWN_PARAMS = { alpenglow_arete_gt3: ARETE };
const modelParams = (model) => makeCarParams(classParams(modelClass(model)), OWN_PARAMS[model?.id], physicsDims(model));
// Which racing line a car drives: the class's, or its own.
const lineKey = (model) => (OWN_PARAMS[model?.id] ? model.id : modelClass(model));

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
    // duration (s): a timed race. When the time is up, the lap the leader is on is the last: the leader takes the flag
    // at the line (this.flagged) and everyone else the next time they reach it, a lap or more down or not. Until
    // then this.laps is only a bound no car can reach in the time; the flag sets it to the leader's laps.
    this.duration = opts.duration > 0 ? opts.duration : 0;
    this.flagged = false;
    this.laps = this.duration ? Math.ceil(this.duration * 95 / track.length) + 1 : opts.laps ?? 3;
    const n = this.carCount = opts.carCount ?? 20;
    this.playerIndex = opts.playerSlot === undefined ? Math.min(15, n - 1) : opts.playerSlot;
    if (this.playerIndex >= n) this.playerIndex = n - 1;
    this.role = opts.role || 'solo';
    this.control = this.role !== 'client';      // runs race control: phases, the AI field, timing
    this.ghostHumans = !!opts.ghostHumans;
    const humanSlots = new Set((opts.humanSlots || []).filter((k) => k >= 0 && k < n));
    if (this.playerIndex >= 0) humanSlots.add(this.playerIndex);
    this.difficulty = opts.difficulty ?? 0.6;
    this.seed = opts.seed ?? 20261121;
    this.h = 1 / SIM_HZ;
    this.aiDecim = 4;
    this.paceSpeed = 33;
    this.formationDistance = track.formationDistance ?? 560;
    this.events = [];
    const models = Array.from({ length: n }, (_, k) => opts.models?.[k] ?? null);
    const classes = models.map(modelClass);
    const ownSlot = Math.max(this.playerIndex, 0);
    // flyingStart: { distance } (m before the line): a hotlap run-up at speed, no grid and no formation
    const f1Field = classes.includes('f1');
    let start = STARTS.includes(opts.start) ? opts.start : f1Field ? 'standing' : 'rolling';
    if (start === 'lemans' && f1Field) start = 'standing';     // (open cockpits on a grid: nobody runs to a Formula 1 car)
    if (start === 'lemans' && classes.includes('gt3')) start = 'rolling';     // (nor to a GT3 car, whose doors do not open)
    if (opts.flyingStart) start = 'rolling';
    this.start = start;
    this.lemans = start === 'lemans';
    // a grid (or the echelon) with lights; 'formation' ends on the grid only for a field with an F1 car
    this.standingStart = start === 'standing' || this.lemans || (start === 'formation' && f1Field);
    // Forward offsets mark a separate painted start on the main
    // straight. A flying lap still starts and ends at the timing line.
    this.rollingGate = opts.flyingStart || this.standingStart ? 0 : Math.max(0,track.def?.startGrid?.start ?? 0);
    // a formation lap ahead of a rolling start: the field sets off just past the line and comes round to it
    if (start === 'formation' && !this.standingStart) this.formationDistance = Math.max(this.formationDistance, track.length - (Math.ceil(n / 2) - 1) * ROW_GAP - 30);
    // On a narrow grid in a bend the rear rows must clear the apex
    // before converging on the racing line, even after pole is away.
    this.laneEnd = !this.lemans && !opts.flyingStart ? track.def?.startGrid?.laneEnd : null;
    this.startLights = 0;
    this._greenDone = false;
    this.lines = new Map();
    // Weather: the tyres' friction on this track as a share of the dry (1 = dry, about 0.8 = wet tyres in the rain).
    // It scales the tyre itself, so the racing line, the rivals' limits and the driving aids all follow it. Weather
    // that moves (sim/weather.js: showers that come and go) moves it during the race: the field is built at the
    // driest grip the race will see, and _weatherGrip() scales every tyre and moves each rival's plan toward the
    // wettest's.
    const weather = this.weather = new Weather(opts.weather, this.seed);
    this.liveGrip = weather.dynamic;
    const grip = this.grip = weather.gripHi;
    const rnd = mulberry32(this.seed);
    this._lightsOut = 5 + 0.2 + 2.8 * mulberry32(this.seed ^ 0x574a8f25)();
    const L = track.length;

    this.phase = 'formation';
    this.time = 0; this.tick = 0; this.acc = 0; this.alpha = 0;
    this.timeToGreen = 0;
    this.complete = false;
    this.finishCount = 0; this.leaderFinishTime = -1; this.endWindow = END_WINDOW;
    this.bestLap = 0; this.bestLapCar = -1; this.bestSectors = [0, 0, 0];
    this._input = null; this._prevUp = false; this._prevDown = false;
    this._gapT = 0; this._prevPlace = 0; this._overtakeT = 0;
    this.order = [];

    // ---- field
    this.cars = [];
    for (let k = 0; k < n; k++) {
      const isPlayer = humanSlots.has(k);
      const skill = clamp(1 - k / Math.max(1, n - 1) + (rnd() - 0.5) * 0.1, 0, 1);
      const aggression = 0.35 + rnd() * 0.55;
      // (the rival at this slot as a driver with a style of their own: opts.drivers)
      const who = (!isPlayer && opts.drivers?.[k]) || null;
      const lim = aiLimits(isPlayer ? 0.6 : skill, this.difficulty);
      const cls = classes[k], key = lineKey(models[k]), cp = modelParams(models[k]);
      // Use the player's model as its class representative, and the first grid entry of each other class.
      let line = this.lines.get(key);
      if (!line) {
        const representative = key === lineKey(models[ownSlot]) && k !== ownSlot ? modelParams(models[ownSlot]) : cp;
        line = new RacingLine(track, representative, grip);
        this.lines.set(key, line);
      }
      const car = new Car(track, cp, k, this.events);
      car.model = models[k];
      car.class = cls;
      car.line = line;
      car.isPlayer = isPlayer;
      car.slot = k;
      car._humanAssists = Object.assign({}, DEFAULT_ASSISTS);
      if (isPlayer && opts.assists) mergeAssists(car._humanAssists, opts.assists);
      car.assists = isPlayer ? car._humanAssists : AI_ASSISTS;
      const aiGrip = lim.grip * (cp.aiLimit.grip ?? 1);         // (the class's own cornering plan: params aiLimit)
      car.ai = new AIDriver(car, line, {
        skill: isPlayer ? 0.6 : skill, aggression: who?.aggression ?? aggression, seed: this.seed + k * 7919, grip: aiGrip, brake: lim.brake,
        // (a style's consistency is half the driver's own, half what the day's pace gives them)
        traits: who ? { patience: who.patience, lateBrake: who.lateBrake, consistency: clamp(0.5 * who.consistency + 0.5 * (0.3 + 0.55 * skill), 0, 1) } : undefined,
      });
      car.driver = who;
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
    this.line = this.cars[ownSlot].line;
    this._setGrip(this._gripNow = grip);
    // Tyres that wear (sim/compound.js): a car's grip is then the weather's share times its own tyres'.
    this.tyres = !!opts.tyres;
    // the least grip the rivals' plans are built for: the wettest the race will see, on the worst tyres they cover
    this._planLo = (this.liveGrip ? weather.gripLo : grip) * (this.tyres ? TYRE_FLOOR : 1);
    for (const line of this.lines.values()) {
      const ais = this.cars.filter((c) => c.line === line).map((c) => c.ai);
      line.setRange(ais.map((a) => a.gripK), ais.flatMap((a) => [a.brakeK, a.brakeK * a.lateK]), [grip, this._planLo]);
      // (at the least grip too, so that nothing is left to build during the race)
      for (const a of ais) { if (this._planLo < grip) a.setPlan(1); a.setPlan(0); }
    }
    this._wx = {};
    if (this.tyres) this._fitTyres(opts.tyres);
    this._wetSkill();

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
      // Surveyed bays stay inside the painted edge. A service road
      // or an open pit merge can put the next wall tens of metres
      // farther away than the parked cars either side.
      const edgeR = f.hw - f.edgeShift;
      const apron = !track.surveyRoad && track.runType[1][i] === 4 && track.wall[1][i] - edgeR > 1.2;
      const reach = c.p.halfExtents[2] * sin + c.p.halfExtents[0] * cos;
      const d = -((apron ? track.wall[1][i] - LEMANS.wallClear : edgeR - 0.3) - reach);
      // the driver's mark: across the road from the left door (about 1.3 m out from the car's centreline)
      const mark = { s: s - 1.3 * sin, d: f.hw + f.edgeShift - LEMANS.mark };
      // the timetable. Quicker drivers react, sprint and strap in a little sooner; the human's driver is one of the
      // good ones, every time (nothing to practise here yet)
      const skill = c.isPlayer ? 0.85 : c.ai.skill, luck = c.isPlayer ? 0.5 : rnd();
      const dist = Math.max(3, mark.d - d - 1.3 * cos);
      const sprint = sprintPlan(dist, 6.0 + 1.0 * skill + 0.4 * (luck - 0.5));
      const board = { ...mark, react: 0.42 - 0.2 * skill + 0.1 * luck, sprint, run: sprint.time, enter: 3.55 - 0.7 * skill + 0.5 * luck, fire: 1.3 - 0.2 * skill, end: 0 };
      board.end = board.react + board.run + board.enter + board.fire;
      c.board = board;
      return { s, d, yaw: LEMANS.angle, bar: s };
    });
  }

  // Where a car's driver is in the Le Mans start (see _echelon and _stepLeMansRunners).
  boardStage(car, out = {}) {
    const r = car.runner, st = out.stage = r ? r.state : 'away';
    out.t = st === 'away' ? 1 : st === 'enter' ? r.enterT : st === 'fire' ? r.fireT
      : st === 'run' ? clamp(1 - r.dDoor / Math.max(1, r.totalDist), 0, 1) : 0;
    return out;
  }

  // How far the driver's door stands open in the Le Mans start: shut until the driver at the door pulls it up (early
  // in 'enter'), open while climbing in, pulled shut from inside before the engine fires (see world/people/rigmath.js
  // doorOpenAt and people/rig.js).
  doorOpen(car) { return car.runner ? car.runner.doorOpen : 0; }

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
      const b = c.board, mp = this.track.toWorld(b.s, b.d);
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
        phase: 0,
        state: 'wait', enterT: 0, fireT: 0,
        ready: 0, doorOpen: 0, doorReach: 0, nearDoor: false, doorPrompted: false, auto: false, autoBrake: 6, autoCruise: 2.4,
        dsq: false, dsqClock: 0,
      };
    }
  }

  _stepLeMansDsq(c, r, h) {
    r.dsqClock += h;
    r.speed = Math.max(0, r.speed - 10 * h);
    r.accel = 0; r.turnRate = 0; r.ready = 0;
    if (!c.finished && r.dsqClock > 2.8) {
      c.finished = true; c.finishTime = Infinity; c.finishPlace = Infinity;
      this._updateOrder();
      this.startLights = 0; this._setPhase('finished');
    }
  }

  // Step all live Le Mans runners (human player controlled live with WASD + E to open door; AI runs same kinematics).
  _stepLeMansRunners(h) {
    const src = this._input;
    for (const c of this.cars) {
      const r = c.runner, b = c.board;
      if (r.state === 'away') continue;
      if (c.remote && (c.speed > 0.5 || Math.hypot(c.pos[0] - (c._gridX ?? c.pos[0]), c.pos[2] - (c._gridZ ?? c.pos[2])) > 0.6)) {
        r.state = 'away'; r.doorOpen = 0; r.speed = 0; r.accel = 0; r.turnRate = 0;
        continue;
      }
      this._doorAnchor(c, r);      // (in case the car was nudged)

      const humanLive = c.isPlayer && !c.aiActive && !c.remote && src !== null;
      if (r.state === 'enter') {
        r.enterT = Math.min(1, r.enterT + h / Math.max(0.5, b.enter));
        r.doorOpen = doorOpenAt('enter', r.enterT);
        if (r.enterT >= 1) { r.state = 'fire'; r.fireT = 0; }
        continue;
      }
      if (r.state === 'fire') {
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
          else if (targetSpeed > r.speed) a = Math.min(SPRINT.off * (1 - 0.92 * r.speed / vMax), (targetSpeed - r.speed) / Math.max(0.05, h));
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
        const t = this.time - b.react, u = clamp(t / b.run, 0, 1), sPos = sprintAt(b.sprint, t);
        const nx = r.startX + (r.doorX - r.startX) * sPos;
        const nz = r.startZ + (r.doorZ - r.startZ) * sPos;
        const stepX = nx - r.x, stepZ = nz - r.z;
        r.x = nx; r.z = nz;
        r.speed = Math.hypot(stepX, stepZ) / h;
        r.vx = stepX / h; r.vz = stepZ / h;
        const nextYaw = r.runYaw + wrapAngle(r.doorFaceYaw - r.runYaw) * smoothstep(0.66, 1.0, u);
        r.turnRate = wrapAngle(nextYaw - r.yaw) / h;
        r.yaw = nextYaw;
        r.dDoor = Math.hypot(r.doorX - r.x, r.doorZ - r.z);
        r.doorReach = smoothstep(1.7, 0.25, r.dDoor);
        r.doorOpen = 0;
        if (u >= 1) {
          this._beginEnter(r);
          continue;
        }
      }
      const instAcc = (r.speed - prevSpeed) / h;
      r.accel += (instAcc - r.accel) * Math.min(1, h * 12);
      r.phase += r.speed * h / strideLength(r.speed);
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
    const track = this.track, L = track.length, s0 = L + this.rollingGate - distance;
    const lateral = Math.min(GRID_LAT,track.def?.startGrid?.lateral ?? GRID_LAT);
    for (let k = 0; k < this.cars.length; k++) {
      const car = this.cars[k];
      const row = k >> 1, left = (k & 1) === 0;
      const s = track.wrapS(s0 - row * ROW_GAP);
      car.ai.formD = left ? lateral : -lateral;
      car.reset(s, car.ai.formD, this.paceAt(s));
      if (car.aiActive) car.assists = AI_ASSISTS;
      car._sPrev = car.s;
      car.crossings = s0 - row * ROW_GAP >= L ? 1 : 0;
      car.raceDist = (car.crossings-1)*L + car.s;
    }
    this._updateOrder();
    this.timeToGreen = this._timeToStart(this.cars[0].s);
  }

  _initRaceState(car) {
    car.crossings = 0; car._maxCross = 0;
    car.lap = 0; car.lapsDone = 0; car.raceDist = 0;
    car.lapStart = 0; car.lastLap = 0; car.bestLap = 0; car.lapTimes = [];
    car.sector = 0; car.sectorTimes = [0, 0, 0]; car.lastSectors = [0, 0, 0]; car.bestSectors = [0, 0, 0];
    car.place = car.slot + 1; car.finished = false; car.finishTime = 0; car.finishPlace = 0;
    car.gapAhead = 0; car.gapLeader = 0; car.wrongWay = false; car.ghost = 0; car.topSpeed = 0;
    car._sPrev = 0; car._wrongT = 0; car._flipT = 0; car._markIdx = -1; car._markStart = 0;
    car.outside = false; car.outLeft = 0; car._outT = 0; car._outDist = 0; car._outS = 0;
    car.penalty = 0; car._sGood = 0;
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

  _timeToStart(s) {
    if (!this.rollingGate) return this._timeToLine(s);
    const remaining = this._timeToLine(s) - this._timeToLine(this.rollingGate);
    return remaining + (s > this.rollingGate ? this._paceTime[0] : 0);
  }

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
    const v0 = this._formationSpeed;
    const speed = this._formationSpeed = Math.min(this.paceAt(lead), v0 + 1.8 * h, Math.sqrt(4 * remain));
    const pull = clamp(0.12 + 0.3 * (speed - v0) / (1.8 * h), 0, 0.5);      // the throttle that goes with it, to be heard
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
      // the wheels turned into the road's bend (steer: + = right, the curvature + = left), the same all through a step
      const steer = -Math.atan(c.p.wheelbase * c._frame.k);
      c.steerAngle = steer; c.steer = clamp(steer / c.p.steerLock, -1, 1); c.throttle = pull;
      for (const w of c.wheels) { w.pSpin = w.spin; w.spin += ds / w.radius; if (w.front) w.steer = w.pSteer = steer; }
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
        this._updateOrder();
        this.events.push({ type: 'jumpStart', car: pl.index, dsq: true, penalty: 0 });
      }
      // (disqualified: the start procedure stops here, so the session goes grid -> finished with no green)
      if (r.dsq) { this._stepLeMansDsq(pl, r, h); return; }
    }
    if (pl && !this.lemans) {            // (Le Mans start: nobody is in the car yet)
      // Holding throttle primes the automatic clutch. Shift-up can release it early.
      pl.throttle = clamp(+input?.throttle || 0, 0, 1);
      if (this._earlyRelease) {
        pl.aiActive = false;
        pl.assists = pl._humanAssists;
        this._applyInput(pl, input);
        pl.step(h);
        pl.collideWalls(h);
        this._collideCars();
        for (const c of this.cars) if (c !== pl) {
          c.vel[0] = c.vel[1] = c.vel[2] = 0; c.angVelB[0] = c.angVelB[1] = c.angVelB[2] = 0; c.angVel[0] = c.angVel[1] = c.angVel[2] = 0;
          const loc = c._loc; this.track.vehiclePosition(c.pos[0], c.pos[2], c.trackHint, loc);
          c.trackHint = loc.i; c.s = c._sPrev = loc.s; c.d = loc.d;
        }
      } else {
        const target = lerp(pl.p.idleRpm, pl.p.launchRpm, pl.throttle);
        pl.rpm += (target - pl.rpm) * Math.min(1, h * 9);
        pl.engW = pl.rpm / RAD_TO_RPM;
      }
      // A jump start costs JUMP_PENALTY on top of its head start: the time from the car's last moment at rest to the
      // green (to the millisecond), so leaving early never pays.
      const toGreen = this.control ? this._lightsOut - this._gridElapsed : this.timeToGreen;
      if (pl.speed < 0.05) this._restToGreen = toGreen;
      if (!pl.penalty && Math.hypot(pl.pos[0] - pl._gridX, pl.pos[2] - pl._gridZ) > 0.08) {
        pl.penalty = JUMP_PENALTY + Math.round(Math.max(0, this._restToGreen ?? toGreen) * 1000) / 1000;
        this.events.push({ type: 'jumpStart', car: pl.index, penalty: pl.penalty });
      }
    }
    // Le Mans start: the drivers crouch into the start, each in their own time, as the lights come on
    if (this.lemans) for (const { runner: r, index } of this.cars) r.ready = clamp(r.ready + (this.startLights > (index * 7 % 5) * 0.6 ? 2.2 : -2.2) * h, 0, 1);
    if (!this.control) return;      // a client's lights and green come from the host
    this._gridElapsed += h;
    this.startLights = Math.min(5, Math.floor(this._gridElapsed));
    this.timeToGreen = this._lightsOut - this._gridElapsed;
    if (this._gridElapsed >= this._lightsOut) this._green(h);
  }

  // The human's controls onto their car (all released without input). Car.step clamps each channel. Shift / pad button
  // boosts by hand; with the automatic mode on, the hybrid also deploys by itself (Car._autoDeploy, the AI's map).
  _applyInput(car, src) {
    const inp = car.input;
    inp.keyboardSteer = !!src?.keyboardSteer;
    inp.steer = +src?.steer || 0; inp.throttle = +src?.throttle || 0; inp.brake = +src?.brake || 0;
    inp.handbrake = +src?.handbrake || 0; inp.boost = !!src?.boost;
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
      const up = !!input.shiftUp, down = !!input.shiftDown;
      const onFoot = this.lemans && this.player.runner && (this.player.runner.state === 'wait' || this.player.runner.state === 'run');
      if (onFoot) {
        if (input.interact || (up && !this._prevUp)) this._interactHit = true;
      } else {
        if (up && !this._prevUp) this.player.requestShift(1);
        if (down && !this._prevDown) this.player.requestShift(-1);
      }
      this._prevUp = up; this._prevDown = down;
    }
    this._input = input || null;
    this.acc += dt;
    const h = this.h;
    if (this.acc >= h) {
      do { this._fixed(h); this.acc -= h; } while (this.acc >= h);
      this._interactHit = false;
    }
    this.alpha = this.acc / h;
  }

  // Straight to the start: the grid and its lights, or the green of a rolling start. Only the formation can be skipped.
  skipFormation() {
    if (this.phase !== 'formation') return;
    if (this.standingStart) {
      this._placeOnGrid();
      this._setPhase('grid');
      this.acc = 0; this.alpha = 0;
      return;
    }
    const evStart = this.events.length;
    // (straight to the last stretch: the whole run-up at once takes up to a second)
    if (this.cars[0].raceDist < this.rollingGate - 90) { this._placeRolling(90); for (const c of this.cars) c.ai.syncToCar(); }
    let guard = 0;
    while (this.phase === 'formation' && guard++ < 200000) this._fixed(this.h);
    this.events.length = evStart;
    if (this.phase === 'racing') this.events.push({ type: 'green' }, { type: 'phase', phase: 'racing' });
    this.acc = 0; this.alpha = 0;
  }

  _fixed(h) {
    if (this.standingStart && (this.phase === 'formation' || this.phase === 'grid' || (this.phase === 'finished' && !this._greenDone))) {
      if (this.phase === 'grid') this._gridStep(h);
      else if (this.phase === 'formation' && this.control) this._standingFormation(h);
      return;
    }
    const cars = this.cars, n = cars.length;
    for (let i = 0; i < n; i++) {
      const c = cars[i];
      if (c.remote) continue;
      if (!this._sound(c)) this.respawn(c);
      c.savePrev();
    }
    if (this.tick % this.aiDecim === 0) this._aiTick(h * this.aiDecim);
    const pl = this.player;
    if (pl && !pl.aiActive && !pl.remote) this._applyInput(pl, this._input);
    const sp = this.phase === 'formation' || this.phase === 'grid' || (this.standingStart && this.time < 2.5);
    if (this.liveGrip || this.tyres) this._weatherGrip(this.tick % this.aiDecim ? -1 : (this.tick / this.aiDecim) % n);
    if (this.lemans) this._stepLeMansRunners(h);
    for (let i = 0; i < n; i++) {
      const c = cars[i];
      if (c.remote) continue;
      c.startPhase = sp;
      if (this.lemans && c.board) {
        // the car stands until its driver is seated and fires the engine
        const inCar = c.runner.state === 'away';
        if (!inCar) { c.vel[0] = c.vel[1] = c.vel[2] = 0; c.angVelB[0] = c.angVelB[1] = c.angVelB[2] = 0; continue; }
        c.startPhase = this.time < c.board.end + 2.5;
      }
      if (this.standingStart && c.aiActive && c.ai.reaction > 0) {
        if (this.time < c.ai.reaction) continue;
        c.ai.reaction = 0;
        this._startDriver(c, h * this.aiDecim, this.lemans);
      }
      c.step(h);
      c.collideWalls(h);
      if (!this._sound(c)) this.respawn(c);      // (before any other car can read it)
      // (put back on the road: solid again after a moment, but not while inside another car)
      if (c.ghost > 0 && (c.ghost -= h) <= 0 && this._inside(c)) c.ghost = 0.25;
    }
    this._collideCars();
    if (this.tyres && this.tick % this.aiDecim === 0 && this.phase !== 'formation') this._tyreTick(h * this.aiDecim);
    if (this.control) this._timing(h);          // (a client's timing and race clock come from the host)
    this.tick++;
    if (this.control && this.phase !== 'formation') this.time += h;
  }

  // True while every number of the car's rigid-body state is one (and notes the station: car._sGood). A car whose
  // integration blew up is put back at the last station it was sound at (respawn).
  _sound(c) {
    const p = c.pos, v = c.vel, q = c.quat, w = c.angVelB;
    if (!Number.isFinite(p[0] + p[1] + p[2] + v[0] + v[1] + v[2] + q[0] + q[1] + q[2] + q[3] + w[0] + w[1] + w[2] + c.s + c.d)) return false;
    c._sGood = c.s;
    return true;
  }

  // ------------------------------------------------------------------------------------ weather that moves
  // Every tyre in the race (and each class's racing line, whose representative may be a car of its own) at a share g
  // of its dry friction.
  _setGrip(g) {
    for (const { tire, p } of [...this.cars, ...this.lines.values()]) { tire.mu = p.tire.mu * g; tire.wet = g; }
  }

  // The grip of the moment into every tyre (the weather's) and into each rival's plan: the weather's share times the
  // car's own tyres' (car.tyres.k), as a place between the least and the most the plans were built for.
  // turn: the car whose plan may move in this step (undefined: every car's), for a plan takes long to work out.
  _weatherGrip(turn) {
    if (this.liveGrip) {
      const g = this.weather.gripAt(this.time);
      if (Math.abs(g - this._gripNow) >= 1e-4) { this._gripNow = g; this._setGrip(g); this._wetSkill(); }
    }
    const g = this._gripNow, lo = this._planLo, span = this.grip - lo;
    for (const c of this.cars) {
      const ai = c.ai, ty = c.tyres;
      const e = ty ? g * ty.k : g, low = 1 - clamp((e - lo) / span, 0, 1);
      // (tyres with less grip than the slowest plan covers, as slicks have in the rain: the whole plan slows)
      if (ty) ai.setTyres(ty.k, e < lo ? Math.sqrt(e / lo) : 1);
      // (a plan moves with 0.003 of grip or more: a storm's gusts, less than that between them, leave it alone)
      if (turn !== undefined && (c.index !== turn || c.remote || !c.aiActive)) continue;
      if (low !== ai.low && (Math.abs(low - ai.low) * span >= 0.003 || low === 0 || low === 1)) ai.setPlan(low);
    }
  }

  // ------------------------------------------------------------------------------------ tyres that wear
  // A driver's way with a wet track (opts.drivers wet, -1..1) into the pace they hold against their speed plan: a
  // rain master finds up to WET_SKILL[0] as the water rises, a fair-weather driver backs off by up to WET_SKILL[1].
  _wetSkill() {
    const water = this.weather.sample(this.time, this._wx).water;
    for (const c of this.cars) if (c.driver) c.ai.wetPace = 1 + (c.driver.wet > 0 ? WET_SKILL[0] : WET_SKILL[1]) * c.driver.wet * water;
  }

  // One set per car for the race: a human's as asked (o.compound: a compound's id, or 'auto'), a rival's by its own
  // reckoning of the race's length, its pace and the forecast (pickCompound), a little differently from car to car.
  _fitTyres(o) {
    const W = this.weather, wx = this._wx, std = this.track.def?.laps ?? 3, noise = mulberry32((this.seed ^ 0x7e57a11) >>> 0);
    const water = (t) => W.sample(t, wx).water;
    for (const c of this.cars) {
      // (a driver's lap over the lap its plan adds up to: game/trial.js MEDAL_PACE)
      const lapSeconds = 1.09 * c.line.lapTime(c.ai.profile), stdSeconds = std * lapSeconds, raceSeconds = this.duration || this.laps * lapSeconds;
      const id = c.isPlayer && COMPOUND_IDS.includes(o.compound) ? o.compound
        : pickCompound({ raceSeconds, stdSeconds, difficulty: this.difficulty, water, noise: c.isPlayer ? null : () => (noise() - 0.5) * 0.008 });
      fitTyres(c, id, { stdSeconds, raceSeconds, lapSeconds, length: this.track.length });
      if (c.driver) c.tyres.lifeS *= 1 + TYRE_CARE * c.driver.tyres;      // (how a set lasts under this driver)
    }
  }

  _tyreTick(dt) {
    const water = this.weather.sample(this.time, this._wx).water;
    for (const c of this.cars) {
      if (c.remote || (c.board && c.runner.state !== 'away')) continue;     // (a Le Mans car still waiting for its driver)
      updateTyres(c, dt, water);
    }
  }

  // ------------------------------------------------------------------------------------ AI / pack bookkeeping
  get _launching() {
    return this.standingStart && !this.lemans && this.phase === 'racing'
      && this.cars[this.order[0]].raceDist < this.grid[0].s + this._launchDist;
  }

  // Standing / Le Mans launch guidance: hold lane (or echelon exit lane) and leave room for cars ahead.
  _startDriver(car, dt, lemans) {
    const ai = car.ai, track = this.track, s = car.s, v = car.speed;
    let slot = null, lane = 0, inSlot = false;
    if (lemans) {
      slot = this.grid[car.index];
      const past = car.raceDist - this.grid[0].s;
      if (past > 110) { car._away = true; ai.syncToCar(); ai.update(dt, this.cars); return; }
      lane = slot.d + LEMANS.lane; inSlot = car.raceDist - slot.s < 1.5;
      ai.formD = lerp(lane, car.line.offsetAt(s), smoothstep(15, 110, past));
    }
    let target = 0.88 * car.line.speedAt(s + v * 0.6, ai.profile);
    const lo = lemans ? Math.min(car.d, ai.formD) : ai.formD, hi = lemans ? Math.max(car.d, ai.formD) : ai.formD;
    for (const o of this.cars) {
      if (o === car) continue;
      const moving = !lemans || !o.board || o.runner.state === 'away' ? Math.max(0, o.forwardSpeed) : -1;
      const ds = track.deltaS(s, o.s), reach = (car.p.width + o.p.width) * 0.5 + 0.45;
      if (inSlot && moving > 2 && ds < 6 && ds > -(12 + 1.4 * moving) && o.d > slot.d + 1.2 && o.d < lane + 3.2) { target = 0; break; }
      if (moving < 0 || ds <= 0 || ds > 90 || o.d < lo - reach || o.d > hi + reach) continue;
      // standing start: the car ahead in this lane has not got away. No closing up behind it in the lane: out of the
      // launch and round it, as round any car stopped on the road.
      if (!lemans && o.speed < 1 && this.time > STALL_TIME) { car._away = true; ai.syncToCar(); ai.update(dt, this.cars); return; }
      const gap = ds - car.p.halfExtents[2] - o.p.halfExtents[2] - 2;
      target = Math.min(target, moving + Math.min(gap * 1.8, 9));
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
        // (a car whose state is not a number leaves no wake)
        if (!(ds > noseToTail) || ds > WAKE.reach * Lc + noseToTail || !Number.isFinite(b.d + b.speed)) continue;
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
      this.timeToGreen = this._timeToStart(lead.s);
      for (let k = 0; k < n; k++) {
        const c = cars[k], ai = c.ai;
        const pace = this.paceAt(c.s);
        if (k === 0) { ai.formSpeed = pace; continue; }
        const err = tr.deltaS(c.s, tr.wrapS(lead.s - (k >> 1) * ROW_GAP));       // + = behind its slot
        ai.formSpeed = clamp(pace + 0.8 * err, 0, pace + 7);
      }
    }
    const pl = this.player;
    const launching = this._launching;
    // drivers
    for (let k = 0; k < n; k++) {
      const c = cars[k];
      if (!c.aiActive || c.remote) continue;
      const ai = c.ai;
      if (this.standingStart && ai.reaction > 0) continue;
      // opening corners: the pack is two-wide, so everyone leaves extra margin for the first half minute
      ai.caution = this.phase === 'racing' ? clamp(1 - (this.time - 12) / 22, 0, 1) : 0;
      if (this.lemans && !c._away) this._startDriver(c, dt, true);
      else if ((launching || (c._holdLane && c.raceDist < this.laneEnd)) && !c._away) {
        this._startDriver(c, dt, false);
        c._inLaunch = !c._away;
      } else if (c._holdLane || c._inLaunch) {      // the launch is over: from where the car is, back to the line
        c._holdLane = c._inLaunch = false;
        ai.syncToCar();
        ai.update(dt, this.cars);
      }
      else ai.update(dt, cars);
      if (ai.wantsRespawn && this.phase !== 'formation') this.respawn(c);
    }
    // flags and failsafes
    const fr = this._fr || (this._fr = {}), gs = this._gs || (this._gs = {});
    for (let k = 0; k < n; k++) {
      const c = cars[k];
      if (c.remote) continue;
      tr.frame(c.s, fr);
      // A pit return can be almost parallel to the opposite side of
      // a hairpin. Check the direction of the lane the driver is on.
      const inLane = Math.abs(c.d-fr.edgeShift)>fr.hw && tr.surveyRoad?.pitAt(c.pos[0],c.pos[2],gs);
      const dir = inLane ? gs : fr;
      const along = c.fwd[0] * dir.tx + c.fwd[2] * dir.tz;
      if (along < -0.3 && c.speed > 3) c._wrongT += dt; else c._wrongT = 0;
      c.wrongWay = c._wrongT > 1.0;
      if (c.up[1] < 0.3) c._flipT += dt; else c._flipT = 0;
      // fallen through the ground or flung far above it: the ground under the car, which off the circuit (out
      // through an opening, on a hillside) can lie well below or above the road at the nearest station
      let bad = !(c.pos[0] === c.pos[0]) || !(c.pos[2] === c.pos[2]) || !(c.speed === c.speed);
      if (!bad) { const y = tr.ground(c.pos[0], c.pos[2], c.trackHint, gs).y; bad = c.pos[1] < y - 6 || c.pos[1] > y + 30; }
      if (bad || c._flipT > 1.2) this.respawn(c);
    }
    this._limits(dt);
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
    if (this.duration && !this._timeUp && this.time >= this.duration) { this._timeUp = true; this.events.push({ type: 'timeUp' }); }
    // live gaps (10 Hz)
    this._gapT -= dt;
    if (this._gapT <= 0) { this._gapT = 0.1; this._updateGaps(); }
    // everyone home?
    if (!this.complete && this.finishCount > 0) {
      if (this.finishCount === n || (this.leaderFinishTime >= 0 && this.time > this.leaderFinishTime + this.endWindow)) {
        this.complete = true;
        if (this.phase !== 'finished') this._setPhase('finished');
      }
    }
  }

  _updateOrder() {
    const cars = this.cars, order = this.order;
    order.sort((a, b) => {
      const A = cars[a], B = cars[b];
      if (A.disqualified !== B.disqualified) return A.disqualified ? 1 : -1;
      if (A.finished || B.finished) {
        // (a timed race: a car that took the flag a lap down is behind one still on the leader's lap)
        if (this.duration) { const d = this._flagLaps(B) - this._flagLaps(A); if (d) return d; }
        if (A.finished && B.finished) return A.finishPlace - B.finishPlace;
        return A.finished ? -1 : 1;
      }
      return B.raceDist - A.raceDist;
    });
    for (let i = 0; i < order.length; i++) cars[order[i]].place = i + 1;
  }

  // the laps a car has when it takes the flag: a car still running finishes the lap it is on
  _flagLaps(c) { return c.finished ? c.lapsDone : Math.min(c.lapsDone + 1, this.laps); }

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
    for (const c of cars) {
      this._centre(c);
      if (c._hitT > 0 && (!c.remote || (c._hitT -= this.h) <= 0)) { c._hitT = 0; c._hitX = c._hitZ = c._hitW = 0; }
    }
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (this._near(cars[i], cars[j])) this._boxContact(cars[i], cars[j]);
  }

  // The centre of the car's box in plan (bcx, bcz). A client has the other machines' cars at the end of the frame
  // already, so they are taken back by the time this step still has to go to it (_lag, s).
  _centre(c) {
    const z = c.p.cgLocal[2], lag = c._lag = c.remote && !this.control ? Math.max(0, this.acc - this.h) : 0;
    c.bcx = c.pos[0] - c.vel[0] * lag + c.fwd[0] * z; c.bcz = c.pos[2] - c.vel[2] * lag + c.fwd[2] * z;
  }

  // True for two cars that can touch and stand close enough to. (A car whose state is not a number touches nothing:
  // another machine's, this one's are put back before this. A remote car is moved by its own machine; this one
  // resolves the contact for its own car only.)
  _near(A, B) {
    if (A === B || A.ghost > 0 || B.ghost > 0 || (A.remote && B.remote) || (this.ghostHumans && (A.isPlayer || B.isPlayer))) return false;
    const dx = B.bcx - A.bcx, dz = B.bcz - A.bcz, dy = B.pos[1] - A.pos[1], reach = A.p.reach + B.p.reach;
    return dx * dx + dz * dz <= reach * reach && Math.abs(dy) <= 1.4
      && Number.isFinite(A.vel[0] + A.vel[2] + A.angVel[1] + B.vel[0] + B.vel[2] + B.angVel[1]);
  }

  // True while car c's box overlaps in plan that of another car it can touch.
  _inside(c) {
    this._centre(c);
    return this.cars.some((o) => { this._centre(o); return this._near(c, o) && this._boxContact(c, o, true); });
  }

  // Resolves the contact of two boxes, or with test only says whether they overlap.
  _boxContact(A, B, test = false) {
    const dx = B.bcx - A.bcx, dz = B.bcz - A.bcz;
    const hx = A.p.halfExtents[0], hz = A.p.halfExtents[2], bx = B.p.halfExtents[0], bz = B.p.halfExtents[2];
    // horizontal axes of both boxes
    let l = Math.hypot(A.fwd[0], A.fwd[2]) || 1;
    const afx = A.fwd[0] / l, afz = A.fwd[2] / l, arx = -afz, arz = afx;
    l = Math.hypot(B.fwd[0], B.fwd[2]) || 1;
    const bfx = B.fwd[0] / l, bfz = B.fwd[2] / l, brx = -bfz, brz = bfx;
    // separating axis test over the four face normals
    let minO = 1e9, nx = 0, nz = 0, kf = 0;
    SAT_AXES[0] = afx; SAT_AXES[1] = afz; SAT_AXES[2] = arx; SAT_AXES[3] = arz;
    SAT_AXES[4] = bfx; SAT_AXES[5] = bfz; SAT_AXES[6] = brx; SAT_AXES[7] = brz;
    for (let k = 0; k < 8; k += 2) {
      const ax = SAT_AXES[k], az = SAT_AXES[k + 1];
      const ra = hz * Math.abs(afx * ax + afz * az) + hx * Math.abs(arx * ax + arz * az);
      const rb = bz * Math.abs(bfx * ax + bfz * az) + bx * Math.abs(brx * ax + brz * az);
      const dist = dx * ax + dz * az;
      const o = ra + rb - Math.abs(dist);
      if (o <= 0) return false;
      const sgn = dist >= 0 ? 1 : -1;
      SAT_DEPTH[k] = o; SAT_DEPTH[k + 1] = sgn;
      if (o < minO) { minO = o; nx = sgn * ax; nz = sgn * az; kf = k & 4; }
    }
    // corner on corner, the cars about parallel or square to each other: the corners are round, so a few centimetres
    // of overlap glance off (or miss) where two sharp boxes would meet head on. (kf: the axes of the box whose face it is)
    const square = Math.max(Math.abs(afx * bfx + afz * bfz), Math.abs(afx * brx + afz * brz));
    const r2 = 2 * CORNER_R * saturate((square - 0.94) / 0.04), qf = r2 - SAT_DEPTH[kf], qr = r2 - SAT_DEPTH[kf + 2];
    if (qf > 0 && qr > 0) {
      const q = Math.hypot(qf, qr);
      if (q >= r2) return false;
      const f = qf * SAT_DEPTH[kf + 1] / q, g = qr * SAT_DEPTH[kf + 3] / q;
      nx = f * SAT_AXES[kf] + g * SAT_AXES[kf + 2]; nz = f * SAT_AXES[kf + 1] + g * SAT_AXES[kf + 3];
      minO = r2 - q;
    }
    if (test) return true;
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
    const rAx = cx - A.pos[0] + A.vel[0] * A._lag, rAz = cz - A.pos[2] + A.vel[2] * A._lag;
    const rBx = cx - B.pos[0] + B.vel[0] * B._lag, rBz = cz - B.pos[2] + B.vel[2] * B._lag;
    const wA = A.angVel[1], wB = B.angVel[1];
    const vax = A.vel[0] + wA * rAz, vaz = A.vel[2] - wA * rAx, vbx = B.vel[0] + wB * rBz, vbz = B.vel[2] - wB * rBx;
    let rvx = vax - vbx, rvz = vaz - vbz;
    // (another machine's car does not show its share of a hit until its driver's machine answers: count it here, or
    // every step would give the same hit again)
    if (A._hitT > 0) { rvx += A._hitX + A._hitW * rAz; rvz += A._hitZ - A._hitW * rAx; }
    if (B._hitT > 0) { rvx -= B._hitX + B._hitW * rBz; rvz -= B._hitZ - B._hitW * rBx; }
    const vn = rvx * nx + rvz * nz;
    if (vn > 0) {
      const rnA = rAz * nx - rAx * nz, rnB = rBz * nx - rBx * nz;
      const kn = 1 / mA + 1 / mB + rnA * rnA / IA + rnB * rnB / IB;
      const jn = (1 + rebound(vn)) * vn / kn;
      const tx = -nz, tz = nx;
      const rtA = rAz * tx - rAx * tz, rtB = rBz * tx - rBx * tz;
      const kt = 1 / mA + 1 / mB + rtA * rtA / IA + rtB * rtB / IB;
      // (the sliding speed the normal impulse leaves, which turns both cars: friction stops that at most, so the pair
      // never adds energy)
      const vt = rvx * tx + rvz * tz - jn * (rnA * rtA / IA + rnB * rtB / IB);
      const mu = 0.3, jt = clamp(vt / kt, -mu * jn, mu * jn);
      const jx = nx * jn + tx * jt, jz = nz * jn + tz * jt;
      if (!A.remote) { A.vel[0] -= jx / mA; A.vel[2] -= jz / mA; A._yawImpulse(-(rnA * jn + rtA * jt) / IA); }
      else this._owe(A, -jx / mA, -jz / mA, -(rnA * jn + rtA * jt) / IA);
      if (!B.remote) { B.vel[0] += jx / mB; B.vel[2] += jz / mB; B._yawImpulse((rnB * jn + rtB * jt) / IB); }
      else this._owe(B, jx / mB, jz / mB, (rnB * jn + rtB * jt) / IB);
      if (jn / mA > 0.7) this.events.push({ type: 'collision', a: A.index, b: B.index, x: cx, y: A.pos[1] + 0.25, z: cz, impulse: jn });
    }
    // a person's car that rubs: sparks and sound as along a wall, as often as there (every 0.045 s), softer for the
    // bodywork (raised by the machine that moves the car only, so nobody gets it twice)
    const slide = Math.abs(rvz * nx - rvx * nz), own = A.isPlayer && !A.remote ? A : B.isPlayer && !B.remote ? B : null;
    if (own && slide > 2 && !(this.control && (A.remote || B.remote)) && !(own._rubT > this.tick)) {
      own._rubT = this.tick + 16;
      this.events.push({ type: 'wallScrape', car: own.index, x: cx, y: A.pos[1] + 0.1, z: cz, speed: 6 * slide });
    }
    // push apart
    const pushA = minO * 0.85 * mB / (mA + mB), pushB = minO * 0.85 * mA / (mA + mB);
    if (!A.remote) { A.pos[0] -= nx * pushA; A.pos[2] -= nz * pushA; }
    if (!B.remote) { B.pos[0] += nx * pushB; B.pos[2] += nz * pushB; }
  }

  // Notes the change of velocity (x, z) and yaw rate (w) a hit gave remote car c, for as long as its answer may take.
  _owe(c, x, z, w) {
    if (!(c._hitT > 0)) c._hitX = c._hitZ = c._hitW = 0;
    c._hitX += x; c._hitZ += z; c._hitW += w; c._hitT = 0.25;
  }

  // ------------------------------------------------------------------------------------ track limits
  // The barriers have openings, and a car can drive out through one onto the open ground. Out there its lap distance
  // would still come from the nearest stretch of track, so cutting across country to another part of the circuit
  // would count as having driven there. So a car beyond the barrier line (beside the pits: the pit lane's far edge)
  // is out of the circuit: its timing stops (_timing), the driver is warned (car.outside, car.outLeft: seconds
  // left), and it is put back where it left when it has not rejoined in time, or rejoins somewhere that gains it
  // distance it did not drive. Each machine puts back the cars it simulates. For another machine's car the timing
  // waits for that, 3 s longer than the car had; then the host takes the car and puts it back itself (its AI has it
  // until the driver's machine asks for it again), and a client goes by where the host has it.
  _limits(dt) {
    if (this.phase !== 'racing' && this.phase !== 'finished') return;
    const tr = this.track, n = tr.n, fr = this._fr;
    for (const c of this.cars) {
      if (c.runner && c.runner.state !== 'away') continue;      // (parked for a Le Mans start)
      let d = c.d;
      if (c.remote) { tr.frame(c.s, fr); d = (c.pos[0] - fr.x) * fr.lx + (c.pos[2] - fr.z) * fr.lz; }   // (its d is sent clamped)
      const at = tr.wrapS(c.s) / tr.ds, i = Math.floor(at) % n, side = d >= 0 ? 0 : 1;
      // a barrier at the car's station (beside the pits the line is the lane's far edge, beyond the pit wall)
      const W = tr.wall[side];
      let wall = tr.barLink[side][i] === 1, over = Math.abs(d) - (wall ? lerp(W[i], W[(i + 1) % n], at % 1) : W[i]);
      if ((c.outside || over > (wall ? LIMIT_WALL_OUT : LIMIT_OUT)) && tr.surveyRoad?.pitAt(c.pos[0], c.pos[2])) { wall = false; over = -10; }
      if (!c.outside) {
        if (over > (wall ? LIMIT_WALL_OUT : LIMIT_OUT)) { c.outside = true; c.outLeft = LIMIT_TIME; c._outT = 0; c._outDist = 0; c._outS = c.s; }
        continue;
      }
      c._outT += dt; c._outDist += c.speed * dt;
      c.outLeft = Math.max(0, LIMIT_TIME - c._outT);
      // (another machine's car is seen in steps, so its distance out there comes out a little short: half the slack again)
      const back = over < (wall ? LIMIT_WALL_IN : LIMIT_IN), fair = back && tr.deltaS(c._outS, c.s) <= c._outDist + (c.remote ? 1.5 : 1) * LIMIT_SLACK;
      if (fair || (c.remote && !this.control && back && c._outT > LIMIT_TIME + 3)) { c.outside = false; c.outLeft = 0; }
      else if (c.remote ? this.control && c._outT > LIMIT_TIME + 3 : back || c._outT > LIMIT_TIME) {
        if (c.remote) this.takeOver(c);
        this.respawn(c, true);
      }
    }
  }

  // ------------------------------------------------------------------------------------ timing
  _timing(step) {
    const cars = this.cars, n = cars.length, tr = this.track, L = tr.length;
    const S1 = tr.sectors[0], S2 = tr.sectors[1];
    for (let i = 0; i < n; i++) {
      const car = cars[i];
      // out of the circuit (_limits): no distance counts out there. The timing picks the car up again where it
      // rejoins, from where it left.
      if (car.outside) { car._tPrev = car._tNow; continue; }
      const sPrev = car._sPrev, sNow = car.s;
      car._sPrev = sNow;
      // the race-time span of this movement: this step, or for a remote car the stamps of its last two states
      const t0 = car.remote ? car._tPrev : this.time, h = car.remote ? car._tNow - car._tPrev : step;
      car._tPrev = car._tNow;
      let ds = sNow - sPrev, crossed = 0;
      if (ds < -L * 0.5) { ds += L; crossed = 1; } else if (ds > L * 0.5) { ds -= L; crossed = -1; }
      // Returning to the shared boxes after only the GP loop at
      // Nürburgring moves the car back before the line (crossed=-1).
      // Reversing through that fork cannot award a lap or a sector.
      if (crossed===1 && ds>1000 && tr.surveyRoad?.routes.has('fromGP')) {
        car.crossings=Math.min(car.crossings+1,car._maxCross);
        car.raceDist=(car.crossings-1)*L+sNow;
        continue;
      }
      if (this.phase === 'formation') {
        // Count every crossing of the timing stripe, including an
        // outside front-row car arriving a fraction before pole. No
        // lap is awarded until the leader reaches the start stripe.
        car.crossings += crossed;
        car.raceDist = (car.crossings - 1)*L + sNow;
        if (i !== 0 || ds <= 0 || car.raceDist < this.rollingGate) continue;
        const part = clamp(1-(car.raceDist-this.rollingGate)/ds,0,1);
        this._green(h*part);
      } else if (crossed === 1) {
        const frac = ds > 1e-9 ? clamp((L - sPrev) / ds, 0, 1) : 0;
        const t = Math.max(0, (car.remote ? t0 : this.time) + h * frac);
        car.crossings++;
        if (car.crossings > car._maxCross) {
          car._maxCross = car.crossings;
          if (car.crossings === 1) { car.lap = 1; if (!this.standingStart) car.lapStart = t; car.sector = 0; }
          else if (!car.finished) this._lapDone(car, t);
        }
      } else if (crossed === -1) car.crossings--;
      else if (ds > 0 && car.lap >= 1 && !car.finished) {
        if (car.sector === 0 && sPrev < S1 && sNow >= S1) this._sectorDone(car, 0, t0 + h * (S1 - sPrev) / ds);
        if (car.sector === 1 && sPrev < S2 && sNow >= S2) this._sectorDone(car, 1, t0 + h * (S2 - sPrev) / ds);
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
    // a timed race's flag: the first car to reach the line, once the time is up, with more laps than anyone else
    if (this.duration && !this.flagged && t >= this.duration && this.cars.every((o) => o === car || o.disqualified || o.lapsDone < car.lapsDone)) {
      this.flagged = true; this.laps = car.lapsDone;
      this.events.push({ type: 'flag', car: car.index, laps: this.laps });
    }
    if (car.lapsDone >= this.laps || this.flagged) this._finish(car, t); else car.lap = car.lapsDone + 1;
  }

  _green(dtIntoStep) {
    this._greenDone = true;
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
        c.lap = 1; c.lapStart = 0;
      }
      if (c.crossings > 0) {
        c._maxCross = c.crossings;
        c.lap = 1;
        c.lapStart = 0;
      }
      const ai = c.ai;
      ai.mode = 'race';
      c._holdLane = this.laneEnd != null && c.raceDist < this.laneEnd;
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
    car.lap = Math.max(1, car.lapsDone);
    if (this.leaderFinishTime < 0) { this.leaderFinishTime = t; this.endWindow = Math.max(END_WINDOW, END_LAPS * car.bestLap); }
    this.events.push({ type: 'finish', car: car.index, place: car.finishPlace, time: t });
    car.ai.mode = 'cooldown'; car.ai.pace = 0.72;
    if (car.isPlayer) {
      this.takeOver(car);
      if (this.humans.every((c) => c.finished)) this._setPhase('finished');
    }
  }

  _setPhase(p) { if (this.phase !== p) { this.phase = p; this.events.push({ type: 'phase', phase: p }); } }

  // ------------------------------------------------------------------------------------ who drives (see Roles at the top)
  // The car's state now arrives from outside: its driver's machine (host), or the host (client).
  setRemote(car) { car.remote = true; car._tPrev = car._tNow = this.time; }
  // A remote car's state was just written; t is the race time it is for.
  remoteMoved(car, t) { car._tNow = t; }
  // This machine's AI drives the car (a finished car's cooldown lap, a driver who left).
  takeOver(car) {
    car.remote = false; car.aiActive = true; car.assists = AI_ASSISTS; car.allowReverse = false;
    car.ai.syncToCar();
  }
  // The person at this machine drives the car.
  giveControl(car) { car.remote = false; car.aiActive = false; car.assists = car._humanAssists; car.allowReverse = true; }

  // ------------------------------------------------------------------------------------ respawn
  // (not while the driver is on foot at a Le Mans start, or disqualified there: on foot, they can always run back to it)
  respawnPlayer() {
    const pl = this.player;
    if (!pl || (this.phase !== 'racing' && this.phase !== 'finished') || (pl.runner && pl.runner.state !== 'away')) return false;
    this.respawn(pl);
    return true;
  }

  // limits: put back by the track limits (the event says so). A car out of the circuit goes back to where it left,
  // not to the stretch of track nearest to where it is now.
  respawn(car, limits = false) {
    const tr = this.track, line = car.line, cars = this.cars;
    // (a car whose state is not a number: back to the last station it was sound at)
    let s = car.outside ? car._outS : this._sound(car) ? car.s : car._sGood;
    car.outside = false; car.outLeft = 0;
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
      if (attempt % 3 === 2 && attempt < 8) s = tr.wrapS(s - 14);
    }
    const v = Math.min(15, line.speedAt(s) * 0.5);
    car.reset(s, d, v);           // (the timing sees the move: put back across the line, the car loses that crossing)
    car.ghost = 2.5;
    car._away = true;
    if (car.runner) { car.runner.state = 'away'; car.runner.doorOpen = 0; }
    car.respawns = (car.respawns || 0) + 1;      // (so a host sees a remote car's jump as a respawn)
    car.ai.syncToCar();
    car.ai.thrOut = 0; car.ai.brkOut = 0; car.ai.steerOut = 0;
    this.events.push({ type: 'respawn', car: car.index, limits });
  }

  // ------------------------------------------------------------------------------------ results
  // Finished cars carry real times; cars still running get a projected finish (provisional: true), never earlier than
  // now. Every time includes the car's penalty. The order is by the laps a car is classified with (flagLaps), then by
  // time: while the session is open a running car is taken to go the full distance (in a timed race, to finish the lap
  // it is on), so it stands ahead of a finished car whose penalty puts it behind; once the session is over
  // (race.complete) it has the laps it did. A timed race's finishers have the laps they took the flag with, so a car
  // lapped by then is classified laps down (lapsDown: how many fewer than the winner). Disqualified cars are last.
  getClassification() {
    const cars = this.cars, L = this.track.length, timed = !!this.duration;
    const rows = [];
    for (const c of cars) {
      let time = c.finishTime, provisional = false;
      if (!c.finished) {
        provisional = true;
        const avg = c.raceDist > 200 && this.time > 5 ? c.raceDist / this.time : 55;
        const total = timed ? Math.max(1, Math.ceil(c.raceDist / L)) * L : this.laps * L;
        time = this.time + Math.max(0, total - c.raceDist) / Math.max(20, avg);
      }
      const finished = c.finished && !c.disqualified;
      const flagLaps = finished ? (timed ? c.lapsDone : this.laps) : this.complete ? c.lapsDone : timed ? this._flagLaps(c) : this.laps;
      rows.push({ car: c.index, laps: finished ? flagLaps : c.lapsDone, flagLaps, time: c.disqualified ? Infinity : time + c.penalty, bestLap: c.bestLap, finished, provisional, dsq: !!c.disqualified, place: 0, gap: 0, lapsDown: 0 });
    }
    rows.sort((a, b) => (a.dsq !== b.dsq ? (a.dsq ? 1 : -1) : b.flagLaps - a.flagLaps || a.time - b.time));
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      r.place = i + 1; r.gap = r.dsq ? Infinity : r.time - rows[0].time; r.lapsDown = r.dsq ? 0 : rows[0].flagLaps - r.flagLaps;
    }
    return rows;
  }
}

export { DEFAULT_ASSISTS, START_GRID_SIZE, STARTS, LEMANS, startGridSlot, modelClass, carParams, aiLimits, Race };
