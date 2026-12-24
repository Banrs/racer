// Race session: owns the Race (physics + AI), feeds the car renderer and the camera, keeps the timing extras the
// HUD needs, and moves the sun along the chosen time of day as the race goes on.
import { cabinTravel } from '../world/people/cabin.js';
import { RoadControls } from './roadControls.js';
import { Flashback } from './flashback.js';
import { Race, DEFAULT_ASSISTS, modelClass } from '../sim/race.js';
import { makeRenderState } from '../sim/vehicle.js';
import { CarCamera, cameraSubject } from './camera.js';
import { quat, clamp, damp, mulberry32, srgbToLinear, srgbHex, smoothstep, DEG } from '../core/math.js';
import { TIME_OF_DAY } from '../core/sun.js';
import { TEAMS, DRIVERS, teamLivery, regionLivery, tyreColor } from './teams.js';
import { medalTimes, medalFor } from './trial.js';
import { rivalLaps, classify } from './qualifying.js';
import { rivalOf } from './rivals.js';
import { driverProfile } from '../world/people/profiles.js';
import { makeDriverPose } from '../world/people/rig.js';
import { REFERENCE_FILM, sweptFilm } from '../render/rainPhysics.js';
import { rainLed, rearLampScale, tailLampCd, spraySizeScale } from '../render/particles.js';
import { aeroDownforce, aeroDrag } from '../sim/params.js';
import { tyreState } from '../sim/compound.js';

const DEMO_FIRST = ['WHI', 'R. Whitlock'];

const MARK = 20;      // metres between delta-trace marks
// A seed for a race started on this machine: a new one each time, so that no two races share their weather (its
// showers and lightning), their field or their wait at the lights. (An online race's comes from the server; a race
// started without one, as the demo and the tools do, keeps the fixed seed it always had.)
const raceSeed = () => 1 + Math.floor(Math.random() * 0x7ffffffe);
const NO_TYRE_COLOR = [0, 0, 0];
// Adds to a running total and takes its whole part out of it (droplets, stones: the fraction waits for the next frame).
const whole = (total, i, amount) => { const a = total[i] + amount, n = Math.floor(a); total[i] = a - n; return n; };
const G = 9.81;

// The Start setting a race follows, kept per kind of field: 'startF1' for a grid with a Formula 1 car in it, 'startLM'
// for Le Mans and GT3 cars only. classes: the drivers' car classes, the one choosing the field first; mixed: a field of
// two kinds was asked for (otherClass), which from three cars up (its second team) has both whoever drives. The Grid
// menu asks this too (ui.js startKey).
const startSetting = (classes, mixed, cars) => (classes.includes('f1') || (mixed && cars >= 3 && otherClass(classes[0]) === 'f1') ? 'startF1' : 'startLM');
// The other kind of car in a mixed field: Le Mans cars beside Formula 1 and GT3 cars, Formula 1 beside Le Mans cars.
const otherClass = (cls) => (cls === 'f1' || cls === 'gt3' ? 'lmh' : 'f1');
const CLASS_ORDER = ['f1', 'lmh', 'gt3'];        // a mixed grid, the quicker class first

// F1 active aero is two homologated states: corner mode, and straight mode in the FIA zones
const F1_AERO_NAMES = { high: 'Corner mode', low: 'Straight mode', brake: 'Corner mode' };

class DriverHead {
  constructor() {
    this.angle = [0, 0, 0]; this.velocity = [0, 0, 0]; this.pose = [0, 0, 0];
    this.rumble = 0; this.t = 0;
  }

  update(dt, car) {
    if (!(dt > 0)) return this.pose;
    // Proper acceleration in the seat's axes: remove gravity from the sim's world acceleration.
    const [ax, ay, az] = car.accel, f = car.fwd, r = car.right;
    const longitudinal = (ax * f[0] + (ay + G) * f[1] + az * f[2]) / G;
    const lateral = (ax * r[0] + (ay + G) * r[1] + az * r[2]) / G;
    // Right-handed Y yaw turns left, X pitch tips back, Z roll tips left.
    const yaw = clamp(0.26 * car.angVelB[1] - 9 * DEG * car.steer, -14 * DEG, 14 * DEG) * smoothstep(2, 18, car.speed);
    // The load along the spine past its resting 1 g: a compression nods the helmet forward, a crest lifts the chin.
    const u = car.up, load = clamp((ax * u[0] + (ay + G) * u[1] + az * u[2]) / G - 1, -1, 3);
    const pitch = clamp(0.95 * DEG * longitudinal - 0.6 * DEG * load, -4 * DEG, 2.5 * DEG);
    const roll = clamp(0.65 * DEG * lateral, -3.5 * DEG, 3.5 * DEG);
    const w = 14, decay = Math.exp(-w * dt);
    for (let i = 0; i < 3; i++) {
      const target = i === 0 ? yaw : i === 1 ? pitch : roll;
      const offset = this.angle[i] - target, drift = this.velocity[i] + w * offset;
      this.angle[i] = target + (offset + drift * dt) * decay;
      this.velocity[i] = (this.velocity[i] - w * drift * dt) * decay;
    }
    this.t += dt;
    this.rumble = damp(this.rumble, clamp(car.kerbRumble || 0, 0, 1), 15, dt);
    this.pose[0] = clamp(this.angle[0], -14 * DEG, 14 * DEG);
    this.pose[1] = clamp(this.angle[1] + 0.24 * DEG * this.rumble * Math.sin(53 * this.t), -4 * DEG, 2.5 * DEG);
    this.pose[2] = clamp(this.angle[2] + 0.18 * DEG * this.rumble * Math.sin(61 * this.t + 1.2), -3.5 * DEG, 3.5 * DEG);
    return this.pose;
  }
}

class Game {
  // o: { track, cars (renderer Cars), models (CarModel list, not empty), sampler (TerrainSampler), setEvening(t) }
  constructor(o) {
    Object.assign(this, o);
    this.models = o.models;
    this.model = this.models[0];
    this.carModels = new Array(20).fill(this.model);
    this.camera = new CarCamera(this.model.anchors, this.model.dims, modelClass(this.model));
    this.haloInCockpit = true;
    this._haloWorld = [0, 0, 0]; this._haloScreen = [[0, 0], [0, 0], [0, 0]];
    this._haloLayout = { x: 0, y: 0, width: 0 };
    this.camera.ground = (x, z) => o.sampler.height(x, z);
    // Stay on the racing side of the fence. If a rival runs alongside the selected
    // car, lift the lens above its roof. Only the title sequence uses these queries.
    const orbit = { left: 0, lift: 0 }, road = {};
    this.camera.orbitClearance = ({ pos: p }, f, r, along, left) => {
      let x = p[0] + f[0] * along - r[0] * left, z = p[2] + f[2] * along - r[2] * left;
      this.track.surface(x, z, this.race.cars[this.follow]?.trackHint ?? -1, road);
      const gap = this.track.wallGap(x, z, road);
      if (gap < 1.35) {
        const back = Math.sign(road.d) * (1.35 - gap);
        x += r[0] * back; z += r[2] * back;
        left -= back;
      }
      orbit.left = left; orbit.lift = 0;
      for (let k = 0; k < this.race.cars.length; k++) {
        if (k === this.follow) continue;
        const c = this.rs[k].pos, dx = c[0] - x, dz = c[2] - z;
        const dist = Math.hypot(dx + 0.22 * (x - p[0]), dz + 0.22 * (z - p[2]));
        orbit.lift = Math.max(orbit.lift, 2.25 * (1 - smoothstep(2.5, 5.3, dist)));
      }
      return orbit;
    };
    this.rs = [];
    for (let i = 0; i < 20; i++) this.rs.push(makeRenderState());
    this._driverPoses = Array.from({ length: 20 }, makeDriverPose);
    this._boardStage = {};
    this._driverCar = { pos: null, quat: null, model: null, wheelSteer: 0, throttle: 0, brake: 0, headPose: null };
    this._driverState = { profile: null, mode: 'drive', t: 0, time: 0, runner: null, doorOpen: 0, groundY: null, car: this._driverCar };
    this._driverClock = 0;
    this._drvLoc = {}; this._drvW = [0, 0, 0]; this._drvHint = -1;
    this._groundFn = (x, z) => {
      this.track.locate(x, z, this._drvHint, this._drvLoc);
      this._drvHint = this._drvLoc.i;
      return this.track.toWorld(this._drvLoc.s, this._drvLoc.d, this._drvW)[1];
    };
    this._hlScratch = { pos: [0, 0, 0], dir: [0, 0, 0], right: [0, 0, 0], color: [0.92, 0.97, 1], cd: 0, range: 0, kind: 2, spreadH: 0, spreadV: 0.34, radius: 0.095, owner: -1 };
    this._hmScratch = [0, 0, 0];
    this._airCars = []; this._airPool = Array.from({ length: 20 }, () => ({ a: [0, 0, 0] }));      // the wakes (airflow.js)
    this._wallDust = [0, 0, 0, 0.6, 0];           // (m^2 of light gravel and concrete dust off a hard hit)
    this._lmStage = {};
    this.race = null; this.entries = []; this.demo = true;
    this.state = 'idle';              // 'demo' | 'formation' | 'grid' | 'racing' | 'finished'
    this.paused = false;
    this.evening = 0.3; this.eveningTarget = 0.3;
    this.events = [];                 // this frame's race events, for audio / HUD / effects
    this.finishClock = 0;
    this.follow = 0; this.followClock = 0;
    this.glow = new Float32Array(4);
    this.snap = null;
    this._car = {};                   // camera subject scratch (cameraSubject in camera.js)
  }

  // opts: { demo, car, field, playerSlot (0-based grid slot), difficulty 0..1, assists, laps, start / startF1 / startLM,
  //   weather, timeOfDay, hotlap, duration (s: a timed race, sim/race.js), tyres ('auto' or a compound's id: a
  //   race on tyres that wear, sim/compound.js; not in a time trial, the demo or a network race), order (the grid as driver ids, pole
  //   first, with the player's 0 in playerSlot: a season's; otherwise the seed shuffles it), best ({ lap, marks }: a
  //   time trial's stored best lap and its trace, so the delta runs from the first lap), qualify ({ rivals: driver
  //   ids, the quickest on the day first }: with hotlap, the lap is a qualifying lap against theirs: game/qualifying.js) }
  // Network races add: role 'client', seed, ghostHumans, humans [{ slot, name, car }] (every driver, this one
  // included), heroSlot (the host's slot) and cars (the field's size). The field then comes out the same on every machine.
  start(opts = {}) {
    // hotlap: the player alone on the circuit for one flying lap (Restart runs it again)
    const demo = !!opts.demo, n = opts.hotlap && !demo ? 1 : clamp(Math.round(opts.cars ?? 20), 1, 20);
    let slot = demo ? -1 : clamp(opts.hotlap ? 0 : opts.playerSlot ?? 15, 0, n - 1);
    this.demo = demo;
    this.opts = opts;
    const rnd = mulberry32(opts.seed ?? 4217);
    const given = !demo && opts.order?.length === n, ids = given ? opts.order.slice() : [...Array(n).keys()];
    if (!given) for (let i = n - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [ids[i], ids[j]] = [ids[j], ids[i]]; }
    const models = this.models;
    const chosenIdx = Math.max(0, models.findIndex((m) => m.id === opts.car));
    const chosenModel = models[chosenIdx];
    const chosenClass = modelClass(chosenModel), secondClass = otherClass(chosenClass);
    const pools = { f1: [], lmh: [], gt3: [] };
    models.forEach((m, i) => pools[modelClass(m)].push(i));
    const imports = pools.lmh.filter((i) => models[i].id !== 'prototype');
    if (imports.length) pools.lmh = imports;
    const mixed = opts.field === 'mixed' && pools[secondClass].length > 0 && n > 1;
    const teamClass = (team) => mixed && team % 2 === 1 ? secondClass : chosenClass;
    const counters = { f1: 0, lmh: 0, gt3: 0 };
    const teamModels = TEAMS.map((_, team) => {
      const cls = teamClass(team), pool = pools[cls];
      const pick = pool[counters[cls]++ % pool.length];
      return team === 0 ? chosenIdx : pick;
    });
    // a mixed field lines up its quicker class first; the player starts within their own class
    if (mixed) {
      const rank = (id) => CLASS_ORDER.indexOf(teamClass(id >> 1)), first = Math.min(...ids.map(rank));
      ids.sort((a, b) => rank(a) - rank(b));
      const nFirst = ids.filter((id) => rank(id) === first).length;
      if (!demo && !opts.humans) slot = CLASS_ORDER[first] === chosenClass ? clamp(slot, 0, nFirst - 1) : clamp(slot, nFirst, n - 1);
    }
    const heroSlot = demo ? 0 : opts.heroSlot ?? slot;     // (the demo is never mixed)
    const k = ids.indexOf(0);
    [ids[k], ids[heroSlot]] = [ids[heroSlot], ids[k]];
    const solo = !demo && !opts.humans && (opts.role ?? 'solo') === 'solo';      // (a race against the AI on this machine: rivals with a style, tyres that wear)
    this.entries = ids.map((id, gridSlot) => {
      const teamIdx = id >> 1;
      const team = TEAMS[teamIdx], d = id === 0 && demo ? DEMO_FIRST : DRIVERS[id];
      const isPlayer = !demo && gridSlot === slot;
      const factory = teamIdx === 0;
      // a network race's drivers take their own names and cars
      const human = opts.humans?.find((h) => h.slot === gridSlot), humanCar = human && models.findIndex((m) => m.id === human.car);
      const modelIdx = humanCar >= 0 ? humanCar : teamModels[teamIdx];
      const mdl = models[modelIdx];
      const code = human ? human.name.replace(/[^\p{L}]/gu, '').slice(0, 3).toUpperCase() || 'DRV' : d[0].slice(0, 3);
      return {
        id, team, code, name: human ? human.name : d[1], number: team.numbers[id & 1],
        color: factory && mdl.primary ? mdl.primary : team.primary,
        accent: factory && mdl.accent ? mdl.accent : team.accent,
        pattern: factory && mdl.pattern != null ? mdl.pattern : team.patterns[id & 1],
        modelIdx, isPlayer, factory,
        rival: solo && !isPlayer ? rivalOf(id) : null,
      };
    });
    this.carModels = this.entries.map((e) => models[e.modelIdx]);
    this.heads = this.carModels.map(() => new DriverHead());
    this._belts = new Float32Array(this.carModels.length);
    this.overtakeRequested = false; this.overtakeOn = false;
    this.snap = null;
    // the last race's spark lights and a network race's hook (online.js sets it again)
    this._flashes = null; this.afterStep = null;
    this.flashback?.clear(); this._fbShown = 0;
    const drivers = [chosenClass, ...(opts.humans || []).map((h) => modelClass(models.find((m) => m.id === h.car)))];
    const start = opts.start ?? opts[startSetting(drivers, mixed, n)];
    this.greenUntil = 0;
    this.race = new Race({
      track: this.track, laps: opts.laps ?? 3, duration: demo ? 0 : opts.duration, carCount: n, playerSlot: slot, weather: opts.weather,
      models: this.carModels, start, flyingStart: opts.hotlap && !demo ? { distance: 1000 } : null,
      difficulty: opts.difficulty ?? 0.62, assists: { ...DEFAULT_ASSISTS, ...(opts.assists || {}) }, seed: opts.seed ?? 20261121,
      role: opts.role, humanSlots: opts.humans?.map((h) => h.slot), ghostHumans: opts.ghostHumans,
      drivers: this.entries.map((e) => e.rival),
      tyres: solo && !opts.hotlap && opts.tyres && opts.tyres !== 'off' ? { compound: opts.tyres } : null,
    });
    // what a race server needs to run the same race (server/room.mjs): the car models as physics metadata only
    const r = this.race;
    this.raceOptions = { laps: r.laps, weather: r.weather.kind, start: r.start, difficulty: r.difficulty,
      models: this.carModels.map((m) => ({ id: m.id, class: m.class, dims: m.dims })) };
    this.entries.forEach((e, i) => {
      const mdl = this.carModels[i];
      if (this.cars.setModel) this.cars.setModel(i, e.modelIdx);
      this.cars.setLivery(i, srgbHex(e.color), srgbHex(e.accent), e.pattern);
      if (this.cars.setLiveryColors && (mdl.textures?.livery || mdl.livery?.regions || modelClass(mdl) === 'f1')) {
        const colors = e.factory && mdl.livery?.colors ? mdl.livery.colors.map((rgb) => rgb.map(srgbToLinear)) : (mdl.livery?.regions ? regionLivery : teamLivery)(e.color, e.accent);
        this.cars.setLiveryColors(i, colors, modelClass(mdl) === 'f1' ? tyreColor(i, e.isPlayer, opts.weather, r.cars[i].tyres?.compound.id) : NO_TYRE_COLOR);
      }
      this.cars.setNumber?.(i, e.number);
      this.cars.resetMotion(i);
      if (this.people) {
        const pr = driverProfile(e.id);
        const suitPri = srgbHex(e.color), suitAcc = srgbHex(e.accent);
        // Teammate helmet contrast: car #1 leans crisp white/primary, car #2 leans bold primary/accent
        const helmBase = (e.id & 1) === 0
          ? suitPri.map((c) => 0.72 + c * 0.25)
          : suitPri.map((c, k) => 0.18 + c * 0.68 + suitAcc[k] * 0.14);
        const team = Math.max(0, TEAMS.indexOf(e.team));
        this.people.setStyle(i, suitPri, suitAcc, helmBase, team % 4, pr.helmetPattern, pr.build, team, e.id);
        this.people.resetMotion(i);
      }
    });
    if (this.people) this.people.visible = n;
    this.cars.visible = n;
    if (this.fx) this.fx.clear();
    // the emitters' state (_effects): the treads' heat (K) and the fractions waiting per wheel, per diffuser and per
    // distant plume; and the water each car runs through (m), for the glass behind it (windscreen.js)
    const perCar = (k) => new Float32Array(n * k);
    this._fx = { tread: perCar(4), water: perCar(4), bits: perCar(4), floor: perCar(1), plume: perCar(1) };
    this.sprayDepths = perCar(1);
    this.roadControls = r.playerIndex >= 0 && this.carModels[r.playerIndex].wiper ? new RoadControls() : null;
    this.state = demo ? 'demo' : this.race.phase;
    this.finishClock = 0; this.paused = false;
    this.camera.orbit = demo ? 6.65 : 0;
    this.camera.orbitAngle = 0;
    this.camera.lemansView = 'chase';
    this.camera.reset();
    const demoLead = this.entries.findIndex((e) => e.id === 0);
    this.follow = demo ? (demoLead >= 0 ? demoLead : 0) : slot;
    this.followClock = 0;
    this._setCameraModel(this.follow);
    const marks = Math.ceil(this.track.length / MARK) + 1;
    this.trace = new Float32Array(marks); this.bestTrace = new Float32Array(marks); this.hasBest = false;
    // a time trial: the medal times for this car, and the stored best lap to beat (newBest: this session beat it)
    const best = opts.hotlap && !demo && opts.best?.marks?.length === marks ? opts.best : null;
    this.bestLap = best ? best.lap : 0; this.newBest = false;
    if (best) { this.bestTrace.set(best.marks); this.hasBest = true; }
    this.medals = opts.hotlap && !demo ? medalTimes(this.race.player) : null;
    // qualifying: the rivals' laps, pole first (the same every time the session is run: the seed is the round's)
    this.quali = opts.hotlap && !demo && opts.qualify?.rivals?.length ? rivalLaps(this.race.player, opts.qualify.rivals, opts.difficulty ?? 0.62, opts.seed ?? 0) : null;
    this._drive = null;
    this.sectorState = ['none', 'none', 'none']; this.sectorTime = [0, 0, 0]; this.sectorClear = 0;
    this.setTimeOfDay(opts.timeOfDay);
    this.update(0);
  }

  // The race runs one stretch of the sun's path (main.js setEvening), chosen by the Time of day setting; the demo
  // stands in the middle of it.
  setTimeOfDay(id) {
    const [from, to] = this.sunArc = (TIME_OF_DAY[id] || TIME_OF_DAY.afternoon).arc;
    this.evening = this.eveningTarget = this.demo ? (from + to) / 2 : from;
    this.setEvening?.(this.evening);
  }

  get player() { return this.race ? this.race.player : null; }

  // The start waits for the driver: while the controls are off (the intro), a grid's lights and a standing start's
  // formation lap do not run, and a hotlap's flying run-up stays, at speed, where it begins. Only the start: past the
  // green the race runs on with the controls off (behind the results).
  _startHeld() {
    const race = this.race;
    if (this.inputEnabled !== false || this.demo) return false;
    if (this.opts.hotlap) return race.tick === 0;
    return race.standingStart && race.control && (race.phase === 'formation' || race.phase === 'grid');
  }

  // inp: the driving state (game/input.js), or null with nobody at the controls
  update(dt, inp = null) {
    const race = this.race;
    if (!race) return;
    const ev = this.events; ev.length = 0;
    const pl = race.player;
    if (!this.paused && dt > 0 && !this._startHeld()) {
      this.camera.lookBack = !!(inp && inp.lookBack);          // held: the rear-facing onboard
      const onFoot = !!(pl && race.lemans && !this.demo && pl.runner && pl.runner.state !== 'away');
      if (onFoot && inp && !(this.camera.orbit > 0)) {
        this.camera.pan(inp.lookX || 0, inp.lookY || 0);
        // On foot: moving forward aligns the runner smoothly to where the mouse camera is looking (standard WASD + mouse feel)
        if (pl.runner.state === 'run' && (+inp.throttle || 0) > 0.08 && Math.abs(this.camera.panYaw) > 0.002) {
          const turn = clamp(this.camera.panYaw * Math.min(1, dt * 8), -4.5 * dt, 4.5 * dt);
          pl.runner.yaw += turn;
          this.camera.panYaw -= turn;
        }
      } else {
        // Once driving starts (or outside Le Mans start): never pan the camera with the mouse!
        this.camera.panYaw = 0;
        this.camera.panPitch = 0;
      }
      // F1: Shift / pad A toggles Overtake on and off (it stays on until pressed again or the store runs dry);
      // other classes keep hold-to-boost
      if (inp && pl?.p.carClass === 'f1') {
        if (inp.boostHit) this.overtakeOn = !this.overtakeOn;
        if (!(pl.boostEnergy > 0) || pl.aiActive) this.overtakeOn = false;
        inp.boost = this.overtakeOn;
      }
      this.overtakeRequested = !!inp?.boost && !pl?.aiActive;
      // hotlap flashback: held, the run steps back through the last ~15 s instead of advancing (not in qualifying)
      const fb = this.opts.hotlap && !this.quali && pl && !pl.finished ? (this.flashback ??= new Flashback()) : null;
      if (fb && inp?.rewind && fb.rewind(pl, race, dt, this)) {
        if (fb.used !== this._fbShown) { this._fbShown = fb.used; race.events.push({ type: 'flashback', car: pl.index, count: fb.used }); }
      } else {
        fb?.release();
        race.step(dt, inp);
        this.afterStep?.();                   // (a network race puts the other cars back where they are drawn)
        fb?.record(pl, race, dt, this);
      }
      for (const e of race.events) { ev.push(e); this._onEvent(e); }
      race.clearEvents();
      if (!this.demo) this.state = race.phase;
      if (this.state === 'finished') this.finishClock += dt;
      if (this.sectorClear > 0) { this.sectorClear -= dt; if (this.sectorClear <= 0) { this.sectorState = ['none', 'none', 'none']; this.sectorTime = [0, 0, 0]; } }
      this._effects(dt);
    }
    this.setStartLights?.(race.startLights);
    // ---- poses
    const cars = race.cars, n = cars.length;
    const beam = 1 - smoothstep(0.005, 0.085, this.renderer?.sunSin ?? 1);
    const lightsOn = 0.35 + 0.65 * beam;
    // Sample first. The Le Mans camera needs the current eye pose, and
    // the cockpit visibility flags in turn depend on that same camera.
    const cam = this.camera;
    const plStage = pl && race.lemans ? race.boardStage(pl, this._plStage || (this._plStage = {})) : null;
    const plBoarding = !this.demo && !!plStage && plStage.stage !== 'away';
    const poseDt = this.paused ? 0 : dt;
    this._driverClock += poseDt;
    const people = this.people, rig = this.driverRig;
    this._drvHint = -1;
    const groundFn = this._groundFn;
    for (let i = 0; i < n; i++) {
      const c = cars[i], rs = this.rs[i], mdl = this.carModels[i];
      c.sampleRender(race.alpha, rs);
      rs.door = race.lemans ? race.doorOpen(c) : 0;
      rs.wiper = rs.passengerDoor = 0;
      const controls = c === pl && this.roadControls;
      if (controls) controls.pose(rs, poseDt, c.speed, this.renderer.rain, plBoarding);
      else if (mdl.wiper && this.renderer.rain) rs.wiper = Math.sin(1.6 * Math.PI * this._driverClock + i);
      const st = race.lemans ? race.boardStage(c, this._boardStage) : null;
      const cabin = st ? cabinTravel(st.stage, st.t) : 1;
      this._belts[i] = Math.max(0, cabin);
      if (mdl.driverRig) this.cars.setCabin(i, c.brake, c.throttle, cabin);
      const head = this.heads[i];
      const hp = head ? head.update(poseDt, c) : null;
      if (people && rig) {
        const dCar = this._driverCar;
        dCar.pos = rs.pos; dCar.quat = rs.quat; dCar.model = mdl;
        dCar.wheelSteer = rs.wheels[0].steer; dCar.throttle = c.throttle; dCar.brake = c.brake; dCar.headPose = hp;
        const dState = this._driverState;
        dState.profile = driverProfile(this.entries[i].id);
        dState.mode = st ? st.stage : 'drive';
        dState.t = st ? st.t : 1;
        dState.time = this._driverClock;
        dState.runner = c.runner || null;
        dState.doorOpen = rs.door;
        dState.groundY = groundFn;
        rig.pose(this._driverPoses[i], dState);
      }
    }
    // ---- camera subject
    if (this.demo && !this.paused) {
      this.followClock += dt;
      if (this.followClock > 14) {
        this.followClock = 0;
        this.follow = race.order[Math.floor(Math.random() * 6)] ?? 0;
        this._setCameraModel(this.follow);
        this.camera.reset();
      }
    }
    // the camera reads the same interpolated pose the car is drawn with (see camera.js)
    const fi = pl ? race.playerIndex : this.follow, fc = cars[fi], frs = this.rs[fi];
    this.cars.cabinCar = fi;           // (the rain keeps out of its cabin: render/rain.js)
    if (this.fx) this.fx.camVel = fc.vel;
    this._car.headPose = this.heads[fi]?.pose;
    if (plBoarding && fi === race.playerIndex) {
      const lm = this._car.lemans || (this._car.lemans = {});
      const plPose = this._driverPoses[fi];
      lm.stage = plStage.stage; lm.t = plStage.t;
      lm.driverPos = plPose.root;
      lm.eyePos = plPose.eye;
      lm.headFwd = plPose.headFwd;
      lm.headUp = plPose.headUp;
      lm.yaw = fc.runner ? fc.runner.yaw : null;
      lm.toGreen = race.phase === 'grid' || race.phase === 'formation' ? (race.timeToGreen ?? 99) : null;      // (the overview)
      lm.map = this._circuitMap();
    } else {
      this._car.lemans = null;
    }
    this.camera.update(poseDt, cameraSubject(fc, frs, this._car));
    // Publish once per frame so motion vectors keep the previous pose.
    const lmCam = plBoarding && !(cam.orbit > 0) && !cam.lookBack;
    const plInEye = lmCam && cam.lmEyeWeight > 0.9;
    const insideCabin = !plBoarding ? cam.view === 'cockpit' : lmCam && !!cam.lmInCabin;
    // (main.js reads these for the cabin's sound and the rain on the windscreen or visor; looking back keeps them)
    this.inCabin = !!pl && !(cam.orbit > 0) && insideCabin; this.lmCam = lmCam;
    this.cars.interior = this.inCabin && !cam.lookBack ? race.playerIndex : -1;
    this.cars.hideHalo = !this.haloInCockpit;
    const hideSelfHead = plInEye ? race.playerIndex : this.cars.interior;
    const heat = this.renderer?.post?.heat;
    for (let i = 0; i < n; i++) {
      const c = cars[i], rs = this.rs[i], controls = c === pl && this.roadControls;
      heat?.car(i, rs, this.carModels[i].anchors.exhausts, c.throttle * rs.rpmN, c.speed, poseDt);
      if (poseDt > 0 && this._burns?.[i]) this._flame(i, poseDt);
      for (let k = 0; k < 4; k++) this.glow[k] = c.wheels[k].brakeGlow || 0;
      this.cars.set(i, rs, c.brake > 0.04 ? 1 : 0, controls ? controls.light(lightsOn) : lightsOn, this.glow, c.tyres, race.weather?.kind);
      if (!this.demo && poseDt > 0) this.cars.advanceGrime?.(i, Math.abs(c.speed) * poseDt, c.offTrack, this.renderer?.wetness || 0);
      if (this.renderer?.wetness > 0.001) this.cars.advanceWater(i, c.speed, poseDt);
      if (people && rig) {
        people.setPose(i, this._driverPoses[i], true, i === hideSelfHead, this._belts[i]);
      }
    }
    // ---- headlamps once the light fades (rigged per-car from each hypercar's physical headlight anchors)
    const L = this.lights;
    if (L) {
      L.clearDynamic();
      const playerBeam = this.roadControls ? this.roadControls.light(beam) : beam;
      if (beam > 0.01 || playerBeam > 0.01) {
        const lead = pl ? race.playerIndex : this.follow;
        const hl = this._hlScratch, hmBuf = this._hmScratch;
        const leadLevel = pl && lead === race.playerIndex ? playerBeam : beam;
        const leadHls = this.carModels[lead].anchors.headlights;
        // Lead car casts crisp twin left+right endurance headlight beams
        if (leadHls && leadLevel > 0.01) for (let k = 0; k < leadHls.length; k++) this._addLamp(L, lead, leadHls[k], 285000 * leadLevel, 175, 0.75, hl, true);
        for (let i = 0; i < n; i++) {
          if (i === lead) continue;
          const level = pl && i === race.playerIndex ? playerBeam : beam;
          if (level <= 0.01) continue;
          const hls = this.carModels[i].anchors.headlights;
          if (!hls || !hls.length) continue;
          let hm = hls[0];
          if (hls.length > 1) {
            hmBuf[0] = 0; hmBuf[1] = 0.5 * (hls[0][1] + hls[1][1]); hmBuf[2] = 0.5 * (hls[0][2] + hls[1][2]);
            hm = hmBuf;
          }
          this._addLamp(L, i, hm, 220000 * level, 110, 0.82, hl, false);
        }
        this._sparkLights(L, poseDt, beam);
        this._rearLights(L, lightsOn);
      }
    }
    // at speed the near shadow cascade's texels travel with the followed car, so its own shadows hold still on it
    // (render/shadows.js anchor); below 8 m/s they stay with the world, whose shadows would otherwise be seen to shift
    if (this.renderer && this.renderer.shadows) this.renderer.shadows.anchor = Math.hypot(fc.vel[0], fc.vel[1], fc.vel[2]) > 8 ? frs.pos : null;
    // the marshal posts' light panels (trackside.js): yellow while a car that is still racing stands on the circuit
    // (spun, stuck or crashed: under 6 m/s after it has been up to speed), green otherwise
    if (this.renderer) {
      let stopped = false;
      const R = this.race;
      if (R && R.phase === 'racing') for (const c of R.cars) {
        if (c.speed > 20) c.away = true;
        if (c.away && !c.finished && c.speed < 6) stopped = true;
      }
      // the light panels: yellow while a car is stopped, then green for a few seconds, as at the start; else dark
      if (stopped) this.greenUntil = R.time + 8;
      this.renderer.flag = stopped ? 1 : R && R.phase === 'racing' && R.time < Math.max(12, this.greenUntil || 0) ? -1 : 0;
    }
    // ---- the sun moves along the chosen arc as the race goes on (dusk: golden hour on lap 1, sunset on lap 2,
    // blue hour on lap 3)
    if (!this.demo && pl) {
      const [a0, a1] = this.sunArc, span = a1 - a0;
      if (this.state === 'formation' || this.state === 'grid') this.eveningTarget = a0;
      else {
        // (a timed race runs the arc by its clock: the light is gone when the time is)
        const prog = clamp(race.duration ? race.time / race.duration : pl.raceDist / (race.laps * this.track.length), 0, 1);
        this.eveningTarget = Math.max(this.eveningTarget, a0 + span * (0.02 + 0.98 * prog) + span * Math.min(this.finishClock * 0.0043, 0.033));
      }
    }
    this.evening = dt > 0 ? damp(this.evening, this.eveningTarget, 0.8, dt) : this.eveningTarget;
    if (this.setEvening) this.setEvening(this.evening);
    // ---- delta trace (record first entry into each 20 m mark, not exit; a standing start's grid behind the line is
    // in lap 1 already but not part of it)
    if (pl && this.state === 'racing' && pl.lap >= 1 && pl.raceDist >= 0) {
      const lapT = race.time - pl.lapStart, m = Math.min(this.trace.length - 1, Math.floor(pl.s / MARK));
      if (lapT > 0 && (this.trace[m] === 0 || lapT < this.trace[m])) this.trace[m] = lapT;
    }
  }

  _addLamp(L, i, h, cd, range, spreadH, hl, projected) {
    // Transform the lens, aim and horizontal cutoff with the very same interpolated pose as the mesh.
    const rs = this.rs[i];
    quat.point(hl.pos, rs.pos, rs.quat, h);
    hl.dir[0] = 0; hl.dir[1] = -0.019; hl.dir[2] = -1;
    hl.right[0] = 1; hl.right[1] = 0; hl.right[2] = 0;
    quat.rotate(hl.dir, rs.quat, hl.dir);
    quat.rotate(hl.right, rs.quat, hl.right);
    hl.cd = cd; hl.range = range; hl.spreadH = spreadH;
    hl.owner = projected ? i : -1;
    L.addDynamic(hl);
  }

  // Illuminate the road under the nearest cars with the same sources
  // that light their wakes. A binding is per physical lamp. Keep each
  // pair together and leave distant cars to the spray-only path.
  _rearLights(L, lightsOn) {
    let left = Math.min(8, L.dynFree());
    if (left <= 0) return;
    const race = this.race, cw = this.camera.world, t = this.renderer.time;
    const near = this._rlNear || (this._rlNear = []);
    const pool = this._rlNearPool || (this._rlNearPool = []);
    near.length = 0;
    const level = rearLampScale(this.renderer.sunSin);
    for (let i = 0; i < race.cars.length; i++) {
      const c = race.cars[i], rs = this.rs[i], an = this.carModels[i].anchors;
      if (!an.rainLight && !an.taillights?.length) continue;
      const d = Math.hypot(rs.pos[0] - cw[12], rs.pos[1] - cw[13], rs.pos[2] - cw[14]);
      if (d >= 45) continue;
      const on = i === race.playerIndex && this.roadControls ? this.roadControls.light(lightsOn) : lightsOn;
      const state = rs.lamp ? rs.lamp + (rs.lampPhase || 0) * 0.999 : !an.rainLight && c._wetSafetyLight?.() ? 1 : 0;
      const slot = pool[near.length] || (pool[near.length] = {});
      slot.d = d; slot.i = i;
      slot.warning = 300 * level * rainLed(state, t);
      slot.tail = tailLampCd(on, c.brake > 0.04 ? 1 : 0, level);
      near.push(slot);
    }
    near.sort((a, b) => a.d - b.d);
    const rl = this._rlScratch || (this._rlScratch = { pos: [0, 0, 0], dir: [0, 0, 0], color: [1, 0.025, 0.012],
      range: 8, kind: 1, outer: 65, inner: 20 });
    for (const { i, warning, tail } of near) {
      if (left === 0) break;
      const rs = this.rs[i], an = this.carModels[i].anchors;
      // Follow body pitch, roll and the same interpolated pose as the lens.
      rl.dir[0] = 0; rl.dir[1] = -0.08; rl.dir[2] = 1;
      quat.rotate(rl.dir, rs.quat, rl.dir);
      if (warning > 0 && an.rainLight) {
        rl.cd = warning; rl.radius = 0.05; rl.rainCar = i; rl.tailCar = undefined;
        quat.point(rl.pos, rs.pos, rs.quat, an.rainLight);
        L.addDynamic(rl);
        left--;
      }
      const pts = an.taillights;
      if (!pts?.length || pts.length > left) continue;
      rl.cd = tail + (an.rainLight ? 0 : warning / pts.length);
      if (rl.cd <= 0) continue;
      rl.radius = 0.095; rl.rainCar = undefined; rl.tailCar = i;
      for (const h of pts) {
        const p = an.rainLight;
        if (p && Math.hypot(h[0] - p[0], h[1] - p[1], h[2] - p[2]) < 0.05) continue;
        quat.point(rl.pos, rs.pos, rs.quat, h);
        L.addDynamic(rl);
        left--;
      }
    }
  }

  // The burst of flame behind a car's exhausts (render/particles.js draws it), placed anew each frame on the car as
  // drawn, so that it stays at the pipe at any speed. It also lights the car's tail and the road.
  _flame(i, dt) {
    const b = this._burns[i], rs = this.rs[i], cw = this.camera.world;
    if ((b.age += dt) >= b.life) { this._burns[i] = null; return; }
    const pipes = this.carModels[i].anchors.exhausts;
    if (!this.fx || !pipes?.length || Math.hypot(rs.pos[0] - cw[12], rs.pos[2] - cw[14]) > 220) return;
    const t = b.age / b.life, v = this.race.cars[i].vel, p = this._flameAt ||= [0, 0, 0], a = this._flameTo ||= [0, 0, 0];
    const power = Math.min(1, t / 0.12) * (1 - t * t);
    quat.rotate(a, rs.quat, [0, 0.05, 0.99875]);
    pipes.forEach((e, k) => {
      quat.point(p, rs.pos, rs.quat, e);
      this.fx.flame(p[0], p[1], p[2], v[0], v[1], v[2], a, b.size * (1 - 0.25 * ((b.seed * 7 + k * 0.61) % 1)), power, b.seed + 0.37 * k, t);
    });
    quat.point(p, rs.pos, rs.quat, [0, pipes[0][1], pipes[0][2] + 0.4 * b.size]);
    this._flash(p[0], p[1], p[2], 110 * power * b.size, 2 * dt);
  }

  _sparkLights(L, dt, beam) {
    const fl = this._flashes;
    if (!fl || !fl.length) return;
    for (let k = fl.length - 1; k >= 0; k--) { fl[k].age += dt; if (fl[k].age >= fl[k].life) fl.splice(k, 1); }
    fl.sort((a, b) => b.cd - a.cd);
    const sp = this._spScratch || (this._spScratch = { pos: [0, 0, 0], color: [1.7, 0.85, 0.3], cd: 0, range: 7, kind: 0, radius: 0.2 });
    for (let k = 0; k < Math.min(2, fl.length) && L.dynFree() > 0; k++) {
      const e = fl[k], it = 1 - e.age / e.life;
      sp.pos[0] = e.x; sp.pos[1] = e.y + 0.15; sp.pos[2] = e.z;
      sp.cd = e.cd * it * Math.sqrt(it) * beam;
      L.addDynamic(sp);
    }
  }
  _flash(x, y, z, n, life = 0.35) {
    const fl = this._flashes || (this._flashes = []);
    if (fl.length > 6) fl.shift();
    fl.push({ x, y, z, cd: 1.5 * n, age: 0, life });
  }

  // Feed particle emitters (tyre/floor spray, smoke, verge dust, debris) and analytic wake car list (render/particles.js).
  _effects(dt) {
    const fx = this.fx;
    if (!fx || dt <= 0) return;
    // Fractions of swept volume entering the suspended modes at 70 m/s.
    // Calibrated at 0.5 mm and 0.38 m tread to preserve 5 m²/s of
    // extinction area in each mode. The remaining water drains or is
    // carried by the short-lived ballistic sheet. (A car at 250 km/h in 10 mm/h of rain: some 2.4 kg/s, or about
    // 14 g/m3 over its wake. FHWA-HRT-15-062 puts the spray behind a lorry in 17 mm/h at 3 to 25 g/m3.)
    const F_FINE = 0.005, F_COARSE = 0.032, D_FINE = 40e-6, D_COARSE = 250e-6, U_REF = 70, FLOOR = 0.6;
    // A tyre's tread band: K a joule of sliding, and how fast it cools (s); its flash in the contact patch, K per W
    // per root second there (see below). The smoke (m^2 of extinction cross-section a joule past its smoke point)
    // and the dust (a joule spent in the ground: gravel's fines; the soil under torn turf), and a stone or a clod or
    // cutting thrown for every E_ joules
    const K_BAND = 2.5e-4, TAU_BAND = 3, K_FLASH = 0.031, K_SMOKE = 1.2e-4, K_DUST_GRAVEL = 1.5e-4, K_DUST_SOIL = 5e-5, E_STONE = 150, E_TURF = 120;
    const cars = this.race.cars, cw = this.camera.world, cx = cw[12], cy = cw[13], cz = cw[14];
    const { tread, water, bits, floor, plume } = this._fx, depths = this.sprayDepths, airCars = this._airCars;
    const wet = this.wet || 0;                          // water on the track (main.js sets it from the weather)
    const wk = clamp((wet - 0.2) / 0.65, 0, 1), rate = this.renderer?.rainRate || 0;
    const frame = this._drainFrame || (this._drainFrame = {});
    // The line the cars have dried, as the road draws it (roadmesh.js dryLine): the share of the film left at (s, d)
    const lineD = this.track.lineD, lineDry = lineD ? 1 - smoothstep(0.62, 0.9, wet) : 0;
    const lineFilm = (s, d) => {
      if (!(lineDry > 0)) return 1;
      const n = lineD.length, e = d - lineD[((Math.round(s / this.track.ds) % n) + n) % n], a = e / 1.05, b = e / 2.4;
      return 1 - 0.85 * lineDry * Math.min(1, 1.25 * (0.5 * Math.exp(-a * a) + 0.6 * Math.exp(-b * b)));
    };
    depths.fill(0); airCars.length = 0;
    fx.film = REFERENCE_FILM * wk * wk; fx.humidity = this.renderer?.rain > 0 ? 0.97 : 0.85;
    fx.track = this.track;
    // the car nearest to 8 m ahead of the camera: its film is the particles' (fx.film)
    const ax = cx - cw[8] * 8, ay = cy - cw[9] * 8, az = cz - cw[10] * 8;
    // From the wheels' contact points to the drawn pose (s): they are from the start of the last step, but from its end
    // on a standing start's formation lap, which places the cars instead of driving them (race.js _standingFormation)
    const placed = this.race.standingStart && this.race.phase === 'formation';
    const drawn = (this.race.alpha - (placed ? 1 : 0)) * this.race.h;
    let focus = -1, fd = 45 * 45;
    for (let i = 0; i < cars.length; i++) {
      const p = cars[i].pos, d2 = (p[0] - ax) ** 2 + (p[1] - ay) ** 2 + (p[2] - az) ** 2;
      if (d2 < fd) { fd = d2; focus = i; }
    }
    // Every car within 160 m of the camera throws its spray, smoke and dust in full (fewer puffs further off), and those
    // within 150 m carry the wake that lifts and spreads it (airflow.js holds 20, a full field).
    for (let i = 0; i < cars.length; i++) {
      const c = cars[i], p = c.pos, dist = Math.hypot(p[0] - cx, p[1] - cy, p[2] - cz);
      if (dist > 300) continue;
      const near = dist < 160, lod = dist < 40 ? 1 : dist < 90 ? 0.5 : 0.25, v = c.vel, sp = c.speed;
      const f = c.fwd, u = c.up, r = c.right, dm = this.carModels[i]?.dims || {}, P = c.p;
      const w2 = c.wheels[2], w3 = c.wheels[3];
      // The wheels' contact points are from the start of the last step (vehicle.js), and the car is drawn between that
      // and its end (race.alpha), up to 22 cm on at 80 m/s: what it throws starts where it is drawn (a network race's
      // other cars are placed there already)
      const lead = c.remote ? 0 : drawn;
      const ox = v[0] * lead, oy = v[1] * lead, oz = v[2] * lead;
      // the car in the air: its frame at the rear axle, size and aero (airflow.js)
      if (dist < 150) {
        const wb = dm.wheelbase || 3.4, len = dm.length || wb + 2, width = dm.width || 1.95, ht = Math.min(dm.height || 1, 1.1);
        const open = P.carClass === 'f1';
        const ac = this._airPool[airCars.length];
        ac.a[0] = (w2.cx + w3.cx) / 2 + ox; ac.a[1] = (w2.cy + w3.cy) / 2 + oy; ac.a[2] = (w2.cz + w3.cz) / 2 + oz;
        ac.f = f; ac.u = u; ac.r = r; ac.v = v;
        ac.width = width; ac.height = ht; ac.rear = Math.max(0.4, (len - wb) * 0.45); ac.front = wb + (len - wb) * 0.55;
        ac.span = open ? Math.min(1.23, width) : width * 0.9; ac.wingH = ht * 0.85;
        // (an open-wheeler's body ends inside its wheels: taken as wide as the car, the box swallowed the front tyres
        // and their spray, which was moved to the tail with what closed wheel arches catch)
        ac.body = open ? Math.min(0.58, width / 2) : width / 2;
        ac.df = aeroDownforce(P, sp); ac.cd = sp > 1 ? aeroDrag(P, sp) / (0.6 * sp * sp) : 0;
        airCars.push(ac);
      }
      let qW = 0, qS = 0, qL = 0, qD = 0;                // a distant car: cross-sections this frame (m^2)
      const puff = (x, y, z, hw, ht, back, media, count, mode, scale, volume) => fx.media(x + ox, y + oy, z + oz, v[0], v[1], v[2], f, u, r, hw, ht, back, media, count, mode, scale, volume, sp * dt);
      const at = sp / U_REF;
      const road = wk > 0 && (rate > 0.05 || lineDry > 0) ? this.track.frame(c.s, frame) : null;
      let film = sweptFilm(road, c.d, rate, wk);
      if (i === focus) fx.film = film;
      if (film > 0) film *= lineFilm(c.s, c.d);
      for (let k = 0; k < 4; k++) {
        const w = c.wheels[k];
        if (!w.contact) continue;
        if (this.renderer.tracks) this.renderer.tracks.wheel(i * 4 + k, w, w.radius, wet);      // ruts, pressed grass, rubber, parted water
        const sf = w.surface, loose = sf === 2 || sf === 3, tw = (k < 2 ? P.tire?.treadF : P.tire?.treadR) || (k < 2 ? 0.3 : 0.38);
        // ---- water off the tyre
        if (film > 0 && !loose && sp > 5) {
          // The front tyres meet the water as it lies. A rear tyre running in a front's track meets what that tyre
          // left 40 ms earlier, some 40 per cent of the film, over the width the two share; through a corner the
          // rears run inside the fronts (by wb^2 / 2R) and find fresh water again
          const d = road ? (w.cx - road.x) * road.lx + (w.cz - road.z) * road.lz : c.d;
          let filmW = sweptFilm(road, d, rate, wk) * lineFilm(c.s, d);
          depths[i] += 0.25 * filmW;
          if (k >= 2) {
            const tf = P.tire?.treadF || 0.3, wbk = dm.wheelbase || 3.4;
            const off = wbk * wbk * Math.abs(c.angVelB ? c.angVelB[1] : 0) / (2 * Math.max(sp, 5));
            filmW *= (1 - 0.6 * Math.min(1, tf / tw) * clamp(1 - off / tf, 0, 1));
          }
          const Vd = tw * filmW * sp;
          // Road speed sets the volume swept up. Tread speed sets how finely it breaks up
          // (a sliding wheel can turn much faster or slower than the car is travelling).
          const scale = spraySizeScale(w.omega * w.radius);
          const area = 3 * Vd * at * dt / scale;
          const qf = area * F_FINE / D_FINE, qc = area * F_COARSE / D_COARSE;
          if (near) {
            // Ballistic samples supply the glints and impacts. The sheet gets a volume every frame,
            // including frames too short to emit a whole droplet sample.
            const n = whole(water, i * 4 + k, (k < 2 ? 150 : 210) * lod * clamp(sp / 40, 0.2, 1) * dt);
            if (n) fx.tyreWater(w.cx + ox, w.cy + oy, w.cz + oz, v[0], v[1], v[2], f, u, r, w.radius, tw, 0.3 * Vd * dt, n, scale);
            puff(w.cx, w.cy, w.cz, tw / 2 + 0.08, 2 * w.radius, 1.2, [qf, qc], 2 + Math.ceil(10 * lod), 1, scale, 0.3 * Vd * dt);
          } else qW += qf + 0.2 * qc;
        }
        // ---- the tyre sliding: the power it spends in its contact patch, F v_slip, which heats its tread
        const vl = Math.abs(w.vl), wr = w.vl * (1 + w.slipRatio);         // (wr: the tread's speed round the wheel, w R)
        const vSlip = Math.min(Math.hypot(Math.abs(w.slipRatio) * Math.max(vl, 1), Math.tan(Math.abs(w.slipAngle)) * vl), 60);
        const Pslip = Math.hypot(w.Fa, w.Fs) * vSlip;
        // Short of the peak of grip most of the patch still holds and the heat goes into the whole tread as it turns
        // (at the limit through a corner a tyre runs at a hundred degrees, not three); past it the patch slides
        const Pslide = Pslip * smoothstep(0.9, 1.6, w.slip);
        // The rubber's surface where it slides (K over the air): the tread band's own heat, gathered over seconds,
        // and the flash over it in the patch, from the heat flux there (half the power into the rubber, over 0.03 m^2)
        // over the time each bit of tread spends in the patch (0.15 m at the tread's speed; a locked one stays):
        // 2 q sqrt(t / pi) / e for rubber's effusivity e of 600. A lock at 190 km/h flashes it 500 degrees within
        // milliseconds, a drift 100-150, a tyre at the limit through a corner a few. Rubber smokes from 200-250 C,
        // as its oils and then the rubber itself pyrolyse.
        const ti = i * 4 + k;
        tread[ti] = (tread[ti] + K_BAND * Pslide * dt) / (1 + dt / TAU_BAND);
        const Tsurf = tread[ti] + K_FLASH * Pslide * Math.sqrt(Math.min(0.15 / Math.max(Math.abs(wr), 0.1), 0.1));
        let kk = 0;
        if (!loose) {
          // The smoke: about 1 / 8000 m^2 of extinction cross-section a joule of sliding past the rubber's smoke point
          // (some 5 g/s of aerosol off a hard lock at 190 km/h, a white trail as thick as the tyre, thinning as the
          // wake spreads it; at the limit through a corner, none). Water on the road takes the heat instead.
          const dry = 1 - clamp(wet * 1.25, 0, 0.97);
          const qs = K_SMOKE * Pslide * smoothstep(180, 320, Tsurf) * dry * dt;
          if (qs > 2e-4) {
            if (near) puff(w.cx, w.cy, w.cz, tw / 2, 0.12, 0.3, [0, 0, qs], 2 + Math.ceil(6 * lod));
            else qS += qs;
          }
          if (film > 0 && w.slip > 1.3) {
            const vs = Math.min(Math.max(Math.abs(w.slipRatio), Math.abs(Math.tan(w.slipAngle))), 3) * Math.max(sp, 3);
            kk = clamp((w.slip - 1.3) * 0.7, 0, 1) * clamp(vs / 7, 0, 1) * clamp(w.load / 3200, 0.3, 1.4);
            if (kk > 0.04) {
              const lv = 0.5 * tw * film * vs * kk;              // the film squeezed out (m^3/s)
              if (near) {
                const n = whole(bits, ti, 70 * kk * lod * dt);
                if (n) fx.lockWater(w.cx + ox, w.cy + oy, w.cz + oz, v[0], v[1], v[2], f, u, r, lv * dt, n * 2);
                puff(w.cx, w.cy, w.cz, tw / 2 + 0.1, 0.3, 0.4, [3 * lv * F_FINE / D_FINE * dt, 3 * lv * F_COARSE / D_COARSE * dt], 2 + Math.ceil(4 * lod), 0, 1, lv * dt);
              } else qW += 3 * lv * F_FINE / D_FINE * dt;
            }
          }
        }
        // ---- off the track: dust, stones, turf and cuttings, as much as the power the tyre spends in the ground. In
        // gravel that is the plough, (0.2-0.4) of the load at speed, some 60 kW a wheel at 150 km/h: stones and their
        // dust. Turf a tyre rolling over only flattens; sliding or spinning, it tears it up, clods and cuttings and the
        // soil under them. Wet, the dust stays down.
        if (loose && sp > 1) {
          const gravel = sf === 3, Proll = Math.abs(w.Fres * vl), dry = 1 - 0.85 * wk;
          const stones = w.gravelFraction >= 0 ? w.gravelFraction : Number(gravel);
          const rockWork = stones * (Proll + Pslip);
          const soilWork = (1 - stones) * (0.2 * Proll + Pslip);
          const dust = K_DUST_GRAVEL * rockWork * dry * dt;
          const dirt = K_DUST_SOIL * soilWork * dry * dt;
          if (near) {
            if (dust + dirt > 2e-4) puff(w.cx, w.cy, w.cz, tw / 2 + 0.1, 0.25, 0.5, [0, 0, 0, dust, dirt], 2 + Math.ceil(8 * lod));
            // (a parcel for every E_ joules, near the camera, each of as many stones or clods as the ground gives up for
            // that: thousands of stones a second off a tyre in gravel at speed)
            const n = whole(bits, ti, (rockWork / E_STONE + soilWork / E_TURF) * lod * dt);
            if (n) fx.bits(w.cx + ox, w.cy + oy, w.cz + oz, v[0], v[1], v[2], f, u, r, sf, n, w.radius, wr, tw, (gravel ? E_STONE / 4 : E_TURF / 20) / lod);
          } else { qL += dust; qD += dirt; }
        }
      }
      // ---- water from the floor, thrown out of the diffuser.
      if (film > 0 && sp > 15 && w2.contact && w3.contact) {
        const wb = dm.wheelbase || 3.2, len = dm.length || wb + 1.9;
        const back = Math.min(0.7, 0.6 * (len - wb) / 2), lift = 0.6 * (dm.wheelRadiusR || dm.wheelRadius || 0.35);
        const half = Math.max(0.2, (dm.trackR || 1.5) / 2 - 0.3);
        const kd = Math.min(at * at, 1.3) * FLOOR;
        const Vd = 0.15 * 2 * half * film * sp * kd;
        const qf = 1.5 * 3 * Vd * F_FINE * at / 0.15 / D_FINE * dt, qc = 1.5 * 3 * Vd * F_COARSE * at / 0.15 / D_COARSE * dt;
        const mx = 0.5 * (w2.cx + w3.cx) - f[0] * back + u[0] * lift, my = 0.5 * (w2.cy + w3.cy) - f[1] * back + u[1] * lift, mz = 0.5 * (w2.cz + w3.cz) - f[2] * back + u[2] * lift;
        if (near) {
          const n = whole(floor, i, 60 * kd * lod * dt);
          if (n) fx.floorWater(mx + ox, my + oy, mz + oz, v[0], v[1], v[2], f, u, r, half, Vd * dt, n);
          puff(mx, my - lift, mz, half, lift + 0.25, 0.6, [qf, qc], 2 + Math.ceil(10 * lod), 2, 1, Vd * dt);
        } else qW += qf + 0.2 * qc;
      }
      const area = qW + qS + qL + qD, puffs = fx.plumeRate * dt;
      if (area > 0.12 * dt) {
        const n = whole(plume, i, puffs);
        if (n) fx.farSource(p[0], p[1] + 0.7, p[2], v, f, u, r, n, area / puffs, [qW, qS, qL, qD]);
      }
    }
    fx.setCars(airCars);
    const wd = this.renderer.wind;
    fx.wind[0] = wd[0] * 1.2 * wd[2]; fx.wind[2] = wd[1] * 1.2 * wd[2];
    fx.update(dt);
  }

  _fxEvent(e) {
    const fx = this.fx, cars = this.race.cars, cw = this.camera.world;
    if (e.type === 'backfire') {
      // Unburnt fuel lights in the hot pipe: a burst of some 0.1 s, no two alike (_flame draws it)
      (this._burns ||= [])[e.car] = { age: 0, life: 0.09 + 0.07 * Math.random(), size: 0.5 + 0.4 * Math.random(), seed: Math.random() };
      return;
    }
    if (e.x === undefined || Math.hypot(e.x - cw[12], e.z - cw[14]) > 300) return;
    if (e.type === 'collision') {
      const a = cars[e.a].vel, b = cars[e.b].vel;
      const ns = Math.min(16, 3 + Math.floor(e.impulse / 1500));
      fx.sparks(e.x, e.y, e.z, (a[0] + b[0]) * 0.5, 0, (a[2] + b[2]) * 0.5, ns, 5, 3.5);
      this._flash(e.x, e.y, e.z, ns);
      return;
    }
    const v = cars[e.car].vel;
    if (e.type === 'bottom') {
      // The power the skid block loses, mu N v (mu 0.3, as vehicle.js): a brush at speed some 150 kW, a hard strike past
      // 1 MW. It sets how many particles leave, and with the speed how high they are thrown.
      const slide = Math.hypot(v[0], v[2]), power = 0.3 * e.load * slide;
      const ns = clamp(Math.round(power / 35e3), 1, 36);
      fx.sparks(e.x, e.y, e.z, v[0], v[1], v[2], ns, 2.5, 0.3 + 0.015 * slide + 1.5 * Math.min(1, power / 1.2e6));
      this._flash(e.x, e.y, e.z, ns);
    } else if (e.type === 'wallHit') {
      const ns = Math.min(40, 8 + Math.floor(e.speed * 5));
      fx.sparks(e.x, e.y, e.z, v[0], v[1], v[2], ns, 7, 5);
      this._flash(e.x, e.y, e.z, ns);
      const cr = cars[e.car];
      fx.media(e.x, e.y - 0.3, e.z, v[0] * 0.5, 0, v[2] * 0.5, cr.fwd, cr.up, cr.right, 0.4, 0.8, 0.3, this._wallDust, 12);
    } else if (e.type === 'wallScrape') { fx.sparks(e.x, e.y, e.z, v[0], v[1], v[2], 5, 3, 2.5); this._flash(e.x, e.y, e.z, 5); }
  }

  _onEvent(e) {
    const race = this.race, pi = race.playerIndex;
    if (this.fx) this._fxEvent(e);
    if (e.type === 'respawn') {
      this.cars.resetMotion(e.car);
      this.people?.resetMotion(e.car);
      if (this.heads[e.car]) this.heads[e.car] = new DriverHead();
      if (e.car === (race.player ? pi : this.follow)) this.camera.reset();
    }
    else if (e.type === 'sector' && e.car === pi) {
      this.sectorState[e.sector] = e.overallBest ? 'best' : e.best ? 'pb' : 'slower';
      this.sectorTime[e.sector] = e.time;
      if (e.sector === 0) { this.sectorState[1] = 'none'; this.sectorState[2] = 'none'; this.sectorTime[1] = 0; this.sectorTime[2] = 0; this.sectorClear = 0; }
    } else if (e.type === 'lap' && e.car === pi) {
      // (a time trial's stored best stands until a lap beats it, and not a lap that was rewound: flashback.js)
      if (e.best && !(this.bestLap > 0 && e.time >= this.bestLap) && !(this.opts.hotlap && this.flashback?.used > 0)) {
        this.bestTrace.set(this.trace); this.hasBest = true;
        if (this.opts.hotlap) { this.bestLap = e.time; this.newBest = true; }
      }
      this.trace.fill(0);
      this.sectorClear = 6;
    } else if (e.type === 'finish' && e.car === pi) this._drive = this._driveNow();
  }

  // The circuit's extent for the Le Mans start's overview: the centre of its centreline's bounds and the radius about
  // it (m), worked out once per track.
  _circuitMap() {
    const tr = this.track;
    if (this._map && this._mapTrack === tr) return this._map;
    const { minX, maxX, minZ, maxZ } = tr.bounds, cx = (minX + maxX) / 2, cz = (minZ + maxZ) / 2;
    let y = 0, radius = 0;
    for (let i = 0; i < tr.n; i++) {
      y += tr.py ? tr.py[i] : 0;
      radius = Math.max(radius, Math.hypot(tr.px[i] - cx, tr.pz[i] - cz));
    }
    this._mapTrack = tr;
    return (this._map = { cx, cy: y / Math.max(1, tr.n), cz, radius });
  }

  isLeMansBoarding() {
    const r = this.race, pl = r?.player;
    return !this.demo && !!r?.lemans && !!pl && r.boardStage(pl, this._lmStage).stage !== 'away';
  }
  cycleCamera() {
    if (this.isLeMansBoarding()) return this.camera.toggleLeMansView();
    this.camera.cycle();
    return null;
  }
  _setCameraModel(i) {
    const model = this.carModels[i];
    this.camera.setModel(model.anchors, model.dims, modelClass(model));
  }
  // (the race's 'respawn' event resets the car's motion, the driver's head and the camera: _onEvent)
  respawn() { this.race?.respawnPlayer(); }
  skipFormation() { if (this.race && this.race.phase === 'formation') { this.race.skipFormation(); for (let i = 0; i < this.race.cars.length; i++) { this.cars.resetMotion(i); this.people?.resetMotion(i); } this.camera.reset(); } }

  _projectHaloHud(i) {
    const guide = this.carModels[i].anchors.haloGuide, cam = this.camera, rs = this.rs[i];
    if (!guide) return null;
    const screen = this._haloScreen;
    const layout = this._haloLayout;
    let bottom = -Infinity;
    for (let k = 0; k < guide.length; k++) {
      const w = quat.point(this._haloWorld, rs.pos, rs.quat, guide[k]);
      const p = screen[Math.min(k, 2)];
      if (cam.project(w[0], w[1], w[2], p) <= 0.12) {
        if (k < 2) return null;
        continue;
      }
      if (k >= 2 && p[1] > bottom) { bottom = p[1]; layout.x = p[0]; }
    }
    if (!Number.isFinite(bottom)) return null;
    const [left, right] = screen;
    layout.y = bottom;
    layout.width = Math.abs(right[0] - left[0]) * 0.55;
    return layout;
  }

  // Plain-data state for the HUD (see src/ui/ui.js for the contract).
  snapshot() {
    const race = this.race, pl = race.player, E = this.entries;
    if (!pl) return null;
    const p = pl.p, order = race.order, place = pl.place;
    const lapT = pl.lap >= 1 && race.phase !== 'formation' ? race.time - pl.lapStart : 0;
    let delta = null;
    if (this.hasBest && pl.lap >= 1 && this.state === 'racing') {
      const x = pl.s / MARK, m = Math.min(this.bestTrace.length - 2, Math.floor(x)), b0 = this.bestTrace[m], b1 = this.bestTrace[m + 1] || b0;
      if (b0 > 0 || m === 0) delta = lapT - (b0 + (Math.max(b1, b0) - b0) * (x - m));
    }
    const ahead = place >= 2 ? order[place - 2] : -1, behind = place < order.length ? order[place] : -1;
    const s = this.snap || (this.snap = { standings: [], sectors: [{}, {}, {}], minimap: { cars: new Float32Array(order.length * 2), playerIndex: 0 } });
    s.phase = race.phase; s.timeToGreen = race.timeToGreen;
    s.standingStart = race.standingStart; s.startLights = race.startLights; s.start = race.start;
    s.speed = pl.speed; s.gear = pl.gear; s.rpm = pl.rpm; s.rpmMax = p.redline; s.rpmShift = p.shiftUpRpm;
    s.throttle = pl.throttle; s.brake = pl.brake; s.boostEnergy = pl.boostEnergy; s.boostActive = pl.boostActive;
    s.tc = pl.tcActive; s.abs = pl.absActive;
    // for the car panel and the steering wheel's screen: which view is up, and the energy and aero state
    const cam = this.camera, ae = pl.aero, A = this.carModels[race.playerIndex].anchors;
    s.view = cam.orbit > 0 ? '' : cam.view; s.rearView = !!cam.lookBack;
    s.shift = pl.rpm >= p.shiftUpRpm && pl.gear > 0 && pl.gear < p.ratios.length;      // the shift light
    s.boarding = this.isLeMansBoarding();
    s.isF1 = modelClass(this.carModels[race.playerIndex]) === 'f1';
    s.energyName = s.isF1 ? 'ERS' : p.boostPower > 0 ? 'Hybrid' : '';      // ('': no hybrid, so no charge to show)
    s.straightMode = !!ae.straightMode;
    // Overtake (F1): 0 off, 1 switched on (waiting for full throttle), 2 deploying the extra 100 kW
    s.overtake = s.isF1 ? (this.overtakeOn ? (pl.overtake === 2 ? 2 : 1) : 0) : this.overtakeRequested && pl.boostActive ? 2 : 0;
    s.haloHud = s.isF1 && s.view === 'tcam' && !s.rearView ? this._projectHaloHud(race.playerIndex) : null;
    s.regen = pl.regenPower > 2000;                                  // harvesting under braking
    // ('': fixed wings, nothing to show)
    s.aeroMode = !(p.activeAero.lowDragTrim > 0) ? '' : ae.airBrake > 0.3 ? 'brake' : (s.isF1 ? ae.straightMode > 0 : ae.lowDrag > 0.5) ? 'low' : 'high';
    s.aeroNames = s.isF1 ? F1_AERO_NAMES : null;
    // apparent height of the wheel display (CSS px): below a readable size the cockpit view adds a small speed read-out
    s.wheelDisplay = !!A.wheelDisplay; s.displayPx = 0;
    if (!s.isF1 && s.view === 'cockpit' && A.wheelDisplay) {
      const D = A.wheelDisplay, rs = this.rs[race.playerIndex], w = quat.point(this._wp || (this._wp = [0, 0, 0]), rs.pos, rs.quat, D.centre), e = cam.eye;
      s.displayPx = Math.hypot(D.up[0], D.up[1], D.up[2]) / (Math.hypot(w[0] - e[0], w[1] - e[1], w[2] - e[2]) * Math.tan(cam.fovY / 2)) * window.innerHeight;
    }
    s.lap = clamp(pl.lap, 1, race.laps); s.laps = race.laps; s.place = place; s.cars = order.length;
    // a timed race: the time left (0: the lap the leader is on is the last), with no lap count until the flag
    s.timeLeft = !race.duration ? -1 : race.phase === 'formation' || race.phase === 'grid' ? race.duration : Math.max(0, race.duration - race.time); s.flagged = race.flagged;
    s.lapTime = lapT; s.lastLap = pl.lastLap; s.bestLap = pl.bestLap; s.delta = delta;
    s.sector = pl.sector;
    for (let i = 0; i < 3; i++) { s.sectors[i].time = this.sectorTime[i]; s.sectors[i].state = this.sectorState[i]; }
    // (tip: the engineer's word about that rival, game/rivals.js)
    const ga = s._gapAhead || (s._gapAhead = { name: '', code: '', gap: 0, tip: '' });
    const gb = s._gapBehind || (s._gapBehind = { name: '', code: '', gap: 0, tip: '' });
    if (ahead >= 0) { ga.name = E[ahead].name; ga.code = E[ahead].code; ga.gap = pl.gapAhead; ga.tip = E[ahead].rival?.ahead || ''; s.gapAhead = ga; } else s.gapAhead = null;
    if (behind >= 0) { gb.name = E[behind].name; gb.code = E[behind].code; gb.gap = race.cars[behind].gapAhead; gb.tip = E[behind].rival?.behind || ''; s.gapBehind = gb; } else s.gapBehind = null;
    for (let i = 0; i < order.length; i++) {
      const ci = order[i], c = race.cars[ci], e = E[ci];
      const row = s.standings[i] || (s.standings[i] = {});
      row.id = ci; row.place = i + 1; row.code = e.code; row.name = e.name; row.team = e.team.name; row.color = e.color;
      row.gap = i === 0 ? 0 : c.gapLeader; row.isPlayer = e.isPlayer; row.lastLap = c.lastLap; row.finished = c.finished;
      row.tyre = c.tyres ? c.tyres.compound.code : '';
      s.minimap.cars[i * 2] = c.pos[0]; s.minimap.cars[i * 2 + 1] = c.pos[2];
    }
    s.minimap.playerIndex = place - 1;
    s.wrongWay = pl.wrongWay; s.offTrack = pl.offTrack; s.outside = pl.outside; s.outLeft = pl.outLeft; s.raceTime = race.time; s.evening = this.evening;
    // the player's tyres, front left, front right, rear left, rear right: the tread left (0..1), the temperature (deg C), whether each is below
    // (-1), in (0) or above (1) its compound's temperature window, and the dirt on the dirtiest
    const ty = pl.tyres;
    if (ty) {
      const t = s._tyres || (s._tyres = { id: '', code: '', name: '', tread: [1, 1, 1, 1], temp: [0, 0, 0, 0], state: [0, 0, 0, 0], dirt: 0 });
      t.id = ty.compound.id; t.code = ty.compound.code; t.name = ty.compound.name; t.dirt = Math.max(ty.dirt[0], ty.dirt[1], ty.dirt[2], ty.dirt[3]);
      for (let i = 0; i < 4; i++) { t.tread[i] = 1 - ty.wear[i]; t.temp[i] = ty.temp[i]; t.state[i] = tyreState(ty.compound, ty.temp[i]); }
      s.tyres = t;
    } else s.tyres = null;
    return s;
  }

  // A qualifying session's result as a race's is laid out: the player's place on the grid, the laps as the
  // classification (time: the lap, gap: to pole, noTime: none set) and pole as the fastest lap.
  _qualifying() {
    const E = this.entries, pi = this.race.playerIndex, me = E[pi], q = classify(this.quali, this.race.player.bestLap);
    const rows = q.rows.map((r) => {
      const mine = r.id === 0, team = mine ? me.team : TEAMS[r.id >> 1], d = DRIVERS[r.id];
      return { car: mine ? pi : null, id: r.id, place: r.place, code: mine ? me.code : d[0].slice(0, 3), name: mine ? me.name : d[1], team: team.name, color: mine || team === me.team ? me.color : team.primary,
        time: r.time, gap: r.gap, lapsDown: 0, bestLap: r.time, isPlayer: mine, finished: r.time > 0, provisional: false, dsq: false, tyre: '', noTime: !r.time };
    });
    return { place: q.place, cars: rows.length, lap: rows[q.place - 1].time, gap: rows[q.place - 1].gap, grid: q.grid, rows };
  }

  // The player's race in numbers, now (results drive).
  _driveNow() {
    const race = this.race, pl = race.player;
    return { grid: race.playerIndex + 1, laps: pl.lapsDone, lapTimes: pl.lapTimes.slice(), putBacks: pl.respawns || 0, penalty: pl.penalty || 0,
      distance: Math.max(0, pl.raceDist), time: Math.max(0, race.time),
      // (the set the player ran, and the tread left on its most worn tyre)
      tyres: pl.tyres ? { name: pl.tyres.compound.name, code: pl.tyres.compound.code, tread: 1 - Math.max(...pl.tyres.wear) } : null };
  }

  // The classification as the results screen shows it. A car still running (provisional) has no result: its projected
  // finish is left out (time 0, no gap; the driver's own totalTime 0) and lapsDone says how far it is; gaps are to the
  // fastest car home (in a timed race, of those on the winner's laps: a car that took the flag laps down has lapsDown).
  // final: nothing here will change (everyone is home or flagged off, or no green was given); flagged: a timed race's
  // flag has fallen, so a car still running is on its last lap. A qualifying session shows its laps (_qualifying).
  results() {
    const race = this.race, E = this.entries, pl = race.player;
    const quali = this.quali ? this._qualifying() : null;
    const cls = race.getClassification();
    let fl = null, won = Infinity;
    const pi = race.playerIndex;
    for (const r of cls) {
      if (r.bestLap > 0 && (!fl || r.bestLap < fl.time)) fl = { code: E[r.car].code, time: r.bestLap, car: r.car };
      if (r.finished && !(r.lapsDown > 0) && r.time < won) won = r.time;
    }
    if (quali) { const pole = quali.rows[0]; fl = pole.time > 0 ? { code: pole.code, time: pole.time, car: pole.car } : null; }
    const mine = cls.find((r) => r.car === pi);
    return {
      place: quali ? quali.place : mine ? mine.place : pl.place, cars: quali ? quali.cars : cls.length, laps: race.laps, totalTime: mine && !mine.provisional ? mine.time : 0, dsq: !!mine?.dsq,
      provisional: !!mine?.provisional, lapsDone: pl.lapsDone, final: !!race.complete || (race.phase === 'finished' && race.leaderFinishTime < 0), flagged: race.flagged,
      bestLap: pl.bestLap, bestLapIsFastest: quali ? quali.place === 1 && quali.lap > 0 : !!fl && fl.car === pi, topSpeed: pl.topSpeed,
      classification: quali ? quali.rows : cls.map((r) => {
        const e = E[r.car];
        return { car: r.car, id: e.id, place: r.place, code: e.code, name: e.name, team: e.team.name, color: e.color, time: r.provisional ? 0 : r.time, gap: r.finished ? r.time - won : r.dsq ? Infinity : null,
          lapsDown: r.lapsDown, bestLap: r.bestLap, isPlayer: e.isPlayer, finished: r.finished, provisional: r.provisional, dsq: r.dsq, lapsDone: race.cars[r.car].lapsDone,
          tyre: race.cars[r.car].tyres?.compound.code || '' };
      }),
      fastestLap: fl ? { car: fl.car, code: fl.code, time: fl.time } : null,
      // a qualifying session: the place on the grid the lap earned, the lap and its gap to pole (0: none set), and
      // the grid as driver ids, pole first
      qualifying: quali ? { place: quali.place, cars: quali.cars, lap: quali.lap, gap: quali.gap, pole: quali.rows[0].time, poleCode: quali.rows[0].code, grid: quali.grid } : null,
      // the player's race in numbers, for the driver's card (game/profile.js raceReport): as it stood when they took the
      // flag (the results stay up while the others come home, and the car drives on)
      drive: this._drive || this._driveNow(),
      // a time trial: the medal times and the one this lap earned, the best lap on record and whether this beat it
      // (a lap with a flashback in it earns none and does not go on record)
      trial: this.medals ? { medals: this.medals, medal: this.flashback?.used > 0 ? -1 : medalFor(pl.bestLap, this.medals), best: this.bestLap, newBest: this.newBest, flashbacks: this.flashback?.used ?? 0 } : null,
    };
  }
}

export { Game, raceSeed, startSetting };
