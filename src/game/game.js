// Race session: owns the Race (physics + AI), feeds the car renderer and the camera, keeps the timing extras the
// HUD needs, and moves the sun along the chosen time of day as the race goes on.
import { finish } from '../core/pieces.js';
import { cabinTravel } from '../world/people/cabin.js';
import { RoadControls } from './roadControls.js';
import { Flashback } from './flashback.js';
import { Race, DEFAULT_ASSISTS, modelClass } from '../sim/race.js';
import { makeRenderState } from '../sim/vehicle.js';
import { CarCamera, DriverHead, cameraSubject } from './camera.js';
import { quat, clamp, mulberry32, srgbHex, smoothstep } from '../core/math.js';
import { TIME_OF_DAY } from '../core/sun.js';
import { TEAMS, DRIVERS, paintCar, tyreColor } from './teams.js';
import { medalTimes, medalFor } from './trial.js';
import { rivalLaps, classify } from './qualifying.js';
import { rivalOf } from './rivals.js';
import { driverProfile } from '../world/people/profiles.js';
import { makeDriverPose } from '../world/people/rig.js';
import { dryLine } from '../sim/weather.js';
import { REFERENCE_FILM, sweptFilm } from '../world/track/drainage.js';
import { rainLed, rearLampScale, rearStrips, tailLampCd, spraySizeScale } from '../render/particles.js';
import { aeroDownforce, aeroDrag } from '../sim/params.js';
import { RaceControl } from './signals.js';
import { instruments, measure, readings } from './telemetry.js';

const MARK = 5;       // metres between lap timing marks

// Cubic Hermite through adjacent distances. The final interval can be a fraction
// of a step. At endpoints or around a reset, use only the two known samples.
function readTrace(a, k, f, step, length) {
  const x = a[k], y = a[k + 1], linear = x + f * (y - x);
  if (!k || !(a[k - 1] >= 0 && a[k + 2] > 0)) return linear;
  const l = (y - a[k - 1]) * 0.5, r = (a[k + 2] - x) * step / Math.min(2 * step, length - k * step);
  const value = linear + f * (1 - f) * ((1 - f) * (l - y + x) - f * (r - y + x));
  return value >= Math.min(x, y) && value <= Math.max(x, y) ? value : linear;
}
// A seed for a race started on this machine: a new one each time, so that no two races share their weather (its
// showers and lightning), their field or their wait at the lights. (An online race's comes from the server; a race
// started without one, as the tools do, keeps the fixed seed it always had.)
const raceSeed = () => 1 + Math.floor(Math.random() * 0x7ffffffe);
const NO_TYRE_COLOR = [0, 0, 0];
// Adds to a running total and takes its whole part out of it (droplets, stones: the fraction waits for the next frame).
const whole = (total, i, amount) => { const a = total[i] + amount, n = Math.floor(a); total[i] = a - n; return n; };

// The Start setting a race follows, kept per kind of field: 'startF1' for a grid with a Formula 1 car in it, 'startLM'
// for Le Mans and GT3 cars only. classes: the drivers' car classes, the one choosing the field first; mixed: a field of
// two kinds was asked for (otherClass), which from three cars up (its second team) has both whoever drives. The Grid
// menu asks this too (ui.js startKey).
const startSetting = (classes, mixed, cars) => (classes.includes('f1') || (mixed && cars >= 3 && otherClass(classes[0]) === 'f1') ? 'startF1' : 'startLM');
// The other kind of car in a mixed field: Le Mans cars beside Formula 1 and GT3 cars, Formula 1 beside Le Mans and track cars.
const otherClass = (cls) => (cls === 'f1' || cls === 'gt3' ? 'lmh' : 'f1');
const CLASS_ORDER = ['f1', 'track', 'lmh', 'gt3'];        // a mixed grid, the quicker class first

// F1 active aero is two homologated states: corner mode, and straight mode in the FIA zones
const F1_AERO_NAMES = { high: 'Corner mode', low: 'Straight mode', brake: 'Corner mode' };
const WALL_DUST = [0, 0, 0, 0.6, 0];             // off a hard hit: m^2 of light gravel and concrete dust (render/particles.js media)

class Game {
  // o: { track, cars (renderer Cars), models (CarModel list, not empty), sampler (TerrainSampler), setEvening(t), renderer,
  //   lights, people, driverRig, fx (Particles), setStartLights (optional) }
  constructor(o) {
    Object.assign(this, o);
    const model = this.models[0];
    this.camera = new CarCamera(model.anchors, model.dims, modelClass(model));
    this.camera.sightLines = o.track.sightLines;
    this.timingLine = o.track.frame(0);
    this.camera.ground = o.track.surveyRoad ? (x,z) => o.track.surveyedGround(x,z).y : (x,z) => o.sampler.height(x,z);
    this.haloInCockpit = true;
    this.rs = Array.from({ length: 20 }, makeRenderState);
    this._driverPoses = Array.from({ length: 20 }, makeDriverPose);
    this._clock = 0;                  // the drivers' and wipers' own time (s): stands while paused
    // the road's height under a driver on foot
    const at = {}, spot = [0, 0, 0];
    this._groundY = (x, z) => { this.track.locate(x, z, at.i, at); return this.track.toWorld(at.s, at.d, spot)[1]; };
    this._airCars = []; this._airPool = Array.from({ length: 20 }, () => ({ a: [0, 0, 0] }));      // the wakes (airflow.js)
    this.race = null; this.entries = [];
    this.state = 'idle';              // then the race's phase: 'formation' | 'grid' | 'racing' | 'finished'
    this.paused = false; this.inputEnabled = true;
    this.evening = 0.3;
    this.events = [];                 // this frame's race events, for audio / HUD / effects
    this.finishClock = 0;
    this.glow = new Float32Array(4);
    this.snap = null;                 // the last snapshot()
    this._subject = {};               // what the camera follows (camera.js cameraSubject)
  }

  get player() { return this.race?.player; }

  // opts: { car, field, playerSlot (0-based grid slot), difficulty 0..1, assists, laps, start / startF1 / startLM,
  //   weather, timeOfDay, hotlap, duration (s: a timed race, sim/race.js), tyres ('auto' or a compound's id: a
  //   race on tyres that wear, sim/compound.js; not in a time trial or a network race), order (the grid as driver ids, pole
  //   first, with the player's 0 in playerSlot: a season's; otherwise the seed shuffles it), best ({ lap, marks }: a
  //   time trial's stored best lap and its trace, so the delta runs from the first lap), qualify ({ rivals: driver
  //   ids, the quickest on the day first }: with hotlap, the lap is a qualifying lap against theirs: game/qualifying.js) }
  // Network races add: role 'client', seed, ghostHumans, humans [{ slot, name, car }] (every driver, this one
  // included), heroSlot (the host's slot) and cars (the field's size). The field then comes out the same on every machine.
  start(opts) { this.enter(finish(this.prepare(opts))); }

  // Build behind the garage film. Leave the visible car, lights and session
  // alone until the whole field and its plans are ready to take over.
  *prepare(opts = {}) {
    // hotlap: the player alone on the circuit for one flying lap (Restart runs it again)
    const { hotlap, humans } = opts, n = hotlap ? 1 : clamp(Math.round(opts.cars ?? 20), 1, 20);
    let slot = hotlap ? 0 : clamp(opts.playerSlot ?? 15, 0, n - 1);
    const rnd = mulberry32(opts.seed ?? 4217);
    const given = opts.order?.length === n, ids = given ? opts.order.slice() : [...Array(n).keys()];
    if (!given) for (let i = n - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [ids[i], ids[j]] = [ids[j], ids[i]]; }
    const { models } = this, chosenIdx = Math.max(0, models.findIndex((m) => m.id === opts.car));
    const chosenClass = modelClass(models[chosenIdx]), secondClass = otherClass(chosenClass);
    const pools = { f1: [], track: [], lmh: [], gt3: [] };
    models.forEach((m, i) => pools[modelClass(m)].push(i));
    const mixed = opts.field === 'mixed' && pools[secondClass].length > 0 && n > 1;
    const teamClass = (team) => (mixed && team % 2 === 1 ? secondClass : chosenClass);
    const taken = { f1: 0, track: 0, lmh: 0, gt3: 0 };
    const teamModels = TEAMS.map((_, team) => {
      const cls = teamClass(team), pool = pools[cls], pick = pool[taken[cls]++ % pool.length];
      return team === 0 ? chosenIdx : pick;
    });
    // a mixed field lines up its quicker class first; the player starts within their own class
    if (mixed) {
      const rank = (id) => CLASS_ORDER.indexOf(teamClass(id >> 1)), first = Math.min(...ids.map(rank));
      ids.sort((a, b) => rank(a) - rank(b));
      const nFirst = ids.filter((id) => rank(id) === first).length;
      if (!humans) slot = CLASS_ORDER[first] === chosenClass ? clamp(slot, 0, nFirst - 1) : clamp(slot, nFirst, n - 1);
    }
    const heroSlot = opts.heroSlot ?? slot, k = ids.indexOf(0);
    [ids[k], ids[heroSlot]] = [ids[heroSlot], ids[k]];
    const entries = ids.map((id, gridSlot) => {
      const teamIdx = id >> 1, team = TEAMS[teamIdx], d = DRIVERS[id], isPlayer = gridSlot === slot, factory = teamIdx === 0;
      // a network race's drivers take their own names and cars
      const human = humans?.find((h) => h.slot === gridSlot), humanCar = human && models.findIndex((m) => m.id === human.car);
      const modelIdx = humanCar >= 0 ? humanCar : teamModels[teamIdx], own = factory ? models[modelIdx] : {};
      const code = human ? human.name.replace(/[^\p{L}]/gu, '').slice(0, 3).toUpperCase() || 'DRV' : d[0];
      return {
        id, team, code, name: human ? human.name : d[1], number: team.numbers[id & 1],
        color: own.primary || team.primary, accent: own.accent || team.accent, pattern: own.pattern ?? team.patterns[id & 1],
        modelIdx, isPlayer, factory,
        rival: humans || isPlayer ? null : rivalOf(id),            // (a race against the AI: rivals with a style)
      };
    });
    const carModels = entries.map((e) => models[e.modelIdx]);
    const drivers = [chosenClass, ...(humans || []).map((h) => modelClass(models.find((m) => m.id === h.car)))];
    const start = opts.start ?? opts[startSetting(drivers, mixed, n)];
    const race = yield* Race.building({
      track: this.track, laps: opts.laps ?? 3, duration: opts.duration, carCount: n, playerSlot: slot, weather: opts.weather,
      models: carModels, start, flyingStart: hotlap ? { distance: this.track.def.flyingDistance } : null, hotlap: !!hotlap,
      difficulty: opts.difficulty ?? 0.62, assists: { ...DEFAULT_ASSISTS, ...opts.assists }, seed: opts.seed ?? 20261121,
      role: opts.role, humanSlots: humans?.map((h) => h.slot), ghostHumans: opts.ghostHumans,
      drivers: entries.map((e) => e.rival),
      tyres: !humans && !hotlap && opts.tyres && opts.tyres !== 'off' ? { compound: opts.tyres } : null,
    });
    return { opts, race, entries, carModels };
  }

  enter({ opts, race: r, entries, carModels }) {
    const { hotlap } = opts, { playerIndex: slot, carCount: n } = r;
    this.opts = opts; this.race = r; this.entries = entries; this.carModels = carModels;
    this.overtakeRequested = false; this.overtakeOn = false;
    this.snap = null;
    // the last race's spark lights and a network race's hook (online.js sets it again)
    this._flashes = []; this._burns = []; this.afterStep = null;
    this.flashback = hotlap && !opts.qualify ? new Flashback() : null;
    this.raceControl = new RaceControl(this.posts);
    this.renderer.signals = this.raceControl.words;
    this.marshal = '';
    // Local helmets follow every physics impulse, including replay. Network
    // opponents arrive already interpolated and use the display clock below.
    this.heads = r.cars.map(c => new DriverHead(c));
    this._onTick = h => {
      if (r.control) this._traceLap();
      measure(this.instruments, r, h);
      for (const c of r.cars) if (!c.remote) this.heads[c.index].update(h, c);
    };
    this._lampOrder = r.cars.map((_, i) => ({ i, d2: 0 }));
    this._stages = r.cars.map(() => ({ stage: 'drive', t: 1 }));
    // what a race server needs to run the same race (server/room.mjs): the car models as physics metadata only
    this.raceOptions = { laps: r.laps, weather: r.weather.kind, start: r.start, difficulty: r.difficulty,
      models: this.carModels.map((m) => ({ id: m.id, class: m.class, dims: m.dims })) };
    // Share one forecast set across the field if tyre wear is off.
    this.sunDuration = r.duration || r.laps * Math.min(...Array.from(r.lines.values(), line => line.plannedLap()));
    this.instruments = instruments(r, this.sunDuration);
    this.entries.forEach((e, i) => {
      const mdl = this.carModels[i], team = TEAMS.indexOf(e.team);
      this.cars.setModel(i, e.modelIdx);
      paintCar(this.cars, i, mdl, e, modelClass(mdl) === 'f1' ? tyreColor(r.cars[i].tyres || this.instruments.fallback) : NO_TYRE_COLOR);
      const pr = driverProfile(e.id), suitPri = srgbHex(e.color), suitAcc = srgbHex(e.accent);
      // Teammate helmet contrast: car #1 leans crisp white/primary, car #2 leans bold primary/accent
      const helmBase = (e.id & 1) === 0
        ? suitPri.map((c) => 0.72 + c * 0.25)
        : suitPri.map((c, k) => 0.18 + c * 0.68 + suitAcc[k] * 0.14);
      this.people.setStyle(i, suitPri, suitAcc, helmBase, team % 4, pr.helmetPattern, pr.build, team, e.id);
      this._cutMotion(i);
    });
    this.people.visible = this.cars.visible = n;
    this.fx.clear();
    // the emitters' state (_effects): the treads' heat (K) and the fractions waiting per wheel, per diffuser and per
    // distant plume; and the water each car runs through (m), for the glass behind it (windscreen.js)
    const perCar = (k) => new Float32Array(n * k);
    this._fx = { tread: perCar(4), water: perCar(4), bits: perCar(4), floor: perCar(1), plume: perCar(1) };
    this.sprayDepths = perCar(1);
    const own = this.carModels[slot];
    this.roadControls = own.wiper ? new RoadControls() : null;
    this.state = r.phase;
    this.finishClock = 0; this.paused = false;
    this.camera.lookBack = false;
    this.camera.lemansView = 'chase';
    this.camera.reset();
    this.camera.setModel(own.anchors, own.dims, modelClass(own));
    const marks = Math.ceil(this.track.length / MARK) + 1;
    this.trace = new Float32Array(marks); this.hasBest = false;
    // a time trial: the medal times for this car, and the stored best lap to beat (newBest: this session beat it)
    // Saved laps from before the 5 m sampler have only times at 20 m intervals.
    const nBest = opts.best?.marks?.length;
    const best = hotlap && (nBest === marks || nBest === Math.ceil(this.track.length / 20) + 1) ? opts.best : null;
    this.bestTrace = new Float32Array(best ? nBest : marks);
    this.bestLap = best ? best.lap : 0; this.newBest = false;
    this.tracePoint = { d: r.player.raceDist, t: r.time, v: r.player.speed, lap: 0, start: 0, used: 0 };
    this.brakePage = false;
    const gt3 = own.id === 'ferrari_296gt3';
    this.speeds = gt3 ? new Float32Array(marks) : null;
    this.bestSpeeds = this.speeds?.slice() ?? null;
    if (best) {
      this.bestTrace.set(best.marks); this.hasBest = true;
      if (!this.bestTrace[nBest - 1]) this.bestTrace[nBest - 1] = best.lap;
      if (this.speeds && best.speeds?.length === marks) this.bestSpeeds.set(best.speeds);
    }
    this.medals = hotlap ? medalTimes(r.player) : null;
    // qualifying: the rivals' laps, pole first (the same every time the session is run: the seed is the round's)
    this.quali = hotlap && opts.qualify ? rivalLaps(r.player, opts.qualify.rivals, opts.difficulty ?? 0.62, opts.seed ?? 0) : null;
    this._drive = null;
    this.sectorState = ['none', 'none', 'none']; this.sectorTime = [0, 0, 0]; this.sectorClear = 0;
    this.setTimeOfDay(opts.timeOfDay);
    this.update(0);
  }

  // The race runs one stretch of the sun's path (main.js setEvening), chosen by the Time of day setting.
  setTimeOfDay(id) {
    this.sunArc = (TIME_OF_DAY[id] || TIME_OF_DAY.afternoon).arc;
    this.evening = this.sunArc[0];
    this.setEvening(this.evening);
  }

  // Car i and its driver are somewhere else at once: nothing streaks between the two places.
  _cutMotion(i) { this.cars.resetMotion(i); this.people.resetMotion(i); }

  // The start waits for the driver: while the controls are off (the intro), a grid's lights and a standing start's
  // formation lap do not run, and a hotlap's flying run-up stays, at speed, where it begins. Only the start: past the
  // green the race runs on with the controls off (behind the results).
  _startHeld() {
    const race = this.race;
    if (this.inputEnabled) return false;
    if (this.opts.hotlap) return race.tick === 0;
    return race.standingStart && race.control && (race.phase === 'formation' || race.phase === 'grid');
  }

  // inp: the driving state (game/input.js), or null with nobody at the controls
  update(dt, inp = null) {
    this.events.length = 0;
    const poseDt = this.paused ? 0 : dt;
    if (poseDt > 0 && !this._startHeld()) this._step(dt, inp);
    this.setStartLights?.(this.race.startLights);
    this.marshal = this.raceControl.update(this.race);
    this._pose(poseDt);
    this._film(poseDt);
    this._lamps(poseDt);
    this._daylight();
    if (!this.race.control) this._traceLap();
  }

  // The driver's input and one frame of the race.
  _step(dt, inp) {
    const { race, camera, flashback: fb } = this, pl = race.player;
    camera.lookBack = !!inp?.lookBack;          // held: the rear-facing onboard
    // On foot at a Le Mans start the mouse looks around, and running forward turns the driver to where it looks.
    if (inp && race.lemans && pl.runner.state !== 'away') {
      camera.pan(inp.lookX, inp.lookY);
      if (pl.runner.state === 'run' && inp.throttle > 0.08) {
        const turn = clamp(camera.panYaw * Math.min(1, dt * 8), -4.5 * dt, 4.5 * dt);
        pl.runner.yaw += turn;
        camera.panYaw -= turn;
      }
    } else camera.panYaw = camera.panPitch = 0;
    const taken = fb?.used, respawns = pl.respawns;
    if (fb && inp?.rewind && !pl.finished && fb.rewind(this, dt)) {
      // A reset crossed in reverse has no forward respawn event to cut the camera.
      if (pl.respawns !== respawns) { this._cutMotion(pl.index); camera.reset(); }
      // Replay steps use recorded controls. Let the live keys settle over the whole frame too.
      inp.keyPath?.sample(dt, pl.speed, inp);
      if (fb.used > taken) {
        this.events.push({ type: 'flashback', car: pl.index, count: fb.used });
        this.renderer.tracks?.breakContact();
      }
      this.fx.update(dt);
      return;
    }
    if (fb && !pl.finished) fb.record(this, Math.min(dt, 0.1), inp);
    this._advance(dt, inp);
    this._effects(dt);
  }

  _advance(dt, inp, replay = false) {
    const { race } = this, pl = race.player;
    // F1: Shift / pad A toggles Overtake on and off (it stays on until pressed again or the store runs dry);
    // other classes keep hold-to-boost
    if (inp && pl.p.carClass === 'f1') {
      if (inp.boostHit) this.overtakeOn = !this.overtakeOn;
      if (!(pl.boostEnergy > 0) || pl.aiActive) this.overtakeOn = false;
      inp.boost = this.overtakeOn;
    }
    this.overtakeRequested = !!inp?.boost && !pl.aiActive;
    race.step(dt, inp, this._onTick);
    this.afterStep?.();                   // (a network race puts the other cars back where they are drawn)
    for (const e of race.events) {
      if (!replay) this.events.push(e);
      this._onEvent(e, replay);
    }
    race.clearEvents();
    this.state = race.phase;
    if (this.state === 'finished') this.finishClock += dt;
    if (this.sectorClear > 0 && (this.sectorClear -= dt) <= 0) { this.sectorState = ['none', 'none', 'none']; this.sectorTime = [0, 0, 0]; }
  }

  // Every car's drawn pose and the driver in it, or on the way to it at a Le Mans start.
  _pose(dt) {
    const { race } = this;
    this._clock += dt;
    race.cars.forEach((c, i) => {
      if (race.lemans) this._stages[i] = race.boardStage(c);
      const rs = this.rs[i], model = this.carModels[i], { stage, t } = this._stages[i], head = this.heads[i];
      if (c.remote) head.update(dt, c);
      c.sampleRender(race.alpha, rs);
      rs.door = race.lemans ? race.doorOpen(c) : 0;
      rs.wiper = rs.passengerDoor = 0;
      if (this._controls(i)) this.roadControls.pose(rs, dt, c.speed, this.renderer.rain, this.isLeMansBoarding());
      else if (model.wiper && this.renderer.rain) rs.wiper = Math.sin(1.6 * Math.PI * this._clock + i);
      if (model.driverRig) this.cars.setCabin(i, c.brake, c.throttle, cabinTravel(stage, t));
      this.driverRig.pose(this._driverPoses[i], {
        profile: driverProfile(this.entries[i].id), mode: stage, t, time: this._clock, runner: c.runner, doorOpen: rs.door, groundY: this._groundY,
        car: { pos: rs.pos, quat: rs.quat, model, wheelSteer: rs.wheels[0].steer, throttle: c.throttle, brake: c.brake, headPose: head.sample(c.remote ? 1 : race.alpha) },
      });
    });
  }
  // the lights and wipers of the player's road car, where car i is that
  _controls(i) { return i === this.race.playerIndex ? this.roadControls : null; }

  // Points the camera at the player's car, then hands every car and driver to the renderer: what is hidden (the
  // driver's own head, the glass from inside) follows from where the camera is.
  _film(dt) {
    const { race, camera: cam, people } = this, me = race.playerIndex, pl = race.player, boarding = this.isLeMansBoarding();
    const subject = cameraSubject(pl, this.rs[me], this.heads[me].pose, this._subject), driver = this._driverPoses[me];
    if (this.flashback?.active) {
      subject.yawRate *= this.flashback.rate;
      subject.vy *= this.flashback.rate;
    }
    subject.lemans = !boarding ? null : {
      ...this._stages[me], driverPos: driver.root, eyePos: driver.eye, headFwd: driver.headFwd, headUp: driver.headUp, yaw: pl.runner.yaw,
      toGreen: race.phase === 'grid' || race.phase === 'formation' ? race.timeToGreen : null, map: this._circuitMap(),
    };
    cam.update(dt, subject);
    // (main.js reads these for the cabin's sound and the rain on the windscreen or visor; looking back keeps them)
    this.lmCam = boarding && !cam.lookBack;
    this.inCabin = boarding ? this.lmCam && cam.lmInCabin : cam.view === 'cockpit';
    this.cars.cabinCar = me;           // (the rain keeps out of its cabin: render/rain.js)
    this.cars.interior = this.inCabin && !cam.lookBack ? me : -1;
    this.cars.hideHalo = !this.haloInCockpit;
    const hidden = this.lmCam && cam.lmEyeWeight > 0.9 ? me : this.cars.interior;
    this.fx.camVel = pl.vel;
    // at speed the near shadow cascade's texels travel with the followed car, so its own shadows hold still on it
    // (render/shadows.js anchor); below 8 m/s they stay with the world, whose shadows would otherwise be seen to shift
    if (this.renderer.shadows) this.renderer.shadows.anchor = pl.speed > 8 ? this.rs[me].pos : null;
    const lamps = 0.35 + 0.65 * this._dark();
    race.cars.forEach((c, i) => {
      const rs = this.rs[i], { stage, t } = this._stages[i];
      this.renderer.post?.heat.car(i, rs, this.carModels[i].anchors.exhausts, c.throttle * rs.rpmN, c.speed, dt);
      for (let k = 0; k < 4; k++) this.glow[k] = c.wheels[k].brakeGlow || 0;
      rs.marshal = i === me ? this.marshal : '';
      rs.lockMask = i === me ? this.instruments.lockMask : 0;
      rs.velocity = c.ghost > 0 ? null : c.vel;
      rs.yawRate = c.angVelB[1];
      this.cars.set(i, rs, c.brake > 0.04 ? 1 : 0, this._lampLevel(i, lamps), this.glow, c.tyres || this.instruments.fallback);
      if (dt > 0) {
        if (this._burns[i]) this._flame(i, dt);
        this.cars.advanceGrime(i, c.speed * dt, c.offTrack, this.renderer.wetness);
        if (this.renderer.wetness > 0.001) this.cars.advanceWater(i, c.speed, dt);
      }
      people.setPose(i, this._driverPoses[i], true, i === hidden, Math.max(0, cabinTravel(stage, t)));      // (last: the belts)
    });
  }

  // How dark it is for the lamps: 0 by day, 1 at night. And the light of car i's, its driver's switch included.
  _dark() { return 1 - smoothstep(0.005, 0.085, this.renderer.sunSin); }
  _lampLevel(i, auto) { return this._controls(i)?.light(auto) ?? auto; }

  // Every light the cars cast once the day fades. Headlamps: two beams from the player's own lamps, which throw shadows
  // (owner: render/lights.js), and one from between the two of every other car.
  _lamps(dt) {
    const { lights: L, race: { playerIndex: me } } = this, n = this.carModels.length, dark = this._dark();
    L.clearDynamic();
    this._flashes = this._flashes.filter((e) => (e.age += dt) < e.life);
    if (dark <= 0.01 && this._lampLevel(me, dark) <= 0.01) return;
    for (let k = 0; k < n; k++) {
      const i = (me + k) % n, at = this.carModels[i].anchors.headlights, level = this._lampLevel(i, dark);       // (the player's first)
      if (!at?.length || level <= 0.01) continue;
      if (i === me) for (const h of at) this._addLamp(i, h, 285000 * level, 175, 0.75, i);
      else this._addLamp(i, [0, (at[0][1] + at[1][1]) / 2, (at[0][2] + at[1][2]) / 2], 220000 * level, 110, 0.82, -1);
    }
    this._sparkLights(dark);
    this._rearLights(0.35 + 0.65 * dark);
  }

  // A lamp of car i at h (MODEL frame): the lens, the aim and the horizontal cut-off turn with the pose the mesh is drawn in.
  _addLamp(i, h, cd, range, spreadH, owner) {
    const { pos, quat: q } = this.rs[i];
    this.lights.addDynamic({ pos: quat.point([0, 0, 0], pos, q, h), dir: quat.rotate([0, 0, 0], q, [0, -0.019, -1]), right: quat.rotate([0, 0, 0], q, [1, 0, 0]),
      color: [0.92, 0.97, 1], cd, range, kind: 2, spreadH, spreadV: 0.34, radius: 0.095, owner });
  }

  // Illuminate the road under the nearest cars with the same sources
  // that light their wakes. A binding is per physical lamp. Keep each
  // pair together and leave distant cars to the spray-only path.
  _rearLights(lightsOn) {
    const { lights: L, race, renderer } = this, eye = this.camera.eye, level = rearLampScale(renderer.sunSin);
    let left = Math.min(8, L.dynFree());
    if (!left) return;
    for (const q of this._lampOrder) {
      const p = this.rs[q.i].pos;
      q.d2 = (p[0] - eye[0]) ** 2 + (p[1] - eye[1]) ** 2 + (p[2] - eye[2]) ** 2;
    }
    this._lampOrder.sort((a, b) => a.d2 - b.d2 || a.i - b.i);
    for (const { i, d2 } of this._lampOrder) {
      if (d2 >= 45 * 45 || !left) break;
      const { pos, quat: q, lamp, lampPhase } = this.rs[i], a = this.carModels[i].anchors;
      const dir = quat.rotate([0, 0, 0], q, [0, -0.08, 1]);
      const add = (at, cd, radius, owner) => {
        if (left-- > 0) L.addDynamic({ pos: quat.point([0, 0, 0], pos, q, at), dir, color: [1, 0.025, 0.012], cd, radius, range: 8, kind: 1, outer: 65, inner: 20, ...owner });
      };
      const warning = 300 * level * rainLed(lamp ? lamp + lampPhase * 0.999 : 0, renderer.time);
      if (warning > 0 && a.rainLight) add(a.rainLight, warning, 0.05, { rainCar: i });
      const lamps = rearStrips(a);
      if (!lamps.length || lamps.length > left) continue;
      const tail = tailLampCd(this._lampLevel(i, lightsOn), race.cars[i].brake > 0.04 ? 1 : 0, level);
      const cd = tail + (a.rainLight ? 0 : warning / lamps.length);
      if (cd > 0) for (const h of lamps) add(h, cd, 0.095, { tailCar: i });
    }
  }

  _daylight() {
    const [a0, a1] = this.sunArc;
    const progress = clamp(this.race.time / this.sunDuration, 0, 1);
    this.evening = a0 + (a1 - a0) * (progress + Math.min(this.finishClock * 0.0043, 0.033));
    this.setEvening(this.evening);
  }

  // Interpolate first crossings on the simulation clock. A measured lap can end
  // between the final post and the next, even within the same physics tick.
  _traceLap() {
    const { race, tracePoint: p, trace, speeds } = this, c = race.player;
    const L = race.track.length, d = c.raceDist, ds = d - p.d;
    if (race.phase !== 'formation' && c.lap >= 1 && ds > 0 && ds < 20 && !c.outside) {
      const base = p.lap * L, start = c.lapsDone === p.lap ? c.lapStart : p.start;
      for (let k = Math.max(0, Math.floor((p.d - base) / MARK) + 1); k < trace.length; k++) {
        const station = base + Math.min(k * MARK, L);
        if (station > d) break;
        if (k < p.used || station < p.d) continue;
        p.used = k + 1;
        const f = (station - p.d) / ds;
        trace[k] = Math.max(0, p.t + f * (race.time - p.t) - start);
        if (speeds) speeds[k] = p.v + f * (c.speed - p.v);
      }
    }
    if (c.lapsDone !== p.lap) {
      // Close the record on the timing tick. At a low video rate the player can
      // already be past several marks of the next lap by the time events arrive.
      if (c.lastLap > 0 && c.lastLap === c.bestLap && (!this.bestLap || c.lastLap < this.bestLap)
        && !(this.opts.hotlap && this.flashback?.used > 0)) {
        if (this.bestTrace.length !== trace.length) this.bestTrace = new Float32Array(trace.length);
        this.bestTrace.set(trace); this.hasBest = true;
        this.bestTrace[trace.length - 1] = c.lastLap;
        if (speeds) this.bestSpeeds.set(speeds);
        if (this.opts.hotlap) { this.bestLap = c.lastLap; this.newBest = true; }
      }
      trace.fill(0); p.lap = c.lapsDone; p.used = 1;
      if (speeds) {
        speeds[0] = speeds.at(-1);
        speeds.fill(0, 1);
      }
    }
    p.d = d; p.v = c.speed; p.t = race.time; p.start = c.lapStart;
  }

  _flame(i, dt) {
    const b = this._burns[i], { pos, quat: q } = this.rs[i], eye = this.camera.eye, pipes = this.carModels[i].anchors.exhausts;
    if ((b.age += dt) >= b.life) { this._burns[i] = null; return; }
    if (!pipes?.length || Math.hypot(pos[0] - eye[0], pos[2] - eye[2]) > 220) return;
    const t = b.age / b.life, v = this.race.cars[i].vel, power = Math.min(1, t / 0.12) * (1 - t * t), aft = quat.rotate([0, 0, 0], q, [0, 0.05, 0.99875]);
    pipes.forEach((e, k) => {
      const p = quat.point([0, 0, 0], pos, q, e);
      this.fx.flame(...p, v[0], v[1], v[2], aft, b.size * (1 - 0.25 * ((b.seed * 7 + k * 0.61) % 1)), power, b.seed + 0.37 * k, t);
    });
    this._flash(...quat.point([0, 0, 0], pos, q, [0, pipes[0][1], pipes[0][2] + 0.4 * b.size]), 110 * power * b.size, 2 * dt);
  }

  // Sparks and flames light the road: a flash of n sparks at (x, y, z), the last few kept and the brightest two lit.
  _flash(x, y, z, n, life = 0.35) {
    this._flashes = [...this._flashes.slice(-6), { x, y, z, cd: 1.5 * n, age: 0, life }];
  }
  _sparkLights(dark) {
    for (const e of [...this._flashes].sort((a, b) => b.cd - a.cd).slice(0, Math.min(2, this.lights.dynFree()))) {
      this.lights.addDynamic({ pos: [e.x, e.y + 0.15, e.z], color: [1.7, 0.85, 0.3], cd: e.cd * (1 - e.age / e.life) ** 1.5 * dark, range: 7, kind: 0, radius: 0.2 });
    }
  }

  // Feed particle emitters (tyre/floor spray, smoke, verge dust, debris) and analytic wake car list (render/particles.js).
  _effects(dt) {
    const { fx, renderer } = this;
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
    const wet = renderer.wetness, wk = clamp((wet - 0.2) / 0.65, 0, 1), rate = renderer.rainRate, frame = {}, runoff = { run: 0, fall: 0 };
    const patch = {}, { track } = this, { line } = this.race;
    const filmAt = (loc, d) => sweptFilm(rate > 0.05 ? track.drainage.at(loc, d, runoff) : runoff, rate, wk);
    const left = (loc, d) => 1 - 0.85 * Math.min(1, dryLine(line, loc, d, wet));
    depths.fill(0); airCars.length = 0;
    fx.film = REFERENCE_FILM * wk * wk; fx.humidity = renderer.rain > 0 ? 0.97 : 0.85;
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
      const f = c.fwd, u = c.up, r = c.right, dm = this.carModels[i].dims, P = c.p;
      const w2 = c.wheels[2], w3 = c.wheels[3];
      // The wheels' contact points are from the start of the last step (vehicle.js), and the car is drawn between that
      // and its end (race.alpha), up to 22 cm on at 80 m/s: what it throws starts where it is drawn (a network race's
      // other cars are placed there already)
      const lead = c.remote ? 0 : drawn;
      const ox = v[0] * lead, oy = v[1] * lead, oz = v[2] * lead;
      // the car in the air: its frame at the rear axle, size and aero (airflow.js)
      if (dist < 150) {
        const { wheelbase: wb, length: len, width } = dm, ht = Math.min(dm.height, 1.1), open = P.carClass === 'f1';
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
      let film = 0;
      if (wk > 0) {
        track.frame(c.s, frame);
        frame.s = c.s;
        film = filmAt(frame, c.d);
        if (i === focus) fx.film = film;
        film *= left(frame, c.d);
      }
      for (let k = 0; k < 4; k++) {
        const w = c.wheels[k];
        if (!w.contact) continue;
        renderer.tracks.wheel(i * 4 + k, w, w.radius, wet, ox, oz);      // ruts, pressed grass, rubber, parted water
        const sf = w.surface, loose = sf === 2 || sf === 3, tw = k < 2 ? P.tire.treadF : P.tire.treadR;
        // ---- water off the tyre
        let filmW = 0;
        if (film > 0 && !loose && (sp > 5 || w.slip > 1.3)) {
          // Remote cars and the placed formation don't step their tyres locally.
          const loc = c.remote || placed ? track.locate(w.cx, w.cz, frame.i, patch) : w.surf;
          filmW = filmAt(loc, loc.d) * left(loc, loc.d);
        }
        if (filmW > 0 && sp > 5) {
          // Rear tyres meet what the fronts left over their common width.
          // Cornering separates the tracks by about wb² / (2R).
          depths[i] += 0.25 * filmW;
          if (k >= 2) {
            const tf = P.tire.treadF, off = dm.wheelbase ** 2 * Math.abs(c.angVelB[1]) / (2 * sp);
            filmW *= 1 - 0.6 * Math.min(1, tf / tw) * clamp(1 - off / tf, 0, 1);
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
            if (n) fx.tyreWater(w.cx + ox, w.cy + oy, w.cz + oz, v[0], v[1], v[2], f, u, r, w.radius, tw, 0.3 * Vd * dt, n, scale, filmW);
            puff(w.cx, w.cy, w.cz, tw / 2 + 0.08 + 0.3 * smoothstep(0.0012, 0.005, filmW), 2 * w.radius, 1.2, [qf, qc], 2 + Math.ceil(10 * lod), 1, scale, 0.3 * Vd * dt);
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
          if (filmW > 0 && w.slip > 1.3) {
            const vs = Math.min(Math.max(Math.abs(w.slipRatio), Math.abs(Math.tan(w.slipAngle))), 3) * Math.max(sp, 3);
            kk = clamp((w.slip - 1.3) * 0.7, 0, 1) * clamp(vs / 7, 0, 1) * clamp(w.load / 3200, 0.3, 1.4);
            if (kk > 0.04) {
              const lv = 0.5 * tw * filmW * vs * kk;              // the film squeezed out (m^3/s)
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
        const back = Math.min(0.7, 0.3 * (dm.length - dm.wheelbase)), lift = 0.6 * w2.radius, half = dm.trackR / 2 - 0.3;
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
    const wd = renderer.wind;
    fx.wind[0] = wd[0] * 1.2 * wd[2]; fx.wind[2] = wd[1] * 1.2 * wd[2];
    fx.update(dt);
  }

  _fxEvent(e) {
    const fx = this.fx, cars = this.race.cars, cw = this.camera.world;
    if (e.type === 'backfire') {
      // Unburnt fuel lights in the hot pipe: a burst of some 0.1 s, no two alike (_flame draws it)
      this._burns[e.car] = { age: 0, life: 0.09 + 0.07 * Math.random(), size: 0.5 + 0.4 * Math.random(), seed: Math.random() };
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
      fx.media(e.x, e.y - 0.3, e.z, v[0] * 0.5, 0, v[2] * 0.5, cr.fwd, cr.up, cr.right, 0.4, 0.8, 0.3, WALL_DUST, 12);
    } else if (e.type === 'wallScrape') { fx.sparks(e.x, e.y, e.z, v[0], v[1], v[2], 5, 3, 2.5); this._flash(e.x, e.y, e.z, 5); }
  }

  _onEvent(e, replay = false) {
    const race = this.race, pi = race.playerIndex;
    if (!replay) this._fxEvent(e);
    if (e.type === 'respawn') {
      if (!replay) this._cutMotion(e.car);
      const car = race.cars[e.car], head = this.heads[e.car];
      if (car.remote || car.respawns !== head.respawns) head.reset(car);
      if (!replay && e.car === pi) this.camera.reset();
    } else if (e.type === 'sector' && e.car === pi) {
      this.sectorState[e.sector] = e.overallBest ? 'best' : e.best ? 'pb' : 'slower';
      this.sectorTime[e.sector] = e.time;
      if (e.sector === 0) { this.sectorState[1] = 'none'; this.sectorState[2] = 'none'; this.sectorTime[1] = 0; this.sectorTime[2] = 0; this.sectorClear = 0; }
    } else if (e.type === 'lap' && e.car === pi) {
      this.sectorClear = 6;
    } else if (e.type === 'finish' && e.car === pi) this._drive = this._driveNow();
  }

  // The circuit's extent for the Le Mans start's overview: the centre of its centreline's bounds and the radius about it (m).
  _circuitMap() {
    if (this._map) return this._map;
    const { n, px, py, pz, bounds: { minX, maxX, minZ, maxZ } } = this.track, cx = (minX + maxX) / 2, cz = (minZ + maxZ) / 2;
    let y = 0, radius = 0;
    for (let i = 0; i < n; i++) { y += py[i] / n; radius = Math.max(radius, Math.hypot(px[i] - cx, pz[i] - cz)); }
    return (this._map = { cx, cy: y, cz, radius });
  }

  isLeMansBoarding() { return this.race.lemans && this.race.player.runner.state !== 'away'; }
  // (returns the view taken on foot at a Le Mans start, null in the car)
  cycleCamera() {
    if (this.isLeMansBoarding()) return this.camera.toggleLeMansView();
    this.camera.cycle();
    return null;
  }
  // (the race's 'respawn' event cuts the car's motion and resets the driver's head and the camera: _onEvent)
  respawn() { return !!this.race?.respawnPlayer(); }
  skipFormation() {
    if (this.race.phase !== 'formation') return;
    this.race.skipFormation();
    this.race.cars.forEach((c, i) => { this._cutMotion(i); this.heads[i].reset(c); });
    this.camera.reset();
  }

  // Where the T-cam's read-out hangs in the picture (0..1): below the halo's pillar, about half as wide as the hoop.
  _projectHaloHud(i) {
    const guide = this.carModels[i].anchors.haloGuide, { pos, quat: q } = this.rs[i];
    if (!guide) return null;
    const at = guide.map((g) => { const p = [0, 0], w = quat.point([0, 0, 0], pos, q, g); return this.camera.project(...w, p) > 0.12 ? p : null; });
    const [left, right, ...pillar] = at, foot = pillar.filter(Boolean).sort((a, b) => b[1] - a[1])[0];
    return left && right && foot ? { x: foot[0], y: foot[1], width: Math.abs(right[0] - left[0]) * 0.55 } : null;
  }

  // Plain-data state for the HUD (see src/ui/ui.js for the contract).
  snapshot() {
    const { race, entries: E, camera: cam } = this, me = race.playerIndex, pl = race.player, p = pl.p, ae = pl.aero, { order } = race, place = pl.place;
    const before = race.phase === 'formation' || race.phase === 'grid', isF1 = p.carClass === 'f1', A = this.carModels[me].anchors, ty = pl.tyres;
    const lapTime = pl.lap >= 1 && race.phase !== 'formation' ? race.time - pl.lapStart : 0;
    let delta = null, speedDelta = null;
    if (this.hasBest && pl.lap >= 1 && pl.raceDist >= pl.lapsDone * race.track.length && this.state === 'racing' && !pl.outside) {
      const L = race.track.length, times = this.bestTrace, step = times.length === this.trace.length ? MARK : 20;
      const m = Math.min(times.length - 2, Math.floor(pl.s / step)), f = (pl.s - m * step) / Math.min(step, L - m * step);
      if (times[m + 1] > times[m] && (times[m] > 0 || m === 0)) {
        delta = lapTime - readTrace(times, m, f, step, L);
        const speeds = this.bestSpeeds;
        if (speeds?.[m] > 0 && speeds[m + 1] > 0) speedDelta = pl.speed - readTrace(speeds, m, f, step, L);
      }
    }
    // the car a place ahead or behind (tip: the engineer's word about that rival, game/rivals.js)
    const beside = (ci, gap, side) => (ci === undefined ? null : { name: E[ci].name, code: E[ci].code, gap, tip: E[ci].rival?.[side] || '' });
    const behind = order[place];
    const view = cam.view, rearView = cam.lookBack, D = view === 'cockpit' && A.wheelDisplay;
    // apparent height of the wheel display (CSS px): below a readable size the cockpit view adds a small speed read-out
    const { pos, quat: q } = this.rs[me], displayPx = D ? Math.hypot(...D.up) * window.innerHeight
      / (Math.hypot(...quat.point([0, 0, 0], pos, q, D.centre).map((v, k) => v - cam.eye[k])) * Math.tan(cam.fovY / 2)) : 0;
    // The GPS lap timer measures to a finite timing gate, even during a
    // formation lap. Crossing it under pace control cannot start a timed lap.
    let startDistance = 0;
    if (this.speeds && !lapTime) {
      const f = this.timingLine, x = pl.pos[0] - f.x, z = pl.pos[2] - f.z;
      const across = clamp(x * f.lx + z * f.lz, f.edgeShift - f.hw, f.edgeShift + f.hw);
      startDistance = Math.hypot(x - f.lx * across, z - f.lz * across);
    }
    const dash = readings(this.instruments, pl);
    return (this.snap = {
      phase: race.phase, timeToGreen: race.timeToGreen, standingStart: race.standingStart, startLights: race.startLights, start: race.start,
      speed: pl.speed, gear: pl.gear, rpm: pl.rpm, rpmShift: p.shiftUpRpm, shift: pl.rpm >= p.shiftUpRpm && pl.gear > 0 && pl.gear < p.ratios.length,      // (the shift light)
      throttle: pl.throttle, brake: pl.brake, tc: pl.tcActive, abs: pl.absActive,
      // for the car panel and the steering wheel's screen: which view is up, and the energy and aero state
      view, rearView, boarding: this.isLeMansBoarding(), isF1, wheelDisplay: !!A.wheelDisplay, displayPx,
      dash, qualifying: !!this.opts.hotlap, brakePage: this.brakePage,
      carId: this.carModels[me].id, marshal: this.marshal, startDistance, formationLeft: race.formationLeft,
      haloHud: isF1 && view === 'tcam' && !rearView ? this._projectHaloHud(me) : null,
      energyName: isF1 ? 'ERS' : p.boostPower > 0 ? 'Hybrid' : '',      // ('': no hybrid, so no charge to show)
      boostEnergy: pl.boostEnergy, boostActive: pl.boostActive, regen: pl.regenPower > 2000, straightMode: !!ae.straightMode,
      // Overtake (F1): 0 off, 1 switched on (waiting for full throttle), 2 deploying the extra 100 kW
      overtake: isF1 ? (this.overtakeOn ? (pl.overtake === 2 ? 2 : 1) : 0) : this.overtakeRequested && pl.boostActive ? 2 : 0,
      // ('': fixed wings, nothing to show)
      aeroMode: !(p.activeAero.lowDragTrim > 0) ? '' : ae.airBrake > 0.3 ? 'brake' : (isF1 ? ae.straightMode > 0 : ae.lowDrag > 0.5) ? 'low' : 'high',
      aeroNames: isF1 ? F1_AERO_NAMES : null,
      // a timed race: the time left (0: the lap the leader is on is the last), with no lap count until the flag
      timeLeft: !race.duration ? -1 : before ? race.duration : Math.max(0, race.duration - race.time), flagged: race.flagged,
      lap: clamp(pl.lap, 1, race.laps), distance: pl.s, laps: race.laps, place, cars: order.length, raceTime: race.time, evening: this.evening,
      lapTime, lastLap: pl.lastLap, bestLap: pl.bestLap, delta, speedDelta, referenceLap: this.bestLap || pl.bestLap,
      sector: pl.sector, sectors: this.sectorTime.map((time, i) => ({ time, state: this.sectorState[i] })),
      gapAhead: beside(order[place - 2], pl.gapAhead, 'ahead'), gapBehind: beside(behind, race.cars[behind]?.gapAhead, 'behind'),
      standings: order.map((ci, i) => {
        const c = race.cars[ci], e = E[ci];
        return { id: ci, place: i + 1, code: e.code, name: e.name, team: e.team.name, color: e.color, gap: i === 0 ? 0 : c.gapLeader,
          x: c.pos[0], z: c.pos[2], isPlayer: e.isPlayer, lastLap: c.lastLap, finished: c.finished, tyre: c.tyres?.compound.code ?? '' };
      }),
      heading: Math.atan2(pl.fwd[2], pl.fwd[0]),
      wrongWay: pl.wrongWay, offTrack: pl.offTrack, outside: pl.outside, outLeft: pl.outLeft,
      // the player's tyres, front left, front right, rear left, rear right: the tread left (0..1), the temperature (deg C), whether each is
      // below (-1), in (0) or above (1) its compound's temperature window, and the dirt on the dirtiest
      tyres: ty ? { id: ty.compound.id, code: ty.compound.code, name: ty.compound.name, dirt: Math.max(...ty.dirt), tread: Array.from(ty.wear, (w) => 1 - w), temp: dash.tread, state: dash.heat } : null,
    });
  }

  // The player's race in numbers, now (results drive).
  _driveNow() {
    const race = this.race, pl = race.player;
    return { grid: race.playerIndex + 1, laps: pl.lapsDone, lapTimes: pl.lapTimes.slice(), putBacks: pl.respawns ?? 0, penalty: pl.penalty,
      distance: Math.max(0, pl.raceDist), time: Math.max(0, race.time),
      // (the set the player ran, and the tread left on its most worn tyre)
      tyres: pl.tyres ? { name: pl.tyres.compound.name, code: pl.tyres.compound.code, tread: 1 - Math.max(...pl.tyres.wear) } : null };
  }

  // The race's classification for the results screen. A car still running (provisional) has no result: its projected finish
  // is left out (time 0, no gap) and lapsDone says how far it is; gaps are to the fastest car home (in a timed race, of
  // those on the winner's laps: a car that took the flag laps down has lapsDown).
  _raceRows() {
    const rows = this.race.getClassification(), won = Math.min(...rows.filter((r) => r.finished && !r.lapsDown).map((r) => r.time));
    return rows.map((r) => {
      const e = this.entries[r.car], c = this.race.cars[r.car];
      return { ...r, id: e.id, code: e.code, name: e.name, team: e.team.name, color: e.color, isPlayer: e.isPlayer, time: r.provisional ? 0 : r.time,
        gap: r.finished ? r.time - won : r.dsq ? Infinity : null, lapsDone: c.lapsDone, tyre: c.tyres?.compound.code ?? '' };
    });
  }
  // A qualifying session's laps (game/qualifying.js classify) laid out in the same way: time the lap, gap to pole.
  _gridRows(rows) {
    const { race: { playerIndex: pi } } = this, me = this.entries[pi];
    return rows.map(({ id, place, time, gap }) => {
      const mine = id === 0, team = mine ? me.team : TEAMS[id >> 1], [code, name] = mine ? [me.code, me.name] : DRIVERS[id];
      return { car: mine ? pi : null, id, place, code, name, team: team.name, color: team === me.team ? me.color : team.primary, time, gap, lapsDown: 0, bestLap: time,
        isPlayer: mine, finished: time > 0, provisional: false, dsq: false, tyre: '', noTime: !time };
    });
  }

  // The results screen's data. final: nothing here will change (everyone is home or flagged off, or no green was given);
  // flagged: a timed race's flag has fallen, so a car still running is on its last lap.
  results() {
    const { race } = this, pl = race.player, quali = this.quali && classify(this.quali, pl.bestLap), flashbacks = this.flashback?.used ?? 0;
    const rows = quali ? this._gridRows(quali.rows) : this._raceRows(), mine = rows.find((r) => r.isPlayer), pole = rows[0];
    const quick = rows.filter((r) => r.bestLap > 0).sort((a, b) => a.bestLap - b.bestLap)[0];
    return {
      place: mine.place, cars: rows.length, laps: race.laps, totalTime: mine.time, dsq: mine.dsq, provisional: mine.provisional, lapsDone: pl.lapsDone,
      final: !!race.complete || (race.phase === 'finished' && race.leaderFinishTime < 0), flagged: race.flagged,
      bestLap: pl.bestLap, bestLapIsFastest: quick === mine, topSpeed: pl.topSpeed, classification: rows,
      fastestLap: quick ? { car: quick.car, code: quick.code, time: quick.bestLap } : null,
      // a qualifying session: the place on the grid the lap earned, the lap and its gap to pole (0: none set), and
      // the grid as driver ids, pole first
      qualifying: quali ? { place: mine.place, cars: rows.length, lap: mine.time, gap: mine.gap, pole: pole.time, poleCode: pole.code, grid: quali.grid } : null,
      // the player's race in numbers, for the driver's card (game/profile.js raceReport): as it stood when they took the
      // flag (the results stay up while the others come home, and the car drives on)
      drive: this._drive || this._driveNow(),
      // a time trial: the medal times and the one this lap earned, the best lap on record and whether this beat it
      // (a lap with a flashback in it earns none and does not go on record)
      trial: this.medals ? { medals: this.medals, medal: flashbacks ? -1 : medalFor(pl.bestLap, this.medals), best: this.bestLap, newBest: this.newBest, flashbacks } : null,
    };
  }
}

export { Game, raceSeed, startSetting };
