// Race session: owns the Race (physics + AI), feeds the car renderer and the camera, keeps the timing extras the
// HUD needs, and runs the compressed evening across the three laps.
import { Flashback } from './flashback.js';
import { Race, DEFAULT_ASSISTS, modelClass } from '../sim/race.js';
import { makeRenderState } from '../sim/vehicle.js';
import { CarCamera, cameraSubject } from './camera.js';
import { clamp, damp, mulberry32, srgbHex, smoothstep, DEG } from '../core/math.js';
import { TEAMS, DRIVERS, teamLivery, tyreColor } from './teams.js';
import { partBounds } from '../world/carslot.js';
import { driverProfile } from '../world/people/profiles.js';
import { makeDriverPose } from '../world/people/rig.js';
import { rainLed } from '../render/particles.js';
import { aeroDownforce, aeroDrag } from '../sim/params.js';

const DEMO_FIRST = ['WHI', 'R. Whitlock'];

const MARK = 20;      // metres between delta-trace marks
const linearRGB = (rgb) => rgb.map((s) => s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4);
const NO_TYRE_COLOR = [0, 0, 0];
const G = 9.81;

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
    const pitch = clamp(0.95 * DEG * longitudinal, -4 * DEG, 2.5 * DEG);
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

function haloGuide(model) {
  if (modelClass(model) !== 'f1') return null;
  const part = model.haloPart ?? 5, { body, dims } = model;
  const bounds = partBounds(body, part);
  if (bounds) {
    const { min, max } = bounds, length = max[2] - min[2], height = max[1] - min[1];
    const centre = (min[0] + max[0]) * 0.5, pillarWidth = (max[0] - min[0]) * 0.16;
    let left, right;
    const pillar = new Array(4).fill(null), pillarDepth = length * 0.55;
    for (let i = 0; i < body.parts.length; i++) {
      if (body.parts[i] !== part) continue;
      const j = i * 3, x = body.positions[j], y = body.positions[j + 1], z = body.positions[j + 2];
      // Measure the upper hoop's flanks, excluding the mounts behind the driver.
      if (y >= max[1] - height * 0.38 && z < min[2] + length * 0.72) {
        if (!left || x < left[0]) left = [x, y, z];
        if (!right || x > right[0]) right = [x, y, z];
      }
      if (Math.abs(x - centre) < pillarWidth && z < min[2] + pillarDepth) {
        const k = Math.min(pillar.length - 1, Math.floor((z - min[2]) / pillarDepth * pillar.length));
        if (!pillar[k] || y < pillar[k][1]) pillar[k] = [centre, y, z];
      }
    }
    const foot = pillar.filter(Boolean);
    if (left && right && right[0] - left[0] > pillarWidth && foot.length) return [left, right, ...foot];
  }
  // Approximate the hoop and pillar for legacy imports whose halo is still part of the body shell.
  const h = dims?.height || 1.15, wb = dims?.wheelbase || 3.4, span = (dims?.width || 1.9) * 0.17;
  return [[-span, h * 0.84, -wb * 0.16], [span, h * 0.84, -wb * 0.16], [0, h * 0.67, -wb * 0.27]];
}

// Time of day: the [start, end] of the sun's path over a race, in main.js setEvening's units
// (-1 = 33 deg mid-afternoon, 0 = 11 deg golden hour, 0.63 = sunset, 1 = blue hour).
const TIME_OF_DAY = {
  morning: [-17, -16.25],     // 07:00 -> 07:45 (core/sun.js clock): 26 deg -> 34 deg in the east, clearing the great wall
  noon: [-11.5, -10.75],      // 12:30 -> 13:15: 66 deg, just past south
  afternoon: [-1, -0.55],     // 33 deg -> 23 deg
  golden: [-0.2, 0.3],        // 15 deg -> 6 deg
  dusk: [0.05, 0.97],         // 10 deg -> -6 deg
  night: [2.0, 2.1],          // -24 deg -> -26 deg: full night under the floodlights and a full moon
};

class Game {
  // o: { track, cars (renderer Cars), model (CarModel), sampler (TerrainSampler), input (Input), setEvening(t) }
  constructor(o) {
    Object.assign(this, o);
    this.models = (o.models && o.models.length) ? o.models : [o.model];
    this.model = this.models[0];
    this.carModels = new Array(20).fill(this.model);
    this.camera = new CarCamera(this.model.anchors, this.model.dims, modelClass(this.model));
    this.haloGuides = this.models.map(haloGuide);
    this.haloInCockpit = true;
    this._haloWorld = [0, 0, 0]; this._haloScreen = [[0, 0], [0, 0], [0, 0]];
    this._haloLayout = { x: 0, y: 0, width: 0 };
    this.camera.ground = (x, z) => o.sampler.height(x, z);
    this.rs = [];
    for (let i = 0; i < 20; i++) this.rs.push(makeRenderState());
    this._driverPoses = Array.from({ length: 20 }, makeDriverPose);
    this._driverMarks = Array.from({ length: 20 }, () => new Float32Array(3));
    this._boardStage = {};
    this._driverCar = { pos: null, quat: null, model: null, wheelSteer: 0, throttle: 0, brake: 0, headPose: null };
    this._driverState = { profile: null, mode: 'drive', t: 0, time: 0, board: null, runner: null, doorOpen: 0, mark: null, groundY: null, car: this._driverCar };
    this._driverClock = 0;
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

  // opts: { demo, playerSlot (0-based grid slot), difficulty 0..1, assists, laps }
  // Network races add: role 'client', seed, ghostHumans, humans [{ slot, name, car }] (every driver, this one
  // included), heroSlot (the host's slot) and cars (the field's size). The field then comes out the same on every machine.
  start(opts = {}) {
    // hotlap: the player alone on the circuit (no field), as many laps as wanted
    const demo = !!opts.demo, n = opts.hotlap && !demo ? 1 : clamp(Math.round(opts.cars ?? 20), 1, 20);
    let slot = demo ? -1 : clamp(opts.hotlap ? 0 : opts.playerSlot ?? 15, 0, n - 1);
    this.demo = demo;
    this.opts = opts;
    const rnd = mulberry32(opts.seed ?? 4217);
    const ids = [...Array(n).keys()];
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [ids[i], ids[j]] = [ids[j], ids[i]]; }
    const models = this.models;
    const chosenIdx = Math.max(0, models.findIndex((m) => m.id === opts.car));
    const chosenModel = models[chosenIdx];
    const chosenClass = modelClass(chosenModel), otherClass = chosenClass === 'f1' ? 'lmh' : 'f1';
    const pools = { f1: [], lmh: [] };
    models.forEach((m, i) => pools[modelClass(m)].push(i));
    const imports = pools.lmh.filter((i) => models[i].id !== 'prototype');
    if (imports.length) pools.lmh = imports;
    const mixed = opts.field === 'mixed' && pools[otherClass].length > 0 && n > 1;
    const teamClass = (team) => mixed && team % 2 === 1 ? otherClass : chosenClass;
    const counters = { f1: 0, lmh: 0 };
    const teamModels = TEAMS.map((_, team) => {
      const cls = teamClass(team), pool = pools[cls];
      const pick = pool[counters[cls]++ % pool.length];
      return team === 0 ? chosenIdx : pick;
    });
    if (mixed) {
      ids.sort((a, b) => Number(teamClass(b >> 1) === 'f1') - Number(teamClass(a >> 1) === 'f1'));
      if (!demo && !opts.humans) slot = chosenClass === 'f1' ? clamp(slot, 0, 9) : clamp(slot, 10, 19);
    }
    const heroSlot = demo ? (mixed && chosenClass === 'lmh' ? 10 : 0) : opts.heroSlot ?? slot;
    const k = ids.indexOf(0);
    [ids[k], ids[heroSlot]] = [ids[heroSlot], ids[k]];
    this.model = chosenModel;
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
      };
    });
    this.carModels = this.entries.map((e) => models[e.modelIdx]);
    this.heads = this.carModels.map(() => new DriverHead());
    this.overtakeRequested = false; this.overtakeOn = false;
    this.snap = null;
    this.flashback?.clear(); this._fbShown = 0; this._lapRec = null; this._lapRecT = -1;
    // the Start setting is kept per kind of field: a grid with an F1 car in it, or Le Mans cars only
    const start = opts.start ?? (this.carModels.some((m) => modelClass(m) === 'f1') ? opts.startF1 : opts.startLM);
    this.race = new Race({
      track: this.track, laps: opts.laps ?? 3, carCount: n, playerSlot: slot, grip: opts.grip,
      models: this.carModels, start, skipFormationLap: opts.skipFormationLap, flyingStart: opts.hotlap && !demo ? { distance: 1000 } : null,
      difficulty: opts.difficulty ?? 0.62, assists: { ...DEFAULT_ASSISTS, ...(opts.assists || {}) }, seed: opts.seed ?? 20261121,
      role: opts.role, humanSlots: opts.humans?.map((h) => h.slot), ghostHumans: opts.ghostHumans,
    });
    // what a race server needs to run the same race (server/room.mjs): the car models as physics metadata only
    const r = this.race;
    this.raceOptions = { laps: r.laps, grip: r.grip, start: r.start, difficulty: r.difficulty,
      models: this.carModels.map((m) => ({ id: m.id, class: m.class, dims: m.dims })) };
    this.entries.forEach((e, i) => {
      const mdl = this.carModels[i];
      if (this.cars.setModel) this.cars.setModel(i, e.modelIdx);
      this.cars.setLivery(i, srgbHex(e.color), srgbHex(e.accent), e.pattern);
      if (this.cars.setLiveryColors && (mdl.textures?.livery || modelClass(mdl) === 'f1')) {
        const colors = e.factory && mdl.livery?.colors ? mdl.livery.colors.map(linearRGB) : teamLivery(e.color, e.accent);
        this.cars.setLiveryColors(i, colors, modelClass(mdl) === 'f1' ? tyreColor(i, e.isPlayer, opts.weather) : NO_TYRE_COLOR);
      }
      this.cars.resetMotion(i);
      if (this.people) {
        const pr = driverProfile(e.id);
        const suitPri = srgbHex(e.color), suitAcc = srgbHex(e.accent);
        // Teammate helmet contrast: car #1 leans crisp white/primary, car #2 leans bold primary/accent
        const helmBase = (e.id & 1) === 0
          ? suitPri.map((c) => 0.72 + c * 0.25)
          : suitPri.map((c, k) => 0.18 + c * 0.68 + suitAcc[k] * 0.14);
        this.people.setStyle(i, suitPri, suitAcc, helmBase, pr.suitPattern, pr.helmetPattern, pr.build, pr.stanceSeed);
        this.people.resetMotion(i);
      }
      const b = r.cars[i]?.board;
      if (b) {
        const p = this.track.toWorld(b.s, b.d);
        const m = this._driverMarks[i];
        m[0] = p[0]; m[1] = p[1]; m[2] = p[2];
      }
    });
    if (this.people) this.people.visible = n;
    if (this.cars.setActiveBlas && this.cars.setActiveBlas(chosenIdx) && this.renderer && this.renderer.rt) {
      this.renderer.setScene(this.renderer.rt, this.renderer.signTex);
    }
    this.cars.visible = n;
    if (this.fx) this.fx.clear();
    this._fxAcc = new Float32Array(n * 4);
    this._spray = new Float32Array(n * 4);
    this.state = demo ? 'demo' : this.race.phase;
    this.finishClock = 0; this.paused = false;
    this.camera.orbit = demo ? 9 : 0;
    this.camera.lemansView = 'chase';
    this.camera.reset();
    const demoLead = this.entries.findIndex((e) => e.id === 0);
    this.follow = demo ? (demoLead >= 0 ? demoLead : 0) : slot;
    this.followClock = 0;
    this._setCameraModel(this.follow);
    const marks = Math.ceil(this.track.length / MARK) + 1;
    this.trace = new Float32Array(marks); this.bestTrace = new Float32Array(marks); this.hasBest = false;
    this.sectorState = ['none', 'none', 'none']; this.sectorTime = [0, 0, 0]; this.sectorClear = 0;
    // the race runs one stretch of the sun's path (main.js setEvening), chosen by the Time of day setting
    this.sunArc = TIME_OF_DAY[opts.timeOfDay] || TIME_OF_DAY.afternoon;
    this.evening = this.eveningTarget = demo ? (opts.evening ?? (this.sunArc[0] + this.sunArc[1]) / 2) : this.sunArc[0];
    if (this.setEvening) this.setEvening(this.evening);
    this.update(0);
  }

  get player() { return this.race ? this.race.player : null; }

  // Player lap telemetry ({ standard: { duration, length, samples } }). The last completed lap is kept in
  // this.lastLapTrace / 'alpenglow.lastLap', the fastest in this.bestLapTrace / 'alpenglow.bestLap' (localStorage);
  // window.__ag.game.saveLap() downloads the fastest as JSON.
  _recordLap(car, race) {
    if (!this.opts.hotlap || car.lap < 1) { this._lapRec = null; this._lapRecT = -1; return; }
    if (!this._lapRec || this._lapRecLap !== car.lapsDone) {
      if (this._lapRec && car.lapsDone === this._lapRecLap + 1 && this._lapRec.length > 20) {
        const lap = { standard: { duration: car.lastLap, length: race.track.length, samples: this._lapRec }, flashbacks: this.flashback?.used ?? 0,
          track: race.track.id, carClass: car.p.carClass, recorded: new Date().toISOString() };
        this.lastLapTrace = lap;
        if (car.lastLap <= car.bestLap + 1e-6) {
          this.bestLapTrace = lap;
          try { localStorage.setItem('alpenglow.bestLap', JSON.stringify(lap)); } catch { /* storage unavailable */ }
          // hotlap on a dev server with /__save: post the fastest lap as hotlap-best.json
          if (this.dev && car.isPlayer) this._postLap('hotlap-best.json', lap);
        }
        if (this.dev && car.isPlayer) this._postLap(`hotlap-${Date.now()}.json`, lap);
        try { localStorage.setItem('alpenglow.lastLap', JSON.stringify(lap)); } catch { /* storage unavailable */ }
      }
      this._lapRec = car.finished ? null : []; this._lapRecLap = car.lapsDone; this._lapRecT = -1;
    }
    if (car.finished || !this._lapRec || this._lapRec.length >= 18000) return;
    const lapT = race.time - car.lapStart;
    if (this._lapRecT >= 0 && lapT - this._lapRecT < 0.05) return;
    this._lapRecT = lapT;
    const inp = car.input;
    this._lapRec.push({ t: lapT, s: car.s, kmh: car.speed * 3.6, x: car.pos[0], z: car.pos[2], d: car.d,
      throttle: inp.throttle, brake: inp.brake, steer: car.steer, gear: car.gear, rpm: car.rpm,
      latG: car.speed > 1 ? (car.vel[0] * car.accel[2] - car.vel[2] * car.accel[0]) / (car.speed * 9.81) : 0,
      downforceKg: car.aero.downforce / 9.81, straightMode: car.aero.straightMode, outside: car.wheels.every((w) => w.surf.edge > 0) });
  }

  _postLap(name, lap) {
    fetch('/__save?name=' + name, { method: 'POST', body: JSON.stringify(lap) })
      .then((r) => { if (r.ok) this.lapSaved = true; }).catch(() => {});
  }

  // which: 'best' (default: the fastest lap this session, else the stored one) or 'last'
  saveLap(which = 'best') {
    const key = which === 'last' ? 'alpenglow.lastLap' : 'alpenglow.bestLap';
    const lap = (which === 'last' ? this.lastLapTrace : this.bestLapTrace) || (() => { try { return JSON.parse(localStorage.getItem(key)); } catch { return null; } })();
    if (!lap) return 'no completed lap yet';
    const a = document.createElement('a');
    const url = URL.createObjectURL(new Blob([JSON.stringify(lap)], { type: 'application/json' }));
    a.href = url;
    a.download = `alpenglow-lap-${lap.track}-${lap.standard.duration.toFixed(3)}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    return a.download;
  }

  update(dt, extInp) {
    const race = this.race;
    if (!race) return;
    const ev = this.events; ev.length = 0;
    const pl = race.player;
    // (a hotlap's flying run-up waits, at speed, until the driver has the controls)
    if (!this.paused && dt > 0 && (!race.standingStart || this.demo || !race.control || this.inputEnabled !== false) && !(this.opts.hotlap && this.inputEnabled === false)) {
      const inp = extInp !== undefined ? extInp : (pl && this.input && this.inputEnabled !== false ? this.input.poll(dt, pl.speed) : null);
      this.camera.lookBack = !!(inp && inp.lookBack);          // held: the rear-facing onboard
      const onFoot = !!(pl && race.lemans && !this.demo && pl.runner && pl.runner.state !== 'away');
      if (onFoot && inp && !(this.camera.orbit > 0)) {
        this.camera.pan(inp.lookX || 0, inp.lookY || 0, dt, false);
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
      // hotlap flashback: held, the run steps back through the last ~15 s instead of advancing
      const fb = this.opts.hotlap && pl && !pl.finished ? (this.flashback ??= new Flashback()) : null;
      if (fb && inp?.rewind && fb.rewind(pl, race, dt, this)) {
        if (this._lapRec) {
          const t = race.time - pl.lapStart;
          while (this._lapRec.length && this._lapRec.at(-1).t > t) this._lapRec.pop();
          this._lapRecT = this._lapRec.length ? this._lapRec.at(-1).t : -1;
        }
        if (fb.used !== this._fbShown) { this._fbShown = fb.used; race.events.push({ type: 'flashback', car: pl.index, count: fb.used }); }
      } else {
        fb?.release();
        race.step(dt, inp);
        this.afterStep?.();                   // (a network race puts the other cars back where they are drawn)
        fb?.record(pl, race, dt, this);
        if (pl && this.opts.hotlap) this._recordLap(pl, race);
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
    const lightsOn = clamp(0.35 + (this.evening - 0.3) * 2.6, 0.35, 1);
    // the car whose cabin the camera sits in is drawn from the inside: no canopy glass in the way (render/cars.js).
    // During a Le Mans start helmet cam, hide the player's own head/helmet as the camera zooms into their eyes on
    // approach, and switch the car to interior mode as they climb through the open doorway!
    const cam = this.camera;
    const plStage = pl && race.lemans ? race.boardStage(pl, this._plStage || (this._plStage = {})) : null;
    const plBoarding = !this.demo && !!plStage && plStage.stage !== 'away';
    // While boarding, go by where the Le Mans camera really is (as of its last frame; see camera.js _lemans): the head
    // is hidden only with the camera in it (not in the overview, nor on the way in), the cabin drawn from the inside
    // only with the camera inside the car.
    const lmCam = plBoarding && !(cam.orbit > 0) && !cam.lookBack;
    const plInEye = lmCam && cam.lmEyeWeight > 0.9;
    const insideCabin = !plBoarding ? cam.view === 'cockpit' : lmCam && !!cam.lmInCabin;
    this.cars.interior = pl && !(cam.orbit > 0) && !cam.lookBack && insideCabin ? race.playerIndex : -1;
    this.cars.hideHalo = !this.haloInCockpit;
    const poseDt = this.paused ? 0 : dt;
    this._driverClock += poseDt;
    const interior = this.cars.interior;
    const hideSelfHead = plInEye ? race.playerIndex : interior;
    const people = this.people, rig = this.driverRig;
    const drvLoc = this._drvLoc || (this._drvLoc = {}), drvW = this._drvW || (this._drvW = [0, 0, 0]);
    let drvHint = -1;
    const groundFn = (x, z) => {
      this.track.locate(x, z, drvHint, drvLoc);
      drvHint = drvLoc.i;
      return this.track.toWorld(drvLoc.s, drvLoc.d, drvW)[1];
    };
    for (let i = 0; i < n; i++) {
      const c = cars[i], rs = this.rs[i], mdl = this.carModels[i];
      c.sampleRender(race.alpha, rs);
      rs.door = race.lemans ? race.doorOpen(c) : 0;
      const head = this.heads[i];
      const hp = head ? head.update(poseDt, c) : null;
      if (hp && modelClass(mdl) === 'f1') this.cars.setHead(i, hp[0], hp[1], hp[2]);
      for (let k = 0; k < 4; k++) this.glow[k] = c.wheels[k].brakeGlow || 0;
      this.cars.set(i, rs, c.brake > 0.04 ? 1 : 0, lightsOn, this.glow);
      if (people && rig) {
        const isF1 = modelClass(mdl) === 'f1';
        const cockpitHide = i === hideSelfHead;
        // On F1 (SF-26), the car mesh has a baked external driver hidden only in cockpit cam; draw our skinned driver in
        // cockpit cam for live hands/arms on the rotating wheel. On LMH/499P, draw our driver in every camera & Le Mans start.
        const bodyVisible = !isF1 || cockpitHide;
        const helmetVisible = !isF1 && !cockpitHide;
        if (bodyVisible || helmetVisible) {
          const st = race.lemans ? race.boardStage(c, this._boardStage) : null;
          const dCar = this._driverCar;
          dCar.pos = rs.pos; dCar.quat = rs.quat; dCar.model = mdl;
          dCar.wheelSteer = rs.wheels[0].steer; dCar.throttle = c.throttle; dCar.brake = c.brake; dCar.headPose = hp;
          const dState = this._driverState;
          dState.profile = driverProfile(this.entries[i].id);
          dState.mode = st ? st.stage : 'drive';
          dState.t = st ? st.t : 1;
          dState.time = this._driverClock;
          dState.board = c.board || null;
          dState.runner = c.runner || null;
          dState.doorOpen = rs.door;
          dState.mark = this._driverMarks[i];
          dState.groundY = groundFn;
          rig.pose(this._driverPoses[i], dState);
        }
        people.setPose(i, this._driverPoses[i], bodyVisible, helmetVisible, cockpitHide);
      }
    }
    // ---- headlamps once the light fades (rigged per-car from each hypercar's physical headlight anchors)
    const L = this.lights;
    if (L) {
      L.clearDynamic();
      const sy = this.renderer.sunSin, beam = clamp((0.075 - sy) / 0.07, 0, 1);
      if (beam > 0.01) {
        const lead = pl ? race.playerIndex : this.follow;
        const hl = this._hlScratch || (this._hlScratch = { pos: [0, 0, 0], dir: [0, 0, 0], color: [0.9, 0.95, 1.0], cd: 0, range: 0, kind: 2, spreadH: 0, spreadV: 0.11, radius: 0.35 });
        const hmBuf = this._hmScratch || (this._hmScratch = [0, 0, 0]);
        const addLamp = (i, h, cd, range, spreadH) => {
          const c = cars[i], rs = this.rs[i], f = c.fwd, u = c.up, r = c.right;
          hl.pos[0] = rs.pos[0] + r[0] * h[0] + u[0] * h[1] - f[0] * h[2];
          hl.pos[1] = rs.pos[1] + r[1] * h[0] + u[1] * h[1] - f[1] * h[2];
          hl.pos[2] = rs.pos[2] + r[2] * h[0] + u[2] * h[1] - f[2] * h[2];
          hl.dir[0] = f[0] - u[0] * 0.045; hl.dir[1] = f[1] - u[1] * 0.045; hl.dir[2] = f[2] - u[2] * 0.045;
          hl.cd = cd * beam; hl.range = range; hl.spreadH = spreadH;
          L.addDynamic(hl);
        };
        const leadHls = this.carModels[lead].anchors.headlights;
        // Lead car casts crisp twin left+right endurance headlight beams
        if (leadHls) for (let k = 0; k < leadHls.length; k++) addLamp(lead, leadHls[k], 260000, 175, 0.48);
        for (let i = 0; i < n; i++) {
          if (i === lead) continue;
          const hls = this.carModels[i].anchors.headlights;
          if (!hls || !hls.length) continue;
          let hm = hls[0];
          if (hls.length > 1) {
            hmBuf[0] = 0; hmBuf[1] = 0.5 * (hls[0][1] + hls[1][1]); hmBuf[2] = 0.5 * (hls[0][2] + hls[1][2]);
            hm = hmBuf;
          }
          addLamp(i, hm, 160000, 95, 0.52);
        }
        this._sparkLights(L, poseDt, beam);
        this._rainLights(L, beam);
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
      lm.markPos = this._driverMarks[fi];
      lm.dDoor = fc.runner ? fc.runner.dDoor : (1 - plStage.t) * 10;
      lm.yaw = fc.runner ? fc.runner.yaw : null;
      lm.toGreen = race.phase === 'grid' || race.phase === 'formation' ? (race.timeToGreen ?? 99) : null;      // (the overview)
      lm.map = this._circuitMap();
    } else {
      this._car.lemans = null;
    }
    this.camera.update(poseDt, cameraSubject(fc, frs, this._car));
    // ---- the sun moves along the chosen arc as the race goes on (dusk: golden hour on lap 1, sunset on lap 2,
    // blue hour on lap 3)
    if (!this.demo) {
      const [a0, a1] = this.sunArc, span = a1 - a0;
      if (this.state === 'formation' || this.state === 'grid') this.eveningTarget = a0;
      else {
        const prog = clamp(pl.raceDist / (race.laps * this.track.length), 0, 1);
        this.eveningTarget = Math.max(this.eveningTarget, a0 + span * (0.02 + 0.98 * prog) + span * Math.min(this.finishClock * 0.0043, 0.033));
      }
    }
    this.evening = dt > 0 ? damp(this.evening, this.eveningTarget, 0.8, dt) : this.eveningTarget;
    if (this.setEvening) this.setEvening(this.evening);
    // ---- delta trace (record first entry into each 20 m mark, not exit)
    if (pl && this.state === 'racing' && pl.lap >= 1) {
      const lapT = race.time - pl.lapStart, m = Math.min(this.trace.length - 1, Math.floor(pl.s / MARK));
      if (lapT > 0 && (this.trace[m] === 0 || lapT < this.trace[m])) this.trace[m] = lapT;
    }
  }

  // The rain lights of the cars nearest the camera on the wet road. The FIA rain light is a rear fog lamp, which ECE
  // R38 allows up to 300 cd along its axis, its beam spread some 10 degrees each side of it and more for an LED; it
  // shows the car's own pattern (rainLed: steady, or one of three flash rates). On a wet road it lays a red streak
  // behind the car, the reflection a following driver sees through the spray. Lit only when the daylight fades (the
  // headlamps' gate): 300 cd puts 5-75 lux on the road within 8 m, under 1% of an overcast day's 10,000 lux. A car
  // model without a rain light of its own (the 499P) shows it in its tail lamps. At most RAIN_LIGHTS lamps, nearest
  // first, within 45 m (past that the 8 m pool they light is a few pixels), and only the slots the headlamps and
  // spark flashes leave free.
  _rainLights(L, beam) {
    const RAIN_LIGHTS = 8, race = this.race, cars = race.cars, cw = this.camera.world, t = this.renderer.time;
    if ((this.wet || 0) < 0.2) {
      let anyLamp = false;
      for (let i = 0; i < cars.length; i++) if (this.rs[i].lamp) { anyLamp = true; break; }
      if (!anyLamp) return;
    }
    const near = this._rlNear || (this._rlNear = []);
    const nearPool = this._rlNearPool || (this._rlNearPool = []);
    near.length = 0;
    for (let i = 0; i < cars.length; i++) {
      const rs = this.rs[i], an = this.carModels[i].anchors;
      const state = rs.lamp ? rs.lamp + (rs.lampPhase || 0) * 0.999 : !(an && an.rainLight) && cars[i]._wetSafetyLight?.() ? 1 : 0;
      const on = state ? rainLed(state, t) : 0;
      if (!on) continue;
      const d = Math.hypot(rs.pos[0] - cw[12], rs.pos[1] - cw[13], rs.pos[2] - cw[14]);
      if (d < 45) {
        const slot = nearPool[near.length] || (nearPool[near.length] = { d: 0, i: 0 });
        slot.d = d; slot.i = i;
        near.push(slot);
      }
    }
    near.sort((a, b) => a.d - b.d);
    let left = Math.min(RAIN_LIGHTS, L.dynFree());
    const rl = this._rlScratch || (this._rlScratch = { pos: [0, 0, 0], dir: [0, 0, 0], color: [1, 0.02, 0.01], cd: 0, range: 8, kind: 1, outer: 60, inner: 20, radius: 0.05, rainCar: 0 });
    const rlOne = this._rlOne || (this._rlOne = [null]);
    for (let ni = 0; ni < near.length; ni++) {
      const i = near[ni].i, c = cars[i], rs = this.rs[i], f = c.fwd, u = c.up, r = c.right, an = this.carModels[i].anchors;
      let pts;
      if (an && an.rainLight) { rlOne[0] = an.rainLight; pts = rlOne; }
      else pts = (an && an.taillights) || null;
      if (!pts || !pts.length || pts.length > left) break;
      // aimed straight back and a few degrees down, at the road behind
      rl.dir[0] = -f[0] - u[0] * 0.08; rl.dir[1] = -f[1] - u[1] * 0.08; rl.dir[2] = -f[2] - u[2] * 0.08;
      rl.cd = 300 * beam / pts.length; rl.rainCar = i;
      for (let k = 0; k < pts.length; k++) {
        const h = pts[k];
        rl.pos[0] = rs.pos[0] + r[0] * h[0] + u[0] * h[1] - f[0] * h[2];
        rl.pos[1] = rs.pos[1] + r[1] * h[0] + u[1] * h[1] - f[1] * h[2];
        rl.pos[2] = rs.pos[2] + r[2] * h[0] + u[2] * h[1] - f[2] * h[2];
        L.addDynamic(rl);
      }
      left -= pts.length;
    }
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
  _flash(x, y, z, n) {
    const fl = this._flashes || (this._flashes = []);
    if (fl.length > 6) fl.shift();
    fl.push({ x, y, z, cd: 1.5 * n, age: 0, life: 0.35 });
  }

  // What the wheels and floors throw up (water, smoke, dust, stones, turf) and the air the cars stir: the emitters of
  // the particle simulation (render/particles.js), in physical quantities. The coarse bodies (drops of tenths of a
  // millimetre and up, stones, turf, cuttings) are parcels; the fine ones (mist, smoke, dust) are sources of the media
  // field the air carries, as extinction cross-sections (m^2: what they hide of the view) and heat. Fewer parcels
  // and source points far from the camera. Cars beyond the simulated air box feed the far field (Particles.farSource).
  //
  // Calibration of the mist. A tyre sweeps tread width x film depth x speed of water: 57 L/s for a 2026 F1 rear tyre
  // (0.375 m) through 2.5 mm at 250 km/h, in line with Pirelli's figure for its full wet, 85 L/s per tyre at 300 km/h.
  // Most of it is pushed aside along the road or thrown as millimetre drops that fall out within metres (the parcels:
  // an estimated 30%, the bow wave and the tread's sheet, Weir et al. 1978). What hides the view is the small share
  // torn into mist; its amount is set here so the plume matches what the cameras show of the 2026 cars (not the
  // 2022-25 ground-effect cars, whose larger floors threw more: the FIA's 2023-24 spray-guard tests on those are an
  // upper bound). At Interlagos in the wet (2026 São Paulo GP qualifying) a car 30-50 m into the plume of the car ahead
  // is clearly seen, at roughly half its contrast: an optical depth of about 0.5-0.7 along that line, a mean
  // extinction near 0.02 /m, some 0.1 /m in the first metres behind the car; the field's accumulated mist washes out
  // the gantry 150-200 m down the straight without hiding its shape (optical depth 1.5-2). A field of 3 phi / d per
  // volume fraction phi of drops of diameter d (extinction efficiency 2) makes that, at 250 km/h, about 7 m^2/s of
  // fine mist (40 um) and 7 m^2/s of coarse (0.25 mm) per car, tyres and floor together: 0.025% and 0.16% of the water
  // they sweep. (A plume of cross-section A carried off at U holds sigma = Q / (A U): 14 m^2/s through some 13 m^2 at
  // 69 m/s is 0.015 /m, 0.6 over 40 m.) Measured in the game, 25-32 m behind a car, scaled to 250 km/h: an optical
  // depth of 0.5-0.75 to it along the driver's eye line (RB17 and 499P in a race pack). Atomisation grows with the air's shear on the drops (the Weber number,
  // rho_a U^2 d / sigma), so with speed: the shares scale with U.
  _effects(dt) {
    const fx = this.fx;
    if (!fx || dt <= 0) return;
    const F_FINE = 0.00025, F_COARSE = 0.0016, D_FINE = 40e-6, D_COARSE = 250e-6, U_REF = 70;
    // The floor lifts water by its suction, which goes with the dynamic pressure under it, v^2 (lane C's source: an
    // estimated 15% of the film under the diffuser's exit width at 250 km/h), and its underfloor shear tears it finer
    // than a tread does (an estimated 1.5 times the tyres' shares). The 2026 rules took the floor's ground effect down
    // (a flatter floor and a smaller diffuser: the FIA's 2026 technical regulations, presented June 2024, cut
    // downforce by about 30%): taken as 0.6 of a 2022-25 floor. A Le Mans Hypercar's flat floor and diffuser, under a
    // capped lift-to-drag ratio, is taken as the same.
    const FLOOR = 0.6;
    // Soil and sand dust off the verge (calibrated to Albon at Spa, 2019: two wheels on the grass at about 300 km/h
    // threw a tan cloud several metres high, past the marshals' heads, that hid half the trees behind it for tens of
    // metres: an optical depth of about 0.7 across a cloud 4 m high, 2.8 m^2 of cross-section per metre of the car's
    // path, 230 m^2/s from the two wheels at 83 m/s). Grains of about 20 um (3 / (rho d) = 57 m^2 per kg of quartz-
    // density grains): some 2 kg/s a wheel. It goes with the tread's kinetic energy, U^2, and a wet bed gives mud and
    // clods rather than dust. A gravel trap's washed stones carry fewer fines (taken as 0.6). The tread throws more than
    // the fines: a loam topsoil is some 40% sand to 60% silt and clay (the USDA texture triangle), and turf and grit go
    // with it; sand grains of tenths of a millimetre stop within metres of air too, so all of it pushes the air up with
    // the dust (the source's mass, three times the fines', an estimate).
    const DUST_REF = 115, DUST_PER_KG = 57, THROWN = 3;
    const cars = this.race.cars, cw = this.camera.world, cx = cw[12], cy = cw[13], cz = cw[14], acc = this._fxAcc;
    const wet = this.wet || 0;                          // water on the track (main.js sets it from the weather)
    // Standing water: Symonds (2022) works his figures for 2.5 mm, and Pirelli's full wet clears 65 L/s per tyre at
    // 300 km/h, a 0.3-0.4 m tyre through about 2 mm. The weather's wetness 0.2..0.85 (drying .. rain) maps onto up to
    // 2.5 mm, as its square (a drying track holds water only in its low spots).
    const wk = clamp((wet - 0.2) / 0.65, 0, 1), film = 2.5e-3 * wk * wk;
    fx.film = film; fx.humidity = this.renderer?.rain > 0 ? 0.97 : 0.85;
    if (this.rainFx) this.rainFx.film = film;
    fx.track = this.track;
    // the air box: around the car nearest the point the camera looks at, 8 m ahead of it
    const ax = cx - cw[8] * 8, ay = cy - cw[9] * 8, az = cz - cw[10] * 8;
    let focus = -1, fd = 45 * 45;
    for (let i = 0; i < cars.length; i++) {
      const p = cars[i].pos, d2 = (p[0] - ax) ** 2 + (p[1] - ay) ** 2 + (p[2] - az) ** 2;
      if (d2 < fd) { fd = d2; focus = i; }
    }
    if (focus >= 0) {
      const c = cars[focus], h = Math.hypot(c.fwd[0], c.fwd[2]) || 1;
      const fo = this._fxFocus || (this._fxFocus = [0, 0, 0, 0, 0]);
      fo[0] = c.pos[0]; fo[1] = c.pos[1] - 0.3; fo[2] = c.pos[2]; fo[3] = c.fwd[0] / h; fo[4] = c.fwd[2] / h;
      fx.focus = fo;
    } else fx.focus = null;
    const org = fx.air.org, AH = 0.5;
    const inBox = (p) => org && p[0] > (org[0] + 8) * AH && p[0] < (org[0] + 120) * AH && p[2] > (org[2] + 8) * AH && p[2] < (org[2] + 120) * AH;
    const airCars = this._airCars || (this._airCars = []);
    const airPool = this._airCarPool || (this._airCarPool = Array.from({ length: 24 }, () => ({ a: [0, 0, 0], f: null, u: null, r: null, v: null, width: 0, height: 0, rear: 0, front: 0, span: 0, wingH: 0, body: 0, df: 0, cd: 0 })));
    const mbuf = this._mediaBuf || (this._mediaBuf = [0, 0, 0, 0, 0, 0]);
    const fbuf = this._farSrcBuf || (this._farSrcBuf = [0, 0, 0, 0]);
    airCars.length = 0;
    const prev = this._fxPrev?.length === cars.length * 3 ? this._fxPrev : (this._fxPrev = Float32Array.from(cars.flatMap((c) => [c.pos[0], c.pos[1], c.pos[2]])));
    const diffAcc = this._diffAcc?.length === cars.length ? this._diffAcc : (this._diffAcc = new Float32Array(cars.length));
    for (let i = 0; i < cars.length; i++) {
      const c = cars[i], p = c.pos, dist = Math.hypot(p[0] - cx, p[1] - cy, p[2] - cz);
      const px = prev[i * 3], py = prev[i * 3 + 1], pz = prev[i * 3 + 2];
      prev[i * 3] = p[0]; prev[i * 3 + 1] = p[1]; prev[i * 3 + 2] = p[2];
      if (dist > 300) continue;
      const near = inBox(p), lod = dist < 40 ? 1 : dist < 90 ? 0.5 : 0.25, v = c.vel, sp = c.speed;
      const f = c.fwd, u = c.up, r = c.right, dm = this.carModels[i]?.dims || {}, P = c.p;
      const w2 = c.wheels[2], w3 = c.wheels[3];
      // the car in the air: its frame at the rear axle, size and aero (airflow.js)
      if (near && airCars.length < 24) {
        const wb = dm.wheelbase || 3.4, len = dm.length || wb + 2, width = dm.width || 1.95, ht = Math.min(dm.height || 1, 1.1);
        const open = P.carClass === 'f1';
        const ac = airPool[airCars.length];
        ac.a[0] = (w2.cx + w3.cx) / 2; ac.a[1] = (w2.cy + w3.cy) / 2; ac.a[2] = (w2.cz + w3.cz) / 2;
        ac.f = f; ac.u = u; ac.r = r; ac.v = v;
        ac.width = width; ac.height = ht; ac.rear = Math.max(0.4, (len - wb) * 0.45); ac.front = wb + (len - wb) * 0.55;
        ac.span = open ? Math.min(1.23, width) : width * 0.9; ac.wingH = ht * 0.85;
        ac.body = open ? Math.min(0.8, width / 2) : width / 2;
        ac.df = aeroDownforce(P, sp); ac.cd = sp > 1 ? aeroDrag(P, sp) / (0.6 * sp * sp) : 0;
        airCars.push(ac);
      }
      let qW = 0, qS = 0, qL = 0, qD = 0;                // far source: cross-sections this frame (m^2)
      const at = sp / U_REF;
      for (let k = 0; k < 4; k++) {
        const w = c.wheels[k];
        if (!w.contact) continue;
        if (this.renderer.tracks) this.renderer.tracks.wheel(i * 4 + k, w, w.radius, wet);      // ruts, pressed grass, rubber, parted water
        const sf = w.surface, loose = sf === 2 || sf === 3, tw = (k < 2 ? P.tire?.treadF : P.tire?.treadR) || (k < 2 ? 0.3 : 0.38);
        // ---- water off the tyre
        if (film > 0 && !loose && sp > 5) {
          const Vd = tw * film * sp;
          const qf = 3 * Vd * F_FINE * at / D_FINE * dt, qc = 3 * Vd * F_COARSE * at / D_COARSE * dt;
          if (near) {
            let s = this._spray[i * 4 + k] + (k < 2 ? 50 : 70) * lod * clamp(sp / 40, 0.2, 1) * dt;
            const n = Math.floor(s); this._spray[i * 4 + k] = s - n;
            if (n) fx.tyreWater(w.cx, w.cy, w.cz, v[0], v[1], v[2], f, u, r, w.radius, tw, 0.3 * Vd * dt, n);
            mbuf[0] = qf; mbuf[1] = qc; mbuf[2] = 0; mbuf[3] = 0; mbuf[4] = 0; mbuf[5] = 0;
            fx.media(w.cx, w.cy, w.cz, v[0], v[1], v[2], f, u, r, tw / 2 + 0.08, 2 * w.radius, 0.7, mbuf, 2 + Math.ceil(10 * lod));
          } else qW += qf + 0.2 * qc;
        }
        let kk = 0;
        if (!loose && w.slip > 1.3) {
          const vs = Math.min(Math.max(Math.abs(w.slipRatio), Math.abs(Math.tan(w.slipAngle))), 3) * Math.max(sp, 3);
          kk = clamp((w.slip - 1.3) * 0.7, 0, 1) * clamp(vs / 7, 0, 1) * clamp(w.load / 3200, 0.3, 1.4);
          if (kk > 0.04) {
            const dry = 1 - clamp(wet * 1.25, 0, 0.97);
            const gs = 15 * kk * dry * dt, heat = 0.02 * 1.4 * w.load * vs * kk * dry * dt;
            const lv = 0.5 * tw * film * vs * kk;              // the film squeezed out (m^3/s)
            if (near) {
              let a = acc[i * 4 + k] + 70 * kk * lod * dt;
              const n = Math.floor(a); acc[i * 4 + k] = a - n;
              if (dry > 0.03) {
                mbuf[0] = 0; mbuf[1] = 0; mbuf[2] = gs * 4.4; mbuf[3] = 0; mbuf[4] = 0; mbuf[5] = heat;
                fx.media(w.cx, w.cy, w.cz, v[0], v[1], v[2], f, u, r, tw / 2 + 0.05, 0.3, 0.4, mbuf, 2 + Math.ceil(6 * lod));
              }
              if (film > 0) {
                if (n) fx.lockWater(w.cx, w.cy, w.cz, v[0], v[1], v[2], f, u, r, lv * dt, n * 2);
                mbuf[0] = 3 * lv * F_FINE / D_FINE * dt; mbuf[1] = 3 * lv * F_COARSE / D_COARSE * dt; mbuf[2] = 0; mbuf[3] = 0; mbuf[4] = 0; mbuf[5] = 0;
                fx.media(w.cx, w.cy, w.cz, v[0], v[1], v[2], f, u, r, tw / 2 + 0.1, 0.3, 0.4, mbuf, 2 + Math.ceil(4 * lod));
              }
            } else { qS += gs * 4.4; qW += 3 * lv * F_FINE / D_FINE * dt; }
          }
        }
        // ---- off the track: dust, stones, turf and cuttings
        if (loose && sp > 4) {
          const ke = (sp / 83) ** 2, dry = 1 - 0.85 * wk;
          const qd = DUST_REF * ke * (sf === 3 ? 0.6 : 1) * dry * dt;
          if (near) {
            mbuf[0] = 0; mbuf[1] = 0; mbuf[2] = 0; mbuf[3] = sf === 3 ? qd : 0; mbuf[4] = sf === 3 ? 0 : qd; mbuf[5] = 0;
            fx.media(w.cx, w.cy, w.cz, v[0], v[1], v[2], f, u, r, tw / 2 + 0.15, 0.6, 1.0, mbuf, 2 + Math.ceil(12 * lod), THROWN * qd / DUST_PER_KG);
            let a = acc[i * 4 + k] + (sf === 3 ? 6 : 5) * sp * clamp((sp - 3) / 10, 0.15, 1) * lod * dt;
            const n = Math.floor(a); acc[i * 4 + k] = a - n;
            if (n) fx.bits(w.cx, w.cy, w.cz, v[0], v[1], v[2], f, u, r, sf, n);
          } else if (sf === 3) qL += qd; else qD += qd;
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
          let s = diffAcc[i] + 60 * kd * lod * dt;
          const n = Math.floor(s); diffAcc[i] = s - n;
          if (n) fx.floorWater(mx, my, mz, v[0], v[1], v[2], f, u, r, half, Vd * dt, n);
          mbuf[0] = qf; mbuf[1] = qc; mbuf[2] = 0; mbuf[3] = 0; mbuf[4] = 0; mbuf[5] = 0;
          fx.media(mx, my - lift, mz, v[0], v[1], v[2], f, u, r, half, lift + 0.25, 0.6, mbuf, 2 + Math.ceil(10 * lod));
        } else qW += qf + 0.2 * qc;
      }
      if (!near && dist < 140 && qW + qS + qL + qD > 0) {
        fbuf[0] = qW; fbuf[1] = qS; fbuf[2] = qL; fbuf[3] = qD;
        fx.farSource(px, py + 1.5, pz, p[0], p[1] + 1.5, p[2], 2.5, 1.2, fbuf);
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
      const c = cars[e.car], rs = this.rs[e.car], f = c.fwd, u = c.up, r = c.right, v = c.vel;
      if (Math.hypot(rs.pos[0] - cw[12], rs.pos[2] - cw[14]) > 220) return;
      const exAnchors = (this.carModels[e.car] || this.model).anchors.exhausts || [];
      for (const a of exAnchors) {
        fx.flash(rs.pos[0] + r[0] * a[0] + u[0] * a[1] - f[0] * a[2], rs.pos[1] + r[1] * a[0] + u[1] * a[1] - f[1] * a[2], rs.pos[2] + r[2] * a[0] + u[2] * a[1] - f[2] * a[2], v[0], v[1], v[2], f[0], f[1], f[2]);
      }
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
      const ns = 3 + Math.min(9, Math.floor(e.load / 6000));
      fx.sparks(e.x, e.y, e.z, v[0], v[1], v[2], ns, 2.5, 1.6);
      this._flash(e.x, e.y, e.z, ns);
    } else if (e.type === 'wallHit') {
      const ns = Math.min(40, 8 + Math.floor(e.speed * 5));
      fx.sparks(e.x, e.y, e.z, v[0], v[1], v[2], ns, 7, 5);
      this._flash(e.x, e.y, e.z, ns);
      const cr = cars[e.car];
      // (the dust a hit shakes off the car and the wall: some 5 g, an estimate)
      fx.media(e.x, e.y - 0.3, e.z, v[0] * 0.5, 0, v[2] * 0.5, cr.fwd, cr.up, cr.right, 0.4, 0.8, 0.3, [0, 0, 0, 5e-3 * 57, 0, 0], 12);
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
      if (e.best) { this.bestTrace.set(this.trace); this.hasBest = true; }
      this.trace.fill(0);
      this.sectorClear = 6;
    }
  }

  // The circuit's extent for the Le Mans start's overview: the centre of its centreline's bounds and the radius about
  // it (m), worked out once per track.
  _circuitMap() {
    const tr = this.track;
    if (this._map && this._mapTrack === tr) return this._map;
    let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity, y = 0;
    for (let i = 0; i < tr.n; i++) {
      x0 = Math.min(x0, tr.px[i]); x1 = Math.max(x1, tr.px[i]); z0 = Math.min(z0, tr.pz[i]); z1 = Math.max(z1, tr.pz[i]);
      y += tr.py ? tr.py[i] : 0;
    }
    const cx = (x0 + x1) / 2, cz = (z0 + z1) / 2;
    let radius = 0;
    for (let i = 0; i < tr.n; i++) radius = Math.max(radius, Math.hypot(tr.px[i] - cx, tr.pz[i] - cz));
    this._mapTrack = tr;
    return (this._map = { cx, cy: y / Math.max(1, tr.n), cz, radius });
  }

  isLeMansBoarding() {
    const r = this.race, pl = r?.player;
    return !this.demo && !!r?.lemans && !!pl && r.boardStage(pl).stage !== 'away';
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
  respawn() {
    if (!this.player) return;
    const i = this.race.playerIndex;
    this.race.respawnPlayer(); this.cars.resetMotion(i); this.people?.resetMotion(i); this.camera.reset();
    if (this.heads[i]) this.heads[i] = new DriverHead();
  }
  skipFormation() { if (this.race && this.race.phase === 'formation') { this.race.skipFormation(); for (let i = 0; i < this.race.cars.length; i++) { this.cars.resetMotion(i); this.people?.resetMotion(i); } this.camera.reset(); } }

  // World position of a MODEL-frame point on car i, as drawn this frame.
  toWorld(i, lp, out) {
    const rs = this.rs[i], q = rs.quat, x = q[0], y = q[1], z = q[2], w = q[3];
    const tx = 2 * (y * lp[2] - z * lp[1]), ty = 2 * (z * lp[0] - x * lp[2]), tz = 2 * (x * lp[1] - y * lp[0]);
    out[0] = rs.pos[0] + lp[0] + w * tx + (y * tz - z * ty);
    out[1] = rs.pos[1] + lp[1] + w * ty + (z * tx - x * tz);
    out[2] = rs.pos[2] + lp[2] + w * tz + (x * ty - y * tx);
    return out;
  }

  _projectHaloHud(i) {
    const guide = this.haloGuides[this.entries[i].modelIdx], cam = this.camera;
    if (!guide) return null;
    const screen = this._haloScreen;
    const layout = this._haloLayout;
    let bottom = -Infinity;
    for (let k = 0; k < guide.length; k++) {
      const w = this.toWorld(i, guide[k], this._haloWorld);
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
    s.gLat = pl.angVel ? clamp(pl.speed * pl.angVel[1] / 9.81, -6, 6) : 0; s.kerb = pl.kerbRumble || 0;
    // for the car panel and the steering wheel's screen: which view is up, who is driving, and the energy and
    // aero state in car-neutral terms
    const cam = this.camera, me = E[race.playerIndex], ae = pl.aero, A = this.carModels[race.playerIndex].anchors;
    s.view = cam.orbit > 0 ? '' : cam.view; s.rearView = !!cam.lookBack;
    s.code = me.code; s.driver = me.name; s.number = me.number; s.color = me.color;
    s.topGear = p.ratios.length;
    s.isF1 = modelClass(this.carModels[race.playerIndex]) === 'f1';
    s.energyName = s.isF1 ? 'ERS' : 'Hybrid';
    s.straightMode = !!ae.straightMode;
    // Overtake (F1): 0 off, 1 switched on (waiting for full throttle), 2 deploying the extra 100 kW
    s.overtake = s.isF1 ? (this.overtakeOn ? (pl.overtake === 2 ? 2 : 1) : 0) : this.overtakeRequested && pl.boostActive ? 2 : 0;
    s.haloHud = s.isF1 && s.view === 'tcam' && !s.rearView ? this._projectHaloHud(race.playerIndex) : null;
    s.regen = pl.regenPower > 2000;                                  // harvesting under braking
    s.aeroMode = ae.airBrake > 0.3 ? 'brake' : (s.isF1 ? ae.straightMode > 0 : ae.lowDrag > 0.5) ? 'low' : 'high';
    s.aeroNames = s.isF1 ? F1_AERO_NAMES : null;
    // apparent height of the wheel display (CSS px): below a readable size the cockpit view adds a small speed read-out
    s.wheelDisplay = !!A.wheelDisplay; s.displayPx = 0;
    if (!s.isF1 && s.view === 'cockpit' && A.wheelDisplay) {
      const D = A.wheelDisplay, w = this.toWorld(race.playerIndex, D.centre, this._wp || (this._wp = [0, 0, 0])), e = cam.eye;
      s.displayPx = Math.hypot(D.up[0], D.up[1], D.up[2]) / (Math.hypot(w[0] - e[0], w[1] - e[1], w[2] - e[2]) * Math.tan(cam.fovY / 2)) * window.innerHeight;
    }
    s.lap = clamp(pl.lap, 1, race.laps); s.laps = race.laps; s.place = place; s.cars = order.length;
    s.lapTime = lapT; s.lastLap = pl.lastLap; s.bestLap = pl.bestLap; s.delta = delta;
    s.sector = pl.sector;
    for (let i = 0; i < 3; i++) { s.sectors[i].time = this.sectorTime[i]; s.sectors[i].state = this.sectorState[i]; }
    const ga = s._gapAhead || (s._gapAhead = { name: '', code: '', gap: 0 });
    const gb = s._gapBehind || (s._gapBehind = { name: '', code: '', gap: 0 });
    if (ahead >= 0) { ga.name = E[ahead].name; ga.code = E[ahead].code; ga.gap = pl.gapAhead; s.gapAhead = ga; } else s.gapAhead = null;
    if (behind >= 0) { gb.name = E[behind].name; gb.code = E[behind].code; gb.gap = race.cars[behind].gapAhead; s.gapBehind = gb; } else s.gapBehind = null;
    for (let i = 0; i < order.length; i++) {
      const ci = order[i], c = race.cars[ci], e = E[ci];
      const row = s.standings[i] || (s.standings[i] = {});
      row.place = i + 1; row.code = e.code; row.name = e.name; row.team = e.team.name; row.color = e.color; row.number = e.number;
      row.gap = i === 0 ? 0 : c.gapLeader; row.isPlayer = e.isPlayer; row.lastLap = c.lastLap; row.finished = c.finished;
      s.minimap.cars[i * 2] = c.pos[0]; s.minimap.cars[i * 2 + 1] = c.pos[2];
    }
    s.minimap.playerIndex = place - 1;
    s.wrongWay = pl.wrongWay; s.offTrack = pl.offTrack; s.raceTime = race.time; s.evening = this.evening;
    return s;
  }

  results() {
    const race = this.race, E = this.entries, pl = race.player;
    const cls = race.getClassification();
    let fl = null;
    const pi = race.playerIndex;
    for (const r of cls) if (r.bestLap > 0 && (!fl || r.bestLap < fl.time)) fl = { code: E[r.car].code, time: r.bestLap, car: r.car };
    const mine = cls.find((r) => r.car === pi);
    return {
      place: mine ? mine.place : pl.place, cars: cls.length, laps: race.laps, totalTime: mine ? mine.time : 0,
      bestLap: pl.bestLap, bestLapIsFastest: !!fl && fl.car === pi, topSpeed: pl.topSpeed,
      classification: cls.map((r) => {
        const e = E[r.car];
        return { place: r.place, code: e.code, name: e.name, team: e.team.name, color: e.color, number: e.number, time: r.time, gap: r.gap, bestLap: r.bestLap, isPlayer: e.isPlayer, finished: r.finished, provisional: r.provisional };
      }),
      fastestLap: fl ? { code: fl.code, time: fl.time } : null,
    };
  }
}

export { Game };
