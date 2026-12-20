// One race room: the lobby (who is in, the host's settings) and the race it runs.
//
// The host is the machine the server runs on (the room's name is that machine's). A person playing on it (connected
// from that machine itself) is the host player: they choose the settings and start. With nobody playing on it (a
// server on its own, or with only bot drivers there), any person in the lobby may; bots only with no person in.
// Starting sends every player the race setup
// ('race'); each builds the circuit and its race and answers 'loaded' with the race options it built (the host's are
// the ones raced here). Then the server runs the race in the 'host' role: the AI field and race control here, each
// human car on its driver's machine (see Roles at the top of src/sim/race.js).
//
// Messages (JSON unless noted; see src/net/protocol.js):
//   in   hello { protocol, build (the game's version), name, car, bot (a bot driver) } · ping { t } · profile { name, car } · settings { settings } · start (who controls)
//        loaded { race } · away { away } (tab hidden / shown; false also asks for a car the room took back) · skip (host: skip the formation lap)
//        · CAR (binary)
//   out  welcome { id } · pong { t, ts } · lobby { players [{ ..., bot, control }], host (player id, 0: none playing), server (host machine), join (addresses others connect to), settings, state }
//        · race { config } · go
//        handover { slot, to: 'you' | 'host', t, rec } · events { events } · timing · end
//        · error { code? ('version', 'full': turned away), text } · SNAPSHOT (binary)
import { TIME_OF_DAY_IDS } from '../src/core/sun.js';
import { CIRCUITS, circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { Race, STARTS } from '../src/sim/race.js';
import { WEATHER_KINDS } from '../src/sim/weather.js';
import { POS, VEL, S, RESPAWNS, makeRecord, readCar, writeCar, validRecord } from '../src/net/carstate.js';
import { PROTOCOL, encodeJSON, encodeSnapshot, timingOf } from '../src/net/protocol.js';

const CARS = 20;                // the most cars a race can have
const TICK_MS = 1000 / 120, SNAPSHOT_MS = 1000 / 60, TIMING_MS = 200;
const LOAD_TIMEOUT_MS = 120000, FINISHED_LINGER_MS = 30000;
const COMPLETE_LINGER_MS = 8000;  // every car classified: long enough for the last finisher's results (4.5 s on) to show
const FAR_M = 500;              // along the lap: beyond this a car is sent at a sixth of the snapshot rate (10 Hz)
// What a driver's machine is trusted with: its own car's motion, within what a car can do.
const SILENT_S = 2;             // race seconds without a state from a driver who has their car: the room's AI takes it back
const STAMP_AGE_S = 1;          // a state is timed as no older than this (a sane link delivers well inside it)
const MAX_SPEED = 130;          // m/s, beyond any car here (the quickest reaches about 111 in a tow): the most a state may show or imply
const REACH_M = MAX_SPEED / 2;  // how far a car may get ahead of that speed (the first state after a handover, a clock set anew)
const S_MATCH_M = 1;            // a state's lap position is the one its position gives, this closely
const PUT_BACK_M = 5, PUT_BACK_S = 1;   // a car put back on the track: how far on round the lap it may land, and how often it may jump
const LOC = { s: 0, d: 0, i: 0, u: 0 };
// The settings the host chooses: [default, choices | [min, max]]
const SETTINGS = {
  circuit: [CIRCUITS[0].id, CIRCUITS.map((c) => c.id)],
  weather: ['clear', WEATHER_KINDS],
  timeOfDay: ['afternoon', TIME_OF_DAY_IDS],
  field: ['same', ['same', 'mixed']],
  contact: ['ghost', ['ghost', 'full']],
  startF1: ['standing', ['standing', 'formation', 'rolling']],     // the start of a field with a Formula 1 car in it
  startLM: ['rolling', ['rolling', 'lemans', 'standing', 'formation']],      // the start of a field of Le Mans cars
  difficulty: [0.62, [0, 1]],
  grid: [16, [1, CARS]],
  gridSize: [CARS, [0, CARS]],    // the field: the drivers, and AI rivals up to this many cars (0: the drivers only)
};
const DEFAULTS = Object.fromEntries(Object.entries(SETTINGS).map(([k, [d]]) => [k, d]));
function cleanRaceOpts(opts, carCount) {
  if (!opts || typeof opts !== 'object') return null;
  const out = {};
  if (typeof opts.laps === 'number' && Number.isFinite(opts.laps)) out.laps = Math.max(1, Math.min(50, Math.round(opts.laps)));
  if (typeof opts.grip === 'number' && Number.isFinite(opts.grip) && opts.grip >= 0.1 && opts.grip <= 2) out.grip = opts.grip;
  if (WEATHER_KINDS.includes(opts.weather)) out.weather = opts.weather;
  if (STARTS.includes(opts.start)) out.start = opts.start;
  if (typeof opts.difficulty === 'number' && Number.isFinite(opts.difficulty) && opts.difficulty >= 0 && opts.difficulty <= 1) out.difficulty = opts.difficulty;
  if (Array.isArray(opts.models) && opts.models.length === carCount && opts.models.every((m) => m && typeof m === 'object')) {
    out.models = opts.models.map((m) => ({
      id: typeof m.id === 'string' ? m.id.slice(0, 40) : undefined,
      class: typeof m.class === 'string' ? m.class.slice(0, 16) : undefined,
      dims: m.dims && typeof m.dims === 'object' ? cleanDims(m.dims) : undefined,
    }));
  }
  return out;
}

// a car model's dimensions: only what the race's physics reads (see physicsDims in src/sim/race.js), in sane ranges
const DIMS = ['wheelbase', 'trackF', 'trackR', 'wheelRadius', 'wheelRadiusR'];
function cleanDims(d) {
  const out = { useForPhysics: d.useForPhysics === true };
  for (const k of DIMS) if (typeof d[k] === 'number' && d[k] >= 0.2 && d[k] <= 6) out[k] = d[k];
  return out;
}

function cleanSettings(cur, s) {
  const out = { ...cur };
  for (const [k, [, allowed]] of Object.entries(SETTINGS)) {
    const v = s?.[k];
    if (v === undefined) continue;
    const ok = typeof allowed[0] === 'number' && typeof v === 'number' ? v >= allowed[0] && v <= allowed[1] : allowed.includes(v);
    if (ok) out[k] = k === 'grid' || k === 'gridSize' ? Math.round(v) : v;
  }
  return out;
}
// (untrusted JSON: only a string is converted, as an object such as { toString: 1 } throws when it is)
const cleanCar = (c) => (typeof c === 'string' ? c.slice(0, 40) : null);
// A name as every lobby and timing tower shows it: letters, their marks and digits of any script and a few plain
// signs, 18 characters at most. Nothing that steers the text around it gets through, a mark needs a letter to sit on
// (none leads the name), and no letter carries a pile of them.
function cleanName(n) {
  if (typeof n !== 'string') return 'Driver';
  const s = n.normalize('NFC').replace(/[^\p{L}\p{N}\p{Mn}\p{Mc} ._'-]/gu, '').replace(/^[\p{M} ]+/u, '').replace(/(\p{M}{4})\p{M}+/gu, '$1');
  return Array.from(s).slice(0, 18).join('').trim() || 'Driver';
}

class Room {
  // name: the host machine's, for the lobby · defaults: settings to start the lobby with (a server's --grid-size, say)
  // build: the game's version; a player whose copy says another is turned away (tools and tests send none)
  // served(): the version of the game file the server hands out, which a rebuild can make newer than the running one
  constructor({ log = console.log, defaults = {}, name = '', build, served } = {}) {
    this.build = build; this.served = served;
    this.log = log;
    this.name = String(name).slice(0, 40);
    this.players = [];           // in joining order (the host player: see `host`)
    this.nextId = 1;
    this.settings = cleanSettings(DEFAULTS, defaults);
    this.state = 'lobby';        // 'lobby' | 'loading' | 'racing'
    this.race = null;
  }

  // the host player: the first person playing on the host machine itself, if any
  get host() { return this.players.find((p) => p.greeted && p.local && !p.bot) || null; }

  // who may choose the settings and start: the host player; with none, any person in; with no person, the bots
  _controls(p) {
    const h = this.host;
    if (h) return p === h;
    return this.players.some((q) => q.greeted && !q.bot) ? !p.bot : true;
  }

  // socket: { send(bytes), close(), buffered } · local: the connection comes from the host machine itself
  join(socket, { local = false } = {}) {
    // driving: told the car is theirs · quiet: race seconds since their last state of it · stamp: that state's own ·
    // reach: metres the car may still move (see _plausible) · putBackAt: race time of its last jump back onto the track
    const p = { id: this.nextId++, socket, local, name: 'Driver', car: null, slot: -1, loaded: false, away: false, greeted: false, driving: false, quiet: 0, stamp: -Infinity, reach: REACH_M, putBackAt: -Infinity };
    this.players.push(p);
    return p;
  }

  leave(p) {
    const i = this.players.indexOf(p);
    if (i < 0) return;
    this.players.splice(i, 1);
    if (p.greeted) this.log(`${p.name} left`);
    const car = this._carOf(p);
    if (car?.remote) this.race.takeOver(car);
    if (!this.players.length || (this.state !== 'lobby' && !this.players.some((q) => q.slot >= 0))) this._end();
    else if (this.state === 'loading') this._maybeBegin();
    this._lobby();
  }

  message(p, m) {
    if (!m || typeof m.type !== 'string') return;
    if (!p.greeted && m.type !== 'hello') return;
    const host = this._controls(p);
    switch (m.type) {
      case 'hello':
        const other = m.protocol !== PROTOCOL || (this.build && m.build && m.build !== this.build);
        if (other) {
          // (only typeof-checked values go into the text: the message is untrusted)
          const theirs = typeof m.build === 'string' && m.build ? m.build.slice(0, 40) : 'protocol ' + (Number.isFinite(m.protocol) ? m.protocol : '?');
          const stale = typeof m.build === 'string' && !!m.build && m.build === this.served?.();
          this.log(`turned away a copy of another version (${theirs}; this server: ${this.build || 'protocol ' + PROTOCOL})${stale ? ': the server is older than the game file it serves, restart it' : ''}`);
          this._send(p, { type: 'error', code: 'version', text: stale
            ? 'The race server is older than the game file it serves (the game was rebuilt or updated since it started): the host needs to restart the server.'
            : 'Your copy of the game is a different version from the host’s. Everyone needs the same Alpenglow.html: get the host’s copy.' });
          p.socket.close();
          return;
        }
        if (this.players.filter((q) => q.greeted).length >= CARS) {
          this._send(p, { type: 'error', code: 'full', text: 'The room is full.' });
          p.socket.close();
          return;
        }
        p.greeted = true; p.name = cleanName(m.name); p.car = cleanCar(m.car); p.bot = m.bot === true;
        this._send(p, { type: 'welcome', id: p.id });
        this.log(`${p.name} joined`);
        this._lobby();
        return;
      case 'ping': this._send(p, { type: 'pong', t: m.t, ts: performance.now() }); return;
      case 'profile':                // (in any state: it takes effect at the next start)
        if (typeof m.name === 'string') p.name = cleanName(m.name);
        if (typeof m.car === 'string') p.car = cleanCar(m.car);
        this._lobby(); return;
      case 'settings': if (host && this.state === 'lobby') { this.settings = cleanSettings(this.settings, m.settings); this._lobby(); } return;
      case 'start': if (host && this.state === 'lobby') this._start(); return;
      case 'loaded': if (this.state !== 'lobby' && p.slot >= 0 && !p.loaded) this._loaded(p, m.race); return;
      case 'away': this._away(p, !!m.away); return;
      case 'skip': if (host && this.race?.phase === 'formation') this.race.skipFormation(); return;
    }
  }

  // binary CAR: the state of the car p drives, for race time t. One that cannot be the car's next state is dropped
  // (and a driver whose states are all dropped is a silent one: see _advance).
  carState(p, t, rec) {
    const car = this._carOf(p), race = this.race;
    if (!car?.remote || !Number.isFinite(t) || !rec) return;
    // (stamped no further ahead of this race's clock than a little, and not from before the state the car has)
    t = Math.min(t, race.time + 0.5);
    if (t < p.stamp || !this._plausible(p, car, MAX_SPEED * (t - p.stamp), rec)) return;
    p.stamp = t; p.quiet = 0;
    // (timed no earlier than its last state, nor than a sane link's delay ago: an older moment would bring its laps forward)
    t = Math.max(t, car._tNow, race.time - STAMP_AGE_S);
    writeCar(car, rec);
    // the state as its driver sent it, for the snapshots: with its own stamp, so the others place it at its moment
    this.raw[car.index] = { rec, t };
    // and on to the others at once, not at the next snapshot (up to a snapshot interval sooner). The race state is for
    // the last tick less the step not yet taken, as in _snapshot: the moment now would stamp the state late.
    const clock = this.last - race.acc * 1000, msg = encodeSnapshot(clock, race, [{ slot: car.index, age: (race.time - t) * 1000, rec }], true);
    for (const q of this.players) if (q !== p && q.loaded && q.socket.buffered <= 1 << 16) q.socket.send(msg);
    race.remoteMoved(car, t);
    // with contact on, the AI meets the car where it is by now: its state is the link's latency old
    if (!race.ghostHumans) { const k = Math.min(Math.max(race.time - t, 0), 0.2); for (let i = 0; i < 3; i++) car.pos[i] += car.vel[i] * k; }
  }

  // Whether a driver's state can be their car's next one: every value one the simulation can hold (validRecord), the
  // lap position the one the position gives, and the car no faster than a car is. span is how far a car at that speed
  // gets in the time since the last state, by their stamps: the distance between the two counts against it, with
  // REACH_M to spare (p.reach: what is left of that). A car put back on the track (its respawn count moved) may jump
  // further, though not on round the lap.
  _plausible(p, car, span, rec) {
    if (!validRecord(rec, car)) return false;
    const race = this.race, tr = race.track, s = rec[S], x = rec[POS], y = rec[POS + 1], z = rec[POS + 2];
    if (!(s >= 0 && s <= tr.length) || Math.hypot(rec[VEL], rec[VEL + 1], rec[VEL + 2]) > MAX_SPEED) return false;
    // (where two stretches of track pass each other the driver's machine may hold to the other one: as good, if the
    // car is as near it)
    tr.vehiclePosition(x, z, car.trackHint, LOC);
    if (Math.abs(tr.deltaS(LOC.s, s)) > S_MATCH_M) {
      const near = Math.abs(LOC.d);
      tr.vehiclePosition(x, z, Math.floor(s / tr.ds) % tr.n, LOC);
      if (Math.abs(tr.deltaS(LOC.s, s)) > S_MATCH_M || Math.abs(LOC.d) > near + 1) return false;
    }
    // (from the last state as its driver sent it: with contact on, the car itself has been moved on from there)
    const from = this.raw[car.index]?.rec, reach = Math.min(p.reach + span, REACH_M);
    const far = from ? Math.hypot(x - from[POS], y - from[POS + 1], z - from[POS + 2]) : Math.hypot(x - car.pos[0], y - car.pos[1], z - car.pos[2]);
    if (far <= reach) p.reach = reach - far;
    else {
      const left = car.outside ? car._outS : car.s;
      if (rec[RESPAWNS] === (car.respawns || 0) || race.time - p.putBackAt < PUT_BACK_S || tr.deltaS(left, s) > span + PUT_BACK_M) return false;
      p.putBackAt = race.time;
    }
    car.trackHint = LOC.i;
    return true;
  }

  // ---------------------------------------------------------------------------------- lobby
  _send(p, msg) { p.socket.send(encodeJSON(msg)); }
  _broadcast(msg) { const b = encodeJSON(msg); for (const p of this.players) if (p.greeted) p.socket.send(b); }
  // to the players in the race (timing and events: the others have no race to apply them to)
  _racers(msg) { const b = encodeJSON(msg); for (const p of this.players) if (p.loaded) p.socket.send(b); }
  _lobby() {
    this._broadcast({
      type: 'lobby', state: this.state, settings: this.settings, host: this.host?.id ?? 0, server: this.name, join: this.joinAt || [],
      players: this.players.filter((p) => p.greeted).map((p) => ({ id: p.id, name: p.name, car: p.car, slot: p.slot, racing: p.slot >= 0, bot: !!p.bot, control: this._controls(p) })),
    });
  }

  _start() {
    const players = this.players.filter((p) => p.greeted);
    // humans take the host's grid position and the places in front of it, in joining order (wrapping round the grid)
    const n = Math.min(CARS, Math.max(this.settings.gridSize, players.length, 1)), first = Math.min(this.settings.grid, n) - 1;
    players.forEach((p, k) => { p.slot = (first - k + n * 2) % n; p.loaded = false; p.away = false; p.driving = false; });
    this.config = {
      seed: (Math.random() * 2 ** 31) | 0, settings: this.settings, cars: n,
      humans: players.map((p) => ({ id: p.id, name: p.name, car: p.car, slot: p.slot })),
    };
    this.raceOpts = null;
    this.state = 'loading';
    this.log(`race: ${this.settings.circuit}, ${players.length} driver(s), ${n} cars`);
    const def = circuitById(this.settings.circuit);
    this.trackP = prepareCircuit(def).then(() => getTrack(def.id));
    this.trackP.catch(() => {});
    this.loadTimer = setTimeout(() => this._begin(), LOAD_TIMEOUT_MS);
    this._broadcast({ type: 'race', config: this.config });
    this._lobby();
  }

  _loaded(p, opts) {
    p.loaded = true;
    const clean = cleanRaceOpts(opts, this.config?.cars ?? 0);
    if (clean && (!this.raceOpts || p === this.host)) this.raceOpts = clean;
    if (this.state === 'racing') { this._send(p, { type: 'go' }); this._handTo(p); }    // a late loader joins the race
    else this._maybeBegin();
  }

  _maybeBegin() {
    const racers = this.players.filter((p) => p.slot >= 0);
    if (racers.length && racers.every((p) => p.loaded)) this._begin();
  }

  async _begin() {
    if (this.state !== 'loading') return;
    clearTimeout(this.loadTimer);
    if (!this.raceOpts) { this._abort('No driver finished loading the circuit.'); return; }
    let track;
    try { track = await this.trackP; } catch (e) { this._abort('The circuit could not be built: ' + e.message); return; }
    if (this.state !== 'loading') return;
    try {
      this.race = new Race({
        ...this.raceOpts, track, carCount: this.config.cars, playerSlot: -1, role: 'host', seed: this.config.seed,
        humanSlots: this.config.humans.map((h) => h.slot), ghostHumans: this.settings.contact !== 'full',
      });
      this.race.prepare();        // (weather that moves: the field's wet plans, before the clock starts)
    } catch (e) { this._abort('The race could not be started: ' + e.message); return; }
    this.state = 'racing';
    this.rec = makeRecord();
    this.recs = this.race.cars.map(() => makeRecord());
    this.raw = this.race.cars.map(() => null);                    // each human car's latest state from its driver: { rec, t }
    this.ages = new Float64Array(this.race.cars.length);
    this.pending = [];                                  // events since the last snapshot
    this.finishedAt = 0;
    const now = performance.now();
    this.last = now; this.nextSnap = now; this.nextTiming = now;
    this.timer = setInterval(() => this._tick(), TICK_MS);
    for (const p of this.players) if (p.loaded) this._send(p, { type: 'go' });
    this._lobby();
  }

  _abort(text) { this._broadcast({ type: 'error', text }); this._end(); }

  _end() {
    clearInterval(this.timer); clearTimeout(this.loadTimer);
    this.timer = null; this.race = null; this.state = 'lobby';
    for (const p of this.players) { p.slot = -1; p.loaded = false; p.driving = false; }
    this._broadcast({ type: 'end' });
    this._lobby();
  }

  // ---------------------------------------------------------------------------------- the race
  _carOf(p) { return this.race && p.slot >= 0 ? this.race.cars[p.slot] : null; }
  _ownerOf(slot) { return this.players.find((p) => p.slot === slot) || null; }

  // The driver takes their car (at the green, back from away, or back from the room's AI when they ask). The state is
  // the car's now, for them to run on.
  _handTo(p) {
    const car = this._carOf(p), race = this.race;
    if (!car || p.away || !p.loaded || car.finished || race.phase !== 'racing') return;
    race.setRemote(car);
    this.raw[car.index] = null;
    p.driving = true; p.quiet = 0; p.stamp = p.putBackAt = -Infinity; p.reach = REACH_M;
    this._send(p, { type: 'handover', slot: p.slot, to: 'you', t: race.time, rec: Array.from(readCar(car, this.rec)) });
  }

  // The room's AI takes the car from its driver, who is told.
  _take(p, car) {
    this.race.takeOver(car);
    p.driving = false;
    this._send(p, { type: 'handover', slot: p.slot, to: 'host' });
  }

  _away(p, away) {
    p.away = away;
    const car = this._carOf(p);
    if (!car) return;
    if (away && car.remote) this._take(p, car);
    else if (!away && !car.remote) this._handTo(p);
  }

  // (an error in a race ends that race, its players told why: the server and its lobby stay up)
  _tick() {
    try { this._advance(); } catch (e) {
      this.log('the race stopped on an error: ' + (e?.stack || e));
      this._abort('The race was stopped by an error on the server' + (e?.message ? ` (${e.message}).` : '.'));
    }
  }

  _advance() {
    const race = this.race, now = performance.now(), dt = (now - this.last) / 1000;
    race.step(dt, null);
    this.last = now;
    let urgent = false;
    const home = [];                                    // human cars that finished this tick
    for (const e of race.events) {
      this.pending.push(e);
      if (e.type === 'green') {
        urgent = true;
        for (const car of race.humans) {
          const p = this._ownerOf(car.index);
          if (p?.loaded && !p.away) this._handTo(p); else race.takeOver(car);
        }
      } else if (e.type === 'phase') {
        urgent = true;
      } else if (e.type === 'finish' && race.cars[e.car].isPlayer) {
        home.push(e.car);
      }
    }
    race.clearEvents();
    // A driver who has their car and sends no state of it (a page that stopped, a link that hangs, states that cannot
    // be the car's): the AI takes it back. Race time counts, a step at most a tick, so a stall here is no silence there.
    for (const p of this.players) {
      const car = this._carOf(p);
      if (car?.remote && (p.quiet += Math.min(dt, 0.1)) > SILENT_S) this._take(p, car);
    }
    if (urgent || now >= this.nextSnap) { this.nextSnap = now + SNAPSHOT_MS; this._snapshot(now); }
    // the timing goes first when a driver is home: their machine learns they finished before the handover
    if (home.length || now >= this.nextTiming) { this.nextTiming = now + TIMING_MS; this._racers(timingOf(race)); }
    for (const slot of home) { const p = this._ownerOf(slot); if (p) { p.driving = false; this._send(p, { type: 'handover', slot, to: 'host' }); } }
    // a car the race took from its driver (out of the circuit for longer than their machine had to put it back): they are told
    for (const p of this.players) if (p.driving && !this._carOf(p)?.remote) { p.driving = false; this._send(p, { type: 'handover', slot: p.slot, to: 'host' }); }
    // over: every car classified, or the humans home a while (each long enough for the results), or nobody left racing
    if (race.phase === 'finished' && !this.finishedAt) this.finishedAt = now;      // (race.complete sets 'finished' too)
    const linger = race.complete ? COMPLETE_LINGER_MS : FINISHED_LINGER_MS;
    if ((this.finishedAt && now - this.finishedAt > linger) || !this.players.some((p) => p.slot >= 0)) this._end();
  }

  _snapshot(now) {
    const race = this.race;
    if (this.pending.length) { this._racers({ type: 'events', events: this.pending }); this.pending = []; }
    // every state with its own moment: the race state is for now less the step not yet taken (race.acc); a human
    // car's is its driver's, stamped on their machine (the server never re-stamps it, which would make it judder)
    const clock = now - race.acc * 1000, ages = this.ages;
    race.cars.forEach((c, i) => {
      const raw = c.remote && this.raw[i];
      if (raw) { this.recs[i].set(raw.rec); ages[i] = (race.time - raw.t) * 1000; } else { readCar(c, this.recs[i]); ages[i] = 0; }
    });
    // cars far from a driver's own go at a sixth of the rate (they are predicted across the longer gaps)
    const all = (this.snapCount = (this.snapCount || 0) + 1) % 6 === 0, track = race.track;
    for (const p of this.players) {
      // a link (or a machine) that falls behind skips snapshots rather than queue up stale ones: 64 KB is ~half a second
      if (!p.loaded || p.socket.buffered > 1 << 16) continue;
      const mine = this._carOf(p), cars = [];
      race.cars.forEach((c, slot) => {
        if (c === mine && c.remote) return;
        if (all || !mine || Math.abs(track.deltaS(mine.s, c.s)) < FAR_M) cars.push({ slot, age: ages[slot], rec: this.recs[slot] });
      });
      p.socket.send(encodeSnapshot(clock, race, cars));
    }
  }
}

export { Room };
