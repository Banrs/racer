// A connection to the race server, and the 'client' side of a network race: it keeps a Race in the 'client' role
// (src/sim/race.js) in step with the host. Shared by the browser game and the bot drivers (tools/bots.mjs).
//
//   const net = new NetClient(url, { name, car }, handlers)
//     handlers: { lobby(l), race(config), go(), end(), error(text), handover('you' | 'host') }
//   net.profile({ name, car }) · net.settings(s) · net.start() · net.skip()     (lobby; settings / start / skip: host only)
//   net.loaded(raceOptions)       after building the race the 'race' message describes
//   net.follow(race)              then once per frame, before stepping it: net.update(dt)
//   net.away(bool) · net.close() · net.stats
//
// Every car this machine does not drive is drawn a little behind the server's clock (the age of snapshots on arrival,
// plus one snapshot interval and the jitter), blended between the snapshots around that moment. The car it drives is simulated here from the host's handover on, and its state goes back to
// the server 60 times a second, stamped with the race time.
import { PROTOCOL, KIND, encodeJSON, encodeCarMsg, decode, applyTiming } from './protocol.js';
import { makeRecord, readCar, writeCar } from './carstate.js';
import { Clock } from './clock.js';
import { StateBuffer } from './interp.js';

const SEND_HZ = 60, PING_MS = 1000, SNAPSHOT_MS = 1000 / 30;

class NetClient {
  constructor(url, profile, handlers = {}, connect = (u) => new WebSocket(u)) {
    this.handlers = handlers;
    this.clock = new Clock();
    this.id = 0; this.lobbyState = null;
    this.race = null; this.buffers = null; this.snap = null; this.lag = undefined;
    this.delay = 2 * SNAPSHOT_MS;                       // ms behind the server clock that remote cars are drawn
    this.rec = makeRecord(); this.sendAcc = 0; this.pingAt = this.clock.now();
    this.stats = { rtt: 0, jitter: 0, delay: 0, snapshotsPerSecond: 0, inKBps: 0, outKBps: 0, extrapolatedMs: 0 };
    this._count = { snaps: 0, inBytes: 0, outBytes: 0, t: this.clock.now() };
    const ws = this.ws = connect(url);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => { this.send({ type: 'hello', protocol: PROTOCOL, ...profile }); for (let i = 0; i < 4; i++) setTimeout(() => this._ping(), i * 150); };
    ws.onmessage = (e) => this._receive(e.data);
    ws.onclose = () => { this.closed = true; this.handlers.error?.('The connection to the race server closed.'); };
  }

  send(msg) { this._out(encodeJSON(msg)); }
  _out(bytes) { if (this.ws.readyState === 1) { this.ws.send(bytes); this._count.outBytes += bytes.length; } }
  _ping() { this.send({ type: 'ping', t: this.clock.now() }); }

  profile(p) { this.send({ type: 'profile', ...p }); }
  settings(s) { this.send({ type: 'settings', settings: s }); }
  start() { this.send({ type: 'start' }); }
  skip() { this.send({ type: 'skip' }); }
  away(away) { this.send({ type: 'away', away }); }
  loaded(raceOptions) { this.send({ type: 'loaded', race: raceOptions }); }
  close() { this.handlers = {}; this.ws.close(); }

  get isHost() { return !!this.lobbyState && this.lobbyState.host === this.id; }

  follow(race) {
    this.race = race;
    this.buffers = race.cars.map(() => new StateBuffer());
    this.snap = null;
  }

  _receive(data) {
    const bytes = new Uint8Array(data);
    this._count.inBytes += bytes.length;
    const m = decode(bytes);
    if (!m) return;
    if (m.kind === KIND.SNAPSHOT) { this._snapshot(m); return; }
    if (m.kind !== KIND.JSON) return;
    const msg = m.msg, h = this.handlers;
    switch (msg.type) {
      case 'welcome': this.id = msg.id; break;
      case 'pong': this.clock.sample(msg.t, msg.ts); break;
      case 'lobby': this.lobbyState = msg; h.lobby?.(msg); break;
      case 'race': this.race = null; h.race?.(msg.config); break;
      case 'go': h.go?.(); break;
      case 'end': this.race = null; h.end?.(); break;
      case 'error': h.error?.(msg.text); break;
      case 'timing': if (this.race) applyTiming(this.race, msg); break;
      case 'events': if (this.race) this._events(msg.events); break;
      case 'handover': if (this.race) this._handover(msg); break;
    }
  }

  _snapshot(s) {
    if (!this.race) return;
    this._count.snaps++;
    this.snap = s;
    // how old snapshots are on arrival (one-way latency plus queueing), smoothed: drawing waits for it
    const lag = this.clock.serverNow() - s.clock;
    this.lag = this.lag === undefined ? lag : this.lag + (lag - this.lag) * 0.05;
    for (const c of s.cars) this.buffers[c.slot]?.push(s.clock, c.rec);
  }

  // The host's events, less the physical ones of the car this machine drives (it raises those itself).
  _events(events) {
    const pl = this.race.player, mine = pl && !pl.remote ? pl.index : -1;
    for (const e of events) if (!(e.type === 'collision' && (e.a === mine || e.b === mine))) this.race.events.push(e);
  }

  _handover(msg) {
    const race = this.race, car = race.cars[msg.slot];
    if (!car || car !== race.player) return;
    if (msg.to === 'host') { race.setRemote(car); this.buffers[car.index].clear(); this.handlers.handover?.(msg.to); return; }
    // The host's state is msg.t old by now: the car's own AI drives it on to the present, then the driver has it.
    writeCar(car, Float64Array.from(msg.rec));
    car.savePrev();
    car.ai.mode = 'race';
    race.phase = 'racing'; race.time = msg.t;
    race.takeOver(car);
    for (let left = Math.min(this.raceTimeNow() - msg.t, 0.5); left > 1e-4; left -= 0.1) race.step(Math.min(left, 0.1), null);
    race.giveControl(car);
    this.handlers.handover?.(msg.to);
  }

  // The host's race clock now, from the latest snapshot (it stands still before the green).
  raceTimeNow() {
    const s = this.snap;
    if (!s) return this.race?.time ?? 0;
    const running = s.phase === 'racing' || s.phase === 'finished';
    return s.time + (running ? (this.clock.serverNow() - s.clock) / 1000 : 0);
  }

  update(dt) {
    // (pings and the read-out go by the wall clock: the game's dt is capped, so a slow machine would skew them)
    const now = this.clock.now();
    if (now - this.pingAt >= PING_MS) { this.pingAt = now; this._ping(); }
    this._updateStats(now);
    const race = this.race, s = this.snap;
    if (!race || !s) return;
    // race state: the host's, run on to the present
    const since = Math.max(0, this.clock.serverNow() - s.clock) / 1000;
    race.time = this.raceTimeNow();
    race.startLights = s.startLights;
    race.timeToGreen = Math.max(0, s.timeToGreen - since);
    const pl = race.player;
    race.phase = pl && pl.finished ? 'finished' : s.phase;
    // remote cars: drawn a little in the past; with contact on, the step first meets them where they are now
    this.delay += (Math.max(0, this.lag) + 1.2 * SNAPSHOT_MS + 2 * this.clock.jitter - this.delay) * Math.min(1, dt * 2);
    const contact = !race.ghostHumans && pl && !pl.remote;
    this._place(contact ? this.clock.serverNow() : this.clock.serverNow() - this.delay, contact ? 0 : dt);
    this._drawDt = contact ? dt : 0;
    this.stats.extrapolatedMs = Math.max(0, this.clock.serverNow() - this.delay - s.clock);
    // the car this machine drives
    if (pl && !pl.remote) {
      this.sendAcc += dt;
      if (this.sendAcc >= 1 / SEND_HZ) { this.sendAcc %= 1 / SEND_HZ; this._out(encodeCarMsg(race.time, readCar(pl, this.rec))); }
    }
  }

  // After the race step (Game.afterStep): the remote cars back where they are drawn, when the step met them elsewhere.
  afterStep() {
    if (!this._drawDt) return;
    this._place(this.clock.serverNow() - this.delay, this._drawDt);
    this._drawDt = 0;
  }

  // every remote car at server time t (ms); dt: seconds of wheel spin to add
  _place(t, dt) {
    for (const car of this.race.cars) {
      if (!car.remote || !this.buffers[car.index].sample(t, this.rec)) continue;
      writeCar(car, this.rec, dt);
      car.savePrev();
    }
  }

  _updateStats(now) {
    const c = this._count, st = this.stats, s = (now - c.t) / 1000;
    if (s < 1) return;
    st.snapshotsPerSecond = Math.round(c.snaps / s);
    st.inKBps = +(c.inBytes / s / 1024).toFixed(1); st.outKBps = +(c.outBytes / s / 1024).toFixed(1);
    st.rtt = +this.clock.rtt.toFixed(1); st.jitter = +this.clock.jitter.toFixed(1); st.delay = Math.round(this.delay);
    c.snaps = c.inBytes = c.outBytes = 0; c.t = now;
  }
}

export { NetClient };
