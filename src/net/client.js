// Browser or bot side of a network race. Local control begins at handover.
// follow(race) installs a client Race. Call update(dt) before its step and
// afterStep() afterwards. Older snapshots never rewind a remote car.
import { PROTOCOL, KIND, encodeJSON, encodeCarMsg, decode, applyTiming } from './protocol.js';
import { POS, Q0, VEL, ANG, S, RESPAWNS, makeRecord, readCar, writeCar } from './carstate.js';

const CLOCK_KEEP = 16;
const PREDICT = 250, MAX_ACCEL = 60;                          // ms; m/s² (a racing car brakes at ~5 g)
const ZERO = [0, 0, 0, 0];
const SEND_HZ = 120, PING_MS = 1000, SMOOTH = 0.08, SNAP_M = 4;
const SILENT_S = 5;                                           // s of frames without a word from the server mid-race: the link is gone

// Server clock as seen from a browser, from ping/pong pairs (NTP-style minimum-RTT sample).
class Clock {
  constructor(now = () => performance.now()) {
    this.now = now; this.samples = []; this.offset = 0; this.rtt = 0; this.jitter = 0;
  }
  sample(sent, server, received = this.now()) {
    const rtt = Math.max(0, received - sent);
    this.samples.push({ rtt, offset: server - (sent + received) / 2 });
    if (this.samples.length > CLOCK_KEEP) this.samples.shift();
    let best = this.samples[0];
    for (const s of this.samples) if (s.rtt < best.rtt) best = s;
    this.offset = best.offset; this.rtt = best.rtt;
    this.jitter = this.samples.reduce((a, s) => a + s.rtt - best.rtt, 0) / this.samples.length;
  }
  serverNow() { return this.now() + this.offset; }
}

// Coasting for both packet prediction and visual correction. Rates are in
// the car's own axes, so the incremental rotation multiplies on the right.
function advance(r, dt, a = ZERO) {
  if (dt <= 0) return;
  for (let i = 0; i < 3; ++i) {
    const dv = a[i] * dt;
    r[POS + i] += (r[VEL + i] + 0.5 * dv) * dt;
    r[VEL + i] += dv;
  }
  const vx = r[ANG], vy = r[ANG + 1] + a[3] * dt * 0.5, vz = r[ANG + 2], rate = Math.hypot(vx, vy, vz);
  r[ANG + 1] += a[3] * dt;
  if (!rate) return;
  const s = Math.sin(rate * dt / 2) / rate;
  const bx = vx * s, by = vy * s, bz = vz * s, bw = Math.cos(rate * dt / 2);
  const x = r[Q0], y = r[Q0 + 1], z = r[Q0 + 2], w = r[Q0 + 3];
  r[Q0] = w * bx + x * bw + y * bz - z * by;
  r[Q0 + 1] = w * by + y * bw + z * bx - x * bz;
  r[Q0 + 2] = w * bz + z * bw + x * by - y * bx;
  r[Q0 + 3] = w * bw - x * bx - y * by - z * bz;
}

class StateBuffer {
  constructor() {
    this.rec = makeRecord(); this.drawn = makeRecord();
    this.acc = [0, 0, 0, 0];
    this.clear();
  }
  clear() { this.t = this.last = -Infinity; }
  push(t, rec) {
    if (t <= this.t) return;
    const span = (t - this.t) / 1000, a = this.acc;
    const valid = span > 0.004 && span < 0.15 && rec[RESPAWNS] === this.rec[RESPAWNS];
    for (let i = 0; i < 3; i++) a[i] = valid ? (rec[VEL + i] - this.rec[VEL + i]) / span : 0;
    const mag = Math.hypot(a[0], a[1], a[2]);
    if (mag > MAX_ACCEL) for (let i = 0; i < 3; i++) a[i] *= MAX_ACCEL / mag;
    // A turn develops over several packets. Kerb impacts are impulsive,
    // so avoid prolonging the pitch and roll accelerations.
    const yaw = valid ? (rec[ANG + 1] - this.rec[ANG + 1]) / span : 0;
    a[3] = valid && Math.abs(yaw) < 4 ? a[3] + (yaw - a[3]) * (1 - Math.exp(-span / 0.04)) : 0;
    this.t = t;
    this.rec.set(rec);
  }
  sample(t, out) {
    if (this.t === -Infinity) return false;
    const dt = Math.max(0, Math.min(t - this.t, PREDICT)) / 1000;
    out.set(this.rec);
    advance(out, dt, this.acc);
    out[S] += Math.hypot(out[POS] - this.rec[POS], out[POS + 2] - this.rec[POS + 2]);
    return true;
  }
  // Compare both poses at the same instant. Decay only the correction,
  // preserving forward motion and taking the shorter arc between quaternions.
  smooth(t, dt, fade, rec) {
    const old = this.drawn;
    let cut = this.last > -Infinity && rec[RESPAWNS] !== old[RESPAWNS];
    if (!cut && this.last > -Infinity) {
      // Trapezoidal integration between observed linear and angular rates.
      for (let i = VEL; i < ANG + 3; i++) old[i] = (old[i] + rec[i]) * 0.5;
      advance(old, (Math.min(t, this.limit) - this.last) / 1000);
      let jump = 0, dot = 0;
      for (let i = 0; i < 3; i++) jump += (old[POS + i] - rec[POS + i]) ** 2;
      for (let i = Q0; i < Q0 + 4; i++) dot += old[i] * rec[i];
      cut = jump > SNAP_M * SNAP_M || Math.abs(dot) < 0.7;
      if (!cut) {
        for (let i = POS; i < POS + 3; i++) rec[i] += (old[i] - rec[i]) * fade;
        // A local packet needs almost no smoothing. Keep the time
        // constant below 32 ms even on a distant spectator camera.
        const turn = Math.exp(-dt / Math.max(0.001, Math.min(0.032, (t - this.t) * 0.0004)));
        for (let i = Q0; i < Q0 + 4; i++) rec[i] += ((dot < 0 ? -old[i] : old[i]) - rec[i]) * turn;
      }
    }
    this.last = Math.max(t, this.t); this.limit = this.t + PREDICT;
    old.set(rec);
    return cut;
  }
}

class NetClient {
  constructor(url, profile, handlers = {}, connect = (u) => new WebSocket(u)) {
    this.handlers = handlers;
    this.clock = new Clock();
    this.id = 0; this.lobbyState = null;
    this.race = null; this.buffers = null; this.snap = null;
    this.rec = makeRecord(); this.sendAcc = 0; this.pingAt = this.clock.now(); this.silent = 0;
    this.isAway = false; this.reclaim = false;          // told the server the driver is away · to ask for the car again
    this._timers = [];
    // extrapolatedMs: how far the newest states are behind the present (how far they are predicted)
    this.stats = { rtt: 0, jitter: 0, inKBps: 0, outKBps: 0, extrapolatedMs: 0 };
    this._count = { inBytes: 0, outBytes: 0, t: this.clock.now() };
    const ws = this.ws = connect(url);
    ws.binaryType = 'arraybuffer';
    // (__BUILD: the page's version, written by tools/build.mjs; Node tools have none)
    // eslint-disable-next-line no-undef
    ws.onopen = () => { this.send({ type: 'hello', protocol: PROTOCOL, build: typeof __BUILD === 'string' ? __BUILD : undefined, ...profile }); for (let i = 0; i < 4; i++) this._timers.push(setTimeout(() => this._ping(), i * 150)); };
    ws.onmessage = (e) => this._receive(e.data);
    // (a server that turns this player away says why first: that reason outlasts the close)
    ws.onclose = () => this._lost(this.refused || 'The connection to the race server closed.');
  }

  send(msg) { this._out(encodeJSON(msg)); }
  _out(bytes) { if (this.ws.readyState === 1) { this.ws.send(bytes); this._count.outBytes += bytes.length; } }
  _ping() { this.send({ type: 'ping', t: this.clock.now() }); }
  _lost(text) { if (this.closed) return; this.closed = true; this.handlers.error?.(text); }

  profile(p) { this.send({ type: 'profile', ...p }); }
  settings(s) { this.send({ type: 'settings', settings: s }); }
  start() { this.send({ type: 'start' }); }
  skip() { this.send({ type: 'skip' }); }
  away(away) { this.isAway = away; this.send({ type: 'away', away }); }
  loaded(raceOptions) { this.send({ type: 'loaded', race: raceOptions }); }
  close() { for (const t of this._timers) clearTimeout(t); this._timers.length = 0; this.handlers = {}; this.ws.close(); }

  // may choose the settings and start (the host player, or anyone while nobody plays on the host machine)
  get isHost() { return !!this.lobbyState?.players?.find((p) => p.id === this.id)?.control; }
  // plays on the host machine itself
  get isHostPlayer() { return !!this.lobbyState && this.lobbyState.host === this.id; }

  follow(race) {
    this.race = race;
    this.buffers = race.cars.map(() => new StateBuffer());
    this.srvDist = race.cars.map((c) => c.raceDist);     // each car's distance at the host's latest timing
    this.snap = null;
  }

  _receive(data) {
    const bytes = new Uint8Array(data);
    this._count.inBytes += bytes.length; this.silent = 0;
    const m = decode(bytes);
    if (!m) return;
    if (m.kind === KIND.SNAPSHOT) { this._snapshot(m); return; }
    if (m.kind !== KIND.JSON) return;
    const msg = m.msg, h = this.handlers;
    switch (msg.type) {
      case 'welcome': this.id = msg.id; break;
      case 'pong': this.clock.sample(msg.t, msg.ts); break;
      case 'lobby': this.lobbyState = msg; h.lobby?.(msg); break;
      case 'race': this.race = null; this.isAway = this.reclaim = false; h.race?.(msg.config); break;
      case 'go': h.go?.(); break;
      case 'end': this.race = null; h.end?.(); break;
      // (only a refusal is the reason a later close gives: other errors are of the moment)
      case 'error': if (msg.code) this.refused = msg.text; h.error?.(msg.text); break;
      case 'timing':
        if (!this.race) break;
        applyTiming(this.race, msg);
        this.race.cars.forEach((c, i) => { this.srvDist[i] = c.raceDist; });
        this._order();
        break;
      case 'events': if (this.race) this._events(msg.events); break;
      case 'handover': if (this.race) this._handover(msg); break;
    }
  }

  _snapshot(s) {
    if (!this.race) return;
    this.snap = s;
    // each car at its own moment (a human car's state is older than the race state: it came from its driver first)
    for (const c of s.cars) this.buffers[c.slot]?.push(s.clock - c.age, c.rec);
  }

  // The host's events, less the physical ones of the car this machine drives (it raises those itself).
  _events(events) {
    const pl = this.race.player, mine = pl && !pl.remote ? pl.index : -1;
    for (const e of events) if (!(e.type === 'collision' && (e.a === mine || e.b === mine))) this.race.events.push(e);
  }

  _handover(msg) {
    const race = this.race, car = race.cars[msg.slot];
    if (!car || car !== race.player) return;
    this.reclaim = msg.to === 'host' && !this.isAway && !car.finished;
    if (msg.to === 'host') {
      // (what was drawn before this machine drove the car says nothing of where it is now)
      race.setRemote(car); this.buffers[car.index].clear(); this.handlers.handover?.(msg.to); return;
    }
    // The host's state is msg.t old by now: the car's own AI drives it on to the present, then the driver has it.
    writeCar(car, Float64Array.from(msg.rec));
    car.savePrev();
    car.ai.mode = 'race';
    race.phase = 'racing'; race.time = msg.t;
    if (!(race.lemans && car.runner && car.runner.state !== 'away')) {
      race.takeOver(car);
      for (let left = Math.min(this.raceTimeNow() - msg.t, 0.5); left > 1e-4; left -= 0.1) race.step(Math.min(left, 0.1), null);
    }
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
    // mid-race the server talks at least five times a second: silence means a link that died without closing (frames
    // count, not the wall clock, so a stalled page does not count as silence)
    if ((this.silent += Math.min(dt, 0.1)) > SILENT_S && !this.closed) { this._lost('The race server stopped answering.'); this.ws.close(); return; }
    // (a frame is drawn, so the driver is here: 'not away' is how the car is asked for)
    if (this.reclaim) this.away(this.reclaim = false);
    // race state: the host's, run on to the present
    const since = Math.max(0, this.clock.serverNow() - s.clock) / 1000;
    race.time = this.raceTimeNow();
    const pl = race.player;
    const handedRacing = !!(pl && !pl.remote && (s.phase === 'formation' || s.phase === 'grid'));
    race.phase = pl && pl.finished ? 'finished' : handedRacing ? 'racing' : s.phase;
    race.startLights = race.phase === 'grid' ? s.startLights : 0;
    race.timeToGreen = race.phase === 'formation' || race.phase === 'grid' ? Math.max(0, s.timeToGreen - since) : 0;
    // the other cars where they are now (the step meets them there, for contact too)
    const at = this.clock.serverNow();
    this._place(at, dt);
    this._order();
    let reach = 0, k = 0;
    for (const car of race.cars) if (car.remote && this.buffers[car.index].t > -Infinity) { reach += Math.max(0, Math.min(PREDICT, at - this.buffers[car.index].t)); k++; }
    const st = this.stats;
    st.extrapolatedMs += ((k ? reach / k : 0) - st.extrapolatedMs) * Math.min(1, dt * 4);
    this.sendAcc += dt;
  }

  // After the race step (Game.afterStep): the car this machine drives goes to the server, stamped with the moment its
  // state is for (this frame's race time, less the part of a physics step the race has not taken yet).
  afterStep() {
    const race = this.race, pl = race?.player;
    if (!pl || pl.remote || this.sendAcc < 1 / SEND_HZ) return;
    this.sendAcc %= 1 / SEND_HZ;
    this._out(encodeCarMsg(race.time - race.acc, readCar(pl, this.rec)));
  }

  // every remote car at server time t (ms); dt: seconds of wheel spin to add
  _place(t, dt) {
    const L = this.race.track.length, fade = Math.exp(-dt / SMOOTH), rec = this.rec;
    for (const car of this.race.cars) {
      const buf = this.buffers[car.index];
      if (!car.remote || !buf.sample(t, rec)) continue;
      const cut = buf.smooth(t, dt, fade, rec) || rec[RESPAWNS] !== Math.min(car.respawns || 0, 255);
      rec[S] = ((rec[S] % L) + L) % L;
      writeCar(car, rec, dt);
      car.savePrev();
      if (cut) this.race.events.push({ type: 'respawn', car: car.index, limits: false });
    }
  }

  // The order and places from the cars as drawn: each car's distance is the host's latest, moved on by how far the car
  // has come along the track since (so a pass on screen is a pass in the tower, at once).
  _order() {
    const race = this.race;
    if (!race || !this.srvDist || race.phase === 'formation') return;
    const tr = race.track, L = tr.length;
    for (const car of race.cars) {
      const d = this.srvDist[car.index];
      car.raceDist = d + tr.deltaS(((d % L) + L) % L, car.s);
    }
    race._updateOrder();
  }

  _updateStats(now) {
    const c = this._count, st = this.stats, s = (now - c.t) / 1000;
    if (s < 1) return;
    st.inKBps = +(c.inBytes / s / 1024).toFixed(1); st.outKBps = +(c.outBytes / s / 1024).toFixed(1);
    st.rtt = +this.clock.rtt.toFixed(1); st.jitter = +this.clock.jitter.toFixed(1);
    c.inBytes = c.outBytes = 0; c.t = now;
  }
}

export { NetClient, Clock, StateBuffer };
