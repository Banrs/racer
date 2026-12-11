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
// Every car this machine does not drive is drawn where it is now, by the server's clock: from its newest state, which
// carries its own moment (a human car's is its driver's own stamp), carried on by its motion (interp.js). When a newer
// state corrects the prediction, the difference fades out over SMOOTH s instead of jumping. The car this machine
// drives is simulated here from the host's handover on; after each step its state goes to the server (up to SEND_HZ),
// stamped with the moment it is for. A car the server took back unasked (it had heard nothing of it for a while, or
// put it back on the track) is asked for again at the next frame. The order and places are worked out here every
// frame from the cars as drawn (lap counts from the host), so the tower agrees with what is on screen.
import { PROTOCOL, KIND, encodeJSON, encodeCarMsg, decode, applyTiming } from './protocol.js';
import { POS, Q0, VEL, ANG, S, RESPAWNS, makeRecord, readCar, writeCar, blendRecords } from './carstate.js';

const CLOCK_KEEP = 16;
const BUF_SIZE = 16, PREDICT = 250, MAX_ACCEL = 60;          // ms; m/s² (a racing car brakes at ~5 g)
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

// Ring buffer of recent remote-car states: blends inside the kept span, extrapolates up to PREDICT ms past newest.
class StateBuffer {
  constructor() {
    this.t = new Float64Array(BUF_SIZE);
    this.recs = Array.from({ length: BUF_SIZE }, makeRecord);
    this.n = 0; this.head = 0; this.version = 0;
  }
  get newest() { return this.n ? this.t[this.head] : -Infinity; }
  clear() { this.n = 0; this.version++; }
  push(t, rec) {
    if (this.n && t <= this.newest) return;
    this.head = (this.head + 1) % BUF_SIZE;
    this.t[this.head] = t; this.recs[this.head].set(rec);
    if (this.n < BUF_SIZE) this.n++;
    this.version++;
  }
  sample(t, out) {
    if (!this.n) return false;
    let i = this.head;
    if (t >= this.t[i]) { out.set(this.recs[i]); this._predict(out, Math.min(t - this.t[i], PREDICT) / 1000); return true; }
    for (let k = 1; k < this.n; k++) {
      const j = (this.head - k + BUF_SIZE) % BUF_SIZE;
      if (this.t[j] <= t) return !!blendRecords(out, this.recs[j], this.recs[i], (t - this.t[j]) / (this.t[i] - this.t[j]));
      i = j;
    }
    out.set(this.recs[i]);
    return true;
  }
  _predict(out, dt) {
    if (dt <= 0) return;
    let ax = 0, ay = 0, az = 0;
    if (this.n > 1) {
      const p = (this.head - 1 + BUF_SIZE) % BUF_SIZE, span = (this.t[this.head] - this.t[p]) / 1000, prev = this.recs[p];
      if (span > 0.004 && span < 0.15) {
        ax = (out[VEL] - prev[VEL]) / span; ay = (out[VEL + 1] - prev[VEL + 1]) / span; az = (out[VEL + 2] - prev[VEL + 2]) / span;
        const m = Math.hypot(ax, ay, az);
        if (m > MAX_ACCEL) { const k = MAX_ACCEL / m; ax *= k; ay *= k; az *= k; }
      }
    }
    const dt2 = 0.5 * dt * dt;
    out[POS] += out[VEL] * dt + ax * dt2; out[VEL] += ax * dt;
    out[POS + 1] += out[VEL + 1] * dt + ay * dt2; out[VEL + 1] += ay * dt;
    out[POS + 2] += out[VEL + 2] * dt + az * dt2; out[VEL + 2] += az * dt;
    out[S] += Math.hypot(out[VEL], out[VEL + 2]) * dt;
    const bx = out[ANG], by = out[ANG + 1], bz = out[ANG + 2], steps = Math.ceil(dt / 0.01), h = dt / steps * 0.5;
    let x = out[Q0], y = out[Q0 + 1], z = out[Q0 + 2], w = out[Q0 + 3];
    for (let s = 0; s < steps; s++) {
      const nx = x + h * (w * bx + y * bz - z * by), ny = y + h * (w * by + z * bx - x * bz);
      const nz = z + h * (w * bz + x * by - y * bx), nw = w - h * (x * bx + y * by + z * bz);
      const l = 1 / Math.hypot(nx, ny, nz, nw);
      x = nx * l; y = ny * l; z = nz * l; w = nw * l;
    }
    out[Q0] = x; out[Q0 + 1] = y; out[Q0 + 2] = z; out[Q0 + 3] = w;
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
    // extrapolatedMs: how far the newest states are behind the present (how far they are predicted) · relaysPerSecond:
    // the human car states passed on as they arrive, besides the regular snapshots
    this.stats = { rtt: 0, jitter: 0, snapshotsPerSecond: 0, relaysPerSecond: 0, inKBps: 0, outKBps: 0, extrapolatedMs: 0 };
    this._count = { snaps: 0, relays: 0, inBytes: 0, outBytes: 0, t: this.clock.now() };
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
    // per remote car: the correction still fading out, and what was drawn last
    this.smooth = race.cars.map(() => ({ off: [0, 0, 0], version: -1, pos: [0, 0, 0], vel: [0, 0, 0], t: 0, respawns: -1 }));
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
    if (s.relay) this._count.relays++; else this._count.snaps++;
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
    if (msg.to === 'host') { race.setRemote(car); this.buffers[car.index].clear(); this.handlers.handover?.(msg.to); return; }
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
    for (const car of race.cars) if (car.remote && this.buffers[car.index].n) { reach += at - this.buffers[car.index].newest; k++; }
    const st = this.stats;
    st.extrapolatedMs += ((k ? reach / k : 0) - st.extrapolatedMs) * Math.min(1, dt * 4);
    this.sendAcc += dt;
  }

  // After the race step (Game.afterStep): the car this machine drives goes to the server, stamped with the moment its
  // state is for (this frame's race time, less the part of a physics step the race has not taken yet).
  afterStep() {
    const race = this.race, pl = race?.player;
    if (!pl || pl.remote || this.sendAcc < 1 / SEND_HZ) return;
    this.sendAcc = 0;
    this._out(encodeCarMsg(race.time - race.acc, readCar(pl, this.rec)));
  }

  // every remote car at server time t (ms); dt: seconds of wheel spin to add
  _place(t, dt) {
    const L = this.race.track.length, fade = Math.exp(-dt / SMOOTH), rec = this.rec;
    for (const car of this.race.cars) {
      const buf = this.buffers[car.index];
      if (!car.remote || !buf.sample(t, rec)) continue;
      const sm = this.smooth[car.index], off = sm.off;
      if (rec[RESPAWNS] !== sm.respawns) off.fill(0);
      else if (sm.version >= 0 && buf.version !== sm.version) {
        // a newer state moved the prediction: go on from where the car was drawn and fade the difference out (a jump
        // of metres, a collision say, is drawn as it is)
        const h = (t - sm.t) / 1000;
        let jump = 0;
        for (let i = 0; i < 3; i++) { off[i] = sm.pos[i] + sm.vel[i] * h + off[i] - rec[POS + i]; jump += off[i] * off[i]; }
        if (jump > SNAP_M * SNAP_M) off.fill(0);
      }
      for (let i = 0; i < 3; i++) { off[i] *= fade; sm.pos[i] = rec[POS + i]; sm.vel[i] = rec[VEL + i]; rec[POS + i] += off[i]; }
      sm.version = buf.version; sm.t = t; sm.respawns = rec[RESPAWNS];
      rec[S] = ((rec[S] % L) + L) % L;
      writeCar(car, rec, dt);
      car.savePrev();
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
    st.snapshotsPerSecond = Math.round(c.snaps / s); st.relaysPerSecond = Math.round(c.relays / s);
    st.inKBps = +(c.inBytes / s / 1024).toFixed(1); st.outKBps = +(c.outBytes / s / 1024).toFixed(1);
    st.rtt = +this.clock.rtt.toFixed(1); st.jitter = +this.clock.jitter.toFixed(1);
    c.snaps = c.relays = c.inBytes = c.outBytes = 0; c.t = now;
  }
}

export { NetClient, Clock, StateBuffer };
