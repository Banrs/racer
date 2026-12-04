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
// stamped with the moment it is for. The order and places are worked out here every frame from the cars as drawn
// (lap counts from the host), so the tower agrees with what is on screen.
import { PROTOCOL, KIND, encodeJSON, encodeCarMsg, decode, applyTiming } from './protocol.js';
import { POS, VEL, S, RESPAWNS, makeRecord, readCar, writeCar } from './carstate.js';
import { Clock } from './clock.js';
import { StateBuffer } from './interp.js';

const SEND_HZ = 120, PING_MS = 1000, SMOOTH = 0.08, SNAP_M = 4;

class NetClient {
  constructor(url, profile, handlers = {}, connect = (u) => new WebSocket(u)) {
    this.handlers = handlers;
    this.clock = new Clock();
    this.id = 0; this.lobbyState = null;
    this.race = null; this.buffers = null; this.snap = null;
    this.delay = 0;                                     // ms the newest states are behind the present (how far they are predicted)
    this.rec = makeRecord(); this.sendAcc = 0; this.pingAt = this.clock.now();
    this.stats = { rtt: 0, jitter: 0, delay: 0, snapshotsPerSecond: 0, inKBps: 0, outKBps: 0, extrapolatedMs: 0 };
    this._count = { snaps: 0, inBytes: 0, outBytes: 0, t: this.clock.now() };
    const ws = this.ws = connect(url);
    ws.binaryType = 'arraybuffer';
    // (__BUILD: the page's version, written by tools/build.mjs; Node tools have none)
    // eslint-disable-next-line no-undef
    ws.onopen = () => { this.send({ type: 'hello', protocol: PROTOCOL, build: typeof __BUILD === 'string' ? __BUILD : undefined, ...profile }); for (let i = 0; i < 4; i++) setTimeout(() => this._ping(), i * 150); };
    ws.onmessage = (e) => this._receive(e.data);
    // (a server that turns this player away says why first: that reason outlasts the close)
    ws.onclose = () => { this.closed = true; if (!this.refused) this.handlers.error?.('The connection to the race server closed.'); };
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
      case 'error': this.refused = msg.text; h.error?.(msg.text); break;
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
    this._count.snaps++;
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
    this.delay += ((k ? reach / k : 0) - this.delay) * Math.min(1, dt * 4);
    this.stats.extrapolatedMs = this.delay;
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
    st.snapshotsPerSecond = Math.round(c.snaps / s);
    st.inKBps = +(c.inBytes / s / 1024).toFixed(1); st.outKBps = +(c.outBytes / s / 1024).toFixed(1);
    st.rtt = +this.clock.rtt.toFixed(1); st.jitter = +this.clock.jitter.toFixed(1); st.delay = Math.round(this.delay);
    c.snaps = c.inBytes = c.outBytes = 0; c.t = now;
  }
}

export { NetClient };
