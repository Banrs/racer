// A network race from the player's side: the Multiplayer page's connection and lobby (src/game/online.js), and the
// driver's machine (src/net/client.js) with the room it races in. The races here run on a clock the tests turn by
// hand, over a link that holds each message back by its lag and keeps their order, as TCP does.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Room } from '../server/room.mjs';
import { KIND, decode, encodeJSON } from '../src/net/protocol.js';
import { NetClient } from '../src/net/client.js';
import { createOnline } from '../src/game/online.js';
import { Race } from '../src/sim/race.js';
import { course } from './helpers.mjs';

const track = await course('arvenne');

let now = 1000;
performance.now = () => now;

const turn = () => new Promise((r) => setImmediate(r));
// runs fn with the browser's globals the page reads set to these, then puts back what was there
async function inBrowser(globals, fn) {
  const before = Object.fromEntries(Object.keys(globals).map((k) => [k, Object.getOwnPropertyDescriptor(globalThis, k)]));
  for (const [k, v] of Object.entries(globals)) Object.defineProperty(globalThis, k, { value: v, configurable: true, writable: true });
  try { return await fn(); } finally {
    for (const [k, d] of Object.entries(before)) { if (d) Object.defineProperty(globalThis, k, d); else delete globalThis[k]; }
  }
}
const LOCATION = { protocol: 'http:', host: '127.0.0.1:8642' };

// The Multiplayer page without a browser: createOnline and the menu's side of it, wired as src/main.js wires them (a
// setting that changes in the menu goes to online.setting).
function page({ switchCircuit = async () => {} } = {}) {
  const views = [], calls = [], settings = { car: 'ferrari_499p', aids: 'full', abs: 2, tc: 2, sc: 2, steerHelp: 2, autoGears: true, autoBoost: true };
  const ui = {
    screen: 'title', settings, showLobby: (v) => views.push(v), message() {},
    setSetting(key, value) { if (settings[key] === value) return; settings[key] = value; online.setting(key, value); },
  };
  const game = { race: { cars: [{ index: 0, raceDist: 0, s: 0, pos: [0, 0, 0], vel: [0, 0, 0], remote: true }], player: null }, raceOptions: { start: 'rolling' }, afterStep: null };
  const online = createOnline({ ui, game: () => game, switchCircuit, startRace: () => calls.push('startRace'), toTitle: () => calls.push('toTitle'), onGo: () => calls.push('go') });
  return { online, ui, views, calls };
}
// Runs fn with a page connected through a WebSocket that goes nowhere: the test reads what the page sent and plays the
// server's part (rx).
async function connected(fn, { switchCircuit, ...globals } = {}) {
  const made = [];
  class Quiet {
    constructor(url) { this.url = url; this.readyState = 1; this.sent = []; made.push(this); }
    send(b) { const m = decode(b); if (m?.kind === KIND.JSON && m.msg.type !== 'ping') this.sent.push(m.msg); }
    close() { this.readyState = 3; }
    rx(msg) { this.onmessage({ data: encodeJSON(msg).slice().buffer }); }
  }
  await inBrowser({ location: LOCATION, WebSocket: Quiet, ...globals }, async () => {
    const p = page({ switchCircuit });
    p.online.connect('127.0.0.1:8642', 'A');
    made[0].onopen();
    made[0].rx({ type: 'welcome', id: 7 });
    try { await fn(p, made[0]); } finally { p.online.leave(); }
  });
}
const CONFIG = { seed: 1, cars: 4, settings: { circuit: 'arvenne', startLM: 'rolling', startF1: 'standing', difficulty: 0.62, field: 'same', weather: 'clear', timeOfDay: 'afternoon', contact: 'ghost' }, humans: [{ id: 7, name: 'A', car: 'ferrari_499p', slot: 0 }] };

test('a lobby setting changed twice in a row comes to rest: the room’s update is not sent back to it', async () => {
  // pages on WebSockets into a real room; what either side sends waits until the test delivers it
  const room = new Room({ log: () => {} }), queue = [];
  let heard = 0;
  const message = room.message.bind(room);
  room.message = (p, m) => { if (m.type === 'settings') heard++; message(p, m); };
  class Socket {
    constructor() {
      this.readyState = 1;
      this.player = room.join({ send: (b) => { const data = b.slice().buffer; queue.push(() => this.onmessage?.({ data })); }, close() {}, buffered: 0 });
      queue.push(() => this.onopen?.());
    }
    send(b) { const m = decode(b); queue.push(() => { if (m?.kind === KIND.JSON) room.message(this.player, m.msg); }); }
    close() { this.readyState = 3; room.leave(this.player); }
  }
  const deliver = (most = 3000) => { let n = 0; for (; queue.length && n < most; n++) queue.shift()(); return n; };
  await inBrowser({ location: LOCATION, WebSocket: Socket }, () => {
    const a = page(), b = page();
    try {
      a.online.connect('127.0.0.1:8642', 'A'); b.online.connect('127.0.0.1:8642', 'B');
      deliver();
      // (nobody plays on the host machine: anyone here sets the race up, and every menu follows the room)
      assert.ok(a.online.net.isHost && b.online.net.isHost && !a.online.net.isHostPlayer);
      assert.equal(a.ui.settings.circuit, room.settings.circuit, 'the menu follows the room');
      heard = 0;
      // one person turns the difficulty twice before the room has answered the first
      a.ui.setSetting('difficulty', 0.78); a.ui.setSetting('difficulty', 0.92);
      assert.ok(deliver() < 3000, 'the lobby comes to rest');
      assert.equal(heard, 2, 'the room hears each change once');
      // and two people pick a circuit at the same moment
      a.ui.setSetting('circuit', 'spa'); b.ui.setSetting('circuit', 'sarthe');
      assert.ok(deliver() < 3000, 'the lobby comes to rest');
      assert.equal(heard, 4);
      assert.deepEqual([room.settings.difficulty, room.settings.circuit], [0.92, 'sarthe']);
      for (const p of [a, b]) assert.deepEqual([p.ui.settings.difficulty, p.ui.settings.circuit], [0.92, 'sarthe'], 'every menu shows what the room has');
    } finally { a.online.leave(); b.online.leave(); }
  });
});

test('a page hidden since before the race was built says so once it has built it', async () => {
  for (const hidden of [true, false]) {
    await connected(async ({ online }, ws) => {
      online.away(hidden);                              // (the change of visibility itself, in the lobby: no race to be away from)
      ws.rx({ type: 'race', config: CONFIG });
      await turn();
      const sent = ws.sent.map((m) => (m.type === 'away' ? 'away ' + m.away : m.type));
      assert.deepEqual(sent, hidden ? ['hello', 'away true', 'loaded'] : ['hello', 'loaded'], `hidden: ${hidden}`);
    }, { document: { hidden } });
  }
});

test('the reason the server stopped a race stays in the lobby until the next race', () => connected(({ views }, ws) => {
  const reason = 'The race was stopped by an error on the server (boom).';
  const lobby = { type: 'lobby', state: 'lobby', settings: {}, host: 0, players: [{ id: 7, name: 'A', control: true }] };
  ws.rx(lobby);
  ws.rx({ type: 'race', config: CONFIG });
  assert.equal(views.at(-1).status, 'Building the circuit…');
  // as the room sends them when it gives a race up
  for (const m of [{ type: 'error', text: reason }, { type: 'end' }, lobby]) { ws.rx(m); assert.equal(views.at(-1).status, reason, `after '${m.type}'`); }
  ws.rx({ type: 'race', config: CONFIG });
  assert.equal(views.at(-1).status, 'Building the circuit…', 'the next race takes its place');
  ws.rx({ type: 'end' });
  assert.equal(views.at(-1).status, '', 'and a race that ends as races do leaves none');
}, { switchCircuit: () => new Promise(() => {}) }));

test('the end of a race takes its driver back to the lobby: not from the results, and nobody who is not in it', async () => {
  for (const [id, screen, did] of [[7, 'hud', ['startRace', 'toTitle']], [7, 'results', ['startRace']], [3, 'hud', []]]) {
    await connected(async ({ ui, calls }, ws) => {
      ws.rx({ type: 'race', config: { ...CONFIG, humans: [{ ...CONFIG.humans[0], id }] } });
      await turn();
      ui.screen = screen;                               // (for one not in it: an offline race meanwhile)
      ws.rx({ type: 'end' });
      assert.deepEqual(calls, did, `player ${id}, on ${screen}`);
    });
  }
});

test('an end while the circuit builds leaves the loading screen and starts nothing', async () => {
  let built;
  await connected(async ({ views, calls }, ws) => {
    ws.rx({ type: 'race', config: CONFIG });
    ws.rx({ type: 'end' });
    built();
    await turn();
    assert.deepEqual(calls, ['toTitle']);
    assert.equal(views.at(-1).status, '');
  }, { switchCircuit: () => new Promise((r) => { built = r; }) });
});

test('leaving a race, even twice, shows the page as not connected', () => connected(async ({ online, views, calls }, ws) => {
  ws.rx({ type: 'race', config: CONFIG });
  await turn();
  ws.rx({ type: 'go' });
  assert.deepEqual(calls, ['startRace', 'go']);
  for (let i = 0; i < 2; i++) {
    const n = views.length;
    online.leave();
    assert.equal(views.length, n + 1);
    const { connected: on, lobby, status } = views.at(-1);
    assert.deepEqual([on, lobby, status], [false, null, '']);
  }
  assert.equal(ws.readyState, 3);
}));

test('an address that is none gets a message where the connection’s state is shown, not an exception', async () => {
  // (Node's own WebSocket: like a browser's it throws a SyntaxError on these as it is made, before any connection)
  await inBrowser({ location: { protocol: 'file:', host: '' } }, () => {
    const { online, views } = page();
    for (const address of ['192.168.1.20: 8642', 'my pc', '192.168.1.20:86420']) {
      assert.doesNotThrow(() => online.connect(address, 'A'), address);
      const v = views.at(-1);
      assert.ok(!online.active && !v.connected, address);
      assert.ok(v.status.includes(address) && /not a server address/.test(v.status), `${address}: ${v.status}`);
    }
  });
});

// One driver's machine and the room on the tests' clock: a NetClient with its 'client' race, the car driven by the
// game's own AI (as a bot driver's is), each message held back by latency ± jitter ms.
//   s.step(): 1/120 s (what is due on the link, the room's tick, every other step a frame of the page while s.frames)
//   s.run(seconds) · s.handed: the handovers the machine was told of · s.events: its race's events · s.car: the room's car
async function session({ latency = 0, jitter = 0, settings = {} } = {}) {
  const room = new Room({ log: () => {} }), queue = [];
  let seed = 20261, upAt = 0, downAt = 0, k = 0, going = false;
  const lag = () => latency + (((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1) * jitter;
  const ws = {
    readyState: 1,
    send(b) {
      const m = decode(b);
      upAt = Math.max(upAt, now + lag());
      queue.push({ at: upAt, run: () => { if (m?.kind === KIND.JSON) room.message(player, m.msg); else if (m?.kind === KIND.CAR) room.carState(player, m.t, m.rec); } });
    },
    close() { ws.readyState = 3; },
  };
  const player = room.join({
    send(b) { const data = b.slice().buffer; downAt = Math.max(downAt, now + lag()); queue.push({ at: downAt, run: () => ws.onmessage?.({ data }) }); },
    close() {}, buffered: 0,
  }, { local: true });
  const s = { room, player, race: null, handed: [], events: [], frames: true, beforeSend: null };
  const net = s.net = new NetClient('test', { name: 'Driver', car: null }, {
    race: (config) => {
      const n = config.cars, opts = { laps: 3, start: 'standing', models: Array(n).fill({ class: 'f1' }), difficulty: 0.62 };
      s.race = new Race({ ...opts, track, carCount: n, seed: config.seed, role: 'client', playerSlot: config.humans.find((h) => h.id === net.id).slot,
        humanSlots: config.humans.map((h) => h.slot), ghostHumans: config.settings.contact !== 'full' });
      net.follow(s.race);
      net.loaded(opts);
    },
    go: () => { going = true; },
    handover: (to) => { s.handed.push(to); if (to === 'you') s.race.takeOver(s.race.player); },
  }, () => ws);
  ws.onopen();
  // the earliest message due on the link (of two due at once, the one sent first)
  const due = () => {
    let i = -1;
    for (let j = 0; j < queue.length; j++) if (queue[j].at <= now && (i < 0 || queue[j].at < queue[i].at)) i = j;
    return i < 0 ? null : queue.splice(i, 1)[0];
  };
  s.step = () => {
    now += 1000 / 120;
    for (let m = due(); m; m = due()) m.run();
    if (room.timer) { clearInterval(room.timer); room.timer = null; room.last = room.nextSnap = room.nextTiming = now; }    // (the test ticks it)
    if (room.state === 'racing') room._tick();
    if (++k % 2 || !s.frames) return;
    net.update(1 / 60);
    if (!going || !net.race) return;
    s.race.step(1 / 60, null);
    s.beforeSend?.();
    net.afterStep();
    s.events.push(...s.race.events);
    s.race.clearEvents();
  };
  s.run = (seconds) => { for (let i = 0, n = Math.round(seconds * 120); i < n; i++) s.step(); };
  s.stop = () => { net.close(); room.leave(player); };
  // a while in the lobby (the clock's first ping and its answer), the race set up and started, then on to the green
  s.run(1.5);
  net.settings({ circuit: 'arvenne', gridSize: 4, grid: 4, ...settings });
  net.start();
  for (let i = 0; i < 3000 && room.state !== 'racing'; i++) { s.step(); await turn(); }
  for (let i = 0; i < 120 * 60 && !s.handed.length; i++) s.step();
  assert.deepEqual(s.handed, ['you'], 'the car handed over at the green');
  s.car = room.race.cars[player.slot];
  return s;
}
// the barrier line beside lap position s (side 0: left), as the track limits read it
function wallAt(s, side) {
  const i = Math.floor(track.wrapS(s) / track.ds) % track.n, lane = track.surveyRoad ? track.surveyRoad.laneOut : null;
  return (lane && lane[2 * i + side]) || track.wall[side][i];
}

test('an honest driver on a 200 ms link with jitter is never doubted by the room', async () => {
  const s = await session({ latency: 200, jitter: 80, settings: { contact: 'full' } });
  try {
    const { room, car } = s, count = { states: 0, stale: 0, refused: 0, taken: 0, oldest: 0 };
    const carState = room.carState.bind(room), plausible = room._plausible.bind(room), take = room._take.bind(room);
    room.carState = (p, t, rec) => {
      if (car.remote) { count.states++; count.oldest = Math.max(count.oldest, room.race.time - t); if (t < p.stamp) count.stale++; }
      carState(p, t, rec);
    };
    room._plausible = (...a) => { const ok = plausible(...a); if (!ok) count.refused++; return ok; };
    room._take = (...a) => { count.taken++; take(...a); };
    const dist = car.raceDist;
    s.run(25);
    const told = JSON.stringify(count);
    assert.ok(count.states > 1200, told);
    assert.equal(count.refused, 0, told);
    assert.equal(count.taken, 0, told);
    assert.ok(count.stale <= count.states / 100, `hardly a state from before the last (the clock set anew): ${told}`);
    assert.ok(count.oldest > 0.1 && count.oldest < 0.6, `its states are timed by their own stamps: ${told}`);
    assert.deepEqual(s.handed, ['you']);
    assert.ok(car.remote && car.raceDist > dist + 800, `the car is its driver’s all the way (${(car.raceDist - dist).toFixed(0)} m)`);
  } finally { s.stop(); }
});

test('a page that stops for three seconds: the room’s AI takes the car, and the page has it back once it runs again', async () => {
  const s = await session({ latency: 40 });
  try {
    const { car, net } = s, mine = s.race.player;
    s.run(2);
    s.frames = false;                                     // no frame is drawn, though the socket still hears
    s.run(3);
    assert.ok(!car.remote && car.aiActive, 'the room’s AI drives the car');
    assert.deepEqual(s.handed, ['you', 'host']);
    assert.ok(mine.remote, 'and the page knows it');
    s.frames = true;
    s.run(1);
    assert.deepEqual(s.handed, ['you', 'host', 'you'], 'running again, the page asks for the car and gets it');
    assert.ok(car.remote && !mine.remote);
    const dist = car.raceDist;
    s.run(3);
    assert.ok(car.raceDist > dist + 50, 'its states count again');
    // a driver who said they are away is left alone until they are back
    net.away(true);
    s.run(2);
    assert.deepEqual(s.handed.slice(3), ['host']);
    assert.ok(!car.remote);
    net.away(false);
    s.run(1);
    assert.deepEqual(s.handed.slice(3), ['host', 'you']);
  } finally { s.stop(); }
});

test('a driver whose machine leaves the car out of the circuit sees the host put it back, and drives on from there', async () => {
  const s = await session({ latency: 100, jitter: 30 });
  try {
    const { car } = s, mine = s.race.player;
    s.run(4);
    // the machine goes wrong: its car sits beyond the barrier line, and it never puts it back
    const sOut = mine.s, dOut = wallAt(sOut, 0) + 8;
    s.race.respawn = () => {};
    s.beforeSend = () => { if (!mine.remote) mine.reset(sOut, dOut, 0); };
    s.run(2);
    assert.ok(car.outside && car.remote, 'out of the circuit, by the host’s reckoning too');
    for (let i = 0; i < 120 * 14 && s.handed.length < 2; i++) s.step();
    assert.deepEqual(s.handed, ['you', 'host'], 'the host took the car');
    assert.ok(car._outT > 12.9, `after the limit time and its margin (${car._outT.toFixed(1)} s out)`);
    // the machine is itself again
    s.beforeSend = null; delete s.race.respawn;
    s.run(1);
    assert.deepEqual(s.handed, ['you', 'host', 'you'], 'and handed it back on the track');
    assert.ok(s.events.some((e) => e.type === 'respawn' && e.car === mine.index && e.limits), 'the driver is shown the car put back by the track limits');
    assert.ok(!car.outside && car.remote && !mine.remote);
    assert.ok(Math.abs(mine.d) < wallAt(mine.s, mine.d >= 0 ? 0 : 1) && Math.abs(track.deltaS(sOut, mine.s)) < 80, `inside the circuit, near where it left (${track.deltaS(sOut, mine.s).toFixed(0)} m on)`);
    const dist = car.raceDist;
    s.run(4);
    assert.ok(car.remote && car.raceDist > dist + 40, 'the race goes on for it');
    assert.deepEqual(s.handed, ['you', 'host', 'you']);
  } finally { s.stop(); }
});
