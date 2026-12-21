// A network race end to end: the server, and two bot drivers (one on a laggy link) racing through it.
import net from 'node:net';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { startServer, options } from '../server/server.mjs';
import { startBot, autoHost } from '../tools/bots.mjs';
import { Room } from '../server/room.mjs';
import { safeResolve } from '../tools/devserver.mjs';
import { PROTOCOL, KIND, decode, encodeJSON, encodeSnapshot } from '../src/net/protocol.js';
import { NetClient } from '../src/net/client.js';
import { POS, makeRecord, readCar } from '../src/net/carstate.js';
import { createOnline } from '../src/game/online.js';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';
import { course } from './helpers.mjs';

test('the hosted game survives gzip transfer and conditional reloads', async () => {
  const game = new URL('../Alpenglow.html', import.meta.url);
  const server = await startServer({ game, port: 0, bind: '127.0.0.1', quiet: true });
  const url = `http://127.0.0.1:${server.port}`;
  try {
    const source = await readFile(game);
    const response = await fetch(url, { headers: { 'accept-encoding': 'gzip' } });
    assert.equal(response.headers.get('content-encoding'), 'gzip');
    assert.deepEqual(Buffer.from(await response.arrayBuffer()), source);
    const tag = response.headers.get('etag');
    assert.ok(tag);
    const reload = await fetch(url + '/Alpenglow.html', { headers: { 'if-none-match': tag } });
    assert.equal(reload.status, 304);
    const identity = await fetch(url, { headers: { 'accept-encoding': '*;q=1, gzip;q=0' } });
    assert.equal(identity.headers.get('content-encoding'), null);
    assert.equal(+identity.headers.get('content-length'), source.length);
    assert.deepEqual(Buffer.from(await identity.arrayBuffer()), source);
  } finally {
    await server.close();
  }
});

test('the host machine hosts: its own person controls the race; with none, anyone here does', () => {
  const room = new Room({ log: () => {}, name: 'rig' }), sock = () => ({ send() {}, close() {}, buffered: 0 });
  const hello = (p, name, bot) => room.message(p, { type: 'hello', protocol: PROTOCOL, name, bot });
  const ai = room.join(sock(), { local: true }); hello(ai, 'AI', true);
  assert.equal(room.host, null, 'a bot on the host machine is no host player');
  assert.ok(room._controls(ai), 'alone, the bot may start');
  const mac = room.join(sock()); hello(mac, 'Mac');
  assert.ok(room._controls(mac) && !room._controls(ai), 'with nobody playing on the host machine, the people control');
  const pc = room.join(sock(), { local: true }); hello(pc, 'PC');
  assert.equal(room.host, pc, 'a person on the host machine is the host player');
  assert.ok(room._controls(pc) && !room._controls(mac), 'and controls alone');
  room.leave(pc);
  assert.ok(room._controls(mac), 'back to the people when they leave');
});

const until = async (what, ok, ms = 90000) => {
  const t0 = Date.now();
  while (!ok()) { if (Date.now() - t0 > ms) throw new Error('timed out waiting for ' + what); await new Promise((r) => setTimeout(r, 100)); }
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

test('two drivers race through the server; one leaves and the AI takes their car', { timeout: 180000 }, async () => {
  const server = await startServer({ port: 0, bind: '127.0.0.1', quiet: true });
  const url = `ws://127.0.0.1:${server.port}/net`, host = autoHost(2, { circuit: 'arvenne', grid: 20 }, 1);
  const bots = [startBot({ url, name: 'Near', host }), startBot({ url, name: 'Far', latency: 40, jitter: 5, host })];
  try {
    await until('both drivers to get their cars', () => bots.every((b) => b.handovers === 1));
    const race = server.room.race, [near, far] = bots, slot = (b) => b.race.player.index;
    const dist0 = bots.map((b) => race.cars[slot(b)].raceDist);
    await sleep(6000);
    for (const [i, b] of bots.entries()) {
      const car = race.cars[slot(b)];
      assert.ok(car.remote, `${b.name}'s car is driven by ${b.name}`);
      assert.ok(car.raceDist > dist0[i] + 150, `${b.name} moved ${car.raceDist - dist0[i]} m on the server`);
      assert.equal(b.race.player.lap, car.lap, 'timing reaches the driver');
      assert.ok(Math.abs(b.race.player.place - car.place) <= 1, `${b.name} is P${b.race.player.place} here, P${car.place} on the server`);
    }
    // each sees the other where it is now: within what the other moves while its state is on the way (and a frame)
    for (const [b, other] of [[near, far], [far, near]]) {
      const mirror = b.race.cars[slot(other)], truth = race.cars[slot(other)];
      const gap = Math.hypot(mirror.pos[0] - truth.pos[0], mirror.pos[2] - truth.pos[2]);
      const own = other.race.cars[slot(other)];                     // (the other driver's own car: the truth)
      const off = Math.hypot(mirror.pos[0] - own.pos[0], mirror.pos[2] - own.pos[2]);
      assert.ok(off < own.speed * 0.05 + 1, `${b.name} sees ${other.name} ${off.toFixed(1)} m from where ${other.name} is`);
      assert.ok(gap < truth.speed * 0.15 + 2, `${b.name} sees ${other.name} ${gap.toFixed(1)} m from where the server has it`);
    }
    // Far leaves: the server's AI drives on
    const left = race.cars[slot(far)];
    far.stop();
    await until('the server to take over', () => !left.remote, 5000);
    const d = left.raceDist;
    await sleep(2000);
    assert.ok(left.raceDist > d + 40);
  } finally {
    for (const b of bots) b.stop();
    await server.close();
  }
});

test('Room accepts startLM=lemans, ends when no racing players remain, and runs a Le Mans start cleanly', { timeout: 60000 }, async () => {
  // Unit check: Room accepts startLM: 'lemans' and ends when only a spectator remains
  const room = new Room({ log: () => {}, name: 'lm-test' });
  const sock = () => ({ send() {}, close() {}, buffered: 0 });
  const p1 = room.join(sock(), { local: true });
  room.message(p1, { type: 'hello', protocol: PROTOCOL, name: 'Host' });
  room.message(p1, { type: 'settings', settings: { startLM: 'lemans', gridSize: 4, grid: 1 } });
  assert.equal(room.settings.startLM, 'lemans');
  room.message(p1, { type: 'start' });
  assert.equal(room.state, 'loading');
  const spec = room.join(sock());
  room.message(spec, { type: 'hello', protocol: PROTOCOL, name: 'Spectator' });
  assert.equal(spec.slot, -1);
  room.leave(p1);
  assert.equal(room.state, 'lobby', 'room returns to lobby when no remaining player has a race slot');

  // End-to-end Le Mans start through a real server
  const server = await startServer({ port: 0, bind: '127.0.0.1', quiet: true });
  const url = `ws://127.0.0.1:${server.port}/net`;
  let clientRace = null, goCount = 0, handovers = 0, regressed = false;
  let timer = null;
  let started = false;
  const net = new NetClient(url, { name: 'LMDriver', car: 'ferrari_499p', bot: true }, {
    lobby: (l) => {
      if (started || !net.isHost || l.state !== 'lobby') return;
      if (l.settings.startLM !== 'lemans' || l.settings.gridSize !== 4 || l.settings.circuit !== 'arvenne') {
        net.settings({ circuit: 'arvenne', startLM: 'lemans', gridSize: 4, grid: 1 });
        return;
      }
      started = true;
      net.start();
    },
    race: async (config) => {
      assert.equal(config.settings.startLM, 'lemans');
      const def = circuitById(config.settings.circuit);
      await prepareCircuit(def);
      const s = config.settings, slot = config.humans.find((h) => h.id === net.id)?.slot ?? -1;
      const n = config.cars ?? 4;
      const opts = { laps: 1, models: Array(n).fill({ class: 'lmh' }), start: s.startLM,
        difficulty: s.difficulty };
      clientRace = new Race({ ...opts, track: getTrack(def.id), carCount: n, seed: config.seed, role: 'client', playerSlot: slot,
        humanSlots: config.humans.map((h) => h.slot), ghostHumans: s.contact !== 'full' });
      net.follow(clientRace);
      net.loaded(opts);
    },
    go: () => {
      goCount++;
      let last = performance.now();
      timer = setInterval(() => {
        const now = performance.now(), dt = Math.min((now - last) / 1000, 0.1);
        last = now;
        net.update(dt);
        if (handovers > 0 && clientRace.phase !== 'racing' && clientRace.phase !== 'finished') regressed = true;
        // Hold throttle before green to ensure client never locally DSQs on Le Mans grid
        clientRace?.step(dt, clientRace.phase === 'grid' ? { throttle: 1, brake: 0, steer: 0 } : { throttle: 0, brake: 0, steer: 0 });
        net.afterStep();
        clientRace?.clearEvents();
      }, 1000 / 60);
    },
    handover: (to) => { if (to === 'you') handovers++; },
  });
  try {
    await until('Le Mans handover at green', () => handovers === 1, 20000);
    await sleep(300);
    assert.equal(goCount, 1);
    assert.equal(server.room.race.start, 'lemans');
    assert.equal(clientRace.phase, 'racing');
    assert.equal(clientRace.startLights, 0);
    assert.equal(regressed, false, 'phase never regressed after handover');
    assert.equal(clientRace.player.disqualified, false, 'client did not locally DSQ before green');
    assert.equal(clientRace.player.runner.dsq, false, 'runner was not locally DSQd');
    assert.equal(clientRace.player.runner.state, 'wait', 'runner waits for human input after handover');
  } finally {
    clearInterval(timer);
    net.close();
    await server.close();
  }
});

test('createOnline leave() notifies ui.showLobby with connected=false mid-race and when called twice', async () => {
  const prevLocation = globalThis.location;
  const prevWebSocket = globalThis.WebSocket;
  const sockets = [];
  class FakeWS {
    constructor(url) {
      this.url = url;
      this.readyState = 1;
      this.closed = false;
      sockets.push(this);
    }
    send() {}
    close() { this.closed = true; this.readyState = 3; }
  }
  globalThis.location = { protocol: 'http:', host: '127.0.0.1:8642' };
  globalThis.WebSocket = FakeWS;
  try {
    const views = [];
    const ui = {
      screen: 'title',
      settings: { car: 'ferrari_499p', aids: 'full', abs: 2, tc: 2, sc: 2, steerHelp: 2, autoGears: true, autoBoost: true },
      showLobby: (v) => views.push(v),
      setSetting: () => {},
      message: () => {},
    };
    let onGoCalls = 0;
    const fakeRace = { cars: [{ index: 0, raceDist: 0, s: 0, pos: [0, 0, 0], vel: [0, 0, 0], remote: true }], player: null };
    const fakeGame = { race: fakeRace, raceOptions: { start: 'lemans' }, afterStep: null };
    const online = createOnline({
      ui,
      game: () => fakeGame,
      switchCircuit: async () => {},
      startRace: () => {},
      toTitle: () => {},
      onGo: () => { onGoCalls++; },
    });

    online.connect('127.0.0.1:8642', 'Alice');
    assert.equal(views.at(-1).connected, true);
    const ws = sockets[0];
    ws.onmessage({ data: encodeJSON({ type: 'welcome', id: 7 }).buffer });
    ws.onmessage({ data: encodeJSON({
      type: 'race',
      config: { seed: 1, cars: 4, settings: { circuit: 'arvenne', startLM: 'lemans', startF1: 'standing', difficulty: 0.62, field: 'same', weather: 'clear', timeOfDay: 'afternoon', contact: 'ghost' }, humans: [{ id: 7, name: 'Alice', car: 'ferrari_499p', slot: 0 }] },
    }).buffer });
    await sleep(10);
    ws.onmessage({ data: encodeJSON({ type: 'go' }).buffer });
    assert.equal(onGoCalls, 1, 'go triggers hooks.onGo');

    // Leaving mid-race notifies showLobby with connected: false
    const before = views.length;
    online.leave();
    assert.equal(ws.closed, true);
    assert.equal(views.length, before + 1);
    assert.equal(views.at(-1).connected, false);
    assert.equal(views.at(-1).lobby, null);
    assert.equal(views.at(-1).status, '');

    // Calling leave() a second time still notifies showLobby with connected: false
    online.leave();
    assert.equal(views.length, before + 2);
    assert.equal(views.at(-1).connected, false);
  } finally {
    globalThis.location = prevLocation;
    globalThis.WebSocket = prevWebSocket;
  }
});

test('NetClient _handover on Le Mans start does not regress phase on stale snapshot and keeps runner waiting', async () => {
  const track = await course('arvenne');
  const hostRace = new Race({ track, carCount: 4, playerSlot: -1, role: 'host', seed: 42, models: Array(4).fill({ class: 'lmh' }), start: 'lemans', humanSlots: [0] });
  const clientRace = new Race({ track, carCount: 4, playerSlot: 0, role: 'client', seed: 42, models: Array(4).fill({ class: 'lmh' }), start: 'lemans', humanSlots: [0] });
  const ws = { readyState: 1, send() {}, close() {} };
  const net = new NetClient('ws://test/net', { name: 'Driver', car: 'ferrari_499p' }, {}, () => ws);
  net.follow(clientRace);

  // Sync clock and receive a pre-green grid snapshot
  const now = net.clock.now();
  net.clock.sample(now, now);
  hostRace.startLights = 5;
  hostRace.timeToGreen = 0.4;
  const gridSnap = encodeSnapshot(now, hostRace, hostRace.cars.map((c, slot) => ({ slot, age: 0, rec: readCar(c, makeRecord()) })));
  net._receive(gridSnap);
  net.update(1 / 60);
  assert.equal(clientRace.phase, 'grid');
  assert.equal(clientRace.startLights, 5);

  // Receive handover for human car at green (with clock slightly ahead so catch-up loop would have run if not guarded)
  const pl = clientRace.player;
  net._receive(encodeJSON({ type: 'handover', slot: 0, to: 'you', t: 0, rec: Array.from(readCar(pl, makeRecord())) }));
  assert.equal(clientRace.phase, 'racing');
  assert.equal(pl.remote, false);
  assert.equal(pl.runner.state, 'wait', 'handover skips AI catch-up so human runner stays in wait state');

  // Stale pre-green snapshot must not regress phase or lights
  net._receive(gridSnap);
  net.update(1 / 60);
  assert.equal(clientRace.phase, 'racing');
  assert.equal(clientRace.startLights, 0);
  assert.equal(clientRace.timeToGreen, 0);
  assert.equal(pl.runner.state, 'wait');

  // Runner stays in wait with no input, transitions to run once player presses throttle
  clientRace.step(1 / 60, { throttle: 0, brake: 0, steer: 0 });
  assert.equal(pl.runner.state, 'wait');
  clientRace.step(1 / 60, { throttle: 1, brake: 0, steer: 0 });
  assert.equal(pl.runner.state, 'run');

  // Remote car moving away from its echelon slot snaps its runner to 'away'
  const remoteCar = clientRace.cars[1];
  assert.equal(remoteCar.remote, true);
  assert.notEqual(remoteCar.runner.state, 'away');
  remoteCar.speed = 2.0;
  clientRace.step(1 / 60, { throttle: 0, brake: 0, steer: 0 });
  assert.equal(remoteCar.runner.state, 'away');
  assert.equal(remoteCar.runner.doorOpen, 0);

  net.close();
});

test('devserver safeResolve blocks traversal, sibling-prefix bypass, and malformed encodings', () => {
  assert.ok(safeResolve('/')?.endsWith('Alpenglow.html'));
  assert.ok(safeResolve('/Alpenglow.html')?.endsWith('Alpenglow.html'));
  assert.equal(safeResolve('/../outside'), null);
  assert.equal(safeResolve('/../game2_other/secret'), null);
  assert.equal(safeResolve('/%5c..%5coutside'), null);
  assert.equal(safeResolve('/%E0%A4%A'), null);
});

test('Room accepts all 6 timeOfDay values and rejects non-finite CAR states', async () => {
  const room = new Room({ log: () => {}, name: 'tod-test' });
  const sock = () => ({ send() {}, close() {}, buffered: 0 });
  const p1 = room.join(sock(), { local: true });
  room.message(p1, { type: 'hello', protocol: PROTOCOL, name: 'Host' });
  for (const tod of ['morning', 'noon', 'afternoon', 'golden', 'dusk', 'night']) {
    room.message(p1, { type: 'settings', settings: { timeOfDay: tod } });
    assert.equal(room.settings.timeOfDay, tod, `Room accepts timeOfDay=${tod}`);
  }
  const track = await course('arvenne');
  room.state = 'racing';
  room.race = new Race({ track, carCount: 4, playerSlot: -1, role: 'host', models: Array(4).fill({ class: 'f1' }), humanSlots: [0] });
  p1.slot = 0; p1.loaded = true;
  const car = room.race.cars[0];
  room.race.setRemote(car);
  room.raw = room.race.cars.map(() => null);
  const before = [...car.pos];
  const bad = readCar(car, makeRecord());
  bad[POS] = Number.NaN;
  room.carState(p1, 1.0, bad);
  assert.deepEqual([...car.pos], before, 'NaN CAR state does not corrupt car.pos');
  bad[POS] = Number.POSITIVE_INFINITY;
  room.carState(p1, 1.0, bad);
  assert.deepEqual([...car.pos], before, 'Infinity CAR state does not corrupt car.pos');
});

test('WebSocket upgrade handles malformed URLs safely and processes pipelined head frames', async () => {
  const server = await startServer({ port: 0, bind: '127.0.0.1', quiet: true });
  try {
    // 1. Malformed URL on upgrade must not crash the server
    await new Promise((resolve) => {
      const s = net.connect(server.port, '127.0.0.1', () => {
        s.write('GET /net%ZZ HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n');
      });
      s.on('close', resolve);
      s.on('error', resolve);
    });

    // 2. Pipelined binary hello frame in the same TCP packet as the Upgrade request
    const payload = Buffer.from(encodeJSON({ type: 'hello', protocol: PROTOCOL, name: 'Pipelined' }));
    const mask = Buffer.from([1, 2, 3, 4]);
    const masked = Buffer.from(payload);
    for (let i = 0; i < masked.length; i++) masked[i] ^= mask[i & 3];
    const hdr = payload.length < 126
      ? Buffer.from([0x82, 0x80 | payload.length])
      : Buffer.from([0x82, 0xfe, payload.length >> 8, payload.length & 255]);
    const key = Buffer.from('test-key-1234567').toString('base64');
    const req = Buffer.from(
      `GET /net HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ${key}\r\nSec-WebSocket-Version: 13\r\n\r\n`,
    );
    const gotWelcome = await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('timed out waiting for pipelined welcome')), 3000);
      let buf = Buffer.alloc(0);
      const s = net.connect(server.port, '127.0.0.1', () => s.write(Buffer.concat([req, hdr, mask, masked])));
      s.on('data', (chunk) => {
        buf = Buffer.concat([buf, chunk]);
        if (buf.includes('welcome')) { clearTimeout(timer); s.destroy(); resolve(true); }
      });
      s.on('error', (e) => { clearTimeout(timer); reject(e); });
    });
    assert.equal(gotWelcome, true);
  } finally {
    await server.close();
  }
});

// a socket for Room unit tests that keeps what it is sent, decoded
const recorder = () => { const got = []; return { got, send(b) { got.push(decode(b)); }, close() { this.closed = true; }, buffered: 0 }; };
const said = (sock, type) => sock.got.filter((m) => m.kind === KIND.JSON && m.msg.type === type).map((m) => m.msg);

test('hostile hello and profile messages neither crash the room nor bloat the lobby', () => {
  const room = new Room({ log: () => {}, name: 'hostile', build: 'abc' });
  const evil = { toString: 1 };
  const p = room.join(recorder());
  assert.doesNotThrow(() => room.message(p, { type: 'hello', protocol: PROTOCOL, name: evil, car: 'x'.repeat(5000) }));
  assert.equal(p.name, 'Driver');
  assert.equal(p.car.length, 40, 'a car id is cut down like a model id');
  assert.doesNotThrow(() => room.message(p, { type: 'profile', name: evil, car: evil }));
  assert.equal(p.name, 'Driver');
  for (const m of [{ build: evil }, { build: 'def', protocol: evil }, { protocol: evil }]) {
    const sock = recorder(), q = room.join(sock);
    assert.doesNotThrow(() => room.message(q, { type: 'hello', protocol: PROTOCOL, ...m }));
    assert.equal(said(sock, 'error')[0]?.code, 'version', 'turned away as another version');
  }
});

test('a rebuilt game file is told apart from another copy', () => {
  const room = new Room({ log: () => {}, build: 'aaa', served: () => 'bbb' });
  const stale = recorder(), other = recorder();
  room.message(room.join(stale), { type: 'hello', protocol: PROTOCOL, build: 'bbb' });
  room.message(room.join(other), { type: 'hello', protocol: PROTOCOL, build: 'ccc' });
  assert.match(said(stale, 'error')[0].text, /restart the server/);
  assert.match(said(other, 'error')[0].text, /host’s copy/);
});

test('a late joiner gets no error, and a car changed mid-race counts for the next one', () => {
  const room = new Room({ log: () => {} });
  const host = room.join(recorder(), { local: true });
  room.message(host, { type: 'hello', protocol: PROTOCOL, name: 'Host' });
  room.state = 'racing';
  const sock = recorder(), late = room.join(sock);
  room.message(late, { type: 'hello', protocol: PROTOCOL, name: 'Late', car: 'f1' });
  assert.deepEqual(said(sock, 'error'), []);
  room.message(late, { type: 'profile', car: 'ferrari_499p' });
  assert.equal(said(sock, 'lobby').at(-1).players.find((q) => q.id === late.id).car, 'ferrari_499p');
});

// A room in its race, with a stand-in race whose state the test sets, for the end of a race.
function finishing() {
  const room = new Room({ log: () => {} });
  const sock = recorder(), p = room.join(sock), watcher = recorder(), w = room.join(watcher);
  room.message(p, { type: 'hello', protocol: PROTOCOL, name: 'Last' });
  room.message(w, { type: 'hello', protocol: PROTOCOL, name: 'Spectator' });
  const car = { index: 0, isPlayer: true, finished: false, finishPlace: 0 };
  const race = room.race = {
    cars: [car], events: [], phase: 'racing', complete: false, acc: 0, time: 10,
    step() {}, clearEvents() { this.events = []; },
  };
  room.state = 'racing'; p.slot = 0; p.loaded = true;
  Object.assign(room, { pending: [], finishedAt: 0, last: performance.now(), nextSnap: Infinity, nextTiming: Infinity, raw: [null] });
  return { room, race, car, sock, watcher };
}

test('the last car home: timing before the handover, and the results show before the race ends', () => {
  const { room, race, car, sock, watcher } = finishing();
  // the driver crosses the line last: every car is classified in the same step
  Object.assign(car, { finished: true, finishPlace: 1 });
  Object.assign(race, { phase: 'finished', complete: true, events: [{ type: 'finish', car: 0 }] });
  room._tick();
  const kinds = sock.got.map((m) => m.msg?.type).filter((t) => t === 'timing' || t === 'handover');
  assert.deepEqual(kinds, ['timing', 'handover'], 'the driver learns they finished before the car goes');
  assert.equal(said(sock, 'timing')[0].cars[0].finished, true);
  assert.deepEqual(said(watcher, 'timing'), [], 'timing goes only to the drivers in the race');
  assert.equal(room.state, 'racing', 'not over at once: the results need time to show');
  room.finishedAt -= 7000; room._tick();
  assert.equal(room.state, 'racing');
  room.finishedAt -= 1100; room._tick();
  assert.equal(room.state, 'lobby', 'over once the results have had their time');
  assert.equal(said(sock, 'end').length, 1);
});

test('a human car’s state goes on once, with its driver’s stamp: the snapshots leave the car out', async () => {
  await prepareCircuit(circuitById('arvenne'));
  const room = new Room({ log: () => {} });
  const driver = room.join(recorder()), sock = recorder(), watcher = room.join(sock);
  room.message(driver, { type: 'hello', protocol: PROTOCOL, name: 'Driver' });
  room.message(watcher, { type: 'hello', protocol: PROTOCOL, name: 'Watcher' });
  const race = room.race = new Race({ track: getTrack('arvenne'), carCount: 3, playerSlot: -1, role: 'host', start: 'rolling', models: Array(3).fill({ class: 'f1' }), humanSlots: [0, 1] });
  race.skipFormation();                                          // (the green: the drivers have their cars)
  for (let i = 0; i < 120; i++) { race.step(1 / 120, null); race.clearEvents(); }
  room.state = 'racing'; driver.slot = 0; driver.loaded = true; watcher.slot = 1; watcher.loaded = true;
  Object.assign(room, { raw: [null, null, null], recs: race.cars.map(() => makeRecord()), pending: [] });
  race.acc = 0.004; room.last = performance.now() - 6;            // the last tick a while ago, part of a step left over
  const at = race.time - 0.03;
  room.carState(driver, at, readCar(race.cars[0], makeRecord()));
  room._snapshot(room.last);
  const [relay, snap] = sock.got.filter((m) => m.kind === KIND.SNAPSHOT);
  assert.deepEqual([relay, snap].map((m) => m.cars.map((c) => c.slot)), [[0], [2]]);
  // the moment a stamp stands for, by the clock a snapshot gives the race time with
  const moment = relay.clock - relay.cars[0].age, due = snap.clock + (at - snap.time) * 1000;
  assert.ok(Math.abs(moment - due) < 1e-3, `placed at ${moment}, driven at ${due}`);
});

test('the WebSocket server reads fragments around a ping and 16-bit lengths, and drops unmasked or oversize frames', async () => {
  const server = await startServer({ port: 0, bind: '127.0.0.1', quiet: true });
  const frame = (op, fin, body, masked = true) => {
    const mask = Buffer.from([9, 8, 7, 6]), m = Buffer.from(body);
    if (masked) for (let i = 0; i < m.length; i++) m[i] ^= mask[i & 3];
    const n = body.length, b0 = (fin ? 0x80 : 0) | op, mb = masked ? 0x80 : 0;
    const h = n < 126 ? Buffer.from([b0, mb | n]) : Buffer.from([b0, mb | 126, n >> 8, n & 255]);
    return Buffer.concat(masked ? [h, mask, m] : [h, m]);
  };
  // a raw connection: the frames it reads back ([op, body]; the server's are unmasked) and whether the server closed it
  const connect = async () => {
    const s = net.connect(server.port, '127.0.0.1'), c = { s, closed: false, rx: Buffer.alloc(0) };
    s.on('data', (d) => { c.rx = Buffer.concat([c.rx, d]); });
    s.on('close', () => { c.closed = true; });
    s.on('error', () => {});
    s.write('GET /net HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n');
    await until('the handshake', () => c.rx.includes('\r\n\r\n'), 3000);
    c.frames = () => {
      const out = [];
      for (let p = c.rx.indexOf('\r\n\r\n') + 4; p + 2 <= c.rx.length;) {
        let n = c.rx[p + 1] & 127, at = p + 2;
        if (n === 126) { n = c.rx.readUInt16BE(p + 2); at = p + 4; }
        out.push([c.rx[p] & 15, c.rx.subarray(at, at + n)]); p = at + n;
      }
      return out;
    };
    return c;
  };
  try {
    // a hello in three fragments with a ping between, the middle one with a 16-bit length, dribbled 7 bytes at a time
    const hello = Buffer.from(encodeJSON({ type: 'hello', protocol: PROTOCOL, name: 'N'.repeat(300) }));
    const c = await connect();
    const all = Buffer.concat([frame(2, 0, hello.subarray(0, 20)), frame(9, 1, Buffer.from('hi')), frame(0, 0, hello.subarray(20, 220)), frame(0, 1, hello.subarray(220))]);
    for (let i = 0; i < all.length; i += 7) c.s.write(all.subarray(i, i + 7));
    await until('the welcome', () => c.frames().some(([op, b]) => op === 2 && b.includes('welcome')), 3000);
    assert.ok(c.frames().some(([op, b]) => op === 10 && b.toString() === 'hi'), 'the ping is answered');
    assert.equal(server.room.players.find((p) => p.greeted)?.name.length, 18, 'the whole hello arrived');
    c.s.destroy();
    // a client frame without a mask, and one over the 64 KB limit: the connection is dropped
    const bare = await connect();
    bare.s.write(frame(2, 1, Buffer.from(encodeJSON({ type: 'ping', t: 1 })), false));
    await until('the unmasked frame to drop the connection', () => bare.closed, 3000);
    const big = await connect();
    big.s.write(Buffer.from([0x82, 0x80 | 127, 0, 0, 0, 0, 0, 1, 0, 1]));
    await until('the oversize frame to drop the connection', () => big.closed, 3000);
  } finally {
    await server.close();
  }
});

test('the server answers HEAD, refuses other methods with Allow, and serves no page without a game file', async () => {
  const server = await startServer({ port: 0, bind: '127.0.0.1', quiet: true });
  const url = `http://127.0.0.1:${server.port}`;
  try {
    assert.equal((await fetch(url + '/status', { method: 'HEAD' })).status, 200);
    const post = await fetch(url + '/status', { method: 'POST' });
    assert.equal(post.status, 405);
    assert.match(post.headers.get('allow'), /HEAD/);
    assert.equal((await fetch(url + '/')).status, 404, 'no game file: no page (and no crash)');
    assert.equal((await fetch(url + '/status')).status, 200, 'still up');
  } finally {
    await server.close();
  }
  assert.throws(() => options(['--cert', 'c.pem']), /go together/);
});
