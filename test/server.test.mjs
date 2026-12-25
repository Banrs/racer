// A network race end to end: the server, and two bot drivers (one on a laggy link) racing through it.
import { randomBytes } from 'node:crypto';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { startServer, options } from '../server/server.mjs';
import { startBot, autoHost } from '../tools/bots.mjs';
import { Room } from '../server/room.mjs';
import { safeResolve } from '../tools/devserver.mjs';
import { PROTOCOL, KIND, encodeJSON, encodeSnapshot } from '../src/net/protocol.js';
import { NetClient } from '../src/net/client.js';
import { makeRecord, readCar } from '../src/net/carstate.js';
import { Race } from '../src/sim/race.js';
import { SETTINGS_SCHEMA } from '../src/ui/settings.js';
import { course, recorder, said } from './helpers.mjs';

test('the hosted game survives gzip transfer and conditional reloads', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'alpenglow-served-')), game = path.join(dir, 'Alpenglow.html');
  const source = randomBytes(400000);                 // (several buffers of every stream on the way)
  await writeFile(game, source);
  const server = await startServer({ game, port: 0, bind: '127.0.0.1', quiet: true });
  const url = `http://127.0.0.1:${server.port}`;
  try {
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
    await rm(dir, { recursive: true });
  }
});

test('the host machine hosts: its own person controls the race; with none, anyone here does', () => {
  const room = new Room({ log: () => {}, name: 'rig' }), sock = recorder;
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

test('two drivers race through the server; one leaves and the AI takes their car', { timeout: 180000 }, async () => {
  const server = await startServer({ port: 0, bind: '127.0.0.1', quiet: true });
  const url = `ws://127.0.0.1:${server.port}/net`, host = autoHost(2, { circuit: 'arvenne', gridSize: 8, grid: 8 }, 1);
  const bots = [startBot({ url, name: 'Near', host }), startBot({ url, name: 'Far', latency: 40, jitter: 5, host })];
  try {
    await until('both drivers to get their cars', () => bots.every((b) => b.handovers === 1));
    const race = server.room.race, [near, far] = bots, slot = (b) => b.race.player.index;
    const dist0 = bots.map((b) => race.cars[slot(b)].raceDist);
    await until('both to drive 100 m on the server', () => bots.every((b, i) => race.cars[slot(b)].raceDist > dist0[i] + 100));
    for (const b of bots) {
      const car = race.cars[slot(b)];
      assert.ok(car.remote, `${b.name}'s car is driven by ${b.name}`);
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
    await until('it to drive on', () => left.raceDist > d + 40);
  } finally {
    for (const b of bots) b.stop();
    await server.close();
  }
});

test('a race with only a spectator left goes back to the lobby', () => {
  const room = new Room({ log: () => {} });
  const p1 = room.join(recorder(), { local: true });
  room.message(p1, { type: 'hello', protocol: PROTOCOL, name: 'Host' });
  room.message(p1, { type: 'settings', settings: { startLM: 'lemans', gridSize: 4, grid: 1 } });
  assert.equal(room.settings.startLM, 'lemans');
  room.message(p1, { type: 'start' });
  assert.equal(room.state, 'loading');
  const spec = room.join(recorder());
  room.message(spec, { type: 'hello', protocol: PROTOCOL, name: 'Spectator' });
  assert.equal(spec.slot, -1);
  room.leave(p1);
  assert.equal(room.state, 'lobby');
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
  // the throttle held before the green is no jump start here: the host judges it
  clientRace.step(1 / 60, { throttle: 1, brake: 0, steer: 0 });
  assert.ok(!clientRace.player.disqualified && !clientRace.player.runner.dsq);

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
  assert.equal(clientRace.doorOpen(remoteCar), 0);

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

test('the room takes every time of day the menu offers', () => {
  const room = new Room({ log: () => {} }), p = room.join(recorder(), { local: true });
  room.message(p, { type: 'hello', protocol: PROTOCOL, name: 'Host' });
  for (const [timeOfDay] of SETTINGS_SCHEMA.timeOfDay.options) {
    room.message(p, { type: 'settings', settings: { timeOfDay } });
    assert.equal(room.settings.timeOfDay, timeOfDay);
  }
});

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
  room.state = 'racing'; p.slot = 0; p.loaded = p.driving = true;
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
  const track = await course('arvenne'), room = new Room({ log: () => {} });
  const driver = room.join(recorder()), sock = recorder(), watcher = room.join(sock);
  room.message(driver, { type: 'hello', protocol: PROTOCOL, name: 'Driver' });
  room.message(watcher, { type: 'hello', protocol: PROTOCOL, name: 'Watcher' });
  const race = room.race = new Race({ track, carCount: 3, playerSlot: -1, role: 'host', start: 'rolling', models: Array(3).fill({ class: 'f1' }), humanSlots: [0, 1] });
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
