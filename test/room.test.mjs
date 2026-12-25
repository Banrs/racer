// The race room against drivers' machines that go silent, break or lie: what it takes from them, and what it does
// with a car nobody is driving any more. The races here run on a clock the tests turn by hand.
import net from 'node:net';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { startServer } from '../server/server.mjs';
import { Room } from '../server/room.mjs';
import { PROTOCOL, KIND, decode, encodeJSON, encodeCarMsg } from '../src/net/protocol.js';
import { POS, VEL, S, makeRecord, readCar } from '../src/net/carstate.js';
import { Race } from '../src/sim/race.js';
import { SURFACE } from '../src/sim/tire.js';
import { course, recorder, said } from './helpers.mjs';

const track = await course('arvenne'), L = track.length;

let now = 1000;
performance.now = () => now;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const until = async (what, ok, ms = 3000) => {
  for (const t0 = Date.now(); !ok();) { if (Date.now() - t0 > ms) throw new Error('timed out waiting for ' + what); await sleep(10); }
};
const handovers = (sock) => said(sock, 'handover').map((m) => m.to);

// A room whose race has begun, its ticks left to the test: `drivers` people (the first plays on the host machine),
// each with a socket that keeps what it is sent. away: the drivers (by number) whose page is hidden as it loads.
async function racing({ drivers = 2, settings = {}, start = 'standing', laps = 1, away = [] } = {}) {
  const logs = [], room = new Room({ log: (m) => logs.push(m) });
  const socks = [], players = [];
  for (let i = 0; i < drivers; i++) {
    socks.push(recorder()); players.push(room.join(socks[i], { local: i === 0 }));
    room.message(players[i], { type: 'hello', protocol: PROTOCOL, name: 'P' + i });
  }
  room.message(players[0], { type: 'settings', settings: { circuit: 'arvenne', gridSize: 4, grid: 4, ...settings } });
  room.message(players[0], { type: 'start' });
  const opts = { laps, start, models: Array(room.config.cars).fill({ class: 'lmh' }), difficulty: 0.62 };
  for (const i of away) room.message(players[i], { type: 'away', away: true });
  for (const p of players) room.message(p, { type: 'loaded', race: opts });
  await until('the race to begin: ' + logs.join(' | '), () => room.state === 'racing');
  clearInterval(room.timer); room.timer = null;
  room.last = room.nextSnap = room.nextTiming = now;
  return { room, race: room.race, players, socks };
}
const tick = (room) => { now += 1000 / 120; room._tick(); };
// seconds of the race; each(race time) before every tick
function run(room, seconds, each) {
  for (let i = 0, n = Math.round(seconds * 120); i < n && room.state === 'racing'; i++) { each?.(room.race.time); tick(room); }
}
function toGreen(room) {
  for (let i = 0; i < 120 * 90 && room.race.phase !== 'racing'; i++) tick(room);
  assert.equal(room.race.phase, 'racing');
}

// States as a driver's machine sends them: a car of its own, set down at a lap position (s, d) at speed v.
function poser() {
  const car = new Race({ track, carCount: 1, role: 'solo', models: [{ class: 'lmh' }], playerSlot: -1 }).cars[0];
  return (s, d = 0, v = 60, respawns = 0) => { car.reset(s, d, v); car.respawns = respawns; return readCar(car, makeRecord()); };
}
const pose = poser();
// An honest driver: on along the track from where the car is, at v m/s, a state every tick.
function driver(room, p, v = 60) {
  const car = room.race.cars[p.slot], s0 = car.s, d0 = car.d, t0 = room.race.time;
  const at = (t) => pose(s0 + v * (t - t0), d0, v);
  return Object.assign((t) => room.carState(p, t, at(t)), { at, d0 });
}
// the record index of a field, found by changing it on a car
function fieldOf(change) {
  const car = new Race({ track, carCount: 1, role: 'solo', models: [{ class: 'lmh' }], playerSlot: -1 }).cars[0];
  const a = readCar(car, makeRecord());
  change(car);
  const b = readCar(car, makeRecord());
  return a.findIndex((v, i) => v !== b[i]);
}
const GEAR = fieldOf((c) => { c.gear += 1; }), SURFACE0 = fieldOf((c) => { c.wheels[0].surface += 1; });
// the barrier line beside lap position s (side 0: left), as the track limits read it
function wallAt(s, side) {
  const i = Math.floor(track.wrapS(s) / track.ds) % track.n, lane = track.surveyRoad ? track.surveyRoad.laneOut : null;
  return (lane && lane[2 * i + side]) || track.wall[side][i];
}

test('only the formation lap can be skipped: asked again in the race, nothing happens', async () => {
  // the race itself
  const solo = new Race({ track, carCount: 4, role: 'solo', start: 'rolling', models: Array(4).fill({ class: 'lmh' }), playerSlot: 0 });
  solo.skipFormation();
  assert.equal(solo.phase, 'racing', 'the formation lap skipped');
  for (let i = 0; i < 240; i++) solo.step(1 / 120, null);
  solo.clearEvents();
  const pos = solo.cars.map((c) => [...c.pos]), acc = solo.acc;
  solo.skipFormation();
  assert.deepEqual(solo.events, [], 'no second green');
  assert.deepEqual(solo.cars.map((c) => [...c.pos]), pos);
  assert.equal(solo.acc, acc);
  // and through the room
  const { room, race, players, socks } = await racing({ start: 'rolling' });
  run(room, 1);
  assert.equal(race.phase, 'formation');
  room.message(players[1], { type: 'skip' });
  assert.equal(race.phase, 'formation', 'not for a driver who does not host');
  room.message(players[0], { type: 'skip' });
  tick(room);
  assert.equal(race.phase, 'racing');
  assert.deepEqual(socks.map(handovers), [['you'], ['you']]);
  const drive = players.map((p) => driver(room, p));
  run(room, 2, (t) => drive.forEach((d) => d(t)));
  const greens = () => said(socks[1], 'events').flatMap((m) => m.events).filter((e) => e.type === 'green').length;
  assert.equal(greens(), 1);
  room.message(players[0], { type: 'skip' });
  run(room, 0.5, (t) => drive.forEach((d) => d(t)));
  assert.equal(greens(), 1, 'the green is given once');
  assert.deepEqual(socks.map(handovers), [['you'], ['you']], 'and the cars handed over once');
});

test('sixty snapshots and five timings a second, though the ticks do not fall on their moments', async () => {
  const { room, socks } = await racing({ start: 'rolling' });
  run(room, 10);
  const snaps = socks[1].got.filter((m) => m.kind === KIND.SNAPSHOT).length, timings = said(socks[1], 'timing').length;
  assert.ok(Math.abs(snaps - 600) <= 6, `${snaps} snapshots in 10 s`);
  assert.ok(Math.abs(timings - 50) <= 1, `${timings} timings in 10 s`);
});

test('a driver who has their car and says nothing loses it to the room’s AI after two seconds', async () => {
  const { room, race, players, socks } = await racing({ drivers: 3, away: [2] });
  toGreen(room);
  const [a, b, c] = players, ca = race.cars[a.slot], cb = race.cars[b.slot], cc = race.cars[c.slot];
  assert.ok(ca.remote && cb.remote, 'the cars handed over at the green');
  assert.ok(!cc.remote && cc.aiActive && handovers(socks[2]).length === 0, 'but not to a driver whose page was hidden when it loaded the race');
  const drive = driver(room, b);
  run(room, 1.8, drive);
  assert.ok(ca.remote, 'not before two seconds');
  run(room, 0.4, drive);
  assert.ok(!ca.remote && ca.aiActive, 'the AI has the silent driver’s car');
  assert.deepEqual(handovers(socks[0]), ['you', 'host'], 'and the driver is told');
  const s0 = ca.s;
  run(room, 4, drive);
  assert.ok(track.deltaS(s0, ca.s) > 20, 'the AI drives it on');
  assert.ok(cb.remote, 'a driver who sends states keeps their car');
  assert.deepEqual(handovers(socks[1]), ['you']);
  // the driver's machine is there after all and asks for the car
  room.message(a, { type: 'away', away: false });
  assert.ok(ca.remote);
  assert.deepEqual(handovers(socks[0]), ['you', 'host', 'you']);
  room.message(c, { type: 'away', away: false });
  assert.ok(cc.remote, 'as the hidden page gets its car when it is shown');
  assert.deepEqual(handovers(socks[2]), ['you']);
});

test('a state the simulation cannot hold never reaches a car', async () => {
  const { room, race, players } = await racing({ settings: { contact: 'full' } });
  toGreen(room);
  const [a, b] = players, cb = race.cars[b.slot], drive = [driver(room, a), driver(room, b)];
  run(room, 1, (t) => drive.forEach((d) => d(t)));
  const good = drive[1].at(race.time), gear = cb.gear, surface = cb.wheels[0].surface;
  assert.ok(cb.p.ratios.length < 8, 'a car with fewer gears than the wire could name');
  for (const [i, v] of [[SURFACE0, 255], [SURFACE0, SURFACE.length], [SURFACE0, 1.5], [GEAR, 127], [GEAR, cb.p.ratios.length + 1], [GEAR, -2], [VEL, Infinity], [POS + 1, NaN]]) {
    const bad = Float64Array.from(good);
    bad[i] = v;
    room.carState(b, race.time, bad);
    assert.equal(cb.gear, gear, `field ${i} = ${v}`);
    assert.equal(cb.wheels[0].surface, surface, `field ${i} = ${v}`);
    assert.ok(cb.pos.every(Number.isFinite) && cb.vel.every(Number.isFinite), `field ${i} = ${v}`);
  }
  // off the wire, a value past the end of a table comes out as the table's last
  const wild = Float64Array.from(good);
  wild[SURFACE0] = 255; wild[GEAR] = 127;
  const back = decode(encodeCarMsg(race.time, wild)).rec;
  assert.equal(back[SURFACE0], SURFACE.length - 1);
  assert.equal(back[GEAR], 8);
  room.carState(b, race.time, back);
  assert.equal(cb.gear, gear, 'and a gear the car does not have is still refused');
  // the room's AI takes the car as it stands: the field runs on
  room.message(b, { type: 'away', away: true });
  run(room, 3, drive[0]);
  assert.equal(room.state, 'racing');
  for (const c of race.cars) assert.ok(c.pos.every(Number.isFinite) && Number.isFinite(c.speed), `car ${c.index}`);
});

test('an error in a race ends that race with its reason; the room stays up for the next', async () => {
  const { room, race, players, socks } = await racing();
  toGreen(room);
  race.step = () => { throw new Error('boom'); };
  tick(room);
  assert.equal(room.state, 'lobby');
  assert.equal(room.race, null);
  for (const sock of socks) {
    const tail = sock.got.filter((m) => m?.kind === KIND.JSON).map((m) => m.msg).filter((m) => m.type === 'error' || m.type === 'end');
    assert.deepEqual(tail.map((m) => m.type), ['error', 'end']);
    assert.match(tail[0].text, /stopped by an error on the server.*boom/);
  }
  room.message(players[0], { type: 'start' });
  assert.equal(room.state, 'loading', 'the next race starts');
  room.leave(players[0]); room.leave(players[1]);
});

test('a car left out of the circuit by its driver’s machine is put back by the host, and the driver gets it back there', async () => {
  const { room, race, players, socks } = await racing();
  toGreen(room);
  const [a, b] = players, ca = race.cars[a.slot], cb = race.cars[b.slot], drive = [driver(room, a), driver(room, b)];
  run(room, 3, (t) => drive.forEach((d) => d(t)));
  // a's car goes out through the barrier line and stays there: its machine never puts it back
  const sOut = ca.s, out = (t) => room.carState(a, t, pose(sOut, wallAt(sOut, 0) + 8, 0));
  run(room, 1, (t) => { out(t); drive[1](t); });
  assert.ok(ca.outside, 'out of the circuit');
  run(room, 11.5, (t) => { out(t); drive[1](t); });
  assert.ok(ca.outside && ca.remote, 'the host waits for the car’s own machine: the limit time and a little more');
  run(room, 1.5, (t) => { out(t); drive[1](t); });
  assert.ok(!ca.outside && !ca.remote && ca.aiActive, 'then takes the car and puts it back');
  assert.ok(Math.abs(track.deltaS(sOut, ca.s)) < 60 && Math.abs(ca.d) < wallAt(ca.s, ca.d >= 0 ? 0 : 1), `where it left (${track.deltaS(sOut, ca.s).toFixed(0)} m on)`);
  assert.deepEqual(handovers(socks[0]), ['you', 'host'], 'the driver is told');
  const put = said(socks[0], 'events').flatMap((m) => m.events).filter((e) => e.type === 'respawn' && e.car === ca.index);
  assert.deepEqual(put.map((e) => e.limits), [true], 'and sees the car put back by the track limits');
  // the driver's machine asks for the car: it comes back on the track, and its states count again
  room.message(a, { type: 'away', away: false });
  const back = said(socks[0], 'handover').at(-1);
  assert.equal(back.to, 'you');
  const at = track.locate(back.rec[POS], back.rec[POS + 2], null, {});
  assert.ok(Math.abs(at.d) < wallAt(at.s, at.d >= 0 ? 0 : 1), 'handed back inside the circuit');
  const again = driver(room, a), dist = ca.raceDist;
  run(room, 2, (t) => { again(t); drive[1](t); });
  assert.ok(ca.remote && ca.raceDist > dist + 100, 'and drives on');
  assert.ok(cb.remote, 'the other driver kept their car throughout');
  assert.deepEqual(handovers(socks[1]), ['you']);
});

test('a state is timed no earlier than a second before it arrives, and a car covers no more ground than a car can', async () => {
  const { room, race, players, socks } = await racing({ laps: 3 });
  toGreen(room);
  const [a, b] = players, ca = race.cars[a.slot], cb = race.cars[b.slot], drive = [driver(room, a), driver(room, b)];
  // b's machine stamps every state five seconds early
  run(room, 3, (t) => { drive[0](t); room.carState(b, t - 5, drive[1].at(t)); });
  assert.ok(race.time - cb._tNow < 1.01, `timed ${(race.time - cb._tNow).toFixed(2)} s back`);      // (a second, and the tick since)
  assert.ok(Math.abs(cb.s - drive[1].at(race.time)[S]) < 1, 'its states still count');
  // a state that cannot be the car's next is dropped, whatever it is stamped
  const honest = () => drive[1].at(race.time), s = () => honest()[S];
  const refused = (what, rec, t = race.time - 5) => {
    const was = room.raw[cb.index];
    room.carState(b, t, rec);
    assert.equal(room.raw[cb.index], was, what);
  };
  refused('300 m down the road', pose(s() + 300, drive[1].d0, 60));
  refused('a quarter of a lap on, stamped at the start', pose(s() + L / 4, drive[1].d0, 60), 0);
  refused('faster than any car', Object.assign(honest(), { [VEL]: 140, [VEL + 1]: 0, [VEL + 2]: 0 }));
  refused('a lap position that is not where the car is', Object.assign(honest(), { [S]: track.wrapS(s() + 500) }));
  refused('put back, but on round the lap', pose(s() + 300, drive[1].d0, 15, 1));
  // the lie that used to win: four states a lap, each stamped at the start
  let k = 0;
  run(room, 1.5, (t) => { drive[0](t); room.carState(b, 0, pose(((k++ % 4) * 0.25 + 0.1) * L, 0, 60)); });
  assert.equal(cb.lapsDone, 0);
  assert.ok(!cb.finished && race.finishCount === 0, 'no lap, no finish');
  assert.ok(cb.remote, 'the car is still its driver’s: honest states came less than two seconds ago');
  // put back on the track where it was, 200 m behind (its respawn count moved): that jump is taken
  const behind = pose(s() - 200, drive[1].d0, 15, 1);
  room.carState(b, race.time - 5, behind);
  assert.equal(room.raw[cb.index], behind, 'a car put back may jump back');
  assert.ok(Math.abs(track.deltaS(cb.s, behind[S])) < 1e-6);
  // the honest driver was never doubted
  assert.ok(ca.remote && Math.abs(ca.s - drive[0].at(race.time)[S]) < 1);
  assert.deepEqual(socks.map(handovers), [['you'], ['you']]);
});

test('a name keeps its letters’ marks; nothing that could upset the lobby gets through', () => {
  const room = new Room({ log: () => {} });
  const p = room.join({ send() {}, close() {}, buffered: 0 });
  const named = (name) => { room.message(p, { type: p.greeted ? 'profile' : 'hello', protocol: PROTOCOL, name }); return p.name; };
  assert.equal(named('हिन्दी'), 'हिन्दी', 'Devanagari vowel signs and virama');
  assert.equal(named('José'), 'José', 'a combining accent');
  assert.equal(named('مُحَمَّد'), 'مُحَمَّد'.normalize('NFC'), 'Arabic vowel marks');
  assert.equal(named('ไทย ก็ดี'), 'ไทย ก็ดี', 'Thai marks');
  assert.equal(named('Zoë O\'Neil-Smith Jr.'), 'Zoë O\'Neil-Smith J', 'cut at 18');
  assert.equal(named('A\u0000B\u0007C\r\n\tD'), 'ABCD', 'control characters');
  assert.equal(named('‮evil⁦ ​name‏'), 'evil name', 'direction overrides and invisible characters');
  assert.equal(named('<b onclick="x">&amp;</b>'), 'b onclickxampb', 'markup');
  assert.equal(named('́҉abc'), 'abc', 'a mark needs a letter before it; no enclosing marks');
  const zalgo = named('Z' + '̀́̂̃̄̅̆̇'.repeat(8) + 'a');
  assert.equal(zalgo, 'Z̀́̂̃a'.normalize('NFC'), 'no pile of marks on one letter');
  assert.equal(named('N'.repeat(300)).length, 18);
  const astral = named('𝒳'.repeat(40));
  assert.equal([...astral].length, 18, 'counted in characters');
  assert.ok(astral.isWellFormed(), 'no half of a character at the cut');
  for (const none of ['', '   ', '́̂', '🙂🙂', 42, null, { toString: 1 }]) { const q = room.join({ send() {}, close() {}, buffered: 0 }); room.message(q, { type: 'hello', protocol: PROTOCOL, name: none }); assert.equal(q.name, 'Driver'); }
});

// A raw connection to the race server: what it reads back (rx) and whether it is closed. A stubborn one keeps its own
// side open when the server closes the other; first: bytes in the same packet as the upgrade. (shut: the test is over)
const frame = (op, fin, body) => {
  const mask = Buffer.from([9, 8, 7, 6]), m = Buffer.from(body), n = m.length;
  for (let i = 0; i < n; i++) m[i] ^= mask[i & 3];
  const b0 = (fin ? 0x80 : 0) | op;
  return Buffer.concat([n < 126 ? Buffer.from([b0, 0x80 | n]) : Buffer.from([b0, 0x80 | 126, n >> 8, n & 255]), mask, m]);
};
const say = (msg) => frame(2, true, encodeJSON(msg));
const hello = (name, more) => say({ type: 'hello', protocol: PROTOCOL, name, ...more });
const raw = [];
async function connect(server, { stubborn = false, path = '/net', first = '' } = {}) {
  const s = net.connect({ port: server.port, host: '127.0.0.1', allowHalfOpen: stubborn }), c = { s, closed: false, rx: Buffer.alloc(0) };
  raw.push(s);
  s.on('data', (d) => { c.rx = Buffer.concat([c.rx, d]); });
  s.on('close', () => { c.closed = true; });
  s.on('error', () => {});
  s.write(Buffer.concat([Buffer.from(`GET ${path} HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n`), Buffer.from(first)]));
  await until('the handshake', () => c.rx.includes('\r\n\r\n') || c.closed);
  return c;
}
const shut = (server) => { for (const s of raw.splice(0)) s.destroy(); return server.close(); };
const times = (buf, text) => buf.toString('latin1').split(text).length - 1;

test('the WebSocket server reads a message in pieces, and drops a peer that breaks the protocol or never ends one', async () => {
  const server = await startServer({ port: 0, bind: '127.0.0.1', quiet: true });
  try {
    // an upgrade to an address that is none is refused; a hello in the same packet as the upgrade counts
    const lost = await connect(server, { path: '/net%ZZ' });
    await until('the refusal', () => lost.closed);
    const c = await connect(server, { first: hello('Early') });
    await until('the welcome', () => c.rx.includes('welcome'));
    // a hello in three frames with a ping between, one with a 16-bit length, dribbled seven bytes at a time
    const whole = Buffer.from(encodeJSON({ type: 'hello', protocol: PROTOCOL, name: 'N'.repeat(300) }));
    const pieces = Buffer.concat([frame(2, false, whole.subarray(0, 20)), frame(9, true, 'hi'), frame(0, false, whole.subarray(20, 220)), frame(0, true, whole.subarray(220))]);
    const slow = await connect(server);
    for (let i = 0; i < pieces.length; i += 7) slow.s.write(pieces.subarray(i, i + 7));
    await until('the welcome', () => slow.rx.includes('welcome'));
    assert.ok(slow.rx.includes(Buffer.from('\x8a\x02hi', 'latin1')), 'the ping is answered');
    assert.deepEqual(server.room.players.map((p) => p.name), ['Early', 'N'.repeat(18)]);
    // a frame without a mask, one over the 64 KB limit, and a message in empty frames that never ends (each would be kept until its last)
    const ping = encodeJSON({ type: 'ping', t: 1 });
    for (const [what, bytes] of [['unmasked', Buffer.concat([Buffer.from([0x82, ping.length]), ping])], ['oversize', Buffer.from([0x82, 0x80 | 127, 0, 0, 0, 0, 0, 1, 0, 1])],
      ['endless', Buffer.concat([frame(2, false, []), ...Array.from({ length: 2000 }, () => frame(0, false, []))])]]) {
      const bad = await connect(server);
      bad.s.write(bytes);
      await until(`the ${what} message to drop the connection`, () => bad.closed);
    }
    await until('their players to leave the room', () => server.room.players.length === 2);
  } finally { await shut(server); }
});

test('one player’s flood is not passed on to the others, whatever it is made of', async () => {
  const server = await startServer({ port: 0, bind: '127.0.0.1', quiet: true }), { room } = server;
  try {
    const bystander = await connect(server), flood = await connect(server);
    bystander.s.write(hello('Bystander')); flood.s.write(hello('Flood'));
    await until('both to be in', () => room.players.filter((p) => p.greeted).length === 2);
    let states = 0;
    room.carState = () => { states++; };
    const lobbies = times(bystander.rx, '"type":"lobby"');
    // two thousand of each in one go (a busy machine may take them in two seconds' worth), then a word of its own that comes through once the second is over
    flood.s.write(Buffer.concat(Array.from({ length: 2000 }, () => say({ type: 'profile' }))));
    flood.s.write(Buffer.concat(Array.from({ length: 2000 }, () => frame(2, true, encodeCarMsg(1, makeRecord())))));
    await until('the states to arrive', () => states > 0);
    await sleep(300);
    const got = times(bystander.rx, '"type":"lobby"') - lobbies;
    assert.ok(got > 0 && got <= 120, `${got} lobbies from 2000 profiles`);
    assert.ok(states <= 1200, `${states} of 2000 states taken`);
    assert.ok(!flood.closed && !bystander.closed, 'nobody is dropped for it');
    await sleep(1000);
    flood.s.write(say({ type: 'profile', name: 'Calm' }));
    await until('the player to be heard again', () => bystander.rx.includes('Calm'));
  } finally { await shut(server); }
});

test('a driver whose link stalls for four seconds keeps their place, and all they sent meanwhile counts', async () => {
  const server = await startServer({ port: 0, bind: '127.0.0.1', quiet: true }), { room } = server;
  try {
    const c = await connect(server);
    c.s.write(hello('Stalled'));
    await until('the welcome', () => c.rx.includes('welcome'));
    let states = 0, away = 0;
    room.carState = () => { states++; };
    room._away = () => { away++; };
    // TCP delivers it at once: 120 states a second, a ping a second, and the driver asking for the car back
    const held = [];
    for (let i = 0; i < 480; i++) { held.push(frame(2, true, encodeCarMsg(i / 120, makeRecord()))); if (i % 120 === 0) held.push(say({ type: 'ping', t: i })); }
    c.s.write(Buffer.concat([...held, say({ type: 'away', away: false })]));
    await until('the last of it', () => away === 1);
    assert.equal(states, 480);
    await until('the four answers', () => times(c.rx, '"type":"pong"') === 4);
    assert.ok(!c.closed);
  } finally { await shut(server); }
});

test('a peer turned away is not listened to again, and one that never says hello is let go after ten seconds', async (t) => {
  const real = globalThis.setTimeout, tenSeconds = [];
  globalThis.setTimeout = (fn, ms, ...rest) => (ms === 10000 ? { unref() { tenSeconds.push(fn); } } : real(fn, ms, ...rest));
  t.after(() => { globalThis.setTimeout = real; });
  const server = await startServer({ port: 0, bind: '127.0.0.1', quiet: true }), logs = [];
  server.room.log = (line) => logs.push(line);
  try {
    const other = await connect(server, { stubborn: true }), silent = await connect(server), player = await connect(server), refusals = () => times(other.rx, '"type":"error"');
    player.s.write(hello('Player'));
    const again = Buffer.concat(Array.from({ length: 1000 }, () => hello('Other', { protocol: PROTOCOL + 1 })));
    other.s.write(again);
    await until('the refusal', () => refusals() > 0);
    other.s.write(again);
    await sleep(200);
    assert.equal(refusals(), 1, 'one answer');
    assert.equal(logs.filter((line) => line.includes('turned away')).length, 1, 'one line in the log');
    assert.equal(tenSeconds.length, 3);
    tenSeconds.forEach((fn) => fn());
    await until('the silent one to be let go', () => silent.closed);
    assert.ok(!player.closed, 'a player who said hello stays');
    await until('both places to be free', () => server.room.players.length === 1);
    player.s.write(hello('Twice'));
    await sleep(100);
    assert.equal(server.room.players[0].name, 'Player', 'a hello counts once');
  } finally { await shut(server); }
});

test('the server holds 64 connections at most, and takes new ones as others leave', async () => {
  const server = await startServer({ port: 0, bind: '127.0.0.1', quiet: true }), { room } = server;
  const all = [];
  try {
    for (let i = 0; i < 64; i++) all.push(await connect(server));
    assert.ok(!all.some((c) => c.closed));
    const over = await connect(server);
    all.push(over);
    await until('the 65th to be refused', () => over.closed);
    all[0].s.write(frame(8, true, []));
    await until('its place to be free', () => room.players.length === 63);
    const next = await connect(server);
    all.push(next);
    next.s.write(hello('Next'));
    await until('the welcome', () => next.rx.includes('welcome'));
  } finally { await shut(server); }
});
