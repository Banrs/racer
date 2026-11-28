// A network race end to end: the server, and two bot drivers (one on a laggy link) racing through it.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { startServer } from '../server/server.mjs';
import { startBot, autoHost } from '../tools/bots.mjs';
import { Room } from '../server/room.mjs';
import { PROTOCOL } from '../src/net/protocol.js';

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
