// Race roles: a host with several human cars, and a client that simulates only its own.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';
import { Room } from '../server/room.mjs';
import { makeRecord, readCar } from '../src/net/carstate.js';

await prepareCircuit(circuitById('arvenne'));
const track = getTrack('arvenne');
const CARS = 6, HUMANS = [1, 4];
const field = (opts) => new Race({ track, carCount: CARS, models: Array(CARS).fill({ class: 'f1' }), ...opts });
const run = (race, seconds, input = null) => { for (let i = 0; i < seconds * 60; i++) { race.step(1 / 60, input); race.clearEvents(); } };
const at = (car) => [...car.pos];

test('the next race on a track takes over the shape of its lines, as the first race left it', () => {
  const race = field(), line = race.line, shape = ['d', 'dMin', 'dMax', 'dl', 'k', 'grade', 'slope', 'vcurv'];
  const before = shape.map((key) => line[key].slice());
  run(race, 12);
  const next = field({ weather: 'rain' }).line;
  assert.notEqual(next, line);
  shape.forEach((key, i) => { assert.equal(next[key], line[key], key); assert.deepEqual(next[key], before[i], key); });
  assert.notEqual(next.v, line.v, 'speeds are each race\'s own');
  const lmh = field({ models: Array(CARS).fill({ class: 'lmh' }) }).line;
  assert.notDeepEqual(lmh.d, line.d, 'a wider car has a line of its own');
});

test('host: human cars turn remote at the green and stay where their driver put them', () => {
  const race = field({ role: 'host', playerSlot: -1, humanSlots: HUMANS });
  assert.equal(race.player, null);
  assert.deepEqual(race.humans.map((c) => c.index), HUMANS);
  run(race, 9);                                       // the lights go out within 8 s
  assert.equal(race.phase, 'racing');
  for (const c of race.cars) assert.equal(c.remote, c.isPlayer);
  const parked = race.humans.map(at);
  run(race, 2);
  race.humans.forEach((c, i) => assert.deepEqual(at(c), parked[i]));
  assert.ok(race.cars[0].raceDist > 20, 'the AI field races on');
});

test('host: a human car the AI takes over races again; remote states drive its timing', () => {
  const race = field({ role: 'host', playerSlot: -1, humanSlots: HUMANS });
  run(race, 9);
  const [a, b] = race.humans;
  race.takeOver(a);
  run(race, 3);
  assert.equal(a.remote, false);
  assert.ok(a.speed > 10);
  // b's driver reports it 40 m on (across the line from its grid box): the host's timing follows
  const d0 = b.raceDist;
  b.reset(b.s + 40, b.d, 50); race.remoteMoved(b, race.time);
  run(race, 0.1);
  assert.ok(Math.abs(b.raceDist - d0 - 40) < 0.01, `raceDist moved ${b.raceDist - d0}`);
  assert.equal(b.lap, 1);
});

test('client: only its own car is simulated, and only once the host hands it over', () => {
  const race = field({ role: 'client', playerSlot: HUMANS[0], humanSlots: HUMANS });
  assert.ok(race.cars.every((c) => c.remote));
  race.phase = 'racing';                              // (written from the host's snapshots in a real race)
  const before = race.cars.map(at);
  run(race, 1, { throttle: 1 });
  race.cars.forEach((c, i) => assert.deepEqual(at(c), before[i], 'nothing moves while every car is remote'));
  race.giveControl(race.player);
  run(race, 2, { throttle: 1, steer: 0, brake: 0 });
  assert.ok(race.player.speed > 5, 'the player car drives');
  race.cars.forEach((c, i) => { if (c !== race.player) assert.deepEqual(at(c), before[i]); });
  assert.equal(race.time, 0, 'the race clock is the host\'s');
});

test('contact with a remote car moves only the local one; ghost cars do not touch', () => {
  for (const ghostHumans of [false, true]) {
    const race = field({ role: 'host', playerSlot: -1, humanSlots: HUMANS, ghostHumans });
    run(race, 9);
    const human = race.humans[0], ai = race.cars[0];
    ai.reset(human.s + 1.5, human.d + 0.4, 0);          // overlapping the parked human car
    const h0 = at(human), a0 = at(ai);
    race.step(1 / 60, null);
    assert.deepEqual(at(human), h0, 'the remote car is its driver\'s to move');
    const pushed = Math.hypot(ai.pos[0] - a0[0], ai.pos[2] - a0[2]) > 0.05;
    assert.equal(pushed, !ghostHumans);
  }
});

test('every human home ends the session; one does not', () => {
  const race = field({ role: 'host', playerSlot: -1, humanSlots: HUMANS, laps: 1 });
  race.phase = 'racing';
  const [a, b] = race.humans;
  race._finish(a, 100);
  assert.equal(race.phase, 'racing');
  assert.equal(a.aiActive, true);
  race._finish(b, 101);
  assert.equal(race.phase, 'finished');
});

// Steps the race, gathering its events.
const runEvents = (race, seconds, input = null) => {
  const ev = [];
  for (let i = 0; i < seconds * 60; i++) { race.step(1 / 60, input); ev.push(...race.events); race.clearEvents(); }
  return ev;
};

test('respawn: a car put back across the line loses that crossing (no free lap)', () => {
  const race = field({ playerSlot: -1 });
  const c = race.cars[0];
  run(race, 9);
  for (let i = 0; i < 20 * 60 && !(c.crossings === 1 && c.s > 8); i++) { race.step(1 / 60, null); race.clearEvents(); }
  assert.ok(c.crossings === 1 && c.s < 40, `just past the line (s = ${c.s.toFixed(1)})`);
  // three cars parked 10 m behind it: the free spot is 28 m back, behind the line
  const s0 = c.s, base = c.line.offsetAt(s0 - 10);
  race.cars.slice(1, 4).forEach((o, k) => o.reset(s0 - 10, base + [0, 3, -3][k], 0));
  const laps = c.lapsDone;
  race.respawn(c);
  assert.ok(c.s > track.length - 50, 'respawned behind the line');
  const ev = runEvents(race, 1 / 60);
  assert.ok(c.raceDist < 100, `raceDist ${c.raceDist.toFixed(0)}`);
  ev.push(...runEvents(race, 10));
  assert.equal(c.lapsDone, laps);
  assert.ok(!ev.some((e) => e.type === 'lap' && e.car === c.index), 'no lap for crossing the line again');
});

test('host: a remote car respawned back across the line loses that crossing', () => {
  const room = new Room({ log: () => {}, name: 'respawn-test' });
  const p = room.join({ send() {}, close() {}, buffered: 0 }, { local: true });
  const race = room.race = field({ role: 'host', playerSlot: -1, humanSlots: [0] });
  room.state = 'racing'; room.raw = race.cars.map(() => null);
  p.slot = 0; p.loaded = true;
  run(race, 9);
  const b = race.cars[0];
  assert.ok(b.remote);
  // (the driver's state: the host's copy of the car still has the respawn count it had)
  const send = (ds, respawn = 0) => {
    const n = b.respawns || 0;
    b.respawns = n + respawn; b.reset(b.s + ds, b.d, 30);
    const rec = readCar(b, makeRecord());
    b.respawns = n;
    room.carState(p, race.time, rec);
    return runEvents(race, 0.1);
  };
  send(40);                                               // its driver takes it across the line from its grid box
  assert.equal(b.crossings, 1);
  send(-42, 1);                                           // and respawns back across it
  assert.equal(b.crossings, 0);
  assert.ok(b.raceDist < 0, `raceDist ${b.raceDist.toFixed(0)}`);
  const ev = send(42);
  assert.equal(b.crossings, 1);
  assert.ok(!ev.some((e) => e.type === 'lap'), 'no lap for crossing the line again');
});
