// Race roles: a host with several human cars, and a client that simulates only its own.
import { test } from 'node:test';
import { deflateRawSync } from 'node:zlib';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';

await prepareCircuit(circuitById('arvenne'));
const track = getTrack('arvenne');
const CARS = 6, HUMANS = [1, 4];
const field = (opts) => new Race({ track, carCount: CARS, models: Array(CARS).fill({ class: 'f1' }), skipFormationLap: true, ...opts });
const run = (race, seconds, input = null) => { for (let i = 0; i < seconds * 60; i++) { race.step(1 / 60, input); race.clearEvents(); } };
const at = (car) => [...car.pos];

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

test('equal-length circuit payloads with a shared prefix keep their own data', async () => {
  for (const last of [1, 2]) {
    const mask = Buffer.alloc(64);
    mask[63] = last;
    const heightfield = { forestZ: deflateRawSync(mask, { level: 0 }).toString('base64') };
    await prepareCircuit({ env: { heightfield } });
    assert.deepEqual(heightfield.forestBytes, new Uint8Array(mask));
  }
});
