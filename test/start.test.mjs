// The race's start types (src/sim/race.js `start`): each reaches the green and gets the whole field away.
import test from 'node:test';
import assert from 'node:assert/strict';
import { circuitById, DEFAULT_CIRCUIT } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/surveyedroad.js';
import { getTrack } from '../src/world/track.js';
import { Race } from '../src/sim/race.js';

await prepareCircuit(circuitById(DEFAULT_CIRCUIT));
const track = getTrack(DEFAULT_CIRCUIT);
const CARS = 12;
const field = (cls, opts) => new Race({ track, carCount: CARS, playerSlot: -1, models: Array(CARS).fill({ class: cls }), ...opts });
const run = (race, seconds) => { for (let f = 0; f < seconds * 60; f++) { race.step(1 / 60, null); race.clearEvents(); } };
const sound = (race) => race.cars.every((c) => c.pos.every(Number.isFinite) && Number.isFinite(c.speed));

test('the default start follows the class; an F1 field never takes a Le Mans start', () => {
  assert.equal(field('f1').start, 'standing');
  assert.equal(field('lmh').start, 'rolling');
  assert.equal(field('f1', { skipFormationLap: false }).start, 'formation');
  assert.equal(field('f1', { start: 'lemans' }).start, 'standing');
  assert.equal(field('lmh', { start: 'lemans' }).start, 'lemans');
});

for (const cls of ['f1', 'lmh']) {
  for (const start of ['standing', 'rolling', 'formation']) {
    test(`${cls}: ${start} start reaches the green and the field races away`, () => {
      const race = field(cls, { start });
      assert.equal(race.start, start);
      assert.equal(race.phase, start === 'standing' ? 'grid' : 'formation');
      if (start === 'formation') race.skipFormation();
      // (the grid's lights take up to 8 s; a rolling run-up about 20 s; a skipped formation lap lands on the grid or at the green)
      run(race, 45);
      assert.equal(race.phase, 'racing');
      assert.ok(sound(race));
      assert.ok(race.cars.every((c) => c.speed > 15), 'every car is at speed');
    });
  }
}

test('lmh: a formation lap ahead of a rolling start sets off just past the line and is a whole lap long', () => {
  const race = field('lmh', { start: 'formation' });
  const lead = race.cars[0];
  assert.ok(lead.s > 30 && lead.s < 400, `the leader starts just past the line (s = ${lead.s.toFixed(0)})`);
  assert.ok(race.timeToGreen > 60, 'most of a lap to go');
  run(race, 20);
  assert.equal(race.phase, 'formation');
});

test('lemans: the cars stand in echelon until their drivers are in, then all get away', () => {
  const race = field('lmh', { start: 'lemans' });
  assert.equal(race.phase, 'grid');
  const at = race.cars.map((c) => [c.pos[0], c.pos[2]]);
  let moved = false;                       // a car left its place before its driver's timetable ran out
  for (let f = 0; f < 40 * 60; f++) {
    race.step(1 / 60, null); race.clearEvents();
    if (race.phase !== 'racing') continue;
    race.cars.forEach((c, k) => { if (race.time < c.board.end - 0.02 && Math.hypot(c.pos[0] - at[k][0], c.pos[2] - at[k][1]) > 0.3) moved = true; });
  }
  assert.equal(race.phase, 'racing');
  assert.ok(!moved, 'no car moves before its driver is in');
  assert.ok(race.cars.every((c) => c.board.end > 4 && c.board.end < 11), 'boarding takes a few seconds');
  assert.ok(sound(race));
  assert.ok(race.cars.every((c) => c.speed > 15), 'every car is at speed');
});
