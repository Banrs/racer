// The race's start types (src/sim/race.js `start`): each reaches the green and gets the whole field away.
import test from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULT_CIRCUIT } from '../src/world/circuits/index.js';
import { Race } from '../src/sim/race.js';
import { course } from './helpers.mjs';

const track = await course(DEFAULT_CIRCUIT);
const CARS = 12;
const field = (cls, opts) => new Race({ track, carCount: CARS, playerSlot: -1, models: Array(CARS).fill({ class: cls }), ...opts });
const run = (race, seconds) => { for (let f = 0; f < seconds * 60; f++) { race.step(1 / 60, null); race.clearEvents(); } };
// The field is away: racing, every car at speed, within `seconds`. `each` sees every frame.
const awayWithin = (race, seconds, each) => {
  for (let f = 0; f < seconds * 60; f++) {
    race.step(1 / 60, null); race.clearEvents(); each?.();
    if (race.phase === 'racing' && race.cars.every((c) => c.speed > 15)) return;
  }
  assert.fail(`${race.phase} after ${seconds} s, at ${race.cars.map((c) => c.speed.toFixed(1))} m/s`);
};

test('the default start follows the class; an F1 field never takes a Le Mans start', () => {
  assert.equal(field('f1').start, 'standing');
  assert.equal(field('lmh').start, 'rolling');
  assert.equal(field('lmh', { start: 'bogus' }).start, 'rolling');
  assert.equal(field('f1', { start: 'lemans' }).start, 'standing');
  assert.equal(field('lmh', { start: 'lemans' }).start, 'lemans');
  assert.equal(field('gt3').start, 'rolling');
  assert.equal(field('gt3', { start: 'lemans' }).start, 'rolling', 'a GT3 car has no doors to climb in by');
});

for (const cls of ['f1', 'lmh', 'gt3']) {
  for (const start of ['standing', 'rolling', 'formation']) {
    test(`${cls}: ${start} start reaches the green and the field races away`, () => {
      const race = field(cls, { start });
      assert.equal(race.start, start);
      assert.equal(race.phase, start === 'standing' ? 'grid' : 'formation');
      if (start === 'formation') race.skipFormation();
      // (the grid's lights take up to 8 s; a rolling run-up about 20 s; a skipped formation lap lands on the grid or at the green)
      awayWithin(race, 45);
      run(race, 3);
      assert.ok(race.cars.every((c) => c.pos.every(Number.isFinite) && c.speed > 15), 'every car stays at speed');
    });
  }
}

test('a skipped run-up is its last stretch only, so the page does not stop for it', () => {
  for (const start of ['rolling', 'formation']) {
    const race = field('lmh', { start });
    race.skipFormation();
    assert.equal(race.phase, 'racing');
    assert.ok(race.tick < 2000, `${start}: ${race.tick} steps`);
  }
});

test('lmh: a formation lap ahead of a rolling start sets off just past the line and is a whole lap long', () => {
  const race = field('lmh', { start: 'formation' });
  const lead = race.cars[0];
  assert.ok(lead.s > 30 && lead.s < 400, `the leader starts just past the line (s = ${lead.s.toFixed(0)})`);
  assert.ok(race.timeToGreen > 60, 'most of a lap to go');
  run(race, 20);
  assert.equal(race.phase, 'formation');
});

test('lemans: each door opens for its driver and is shut before the car moves; then all get away', () => {
  const race = field('lmh', { start: 'lemans' });
  assert.equal(race.phase, 'grid');
  assert.ok(race.cars.every((c) => race.doorOpen(c) === 0), 'shut while the drivers wait');
  const at = race.cars.map((c) => [c.pos[0], c.pos[2]]), open = race.cars.map(() => 0);
  awayWithin(race, 40, () => race.cars.forEach((c, k) => {
    const d = race.doorOpen(c), b = c.board;
    assert.ok(d >= 0 && d <= 1);
    open[k] = Math.max(open[k], d);
    if (race.phase !== 'racing') return;
    if (race.time < b.react + b.run - 0.3) assert.equal(d, 0, 'no door moves before its driver is there');
    if (race.time < b.end - 0.02) assert.ok(Math.hypot(c.pos[0] - at[k][0], c.pos[2] - at[k][1]) <= 0.3, 'no car moves before its driver is in');
    if (race.time >= b.end) assert.equal(d, 0, 'the door is shut when the car is free to go');
  }));
  assert.ok(open.every((d) => d === 1), 'every door opens fully');
  assert.ok(race.cars.every((c) => c.board.end > 4 && c.board.end < 11), 'boarding takes a few seconds');
  const rolling = field('lmh', { start: 'rolling' });
  assert.ok(rolling.cars.every((c) => rolling.doorOpen(c) === 0), 'no boarding outside a Le Mans start');
});

// A solo Le Mans start with the player in slot 0 (4 cars).
const lemansSolo = () => new Race({ track, carCount: 4, playerSlot: 0, models: Array(4).fill({ class: 'lmh' }), start: 'lemans' });

test('lemans: a respawn while the driver is on foot is refused', () => {
  const race = lemansSolo(), pl = race.player;
  while (race.phase !== 'racing' && race.time < 10) run(race, 0.5);
  assert.equal(race.phase, 'racing');
  const state = pl.runner.state, pos = [...pl.pos];
  const done = race.respawnPlayer();
  assert.equal(pl.runner.state, state);
  assert.deepEqual([...pl.pos], pos, 'the car stays in its place');
  assert.equal(done, false);
});

test('lemans: a car handed to the AI while its driver climbs in waits for them, then drives off from where it stood', () => {
  const race = lemansSolo(), pl = race.player, at = [pl.pos[0], pl.pos[2]];
  let handed = false;
  for (let f = 0; f < 60 * 60 && pl.runner?.state !== 'away'; f++) {
    race.step(1 / 60, null); race.clearEvents();
    if (!handed && pl.runner.state === 'enter') { pl.board.enter = 6; race.takeOver(pl); handed = true; }
    assert.ok(Math.hypot(pl.pos[0] - at[0], pl.pos[2] - at[1]) < 0.3, 'the car stands until its driver is in');
  }
  assert.ok(handed && pl.runner.state === 'away');
  race.step(1 / 60, null);
  assert.ok(pl.speed < 1 && Math.hypot(pl.pos[0] - at[0], pl.pos[2] - at[1]) < 0.3, 'and is not put back on the road');
  run(race, 8);
  assert.ok(pl.speed > 15, `away at ${pl.speed.toFixed(1)} m/s`);
});

test('lemans: a jump start just before the lights go out ends the session with no green', () => {
  const race = lemansSolo(), phases = [];
  let green = false;
  for (let f = 0; f < 12 * 60 && race.phase !== 'finished'; f++) {
    const go = race.phase === 'grid' && race._gridElapsed > race._lightsOut - 1;
    race.step(1 / 60, go ? { throttle: 1, steer: 0, brake: 0 } : null);
    for (const e of race.events) { if (e.type === 'phase') phases.push(e.phase); if (e.type === 'green') green = true; }
    race.clearEvents();
  }
  assert.ok(race.player.disqualified);
  assert.deepEqual(phases, ['finished']);
  assert.ok(!green);
});

test('a full formation lap rolls to a stop in the original box', () => {
  const race = field('f1', { carCount: 1, start: 'formation' }), c = race.cars[0];
  const grid = c.pos.slice();
  let frames = 0;
  while (race.phase === 'formation' && frames++ < 60 * 360) {
    const v = c.speed;
    run(race, 1 / 60);
    assert.ok(Math.abs(v - c.speed) < 0.1, 'no sudden stop or lurch');
  }
  assert.equal(race.phase, 'grid');
  assert.equal(c.speed, 0);
  assert.deepEqual(c.pos, grid);
});
