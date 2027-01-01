import { test } from 'node:test';
import assert from 'node:assert/strict';
import { RaceControl } from '../src/game/signals.js';

const track = { frame: () => ({ hw: 6, edgeShift: 0, x: 0, z: 0, lx: 1, lz: 0 }), wrapS: x => (x + 2000) % 2000,
  deltaS: (x, y) => (y - x + 3000) % 2000 - 1000 };
function race() {
  const player = { s: 1950, speed: 62, raceDist: 1950 };
  const car = { s: 25, d: 5.5, speed: 2, topSpeed: 72, raceDist: 2025, ai: { across: 1 }, p: { width: 2 } };
  const rc = new RaceControl([900, 500, 1300, 1850, 100]);
  const r = { track, player, cars: [player, car], phase: 'racing', time: 40 };
  function check(flag, word) {
    assert.equal(rc.update(r), flag);
    if (word !== undefined) assert.equal(rc.words[0], word);
  }
  return { r, player, car, check };
}

test('a yellow wraps across the line, clears downstream and leaves distant panels alone', () => {
  const { r, player, car, check } = race();
  const first = (2 << 6) | (1 << 8);
  check('YELLOW', first);
  player.s = 100; check('GREEN', first);
  player.s = 1210; check('', first);
  const stopped = { ...car, s: 310, d: 1 };
  r.cars.push(stopped);
  player.s = 80; check('DOUBLE YELLOW', (2 << 6) | (3 << 8) | (1 << 2));
  car.ghost = 1;
  player.s = 1970; check('GREEN');
  stopped.speed = 18;
  r.time += 7; check('', 0);
});

test('a sideways car can block a lane on an asymmetric road and a remote car can be safely in the pits', () => {
  const { r, car, check } = race();
  r.track = { ...track, frame: () => ({ ...track.frame(), edgeShift: 2 }) };
  car.d = 7.5; check('YELLOW');
  car.ai.across = 2.4; check('DOUBLE YELLOW');
  Object.assign(car, { index: 1, remote: true, topSpeed: 0, speed: 35, d: 0, pos: [11, 0, 0] });
  check('GREEN');
  car.speed = 0; r.time += 7;
  r.track.surveyRoad = { pitAt: () => true };
  check('', 0);
  car.pos[0] = 0; check('DOUBLE YELLOW');
});

test('a short approach warns the previous sector, never warns about the grid or a recovery ghost', () => {
  const { r, player, car, check } = race();
  player.s = 1730; car.s = 1910;
  check('YELLOW', (2 << 4) | (2 << 6) | (1 << 8));
  r.time += 9;
  for (const inactive of [{ topSpeed: 12 }, { ghost: 1.2 }, { d: 12 }, { outside: true }, { disqualified: true }]) {
    r.cars[1] = { ...car, ...inactive };
    check('', 0);
  }
  r.phase = 'grid'; r.cars[1] = car;
  check('', 0);
});

test('blue is personal, and the chequered signal follows the player even in a timed race', () => {
  const { r, player, car, check } = race();
  Object.assign(car, { s: 1935, speed: 74, raceDist: 1935 });
  check('', 0);
  car.raceDist += 2000; check('BLUE', 0);
  car.finished = r.flagged = true; check('');
  player.finished = true; check('FINISH');
});

test('packed light indices cross vector and word boundaries', () => {
  const { r, car } = race(), rc = new RaceControl(Array.from({ length: 128 }, (_, i) => i * 350));
  r.track = { ...track, wrapS: x => (x + 44800) % 44800 };
  car.s = 63 * 350 + 280;
  rc.update(r);
  assert.equal(rc.words[3], 0x80000000);
  assert.equal(rc.words[4], 1);
});
