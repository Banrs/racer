import test from 'node:test';
import assert from 'node:assert/strict';
import { rehearse } from '../src/sim/rehearse.js';
import { Race } from '../src/sim/race.js';
import { course } from './helpers.mjs';

test('a rehearsal leaves no mark on the race after it, and lets the page draw', async () => {
  const track = await course('arvenne'), models = Array(6).fill({ class: 'gt3' });
  const run = () => {
    const race = new Race({ track, carCount: 6, playerSlot: 0, models, start: 'standing', seed: 5 });
    for (let i = 0; i < 900; i++) { race.step(1 / 60, null); race.clearEvents(); }
    return race.cars.map((c) => [...c.pos, c.speed, c.p.mass, c.p.powerMax]);
  };
  const before = run();
  let rests = 0;
  await rehearse(track, models.slice(0, 1), async () => { rests++; });
  assert.ok(rests > 5, `${rests} rests`);
  assert.deepEqual(run(), before);
});
