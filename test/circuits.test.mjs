import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CIRCUITS } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';

test('all 5 circuits prepare, build valid tracks, and step a Race cleanly', async () => {
  assert.equal(CIRCUITS.length, 5);
  for (const def of CIRCUITS) {
    await prepareCircuit(def);
    const track = getTrack(def.id);
    assert.ok(track.length > 1000, `${def.id} length ${track.length}`);
    const race = new Race({ track, carCount: 4, playerSlot: -1, models: Array(4).fill({ class: 'lmh' }), skipFormationLap: true });
    race.step(0.05, null);
    race.clearEvents();
    assert.ok(race.cars.every((c) => c.pos.every(Number.isFinite) && Number.isFinite(c.speed)), `${def.id} finite state`);
  }
});

test('circuits that share a survey asset decode it once', async () => {
  const [nord, n24] = ['nordschleife', 'nurburgring24h'].map((id) => CIRCUITS.find((c) => c.id === id));
  await Promise.all([prepareCircuit(nord), prepareCircuit(n24)]);
  const h = nord.env.heightfield;
  assert.equal(h.dataBytes.length, h.nx * h.ny * 2);
  assert.equal(n24.env.heightfield.dataBytes, h.dataBytes);
});
