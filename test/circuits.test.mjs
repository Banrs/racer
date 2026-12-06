import { test } from 'node:test';
import { deflateRawSync } from 'node:zlib';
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

test('equal-length circuit payloads with a shared prefix keep their own data', async () => {
  for (const last of [1, 2]) {
    const mask = Buffer.alloc(64);
    mask[63] = last;
    const heightfield = { forestZ: deflateRawSync(mask, { level: 0 }).toString('base64') };
    await prepareCircuit({ env: { heightfield } });
    assert.deepEqual(heightfield.forestBytes, new Uint8Array(mask));
  }
});
