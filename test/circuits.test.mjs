import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CIRCUITS } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';

test('circuits that share a survey asset decode it once', async () => {
  const [nord, n24] = ['nordschleife', 'nurburgring24h'].map((id) => CIRCUITS.find((c) => c.id === id));
  await Promise.all([prepareCircuit(nord), prepareCircuit(n24)]);
  const h = nord.env.heightfield;
  assert.equal(h.dataBytes.length, h.nx * h.ny * 2);
  assert.equal(n24.env.heightfield.dataBytes, h.dataBytes);
});
