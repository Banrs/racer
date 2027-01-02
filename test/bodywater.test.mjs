// Water on the bodywork: what stands, what runs, and what the shaders are told.
import test from 'node:test';
import assert from 'node:assert/strict';
import { PIN, AIR, WGSL_BODY_WATER } from '../src/render/bodyWater.js';
import { WGSL_WET } from '../src/render/common.js';

// Force per unit of wetted width on a cap of radius r in air moving at v, against its contact line's hold (bodyWater.js)
const pull = (r, v) => AIR * v * v / r, hold = (r) => PIN / (r * r);
const standing = (r, v) => pull(r, v) <= hold(r);

test('the faster the car, the smaller the largest bead that still stands', () => {
  const largest = (v) => { let r = 1e-5; while (r < 0.01 && standing(r, v)) r *= 1.01; return r; };
  const sizes = [5, 15, 40, 83].map(largest);
  for (let i = 1; i < sizes.length; i++) assert.ok(sizes[i] < sizes[i - 1], sizes.join(', '));
  assert.ok(sizes[3] < 2e-4, `at 300 km/h of air nothing wider than 0.4 mm stands: ${sizes[3]}`);
  assert.ok(sizes[0] > 5e-3, `at walking pace a large drop does: ${sizes[0]}`);
});

test('the shaders use the same hold and drag as the simulation', () => {
  assert.match(WGSL_BODY_WATER, /fn bodyWater\(/);
  assert.ok(WGSL_BODY_WATER.includes(`const BW_PIN = ${PIN};`) && WGSL_BODY_WATER.includes(`const BW_AIR = ${AIR};`));
});

test('a leaf packs its two numbers into one byte and gets both back', () => {
  assert.match(WGSL_WET, /fn leafParam\(passes: f32, sun: f32, d: f32\) -> f32 \{ return \(floor\(sat\(passes\) \* 15\.0 \+ 0\.5\) \* 16\.0 \+ floor\(sat\(sun\) \* 15\.0 \+ d\)\) \/ 255\.0; \}/);
  const sat = (x) => Math.min(Math.max(x, 0), 1);
  const pack = (a, b, d) => (Math.floor(sat(a) * 15 + 0.5) * 16 + Math.floor(sat(b) * 15 + d)) / 255;
  for (const a of [0, 0.3, 0.77, 1]) for (const b of [0, 0.5, 1]) for (const d of [0, 0.5, 0.99]) {
    const byte = Math.round(pack(a, b, d) * 255);
    assert.ok(byte <= 255 && Math.abs((byte >> 4) / 15 - a) <= 1 / 30 + 1e-9 && Math.abs((byte & 15) / 15 - b) <= 1 / 15 + 1e-9, `${a} ${b} ${d}`);
  }
});
