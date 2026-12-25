// The RB17's active aero curve: full wings to 150 km/h, then a smooth monotone cubic Hermite lift-area curve through
// the reported 120 mph own-weight anchor (optimistically 1,280 kg, a third over its 965 kg running weight), 1,800 kg at
// 235 km/h (so by 240 km/h), and the 2,000 kg ceiling at ~253 km/h with zero downforce slope into the hold.
import test from 'node:test';
import assert from 'node:assert/strict';
import { CAR_CATALOG } from '../src/world/carassets.js';
import { carParams } from '../src/sim/race.js';
import { aeroDownforce, aeroHoldTrim, G } from '../src/sim/params.js';

const of = (id) => CAR_CATALOG.find((c) => c.id === id);
const rb17 = carParams(of('redbull_rb17')), f1 = carParams(of('ferrari_sf26'));
const kg = (p, kmh) => aeroDownforce(p, kmh / 3.6) / G;

test('RB17 smooth trim: 1,280 kg at 120 mph, 1,800 kg by 240 km/h, 2,000 kg at ~253 km/h and held', () => {
  const v120 = 120 * 0.44704 * 3.6, vTop = 253.0;
  assert.ok(Math.abs(kg(rb17, 150) - 781.5) < 0.5, 'full wing to 150 km/h');
  assert.ok(Math.abs(kg(rb17, v120) - 1280) < 0.1, 'optimistic own-weight anchor at 120 mph');
  assert.ok(kg(rb17, v120) > rb17.mass, `more than its ${rb17.mass} kg running weight at 120 mph`);
  assert.ok(Math.abs(kg(rb17, 235) - 1800) < 0.5, 'reaches 1,800 kg at 235 km/h');
  assert.ok(kg(rb17, 240) >= 1800, 'so 1,800 kg is reached before 240 km/h');
  assert.ok(Math.abs(kg(rb17, vTop) - 2000) < 1, '2,000 kg ceiling at ~253 km/h');
  assert.ok(kg(rb17, 248) > 1900 && kg(rb17, 248) < 2000, 'rising between 240 and the ceiling');
  assert.ok(Math.abs(kg(rb17, 300) - 2000) < 0.1, 'held at 2,000 kg above');
  // smooth monotone: no downforce dip, no lift-area increase, and zero downforce slope into the cap
  let prev = 0, prevCl = rb17.aero.ClA;
  for (let kmh = 150; kmh <= 330; kmh += 1) {
    const d = kg(rb17, kmh), cl = d * G / (0.5 * 1.2 * (kmh / 3.6) ** 2);
    assert.ok(d >= prev - 1e-6, `downforce rises at ${kmh} km/h`);
    assert.ok(cl <= prevCl + 1e-6, `lift area only trims at ${kmh} km/h`);
    prev = d; prevCl = cl;
  }
  assert.ok(kg(rb17, 253.2) - kg(rb17, 252.8) < 0.5, 'flattens smoothly into the cap');
  // no hard derivative jump at the 235 km/h anchor (Hermite slopes are continuous)
  const d = (x) => (kg(rb17, x + 0.5) - kg(rb17, x - 0.5));
  assert.ok(Math.abs(d(235.2) - d(234.8)) < 0.5, 'smooth through 235 km/h');
});

test('F1 corner downforce is cut to 10 % below the 4.8 m² baseline, and keeps its low-drag straight mode', () => {
  assert.equal(f1.activeAero.holdKg, null);
  assert.equal(f1.aero.ClA, 4.32, '4.8 m² less 10 %');
  assert.equal(f1.activeAero.ClALow, 3.2, 'straightline mode keeps ~26 % less downforce');
  assert.ok(Math.abs(kg(f1, 240) - kg(f1, 300) * (240 / 300) ** 2) < 0.01, 'ClA constant in corner mode');
  assert.equal(aeroHoldTrim(f1, 250 / 3.6), 0);
});
