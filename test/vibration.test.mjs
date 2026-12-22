// The gamepad's motors (game/vibration.js): what is felt, for how long, and that they stop.
import test from 'node:test';
import assert from 'node:assert/strict';
import { Vibration } from '../src/game/vibration.js';

const wheel = (o = {}) => ({ contact: true, slipRatio: 0, slip: 0.3, ...o });
const car = (o = {}) => ({ speed: 60, gear: 5, kerbRumble: 0, offTrack: 0, absActive: false, p: { mass: 1000 }, wheels: [wheel(), wheel(), wheel(), wheel()], ...o });
function pad(answer = () => Promise.resolve('complete')) {
  const orders = [], p = { stops: 0, orders, vibrationActuator: { playEffect(kind, o) { orders.push({ kind, ...o }); return answer(); }, reset() { p.stops++; return Promise.resolve('complete'); } } };
  return p;
}
const run = (v, c, p, seconds) => { for (let t = 0; t < seconds; t += 1 / 60) v.update(1 / 60, c, p); };
const most = (p, k) => Math.max(0, ...p.orders.map((o) => o[k]));

test('a smooth road at speed is not felt', () => {
  const v = new Vibration(), p = pad();
  run(v, car(), p, 1);
  assert.equal(p.orders.length, 0);
});
test('a kerb is felt while the car is on it, in orders that overlap, and stops with it', () => {
  const v = new Vibration(), p = pad();
  run(v, car({ kerbRumble: 0.8 }), p, 1);
  assert.ok(p.orders.length >= 14 && p.orders.length <= 21, `${p.orders.length} orders in a second`);
  for (const o of p.orders) { assert.equal(o.kind, 'dual-rumble'); assert.ok(o.strongMagnitude > 0.3 && o.strongMagnitude <= 1 && o.duration > 70); }
  run(v, car(), p, 0.2);
  assert.equal(p.stops, 1);
});
test('a locked or spinning wheel, a slide and the ABS go to the light motor', () => {
  for (const c of [car({ wheels: [wheel({ slipRatio: -0.9 }), wheel(), wheel(), wheel()] }), car({ wheels: [wheel(), wheel(), wheel({ slip: 2.4 }), wheel()] }), car({ absActive: true })]) {
    const v = new Vibration(), p = pad();
    run(v, c, p, 0.5);
    assert.ok(most(p, 'weakMagnitude') > 0.2); assert.ok(most(p, 'strongMagnitude') < 0.05);
  }
});
test('a knock is stronger the harder it is and dies away; other cars’ knocks are not felt', () => {
  const felt = (e) => { const v = new Vibration(), p = pad(), c = car(); v.feel(e, c, 2); run(v, c, p, 2); return p; };
  const soft = felt({ type: 'wallHit', car: 2, speed: 2 }), hard = felt({ type: 'collision', a: 0, b: 2, impulse: 9000 });
  assert.ok(most(hard, 'strongMagnitude') > most(soft, 'strongMagnitude') && most(soft, 'strongMagnitude') > 0.1);
  assert.equal(hard.stops, 1);
  assert.equal(felt({ type: 'collision', a: 0, b: 1, impulse: 9000 }).orders.length, 0);
});
test('a gear change ticks once', () => {
  const v = new Vibration(), p = pad(), c = car();
  run(v, c, p, 0.5); c.gear = 6; run(v, c, p, 0.5);
  assert.ok(p.orders.length >= 1 && p.orders.length <= 4, String(p.orders.length)); assert.equal(p.stops, 1);
});
test('taking the pad away (a pause, a menu, the setting) stops the motors at once', () => {
  const v = new Vibration(), p = pad();
  run(v, car({ kerbRumble: 1 }), p, 0.3); v.update(1 / 60, car({ kerbRumble: 1 }), null);
  assert.equal(p.stops, 1);
});
test('a pad without motors, or one that refuses an order, does no harm', async () => {
  const v = new Vibration();
  run(v, car({ kerbRumble: 1 }), {}, 0.2); run(v, car({ kerbRumble: 1 }), { vibrationActuator: null }, 0.2);
  run(v, car({ kerbRumble: 1 }), pad(() => Promise.reject(new Error('gone'))), 0.2);
  await new Promise((r) => setTimeout(r, 5));
});
