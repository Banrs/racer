// The GT3 class: the 296 at its homologated figures, without a hybrid, active aero or a balance of performance.
import test from 'node:test';
import assert from 'node:assert/strict';
import { getTrack } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';
import { makeCarParams, classParams, engineTorque, driveForceAt, aeroDrag, aeroDownforce, G } from '../src/sim/params.js';
import { createAudioState, packParams } from '../src/audio/audio.js';
import { paramLayout, createKernel } from '../src/audio/kernel.js';
import { Particles } from '../src/render/particles.js';

const track = getTrack('arvenne'), P = makeCarParams(classParams('gt3'));
const solo = (more) => new Race({ track, carCount: 1, playerSlot: 0, models: [{ class: 'gt3' }], ...more });

test('the engine makes the published 710 N m at 5,500 rpm and 600 CV at 7,250 rpm, and no more', () => {
  let torque = [0, 0], power = [0, 0];
  for (let rpm = 1000; rpm <= P.limiterRpm; rpm += 50) {
    const t = engineTorque(P, rpm), kw = t * rpm * Math.PI / 30e3;
    if (t > torque[0]) torque = [t, rpm];
    if (kw > power[0]) power = [kw, rpm];
  }
  assert.deepEqual(torque, [710, 5500]);
  assert.ok(Math.abs(power[0] - 600 * 0.7355) < 0.5 && power[1] === 7250, `${power[0].toFixed(0)} kW at ${power[1]} rpm`);
  assert.equal(P.boostPower, 0);
});

test('its level top speed is a GT3 car\'s, with sixth gear to spare', () => {
  let v = 60;
  while (driveForceAt(P, v, 0) > aeroDrag(P, v) + 0.011 * (P.mass * G + aeroDownforce(P, v))) v += 0.1;
  assert.ok(v * 3.6 > 275 && v * 3.6 < 300, `${(v * 3.6).toFixed(0)} km/h`);
  assert.ok(v / P.wheelRadiusR * P.ratios.at(-1) * 30 / Math.PI < P.redline);
});

test('there is no motor to boost with, no charge taken or made, and the wings do not move', () => {
  const race = solo({ start: 'standing' }), car = race.player;
  for (let i = 0; i < 60 * 40; i++) {
    race.step(1 / 60, { steer: 0, throttle: i % 400 < 300 ? 1 : 0, brake: i % 400 > 340 ? 0.5 : 0, handbrake: 0, boost: true }); race.clearEvents();
    assert.ok(car.motorPower === 0 && car.regenPower === 0 && car.boostLevel === 0 && !car.boostActive && car.boostEnergy === 1);
    assert.ok(car.aero.trim === 0 && car.aero.airBrake === 0 && car.aero.lowDrag === 0);
  }
});

test('its V6 is heard, for the driver and from beside the track, and nothing in the sound is not a number', () => {
  const L = paramLayout(), l = new Float32Array(256), r = new Float32Array(256);
  const race = solo(), car = race.player;
  for (let i = 0; i < 60 * 25; i++) { race.step(1 / 60, { steer: 0, throttle: 1, brake: 0 }); race.clearEvents(); }
  const env = { evening: 0, crowd: 0, forest: 0, wind: 0, wallL: 60, wallR: 60, reflL: 0, reflR: 0, postsL: false, postsR: false, s: 0, trackLen: 1000, rain: 0, wet: 0 };
  for (const inside of [true, false]) {
    const st = createAudioState(), kernel = createKernel(48000);
    st.params[L.LIVE] = 1;
    const listener = { pos: [car.pos[0] + 6, car.pos[1], car.pos[2]], vel: [0, 0, 0], fwd: [0, 0, -1], right: [1, 0, 0], interior: inside ? 1 : 0, nose: 0, roof: inside };
    let sum = 0;
    for (let b = 0; b < 200; b++) {
      packParams(st, { listener, player: inside ? car : null, cars: inside ? [] : [car], env }, 1 / 60);
      assert.ok(st.params.every(Number.isFinite), 'finite parameters');
      kernel.setParams(st.params); kernel.process(l, r, 256);
      for (const x of l) { assert.ok(Number.isFinite(x)); sum += x * x; }
    }
    assert.ok(Math.sqrt(sum / 200 / 256) > 1e-3, `${inside ? 'inside' : 'outside'}: level ${Math.sqrt(sum / 200 / 256)}`);
  }
});

test('an exhaust flame of an update that was never drawn is dropped', () => {
  const fx = new Particles(), place = () => fx.flame(0, 0, 0, 0, 0, 0, [0, 0, 1], 0.6, 1, 0.5, 0.3);
  for (let k = 0; k < 5; k++) { fx.update(1 / 60); place(); place(); }
  assert.equal(fx._flames.length, 2);
  assert.equal(fx.ne, 0);
});

for (const [car, voice] of [['the 296', 6], ['the Arête', 80]]) test(`off the throttle the gears of ${car} sing below its engine: louder, they pass for a hybrid taking charge`, () => {
  const L = paramLayout(), st = createAudioState(), kernel = createKernel(48000), l = new Float32Array(160), r = new Float32Array(160);
  Object.assign(st.params, { [L.LIVE]: 1, [L.RUN]: 1, [L.CYLINDERS]: voice, [L.RPM]: 6000, [L.RPM_IDLE]: P.idleRpm, [L.RPM_MAX]: P.limiterRpm,
    [L.GEAR]: 3, [L.RATIO]: P.gears[2], [L.SPEED]: 40, [L.INTERIOR]: 1, [L.THROTTLE]: 0 });
  const mesh = 2 * Math.PI * 100 * 17 / 48000;       // (17 teeth on third gear's pinion at 100 turns a second)
  let a = 0, b = 0, all = 0, n = 0;
  for (let k = 0; k < 900; k++) {
    kernel.setParams(st.params); kernel.process(l, r, 160);
    if (k >= 300) for (const x of l) { a += x * Math.cos(mesh * n); b += x * Math.sin(mesh * n); all += x * x; n++; }
  }
  const tone = 2 * (a * a + b * b) / n / all;
  assert.ok(all / n > 1e-7 && tone < 0.1, `the gears' note holds ${(100 * tone).toFixed(1)} % of the sound's power`);
});
