// Unit tests for PR #2 physics, F1 200 kW MGU-K, FIA straight mode, RB17 low-drag hysteresis, per-class aids, and AI pace.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { CIRCUITS, circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import * as paramsMod from '../src/sim/params.js';
import { Car, makeRenderState } from '../src/sim/vehicle.js';
import { aidsConfig, AID_PRESETS } from '../src/sim/aids.js';
import { Race } from '../src/sim/race.js';

const { G, WEATHER_GRIP, F1_2030, classParams, makeCarParams, aeroDownforce, aeroClA } = paramsMod;

for (const def of CIRCUITS) await prepareCircuit(def);
const tracks = new Map(CIRCUITS.map((def) => [def.id, getTrack(def.id)]));

const DT = 1 / 360;

function makeHumanCar(track, cls, s, speed, assists = {}) {
  const p = makeCarParams(...classParams(cls));
  const car = new Car(track, p, 0);
  car.aiActive = false;
  car.assists = { abs: 2, tc: 2, sc: 1, steerHelp: 0, autoGears: true, autoBoost: false, ...assists };
  car.reset(s, 0, speed);
  car.input = { steer: 0, keyboardSteer: false, throttle: 0, brake: 0, handbrake: 0, boost: false, straightHit: false };
  return car;
}

function stepCar(car, seconds) {
  const steps = Math.round(seconds / DT);
  for (let i = 0; i < steps; i++) car.step(DT);
}

test('unified slick, real v^2 RB17 aero, and F1_2030 locked specifications', () => {
  assert.equal(paramsMod.QUALIFYING_SETUP, undefined, 'QUALIFYING_SETUP split removed');
  assert.deepEqual(classParams('lmh'), classParams('lmh', 'qualifying'), 'classParams ignores obsolete setup arg');

  const lmh = makeCarParams(...classParams('lmh'));
  assert.equal(lmh.activeAero.holdKg ?? null, null, 'no holdKg cap on RB17 active aero');
  assert.equal(lmh.aero.diffuserAssistClA ?? null, null, 'no diffuserAssistClA bloat');

  const df240 = aeroDownforce(lmh, 240 / 3.6);
  const df240Kg = df240 / G;
  assert.ok(df240Kg >= 1900 && df240Kg <= 2100, `RB17 downforce @ 240 km/h = ${df240Kg.toFixed(1)} kg`);

  const ld = lmh.aero.ClA / lmh.aero.CdA;
  assert.ok(ld > 5.0, `closed-wheel L/D = ${ld.toFixed(2)} > 5.0`);

  const df300 = aeroDownforce(lmh, 300 / 3.6);
  const expectedRatio = (300 / 240) ** 2;
  assert.ok(Math.abs(df300 / df240 - expectedRatio) < 1e-9, 'aeroDownforce scales strictly as v^2');
  assert.equal(aeroClA(lmh, 0), lmh.aero.ClA, 'corner trim uses base ClA without speed hold');

  const f1 = makeCarParams(...classParams('f1'));
  assert.equal(f1.mass, 700);
  assert.equal(f1.wheelbase, 3.40);
  assert.equal(f1.redline, 15000);
  assert.equal(f1.boostPower, 200e3);
  assert.equal(f1.autoBoostPower, 100e3);
  assert.equal(F1_2030.wheelbase, 3.40);
  assert.equal(F1_2030.redline, 15000);
  assert.equal(F1_2030.boostPower, 200e3);
  assert.equal(F1_2030.autoBoostPower, 100e3);
});

test('F1 200 kW MGU-K: 100 kW nominal PU does not drain store, P2P sets overtake=2, idle never reports overtake=1', () => {
  const track = tracks.get('sarthe');
  const car = makeHumanCar(track, 'f1', 4450, 220 / 3.6, { autoBoost: false });
  const renderOut = makeRenderState();

  // 1. Nominal 100 kW PU on full throttle without Push-to-Pass (autoBoost: false)
  car.input.throttle = 1;
  car.input.boost = false;
  stepCar(car, 1.0);
  assert.equal(car.boostEnergy, 1, '100 kW nominal PU never drains boostEnergy');
  assert.ok(car.motorPower > 90e3 && car.motorPower < 110e3, `nominal MGU-K ~100 kW (got ${(car.motorPower / 1e3).toFixed(1)} kW)`);
  assert.equal(car.boostActive, false);
  assert.equal(car.overtake, 0);
  assert.equal(car.sampleRender(1, renderOut).overtake, 0);

  // 2. Hold Shift (input.boost = true): deploys +100 kW P2P (200 kW total), drains store, sets overtake = 2
  car.input.boost = true;
  stepCar(car, 0.5);
  assert.ok(car.boostEnergy < 1, `P2P drains energy store (boostEnergy=${car.boostEnergy.toFixed(4)})`);
  assert.ok(car.motorPower > 175e3 && car.motorPower <= 205e3, `200 kW combined MGU-K (got ${(car.motorPower / 1e3).toFixed(1)} kW)`);
  assert.equal(car.boostActive, true);
  assert.equal(car.overtake, 2);
  assert.equal(car.sampleRender(1, renderOut).overtake, 2);

  // 3. Idle F1 cars never report overtake = 1
  car.input.boost = false;
  car.input.throttle = 0;
  stepCar(car, 0.25);
  assert.equal(car.overtake, 0);
  assert.equal(car.boostActive, false);

  const race = new Race({
    track: tracks.get('arvenne'), carCount: 4, playerSlot: 0,
    models: Array(4).fill({ class: 'f1' }), start: 'standing', assists: { autoBoost: false }, seed: 7,
  });
  for (let i = 0; i < 60; i++) {
    race.step(1 / 60, { throttle: 0, brake: 0, steer: 0, boost: false });
    race.clearEvents();
    for (const c of race.cars) {
      assert.notEqual(c.overtake, 1, 'idle/grid F1 car must never report overtake === 1');
      assert.ok(c.overtake === 0 || c.overtake === 2);
    }
  }
});

test('all 5 circuits define valid dry and drying (lowGrip) straight-mode zones', () => {
  const expectedIds = ['spa', 'arvenne', 'sarthe', 'nordschleife', 'nurburgring24h'];
  for (const id of expectedIds) {
    const track = tracks.get(id);
    const zones = track.def.straightModeZones;
    assert.ok(Array.isArray(zones) && zones.length >= 2, `${id} has straightModeZones`);

    let dryCount = 0, lowGripCount = 0;
    for (const z of zones) {
      const midDry = z.start <= z.end ? 0.5 * (z.start + z.end) : track.wrapS(z.start + 20);
      assert.equal(track.straightModeAt(midDry, false), z, `${id} dry zone active at s=${midDry.toFixed(1)}`);
      dryCount++;
      if (z.lowGripStart === null) {
        assert.equal(track.straightModeAt(midDry, true), null, `${id} lowGripStart: null omits zone in drying conditions`);
      } else {
        const ls = z.lowGripStart ?? z.start;
        const le = z.lowGripEnd ?? z.end;
        const midLow = ls <= le ? 0.5 * (ls + le) : track.wrapS(ls + 20);
        assert.equal(track.straightModeAt(midLow, true), z, `${id} lowGrip zone active at s=${midLow.toFixed(1)}`);
        lowGripCount++;
      }
    }
    assert.ok(dryCount >= 2 && lowGripCount >= 1, `${id} has valid dry (${dryCount}) and lowGrip (${lowGripCount}) zones`);
  }
});

test('F1 Straight Mode per-zone toggle, brake/lift/exit close, Race.step single-consume, and rain disable', () => {
  const spa = tracks.get('spa'); // A3 Kemmel zone: dry [1359, 2373), lowGrip [1667, 2373)
  const car = makeHumanCar(spa, 'f1', 1700, 240 / 3.6);
  const renderOut = makeRenderState();

  car.input.throttle = 1;
  car.step(DT);
  assert.equal(car.aero.zoneAvailable, 1);
  assert.equal(car.aero.straightMode, 0);
  assert.equal(car.sampleRender(1, renderOut).aero.zoneAvailable, 1);

  // Toggle ON with straightHit
  car.input.straightHit = true;
  stepCar(car, 0.25);
  assert.equal(car.input.straightHit, false, 'straightHit edge consumed');
  assert.equal(car.aero.straightMode, 1);
  assert.ok(car.aero.trim > 0.85, `straight mode opens flaps (trim=${car.aero.trim.toFixed(3)})`);

  // Second straightHit toggles OFF
  car.input.straightHit = true;
  car.step(DT);
  assert.equal(car.aero.straightMode, 0);

  // Re-open then close on brake
  car.input.straightHit = true;
  car.step(DT);
  assert.equal(car.aero.straightMode, 1);
  car.input.brake = 0.2;
  car.step(DT);
  assert.equal(car.aero.straightMode, 0, 'braking closes straight mode immediately');

  // Re-open then close on throttle lift (< 0.85)
  car.input.brake = 0;
  car.input.throttle = 1;
  car.input.straightHit = true;
  car.step(DT);
  assert.equal(car.aero.straightMode, 1);
  car.input.throttle = 0.5;
  car.step(DT);
  assert.equal(car.aero.straightMode, 0, 'lifting below 0.85 closes straight mode');

  // Re-open then close upon leaving the zone
  car.input.throttle = 1;
  car.input.straightHit = true;
  car.step(DT);
  assert.equal(car.aero.straightMode, 1);
  car.s = 2380; // past Kemmel end (2373)
  car.step(DT);
  assert.equal(car.aero.zoneAvailable, 0);
  assert.equal(car.aero.straightMode, 0, 'leaving zone closes straight mode');

  // Rain (grip = 0.78) disables straight mode zones completely
  car.reset(1700, 0, 240 / 3.6);
  car.p.tire.mu = car.p.dryTireMu * WEATHER_GRIP.rain;
  car.input.throttle = 1;
  car.input.straightHit = true;
  car.step(DT);
  assert.equal(car.aero.zoneAvailable, 0, 'rain disables zoneAvailable');
  assert.equal(car.aero.straightMode, 0, 'rain blocks straightMode activation');

  // Race.step consumes straightHit once across multiple 360 Hz substeps per frame
  const race = new Race({
    track: spa, carCount: 2, playerSlot: 0,
    models: [{ class: 'f1' }, { class: 'f1' }], flyingStart: { distance: 1200 }, seed: 11,
  });
  const pl = race.player;
  pl.reset(1700, 0, 240 / 3.6);
  race.step(1 / 30, { throttle: 1, brake: 0, steer: 0, straightHit: true });
  assert.equal(pl.aero.zoneAvailable, 1);
  assert.equal(pl.aero.straightMode, 1, 'multi-substep Race.step toggles straight mode once');
});

test('RB17 straight-line low-drag hysteresis holds through 40-100 ms steering taps and exits on braking', () => {
  const sarthe = tracks.get('sarthe');
  for (const steerHelp of [1, 2]) {
    const car = makeHumanCar(sarthe, 'lmh', 4450, 285 / 3.6, { steerHelp });
    car.input.keyboardSteer = true;
    car.input.throttle = 1;
    stepCar(car, 0.9);
    assert.ok(car.speed * 3.6 > 280, `speed ${(car.speed * 3.6).toFixed(1)} km/h > 280`);
    assert.ok(car.aero.lowDrag > 0.9, `entered low-drag (steerHelp=${steerHelp}, lowDrag=${car.aero.lowDrag.toFixed(3)})`);

    let minLD = car.aero.lowDrag;
    // 40 ms full-lock tap + recovery
    car.input.steer = 1;
    stepCar(car, 0.04);
    car.input.steer = 0;
    for (let i = 0; i < 90; i++) { car.step(DT); minLD = Math.min(minLD, car.aero.lowDrag); }

    // 100 ms lane-adjustment tap + recovery
    car.input.steer = -0.25;
    stepCar(car, 0.10);
    car.input.steer = 0;
    for (let i = 0; i < 90; i++) { car.step(DT); minLD = Math.min(minLD, car.aero.lowDrag); }
    assert.ok(minLD > 0.9, `steerHelp=${steerHelp} stayed in low-drag during 40-100 ms taps (min=${minLD.toFixed(3)})`);

    // Immediate exit on braking
    car.input.throttle = 0;
    car.input.brake = 0.5;
    car.step(DT);
    assert.equal(car.aero.straightMode, 0, 'braking immediately clears straightMode');
    stepCar(car, 0.3);
    assert.ok(car.aero.lowDrag < 0.2, `lowDrag drops quickly on braking (got ${car.aero.lowDrag.toFixed(3)})`);
  }
});

test('per-class aidsConfig, F1 & RB17 Legend AI clean laps, and audio kernel gear sync', async () => {
  const f1Aids = aidsConfig('f1');
  const lmhAids = aidsConfig('lmh');
  assert.notDeepEqual(f1Aids, lmhAids, 'f1 and lmh have distinct tuned aidsConfig tables');
  for (const cfg of [f1Aids, lmhAids]) {
    for (const key of ['steer', 'tc', 'abs', 'sc']) {
      assert.equal(cfg[key][0], null);
      assert.ok(cfg[key][1] && cfg[key][2], `${key} has Medium and Full levels`);
    }
  }
  assert.deepEqual(Object.keys(AID_PRESETS), ['off', 'medium', 'full']);

  // Legend AI clean lap on Val d'Arvenne for both F1 and RB17
  const arvenne = tracks.get('arvenne');
  const lapTimes = {};
  for (const cls of ['f1', 'lmh']) {
    const race = new Race({
      track: arvenne, carCount: 1, playerSlot: -1,
      models: [{ class: cls }], difficulty: 1.0, entries: [{ skill: 1.0, aggression: 0.5 }],
      flyingStart: { distance: 400 }, laps: 1, seed: 42,
    });
    const car = race.cars[0];
    let frames = 0, offTrackFrames = 0, spinFrames = 0;
    while (car.lapsDone < 1 && frames < 60 * 95) {
      race.step(1 / 60, null);
      race.clearEvents();
      frames++;
      assert.ok(car.pos.every(Number.isFinite) && Number.isFinite(car.speed), `${cls} finite kinematics`);
      if (car.offTrack >= 3) offTrackFrames++;
      if (car.speed > 10 && Math.abs(car.lateralSpeed) > Math.abs(car.forwardSpeed)) spinFrames++;
    }
    assert.equal(car.lapsDone, 1, `${cls} Legend AI completed 1 clean lap`);
    assert.equal(offTrackFrames, 0, `${cls} Legend AI stayed on track (offTrackFrames=${offTrackFrames})`);
    assert.equal(spinFrames, 0, `${cls} Legend AI never spun (spinFrames=${spinFrames})`);
    lapTimes[cls] = car.lastLap;
  }
  assert.ok(Math.abs(lapTimes.f1 - lapTimes.lmh) < 3.0,
    `F1 (${lapTimes.f1.toFixed(2)}s) and RB17 (${lapTimes.lmh.toFixed(2)}s) Legend AI pace within 3s`);

  // Audio kernel GEARS / V8_GEARS match params.js gears
  const kernelSrc = await fs.readFile(new URL('../src/audio/kernel.js', import.meta.url), 'utf8');
  const parseArray = (name) => {
    const m = kernelSrc.match(new RegExp(`const\\s+${name}\\s*=\\s*new\\s+Float64Array\\(\\[([^\\]]+)\\]\\)`));
    assert.ok(m, `found ${name} in src/audio/kernel.js`);
    return m[1].split(',').map((s) => Number(s.trim()));
  };
  assert.deepEqual(parseArray('GEARS'), makeCarParams(...classParams('lmh')).gears, 'audio GEARS matches LMH/RB17 gears');
  assert.deepEqual(parseArray('V8_GEARS'), F1_2030.gears, 'audio V8_GEARS matches F1_2030.gears');
});
