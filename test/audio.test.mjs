import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createAudioState, packParams } from '../src/audio/audio.js';
import { paramLayout, defaultParams, createKernel } from '../src/audio/kernel.js';
import { surroundings } from '../src/audio/surroundings.js';
import { DriveOut } from '../src/game/driveout.js';
import { OpeningRevs } from '../src/game/openingshot.js';
import { MENU_CARS } from '../src/ui/settings.js';
import { Race, carParams } from '../src/sim/race.js';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';

test('the kernel makes finite UI sound before its first parameters', () => {
  const L = paramLayout(), st = createAudioState();
  const kernel = createKernel(48000);
  kernel.event(L.EV_UI, 1, 0, 0);
  const outL = new Float32Array(256), outR = new Float32Array(256);
  kernel.process(outL, outR, 256);
  assert.ok(outL.every(Number.isFinite) && outR.every(Number.isFinite));
  assert.ok(outL.some((v) => Math.abs(v) > 1e-5), 'UI event produces audible output');

  const at = { pos: [0, 0, 0], vel: [0, 0, 0], fwd: [0, 0, -1], right: [1, 0, 0], interior: 0, nose: 0, roof: false };
  const env = { evening: 0, crowd: 0, forest: 0, wind: 0, wallL: 60, wallR: 60, reflL: 0, reflR: 0, postsL: false, postsR: false, s: 0, trackLen: 1000, rain: 0, wet: 0 };
  packParams(st, { listener: at, player: null, cars: [], env }, 1 / 60);
  kernel.setParams(st.params);
  kernel.process(outL, outR, 256);
  assert.ok(outL.every(Number.isFinite) && outR.every(Number.isFinite));
});

test('rain that starts after a dry start is heard', () => {
  const L = paramLayout(), kernel = createKernel(48000), { params } = createAudioState();
  const l = new Float32Array(128), r = new Float32Array(128);
  params[L.VOL_ENGINE] = 0; params[L.INTERIOR] = params[L.ROOF] = 1; params[L.SPEED] = 60;
  const level = (rain, wet) => {                            // dB over the last of three seconds
    params[L.RAIN] = rain; params[L.WET] = wet;
    kernel.setParams(params);
    let e = 0;
    for (let b = 0; b < 1125; b++) { kernel.process(l, r, 128); if (b >= 750) for (const x of l) e += x * x; }
    return 10 * Math.log10(e);
  };
  const dry = level(0, 0), storm = level(2.5, 1);
  assert.ok(storm > dry + 6, `a storm raises the level by ${(storm - dry).toFixed(1)} dB`);
});

test('a tab shown again leaves the audio paused while a circuit is being built', () => {
  // main.js needs a browser, so read it: what its visibilitychange handler passes to setPaused, tried on a few states
  const main = readFileSync(new URL('../src/main.js', import.meta.url), 'utf8');
  const handler = main.slice(main.indexOf("document.addEventListener('visibilitychange'"));
  const paused = new Function('document', 'app', 'return !!(' + /app\.audio\?\.setPaused\(([^;\n]+)\);/.exec(handler)[1] + ');');
  const when = (hidden, o) => paused({ hidden }, { paused: false, switching: false, ui: { screen: 'title' }, ...o });
  assert.equal(when(false, {}), false, 'the title, in view: the audio plays');
  assert.equal(when(true, {}), true);
  assert.equal(when(false, { switching: true }), true, 'back on the tab in the middle of a circuit switch');
  assert.equal(when(false, { ui: { screen: 'pause' } }), true);
  assert.equal(when(false, { paused: true }), true);
  assert.equal(when(false, { studio: { on: true } }), false, 'the menus are heard over the studio');
});

// ---- crackle
const REVS = { 10: [3000, 15000], 8: [2700, 15000], 6: [1700, 8000], 60: [2000, 9200], 80: [1900, 9000] };       // idle and most, by voice
// what is above 1.5 kHz, in steps of 2 ms
function envelope(x) {
  const c = Math.exp(-2 * Math.PI * 1500 / 48000), env = [];
  let x1 = 0, y1 = 0, y2 = 0, e = 0;
  x.forEach((v, i) => { const y = c * (y1 + v - x1), z = c * (y2 + y - y1); x1 = v; y1 = y; y2 = z; e += z * z; if (i % 96 === 95) { env.push(Math.sqrt(e)); e = 0; } });
  return env;
}
// Bursts a second: steps that stand 2.2 times over the 120 ms round them. An engine has none, a crackle has
function bursts(x) {
  const env = envelope(x);
  let n = 0, last = -9;
  for (let i = 30; i < env.length - 30; i++) if (env[i] > 2.2 * env.slice(i - 30, i + 31).sort((a, b) => a - b)[30]) { if (i - last > 4) n++; last = i; }
  return n / (x.length / 48000);
}
function heard(voice, set, seconds = 2.5, make = createKernel) {        // the engine alone, from behind the car, its first half second left out
  const L = paramLayout(), kernel = make(48000), { params } = createAudioState(), l = new Float32Array(800), r = new Float32Array(800), out = [], [idle, most] = REVS[voice];
  Object.assign(params, { [L.RUN]: 1, [L.LIVE]: 1, [L.CYLINDERS]: voice, [L.RPM_IDLE]: idle, [L.RPM_MAX]: most, [L.THROTTLE]: 1, [L.GEAR]: 1, [L.RATIO]: 4, [L.VOL_EFFECTS]: 0, [L.VOL_AMBIENCE]: 0, [L.TURBO_SPOOL]: 1 });
  for (let k = 0; k < seconds * 60; k++) { set(params, L, k, most); kernel.setParams(params); kernel.process(l, r, 800); if (k >= 30) out.push(...l); }
  assert.ok(out.every(Number.isFinite));
  return out;
}

test('traction control takes torque off without a crackle, away from the line and flat out over bumps', () => {
  for (const voice of [10, 8, 6, 60, 80]) {
    const line = heard(voice, (p, L, k, most) => { p[L.RPM] = 0.6 * most; p[L.TC] = 0.28 + 0.03 * Math.sin(k); });
    assert.equal(bursts(line), 0, `voice ${voice}, the clutch slipping on the line`);
    // (a wheel that leaves the road and lands: the cut comes and goes several times a second)
    const bumps = heard(voice, (p, L, k, most) => { p[L.RPM] = (0.85 + 0.03 * Math.sin(k / 3)) * most; p[L.TC] = k % 14 < 5 ? 0.5 : 0; });
    assert.ok(bursts(bumps) <= 0.5, `voice ${voice}, over bumps: ${bursts(bumps)} bursts a second`);
  }
});

test('under traction control the engine keeps its body: the sound between the pulses does not drop out against the peaks', () => {
  const L = paramLayout();
  for (const voice of [10, 8, 6, 60, 80]) for (const [tc, revs] of [[0.12, 0.6], [0.28, 0.6], [0.45, 0.8]]) {
    const levels = (held) => {                               // dB: the middle, and the loudest hundredth. Turned down, so that the compressor stays out of it
      const env = envelope(heard(voice, (p, _, k, most) => { p[L.VOL_MASTER] = 0.25; p[L.RPM] = revs * most * (1 + 0.01 * Math.sin(k / 7)); p[L.TC] = held && held + 0.03 * Math.sin(k); }, 1.7)).sort((a, b) => a - b);
      return [0.5, 0.99].map((q) => 20 * Math.log10(env[Math.floor(q * env.length)]));
    };
    const [free, freePeak] = levels(0), [body, peak] = levels(tc), what = `voice ${voice}, ${tc} held back`;
    assert.ok(body > free - 0.5, `${what}: the sound between the pulses ${(body - free).toFixed(1)} dB`);
    assert.ok(peak - body < freePeak - free + 3, `${what}: the peaks stand ${(peak - body).toFixed(1)} dB over it, ${(freePeak - free).toFixed(1)} without`);
  }
});

test('the floor on the road: one knock as it comes down, and a scrape for as long as it stays', () => {
  const L = paramLayout(), race = new Race({ track: getTrack('arvenne'), carCount: 1, playerSlot: 0, models: [{ class: 'lmh' }] }), car = race.player;
  const step = (n, press) => { const hits = []; let events = 0; for (let k = 0; k < n; k++) { if (press) car.vel[1] = Math.min(car.vel[1], -press); race.step(1 / 60, { steer: 0, throttle: 0.5, brake: 0 }); for (const e of race.events) if (e.type === 'bottom') { events++; if (e.hit > 0) hits.push(e.hit); } race.clearEvents(); } return { events, hits }; };
  while (race.phase !== 'racing') step(1);
  car.reset(300, 0, 75); step(30);
  assert.equal(car.floorPower, 0, 'clear of the road');
  const held = step(40, 0.25);                               // (pressed down for two thirds of a second)
  assert.ok(held.events > 8 && held.hits.length >= 1 && held.hits.length <= 4, `${held.events} events, ${held.hits.length} of them a floor coming down`);
  assert.ok(car.floorPower > 2e4, `rubbing: ${car.floorPower.toFixed(0)} W`);
  const state = createAudioState(), { params } = state, kernel = createKernel(48000), l = new Float32Array(800), r = new Float32Array(800), out = [];
  packParams(state, { listener: { interior: 0, nose: 0, roof: false }, player: car, cars: [], env: { evening: 0, crowd: 0, forest: 0, wet: 0, rain: 0 } }, 1 / 60);
  assert.ok(params[L.FLOOR] > 0.2);
  // the scrape by itself is even: no beat at the 20 events a second
  const only = createAudioState().params; Object.assign(only, { [L.LIVE]: 1, [L.VOL_AMBIENCE]: 0, [L.FLOOR]: 0.7 });
  for (let k = 0; k < 240; k++) { kernel.setParams(only); kernel.process(l, r, 800); if (k >= 45) out.push(...l); }
  const beat = new Array(10).fill(0); out.forEach((v, i) => { beat[((i / 240) | 0) % 10] += v * v; });
  const swing = Math.sqrt(Math.max(...beat) / Math.min(...beat));
  assert.ok(out.some((v) => Math.abs(v) > 0.02) && swing < 1.3, `it beats: ${swing.toFixed(2)}`);
  step(60); assert.ok(car.floorPower < 1, 'up again, silent');
});

test('an echo is as long as the place lets it be: gone at once in the open, longer between stands, longest in the studio', () => {
  const L = paramLayout();
  const left = (place) => {                                  // dB: what is heard 0.6 to 0.9 s after the engine is shut off (its own fade is over), against the engine
    const kernel = createKernel(48000), { params } = createAudioState(), l = new Float32Array(480), r = new Float32Array(480), e = [];
    Object.assign(params, { [L.RUN]: 1, [L.LIVE]: 1, [L.RPM]: 9000, [L.THROTTLE]: 1, [L.VOL_EFFECTS]: 0, [L.VOL_AMBIENCE]: 0, [L.VOL_MASTER]: 0.25 }, place);
    for (let k = 0; k < 190; k++) { if (k === 100) params[L.VOL_ENGINE] = 0; kernel.setParams(params); kernel.process(l, r, 480); e.push(l.reduce((a, x) => a + x * x, 0)); }
    const mean = (a, b) => e.slice(a, b).reduce((x, y) => x + y) / (b - a);
    return 10 * Math.log10(mean(160, 190) / mean(50, 100));
  };
  const open = left({}), street = left({ [L.FACE_L]: 20, [L.FACE_R]: 24, [L.FACEG_L]: 0.4, [L.FACEG_R]: 0.65 }), hall = left({ [L.HALL]: 1 });
  assert.ok(open < -65 && street > open + 6 && hall > street + 15, `open ${open.toFixed(0)} dB, between stands ${street.toFixed(0)}, in the hall ${hall.toFixed(0)}`);
});

test('what echoes round a circuit is where its plan puts it', async () => {
  await prepareCircuit(circuitById('spa'));
  const track = getTrack('spa'), around = surroundings(track), at = (s) => around.at(s, 0);
  const bridge = track.sOf(track.def.venue.bridges[0][0]);
  assert.ok(at(bridge).over > 0.9 && at(bridge + 40).over === 0);
  assert.ok(at(0).faceGR > 0.5 && at(0).faceR < 40 && at(0).crowd > 0.9, 'the pit building and the stands at the line');
  assert.ok(Math.abs(around.at(0, 3).faceR - at(0).faceR - 3) < 1e-6, 'three metres to the left, three further from the right');
});

test('the parameters end where the last rival does', () => {
  const L = paramLayout(); assert.equal(L.COUNT, L.RIVALS + L.RIVAL_STRIDE * L.RIVAL_COUNT);
});

test('the kernel runs on its source text alone, as the AudioWorklet gets it', () => {
  const make = new Function(`'use strict'; const paramLayout = ${paramLayout}; const defaultParams = ${defaultParams}; return ${createKernel};`)();
  assert.ok(heard(6, (p, L) => { p[L.RPM] = 6000; }, 0.7, make).some((v) => Math.abs(v) > 0.01));
});

test('the revs go from the garage to the grid without a jump', () => {
  for (const car of MENU_CARS) {
    const p = carParams(car), film = new DriveOut(p, p.wheelRadiusR), range = p.redline - p.idleRpm, st = createAudioState(), L = paramLayout();
    let last = 0, most = 0;
    while (!film.done && film.clock < 20) { film.update(1 / 60, Math.min(1, film.clock / 3)); if (film.pull > 0) most = Math.max(most, Math.abs(film.rpm - last)); last = film.rpm; }
    assert.ok(film.rpm > p.idleRpm && film.rpm < p.idleRpm + 0.4 * range, `${car.id}: the revs of first gear at ${film.speed.toFixed(0)} m/s, ${film.rpm.toFixed(0)}`);
    assert.ok(film.throttle < 0.05, 'the driver has lifted');
    for (const at of [{ rpm: p.idleRpm, speed: 0 }, { rpm: 0.7 * p.redline, speed: 45 }]) {       // on the grid, and rolling
      const revs = new OpeningRevs(film), wheels = Array.from({ length: 4 }, () => ({ onGround: false })), pl = { p, gear: 1, throttle: 0, brake: 0, aero: { trim: 1, lowDrag: 0, airBrake: 0 }, wheels, ...at };
      let now = film.rpm, t = 0;
      for (; t < 5; t += 1 / 60) {
        const heardAt = revs.update(1 / 60, pl);
        packParams(st, { listener: { pos: [0, 0, 0] }, player: pl, cars: [], env: {}, revs: heardAt }, 1 / 60);
        most = Math.max(most, Math.abs(st.params[L.RPM] - now)); now = st.params[L.RPM];
        if (!heardAt) break;
      }
      assert.ok(t > 0.4 && t < 2.5 && Math.abs(now - at.rpm) < 1, `${car.id}: after ${t.toFixed(1)} s the race's own revs`);
    }
    assert.ok(most < 0.05 * range, `${car.id}: at most ${most.toFixed(0)} rpm in one frame`);
  }
});
