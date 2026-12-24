import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createAudioState, packParams } from '../src/audio/audio.js';
import { paramLayout, createKernel } from '../src/audio/kernel.js';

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
