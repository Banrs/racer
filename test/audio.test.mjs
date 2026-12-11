import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createAudioState, packParams } from '../src/audio/audio.js';
import { paramLayout, createKernel } from '../src/audio/kernel.js';
import { F1_2030, makeCarParams } from '../src/sim/params.js';

test('audio state defaults match kernel defaults and kernel produces finite UI audio without prior setParams', () => {
  const L = paramLayout();
  const st = createAudioState();
  assert.equal(st.params[L.VOL_MASTER], Math.fround(0.8));
  assert.equal(st.params[L.VOL_ENGINE], 1);
  assert.equal(st.params[L.VOL_EFFECTS], 1);
  assert.equal(st.params[L.VOL_AMBIENCE], 1);
  assert.equal(st.params[L.LIVE], 1);
  assert.equal(st.params[L.WALL_L], 60);
  assert.equal(st.params[L.WALL_R], 60);

  const kernel = createKernel(48000);
  kernel.event(L.EV_UI, 1, 0, 0);
  const outL = new Float32Array(256), outR = new Float32Array(256);
  kernel.process(outL, outR, 256);
  assert.ok(outL.every(Number.isFinite) && outR.every(Number.isFinite));
  assert.ok(outL.some((v) => Math.abs(v) > 1e-5), 'UI event produces audible output');

  packParams(st, {}, 1 / 60);
  kernel.setParams(st.params);
  kernel.process(outL, outR, 256);
  assert.ok(outL.every(Number.isFinite) && outR.every(Number.isFinite));
});

test('audio kernel gear ratios match sim/params.js for LMH and F1', () => {
  const src = readFileSync(new URL('../src/audio/kernel.js', import.meta.url), 'utf8');
  const readArr = (name) => JSON.parse('[' + src.match(new RegExp(`const ${name} = new Float64Array\\(\\[([^\\]]+)\\]`))[1] + ']');
  assert.deepEqual(readArr('GEARS'), makeCarParams().gears);
  assert.deepEqual(readArr('V8_GEARS'), F1_2030.gears);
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
});
