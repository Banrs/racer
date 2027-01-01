import test from 'node:test';
import assert from 'node:assert/strict';
import { AutoQuality, FramePacer, applyTier, configureScale, sceneScale, outputRatio } from '../src/render/quality.js';
import { Studio } from '../src/game/studio.js';

test('the drive out keeps changes to motion blur and the graphics preset made in the garage', () => {
  const renderer = { setQuality() {}, setRoom() {}, post: {} };
  const app = { renderer, cars: {}, ui: { settings: {} } };
  const studio = app.studio = new Studio(app);
  for (const [tier, motionBlur, expected] of [['low', true, false], ['medium', true, true], ['high', false, false]]) {
    studio.on = true; studio.kept = { blur: !expected };
    app.ui.settings.motionBlur = motionBlur;
    applyTier(app, tier);
    studio.hide();
    assert.equal(renderer.post.motionBlur, expected);
  }
});

test('fixed scales honour the selection exactly within the preset budget', () => {
  const app = { ui: { settings: { quality: 'medium', renderScale: 0.67 } } };
  configureScale(app);
  assert.equal(sceneScale(app, 1920, 1080), 0.67);
  assert.equal(sceneScale(app, 3840, 2160), 0.6 * 0.67);
  app.ui.settings.quality = 'low';
  configureScale(app);
  assert.equal(sceneScale(app, 1920, 1080), 0.75 * 0.67);
  app.ui.settings.quality = 'auto';
  configureScale(app);
  assert.equal(sceneScale(app, 1920, 1080), 0.65);
});

test('queue service excludes the time waiting for an older frame', () => {
  const pacer = new FramePacer();
  pacer.submit(100, 102);
  pacer.submit(108, 110);
  assert.equal(pacer.complete(102, 119), 17);
  assert.equal(pacer.inflight, 1);
  assert.equal(pacer.complete(110, 136), 17);
  assert.equal(pacer.inflight, 0);
  pacer.submit(144, 146);
  assert.equal(pacer.complete(146, 163), 17);
  assert.equal(pacer.service, 17);
});

test('frame launches drain excess overlap and advance on an empty queue or late timer', () => {
  const pacer = new FramePacer();
  pacer.submit(100, 102);
  pacer.submit(107, 109);
  pacer.complete(102, 118);
  assert.ok(pacer.due() > 107 + 16 && pacer.due() < 134 - 2);
  pacer.complete(109, 134);
  pacer.submit(135, 137);
  const due = pacer.due();
  assert.ok(due < 135 + 16 && due > 135 + 7);
  for (let i = 0; i < 100; i++) pacer.woke(due, due + 700);
  assert.ok(due - pacer.due() <= 4 && pacer.due() < due - 3);
  pacer.complete(137, 1200);
  assert.ok(pacer.service < 30 && pacer.deviation < 3);
});

function setup({ hz = 60, target = 60, scale = 1, tier = 'high', phone = false } = {}) {
  const app = { autoTier: tier, refreshHz: hz,
    ui: { settings: { quality: 'auto', renderScale: scale, autoFps: target } } };
  configureScale(app);
  const governor = new AutoQuality();
  const current = () => sceneScale(app, 1920, 1080);
  current();
  const events = [];
  let time = 0;
  function frame(ms, busy, stamp = 0) {
    time += ms / 1000;
    if (governor.update(app, ms / 1000, busy / 1000, stamp / 1000, phone)) {
      events.push([time, app.autoTier, current()]);
    }
  }
  function run(n, ms, busy, stamp) { for (let i = 0; i < n; i++) { governor.tick(app, ms / 1000); frame(ms, busy, stamp); } }
  return { app, current, events, frame, run };
}

test('Auto ignores noisy timestamps on time, CPU stalls and isolated slow frames', () => {
  const q = setup();
  q.run(180, 1000 / 60, 15, 52);
  for (let i = 0; i < 5; i++) { q.frame(74, 62, 59); q.run(60, 1000 / 60, 14); }
  q.run(105, 26, 5, 4);
  assert.deepEqual(q.events, []);
});

test('Auto jumps directly toward a sustainable resolution and waits for headroom before recovering', () => {
  const q = setup();
  q.run(60, 22, 22);
  assert.equal(q.events.length, 1);
  assert.equal(q.current(), 0.8);
  q.run(150, 1000 / 60, 10, 10);
  assert.equal(q.events.length, 1);
  q.run(660, 1000 / 60, 11, 10);
  assert.equal(q.current(), 1);
  assert.equal(q.app.autoTier, 'high');
});

test('Auto trades expensive lighting before falling to half resolution and restores tiers with headroom', () => {
  const q = setup({ phone: true });
  q.run(110, 36, 35, 32);
  assert.deepEqual(q.events.slice(0, 2).map(e => e.slice(1)), [['high', 0.7], ['medium', 0.7]]);
  assert.ok(q.events.every(([, tier, scale]) => tier === 'low' || scale >= 0.6));
  q.run(240, 1000 / 60, 4);
  assert.notEqual(q.app.autoTier, 'high');
  q.run(1800, 1000 / 60, 4);
  assert.equal(q.app.autoTier, 'high');
  assert.equal(q.current(), 1);
});

test('Auto stops climbing back into a resolution that the next stretch of road takes away again', () => {
  // ten seconds of open track (9 ms a frame at full resolution) between ten of woods (19 ms)
  const q = setup();
  for (let t = 0; t < 400;) {
    const work = (t % 20 < 10 ? 19 : 9) * (0.27 + 0.73 * q.current() ** 2), ms = Math.max(1000 / 60, work);
    q.frame(ms, work, work); t += ms / 1000;
  }
  assert.ok(q.events.filter(([t]) => t > 100).length <= 2, q.events.length + ' changes');
});

test('The target follows slower displays and the display option reacts above 60 Hz', () => {
  const slow = setup({ hz: 50, target: 120 });
  slow.run(240, 20, 19);
  assert.deepEqual(slow.events, []);
  const balanced = setup({ hz: 120 });
  balanced.run(240, 1000 / 60, 14);
  assert.deepEqual(balanced.events, []);
  const fast = setup({ hz: 120, target: 0 });
  fast.run(100, 1000 / 60, 14);
  assert.ok(fast.current() < 1);
});

test('Auto follows the display to a faster or a slower rate, but does not take a slow GPU for a slow display', () => {
  // from 60 Hz to a 120 Hz screen, then back (another monitor, or a low-power mode): 8.5 ms of work at full
  // resolution fits a 60 Hz tick, and until the rate is known to have changed the resolution falls to fit the old one
  const q = setup({ target: 0 });
  q.run(125, 1000 / 120, 4);
  assert.equal(q.app.refreshHz, 120);
  for (let i = 0; i < 1200; i++) { q.run(1, 1000 / 60, 8.5 * q.current() ** 2); }
  assert.equal(q.app.refreshHz, 60);
  assert.equal(q.current(), 1);
  // a GPU too slow for the display holds the ticks back as well: the rate stays, and the resolution falls
  const slow = setup({ hz: 120, target: 0 });
  slow.run(600, 1000 / 60, 16);
  assert.equal(slow.app.refreshHz, 120);
  // so does one that misses it by a little (9 ms for a tick of 8.3)
  const close = setup({ hz: 120, target: 0 });
  close.run(400, 1000 / 60, 9);
  assert.equal(close.app.refreshHz, 120);
  assert.ok(slow.current() < 1);
  // one slow stretch is not a slow display
  const once = setup({ hz: 120, target: 0 });
  once.run(130, 1000 / 60, 5);
  once.run(240, 1000 / 120, 5);
  assert.equal(once.app.refreshHz, 120);
});

test('Auto honours the manual ceiling and avoids oversized display buffers on high-DPI screens', () => {
  const q = setup({ scale: 0.75 });
  q.run(360, 1000 / 60, 7);
  assert.equal(q.current(), 0.75);
  assert.equal(outputRatio(2, 1920, 1080, false), 2);
  assert.equal(outputRatio(1, 1920, 1080, true), 1);
  assert.equal(outputRatio(2, 3840, 2160, true), 1);
  assert.ok(Math.abs(outputRatio(2, 1728, 1117, true) ** 2 * 1728 * 1117 - 3.15e6) < 1);
});
