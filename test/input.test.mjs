import test from 'node:test';
import assert from 'node:assert/strict';
import { course, gamesOn } from './helpers.mjs';
import { Input } from '../src/game/input.js';

function keyboard(level = 2) {
  const events = {}, input = new Input({ addEventListener: (k, f) => { events[k] = f; } });
  input.shaper.level = level;
  const key = (timeStamp, code, pressed, options) => {
    let taken = false;
    events[pressed ? 'keydown' : 'keyup']({ code, timeStamp, target: {}, preventDefault() { taken = true; }, ...options });
    return taken;
  };
  return { input, key, events };
}

test('short corrections, direction changes and overlapping pedals integrate to the same controls across frame rates', () => {
  const script = [[2,'KeyA',1],[15,'KeyA',0],[20,'KeyW',1],[31,'KeyD',1],[43,'ArrowUp',1],
    [57,'KeyW',0],[96,'KeyD',0],[104,'KeyA',1],[121,'ArrowUp',0],[134,'Space',1],[158,'KeyA',0],[174,'Space',0]];
  for (const level of [0,1,2]) {
    const run = n => {
      const { input, key } = keyboard(level);
      let j = 0;
      for (let i = 1; i <= n; i++) {
        const now = 200 * i / n;
        while (j < script.length && script[j][0] <= now) key(...script[j++]);
        input.poll(0.2 / n, 36, now);
      }
      return input.state;
    };
    const ref = run(48);
    for (const n of [2,6,12,24,33]) {
      const out = run(n);
      for (const k of ['steer','throttle','brake']) assert.ok(Math.abs(out[k] - ref[k]) < 1e-10, k + ' at ' + 5*n);
    }
    assert.ok(ref.throttle > 0 && ref.brake > 0 && ref.steer < 0);
  }
});

test('a tap that starts and ends during one slow GPU frame still nudges the car', () => {
  const { input, key, events } = keyboard();
  key(4, 'KeyA', true); key(19, 'KeyA', false);
  const tap = input.poll(0.05, 65, 50);
  assert.ok(tap.steer < 0 && tap.steer > -0.05);
  key(51, 'KeyD', true); events.blur();
  const state = input.poll(0.1, 65, 150);
  assert.ok(state.steer <= 0 && state.steer > tap.steer);
  assert.equal(key(151, 'Space', true, { target: { tagName: 'INPUT' }, repeat: true }), false);
  assert.equal(input.poll(0.05, 0, 200).brake, 0);
});

test('the car sees each tap at its physics tick, including partial frames replayed in a flashback', async () => {
  const game = await gamesOn(await course('arvenne'));
  const run = (until, frames) => {
    const { input, key } = keyboard(), g = game();
    g.start({ hotlap: true, car: 'redbull_rb17', assists: { steerHelp: 2 }, seed: 314 });
    g.inputEnabled = true;
    const keys = [[3, 'KeyW', 1], [131, 'KeyD', 1], [154, 'KeyD', 0], [219, 'KeyA', 1], [247, 'KeyA', 0],
      [290, 'KeyW', 0], [302, 'Space', 1], [411, 'Space', 0], [507, 'KeyW', 1], [627, 'KeyW', 0]];
    let at = 0, f = 0;
    while (at < until) {
      const dt = Math.min(frames[f++ % frames.length], until - at);
      at += dt;
      while (keys.length && keys[0][0] <= at) key(...keys.shift());
      g.update(dt / 1000, input.poll(dt / 1000, g.player.speed, at, g.race));
    }
    return g;
  };
  const check = (g, target) => {
    const ref = run(target, [5]);
    assert.equal(g.race.tick, Math.floor(target * .36 + 1e-9));
    for (const k of ['pos', 'vel', 'quat']) {
      assert.ok(g.player[k].every((v, i) => Math.abs(v - ref.player[k][i]) < 1e-8), k);
    }
  };
  const g = run(750, [75, 11, 20, 56, 33]);
  for (const t of [750, 563, 411, 391, 227, 149]) {
    if (t < 750) g.update((g.flashback.t - t / 1000) / 3, { rewind: true });
    check(g, t);
  }
});

test('releasing the controls during a flashback lets the pedals and wheel return before driving resumes', async () => {
  const game = await gamesOn(await course('arvenne'));
  for (const hz of [20, 60, 144]) {
    const { input, key } = keyboard(), g = game();
    g.start({ hotlap: true, car: 'redbull_rb17', seed: 10 });
    let frame = 0;
    const drive = () => g.update(1 / hz, input.poll(1 / hz, g.player.speed, ++frame * 1000 / hz, g.race));
    key(0, 'KeyW', true); key(0, 'KeyA', true);
    for (let i = 0; i < 2 * hz; i++) drive();
    key(2000, 'KeyW', false); key(2000, 'KeyA', false); key(2000, 'KeyF', true);
    for (let i = 0; i < hz / 2; i++) drive();
    key(2500, 'KeyF', false);
    drive();
    assert.equal(g.flashback.used, 1);
    assert.ok(g.player.input.throttle < 0.01 && Math.abs(g.player.input.steer) < 0.08, `${hz} Hz`);
  }
});

test('idle gamepads yield to an active slot and menu tilt has a release threshold', t => {
  const pad = index => ({ index, connected: true, axes: [.05, 0, 0, 0], buttons: Array.from({ length: 17 }, () => ({ value: 0 })) });
  const a = pad(0), b = pad(2), { input, key } = keyboard();
  Object.defineProperty(navigator, 'getGamepads', { configurable: true, value: () => [a, null, b] });
  t.after(() => { delete navigator.getGamepads; });
  const read = () => input.poll(.02, 20, 20);
  a.buttons[6].value = .03;
  assert.equal(read().brake, 0);
  b.buttons[7].value = .52; b.axes[0] = -.8;
  const command = read();
  assert.equal(input.device, b); assert.ok(Math.abs(command.throttle - .5) < 1e-12);
  assert.ok(command.steer < -.6 && input.pad.left);
  b.axes[0] = -.55; read();
  b.axes[0] = -.8; read(); assert.ok(!input.pad.left);
  b.axes[0] = -.1; read();
  b.axes[0] = -.8; read(); assert.ok(input.pad.left);
  b.axes[1] = -.7; read();
  assert.ok(input.pad.up && !input.actions.dashboard, 'steering with the stick tilted leaves the dashboard alone');
  b.buttons[12].value = 1; read();
  assert.ok(input.actions.dashboard, 'D-pad up still works with the stick tilted');
  read(); assert.ok(!input.actions.dashboard);
  b.connected = false; key(1, 'Space', true);
  assert.ok(read().brake > 0 && !input.usingPad);
  a.buttons[1].value = 1;
  assert.ok(read().shiftUp && !read().shiftUp);
});
