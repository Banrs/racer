// The track selector and the ways between the menus and a race: the circuits' shapes, the relief they are drawn as, the page
// over a stand-in DOM, and the two short films (the car leaving the garage, the race coming into the picture).
import { mock, test } from 'node:test';
import assert from 'node:assert/strict';
import { resolveObjectURL } from 'node:buffer';
import { El, fire, storage } from './dom.mjs';
import { createUI } from '../src/ui/ui.js';
import { Relief, heightScale } from '../src/ui/relief.js';
import { trackRows } from '../src/ui/tracks.js';
import { MENU_CARS } from '../src/ui/settings.js';
import { CIRCUITS } from '../src/world/circuits/index.js';
import { circuitShape } from '../src/world/circuits/shape.js';
import { prepareCircuit, releaseCircuit } from '../src/world/track/surveyedroad.js';
import { dropTrack, getTrack } from '../src/world/track/track.js';
import { Studio } from '../src/game/studio.js';
import { DriveOut } from '../src/game/driveout.js';
import { OpeningShot } from '../src/game/openingshot.js';
import { HANDOVER, lookAt, placeOf, viewFrom, widen } from '../src/game/shot.js';
import { DOOR, GATE } from '../src/render/studioroom.js';
import { carParams } from '../src/sim/race.js';
import { DEG, m4, quat } from '../src/core/math.js';

mock.timers.enable({ apis: ['setTimeout', 'setInterval'] });

test('a shape is a closed line of the circuit’s length, over its heights', () => {
  for (const def of CIRCUITS) {
    const s = circuitShape(def.id), n = s.heights.length;
    let length = 0, step = 0;
    for (let i = 0; i < n; i++) { const j = (i + 1) % n, d = Math.hypot(s.points[j * 2] - s.points[i * 2], s.points[j * 2 + 1] - s.points[i * 2 + 1]); length += d; step = Math.max(step, d); }
    assert.ok(Math.abs(length / s.length - 1) < 0.01, def.id + ' ' + length); assert.ok(step < 20, def.id + ' has a gap');
    assert.equal(Math.min(...s.heights), 0); assert.ok(Math.abs(Math.max(...s.heights) - s.rise) < 1);
    assert.ok(s.corners > 5 && s.climb > 1 && s.climb < 25);
    assert.ok(s.sectorMarks.length === 2 && s.sectorMarks.every((i) => i > 0 && i < n));
    if (def.officialLength) assert.equal(s.length, def.officialLength);
  }
});

test('the circuit worker rebuilds the same mesh and tyre index after release', async t => {
  const def = CIRCUITS.find((c) => c.id === 'spa'), plain = def.env.heightfield;
  await prepareCircuit(def);
  const first = getTrack('spa'), at = [first.px[500], first.py[500], first.length];
  dropTrack('spa'); releaseCircuit(def);
  assert.equal(def.course, undefined); assert.equal(def.env.heightfield.dataBytes, undefined); assert.equal(def.env.heightfield.asset, plain.asset);
  const previous = globalThis.Worker;
  t.after(() => { if (previous === undefined) delete globalThis.Worker; else globalThis.Worker = previous; });
  let started = 0, finished = 0, returned = 0;
  globalThis.Worker = class {
    constructor(url) { this.source = resolveObjectURL(url).text(); started++; }
    async postMessage(data) {
      const scope = { postMessage: (result, transfer) => { if (result.surface) returned++; this.onmessage({ data: structuredClone(result, { transfer }) }); } };
      try {
        new Function('self', await this.source)(scope);
        await scope.onmessage({ data: structuredClone(data) });
      } catch (error) { this.onerror({ error, preventDefault() {} }); }
    }
    terminate() { finished++; }
  };
  await Promise.all([prepareCircuit(def), prepareCircuit(def)]);
  assert.deepEqual([started, finished, returned], [1, 1, 1]);
  const again = getTrack('spa');
  for (const k of ['xyz', 'faces', 'offsets', 'stations', 'page', 'start', 'list', 'material']) {
    assert.deepEqual(again.surveyRoad[k], first.surveyRoad[k], k);
  }
  assert.notEqual(again, first); assert.deepEqual([again.px[500], again.py[500], again.length], at);
});

test('the relief stays in its part of the picture whichever way it is turned, and lies down into the plan', async () => {
  const r = new Relief(new El('canvas')), W = 1600, H = 900, xs = () => Array.from(r.at).filter((_, i) => i % 3 === 0), ys = () => Array.from(r.at).filter((_, i) => i % 3);
  for (const def of CIRCUITS) {
    r.show(circuitShape(def.id)); r.frame = { left: 0.35, right: 0.95, top: 0.1, bottom: 0.8 };
    assert.ok(heightScale(r.shape) >= 1 && Number.isInteger(heightScale(r.shape)));
    let scale = 0; const rest = r.tilt;
    for (const tilt of [rest, 14 * DEG, 45 * DEG, 90 * DEG]) for (let t = 0; t < 6; t += 0.7) {
      r.tilt = tilt; r.turn = t; const k = r.place(W, H);
      assert.ok(k > 0 && Math.abs(k - (scale ||= k)) < 1e-12, 'one scale from every side');
      const [top, bottom] = tilt > 45 * DEG ? [-0.06, 0.96] : [0.1, 0.8];
      assert.ok(Math.min(...xs()) >= 0.35 * W && Math.max(...xs()) <= 0.95 * W && Math.min(...ys()) >= top * H && Math.max(...ys()) <= bottom * H, def.id + ' ' + t + ' ' + tilt);
    }
    r.tilt = rest;
    const rect = { left: 1300, top: 700, width: 120, height: 100 };
    let there = false;
    r.turn = 5; r.fly(rect).then(() => { there = true; });
    for (let i = 0; i < 90; i++) r.tick(1 / 60, W, H, 1);
    await Promise.resolve();
    assert.ok(there);
    r.place(W, H);
    const [x0, z0, x1, z1] = r.shape.box, plan = Math.min(120 / ((x1 - x0) * 600 / Math.max(x1 - x0, z1 - z0) + 60), 100 / ((z1 - z0) * 600 / Math.max(x1 - x0, z1 - z0) + 60)) * 600 / Math.max(x1 - x0, z1 - z0);
    const px = 1360 + (r.shape.points[60] - (x0 + x1) / 2) * plan, py = 750 + (r.shape.points[61] - (z0 + z1) / 2) * plan;
    assert.ok(Math.hypot(r.at[90] - px, r.at[91] - py) < 0.6, 'the thirtieth point is where the plan has it');
  }
});

test('from every side the relief draws what is in front after what is behind it', () => {
  const r = new Relief(new El('canvas'));
  for (const def of CIRCUITS) {
    r.show(circuitShape(def.id));
    const n = r.shape.heights.length, rank = new Int32Array(n), at = r.at, big = n > 1000;
    for (let turn = 0; turn < 360; turn += big ? 40 : 15) {
      r.turn = turn * DEG; r.place(1000, 900); r.sort().forEach((i, k) => { rank[i] = k; });
      // the pieces that cross each upright line of pixels, by how near they stand there (the base's height in the picture)
      const lines = Array.from({ length: 1000 }, () => []);
      for (let i = 0; i < n; i++) {
        const a = i * 3, b = (i + 1) % n * 3, [x0, x1] = [at[a], at[b]].sort((p, q) => p - q);
        for (let x = Math.ceil(x0 - 0.5); x + 0.5 < x1; x++) lines[x].push([i, at[a + 2] + (at[b + 2] - at[a + 2]) * (x + 0.5 - at[a]) / (at[b] - at[a])]);
      }
      for (const L of lines) { L.sort((p, q) => p[1] - q[1]); for (let k = 1; k < L.length; k++) assert.ok(L[k][1] - L[k - 1][1] < 0.02 || rank[L[k][0]] > rank[L[k - 1][0]], def.id + ' at ' + turn); }
    }
  }
});

test('what the page says of a circuit: its survey, and the best lap of this car there', () => {
  const def = CIRCUITS[2], shape = circuitShape(def.id);
  const rows = (best) => Object.fromEntries(trackRows(def, shape, best, 'Test car').map(([k, ...v]) => [k, v]));
  assert.equal(rows(null).Length[0], '7.004'); assert.equal(rows(null)['Your best lap'][0], '–');
  assert.deepEqual(rows({ trial: 130.5, race: 128.25, medal: 2 })['Your best lap'], ['2:08.250', '', 'Test car · Gold medal']);
});

function start(handlers = {}) {
  storage.clear();
  const root = new El('div'), calls = [];
  const ui = createUI(root, new Proxy(handlers, { get: (h, name) => (...args) => { calls.push([name, ...args]); return h[name]?.(...args); } }));
  const at = (name) => root.querySelector('[data-r=' + name + ']');
  const open = (label) => fire(at('titleMenu').querySelectorAll('.ag-row').find((r) => r.querySelector('.lab').firstChild.textContent === label), 'click');
  ui.showTitle();
  return { ui, calls, at, open, set: () => calls.filter(([n]) => n === 'onSetting').map(([, k, v]) => [k, v]) };
}

test('the page shows every circuit and sets none until Select', () => {
  const { ui, at, open, set } = start();
  open('Circuits');
  assert.equal(ui.screen, 'browse'); assert.equal(ui.page, 'tracks');
  for (let i = 1; i <= CIRCUITS.length; i++) { ui.nav('right'); assert.equal(at('brName').textContent, CIRCUITS[i % CIRCUITS.length].name); }
  ui.nav('right'); ui.nav('back');
  assert.deepEqual(set(), []); assert.equal(ui.screen, 'title');
  open('Circuits'); ui.nav('right'); ui.nav('accept');
  assert.equal(ui.settings.circuit, CIRCUITS[1].id); assert.equal(ui.screen, 'title');
  assert.ok(at('tag').textContent.includes(CIRCUITS[1].name), 'the title names it at once');
});

test('the day is set in the same place: up and down reach it, left and right change it', () => {
  const { ui, at, open } = start(), was = ui.settings.timeOfDay;
  open('Singleplayer'); open('Circuit');
  ui.nav('down'); ui.nav('right');
  assert.notEqual(ui.settings.timeOfDay, was); assert.equal(at('brName').textContent, CIRCUITS[0].name, 'the circuit stays');
  ui.nav('down'); ui.nav('right'); assert.equal(ui.settings.weather, 'drying');
  const steppers = at('brRows').querySelectorAll('.br-set');
  assert.deepEqual(steppers.map((n) => n.getAttribute('role')), ['spinbutton', 'spinbutton']);
  assert.equal(steppers[1].getAttribute('aria-valuetext'), 'Drying');
});

test('a time trial’s weather and a Last light race’s dusk stand as they are, there only', () => {
  const { ui, at, open } = start(), fixed = () => at('brRows').querySelectorAll('.br-set').map((n) => n.classList.contains('fixed'));
  open('Time trial'); open('Circuit'); assert.deepEqual(fixed(), [false, true]);
  ui.nav('down'); ui.nav('down'); ui.nav('right'); assert.equal(ui.settings.weather, 'clear');
  ui.nav('back'); ui.nav('back');
  ui.setSetting('raceLength', 'lastlight'); open('Singleplayer'); open('Circuit'); assert.deepEqual(fixed(), [true, false]);
});

test('in a lobby only the host chooses, and what the host chooses shows on an open page', () => {
  const { ui, at, open, set } = start(), lobby = (isHost) => ({ connected: true, isHost, me: 1, status: '', lobby: { state: 'lobby', players: [], settings: {} } });
  ui.showLobby(lobby(false)); open('Circuits');
  assert.equal(at('brGo').textContent, 'The host chooses'); assert.equal(at('brGo').disabled, true);
  ui.nav('right'); ui.nav('accept');
  assert.equal(ui.screen, 'browse'); assert.deepEqual(set(), []);
  ui.showLobby(lobby(true)); assert.equal(at('brGo').disabled, false);
});

test('the way out: panels, engine, shutter, car, in that order, and it ends in the light', () => {
  for (const car of MENU_CARS) {
    const f = new DriveOut(carParams(car), 0.34), seen = {}, mark = (k, on) => { if (on) seen[k] ??= f.t; };
    for (let i = 0; i < 1200 && !f.done; i++) {
      f.update(1 / 60);
      mark('light', f.levels[0] > 0.5); mark('all', f.levels.slice(0, DOOR).every((v) => v > 0.3)); mark('engine', f.rpm > f.p.idleRpm); mark('shutter', f.gate > 0); mark('moves', f.speed > 0);
      if (f.speed > 0) assert.ok(f.gate > 0.4, 'it does not drive into the shutter');
      assert.ok(f.rpm <= f.p.limiterRpm && f.view.eye[1] > 0.2 && Math.hypot(f.view.eye[0], f.view.eye[2]) < 9.5);
      if (f.done) assert.equal(f.flash, 1);
    }
    assert.ok(f.done && f.t < 3.9, car.id + ' ' + f.t);
    assert.ok(seen.light < seen.engine && seen.engine < seen.shutter && seen.all < seen.shutter && seen.shutter < seen.moves);
  }
});
test('the garage launch transfers load and exits at the same distance and speed on slow and fast displays', () => {
  for (const car of MENU_CARS) {
    const p = carParams(car);
    let speed;
    for (const hz of [10, 24, 60, 165]) {
      const f = new DriveOut(p, p.wheelRadiusR);
      let checked = false;
      for (let i = 0; !f.done && i < 5 * hz; i++) {
        f.update(1 / hz);
        if (checked || f.pull < 0.9) continue;
        checked = true;
        const front = f.front, rear = f.rear;
        assert.ok(rear.drop > 0 && front.drop < 0);
        assert.ok(Math.abs(front.comp * p.springF + rear.comp * p.springR) < 1, 'steady load leaves the front for the rear');
        const wheels = Array.from({ length: 4 }, () => ({ pos: new Float32Array(3) }));
        const rs = { wheels, pos: new Float32Array(3), quat: new Float32Array(4) };
        Studio.prototype._stand.call({ car: { dims: p }, rs }, -f.travel, f);
        assert.ok(rs.quat[0] > 0);
        wheels.forEach((w, k) => {
          assert.ok(Math.abs(w.spin * (k < 2 ? p.wheelRadius : p.wheelRadiusR) - f.travel) < 1e-8);
          assert.equal(w.press, (k < 2 ? front : rear).press);
        });
      }
      assert.ok(f.done && checked);
      speed ??= f.speed;
      assert.ok(Math.abs(f.travel + GATE.shutter - 1.4) < 1e-6);
      assert.ok(Math.abs(speed - f.speed) < 1e-6);
    }
  }
});

test('it goes along with the loading: a panel for each part of the work, the shutter on the last of it, and a pause is no jump', () => {
  const f = new DriveOut(carParams(MENU_CARS[0]), 0.34), lit = () => f.levels.slice(0, DOOR).filter((v) => v > 0.3).length, run = (s, loaded) => { for (let i = 0; i < s * 60; i++) f.update(1 / 60, loaded); };
  run(4, 0.3); assert.equal(lit(), 3); assert.equal(f.gate, 0); assert.equal(f.travel, 0);
  const t = f.t; f.update(0.8, 0.5); assert.ok(f.t - t <= 0.1 + 1e-9);
  run(4, 0.6); assert.equal(lit(), 5); assert.equal(f.gate, 0, 'too much of it is left');
  run(0.5, 0.83); assert.ok(f.gate > 0, 'the shutter lifts on the last of the work'); run(2, 0.84); assert.equal(f.gate, 1); assert.equal(f.travel, 0, 'what is left takes longer than the way out');
  // the car is on its way while the last of it is done, and the film does not end before that is
  run(0.5, 0.97); assert.ok(f.travel > 0 && f.flash === 0);
  run(5, 0.97); assert.ok(!f.done && f.flash < 1);
  const at = f.clock; while (!f.done && f.clock < at + 5) f.update(1 / 60, 1);
  assert.equal(f.flash, 1); assert.ok(f.clock - at < 1);
});
test('a late loading stall can stop and restart the launch without an engine or speed spike', () => {
  const p = carParams(MENU_CARS[0]), f = new DriveOut(p, p.wheelRadiusR);
  let stopped = false;
  for (let i = 0; i < 960 && !f.done; i++) {
    const t = i / 60, before = f.speed, rpm = f.rpm;
    const loaded = t < 9 * 0.85 ? t / 9 : Math.min(1, Math.max(0.85, (t - 5) / 9));
    f.update(1 / 60, loaded);
    if (!f.pull) continue;
    if (before > 0 && f.speed < 0.1 && f.travel > 1) stopped = true;
    assert.ok(Math.abs(f.speed - before) * 60 < 12.5);
    assert.ok(Math.abs(f.rpm - rpm) < 0.05 * (p.redline - p.idleRpm));
    if (loaded < 1) assert.ok(!f.done && f.flash < 1);
  }
  assert.ok(f.done && stopped);
});

test('a quick circuit takes no longer than the way out itself, and with a slower one the last of the loading falls into it', () => {
  // (the title's picture first, as in the game)
  const from = { place: lookAt([4, 1.4, -6], [0, 0.5, 0], 30 * DEG), levels: new Float32Array(DOOR + 1).fill(1) };
  const length = (load) => { const f = new DriveOut(carParams(MENU_CARS[0]), 0.34, from); while (!f.done && f.clock < 60) f.update(1 / 60, Math.min(1, f.clock / load)); return f.clock; };
  assert.ok(length(0.5) < 4.2, 'by itself ' + length(0.5));
  for (const load of [2, 3]) assert.ok(length(load) - length(0.5) < 0.35, load + ' s of loading: ' + length(load));
  for (const load of [5, 8, 20]) assert.ok(length(load) > load && length(load) - load < 0.6, load + ' s of loading: ' + length(load));
});

test('the film goes on from the picture on show, in one take: no step of the camera is a jump', () => {
  for (const turn of [0.6, 2.5, -2.9, -144 * DEG, -142 * DEG, -141 * DEG, 14]) {                    // (wherever the title's camera has drifted to)
    const eye = [Math.sin(turn) * 7, 1.4, -Math.cos(turn) * 7], place = { ...lookAt(eye, [0, 0.5, 0], 30 * DEG), yaw: 0.2 }, seen = viewFrom(place);
    assert.ok(Math.hypot(...seen.eye.map((v, k) => v - eye[k])) < 1e-9);
    assert.ok(Math.abs(placeOf(seen.eye, seen.f, seen.fov).yaw - 0.2) < 1e-9);
    const f = new DriveOut(carParams(MENU_CARS[0]), 0.34, { place, levels: new Float32Array(DOOR + 1).fill(1) });
    let was = seen, light = 1;
    f.update(1e-4); assert.ok(Math.hypot(...f.view.eye.map((v, k) => v - eye[k])) < 1e-3 && f.levels[0] > 0.99);
    for (let i = 0; i < 1200 && !f.done; i++) {
      f.update(1 / 60, 1, f.clock > 1);                         // (the room with the way out is late)
      const { eye: e, f: d } = f.view, back = [e[0], e[2] + f.travel];
      assert.ok(Math.hypot(...e.map((v, k) => v - was.eye[k])) < 0.35 && d[0] * was.f[0] + d[1] * was.f[1] + d[2] * was.f[2] > Math.cos(4 * DEG), 'a jump at ' + f.clock);
      assert.ok(Math.hypot(...back) > 4.5, 'through the car');
      if (!f.dark) { assert.ok(f.levels[0] <= light); light = f.levels[0]; } else if (f.t === 0) assert.equal(f.levels[0], 0);
      was = { eye: [...e], f: [...d] };
    }
    assert.ok(f.done);
  }
});

test('the race opens on the car exactly as the film left it, on any road and any screen', () => {
  const q = quat.normalize([0, 0, 0, 0], [0.04, 0.6, -0.02, 0.8]), car = { pos: [120, 14, -60], quat: q }, view = m4.create();
  // where a point of the car is in the picture
  const seen = (world, fov, p) => {
    const d = p.map((v, k) => v - world[12 + k]), at = (c) => d[0] * world[c] + d[1] * world[c + 1] + d[2] * world[c + 2], t = Math.tan(fov / 2);
    return [at(0) / -at(8) / t, at(4) / -at(8) / t];
  };
  for (const aspect of [16 / 9, 0.5]) {
    const film = new DriveOut(carParams(MENU_CARS[0]), 0.34), shot = new OpeningShot();
    for (let i = 0; i < 1200 && !film.done; i++) film.update(1 / 60, 1, true, aspect);
    const { eye, f, fov } = film.view, b = f.map((v) => -v), g = Math.hypot(b[0], b[2]), x = [b[2] / g, 0, -b[0] / g], room = m4.create();
    m4.fromBasis(room, x, [b[1] * x[2], b[2] * x[0] - b[0] * x[2], -b[1] * x[0]], b, eye);
    m4.fromBasis(view, [1, 0, 0], [0, 1, 0], [0, 0, 1], [120, 17, -54]);
    shot.update(0, view, 60 * DEG, car, aspect);
    assert.equal(shot.fovY, widen(HANDOVER.fov, aspect)); assert.ok(Math.abs(fov - shot.fovY) < 1e-9);
    for (const p of [[-1, 0, 2.3], [1, 1.2, 2.2], [0, 0.5, -2.3], [0.8, 0.3, 1.3]]) {
      const a = seen(room, fov, [p[0], p[1], p[2] - film.travel]), c = seen(shot.world, shot.fovY, quat.point([0, 0, 0], car.pos, q, p));
      assert.ok(Math.hypot(a[0] - c[0], a[1] - c[1]) < 1e-4, 'it moves by ' + Math.hypot(a[0] - c[0], a[1] - c[1]));
    }
  }
});

test('the opening shot glides from there to the driving view', () => {
  const view = m4.create(), a = 0.4, eye = [10, 3.2, 20], pitch = -0.15, back = [Math.sin(a) * Math.cos(pitch), -Math.sin(pitch), Math.cos(a) * Math.cos(pitch)];
  const right = [Math.cos(a), 0, -Math.sin(a)], up = [back[1] * right[2], back[2] * right[0] - back[0] * right[2], -back[1] * right[0]];
  m4.fromBasis(view, right, up, back, eye);
  const car = { pos: eye.map((v, k) => v - back[k] * 6), quat: [0, Math.sin(a / 2), 0, Math.cos(a / 2)] }; car.pos[1] = 0;
  const shot = new OpeningShot(), at = () => [12, 13, 14].map((k) => shot.world[k]);
  shot.update(0, view, 60 * DEG, car);
  let last = at(), most = 0;
  for (let i = 0; i < 400 && !shot.done; i++) {
    shot.update(1 / 60, view, 60 * DEG, car);
    const W = shot.world; for (const [p, q] of [[0, 4], [4, 8], [8, 0]]) assert.ok(Math.abs(W[p] * W[q] + W[p + 1] * W[q + 1] + W[p + 2] * W[q + 2]) < 1e-5, 'square axes');
    most = Math.max(most, Math.hypot(...at().map((v, k) => v - last[k]))); last = at();
  }
  assert.ok(most < 0.15, 'it glides: ' + most);
  assert.ok(shot.world.every((v, k) => Math.abs(v - view[k]) < 1e-4)); assert.ok(Math.abs(shot.fovY - 60 * DEG) < 1e-6);
  const short = new OpeningShot(); short.update(1, view, 1, car); short.hurry();
  let t = 0; while (!short.done) { short.update(1 / 60, view, 1, car); t += 1 / 60; }
  assert.ok(t < 0.8, 'cut short when the driver takes over');
});

test('skipping the camera move keeps its velocity and acceleration, then settles', () => {
  const car = { pos: [0,0,0], quat: [0,0,0,1] }, view = m4.create();
  const f = HANDOVER.fov + 1, dt = 1 / 120;
  for (let start = 0; start <= 240; start += 3) {
    const shot = new OpeningShot();
    const advance = t => { shot.update(t, view, f, car); return shot.fovY - HANDOVER.fov; };
    let prev = advance(Math.max(0, start - 1) * dt), pos = advance(start ? dt : 0);
    shot.hurry();
    for (let i = 0; i < 73; i++) {
      const next = advance(dt);
      assert.ok(next >= pos - 1e-10 && next <= 1 + 1e-10);
      assert.ok(Math.abs(next - 2 * pos + prev) < 17 * dt * dt);
      prev = pos; pos = next;
      shot.hurry();
    }
    assert.ok(shot.done && Math.abs(pos - 1) < 1e-10);
  }
});

test('cut short, the film ends in the same light', () => {
  const f = new DriveOut(carParams(MENU_CARS[0]), 0.34);
  for (let i = 0; i < 60; i++) f.update(1 / 60);
  assert.equal(f.flash, 0); f.hurry();
  let t = 0, was = 0; while (!f.done && t < 1) { f.update(1 / 60); assert.ok(f.flash >= was); was = f.flash; t += 1 / 60; }
  assert.ok(t < 0.3); assert.equal(f.flash, 1);
});

test('only the current scene can uncover the picture after drawing', t => {
  const { ui, at } = start(), covered = () => !!at('cover').dataset.kind;
  ui.cover('dark');
  const stale = ui.reveal;
  stale();
  assert.ok(covered());
  ui.cover('dark');
  const current = ui.reveal;
  current(); stale();
  assert.ok(covered(), 'a late completion still belongs to the previous scene');
  current();
  assert.ok(!covered());

  t.mock.method(globalThis, 'matchMedia', () => ({ matches: true }));
  ui.cover('dark'); ui.reveal();
  assert.ok(!covered(), 'one completed picture when motion is reduced');
  ui.cover('dark'); ui.setLoading(0.3, 'Laying the circuit');
  assert.ok(!covered());
  ui.cover('dark'); ui.showError('Load failed', 'Try again');
  assert.ok(!covered());
});

test('while the car leaves, the loading goes on in that picture, and a key ends it once there is a race to go to', () => {
  const { ui, at, calls } = start();
  const bare = () => at('inName').parentNode.parentNode.classList.contains('bare'), race = { circuit: 'Spa', length: 7004, laps: 3, cars: 20, grid: 4, weather: 'clear', timeOfDay: 'dusk' };
  ui.cover('dark');                    // Start immediately after returning from a race
  ui.showFilm(circuitShape('spa'), race);
  assert.equal(at('fmName').textContent, 'Spa'); assert.match(at('fmFacts').textContent, /Laps.*21\.0 km.*20 cars.*P4/, 'the race’s card is read meanwhile');
  assert.equal(ui.screen, 'film'); assert.equal(at('cover').dataset.kind, undefined, 'the title’s picture goes on'); assert.equal(at('fmSkip').hidden, true);
  ui.setLoading(0.4, 'Laying the circuit'); assert.equal(ui.screen, 'film'); assert.equal(at('fmLab').textContent, 'Laying the circuit');
  assert.equal(at('fmLoad').getAttribute('aria-valuenow'), '40');
  ui.filmReady(true); assert.equal(at('fmSkip').hidden, false);
  ui.nav('accept'); assert.ok(calls.some(([n]) => n === 'onSkipFilm'));
  ui.showIntro({ ...race, bare: true }); assert.ok(bare(), 'and not shown again');
  ui.showFilm(circuitShape('spa'), { ...race, hotlap: true, best: 125.5 }); assert.match(at('fmFacts').textContent, /7\.004 km.*2:05\.500/);
  ui.showIntro({ ...race, hotlap: true, medals: [130, 127, 125, 123], medal: 1 }); assert.ok(!bare()); assert.match(at('inFacts').textContent, /2:05\.000/);
  ui.cover('dark'); assert.equal(at('cover').dataset.kind, 'dark'); ui.cover(null); assert.equal(at('cover').dataset.kind, undefined);
});
