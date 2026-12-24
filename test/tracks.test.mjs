// The track selector and the ways between the menus and a race: the circuits' shapes, the relief they are drawn as, the page
// over a stand-in DOM, and the two short films (the car leaving the garage, the race coming into the picture).
import { mock, test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { El, fire, storage } from './dom.mjs';
import { createUI } from '../src/ui/ui.js';
import { Relief, heightScale } from '../src/ui/relief.js';
import { trackRows } from '../src/ui/tracks.js';
import { MENU_CARS } from '../src/ui/settings.js';
import { CIRCUITS } from '../src/world/circuits/index.js';
import { circuitShape } from '../src/world/circuits/shape.js';
import { prepareCircuit, releaseCircuit } from '../src/world/track/surveyedroad.js';
import { dropTrack, getTrack } from '../src/world/track/track.js';
import { DriveOut } from '../src/game/driveout.js';
import { OpeningShot } from '../src/game/openingshot.js';
import { DOOR } from '../src/render/studioroom.js';
import { carParams } from '../src/sim/race.js';
import { DEG, m4 } from '../src/core/math.js';
import { outlines, source } from '../tools/outlines.mjs';

mock.timers.enable({ apis: ['setTimeout', 'setInterval'] });

test('the shapes on file are the circuits’ own (node tools/outlines.mjs writes them anew)', async () => {
  assert.equal(readFileSync(new URL('../src/world/circuits/outlines.js', import.meta.url), 'utf8'), source(await outlines()));
});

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

test('a circuit let go of can be built again, the same', async () => {
  const def = CIRCUITS.find((c) => c.id === 'spa'), plain = def.env.heightfield;
  await prepareCircuit(def);
  const first = getTrack('spa'), at = [first.px[500], first.py[500], first.length];
  dropTrack('spa'); releaseCircuit(def);
  assert.equal(def.course, undefined); assert.equal(def.env.heightfield.dataBytes, undefined); assert.equal(def.env.heightfield.asset, plain.asset);
  await prepareCircuit(def);
  const again = getTrack('spa');
  assert.notEqual(again, first); assert.deepEqual([again.px[500], again.py[500], again.length], at);
});

test('the relief stays in its part of the picture whichever way it is turned, and lies down into the plan', async () => {
  const r = new Relief(new El('canvas')), W = 1600, H = 900, xs = () => Array.from(r.at).filter((_, i) => i % 3 === 0), ys = () => Array.from(r.at).filter((_, i) => i % 3);
  for (const def of CIRCUITS) {
    r.show(circuitShape(def.id)); r.frame = { left: 0.35, right: 0.95, top: 0.1, bottom: 0.8 };
    assert.ok(heightScale(r.shape) >= 1 && Number.isInteger(heightScale(r.shape)));
    for (let t = 0; t < 6; t += 0.7) {
      r.turn = t; r.place(W, H);
      assert.ok(Math.min(...xs()) >= 0.35 * W && Math.max(...xs()) <= 0.95 * W && Math.min(...ys()) >= 0.1 * H && Math.max(...ys()) <= 0.8 * H, def.id + ' ' + t);
    }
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

test('what the page says of a circuit: its survey, and the best lap of this car there', () => {
  const def = CIRCUITS[2], shape = circuitShape(def.id);
  const rows = (best) => Object.fromEntries(trackRows(def, shape, best, 'Test car').map(([k, ...v]) => [k, v]));
  assert.equal(rows(null).Length[0], '7.004'); assert.equal(rows(null)['Your best lap'][0], '–');
  assert.deepEqual(rows({ trial: 130.5, race: 128.25, medal: 2 })['Your best lap'], ['2:08.250', '', 'Test car · Gold medal']);
});

const settled = () => new Promise((done) => setImmediate(done));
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
      assert.ok(f.rpm <= f.p.limiterRpm && f.eye[1] > 0.2 && Math.hypot(f.eye[0], f.eye[2]) < 9.5);
    }
    assert.ok(f.done && f.t < 5.2, car.id + ' ' + f.t); assert.ok(f.glare > 15);
    assert.ok(seen.light < seen.engine && seen.engine < seen.shutter && seen.all < seen.shutter && seen.shutter < seen.moves);
  }
});
test('it waits for the circuit: a panel for each part of the work, the shutter for the whole, and a pause is no jump', () => {
  const f = new DriveOut(carParams(MENU_CARS[0]), 0.34), lit = () => f.levels.slice(0, DOOR).filter((v) => v > 0.5).length;
  for (let t = 0; t < 4; t += 1 / 60) f.update(1 / 60, 0.5);
  assert.equal(lit(), 3); assert.equal(f.gate, 0); assert.equal(f.travel, 0);
  const t = f.t; f.update(0.8, 0.7); assert.ok(f.t - t <= 0.05 + 1e-9);
  for (let i = 0; i < 90; i++) f.update(1 / 60, 0.99);
  assert.equal(lit(), 5); assert.equal(f.gate, 0);
  for (let i = 0; i < 30; i++) f.update(1 / 60, 1);
  assert.ok(f.gate > 0);
});

test('a race comes into the picture from low behind the car and ends as the driving view, without a jump', () => {
  const view = m4.create(), a = 0.4, eye = [10, 3.2, 20], pitch = -0.15, back = [Math.sin(a) * Math.cos(pitch), -Math.sin(pitch), Math.cos(a) * Math.cos(pitch)];
  const right = [Math.cos(a), 0, -Math.sin(a)], up = [back[1] * right[2], back[2] * right[0] - back[0] * right[2], -back[1] * right[0]];
  m4.fromBasis(view, right, up, back, eye);
  const pos = eye.map((v, k) => v - back[k] * 6); pos[1] = 0;
  const shot = new OpeningShot(), at = () => [12, 13, 14].map((k) => shot.world[k]);
  shot.update(0, view, 60 * DEG, pos);
  assert.ok(at()[1] < 0.6 && Math.hypot(at()[0] - pos[0], at()[2] - pos[2]) > 7);
  let last = at(), most = 0;
  for (let i = 0; i < 400 && !shot.done; i++) {
    shot.update(1 / 60, view, 60 * DEG, pos);
    const W = shot.world; for (const [p, q] of [[0, 4], [4, 8], [8, 0]]) assert.ok(Math.abs(W[p] * W[q] + W[p + 1] * W[q + 1] + W[p + 2] * W[q + 2]) < 1e-5, 'square axes');
    most = Math.max(most, Math.hypot(...at().map((v, k) => v - last[k]))); last = at();
  }
  assert.ok(most < 0.09, 'it glides: ' + most);
  assert.ok(shot.world.every((v, k) => Math.abs(v - view[k]) < 1e-4)); assert.ok(Math.abs(shot.fovY - 60 * DEG) < 1e-6);
  const short = new OpeningShot(); short.update(1, view, 1, pos); short.hurry();
  let t = 0; while (!short.done) { short.update(1 / 60, view, 1, pos); t += 1 / 60; }
  assert.ok(t < 0.8, 'cut short when the driver takes over');
});

test('while the car leaves, the loading goes on in that picture, and a key ends it once there is a race to go to', () => {
  const { ui, at, calls } = start();
  ui.showFilm(circuitShape('spa'));
  assert.equal(ui.screen, 'film'); assert.equal(at('cover').dataset.kind, 'dark'); assert.equal(at('fmSkip').hidden, true);
  ui.setLoading(0.4, 'Laying the circuit'); assert.equal(ui.screen, 'film'); assert.equal(at('fmLab').textContent, 'Laying the circuit');
  assert.equal(at('fmLoad').getAttribute('aria-valuenow'), '40');
  ui.filmReady(true); assert.equal(at('fmSkip').hidden, false);
  ui.nav('accept'); assert.ok(calls.some(([n]) => n === 'onSkipFilm'));
  ui.cover(null); assert.equal(at('cover').dataset.kind, undefined);
});
