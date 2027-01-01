// The garage: what it says of each car, the studio's light and room, its camera, and the page itself over a stand-in DOM.
import { mock, test } from 'node:test';
import assert from 'node:assert/strict';
import { El, fire, storage } from './dom.mjs';
import { createUI } from '../src/ui/ui.js';
import { MENU_CARS } from '../src/ui/settings.js';
import { carGroups, carFacts, className, drivesAs, factRows } from '../src/game/carfacts.js';
import { carParams, Race } from '../src/sim/race.js';
import { getTrack } from '../src/world/track/track.js';
import { Studio } from '../src/game/studio.js';
import { StudioCamera, TILT } from '../src/game/studiocamera.js';
import { WALL, HEIGHT, PANELS, DOOR, GATE, lightAt, radiance, relit, roomCube, roomMeshes } from '../src/render/studioroom.js';
import { m4 } from '../src/core/math.js';

mock.timers.enable({ apis: ['setTimeout', 'setInterval'] });
const TITLE = { circuit: 'Test', length: 5000, laps: 3 };
const settled = () => new Promise((done) => setImmediate(done));

test('every car of the list is in the garage once, by class, and a class it does not know is not left out', () => {
  const ids = carGroups(MENU_CARS).flatMap((g) => g.cars.map((c) => c.id));
  assert.deepEqual([...ids].sort(), MENU_CARS.map((c) => c.id).sort());
  assert.deepEqual(carGroups(MENU_CARS).map((g) => g.label).slice(0, 4), ['F1', 'Le Mans', 'GT3', 'Track']);
  const lmp2 = { id: 'x', name: 'X', class: 'lmp2' }, groups = carGroups([...MENU_CARS, lmp2]);
  assert.deepEqual(groups.at(-1), { label: 'LMP2', cars: [lmp2] });
  assert.equal(className(lmp2), 'LMP2');
});

test('the figures are the ones the car is driven on', () => {
  for (const car of MENU_CARS) {
    const p = carParams(car), f = carFacts(car);
    assert.equal(f.mass, p.mass, car.id);
    assert.ok(Math.abs(f.dryMass + f.driverMass + f.fuelMass - p.mass) < 1e-6);
    assert.equal(f.hybrid, p.boostPower > 0); assert.equal(f.gears, p.gears.length);
    assert.ok(Math.abs(f.totalHp * 745.7 - (f.engineKW + f.motorKW) * 1000) < 1);
    assert.ok(f.powerRpm > p.idleRpm && f.powerRpm <= p.redline);
    for (const row of factRows(car)) assert.ok(row[1] && !/NaN|undefined|Infinity/.test(row.join(' ')), car.id + ' ' + row);
  }
  const of = (cls) => carFacts(MENU_CARS.find((c) => c.class === cls));
  assert.ok(of('f1').hybrid && of('f1').activeAero && of('lmh').hybrid);
  assert.ok(!of('gt3').hybrid && !of('gt3').activeAero);
  assert.deepEqual(['f1', 'lmh', 'gt3'].map((cls) => drivesAs({ class: cls })), ['', '', '']);
  assert.equal(drivesAs({ class: 'track' }), '', 'the track car has figures of its own');
  assert.equal(drivesAs({ class: 'lmp2' }), 'Le Mans Hypercar');
  const drive = (id) => factRows(MENU_CARS.find((c) => c.id === id)).find((r) => r[0] === 'Drive')[1];
  assert.deepEqual(['ferrari_499p', 'redbull_rb17', 'ferrari_sf26'].map(drive), ['All-wheel', 'Rear', 'Rear']);
});

test('a car with values of its own shows them, and races on the same ones', () => {
  const [ferrari, arete] = ['ferrari_296gt3', 'alpenglow_arete_gt3'].map((id) => MENU_CARS.find((c) => c.id === id));
  assert.ok(Math.abs(carFacts(arete).engineKW - 467) < 3 && carFacts(arete).powerRpm > 8000, `${carFacts(arete).engineKW} kW`);
  assert.ok(Math.abs(carFacts(ferrari).engineKW - 441) < 3);
  for (const car of [ferrari, arete]) {
    const { p } = new Race({ track: getTrack('arvenne'), carCount: 1, playerSlot: 0, models: [car] }).player, f = carFacts(car);
    assert.deepEqual([p.mass, p.cylinders, p.gears, p.aero.ClA], [f.mass, carParams(car).cylinders, carParams(car).gears, carParams(car).aero.ClA], car.id);
  }
});

test('it never rains in the studio, whatever the last race left or a setting changed there brings back', () => {
  const vol = { rain: 9, clearShare: 0.2, rainExt: 8e-4, setClock() {}, setWeather(rate) { this.rain = rate; } };
  const renderer = { wetness: 1, rain: 1, rainRate: 9, fog: [1e-3], flash: [0], sunDir: [0, 1, 0], clouds: {}, shadows: {}, vol, post: {}, lights: { clearDynamic() {} }, setMoonlit() {} };
  const app = { renderer, rainFx: { amount: 1, rate: 9 }, fx: { film: 5e-4 }, weather: 'rain' };
  Studio.prototype._air.call({ app, kept: { blur: false }, slide: null, film: null });
  assert.deepEqual([renderer.wetness, renderer.rain, renderer.rainRate, vol.rain, vol.rainExt, vol.clearShare], [0, 0, 0, 0, 0, 1]);
  assert.deepEqual([app.rainFx.amount, app.rainFx.rate, app.fx.film], [0, 0, 0]);
  assert.equal(app.weather, 'rain', 'the weather to race in is not its business');
});

test('the studio is a closed room, its panels inside it, its light where the panels are', () => {
  for (const { at, u, v } of PANELS.slice(0, DOOR)) for (const a of [-1, 1]) for (const b of [-1, 1]) {
    const c = at.map((x, k) => x + u[k] * a + v[k] * b);
    assert.ok(Math.hypot(c[0], c[2]) < WALL && c[1] > 0 && c[1] < HEIGHT, 'a panel sticks out of the room: ' + c);
  }
  assert.ok(lightAt([0, 0, 0], [0, 1, 0])[1] > lightAt([6, 0, 6], [0, 1, 0])[1], 'brightest under the bank over the car');
  assert.ok(Math.abs(radiance([0, 1, 0])[0] / PANELS[0].nits - PANELS[0].colour[0]) < 1e-6);
  const cube = roomCube(8).faces;
  assert.deepEqual(cube.map((f) => f.length), Array(6).fill(8 * 8 * 4));
  assert.ok(cube.every((f) => f.every((x, i) => (i % 4 === 3 ? x === 2 : x > 0 && x < 1e4))), 'no hole in it, and marked as a room');
});

test('each panel is dimmed by itself: the room without any is black, and the door adds its light where it stands', () => {
  const room = roomCube(16), out = room.faces.map((f) => new Float32Array(f.length)), sum = (f) => f.reduce((a, x, i) => (i % 4 < 3 ? a + x : a), 0);
  const all = PANELS.map((_, q) => (q === DOOR ? 0 : 1));
  relit(room, all, out);
  out.forEach((f, i) => f.forEach((x, k) => assert.ok(Math.abs(x - room.faces[i][k]) < 1e-2 * Math.max(1, x), 'all lit, door shut: the room as described')));
  relit(room, PANELS.map(() => 0), out);
  assert.ok(out.every((f) => sum(f) === 0));
  const lit = PANELS.slice(0, DOOR).map((_, q) => { relit(room, PANELS.map((_, k) => (k === q ? 1 : 0)), out); return out.map(sum).reduce((a, b) => a + b); });
  assert.ok(Math.abs(lit.reduce((a, b) => a + b) / room.faces.map(sum).reduce((a, b) => a + b) - 1) < 1e-3, 'their shares add up to the whole');
  relit(room, PANELS.map((_, q) => (q === DOOR ? 1 : 0)), out);
  assert.equal(out.map(sum).indexOf(Math.max(...out.map(sum))), 5, 'the door shines in from ahead of the car (-z)');
});

test('the way out is open to the car: nothing of the room stands in the gate, and the shutter closes it', () => {
  const { room, way, blind, day } = roomMeshes([0, 0, 0], true), f = room.f32;
  for (let i = 0; i < room.icount; i += 3) {
    const [x, y, z] = [0, 1, 2].map((q) => [0, 1, 2].reduce((a, k) => a + f[room.idx[i + k] * 8 + q], 0) / 3);
    assert.ok(!(z < -7.3 && Math.abs(x) < GATE.half - 0.02 && y > 0.01 && y < GATE.height - 0.02), 'something stands in the gate at ' + [x, y, z]);
  }
  assert.equal(blind.icount, GATE.slats * 6); assert.equal(day.icount, 6); assert.ok(way.icount > 0);
  assert.ok(Math.abs(blind.min[1]) < 1e-3 && Math.abs(blind.max[1] - GATE.height) < 1e-3 && blind.max[0] >= GATE.half - 1e-3);
});

test('the mesh stands on its floor, faces inward and keeps its paint within the vertex colours', () => {
  const y = 300, { room, panels } = roomMeshes([0, y, 0]), f = room.f32, bytes = room.u8;
  let clipped = 0;
  for (let i = 0; i < room.icount; i += 3) {
    const [a, b, c] = [0, 1, 2].map((k) => [0, 1, 2].map((q) => f[room.idx[i + k] * 8 + q]));
    for (const p of [a, b, c]) assert.ok(p[1] >= y - 1e-3 && p[1] <= y + HEIGHT + 1e-3 && Math.hypot(p[0], p[2]) < WALL + 1e-3);
    const u = b.map((v, k) => v - a[k]), w = c.map((v, k) => v - a[k]);
    const n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
    assert.ok(n[0] * -a[0] + n[1] * (y + 3 - a[1]) + n[2] * -a[2] > 0, 'a face turned outward at ' + a);
  }
  const count = 61 * 97;
  for (let i = 0; i < count; i++) if (bytes[i * 32 + 28] === 255) clipped++;
  assert.ok(!clipped, clipped + ' vertices brighter than their colour can hold');
  assert.equal(panels.icount, DOOR * 6);
});

// where a point of the car is on the screen, 0 to 1 from its top left
function onScreen(cam, p, aspect) {
  const W = cam.world, d = p.map((x, k) => x - W[12 + k]), at = (c) => d[0] * W[c] + d[1] * W[c + 1] + d[2] * W[c + 2], z = -at(8), t = Math.tan(cam.fovY / 2);
  assert.ok(z > 0, 'in front of the camera');
  return [0.5 + at(0) / z / t / aspect / 2, 0.5 - at(4) / z / t / 2];
}
test('the camera stands in the room, over the floor, with the whole car in the free part of any screen', () => {
  const dims = { length: 5.4, width: 2, height: 1.2 };
  const screens = [[16 / 9, { left: 0.35, right: 0.95, top: 0.1, bottom: 0.8 }], [390 / 844, { left: 0.05, right: 0.95, top: 0.08, bottom: 0.55 }], [844 / 390, { left: 0.4, right: 0.97, top: 0.15, bottom: 0.75 }]];
  for (const [aspect, frame] of screens) for (let turn = 0; turn < 6.3; turn += 0.35) for (const tilt of [TILT[0], 0.16, 0.5, TILT[1]]) {
    const cam = new StudioCamera(9.8);
    cam.frame = frame; cam.wantTurn = turn; cam.wantTilt = tilt;
    cam.update(1 / 60, dims, aspect, true);
    assert.ok(Math.hypot(cam.eye[0], cam.eye[2]) <= 9.8 + 1e-6 && cam.eye[1] > 0.2 && cam.eye[1] < HEIGHT);
    assert.ok(cam.world.every(Number.isFinite));
    for (const z of [-2.7, 2.7]) {
      const [x, y] = onScreen(cam, [0, 0.4, z], aspect);
      assert.ok(x > frame.left - 0.03 && x < frame.right + 0.03 && y > -0.03 && y < 1.03, [aspect, turn, tilt, x, y].map((v) => v.toFixed(2)).join(' '));
    }
  }
});
test('one lens and one distance, whichever way the car is turned and whichever car it is: only the zoom changes the scale', () => {
  const dims = { length: 5.6, width: 2.1, height: 1.25 };
  for (const [aspect, frame] of [[16 / 9, { left: 0.35, right: 0.95, top: 0.1, bottom: 0.8 }], [390 / 844, { left: 0.05, right: 0.95, top: 0.08, bottom: 0.55 }], [844 / 390, { left: 0.4, right: 0.97, top: 0.15, bottom: 0.75 }]]) {
    const cam = new StudioCamera(9.8); cam.frame = frame; cam.update(1 / 60, dims, aspect, true);
    const lens = cam.fovY, far = () => Math.hypot(cam.eye[0], cam.eye[1] - 0.52, cam.eye[2]), was = far();
    for (let i = 0; i < 400; i++) {
      cam.drag(0.01, i < 200 ? 0.002 : -0.002); cam.update(1 / 60, dims, aspect, true);
      assert.equal(cam.fovY, lens); assert.ok(Math.abs(far() - was) < 1e-6, i + ': ' + far());
    }
    cam.zoomBy(0.7); for (let i = 0; i < 90; i++) cam.update(1 / 60, dims, aspect, true);
    assert.equal(cam.fovY, lens); assert.ok(far() < was * 0.75);
  }
});
test('a flick carries on and dies away, a car left alone turns slowly, unless movement is unwelcome', () => {
  const dims = { length: 5, width: 2, height: 1.2 }, run = (cam, s, still) => { for (let t = 0; t < s; t += 1 / 60) cam.update(1 / 60, dims, 1.6, still); };
  const cam = new StudioCamera(9.8);
  run(cam, 0.2, true);
  cam.drag(0.02, 0); cam.release();
  const let0 = cam.wantTurn;
  run(cam, 2, true);
  const rest = cam.wantTurn;
  assert.ok(rest < let0 - 0.1, 'it goes on');
  run(cam, 20, true);
  assert.ok(Math.abs(cam.wantTurn - rest) < 0.02, 'and comes to rest');
  run(cam, 8, false);
  assert.ok(cam.wantTurn > rest + 0.05);
  cam.zoomBy(100); assert.ok(cam.wantZoom < 1.2); cam.zoomBy(1e-4); assert.ok(cam.wantZoom >= 0.5);
  assert.ok(Math.abs(m4.create()[0] - 1) < 1e-9);
});

test('the same hand motion and release produce the same camera at different display rates', () => {
  const flick = (rate, delay = 0) => {
    const c = new StudioCamera(10);
    c.hold();
    for (let i = 0; i < rate / 4; i++) c.drag(0.6 / rate, 0, 1 / rate);
    c.release(delay);
    for (let i = 0; i < rate; i++) c.update(1 / rate, {}, 1.6);
    return c;
  };
  const fast = flick(240);
  for (const fps of [12, 24, 60, 120]) {
    const c = flick(fps);
    assert.ok(Math.abs(fast.turn - c.turn) < 1e-10);
    assert.ok(Math.abs(fast.wantTurn - c.wantTurn) < 1e-10);
  }
  const held = flick(60, 0.2), rest = held.wantTurn;
  assert.ok(rest > fast.wantTurn + 0.5);
  held.hold();
  held.update(8, {}, 1.6);
  assert.equal(held.wantTurn, rest);
  held.drag(0.1, 0); held.release(Infinity);
  assert.equal(Math.abs(held.spin), 0);
});

test('a quick reversal retraces the garage slide and a newer choice replaces any queued car', () => {
  const s = new Studio({ carModels: [{ dims: {} }], renderer: { width: 1280, height: 720 }, ui: { wipe() {} } });
  const swaps = [];
  s.model = 0; s._place = (i) => { swaps.push(i); s.model = i; }; s._draw = () => {};
  const step = (dt) => s.frame(dt, new Set(), { turn: 0, tilt: 0, zoom: 0 }, true);
  const finish = () => { for (let i = 0; i < 48; i++) step(0.05); };
  s._go(1, 1); for (let i = 0; i < 7; i++) step(0.05);
  const before = s.world.slice();
  s._go(0, -1); step(0);
  assert.deepEqual(s.world, before);
  finish();
  assert.deepEqual(swaps, []);
  s._go(1, 1); for (let i = 0; i < 12; i++) step(0.05);
  s._go(2, 1); s._go(1, -1); finish();
  assert.deepEqual(swaps, [1]);
  s._go(2, 1); s._go(2, 0);
  assert.equal(s.model, 2); assert.equal(s.slide, null);
});

function start() {
  storage.clear();
  const root = new El('div'), calls = [], camera = { frame: null, turned: 0, drag() { this.turned++; }, release() {}, zoomBy() {} };
  const ui = createUI(root, new Proxy({}, { get: (_, name) => (...args) => { calls.push([name, ...args]); return name === 'onStudio' && args[0] ? Promise.resolve(camera) : undefined; } }));
  ui.setTrack({ name: 'Test', length: 5000, points: new Float32Array([0, 0, 10, 0, 10, 10, 0, 10]), box: [0, 0, 10, 10], corners: [], sectorMarks: [1, 2] });
  const at = (name) => root.querySelector('[data-r=' + name + ']');
  const open = (label) => fire(at('titleMenu').querySelectorAll('.ag-row').find((r) => r.querySelector('.lab').firstChild.textContent === label), 'click');
  const shown = () => at('brStrip').querySelectorAll('.br-item').findIndex((n) => n.getAttribute('aria-checked') === 'true');
  const studio = () => calls.filter(([name]) => name === 'onStudio').map(([, id]) => id);
  return { ui, calls, camera, at, open, shown, studio };
}
const order = carGroups(MENU_CARS).flatMap((g) => g.cars);

test('the garage shows each car in turn and changes nothing until one is selected', async () => {
  const { ui, at, open, shown, studio } = start();
  ui.showTitle(TITLE);
  open('Garage');
  assert.equal(ui.screen, 'browse');
  await settled();
  assert.equal(shown(), 0); assert.equal(studio()[0], order[0].id);
  for (let i = 1; i <= order.length; i++) {
    ui.nav('right');
    const car = order[i % order.length];
    assert.equal(at('brName').textContent, car.name); assert.equal(studio().at(-1), car.id); assert.equal(shown(), i % order.length);
  }
  ui.nav('left');
  assert.equal(at('brName').textContent, order.at(-1).name);
  assert.equal(ui.settings.car, order[0].id);
  ui.nav('back');
  assert.equal(ui.screen, 'title'); assert.equal(studio().at(-1), null, 'the player’s own car goes back'); assert.equal(ui.settings.car, order[0].id);
});

test('Select makes the car the player’s before the studio closes, and returns to the page it was opened from', async () => {
  const { ui, calls, at, open } = start();
  ui.showTitle(TITLE);
  open('Singleplayer'); open('Car');
  await settled();
  fire(at('brStrip').querySelectorAll('.br-item')[2], 'click');
  assert.equal(at('brGo').textContent, 'Select');
  fire(at('brGo'), 'click');
  assert.equal(ui.settings.car, order[2].id);
  const names = calls.map(([name, a]) => name + ':' + a);
  assert.ok(names.lastIndexOf('onSetting:car') < names.lastIndexOf('onStudio:null'));
  assert.equal(ui.screen, 'title');
  assert.match(at('titleMenu').textContent, new RegExp('Car' + order[2].name));
});

test('the page speaks as a group of choices: one of them checked, one stop for the Tab key, the picture named', async () => {
  const { ui, at, open } = start();
  ui.showTitle(TITLE); open('Garage'); await settled();
  const items = at('brStrip').querySelectorAll('.br-item');
  assert.equal(at('brStrip').getAttribute('role'), 'radiogroup');
  assert.equal(items.length, MENU_CARS.length);
  assert.ok(items.every((n) => n.getAttribute('role') === 'radio'));
  ui.nav('right');
  assert.deepEqual(items.map((n) => n.tabIndex), items.map((_, i) => (i === 1 ? 0 : -1)));
  assert.equal(document.activeElement, items[1]);
  assert.equal(at('brStage').getAttribute('role'), 'img');
  assert.match(at('brStage').getAttribute('aria-label'), new RegExp(order[1].name));
});

test('the arrow keys and the letters: left and right are the page’s, what turns the picture is left to the game', async () => {
  const { ui, open, shown } = start();
  ui.showTitle(TITLE); open('Garage'); await settled();
  const press = (code) => { let taken = false; for (const fn of window.listeners.keydown.slice(-1)) fn({ code, target: document.body, preventDefault() { taken = true; } }); return taken; };
  assert.deepEqual(['ArrowRight', 'ArrowUp', 'KeyA', 'KeyD', 'KeyW'].map(press), [true, false, false, false, false]);
  assert.equal(shown(), 1);
  assert.ok(press('Escape')); assert.equal(ui.screen, 'title');
});

test('dragging the picture turns it, only while it is held; another screen coming up closes the studio', async () => {
  const { ui, camera, at, open, studio } = start(), stage = at('brStage');
  ui.showTitle(TITLE); open('Garage'); await settled();
  const e = (x) => ({ pointerId: 1, clientX: x, clientY: 5, timeStamp: x });
  fire(stage, 'pointermove', e(5)); assert.equal(camera.turned, 0);
  fire(stage, 'pointerdown', e(5)); fire(stage, 'pointermove', e(15)); assert.equal(camera.turned, 1);
  fire(stage, 'pointerup', e(15)); fire(stage, 'pointermove', e(25)); assert.equal(camera.turned, 1);
  ui.showIntro({ ...TITLE, grid: 4, cars: 20, weather: 'clear', timeOfDay: 'dusk' });
  assert.equal(ui.screen, 'intro'); assert.equal(studio().at(-1), null);
});

test('model credits stand with the car, and settings saved before the garage still load', async () => {
  const { ui, at, open } = start();
  ui.showTitle(TITLE); open('Garage'); await settled();
  for (const car of order) {
    assert.equal(at('brName').textContent, car.name);
    if (car.source) for (const word of [car.author, car.licence]) assert.ok(at('brNote').textContent.includes(word), car.id);
    ui.nav('right');
  }
  storage.set('alpenglow.settings.v1', JSON.stringify({ car: order[2].id, quality: 'low' }));
  assert.equal(createUI(new El('div'), {}).settings.car, order[2].id);
});
