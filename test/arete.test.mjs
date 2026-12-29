// The Arête GT3: its body, built by code, and the numbers that are its own (docs/ARETE.md).
import test from 'node:test';
import assert from 'node:assert/strict';
import { createAudioState, packParams } from '../src/audio/audio.js';
import { createKernel, paramLayout } from '../src/audio/kernel.js';
import { heatTint } from '../src/render/heattint.js';
import { ARETE } from '../src/sim/arete.js';
import { aeroDownforce, aeroDrag, classParams, driveForceAt, engineTorque, G, makeCarParams } from '../src/sim/params.js';
import { Race } from '../src/sim/race.js';
import { getTrack } from '../src/world/track/track.js';
import { ZONE } from '../src/world/carslot.js';
import { buildAreteCar } from '../src/world/cars/arete.js';
import { ARETE_META } from '../src/world/cars/coded.js';
import { CarMesh } from '../src/world/cars/arete/cad.js';
import { addCabin } from '../src/world/cars/arete/cabin.js';
import { along, nearest, panel, place, startsOn, straight } from '../src/world/cars/arete/cuts.js';
import { cutPanels, emitSkin } from '../src/world/cars/arete/panels.js';
import { AERO } from '../src/world/cars/arete/aero.js';
import { DOORS, PKG, TAIL } from '../src/world/cars/arete/form.js';
import { addShell } from '../src/world/cars/arete/shell.js';

const P = makeCarParams(classParams('gt3'), ARETE), car = buildAreteCar();

test('its body is whole: finite, inside the class\'s size, and light enough to race a field of them', () => {
  const { positions: p, normals: n, indices, zones } = car.body;
  assert.ok(p.every(Number.isFinite) && n.every(Number.isFinite), 'finite');
  assert.ok(indices.every(i => i < zones.length));
  const range = k => { let a = Infinity, b = -Infinity; for (let i = k; i < p.length; i += 3) { a = Math.min(a, p[i]); b = Math.max(b, p[i]); } return [a, b]; };
  const [x, y, z] = [0, 1, 2].map(range);
  assert.ok(x[1] - x[0] < 2.25 && Math.abs(x[0] + x[1]) < 0.01, `width with mirrors ${x}`);
  assert.ok(y[0] > 0.02 && y[1] < 1.40, `height ${y}`);
  assert.ok(z[1] - z[0] > 4.4 && z[1] - z[0] < 4.85, `length ${z}`);
  assert.ok(indices.length / 3 < 500e3, `${indices.length / 3} triangles`);
});

test('the dimensions in the catalog are those of the drawing', () => {
  const { wheelbase, trackF, trackR, wheelRadius, wheelRadiusR, length, height } = ARETE_META.dims, { wing, splitter } = AERO;
  const drawn = [PKG.wheelbase, 2 * PKG.halfTrackF, 2 * PKG.halfTrackR, PKG.tyreF.radius, PKG.tyreR.radius, wing.s + wing.chord - splitter.front, wing.h + 0.120];
  [wheelbase, trackF, trackR, wheelRadius, wheelRadiusR, length, height].forEach((v, i) => assert.ok(Math.abs(v - drawn[i]) < 1e-9, `${v} for ${drawn[i]}`));
});

test('nothing inside the doors and the haunches comes through their skin', () => {
  const skins = [[DOORS, -0.88, 0.30, 0.16, 0.69], [TAIL, 0.62, 0.90, 0.20, 0.84]];
  for (const [name, add] of [['cabin', addCabin], ['shell', m => addShell(m, m)]]) {
    const mesh = new CarMesh(); add(mesh); const p = mesh.build().positions;
    for (let i = 0; i < p.length; i += 3) for (const [skin, s0, s1, h0, h1] of skins) {
      const [s, w, h] = [p[i + 2], Math.abs(p[i]), p[i + 1]];
      if (s < s0 || s > s1 || h < h0 || h > h1 || w < 0.7) continue;
      const q = skin.frame(...place(skin, 'side', s, h)).p;
      if (Math.hypot(q[0] - s, q[2] - h) < 0.01) assert.ok(w < q[1] + 0.001, `${name} at ${[s, w, h].map(v => v.toFixed(3))}: skin at ${q[1].toFixed(3)}`);
    }
  }
});

test('the heat colours lie on its exhaust pipes', () => {
  const code = heatTint(ARETE_META.id), [x, y, z] = car.anchors.exhausts[1];
  const at = [/abs\(lp\.x\) - ([\d.]+)/, /lp\.y - ([\d.]+)/, /([\d.]+) - lp\.z/].map(r => +code.match(r)[1]);
  assert.ok(Math.hypot(at[0] - x, at[1] - y, at[2] - z) < 0.002, `${at} for a lip at ${[x, y, z]}`);
});

test('its V8 makes 580 N m at 6,500 rpm and 467 kW at 8,500, and no more', () => {
  let torque = [0, 0], power = [0, 0];
  for (let rpm = 1000; rpm <= P.limiterRpm; rpm += 50) { const t = engineTorque(P, rpm), kw = t * rpm * Math.PI / 30e3; if (t > torque[0]) torque = [t, rpm]; if (kw > power[0]) power = [kw, rpm]; }
  assert.ok(Math.abs(torque[0] - 580) < 2 && torque[1] === 6500, `${torque}`);
  assert.ok(Math.abs(power[0] - 467) < 3 && power[1] === 8500, `${power}`);
});

test('a race runs it on its own numbers, and its top speed is a GT3 car\'s, with sixth gear to spare', () => {
  const race = new Race({ track: getTrack('arvenne'), carCount: 1, playerSlot: 0, models: [{ id: ARETE_META.id, class: 'gt3', dims: car.dims }] }), p = race.player.p;
  assert.equal(p.mass, ARETE.vehicleMass + ARETE.driverMass + ARETE.fuelMass);
  assert.equal(p.aero.ClA, ARETE.aero.ClA);
  assert.equal(p.cylinders, 8);
  assert.equal(p.tire.mu, classParams('gt3').tire.mu, 'on the class\'s tyres');
  let v = 60;
  while (driveForceAt(p, v, 0) > aeroDrag(p, v) + 0.011 * (p.mass * G + aeroDownforce(p, v))) v += 0.1;
  assert.ok(v * 3.6 > 280 && v * 3.6 < 310, `${(v * 3.6).toFixed(0)} km/h`);
  assert.ok(v / p.wheelRadiusR * p.ratios.at(-1) * 30 / Math.PI < p.redline);
});

test('its V8 sounds without a turbo, unlike the class\'s V6 and the other V8', () => {
  const L = paramLayout(), loud = {};
  for (const voice of [80, 8, 6]) {
    const kernel = createKernel(48000), { params } = createAudioState(), l = new Float32Array(128), r = new Float32Array(128);
    Object.assign(params, { [L.RUN]: 1, [L.LIVE]: 1, [L.CYLINDERS]: voice, [L.RPM_IDLE]: ARETE.idleRpm, [L.RPM_MAX]: ARETE.limiterRpm, [L.RPM]: 8000, [L.THROTTLE]: 1, [L.GEAR]: 4 });
    kernel.setParams(params);
    let e = 0, edge = 0, last = 0;
    for (let b = 0; b < 400; b++) { kernel.process(l, r, 128); if (b >= 200) for (const x of l) { e += x * x; edge += (x - last) ** 2; last = x; } }
    assert.ok(e > 0 && Number.isFinite(e)); loud[voice] = edge / e;
  }
  assert.ok(loud[80] > 1.2 * loud[8] && loud[80] > 1.2 * loud[6], `brightness ${JSON.stringify(loud)}`);
  const listener = { x: 0, y: 1, z: 0, rx: 1, ry: 0, rz: 0, interior: 1, nose: 0, roof: true }, env = { evening: 0, crowd: 0, forest: 0, wet: 0, rain: 0 };
  const voice = (model) => { const st = createAudioState(), race = new Race({ track: getTrack('arvenne'), carCount: 1, playerSlot: 0, models: [model] }); packParams(st, { listener, player: race.player, cars: [], env }, 1 / 60); return st.params[L.CYLINDERS]; };
  assert.equal(voice(ARETE_META), 80);
  // and as a rival going by
  const race = new Race({ track: getTrack('arvenne'), carCount: 1, playerSlot: 0, models: [ARETE_META] }), rival = race.player, st = createAudioState(), kernel = createKernel(48000), l = new Float32Array(128), r = new Float32Array(128);
  for (let i = 0; i < 1200; i++) { race.step(1 / 60, { steer: 0, throttle: 1, brake: 0 }); race.clearEvents(); }
  let sum = 0; st.params[L.LIVE] = 1;
  for (let b = 0; b < 300; b++) { packParams(st, { listener: { pos: [rival.pos[0] + 6, rival.pos[1], rival.pos[2]], vel: [0, 0, 0], fwd: [0, 0, -1], right: [1, 0, 0], interior: 0, nose: 0, roof: false }, player: null, cars: [rival], env: { ...env, wind: 0, wallL: 60, wallR: 60, reflL: 0, reflR: 0, s: 0, trackLen: 1000 } }, 1 / 60); kernel.setParams(st.params); kernel.process(l, r, 128); for (const x of l) sum += x * x; }
  assert.ok(sum > 1e-3 && Number.isFinite(sum), `${sum}`);
  assert.equal(voice({ class: 'gt3' }), 6);
});

test('the nearest place on a sheet is the one a search of them all finds', () => {
  const smooth = (u, v) => [u, v * 0.9 + 0.02 * Math.sin(5 * u), 0.6 - 0.4 * v * v + 0.05 * Math.cos(3 * u)], steps = (u, v) => [Math.round(u * 8) / 8, Math.round(v * 8) / 8, 0.5];
  let seed = 7; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  for (const p of [smooth, steps]) for (const view of ['plan', 'side', 'front']) {            // (steps: many places equally near, and in one spot)
    const surface = { domain: [-2, 1.5, 0, 1], frame: (u, v) => ({ p: p(u, v), n: [-0.6, 0.6, 0.6] }) }, grid = startsOn(surface, view), axes = { plan: [0, 1], side: [0, 2], front: [1, 2] }[view], [x, y] = axes;
    assert.ok(grid.places.length > 1000);
    for (let i = 0; i < 400; i++) {
      const wide = i % 4 ? 1 : 30, a = (rnd() * 4 - 2.2) * wide, b = (rnd() * 1.4 - 0.2) * wide, top = i % 3 ? 1 : 0.4;
      let best = null, least = Infinity;
      for (const f of grid.places) { if (f.v > top) continue; const d = (f.p[x] - a) ** 2 + (f.p[y] - b) ** 2; if (d < least) { least = d; best = f; } }
      assert.equal(nearest(grid, axes, a, b, top), best, view + ' ' + [a, b, top]);
    }
  }
});

test('a curved cut from a corner of a panel leaves one boundary and the correct area', () => {
  // A flat plate of 1 m. The cut u = v²/2 starts in its corner. Integrating 1 - v²/2 gives 5/6.
  const flat = { domain: [0, 1, 0, 1], frame: (u, v) => ({ p: [u, v, 0], su: [1, 0, 0], sv: [0, 1, 0], n: [0, 0, 1] }) };
  const cut = Array.from({ length: 33 }, (_, i) => 1 - i / 32).map(v => [.5 * v * v, v]);
  const plate = panel(flat, [[[straight('', [0, 0], [1, 0]), straight('', [1, 0], [1, 1]), straight('', [1, 1], [.5, 1]), along('cut', cut)]]]);
  const [face] = cutPanels({ plate }, { cut: {} }).plate.faces, mesh = new CarMesh();
  assert.equal(emitSkin(mesh, flat, face, { zone: ZONE.PAINT }).length, 1);
  let area = 0;
  for (let t = 0; t < mesh.i.length; t += 3) {
    const [a, b, c] = mesh.i.slice(t, t + 3).map(j => mesh.point(j)), signed = .5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]));
    assert.ok(signed > 0);
    area += signed;
  }
  assert.ok(Math.abs(area - 5 / 6) < .0001);
});
