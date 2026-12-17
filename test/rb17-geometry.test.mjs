import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CarCamera } from '../src/game/camera.js';
import { buildRB17Car } from '../src/world/cars/rb17.js';
import { ZONE } from '../src/world/carslot.js';
import { PKG } from '../src/world/cars/rb17/package.js';
import { panelFrame, panelHeight } from '../src/world/cars/rb17/body.js';
import { CarMesh, emitSurface } from '../src/world/cars/rb17/cad.js';

const car = buildRB17Car();
const stationary = [car.body, car.glazing, car.lampCovers];
const mm = length => Math.round(1000 * length);

test('a curved trim through a cell corner retains one boundary and the correct area', () => {
  const mesh = new CarMesh();
  const plane = { frame: (u, v) => ({ p: [u, v, 0], n: [0, 0, 1] }) };
  // The parabola meets the grid at the origin. Integrating 1 - v²/2 gives 5/6.
  const { loops } = emitSurface(mesh, plane, [0, 1], [0, 1], {
    mirror: false, trim: (u, v) => u - .5 * v * v, trimError: () => .0001,
  });
  assert.equal(loops.length, 1);
  let area = 0;
  for (let i = 0; i < mesh.i.length; i += 3) {
    const [a, b, c] = mesh.i.slice(i, i + 3).map(j => mesh.uv.slice(2 * j, 2 * j + 2));
    const signed = .5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]));
    assert.ok(signed > 0);
    area += signed;
  }
  assert.ok(Math.abs(area - 5 / 6) < .0001);
});

test('the complete ready-to-drive RB17 fits its stated static envelope', () => {
  const { dims } = car;
  assert.equal(PKG.sRear - PKG.sFront, 3.150);
  assert.equal(dims.wheelbase, 3.150);
  assert.equal(PKG.sFront, -.5 * dims.wheelbase);
  assert.equal(mm(dims.trackF), mm(2 * PKG.halfTrackF));
  assert.equal(mm(dims.trackR), mm(2 * PKG.halfTrackR));
  assert.equal(dims.camberF, -2.5 * Math.PI / 180);
  assert.equal(dims.camberR, -1.5 * Math.PI / 180);
  let aft = -Infinity, front = Infinity, right = -Infinity, left = Infinity, top = 0;
  for (const { positions: p, indices } of stationary) {
    // Only referenced points contribute to the rendered surface.
    for (const i of indices) {
      left = Math.min(left, p[3 * i]);
      right = Math.max(right, p[3 * i]);
      top = Math.max(top, p[3 * i + 1]);
      front = Math.min(front, p[3 * i + 2]);
      aft = Math.max(aft, p[3 * i + 2]);
    }
  }
  assert.equal(mm(front), mm(PKG.sFrontWingLE));
  assert.equal(mm(aft), mm(PKG.sTailEnd));
  assert.equal(mm(aft - front), mm(dims.length));
  assert.equal(mm(top), mm(dims.height));
  assert.equal(mm(right - left), mm(dims.bodyworkWidth));
  for (const [wheel, track, tilt] of [[car.wheel, dims.trackF, dims.camberF], [car.wheelRear, dims.trackR, dims.camberR]]) {
    const c = Math.cos(tilt), s = Math.sin(tilt), p = wheel.positions;
    for (const i of wheel.indices) {
      const w = track / 2 + p[3 * i] * c + p[3 * i + 1] * s;
      right = Math.max(right, w);
      left = Math.min(left, -w);
    }
  }
  assert.equal(mm(right - left), mm(dims.width));
});

test('the shoulder rises out of the front outlet before falling over the wheel', () => {
  for (const [s, lip, middle] of [[-1.78, .956, .974], [-1.70, .966, .984], [-1.57, .971, .992]]) {
    const h = panelHeight('bonnet', s, lip), floor = panelHeight('fenderF', s, lip);
    assert.ok(h !== null && floor !== null && h - floor > .005, 'room for the folded lip and vent');
    const slope = w => {
      const { n } = panelFrame('fenderF', s, w);
      return -n[1] / n[2];
    };
    assert.ok(slope(middle + .004) > slope(middle - .004), 'rising transverse section');
    assert.ok(slope(middle + .027) < 0, 'outer return');
  }
  for (let j = 0; j <= 32; j++) {
    // This part of the net has a fast change of parameter spacing.
    const w = .924 + j * .001;
    const { p } = panelFrame('fenderF', -1.19, w);
    assert.ok(Math.hypot(p[0] + 1.19, p[1] - w) < 1e-6);
  }
});

test('the complete RB17 stays within the triangle budget including all four wheels', () => {
  let triangles = 0;
  for (const mesh of [...stationary, car.wheel, car.wheel, car.wheelRear, car.wheelRear]) {
    assert.ok(mesh.indices.length > 0);
    triangles += mesh.indices.length / 3;
  }
  assert.ok(triangles <= 1_500_000, `assembled RB17 has ${triangles} triangles`);
});

test('the driving camera uses the fitted RB17 eye without a second seat lift', () => {
  const { rig } = new CarCamera(car.anchors, car.dims, car.class);
  assert.deepEqual(rig.cockpit, car.anchors.driverEye);
  assert.equal(rig.cockpitPitch, car.anchors.cockpitPitch);
});

test('the display and all 15 shift lights map to the rotating controls', () => {
  const { positions, zones, parts } = car.body;
  const { wheelDisplay, shiftLights: [left, right] } = car.anchors;
  const { centre, up, right: across } = wheelDisplay;
  const rig = car.articulations.find(a => a.channel === 'steer' && a.part === PKG.PART.STEER_WHEEL);
  assert.ok(rig);
  const lamps = new Set(), corners = new Set();
  const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
  for (let i = 0; i < zones.length; ++i) {
    if (zones[i] !== ZONE.DISPLAY && zones[i] !== ZONE.SHIFTLED) continue;
    assert.equal(parts[i], rig.part);
    const p = positions.subarray(3*i, 3*i + 3);
    if (zones[i] === ZONE.SHIFTLED) {
      const cell = Math.floor(15 * (p[0] - left) / (right - left));
      assert.ok(cell >= 0 && cell < 15);
      lamps.add(cell);
    } else {
      const d = centre.map((v, k) => p[k] - v);
      const u = dot(d, across) / dot(across, across);
      const v = dot(d, up) / dot(up, up);
      assert.ok(Math.abs(dot(d, rig.axis)) < 1e-6);
      assert.ok(Math.abs(u) <= 1.00001 && Math.abs(v) <= 1.00001);
      if (Math.abs(u) > .99999 && Math.abs(v) > .99999) corners.add([Math.sign(u), Math.sign(v)].join());
    }
  }
  assert.equal(corners.size, 4);
  assert.equal(lamps.size, 15);
});
