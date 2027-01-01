import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Cars } from '../src/render/cars.js';
import { makeCarParams } from '../src/sim/params.js';
import { makeRenderState } from '../src/sim/vehicle.js';
import { buildRB17Car } from '../src/world/cars/rb17.js';
import { PKG, SUSP_PTS } from '../src/world/cars/rb17/package.js';
import { ZONE } from '../src/world/carslot.js';

const rb17 = buildRB17Car({ sections: ['wheels', 'suspension'] });
const close = (a, b, tol = 1e-6) => assert.ok(Math.abs(a - b) < tol, `${a} != ${b}`);

test('RB17 free slick profiles have a crown, rounded shoulders and narrow sidewalls', () => {
  for (const [w, diameter, section] of [[rb17.wheel, .710, .347], [rb17.wheelRear, .730, .375]]) {
    let radius = 0, bead = Infinity, min = Infinity, max = -Infinity, shoulder = 0;
    for (let i = 0; i < w.zones.length; i++) {
      if (w.zones[i] !== ZONE.TYRE) continue;
      const x = w.positions[3 * i], r = Math.hypot(w.positions[3 * i + 1], w.positions[3 * i + 2]);
      radius = Math.max(radius, r);
      bead = Math.min(bead, r);
      min = Math.min(x, min);
      max = Math.max(x, max);
      if (Math.abs(x) > section * .47) shoulder = Math.max(shoulder, r);
    }
    close(2 * radius, diameter);
    close(max - min, section);
    close(max, -min);
    assert.ok(bead > .249 && bead < .253, 'outer rubber should meet the carbon flange');
    assert.ok(shoulder > radius - .065 && shoulder < radius - .025);
  }
});

test('the fixed caliper straddles the tilted brake disc at each wheel', () => {
  const { dims: d, body } = rb17;
  for (const rear of [false, true]) {
    const w = rear ? rb17.wheelRear : rb17.wheel;
    const tilt = rear ? -d.camberR : -d.camberF, c = Math.cos(tilt), s = Math.sin(tilt);
    const hub = (rear ? d.trackR : d.trackF) / 2, height = rear ? d.wheelRadiusR : d.wheelRadius;
    let inner = Infinity, outer = 0, inFace = Infinity, outFace = -Infinity;
    for (let i = 0; i < w.zones.length; i++) {
      if (w.zones[i] !== ZONE.DISC) continue;
      const a = w.positions[3 * i], r = Math.hypot(w.positions[3 * i + 1], w.positions[3 * i + 2]);
      inner = Math.min(inner, r);
      outer = Math.max(outer, r);
      inFace = Math.min(inFace, a);
      outFace = Math.max(outFace, a);
    }
    for (const side of [-1, 1]) {
      const part = (rear ? PKG.PART.UPRIGHT_RL : PKG.PART.UPRIGHT_FL) + (side > 0 ? 1 : 0);
      let inGap = Infinity, outGap = Infinity;
      for (let i = 0; i < body.parts.length; i++) {
        if (body.parts[i] !== part) continue;
        const x = side * body.positions[3 * i] - hub, y = body.positions[3 * i + 1] - height;
        const z = body.positions[3 * i + 2] - (rear ? .5 : -.5) * d.wheelbase;
        const a = c * x + s * y, r = Math.hypot(z, c * y - s * x);
        if (r <= inner + .003 || r >= outer - .003) continue;
        if (a < inFace) inGap = Math.min(inGap, inFace - a);
        else outGap = Math.min(outGap, a - outFace);
      }
      close(inGap, .0032);
      close(outGap, .0032);
    }
  }
});

test('all front suspension pickups follow the steering upright through lock', () => {
  const P = PKG.PART, f = SUSP_PTS.front, { steerLock, crawlLock, droop, bumpF } = makeCarParams('rb17');
  // The slides follow the turning joint to the second order. The wider lock is for parking speed only.
  const poses = [];
  for (const comp of [-droop, .008, bumpF]) for (const [lock, reach] of [[steerLock, .001], [crawlLock, .004]]) poses.push([-lock, comp, reach], [lock, comp, reach]);
  for (const side of [-1, 1]) {
    const left = side < 0, x0 = side * PKG.halfTrackF;
    const links = [
      [left ? P.SUSP_FL : P.SUSP_FR, f.upperOut],
      [left ? P.LOWER_FL : P.LOWER_FR, f.lowerOut],
      [left ? P.TRACK_ROD_FL : P.TRACK_ROD_FR, f.trackRodOut],
      [left ? P.PUSH_ROD_FL : P.PUSH_ROD_FR, f.pushOut],
    ];
    for (const [part, [z, w, y]] of links) {
      assert.ok(rb17.body.parts.includes(part));
      for (const [steer, comp, reach] of poses) {
        const p = [side * w, y, z];
        for (const a of rb17.articulations.filter(a => a.part === part)) {
          const x = (p[0] - a.from[0]) / (a.to[0] - a.from[0]);
          const t = Math.max(0, Math.min(x, 1)) * (a.channel === 'steer' ? steer : comp) ** (a.power ?? 1);
          for (let k = 0; k < 3; k++) p[k] += t * a.offset[k];
        }
        const dx = side * w - x0, dz = z - PKG.sFront;
        const x1 = x0 + Math.cos(steer) * dx - Math.sin(steer) * dz;
        const z1 = PKG.sFront + Math.sin(steer) * dx + Math.cos(steer) * dz;
        assert.ok(Math.hypot(p[0] - x1, p[2] - z1) < reach);
        close(p[1], y + comp);
      }
    }
  }
});

test('steering and spin preserve the inclined axle and the ground plane, including motion-blur clamping', () => {
  const cars = new Cars(rb17, 1), state = makeRenderState();
  state.quat.set([0, 0, 0, 1]);
  const corner = (k, steer, spin) => {
    const front = k < 2, side = k % 2 ? 1 : -1, d = rb17.dims, w = state.wheels[k];
    w.pos.set([side * (front ? d.trackF : d.trackR) / 2, front ? d.wheelRadius : d.wheelRadiusR, (front ? -1 : 1) * d.wheelbase / 2]);
    w.steer = front ? steer : 0;
    w.spin = spin;
  };
  const check = (k, steer, prev) => {
    const wb = cars.wheels, base = k * 48, o = base + (prev ? 12 : 0);
    const side = k % 2 ? 1 : -1, yaw = k < 2 ? steer : 0;
    const camber = (k < 2 ? -2.5 : -1.5) * Math.PI / 180;
    close(wb[o], side * Math.cos(yaw) * Math.cos(camber));
    close(wb[o + 4], -Math.sin(camber));
    close(wb[o + 8], side * Math.sin(yaw) * Math.cos(camber));
    // The contact plane in wheel space must still be model-up after any steering and spin.
    const plane = base + (prev ? 44 : 40);
    for (let j = 0; j < 3; j++) close(wb[plane + j], wb[o + 4 + j]);
    close(wb[plane + 3], wb[o + 7]);
    close(Math.hypot(wb[o + 1], wb[o + 5], wb[o + 9]), 1);
    close(Math.hypot(wb[o + 2], wb[o + 6], wb[o + 10]), 1);
  };
  let lastSteer = 0;
  for (const [steer, spin] of [[0, 0], [.19, .2], [-.22, 4.7], [.06, 2.1]]) {
    for (let k = 0; k < 4; k++) corner(k, steer, spin);
    cars.set(0, state, 0, 0);
    for (let k = 0; k < 4; k++) {
      check(k, steer, false);
      check(k, lastSteer, true);
    }
    lastSteer = steer;
  }
});

test('dust follows distance and excursions, survives cabin motion and washes off in rain', () => {
  const cars = new Cars(rb17, 2);
  const dust = (i) => cars.liveries[i * (cars.liveries.length / 2) + 27]; // CarData.grime, beside prevCabin
  assert.equal(dust(0), 0);
  cars.advanceGrime(0, 4000, 0, 0);
  for (let n = 0; n < 400; n++) cars.advanceGrime(1, 10, 0, 0);
  close(dust(0), dust(1));
  assert.ok(dust(0) > 0.2 && dust(0) < 0.25);
  cars.advanceGrime(0, 60, 4, 0);
  const dirty = dust(0);
  assert.ok(dirty > 2 * dust(1) && dirty < 1);
  cars.setCabin(0, 0.1, 0.2, 0.3);
  cars.advanceGrime(0, 0, 0, 1);
  assert.equal(dust(0), dirty);
  cars.advanceGrime(0, 4500, 0, 1);
  assert.ok(dust(0) < dust(1) && dust(0) > 0);
  cars.setLivery(0, [0.9, 0.8, 0.1], [0, 0, 0], 1);
  assert.equal(dust(0), 0);
  assert.ok(dust(1) > 0.2);
});

test('wheel instances keep the fitted compound and the wear and dirt of their own corner', () => {
  const cars = new Cars(rb17, 2), state = makeRenderState();
  state.quat.set([0, 0, 0, 1]);
  const ty = { compound: { id: 'wet' }, wear: [0.32, 0.15, 0.5, 0], dirt: [0, 1, 0.25, 0.75] };
  const data = (car, k) => cars.wheels[((k >> 1) * 4 + car * 2 + (k & 1)) * 48 + 28];
  for (const [id, expected] of [['wet', 3], ['inter', 2], ['medium', 1]]) {
    ty.compound.id = id;
    cars.set(1, state, 0, 0, null, ty);
    for (let k = 0; k < 4; k++) {
      const bits = Math.abs(data(1, k));
      assert.equal(Math.sign(data(1, k)), k % 2 ? 1 : -1);
      assert.equal(bits >>> 16, expected);
      close(((bits >>> 8) & 255) / 255, ty.wear[k], 0.002);
      close((bits & 255) / 255, ty.dirt[k], 0.002);
    }
  }
  // The same grooves apply to wear-free sets. Both condition bytes stay clear.
  for (const [id, expected] of [['wet', 3], ['inter', 2], ['soft', 1]]) {
    cars.set(0, state, 0, 0, null, { compound: { id } });
    assert.equal(data(0, 3), expected * 65536);
  }
  cars.set(0, state, 0, 0, null);
  assert.equal(data(0, 3), 65536);
});
