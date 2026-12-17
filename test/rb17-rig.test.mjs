import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { RoadControls } from '../src/game/roadControls.js';
import { buildRB17Car } from '../src/world/cars/rb17.js';
import { ZONE } from '../src/world/carslot.js';
import { panelHeight } from '../src/world/cars/rb17/body.js';
import { PKG } from '../src/world/cars/rb17/package.js';
import { ghEvalAtSW } from '../src/world/cars/rb17/greenhouse.js';
import { bindMotion } from '../tools/rb17/preview/motion.js';

const car = buildRB17Car({ sections: ['greenhouse', 'suspension'] });
const P = PKG.PART;
const rest = { wiper: 0, door: 0, passengerDoor: 0, steer: 0, compFL: 0, compFR: 0, compRL: 0, compRR: 0 };

function viewer(source) {
  const geometry = new THREE.BufferGeometry();
  const position = new THREE.BufferAttribute(source.positions.slice(), 3);
  geometry.setAttribute('position', position);
  geometry.setAttribute('normal', new THREE.BufferAttribute(source.normals.slice(), 3));
  const apply = bindMotion(THREE, car, { geometry }, {}, source.parts);
  return {
    pose: values => apply({ ...rest, ...values }),
    point: i => new THREE.Vector3().fromBufferAttribute(position, i),
    reset() { apply(rest); assert.deepEqual(position.array, source.positions); },
  };
}

test('both pivots stay inside the closed skins and the painted links sit flush across the joint', () => {
  const { positions, parts, zones, labels } = car.body;
  const index = labels.findIndex(([, label]) => label === 'hingeJournal');
  assert.ok(index >= 0);
  const faces = new Set(), bearings = new Set();
  for (let i = 0; i < parts.length; i++) {
    const journal = i >= labels[index][0] && i < labels[index+1][0];
    if (!journal && (zones[i] !== ZONE.PAINT || ![P.DOOR_L, P.DOOR_R].includes(parts[i]))) continue;
    const [x,h,s] = positions.subarray(3*i, 3*i+3), w = Math.abs(x);
    const side = x < 0 ? P.DOOR_L : P.DOOR_R;
    if (journal) {
      const skin = h > .8 ? ghEvalAtSW(s,w).h : panelHeight('bonnet',s,w);
      assert.ok(h < skin, 'exposed pivot');
      assert.equal(parts[i], 0);
      bearings.add(side + (h > .8 ? 'roof' : 'sill'));
    } else {
      // Between the two panels the link bridges the shut line.
      if (s > -.781 && s < -.761) continue;
      const panel = s <= -.781 ? 'bonnet' : 'clam';
      assert.equal(parts[i], side);
      assert.ok(Math.abs(h - panelHeight(panel,s,w)) < .0002, 'raised shoulder cover');
      faces.add(side + panel);
    }
  }
  assert.equal(faces.size, 4);
  assert.equal(bearings.size, 4);
});

test('the side glass and door moulding follow the same hinge and leave the other side parked', () => {
  for (const source of [car.body, car.glazing]) {
    const { parts, indices, positions } = source;
    for (let j = 0; j < indices.length; j += 3) {
      const k = parts[indices[j]];
      if (k !== parts[indices[j+1]] || k !== parts[indices[j+2]]) assert.fail('face straddles two actuators');
    }
    const view = viewer(source);
    for (const hinge of car.articulations.filter(a => a.channel === 'door' || a.channel === 'passengerDoor')) {
      const moving = parts.indexOf(hinge.part), fixed = parts.indexOf(hinge.part === P.DOOR_L ? P.DOOR_R : P.DOOR_L);
      assert.ok(moving >= 0 && fixed >= 0);
      const origin = new THREE.Vector3(...hinge.pivot), axis = new THREE.Vector3(...hinge.axis);
      const v = new THREE.Vector3().fromArray(positions, 3*moving);
      for (const t of [.25, .5, 1]) {
        view.pose({ [hinge.channel]: t });
        const expected = v.clone().sub(origin).applyAxisAngle(axis, t*hinge.angle[1]).add(origin);
        assert.ok(view.point(moving).distanceTo(expected) < 1e-6);
        assert.deepEqual(view.point(fixed), new THREE.Vector3().fromArray(positions, 3*fixed));
      }
      view.reset();
    }
  }
});

test('rubber follows the curved glass between the sampled wiper angles and returns to centre', () => {
  const view = viewer(car.body), lip = [];
  car.body.parts.forEach((part, i) => {
    if (part !== P.WIPER_BLADE) return;
    const p = view.point(i);
    if (Math.abs(p.x) < 1e-6 && p.y < ghEvalAtSW(p.z, 0).h) lip.push(i);
  });
  assert.ok(lip.length > 10);
  for (let i = -19; i <= 19; i++) {
    view.pose({ wiper: i/19 });
    for (const id of lip) {
      const p = view.point(id), screen = ghEvalAtSW(p.z, p.x);
      assert.ok(screen.v < 1);
      const gap = (p.y - screen.h)*screen.n[2] + .0003; // glass recess in greenhouse.js
      assert.ok(gap > -1e-5 && gap < .0004, 'edge to windscreen ' + gap);
      assert.ok(Math.sign(p.x) === Math.sign(i) || Math.abs(p.x) < 1e-7);
    }
  }
  view.reset();
});

test('rear compression keeps each inner mount fixed and moves all five outer ends', () => {
  const view = viewer(car.body), ids = [P.SUSP_RL, P.LOWER_RL, P.PUSH_ROD_RL, P.TOE_RL, P.SHAFT_RL];
  const ends = ids.map(id => {
    let root, tip;
    car.body.parts.forEach((p, i) => {
      if (p !== id) return;
      const x = view.point(i).x;
      if (!root || x > root.x) root = { x, i, h: view.point(i).y };
      if (!tip || x < tip.x) tip = { x, i, h: view.point(i).y };
    });
    return { root, tip };
  });
  for (const delta of [-.025, .012]) {
    view.pose({ compRL: delta });
    for (const { root, tip } of ends) {
      assert.ok(Math.abs(view.point(root.i).y - root.h) < .0001);
      assert.ok(Math.abs(view.point(tip.i).y - tip.h - delta) < .0001);
    }
  }
  view.reset();
});

test('the driver can override automatic equipment and doors close when driving away', () => {
  const c = new RoadControls(), r = {};
  c.handle({ door: true }, 0);
  c.pose(r, 1.4, 0, 0);
  assert.equal(r.door, 1);
  assert.equal(r.passengerDoor, 0);
  c.handle({ passengerDoor: true }, 0);
  c.pose(r, 1.4, 0, 0);
  assert.equal(r.passengerDoor, 1);
  c.pose(r, 1, 5, 0);
  assert.equal(r.door + r.passengerDoor, 0);
  assert.match(c.handle({ door: true }, -4), /Stop/);
  assert.equal(r.wiper, 0);
  c.pose(r, .15, 0, 1);
  assert.ok(r.wiper < 0);
  c.handle({ wipe: true }, 0);
  c.pose(r, .15, 0, 0);
  assert.ok(r.wiper < -.95);
  c.handle({ wipe: true }, 0);
  for (let i = 0; i < 60; i++) c.pose(r, 1/60, 0, 1);
  assert.equal(r.wiper, 0);
  for (const value of [1, 0, .4]) {
    c.handle({ lamps: true }, 0);
    assert.equal(c.light(.4), value);
  }
});
