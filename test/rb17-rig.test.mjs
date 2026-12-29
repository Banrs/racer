import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { Cars } from '../src/render/cars.js';
import { mirrorEye, mirrorFaces } from '../src/render/mirrors.js';
import { Windscreen } from '../src/render/windscreen.js';
import { RoadControls } from '../src/game/roadControls.js';
import { makeCarParams } from '../src/sim/params.js';
import { ZONE } from '../src/world/carslot.js';
import { PART as P } from '../src/world/cars/redbull_rb17.js';
import { cabinFromGlass } from '../tools/bake/cabin.mjs';
import { joined, readRB17, readSections } from '../tools/rb17/model.mjs';
import { bindMotion } from '../tools/rb17/preview/motion.js';
import { corner, dot, inCar, length, piecesOf, sub, vertical } from './rb17-mesh.mjs';

const { greenhouse, suspension, body: panels } = readSections();
const car = { ...readRB17(), body: joined([...greenhouse, ...suspension]) };
// The windscreen where a place lies above or below it: { y, n }, its height and its normal there.
const screenAt = vertical(car.glazing, i => car.glazing.parts[i] === 0 && car.glazing.normals[3 * i + 1] > 0);
const screen = ({ x, z }) => screenAt(x, z)[0];
const rest = { wiper: 0, door: 0, passengerDoor: 0, steer: 0, compFL: 0, compFR: 0, compRL: 0, compRR: 0 };

test('both RB17 door windows follow independent hinges and mirrors look back from the driver eye', () => {
  const { windows } = cabinFromGlass(car);
  assert.deepEqual(windows.hinges.map(h => h.channel), ['door', 'passengerDoor']);
  assert.ok(windows.span > 1.6 && windows.span < 1.8 && windows.height > 0.28 && windows.height < 0.36);
  const faces = mirrorFaces(car), eye = car.anchors.driverEye;
  assert.equal(faces.length, 2);
  assert.ok(faces[0].C[0] * faces[1].C[0] < 0);
  for (const { C, N, ku, kv } of faces) {
    assert.equal(ku, 1 / 1.8);
    assert.equal(ku, kv);
    const offset = new THREE.Vector3(...eye).sub(new THREE.Vector3(...C));
    const normal = new THREE.Vector3(...N);
    const d = offset.dot(normal);
    assert.ok(d > 0);
    const virtual = mirrorEye([], eye, C, N, d, ku);
    const beam = new THREE.Vector3(...C).sub(new THREE.Vector3(...virtual));
    assert.ok(Math.abs(beam.length() * (1 + 2 * ku * d) - offset.length()) < 1e-6);
    assert.ok(beam.normalize().dot(offset.negate().normalize().reflect(normal)) > 0.99999);
    assert.ok(beam.z > 0.9 && beam.x * C[0] > 0, 'the centre ray covers the lane on that side');
  }
});

test('runoff integrates travelled distance without moving old trails on braking or pause', () => {
  const cars = new Cars(car, 1);
  cars.advanceWater(0, 52, 0.5);
  const [wind, gravity] = cars.runoff;
  assert.ok(Math.abs(wind - 0.225) < 1e-6 && gravity > 0);
  cars.advanceWater(0, 0, 0.5);
  assert.equal(cars.runoff[0], wind);
  assert.ok(Math.abs(cars.runoff[1] - gravity - 0.011) < 1e-6);
  const paused = cars.runoff.slice();
  cars.advanceWater(0, 72, 0);
  assert.deepEqual(cars.runoff, paused);
});

function viewer(source) {
  const geometry = new THREE.BufferGeometry(), parked = source.positions.map(x => x + 0);     // (0 for the -0 of a mirrored corner)
  const position = new THREE.BufferAttribute(parked.slice(), 3);
  geometry.setAttribute('position', position);
  geometry.setAttribute('normal', new THREE.BufferAttribute(source.normals.slice(), 3));
  const apply = bindMotion(THREE, car, { geometry }, {}, source.parts);
  return {
    pose: values => apply({ ...rest, ...values }),
    point: i => new THREE.Vector3().fromBufferAttribute(position, i),
    reset() { apply(rest); assert.deepEqual(position.array, parked); },
  };
}

test('both pivots stay inside the closed skins and the painted links sit flush across the joint', () => {
  const [upper] = greenhouse, above = vertical(joined([upper, ...panels])), piece = piecesOf(upper), faces = new Set();
  // The journals: the pieces that lie all round the axis of a hinge, one in the sill and one in the roof.
  for (const { pivot, axis } of car.articulations.filter(a => ['door', 'passengerDoor'].includes(a.channel))) {
    const around = new Map();
    upper.zones.forEach((_, i) => {
      const v = sub(corner(upper, i), pivot), along = dot(v, axis), off = length(v.map((x, k) => x - along * axis[k]));
      if (!around.has(piece[i])) around.set(piece[i], []);
      around.get(piece[i]).push({ i, along, off });
    });
    const journals = [...around.values()].filter(all => all.every(({ off }) => off < .002)).flat();
    assert.deepEqual([...new Set(journals.map(({ along }) => (along > .2 ? 'roof' : 'sill')))].sort(), ['roof', 'sill']);
    for (const { i } of journals) {
      const [x, y, z] = corner(upper, i);
      assert.ok(above(x, z)[0].y > y + .0005, 'exposed pivot');
      assert.equal(upper.parts[i], 0);
    }
  }
  // The painted face of the links against the skin across the gap round them, along the normal halfway between the two.
  const skin = panels.filter(({ name }) => ['body/bonnet', 'body/clam'].includes(name)).flatMap(mesh => [...mesh.zones.keys()]
    .filter(i => mesh.zones[i] === ZONE.PAINT && !mesh.parts[i] && mesh.normals[3 * i + 1] > .9).map(i => ({ panel: mesh.name, p: corner(mesh, i), n: mesh.normals.subarray(3 * i, 3 * i + 3) })));
  const beside = skin.filter(({ p: [x, , z] }) => Math.abs(x) > .44 && Math.abs(x) < .6 && z > -.9 && z < -.6);
  upper.zones.forEach((zone, i) => {
    if (zone !== ZONE.PAINT || ![P.DOOR_L, P.DOOR_R].includes(upper.parts[i]) || upper.normals[3 * i + 1] < .9) return;
    const p = corner(upper, i), { panel, p: q, n } = beside.reduce((a, b) => (length(sub(b.p, p)) < length(sub(a.p, p)) ? b : a));
    assert.equal(upper.parts[i], p[0] < 0 ? P.DOOR_L : P.DOOR_R);
    if (length(sub(p, q)) > .006) return;
    assert.ok(Math.abs(dot(sub(p, q), n.map((x, k) => (x + upper.normals[3 * i + k]) / 2))) < .0002, `raised shoulder cover at ${inCar(p)}`);
    faces.add(upper.parts[i] + panel);
  });
  assert.equal(faces.size, 4);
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

test('the RB17 pane follows the two rendered wiper poses through manual operation and parking', () => {
  const cars = new Cars(car, 1), water = new Windscreen();
  const cabin = car.cabin = cabinFromGlass(car);
  assert.ok(cabin?.glass, 'driverEye locates the closed cabin');
  assert.equal(cars.glassOf(-1, water.frame), false);
  const frame = water.frame, u = water.u, rig = car.wiper;
  const view = viewer(car.body);
  let tip = -1;
  car.body.parts.forEach((part, i) => {
    if (part !== P.WIPER_BLADE) return;
    const p = view.point(i);
    if (Math.abs(p.x) < 1e-6 && p.z > -.86601 && p.y < screen(p).y + .0003) tip = i;
  });
  assert.ok(tip >= 0);
  const radius = (pose) => {
    view.pose({ wiper: pose });
    const p = view.point(tip);
    return Math.hypot(p.x, (p.y - rig.pivot[1]) * frame[14] + (p.z - rig.pivot[2]) * frame[15]);
  };
  // Use spray alone. The switch can run and park a blade after the rain stops.
  function set(previous, current) {
    cars.body[45] = previous;
    cars._keepArt(0);
    cars.body[45] = current;
    assert.ok(cars.glassOf(0, frame));
    water.set(frame, 0, 42, 1 / 60, 'rb17', 5e-7);
    assert.equal(water.active, true);
    water.reset = false; // The renderer consumes reset after submitting the first step.
    assert.equal(u[15], Number(previous !== current));
    assert.ok(Math.abs(u[19] - (current - previous) * rig.max * 60) < 1e-5);
    if (previous === current) return;
    assert.ok(Math.abs(u[16] - previous * rig.max) < 1e-6);
    assert.ok(Math.abs(u[17] - current * rig.max) < 1e-6);
    assert.ok(Math.abs(u[12] - 0.5) < 1e-6 && u[13] < 0);
    assert.ok(Math.abs(u[14] - radius(current)) < 0.0001);
    assert.ok(Math.abs(u[53] - radius(previous)) < 0.0001);
    assert.ok(Math.abs(u[55] - radius((previous + current) * 0.5)) < 0.0001);
    if (Math.abs(u[17]) <= 26 * Math.PI / 180) assert.ok(u[14] > 0.77 && u[14] < 0.8);
    assert.ok(u[14] * u[18] > 0.141 && u[14] * u[18] < 0.145);
  }
  set(0, -0.12);
  set(-0.96, -0.997);
  assert.equal(u[38], 0);
  // A turn between samples releases at the observed pose. Pausing cannot
  // change direction, generate a second release or advance the film clock.
  const snapshot = u.slice();
  water.set(frame, 0, 42, 0, 'rb17', 5e-7);
  assert.deepEqual(u, snapshot);
  set(-0.997, -0.99);
  assert.ok(Math.abs(u[32] + 0.997 * rig.max) < 1e-6);
  assert.equal(u[33], -1);
  assert.ok(u[38] > 0 && u[38] < 1);
  set(-0.1, 0);
  assert.equal(u[38], 0);
  set(0, 0);
  assert.equal(u[38], 1);
  set(0, 0);
  assert.equal(u[38], 0);
  set(0, 0.1);
  set(0.9, 1);
});

test('a fitted wiper clears the pane only while its blade is drawn sweeping', () => {
  const water = new Windscreen(), frame = water.frame;
  frame[0] = frame[5] = frame[10] = 1;
  frame.set([0.38, 0.925, -0.45, 0.45, 0.95, 1, 0, -0.05, 0.6, 1, 0, 1, 0, 0], 14);
  for (const phase of [0, 1, 0]) {                     // (cars.js holds the phase at 0 while the blade is parked)
    frame[27] = phase;
    water.set(frame, 0.04, 50, 1 / 60, 'fitted');
    water.reset = false;
    assert.equal(water.u[15], Number(phase > 0));
  }
});

test('pane airflow uses wind relative to the car, including sideslip', () => {
  const water = new Windscreen(), frame = water.frame;
  frame[0] = frame[5] = frame[10] = 1;
  frame.set([0.38, 0.925, -0.45, 0.45, 0.95], 14);
  water.set(frame, 1, 50, 1 / 30, 'rb17', 0, null, [3, 0, -50], [-4, 0, 2]);
  assert.equal(water.u[40], -7);
  assert.equal(water.u[41], 2);
  assert.ok(Math.abs(water.u[49] - 0.38 * 52) < 1e-5);
  water.reset = false;
  water.set(frame, 1, 50, 1 / 30, 'rb17', 0, null, [0, 0, -50], [0, 0, -50]);
  assert.equal(water.u[49], 0);
  assert.ok(Math.abs(water.rain.volume - 10e6 / 3600 * 0.9 * 0.95 * 0.925 / 30) < 1e-4);
  water.set(frame, 1, 50, 1 / 30, 'rb17', 0, null, [0, 0, -50], [0, 0, 0]);
  assert.equal(water.u[40], 0);
  assert.equal(water.u[41], 0);
});

test('rubber follows the curved glass between the sampled wiper angles and returns to centre', () => {
  const view = viewer(car.body), lip = [];
  car.body.parts.forEach((part, i) => {
    if (part !== P.WIPER_BLADE) return;
    const p = view.point(i);
    if (Math.abs(p.x) < 1e-6 && p.y < screen(p).y + .0003) lip.push(i);
  });
  assert.ok(lip.length > 10);
  for (let i = -91; i <= 91; i++) {
    view.pose({ wiper: i/91 });
    for (const id of lip) {
      const p = view.point(id), { y, n } = screen(p), gap = (p.y - y) * n[1];
      assert.ok(gap > 0 && gap < .0004, 'edge to windscreen ' + gap);
      assert.ok(Math.sign(p.x) === Math.sign(i) || Math.abs(p.x) < 1e-7);
    }
  }
  view.reset();
});

test('rubber ribs follow the local glass normal and the rigid arm stays pinned to the blade', () => {
  const view = viewer(car.body), bottom = [], top = [];
  const normal = (p) => new THREE.Vector3(...screen(p).n);
  car.body.parts.forEach((part, i) => {
    if (part !== P.WIPER_BLADE || car.body.zones[i] !== ZONE.TRIM) return;
    const p = view.point(i);
    if (Math.abs(p.x) > 1e-6) return;
    if (p.y < screen(p).y + .0003) bottom.push(i);
    else top.push(i);
  });
  const ribs = bottom.map(i => {
    const p = view.point(i), n = normal(p);
    const j = top.find(j => view.point(j).sub(p).angleTo(n) < 0.0015);     // (1/64 mm on the 13 mm of a rib)
    assert.ok(j !== undefined, 'a parked rib must meet the backing on the glass normal');
    return { i, j, length: view.point(j).distanceTo(p) };
  });
  assert.ok(ribs.length >= 38);
  // Put the identical clip centre in both moving parts, independently.
  const joint = viewer({
    positions: new Float32Array([...car.wiper.joint, ...car.wiper.joint]),
    normals: new Float32Array([0, 1, 0, 0, 1, 0]),
    parts: new Uint8Array([P.WIPER_ARM, P.WIPER_BLADE]),
  });
  const lean = [];
  for (let i = -40; i <= 40; i++) {
    const pose = { wiper: i / 40 };
    view.pose(pose);
    joint.pose(pose);
    assert.ok(joint.point(0).distanceTo(joint.point(1)) < .00001);
    for (const rib of ribs) {
      const p = view.point(rib.i), direction = view.point(rib.j).sub(p);
      lean.push(direction.angleTo(normal(p)) * 180 / Math.PI);
      assert.ok(Math.abs(direction.length() - rib.length) < .000005);
    }
  }
  // Across a triangle of the pane the normal between its corners is not quite that of the glass.
  lean.sort((a, b) => a - b);
  assert.ok(lean[Math.floor(.99 * lean.length)] < .15 && lean.at(-1) < 1, `${lean.at(-1)} degrees`);
});

test('the fixed cowl arm gives the rubber 64 degrees of travel within the windscreen trim', () => {
  const view = viewer(car.body), { pivot, max } = car.wiper;
  assert.deepEqual(pivot, [0, .647, -1.607]);
  assert.ok(Math.abs(2 * max * 180 / Math.PI - 64) < 1e-5);
  const blade = [], arm = [];
  car.body.parts.forEach((part, i) => {
    if (part === P.WIPER_BLADE) blade.push(i);
    if (part === P.WIPER_ARM) arm.push(i);
  });
  const origin = new THREE.Vector3(...pivot);
  const lengths = arm.map(i => view.point(i).distanceTo(origin));
  // The edge of the pane on both sides, where the trim begins, station by station. (Small holes for fasteners lie within it.)
  const trim = [];
  for (let z = -1.56; z < -.60; z += .004) {
    let edge;
    for (let x = 0; x < .6; x += .001) { const [on] = screenAt(x, z); if (on) edge = [x, on.y]; }
    if (edge) for (const side of [-1, 1]) trim.push(new THREE.Vector3(side * edge[0], edge[1], z));
  }
  assert.ok(trim.length > 300, `only ${trim.length}`);
  for (const wiper of [-1, 1]) {
    view.pose({ wiper });
    for (let j = 0; j < arm.length; j++) {
      assert.ok(Math.abs(lengths[j] - view.point(arm[j]).distanceTo(origin)) < 2e-7);
    }
    let gap = Infinity, width = 0, lip = 0;
    for (const i of blade) {
      const p = view.point(i);
      for (const at of trim) gap = Math.min(gap, p.distanceTo(at));
      width = Math.max(width, p.x * wiper);
      const [x, y, z] = car.body.positions.subarray(3*i, 3*i + 3);
      if (Math.abs(x) < 1e-6 && y < screen({ x, z }).y + .0003) lip = Math.max(lip, p.x * wiper);
    }
    assert.ok(gap > .04, `the full width of the blade should clear the trim, not come within ${1000 * gap} mm of it`);
    assert.ok(lip > .403 && lip < .404);
    assert.ok(width > .413 && width < .415, 'the backing leans out with the local normal');
  }
  view.reset();
});

test('rear compression keeps each inner mount fixed and moves all five outer ends', () => {
  const view = viewer(car.body), ids = [P.UPPER_RL, P.LOWER_RL, P.PUSH_ROD_RL, P.TOE_RL, P.SHAFT_RL];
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
  const { droop, bumpR } = makeCarParams('rb17');
  for (const delta of [-droop, -.025, .012, bumpR]) {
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
