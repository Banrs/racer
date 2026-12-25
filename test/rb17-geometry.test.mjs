import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CarCamera } from '../src/game/camera.js';
import { mountsClear } from './helpers.mjs';
import { buildRB17Car } from '../src/world/cars/rb17.js';
import { ZONE } from '../src/world/carslot.js';
import { makeCarParams } from '../src/sim/params.js';
import { PKG } from '../src/world/cars/rb17/package.js';
import { panelCuts, panelFrame, panelHeight, panelSurface } from '../src/world/cars/rb17/body.js';
import { PANEL_DATA } from '../src/world/cars/rb17/panelData.js';
import { cutPanels, emitSkin, openPanel, stretches } from '../src/world/cars/rb17/panels.js';
import { EDGES } from '../src/world/cars/rb17/edges.js';
import { CarMesh } from '../src/world/cars/rb17/cad.js';
import { corner, cross, dot, inCar, length, look, nearestOf, piecesOf, pointsOver, standingCar, sub, turnAbout, tyreGap, unit } from './rb17-mesh.mjs';

const car = buildRB17Car();
const stationary = [car.body, car.glazing, car.lampCovers];
const mm = length => Math.round(1000 * length);

// Every painted face of the car: { name, surface, face, mesh, rims }, a face being { outer, holes } and `rims` its edges as drawn.
const paintedFaces = Object.keys(PANEL_DATA).flatMap(name => {
  const surface = panelSurface(name), { faces, doorFaces } = panelCuts(name);
  return [...faces, ...doorFaces].map(face => {
    const mesh = new CarMesh(), rims = emitSkin(mesh, surface, face, { zone: ZONE.PAINT });
    return { name, surface, face, mesh, rims };
  });
});
const areaOf = loop => Math.abs(loop.reduce((s, q, i) => { const r = loop[(i + 1) % loop.length]; return s + q.u * r.v - q.v * r.u; }, 0) / 2);
const triangleOf = (mesh, t) => mesh.i.slice(t, t + 3);
// Area of one triangle of a skin in (u, v). Below zero it is turned over.
function areaInPlan(mesh, t) {
  const [a, b, c] = triangleOf(mesh, t).map(j => mesh.uv.slice(2 * j, 2 * j + 2));
  return .5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]));
}

test('a curved cut from a corner of a panel leaves one boundary and the correct area', () => {
  // A flat plate of 1 m. The cut u = v²/2 starts in its corner. Integrating 1 - v²/2 gives 5/6.
  const thirds = [0, 1, 2, 3], net = thirds.map(i => thirds.flatMap(j => [1000 * i / 3, 1000 * j / 3, 0]));
  const cut = Array.from({ length: 33 }, (_, i) => 1 - i / 32).flatMap(v => [.5 * v * v, v]);
  const plate = openPanel({ u: [], v: [], net, faces: [[[['', 0, 0, 1, 0], ['', 1, 0, 1, 1], ['', 1, 1, .5, 1], ['cut', ...cut]]]] });
  const [face] = cutPanels({ plate }, { cut: {} }).plate.faces, mesh = new CarMesh();
  assert.equal(emitSkin(mesh, plate.surface, face, { zone: ZONE.PAINT }).length, 1);
  let area = 0;
  for (let t = 0; t < mesh.i.length; t += 3) {
    const signed = areaInPlan(mesh, t);
    assert.ok(signed > 0);
    area += signed;
  }
  assert.ok(Math.abs(area - 5 / 6) < .0001);
});

test('the triangles of every painted panel fill its outline once, without a hole or a fold', () => {
  for (const { name, face, mesh, rims } of paintedFaces) {
    const uses = new Map();
    let area = 0;
    for (let t = 0; t < mesh.i.length; t += 3) {
      const signed = areaInPlan(mesh, t), ids = triangleOf(mesh, t);
      assert.ok(signed > 0, `${name} has a triangle turned over`);
      area += signed;
      ids.forEach((a, k) => { const b = ids[(k + 1) % 3], key = [Math.min(a, b), Math.max(a, b)].join(); uses.set(key, (uses.get(key) ?? 0) + 1); });
    }
    const whole = areaOf(face.outer) - face.holes.reduce((s, hole) => s + areaOf(hole), 0);
    assert.ok(Math.abs(area / whole - 1) < 1e-9, `${name} covers ${area / whole} of its outline`);
    // Only the outline itself may be a free edge.
    const free = [...uses.values()].filter(n => n === 1).length;
    assert.equal(free, rims.reduce((s, { pts }) => s + pts.length, 0), `${name} has a crack`);
    assert.ok(Math.max(...uses.values()) <= 2, `${name} has three triangles on one edge`);
  }
});

test('the paint shows no facets: its triangles lie on the smooth panel', () => {
  for (const { name, surface, mesh } of paintedFaces) {
    const gaps = [];
    for (let t = 0; t < mesh.i.length; t += 3) {
      const ids = triangleOf(mesh, t), points = ids.map(i => mesh.point(i));
      for (const share of [[.5, .5, 0], [0, .5, .5], [.5, 0, .5], [1 / 3, 1 / 3, 1 / 3]]) {
        const mix = values => values[0].map((_, k) => share.reduce((s, x, i) => s + x * values[i][k], 0));
        const { p, n } = surface.frame(...mix(ids.map(i => mesh.uv.slice(2 * i, 2 * i + 2))));
        gaps.push({ gap: Math.abs(dot(sub(p, mix(points)), n)), p });
      }
    }
    gaps.sort((a, b) => a.gap - b.gap);
    assert.ok(gaps[Math.floor(.99 * gaps.length)].gap < .00025, `${name}: one place in a hundred is ${1000 * gaps[Math.floor(.99 * gaps.length)].gap} mm off`);
    // A corner where three panels meet may be drawn together by a little more.
    const { gap, p } = gaps.at(-1);
    assert.ok(gap < .003, `${name} is ${1000 * gap} mm off its surface at ${p.map(mm).join(', ')}`);
  }
});

test('two panels that share a joint meet along it without a gap', () => {
  const sides = new Map();
  for (const { name, face } of paintedFaces) for (const loop of [face.outer, ...face.holes]) for (const { tag, stations } of stretches(loop)) {
    if (tag && !EDGES[tag]) sides.set(tag, [...sides.get(tag) ?? [], { name, stations }]);
  }
  const joints = [...sides].filter(([, both]) => both.length === 2);
  assert.ok(joints.length > 30, `only ${joints.length} joints`);
  for (const [tag, [a, b]] of joints) {
    assert.equal(a.stations.length, b.stations.length, tag);
    a.stations.forEach((q, i) => {
      const r = b.stations.at(-1 - i), turn = Math.acos(Math.min(1, dot(q.n, r.n)));
      assert.ok(length(sub(q.p, r.p)) < 1e-6, `${tag} is open at ${q.p.map(mm).join(', ')}`);
      // Either one smooth skin with one normal, or a crease that is meant.
      assert.ok(turn < .001 || turn > .1, `${tag} shades with a step at ${q.p.map(mm).join(', ')}`);
    });
  }
});

test('the halves of the body meet on the centre line', () => {
  let checked = 0;
  for (const { name, face } of paintedFaces) for (const loop of [face.outer, ...face.holes]) for (const { p, n } of loop) {
    if (Math.abs(p[1]) > .002) continue;
    checked++;
    assert.ok(Math.abs(p[1]) < .00005, `${name} stops ${1000 * p[1]} mm off the centre at ${p.map(mm).join(', ')}`);
    // Both halves together turn by twice this: 3.4 degrees.
    assert.ok(Math.abs(n[1]) < .03, `${name} has a ridge on the centre line at ${p.map(mm).join(', ')}`);
  }
  assert.ok(checked > 30);
});

test('the shut lines of the doors, bonnet and engine cover are even', () => {
  // Widths in metres between the edges of the two skins, before they roll in, by the styles of the two. The inner side of the long line rolls wider, and so do
  // both sides of the cut behind the door.
  const even = { 'lidRoll shutLine': [.0056, .0070], 'lidRoll lidRoll': [.0076, .0090], 'hairline hairline': [.0010, .0025], 'archSeam archSeam': [.0010, .0025] };
  const styles = new Set(Object.keys(even).flatMap(pair => pair.split(' '))), widths = {};
  const lips = paintedFaces.flatMap(({ face }) => [face.outer, ...face.holes].flatMap(loop => stretches(loop).filter(s => styles.has(s.tag))));
  for (const lip of lips) for (const { p } of lip.stations) {
    if (lip.tag === 'lidRoll' && [lip.stations[0], lip.stations.at(-1)].some(end => length(sub(p, end.p)) < .012)) continue;   // there it grows out of another round
    let best = { width: Infinity };
    for (const other of lips) if (other !== lip) other.stations.slice(1).forEach(({ p: b }, i) => {
      const a = other.stations[i].p, along = sub(b, a), t = Math.max(0, Math.min(1, dot(sub(p, a), along) / (dot(along, along) || 1)));
      const width = length(sub(p, a.map((x, k) => x + t * along[k])));
      if (width < best.width) best = { width, pair: [lip.tag, other.tag].sort().join(' ') };
    });
    (widths[best.pair] ??= []).push(best.width);
  }
  for (const [pair, [low, high]] of Object.entries(even)) {
    const all = widths[pair].sort((a, b) => a - b);
    // Lips end at corners, where the next panel is nearer or further away: the tenth at either end is left out.
    const [narrow, wide] = [.1, .9].map(x => all[Math.floor(x * all.length)]);
    assert.ok(all.length > 20 && narrow > low && wide < high, `${pair}: ${1000 * narrow} to ${1000 * wide} mm at ${all.length} places`);
  }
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
  let aft = -Infinity, front = Infinity, right = -Infinity, left = Infinity, top = 0, bottom = Infinity;
  for (const { positions: p, indices } of stationary) {
    // Only referenced points contribute to the rendered surface.
    for (const i of indices) {
      left = Math.min(left, p[3 * i]);
      right = Math.max(right, p[3 * i]);
      top = Math.max(top, p[3 * i + 1]);
      bottom = Math.min(bottom, p[3 * i + 1]);
      front = Math.min(front, p[3 * i + 2]);
      aft = Math.max(aft, p[3 * i + 2]);
    }
  }
  assert.equal(mm(front), mm(PKG.sFrontWingLE));
  assert.equal(mm(aft), mm(PKG.sTailEnd));
  assert.equal(mm(aft - front), mm(dims.length));
  assert.equal(mm(left), -mm(right), 'both sides reach equally far out');
  assert.equal(mm(top), mm(dims.height));
  assert.ok(bottom > .005 && bottom < .05, `the floor stands ${mm(bottom)} mm over the road`);
  assert.equal(mm(right - left), mm(dims.bodyworkWidth));
  for (const [wheel, track, tilt, height] of [[car.wheel, dims.trackF, dims.camberF, dims.wheelRadius], [car.wheelRear, dims.trackR, dims.camberR, dims.wheelRadiusR]]) {
    const c = Math.cos(tilt), s = Math.sin(tilt), p = wheel.positions;
    let low = Infinity;
    for (const i of wheel.indices) {
      low = Math.min(low, height + p[3 * i + 1] * c - p[3 * i] * s);
      const w = track / 2 + p[3 * i] * c + p[3 * i + 1] * s;
      right = Math.max(right, w);
      left = Math.min(left, -w);
    }
    // The free tyre is a little larger than it stands: the renderer presses it flat on the road.
    assert.ok(low <= 0 && low > -.008, `the tyre reaches ${mm(low)} mm`);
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
    for (const w of [lip, middle - .004]) assert.ok(slope(w) > .05, 'rising transverse section');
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
  assert.ok(triangles <= 800_000, `assembled RB17 has ${triangles} triangles`);
});

test('every place and normal of the car is a number', () => {
  for (const { positions, normals } of [...stationary, car.wheel, car.wheelRear]) assert.ok(positions.every(Number.isFinite) && normals.every(Number.isFinite));
});

test('every normal has unit length', () => {
  const bad = [];
  for (const mesh of [...stationary, car.wheel, car.wheelRear]) for (const i of new Set(mesh.indices)) {
    if (Math.abs(Math.hypot(...mesh.normals.subarray(3 * i, 3 * i + 3)) - 1) > 1e-3) bad.push(inCar(corner(mesh, i)));
  }
  assert.deepEqual(bad, []);
});

// Eleven views of the car from outside. What stands on the left is much the same as on the right.
const views = { top: [0, 1, 0], side: [1, 0, 0], front: [0, 0, -1], rear: [0, 0, 1], 'front from above': [0, 1, -1], 'rear from above': [0, 1, 1], 'side from above': [1, 1, 0],
  'front corner': [1, .5, -1], 'rear corner': [1, .5, 1], 'low front corner': [1, .15, -1], 'low rear corner': [1, .15, 1] };
const PIXEL = .004;               // metres

// What one sees of every connected piece of the car: { zone, place, views: { top: { back, front }, … } }, counted in pixels.
const pieces = new Map();
{
  const meshes = standingCar(car), numbers = meshes.map(piecesOf);
  for (const [view, direction] of Object.entries(views)) look(meshes, direction, PIXEL, (m, i, behind, place) => {
    const key = m + ' ' + numbers[m][i];
    if (!pieces.has(key)) pieces.set(key, { zone: meshes[m].zones[i], place, views: {} });
    const count = pieces.get(key).views[view] ??= { back: 0, front: 0 };
    count[behind ? 'back' : 'front']++;
  });
}

test('no hole in the body shows the back of the paint', () => {
  for (const view of Object.keys(views)) {
    let seen = 0, backs = 0;
    for (const { zone, views: { [view]: count } } of pieces.values()) if (count) {
      seen += count.back + count.front;
      if (zone === ZONE.PAINT) backs += count.back;
    }
    assert.ok(seen > 100_000);
    // Under the arches and through the mouths a little of the inside always shows.
    assert.ok(backs / seen < .003, `${view}: ${(100 * backs / seen).toFixed(2)} % of the picture is the inside of the paint`);
  }
});

test('no piece of the car is inside out', () => {
  // The renderer turns the normal of painted skin towards the eye, not that of carbon: a piece seen from its back is lit wrongly.
  const wrong = [];
  for (const { zone, place, views } of pieces.values()) {
    const [back, front] = ['back', 'front'].map(side => Object.values(views).reduce((s, count) => s + count[side], 0));
    if ([ZONE.PAINT, ZONE.CARBON].includes(zone) && back > front && back > 300) wrong.push(`${back} of ${back + front} pixels at ${inCar(place)}`);
  }
  assert.deepEqual(wrong, []);
});

// ---- Moving parts -----------------------------------------------------------------------------------------------------------

const { steerLock, crawlLock, droop, bumpF, bumpR } = makeCarParams('rb17');
const hinge = channel => car.articulations.find(a => a.channel === channel && a.pivot);
const least = (points, distance) => points.reduce((low, p) => Math.min(low, distance(p)), Infinity);
const placesOf = (part, where = () => true) => pointsOver(car.body, .006, i => car.body.parts[i] === part && where(corner(car.body, i)));

test('the tyres stay clear of the paint while the car stands, at any steering angle', () => {
  const paint = pointsOver(car.body, .015, i => car.body.zones[i] === ZONE.PAINT && car.body.parts[i] === 0 && car.body.positions[3 * i] > .4);
  for (const steer of [-crawlLock, -steerLock, 0, steerLock, crawlLock]) {
    const { gap, at } = tyreGap(car, false, paint, steer, 0);
    assert.ok(gap > .007, `front, ${steer} rad: ${1000 * gap} mm at ${inCar(at)}`);
  }
  const { gap, at } = tyreGap(car, true, paint, 0, 0);
  assert.ok(gap > .010, `rear: ${1000 * gap} mm at ${inCar(at)}`);
});

test('the tyres clear everything through the travel and lock they reach in the game', () => {
  // Measured with the simulation at Spa. The AI brings the front wheels up by 22 mm and the rear ones by 29, on kerbs; the stops are at
  // 32 and 40. The wide lock comes in below 10 m/s only: turned that far the wheel stays under 5 mm of travel for 99 % of the time.
  // The painted lip of the slot over the rear wheel has the shape of the photographs. The tyre comes to it at 25 mm.
  const lip = ([x, y, z]) => z > 1.54 && z < 1.71 && x > .83 && x < .97 && y > .735;
  // The brakes, uprights and links of a corner move with the wheel and belong to its own section.
  const fixed = pointsOver(car.body, .010, i => car.body.parts[i] === 0 && car.body.positions[3 * i] > .4), hits = [];
  const check = (rear, points, steer, travel, least) => {
    const { gap, at } = tyreGap(car, rear, points, steer, travel);
    if (gap < least) hits.push(`${rear ? 'rear' : 'front'} ${steer.toFixed(2)} rad, ${1000 * travel} mm: ${(1000 * gap).toFixed(1)} mm at ${inCar(at)}`);
  };
  for (const steer of [-steerLock, 0, steerLock]) for (const travel of [-droop, 0, bumpF]) check(false, fixed, steer, travel, -.001);
  for (const steer of [-crawlLock, crawlLock]) for (const travel of [0, .005]) check(false, fixed, steer, travel, -.0015);
  const besideLip = fixed.filter(p => !lip(p));
  for (const travel of [-droop, 0, .030]) check(true, besideLip, 0, travel, 0);
  check(true, besideLip, 0, bumpR, -.003);
  check(true, fixed.filter(lip), 0, bumpR, -.016);
  assert.deepEqual(hits, []);
});

for (const [channel, part] of [['rearWing', PKG.PART.REAR_FLAP], ['frontFlap', PKG.PART.FRONT_FLAP]]) {
  test(`${channel}: the trimmed flap lies flatter and never touches the wing`, () => {
    const { pivot, axis, angle } = hinge(channel), flap = placesOf(part, ([x]) => Math.abs(x) > .2 && Math.abs(x) < .58);
    const nose = flap.reduce((a, b) => b[2] < a[2] ? b : a), tail = flap.reduce((a, b) => b[2] > a[2] ? b : a);
    const steepness = turn => { const [, y, z] = sub(turn(tail), turn(nose)); return Math.atan2(y, z); };
    const [trimmed, working] = angle.map(a => turnAbout(pivot, axis, a));
    assert.ok(steepness(trimmed) < steepness(working) - .1);
    const z = pivot[2], wing = nearestOf(placesOf(0, p => Math.abs(p[2] - z) < .4), .02);
    for (const share of [0, .5, 1]) {
      const turn = turnAbout(pivot, axis, angle[0] + share * (angle[1] - angle[0])), gap = least(flap, p => wing(turn(p)));
      assert.ok(gap > .003, `${1000 * gap} mm at ${share}`);
    }
  });
}

test('the air brake stands the rear flap up without touching the wing', () => {
  const { part, pivot, axis, angle } = hinge('airBrake'), flap = placesOf(part, ([x]) => Math.abs(x) > .2 && Math.abs(x) < .65);
  const tail = flap.reduce((a, b) => b[2] > a[2] ? b : a), wing = nearestOf(placesOf(0, p => p[2] > 1.9), .02);
  assert.equal(angle[0], 0);
  assert.ok(turnAbout(pivot, axis, angle[1])(tail)[1] > tail[1] + .05, 'its trailing edge rises');
  for (const share of [.25, .5, .75, 1]) {
    const turn = turnAbout(pivot, axis, share * angle[1]), gap = least(flap, p => wing(turn(p)));
    assert.ok(gap > .003, `${1000 * gap} mm at ${share}`);
  }
});

test('the steering wheel turns freely all the way round', () => {
  const { part, pivot, axis } = hinge('steer'), along = unit(axis);
  // Beyond the column: more than 60 mm from the axis.
  const rim = placesOf(part).filter(p => length(cross(along, sub(p, pivot))) > .06);
  const cabin = nearestOf(placesOf(0, p => length(sub(p, pivot)) < .4), .02);
  assert.ok(rim.length > 1000);
  for (let angle = 0; angle < 2 * Math.PI; angle += Math.PI / 4) {
    const turn = turnAbout(pivot, axis, angle), gap = least(rim, p => cabin(turn(p)));
    assert.ok(gap > .015, `${1000 * gap} mm at ${angle} rad`);
  }
});

test('the driving camera uses the fitted RB17 eye without a second seat lift', () => {
  const { rig } = new CarCamera(car.anchors, car.dims, car.class);
  assert.deepEqual(rig.cockpit, car.anchors.driverEye);
  assert.equal(rig.cockpitPitch, car.anchors.cockpitPitch);
});

test('the cameras bolted to the RB17 stand clear of its bodywork', () => {
  for (const [view, gap] of mountsClear(car)) assert.ok(gap > .05, `${view}: ${mm(gap)} mm`);
});

test('the display and all 15 shift lights map to the rotating controls', () => {
  const { positions, zones, parts } = car.body;
  const { wheelDisplay, shiftLights: [left, right] } = car.anchors;
  const { centre, up, right: across } = wheelDisplay;
  const rig = car.articulations.find(a => a.channel === 'steer' && a.part === PKG.PART.STEER_WHEEL);
  assert.ok(rig);
  const lamps = new Set(), corners = new Set();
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
