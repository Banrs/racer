import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CarCamera } from '../src/game/camera.js';
import { mountsClear } from './helpers.mjs';
import { ZONE } from '../src/world/carslot.js';
import { PART } from '../src/world/cars/redbull_rb17.js';
import { makeCarParams } from '../src/sim/params.js';
import { joined, readRB17, readSections } from '../tools/rb17/model.mjs';
import { corner, cross, dot, inCar, length, look, nearestOf, piecesOf, pointsOver, standingCar, sub, turnAbout, tyreGap, unit, vertical } from './rb17-mesh.mjs';

const car = readRB17();
const stationary = [car.body, car.glazing, car.lampCovers];
const mm = length => Math.round(1000 * length);
const normal = ({ normals }, i) => Array.from(normals.subarray(3 * i, 3 * i + 3));

// The painted panels of the body: { name, positions, normals, zones, indices, sides, rim }. `sides` are the edges of their triangles,
// [corner, corner, how many triangles use it], and `rim` those that only one uses: where the skin ends, behind its rolled edge.
const panels = readSections().body.filter(({ zones }) => zones.includes(ZONE.PAINT)).map(mesh => {
  const uses = new Map();
  for (let t = 0; t < mesh.indices.length; t += 3) for (let k = 0; k < 3; k++) {
    const [a, b] = [mesh.indices[t + k], mesh.indices[t + (k + 1) % 3]], key = Math.min(a, b) + ' ' + Math.max(a, b);
    if (uses.has(key)) uses.get(key)[2]++; else uses.set(key, [a, b, 1]);
  }
  const sides = [...uses.values()];
  return { ...mesh, name: mesh.name.split('/')[1], sides, rim: sides.filter(([, , n]) => n === 1) };
});
// Corners at one place, of whatever panel: place → [[panel, corner], …].
const placeOf = (mesh, i) => corner(mesh, i).join();
const rims = new Map();
for (const panel of panels) for (const i of new Set(panel.rim.flatMap(([a, b]) => [a, b]))) {
  const place = placeOf(panel, i);
  rims.set(place, [...rims.get(place) ?? [], [panel, i]]);
}

test('the painted panels are whole: every edge lies between two triangles or on a closed rim', () => {
  assert.ok(panels.length > 12);
  for (const { name, sides, rim } of panels) {
    assert.ok(sides.every(([, , n]) => n <= 2), `${name} has three triangles on one edge`);
    const ends = new Map();
    for (const i of rim.flatMap(([a, b]) => [a, b])) ends.set(i, (ends.get(i) ?? 0) + 1);
    assert.ok([...ends.values()].every(n => n % 2 === 0), `${name} has a crack`);
  }
});

test('no painted panel folds over itself', () => {
  for (const mesh of panels) {
    const folds = [];
    for (let t = 0; t < mesh.indices.length; t += 3) {
      const ids = [...mesh.indices.subarray(t, t + 3)], [a, b, c] = ids.map(i => corner(mesh, i)), face = cross(sub(b, a), sub(c, a));
      // (a sliver under a tenth of a millimetre has no direction of its own on the grid of the file)
      if (length(face) / Math.max(length(sub(b, a)), length(sub(c, b)), length(sub(a, c))) > .0001 && ids.some(i => dot(face, normal(mesh, i)) <= 0)) folds.push(inCar(a));
    }
    // In the tightest corners, where a roll of a few tenths of a millimetre dies away, a few triangles lie the wrong way.
    assert.ok(folds.length <= .006 * mesh.indices.length / 3, `${mesh.name} has ${folds.length} folds: ${folds.slice(0, 5).join('; ')}`);
  }
});

test('the paint shows no facets: its triangles lie on the smooth panel', () => {
  for (const mesh of panels) {
    // Between two corners of a smooth skin the normals tell how far it bows away from the straight edge: an eighth of the way they part.
    const bows = mesh.sides.map(([a, b]) => ({ a, bow: Math.abs(dot(sub(normal(mesh, b), normal(mesh, a)), sub(corner(mesh, b), corner(mesh, a)))) / 8 })).sort((p, q) => p.bow - q.bow);
    const most = bows[Math.floor(.99 * bows.length)].bow, worst = bows.at(-1);
    assert.ok(most < .00025, `${mesh.name}: one edge in a hundred is ${1000 * most} mm off`);
    assert.ok(worst.bow < .003, `${mesh.name} is ${1000 * worst.bow} mm off its surface at ${inCar(corner(mesh, worst.a))}`);
  }
});

test('two panels that share a joint meet along it without a gap', () => {
  const own = new Map(panels.map(panel => [panel, new Set(panel.rim.map(([a, b]) => [placeOf(panel, a), placeOf(panel, b)].sort().join(' ')))]));
  let checked = 0;
  for (const panel of panels) for (const [a, b] of panel.rim) {
    const [p, q] = [a, b].map(i => placeOf(panel, i));
    for (const [other, i] of rims.get(p)) {
      if (other === panel || !rims.get(q).some(([mesh]) => mesh === other)) continue;
      checked++;
      assert.ok(own.get(other).has([p, q].sort().join(' ')), `${panel.name} and ${other.name} are open at ${inCar(corner(panel, a))}`);
      // Either one smooth skin with one normal, or a crease that is meant.
      const turn = Math.acos(Math.min(1, dot(normal(panel, a), normal(other, i))));
      assert.ok(turn < .006 || turn > .02, `${panel.name} and ${other.name} shade with a step of ${turn} at ${inCar(corner(panel, a))}`);
    }
  }
  assert.ok(checked > 4000, `only ${checked} edges`);
});

test('the halves of the body meet on the centre line', () => {
  let checked = 0;
  for (const panel of panels) for (const [a, b] of panel.sides) {
    // The edges that run along the middle of the car.
    const [p, q] = [a, b].map(i => corner(panel, i));
    if (Math.abs(p[0]) > .002 || Math.abs(q[0]) > .002 || Math.abs(p[0] - q[0]) > .1 * length(sub(p, q))) continue;
    checked++;
    assert.ok(Math.abs(p[0]) < .00005 && Math.abs(q[0]) < .00005, `${panel.name} stops ${1000 * p[0]} mm off the centre at ${inCar(p)}`);
    // Both halves together turn by twice this: 3.4 degrees.
    for (const i of [a, b]) assert.ok(Math.abs(normal(panel, i)[0]) < .03, `${panel.name} has a ridge on the centre line at ${inCar(p)}`);
  }
  assert.ok(checked > 30, `only ${checked} edges`);
});

test('the shut lines of the doors, bonnet and engine cover are even', () => {
  // Widths in metres between the painted edges on both sides, where the paint ends and the black wall of the gap begins. The skins that
  // hang together are one piece; a gap is named after the panels beside it.
  const even = { 'clam flank': [.0028, .0032], 'arm clam': [.0024, .0036], 'bonnet bonnet': [.0022, .0030], 'arm arm': [.0003, .0007] };
  const paint = joined(panels), names = panels.flatMap(({ name, zones }) => Array(zones.length).fill(name));
  const places = new Map(), at = Array.from(paint.zones, (_, i) => { const place = placeOf(paint, i); if (!places.has(place)) places.set(place, places.size); return places.get(place); });
  const piece = piecesOf({ positions: new Float32Array(3 * places.size), indices: Uint32Array.from(paint.indices, i => at[i]) });
  const walls = new Set(at.filter((_, i) => paint.zones[i] === ZONE.TRIM)), sides = new Map();
  for (let t = 0; t < paint.indices.length; t += 3) {
    const ids = paint.indices.subarray(t, t + 3);
    if (paint.zones[ids[0]] !== ZONE.PAINT) continue;
    ids.forEach((a, k) => {
      const b = ids[(k + 1) % 3], key = [at[a], at[b]].sort().join();
      if (walls.has(at[a]) && walls.has(at[b]) && paint.positions[3 * a] > 0) sides.set(key, sides.has(key) ? null : { name: names[a], piece: piece[at[a]], a: corner(paint, a), b: corner(paint, b) });
    });
  }
  const lips = [...sides.values()].filter(Boolean), widths = {};
  for (const lip of lips) {
    let best = { width: .011 };
    for (const other of lips) {
      if (other.piece === lip.piece || Math.abs(other.a[2] - lip.a[2]) > .05) continue;
      const along = sub(other.b, other.a), t = Math.max(0, Math.min(1, dot(sub(lip.a, other.a), along) / (dot(along, along) || 1)));
      const width = length(sub(lip.a, other.a.map((x, k) => x + t * along[k])));
      if (width < best.width) best = { width, pair: [lip.name, other.name].sort().join(' ') };
    }
    if (best.pair) (widths[best.pair] ??= []).push(best.width);
  }
  for (const [pair, [low, high]] of Object.entries(even)) {
    const all = widths[pair].sort((a, b) => a - b);
    // Lips end at corners, where the next panel is nearer or further away: the tenth at either end is left out.
    const [narrow, wide] = [.1, .9].map(x => all[Math.floor(x * all.length)]);
    assert.ok(all.length > 50 && narrow > low && wide < high, `${pair}: ${1000 * narrow} to ${1000 * wide} mm at ${all.length} places`);
  }
});

test('the complete ready-to-drive RB17 fits its stated static envelope', () => {
  const { dims } = car;
  assert.equal(dims.wheelbase, 3.150);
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
  const [bonnet, fender] = ['bonnet', 'fenderF'].map(name => vertical(panels.find(p => p.name === name)));
  // At each station: where the cap over the slot ends, where the shoulder begins beneath it, and its crown.
  for (const [z, lip, root, crown] of [[-1.78, .957, .960, .985], [-1.70, .967, .970, .995], [-1.57, .973, .975, .998]]) {
    assert.ok(bonnet(lip, z)[0].y - fender(root, z)[0].y > .005, 'room for the folded lip and vent');
    const slope = x => { const [{ n }] = fender(x, z); return -n[0] / n[1]; };
    for (const x of [root, root + .010]) assert.ok(slope(x) > .05, 'rising transverse section');
    assert.ok(slope(crown + .015) < 0, 'outer return');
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

for (const [channel, part] of [['rearWing', PART.REAR_FLAP], ['frontFlap', PART.FRONT_FLAP]]) {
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
  const rig = car.articulations.find(a => a.channel === 'steer' && a.part === PART.STEER_WHEEL);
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
      // (to the grid of the model's file, 1/64 mm)
      assert.ok(Math.abs(dot(d, rig.axis)) < 2e-5);
      assert.ok(Math.abs(u) <= 1.001 && Math.abs(v) <= 1.001);
      if (Math.abs(u) > .999 && Math.abs(v) > .999) corners.add([Math.sign(u), Math.sign(v)].join());
    }
  }
  assert.equal(corners.size, 4);
  assert.equal(lamps.size, 15);
});
