import { test } from 'node:test';
import assert from 'node:assert/strict';
import { makeCarParams, WEATHER_GRIP } from '../src/sim/params.js';
import { Car, makeRenderState } from '../src/sim/vehicle.js';
import { buildRB17Car } from '../src/world/cars/rb17.js';
import { CarMesh } from '../src/world/cars/rb17/cad.js';
import { ZONE } from '../src/world/carslot.js';

// Face normal (unnormalised) of triangle t.
function faceNormal(P, I, t) {
  const a = I[t] * 3, b = I[t + 1] * 3, c = I[t + 2] * 3;
  const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
  const vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
  return [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
}
// Vertices whose normal points against an incident face. build() winds every triangle to the sum of its vertex
// normals, so this is what still shows a fold.
function opposedVertices({ positions: P, normals: N, indices: I }) {
  const bad = new Set();
  for (let t = 0; t < I.length; t += 3) {
    const f = faceNormal(P, I, t);
    for (let k = 0; k < 3; k++) { const v = I[t + k] * 3; if (f[0] * N[v] + f[1] * N[v + 1] + f[2] * N[v + 2] < 0) bad.add(v); }
  }
  return bad.size;
}

test('RB17 full build produces non-empty finite geometry with unit normals and valid articulations', async () => {
  const zeroNormals = CarMesh.badNormals;
  const model = await buildRB17Car();
  // Folded vertices and zero normals at today's counts (the bonnet and tail carry a few small known folds).
  assert.ok(CarMesh.badNormals - zeroNormals <= 1, `zero normals replaced: ${CarMesh.badNormals - zeroNormals}`);
  for (const [name, limit] of [['body', 1072], ['lampCovers', 0], ['glazing', 0], ['wheel', 0], ['wheelRear', 0]]) {
    const n = opposedVertices(model[name]);
    assert.ok(n <= limit, `${name}: ${n} vertices oppose a face (at most ${limit})`);
  }
  for (const [name, mesh] of [
    ['body', model.body], ['lampCovers', model.lampCovers], ['glazing', model.glazing],
    ['wheel', model.wheel], ['wheelRear', model.wheelRear],
  ]) {
    assert.ok(mesh.indices.length > 0 && mesh.zones.length > 0, `${name} non-empty`);
    assert.ok(mesh.positions.every(Number.isFinite), `${name} finite positions`);
    assert.ok(mesh.normals.every(Number.isFinite), `${name} finite normals`);
    for (let i = 0; i < mesh.zones.length; i++) {
      const l = Math.hypot(mesh.normals[i * 3], mesh.normals[i * 3 + 1], mesh.normals[i * 3 + 2]);
      assert.ok(Math.abs(l - 1) < 1e-3, `${name} vertex ${i} unit normal (${l})`);
    }
  }
  assert.ok(model.articulations.length >= 10);
  for (const a of model.articulations) {
    assert.ok(Number.isInteger(a.part) && a.part > 0 && a.part <= 11, `valid part ${a.part}`);
  }

  // Trimmed (channel 0), both flaps flatten: the trailing edge comes down relative to the leading edge.
  const { positions: P, parts } = model.body;
  for (const [part, channel] of [[1, 'rearWing'], [3, 'frontFlap']]) {
    let le = null, te = null;
    for (let i = 0; i < parts.length; i++) {
      if (parts[i] !== part || Math.abs(P[i * 3]) > 0.1) continue;
      if (!le || P[i * 3 + 2] < le[1]) le = [P[i * 3 + 1], P[i * 3 + 2]];
      if (!te || P[i * 3 + 2] > te[1]) te = [P[i * 3 + 1], P[i * 3 + 2]];
    }
    const art = model.articulations.find(a => a.part === part && a.channel === channel);
    const turn = ([y, z]) => {
      const a = art.angle[0], dy = y - art.pivot[1], dz = z - art.pivot[2];
      return [art.pivot[1] + dy * Math.cos(a) - dz * Math.sin(a), art.pivot[2] + dz * Math.cos(a) + dy * Math.sin(a)];
    };
    const pitch = (l, t) => Math.atan2(t[0] - l[0], t[1] - l[1]);
    assert.ok(pitch(turn(le), turn(te)) < pitch(le, te), `${channel} flattens when trimmed`);
  }
});

test('RB17 rear safety light has its own lens and follows track conditions', async () => {
  const model = await buildRB17Car({ sections: ['rear'] });
  const { positions, zones, parts } = model.body;
  const stations = new Set();
  let nearestLens = Infinity, loopTop = -Infinity, lensBottom = Infinity;
  for (let i = 0; i < zones.length; i++) {
    const x = positions[3 * i], y = positions[3 * i + 1];
    if (zones[i] === ZONE.TAILLIGHT) {
      assert.ok(Math.abs(x) > .6);
      stations.add(Math.sign(x));
    }
    if (zones[i] === ZONE.TOWSTRAP) loopTop = Math.max(loopTop, y);
    if (zones[i] === ZONE.RAINLIGHT) {
      const z = positions[3 * i + 2];
      const anchor = model.anchors.rainLight;
      nearestLens = Math.min(nearestLens, Math.hypot(x - anchor[0], y - anchor[1], z - anchor[2]));
      lensBottom = Math.min(lensBottom, y);
      assert.equal(parts[i], 0);
    }
  }
  assert.deepEqual(stations, new Set([-1, 1]));
  assert.ok(nearestLens < .001, 'the rain light anchor sits on the centre lens');
  assert.ok(Number.isFinite(loopTop) && loopTop < lensBottom, 'the dyed recovery loop sits below the lens');

  // The placed plate fixture's rear faces are shaded square: vertex normals follow the lean placeFixture gives them.
  const { indices } = model.body, N = model.body.normals, angles = [];
  for (let t = 0; t < indices.length; t += 3) {
    const c = [0, 1, 2].map(j => (positions[indices[t] * 3 + j] + positions[indices[t + 1] * 3 + j] + positions[indices[t + 2] * 3 + j]) / 3);
    if (c[2] < 2.40 || c[2] > 2.52 || Math.abs(c[0]) > 0.07 || c[1] < 0.35 || c[1] > 0.47) continue;
    const f = faceNormal(positions, indices, t), fl = Math.hypot(...f);
    if (!(fl > 0) || Math.abs(f[2]) < 0.9 * fl) continue;
    const s = [0, 1, 2].map(j => N[indices[t] * 3 + j] + N[indices[t + 1] * 3 + j] + N[indices[t + 2] * 3 + j]);
    angles.push(Math.acos(Math.min(1, (f[0] * s[0] + f[1] * s[1] + f[2] * s[2]) / fl / Math.hypot(...s))));
  }
  angles.sort((a, b) => a - b);
  assert.ok(angles.length > 1000 && angles[angles.length >> 1] < 3 * Math.PI / 180, `plate normals: median ${angles[angles.length >> 1] * 180 / Math.PI} deg`);

  const car = new Car(null, makeCarParams()), state = makeRenderState();
  car.model = model;
  for (const [weather, expected] of [['clear', 0], ['drying', 1], ['rain', 1]]) {
    car.p.tire.mu = car.p.dryTireMu * WEATHER_GRIP[weather];
    for (const brake of [0, 1]) {
      car.brake = brake;
      assert.equal(car.sampleRender(1, state).lamp, expected, weather);
    }
  }
  car.model = { class: 'lmh', anchors: {} };
  assert.equal(car.sampleRender(1, state).lamp, 0);
});
