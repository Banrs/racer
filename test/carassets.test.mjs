// The embedded car assets decode whole: every mesh consumed, indices in range, the mirror glass found.
import test from 'node:test';
import assert from 'node:assert/strict';
import { decodeCarGeometry } from '../src/world/carassets.js';
import { ZONE } from '../src/world/carslot.js';
import { CAR_FERRARI_SF26 } from '../src/world/cars/ferrari_sf26.js';
import { CAR_FERRARI_499P } from '../src/world/cars/ferrari_499p.js';
import { CAR_FERRARI_296GT3 } from '../src/world/cars/ferrari_296gt3.js';
import { mountsClear } from './helpers.mjs';

for (const [car, bodyVertices, glass] of [[CAR_FERRARI_SF26, 155603, 114], [CAR_FERRARI_499P, 276789, 100], [CAR_FERRARI_296GT3, 264487, 82]]) {
  test(`${car.id} geometry decodes with valid meshes and its mirror glass`, async () => {
    const model = await decodeCarGeometry(car);
    for (const name of ['body', 'wheel', 'wheelRear']) {
      const { positions, normals, zones, indices } = model[name], n = zones.length;
      assert.ok(n > 0 && indices.length > 0 && indices.length % 3 === 0, `${name}: has triangles`);
      assert.equal(positions.length, n * 3);
      assert.equal(normals.length, n * 3);
      assert.ok(indices.every((i) => i < n), `${name}: indices below the vertex count`);
      assert.ok(positions.every(Number.isFinite) && normals.every(Number.isFinite), `${name}: finite`);
    }
    assert.equal(model.body.zones.length, bodyVertices);
    const { zones, indices } = model.body;
    let mirrors = 0;
    for (let t = 0; t < indices.length; t += 3) if (zones[indices[t]] === ZONE.MIRROR || zones[indices[t]] === ZONE.REARVIEW) mirrors++;
    assert.equal(mirrors, glass, 'mirror and rear-view triangles');
    // the T-cam HUD's halo points: the hoop's flanks are its widest vertices, and the pillar's lie at the depth and
    // height of a vertex beside its centreline
    const { positions, parts } = model.body;
    for (const [k, g] of (car.anchors.haloGuide || []).entries()) {
      const off = (i) => Math.hypot(k < 2 ? positions[i] - g[0] : 0, positions[i + 1] - g[1], positions[i + 2] - g[2]);
      let near = Infinity;
      parts.forEach((part, i) => { if (part === car.haloPart) near = Math.min(near, off(i * 3)); });
      assert.ok(near < 2e-5, `halo point ${k} is on the halo (${near.toFixed(5)} m off)`);
    }
    // the hot gas, the backfires and the heat tint start at the lips of the pipes: a ring of vertices round each exhaust
    for (const e of car.anchors.exhausts) {
      const around = new Set();
      for (let i = 0; i < positions.length; i += 3) {
        const x = positions[i] - e[0], y = positions[i + 1] - e[1], r = Math.hypot(x, y);
        if (Math.abs(positions[i + 2] - e[2]) < 0.012 && r > 0.03 && r < 0.055) around.add(Math.floor((Math.atan2(y, x) / Math.PI + 1) * 5.999));
      }
      assert.equal(around.size, 12, `the exhaust at ${e} sits in a pipe`);
    }
    // the F1 car's shift lamps: one straight row, 4 mm high
    if (car.id === 'ferrari_sf26') {
      const { centre, up } = car.anchors.wheelDisplay, h = [], size = Math.hypot(...up);
      zones.forEach((z, i) => {
        const d = centre.map((c, a) => positions[i * 3 + a] - c), v = (d[1] * up[1] + d[2] * up[2]) / size;
        if (z === ZONE.SHIFTLED && Math.abs(d[2]) < 0.05 && v > size) h.push(v);
      });
      assert.ok(h.length >= 60 && Math.max(...h) - Math.min(...h) < 0.0045, `the row is ${((Math.max(...h) - Math.min(...h)) * 1000).toFixed(1)} mm high`);
    }
    // each modelled shift lamp lies inside one of the cells the shader lights as a whole
    if (car.anchors.shiftLamps) {
      const [x0, x1] = car.anchors.shiftLights, n = car.anchors.shiftLamps, cells = new Set();
      for (let t = 0; t < indices.length; t += 3) {
        if (zones[indices[t]] !== ZONE.SHIFTLED) continue;
        const cell = [0, 1, 2].map((k) => Math.min(n - 1, Math.floor(Math.max(0, (positions[indices[t + k] * 3] - x0) / (x1 - x0)) * n + 1e-3)));
        assert.ok(cell.every((c) => c === cell[0]), `a shift lamp is cut between cells ${cell}`); cells.add(cell[0]);
      }
      assert.equal(cells.size, n);
    }
    for (const [view, gap] of mountsClear(model)) assert.ok(gap > 0.05, `the ${view} camera is ${(gap * 1000).toFixed(0)} mm clear of the car`);
    assert.ok(model.mirrorOptics?.length > 0 && model.mirrorOptics.every((o) => o.box), 'mirror optics');
  });
}
