// The embedded car assets decode whole: every mesh consumed, indices in range, the mirror glass found.
import test from 'node:test';
import assert from 'node:assert/strict';
import { decodeCarGeometry } from '../src/world/carassets.js';
import { ZONE } from '../src/world/carslot.js';
import { CAR_FERRARI_SF26 } from '../src/world/cars/ferrari_sf26.js';
import { CAR_FERRARI_499P } from '../src/world/cars/ferrari_499p.js';

for (const [car, bodyVertices, glass] of [[CAR_FERRARI_SF26, 156566, 114], [CAR_FERRARI_499P, 276806, 100]]) {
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
    assert.ok(model.mirrorOptics?.length > 0 && model.mirrorOptics.every((o) => o.box), 'mirror optics');
  });
}
