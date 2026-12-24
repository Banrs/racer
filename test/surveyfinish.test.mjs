import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Road, buildMeshes, surveyLodRows } from '../src/world/track/roadmesh.js';
import { CIRCUITS } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack, SURF } from '../src/world/track/track.js';

const spa = async () => {
  const def = CIRCUITS.find((c) => c.id === 'spa');
  await prepareCircuit(def);
  return getTrack('spa');
};

// tools/reconstruction/kerbs.py: a kerb starts flush with the road, stands about 5 cm proud of the road plane carried
// across it, and steps down at its outer edge; the wheels feel the same surface (they read the mesh).
test('surveyed kerbs have a cross-section (spa, La Source exit)', async () => {
  const t = await spa(), R = t.surveyRoad, o = {};
  const s = 450, i = Math.round(s / t.ds), e0 = R.edges[2 * i], reach = R.kerbReach[2 * i];
  assert.ok(reach > 1, 'a kerb at La Source exit');
  const y = (e) => { const p = t.toWorld(s, e0 + e); assert.ok(R.road(p[0], p[2], o)); return [o.y, o.material]; };
  const [road] = y(-0.2), [edge] = y(0), [top, mat] = y(reach - 0.2), [beyond] = y(reach + 0.3);
  const slope = (edge - road) / 0.2, plane = (e) => edge + slope * e;
  assert.equal(mat, SURF.KERB);
  assert.ok(Math.abs(edge - plane(0)) < 0.01, 'flush at the inner edge');
  assert.ok(top - plane(reach - 0.2) > 0.035 && top - plane(reach - 0.2) < 0.08, `kerb top ${((top - plane(reach - 0.2)) * 100).toFixed(1)} cm`);
  assert.ok(top - beyond > 0.02, 'a step down beyond the outer edge');
});

// The verge now has a world-space field. Measure both directions,
// including boundaries across the one-cell overlap of adjacent pages.
test('paint and gravel masks have a resolved edge across half-metre cells (Spa)', async () => {
  const t = await spa(), { field } = t.surveyRoad.data;
  let count = 0, worst = 0, paint = 0;
  for (let i = 0; i < field.length; i++) {
    const a = field[i], tag = a & 15;
    if (tag === 10) continue; // deliberately graded edge, checked by tyre sweeps
    for (const step of [1,34]) {
      if (step === 1 ? i % 34 === 33 : i % 1156 >= 1122) continue;
      const b = field[i+step], other = b & 15;
      if (other === 10 || other === tag) continue;
      const span = (a >> 4) + (b >> 4);
      // Paint-to-paint joins have a narrower filter (0.36 m).
      if (tag > 2 && other > 2) paint = Math.max(span,paint);
      else worst = Math.max(span,worst);
      count++;
    }
  }
  // A hard label change from one saturated texel to another (30)
  // would have no information about the position between the two.
  assert.ok(count > 10000);
  assert.ok(worst <= 22, 'under-resolved material edge, confidence sum ' + worst);
  assert.ok(paint > 0 && paint <= 25, 'under-resolved paint edge, confidence sum ' + paint);
});

test('distant road indices keep chunk boundaries, lap seams and survey features within tolerance', async () => {
  const t = await spa(), { xyz, columns, stations } = t.surveyRoad;
  const rows = surveyLodRows(t);
  assert.equal(rows[0], 0);
  assert.equal(rows[t.n - 1], t.n - 1);
  let last = 0;
  for (let i = 1; i < t.n; i++) {
    if (Math.floor(stations[i * columns] / 64) !== Math.floor(stations[(i - 1) * columns] / 64)) {
      assert.equal(rows[i - 1], i - 1);
      assert.equal(rows[i], i);
    }
    if (rows[i] !== i) continue;
    for (let j = last + 1; j < i; j++) {
      assert.ok(rows[j] === last || rows[j] === i);
      const u = (j - last) / (i - last);
      for (let c = 0; c < columns; c++) {
        let err = 0;
        for (let axis = 0; axis < 3; axis++) {
          const coord = k => xyz[(k * columns + c) * 3 + axis];
          err += (coord(j) - (1 - u) * coord(last) - u * coord(i)) ** 2;
        }
        assert.ok(err <= 0.12 ** 2, `station ${j}, column ${c}`);
      }
    }
    last = i;
  }
  for (const track of [t, getTrack('arvenne')]) {
    const road = new Road(track), mb = buildMeshes(track);
    road._chunks(mb.parts);
    let full = 0, distant = 0;
    for (const c of road.chunks) {
      for (let k = 0; k < c.ranges.length; k += 2) {
        const first = c.distant[k], count = c.distant[k + 1];
        assert.ok(first >= 0 && count > 0 && first + count <= mb.icount);
        assert.equal(count % 3, 0);
        full += c.ranges[k + 1];
        distant += count;
      }
    }
    assert.ok(distant < full / 2);
    assert.ok(mb.indexData.every(i => i < mb.vcount));
  }
});
