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

// tools/survey/finish_survey.py: a kerb starts flush with the road, stands about 5 cm proud of the road plane carried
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

// The run-off map's signed distances are continuous across a zone's end along the track (not cut square per station):
// stepping along the lap through any boundary, the distance never jumps by more than the step allows.
test('run-off distances are continuous along the track (spa)', async () => {
  const t = await spa(), { distances, span, count } = t.runoffMap;
  let worst = 0;
  for (let side = 0; side < 2; side++) {
    for (let x = 0; x < span; x += 3) {
      for (let r = 0; r < count; r++) {
        const a = distances[2 * ((2 * r + side) * span + x) + 1], b = distances[2 * ((2 * ((r + 1) % count) + side) * span + x) + 1];
        if ((a - 128) * (b - 128) < 0) worst = Math.max(worst, Math.abs(a - b));
      }
    }
  }
  // 1 m between stations: a boundary crossing changes the distance by at most about 1 m (32 units) plus rounding
  assert.ok(worst <= 40, `largest jump across a boundary ${worst / 32} m`);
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
