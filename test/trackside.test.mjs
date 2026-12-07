import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CIRCUITS } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { configureTerrain } from '../src/world/terrain/terraingen.js';
import { buildTrackside } from '../src/world/trackside/trackside.js';
import { buildStand, straightStand, scaffoldKind } from '../src/world/trackside/grandstands.js';

// Chunks of objects that stand behind the barrier: none of them may reach into the run-off, where cars drive through.
const BEHIND = new Set(['mast', 'misc', 'misc-fence', 'grandstand', 'canopy', 'building']);
// The barrier and its boards keep to the barrier the cars meet. The 0.45 m allows the posts where the barrier steps
// out (between two stations); the fence leaning over the track is above 3 m. Every 7th barrier vertex, for time.
const LINE = { barrier: 7, boards: 1 };

test('trackside geometry is finite and stays behind the barrier on every circuit', async () => {
  for (const def of CIRCUITS) {
    await prepareCircuit(def);
    const track = getTrack(def.id);
    configureTerrain(def.env);
    const chunks = [];
    const { lights } = buildTrackside(track, { height: () => 0 }, { add(mb, shadow, label) { chunks.push({ mb, label }); } });
    assert.ok(lights.every((l) => [...l.pos, ...l.at, l.cd].every(Number.isFinite)), `${def.id}: finite lights`);
    const o = {}, bad = [];
    for (const { mb, label } of chunks) {
      const f = mb.f32, behind = BEHIND.has(label), line = LINE[label];
      for (let i = 0; i < mb.vcount; i++) {
        const x = f[i * 8], y = f[i * 8 + 1], z = f[i * 8 + 2];
        if (!Number.isFinite(x + y + z)) { bad.push(`${label}: vertex ${i} is not finite`); continue; }
        if (behind) {
          track.surface(x, z, -1, o);
          if (y - o.y < 6 && o.wallDist > 0.05) bad.push(`${label}: vertex at s ${o.s.toFixed(0)} stands ${o.wallDist.toFixed(2)} m inside the barrier`);
        } else if (line && i % line === 0) {
          track.surface(x, z, -1, o);
          if (y - o.y < 3 && o.wallDist > 0.45) bad.push(`${label}: vertex at s ${o.s.toFixed(0)} stands ${o.wallDist.toFixed(2)} m inside the barrier`);
        }
      }
    }
    assert.deepEqual(bad.slice(0, 5), [], `${def.id}: ${bad.length} bad vertices`);
  }
});

test('a corner stand with a negative seed builds', () => {
  const F = { x: 0, y: 0, z: 0, tx: 1, tz: 0, lx: 0, lz: -1 };
  const scene = { add() {} };
  assert.doesNotThrow(() => buildStand(scene, [], straightStand(F, -25, 25, 0, scaffoldKind(10), 'stand', 1), -30));
});
