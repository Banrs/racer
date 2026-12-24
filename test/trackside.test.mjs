import { test } from 'node:test';
import assert from 'node:assert/strict';
import { SM } from '../src/render/static.js';
import { CIRCUITS } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { configureTerrain } from '../src/world/terrain/terraingen.js';
import { buildTrackside, bridge, planBridge, FB } from '../src/world/trackside/trackside.js';
import { buildStand, straightStand, cornerKind } from '../src/world/trackside/grandstands.js';
import { planLodge, venueStands } from '../src/world/trackside/placing.js';

// Chunks of objects that stand behind the barrier: none of them may reach into the run-off, where cars drive through.
const BEHIND = new Set(['mast', 'misc', 'misc-fence', 'grandstand', 'building', 'bridge-pier', 'marshals', 'pit-crew', 'timing', 'timing-crew', 'pit-deck', 'endurance-boxes', 'lodge']);
// What spans the track: clear of the ground between the barriers by FIA Appendix O's 4.5 m (art. 10).
const OVER = new Set(['bridge', 'bridge-glass']);
const ACROSS = new Set([...OVER, 'portal', 'gantry']);
// The barrier and its boards keep to the barrier the cars meet. The 0.45 m allows the posts where the barrier steps
// out (between two stations); the fence leaning over the track is above 3 m. Every 7th barrier vertex, for time.
const LINE = { barrier: 7, boards: 1 };

// As many as the real circuits have there (counted on the orthophotos), a row of them at most joined into one. The setting
// Future buildings adds what the circuits themselves have built or announced since: two stands each at Spa and Le Mans,
// and Spa's house at Eau Rouge. Nothing else moves.
const STANDS = { arvenne: 8, nordschleife: 1, nurburgring24h: 2, sarthe: 9, spa: 3 }, PLANNED = { sarthe: 2, spa: 2 };
test('no circuit has more stands than its survey, and Future buildings adds only what is planned', async () => {
  const seen = (track) => venueStands(track).map(({ B, seed }) => [B.s0, B.s1, B.x, B.z, B.nb, seed]);
  for (const def of CIRCUITS) {
    await prepareCircuit(def);
    const track = getTrack(def.id), today = seen(track);
    assert.equal(track.planned, false, def.id + ': off to begin with');
    assert.equal(today.length, STANDS[def.id], def.id);
    assert.equal(planLodge(track), null, def.id);
    try {
      assert.equal(track.showPlanned(true), def.id in PLANNED, def.id);
      const later = seen(track);
      assert.equal(later.length, STANDS[def.id] + (PLANNED[def.id] || 0), def.id);
      assert.deepEqual(later.slice(0, today.length), today, def.id + ': the others stay as they are');
      assert.equal(!!planLodge(track), def.id === 'spa', def.id);
    } finally { track.showPlanned(false); }
    assert.deepEqual(seen(track), today, def.id + ': and off again');
  }
});

// (Spa and Le Mans once more with what they plan to build)
test('trackside geometry is finite and stays behind the barrier on every circuit', async (t) => {
  t.after(() => { for (const id in PLANNED) getTrack(id).showPlanned(false); });
  for (const [def, planned] of CIRCUITS.flatMap((def) => (def.id in PLANNED ? [[def, false], [def, true]] : [[def, false]]))) {
    await prepareCircuit(def);
    const track = getTrack(def.id);
    track.showPlanned(planned);
    configureTerrain(def.env);
    const chunks = [];
    const { lights } = buildTrackside(track, { height: () => 0 }, { add(mb, shadow, label, lod) { chunks.push({ mb, label, lod }); } });
    assert.ok(lights.every((l) => [...l.pos, ...l.at, l.cd].every(Number.isFinite)), `${def.id}: finite lights`);
    const o = {}, bad = [], panels = [];
    const signals=chunks.filter(c=>c.label==='signal');
    const stadium=def.venue.stadium;
    assert.equal(signals.length,stadium?.signals.length ?? 0,def.id+' installed signal count');
    if (stadium) {
      for (const label of ['pit-deck','timing','timing-crew']) {
        assert.ok(chunks.some(c=>c.label===label && c.mb.icount),def.id+' missing '+label);
      }
      if (def.id==='spa') assert.equal(chunks.filter(c=>c.label==='endurance-boxes').length,2);
    }
    for (const [i,{mb}] of signals.entries()) {
      const [s,side]=stadium.signals[i];
      const xyz=mb.f32;
      track.locate(xyz[0],xyz[2],-1,o);
      assert.ok(Math.abs(track.deltaS(s,o.s))<2 && (o.d<0)===!!side,def.id+' misplaced post at '+s);
      let lenses=0;
      for (let j=0;j<mb.vcount;j++) if (mb.u8[32*j+31]===SM.MATRIX) {
        const [x,y,z]=xyz.subarray(j*8,j*8+3);
        assert.ok(y-track.surveyRoad.sample(x,z,o).y>2.65,def.id+' low flag board at '+s);
        lenses++;
      }
      assert.equal(lenses,8,def.id+' dual-sided flag board at '+s);
    }
    for (const { mb, label, lod } of chunks) {
      if (lod?.distant) {
        const indices = lod.distant;
        assert.equal(indices.length % 3, 0);
        assert.ok(indices.length <= mb.icount);
        assert.ok(indices.every(i => i >= 0 && i < mb.vcount), `${def.id}: invalid distant ${label} index`);
      }
      const f = mb.f32, behind = BEHIND.has(label), line = LINE[label];
      for (let i = 0; i < mb.vcount; i++) {
        const x = f[i * 8], y = f[i * 8 + 1], z = f[i * 8 + 2];
        if (!Number.isFinite(x + y + z)) { bad.push(`${label}: vertex ${i} is not finite`); continue; }
        if (mb.u8[32*i+31]===SM.MATRIX) { track.locate(x,z,-1,o); panels.push(o.s); }
        if (OVER.has(label)) {
          const gap = track.wallGap(x, z, track.surface(x, z, -1, o));
          if (gap > 0 && y - o.y < 4.5) bad.push(`${label}: vertex at s ${o.s.toFixed(0)} is ${(y - o.y).toFixed(2)} m over the ground between the barriers`);
        } else if (behind) {
          const gap = track.wallGap(x, z, track.surface(x, z, -1, o));
          if (y - o.y < 6 && gap > 0.05) bad.push(`${label}: vertex at s ${o.s.toFixed(0)} stands ${gap.toFixed(2)} m inside the barrier`);
        } else if (line && i % line === 0) {
          const gap = track.wallGap(x, z, track.surface(x, z, -1, o));
          if (y - o.y < 3 && gap > 0.45) bad.push(`${label}: vertex at s ${o.s.toFixed(0)} stands ${gap.toFixed(2)} m inside the barrier`);
        }
      }
    }
    // Light panels: one post's at a time, sparse out in the country, and none missing over a long stretch.
    const posts=panels.sort((a,b)=>a-b).filter((s,i)=>i===0 || s-panels[i-1]>6);
    for (const [i,s] of posts.entries()) {
      const next=posts[(i+1)%posts.length], gap=(next-s+track.length)%track.length, d=track.deltaS(0,s);
      const inside=stadium && d>=stadium.start-120 && d<=stadium.end+120;
      assert.ok(gap>(inside ? 60 : 120),def.id+' light panels crowd at '+s.toFixed(0)+': '+gap.toFixed(0)+' m');
      assert.ok(gap<1100,def.id+' no light panel for '+gap.toFixed(0)+' m from '+s.toFixed(0));
    }
    // What crosses the track rests its ends behind the barriers, so its corners alone do not show how low it hangs:
    // look along its edges too (an unmeasured gantry once lay across the Mulsanne straight).
    for (const { mb, label } of chunks) {
      if (!ACROSS.has(label)) continue;
      const f = mb.f32;
      for (let t = 0; t < mb.icount; t += 3) for (let e = 0; e < 3; e++) {
        const a = mb.idx[t + e] * 8, b = mb.idx[t + (e + 1) % 3] * 8;
        const n = Math.ceil(Math.hypot(f[b] - f[a], f[b + 2] - f[a + 2]) / 2);
        for (let k = 1; k < n; k++) {
          const u = k / n, [x, y, z] = [0, 1, 2].map((c) => f[a + c] + (f[b + c] - f[a + c]) * u);
          const gap = track.wallGap(x, z, track.surface(x, z, -1, o));
          if (gap > 0 && y - o.y < 4.5) bad.push(`${label}: crosses the track at s ${o.s.toFixed(0)}, ${(y - o.y).toFixed(2)} m over it`);
        }
      }
    }
    assert.deepEqual(bad.slice(0, 5), [], `${def.id}: ${bad.length} bad vertices`);
  }
});

test('a corner stand with a negative seed builds', () => {
  const F = { x: 0, y: 0, z: 0, tx: 1, tz: 0, lx: 0, lz: -1 };
  const scene = { add() {} };
  assert.doesNotThrow(() => buildStand(scene, [], straightStand(F, -25, 25, 0, cornerKind(10, true), 'stand', 1), -30));
});

test('footbridges: clearance, supports behind the barriers, spans and stairs that work', async () => {
  for (const def of CIRCUITS) {
    if (!def.venue.bridges.length) continue;
    await prepareCircuit(def);
    const track = getTrack(def.id), o = {};
    for (const [ref] of def.venue.bridges) {
      const s = track.sOf(ref);
      for (const kind of ['modern', 'classic', 'tyre']) {
        const P = planBridge(track, s, kind), at = `${def.id} ${kind} bridge at ${s.toFixed(0)}`;
        // the soffit 5 m over the highest ground between the barriers (4.5 m is the FIA's least)
        assert.ok(P.H0 - P.top >= 4.5, `${at}: ${(P.H0 - P.top).toFixed(2)} m clear`);
        // a truss at least a fifteenth as deep as its clear span
        assert.ok(P.span / P.depth <= 15, `${at}: span/depth ${(P.span / P.depth).toFixed(1)}`);
        for (const S of P.sides) {
          if (S.pier === null) continue;
          // the footing (its near edge FB.foot from the centre) out of the run-off and a metre behind a tyre wall's back
          for (const a of [-FB.A, 0, FB.A]) {
            const p = [P.F.x + P.F.tx * a + P.F.lx * S.sg * (S.pier - FB.foot), P.F.z + P.F.tz * a + P.F.lz * S.sg * (S.pier - FB.foot)];
            const gap = track.wallGap(p[0], p[1], track.surface(p[0], p[1], -1, o));
            assert.ok(gap <= -1.9, `${at}: footing ${(-gap).toFixed(2)} m behind the barrier`);
          }
        }
      }
    }
  }
  // stairs: 0.17 m risers at most; 12 a flight
  assert.ok(FB.riser <= 0.17 && FB.flight <= 12);
});

test('every kind of footbridge, built at every real site, clears the track and keeps its supports behind the barriers', async () => {
  const rect = [0, 0, 1, 1];
  for (const def of CIRCUITS) {
    if (!def.venue.bridges.length) continue;
    await prepareCircuit(def);
    const track = getTrack(def.id), o = {};
    for (const [ref] of def.venue.bridges) {
      const s = track.sOf(ref);
      for (const kind of ['modern', 'classic', 'tyre']) {
        const chunks = [], bad = [];
        bridge(track, { add(mb, shadow, label) { chunks.push({ mb, label }); } }, s, rect, kind);
        assert.ok(chunks.some((c) => c.label === 'bridge-pier' && c.mb.vcount > 0), `${def.id} ${kind} ${s.toFixed(0)}: supports built`);
        for (const { mb, label } of chunks) for (let i = 0; i < mb.vcount; i++) {
          const f = mb.f32, x = f[i * 8], y = f[i * 8 + 1], z = f[i * 8 + 2];
          if (!Number.isFinite(x + y + z)) { bad.push(`${label}: not finite`); continue; }
          const gap = track.wallGap(x, z, track.surface(x, z, -1, o));
          if (label === 'bridge-pier' ? gap > 0.05 && y - o.y < 6 : gap > 0 && y - o.y < 4.5) bad.push(`${label} at ${(y - o.y).toFixed(2)} m, ${gap.toFixed(2)} m inside`);
        }
        assert.deepEqual(bad.slice(0, 3), [], `${def.id} ${kind} bridge at ${s.toFixed(0)}: ${bad.length} bad vertices`);
      }
    }
  }
});
