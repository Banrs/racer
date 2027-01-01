// The surveyed circuits' contact mesh and what is drawn over it: one closed triangulation whose seams, kerbs, run-offs and
// barrier foundations are where the survey put them, in full and in reduced detail.
import { crc32 } from 'node:zlib';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { SURVEY_FADE } from '../src/world/terrain/terraingen.js';
import { circuitById } from '../src/world/circuits/index.js';
import { getTrack, SURF } from '../src/world/track/track.js';
import { Road, buildMeshes, surveyLodRows } from '../src/world/track/roadmesh.js';
import { Car } from '../src/sim/vehicle.js';
import { Race } from '../src/sim/race.js';
import { wheelSurface, SURFACE, surfaceSink } from '../src/sim/tire.js';
import { makeCarParams, classParams, SIM_HZ } from '../src/sim/params.js';
import { outlines, source } from '../tools/outlines.mjs';
import { course } from './helpers.mjs';

const tracks = {};
for (const id of ['spa', 'sarthe', 'nordschleife', 'nurburgring24h']) tracks[id] = await course(id);

test('survey repacking preserves the decoded measurements of 9b9c279', () => {
  // Update only when the underlying survey changes. Ignore the container,
  // compression, property order and the worker used to open it.
  const reference = { spa: 0xca9c8226, sarthe: 0x12d4fbd3, nordschleife: 0x9510edda, nurburgring24h: 0x1f7a8787 };
  for (const [id, expected] of Object.entries(reference)) {
    const def = circuitById(id), fields = { ...def.course, ...def.env.heightfield };
    let sum = 0;
    for (const key of Object.keys(fields).sort()) {
      const a = fields[key];
      if (ArrayBuffer.isView(a)) sum = crc32(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), sum);
    }
    assert.equal(sum, expected, id);
  }
  const shared = id => circuitById(id).env.heightfield.dataBytes;
  assert.equal(shared('nordschleife'), shared('nurburgring24h'));
});

test('planting visits each occupied 64 m page once, clipped to the terrain', () => {
  for (const track of Object.values(tracks)) {
    const road = track.surveyRoad, t = track.def.env.terrain, n = t.nearRes, step = t.nearSize / n;
    const origin = t.center.map(x => x - t.nearSize / 2), seen = new Uint8Array(n * n);
    for (const [l, r, a, b] of road.surfaceTiles(origin, step, n)) {
      assert.ok(l >= 0 && l < r && r <= n && a >= 0 && a < b && b <= n);
      for (let y = a; y < b; y++) for (let x = l; x < r; x++) assert.equal(++seen[y*n+x], 1);
    }
    for (let y = 0; y < n; y += 5) for (let x = 0; x < n; x += 5) {
      const i = (Math.floor((origin[0] + (x+.5)*step) / 2) - road.binX) >> 5;
      const j = (Math.floor((origin[1] + (y+.5)*step) / 2) - road.binZ) >> 5;
      assert.equal(!!seen[y*n+x], i >= 0 && i < road.pagesX && j >= 0 && j < road.pagesZ && road.page[j*road.pagesX+i] >= 0);
    }
  }
});

test('the landscape transition stays well outside every surveyed road and runoff mesh', () => {
  for (const [id, track] of Object.entries(tracks)) {
    const { x0, y0, nx, ny, spacing, offset: [x, y] } = track.def.env.heightfield;
    const v = track.surveyRoad.xyz;
    let margin = Infinity;
    for (let i = 0; i < v.length; i += 3) {
      const u = v[i] + x - x0, w = y - v[i + 2] - y0;
      margin = Math.min(margin, u, w, (nx - 1) * spacing - u, (ny - 1) * spacing - w);
    }
    assert.ok(margin > SURVEY_FADE + 100, id + ' margin ' + margin);
  }
});

test('circuits that share a survey asset decode it once', () => {
  const [nord, n24] = ['nordschleife', 'nurburgring24h'].map((id) => circuitById(id).env.heightfield);
  assert.equal(nord.dataBytes.length, nord.nx * nord.ny * 2);
  assert.equal(n24.dataBytes, nord.dataBytes);
});

test('the shapes on file for the track selector are the circuits’ own (node tools/outlines.mjs writes them anew)', async () => {
  assert.equal(readFileSync(new URL('../src/world/circuits/outlines.js', import.meta.url), 'utf8'), source(await outlines()));
});

// Inspect the game asset after decoding, including rounding to Float32.
// Every road and shoulder edge must belong to exactly two triangles.
// Only the buried, outer edge of the terrain overlap may be open.
function verifyMesh(track) {
  const { faces, xyz, data, columns } = track.surveyRoad;
  const vertices = xyz.length / 3, core = track.n * columns;
  const buried = id => id >= core && data.where[(id - core) * 3 + 2] === 1;
  const keys = new Float64Array(faces.length);
  const edge = (i,j) => Math.min(i,j)*vertices + Math.max(i,j);
  for (let i = 0; i < faces.length; i += 3) {
    const a = faces[i], b = faces[i+1], c = faces[i+2];
    keys[i] = edge(a,b);
    keys[i+1] = edge(b,c);
    keys[i+2] = edge(c,a);
    const plane = (xyz[b*3+2]-xyz[a*3+2])*(xyz[c*3]-xyz[a*3])
                - (xyz[b*3]-xyz[a*3])*(xyz[c*3+2]-xyz[a*3+2]);
    if (!(plane > 1e-6)) assert.fail(`reversed or flat triangle ${i/3}, double area ${plane}`);
  }
  keys.sort();
  for (let i = 0; i < keys.length;) {
    const k = keys[i++];
    if (keys[i] === k) {
      if (keys[++i] === k) assert.fail('more than two faces sharing edge ' + k);
      continue;
    }
    const a = Math.floor(k/vertices), b = k % vertices;
    if (!buried(a) || !buried(b)) assert.fail(`exposed edge ${a}–${b} at (${xyz[3*a]}, ${xyz[3*a+2]})`);
  }
}

function sample(track, s, d, point = {}) {
  const [x,,z] = track.toWorld(s,d);
  track.surface(x,z,-1,point);
  return point;
}

// Station ranges over which the gravel reaches the paint or the back
// of the raised kerb. Probe inside the first 10 cm. Checking the
// middle of a gravel bed misses the slivers that are visible at speed.
const lips = {
  spa: [['R',2473,2596],['L',2653,2778],['L',4463,4596],['R',4600,4780],['L',4935,5300]],
  sarthe: [['L',7767,7812]],
  nordschleife: [['L',3881,3995]],
  nurburgring24h: [['L',1949,2119],['L',25048,25101],['R',3990,4058]],
};

for (const [id, ranges] of Object.entries(lips)) {
  test(id + ' pavement and apron form one continuous triangulation', () => verifyMesh(tracks[id]));

  test(id + ' has no stray asphalt seam before flush gravel', () => {
    const track = tracks[id], road = track.surveyRoad;
    const o = {};
    for (const [key, start, end] of ranges) {
      const side = Number(key === 'R'), sign = side ? -1 : 1;
      for (let i = start; i <= end; i++) {
        const k = 2*i + side, kerb = road.kerbReach[k];
        const d = road.edges[k] + (kerb > .04 ? kerb + .115 + .025 : .098);
        sample(track,i * track.ds,sign*d,o);
        if (o.type !== SURF.GRAVEL) assert.fail(`${id} ${key} ${i} at ${d} m: ${o.type}`);
        assert.equal(o.gravelFraction,-1);
      }
    }
  });
}

test('only the selected loose margins affect tyre forces', () => {
  const t = tracks.nordschleife, o = {};
  const grass = SURFACE[SURF.GRASS], stones = SURFACE[SURF.GRAVEL];
  let last = -1, count = 0;
  // Across the end of Aremberg's grass tongue, then on to the asphalt.
  for (let d = 13.5; d > 8; d -= .025) {
    sample(t,3864,d,o);
    assert.ok(o.type === SURF.GRASS || o.type === SURF.GRAVEL);
    const f = o.gravelFraction >= 0 ? o.gravelFraction : Number(o.type === SURF.GRAVEL);
    assert.ok(f >= last - .0001 && (last < 0 || f-last < .06), `contact jumped from ${last} to ${f} at ${d}`);
    last = f;
    if (f > .1 && f < .9) count++;
    const sp = wheelSurface({ surface:o.type, gravelFraction:o.gravelFraction });
    for (const prop of ['mu','rr','slip','rumble']) {
      const mean = (1-f)*grass[prop] + f*stones[prop];
      assert.ok(Math.abs(sp[prop] - mean) < .001);
    }
    for (const v of [3,17,42]) assert.ok(Math.abs(surfaceSink(sp,v) - f*surfaceSink(stones,v)) < .0004);
  }
  assert.ok(count > 40 && last > .98);
  sample(t,3864,0,o);
  assert.equal(o.gravelFraction,-1);
  assert.equal(o.type,SURF.ASPHALT);

  // The cut at the end of the Fagnes bed is straight and sharp.
  const spa = tracks.spa;
  const types = new Set();
  for (let s=4600; s<4605; s+=.04) {
    sample(spa,s,14,o);
    types.add(o.type);
    assert.equal(o.gravelFraction,-1);
  }
  assert.deepEqual(types, new Set([SURF.GRAVEL,SURF.GRASS]));
});

test('one wheel can be on a mixed verge while the other runs on loose stones', () => {
  const t = tracks.nordschleife;
  const car = new Car(t, makeCarParams(classParams('lmh')), 0, []);
  car.reset(15397,5.72,12);
  car.step(1 / SIM_HZ);
  const front = car.wheels.slice(0,2);
  assert.ok(front.some(w => w.gravelFraction > .1 && w.gravelFraction < .9));
  assert.ok(front.every(w => w.contact && w.onGround));
  for (const w of front) {
    const sp = wheelSurface(w);
    assert.equal(w.slipScale,sp.slip);
    assert.ok(w.Fres < 0 && w.load > 0);
  }
  assert.ok(front[0].slipScale > front[1].slipScale);
  car.reset(15400,0,20);
  car.step(1 / SIM_HZ);
  assert.ok(car.wheels.every(w => w.gravelFraction === -1));
});

test('N24: both mouths and the far side of the unused GP road remain paved outside the racing route', () => {
  const t = tracks.nurburgring24h;
  // Independent checks in the DOP20 plate, origin 353453.295 E
  // 5577583.155 N. The two grass islands border the active shortcut.
  const point = (u,v,expected) => {
    const o = {};
    t.surface(-481.492-.168207*u-.98589*v,382.58-.98589*u+.168207*v,-1,o);
    assert.equal(o.type,expected,'GP surface at ' + [u,v]);
    assert.equal(o.gravelFraction,-1);
    assert.ok(Number.isFinite(o.y));
  };
  for (const [u,v] of [[110,-76],[171,0],[121,143],[83,108],[44,54]]) point(u,v,SURF.RUNOFF);
  for (const [u,v] of [[-20,-20],[40,-12],[40,80],[155,0],[116,65]]) point(u,v,SURF.GRASS);
  point(6,20,SURF.ASPHALT);
});

// tools/reconstruction/kerbs.py: a kerb starts flush with the road, stands about 5 cm proud of the road plane carried
// across it, and steps down at its outer edge; the wheels feel the same surface (they read the mesh).
test('surveyed kerbs have a cross-section (spa, La Source exit)', () => {
  const t = tracks.spa, R = t.surveyRoad, o = {};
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

for (const [id, track] of Object.entries(tracks)) {
  test(id+' keeps every rail outside both paint and physical kerbs', () => {
    const road=track.surveyRoad, v=road.data.walls;
    for (let i=0; i<track.n; i++) {
      for (let side=0;side<2;side++) {
        const k=2*i+side;
        const gap=track.wall[side][i]-road.edges[k]-road.kerbReach[k];
        if (!(gap>=-.001)) assert.fail('kerb passes barrier at '+i+' by '+(-gap)+' m');
      }
    }
    // Independently query the loaded triangle surface every 25 cm
    // along the finite walls, including every end and both pit walls.
    const o={};
    for (const {first,size} of road.runs) {
      for (let i=2*first; i<2*(first+size-1); i+=2) {
        const x=v[i], z=v[i+1], dx=v[i+2]-x, dz=v[i+3]-z;
        const steps=Math.ceil(4*Math.hypot(dx,dz));
        assert.ok(steps>=1);
        for (let j=0;j<=steps;j++) {
          const px=x+dx*j/steps, pz=z+dz*j/steps;
          if (!road.road(px,pz,o) || o.material===SURF.ASPHALT || o.material===SURF.KERB)
            assert.fail('barrier lacks a clear foundation at '+px+', '+pz);
        }
      }
    }
  });
}

// The ground a car meets at station i, signed offset d from the centreline.
const ground = (t, i, d) => t.surveyedGround(t.px[i] + t.lx[i] * d, t.pz[i] + t.lz[i] * d).y;

// The overpasses: [side (0 left, 1 right), first station, last station] of each deck's run-off.
const DECKS = {
  nordschleife: [[0, 153, 190], [1, 158, 198], [0, 1894, 1941], [1, 1894, 1941], [0, 7997, 8037], [1, 7997, 8037],
    [0, 17867, 17911], [1, 17867, 17911], [0, 20712, 20748], [1, 20712, 20748]],
  nurburgring24h: [[0, 458, 500], [1, 458, 500], [0, 915, 962], [1, 915, 962], [0, 2770, 2815], [1, 2770, 2815],
    [0, 4415, 4452], [1, 4420, 4459], [0, 6156, 6203], [1, 6156, 6203], [0, 12259, 12299], [1, 12259, 12299],
    [0, 22129, 22173], [1, 22129, 22173], [0, 24974, 25010], [1, 24974, 25010]],
};

for (const [id, decks] of Object.entries(DECKS)) {
  test(`${id}: the run-off beside a deck is level with it out to the barrier, not the road below`, () => {
    // (before: the ground fell 5 to 8 m just past the white line, the barrier at the bottom)
    const t = tracks[id], bad = [];
    for (const [side, a, b] of decks) {
      const sg = side ? -1 : 1;
      let deepest = 0, at = a;
      for (let i = a; i <= b; i++) {
        const edge = t.surveyRoad.edges[2 * i + side], line = ground(t, i, sg * edge);
        for (let e = edge; e <= t.wall[side][i] - 0.05; e += 0.1) {
          const drop = line - ground(t, i, sg * e);
          if (drop > deepest) { deepest = drop; at = i; }
        }
      }
      if (deepest > 0.3) bad.push(`${'LR'[side]}${a}-${b}: ${deepest.toFixed(2)} m below the line at ${at}`);
    }
    assert.deepEqual(bad, []);
  });
}

// Retain the original regression sites even where the rebuilt wall
// no longer steps. In addition exercise every actual change of barrier
// run over five metres, including the gates in the forest.
const SITES = {
  nurburgring24h: [[0,518],[0,541],[0,3394],[0,3430],[1,4027]],
  spa: [[0,6832]], sarthe: [[0,1924]], nordschleife: [],
};
for (const [id, sites] of Object.entries(SITES)) {
  test(id+' has no cliff across the runoff at a change of barrier run', () => {
    const t = tracks[id], n = t.n, jumps = [];
    for (const side of [0,1]) {
      const W = t.wall[side];
      for (let j=0; j<n; j++) {
        const k = (j+1)%n;
        if (t.barStep[side][k] && Math.abs(W[j]-W[k])>5) jumps.push([side,j]);
      }
    }
    assert.ok(jumps.length >= 3, 'actual steps in the loaded scene');
    let samples=0;
    for (const [side,j] of [...sites,...jumps]) {
      const W=t.wall[side], sg=side ? -1 : 1, near=Math.min(W[j],W[(j+1)%n]);
      for (let off=-4;off<=4;off++) {
        const i=(j+off+n)%n, k=(i+1)%n, rise=t.py[k]-t.py[i];
        const e0=Math.max(t.surveyRoad.edges[2*i+side],t.surveyRoad.edges[2*k+side])+.3;
        for (let e=e0;e<=Math.min(near,W[i],W[k])-.2;e+=.1) {
          // Two adjacent sampling planes can fan out across 70 m of
          // runoff. Compare the step per metre of actual surface there.
          const x=t.px[k]-t.px[i]+(t.lx[k]-t.lx[i])*sg*e;
          const z=t.pz[k]-t.pz[i]+(t.lz[k]-t.lz[i])*sg*e;
          const step=Math.abs(ground(t,k,sg*e)-ground(t,i,sg*e)-rise);
          assert.ok(step <= .25*Math.max(1,Math.hypot(x,z)), 'step '+step+' at '+i+', '+sg*e);
          samples++;
        }
      }
    }
    assert.ok(samples > 1000);
  });
}

// Compare a forest service gate with the opening beside post 207.
// Behind the latter is now an actual through lane.
test('a car running on behind a barrier is out of the circuit; one scraping along its front is not', () => {
  const t = tracks.nurburgring24h, n = t.n, DT = 1 / 60, W = t.wall[1], st = 6316;
  assert.ok(!t.barLink[1][6302] && t.barLink[1][st], 'an opening, then a barrier');
  assert.ok(W[25142] > 70 && W[25143] < 10 && t.barLink[1][25150], 'pit entrance');
  const race = new Race({ track: t, carCount: 2, playerSlot: 0, models: [{ class: 'lmh' }, { class: 'lmh' }] });
  race.skipFormation();
  const pl = race.player;
  // runs 1 s along the barrier, the centre held `behind` beyond its line (negative: in front): out at the end, and
  // the range of the centre's distance beyond the line
  const run = (behind, at = st) => {
    pl.reset(at * t.ds, -(W[at] + behind), 15);
    let lo = Infinity, hi = -Infinity;
    for (let k = 0; k < 60; k++) {
      const want = -(W[Math.floor(pl.s / t.ds) % n] + behind);
      race.step(DT, { throttle: 0.3, brake: 0, steer: Math.max(-1, Math.min(1, 0.15 * (pl.d - want))) });
      race.clearEvents();
      const over = -pl.d - W[Math.floor(pl.s / t.ds) % n];
      lo = Math.min(lo, over); hi = Math.max(hi, over);
    }
    return { out: pl.outside, lo, hi };
  };
  const behind = run(1.2);
  assert.ok(behind.lo > 0.6 && behind.hi < 2, `behind the barrier, short of 2 m (${behind.lo.toFixed(2)} to ${behind.hi.toFixed(2)} m)`);
  assert.ok(behind.out, 'out of the circuit');
  const front = run(-1.2);
  assert.ok(front.hi < -0.5, `in front of the barrier (${front.hi.toFixed(2)} m)`);
  assert.ok(!front.out, 'still in the circuit');
  const pits = run(1.2,25150);
  assert.ok(pits.lo > .6 && pits.hi < 2 && !pits.out, 'behind the pit wall in the lane');
});

// Draw vertices can have different UVs, normals and material codes at
// the same junction. Weld only *exactly* coincident positions in the
// uploaded buffer. Even a subpixel gap at a seam should fail this test.
function weld({ f32, vcount }) {
  const words = new Uint32Array(f32.buffer, f32.byteOffset, 8*vcount);
  const ids = new Uint32Array(vcount);
  const table = new Uint32Array(2 ** Math.ceil(Math.log2(vcount*2)));
  const mask = table.length-1;
  for (let j = 0; j < vcount; j++) {
    const a = 8*j;
    let i = (Math.imul(words[a], 73856093) ^ Math.imul(words[a+1], 19349663) ^ Math.imul(words[a+2], 83492791)) & mask;
    while (table[i]) {
      const b = 8*(table[i]-1);
      if (f32[a] === f32[b] && f32[a+1] === f32[b+1] && f32[a+2] === f32[b+2]) break;
      i = (i+1) & mask;
    }
    if (!table[i]) table[i] = j+1;
    ids[j] = table[i]-1;
  }
  return ids;
}

// Opposite directed edges cancel in pairs. The remaining segments
// (including their endpoints and orientation) must be identical in both
// draws. This catches T-junctions for any mix of detailed and distant
// neighbours, independently of the camera and distance thresholds.
function boundary(mesh, ids, [first,count], surface) {
  const { f32: p, idx, vcount } = mesh, edges = new Map();
  function emit(a,b) {
    const k = Math.min(a,b)*vcount+Math.max(a,b), sign = a < b ? 1 : -1;
    const old = edges.get(k);
    if (old === undefined) edges.set(k,sign);
    else if (old === -sign) edges.delete(k);
    else assert.fail('bad winding on shared edge ' + k);
  }
  const point = {};
  for (let i = first; i < first+count; i+=3) {
    const a = ids[idx[i]], b = ids[idx[i+1]], c = ids[idx[i+2]];
    emit(a,b); emit(b,c); emit(c,a);
    const u = 8*a, v = 8*b, w = 8*c;
    const area = (p[v+2]-p[u+2])*(p[w]-p[u]) - (p[v]-p[u])*(p[w+2]-p[u+2]);
    if (!(area > 1e-6)) assert.fail('reversed or flat road triangle ' + i/3);
    if (!surface) continue;
    // Check the interiors and the long edges of the reduced triangles
    // against vertical rays through the actual tyre contact mesh.
    for (let k=0; k<4; k++) {
      const f = k === 3 ? 1/3 : .5;
      const l = k===0 ? 0 : f, m = k===1 ? 0 : f, n = k===2 ? 0 : f;
      const x = l*p[u]+m*p[v]+n*p[w];
      const y = l*p[u+1]+m*p[v+1]+n*p[w+1];
      const z = l*p[u+2]+m*p[v+2]+n*p[w+2];
      if (!surface.road(x,z,point) || Math.abs(point.y-y) > .06) {
        assert.fail(`road and contact surface diverged at (${x}, ${z}) near station ${p[u+5]}`);
      }
    }
  }
  return edges;
}

for (const [id, t] of Object.entries(tracks)) {
  test(id + ' road detail switches leave the same closed joins', () => {
    const mesh = buildMeshes(t), ids = weld(mesh);
    let near = 0, far = 0;
    for (const part of mesh.parts.surveyRoad) {
      const full = boundary(mesh,ids,part.ranges);
      const reduced = boundary(mesh,ids,part.distant,t.surveyRoad);
      assert.equal(reduced.size,full.size,'different boundary lengths at index ' + part.ranges[0]);
      for (const [key,orientation] of full) {
        if (reduced.get(key) !== orientation) assert.fail('different boundary at vertex ' + Math.floor(key/mesh.vcount));
      }
      near += part.ranges[1];
      far += part.distant[1];
    }
    assert.ok(far > 0 && far < near/2);
  });
}

test('distant road indices keep chunk boundaries, lap seams and survey features within tolerance', () => {
  const t = tracks.spa, { xyz, columns, stations } = t.surveyRoad;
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
