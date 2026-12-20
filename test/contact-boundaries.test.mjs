import { test } from 'node:test';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack, SURF } from '../src/world/track/track.js';
import { Car } from '../src/sim/vehicle.js';
import { wheelSurface, SURFACE, surfaceSink } from '../src/sim/tire.js';
import { makeCarParams, classParams, SIM_HZ } from '../src/sim/params.js';

async function course(id) {
  await prepareCircuit(circuitById(id));
  return getTrack(id);
}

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
  test(id + ' pavement and apron form one continuous triangulation', async () => verifyMesh(await course(id)));

  test(id + ' has no stray asphalt seam before flush gravel', async () => {
    const track = await course(id), road = track.surveyRoad;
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

test('only the selected loose margins affect tyre forces', async () => {
  const t = await course('nordschleife'), o = {};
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
  const spa = await course('spa');
  const types = new Set();
  for (let s=4600; s<4605; s+=.04) {
    sample(spa,s,14,o);
    types.add(o.type);
    assert.equal(o.gravelFraction,-1);
  }
  assert.deepEqual(types, new Set([SURF.GRAVEL,SURF.GRASS]));
});

test('one wheel can be on a mixed verge while the other runs on loose stones', async () => {
  const t = await course('nordschleife');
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

test('N24: both mouths and the far side of the unused GP road remain paved outside the racing route', async () => {
  const t = await course('nurburgring24h');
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
