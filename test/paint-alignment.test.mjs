import { test } from 'node:test';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { groundPages } from '../src/world/track/ground.js';

// Centre of a white boundary in the shader. Select the actual cell
// and cubic. A visible line needs continuous coverage across cells.
function distance(g, f, x, z, radius) {
  const u = Math.floor(x / 16) - (g[0]|0), v = Math.floor(z / 16) - (g[1]|0);
  const page = g[8 + u + g[2] * v];
  if (!page) return Infinity;
  const j = g[5] + 16 * (page - 1) + 4 * (Math.floor(z / 4) & 3) + (Math.floor(x / 4) & 3);
  let best = Infinity;
  for (let k = g[j]; k < g[j+1]; k++) {
    const i = g[k];
    if (f[i+6] !== 1 || f[i+8] !== 0 || Math.abs(f[i+5] - radius) > .0001) continue;
    const a = x - f[i], b = z - f[i+1], dx = f[i+2], dz = f[i+3], l = f[i+4];
    const along = a*dx + b*dz, side = b*dx - a*dz, t = Math.min(1, Math.max(0, along/l));
    const h = l * t * (1-t) * ((1-t) * f[i+10] - t * f[i+11]);
    best = Math.min(best, Math.hypot(side-h, along-t*l));
  }
  return best;
}

// These openings use their own separately surveyed lines. A straight
// stroke across an entrance, or an extension of the kerb, is a failure.
// Station pairs are exclusive of both tips.
const openings = {
  spa: [[[462,519],[1557,1566],[6784,6798]], []],
  sarthe: [[[387,523],[832,851],[13078,13159]], []],
  nordschleife: [[], []],
  nurburgring24h: [[[410,480],[651,692],[761,800],[4140,4319],[24994,25132]], [[3988,4011],[4077,4119]]],
};

for (const [id, edges] of Object.entries(openings)) {
  test(id + ': white lines follow the driven edges and leave the shared pavement open', async () => {
    await prepareCircuit(circuitById(id));
    const road = getTrack(id).surveyRoad;
    const g = groundPages(road.data), f = new Float32Array(g.buffer);
    for (let side = 0; side < 2; side++) {
      for (let i = 0; i < road.edges.length/2; i++) {
        const j = 3 * (i * road.columns + (side ? 16 : 4));
        const dist = distance(g, f, road.xyz[j], road.xyz[j+2], .0775);
        if (edges[side].some(([a,b]) => i === a || i === b)) {
          const join = distance(g, f, road.xyz[j], road.xyz[j+2], .08);
          assert.ok(join < .002, `unconnected branch at ${i}, ${join} m from tip`);
        }
        const open = edges[side].some(([a, b]) => i > a && i < b);
        if (open ? dist < .075 : dist > .002) {
          assert.fail(`${side ? 'left' : 'right'} edge at ${i}, ${open ? 'unexpected chord' : 'paint offset'} ${dist} m`);
        }
      }
    }
  });
}

test('Bus Stop: a straight right kerb opposite the flare, then two straight edges across the lap seam', async () => {
  await prepareCircuit(circuitById('spa'));
  const {surveyRoad: road, n} = getTrack('spa');
  const point = (i, col) => {
    const j = 3 * ((i % n) * road.columns + col);
    return [road.xyz[j], road.xyz[j+2]];
  };
  function deviation(a, b, col) {
    const [x, z] = point(a,col), [u,v] = point(b,col);
    let peak = 0;
    for (let i = a + 1; i < b; i++) {
      const [p,q] = point(i,col);
      peak = Math.max(peak, Math.abs((p-x)*(v-z) - (q-z)*(u-x)));
    }
    return peak / Math.hypot(u-x,v-z);
  }
  assert.ok(deviation(6829,6854,4) < .002);
  assert.ok(deviation(6829,6854,16) > .35, 'retain the actual flare on the left');
  for (const col of [4,16]) assert.ok(deviation(6911,n+260,col) < .002);
});

test('Raidillon and Bus Stop: all seven tapered sweeps have continuous widths and cross page seams', async () => {
  await prepareCircuit(circuitById('spa'));
  const data = getTrack('spa').surveyRoad.data;
  const g = groundPages(data), f = new Float32Array(g.buffer), m = data.marks;
  const from = new Map(), to = new Map();
  for (let k = 0; k < m.length; k += 12) {
    if (m[k+5] !== 3) continue;
    const [x,z,a,b,w] = m.subarray(k, k+5);
    const end = m[k+11], id = g[7] + k;
    assert.equal(f[id+5], w/2);
    assert.equal(f[id+9], end/2);
    assert.ok(w >= 0 && end >= 0 && w+end > 0);
    assert.ok(!from.has([x,z].join()) && !to.has([a,b].join()));
    from.set([x,z].join(),w);
    to.set([a,b].join(),end);
    for (let n = 0; n <= 20; n++) {
      const t = n/20, h = t*(1-t)*((1-t)*m[k+9] - t*m[k+10]);
      const u = x + t*(a-x) - h*(b-z), v = z + t*(b-z) + h*(a-x);
      const tile = g[8 + Math.floor(u/16) - (g[0]|0) + g[2]*(Math.floor(v/16) - (g[1]|0))];
      assert.ok(tile, 'unmapped taper');
      const j = g[5] + 16*(tile-1) + 4*(Math.floor(v/4)&3) + (Math.floor(u/4)&3);
      assert.ok(g.subarray(g[j], g[j+1]).includes(id), 'missing paint at ' + [u,v]);
    }
  }
  for (const [a,b] of [[from,to],[to,from]]) {
    let tips = 0;
    for (const [p,width] of a) {
      if (b.has(p)) assert.equal(width,b.get(p), 'width jump at ' + p);
      else {
        assert.equal(width,0, 'open end at ' + p);
        tips++;
      }
    }
    assert.equal(tips,7);
  }
});
