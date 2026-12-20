import { test } from 'node:test';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack, SURF } from '../src/world/track/track.js';
import { groundPages } from '../src/world/track/ground.js';

// Centre of a white boundary in the shader. Select the actual cell
// and cubic. A visible line needs continuous coverage across cells.
function distance(g, f, x, z, radius, tx=0, tz=0) {
  const u = Math.floor(x / 16) - (g[0]|0), v = Math.floor(z / 16) - (g[1]|0);
  const page = g[8 + u + g[2] * v];
  if (!page) return Infinity;
  const j = g[5] + 16 * (page - 1) + 4 * (Math.floor(z / 4) & 3) + (Math.floor(x / 4) & 3);
  let best = Infinity;
  for (let k = g[j]; k < g[j+1]; k++) {
    const i = g[k];
    if (f[i+6] !== 1 || f[i+8] !== 0 || Math.abs(f[i+5] - radius) > .0001) continue;
    const a = x - f[i], b = z - f[i+1], dx = f[i+2], dz = f[i+3], l = f[i+4];
    // A transverse timing line cannot supply missing lane paint.
    if ((tx || tz) && Math.abs(tx*dx+tz*dz)<.95) continue;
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

test('bridge parapets, shaded verges and side roads do not widen the driven surface', async () => {
  const windows = {
    nordschleife: [[1870,1958,7.45,7.79],[4385,4410,7.75,7.81]],
    nurburgring24h: [[6132,6220,7.45,7.79],[8647,8672,7.75,7.81]],
    sarthe: [[11049,11120,14.84,14.94]],
  };
  for (const [id,ranges] of Object.entries(windows)) {
    await prepareCircuit(circuitById(id));
    const {edges,xyz,columns} = getTrack(id).surveyRoad;
    for (const [a,b,min,max] of ranges) for (let i=a; i<=b; i++) {
      const j=3*(i*columns+4), k=j+36;
      const width=Math.hypot(xyz[k]-xyz[j],xyz[k+2]-xyz[j+2]);
      assert.ok(width>=min && width<=max, id+' width at '+i+' is '+width);
      assert.ok(Math.abs(width-edges[2*i]-edges[2*i+1]) < .004, id+' mismatched physical width at '+i);
    }
  }
});

test('pit stripes continue across tapers, joins and page boundaries', async () => {
  // Cross-sections of the actual packed routes. Follow the same stripe
  // every 25 cm. The permitted step is smaller than the painted half-width.
  // Columns are route, start, end, initial offset and total permitted
  // lateral travel (including the measured taper), all in metres.
  const stripes = {
    spa: [['grandPrix',300,530,1.88,.018],['grandPrix',300,530,-1.8,.018],
          ['endurance',265,523,-1.91,.21],['endurance',523,603,-2.01,.93],['endurance',322,533,2.09,.008],
          ['endurance',533,555,2.09,.05],['endurance',555,912,2.04,.008]],
    nurburgring24h: [['fromNord',398,700,1.87,.008],['fromNord',398,700,-1.74,.008],
                     ['fromNord',411,699,-3.31,.008],['fromGP',160,270,-2.88,.6]],
    nordschleife: [['t13',29,307,-1.87,.12]],
    sarthe: [['ford',580,894,-1.55,.008],['ford',580,894,-2.69,.008],
             ['ford',581,895,1.91,.008],['ford',965,1040,-4.42,2.3],['ford',1040,1310,-2.14,.008]],
  };
  for (const [id,cases] of Object.entries(stripes)) {
    await prepareCircuit(circuitById(id));
    const road = getTrack(id).surveyRoad;
    const g=groundPages(road.data), f=new Float32Array(g.buffer);
    for (const [key,a,b,start,travel] of cases) {
      const {leg,tangent} = road.routes.get(key);
      let d=start;
      for (let s=a;s<=b;s+=.25) {
        const i=Math.floor(s), t=s-i;
        const lerp=(v,k,n)=>v[k]*(1-t)+v[k+n]*t;
        const x=lerp(leg,5*i,5),z=lerp(leg,5*i+1,5);
        const tx=lerp(tangent,2*i,2),tz=lerp(tangent,2*i+1,2);
        let best=Infinity,next=d;
        for (let j=-8;j<=8;j++) {
          const q=d+.005*j;
          const error=distance(g,f,x+q*tz,z-q*tx,.08,tx,tz);
          if (error<best) { best=error; next=q; }
        }
        const at=id+' '+key+' '+s+' offset '+next.toFixed(3);
        assert.ok(best<.005,at+' gap of '+best);
        assert.ok(Math.abs(next-start)<=travel+.003,at+' drifted out of its lane');
        d=next;
      }
    }
  }
});

test('both ends of the broken GP release line meet the race stripe',async()=>{
  await prepareCircuit(circuitById('nurburgring24h'));
  const road=getTrack('nurburgring24h').surveyRoad;
  const m=road.data.marks;
  for (const i of [410,480]) {
    const j=3*(i*road.columns+4);
    let gap=Infinity;
    for (let k=0;k<m.length;k+=12) if (m[k+7]>0) {
      for (const end of [k,k+2]) gap=Math.min(gap,Math.hypot(m[end]-road.xyz[j],m[end+1]-road.xyz[j+2]));
    }
    assert.ok(gap<.002,'GP release at '+i+' is '+gap+' m from the driven boundary');
  }
});

test('flush red and white kerb blocks have firm ground across their width', async () => {
  for (const id of ['nurburgring24h','spa']) {
    await prepareCircuit(circuitById(id));
    const road=getTrack(id).surveyRoad, m=road.data.marks, o={};
    let samples=0;
    for (let i=0;i<m.length;i+=12) {
      if (m[i+5]!==8) continue;
      const dx=m[i+2]-m[i],dz=m[i+3]-m[i+1],l=Math.hypot(dx,dz);
      for (let a=0;a<l;a+=.25) {
        const t=a/l;
        const sag=l*t*(1-t)*((1-t)*m[i+9]-t*m[i+10]);
        for (const across of [-.39,0,.39]) {
          const d=(sag+across*m[i+4])/l;
          const x=m[i]+dx*t-dz*d,z=m[i+1]+dz*t+dx*d;
          const {material}=road.sample(x,z,o);
          assert.ok([SURF.KERB,SURF.RUNOFF,SURF.ASPHALT].includes(material),
            id+' loose surface under kerb at '+x+', '+z);
          samples++;
        }
      }
    }
    assert.ok(samples>1000,id+' missing link-road kerbs');
  }
});
