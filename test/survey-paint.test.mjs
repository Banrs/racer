// The surveyed circuits' material and paint pages: what the road shader reads is what the wheels feel, and every painted
// line runs where the survey has it, without gaps at the joins between pages.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CIRCUITS } from '../src/world/circuits/index.js';
import { SurveyRoad } from '../src/world/track/surveyedroad.js';
import { Grass } from '../src/world/vegetation/grass.js';
import { configureTerrain } from '../src/world/terrain/terraingen.js';
import { SURF } from '../src/world/track/track.js';
import { MAX_TEXTURE_2D } from '../src/gpu/device.js';
import { roadTextureSizes } from '../src/world/track/roadmesh.js';
import { groundPages } from '../src/world/track/ground.js';
import { course } from './helpers.mjs';

const roads = {};
for (const id of ['spa', 'sarthe', 'nordschleife', 'nurburgring24h']) roads[id] = (await course(id)).surveyRoad;

test('the meadow behind the barrier respects the old Spa pit lane and run-off', async () => {
  const track = await course('spa');
  configureTerrain(track.def.env);
  // Leave all candidate sites clear on the coarse terrain. Only the
  // survey can reject the paving where the lane crosses the meadow band.
  const grass = new Grass(track, {
    info: () => ({ beyond: 12, hard: 0 }), paved: () => 0, forest: () => 0,
    height: () => -100, normal(x, z, n) { n[1] = 1; }
  });
  let roots = 0, clear = 0;
  for (const s of [610, 782, 798, 814, 850, 1200, 3820, 5858]) {
    const c = Math.floor(s / (grass.per * track.ds)) * 2;
    for (const side of [c, c + 1]) {
      grass._generate(side);
      if (!grass.count[side]) { clear++; continue; }
      const v = new Float32Array(grass.roots[side].buffer);
      for (let k = 0; k < 4 * grass.count[side]; k += 4) {
        const g = track.surveyedGround(v[k], v[k + 2]);
        if (g.material >= 0 && g.gravelFraction < 0) assert.equal(g.material, SURF.GRASS);
        roots++;
      }
    }
  }
  assert.ok(roots > 1000 && clear > 0);
});

// Compare both sides of every 16 m boundary, including corner samples
// and the one-texel halo. The two bilinear footprints must use the
// same two rows/columns right across each join.
function verifyPages(data) {
  const { tiles,field } = data, count = tiles.length/2;
  const words = groundPages(data);
  assert.ok(words.byteLength < 128*1024*1024, 'storage buffer exceeds WebGPU minimum binding limit');
  assert.equal(words[4],8+words[2]*words[3]);
  assert.equal(words[5],words[4]+289*count);
  assert.equal(words[6],words[5]+16*count+1);
  assert.equal(words[words[5]],words[6]);
  assert.equal(words[words[6]-1],words[7]);
  assert.equal((words.length-words[7])%12,0);
  for (let j=words[6]; j<words[7]; j++) {
    const address = words[j];
    if (address < words[7] || address+12 > words.length || (address-words[7])%12 !== 0) {
      assert.fail('invalid line segment reference '+j);
    }
  }
  assert.deepEqual(new Uint8Array(words.buffer,4*words[4],field.length),field);
  const at = (x,z) => {
    const u=x-(words[0]|0), v=z-(words[1]|0);
    if (u<0 || u>=words[2] || v<0 || v>=words[3]) return -1;
    return words[8+u+words[2]*v]-1;
  };
  let seams = 0;
  for (let i=0; i<count; i++) {
    const x=tiles[2*i], z=tiles[2*i+1];
    assert.equal(at(x,z),i);
    for (const step of [1,34]) {
      const b = step===1 ? at(x+1,z) : at(x,z+1);
      if (b < 0) continue;
      seams++;
      for (let k=0; k<34; k++) for (let h=0; h<2; h++) {
        const offset=k*(35-step)+h*step;
        if (field[i*1156+offset+32*step] !== field[b*1156+offset]) {
          assert.fail('inconsistent material halo near '+x+','+z+' index '+k+' axis '+step);
        }
      }
    }
  }
  assert.ok(seams>count,'expected connected 2D pages');
}

for (const def of CIRCUITS) {
  test(`per-circuit textures fit the device (${def.id})`, async () => {
    const t = await course(def.id), T = def.env.terrain;
    const all = { trackData: roadTextureSizes(t), terrainFar: [T.farRes, T.farRes], terrainNear: [T.nearRes, T.nearRes], forest: [T.forestRes || 1024, T.forestRes || 1024] };
    for (const [k, wh] of Object.entries(all)) {
      if (!wh) continue;
      assert.ok(wh[0] > 0 && wh[1] > 0 && wh[0] <= MAX_TEXTURE_2D && wh[1] <= MAX_TEXTURE_2D, `${def.id} ${k}: ${wh[0]} x ${wh[1]}`);
    }
    if (t.surveyRoad) verifyPages(t.surveyRoad.data);
  });
}

// Decode the GPU words using world coordinates and the WGSL byte
// ordering. This path is independent of SurveyRoad.cover's Map and
// its unpacked byte array.
function pageAt(g, x, z) {
  const u = Math.floor(x/16)-(g[0]|0), v = Math.floor(z/16)-(g[1]|0);
  if (u < 0 || v < 0 || u >= g[2] || v >= g[3]) return -1;
  return g[8 + v*g[2] + u]-1;
}

function cell(g, page, j) {
  const word = g[g[4] + 289*page + (j>>2)];
  return (word >>> ((j%4)*8)) & 255;
}

function fieldAt(g, x, z) {
  const page = pageAt(g,x,z);
  if (page < 0) return { label:0, loose:-1, paint:0 };
  const fract = v => v-Math.floor(v);
  const u = fract(x/16)*32+.5, v = fract(z/16)*32+.5;
  const start = Math.floor(u)+34*Math.floor(v);
  let total=0, gravel=0, paved=0, paint=0, share=0, soft=false, natural=true;
  for (const j of [0,1,34,35]) {
    const c = cell(g,page,start+j), q = c>>4, tag = c&15;
    const w = (j%2 ? fract(u) : 1-fract(u))*(j>=34 ? fract(v) : 1-fract(v));
    const label = tag === 10 ? +(q>=8) : tag;
    const d = (tag === 10 ? Math.abs(2*q-15) : q-.5)*w;
    total+=d;
    if (label>=2) { paved+=d; natural=false; }
    if (label===1) gravel+=d;
    if (label>2) paint+=d;
    if (tag===10) soft=true;
    share+=w*(tag===10 ? q/15 : label);
  }
  const loose = soft && natural ? share : -1;
  const label = loose>=0 ? +(loose>=.5) : 2*gravel>=total ? 1 : 2*paved>=total ? 2 : 0;
  return { label, loose, paint:2*paint-total };
}

// Two slightly oblique edges over 400 m. Each one crosses several
// texels and multiple page boundaries, including the negative axes.
const stone = x => .0037*x;
const stripe = x => .0021*x-2;

function ramp(quantize) {
  const pages = new Map(), tiles = [], samples = [];
  for (let i=-13; i<=12; i++) for (let j=-1; j<=0; j++) {
    pages.set(i+j*65536,tiles.length/2);
    tiles.push(i,j);
    for (let z=0; z<34; z++) for (let x=0; x<34; x++) {
      const u=16*i+.5*(x-.5), v=16*j+.5*(z-.5);
      const a=v-stone(u), b=v-stripe(u);
      const tag=a>0 ? 1 : b>0 ? 2 : 9;
      const confidence=1+Math.floor(Math.min(Math.abs(a),Math.abs(b))/.042);
      samples.push(tag+16*(quantize ? 15 : Math.max(1,Math.min(15,confidence))));
    }
  }
  const data={tiles,field:Uint8Array.from(samples),marks:[]};
  const road = Object.assign(Object.create(SurveyRoad.prototype), {pages,data});
  return { road, g:groundPages(data) };
}

function boundary(x, edge, beyond) {
  let low=edge(x)-.4, high=edge(x)+.4;
  for (let n=0; n<18; n++) {
    const mid=(low+high)*.5;
    if (beyond(x,mid)) high=mid;
    else low=mid;
  }
  return (low+high)*.5;
}

test('shallow run-off and paint edges follow subcell positions across page joins', () => {
  for (const quantize of [true,false]) {
    const { road, g } = ramp(quantize);
    let verge=0, band=0;
    for (let x=-200; x<=200; x+=.125) {
      const contact=boundary(x,stone,(x,z)=>road.cover(x,z)===1);
      const drawn=boundary(x,stone,(x,z)=>fieldAt(g,x,z).label===1);
      const paint=boundary(x,stripe,(x,z)=>fieldAt(g,x,z).paint<=0);
      assert.equal(contact,drawn);
      verge=Math.max(verge,Math.abs(contact-stone(x)));
      band=Math.max(band,Math.abs(paint-stripe(x)));
    }
    if (quantize) assert.ok(verge>.20 && band>.20, 'the control must detect cell steps');
    else {
      assert.ok(verge<.025, 'edge error '+verge);
      assert.ok(band<.025, 'paint error '+band);
    }
  }
});

for (const [id, road] of Object.entries(roads)) {
  test(id + ' material buffer matches wheel samples at joins and mixed margins', () => {
    const {tiles,field}=road.data;
    const g=groundPages(road.data), hit={};
    let mixed=0, hard=0;
    function check(x,z) {
      const expected=fieldAt(g,x,z), tag=road.cover(x,z,hit);
      if (Math.min(tag,2)!==expected.label || Math.abs(hit.gravelFraction-expected.loose)>1e-6) {
        assert.fail(`material disagreement at (${x},${z})`);
      }
      if (expected.loose>0 && expected.loose<1) mixed++;
      else hard++;
    }
    for (let p=0; p<tiles.length/2; p++) {
      const x=16*tiles[2*p], z=16*tiles[2*p+1];
      for (const d of [-.01,0,.01,15.99,16,16.01]) {
        check(x+d,z+.137); check(x+10.127,z+d);
      }
      for (let row=1; row<33; row++) for (let i=1; i<33; i++) {
        if ((field[p*1156+row*34+i]&15)===10) check(x+i*.5-.17,z+row*.5-.26);
      }
    }
    assert.ok(hard>10000 && mixed>10,'probe both hard and mixed edges');
  });
}

// The verge now has a world-space field. Measure both directions,
// including boundaries across the one-cell overlap of adjacent pages.
test('paint and gravel masks have a resolved edge across half-metre cells (Spa)', () => {
  const { field } = roads.spa.data;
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
  test(id + ': white lines follow the driven edges and leave the shared pavement open', () => {
    const road = roads[id], g = groundPages(road.data), f = new Float32Array(g.buffer);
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

test('Bus Stop: a straight right kerb opposite the flare, then two straight edges across the lap seam', () => {
  const road = roads.spa, n = road.edges.length / 2;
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

test('Raidillon and Bus Stop: all seven tapered sweeps have continuous widths and cross page seams', () => {
  const { data } = roads.spa;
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

test('bridge parapets, shaded verges and side roads do not widen the driven surface', () => {
  const windows = {
    nordschleife: [[1870,1958,7.45,7.79],[4385,4410,7.75,7.81]],
    nurburgring24h: [[6132,6220,7.45,7.79],[8647,8672,7.75,7.81]],
    sarthe: [[11049,11120,14.84,14.94]],
  };
  for (const [id,ranges] of Object.entries(windows)) {
    const {edges,xyz,columns} = roads[id];
    for (const [a,b,min,max] of ranges) for (let i=a; i<=b; i++) {
      const j=3*(i*columns+4), k=j+36;
      const width=Math.hypot(xyz[k]-xyz[j],xyz[k+2]-xyz[j+2]);
      assert.ok(width>=min && width<=max, id+' width at '+i+' is '+width);
      assert.ok(Math.abs(width-edges[2*i]-edges[2*i+1]) < .004, id+' mismatched physical width at '+i);
    }
  }
});

test('pit stripes continue across tapers, joins and page boundaries', () => {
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
    const road = roads[id], g=groundPages(road.data), f=new Float32Array(g.buffer);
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

test('both ends of the broken GP release line meet the race stripe',() => {
  const road = roads.nurburgring24h, m = road.data.marks;
  for (const i of [410,480]) {
    const j=3*(i*road.columns+4);
    let gap=Infinity;
    for (let k=0;k<m.length;k+=12) if (m[k+7]>0) {
      for (const end of [k,k+2]) gap=Math.min(gap,Math.hypot(m[end]-road.xyz[j],m[end+1]-road.xyz[j+2]));
    }
    assert.ok(gap<.002,'GP release at '+i+' is '+gap+' m from the driven boundary');
  }
});

test('flush red and white kerb blocks have firm ground across their width', () => {
  for (const id of ['nurburgring24h','spa']) {
    const road = roads[id], m=road.data.marks, o={};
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
