import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CIRCUITS } from '../src/world/circuits/index.js';
import { SurveyRoad, prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { groundPages } from '../src/world/track/ground.js';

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

for (const def of CIRCUITS.filter(c=>c.env.heightfield)) {
  test(def.id + ' material buffer matches wheel samples at joins and mixed margins', async () => {
    await prepareCircuit(def);
    const road=getTrack(def.id).surveyRoad, {tiles,field}=road.data;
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
