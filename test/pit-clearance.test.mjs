import { test } from 'node:test';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { configureTerrain } from '../src/world/terrain/terraingen.js';
import { buildTrackside } from '../src/world/trackside/trackside.js';

// Clip the actual scenery triangles. A big wall can block the entire
// lane without a single one of its vertices being inside the lane.
function clips(f,a,b,c,box,width) {
  const {x,y,z,tx,tz,grade,half} = box;
  const transform = i => {
    const X=f[i]-x, Z=f[i+2]-z, u=X*tx+Z*tz;
    return [u,X*tz-Z*tx,f[i+1]-y-u*grade];
  };
  let poly=[transform(a),transform(b),transform(c)];
  for (const [j,sign,max] of [[1,1,width],[1,-1,width],[0,1,half],[0,-1,half],[2,-1,-.08],[2,1,2.2]]) {
    const next=[];
    let p=poly[poly.length-1], h=sign*p[j]-max;
    for (const v of poly) {
      const d=sign*v[j]-max;
      if ((h>0)!==(d>0)) {
        const t=h/(h-d);
        next.push(p.map((coord,k)=>coord+(v[k]-coord)*t));
      }
      if (d<=0) next.push(v);
      p=v; h=d;
    }
    if (!next.length) return false;
    poly=next;
  }
  return true;
}

function clearance(track) {
  const road=track.surveyRoad, data=road.data;
  const slots=new Map(), hits=new Map();
  for (const [key,n] of Object.entries(data.pits)) {
    const lane=data[key], o={};
    for (let i=0;i<n-1;i++) {
      const j=5*i, x=lane[j],z=lane[j+1], u=lane[j+5]-x,v=lane[j+6]-z;
      const len=Math.hypot(u,v), base=road.sample(x,z,o).y;
      const end=road.sample(x+u,z+v,o).y;
      const box={key,i,x:x+.5*u,y:(base+end)*.5,z:z+.5*v,
        tx:u/len,tz:v/len,grade:(end-base)/len,half:len*.5+.02};
      const bin=Math.floor(box.x/8)+65536*Math.floor(box.z/8);
      if (!slots.has(bin)) slots.set(bin,[]);
      slots.get(bin).push(box);
    }
  }
  const fixtures = new Set(['timing','timing-crew','signal','endurance-boxes','pit-deck']);
  const visit = (mesh,shadow,label) => {
    // Check new fixtures across the fast lane, including clearance for
    // an off-centre car. Test all other scenery over the car envelope.
    const width=fixtures.has(label) ? 1.7 : 1.075;
    const pad=width+.175;
    const f=mesh.f32, idx=mesh.idx;
    for (let k=0;k<mesh.icount;k+=3) {
      const a=8*idx[k], b=8*idx[k+1], c=8*idx[k+2];
      const x0=Math.min(f[a],f[b],f[c])-pad, x1=Math.max(f[a],f[b],f[c])+pad;
      const z0=Math.min(f[a+2],f[b+2],f[c+2])-pad, z1=Math.max(f[a+2],f[b+2],f[c+2])+pad;
      for (let ix=Math.floor(x0/8);ix<=x1/8;ix++) for (let iz=Math.floor(z0/8);iz<=z1/8;iz++) {
        const boxes=slots.get(ix+65536*iz);
        if (!boxes) continue;
        for (const box of boxes) {
          if (box.x<x0||box.x>x1||box.z<z0||box.z>z1) continue;
          if (!clips(f,a,b,c,box,width)) continue;
          const tag=box.key+' '+label;
          if (!hits.has(tag)) hits.set(tag,new Set());
          hits.get(tag).add(box.i);
        }
      }
    }
  };
  buildTrackside(track,{height:()=>0},{add:visit});
  return Array.from(hits,([key,stations])=>key+' at '+Math.min(...stations)+'..'+Math.max(...stations));
}

for (const id of ['spa','nordschleife','nurburgring24h','sarthe']) {
  test(id+' pit lanes clear the rendered scenery at driver height',async()=>{
    const def=circuitById(id);
    await prepareCircuit(def);
    configureTerrain(def.env);
    assert.deepEqual(clearance(getTrack(id)),[]);
  });
}
