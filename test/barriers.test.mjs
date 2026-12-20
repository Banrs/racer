import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CIRCUITS } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack, BARRIER } from '../src/world/track/track.js';
import { buildBarriers, barrierLinks } from '../src/world/trackside/trackside.js';

// Independently marked accesses in the current orthophotos, per side.
const gates={
  spa:[[485,2607,5298],[4047,4445,5309]],
  sarthe:[[7707,7732],[1217,7749,12417]],
  nordschleife:[[5801,20506],[2041]],
  nurburgring24h:[[1409,2824,3205,10062],[2996,3237,6302]],
};
const at = (v,i,x,z) => (v[i]-x)**2+(v[i+2]-z)**2;
function inside(v,i,{x,z,dx,dz,kind}) {
  const t = Math.max(0,Math.min(1,((v[i]-x)*dx+(v[i+2]-z)*dz)/(dx*dx+dz*dz)));
  const pad = kind===BARRIER.TIRES ? .925 : kind===BARRIER.ARMCO ? .32 : .63;
  return at(v,i,x+t*dx,z+t*dz)<=pad*pad;
}

for (const def of CIRCUITS) {
  test(def.id+' matches the visible barriers and collision segments with no cross-gate connectors', async () => {
    await prepareCircuit(def);
    const track=getTrack(def.id), road=track.surveyRoad;
    if (!road) {
      for (const side of [0,1]) assert.ok(barrierLinks(track,side).every(b=>b===1));
      return;
    }
    for (const side of [0,1]) for (const i of gates[def.id][side]) {
      assert.equal(track.barType[side][i], BARRIER.NONE);
      const [x,,z]=track.toWorld(i*track.ds,track.wall[side][i]*(side?-1:1));
      const near=road.nearWalls(x,z) || [];
      assert.ok(!near.some(line=>inside([x,0,z],0,line)), 'open gate at '+i);
    }
    const seen=new Set(), walls=road.data.walls;
    let total=0;
    // Test triangle positions in metres, independently of mesh UVs,
    // phase of the posts and the lap coordinate nearest the corner.
    buildBarriers(track,{add(mb, shadow, label) {
      if (label==='boards') return;
      const v=mb.f32, idx=mb.idx;
      for (let k=0; k<mb.icount; k+=3) {
        const a=idx[k]*8, b=idx[k+1]*8, c=idx[k+2]*8;
        const lines=road.nearWalls(v[a],v[a+2]);
        let ok=false;
        for (const seg of lines || []) {
          if (!inside(v,a,seg) || !inside(v,b,seg) || !inside(v,c,seg)) continue;
          ok=true;
          // Each run must also have a rendered front face connecting
          // the same two endpoints (the Armco lip is recessed 22 mm).
          if (label==='barrier' && !seen.has(seg)) {
            const x=seg.x, z=seg.z, u=x+seg.dx, w=z+seg.dz;
            if (Math.min(at(v,a,x,z),at(v,b,x,z),at(v,c,x,z)) < .03**2 &&
                Math.min(at(v,a,u,w),at(v,b,u,w),at(v,c,u,w)) < .03**2) seen.add(seg);
          }
          if (seen.has(seg)) break;
        }
        if (!ok) assert.fail(label+' crosses a gap at '+v[a]+', '+v[a+2]);
      }
    }});
    for (const {first,size,building} of road.runs) {
      for (let i=first; i<first+size-1; i++) {
        const k=i*2, x=walls[k], z=walls[k+1];
        const segment=road.nearWalls(x,z)?.find(s=>s.x===x && s.z===z &&
          x+s.dx===walls[k+2] && z+s.dz===walls[k+3]);
        assert.ok(segment,'missing collision at '+i);
        if (building) continue; // the garage mesh supplies this face
        if (!seen.has(segment)) assert.fail('invisible wall at '+x+', '+z);
        total++;
      }
    }
    assert.equal(total,seen.size);
    assert.ok(total>track.n/2);
  });
}
