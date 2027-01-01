import { test } from 'node:test';
import assert from 'node:assert/strict';
import { SM } from '../src/render/static.js';
import { CIRCUITS } from '../src/world/circuits/index.js';
import { BARRIER } from '../src/world/track/track.js';
import { Car } from '../src/sim/vehicle.js';
import { makeCarParams, classParams, SIM_HZ } from '../src/sim/params.js';
import { buildBarriers } from '../src/world/trackside/trackside.js';
import { course } from './helpers.mjs';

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

// Check the actual lower edges of the solid faces. A chord can pass
// above a dip between posts even if both its ends intersect the surface.
function checkFootings(road,mb,indices) {
  const v=mb.f32, out={};
  let front=0, rear=0;
  for (let i=0;i<indices.length;i+=3) {
    const m=mb.u8[indices[i]*32+31];
    if (m!==SM.BARRIER && m!==SM.PIT && m!==SM.BELT) continue;
    const back=m===SM.BELT ? 1.2 : 2.55;
    const bottom=[];
    for (let j=i;j<i+3;j++) {
      const k=indices[j]*8;
      if (v[k+6]<0 || v[k+6]>back) bottom.push(k);
    }
    if (bottom.length!==2) continue;
    const [a,b]=bottom;
    if (v[a+5]===v[b+5]) continue; // end cap
    if (v[a+6]<0) front++; else rear++;
    for (let j=0;j<=12;j++) {
      const mix=k=>v[a+k]+(v[b+k]-v[a+k])*j/12;
      const ground=road.sample(mix(0),mix(2),out).y;
      if (mix(1)>ground) assert.fail('daylight under barrier at '+mix(0)+', '+mix(2));
    }
  }
  assert.equal(front,rear);
  return front;
}

for (const def of CIRCUITS) {
  test(def.id+' barriers: what is seen is what is hit, gates are open, and the footings reach the ground', async () => {
    const track=await course(def.id), road=track.surveyRoad;
    if (!road) {
      for (const side of [0,1]) assert.ok(track.barLink[side].every(b=>b===1));
      return;
    }
    for (const side of [0,1]) for (const i of gates[def.id][side]) {
      assert.equal(track.barType[side][i], BARRIER.NONE);
      const [x,,z]=track.toWorld(i*track.ds,track.wall[side][i]*(side?-1:1));
      const near=road.nearWalls(x,z) || [];
      assert.ok(!near.some(line=>inside([x,0,z],0,line)), 'open gate at '+i);
    }
    const seen=new Set(), walls=road.data.walls;
    let total=0, footings=0;
    // Test triangle positions in metres, independently of mesh UVs,
    // phase of the posts and the lap coordinate nearest the corner.
    buildBarriers(track,{add(mb, shadow, label, lod) {
      if (label==='boards') return;
      if (label==='barrier' && lod) {
        const faces=checkFootings(road,mb,mb.idx.subarray(0,mb.icount));
        assert.equal(faces,checkFootings(road,mb,lod.distant),'at reduced detail');
        footings+=faces;
      }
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
          // Look at every line: a short segment's face also lies within
          // the reach of its neighbour.
          if (label==='barrier' && !seen.has(seg)) {
            const x=seg.x, z=seg.z, u=x+seg.dx, w=z+seg.dz;
            if (Math.min(at(v,a,x,z),at(v,b,x,z),at(v,c,x,z)) < .03**2 &&
                Math.min(at(v,a,u,w),at(v,b,u,w),at(v,c,u,w)) < .03**2) seen.add(seg);
          }
        }
        if (!ok) assert.fail(label+' crosses a gap at '+v[a]+', '+v[a+2]);
      }
    }});
    assert.ok(footings>50,'missing footings');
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

// Test the packed values that feed the renderer, including the joints
// between different types of wall. Steep, constant grades are legitimate.
for (const def of CIRCUITS.filter(c=>gates[c.id])) {
  test(def.id+' barrier grades follow the verge and meet at shared ends', async () => {
    const track=await course(def.id), road=track.surveyRoad, surface={}, ends=new Map();
    const { walls:v,wallBase:y }=road.data;
    assert.equal(y.length*2,v.length);
    let checked=0, grandstand=0;
    for (const {first,size,side} of road.runs) {
      let last;
      for (let i=first;i<first+size;i++) {
        const x=v[2*i], z=v[2*i+1];
        if (i===first || i===first+size-1) {
          const key=x+','+z;
          if (ends.has(key)) assert.equal(y[i],ends.get(key),'split wall at '+key);
          ends.set(key,y[i]);
        }
        if (def.id==='spa' && side===1) {
          const {s,d}=track.locate(x,z,-1,{});
          if (s>6952 && s<6981 && d< -9 && d> -14) {
            // The belt at Bus Stop and its continuation stand on the
            // racing apron. The parallel pit lane is over a metre higher.
            const f=track.frame(s,{});
            assert.ok(Math.abs(y[i]-track.toWorld(s,f.edgeShift-f.hw)[1])<.08,'pit wall at '+s);
            checked++;
          }
        }
        if (def.id==='spa' && !side) {
          const {s,d}=track.locate(x,z,-1,{});
          if (s>615 && s<750 && d>25 && d<36) {
            // Road-facing ground readings below the downhill stand.
            // A smooth wall on the elevated bank also fails this check.
            const expected=412.9-.061*(s-615);
            assert.ok(Math.abs(y[i]+road.datum-expected)<.35,'grandstand bank at '+s);
            grandstand++;
          }
        }
        if (def.id==='nurburgring24h' && !side) {
          const {s,d}=track.locate(x,z,-1,{});
          if (s>25118 && s<25138 && d>29 && d<31) {
            // Upper gravel bed over the service passage, above the game datum.
            assert.ok(Math.abs(y[i]-341.52)<.14,'retaining wall at '+s);
            checked++;
          }
        }
        if (i===first) continue;
        const dx=x-v[2*i-2], dz=z-v[2*i-1], ds=Math.hypot(dx,dz), dy=y[i]-y[i-1];
        const grade=dy/ds;
        if (last!==undefined) assert.ok(Math.abs(grade-last)<.021,'abrupt grade at '+(i-1));
        last=grade;
        const n=Math.ceil(ds/.25);
        for (let j=0;j<=n;j++) {
          const u=j/n;
          const ground=road.sample(x-dx*u,z-dz*u,surface).y;
          assert.ok(Math.abs(y[i]-dy*u-ground)<.12,'unsupported or buried wall at '+i);
        }
      }
    }
    if (def.id==='spa' || def.id==='nurburgring24h') assert.ok(checked>=8);
    if (def.id==='spa') assert.ok(grandstand>50);
  });
}

test('a rail seam does not present a head-on face to a passing car', async () => {
  // Surveyed gaps of 0.23 m and 0.98 m at Spa and a 0.39 m seam at Le Mans.
  // Straddle the seam with the front corner 1 cm past it and 4 cm into
  // the rail, moving parallel to it. Check the back of each barrier too.
  for (const [id, runs] of [['spa', [5510, 5766]], ['sarthe', [5480]]]) {
    const track = await course(id), road = track.surveyRoad;
    const car = new Car(track, makeCarParams(classParams('lmh')), 0, []);
    const [hx,,hz] = car.p.halfExtents;
    for (const i of runs) {
      const x = road.data.walls[2*i], z = road.data.walls[2*i+1];
      const seg = road.nearWalls(x,z).find(s => s.run === i && s.x === x && s.z === z);
      const l = Math.hypot(seg.dx,seg.dz), fx = seg.dx/l, fz = seg.dz/l;
      for (const sign of [-1,1]) {
        car.reset(0,0);
        car.fwd.set([fx,0,fz]); car.right.set([-fz,0,fx]); car.up.set([0,1,0]);
        car.vel.set([60*fx,0,60*fz]);
        const d = sign*(hx-0.04), s = 0.01-hz-car.p.cgLocal[2];
        car.pos.set([x-d*fz+s*fx,road.data.wallBase[i]+car.p.cgHeight,z+d*fx+s*fz]);
        assert.ok(car.collideWalls(1/SIM_HZ));
        assert.ok(car.vel[0]*fx + car.vel[2]*fz > 59, id+' '+i);
      }
    }
  }
});

// The speed kept 8 steps after a hit on a straight stretch of barrier, one car every 23 m along both sides.
function glance(track, deg, speed) {
  const car = new Car(track, makeCarParams(classParams('lmh')), 0, []), a = deg*Math.PI/180, n = track.n, kept = [];
  for (let s=5; s<track.length; s+=23) for (const side of [0,1]) {
    const sg = side ? -1 : 1, i = track.nearestIndex(s), wall = track.wall[side];
    let straight = wall[i]>4;
    for (let k=-12; k<=60 && straight; k++) {
      const j = (i+k+n)%n;
      straight = track.barLink[side][j]===1 && Math.abs(wall[j]-wall[i])<.6 && Math.abs(track.curv[j])<.002;
    }
    if (!straight) continue;
    car.reset(s, sg*(wall[i]-1.9-car.p.halfExtents[2]*Math.sin(a)), speed, sg*a);
    let after = 0, before = 0;
    for (let k=0; k<2*SIM_HZ && after<8; k++) {
      if (!after) before = Math.hypot(car.vel[0],car.vel[2]);
      car.step(1/SIM_HZ);
      if (car.collideWalls(1/SIM_HZ) || after) after++;
    }
    if (after) kept.push({ s, side, k:Math.hypot(car.vel[0],car.vel[2])/before });
  }
  return kept.sort((x,y)=>x.k-y.k);
}

test('a glancing hit keeps its speed wherever along a barrier it lands: no snag on the joints',async()=>{
  for (const id of ['spa','sarthe']) {
    const track=await course(id);
    for (const [deg,speed] of [[5,60],[15,50],[25,40]]) {
      const hits=glance(track,deg,speed), median=hits[hits.length>>1].k;
      assert.ok(hits.length>100,id+' hits '+hits.length);
      const snagged=hits.filter(h=>h.k<.8*median).map(h=>`s ${h.s} side ${h.side} kept ${h.k.toFixed(2)}`);
      assert.deepEqual(snagged,[],`${id} at ${deg} degrees (median ${median.toFixed(2)})`);
    }
  }
});
