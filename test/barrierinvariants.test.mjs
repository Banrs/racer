import { test } from 'node:test';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack, SURF } from '../src/world/track/track.js';

for (const id of ['spa','sarthe','nordschleife','nurburgring24h']) {
  test(id+' keeps every rail outside both paint and physical kerbs', async () => {
    await prepareCircuit(circuitById(id));
    const track=getTrack(id), road=track.surveyRoad, v=road.data.walls;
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
