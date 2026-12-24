import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CIRCUITS } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { buildMeshes } from '../src/world/track/roadmesh.js';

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

for (const def of CIRCUITS.filter(c => c.env.heightfield)) {
  test(def.id + ' road detail switches leave the same closed joins', async () => {
    await prepareCircuit(def);
    const t = getTrack(def.id), mesh = buildMeshes(t), ids = weld(mesh);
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
