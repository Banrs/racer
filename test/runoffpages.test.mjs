import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CIRCUITS } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { MAX_TEXTURE_2D } from '../src/gpu/device.js';
import { roadTextureSizes } from '../src/world/track/roadmesh.js';
import { groundPages } from '../src/world/track/ground.js';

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
    await prepareCircuit(def);
    const t = getTrack(def.id), sizes = roadTextureSizes(t), T = def.env.terrain;
    const all = { ...sizes, terrainFar: [T.farRes, T.farRes], terrainNear: [T.nearRes, T.nearRes], forest: [T.forestRes || 1024, T.forestRes || 1024] };
    for (const [k, wh] of Object.entries(all)) {
      if (!wh) continue;
      assert.ok(wh[0] > 0 && wh[1] > 0 && wh[0] <= MAX_TEXTURE_2D && wh[1] <= MAX_TEXTURE_2D, `${def.id} ${k}: ${wh[0]} x ${wh[1]}`);
    }
    if (t.surveyRoad) verifyPages(t.surveyRoad.data);
  });
}
