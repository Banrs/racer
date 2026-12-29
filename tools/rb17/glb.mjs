#!/usr/bin/env node
// Takes the RB17's model to Blender, or any other tool that reads glTF, and back.
//
//   node tools/rb17/glb.mjs export rb17.glb        writes tools/cars/redbull_rb17.bin as a glTF file
//   node tools/rb17/glb.mjs import rb17.glb        writes it back; then npm run build
//
// Every group of the model is an object under its own name, such as body/bonnet. What of it moves on the car is an object of its own:
// "body/clam part 18" (PART in src/world/cars/redbull_rb17.js). The material of a triangle is named after its ZONE (src/world/carslot.js), and the
// attribute _AO holds how much of the light around reaches a corner. Export from Blender with +Y up, normals and attributes. All objects must
// be there; new ones join a group by its name.
import fs from 'node:fs';
import { Matrix4, Quaternion, Vector3 } from 'three';
import { ZONE } from '../../src/world/carslot.js';
import { readGroups, writeGroups } from '../bake/modelled.mjs';
import { FILE } from './model.mjs';

const ZONES = Object.fromEntries(Object.entries(ZONE).map(([name, zone]) => [zone, name]));
const [GLB, JSON_CHUNK, BIN_CHUNK, FLOAT, ARRAYS] = [0x46546c67, 0x4e4f534a, 0x004e4942, 5126, { 5121: Uint8Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array }];
// A colour for each material, to tell them apart in the tool: the game has its own.
const LOOKS = { PAINT: [.72, .76, .80], GLASS: [.05, .07, .10], METAL: [.35, .35, .37], ALLOY: [.5, .5, .52], MACHINED: [.6, .6, .62], HEADLIGHT: [1, 1, 1], DRL: [1, 1, 1], TAILLIGHT: [.8, 0, 0], RAINLIGHT: [.8, 0, 0], TOWSTRAP: [.6, 0, 0], SUEDE: [.2, .23, .3] };

function toGlb(groups) {
  const gltf = { asset: { version: '2.0' }, scene: 0, scenes: [{ nodes: [] }], nodes: [], meshes: [], materials: [], accessors: [], bufferViews: [], buffers: [{ byteLength: 0 }] }, chunks = [];
  const accessor = (array, type, more = {}) => {
    gltf.bufferViews.push({ buffer: 0, byteOffset: gltf.buffers[0].byteLength, byteLength: array.byteLength });
    chunks.push(Buffer.from(array.buffer, array.byteOffset, array.byteLength));
    gltf.buffers[0].byteLength += array.byteLength;
    const size = type === 'VEC3' ? 3 : 1;
    return gltf.accessors.push({ bufferView: gltf.bufferViews.length - 1, componentType: array instanceof Uint32Array ? 5125 : FLOAT, count: array.length / size, type, ...more }) - 1;
  };
  const material = (zone) => {
    const name = ZONES[zone], at = gltf.materials.findIndex((m) => m.name === name);
    return at >= 0 ? at : gltf.materials.push({ name, pbrMetallicRoughness: { baseColorFactor: [...LOOKS[name] ?? [.04, .04, .045], 1], metallicFactor: 0, roughnessFactor: name === 'PAINT' || name === 'GLASS' ? .15 : .6 } }) - 1;
  };
  for (const g of groups) for (const part of new Set(g.parts)) {
    const primitives = [];
    // (the first corner of a triangle says what it is made of)
    for (const zone of new Set(g.zones)) {
      const ids = new Map(), indices = [];
      for (let t = 0; t < g.indices.length; t += 3) {
        if (g.zones[g.indices[t]] !== zone || g.parts[g.indices[t]] !== part) continue;
        for (const v of g.indices.subarray(t, t + 3)) { if (!ids.has(v)) ids.set(v, ids.size); indices.push(ids.get(v)); }
      }
      if (!indices.length) continue;
      const take = (from, n) => Float32Array.from([...ids.keys()].flatMap((v) => [...from.subarray(v * n, v * n + n)])), positions = take(g.positions, 3);
      const box = (f) => [0, 1, 2].map((k) => positions.reduce((m, x, i) => (i % 3 === k ? f(m, x) : m), positions[k]));
      primitives.push({ material: material(zone), indices: accessor(Uint32Array.from(indices), 'SCALAR'),
        attributes: { POSITION: accessor(positions, 'VEC3', { min: box(Math.min), max: box(Math.max) }), NORMAL: accessor(take(g.normals, 3), 'VEC3'), _AO: accessor(take(g.ao, 1), 'SCALAR') } });
    }
    const name = part ? `${g.name} part ${part}` : g.name;
    gltf.scenes[0].nodes.push(gltf.nodes.push({ name, mesh: gltf.meshes.push({ name, primitives }) - 1 }) - 1);
  }
  const text = Buffer.from(JSON.stringify(gltf)), head = Buffer.concat([text, Buffer.alloc(-text.length & 3, ' ')]), bin = Buffer.concat(chunks);
  return Buffer.concat([Uint32Array.of(GLB, 2, 28 + head.length + bin.length, head.length, JSON_CHUNK), head, Uint32Array.of(bin.length, BIN_CHUNK), bin].map((x) => (Buffer.isBuffer(x) ? x : Buffer.from(x.buffer))));
}

// The groups of a glTF file. `meshes` says which mesh of the car each belongs to.
function fromGlb(raw, meshes) {
  const text = raw.readUInt32LE(12), gltf = JSON.parse(raw.toString('utf8', 20, 20 + text)), bin = raw.subarray(28 + text), found = new Map();
  const array = (at) => {
    const { bufferView, byteOffset = 0, componentType, count, type } = gltf.accessors[at], view = gltf.bufferViews[bufferView], from = (view.byteOffset ?? 0) + byteOffset, n = type === 'VEC3' ? 3 : 1;
    if (view.byteStride && view.byteStride !== n * ARRAYS[componentType].BYTES_PER_ELEMENT) throw new Error('interleaved attributes are not read');
    return new ARRAYS[componentType](Uint8Array.from(bin.subarray(from, from + count * n * ARRAYS[componentType].BYTES_PER_ELEMENT)).buffer);
  };
  const place = (node, above) => {
    const own = node.matrix ? new Matrix4().fromArray(node.matrix) : new Matrix4().compose(new Vector3(...node.translation ?? [0, 0, 0]), new Quaternion(...node.rotation ?? [0, 0, 0, 1]), new Vector3(...node.scale ?? [1, 1, 1]));
    const at = above.clone().multiply(own);
    for (const child of node.children ?? []) place(gltf.nodes[child], at);
    if (node.mesh === undefined) return;
    const [, name, part = 0] = /^(.+?)(?: part (\d+))?$/.exec(node.name);
    if (!meshes[name]) throw new Error(`${node.name}: the model has no group of that name`);
    if (!found.has(name)) found.set(name, { ids: new Map(), positions: [], normals: [], zones: [], ao: [], parts: [], indices: [] });
    const g = found.get(name), turn = at.clone().invert().transpose();
    for (const { attributes: a, indices, material } of gltf.meshes[node.mesh].primitives) {
      const zone = ZONE[gltf.materials[material]?.name], P = array(a.POSITION), N = array(a.NORMAL), ao = a._AO === undefined ? null : array(a._AO);
      if (zone === undefined) throw new Error(`${node.name}: a material is named after no ZONE`);
      const corners = Array.from({ length: P.length / 3 }, (_, i) => [...new Vector3().fromArray(P, i * 3).applyMatrix4(at),
        ...new Vector3().fromArray(N, i * 3).transformDirection(turn).toArray().map((x) => +x.toFixed(4)), ao ? +ao[i].toFixed(3) : 1]);
      const all = array(indices);
      for (let t = 0; t < all.length; t += 3) {
        const ids = all.subarray(t, t + 3), right = corners[ids[0]][0] + corners[ids[1]][0] + corners[ids[2]][0] > 0;
        // (the two sides of the car share no corner on the centre line, where x is 0 on the right and -0 on the left: see meshcode.mjs)
        const own = [...ids].map((i) => {
          const [x, y, z, nx, ny, nz, shade] = corners[i], key = [x, y, z, nx, ny, nz, shade, zone, part, right].join();
          if (!g.ids.has(key)) {
            g.ids.set(key, g.zones.length);
            g.positions.push(x || (right ? 0 : -0), y, z); g.normals.push(nx, ny, nz); g.zones.push(zone); g.ao.push(shade); g.parts.push(+part);
          }
          return g.ids.get(key);
        });
        if (new Set(own).size === 3) g.indices.push(...own);
      }
    }
  };
  for (const root of gltf.scenes[gltf.scene ?? 0].nodes) place(gltf.nodes[root], new Matrix4());
  return Object.entries(meshes).map(([name, mesh]) => {
    const g = found.get(name);
    if (!g) throw new Error(`${name} is missing`);
    return { name, mesh, positions: Float32Array.from(g.positions), normals: Float32Array.from(g.normals), zones: Uint8Array.from(g.zones), ao: Float32Array.from(g.ao), parts: Uint8Array.from(g.parts), indices: Uint32Array.from(g.indices) };
  });
}

const [way, name] = process.argv.slice(2), { model, groups } = readGroups(fs.readFileSync(FILE));
if (!name || !['export', 'import'].includes(way)) { console.error('usage: node tools/rb17/glb.mjs export|import FILE.glb'); process.exit(1); }
if (way === 'export') fs.writeFileSync(name, toGlb(groups));
else fs.writeFileSync(FILE, writeGroups({ model, groups: fromGlb(fs.readFileSync(name), Object.fromEntries(groups.map((g) => [g.name, g.mesh]))) }));
