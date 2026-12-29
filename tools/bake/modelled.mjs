// A car modelled for the game (the RB17), whose finished meshes lie in tools/cars/ in the code of the baked assets (meshcode.mjs).
// The head of the file holds `model`, tables that go with the meshes and are too long for the car's definition, and `groups`: of every
// mesh its description, its `name`, such as body/bonnet, and the `mesh` of the car model it is part of (body, glazing, wheel, …).
// tools/rb17/glb.mjs takes the groups to Blender and back.
import { inflateRawSync } from 'node:zlib';
import { readMesh } from '../../src/core/mesh.js';
import { packed, writeMesh } from './meshcode.mjs';

const GRID = { base: [0, 0, 0], step: Array(3).fill(2 ** -16), octants: 1023, fold: true };     // 1/64 mm

function writeGroups({ model, groups }) {
  const streams = [], heads = groups.map(({ name, mesh, ...geometry }) => {
    const written = writeMesh(geometry, GRID);
    streams.push(...written.streams);
    return { name, mesh, ...written.head };
  });
  return packed({ model, groups: heads }, streams);
}

function readGroups(raw) {
  const data = new Uint8Array(inflateRawSync(raw));
  let at = 4 + new DataView(data.buffer).getUint32(0, true);
  const { model, groups } = JSON.parse(new TextDecoder().decode(data.subarray(4, at))), take = (n) => data.subarray(at, at += n);
  return { model, groups: groups.map(({ name, mesh, ...head }) => {
    const { ao = new Float32Array(head.vertices).fill(1), parts = new Uint8Array(head.vertices), ...geometry } = readMesh(head, take);
    return { name, mesh, ...geometry, ao, parts };
  }) };
}

// Groups as one mesh. `first` gets the number of the first vertex of each.
function joined(groups, first = {}) {
  const all = (key, list = groups.map((g) => g[key])) => {
    const out = new list[0].constructor(list.reduce((n, own) => n + own.length, 0));
    list.reduce((at, own) => { out.set(own, at); return at + own.length; }, 0);
    return out;
  };
  let n = 0;
  const indices = groups.map((g) => { const at = first[g.name] = n; n += g.zones.length; return g.indices.map((v) => v + at); });
  return { ...Object.fromEntries(['positions', 'normals', 'zones', 'ao', 'parts'].map((key) => [key, all(key)])), indices: all('indices', indices) };
}

// The model of a definition (src/world/cars/redbull_rb17.js) and its file. The driver's pedals and belts are groups of their own:
// the model's driverRig names their vertices.
function readModelled(definition, raw) {
  const { model, groups } = readGroups(raw), first = {}, meshes = {};
  for (const mesh of new Set(groups.map((g) => g.mesh))) meshes[mesh] = joined(groups.filter((g) => g.mesh === mesh), first);
  const range = (name) => ({ first: first[name], count: groups.find((g) => g.name === name).zones.length });
  const [brake, throttle] = definition.driverRig.pedals;
  const driverRig = { pedals: [{ ...brake, ...range('cockpit/brake') }, { ...throttle, ...range('cockpit/throttle') }], belt: range('cockpit/belts') };
  return { ...definition, ...model, ...meshes, driverRig };
}

export { joined, readGroups, readModelled, writeGroups };
