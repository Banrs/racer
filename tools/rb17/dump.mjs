#!/usr/bin/env node
// Writes the RB17's model as raw buffers, for checks outside of node.
//
//   node tools/rb17/dump.mjs [--out tools/rb17/out/dump]
//
// One object per body section plus the four placed wheels. Positions and normals are written in the car frame
// [s, w, h] (s aft from the wheelbase midpoint, w right, h up), which is also the vehicle space of the calibrated
// photo cameras (X aft, Y right, Z up).
import { mkdirSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { joined, readRB17, readSections } from './model.mjs';

const at = process.argv.indexOf('--out'), out = resolve(at > 0 ? process.argv[at + 1] : join(import.meta.dirname, 'out', 'dump'));

// MODEL [x = w, y = h, z = s] -> car frame [s, w, h], with an optional rigid placement applied first.
function toCar(src, place) {
  const n = src.length / 3, out = new Float32Array(src.length);
  for (let i = 0; i < n; i++) {
    let x = src[i * 3], y = src[i * 3 + 1], z = src[i * 3 + 2];
    if (place) {
      if (place.turn) { x = -x; z = -z; }
      x += place.offset[0]; y += place.offset[1]; z += place.offset[2];
    }
    out[i * 3] = z; out[i * 3 + 1] = x; out[i * 3 + 2] = y;
  }
  return out;
}

mkdirSync(out, { recursive: true });

const chunks = [], objects = [];
let offset = 0;
function push(name, kind, mesh, place = null) {
  const vertices = mesh.zones.length;
  const rec = { name, kind, vertices, triangles: mesh.indices.length / 3, ...(place ? { place } : {}) };
  const add = (key, typed) => {
    const bytes = Buffer.from(typed.buffer, typed.byteOffset, typed.byteLength);
    const pad = (4 - (bytes.length % 4)) % 4;
    rec[key] = offset;
    chunks.push(bytes);
    if (pad) chunks.push(Buffer.alloc(pad));
    offset += bytes.length + pad;
  };
  add('positions', toCar(mesh.positions, place));
  add('normals', toCar(mesh.normals, place ? { turn: place.turn, offset: [0, 0, 0] } : null));
  add('indices', mesh.indices);
  add('ao', mesh.ao);
  add('zones', mesh.zones);
  add('parts', mesh.parts);
  objects.push(rec);
}

const car = readRB17(), { dims } = car;
for (const [name, groups] of Object.entries(readSections())) push(name, 'body', joined(groups));
push('lamp_covers', 'optics', car.lampCovers);
push('canopy_glazing', 'glazing', car.glazing);
for (const [axle, wheel, track, height, s] of [['F', car.wheel, dims.trackF, dims.wheelRadius, -dims.wheelbase / 2], ['R', car.wheelRear, dims.trackR, dims.wheelRadiusR, dims.wheelbase / 2]]) {
  for (const side of [1, -1]) push(`wheel_${axle}${side > 0 ? 'R' : 'L'}`, 'wheel', wheel, { turn: side < 0, offset: [side * track / 2, height, s] });
}

const rearWingRig = car.articulations.filter((a) => a.channel === 'rearWing' || a.channel === 'airBrake');
writeFileSync(join(out, 'mesh.bin'), Buffer.concat(chunks));
writeFileSync(join(out, 'mesh.json'), JSON.stringify({ frame: 'car [s, w, h]', wheelbase: dims.wheelbase, rearWingRig, objects }, null, 1));
const total = objects.reduce((sum, o) => sum + o.triangles, 0);
console.log(`${objects.length} objects, ${total.toLocaleString('en')} triangles -> ${out}`);
for (const o of objects) console.log(`  ${o.name.padEnd(11)} ${String(o.triangles).padStart(7)} tris  ${String(o.vertices).padStart(7)} verts`);
