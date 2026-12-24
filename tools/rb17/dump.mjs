#!/usr/bin/env node
// Dumps the procedural RB17 as raw buffers for external QA rendering.
//
//   node tools/rb17/dump.mjs [--out tools/rb17/out/dump] [--sections forebody,greenhouse,...]
//
// One object per body section plus the four placed wheels. Positions and normals are written in the car frame
// [s, w, h] (s aft from the wheelbase midpoint, w right, h up), which is also the vehicle space of the calibrated
// photo cameras (X aft, Y right, Z up).
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const SECTIONS = ['body', 'forebody', 'greenhouse', 'wheels', 'suspension', 'cockpit', 'sidepod', 'rear'];

function args() {
  const a = process.argv.slice(2), out = { out: join(ROOT, 'tools', 'rb17', 'out', 'dump'), sections: null };
  for (let i = 0; i < a.length; i++) {
    if (a[i] === '--out') out.out = resolve(a[++i]);
    else if (a[i] === '--sections') out.sections = a[++i].split(',');
  }
  return out;
}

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

const { buildRB17Car } = await import(pathToFileURL(join(ROOT, 'src', 'world', 'cars', 'rb17.js')).href);
const { PKG } = await import(pathToFileURL(join(ROOT, 'src', 'world', 'cars', 'rb17', 'package.js')).href);
const opt = args();
mkdirSync(opt.out, { recursive: true });

const chunks = [], objects = [];
let offset = 0;
function push(name, kind, mesh, place = null) {
  if (!mesh.indices.length) return;
  const vertices = mesh.zones.length;
  const parts = mesh.parts ?? new Uint8Array(vertices);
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
  add('ao', mesh.ao ?? new Float32Array(vertices).fill(1));
  add('zones', mesh.zones);
  add('parts', parts);
  objects.push(rec);
}

const known = new Set((opt.sections ?? SECTIONS));
let wheels = null, rearWingRig;
for (const name of SECTIONS) {
  if (!known.has(name)) continue;
  let car;
  try { car = await buildRB17Car({ sections: [name] }); } catch (err) { console.error(`section ${name}: ${err.message}`); process.exit(1); }
  push(name, 'body', car.body);
  if (name === 'forebody' && car.lampCovers) push('lamp_covers', 'optics', car.lampCovers);
  if (name === 'greenhouse' && car.glazing) push('canopy_glazing', 'glazing', car.glazing);
  if (name === 'wheels') wheels = car;
  if (name === 'rear') rearWingRig = car.articulations.filter(a => a.channel === 'rearWing' || a.channel === 'airBrake');
}
if (wheels) {
  const place = (side, halfTrack, h, s) => ({ turn: side < 0, offset: [side * halfTrack, h, s] });
  push('wheel_FR', 'wheel', wheels.wheel, place(1, PKG.halfTrackF, PKG.tyreF.radius, PKG.sFront));
  push('wheel_FL', 'wheel', wheels.wheel, place(-1, PKG.halfTrackF, PKG.tyreF.radius, PKG.sFront));
  push('wheel_RR', 'wheel', wheels.wheelRear, place(1, PKG.halfTrackR, PKG.tyreR.radius, PKG.sRear));
  push('wheel_RL', 'wheel', wheels.wheelRear, place(-1, PKG.halfTrackR, PKG.tyreR.radius, PKG.sRear));
}

writeFileSync(join(opt.out, 'mesh.bin'), Buffer.concat(chunks));
writeFileSync(join(opt.out, 'mesh.json'), JSON.stringify({ frame: 'car [s, w, h]', wheelbase: PKG.wheelbase, rearWingRig, objects }, null, 1));
const total = objects.reduce((sum, o) => sum + o.triangles, 0);
console.log(`${objects.length} objects, ${total.toLocaleString('en')} triangles -> ${opt.out}`);
for (const o of objects) console.log(`  ${o.name.padEnd(11)} ${String(o.triangles).padStart(7)} tris  ${String(o.vertices).padStart(7)} verts`);
