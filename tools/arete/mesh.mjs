// A plain triangle list in the car's frame [s, w, h], and the file that render.py and the wind tunnel read:
// uint32 vertices, uint32 triangles, float32 positions, float32 normals, uint8 zones, uint8 parts, padding to 4, uint32 indices.
import { writeFileSync } from 'node:fs';
const meshOf = () => { const p = [], n = [], z = [], part = [], i = [];
  return { p, n, z, part, i, v(a, b, zone, pt = 0) { p.push(...a); n.push(...b); z.push(zone); part.push(pt); return z.length - 1; }, tri(a, b, c) { i.push(a, b, c); } }; };
function writeMesh(file, { p, n, z, part, i }) {
  const pad = Buffer.alloc((4 - (2 * z.length) % 4) % 4), bytes = a => Buffer.from(a.buffer, a.byteOffset, a.byteLength);
  writeFileSync(file, Buffer.concat([bytes(Uint32Array.of(z.length, i.length / 3)), bytes(Float32Array.from(p)), bytes(Float32Array.from(n)), bytes(Uint8Array.from(z)), bytes(Uint8Array.from(part)), pad, bytes(Uint32Array.from(i))]));
  console.log(`${file}: ${z.length} vertices, ${i.length / 3} triangles`);
}

// The same file from a mesh of the game, whose frame is [w, h, s].
function writeCar(file, { positions: P, normals: N, zones, parts, indices }) {
  const turn = a => { const b = new Float32Array(a.length); for (let k = 0; k < a.length; k += 3) { b[k] = a[k + 2]; b[k + 1] = a[k]; b[k + 2] = a[k + 1]; } return b; };
  writeMesh(file, { p: turn(P), n: turn(N), z: zones, part: parts ?? new Uint8Array(zones.length), i: indices });
}
export { meshOf, writeMesh, writeCar };
