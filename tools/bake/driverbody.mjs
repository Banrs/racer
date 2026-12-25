// The driver's body as tools/tailor_driver.mjs stores it (tools/driver/driver_body.bin): the
// decoder of its quantized mesh, and the draped cloth of the overall.
import fs from 'node:fs';
import { inflateRawSync } from 'node:zlib';
import { DRIVER_BODY } from '../../src/world/people/driverbody.js';
import { fitCuffs, reskin } from './driverskin.mjs';
import { readDeltaPlanes16, readMeshIndices } from './streams.mjs';

function decodeMesh(raw) {
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const n = view.getUint32(0, true), m = view.getUint32(4, true);
  const min = [0, 1, 2].map((k) => view.getFloat32(8 + k * 4, true));
  const extent = [0, 1, 2].map((k) => view.getFloat32(20 + k * 4, true));
  let offset = 32;
  const bytes = (count) => { const value = raw.subarray(offset, offset + count); offset += count; return value; };
  const positions = new Float32Array(n * 3);
  for (let axis = 0; axis < 3; axis++) offset = readDeltaPlanes16(raw, offset, n, positions, 3, axis, min[axis], extent[axis] / 65535);
  const normals = new Float32Array(n * 3);
  const nu = bytes(n), nv = bytes(n);
  for (let i = 0; i < n; i++) {
    let x = nu[i] / 255 * 2 - 1, y = nv[i] / 255 * 2 - 1;
    const z = 1 - Math.abs(x) - Math.abs(y);
    if (z < 0) {
      const fx = (1 - Math.abs(y)) * (x >= 0 ? 1 : -1), fy = (1 - Math.abs(x)) * (y >= 0 ? 1 : -1);
      x = fx; y = fy;
    }
    const length = Math.hypot(x, y, z) || 1;
    normals[i * 3] = x / length; normals[i * 3 + 1] = y / length; normals[i * 3 + 2] = z / length;
  }
  const interleave = () => {
    const out = new Uint8Array(n * 4);
    for (let k = 0; k < 4; k++) { const plane = bytes(n); for (let i = 0; i < n; i++) out[i * 4 + k] = plane[i]; }
    return out;
  };
  const joints = interleave(), weights = interleave(), zones = bytes(n).slice(), fold = bytes(n).slice();
  const indices = new Uint32Array(m);
  offset = readMeshIndices(raw, offset, indices, true);
  // the build morph: int8 deltas from the previous vertex, scaled by its largest offset
  const buildDelta = new Float32Array(n * 3), scale = view.getFloat32(offset, true) / 127;
  offset += 4;
  for (let axis = 0; axis < 3; axis++) {
    const plane = bytes(n);
    let q = 0;
    for (let i = 0; i < n; i++) {
      q = ((q + plane[i]) << 24) >> 24;
      buildDelta[i * 3 + axis] = q * scale;
    }
  }
  return { positions, normals, zones, indices, buildDelta, joints, weights, fold, end: offset };
}

// Every triangle cut in four at the middles of its edges. The new vertices follow the `count` corners in the order their
// edges are met: `ends` holds the two corners of each.
function subdivide(corners, count) {
  const middles = new Map(), ends = [], fine = new Uint32Array(corners.length * 4);
  const middle = (a, b) => {
    const key = Math.min(a, b) * 65536 + Math.max(a, b);
    let v = middles.get(key);
    if (v === undefined) { middles.set(key, v = count + ends.length / 2); ends.push(a, b); }
    return v;
  };
  for (let t = 0, o = 0; t < corners.length; t += 3) {
    const a = corners[t], b = corners[t + 1], c = corners[t + 2], x = middle(a, b), y = middle(b, c), z = middle(c, a);
    for (const v of [a, x, z, x, b, y, z, y, c, x, y, z]) fine[o++] = v;
  }
  return { fine, ends: Uint32Array.from(ends), count: count + ends.length / 2 };
}

// The overall (tools/tailor_driver.mjs): its corners are the mesh's vertices from `first` on, and its triangles the
// indices from `from` on. Two draped shapes of the subdivided cloth in the rest pose, standing and seated, kept as steps
// from the pattern: a corner's from the corner before it, a middle's from the mean of its edge's ends.
function decodeCloth(raw, mesh) {
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  let offset = mesh.end;
  const first = view.getUint32(offset, true), from = view.getUint32(offset + 4, true), unit = view.getFloat32(offset + 8, true);
  offset += 12;
  const corners = mesh.indices.slice(from).map((v) => v - first), n = mesh.zones.length - first, { fine, ends, count } = subdivide(corners, n);
  const pattern = new Float32Array(count * 3);
  pattern.set(mesh.positions.subarray(first * 3));
  for (let i = n; i < count; i++) for (let k = 0; k < 3; k++) pattern[i * 3 + k] = (pattern[ends[(i - n) * 2] * 3 + k] + pattern[ends[(i - n) * 2 + 1] * 3 + k]) / 2;
  const steps = (length) => {
    const low = offset, high = offset + length;
    offset += 2 * length;
    return (i) => { const d = raw[low + i] | (raw[high + i] << 8); return (d >>> 1) ^ -(d & 1); };
  };
  const shape = (base) => {
    const out = new Float32Array(count * 3), q = new Int32Array(count);
    for (let k = 0; k < 3; k++) {
      const corner = steps(n), rest = steps(count - n);
      for (let i = 0, last = 0; i < n; i++) q[i] = last += corner(i);
      for (let i = n, e = 0; i < count; i++, e += 2) q[i] = Math.round((q[ends[e]] + q[ends[e + 1]]) / 2) + rest(i - n);
      for (let i = 0; i < count; i++) out[i * 3 + k] = base[i * 3 + k] + q[i] * unit;
    }
    return out;
  };
  const standing = shape(pattern), seated = shape(standing);
  mesh.end = offset;
  return { first, from, corners, fine, ends, count, pattern, standing, seated };
}

const BODY = 'tools/driver/driver_body.bin';
// The body as stored: gloves, hood, collar, belt and the overall's corners at the pattern's shape, and its cloth.
function readDriverBody() {
  const raw = new Uint8Array(inflateRawSync(fs.readFileSync(new URL(`../../${BODY}`, import.meta.url)))), mesh = { ...DRIVER_BODY, ...decodeMesh(raw) };
  mesh.cloth = decodeCloth(raw, mesh);
  fitCuffs(mesh);
  if (mesh.end !== raw.length) throw new Error('Unexpected bytes after the driver mesh');
  return Object.assign(mesh, reskin(mesh));
}

export { BODY, decodeMesh, subdivide, readDriverBody };
