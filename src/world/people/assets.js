// Driver body and helmet assets: material zones, quantized mesh decoder, and cached loaders.
import { assetBytes } from '../../core/assets.js';
import { inflateRaw, readMeshIndices, readDeltaPlanes16 } from '../../core/binary.js';
import { DRIVER_BODY } from './driverbody.js';
import { HELMET_DATA } from './helmetdata.js';

// Material zones of the driver figure (body carries 0..4 and 7, helmet 5..9; shaded in render/people.js).
const PZONE = {
  SUIT: 0,        // fireproof overall: woven aramid, team colours
  GLOVE: 1,       // gauntlet glove: suede palm, printed back
  BOOT: 2,        // racing boot upper
  SOLE: 3,        // boot sole: thin rubber
  BALACLAVA: 4,   // knitted fireproof hood over the neck
  SHELL: 5,       // helmet shell: painted, lacquered
  VISOR: 6,       // helmet visor: dark tinted, mirror-like
  TRIM: 7,        // rubber and accent trim: helmet gaskets, visor pivots; suit belt, epaulettes, collar, zip, boot strap
  PAD: 8,         // helmet lining and neck roll: dark fabric
  VENT: 9,        // recessed vent openings: near black
  HELMET_TRIM: 10, // the helmet's TRIM once it shares a mesh with the body (render/people.js)
};

function decodeMesh(raw, skinned, recentIndices) {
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
  const skin = skinned ? { joints: interleave(), weights: interleave() } : null;
  const zones = bytes(n).slice();
  if (skin) skin.fold = bytes(n).slice();
  const indices = new Uint32Array(m);
  offset = readMeshIndices(raw, offset, indices, recentIndices);
  const mesh = { positions, normals, zones, indices };
  if (skin) {
    // the build morph: int8 deltas from the previous vertex, scaled by its largest offset
    const buildDelta = mesh.buildDelta = new Float32Array(n * 3);
    const scale = view.getFloat32(offset, true) / 127;
    offset += 4;
    for (let axis = 0; axis < 3; axis++) {
      const plane = bytes(n);
      let q = 0;
      for (let i = 0; i < n; i++) {
        q = ((q + plane[i]) << 24) >> 24;
        buildDelta[i * 3 + axis] = q * scale;
      }
    }
    Object.assign(mesh, skin);
  }
  if (offset !== raw.length) throw new Error('Unexpected bytes after driver mesh');
  return mesh;
}

function meshLoader({ asset, recentIndices = false, ...metadata }, skinned = false, post = null) {
  let cached;
  async function load() {
    const raw = await inflateRaw(await assetBytes(asset));
    const mesh = { ...metadata, ...decodeMesh(raw, skinned, recentIndices) };
    return post ? post(mesh) : mesh;
  }
  return () => cached ??= load().catch((error) => { cached = undefined; throw error; });
}

// The helmet source model's outer shell is authored inside out; flip any SHELL piece whose faces mostly point inward.
function orientShell(mesh) {
  const { positions: P, normals: N, zones: Z, indices: I } = mesh, n = Z.length;
  const keys = new Float64Array(n), order = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    const q = (k) => Math.round((P[i * 3 + k] + 0.5) * 1e5);
    keys[i] = (q(0) * 131072 + q(1)) * 131072 + q(2);
    order[i] = i;
  }
  order.sort((a, b) => keys[a] - keys[b]);
  const parent = new Int32Array(n);
  for (let i = 0; i < n; i++) parent[i] = i;
  const find = (x) => { while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
  const join = (a, b) => { a = find(a); b = find(b); if (a !== b) parent[a] = b; };
  for (let k = 1; k < n; k++) if (keys[order[k]] === keys[order[k - 1]]) join(order[k], order[k - 1]);
  for (let t = 0; t < I.length; t += 3) { join(I[t], I[t + 1]); join(I[t], I[t + 2]); }
  const inward = new Map(), total = new Map();
  for (let t = 0; t < I.length; t += 3) {
    if (Z[I[t]] !== PZONE.SHELL) continue;
    const a = I[t] * 3, b = I[t + 1] * 3, c = I[t + 2] * 3;
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
    const vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
    const fx = uy * vz - uz * vy, fy = uz * vx - ux * vz, fz = ux * vy - uy * vx;
    const area = Math.hypot(fx, fy, fz);
    const dot = (P[a] + P[b] + P[c]) * fx + (P[a + 1] + P[b + 1] + P[c + 1]) * fy + (P[a + 2] + P[b + 2] + P[c + 2]) * fz;
    const root = find(I[t]);
    total.set(root, (total.get(root) || 0) + area);
    if (dot < 0) inward.set(root, (inward.get(root) || 0) + area);
  }
  const flip = new Set();
  for (const [root, area] of total) if ((inward.get(root) || 0) > 0.8 * area) flip.add(root);
  if (!flip.size) return mesh;
  const flipped = new Uint8Array(n);
  for (let t = 0; t < I.length; t += 3) {
    if (Z[I[t]] !== PZONE.SHELL || !flip.has(find(I[t]))) continue;
    const b = I[t + 1]; I[t + 1] = I[t + 2]; I[t + 2] = b;
    for (let k = 0; k < 3; k++) flipped[I[t + k]] = 1;
  }
  for (let i = 0; i < n; i++) if (flipped[i]) { N[i * 3] = -N[i * 3]; N[i * 3 + 1] = -N[i * 3 + 1]; N[i * 3 + 2] = -N[i * 3 + 2]; }
  return mesh;
}

const loadDriverBody = meshLoader(DRIVER_BODY, true);
const loadDriverHelmet = meshLoader(HELMET_DATA, false, orientShell);

export { PZONE, loadDriverBody, loadDriverHelmet };
