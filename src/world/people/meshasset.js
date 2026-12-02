// Body and helmet share quantized positions, octahedral normals, zones and delta-coded indices.
import { base64Bytes, inflateRaw } from '../../core/binary.js';

function decodeMesh(raw, skinned) {
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const n = view.getUint32(0, true), m = view.getUint32(4, true);
  const min = [0, 1, 2].map(k => view.getFloat32(8 + k * 4, true));
  const extent = [0, 1, 2].map(k => view.getFloat32(20 + k * 4, true));
  let offset = 32;
  const bytes = (count) => { const value = raw.subarray(offset, offset + count); offset += count; return value; };
  const unzig = (value) => (value >>> 1) ^ -(value & 1);
  const positions = new Float32Array(n * 3);
  for (let axis = 0; axis < 3; axis++) {
    const low = bytes(n), high = bytes(n);
    let q = 0;
    for (let i = 0; i < n; i++) {
      q = (q + unzig(low[i] | (high[i] << 8))) & 65535;
      positions[i * 3 + axis] = min[axis] + q / 65535 * extent[axis];
    }
  }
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
  let previous = 0;
  for (let i = 0; i < m; i++) {
    let value = 0, shift = 1, byte;
    do {
      if (offset >= raw.length || shift > 2 ** 28) throw new Error('Invalid driver triangle stream');
      byte = raw[offset++];
      value += (byte & 127) * shift;
      shift *= 128;
    } while (byte & 128);
    previous += unzig(value);
    indices[i] = previous;
  }
  const mesh = { positions, normals, zones, indices };
  if (!skin) return mesh;
  const buildDelta = new Float32Array(n * 3);
  if (offset + 4 + n * 3 <= raw.length) {
    const morphMax = view.getFloat32(offset, true);
    offset += 4;
    const scale = morphMax / 127;
    for (let axis = 0; axis < 3; axis++) {
      const plane = bytes(n);
      let q = 0;
      for (let i = 0; i < n; i++) {
        q = ((q + plane[i]) << 24) >> 24;
        buildDelta[i * 3 + axis] = q * scale;
      }
    }
  }
  return { ...mesh, ...skin, buildDelta };
}

// Share in-flight decoding and allow a new attempt if loading fails.
function meshLoader({ data, ...metadata }, skinned = false) {
  let cached;
  async function load() {
    const raw = await inflateRaw(base64Bytes(data));
    return { ...metadata, ...decodeMesh(raw, skinned) };
  }
  return () => cached ??= load().catch(error => { cached = undefined; throw error; });
}

export { meshLoader };
