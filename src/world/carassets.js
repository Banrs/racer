// The embedded car models (src/world/cars/*.js) and their decoder. tools/import_car.py writes a car file from an FBX.
import { CAR_FERRARI_SF26 } from './cars/ferrari_sf26.js';
import { CAR_FERRARI_499P } from './cars/ferrari_499p.js';
import { RB17_META, buildRB17Car } from './cars/rb17.js';

const embedded = [
  CAR_FERRARI_SF26,
  CAR_FERRARI_499P,
];

const CAR_CATALOG = [...embedded.map(({ data, ...meta }) => meta), RB17_META];

function decodeGeometry(raw) {
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  let offset = 0;
  const u32 = () => { const value = view.getUint32(offset, true); offset += 4; return value; };
  const f32 = () => { const value = view.getFloat32(offset, true); offset += 4; return value; };
  const bytes = (n) => { const value = raw.subarray(offset, offset + n); offset += n; return value; };
  const unzig = (value) => (value >>> 1) ^ -(value & 1);
  function mesh() {
    const min = [f32(), f32(), f32()];
    const scale = [f32(), f32(), f32()];
    const vertices = u32(), count = u32(), flags = u32();
    const positions = new Float32Array(vertices * 3);
    const normals = new Float32Array(vertices * 3);
    const uvs = (flags & 2) ? new Float32Array(vertices * 2) : undefined;
    for (let axis = 0; axis < 3; axis++) {
      const low = bytes(vertices), high = bytes(vertices);
      let q = 0;
      for (let i = 0; i < vertices; i++) {
        q = (q + unzig(low[i] | (high[i] << 8))) & 65535;
        positions[i * 3 + axis] = min[axis] + q * scale[axis];
      }
    }
    const nx = bytes(vertices), ny = bytes(vertices);
    let octX = 0, octY = 0;
    for (let i = 0; i < vertices; i++) {
      octX = (octX + unzig(nx[i])) << 24 >> 24;
      octY = (octY + unzig(ny[i])) << 24 >> 24;
      let x = octX / 127, y = octY / 127;
      const z = 1 - Math.abs(x) - Math.abs(y);
      const correction = Math.max(-z, 0);
      x += x >= 0 ? -correction : correction;
      y += y >= 0 ? -correction : correction;
      const inv = 1 / Math.sqrt(x * x + y * y + z * z);
      normals[i * 3] = x * inv;
      normals[i * 3 + 1] = y * inv;
      normals[i * 3 + 2] = z * inv;
    }
    if (uvs) {
      for (let axis = 0; axis < 2; axis++) {
        const low = bytes(vertices), high = bytes(vertices);
        let q = 0;
        for (let i = 0; i < vertices; i++) {
          q = (q + unzig(low[i] | (high[i] << 8))) & 65535;
          uvs[i * 2 + axis] = q / 65535;
        }
      }
    }
    const zones = bytes(vertices);
    const ao = new Float32Array(vertices).fill(1);
    const parts = (flags & 1) ? bytes(vertices) : undefined;
    const indices = new Uint32Array(count);
    let last = 0;
    for (let i = 0; i < count; i++) {
      let code = 0, shift = 0, byte;
      do {
        if (offset >= raw.length || shift > 28) throw new Error('Truncated car triangle stream');
        byte = raw[offset++];
        code |= (byte & 127) << shift;
        shift += 7;
      } while (byte & 128);
      last += unzig(code);
      indices[i] = last;
    }
    return { positions, normals, uvs, zones, ao, parts, indices };
  }
  const result = { body: mesh(), wheel: mesh(), wheelRear: mesh() };
  if (offset !== raw.length) throw new Error('Unexpected bytes after car meshes');
  return result;
}

async function decodeCar({ data, ...meta }) {
  const raw = Uint8Array.fromBase64(data);
  const header = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const liveryStart = 8 + header.getUint32(0, true);
  const detailStart = liveryStart + header.getUint32(4, true);
  const geometry = new Blob([raw.subarray(8, liveryStart)]).stream()
    .pipeThrough(new DecompressionStream('deflate-raw'));
  const webp = (start, end) => new Blob([raw.subarray(start, end)], { type: 'image/webp' });
  const [buffer, livery, detail] = await Promise.all([
    new Response(geometry).arrayBuffer(),
    createImageBitmap(webp(liveryStart, detailStart), {
      colorSpaceConversion: 'none', premultiplyAlpha: 'none',
    }),
    createImageBitmap(webp(detailStart)),
  ]);
  return { ...meta, ...decodeGeometry(new Uint8Array(buffer)), textures: { livery, detail } };
}

let cached;
async function loadCarModels() {
  cached ??= Promise.all([...embedded.map(decodeCar), Promise.resolve().then(() => buildRB17Car())]).catch(error => {
    cached = undefined;
    throw error;
  });
  return cached;
}
export { CAR_CATALOG, loadCarModels };
