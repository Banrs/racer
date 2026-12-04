// CPU mesh assembly in the standard 32-byte vertex layout (see VERTEX_LAYOUT in common.js):
// position f32x3 | normal snorm16x4 | uv f32x2 | colour unorm8x4
import { vertexBuffer, indexBuffer } from '../gpu/device.js';
import { VERTEX_STRIDE } from './common.js';

const snorm16 = (v) => Math.round(Math.max(-1, Math.min(1, v)) * 32767);
const unorm8 = (v) => Math.round(Math.min(Math.max(v, 0), 1) * 255);
class MeshBuilder {
  constructor(vcap = 4096, icap = 8192) {
    this.buf = new ArrayBuffer(vcap * VERTEX_STRIDE);
    this.f32 = new Float32Array(this.buf); this.i16 = new Int16Array(this.buf); this.u8 = new Uint8Array(this.buf);
    this.idx = new Uint32Array(icap);
    this.vcount = 0; this.icount = 0;
    this.min = [Infinity, Infinity, Infinity]; this.max = [-Infinity, -Infinity, -Infinity];
  }
  _growV() {
    const nb = new ArrayBuffer(this.buf.byteLength * 2);
    new Uint8Array(nb).set(this.u8);
    this.buf = nb; this.f32 = new Float32Array(nb); this.i16 = new Int16Array(nb); this.u8 = new Uint8Array(nb);
  }
  // colour components are 0..1
  vertex(x, y, z, nx, ny, nz, u = 0, v = 0, r = 1, g = 1, b = 1, a = 1) {
    if ((this.vcount + 1) * VERTEX_STRIDE > this.buf.byteLength) this._growV();
    const i = this.vcount, o = i * 8, n = i * 16, c = i * 32;
    const f = this.f32, s = this.i16, u8 = this.u8;
    f[o] = x; f[o + 1] = y; f[o + 2] = z;
    s[n + 6] = snorm16(nx); s[n + 7] = snorm16(ny); s[n + 8] = snorm16(nz); s[n + 9] = 0;
    f[o + 5] = u; f[o + 6] = v;
    u8[c + 28] = unorm8(r); u8[c + 29] = unorm8(g); u8[c + 30] = unorm8(b); u8[c + 31] = unorm8(a);
    const mn = this.min, mx = this.max;
    if (x < mn[0]) mn[0] = x; if (y < mn[1]) mn[1] = y; if (z < mn[2]) mn[2] = z;
    if (x > mx[0]) mx[0] = x; if (y > mx[1]) mx[1] = y; if (z > mx[2]) mx[2] = z;
    return this.vcount++;
  }
  tri(a, b, c) {
    if (this.icount + 3 > this.idx.length) { const n = new Uint32Array(this.idx.length * 2); n.set(this.idx); this.idx = n; }
    this.idx[this.icount++] = a; this.idx[this.icount++] = b; this.idx[this.icount++] = c;
  }
  // Triangle wound so its face normal agrees with the vertex normal of `a`.
  triN(a, b, c) {
    const f = this.f32, s = this.i16;
    const ax = f[a * 8], ay = f[a * 8 + 1], az = f[a * 8 + 2];
    const ux = f[b * 8] - ax, uy = f[b * 8 + 1] - ay, uz = f[b * 8 + 2] - az;
    const vx = f[c * 8] - ax, vy = f[c * 8 + 1] - ay, vz = f[c * 8 + 2] - az;
    const gx = uy * vz - uz * vy, gy = uz * vx - ux * vz, gz = ux * vy - uy * vx;
    if (gx * s[a * 16 + 6] + gy * s[a * 16 + 7] + gz * s[a * 16 + 8] >= 0) this.tri(a, b, c); else this.tri(a, c, b);
  }
  quadN(a, b, c, d) { this.triN(a, b, c); this.triN(a, c, d); }
  get vertexData() { return new Uint8Array(this.buf, 0, this.vcount * VERTEX_STRIDE); }
  get indexData() { return this.idx.subarray(0, this.icount); }
  upload(label) {
    return {
      vb: vertexBuffer(label + '-vb', this.vertexData), ib: indexBuffer(label + '-ib', this.indexData),
      indexCount: this.icount, vertexCount: this.vcount, min: this.min, max: this.max,
    };
  }
}

function uploadIndices(label, indices, vertexCount) {
  const narrow = vertexCount <= 65536;
  const data = narrow ? new Uint16Array(indices) : indices;
  return { ib: indexBuffer(label, data), indexCount: indices.length, indexFormat: narrow ? 'uint16' : 'uint32' };
}

export { MeshBuilder, uploadIndices };
