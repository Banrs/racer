// Binary data in the one-file game. The built page carries every asset (src/assets/) and every block of code as text
// in a <script type=text/plain> element (tools/build.mjs bytesText writes it): base 85 in printable ASCII, four bytes
// (big-endian) to five characters, and a last group of n < 4 bytes in n + 1. The alphabet is '!' to '~' without
// " $ & ' / < > \ ` so the text holds no '<' (it cannot end its element) and nothing a text filter could take for
// binary or markup. Decoding a character is a table lookup (faster than the 7-bit packing this replaced, which also
// put control characters in the page).
const B85 = '!#%()*+,-.0123456789:;=?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[]^_abcdefghijklmnopqrstuvwxyz{|}~';
function textBytes(text) {
  const D = new Uint8Array(65536).fill(255);
  for (let i = 0; i < 85; i++) D[B85.charCodeAt(i)] = i;
  const n = text.length, rest = n % 5, end = n - rest;
  if (rest === 1) throw new Error('Invalid packed text');
  const out = new Uint8Array(end / 5 * 4 + (rest && rest - 1));
  let o = 0, i = 0;
  for (; i < end; i += 5) {
    const a = D[text.charCodeAt(i)], b = D[text.charCodeAt(i + 1)], c = D[text.charCodeAt(i + 2)], d = D[text.charCodeAt(i + 3)], e = D[text.charCodeAt(i + 4)];
    const v = (((a * 85 + b) * 85 + c) * 85 + d) * 85 + e;
    if ((a | b | c | d | e) & 128 || v > 0xffffffff) throw new Error('Invalid packed text');
    out[o] = v >>> 24; out[o + 1] = v >>> 16; out[o + 2] = v >>> 8; out[o + 3] = v; o += 4;
  }
  if (rest) {
    // a short last group: the missing digits read as the largest (84), which rounds the value up into its bytes
    let v = 0;
    for (let k = 0; k < 5; k++) {
      const x = k < rest ? D[text.charCodeAt(i + k)] : 84;
      if (x & 128) throw new Error('Invalid packed text');
      v = v * 85 + x;
    }
    if (v > 0xffffffff) throw new Error('Invalid packed text');
    for (let k = 0; k < rest - 1; k++) out[o++] = v >>> (24 - 8 * k);
  }
  return out;
}

async function inflateRaw(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

// Triangle order is preserved. Legacy streams store zigzag deltas from the
// previous index. New streams reserve codes 0..4 for the vertex 2..6 indices back.
function readMeshIndices(raw, offset, indices, recent) {
  const referenceCodes = recent ? 5 : 0;
  let last = 0;
  for (let i = 0; i < indices.length; i++) {
    let code = 0, factor = 1, byte;
    do {
      if (offset >= raw.length || factor > 2 ** 28) throw new Error('Invalid mesh triangle stream');
      byte = raw[offset++];
      code += (byte & 127) * factor;
      factor *= 128;
    } while (byte & 128);
    if (code < referenceCodes) {
      const previous = i - code - 2;
      if (previous < 0) throw new Error('Invalid mesh triangle reference');
      last = indices[previous];
    } else {
      const delta = code - referenceCodes;
      last += (delta >>> 1) ^ -(delta & 1);
    }
    indices[i] = last;
  }
  return offset;
}

// A quantised mesh channel: n uint16 values as zigzag deltas from the previous one, low bytes then high bytes. Writes
// out[i * stride + axis] = base + q * step and returns the offset after the two planes.
function readDeltaPlanes16(raw, offset, n, out, stride, axis, base, step) {
  const low = raw.subarray(offset, offset + n), high = raw.subarray(offset + n, offset + 2 * n);
  let q = 0;
  for (let i = 0; i < n; i++) {
    const d = low[i] | (high[i] << 8);
    q = (q + ((d >>> 1) ^ -(d & 1))) & 65535;
    out[i * stride + axis] = base + q * step;
  }
  return offset + 2 * n;
}

export { B85, textBytes, inflateRaw, readMeshIndices, readDeltaPlanes16 };
