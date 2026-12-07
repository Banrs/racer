// Binary data in the one-file game. The built page carries every asset (src/assets/) and every block of code as text
// in a <script type=text/plain> element, 7 bits to a character (tools/build.mjs writes it): a character below U+0080
// is one 7-bit group. Four never appear as themselves: NUL, CR and '<' (a script element's text cannot hold them) and LF
// (so no line ending conversion can reach the data). Each is written as one character that also carries the group after
// it, U+0080 + 128 * (0, 1, 2, 3 for NUL, LF, CR, '<') + next group, or, at the very end, U+0280 + (0, 1, 2, 3). Groups
// are read most significant bit first; the bits after the last byte are padding.
function textBytes(text) {
  const escaped = [0, 10, 13, 60], out = new Uint8Array(Math.ceil(text.length * 7 / 4));
  let acc = 0, bits = 0, o = 0;
  for (let i = 0; i < text.length; i++) {
    let c = text.charCodeAt(i);
    if (c < 128) { acc = acc << 7 | c; bits += 7; }
    else if (c < 640) { c -= 128; acc = acc << 14 | escaped[c >> 7] << 7 | c & 127; bits += 14; }
    else if (c < 644) { acc = acc << 7 | escaped[c - 640]; bits += 7; }
    else throw new Error('Invalid packed text');
    while (bits >= 8) out[o++] = acc >>> (bits -= 8);
    acc &= (1 << bits) - 1;
  }
  return out.slice(0, o);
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

export { textBytes, inflateRaw, readMeshIndices };
