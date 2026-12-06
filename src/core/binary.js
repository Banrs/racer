// Embedded assets use base64 so the game can run directly from one HTML file.
function base64Bytes(text) {
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(text);
  const binary = atob(text), bytes = new Uint8Array(binary.length);
  for (let i = 0; i < bytes.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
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

export { base64Bytes, inflateRaw, readMeshIndices };
