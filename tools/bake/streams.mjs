// How the models that the bake starts from (tools/cars/, tools/driver/) hold their triangles and coordinates.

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

export { readMeshIndices, readDeltaPlanes16 };
