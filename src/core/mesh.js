// Triangle meshes as the baked assets hold them (written by tools/bake/meshcode.mjs, before deflate): the triangles as a
// walk over the surface, and every number of a vertex as the difference from what its neighbours in that walk foretell.
//
// The walk (after Rossignac, "Edgebreaker", IEEE TVCG 5(1), 1999) goes from triangle to triangle through a gate, an edge
// of what is done. One byte says what lies behind it: nothing (BORDER), a triangle whose far corner is a vertex met for the
// first time (NEW), or the far end of the gate before or behind along the rim (BEFORE, BEHIND, BOTH: their edges close), or
// another vertex met already (KNOWN). A piece with no gate left is followed by the first triangle of the next (SEED + a bit
// for every new corner), or by the mirror image of an earlier piece (COPY).
const BORDER = 0, NEW = 1, BEFORE = 2, BEHIND = 3, BOTH = 4, KNOWN = 5, COPY = 6, SEED = 8;
const unzig = (v) => (v >>> 1) ^ -(v & 1);

// Reads numbers of seven bits a byte, the low ones first.
function varints(bytes) {
  let at = 0;
  return () => {
    let v = 0, shift = 0, b;
    do { b = bytes[at++]; v |= (b & 127) << shift; shift += 7; } while (b > 127);
    return v;
  };
}

// The corners of `count` triangles. met(u, v, w) numbers a vertex met for the first time, behind the edge (u, v) of a triangle
// whose third corner is w. `turns` lists the triangles whose first corner matters (it gives the zone) and how far it is off.
function walkTriangles(count, ops, known, turns, met) {
  const out = new Uint32Array(count * 3), room = count * 3 + 3;
  const U = new Int32Array(room), V = new Int32Array(room), W = new Int32Array(room), before = new Int32Array(room), behind = new Int32Array(room);
  const shut = new Uint8Array(room), stack = new Int32Array(room);
  const pieces = [];                                   // per piece: its first triangle and its first vertex
  let at = 0, n = 0, top = 0, gates = 0, last = -1, seen = 0;
  const old = () => (last += 1 + unzig(known()));
  const fresh = (u, v, w) => { seen++; return met(u, v, w); };
  const gate = (u, v, w) => { U[gates] = u; V[gates] = v; W[gates] = w; shut[gates] = 0; stack[top++] = gates; return gates++; };
  const link = (a, b) => { behind[a] = b; before[b] = a; };
  while (n < out.length) {
    const op = ops[at++];
    if (op === COPY) {
      const k = pieces.length - 1 - known(), [t, v] = pieces[k], [tEnd, vEnd] = pieces[k + 1] ?? [n, seen], shift = seen - v;
      pieces.push([n, seen]);
      for (let i = v; i < vEnd; i++) fresh(i, i, i);
      for (let i = t; i < tEnd; i += 3) { out[n++] = out[i] + shift; out[n++] = out[i + 2] + shift; out[n++] = out[i + 1] + shift; }
      continue;
    }
    if (op >= SEED) {
      pieces.push([n, seen]);
      const a = op & 1 ? fresh(-1, -1, -1) : old(), b = op & 2 ? fresh(a, a, a) : old(), c = op & 4 ? fresh(b, b, b) : old();
      out[n++] = a; out[n++] = b; out[n++] = c;
      gates = top = 0;
      const z = gate(c, a, b), y = gate(b, c, a), x = gate(a, b, c);
      link(x, y); link(y, z); link(z, x);
      continue;
    }
    let g;
    do g = stack[--top]; while (shut[g]);
    shut[g] = 1;
    if (op !== BORDER) {
      const u = U[g], v = V[g], p = before[g], q = behind[g];
      const w = op === NEW ? fresh(u, v, W[g]) : op === KNOWN ? old() : op === BEHIND ? V[q] : U[p];
      out[n++] = v; out[n++] = u; out[n++] = w;
      const from = op === BEFORE || op === BOTH ? (shut[p] = 1, before[p]) : p, to = op === BEHIND || op === BOTH ? (shut[q] = 1, behind[q]) : q;
      if (op === BOTH) link(from, to);
      else if (op === BEFORE || op === BEHIND) { const e = op === BEFORE ? gate(w, v, u) : gate(u, w, v); link(from, e); link(e, to); }
      else { const e = gate(u, w, v), f = gate(w, v, u); link(from, e); link(e, f); link(f, to); }
    }
  }
  for (let t = 0, more = turns(); more; more = turns()) {
    t += more >> 2;
    const [a, b, c] = out.subarray(t * 3, t * 3 + 3);
    out.set(more & 1 ? [b, c, a] : [c, a, b], t * 3);
  }
  return out;
}

// The walk of a mesh from its description and take(n), which hands out the next n bytes: its triangles, and channel(out,
// stride, axis), which reads one number of every vertex into out (its difference in planes of the low, middle and high
// bytes). A vertex met behind the edge (u, v) of a triangle with third corner w is foretold to complete the parallelogram, u + v - w.
function readWalk({ vertices: n, triangles, walk, planes }, take) {
  const U = new Int32Array(n), V = new Int32Array(n), W = new Int32Array(n);
  let met = 0, read = 0;
  const indices = walkTriangles(triangles, take(walk[0]), varints(take(walk[1])), varints(take(walk[2])), (u, v, w) => {
    const i = met++, near = Math.max(0, i - 1);
    U[i] = u < 0 ? near : u; V[i] = v < 0 ? near : v; W[i] = w < 0 ? near : w;
    return i;
  });
  const channel = (out, stride, axis) => {
    const count = planes[read++], bytes = take(n * count);
    for (let i = 0; i < n; i++) {
      let d = bytes[i];
      if (count > 1) d |= bytes[n + i] << 8;
      if (count > 2) d |= bytes[2 * n + i] << 16;
      out[i * stride + axis] = out[U[i] * stride + axis] + out[V[i] * stride + axis] - out[W[i] * stride + axis] + unzig(d);
    }
    return out;
  };
  return { indices, channel };
}

// One mesh of a car, { positions, normals, uvs, zones, ao, parts, indices } as carslot.js has it: the walk, then the channels.
// The normals are octahedral. `fold`: x is stored without its sign, which is bit 7 of the zone, so that a COPY differs in
// nothing but that bit.
function readMesh(head, take) {
  const { vertices: n, base, step, octants, fold, uv, parts, ao } = head, { indices, channel } = readWalk(head, take);
  const q = new Int32Array(n * 3), oct = new Int32Array(n * 2), st = uv ? new Int32Array(n * 2) : undefined, shade = ao ? new Int32Array(n) : undefined;
  for (let k = 0; k < 3; k++) channel(q, 3, k);
  for (let k = 0; k < 2; k++) channel(oct, 2, k);
  if (uv) for (let k = 0; k < 2; k++) channel(st, 2, k);
  if (ao) channel(shade, 1, 0);
  const zones = take(n).slice(), positions = new Float32Array(n * 3), normals = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const side = fold && zones[i] > 127 ? -1 : 1, k = i * 3;
    if (fold) zones[i] &= 127;
    positions[k] = (base[0] + q[k] * step[0]) * side; positions[k + 1] = base[1] + q[k + 1] * step[1]; positions[k + 2] = base[2] + q[k + 2] * step[2];
    let x = oct[i * 2] / octants, y = oct[i * 2 + 1] / octants;
    const z = 1 - Math.abs(x) - Math.abs(y), over = Math.max(-z, 0);
    x += x >= 0 ? -over : over; y += y >= 0 ? -over : over;
    const inv = 1 / Math.sqrt(x * x + y * y + z * z);
    normals[k] = x * inv * side; normals[k + 1] = y * inv; normals[k + 2] = z * inv;
  }
  return {
    positions, normals, uvs: uv && Float32Array.from(st, (v) => v * uv), zones,
    ao: ao ? Float32Array.from(shade, (v) => v / 255) : undefined, parts: parts ? take(n).slice() : undefined, indices,
  };
}

// The indices of a coarser level of a mesh (its vertices are the mesh's own): a walk in which a vertex met names itself.
function readLevel({ triangles, walk }, take) {
  const ops = take(walk[0]), known = varints(take(walk[1])), turns = varints(take(walk[2])), names = varints(take(walk[3]));
  let last = -1;
  return walkTriangles(triangles, ops, known, turns, () => (last += 1 + unzig(names())));
}

// The indices of a level of a mesh in which some vertices have slid along an edge onto another: for each how far on that one's number is.
function readSlid({ triangles, slides }, take, { zones, indices }) {
  const next = varints(take(slides)), to = Uint32Array.from(zones, (_, i) => i + unzig(next())), out = new Uint32Array(triangles * 3);
  let n = 0;
  for (let t = 0; t < indices.length; t += 3) {
    const a = to[indices[t]], b = to[indices[t + 1]], c = to[indices[t + 2]];
    if (a !== b && b !== c && a !== c) { out[n++] = a; out[n++] = b; out[n++] = c; }
  }
  return out;
}

export { readWalk, readMesh, readLevel, readSlid, BORDER, NEW, BEFORE, BEHIND, BOTH, KNOWN, COPY, SEED };
