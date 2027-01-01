// Writes the meshes that src/core/mesh.js reads: which triangle follows which, and what is left of every number after the
// guess. Nothing is lost here but by the grid the caller gives: the same triangles come back over the same vertices, in
// another order.
import { BEFORE, BEHIND, BORDER, BOTH, COPY, KNOWN, NEW, SEED } from '../../src/core/mesh.js';

const zig = (v) => ((v << 1) ^ (v >> 31)) >>> 0;
const varints = (values) => {
  const bytes = [];
  for (let v of values) { while (v > 127) { bytes.push((v & 127) | 128); v >>>= 7; } bytes.push(v); }
  return Uint8Array.from(bytes);
};

// Walks a list of triangles over `vertices` vertices, as mesh.js walkTriangles will. `images(v)` lists vertices that v may mirror:
// a piece that hangs together as an earlier one does, turned over, is written as its copy. `number`: the vertices' numbers,
// if they have theirs already. `runs`: where runs of triangles end in `indices` that stay one after the other. Returns the
// streams, the vertices in the order met, and the three that foretell each.
function walk(indices, vertices, zones, { images = () => [], number, runs = [indices.length] } = {}) {
  const count = indices.length / 3, corner = (t, k) => indices[t * 3 + k % 3], key = (u, v) => u * vertices + v;
  // the triangles at each directed edge, chained through `more`: an edge by the index of the corner it starts from
  const edges = new Map(), more = new Int32Array(indices.length).fill(-1), done = new Uint8Array(count);
  for (let c = indices.length - 1; c >= 0; c--) {
    const k = key(indices[c], corner((c / 3) | 0, c % 3 + 1));
    more[c] = edges.get(k) ?? -1;
    edges.set(k, c);
  }
  const across = (u, v, w) => {
    let c = edges.get(key(u, v)) ?? -1;
    while (c >= 0 && (done[(c / 3) | 0] || (w !== undefined && corner((c / 3) | 0, c % 3 + 2) !== w))) c = more[c];
    return c < limit ? c : -1;
  };
  const id = new Int32Array(vertices).fill(-1), order = [], from = [], ops = [], known = [], turns = [], pieces = [];
  let last = -1, n = 0, turned = 0, limit = 0;
  const met = (v, ...guess) => { id[v] = number ? number[v] : order.length; order.push(v); from.push(guess); };
  const old = (v) => { known.push(zig(id[v] - last - 1)); last = id[v]; };
  // takes the triangle that corner c belongs to, which c now begins
  const take = (c, piece) => {
    const t = (c / 3) | 0, first = c % 3;
    done[t] = 1;
    piece.corners.push(c);
    if (first && new Set([0, 1, 2].map((k) => zones[corner(t, k)])).size > 1) { turns.push((n - turned) * 4 + 3 - first); turned = n; }
    n++;
  };
  // the piece that triangle t begins, as the mirror image of an earlier one: which, how much higher its vertices' numbers are, its corners
  const copyOf = (t) => {
    for (const image of images(corner(t, 0))) {
      const k = id[image] < 0 ? -1 : pieces.findLastIndex((p) => p.start <= id[image]), piece = pieces[k], shift = corner(t, 0) - image, corners = [];
      if (!piece?.whole || id[image] >= piece.end) continue;
      const whole = piece.corners.every((c) => {
        const s = (c / 3) | 0, [x, y, z] = [0, 2, 1].map((i) => corner(s, c % 3 + i) + shift);
        const at = [x, y, z].every((v) => v >= 0 && v < vertices && id[v] < 0) ? across(x, y, z) : -1;
        if (at < 0) return false;
        done[(at / 3) | 0] = 1;
        return corners.push(at);
      });
      for (const c of corners) done[(c / 3) | 0] = 0;
      if (whole) return { k, shift, corners };
    }
    return null;
  };
  for (let t = 0; t < count; t++) {
    if (done[t]) continue;
    limit = runs.find((end) => end > t * 3);
    const copy = copyOf(t), piece = { start: order.length, end: 0, whole: true, corners: [] };
    if (copy) {
      const { start, end } = pieces[copy.k];
      ops.push(COPY);
      known.push(pieces.length - 1 - copy.k);
      for (let i = start; i < end; i++) met(order[i] + copy.shift, order[i], order[i], order[i]);
      for (const c of copy.corners) take(c, piece);
    } else {
      const behindGate = (v) => { if (id[v] < piece.start) piece.whole = false; old(v); };      // (a copy's vertices are all its own)
      const [a, b, c] = [0, 1, 2].map((k) => corner(t, k)), fresh = [a, b, c].map((v) => id[v] < 0);
      ops.push(SEED + fresh[0] + 2 * fresh[1] + 4 * fresh[2]);
      [a, b, c].forEach((v, k, tri) => { if (fresh[k]) met(v, tri[k - 1], tri[k - 1], tri[k - 1]); else behindGate(v); });
      take(t * 3, piece);
      const gate = (u, v, w) => ({ u, v, w, shut: false }), link = (p, q) => { p.behind = q; q.before = p; };
      const x = gate(a, b, c), y = gate(b, c, a), z = gate(c, a, b), stack = [z, y, x];
      link(x, y); link(y, z); link(z, x);
      while (n < count) {
        while (stack.length && stack.at(-1).shut) stack.pop();
        if (!stack.length) break;
        const g = stack.pop(), { u, v, before: p, behind: q } = g, e = across(v, u);
        g.shut = true;
        if (e < 0) { ops.push(BORDER); continue; }
        const w = corner((e / 3) | 0, e % 3 + 2), closesP = p !== g && !p.shut && p.u === w, closesQ = q !== g && !q.shut && q.v === w && p !== q;
        const op = closesP ? (closesQ ? BOTH : BEFORE) : closesQ ? BEHIND : id[w] < 0 ? NEW : KNOWN;
        ops.push(op);
        if (op === NEW) met(w, u, v, g.w); else if (op === KNOWN) behindGate(w);
        take(e, piece);
        if (closesP) p.shut = true;
        if (closesQ) q.shut = true;
        const rim = [...(closesP ? [] : [gate(u, w, v)]), ...(closesQ ? [] : [gate(w, v, u)])];
        stack.push(...rim);
        [closesP ? p.before : p, ...rim, closesQ ? q.behind : q].forEach((r, i, chain) => { if (i) link(chain[i - 1], r); });
      }
    }
    piece.end = order.length;
    pieces.push(piece);
  }
  // A new island resets the frontier. Three gates for the seed and at most two per added face.
  const room = pieces.reduce((max, piece) => Math.max(max, 2 * piece.corners.length + 1), 0);
  return { room, ops: Uint8Array.from(ops), known: varints(known), turns: varints([...turns, 0]), order, from, id };
}

const planesOf = (values) => {
  const n = values.length, count = 1 + (values.some((v) => v > 255) ? 1 : 0) + (values.some((v) => v > 65535) ? 1 : 0), bytes = new Uint8Array(n * count);
  for (let p = 0; p < count; p++) for (let i = 0; i < n; i++) bytes[p * n + i] = values[i] >>> (8 * p);
  return { count, bytes };
};
const octahedral = (x, y, z, steps) => {
  const l = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1;
  x /= l; y /= l;
  if (z < 0) [x, y] = [(1 - Math.abs(y)) * (x >= 0 ? 1 : -1), (1 - Math.abs(x)) * (y >= 0 ? 1 : -1)];
  return [Math.round(x * steps), Math.round(y * steps)];
};

// The walk of a mesh whose vertices have the given channels, lists of integers: what readWalk needs of its description, its
// streams, its vertices in the order of the walk, and the number each has now (-1: no triangle uses it).
function writeWalk(indices, zones, channels, options) {
  const { room, ops, known, turns, order, from, id } = walk(indices, zones.length, zones, options);
  // A UV or normal seam can introduce many copies of the same grid point. Share just XYZ.
  // Successive copies often repeat a row of an earlier patch, so code changes in the distance.
  const n = order.length, seen = new Map(), copy = new Uint32Array(n), [x, y, z] = channels;
  let distance = 0;
  for (let i = 0; i < n; i++) {
    const v = order[i], key = `${x[v]},${y[v]},${z[v]}`, old = seen.get(key);
    if (old !== undefined) {
      copy[i] = 1 + zig(i - old - distance);
      distance = i - old;
    }
    seen.set(key, i);
  }
  const streams = [ops, known, turns, varints(copy)];
  const head = { room, vertices: n, triangles: indices.length / 3, walk: streams.map(s => s.length), planes: [] };
  const residual = new Uint32Array(n);
  channels.forEach((channel, k) => {
    let m = 0;
    for (let i = 0; i < n; i++) {
      if (k < 3 && copy[i]) continue;
      const [a, b, c] = from[i], last = order[i - 1];
      const prediction = i || a !== undefined ? channel[a ?? last] + channel[b ?? last] - channel[c ?? last] : 0;
      residual[m++] = zig(channel[order[i]] - prediction);
    }
    const { count, bytes } = planesOf(residual.subarray(0, m));
    head.planes.push(count); streams.push(bytes);
  });
  return { head, streams, order, id };
}

// One mesh on its grid: { base, step } of the positions, `octants` steps of the normals, `fold` for a car drawn symmetrical about x = 0.
// Returns its description, its streams, and the numbers of its vertices.
function writeMesh(mesh, { base, step, octants, fold = false }) {
  const { positions: P, normals: N, uvs, zones, ao, parts, indices } = mesh, n = zones.length;
  const side = Float32Array.from(zones, (_, i) => (fold && (P[i * 3] < 0 || Object.is(P[i * 3], -0)) ? -1 : 1));
  const channels = [];
  for (let k = 0; k < 3; k++) channels.push(Int32Array.from(zones, (_, i) => Math.round((P[i * 3 + k] * (k ? 1 : side[i]) - base[k]) / step[k])));
  const oct = Array.from(zones, (_, i) => octahedral(N[i * 3] * side[i], N[i * 3 + 1], N[i * 3 + 2], octants));
  channels.push(oct.map((o) => o[0]), oct.map((o) => o[1]));
  const shaded = !!ao && ao.some((a) => a < 1 - 1 / 510);
  if (uvs) for (let k = 0; k < 2; k++) channels.push(Int32Array.from(zones, (_, i) => Math.round(uvs[i * 2 + k] * 65535)));
  if (shaded) channels.push(Int32Array.from(ao, (a) => Math.round(Math.min(Math.max(a, 0), 1) * 255)));
  // (earlier vertices in the same place but for the side: the nearest first, whose parts lie one after the other)
  const places = new Map(), place = (i) => channels.slice(0, 5).map((c) => c[i]).join();
  if (fold) for (let i = 0; i < n; i++) { const k = place(i); if (places.has(k)) places.get(k).push(i); else places.set(k, [i]); }
  const images = (v) => (fold ? places.get(place(v)).filter((i) => i < v && side[i] !== side[v]).reverse().slice(0, 8) : []);
  const { head, streams, order, id } = writeWalk(indices, zones, channels, { images });
  const tag = Uint8Array.from(order, (v) => zones[v] + (side[v] < 0 ? 128 : 0));
  return {
    head: { ...head, base, step, octants, fold, uv: uvs ? 1 / 65535 : 0, parts: !!parts, ao: shaded },
    streams: [...streams, tag, ...(parts ? [Uint8Array.from(order, (v) => parts[v])] : [])],
    id,
  };
}

// A coarser level: indices over the mesh's own vertices, whose numbers now are `id`.
function writeLevel(indices, zones, id, runs) {
  const { room, ops, known, turns, order } = walk(indices, zones.length, zones, { number: id, runs }), streams = [ops, known, turns, varints(order.map((v, i) => zig(id[v] - (i ? id[order[i - 1]] : -1) - 1)))];
  return { head: { room, triangles: indices.length / 3, walk: streams.map((s) => s.length) }, streams };
}

export { octahedral, writeWalk, writeMesh, writeLevel };
