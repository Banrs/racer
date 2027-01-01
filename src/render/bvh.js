// Bounding-volume hierarchies for the reflection tracer (rtscene.js, which says how their records lie in memory). Pure CPU.
import { ZONE } from '../world/carslot.js';
import { finish } from '../core/pieces.js';

const LEAF = 4, LEAF_MAX = 8, BINS = 16, HALVE = 255, PIECE = 20000;

// Binned surface-area-heuristic build over n boxes (bmin / bmax: 3 floats each). Returns the node records and the
// order in which the leaves reference the primitives. Most of the time goes into finding where to part each node: `plan`
// has the answers for the same boxes (axis << 4 | plane, HALVE, or 0 for a leaf, node by node), as an earlier build found
// them. A car's is in its asset. (A job, as pack: core/pieces.js.)
function* buildBvh(n, bmin, bmax, plan) {
  const order = new Uint32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  const buf = new ArrayBuffer(Math.max(2 * n, 2) * 32), nf = new Float32Array(buf), nu = new Uint32Array(buf);
  const cx = new Float32Array(n), cy = new Float32Array(n), cz = new Float32Array(n);
  for (let i = 0; i < n; i++) { cx[i] = (bmin[i * 3] + bmax[i * 3]) * 0.5; cy[i] = (bmin[i * 3 + 1] + bmax[i * 3 + 1]) * 0.5; cz[i] = (bmin[i * 3 + 2] + bmax[i * 3 + 2]) * 0.5; }
  const centres = [cx, cy, cz], bc = new Uint32Array(BINS), b0 = new Float32Array(BINS * 3), b1 = new Float32Array(BINS * 3);
  const la = new Float32Array(BINS), ln = new Uint32Array(BINS);
  const area = (x0, y0, z0, x1, y1, z1) => { const dx = x1 - x0, dy = y1 - y0, dz = z1 - z0; return dx * dy + dy * dz + dz * dx; };
  // The cheapest plane over all three axes for the primitives order[start .. end), found one axis at a time (binned SAH as in
  // Wald, "On fast Construction of SAH-based Bounding Volume Hierarchies", 2007, which bins every axis; the longest axis
  // alone missed the better plane in a car's cabin and among the stands, where the geometry is layered across the long axis)
  let best = Infinity, choice = 0;
  const price = (axis, start, end, lo, hi) => {
    const ext = hi[axis] - lo[axis];
    if (!(ext > 1e-7)) return;
    const A = centres[axis], amin = lo[axis], sc = BINS / ext;
    bc.fill(0); b0.fill(Infinity); b1.fill(-Infinity);
    for (let i = start; i < end; i++) {
      const t = order[i], o = t * 3, b = Math.min(BINS - 1, ((A[t] - amin) * sc) | 0), q = b * 3;
      bc[b]++;
      if (bmin[o] < b0[q]) b0[q] = bmin[o]; if (bmin[o + 1] < b0[q + 1]) b0[q + 1] = bmin[o + 1]; if (bmin[o + 2] < b0[q + 2]) b0[q + 2] = bmin[o + 2];
      if (bmax[o] > b1[q]) b1[q] = bmax[o]; if (bmax[o + 1] > b1[q + 1]) b1[q + 1] = bmax[o + 1]; if (bmax[o + 2] > b1[q + 2]) b1[q + 2] = bmax[o + 2];
    }
    // sweep from the left, then from the right, pricing each of the BINS - 1 planes
    let ax = Infinity, ay = Infinity, az = Infinity, bx = -Infinity, by = -Infinity, bz = -Infinity, cnt = 0;
    for (let s = 0; s < BINS - 1; s++) {
      const q = s * 3;
      if (bc[s]) { ax = Math.min(ax, b0[q]); ay = Math.min(ay, b0[q + 1]); az = Math.min(az, b0[q + 2]); bx = Math.max(bx, b1[q]); by = Math.max(by, b1[q + 1]); bz = Math.max(bz, b1[q + 2]); }
      cnt += bc[s]; ln[s] = cnt; la[s] = cnt ? area(ax, ay, az, bx, by, bz) : 0;
    }
    ax = ay = az = Infinity; bx = by = bz = -Infinity; cnt = 0;
    for (let s = BINS - 1; s > 0; s--) {
      const q = s * 3;
      if (bc[s]) { ax = Math.min(ax, b0[q]); ay = Math.min(ay, b0[q + 1]); az = Math.min(az, b0[q + 2]); bx = Math.max(bx, b1[q]); by = Math.max(by, b1[q + 1]); bz = Math.max(bz, b1[q + 2]); }
      cnt += bc[s];
      if (!cnt || !ln[s - 1]) continue;
      const cost = la[s - 1] * ln[s - 1] + area(ax, ay, az, bx, by, bz) * cnt;
      if (cost < best) { best = cost; choice = axis << 4 | s; }
    }
  };
  let used = 1, asked = 0, work = 0;                    // (work: boxes gone over since the last yield)
  const stack = [0, 0, n], found = [];
  while (stack.length) {
    const count = stack.pop(), start = stack.pop(), node = stack.pop(), end = start + count;
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    let c0x = Infinity, c0y = Infinity, c0z = Infinity, c1x = -Infinity, c1y = -Infinity, c1z = -Infinity;
    for (let i = start; i < end; i++) {
      const t = order[i], o = t * 3;
      if (bmin[o] < x0) x0 = bmin[o]; if (bmin[o + 1] < y0) y0 = bmin[o + 1]; if (bmin[o + 2] < z0) z0 = bmin[o + 2];
      if (bmax[o] > x1) x1 = bmax[o]; if (bmax[o + 1] > y1) y1 = bmax[o + 1]; if (bmax[o + 2] > z1) z1 = bmax[o + 2];
      if (cx[t] < c0x) c0x = cx[t]; if (cx[t] > c1x) c1x = cx[t];
      if (cy[t] < c0y) c0y = cy[t]; if (cy[t] > c1y) c1y = cy[t];
      if (cz[t] < c0z) c0z = cz[t]; if (cz[t] > c1z) c1z = cz[t];
    }
    const no = node * 8;
    nf[no] = x0; nf[no + 1] = y0; nf[no + 2] = z0; nf[no + 4] = x1; nf[no + 5] = y1; nf[no + 6] = z1;
    choice = 0;
    if ((work += count) > PIECE) { work = 0; yield; }
    if (count > LEAF) {
      const lo = [c0x, c0y, c0z], hi = [c1x, c1y, c1z];
      if (plan) choice = plan[asked];
      else {
        best = Infinity;
        for (let axis = 0; axis < 3; axis++) { price(axis, start, end, lo, hi); if ((work += count) > PIECE) { work = 0; yield; } }
        // (everything piled on one spot, or no plane worth taking)
        if (!choice || (count <= LEAF_MAX && !(best < count * area(x0, y0, z0, x1, y1, z1)))) choice = count > LEAF_MAX ? HALVE : 0;
      }
      found[asked++] = choice;
      if (choice && choice !== HALVE) {
        const axis = choice >> 4, plane = choice & 15, C = centres[axis], cmin = lo[axis], scale = BINS / (hi[axis] - cmin);
        let i = start, j = end - 1;
        while (i <= j) {
          const t = order[i];
          if (Math.min(BINS - 1, ((C[t] - cmin) * scale) | 0) < plane) i++;
          else { order[i] = order[j]; order[j] = t; j--; }
        }
        choice = i - start;
      } else if (choice) choice = count >> 1;          // (halved as it lies)
    }
    if (choice <= 0 || choice >= count) { nu[no + 3] = start; nu[no + 7] = count; }
    else {
      const l = used, mid = start + choice; used += 2;
      nu[no + 3] = l; nu[no + 7] = 0;
      stack.push(l, start, choice, l + 1, mid, end - mid);
    }
  }
  return { nodes: new Float32Array(buf, 0, used * 8), nodeCount: used, order, plan: Uint8Array.from(found) };
}

// Triangle records (f: floats, u: the same memory as u32) -> records in leaf order + node records + the plan of the tree.
function* pack(f, u, n, plan, stride = 16) {
  if (n === 0) { n = 1; f = new Float32Array(stride); u = new Uint32Array(f.buffer); }      // one empty triangle: never hit
  const bmin = new Float32Array(n * 3), bmax = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const o = i * stride;
    for (let k = 0; k < 3; k++) {
      const a = f[o + k], b = a + f[o + 4 + k], c = a + f[o + 8 + k];
      bmin[i * 3 + k] = Math.min(a, b, c); bmax[i * 3 + k] = Math.max(a, b, c);
    }
  }
  yield;
  const { nodes, nodeCount, order, plan: tree } = yield* buildBvh(n, bmin, bmax, plan);
  const tris = new Float32Array(n * stride), tu = new Uint32Array(tris.buffer);
  for (let i = 0; i < n; i++) {
    const o = order[i] * stride;
    for (let k = 0; k < stride; k++) tu[i * stride + k] = u[o + k];                  // as bits: the packed word is not a float
    if (i % PIECE === PIECE - 1) yield;
  }
  return { tris, nodes, nodeCount, triCount: n, tree };
}

const CAR_BLAS_LIMIT = 60000;

// Match common.js octEncode/octDecode. Y is the pole, XZ span the square.
function octWord(n, i) {
  let x = n[i], z = n[i + 2];
  const y = n[i + 1], l = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1;
  x /= l; z /= l;
  if (y < 0) [x, z] = [(1 - Math.abs(z)) * Math.sign(x || 1), (1 - Math.abs(x)) * Math.sign(z || 1)];
  return (Math.round(x * 32767) & 0xffff) | (Math.round(z * 32767) << 16);
}
// The texel (RGBA8, one word) an image { w, h, data } shows at the middle of the triangle of vertices a, b, c.
function texelAt({ w, h, data }, uv, a, b, c) {
  const at = (k, n) => Math.min(n - 1, Math.max(0, Math.floor((uv[a * 2 + k] + uv[b * 2 + k] + uv[c * 2 + k]) / 3 * n)));
  const o = (at(1, h) * w + at(0, w)) * 4;
  return (data[o] | (data[o + 1] << 8) | (data[o + 2] << 16) | (data[o + 3] << 24)) >>> 0;
}
// Interior grid for the four visibility probes per patch in ssr.js. A 6x6 triangular grid
// fits the patch number and both orientation flags in the low byte of the cache key.
function edge(p, i, j) {
  const x = p[j] - p[i], y = p[j + 1] - p[i + 1], z = p[j + 2] - p[i + 2];
  return x * x + y * y + z * z;
}
function panelGrid(p, a, b, c) {
  return Math.min(6, Math.max(1, Math.ceil(Math.sqrt(Math.max(edge(p, a, b), edge(p, b, c), edge(p, c, a))) / 0.06)));
}
// Model-space body geometry. Cars passes the mid LOD so build and trace costs stay bounded, and small copies of the
// car's images: livery (the weights of the four team colours; none: the paint is the first colour) and detail; ink: which of
// the four a point has, for a livery laid out in metres (carlivery.js); tree: the plan of its hierarchy (buildBvh).
function packCarBlas({ body, livery, detail, ink, tree }) {
  const ix = body.indices, p = body.positions, N = body.normals, uv = body.uvs, n = ix.length / 3;
  if (n > CAR_BLAS_LIMIT) throw new RangeError('Car reflection BLAS exceeds its triangle budget');
  const f = new Float32Array(n * 16), u = new Uint32Array(f.buffer);
  for (let t = 0; t < n; t++) {
    const a = ix[t * 3] * 3, b = ix[t * 3 + 1] * 3, c = ix[t * 3 + 2] * 3, o = t * 16;
    f[o] = p[a]; f[o + 1] = p[a + 1]; f[o + 2] = p[a + 2]; u[o + 3] = body.zones[ix[t * 3]];
    f[o + 4] = p[b] - p[a]; f[o + 5] = p[b + 1] - p[a + 1]; f[o + 6] = p[b + 2] - p[a + 2];
    f[o + 8] = p[c] - p[a]; f[o + 9] = p[c + 1] - p[a + 1]; f[o + 10] = p[c + 2] - p[a + 2];
    f[o + 15] = panelGrid(p, a, b, c);
    const zone = u[o + 3] & 0xff;
    if (N) { u[o + 7] = octWord(N, a); u[o + 11] = octWord(N, b); u[o + 12] = octWord(N, c); }
    if (ink && zone === ZONE.PAINT) u[o + 13] = (255 << (8 * ink(...[0, 1, 2].map((k) => (p[a + k] + p[b + k] + p[c + k]) / 3)))) >>> 0;
    else if (uv && livery && zone === ZONE.PAINT) u[o + 13] = texelAt(livery, uv, a / 3, b / 3, c / 3);
    if (uv && detail && (zone === ZONE.TEX || zone === ZONE.TEXMETAL)) u[o + 14] = texelAt(detail, uv, a / 3, b / 3, c / 3);
  }
  return finish(pack(f, u, n, tree));
}

export { pack, packCarBlas };
