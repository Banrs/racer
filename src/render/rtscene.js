// Ray-tracing scene for reflections. WebGPU has no hardware ray tracing, so the acceleration structure is built here
// on the CPU and walked in a compute shader (ssr.js): the built venue (barriers, stands, buildings, boards) as one
// bounding-volume hierarchy per circuit, and one body hierarchy per car model.
//
// Triangle record, 4 x vec4f:  [p0.xyz, bits]  [p1 - p0, uv0.x]  [p2 - p0, uv0.y]  [uv1.xy, uv2.xy]
//   bits (u32) = material | tint.r << 8 | tint.g << 16 | tint.b << 24   (venue: SM id and vertex tint; car: ZONE id)
// Node record, 2 x vec4f:      [min.xyz, left child or first triangle]  [max.xyz, triangle count (0 = inner node)]
//   the two children of an inner node sit side by side: left, left + 1.
import { storageBuffer } from '../gpu/device.js';
import { SM } from './static.js';

// See-through or cut-out materials stay out of the hierarchy: a ray would stop at their whole card.
const SKIP = new Set([SM.FENCE, SM.SCREENGLASS, SM.SEATBACK, SM.SEATPAN, SM.FIGURE, SM.CLOTH, SM.PERSON]);
const LEAF = 4, LEAF_MAX = 8, BINS = 12;
const MIN_WIDTH = 0.025;        // metres: narrower triangles are left out of the venue hierarchy

// Binned surface-area-heuristic build over n boxes (bmin / bmax: 3 floats each). Returns the node records and the
// order in which the leaves reference the primitives.
function buildBvh(n, bmin, bmax) {
  const order = new Uint32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  const buf = new ArrayBuffer(Math.max(2 * n, 2) * 32), nf = new Float32Array(buf), nu = new Uint32Array(buf);
  const cx = new Float32Array(n), cy = new Float32Array(n), cz = new Float32Array(n);
  for (let i = 0; i < n; i++) { cx[i] = (bmin[i * 3] + bmax[i * 3]) * 0.5; cy[i] = (bmin[i * 3 + 1] + bmax[i * 3 + 1]) * 0.5; cz[i] = (bmin[i * 3 + 2] + bmax[i * 3 + 2]) * 0.5; }
  const bc = new Uint32Array(BINS), b0 = new Float32Array(BINS * 3), b1 = new Float32Array(BINS * 3);
  const la = new Float32Array(BINS), ln = new Uint32Array(BINS);
  const area = (x0, y0, z0, x1, y1, z1) => { const dx = x1 - x0, dy = y1 - y0, dz = z1 - z0; return dx * dy + dy * dz + dz * dx; };
  let used = 1;
  const stack = [0, 0, n];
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
    let mid = -1;
    if (count > LEAF) {
      let ext = c1x - c0x, cmin = c0x, C = cx;
      if (c1y - c0y > ext) { ext = c1y - c0y; cmin = c0y; C = cy; }
      if (c1z - c0z > ext) { ext = c1z - c0z; cmin = c0z; C = cz; }
      if (ext > 1e-7) {
        bc.fill(0); b0.fill(Infinity); b1.fill(-Infinity);
        const scale = BINS / ext;
        for (let i = start; i < end; i++) {
          const t = order[i], o = t * 3, b = Math.min(BINS - 1, ((C[t] - cmin) * scale) | 0), q = b * 3;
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
        let best = Infinity, split = -1;
        for (let s = BINS - 1; s > 0; s--) {
          const q = s * 3;
          if (bc[s]) { ax = Math.min(ax, b0[q]); ay = Math.min(ay, b0[q + 1]); az = Math.min(az, b0[q + 2]); bx = Math.max(bx, b1[q]); by = Math.max(by, b1[q + 1]); bz = Math.max(bz, b1[q + 2]); }
          cnt += bc[s];
          if (!cnt || !ln[s - 1]) continue;
          const cost = la[s - 1] * ln[s - 1] + area(ax, ay, az, bx, by, bz) * cnt;
          if (cost < best) { best = cost; split = s; }
        }
        if (split > 0 && (count > LEAF_MAX || best < count * area(x0, y0, z0, x1, y1, z1))) {
          let i = start, j = end - 1;
          while (i <= j) {
            const t = order[i];
            if (Math.min(BINS - 1, ((C[t] - cmin) * scale) | 0) < split) i++;
            else { order[i] = order[j]; order[j] = t; j--; }
          }
          mid = i;
        }
      }
      // everything piled on one spot, or no plane worth taking on a large node: halve it as it lies
      if (mid < 0 && count > LEAF_MAX) mid = start + (count >> 1);
    }
    if (mid <= start || mid >= end) { nu[no + 3] = start; nu[no + 7] = count; }
    else {
      const l = used; used += 2;
      nu[no + 3] = l; nu[no + 7] = 0;
      stack.push(l, start, mid - start, l + 1, mid, end - mid);
    }
  }
  return { nodes: new Float32Array(buf, 0, used * 8), nodeCount: used, order };
}

// Triangle records (f: floats, u: the same memory as u32) -> records in leaf order + node records.
function pack(f, u, n) {
  if (n === 0) { n = 1; f = new Float32Array(16); u = new Uint32Array(f.buffer); }      // one empty triangle: never hit
  const bmin = new Float32Array(n * 3), bmax = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const o = i * 16;
    for (let k = 0; k < 3; k++) {
      const a = f[o + k], b = a + f[o + 4 + k], c = a + f[o + 8 + k];
      bmin[i * 3 + k] = Math.min(a, b, c); bmax[i * 3 + k] = Math.max(a, b, c);
    }
  }
  const { nodes, nodeCount, order } = buildBvh(n, bmin, bmax);
  const tris = new Float32Array(n * 16), tu = new Uint32Array(tris.buffer);
  for (let i = 0; i < n; i++) tu.set(u.subarray(order[i] * 16, order[i] * 16 + 16), i * 16);      // as bits: the packed word is not a float
  return { tris, nodes, nodeCount, triCount: n };
}

// The venue of one circuit. StaticScene.add() feeds it every mesh on its way to the GPU; build() once all are in.
class RtScene {
  constructor() { this.count = 0; this._cap = 1 << 15; this._f = new Float32Array(this._cap * 16); this._u = new Uint32Array(this._f.buffer); }
  // mb: MeshBuilder with world-space geometry in the standard vertex layout
  addMesh(mb) {
    const f = mb.f32, u8 = mb.u8, idx = mb.idx;
    for (let t = 0; t < mb.icount; t += 3) {
      const a = idx[t], b = idx[t + 1], c = idx[t + 2], m = u8[a * 32 + 31];
      if (SKIP.has(m)) continue;
      const A = a * 8, B = b * 8, C = c * 8;
      // slivers (bolts, plate edges, the lips of a rail) are narrower than a reflected pixel ever is: twice the area
      // over the longest edge is the width of the triangle
      {
        const ux = f[B] - f[A], uy = f[B + 1] - f[A + 1], uz = f[B + 2] - f[A + 2], vx = f[C] - f[A], vy = f[C + 1] - f[A + 1], vz = f[C + 2] - f[A + 2];
        const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        const wx = vx - ux, wy = vy - uy, wz = vz - uz;
        const e2 = Math.max(ux * ux + uy * uy + uz * uz, vx * vx + vy * vy + vz * vz, wx * wx + wy * wy + wz * wz);
        if (nx * nx + ny * ny + nz * nz < MIN_WIDTH * MIN_WIDTH * e2) continue;
      }
      if (this.count === this._cap) {
        this._cap *= 2;
        const nf = new Float32Array(this._cap * 16), nu = new Uint32Array(nf.buffer);
        nu.set(this._u); this._f = nf; this._u = nu;
      }
      const d = this._f, o = this.count * 16;
      d[o] = f[A]; d[o + 1] = f[A + 1]; d[o + 2] = f[A + 2];
      this._u[o + 3] = (m | (u8[a * 32 + 28] << 8) | (u8[a * 32 + 29] << 16) | (u8[a * 32 + 30] << 24)) >>> 0;
      d[o + 4] = f[B] - f[A]; d[o + 5] = f[B + 1] - f[A + 1]; d[o + 6] = f[B + 2] - f[A + 2]; d[o + 7] = f[A + 5];
      d[o + 8] = f[C] - f[A]; d[o + 9] = f[C + 1] - f[A + 1]; d[o + 10] = f[C + 2] - f[A + 2]; d[o + 11] = f[A + 6];
      d[o + 12] = f[B + 5]; d[o + 13] = f[B + 6]; d[o + 14] = f[C + 5]; d[o + 15] = f[C + 6];
      this.count++;
    }
  }
  build() {
    const t0 = performance.now();
    const p = pack(this._f, this._u, this.count);
    this.tris = storageBuffer('rt-tris', p.tris);
    this.nodes = storageBuffer('rt-nodes', p.nodes);
    this.triCount = p.triCount; this.nodeCount = p.nodeCount;
    this._f = this._u = null;
    this.buildMs = Math.round(performance.now() - t0);
    return this;
  }
}

const CAR_BLAS_LIMIT = 60000;

// Model-space body geometry. Cars passes the mid LOD so build and trace costs stay bounded.
function packCarBlas(body) {
  const ix = body.indices, p = body.positions, n = ix.length / 3;
  if (n > CAR_BLAS_LIMIT) throw new RangeError('Car reflection BLAS exceeds its triangle budget');
  const f = new Float32Array(n * 16), u = new Uint32Array(f.buffer);
  for (let t = 0; t < n; t++) {
    const a = ix[t * 3] * 3, b = ix[t * 3 + 1] * 3, c = ix[t * 3 + 2] * 3, o = t * 16;
    f[o] = p[a]; f[o + 1] = p[a + 1]; f[o + 2] = p[a + 2]; u[o + 3] = body.zones[ix[t * 3]];
    f[o + 4] = p[b] - p[a]; f[o + 5] = p[b + 1] - p[a + 1]; f[o + 6] = p[b + 2] - p[a + 2];
    f[o + 8] = p[c] - p[a]; f[o + 9] = p[c + 1] - p[a + 1]; f[o + 10] = p[c + 2] - p[a + 2];
  }
  return pack(f, u, n);
}

// Store every model's hierarchy in one binding. Nodes come first, then triangles, with leaf
// and child indices rebased so the tracer can use the same traversal for every model.
function packCarAtlas(bodies) {
  const models = bodies.map(packCarBlas);
  const roots = new Uint32Array(models.length);
  const triBase = models.reduce((sum, model) => sum + model.nodeCount * 2, 0);
  const triCount = models.reduce((sum, model) => sum + model.triCount, 0);
  const data = new Float32Array(triBase * 4 + triCount * 16), bits = new Uint32Array(data.buffer);
  let node = 0, tri = 0;
  for (let i = 0; i < models.length; i++) {
    const model = models[i];
    roots[i] = node;
    bits.set(new Uint32Array(model.nodes.buffer, model.nodes.byteOffset, model.nodes.length), node * 8);
    bits.set(new Uint32Array(model.tris.buffer), triBase * 4 + tri * 16);
    for (let j = node; j < node + model.nodeCount; j++) bits[j * 8 + 3] += bits[j * 8 + 7] ? tri : node;
    node += model.nodeCount;
    tri += model.triCount;
  }
  return { data, roots, triBase, triCount };
}

function buildCarBlas(bodies) {
  const atlas = packCarAtlas(bodies);
  return { ...atlas, data: storageBuffer('rt-car-blas', atlas.data) };
}

// WGSL: nearest hit of a ray with one hierarchy. `nodes` / `tris` name the storage arrays (array<vec4f>).
const WGSL_RT_COMMON = /* wgsl */`
struct RtHit { t: f32, tri: i32, u: f32, v: f32 }
fn rtInv(rd: vec3f) -> vec3f { return 1.0 / select(rd, vec3f(1e-9), abs(rd) < vec3f(1e-9)); }
// entry distance into a box, or 1e30 when the ray misses it before tMax
fn rtBox(ro: vec3f, inv: vec3f, bmin: vec3f, bmax: vec3f, tMax: f32) -> f32 {
  let t0 = (bmin - ro) * inv; let t1 = (bmax - ro) * inv;
  let tn = min(t0, t1); let tf = max(t0, t1);
  let n = max(max(tn.x, tn.y), max(tn.z, 0.0)); let f = min(min(tf.x, tf.y), min(tf.z, tMax));
  return select(1e30, n, n <= f);
}`;
// any = true: an occlusion test. It returns the first hit it meets (not the nearest), which answers "is anything in
// the way" exactly while skipping the rest of the walk.
const rtTraceWgsl = (name, nodes, tris, packed = false, any = false) => /* wgsl */`
fn ${name}(ro: vec3f, rd: vec3f, tMax: f32${packed ? ', root: u32, triBase: u32' : ''}) -> RtHit {
  var hit = RtHit(tMax, -1, 0.0, 0.0);
  let inv = rtInv(rd);
  var node = ${packed ? 'root' : '0u'};
  if (rtBox(ro, inv, ${nodes}[node * 2u].xyz, ${nodes}[node * 2u + 1u].xyz, tMax) >= 1e30) { return hit; }
  var stack: array<u32, 32>;
  var sp = 0;
  for (var it = 0; it < 384; it++) {
    let n0 = ${nodes}[node * 2u]; let n1 = ${nodes}[node * 2u + 1u];
    let cnt = bitcast<u32>(n1.w); let lf = bitcast<u32>(n0.w);
    if (cnt > 0u) {
      for (var i = 0u; i < cnt; i++) {
        let b = ${packed ? 'triBase + ' : ''}(lf + i) * 4u;
        let e1 = ${tris}[b + 1u].xyz; let e2 = ${tris}[b + 2u].xyz;
        let pv = cross(rd, e2); let det = dot(e1, pv);
        if (abs(det) < 1e-12) { continue; }
        let idet = 1.0 / det; let tv = ro - ${tris}[b].xyz;
        let u = dot(tv, pv) * idet;
        if (u < 0.0 || u > 1.0) { continue; }
        let qv = cross(tv, e1); let v = dot(rd, qv) * idet;
        if (v < 0.0 || u + v > 1.0) { continue; }
        let t = dot(e2, qv) * idet;
        if (t > 1e-4 && t < hit.t) { hit = RtHit(t, i32(lf + i), u, v);${any ? ' return hit;' : ''} }
      }
      if (sp == 0) { break; }
      sp--; node = stack[sp];
    } else {
      let da = rtBox(ro, inv, ${nodes}[lf * 2u].xyz, ${nodes}[lf * 2u + 1u].xyz, hit.t);
      let db = rtBox(ro, inv, ${nodes}[lf * 2u + 2u].xyz, ${nodes}[lf * 2u + 3u].xyz, hit.t);
      if (da >= 1e30 && db >= 1e30) {
        if (sp == 0) { break; }
        sp--; node = stack[sp];
      } else if (da <= db) {
        if (db < 1e30 && sp < 32) { stack[sp] = lf + 1u; sp++; }
        node = lf;
      } else {
        if (da < 1e30 && sp < 32) { stack[sp] = lf; sp++; }
        node = lf + 1u;
      }
    }
  }
  return hit;
}`;

export { RtScene, CAR_BLAS_LIMIT, buildCarBlas, WGSL_RT_COMMON, rtTraceWgsl };
