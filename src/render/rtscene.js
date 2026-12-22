// Ray-tracing scene for reflections. WebGPU has no hardware ray tracing, so the acceleration structure is built here
// on the CPU and walked in a compute shader (ssr.js): the built venue (barriers, stands, buildings, boards) as one
// bounding-volume hierarchy per circuit, and one body hierarchy per car model.
//
// Triangle record, 4 x vec4f:  [p0.xyz, bits]  [p1 - p0, uv0.x]  [p2 - p0, uv0.y]  [uv1.xy, uv2.xy]
//   bits (u32) = material | tint.r << 8 | tint.g << 16 | tint.b << 24   (venue: SM id and vertex tint; car: ZONE id)
// Node record, 2 x vec4f:      [min.xyz, left child or first triangle]  [max.xyz, triangle count (0 = inner node)]
//   the two children of an inner node sit side by side: left, left + 1.
import { storageBuffer } from '../gpu/device.js';
import { SM, WGSL_BELT } from './static.js';

// See-through or cut-out materials stay out of the hierarchy: a ray would stop at their whole card.
const SKIP = new Set([SM.FENCE, SM.PANE, SM.SEATBACK, SM.SEATPAN, SM.FIGURE, SM.CLOTH, SM.FLAG, SM.PERSON]);
const LEAF = 4, LEAF_MAX = 8, BINS = 16;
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
      // the cheapest plane over all three axes (binned SAH as in Wald, "On fast Construction of SAH-based Bounding
      // Volume Hierarchies", 2007, which bins every axis; the longest axis alone missed the better plane in a car's
      // cabin and among the stands, where the geometry is layered across the long axis)
      let best = Infinity, split = -1, C = cx, cmin = 0, scale = 0;
      const lo = [c0x, c0y, c0z], hi = [c1x, c1y, c1z], CS = [cx, cy, cz];
      for (let axis = 0; axis < 3; axis++) {
        const ext = hi[axis] - lo[axis];
        if (!(ext > 1e-7)) continue;
        const A = CS[axis], amin = lo[axis], sc = BINS / ext;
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
          if (cost < best) { best = cost; split = s; C = A; cmin = amin; scale = sc; }
        }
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
  // One buffer holds the nodes and then the triangles (a shader stage may bind only eight storage buffers, and the
  // world tracer in ssr.js needs every one of them): `scene` binds it whole, with the first triangle at vec4 index
  // triBase (on a 256-byte boundary, should a part ever be bound on its own).
  build() {
    const p = pack(this._f, this._u, this.count);
    const nodeVec4 = Math.ceil(p.nodes.length / 4 / 16) * 16;
    const data = new Uint32Array(nodeVec4 * 4 + p.tris.length);
    data.set(new Uint32Array(p.nodes.buffer, p.nodes.byteOffset, p.nodes.length));
    data.set(new Uint32Array(p.tris.buffer), nodeVec4 * 4);
    this.scene = storageBuffer('rt-scene', data);
    this.triBase = nodeVec4;
    this._f = this._u = null;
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
function buildCarBlas(bodies) {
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
  // Local model-space bounding box of each body hierarchy (the root node).
  const bounds = models.map((model) => new Float32Array([model.nodes[0], model.nodes[1], model.nodes[2], model.nodes[4], model.nodes[5], model.nodes[6]]));
  return { data: storageBuffer('rt-car-blas', data), roots, triBase, bounds };
}

// WGSL shared by the tracers that walk the world (ssr.js: reflections and Ultra's diffuse rays; ddgi.js: the probes):
// the land, the forest, the sky and the venue's materials as a ray meets them. The including shader declares view,
// ff (FarU), heightNear, nearInfo, forestMask, domeTex, signTex, lin, rep, and skyRad / domeUV (atmosphere.js).
const WGSL_WORLD = /* wgsl */`
// The land around the circuit as a height field (the near height map, which follows the track surface).
fn nearUV(xz: vec2f) -> vec2f { return (xz - ff.nearOrigin) / ff.nearSize; }
fn groundHFast(xz: vec2f) -> f32 {
  let res = vec2f(textureDimensions(heightNear));
  let i = clamp(vec2i(nearUV(xz) * res), vec2i(0), vec2i(res) - 1);
  return textureLoad(heightNear, i, 0).r;
}
// Bilinear height at a near-map uv (res: the map's size, m: its last texel).
fn groundHAtUV(uv: vec2f, res: vec2f, m: vec2i) -> f32 {
  let f = uv * res - 0.5;
  let i = vec2i(floor(f)); let w = f - floor(f);
  let h00 = textureLoad(heightNear, clamp(i, vec2i(0), m), 0).r;
  let h10 = textureLoad(heightNear, clamp(i + vec2i(1, 0), vec2i(0), m), 0).r;
  let h01 = textureLoad(heightNear, clamp(i + vec2i(0, 1), vec2i(0), m), 0).r;
  let h11 = textureLoad(heightNear, clamp(i + vec2i(1, 1), vec2i(0), m), 0).r;
  return mix(mix(h00, h10, w.x), mix(h01, h11, w.x), w.y);
}
fn groundH(xz: vec2f) -> f32 {
  let res = vec2f(textureDimensions(heightNear));
  return groundHAtUV(nearUV(xz), res, vec2i(res) - 1);
}
// Distance along the ray to the ground, or -1. Rays heading down close in on the surface like Newton steps; rays
// heading up (off the road, toward a bank or a crest) march with growing steps and need the land to rise clearly
// above them, so the few centimetres between the height map and the road mesh never read as a hit. h0: the height
// map at ro (groundHFast); top: a bound on the land's height, above which a rising ray stops.
fn traceGround(ro: vec3f, rd: vec3f, tMax: f32, top: f32, h0: f32) -> f32 {
  let down = rd.y < -0.02;
  let bias = select(0.3, 0.02, down);
  var t = 0.0; var pt = 0.0;
  let res = vec2f(textureDimensions(heightNear));
  let m = vec2i(res) - 1;
  var pd = ro.y - h0;
  if (pd < -0.3) { return -1.0; }
  if (rd.y > 0.90 && pd > 4.0) { return -1.0; }
  pd = max(pd, 0.01);
  for (var i = 0; i < 18; i++) {
    let adv = select(max(1.0, t * 0.35 + pd * 0.5), clamp(pd / -rd.y * 0.92, 0.25, 80.0), down);
    t += adv;
    if (t > tMax) { return -1.0; }
    let q = ro + rd * t;
    if (rd.y >= 0.0 && q.y > top) { return -1.0; }
    let uv = nearUV(q.xz);
    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return -1.0; }
    let d = q.y - textureLoad(heightNear, clamp(vec2i(uv * res), vec2i(0), m), 0).r;
    if (d < bias) {
      let pq = ro + rd * pt;
      let pdb = max(pq.y - groundHAtUV(nearUV(pq.xz), res, m), bias);
      // pdb clamped to bias means the start was already inside the band: the mix is pt.
      if (pdb <= bias) { return pt; }
      let db = q.y - groundHAtUV(uv, res, m);
      return mix(pt, t, sat((pdb - bias) / max(pdb - db, 1e-4)));
    }
    pt = t; pd = d;
  }
  return -1.0;
}
// The sky a ray escapes to: the sky-view table and the cloud panorama (no sun disc: the highlight of the sun itself
// belongs to the direct lighting).
fn skyAt(dir: vec3f) -> vec3f {
  let d = normalize(vec3f(dir.x, max(dir.y, 0.004), dir.z));
  let s = skyRad(d);
  let c = textureSampleLevel(domeTex, rep, domeUV(d), 0.0);
  return s * c.a + c.rgb;
}
// Ambient where no probe answers: the sky toward the normal (skyN), and for what faces down a tenth of the light on the
// level ground about it (up: the zenith's irradiance / pi).
fn openAmbient(skyN: vec3f, up: vec3f, N: vec3f) -> vec3f {
  return skyN * 0.85 + vec3f(0.1) * (view.sunColor.rgb * max(view.sunDir.y, 0.0) / PI + up) * sat(0.5 - 0.5 * N.y);
}
// What a ray that meets the lake sends back: the water's own colour and the sky mirrored, by Schlick's Fresnel (f0 0.02).
fn lakeRad(rd: vec3f, up: vec3f) -> vec3f {
  let m = 1.0 - max(-rd.y, 0.0);
  return mix(vec3f(0.012, 0.035, 0.04) * up, skyAt(vec3f(rd.x, -rd.y, rd.z)), 0.02 + 0.98 * (m * m * m * m * m));
}
// The forest's own light, from the sky and a share of the sun in the crowns' outer layer (up: zenith irradiance / pi).
fn canopyRad(up: vec3f) -> vec3f {
  return vec3f(0.05, 0.085, 0.032) * (up + view.sunColor.rgb * (max(view.sunDir.y, 0.0) * view.sunDir.w * 0.3 / PI));
}
// The forest is not in the venue's hierarchy: near the circuit it is a volume over the forest mask, from a few metres
// above the ground to the crowns' tops, that a ray crosses with an extinction of about 0.08 per metre (a gap between
// trunks every dozen metres or so). Returns the share of the ray that passes it within tEnd.
fn canopyPass(ro: vec3f, rd: vec3f, tEnd: f32) -> f32 {
  let tE = min(tEnd, 90.0);
  let dt = tE / 10.0;
  var od = 0.0;
  for (var i = 0; i < 10; i++) {
    let q = ro + rd * ((f32(i) + 0.5) * dt);
    let uv = nearUV(q.xz);
    if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0))) { continue; }
    let f = textureSampleLevel(forestMask, lin, uv, 0.0).r;
    if (f <= 0.001) { continue; }
    let h = q.y - groundHFast(q.xz);
    if (h <= 0.5 || h >= 28.0) { continue; }
    od += f * smoothstep(0.5, 3.0, h) * (1.0 - smoothstep(20.0, 28.0, h)) * dt;
    if (od > 55.0) { break; }
  }
  return exp(-od * 0.065);
}
// The ground's albedo at a hit: asphalt on the track (darkened as it soaks), grass beside it, darker under the trees.
fn groundAlbedo(hp: vec3f) -> vec3f {
  let dims = vec2f(textureDimensions(nearInfo));
  let info = textureLoad(nearInfo, clamp(vec2i(nearUV(hp.xz) * dims), vec2i(0), vec2i(dims) - 1), 0);
  let wood = textureSampleLevel(forestMask, lin, nearUV(hp.xz), 0.0).r;
  let ga = mix(vec3f(0.055, 0.08, 0.03), vec3f(0.02, 0.035, 0.016), wood);
  return mix(vec3f(0.075, 0.075, 0.078) * mix(1.0, 0.6, sat(view.misc.w * 1.6)), ga, smoothstep(-0.2, 0.4, info.x));
}
// Average colour (alb), glow (emis) and sheen (f0) of each static material at a venue triangle: static.js draws the
// detail, a ray needs the tone. bits: the triangle's packed word (material, tint); uv: interpolated (boards, lamps);
// lamps: whether a lamp's own emitter glows (the probes leave it out: its light reaches every surface through the lamp
// list already).
${WGSL_BELT}
struct VenueMat { alb: vec3f, emis: vec3f, f0: f32 }
fn venueMaterial(bits: u32, uv: vec2f, lamps: bool) -> VenueMat {
  let m = i32(bits & 0xffu);
  let tint = vec3f(f32((bits >> 8u) & 0xffu), f32((bits >> 16u) & 0xffu), f32((bits >> 24u) & 0xffu)) / 255.0;
  let dusk = smoothstep(0.11, 0.015, view.fog.w);          // (the sun's own elevation: at night the light is the moon)
  var alb = tint; var emis = vec3f(0.0); var f0 = 0.0;
  if (m == ${SM.CONCRETE}) { alb = vec3f(0.325, 0.32, 0.305) * tint; }
  else if (m == ${SM.BARRIER} || m == ${SM.PIT}) { alb = vec3f(0.5); }
  else if (m == ${SM.GALV}) { alb = vec3f(0.3) * tint; f0 = 0.5; }
  else if (m == ${SM.RAIL}) { alb = vec3f(0.3) * tint; f0 = 0.45; }
  else if (m == ${SM.WOOD}) { alb = vec3f(0.22, 0.14, 0.075) * tint; }
  else if (m == ${SM.BELT}) { alb = beltTint(tint, uv.x) * 0.75; }
  else if (m == ${SM.CLAD} || m == ${SM.ROOF}) { alb = tint * 0.94; f0 = 0.04; }
  else if (m == ${SM.DECK}) { alb = tint * 0.85; }
  else if (m == ${SM.SHUTTER}) { alb = tint * 0.85; f0 = 0.08; }
  else if (m == ${SM.GLASS}) { alb = vec3f(0.014); f0 = 0.04; emis = vec3f(0.9, 0.75, 0.55) * 150.0 * dusk; }
  else if (m == ${SM.LAMP}) { if (lamps) { emis = tint * uv.x * mix(dusk, 1.0, step(0.5, uv.y)); } else { alb = vec3f(0.3); } }
  else if (m == ${SM.SCREEN}) { alb = vec3f(0.02); if (lamps) { emis = vec3f(0.09, 0.11, 0.13) * 260.0; } }
  else if (m == ${SM.MATRIX}) {
    let flag = view.prevDt.y;                                               // (as static.js)
    alb = vec3f(0.014);
    if (lamps && (flag < -0.5 || (flag > 0.5 && fract(view.camPos.w * 2.0) < 0.5))) { emis = select(vec3f(0.008, 1.0, 0.105), vec3f(1.0, 0.49, 0.008), flag > 0.5) * 0.454 * mix(14500.0, 3200.0, dusk); }
  }
  else if (m == ${SM.SIGN}) { alb = textureSampleLevel(signTex, lin, uv, 2.0).rgb * tint; emis = alb * dusk * 24.0; }
  else if (m == ${SM.LED}) { let lc = textureSampleLevel(signTex, lin, uv, 2.0).rgb * tint; alb = lc * select(0.85, 0.12, view.venue.x > 0.0); emis = lc * view.venue.x; }
  else if (m == ${SM.ASPHALT}) { alb = vec3f(0.07) * tint; }
  else if (m == ${SM.CURTAIN}) { alb = vec3f(0.08); f0 = 0.04; emis = vec3f(0.09, 0.07, 0.05) * mix(30.0, 370.0, dusk); }
  else if (m == ${SM.SOFFIT} || m == ${SM.WING}) { alb = tint * 0.95; }
  // (fabric: an eighth of the sun on it leaves the other side, static.js)
  else if (m == ${SM.MEMBRANE}) { alb = tint * 0.95; emis = view.sunColor.rgb * (0.125 / PI * max(view.sunDir.y, 0.0) * view.sunDir.w * (1.0 - dusk)); }
  return VenueMat(alb, emis, f0);
}`;

// WGSL: nearest hit of a ray with one hierarchy. rtTraceWgsl's `buf` names the storage array (array<vec4f>) that holds
// the nodes from `root` on and the triangles from `triBase` on.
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
// A binary tree has at most two nodes per triangle. At 32 bytes/node
// plus 64 bytes/triangle the 1 GiB binding limit implies < 2^24 nodes,
// including when several models share a buffer. Save the (positive)
// entry distance's IEEE exponent in the remaining byte. Only equal
// exponents need another box test when the closest hit moves inward.
// The any-hit test never shortens its ray and needs only the index.
// exitWithin (m): back faces nearer than this are passed through. A ray that starts on a car's drawn surface is
// traced against the car's reduced mesh, which lies a centimetre or two off the drawn one: where it lies outside,
// the ray starts inside it and its first hit is the inside of the very panel it left, at once. Which pixels do
// depends on the sub-pixel jitter, so the paint's reflection changed pattern from frame to frame.
const rtTraceWgsl = (name, buf, any = false, exitWithin = 0) => /* wgsl */`
fn ${name}(ro: vec3f, rd: vec3f, tMax: f32, root: u32, triBase: u32) -> RtHit {
  var hit = RtHit(tMax, -1, 0.0, 0.0);
  let inv = rtInv(rd);
  var node = root;
  if (rtBox(ro, inv, ${buf}[node * 2u].xyz, ${buf}[node * 2u + 1u].xyz, tMax) >= 1e30) { return hit; }
  var stack: array<u32, 32>;
  var sp = 0;
  for (var it = 0; it < 384; it++) {
    let n0 = ${buf}[node * 2u]; let n1 = ${buf}[node * 2u + 1u];
    let cnt = bitcast<u32>(n1.w); let lf = bitcast<u32>(n0.w);
    if (cnt > 0u) {
      for (var i = 0u; i < cnt; i++) {
        let b = triBase + (lf + i) * 4u;
        let e1 = ${buf}[b + 1u].xyz; let e2 = ${buf}[b + 2u].xyz;
        let pv = cross(rd, e2); let det = dot(e1, pv);
        // Combine the rejection tests so adjacent SIMD lanes stay together.
        // Degenerate triangles still need a finite reciprocal before rejection.
        let parallel = abs(det) < 1e-12;
        let idet = 1.0 / select(det, 1.0, parallel); let tv = ro - ${buf}[b].xyz;
        let u = dot(tv, pv) * idet;
        let qv = cross(tv, e1); let v = dot(rd, qv) * idet;
        if (parallel | (u < 0.0) | (u > 1.0) | (v < 0.0) | (u + v > 1.0)) { continue; }
        let t = dot(e2, qv) * idet;
        if (t > 1e-4 && t < hit.t${exitWithin > 0 ? ` && (det > 0.0 || t > ${exitWithin.toFixed(3)})` : ''}) { hit = RtHit(t, i32(lf + i), u, v);${any ? ' return hit;' : ''} }
      }
    } else {
      let da = rtBox(ro, inv, ${buf}[lf * 2u].xyz, ${buf}[lf * 2u + 1u].xyz, hit.t);
      let db = rtBox(ro, inv, ${buf}[lf * 2u + 2u].xyz, ${buf}[lf * 2u + 3u].xyz, hit.t);
      if (min(da, db) < 1e30) {
        let left = da <= db;
        let far = max(da, db);
        if (far < hit.t && sp < 32) {
          stack[sp] = select(lf, lf + 1u, left)${any ? '' : ' | ((bitcast<u32>(far) << 1u) & 0xff000000u)'};
          sp++;
        }
        node = select(lf + 1u, lf, left);
        continue;
      }
    }
    ${any ? `if (sp == 0) { break; }
    sp--;
    node = stack[sp];` : `var found = false;
    if (hit.t == tMax) {
      if (sp > 0) { sp--; node = stack[sp] & 0xffffffu; found = true; }
    } else {
      let closest = (bitcast<u32>(hit.t) << 1u) & 0xff000000u;
      while (sp > 0) {
        sp--;
        let entry = stack[sp];
        let e = entry & 0xff000000u;
        if (e <= closest) {
          let candidate = entry & 0xffffffu;
          if (e < closest || rtBox(ro, inv, ${buf}[candidate * 2u].xyz, ${buf}[candidate * 2u + 1u].xyz, hit.t) < hit.t) {
            node = candidate; found = true; break;
          }
        }
      }
    }
    if (!found) { break; }`}
  }
  return hit;
}`;

export { RtScene, buildCarBlas, WGSL_RT_COMMON, WGSL_WORLD, rtTraceWgsl };
