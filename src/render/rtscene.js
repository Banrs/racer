// The CPU builds a BVH per venue and car model for ssr.js and ddgi.js.
// A venue triangle fits three vec4s: [p0, SM | RGB8] [p1−p0, UV offset] [p2−p0, 0]. Only materials
// that read coordinates have a UV record. Cars use four vec4s (bvh.js), including normals and livery.
// GPU nodes end in (count << 27) | first. Zero count selects adjacent children first and first+1.
// A venue node stores float bounds. A car node stores two outward-rounded 16-bit bounds per axis.
import { gpu, storageBuffer } from '../gpu/device.js';
import { SM, WGSL_VENUE_DETAIL } from './static.js';
import { AERO_CHANNELS, ZONE } from '../world/carslot.js';
import { finish } from '../core/pieces.js';
import { pack, packCarBlas } from './bvh.js';

// See-through or cut-out materials stay out of the hierarchy: a ray would stop at their whole card.
const SKIP = new Set([SM.FENCE, SM.PANE, SM.SEATBACK, SM.SEATPAN, SM.FIGURE, SM.CLOTH, SM.FLAG, SM.PERSON]);
const UV = new Set([SM.LAMP, SM.LED, SM.SIGN, SM.BELT, SM.APRON]);
const MIN_WIDTH = 0.025;        // metres: narrower triangles are left out of the venue hierarchy

// Trees (8 floats per instance, trees.js) enter every cell touched by their crown.
// Header: [corner.xz, cell size, side count] and vec4u offsets to types, cells and trees.
// Each type holds [half width, mid, half height, 0] and 6 profile widths padded to 8.
// Cell = first tree << 8 | count. Tree = [xyz, type | scale*64 << 8 | tint << 16].
const TREE_CELL = 12;
function treeGrid({ types, trees, origin, size }) {
  const n = Math.max(1, Math.ceil(size / TREE_CELL)), count = trees.length / 8, cells = new Uint32Array(n * n);
  const reach = (k, visit) => {
    const o = k * 8, r = types[trees[o + 5]].rh * trees[o + 4];
    const at = (v, c) => Math.min(n - 1, Math.max(0, Math.floor((v - origin[c]) / TREE_CELL)));
    for (let j = at(trees[o + 2] - r, 1); j <= at(trees[o + 2] + r, 1); j++) for (let i = at(trees[o] - r, 0); i <= at(trees[o] + r, 0); i++) visit(j * n + i);
  };
  for (let k = 0; k < count; k++) reach(k, (c) => { cells[c]++; });
  let total = 0;
  const next = new Uint32Array(n * n);
  for (let c = 0; c < cells.length; c++) { const m = Math.min(cells[c], 255); next[c] = total; cells[c] = (total << 8 | m) >>> 0; total += m; }
  const typeAt = 2, cellAt = typeAt + types.length * 3, treeAt = cellAt + Math.ceil(cells.length / 4);
  const f = new Float32Array((treeAt + total) * 4), u = new Uint32Array(f.buffer);
  f.set([origin[0], origin[1], TREE_CELL, n]); u.set([typeAt, cellAt, treeAt, count], 4);
  types.forEach(({ rh, y0, y1, prof }, t) => f.set([rh * 1.03 + 0.05, (y0 + y1) / 2, (y1 - y0) / 2 * 1.03 + 0.05, 0, ...prof], (typeAt + t * 3) * 4));
  u.set(cells, cellAt * 4);
  for (let k = 0; k < count; k++) {
    const o = k * 8, bits = (trees[o + 5] | Math.min(255, Math.round(trees[o + 4] * 64)) << 8 | Math.round(Math.min(1, Math.max(0, trees[o + 7])) * 255) << 16) >>> 0;
    reach(k, (c) => {
      if (next[c] - (cells[c] >>> 8) >= (cells[c] & 255)) return;
      const d = (treeAt + next[c]++) * 4;
      f[d] = trees[o]; f[d + 1] = trees[o + 1]; f[d + 2] = trees[o + 2]; u[d + 3] = bits;
    });
  }
  return u;
}

// Keep the CPU tree in metres for the baker. Cars use an exact power-of-two step
// in model space, picked per axis. Round outwards so a thin panel cannot vanish.
function writeNodes(dst, { nodes, nodeCount }, node = 0, tri = 0, scale) {
  if (node + nodeCount > 1 << 24) throw new RangeError('BVH exceeds the 24-bit traversal index');
  const src = new Uint32Array(nodes.buffer, nodes.byteOffset, nodes.length);
  if (!scale) dst.set(src, node * 8);
  const stride = scale ? 4 : 8;
  for (let j = 0, k = node * stride; j < src.length; j += 8, k += stride) {
    if (scale) for (let a = 0; a < 3; a++) {
      const lo = Math.floor(nodes[j + a] * scale[a]) + 32768;
      const hi = Math.ceil(nodes[j + a + 4] * scale[a]) + 32768;
      dst[k + a] = lo | (hi << 16);
    }
    const count = src[j + 7], first = src[j + 3] + (count ? tri : node);
    if (count > 31 || first >= 1 << 27) throw new RangeError('Invalid BVH range');
    dst[k + stride - 1] = (count << 27) | first;
  }
}

// StaticScene.add feeds in the venue meshes. Build the hierarchy once all meshes are in.
class RtScene {
  constructor() { this.count = 0; this._cap = 1 << 15; this._f = new Float32Array(this._cap * 12); this._u = new Uint32Array(this._f.buffer); this._uv = []; }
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
        const nf = new Float32Array(this._cap * 12), nu = new Uint32Array(nf.buffer);
        nu.set(this._u); this._f = nf; this._u = nu;
      }
      const d = this._f, o = this.count * 12;
      d[o] = f[A]; d[o + 1] = f[A + 1]; d[o + 2] = f[A + 2];
      this._u[o + 3] = (m | (u8[a * 32 + 28] << 8) | (u8[a * 32 + 29] << 16) | (u8[a * 32 + 30] << 24)) >>> 0;
      d[o + 4] = f[B] - f[A]; d[o + 5] = f[B + 1] - f[A + 1]; d[o + 6] = f[B + 2] - f[A + 2];
      d[o + 8] = f[C] - f[A]; d[o + 9] = f[C + 1] - f[A + 1]; d[o + 10] = f[C + 2] - f[A + 2];
      if (UV.has(m)) {
        this._u[o + 7] = 1 + this._uv.length / 4;
        this._uv.push(f[A + 5], f[A + 6], f[B + 5], f[B + 6], f[C + 5], f[C + 6], 0, 0);
      }
      this.count++;
    }
  }
  // Eight storage bindings are already in use. Nodes, triangles, sparse UVs
  // and the tree grid share a buffer. All addresses count vec4s.
  build(standing, lamps) { return finish(this.building(standing, lamps)); }
  // (the same as a job: core/pieces.js)
  *building(standing, lamps = false) {
    const p = yield* pack(this._f, this._u, this.count, null, 12);
    this._f = this._u = null;
    const trees = standing?.trees.length ? treeGrid(standing) : new Uint32Array(0);
    const uv = this._uv, words = new Uint32Array(p.tris.buffer);
    this.triBase = Math.ceil(p.nodes.length / 64) * 16;
    const tex = this.triBase + p.tris.length / 4, end = tex + uv.length / 4;
    const grid = trees.length ? Math.ceil(end / 4) * 4 : end;      // exactly representable in a float uniform
    this.treeBase = trees.length ? grid : 0;
    if (lamps) this.lamps = [];
    for (let i = 7; i < p.tris.length; i += 12) {
      const rel = words[i] - 1;
      if (rel < 0) continue;
      words[i] = tex + rel;
      if (lamps && (words[i - 4] & 255) === SM.LAMP) {
        this.lamps.push({ at: (tex + rel) * 16, data: new Float32Array(uv.slice(rel * 4, rel * 4 + 6)) });
      }
    }
    this.scene = storageBuffer('rt-scene', grid * 16 + trees.byteLength, dest => {
      const data = new Uint32Array(dest);
      writeNodes(data, p);
      data.set(words, this.triBase * 4);
      new Float32Array(dest).set(uv, tex * 4);
      data.set(trees, grid * 4);
    });
    this._uv = null;
    return this;
  }
  // The lamps' light at level(their second coordinate) times what they were built with (build(standing, true)).
  dimLamps(level) {
    for (const { at, data } of this.lamps) {
      const k = level(data[1]), now = data.slice();
      now[0] *= k; now[2] *= k; now[4] *= k;
      gpu.device.queue.writeBuffer(this.scene, at, now);
    }
  }
}

// A model's lamps as patches a hand wide, by which they light its own body (ssr.js lensLight): 8 floats each, the middle
// and the zone, then the area times the normal and a factor. A rear lamp's factor turns the candelas it throws straight
// back (particles.js tailLampCd), all its lenses together, into the luminance that gives them; the others' is 1.
const LAMP_ZONES = [ZONE.HEADLIGHT, ZONE.DRL, ZONE.TAILLIGHT, ZONE.RAINLIGHT, ZONE.STATUSLED, ZONE.MIRRORLIGHT];
const PATCH = 0.14, PATCHES = 96;
function lampPatches({ positions: P, normals: N, zones: Z, indices: I }) {
  const cells = new Map(), back = {}, sides = {};
  for (let t = 0; t < I.length; t += 3) {
    const zone = Z[I[t]];
    if (!LAMP_ZONES.includes(zone)) continue;
    const [a, b, c] = [I[t] * 3, I[t + 1] * 3, I[t + 2] * 3], mid = [0, 1, 2].map((k) => (P[a + k] + P[b + k] + P[c + k]) / 3);
    const u = [0, 1, 2].map((k) => P[b + k] - P[a + k]), v = [0, 1, 2].map((k) => P[c + k] - P[a + k]);
    let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]].map((x) => x / 2);
    if (N && n[0] * N[a] + n[1] * N[a + 1] + n[2] * N[a + 2] < 0) n = n.map((x) => -x);
    const area = Math.hypot(...n);
    if (!(area > 0)) continue;
    // (faces turned different ways are patches of their own: added up, their light would cancel)
    const way = n.reduce((best, x, k) => (Math.abs(x) > Math.abs(n[best]) ? k : best), 0) * 2 + (n.some((x) => x > 0.57 * area) ? 1 : 0);
    const key = [zone, way, ...mid.map((x) => Math.round(x / PATCH))].join();
    const cell = cells.get(key) || cells.set(key, { zone, area: 0, mid: [0, 0, 0], n: [0, 0, 0] }).get(key);
    cell.area += area;
    for (let k = 0; k < 3; k++) { cell.mid[k] += mid[k] * area; cell.n[k] += n[k]; }
    back[zone] = (back[zone] || 0) + Math.max(0, n[2]);
    if (Math.abs(mid[0]) > 0.1) (sides[zone] ||= new Set()).add(Math.sign(mid[0]));
  }
  const factor = (zone) => (zone === ZONE.TAILLIGHT ? Math.max(1, sides[zone]?.size || 0) : 1) / Math.max(back[zone], 1e-3);
  return [...cells.values()].sort((a, b) => b.area - a.area).slice(0, PATCHES).map(({ zone, area, mid, n }) =>
    [...mid.map((x) => x / area), zone, ...n, zone === ZONE.TAILLIGHT || zone === ZONE.RAINLIGHT ? factor(zone) : 1]);
}

const WINGS = 2, PANEL_JOBS = 128, PANEL_REACH = 1.2;
// Keep the complete baked hierarchy for a car at rest. During a flip the
// body walk skips its resting wing triangles. Each hinge gets a small tree
// over those same records, walked with the ray in the hinge's rest frame.
// Cut the tree along existing splits. A leaf can mix the wing with its
// supports, so keep just the matching runs of triangle numbers.
function wingTree({ nodes, tris }, wing, [, y, z]) {
  const u = new Uint32Array(nodes.buffer), t = new Uint32Array(tris.buffer);
  let nodeCount = 1;
  function join(a, b) {
    if (!a || !b) return a || b;
    nodeCount += 2;
    return { a, b };
  }
  function walk(node) {
    const q = node * 8, first = u[q + 3], count = u[q + 7];
    if (!count) return join(walk(first), walk(first + 1));
    let out;
    for (let i = first, end = first + count; i < end;) {
      if (t[i * 16 + 3] >> 9 !== wing) { i++; continue; }
      const start = i;
      do { i++; } while (i < end && t[i * 16 + 3] >> 9 === wing);
      out = join(out, { q, start, count: i - start });
    }
    return out;
  }
  const root = walk(0);
  if (!root) return null;
  const tree = new Float32Array(nodeCount * 8), bits = new Uint32Array(tree.buffer);
  let next = 1;
  function emit(part, i) {
    const row = i * 8;
    if (part.count) {
      tree.set(nodes.subarray(part.q, part.q + 8), row);
      bits[row + 3] = part.start; bits[row + 7] = part.count;
      return;
    }
    const child = next;
    bits[row + 3] = child; next += 2;
    emit(part.a, child); emit(part.b, child + 1);
    for (let k = 0; k < 3; k++) {
      const j = child * 8 + k;
      tree[row + k] = Math.min(tree[j], tree[j + 8]);
      tree[row + k + 4] = Math.max(tree[j + 4], tree[j + 12]);
    }
  }
  emit(root, 0);

  // The outermost corner can sweep a full circle around the bearing.
  // Beyond that plus a panel ray and its bias, reuse the resting cache.
  const dy = Math.max(y - tree[1], tree[5] - y), dz = Math.max(z - tree[2], tree[6] - z);
  const r = Math.hypot(dy, dz) + PANEL_REACH + 0.001;
  for (let i = 0; i < tris.length; i += 16) {
    const a = tris[i + 2], b = a + tris[i + 6], c = a + tris[i + 10];
    if (Math.min(a, b, c) <= z + r && Math.max(a, b, c) >= z - r) t[i + 3] |= 256;
  }
  return { nodes: tree, nodeCount };
}

// The current wings turn about the transverse axis. Rear trim and air
// braking share a bearing and their signed angles add, as in cars.js.
function packBody(model) {
  const { body, articulations } = model, wings = [];
  const tag = new Uint8Array(256);
  for (const a of articulations ?? []) {
    const channel = AERO_CHANNELS.indexOf(a.channel);
    if (channel < 0 || !a.angle || (!a.angle[0] && !a.angle[1])) continue;
    if (!tag[a.part]) tag[a.part] = wings.push({ pivot: a.pivot, turns: [] });
    const { pivot, turns } = wings[tag[a.part] - 1];
    const axis = a.axis || [1, 0, 0];
    if (wings.length > WINGS || !axis[0] || axis[1] || axis[2] || a.pivot[1] !== pivot[1] || a.pivot[2] !== pivot[2])
      throw new Error('Expected up to two transverse aero pivots');
    const sign = Math.sign(axis[0]);
    turns.push({ channel, from: sign * a.angle[0], to: sign * a.angle[1] });
  }
  // packCarBlas keeps all bits of the material word. Bits 0–7 select the
  // material, bit 8 marks panels within reach of a wing, bits 9+ name it.
  const zones = wings.length ? Uint16Array.from(body.zones, (z, i) => z | (tag[body.parts[i]] << 9)) : body.zones;
  const packed = packCarBlas({ ...model, body: { ...body, zones } });
  const parts = wings.map((w, i) => wingTree(packed, i + 1, w.pivot));
  return { ...packed, wings, parts };
}

// One vec4 per node. Just before the root store [lamp count, scales.xyz],
// preceded by the lamp patches in reverse order. Align sibling pairs to 32 bytes.
function buildCarBlas(bodies) {
  const models = bodies.map(packBody), lamps = bodies.map(({ body }) => lampPatches(body));
  const roots = new Uint32Array(models.length);
  // A full binary tree has an odd node count. Its header makes the block even.
  const triBase = models.reduce((sum, m, i) => sum + m.nodeCount + 1 + lamps[i].length * 2 +
    m.parts.reduce((n, part) => n + (part ? part.nodeCount + 1 : 0), 0), 0);
  const triCount = models.reduce((sum, model) => sum + model.triCount, 0);
  if (triCount > 1 << 20) throw new RangeError('Car triangles exceed panel cache key');
  const bounds = ({ nodes: a }) => new Float32Array([a[0], a[1], a[2], a[4], a[5], a[6]]);
  const storage = storageBuffer('rt-car-blas', triBase * 16 + triCount * 64, dest => {
    const data = new Float32Array(dest), bits = new Uint32Array(dest);
    let node = 0, tri = 0;
    function add(tree, lights = []) {
      node += lights.length * 2 + 1;
      const root = node, row = (node - 1) * 4, scale = data.subarray(row + 1, row + 4);
      data[row] = lights.length;
      for (let a = 0; a < 3; a++) {
        const span = Math.max(Math.abs(tree.nodes[a]), Math.abs(tree.nodes[a + 4]), 0.01);
        scale[a] = 2 ** Math.floor(Math.log2(32767 / span));
      }
      lights.forEach((patch, k) => data.set(patch, row - 8 * (k + 1)));
      writeNodes(bits, tree, node, tri, scale);
      node += tree.nodeCount;
      return root;
    }
    models.forEach((model, i) => {
      roots[i] = add(model, lamps[i]);
      model.parts.forEach((tree, j) => {
        if (tree) Object.assign(model.wings[j], { root: add(tree), bounds: bounds(tree) });
      });
      bits.set(new Uint32Array(model.tris.buffer), triBase * 4 + tri * 16);
      tri += model.triCount;
    });
  });
  // 2 MiB of tagged visibility samples shared by all models, plus a separate bounded queue (ssr.js).
  const panels = storageBuffer('rt-panel-access', 8 + PANEL_JOBS * 8 + (2 << 20));
  return { data: storage, roots, triBase, bounds: models.map(bounds), wings: models.map(m => m.wings), panels };
}

// SSR and DDGI share this land, venue and forest traversal. Supply view, ff, heightNear, nearInfo,
// forestMask, domeTex, signTex, lin, rep, skyRad/domeUV, rtScene and pixel angle rayCone.
// Evaluate a tree in the cell nearest its stem, once per ray. Path length and branch-scale noise
// set extinction. Return near-side light, transmittance in alpha and distance in treeT.
const WGSL_RT_TREES = /* wgsl */`
var<private> treeT: f32 = 1e9;
fn traceTrees(ro: vec3f, rd: vec3f, tMax: f32, base: u32, up: vec3f) -> vec4f {
  treeT = 1e9;
  let flat2 = dot(rd.xz, rd.xz);
  if (base == 0u || flat2 < 0.004) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let grid = rtScene[base]; let parts = bitcast<vec4u>(rtScene[base + 1u]);
  let n = i32(grid.w); let inv = 1.0 / max(abs(rd.xz), vec2f(1e-6)) * grid.z;
  let o = (ro.xz - grid.xy) / grid.z;
  var cell = vec2i(floor(o));
  let stp = select(vec2i(-1), vec2i(1), rd.xz >= vec2f(0.0));
  var tn = select(fract(o), 1.0 - fract(o), rd.xz >= vec2f(0.0)) * inv;
  let sunC = view.sunColor.rgb * view.sunDir.w / PI;
  let across = vec2f(-rd.z, rd.x) / sqrt(flat2);
  var open = 1.0; var light = vec3f(0.0); var far = 0.0;
  var t0 = 0.0;
  for (var i = 0; i < 96; i++) {
    if (any(cell < vec2i(0)) || any(cell >= vec2i(n)) || t0 > tMax || open < 0.03) { break; }
    // (well above every crown, and rising)
    if (rd.y > 0.0 && t0 * rd.y > 60.0) { break; }
    let c = u32(cell.y * n + cell.x);
    let list = bitcast<vec4u>(rtScene[base + parts.y + (c >> 2u)])[c & 3u];
    for (var k = 0u; k < (list & 0xffu); k++) {
      let tree = rtScene[base + parts.z + (list >> 8u) + k];
      let t = dot(tree.xz - ro.xz, rd.xz) / flat2;
      if (t <= 0.3 || t >= tMax) { continue; }
      let q = ro + rd * t;
      if (any(vec2i(floor((q.xz - grid.xy) / grid.z)) != cell)) { continue; }
      let bits = bitcast<u32>(tree.w); let ty = base + parts.x + (bits & 0xffu) * 3u;
      let size = f32((bits >> 8u) & 0xffu) / 64.0;
      let form = rtScene[ty].xyz * size;
      let h = (q.y - tree.y - form.y) / form.z;
      if (abs(h) >= 1.0) { continue; }
      let row = (h * 0.5 + 0.5) * 5.0; let r0 = u32(row);
      let w0 = rtScene[ty + 1u + (r0 >> 2u)][r0 & 3u]; let w1 = rtScene[ty + 1u + ((r0 + 1u) >> 2u)][(r0 + 1u) & 3u];
      let r = mix(w0, w1, fract(row)) * form.x * 0.86;
      let side = dot(q.xz - tree.xz, across);
      if (abs(side) >= r) { continue; }
      let half = sqrt(r * r - side * side);
      let seed = f32((bits >> 16u) & 0xffu);
      let blur = t * rayCone;         // (what one pixel spans there: finer clumps than that are their own mean)
      let clump = mix(vnoise2(vec2f(side, q.y) * 1.1 + seed), 0.5, sat(blur * 1.1)) * 0.65 + mix(vnoise2(vec2f(side, q.y) * 3.7 - seed), 0.5, sat(blur * 3.7)) * 0.35;
      let through = exp(-2.0 * half * smoothstep(0.18, 0.7, clump) * 0.9);
      let out = normalize(vec3f((q.xz - rd.xz * half - tree.xz) / r, h * 0.55 + 0.3).xzy);
      let lit = sat(dot(out, view.sunDir.xyz) * 0.75 + 0.25) * smoothstep(-0.9, 0.5, h);
      let leaf = vec3f(0.05, 0.085, 0.032) * (0.7 + seed / 425.0) * (0.55 + 0.9 * clump);
      light += open * (1.0 - through) * leaf * (sunC * lit * 1.3 + up * (0.35 + 0.65 * smoothstep(-1.0, 0.8, h)));
      far += open * (1.0 - through) * t;
      open *= through;
    }
    if (tn.x < tn.y) { t0 = tn.x; tn.x += inv.x; cell.x += stp.x; } else { t0 = tn.y; tn.y += inv.y; cell.y += stp.y; }
  }
  if (open < 1.0) { treeT = far / (1.0 - open); }
  return vec4f(light, open);
}`;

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
// Return ground distance or −1. Downhill use Newton steps from h0 (groundHFast at ro).
// Uphill grow steps until top, allowing for centimetres of road mesh and height-map disagreement.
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
  return mix(vec3f(0.058, 0.0575, 0.057) * mix(1.0, 0.6, sat(view.misc.w * 1.6)), ga, smoothstep(-0.2, 0.4, info.x));
}
// Average static material response from packed tint and interpolated UVs. Probes omit
// lamp emission because they already sample the lamp list.
${WGSL_VENUE_DETAIL}
struct VenueMat { alb: vec3f, emis: vec3f, f0: f32, n: vec3f }
fn venueMaterial(base: u32, hit: RtHit, rd: vec3f, lamps: bool) -> VenueMat {
  let t = base + u32(hit.tri) * 3u;
  let e = rtScene[t + 1u];
  let n = normalize(cross(e.xyz, rtScene[t + 2u].xyz));
  var uv = vec2f(0.0);
  let at = bitcast<u32>(e.w);
  if (at != 0u) {
    let ab = rtScene[at];
    uv = ab.xy * (1.0 - hit.u - hit.v) + ab.zw * hit.u + rtScene[at + 1u].xy * hit.v;
  }
  let bits = bitcast<u32>(rtScene[t].w);
  let m = i32(bits & 0xffu);
  let tint = vec3f(f32((bits >> 8u) & 0xffu), f32((bits >> 16u) & 0xffu), f32((bits >> 24u) & 0xffu)) / 255.0;
  let dusk = smoothstep(0.11, 0.015, view.fog.w);          // (the sun's own elevation: at night the light is the moon)
  var alb = tint; var emis = vec3f(0.0); var f0 = 0.0;
  if (m == ${SM.CONCRETE}) { alb = vec3f(0.325, 0.32, 0.305) * tint; }
  else if (m == ${SM.STUDIO}) { alb = tint * tint; }
  else if (m == ${SM.BARRIER}) { alb = vec3f(0.5); }
  else if (m == ${SM.PIT}) { alb = vec3f(0.4) + 0.1 * tint; }          // (the same wall, a graphite foot and the venue's band)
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
    alb = vec3f(0.014);
    if (lamps) { emis = panelLight(tint.r) * 0.454 * mix(14500.0, 3200.0, dusk); }
  }
  else if (m == ${SM.SIGN}) { alb = textureSampleLevel(signTex, lin, uv, 2.0).rgb * tint; emis = alb * dusk * 24.0; }
  else if (m == ${SM.LED}) { let lc = textureSampleLevel(signTex, lin, uv, 2.0).rgb * tint; alb = lc * select(0.85, 0.12, view.venue.x > 0.0); emis = lc * view.venue.x; }
  else if (m == ${SM.BAY}) { alb = vec3f(0.27); }
  else if (m == ${SM.ASPHALT}) { alb = vec3f(0.07) * tint; }
  else if (m == ${SM.APRON}) {
    // Secondary rays see at least one grating period. Average the slots and the rubber noise.
    let fw = max(0.059, 2.0 * hit.t * view.misc.y / (view.size.y * max(abs(rd.y), 0.14)));
    alb = pitApron(uv.y, fw, 0.07 * tint, 0.5, 0.48).rgb;
  }
  else if (m == ${SM.CURTAIN}) { alb = vec3f(0.08); f0 = 0.04; emis = vec3f(0.09, 0.07, 0.05) * mix(30.0, 370.0, dusk); }
  else if (m == ${SM.SOFFIT} || m == ${SM.WING}) { alb = tint * 0.95; }
  // (fabric: an eighth of the sun on it leaves the other side, static.js)
  else if (m == ${SM.MEMBRANE}) { alb = tint * 0.95; emis = view.sunColor.rgb * (0.125 / PI * max(view.sunDir.y, 0.0) * view.sunDir.w * (1.0 - dusk)); }
  return VenueMat(alb, emis, f0, select(n, -n, dot(n, rd) > 0.0));
}`;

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
// Car boxes live in a 16-bit grid. Scale the ray once and keep distances in metres.
// Carry a descriptor directly for body rays and any-hit queries. The larger venue
// tree stores entry exponents for nearest-hit pruning, testing boxes again on ties.
const WGSL_CAR_BOX = /* wgsl */`
fn bodyData(i: u32) -> vec4f { return bitcast<vec4f>(carBlas[i]); }
fn bodyBox(q: vec4u, o: vec3f, inv: vec3f, limit: f32) -> f32 {
  let lo = vec3f(q.xyz & vec3u(65535)) - 32768.0;
  let hi = vec3f(q.xyz >> vec3u(16)) - 32768.0;
  return rtBox(o, inv, lo, hi, limit);
}
fn spinWing(v: vec3f, cs: vec2f) -> vec3f {
  return vec3f(v.x, v.yz * cs.x + vec2f(-v.z, v.y) * cs.y);
}
fn wingTurn(car: u32, tb: u32) -> vec4f {
  if (ru.cars[car].lo.w > 0.0) {
    let part = carBlas[tb].w >> 9u;
    if (part != 0u) { return ru.wings[car * ${WINGS}u + part - 1u].turn; }
  }
  return vec4f(1.0, 0.0, 0.0, 0.0);
}`;

// Skip back faces within back metres when a jittered origin falls inside
// a simplified panel. The pass predicate skips transparent triangle b.
function rtTraceWgsl(name, buf, any = false, pass = '') {
  const car = buf === 'carBlas', direct = car || any;
  const tri = at => car ? `bodyData(${at}).xyz` : `rtScene[${at}].xyz`;
  return /* wgsl */`
fn ${name}${car ? 'Part' : ''}(ro: vec3f, rd: vec3f, ${car ? 'best: RtHit' : 'tMax: f32'}, root: u32, triBase: u32${car ? ', moved: bool, back: f32' : ''}) -> RtHit {
  var hit = ${car ? 'best' : 'RtHit(tMax, -1, 0.0, 0.0)'};
  ${car ? `let scale = bodyData(root - 1u).yzw;
  let o = ro * scale; let inv = rtInv(rd) / scale;
  let r = carBlas[root];
  if (bodyBox(r, o, inv, hit.t) >= 1e30) { return hit; }
  var node = r.w;` : `let inv = rtInv(rd);
  let r0 = rtScene[root * 2u]; let r1 = rtScene[root * 2u + 1u];
  if (rtBox(ro, inv, r0.xyz, r1.xyz, tMax) >= 1e30) { return hit; }
  var node = ${any ? 'bitcast<u32>(r1.w)' : 'root'};`}
  var stack: array<u32, 32>;
  var sp = 0;
  for (var it = 0; it < 384; it++) {
    let desc = ${direct ? 'node' : 'bitcast<u32>(rtScene[node * 2u + 1u].w)'};
    let cnt = desc >> 27u; let lf = desc & 0x07ffffffu;
    if (cnt > 0u) {
      for (var i = 0u; i < cnt; i++) {
        let b = triBase + (lf + i) * ${car ? 4 : 3}u;
        let e1 = ${tri('b + 1u')}; let e2 = ${tri('b + 2u')};
        let pv = cross(rd, e2); let det = dot(e1, pv);
        // Combine the rejection tests so adjacent SIMD lanes stay together.
        // Degenerate triangles still need a finite reciprocal before rejection.
        let parallel = abs(det) < 1e-12;
        let idet = 1.0 / select(det, 1.0, parallel); let tv = ro - ${tri('b')};
        let u = dot(tv, pv) * idet;
        let qv = cross(tv, e1); let v = dot(rd, qv) * idet;
        if (parallel | (u < 0.0) | (u > 1.0) | (v < 0.0) | (u + v > 1.0)) { continue; }
        let t = dot(e2, qv) * idet;
        if (${car ? `(t > 1e-4) & (t < hit.t) & ((det > 0.0) | (t > back))` : 't > 1e-4 && t < hit.t'}) {
          ${car ? `if ((moved & (carBlas[b].w >= 512u))${pass && ` | (${pass})`}) { continue; }
          ` : ''}hit = RtHit(t, i32(lf + i), u, v);${any ? ' return hit;' : ''}
        }
      }
    } else {
      ${car ? `let a = carBlas[lf]; let b = carBlas[lf + 1u];
      let da = bodyBox(a, o, inv, hit.t); let db = bodyBox(b, o, inv, hit.t);` :
      `let a = rtScene[lf * 2u + 1u]; let b = rtScene[lf * 2u + 3u];
      let da = rtBox(ro, inv, rtScene[lf * 2u].xyz, a.xyz, hit.t);
      let db = rtBox(ro, inv, rtScene[lf * 2u + 2u].xyz, b.xyz, hit.t);`}
      if (min(da, db) < 1e30) {
        let left = da <= db;
        let far = max(da, db);
        ${direct ? `let l = bitcast<u32>(a.w); let r = bitcast<u32>(b.w);
        if (sp < 32) {
          stack[sp] = select(l, r, left);
          sp += i32(far < hit.t);
        }
        node = select(r, l, left);` : `if (far < hit.t && sp < 32) {
          stack[sp] = select(lf, lf + 1u, left) | ((bitcast<u32>(far) << 1u) & 0xff000000u);
          sp++;
        }
        node = select(lf + 1u, lf, left);`}
        continue;
      }
    }
    ${direct ? `if (sp == 0) { break; }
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
          if (e < closest || rtBox(ro, inv, rtScene[candidate * 2u].xyz, rtScene[candidate * 2u + 1u].xyz, hit.t) < hit.t) {
            node = candidate; found = true; break;
          }
        }
      }
    }
    if (!found) { break; }`}
  }
  return hit;
}
${car ? `// Test the complete assembly at rest. Only an actuated car needs more than
// one root. Distances stay in metres, so carry one nearest hit between roots.
fn ${name}(ro: vec3f, rd: vec3f, tMax: f32, root: u32, car: u32, back: f32) -> RtHit {
  let count = u32(ru.cars[car].lo.w);
  var hit = RtHit(tMax, -1, 0.0, 0.0);
  for (var k = 0u; k <= count; k++) {
    var o = ro; var d = rd; var r = root;
    if (k != 0u) {
      let wing = ru.wings[car * ${WINGS}u + k - 1u];
      if (wing.lo.w == 0.0 || rtBox(ro, rtInv(rd), wing.lo.xyz, wing.hi.xyz, hit.t) >= hit.t) { continue; }
      let inv = vec2f(wing.turn.x, -wing.turn.y);
      o = spinWing(ro - vec3f(0.0, wing.turn.zw), inv);
      d = spinWing(rd, inv);
      r = u32(wing.lo.w);
    }
    hit = ${name}Part(o, d, hit, r, u32(ru.head.y), k == 0u && count > 0u, back);
    ${any ? 'if (hit.tri >= 0) { return hit; }' : ''}
  }
  return hit;
}` : ''}`;
}

export { WINGS, PANEL_REACH, PANEL_JOBS, LAMP_ZONES, RtScene, lampPatches, buildCarBlas, treeGrid, WGSL_CAR_BOX, WGSL_RT_COMMON, WGSL_RT_TREES, WGSL_WORLD, rtTraceWgsl };
