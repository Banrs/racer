// Meadow: the grass of the open ground behind the barriers, everywhere the camera can see it stand up from the turf.
// (The verges inside the circuit and the first metres behind the barrier are scattered in track coordinates: grass.js.)
//
// Tufts stand on one lattice fixed to the world, STEP apart. Rings around the camera draw every tuft, then every second
// one each way, then every fourth: level by level the tufts that do not carry on shrink into the turf while those that
// do spread to take their place, so nothing pops and the cover stays even. Each frame the CPU lists the tiles of the
// lattice in view and a compute pass reads the ground at each tuft (the baked height, normal, distance behind the
// barrier, woods and paving) and keeps what grows there. The blades themselves are grass.js's.
import { gpu, shader, buffer, uniformBuffer, dataTexture, sampler } from '../../gpu/device.js';
import { aabbInFrustum, clamp } from '../../core/math.js';
import { WGSL_COMMON, WGSL_SWARD } from '../../render/common.js';
import { TERRAIN } from '../terrain/terraingen.js';
import { MAX_CLOSE, bladesAt } from './grass.js';

const STEP = 0.38, TILE = 16, LEVELS = 3;          // lattice step (m); tufts along a tile's side; rings
const MAX_TILES = 1536, MAX_FULL = 28000, MAX_SIMPLE = 90000;
const RANGE = { low: [10, 24, 50], medium: [20, 52, 120], high: [30, 78, 180], ultra: [40, 100, 230] };
const GROW = 0.72;                                  // a ring's odd tufts start to shrink at this share of its range

// country: fields begin where the meadow behind the barriers ends (terrain.js: plot)
const CODE = (country) => /* wgsl */`
${WGSL_COMMON}
// near: origin xz, size, texels; cam: position, water level; close: the two rings of fuller tufts end here (grass.js)
struct MU { near: vec4f, range: vec4f, planes: array<vec4f, 6>, cam: vec4f, close: vec4f }
@group(0) @binding(1) var<uniform> mu: MU;
@group(0) @binding(2) var<storage, read> tiles: array<vec4f>;                 // lattice index xz of the corner, level, -
@group(0) @binding(3) var<storage, read_write> full: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> simple: array<vec4u>;
@group(0) @binding(5) var<storage, read_write> count: array<atomic<u32>, 20>; // four sets of indexed draw arguments
@group(0) @binding(6) var heightNear: texture_2d<f32>;
@group(0) @binding(7) var nearInfo: texture_2d<f32>;
@group(0) @binding(8) var forestTex: texture_2d<f32>;
@group(0) @binding(9) var noiseTex: texture_2d<f32>;
@group(0) @binding(10) var lin: sampler;
@group(0) @binding(11) var paving: texture_2d<f32>;
@group(0) @binding(12) var<storage, read_write> close: array<vec4u>;          // the inner ring's, then the outer one's
${WGSL_SWARD}
fn ihash2(p: vec2i) -> vec4f {
  var h = (bitcast<u32>(p.x) * 0x27d4eb2du) ^ (bitcast<u32>(p.y) * 0x165667b1u + 0x9e3779b9u);
  h ^= h >> 15u; h *= 0x2c1b3c6du; h ^= h >> 12u; h *= 0x297a2d39u; h ^= h >> 15u;
  let k = h * 0x9e3779b1u; let j = (k ^ (k >> 13u)) * 0x85ebca6bu;
  return vec4f(vec4u(h & 0xffffu, h >> 16u, j & 0xffffu, j >> 16u)) / 65535.0;
}
fn height(xz: vec2f) -> f32 {
  let y = (xz - mu.near.xy) / mu.near.z * mu.near.w - 0.5; let i = vec2i(floor(y)); let f = y - floor(y);
  let a = textureLoad(heightNear, i, 0).r; let b = textureLoad(heightNear, i + vec2i(1, 0), 0).r;
  let c = textureLoad(heightNear, i + vec2i(0, 1), 0).r; let d = textureLoad(heightNear, i + vec2i(1, 1), 0).r;
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
@compute @workgroup_size(64) fn cs_main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let per = ${TILE * TILE / 64}u;
  let tile = tiles[wg.x / per]; let n = (wg.x % per) * 64u + li;
  let level = u32(tile.z); let step = i32(1u << level);
  let id = (vec2i(tile.xy) + vec2i(vec2u(n % ${TILE}u, n / ${TILE}u))) * step;
  // the more levels a tuft lives through the further it may stand from its place on the lattice, so no ring shows rows
  let deep = min(countTrailingZeros(u32(id.x) | u32(id.y)), ${LEVELS - 1}u);
  let r = ihash2(id);
  let xz = (vec2f(id) + (r.xy - 0.5) * 0.95 * f32(1u << deep)) * ${STEP};
  let uv = (xz - mu.near.xy) / mu.near.z;
  if (any(uv < vec2f(0.004)) || any(uv > vec2f(0.996))) { return; }
  let info = textureSampleLevel(nearInfo, lin, uv, 0.0);
  let beyond = info.y;
  if (beyond < 8.0 + 3.5 * r.z || info.z > 0.02 || info.w > 0.25 || textureSampleLevel(paving, lin, uv, 0.0).r > 0.42) { return; }
  let p = vec3f(xz.x, height(xz), xz.y);
  let d = distance(p, mu.cam.xyz);
  let R = mu.range[level];
  let out = smoothstep(${GROW}, 0.98, d / R);
  let stays = level + 1u < ${LEVELS}u && deep > level;
  let grow = select(1.0 - out, 1.0, stays);
  if (grow <= 0.02) { return; }
  for (var i = 0; i < 6; i++) { if (dot(mu.planes[i], vec4f(p, 1.0)) < -1.2) { return; } }
  let e = mu.near.z / mu.near.w * 0.5;
  let nn = normalize(vec3f(height(xz - vec2f(e, 0.0)) - height(xz + vec2f(e, 0.0)), 2.0 * e, height(xz - vec2f(0.0, e)) - height(xz + vec2f(0.0, e))));
  let nm = nn.xz; let ny = nn.y;
  let woods = textureSampleLevel(forestTex, lin, uv, 0.0).r;
  // not under a closed canopy, on crags or by the water${country ? '; nor in the crops of the fields' : ''}
  if (r.w < woods * 1.2 - 0.30 || ny < 0.5 || p.y < mu.cam.w + 0.6${country ? ' || r.w < sat((beyond - 72.0) / 60.0) * (1.0 - woods)' : ''}) { return; }
  let sw = swardAt(noiseAt(xz / 233.0 + vec2f(0.37, 0.11)), noiseAt(xz / 31.0 + vec2f(0.71, 0.53)), noiseAt(xz / 9.1 + vec2f(0.13, 0.87)), 0.0, 0.0);
  // rough grass: knee-high clumps, shorter where it is walked and mown behind the barrier
  let rough = smoothstep(10.0, 26.0, beyond + (r.x - 0.5) * 6.0);
  let h = mix(0.15, 0.52, rough) * (0.42 + 0.75 * sw.h) * (0.8 + 0.4 * r.y);
  let spread = select(0.0, out, stays);
  let nq = vec2u(clamp(round(nm / 0.62 * 15.0) + 16.0, vec2f(1.0), vec2f(31.0)));
  let hc = u32(clamp(round((h - 0.02) / 0.5 * 63.0), 1.0, 63.0));
  // (as grass.js packs its roots, but the first byte holds how far the tuft has grown and the seed the ring it is in)
  let ring = u32(clamp(round((f32(level) + spread) * 8.0), 0.0, 63.0));
  let word = u32(round(grow * 255.0)) | (hc << 8u) | (ring << 14u) | (nq.x << 21u) | (nq.y << 26u);
  let root = vec4u(bitcast<vec3u>(p - vec3f(0.0, 0.02 + 0.03 * f32(level), 0.0)), word);
  if (level == 0u && d < mu.close.y) {
    let ring = select(0u, 1u, d >= mu.close.x); let i = atomicAdd(&count[11u + 5u * ring], 1u);
    if (i < ${MAX_CLOSE}u) { close[ring * ${MAX_CLOSE}u + i] = root; } else { atomicSub(&count[11u + 5u * ring], 1u); }
  } else if (level == 0u && d < R * 0.8) {
    let i = atomicAdd(&count[1], 1u);
    if (i < ${MAX_FULL}u) { full[i] = root; } else { atomicSub(&count[1], 1u); }
  } else {
    let i = atomicAdd(&count[6], 1u);
    if (i < ${MAX_SIMPLE}u) { simple[i] = root; } else { atomicSub(&count[6], 1u); }
  }
}
fn noiseAt(uv: vec2f) -> vec4f { return textureSampleLevel(noiseTex, lin, fract(uv), 0.0); }`;

class Meadow {
  // tex: the result of generateTerrain(); track: Track; grass: the Grass whose blades it draws with; noise: the tiling noise's view
  constructor(tex, track, grass, noise) {
    this.tex = tex; this.track = track; this.env = track.def.env; this.grass = grass; this.noise = noise;
    this.skipMirror = true; this.tier = 'high'; this.tiles = 0;
    this.list = new Float32Array(MAX_TILES * 4); this.u = new Float32Array(40);
  }

  async init() {
    const d = gpu.device, S = GPUBufferUsage;
    this.pipeline = await d.createComputePipelineAsync({ label: 'meadow', layout: 'auto', compute: { module: shader('meadow', CODE(this.env.kind === 'country')), entryPoint: 'cs_main' } });
    this.ubo = uniformBuffer('meadow', this.u.byteLength);
    this.tileBuf = buffer('meadow-tiles', this.list.byteLength, S.STORAGE | S.COPY_DST);
    this.full = buffer('meadow-full', MAX_FULL * 16, S.STORAGE | S.VERTEX);
    this.simple = buffer('meadow-simple', MAX_SIMPLE * 16, S.STORAGE | S.VERTEX);
    this.close = buffer('meadow-close', 2 * MAX_CLOSE * 16, S.STORAGE | S.VERTEX);
    this.args = buffer('meadow-args', 80, S.STORAGE | S.INDIRECT | S.COPY_DST);
    this.unit = this.grass.unitGroup('meadow');
    const t = this.tex, ground = this._ground(), buf = (b) => ({ buffer: b });
    const res = [buf(this.ubo), buf(this.tileBuf), buf(this.full), buf(this.simple), buf(this.args), ground.createView(), t.nearInfo.createView(), t.forest.createView(), this.noise, sampler('linear'), t.paving.createView(), buf(this.close)];
    this.group = d.createBindGroup({ label: 'meadow', layout: this.pipeline.getBindGroupLayout(0), entries: res.map((resource, i) => ({ binding: i + 1, resource })) });
  }

  setQuality(tier) { this.tier = tier; }

  // The heights the tufts stand on: the terrain's, or on a surveyed circuit its own ground where that lies above it (it
  // runs on over the terrain for some metres behind the barriers, and draws the banks there).
  _ground() {
    const { track } = this, T = TERRAIN, t = this.tex;
    if (!track.surveyRoad) return t.heightNear;
    const res = T.nearRes, cell = T.nearSize / res, h = Float32Array.from(t.cpu.nearH);
    for (let i = 0; i < track.n; i += Math.max(1, Math.floor(cell / track.ds))) for (const side of [0, 1]) {
      const sg = side ? -1 : 1, d0 = track.hw[i] + sg * track.edgeShift[i] + track.runW[side][i];
      for (let e = 5; e < 20; e += cell * 0.7) {
        const px = Math.floor((track.px[i] + track.lx[i] * sg * (d0 + e) - T.nearOrigin[0]) / cell), py = Math.floor((track.pz[i] + track.lz[i] * sg * (d0 + e) - T.nearOrigin[1]) / cell);
        if (px < 0 || py < 0 || px >= res || py >= res) continue;
        const g = track.surveyedGround(T.nearOrigin[0] + (px + 0.5) * cell, T.nearOrigin[1] + (py + 0.5) * cell), q = py * res + px;
        if (g.material >= 0 && g.y > h[q]) h[q] = g.y;
      }
    }
    return dataTexture('meadow-ground', 'r32float', res, res, h, 4);
  }

  // lists the lattice's tiles in view, coarse ones split where they come within the finer ring's range
  _select(view, range) {
    const T = TERRAIN, P = view.pos, size0 = STEP * TILE, top = LEVELS - 1, out = this.list;
    let n = 0;
    const rec = (level, ix, iz) => {
      const size = size0 * (1 << level), x = ix * size, z = iz * size;
      const dx = Math.max(x - P[0], 0, P[0] - x - size), dz = Math.max(z - P[2], 0, P[2] - z - size), d = Math.hypot(dx, dz);
      if ((level === top && d > range[level]) || n >= MAX_TILES) return;
      if (!aabbInFrustum(view.planes, view.planeCount, x - 1, P[1] - range[level], z - 1, x + size + 1, P[1] + range[level], z + size + 1)) return;
      if (level && d < range[level - 1]) { for (let q = 0; q < 4; q++) rec(level - 1, ix * 2 + (q & 1), iz * 2 + (q >> 1)); return; }
      out[n * 4] = ix * TILE; out[n * 4 + 1] = iz * TILE; out[n * 4 + 2] = level; n++;
    };
    const size = size0 * (1 << top), R = range[top];
    const x0 = Math.floor(Math.max(P[0] - R, T.nearOrigin[0]) / size), x1 = Math.floor(Math.min(P[0] + R, T.nearOrigin[0] + T.nearSize) / size);
    const z0 = Math.floor(Math.max(P[2] - R, T.nearOrigin[1]) / size), z1 = Math.floor(Math.min(P[2] + R, T.nearOrigin[1] + T.nearSize) / size);
    for (let z = z0; z <= z1; z++) for (let x = x0; x <= x1; x++) rec(top, x, z);
    return n;
  }

  prepare(renderer, view) {
    this.tiles = 0;
    const base = RANGE[this.tier];
    if (!base) return;
    const T = TERRAIN, k = clamp(renderer.lodScale || 1, 0.7, 1.35), range = base.map((r) => r * k), d = gpu.device;
    this.tiles = this._select(view, range);
    if (!this.tiles) return;
    d.queue.writeBuffer(this.tileBuf, 0, this.list, 0, this.tiles * 4);
    const u = this.u;
    u.set([T.nearOrigin[0], T.nearOrigin[1], T.nearSize, T.nearRes, ...range, 0]);
    for (let i = 0; i < 6; i++) for (let j = 0; j < 4; j++) u[8 + i * 4 + j] = i < view.planeCount ? view.planes[i * 4 + j] : j === 3 ? 1 : 0;
    const { blades, close } = this.grass, [full, simple] = [Math.round(blades * 0.8), Math.round(blades * 0.6)];
    u.set([view.pos[0], view.pos[1], view.pos[2], T.lakeLevel, close.mid, close.far], 32);
    d.queue.writeBuffer(this.ubo, 0, u);
    d.queue.writeBuffer(this.args, 0, new Uint32Array([full * 9, 0, 0, 0, 0, simple * 3, 0, this.grass.simpleIndex, 0, 0,
      close.meadow * 9, 0, 0, 0, 0, bladesAt(close, close.mid, full, close.meadow) * 9, 0, 0, 0, 0]));
    d.queue.writeBuffer(this.unit.u, 0, new Float32Array([0, 0, 0, blades, close.near, close.far, close.meadow, full]));
  }

  cull(pass) {
    if (!this.tiles) return;
    pass.setPipeline(this.pipeline); pass.setBindGroup(0, this.group);
    pass.dispatchWorkgroups(this.tiles * TILE * TILE / 64);
  }

  draw(pass, kind) {
    if (kind !== 'gbuffer' || !this.tiles) return;
    this.grass.begin(pass, this.unit);
    pass.setVertexBuffer(0, this.full); pass.drawIndexedIndirect(this.args, 0);
    pass.setVertexBuffer(0, this.simple); pass.drawIndexedIndirect(this.args, 20);
    pass.setVertexBuffer(0, this.close); pass.drawIndexedIndirect(this.args, 40);
    pass.setVertexBuffer(0, this.close, MAX_CLOSE * 16); pass.drawIndexedIndirect(this.args, 60);
  }
}

export { Meadow };
