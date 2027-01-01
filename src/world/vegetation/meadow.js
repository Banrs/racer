// Meadow: the grass of the open ground behind the barriers, everywhere the camera can see it stand up from the turf.
// (The verges inside the circuit and the first metres behind the barrier are scattered in track coordinates: grass.js.)
//
// Tufts stand on one lattice fixed to the world, STEP apart. Rings around the camera draw every tuft, then every second
// one each way, then every fourth: level by level the tufts that do not carry on shrink into the turf while those that
// do spread to take their place, so nothing pops and the cover stays even. Each frame the CPU lists the tiles of the
// lattice in view and a compute pass reads the ground at each tuft (the baked height, normal, distance behind the
// barrier, woods and paving) and keeps what grows there. The blades themselves are grass.js's.
import { bindings, tex2d, uniform, read } from '../../render/bindings.js';
import { gpu, computePassPipeline, buffer, uniformBuffer, sampler } from '../../gpu/device.js';
import { aabbInFrustum, clamp } from '../../core/math.js';
import { WGSL_COMMON, WGSL_SWARD } from '../../render/common.js';
import { TERRAIN, heightSampling } from '../terrain/terraingen.js';
import { fieldLookup } from '../track/ground.js';
import { TuftBatch, WGSL_TUFTS } from './tufts.js';

const STEP = 0.38, TILE = 16, LEVELS = 3;          // lattice step (m); tufts along a tile's side; rings
const MAX_TILES = 1536, MAX_FULL = 28000, MAX_SIMPLE = 90000;
const RANGE = { low: [10, 24, 50], medium: [20, 52, 120], high: [30, 78, 180], ultra: [40, 100, 230] };
const GROW = 0.72;                                  // a ring's odd tufts start to shrink at this share of its range

// country: fields begin where the meadow behind the barriers ends (terrain.js: plot)
const CODE = (country, surveyed) => /* wgsl */`
${WGSL_COMMON}
// near: origin xz, size, texels. range: outer radius of each ring and water level.
${WGSL_TUFTS}
struct MU { near: vec4f, range: vec4f }
${bindings({
  mu: uniform('MU'), tiles: read('array<vec4f>'), heightNear: tex2d, nearInfo: tex2d,
  forestTex: tex2d, noiseTex: tex2d, lin: 'sampler', paving: tex2d,
}, 4)}
${WGSL_SWARD}
${surveyed ? fieldLookup(0, 12) + /* wgsl */`
fn canGrow(p: vec2f, seed: f32) -> bool {
  let page = mapPage(p);
  if (page == 0u) { return true; }
  let uv = fract(p / 16.0) * 32.0 + 0.5;
  let c = fieldCorners(page, uv); let tags = c & vec4u(15u);
  if (all(tags == vec4u(tags.x)) && tags.x != 10u) { return tags.x == 0u; }
  let mixAt = fieldBlend(c, uv);
  return select(all(mixAt.mask < vec2f(0.0)), seed >= mixAt.gravel, mixAt.gravel >= 0.0);
}` : ''}
fn ihash2(p: vec2i) -> vec4f {
  var h = (bitcast<u32>(p.x) * 0x27d4eb2du) ^ (bitcast<u32>(p.y) * 0x165667b1u + 0x9e3779b9u);
  h ^= h >> 15u; h *= 0x2c1b3c6du; h ^= h >> 12u; h *= 0x297a2d39u; h ^= h >> 15u;
  let k = h * 0x9e3779b1u; let j = (k ^ (k >> 13u)) * 0x85ebca6bu;
  return vec4f(vec4u(h & 0xffffu, h >> 16u, j & 0xffffu, j >> 16u)) / 65535.0;
}
${heightSampling('lin')}
fn height(uv: vec2f, bank: bool) -> f32 {
  var h = loadH(heightNear, uv, mu.near.w);
  ${surveyed ? 'if (bank) { h -= min(textureSampleLevel(nearInfo, lin, uv, 0.0).z, 0.0); }' : ''}
  return h;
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
  let bank = info.z < 0.0;
  ${surveyed ? 'if (bank && !canGrow(xz, fract(r.y + r.z))) { return; }' : ''}
  let p = vec3f(xz.x, height(uv, false) - min(info.z, 0.0), xz.y);
  let d = distance(p, cu.cam.xyz);
  let R = mu.range[level];
  let out = smoothstep(${GROW}, 0.98, d / R);
  let stays = level + 1u < ${LEVELS}u && deep > level;
  let grow = select(1.0 - out, 1.0, stays);
  if (grow <= 0.02) { return; }
  let e = vec2f(0.5 / mu.near.w, 0.0);
  let nn = normalize(vec3f(height(uv - e, bank) - height(uv + e, bank), 2.0 * e.x * mu.near.z,
                           height(uv - e.yx, bank) - height(uv + e.yx, bank)));
  let ny = nn.y;
  let woods = textureSampleLevel(forestTex, lin, uv, 0.0).r;
  // not under a closed canopy, on crags or by the water${country ? '; nor in the crops of the fields' : ''}
  if (r.w < woods * 1.2 - 0.30 || ny < 0.5 || p.y < mu.range.w + 0.6${country ? ' || r.w < sat((beyond - 72.0) / 60.0) * (1.0 - woods)' : ''}) { return; }
  let sw = swardAt(noiseAt(xz / 233.0 + vec2f(0.37, 0.11)), noiseAt(xz / 31.0 + vec2f(0.71, 0.53)), noiseAt(xz / 9.1 + vec2f(0.13, 0.87)), 0.0, 0.0);
  // rough grass: knee-high clumps, shorter where it is walked and mown behind the barrier
  let rough = smoothstep(10.0, 26.0, beyond + (r.x - 0.5) * 6.0);
  let h = mix(0.15, 0.52, rough) * (0.42 + 0.75 * sw.h) * (0.8 + 0.4 * r.y);
  let spread = select(0.0, out, stays);
  let fine = max(abs(nn.x), abs(nn.z)) <= 0.2 * (1.0 + ny);
  let nq = vec2u(round(nn.xz * (select(25.0, 75.0, fine) / (1.0 + ny))) + 16.0);
  let hc = u32(clamp(round((h - 0.02) / 0.5 * 63.0), 1.0, 63.0));
  // (as grass.js packs its roots, but the first byte holds how far the tuft has grown and the seed the ring it is in)
  let ring = u32(clamp(round((f32(level) + spread) * 8.0), 0.0, 63.0));
  let word = u32(round(grow * 255.0)) | (hc << 8u) | (ring << 14u) | (nq.x << 21u) | (nq.y << 26u) | (u32(fine) << 31u);
  let root = vec4u(bitcast<vec3u>(p - vec3f(0.0, 0.02 + 0.03 * f32(level), 0.0)), word);
  let size = f32(ring) * 0.125;
  let pos = bitcast<vec3f>(root.xyz);
  let norm = tuftNormal(word);
  let dist = distance(pos, cu.cam.xyz);
  let px = dist / cu.cam.w;
  let height = tuftHeight(word) * 1.65 * f32(word & 255u) / 255.0;
  if (hidden(pos, height, norm.y, 0.3 * exp2(size), max(0.006, px * 0.57) * pow(1.45, size))) { return; }
  emit(root, tuftDetail(pos - cu.cam.xyz, dist, norm, px, 0.0), level > 0u || d >= R * 0.8);
}
fn noiseAt(uv: vec2f) -> vec4f { return textureSampleLevel(noiseTex, lin, fract(uv), 0.0); }`;

class Meadow {
  // tex: the result of generateTerrain(); track: Track; grass: the Grass whose blades it draws with; noise: the tiling noise's view
  constructor(tex, track, grass, noise) {
    this.tex = tex; this.env = track.def.env; this.grass = grass; this.noise = noise;
    this.skipMirror = true; this.tier = 'high'; this.tiles = 0;
    this.list = new Float32Array(MAX_TILES * 4); this.u = new Float32Array(8);
  }

  async init(pages) {
    const t = this.tex, grass = this.grass;
    const cull = await computePassPipeline('meadow', CODE(this.env.kind === 'country', !!pages), 'cs_main');
    this.ubo = uniformBuffer('meadow', this.u.byteLength);
    this.tileBuf = buffer('meadow-tiles', this.list.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.batch = new TuftBatch(grass, cull, grass.meadowPipeline, grass.batch.depth, true);
    this.batch.reserve(MAX_FULL, MAX_SIMPLE, [this.ubo, this.tileBuf, t.heightNear.createView(), t.nearInfo.createView(),
      t.forest.createView(), this.noise, sampler('linear'), t.paving.createView(), ...(pages ? [pages] : [])]);
  }

  setQuality(tier) { this.tier = tier; }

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
    this.u.set([T.nearOrigin[0], T.nearOrigin[1], T.nearSize, T.nearRes, ...range, T.lakeLevel]);
    d.queue.writeBuffer(this.ubo, 0, this.u);
    const { blades, close } = this.grass;
    this.batch.prepare(view, this.grass, this.tiles * TILE * TILE, close.meadow, Math.round(blades * 0.8), Math.round(blades * 0.6));
  }

  cullGround(pass, renderer, queue) { if (this.tiles) this.batch.cull(pass, renderer, queue); }
  draw(pass, kind) { if (kind === 'tufts' && this.tiles) this.batch.draw(pass); }
}

export { Meadow };
