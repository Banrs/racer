// World-space radiance cache (Ultra): the indirect light at the surfaces the diffuse rays meet, kept from frame to
// frame so that light keeps bouncing.
//
// After Binder, Fricke & Keller, "Fast Path Space Filtering by Jittered Spatial Hashing" (SIGGRAPH 2018 talk) and
// "Massively Parallel Path Space Filtering" (2019), as NVIDIA's SHaRC (Spatial Hash Radiance Cache, 2023) builds it:
// space is cut into cells whose size grows with the distance from the camera (a cell covers about the same few pixels
// wherever it is), and each cell, together with the axis its surface faces, is hashed into one slot of a fixed table.
// A cell holds the irradiance / pi that arrives at that bit of surface from everything but the sun and the lamps (the
// sky, and light bounced off the venue, the ground and the cars), which the ray that reaches it shades exactly.
//
// Update (ssr.js gi): where a diffuse ray from the screen meets a surface, a quarter of the time one more cosine ray
// leaves that surface and its radiance is added to the surface's cell. Whatever that second ray meets is shaded with
// the sun, the lamps and its own cell, so each frame carries the light one bounce further: over frames the cache
// converges to all bounces, as the probe feedback of DDGI does (Majercik et al., JCGT 2019).
// Resolve (here): the samples of the frame are averaged into each cell's running mean, with at most 64 samples of
// history so the cache follows the light; a cell that has had no sample for MAX_AGE frames is freed.
// Query (ssr.js shadeHit): the cell of a jittered point around the hit (the jitter blends neighbouring cells over
// frames: Binder's jittered lookup), or nothing, where the caller falls back to its sky estimate.
//
// One storage buffer (the tracer is at the eight-buffer limit): RC_STRIDE u32 per slot,
//   [0] key (a 32-bit fingerprint of the cell, 0 = free)  [1..3] this frame's rgb sums (fixed point, exposure units)
//   [4] this frame's sample count  [5] mean rg (two halves)  [6] mean b, samples behind it (two halves)  [7] age (frames)
import { gpu, storageBuffer, bindGroup, computePassPipeline } from '../gpu/device.js';
import { WGSL_VIEW } from './common.js';

const RC_SLOTS = 1 << 19;       // 16 MB: a quarter full or less for everything within reach of the rays
const RC_STRIDE = 8;
const RC_FIXED = 4096;          // fixed-point steps per exposure unit of radiance
const RC_CAP = 64;              // history kept, in samples
const MAX_AGE = 240;            // frames without a sample before a cell is freed

// WGSL for the passes that read and fill the cache. `group`: the bind group it lives in; the shader also needs `view`
// and the enable flag expression `on` (the tracer's uniform). Callers seed rcRng per invocation.
const wgslRadCache = (group, on) => /* wgsl */`
@group(${group}) @binding(0) var<storage, read_write> rc: array<atomic<u32>>;
const RC_MASK = ${RC_SLOTS - 1}u;
var<private> rcRng: u32 = 1u;
fn rcHash(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rcRand() -> f32 { rcRng = rcHash(rcRng); return f32(rcRng >> 8u) / 16777216.0; }
// Cell edge (m) at a point: 0.25 m within 16 m of the camera, doubling with every doubling of the distance beyond.
fn rcCellSize(p: vec3f) -> f32 {
  return 0.25 * exp2(clamp(floor(log2(max(length(p - view.camPos.xyz), 16.0) / 16.0)), 0.0, 11.0));
}
// x = first slot to probe, y = fingerprint (never 0) of the cell holding p on a surface facing n. The facing is the
// dominant axis with its sign, so the two sides of a wall or a roof never share a cell.
fn rcKey(p: vec3f, n: vec3f) -> vec2u {
  let cs = rcCellSize(p);
  let q = bitcast<vec3u>(vec3i(floor(p / cs)));
  let a = abs(n);
  var face = select(4u, 5u, n.z < 0.0);
  if (a.x >= a.y && a.x >= a.z) { face = select(0u, 1u, n.x < 0.0); }
  else if (a.y >= a.z) { face = select(2u, 3u, n.y < 0.0); }
  let lv = u32(round(log2(cs / 0.25))) * 8u + face;
  let slot = rcHash(q.x + rcHash(q.y + rcHash(q.z + rcHash(lv))));
  let fp = rcHash((q.x * 73856093u) ^ (q.y * 19349663u) ^ (q.z * 83492791u) ^ ((lv + 1u) * 2654435761u));
  return vec2u(slot & RC_MASK, max(fp, 1u));
}
// The cached irradiance / pi at a jittered point around p (rgb), a = 1 when the cell has samples.
fn rcLookup(p: vec3f, n: vec3f) -> vec4f {
  if (!(${on})) { return vec4f(0.0); }
  let cs = rcCellSize(p);
  let t = normalize(cross(select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.9), n));
  let b = cross(n, t);
  let k = rcKey(p + (t * (rcRand() - 0.5) + b * (rcRand() - 0.5)) * cs, n);
  // (probe the whole run: freed slots leave holes, so an empty slot does not end the search)
  for (var i = 0u; i < 8u; i++) {
    let s = ((k.x + i) & RC_MASK) * ${RC_STRIDE}u;
    if (atomicLoad(&rc[s]) == k.y) {
      let rg = unpack2x16float(atomicLoad(&rc[s + 5u]));
      let bn = unpack2x16float(atomicLoad(&rc[s + 6u]));
      return vec4f(rg, bn.x, select(0.0, 1.0, bn.y > 0.0));
    }
  }
  return vec4f(0.0);
}
// Adds one radiance sample L (nits) arriving at p on a surface facing n to that cell, claiming a free slot for a cell
// seen for the first time (dropped when the run of slots is full).
fn rcAdd(p: vec3f, n: vec3f, L: vec3f) {
  let k = rcKey(p, n);
  for (var i = 0u; i < 8u; i++) {
    let s = ((k.x + i) & RC_MASK) * ${RC_STRIDE}u;
    var cur = atomicLoad(&rc[s]);
    if (cur == 0u) {
      let r = atomicCompareExchangeWeak(&rc[s], 0u, k.y);
      cur = select(r.old_value, k.y, r.exchanged);
    }
    if (cur == k.y) {
      let v = vec3u(min(max(L, vec3f(0.0)) * view.sunColor.w, vec3f(16.0)) * ${RC_FIXED}.0);
      atomicAdd(&rc[s + 1u], v.x); atomicAdd(&rc[s + 2u], v.y); atomicAdd(&rc[s + 3u], v.z);
      atomicAdd(&rc[s + 4u], 1u);
      return;
    }
  }
}`;

const RESOLVE_CS = /* wgsl */`
${WGSL_VIEW}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read_write> rc: array<u32>;
@compute @workgroup_size(256) fn resolve(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${RC_SLOTS}u) { return; }
  let s = id.x * ${RC_STRIDE}u;
  if (rc[s] == 0u) { return; }
  let n = rc[s + 4u];
  if (n == 0u) {
    let age = rc[s + 7u] + 1u;
    rc[s + 7u] = age;
    if (age > ${MAX_AGE}u) { for (var i = 0u; i < ${RC_STRIDE}u; i++) { rc[s + i] = 0u; } }
    return;
  }
  let mean = vec3f(f32(rc[s + 1u]), f32(rc[s + 2u]), f32(rc[s + 3u])) / (f32(n) * ${RC_FIXED}.0 * max(view.sunColor.w, 1e-12));
  let rg = unpack2x16float(rc[s + 5u]);
  let bh = unpack2x16float(rc[s + 6u]);
  let h = min(bh.y, ${RC_CAP}.0);
  let c = min(mix(vec3f(rg, bh.x), mean, f32(n) / (h + f32(n))), vec3f(6.0e4));
  rc[s + 5u] = pack2x16float(c.rg);
  rc[s + 6u] = pack2x16float(vec2f(c.b, min(h + f32(n), ${RC_CAP}.0)));
  rc[s + 1u] = 0u; rc[s + 2u] = 0u; rc[s + 3u] = 0u; rc[s + 4u] = 0u; rc[s + 7u] = 0u;
}`;

class RadianceCache {
  async init() {
    this.pResolve = await computePassPipeline('radcache-resolve', RESOLVE_CS, 'resolve');
    this.dummy = storageBuffer('radcache-none', 32);
    this.buf = null;
  }
  // Allocated on first use (Ultra only), kept afterwards.
  get buffer() { return this.buf || this.dummy; }
  enable(viewUbo) {
    if (this.buf) return false;
    this.buf = storageBuffer('radcache', RC_SLOTS * RC_STRIDE * 4);
    this.group = bindGroup(this.pResolve, 0, [viewUbo, this.buf], 'radcache-resolve');
    return true;
  }
  // Forget everything (a new world, or the light changed at a stroke: the moon for the sun, a jump in the time of day).
  clear(enc) { if (this.buf) enc.clearBuffer(this.buf); }
  resolve(enc) {
    if (!this.buf) return;
    const c = enc.beginComputePass({ label: 'radcache' });
    c.setPipeline(this.pResolve); c.setBindGroup(0, this.group);
    c.dispatchWorkgroups(Math.ceil(RC_SLOTS / 256));
    c.end();
  }
}

export { RadianceCache, wgslRadCache };
