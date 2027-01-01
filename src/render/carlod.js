// Which level of a car's meshes is drawn, how one gives way to the next, and the cylinder of its tyres. The levels themselves are
// made when the car is baked (tools/bake/lods.mjs). Pure CPU.
import { ZONE } from '../world/carslot.js';

// Coarsest LOD whose threshold the projected radius (px) has fallen below, with hysteresis against boundary toggling.
function selectLod(px, thresholds, prev, hysteresis = 1.12) {
  let l = 0;
  while (l < thresholds.length) {
    const t = thresholds[l] * (prev > l ? hysteresis : 1);
    if (px >= t) break;
    l++;
  }
  return l;
}

// Per-object time-based dithered cross-fade state (paired with static bayer4 lodFadeKeep in common.js).
class LodFades {
  constructor(n, initial, duration = 0.3) {
    this.cur = new Uint8Array(n).fill(initial);
    this.prev = new Uint8Array(n).fill(initial);
    this.t = new Float32Array(n).fill(duration);
    this.duration = duration;
  }
  reset(i, lod) { this.cur[i] = this.prev[i] = lod; this.t[i] = this.duration; }
  update(i, target, dt) {
    const D = this.duration;
    if (target !== this.cur[i]) {
      if (this.t[i] >= D) { this.prev[i] = this.cur[i]; this.cur[i] = target; this.t[i] = 0; }
      else if (target === this.prev[i]) { this.prev[i] = this.cur[i]; this.cur[i] = target; this.t[i] = D - this.t[i]; }
    }
    if (this.t[i] < D) this.t[i] = Math.min(D, this.t[i] + dt);
  }
  fading(i) { return this.t[i] < this.duration && this.prev[i] !== this.cur[i]; }
  // Number of the 16 Bayer samples that belong to the incoming draw.
  samples(i) { return this.fading(i) ? Math.ceil(16 * this.share(i) - 0.5) : 16; }
  share(i) { const x = Math.min(1, this.t[i] / this.duration); return x * x * (3 - 2 * x); }
}

// At the output resolution, change to medium (≤34k body faces) at
// 120 px projected radius, then to distant (≤9.6k) at 16 px. A 12%
// dead band and a reversible 0.3 s cross-fade keep both stable.
const CAR_LOD_PX = [120, 16];
// The near range covers chase, onboard and nearby opponents at any resolution. Hysteresis (selectLod, 12 %) keeps a
// car on a boundary from switching back and forth.
function carLod(distance, radiusPx, previous = 2) {
  if (distance <= (previous === 0 ? 18 : 16)) return 0;
  return selectLod(radiusPx, CAR_LOD_PX, previous);
}

// The pack uses a fourth body index list (≤198k faces). It retains
// lamps and fine trim, and shares full-resolution wheels with the
// nearest mesh. Only opponents use reduced detail in the main view.
const PACK_LOD = 3, LOD_COUNT = 4;
function carLevel(distance, depth, radius, focalPx, prev, hasPack) {
  const base = carLod(distance, depth > 0 ? focalPx * radius / depth : 0, prev === PACK_LOD ? 0 : prev);
  if (base || !hasPack) return base;
  // Use the near edge of the bounding sphere. Even two successive 0.8 mm
  // plane offsets project to less than half a pixel at the transition.
  const nearest = Math.max(0, depth - radius);
  const pxPerM = prev === PACK_LOD ? 280 : 225;
  return distance > (prev === PACK_LOD ? 7.7 : 9) && nearest * pxPerM > focalPx ? PACK_LOD : 0;
}
// Depth-only indices for the outer sun cascades. Cluster positions at
// the shadow texel scale, retaining the original vertex buffer and rig.
// A slight outward bias keeps the rim of curved surfaces from shrinking.
function shadowIndices(mesh, cell, wheel, openGlass) {
  const { positions: p, zones, parts } = mesh;
  const src = wheel ? mesh.indices : mesh.levels[0] || mesh.indices;
  const buckets = new Map(), remap = new Uint32Array(zones.length);
  const size = Math.min(zones.length, src.length) + 1;
  const best = new Uint32Array(size), cost = new Float32Array(size);
  const centre = wheel ? 0 : 0.44 / cell;
  for (let k = 0; k < src.length; k++) {
    const i = src[k];
    if (remap[i] || (openGlass && zones[i] === ZONE.GLASS)) continue;
    const x = p[3 * i] / cell, y = p[3 * i + 1] / cell, z = p[3 * i + 2] / cell;
    const a = Math.round(x), b = Math.round(y), c = Math.round(z);
    // 11 bits per axis (over 50 m at the finest grid). Moving panels
    // must never share a representative with the body or each other.
    const key = (((parts?.[i] || 0) * 2048 + a) * 2048 + b) * 2048 + c;
    const dx = x - a - 0.27 * Math.sign(x), dy = y - b - 0.27 * Math.sign(y - centre), dz = z - c - 0.27 * Math.sign(z);
    const d = dx * dx + dy * dy + dz * dz;
    let id = buckets.get(key);
    if (!id) { id = buckets.size + 1; buckets.set(key, id); }
    else if (d >= cost[id]) { remap[i] = id; continue; }
    remap[i] = id; best[id] = i; cost[id] = d;
  }
  // Two-sided raster. A face counts once regardless of winding.
  const stride = buckets.size + 1, seen = new Set(), out = new Uint32Array(src.length);
  let n = 0;
  for (let k = 0; k < src.length; k += 3) {
    const a = remap[src[k]], b = remap[src[k + 1]], c = remap[src[k + 2]];
    if (!a || !b || !c || a === b || b === c || c === a) continue;
    const lo = Math.min(a, b, c), hi = Math.max(a, b, c), mid = a + b + c - lo - hi;
    const face = (lo * stride + mid) * stride + hi;
    if (seen.has(face)) continue;
    seen.add(face);
    out[n++] = best[a]; out[n++] = best[b]; out[n++] = best[c];
  }
  return out.subarray(0, n);
}

function wheelCylinder(mesh, fallbackRadius) {
  const p = mesh.positions;
  let radius2 = 0, halfWidth = 0, bead2 = Infinity;
  for (let i = 0; i < mesh.zones.length; i++) {
    if (mesh.zones[i] !== ZONE.TYRE) continue;
    const j = i * 3;
    const x = p[j], y = p[j + 1], z = p[j + 2];
    radius2 = Math.max(radius2, y * y + z * z); bead2 = Math.min(bead2, y * y + z * z);
    halfWidth = Math.max(halfWidth, Math.abs(x));
  }
  return [Math.sqrt(radius2) || fallbackRadius || 0.35, halfWidth || 0.16, radius2 ? Math.sqrt(bead2) : 0.24];
}

export { LOD_COUNT, PACK_LOD, carLevel, LodFades, carLod, shadowIndices, wheelCylinder };
