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
  share(i) { const x = Math.min(1, this.t[i] / this.duration); return x * x * (3 - 2 * x); }
}

// Projected radius (px at the output resolution) below which the medium (45k triangles) and the far (12k) mesh are
// used: chosen by screen-space error. Measured at 1080p by rendering one car at each LOD from 10 to
// 80 m: the medium mesh still differed from the full one in ~1350 pixels at 133 px (25 m) and
// ~570 at 95 px; the far mesh, a coarse decimation whose holes and slivers sparkle, from the medium in ~900 at
// 74 px and still ~280 at 30 px (110 m), so it waits until a car is a few dozen pixels long. Switching
// earlier changes thousands of pixels at once. Each switch is a 0.3 s cross-fade (cars.js).
const CAR_LOD_PX = [120, 16];
// The near range covers chase, onboard and nearby opponents at any resolution. Hysteresis (selectLod, 12 %) keeps a
// car on a boundary from switching back and forth.
function carLod(distance, radiusPx, previous = 2) {
  if (distance <= (previous === 0 ? 18 : 16)) return 0;
  return selectLod(radiusPx, CAR_LOD_PX, previous);
}

// A fourth index list for dense CAD bodies in the pack. Unlike the medium
// and distant levels this never unlocks boundaries, drops faces to hit a
// budget, or simplifies lamps. Keep the hero mesh for a close inspection.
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

export { LOD_COUNT, PACK_LOD, carLevel, LodFades, carLod, wheelCylinder };
