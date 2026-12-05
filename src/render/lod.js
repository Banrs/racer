// Level-of-detail selection and transitions shared by the renderers (see also lodFadeKeep in common.js).
//
// Selection by projected size (Luebke et al., "Level of Detail for 3D Graphics", 2002, ch. 4; Karis et al., "Nanite:
// A Deep Dive", SIGGRAPH 2021): an LOD is used once the object is small enough on screen that its simplification
// shows by no more than a pixel or so, measured at the render resolution and field of view. Each boundary has a
// hysteresis band (the object must come back past the boundary by a margin before it switches back), so an object
// sitting on a boundary does not toggle.
//
// Transitions by a time-based dithered cross-fade (Unity's LOD Group "animated cross-fading"; UE's dithered LOD
// transition): for a moment both LODs are drawn, the incoming one in a growing share of the pixels and the outgoing
// one in exactly the rest (complementary interleaved-gradient-noise masks, Jimenez 2014), animated per frame so the
// temporal resolve (FSR 3.1) averages the two. Fading over a fixed time keeps the transition as gentle at race
// speed as when crawling, where a fade over distance would be crossed in a couple of frames at 300 km/h.

// Projected radius in pixels of a sphere of radius r at view depth z, for a vertical focal length of f pixels
// (f = render height / 2 / tan(fovY / 2)).
const projectedPx = (r, z, f) => (z > 0 ? r * f / z : 0);

// Coarsest LOD whose threshold the projected size has fallen below. thresholds[l]: the projected radius (px) below
// which LOD l + 1 may be used, descending. prev: the LOD in use; a switch to a finer level needs the size to exceed
// the threshold by the hysteresis factor.
function selectLod(px, thresholds, prev, hysteresis = 1.12) {
  let l = 0;
  while (l < thresholds.length) {
    const t = thresholds[l] * (prev > l ? hysteresis : 1);
    if (px >= t) break;
    l++;
  }
  return l;
}

// Per-object cross-fade state: cur = LOD drawn in full when settled, prev = the LOD fading out, t = seconds into the
// fade. share(): the incoming LOD's share of the pixels (0..1), or 1 when settled.
class LodFades {
  constructor(n, initial, duration = 0.3) {
    this.cur = new Uint8Array(n).fill(initial);
    this.prev = new Uint8Array(n).fill(initial);
    this.t = new Float32Array(n).fill(duration);
    this.duration = duration;
  }
  // Settles object i at a LOD with no fade (a camera cut, a car reset).
  reset(i, lod) { this.cur[i] = this.prev[i] = lod; this.t[i] = this.duration; }
  // Advances object i by dt toward the LOD target. A reversal mid-fade runs the same fade backwards; a further jump
  // mid-fade completes the current one first.
  update(i, target, dt) {
    const D = this.duration;
    if (target !== this.cur[i]) {
      if (this.t[i] >= D) { this.prev[i] = this.cur[i]; this.cur[i] = target; this.t[i] = 0; }
      else if (target === this.prev[i]) { this.prev[i] = this.cur[i]; this.cur[i] = target; this.t[i] = D - this.t[i]; }
    }
    if (this.t[i] < D) this.t[i] = Math.min(D, this.t[i] + dt);
  }
  fading(i) { return this.t[i] < this.duration && this.prev[i] !== this.cur[i]; }
  // smoothstep over the fade: the share changes slowly at either end, where a step would show most
  share(i) { const x = Math.min(1, this.t[i] / this.duration); return x * x * (3 - 2 * x); }
}

export { projectedPx, selectLod, LodFades };
