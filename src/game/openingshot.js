// How a race comes into the picture: from low behind the car the camera rises and draws in until it is the driving view,
// so nothing jumps when the driver takes over. It follows the car, whether that stands on the grid or rolls toward it.
import { DEG, m4, smoothstep } from '../core/math.js';

const LONG = 4.4, HURRY = 0.7;                               // its length, and what is left of it once the driver takes over (s)
const BACK = 4.2, LOW = 0.45, LENS = 30 * DEG;                // how far behind the driving view it starts (m), over the road (m), its lens

class OpeningShot {
  constructor() { this.t = 0; this.rate = 1; this.world = m4.create(); this.fovY = LENS; }
  get done() { return this.t >= LONG; }
  hurry() { this.rate = Math.max(1, (LONG - this.t) / HURRY); }
  // view: the driving view's world matrix; fovY: its lens; pos: the car (on the road)
  update(dt, view, fovY, pos) {
    this.t = Math.min(LONG, this.t + dt * this.rate);
    const k = smoothstep(0, 1, smoothstep(0, LONG, this.t)), W = view, back = [W[8], W[9], W[10]];
    const flat = Math.hypot(back[0], back[2]) || 1, eye = [W[12], W[13], W[14]];
    const from = [eye[0] + back[0] / flat * BACK, pos[1] + LOW, eye[2] + back[2] / flat * BACK];
    const at = [pos[0] - from[0], pos[1] + 0.7 - from[1], pos[2] - from[2]], l = Math.hypot(...at) || 1;
    let b = back.map((v, i) => -at[i] / l + (v + at[i] / l) * k);
    const m = Math.hypot(...b) || 1; b = b.map((v) => v / m);
    // (upright at first, then with the driving view's own roll)
    let up = [W[4] * k, W[5] * k + 1 - k, W[6] * k];
    let r = [up[1] * b[2] - up[2] * b[1], up[2] * b[0] - up[0] * b[2], up[0] * b[1] - up[1] * b[0]];
    const n = Math.hypot(...r) || 1; r = r.map((v) => v / n);
    up = [b[1] * r[2] - b[2] * r[1], b[2] * r[0] - b[0] * r[2], b[0] * r[1] - b[1] * r[0]];
    m4.fromBasis(this.world, r, up, b, from.map((v, i) => v + (eye[i] - v) * k));
    this.fovY = LENS + (fovY - LENS) * k;
    return this.world;
  }
}

export { OpeningShot };
