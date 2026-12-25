// How a race comes into the picture: from the place where the film out of the garage left the car (shot.js HANDOVER), low
// behind it, the camera rises and draws in until it is the driving view, so nothing jumps when the driver takes over. It
// follows the car, whether that stands on the grid or rolls toward it.
import { clamp, m4, quat, smoothstep } from '../core/math.js';
import { HANDOVER, widen } from './shot.js';

const LONG = 2.6, HURRY = 0.6;                               // its length, and what is left of it once the driver takes over (s)
const unit = (v) => { const l = Math.hypot(...v) || 1; return v.map((x) => x / l); };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

class OpeningShot {
  constructor() { this.t = 0; this.rate = 1; this.world = m4.create(); this.fovY = HANDOVER.fov; }
  get done() { return this.t >= LONG; }
  hurry() { this.rate = Math.max(1, (LONG - this.t) / HURRY); }
  // view: the driving view's world matrix; fovY: its lens; car: the car's pose (pos, on the road, and quat); aspect: the picture's
  update(dt, view, fovY, car, aspect = 16 / 9) {
    this.t = Math.min(LONG, this.t + dt * this.rate);
    const k = smoothstep(0, 1, smoothstep(0, LONG, this.t)), W = view, { pos } = car, lens = widen(HANDOVER.fov, aspect);
    // (in the car's own axes, so on a slope too it stands in the picture as it stood in the studio)
    const [right, up, aft] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map((v) => quat.rotate([0, 0, 0], car.quat, v));
    const place = ([x, y, z]) => [0, 1, 2].map((i) => right[i] * x + up[i] * y + aft[i] * z);
    const from = place(HANDOVER.eye), look = place(HANDOVER.at), b0 = unit(from.map((v, i) => v - look[i]));
    const b = unit(b0.map((v, i) => v + (W[8 + i] - v) * k)), r = unit(cross(up.map((v, i) => v + (W[4 + i] - v) * k), b));
    m4.fromBasis(this.world, r, cross(b, r), b, from.map((v, i) => pos[i] + v + (W[12 + i] - pos[i] - v) * k));
    this.fovY = lens + (fovY - lens) * k;
    return this.world;
  }
}

// What is heard over the same cut: the film leaves the engine at the revs of the way out, and the race has its car idling on the
// grid or rolling in some other gear. The note goes from the one to the other in the time an engine takes for it.
class OpeningRevs {
  constructor({ rpm, speed }) { this.rpm = rpm; this.speed = speed; this.t = 0; this.long = 0; }
  // car: the race's; returns the revs and speed to be heard, or null once they are the car's own
  update(dt, car) {
    this.long ||= 0.5 + 1.6 * clamp(Math.abs(this.rpm - car.rpm) / (car.p.redline - car.p.idleRpm), 0, 1);
    this.t += dt;
    if (this.t >= this.long) return null;
    const k = 1 - smoothstep(0, this.long, this.t), to = (a, b) => b + (a - b) * k;
    return { rpm: to(this.rpm, car.rpm), speed: to(this.speed, car.speed) };
  }
}

export { OpeningShot, OpeningRevs };
