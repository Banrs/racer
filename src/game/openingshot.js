// How a race comes into the picture: from the place where the film out of the garage left the car (shot.js HANDOVER), low
// behind it, the camera rises and draws in until it is the driving view, so nothing jumps when the driver takes over. It
// follows the car, whether that stands on the grid or rolls toward it.
import { clamp, lerp, m4, quat, smoothstep, v3 } from '../core/math.js';
import { HANDOVER, easeShot, widen } from './shot.js';

const LONG = 2.6, HURRY = 0.6;                               // its length, and what is left of it once the driver takes over (s)
const UP = [0, 1, 0], BACK = v3.normalize([], HANDOVER.eye.map((v, k) => v - HANDOVER.at[k]));

class OpeningShot {
  constructor() {
    this.t = 0; this.duration = LONG; this.world = m4.create(); this.fovY = HANDOVER.fov;
    this.eye = []; this.back = []; this.right = []; this.up = [];
  }
  get done() { return this.t >= this.duration; }
  hurry() {
    if (this.duration - this.t <= HURRY) return;
    // Carry the original quintic's position, velocity and acceleration
    // into the shorter move. Derivatives below use units of one HURRY.
    const u = this.t / LONG, r = HURRY / LONG, d = u * (1 - u);
    this.skip = { k: easeShot(this.t, LONG), v: 30 * d * d * r, a: 60 * d * (1 - 2 * u) * r * r };
    this.t = 0; this.duration = HURRY;
  }
  update(dt, view, fovY, car, aspect = 16 / 9) {
    this.t = Math.min(this.duration, this.t + dt);
    let k = easeShot(this.t, this.duration);
    if (this.skip) {
      const u = this.t / HURRY, { k: start, v, a } = this.skip;
      k = lerp(start, 1, k) + u * (1 - u) ** 3 * (v * (1 + 3 * u) + a * u * 0.5);
    }
    // Start in the car's axes even on a bank. End in the driving camera's.
    const { eye, up, right, back } = this;
    quat.point(eye, car.pos, car.quat, HANDOVER.eye);
    quat.rotate(back, car.quat, BACK); quat.rotate(up, car.quat, UP);
    for (let i = 0; i < 3; i++) {
      eye[i] = lerp(eye[i], view[12+i], k);
      back[i] = lerp(back[i], view[8+i], k);
      up[i] = lerp(up[i], view[4+i], k);
    }
    v3.normalize(back, back);
    v3.normalize(right, v3.cross(right, up, back));
    this.fovY = lerp(widen(HANDOVER.fov, aspect), fovY, k);
    return m4.fromBasis(this.world, right, v3.cross(up, back, right), back, eye);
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
