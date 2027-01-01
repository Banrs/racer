// Both the model and the track relief turn under the hand. Measure the
// throw over several pointer samples and integrate its decay in seconds.
import { clamp, damp } from '../core/math.js';

const EASE = 14, FRICTION = 3.2;
const driftTime = (t) => t <= 0 ? 0 : t < 1.5 ? t * t / 3 : t - 0.75;

class Orbit {
  constructor(limits, maxSpin) { this.limits = limits; this.maxSpin = maxSpin; }
  resetOrbit({ turn, tilt }, idle = 0) {
    this.turn = this.wantTurn = turn; this.tilt = this.wantTilt = tilt;
    this.spin = 0; this.idle = idle; this.held = false;
  }
  hold() { this.held = true; this.idle = this.spin = 0; }
  drag(dx, dy, dt = 1 / 60) {
    if (!this.held) this.hold();
    this.wantTurn -= dx * 3.4; this.wantTilt = clamp(this.wantTilt + dy * 1.9, ...this.limits);
    const t = Math.max(dt, 0.001);
    this.spin = damp(this.spin, clamp(-dx * 3.4 / t, -this.maxSpin, this.maxSpin), 30, t);
  }
  release(delay = 0) {
    this.held = false;
    this.spin *= 1 - clamp((delay - 0.025) / 0.075, 0, 1);
  }
  orbit(dt, still, wait, drift) {
    const last = this.idle;
    this.idle = this.held ? 0 : last + dt;
    if (this.idle > wait && !still) this.wantTurn += drift * (driftTime(this.idle - wait) - driftTime(last - wait));
    this.turn = damp(this.turn, this.wantTurn, EASE, dt);
    this.tilt = damp(this.tilt, this.wantTilt, EASE, dt);
    if (this.held || !this.spin) return;
    // Exact response to a target moving at spin * exp(-FRICTION*t).
    const decay = Math.exp(-FRICTION * dt), step = this.spin / FRICTION;
    this.wantTurn += step * (1 - decay);
    this.turn += step * (1 - decay) - this.spin * (decay - Math.exp(-EASE * dt)) / (EASE - FRICTION);
    this.spin *= decay;
    if (Math.abs(this.spin) < 1e-5) this.spin = 0;
  }
}

export { Orbit };
