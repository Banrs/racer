// The way from the garage to the race, as a short film: in the dark studio the panels strike one after another, the engine
// fires, the shutter lifts and the car drives out into the light, which fills the picture until the race stands behind it.
// When the race is on another circuit the first part covers its loading: each panel waits for its share of the work, so
// a pause of the picture falls together with a light coming on, and the shutter lifts once the circuit stands.
// Only what happens when is decided here (studio.js draws it, main.js runs it).
import { clamp, damp, DEG, smoothstep } from '../core/math.js';
import { DOOR, GATE } from '../render/studioroom.js';

const STRIKE = [0.2, 0.42, 0.42, 0.72, 0.9];                  // when each panel strikes at the earliest (s): over the car, sides, ends
const CRANK = 0.8, WAKE = 1.9;                                // the starter, and the shutter at the earliest (s)
const LIFT = 1.15, PULL = 0.65, ACCEL = 6.5;                  // the shutter's travel (s), the car's start after it (s), its pull (m/s2)
const AWAY = -GATE.shutter + 1.4;                             // how far the car goes before the picture is all light (m)
const STEP = 1 / 20;                                          // the longest step: after a pause it goes on, it does not jump

// a panel's light t seconds after it struck: a flash, a dip, and up
const strike = (t) => (t <= 0 ? 0 : t < 0.05 ? 0.55 : t < 0.11 ? 0.12 : 0.2 + 0.8 * smoothstep(0.11, 0.42, t));

class DriveOut {
  // p: the car's parameters (sim/params.js), radius: its rear wheels'
  constructor(p, radius) {
    this.p = p; this.radius = radius;
    this.t = 0; this.go = -1; this.lit = STRIKE.map(() => -1);
    this.levels = new Float32Array(DOOR + 1);                  // the room's panels (studioroom.js), the door's light last
    this.gate = 0;                                            // how far the shutter is up, 0 .. 1
    this.travel = 0; this.speed = 0; this.spin = 0; this.squat = 0;
    this.rpm = 0; this.throttle = 0; this.running = false; this.lamps = 0;
    this.glare = 1;                                           // the exposure over the room's own
    this.eye = [0, 0, 0]; this.at = [0, 0, 0]; this.fov = 30 * DEG; this.cut = true; this.done = false;
  }

  // loaded: how much of the circuit stands, 0 .. 1
  update(dt, loaded = 1) {
    dt = Math.min(dt, STEP);
    this.t += dt;
    const { t, lit, p } = this, before = this.go < 0;
    lit.forEach((at, k) => {
      if (at < 0 && t >= STRIKE[k] && loaded >= k / lit.length) lit[k] = t;
      this.levels[k] = lit[k] < 0 ? 0 : strike(t - lit[k]);
    });
    if (before && t >= WAKE && loaded >= 1 && lit[lit.length - 1] >= 0) this.go = t;
    const u = this.go < 0 ? -1 : t - this.go;
    this.cut = this.t === dt || (before && u >= 0);             // (a new picture: nothing to carry over from the one before)
    this.gate = smoothstep(0, LIFT, u);
    this.levels[DOOR] = this.gate;
    for (let k = 0; k < DOOR; k++) this.levels[k] *= 1 - 0.6 * smoothstep(0, 0.9, u);       // (the room falls back as the day comes in)

    // the engine: a turn of the starter, a flare, idle, and the pull away in first gear
    const fired = t - CRANK - 0.35, pull = Math.max(0, u - PULL);
    this.running = t >= CRANK;
    this.lamps = smoothstep(0, 0.12, fired);
    this.speed = u > PULL ? ACCEL * pull : 0;
    this.travel += this.speed * dt; this.spin += this.speed * dt / this.radius;
    this.squat = damp(this.squat, u > PULL ? 1 : 0, 6, dt);
    const idle = p.idleRpm, top = p.redline, drawn = u > PULL - 0.25;
    const want = !this.running ? 0 : fired < 0 ? 260 : fired < 0.22 ? idle + (top - idle) * 0.42 : drawn ? idle + (top - idle) * clamp(0.3 + this.speed * 0.045, 0, 0.92) : idle;
    this.rpm = damp(this.rpm, want, fired < 0.22 ? 16 : 7, dt);
    this.throttle = fired >= 0 && fired < 0.18 ? 0.55 : u > PULL ? 0.7 : drawn ? 0.35 : 0;

    const out = smoothstep(AWAY * 0.35, AWAY, this.travel);
    this.glare = Math.exp(out * 3.2);
    this.done = this.travel >= AWAY;
    // two pictures: low off the nose while the room wakes, drawing slowly in and round; then from behind the car, low, with
    // the shutter ahead of it
    if (u < 0) {
      const a = 0.62 - 0.05 * t, d = 5.3 + 0.9 * Math.exp(-t * 0.8);
      this._shot(Math.sin(a) * d, 0.5, -Math.cos(a) * d, 0, 0.56, -0.25, 31);
    } else this._shot(1.75 - 0.35 * u, 0.62 + 0.05 * u, 5.7 - 0.5 * u - 0.12 * this.travel, 0.15 * (1 - this.gate), 0.72, -7 - 0.4 * this.travel, 40);
  }
  _shot(x, y, z, ax, ay, az, fov) {
    this.eye[0] = x; this.eye[1] = y; this.eye[2] = z; this.at[0] = ax; this.at[1] = ay; this.at[2] = az; this.fov = fov * DEG;
  }
}

export { DriveOut };
