// The way from the garage to the race, as a film in one take: from the very picture the title shows, the lights go down
// and strike again one after another, the engine fires, the camera goes round behind the car while the shutter lifts, and
// follows it out into the day. That light fills the picture, and is still there when the race opens on the same car from the same place
// (openingshot.js), where it falls again.
// When the race is on another circuit the first part covers its loading: each panel waits for its share of the work, so
// a pause of the picture falls together with a light coming on, and the shutter lifts once the circuit stands.
// Only what happens when is decided here (studio.js draws it, main.js runs it).
import { clamp, damp, DEG, smoothstep } from '../core/math.js';
import { DOOR, GATE } from '../render/studioroom.js';
import { HANDOVER, between, lookAt, viewFrom, widen } from './shot.js';

const DUSK = 0.5;                                             // the title's light going down (s)
const STRIKE = [0.12, 0.34, 0.34, 0.64, 0.82];                // when each panel strikes at the earliest (s): over the car, sides, ends
const CRANK = 0.7, WAKE = 1.7;                                // the starter, and the shutter at the earliest (s)
const LIFT = 1.15, PULL = 0.75, ACCEL = 6.5;                  // the shutter's travel (s), the car's start after it (s), its pull (m/s2)
const SETTLE = 1.9, ROUND = 1.85;                             // from the title's place to the film's own, and from there round behind the car (s)
const AWAY = -GATE.shutter + 1.4;                             // how far the car goes before the picture is all light (m)
const FLASH = 0.7, CUT = 0.22;                                // how long the light takes to fill it (s), and when the film is cut short
const STEP = 1 / 20;                                          // the longest step: after a pause it goes on, it does not jump

// a panel's light t seconds after it struck: a flash, a dip, and up
const strike = (t) => (t <= 0 ? 0 : t < 0.05 ? 0.55 : t < 0.11 ? 0.12 : 0.2 + 0.8 * smoothstep(0.11, 0.42, t));
const OUT = Math.sqrt(2 * AWAY / ACCEL);                       // how long the car takes to get there (s)

class DriveOut {
  // p: the car's parameters (sim/params.js), radius: its rear wheels'; from: the place (shot.js) and the panels' light of the
  // picture it goes on from, or null: it opens in the dark
  constructor(p, radius, from = null) {
    this.p = p; this.radius = radius; this.from = from;
    this.t = from ? -DUSK : 0; this.clock = 0; this.go = -1; this.lit = STRIKE.map(() => -1);
    this.levels = new Float32Array(DOOR + 1);                  // the room's panels (studioroom.js), the door's light last
    this.gate = 0;                                            // how far the shutter is up, 0 .. 1
    this.travel = 0; this.speed = 0; this.spin = 0; this.squat = 0;
    this.rpm = 0; this.throttle = 0; this.running = false; this.lamps = 0;
    this.flash = 0; this.short = -1;                           // how full of light the picture is, 0 .. 1; when it was cut short
    this.view = null; this.done = false;                       // the camera: eye (from the room's middle), f, fov
  }
  // the title's light is down: the room may change behind it
  get dark() { return this.t >= 0; }
  // the light comes at once
  hurry() { if (this.short < 0) this.short = this.clock; }

  // loaded: how much of the circuit stands, 0 .. 1; ready: whether the room with the way out does; aspect: the picture's
  update(dt, loaded = 1, ready = true, aspect = 16 / 9) {
    dt = Math.min(dt, STEP);
    this.clock += dt;
    this.t = this.t < 0 ? Math.min(0, this.t + dt) : ready ? this.t + dt : 0;
    const { t, lit, p } = this;
    lit.forEach((at, k) => {
      if (at < 0 && t >= STRIKE[k] && loaded >= k / lit.length) lit[k] = t;
      this.levels[k] = t < 0 ? this.from.levels[k] * (1 - smoothstep(-DUSK, -0.06, t)) : lit[k] < 0 ? 0 : strike(t - lit[k]);
    });
    if (this.go < 0 && t >= WAKE && loaded >= 1 && lit[lit.length - 1] >= 0) this.go = t;
    const u = this.go < 0 ? -1 : t - this.go;
    this.gate = smoothstep(0, LIFT, u);
    this.levels[DOOR] = this.gate;
    for (let k = 0; k < DOOR; k++) this.levels[k] *= 1 - 0.6 * smoothstep(0, 0.9, u);       // (the room falls back as the day comes in)

    // the engine: a turn of the starter, a flare, idle, and the pull away in first gear
    const fired = t - CRANK - 0.35, pull = Math.max(0, u - PULL);
    this.running = t >= CRANK;
    this.lamps = smoothstep(0, 0.12, fired);
    this.speed = ACCEL * pull; this.spin += (ACCEL * pull * pull / 2 - this.travel) / this.radius; this.travel = ACCEL * pull * pull / 2;
    this.squat = damp(this.squat, u > PULL ? 1 : 0, 6, dt);
    const idle = p.idleRpm, top = p.redline, drawn = u > PULL - 0.25;
    const want = !this.running ? 0 : fired < 0 ? 260 : fired < 0.22 ? idle + (top - idle) * 0.42 : drawn ? idle + (top - idle) * clamp(0.3 + this.speed * 0.045, 0, 0.92) : idle;
    this.rpm = damp(this.rpm, want, fired < 0.22 ? 16 : 7, dt);
    this.throttle = fired >= 0 && fired < 0.18 ? 0.55 : u > PULL ? 0.7 : drawn ? 0.35 : 0;

    const cut = this.short < 0 ? 0 : (this.clock - this.short) / CUT;
    this.flash = Math.max(clamp((pull - OUT) / FLASH + 1, 0, 1) ** 2.2, smoothstep(0, 1, cut));
    this.done = pull >= OUT || cut >= 1;

    // The camera, told from the car: from the title's place low to the front quarter, drawing slowly in and round while the
    // room wakes, then behind the car, where it is at rest by the time the light has filled the picture.
    const a = 0.62 + 0.3 * (1 - Math.exp(-this.clock / 6)), d = 5.3 + 0.9 * Math.exp(-this.clock * 0.8);
    let at = lookAt([Math.sin(a) * d, 0.5, -Math.cos(a) * d], [0, 0.56, -0.25], widen(31 * DEG, aspect));
    if (this.from) at = between(this.from.place, at, smoothstep(0, 1, smoothstep(0, SETTLE, this.clock)));
    if (u > 0) at = between(at, lookAt(HANDOVER.eye, HANDOVER.at, widen(HANDOVER.fov, aspect)), smoothstep(0, ROUND, u));
    this.view = viewFrom(at); this.view.eye[2] -= this.travel;
  }
}

export { DriveOut };
