// The way from the garage to the race, as a film in one take: from the very picture the title shows, the lights go down
// and strike again one after another, the engine fires, the camera goes round behind the car while the shutter lifts, and
// follows it out into the day. That light fills the picture, and is still there when the race opens on the same car from the same place
// (openingshot.js), where it falls again.
// The circuit is built behind it, and the film is there to cover that, not to add to it: each panel waits for its share of
// the work, the shutter lifts on the last of it, and the car sets off as soon as what is left fits into its way out.
// Only what happens when is decided here (studio.js draws it, main.js runs it).
import { clamp, damp, DEG, smoothstep } from '../core/math.js';
import { RAD_TO_RPM, SIM_HZ } from '../sim/params.js';
import { DOOR, GATE } from '../render/studioroom.js';
import { HANDOVER, between, easeShot, lookAt, viewFrom, widen } from './shot.js';

const DUSK = 0.4;                                             // the title's light going down (s)
const STRIKE = [0.08, 0.26, 0.26, 0.5, 0.66];                // when each panel strikes at the earliest (s): over the car, sides, ends
const SHARE = 0.14;                                           // how much more of the work each panel waits for
const CRANK = 0.45, WAKE = 1.2;                                // the starter, and the shutter at the earliest (s)
const LIFT = 1.1, PULL = 0.6, ACCEL = 8.5;                  // the shutter's travel (s), the car's start after it at the earliest (s), its pull (m/s2)
const ENTRY = 0.62;                                         // front quarter from which the camera follows the car (rad)
const SETTLE = 1.9, ROUND = 1.85;                             // from the title's place to the film's own, and from there round behind the car (s)
const AWAY = -GATE.shutter + 1.4;                             // how far the car goes before the picture is all light (m)
const SPARE = 0.15;                                           // by how much the work is to be done before the film (s)
const FLASH = 0.6, CUT = 0.22;                                // how long the light takes to fill it (s), and when the film is cut short
const STEP = 1 / 10;                                          // the longest step: after a pause it goes on, it does not jump. (Slow pictures do not slow it)

// a panel's light t seconds after it struck: a flash, a dip, and up
const strike = (t) => (t <= 0 ? 0 : t < 0.05 ? 0.55 : t < 0.11 ? 0.12 : 0.2 + 0.8 * smoothstep(0.11, 0.42, t));
const OUT = Math.sqrt(2 * AWAY / ACCEL);                       // how long the car takes to get there (s)

// Bring in and release traction over equal ramps. The integral and centre
// of this trapezoid preserve the exit speed, distance and timing of the shot.
const RAMP = 0.24, JERK = ACCEL * OUT / (RAMP * (OUT - RAMP));

const BRAKE = 12 / (ACCEL * OUT);   // limit the slowdown to 12 m/s² even at exit speed

// One side of a symmetric axle. Motion relative to the static ride height,
// positive in compression. The wheel rate and the radial tyre act in series.
class Corner {
  constructor(mass, rate, damper) {
    this.mass = mass; this.rate = rate; this.damper = damper;
    this.comp = this.speed = this.press = 0;
  }
  step(load, tyre, dt) {
    this.speed += (load - this.rate * this.comp - this.damper * this.speed) * dt / this.mass;
    this.comp += this.speed * dt;
    this.press = (this.rate * this.comp + this.damper * this.speed) / tyre;
  }
  get drop() { return this.comp + this.press; }
}

class DriveOut {
  // p: the car's parameters (sim/params.js), radius: its rear wheels'; from: the place (shot.js) and the panels' light of the
  // picture it goes on from, or null: it opens in the dark
  constructor(p, radius, from = null) {
    this.p = p; this.radius = radius; this.from = from;
    this.t = from ? -DUSK : 0; this.clock = 0; this.go = -1; this.lit = STRIKE.map(() => -1);
    this.levels = new Float32Array(DOOR + 1);                  // the room's panels (studioroom.js), the door's light last
    this.gate = 0;                                            // how far the shutter is up, 0 .. 1
    this.pull = 0; this.left = Infinity; this.rate = 1;                       // how long the car has pulled, and what is left of the work, as far as can be told (s)
    this.travel = this.speed = 0;
    this.front = new Corner(p.mass * p.frontWeight / 2 - p.unsprungF, p.springF, p.damperF);
    this.rear = new Corner(p.mass * (1 - p.frontWeight) / 2 - p.unsprungR, p.springR, p.damperR);
    this.rpm = 0; this.throttle = 0; this.running = false; this.lamps = 0;
    this.flash = 0; this.short = -1;                           // how full of light the picture is, 0 .. 1; when it was cut short
    this.view = null; this.done = false;                       // the camera: eye (from the room's middle), f, fov
  }
  // the title's light is down: the room may change behind it
  get dark() { return this.t >= 0; }
  // the light comes at once
  hurry() { if (this.short < 0) this.short = this.clock; }

  // loaded: how much of the work on the circuit is done, 0 .. 1, in time; ready: whether the room with the way out does; aspect: the picture's
  update(dt, loaded = 1, ready = true, aspect = 16 / 9) {
    dt = clamp(dt, 0, STEP);
    const steps = Math.max(1, Math.ceil(dt * SIM_HZ));
    for (let i = 0; i < steps && !this.done; i++) this._advance(dt / steps, loaded, ready);
    this._frame(aspect);
  }
  _advance(dt, loaded, ready) {
    this.clock += dt;
    this.t = this.t < 0 ? Math.min(0, this.t + dt) : ready ? this.t + dt : 0;
    const { t, lit, p } = this;
    lit.forEach((at, k) => {
      if (at < 0 && t >= STRIKE[k] && loaded >= k * SHARE) lit[k] = t;
      this.levels[k] = t < 0 ? this.from.levels[k] * (1 - smoothstep(-DUSK, -0.06, t)) : lit[k] < 0 ? 0 : strike(t - lit[k]);
    });
    // (the work goes on at the pace it had so far)
    this.left = loaded >= 1 ? 0 : loaded > 0 ? this.clock * (1 - loaded) / loaded : Infinity;
    if (this.go < 0 && t >= WAKE && lit[lit.length - 1] >= 0 && this.left < PULL + OUT - SPARE) this.go = t;
    const u = this.go < 0 ? -1 : t - this.go;
    this.gate = smoothstep(0, LIFT, u);
    this.levels[DOOR] = this.gate;
    for (let k = 0; k < DOOR; k++) this.levels[k] *= 1 - 0.6 * smoothstep(0, 0.9, u);       // (the room falls back as the day comes in)

    // the engine: a turn of the starter, a flare that falls to idle as fast as its own weight lets it, and the pull away in first gear,
    // the clutch slipping until the wheels have caught up. The driver lifts as the light fills the picture (openingshot.js has what follows)
    const fired = t - CRANK - 0.35;
    // (should what is left take longer than it seemed, the car goes gently, and the light waits for it)
    const moving = this.pull > 0 || (u >= PULL && this.left < OUT - SPARE);
    // Leave enough distance to stop if loading stalls. When it catches up
    // restore the clock continuously, using only the spare traction.
    const remaining = OUT - this.pull, old = this.rate;
    const target = loaded >= 1 ? 1 : Math.min(1, remaining / Math.max(this.left, 0.1),
      Math.sqrt(2 * BRAKE * Math.max(0, remaining - 0.03)));
    const rate = this.rate = moving ? clamp(target, old - BRAKE * dt, old + BRAKE * (1 - 0.8 * old * old) * dt) : 1;
    const pull = this.pull = Math.min(OUT, this.pull + (moving ? (old + rate) * dt * 0.5 : 0)), away = pull > 0;
    this.running = t >= CRANK;
    this.lamps = smoothstep(0, 0.12, fired);
    const mid = Math.max(0, pull - RAMP), end = Math.max(0, pull - OUT + RAMP);
    this.travel = JERK * (pull ** 3 - mid ** 3 - end ** 3) / 6;
    const v = rate * JERK * (pull * pull - mid * mid - end * end) / 2;
    const accel = dt ? (v - this.speed) / dt : 0;
    const transfer = p.mass * accel * p.cgHeight / (2 * p.wheelbase);
    this.front.step(-transfer, p.tyreRate, dt);
    this.rear.step(transfer, p.tyreRate, dt);
    this.speed = v;
    const idle = p.idleRpm, slip = idle + (p.launchRpm - idle) * 0.25, drawn = away || u > PULL - 0.25, flare = fired >= 0 && fired < 0.2;
    const road = this.speed * p.ratios[0] / this.radius * RAD_TO_RPM;
    const want = !this.running ? 0 : fired < 0 ? 260 : flare ? idle + (p.redline - idle) * 0.36 : drawn ? Math.max(road, slip) : idle;
    this.rpm = damp(this.rpm, want, flare ? 13 : want < this.rpm ? 3.5 : 9, dt);
    this.throttle = damp(this.throttle, flare ? 0.5 : away ? 0.6 * (1 - smoothstep(OUT - 0.45, OUT - 0.1, pull)) : drawn ? 0.25 : 0, 18, dt);

    const cut = this.short < 0 ? 0 : (this.clock - this.short) / CUT;
    this.flash = Math.max(clamp((pull - OUT) / FLASH + 1, 0, 1) ** 2.2, smoothstep(0, 1, cut));
    this.done = loaded >= 1 && (pull >= OUT || cut >= 1);
  }

  _frame(aspect) {
    const u = this.go < 0 ? -1 : this.t - this.go;
    // The camera, told from the car: from the title's place low to the front quarter, drawing slowly in and round while the
    // room wakes, then behind the car, where it is at rest by the time the light has filled the picture.
    const a = ENTRY + 0.3 * (1 - Math.exp(-this.clock / 6)), d = 5.3 + 0.9 * Math.exp(-this.clock * 0.8);
    let at = lookAt([Math.sin(a) * d, 0.5, -Math.cos(a) * d], [0, 0.56, -0.25], widen(31 * DEG, aspect));
    if (this.from) at = between(this.from.place, at, easeShot(this.clock, SETTLE), ENTRY);
    if (u > 0) at = between(at, lookAt(HANDOVER.eye, HANDOVER.at, widen(HANDOVER.fov, aspect)), easeShot(u, ROUND));
    this.view = viewFrom(at); this.view.eye[2] -= this.travel;
  }
}

export { DriveOut };
