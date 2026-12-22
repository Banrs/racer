// What the car's wheels and body do, through the motors in a gamepad's grips: kerbs, grass and gravel, a tyre let go, the
// ABS, a gear going in, a knock. The motors only take "this strong for so long", so the strengths are worked out anew
// twenty times a second and each order outlasts the gap to the next.
import { clamp, saturate } from '../core/math.js';

const EVERY = 0.05, LASTS = 110;      // s between orders; ms each one runs
const LEAST = 0.02;                   // (a motor does not turn below about this)

class Vibration {
  constructor() {
    this.strong = 0; this.weak = 0;   // the last order: the heavy motor's strength and the light one's
    this._wait = 0; this._gear = 0; this._beat = false;
    this._jolt = 0; this._tick = 0;   // a knock and a gear change, dying away
    this._pad = null;
  }

  // A knock: the change of the car's speed in it, m/s.
  knock(dv) { this._jolt = Math.max(this._jolt, clamp(dv / 7, 0.2, 1)); }

  // Of a race's events, those the player's car feels.
  feel(e, car, index) {
    if (e.type === 'wallHit' && e.car === index) this.knock(e.speed || 0);
    else if (e.type === 'collision' && (e.a === index || e.b === index)) this.knock((e.impulse || 0) / car.p.mass);
  }

  // pad: the gamepad in use, or null when the player drives with something else, is in a menu or has turned this off.
  update(dt, car, pad) {
    const motors = pad && pad.vibrationActuator;
    if (!motors || typeof motors.playEffect !== 'function' || !car) { this.stop(); return; }
    this._jolt *= Math.exp(-dt / 0.13); this._tick *= Math.exp(-dt / 0.04);
    if (car.gear !== this._gear) { if (this._gear && car.gear && Math.abs(car.speed) > 1) this._tick = 1; this._gear = car.gear; }
    this._pad = pad;
    if ((this._wait -= dt) > 0) return;
    this._wait = EVERY; this._beat = !this._beat;
    let spin = 0, slide = 0;
    for (const w of car.wheels) {
      if (!w.contact) continue;
      spin = Math.max(spin, saturate((Math.abs(w.slipRatio) - 0.12) / 0.4));
      slide = Math.max(slide, saturate((w.slip - 1.05) / 1.2));
    }
    const v = Math.abs(car.speed), kerb = clamp(car.kerbRumble || 0, 0, 1), rough = car.offTrack / 4 * saturate(v / 25);
    // (the ABS lets the brakes go and take hold again: one order on, one off)
    const abs = car.absActive && v > 3 ? (this._beat ? 0.4 : 0.05) : 0;
    const moving = saturate(v / 6);
    const strong = clamp(Math.max(0.6 * kerb, (this._beat ? 0.45 : 0.3) * rough, 0.3 * this._tick, this._jolt), 0, 1);
    const weak = clamp(Math.max(0.35 * kerb, 0.2 * rough, 0.5 * spin * moving, 0.35 * slide * moving, abs, 0.8 * this._jolt), 0, 1);
    if (strong < LEAST && weak < LEAST) { this.stop(); return; }
    this.strong = strong; this.weak = weak;
    // (an order cut short by the next one, or by a pad pulled out, is no error)
    Promise.resolve(motors.playEffect('dual-rumble', { duration: LASTS, strongMagnitude: strong, weakMagnitude: weak })).catch(() => {});
  }

  stop() {
    if (!this.strong && !this.weak) return;
    this.strong = this.weak = 0;
    const motors = this._pad && this._pad.vibrationActuator;
    if (motors && typeof motors.reset === 'function') Promise.resolve(motors.reset()).catch(() => {});
  }
}

export { Vibration };
