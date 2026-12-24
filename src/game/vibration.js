// What the car's wheels and body do, through the motors in a gamepad's grips: kerbs, grass and gravel, a tyre let go, the
// ABS, a gear going in, a knock. The motors only take "this strong for so long", so the strengths are worked out anew
// twenty times a second (and at once for a kick, which would be half gone by its turn) and each order outlasts the gap
// to the next.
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
  knock(dv) { this._kick(clamp(dv / 7, 0.2, 1)); }

  // (one no stronger than what is left of the last waits its turn: a scrape sends no order every frame)
  _kick(j) {
    if (j > 1.5 * this._jolt) this._wait = 0;
    this._jolt = Math.max(this._jolt, j);
  }

  // Of a race's events, those the player's car feels.
  feel(e, car, index) {
    if (e.type === 'wallHit' && e.car === index) this.knock(e.speed || 0);
    else if (e.type === 'collision' && (e.a === index || e.b === index)) this.knock((e.impulse || 0) / car.p.mass);
    // the floor on the road (its load, N): a tap, or a buzz while it stays down
    else if (e.type === 'bottom' && e.car === index) this._kick(clamp((e.load || 0) / 40000, 0, 0.35));
  }

  // pad: the gamepad in use, or null when the player drives with something else, is in a menu or has turned this off.
  update(dt, car, pad) {
    const motors = pad && pad.vibrationActuator;
    if (!motors || typeof motors.playEffect !== 'function' || !car) { this._jolt = 0; this.stop(); return; }
    this._jolt *= Math.exp(-dt / 0.13); this._tick *= Math.exp(-dt / 0.04);
    if (car.gear !== this._gear) { if (this._gear && car.gear && Math.abs(car.speed) > 1) { this._tick = 1; this._wait = 0; } this._gear = car.gear; }
    this._pad = pad;
    if ((this._wait -= dt) > 0) return;
    this._wait = EVERY; this._beat = !this._beat;
    let spin = 0, slide = 0, onKerb = 0;
    for (const w of car.wheels) {
      if (!w.contact) continue;
      if (w.surface === 1) onKerb = Math.max(onKerb, w.load / 4000);      // 1: a kerb
      spin = Math.max(spin, saturate((Math.abs(w.slipRatio) - 0.12) / 0.4));
      slide = Math.max(slide, saturate((w.slip - 1.05) / 1.2));
    }
    const v = Math.abs(car.speed), rough = car.offTrack / 4 * saturate(v / 25);
    // (a light inside wheel on an apex kerb patters, a loaded outside one pounds: full strength from 4 kN)
    const kerb = clamp((car.kerbRumble || 0) * (onKerb > 0 ? 0.4 + 0.6 * onKerb : 1), 0, 1);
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
