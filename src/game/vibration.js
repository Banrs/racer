// Gamepad API, GamepadHapticEffectType. Keep peaks between 20 Hz orders so
// a one-frame kerb strike or brake release survives a fast render loop.
import { clamp, saturate } from '../core/math.js';
import { G } from '../sim/params.js';
import { SURF } from '../world/track/track.js';

const EVERY = 0.05, LASTS = 110, LEAST = 0.02; // s, ms, motor dead zone

class Vibration {
  constructor() {
    this._motors = null;
    this._clear();
  }

  _clear() {
    this._wait = this._gear = this._tick = this._jolt = this._release = 0;
    this.strong = this.weak = this._left = this._right = this._heavy = this._light = 0;
  }

  knock(dv) { this._kick(clamp(dv / 7, 0.2, 1)); }

  _kick(j) {
    if (j > 1.5 * this._jolt) this._wait = 0;
    this._jolt = Math.max(this._jolt, j);
  }

  feel(e, car, index) {
    if (e.type === 'wallHit' && e.car === index) this.knock(e.speed || 0);
    else if (e.type === 'collision' && (e.a === index || e.b === index)) this.knock((e.impulse || 0) / car.p.mass);
    else if (e.type === 'bottom' && e.car === index) this._kick(clamp((e.load || 0) / 40000, 0, 0.35));
  }

  update(dt, car, pad) {
    const motors = pad?.vibrationActuator;
    if (!car || !motors?.playEffect) { this.stop(); return; }
    if (motors !== this._motors) {
      if (this._motors) this.stop();
      this._motors = motors;
      this._triggers = motors.effects?.includes('trigger-rumble');
    }
    if (car.gear !== this._gear) {
      if (this._gear && car.gear && car.speed > 1) { this._tick = 1; this._wait = 0; }
      this._gear = car.gear;
    }

    const { p, gear, speed } = car, moving = saturate(speed / 6), corner = p.mass * G / 4;
    const peak = car.tire?.kPeak || 0.1, knee = p.damperKnee;
    let lock = 0, spin = 0, slide = 0, release = 0, kerb = 0, bump = 0;
    for (const w of car.wheels) {
      if (!w.contact) continue;
      const load = Math.sqrt(saturate((w.load ?? corner) / corner));
      if (w.surface === SURF.KERB) kerb = Math.max(kerb, 0.3 + 0.7 * load);
      // Digressive damper dissipation (W) separates impacts from slow pitch and roll.
      const v = Math.abs(w.compVel);
      if (v > knee) bump = Math.max(bump, v * w.damper * (knee + (v - knee) * p.damperHigh));
      const ratio = (w.vl < 0 ? -1 : 1) * w.slipRatio / (peak * (w.peak || 1));
      lock = Math.max(lock, load * saturate((-ratio - 0.85) / 1.4));
      spin = Math.max(spin, load * saturate((ratio - 0.85) / 1.4));
      slide = Math.max(slide, load * saturate((w.slip - 1.05) / 1.2));
      release = Math.max(release, 1 - (w.absF ?? 0.5));
    }
    const rough = car.offTrack / 4 * saturate(speed / 25);
    const rumble = (car.kerbRumble || 0) * (kerb || 1);
    const abs = car.absActive && speed > 3 ? Math.sqrt(release) : 0;
    const tc = car.tcActive ? Math.sqrt(saturate(1 - car.tcF)) : 0;
    this._heavy = Math.max(this._heavy, 0.6 * rumble, 0.4 * rough, 0.45 * saturate(bump / p.mass), 0.3 * this._tick, this._jolt);
    this._light = Math.max(this._light, 0.35 * rumble, 0.2 * rough, moving * Math.max(0.4 * spin, 0.4 * lock, 0.35 * slide, 0.5 * abs), 0.8 * this._jolt);
    // Follow the actual ABS release transient. Leave headroom for the next cycle.
    const pulse = abs ? saturate((release - this._release) / Math.max(0.02, 20 * dt)) : 0;
    this._release = release;
    const brake = car.brake > 0 ? moving * Math.sqrt(car.brake) * (0.6 * Math.max(lock, abs) + 0.3 * pulse) : 0;
    const drive = car.throttle > 0 ? moving * Math.sqrt(car.throttle) * 0.65 * Math.max(spin, tc) : 0;
    const reverse = gear < 0 && car.assists?.autoGears;
    this._left = Math.max(this._left, reverse ? drive : brake);
    this._right = Math.max(this._right, reverse ? brake : drive);
    this._jolt *= Math.exp(-dt / 0.13); this._tick *= Math.exp(-dt / 0.04);
    if ((this._wait -= dt) > 1e-6) return;
    this._wait = EVERY + Math.min(0, this._wait % EVERY);

    const leftTrigger = this._left, rightTrigger = this._right;
    const strongMagnitude = this._heavy, weakMagnitude = this._light;
    this._heavy = this._light = this._left = this._right = 0;
    const trigger = this._triggers && Math.max(leftTrigger, rightTrigger) >= LEAST;
    if (!trigger && Math.max(strongMagnitude, weakMagnitude) < LEAST) { this._reset(); return; }
    this.strong = strongMagnitude; this.weak = weakMagnitude;
    this._active = true;
    // Older devices can reject a reported effect or disconnect mid-order.
    const fallback = () => { if (trigger && motors === this._motors) { this._triggers = false; this._wait = 0; } };
    try {
      const kind = trigger ? 'trigger-rumble' : 'dual-rumble';
      Promise.resolve(motors.playEffect(kind, { duration: LASTS, strongMagnitude, weakMagnitude, leftTrigger, rightTrigger })).catch(fallback);
    } catch { fallback(); }
  }

  _reset() {
    this.strong = this.weak = 0;
    if (!this._active) return;
    this._active = false;
    try { Promise.resolve(this._motors.reset?.()).catch(() => {}); } catch { /* disconnected */ }
  }

  stop() { this._reset(); this._clear(); this._motors = null; }
}

export { Vibration };
