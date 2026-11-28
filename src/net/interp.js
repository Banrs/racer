// Recent states of one remote car, each stamped with the server time it is for (its own moment, not the moment the
// snapshot carrying it left). A car is drawn where it is now: past the newest state it is carried on by its velocity,
// the acceleration between its last two states and its body rotation rate, for up to PREDICT ms. On a network that
// is a few tens of ms, centimetres of guesswork; drawing it in the past instead would put it metres behind where it is.
// sample(t) also blends between two states for a moment inside the kept span.
import { POS, Q0, VEL, ANG, S, makeRecord, blendRecords } from './carstate.js';

const SIZE = 16, PREDICT = 250, MAX_ACCEL = 60;          // ms; m/s² (a racing car brakes at ~5 g)

class StateBuffer {
  constructor() {
    this.t = new Float64Array(SIZE);
    this.recs = Array.from({ length: SIZE }, makeRecord);
    this.n = 0; this.head = 0;            // head: index of the newest
    this.version = 0;                     // counts the states pushed (a new newest changes the prediction)
  }

  get newest() { return this.n ? this.t[this.head] : -Infinity; }
  clear() { this.n = 0; this.version++; }

  push(t, rec) {
    if (this.n && t <= this.newest) return;          // late or duplicate
    this.head = (this.head + 1) % SIZE;
    this.t[this.head] = t; this.recs[this.head].set(rec);
    if (this.n < SIZE) this.n++;
    this.version++;
  }

  // The state at server time t into out. Returns false while there is none.
  sample(t, out) {
    if (!this.n) return false;
    let i = this.head;
    if (t >= this.t[i]) {
      out.set(this.recs[i]);
      this._predict(out, Math.min(t - this.t[i], PREDICT) / 1000);
      return true;
    }
    for (let k = 1; k < this.n; k++) {
      const j = (this.head - k + SIZE) % SIZE;
      if (this.t[j] <= t) return !!blendRecords(out, this.recs[j], this.recs[i], (t - this.t[j]) / (this.t[i] - this.t[j]));
      i = j;
    }
    out.set(this.recs[i]);                           // older than everything kept
    return true;
  }

  // out (the newest state) carried on by dt seconds
  _predict(out, dt) {
    if (dt <= 0) return;
    // the acceleration over the last two states (smoother than one physics step's, which a kerb can spike)
    const a = [0, 0, 0];
    if (this.n > 1) {
      const p = (this.head - 1 + SIZE) % SIZE, span = (this.t[this.head] - this.t[p]) / 1000, prev = this.recs[p];
      if (span > 0.004 && span < 0.15) {
        for (let k = 0; k < 3; k++) a[k] = (out[VEL + k] - prev[VEL + k]) / span;
        const m = Math.hypot(a[0], a[1], a[2]);
        if (m > MAX_ACCEL) for (let k = 0; k < 3; k++) a[k] *= MAX_ACCEL / m;
      }
    }
    for (let k = 0; k < 3; k++) {
      out[POS + k] += out[VEL + k] * dt + 0.5 * a[k] * dt * dt;
      out[VEL + k] += a[k] * dt;
    }
    out[S] += Math.hypot(out[VEL], out[VEL + 2]) * dt;        // (along the track, near enough over a short dt)
    // the body turns at its rate: q' = q + ½ q ⊗ ω_body dt, in a few small steps
    const bx = out[ANG], by = out[ANG + 1], bz = out[ANG + 2], steps = Math.ceil(dt / 0.01), h = dt / steps * 0.5;
    let x = out[Q0], y = out[Q0 + 1], z = out[Q0 + 2], w = out[Q0 + 3];
    for (let s = 0; s < steps; s++) {
      const nx = x + h * (w * bx + y * bz - z * by), ny = y + h * (w * by + z * bx - x * bz);
      const nz = z + h * (w * bz + x * by - y * bx), nw = w - h * (x * bx + y * by + z * bz);
      const l = 1 / Math.hypot(nx, ny, nz, nw);
      x = nx * l; y = ny * l; z = nz * l; w = nw * l;
    }
    out[Q0] = x; out[Q0 + 1] = y; out[Q0 + 2] = z; out[Q0 + 3] = w;
  }
}

export { StateBuffer };
