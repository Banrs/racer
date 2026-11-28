// Recent states of one remote car, by server time. Remote cars are drawn a little in the past (the client's
// interpolation delay), between the two states around that moment, so they move smoothly although snapshots arrive
// at ~30 Hz and with jitter. Past the newest state the car coasts on its velocity for up to EXTRAPOLATE ms.
import { POS, VEL, makeRecord, blendRecords } from './carstate.js';

const SIZE = 16, EXTRAPOLATE = 200;

class StateBuffer {
  constructor() {
    this.t = new Float64Array(SIZE);
    this.recs = Array.from({ length: SIZE }, makeRecord);
    this.n = 0; this.head = 0;            // head: index of the newest
  }

  get newest() { return this.n ? this.t[this.head] : -Infinity; }
  clear() { this.n = 0; }

  push(t, rec) {
    if (this.n && t <= this.newest) return;          // late or duplicate
    this.head = (this.head + 1) % SIZE;
    this.t[this.head] = t; this.recs[this.head].set(rec);
    if (this.n < SIZE) this.n++;
  }

  // The state at server time t into out. Returns false while there is none.
  sample(t, out) {
    if (!this.n) return false;
    let i = this.head;
    if (t >= this.t[i]) {
      out.set(this.recs[i]);
      const dt = Math.min(t - this.t[i], EXTRAPOLATE) / 1000;
      for (let k = 0; k < 3; k++) out[POS + k] += out[VEL + k] * dt;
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
}

export { StateBuffer };
