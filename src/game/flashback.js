// Flashback (hotlap sessions): a ring of the player car's dynamic state and the race clock, taken every few frames.
// Holding the flashback control steps back through it (about three times real speed); releasing it resumes the run
// from that moment, with the lap timing restored with it.

// References and fixed data, not state: shared objects, parameters, the line and the AI (inactive for the player),
// scratch buffers that every step rewrites, and the gap marks (only used to compare cars).
const SKIP = new Set(['track', 'p', 'events', 'tire', 'input', 'assists', '_tf', '_loc', '_psurf', '_esf',
  '_frame', 'model', 'line', '_humanAssists', 'ai', '_marks', '_e', '_dt']);
const RACE = ['time', 'tick', 'acc', 'alpha', 'bestLap', 'bestLapCar', 'bestSectors'];

function copy(v) {
  if (v === null || typeof v !== 'object') return v;
  if (ArrayBuffer.isView(v)) return v.slice();
  if (Array.isArray(v)) return v.map(copy);
  const o = {};
  for (const k of Object.keys(v)) o[k] = copy(v[k]);
  return o;
}
// writes a copy back into the live object, keeping its identity (typed arrays, wheels and plain objects in place)
function restore(target, snap) {
  for (const k of Object.keys(snap)) {
    const v = snap[k], t = target[k];
    if (ArrayBuffer.isView(t) && ArrayBuffer.isView(v)) t.set(v);
    else if (Array.isArray(t) && Array.isArray(v) && t.length === v.length && v.some((x) => x && typeof x === 'object')) {
      for (let i = 0; i < v.length; i++) restore(t[i], v[i]);
    } else if (t && typeof t === 'object' && !Array.isArray(t) && v && typeof v === 'object' && !Array.isArray(v)) restore(t, v);
    else target[k] = copy(v);
  }
}

class Flashback {
  // seconds kept, snapshot interval (s of game time), rewind speed (x real time); all independent of the frame rate
  constructor(seconds = 15, interval = 1 / 20, speed = 3) {
    this.interval = interval; this.speed = speed;
    this.max = Math.round(seconds / interval);
    this.ring = [];
    this.acc = interval;                      // game time since the last snapshot (the first step records at once)
    this.back = 0;                            // rewind time owed
    this.used = 0;                            // flashbacks taken this run
    this.active = false;
    this.car = null;                          // the car whose previous pose a rewind has borrowed (_blend)
  }

  clear() { this.ring.length = 0; this.acc = this.interval; this.back = 0; this.used = 0; this.active = false; this.car = null; }

  record(car, race, dt, game) {
    this.acc += dt;
    if (this.acc < this.interval) return;
    this.acc = Math.min(this.acc - this.interval, this.interval);
    const snap = { car: {}, race: {} };
    for (const k of Object.keys(car)) if (!SKIP.has(k) && typeof car[k] !== 'function') snap.car[k] = copy(car[k]);
    for (const k of RACE) snap.race[k] = copy(race[k]);
    if (game) {
      snap.game = {
        sectorState: game.sectorState.slice(),
        sectorTime: game.sectorTime.slice(),
        sectorClear: game.sectorClear,
        trace: game.trace ? game.trace.slice() : null,
      };
    }
    this.ring.push(snap);
    if (this.ring.length > this.max) this.ring.shift();
  }

  // One frame of rewinding while the control is held: steps back `speed` times as fast as real time; at the oldest
  // snapshot it waits there. Returns false only when there is nothing to rewind to.
  rewind(car, race, dt, game) {
    if (!this.ring.length || (!this.active && this.ring.length <= 1)) return false;
    if (!this.active) { this.active = true; this.used++; this.back = this.interval; }
    else this.back += dt * this.speed;
    while (this.back >= this.interval && this.ring.length > 1) { this.ring.pop(); this.back -= this.interval; }
    const snap = this.ring[this.ring.length - 1];
    if (this.ring.length === 1) this.back = 0;
    restore(car, snap.car);
    for (const k of RACE) race[k] = copy(snap.race[k]);         // (a copy: the same snapshot may be restored again)
    if (game && snap.game) {
      game.sectorState = snap.game.sectorState.slice();
      game.sectorTime = snap.game.sectorTime.slice();
      game.sectorClear = snap.game.sectorClear;
      if (game.trace && snap.game.trace) game.trace.set(snap.game.trace);
    }
    this._blend(car, race, snap.car, this.ring[this.ring.length - 2]?.car);
    this.acc = 0;                             // the restored state is the newest snapshot
    return true;
  }

  // Draws the rewind between two snapshots: the older one stands in as the car's previous pose, and race.alpha (worked
  // out anew by the next race step) runs back to it. Not across a jump (a car put back on the track).
  _blend(car, race, a, b) {
    race.alpha = 1;
    this.car = car;
    if (!b || Math.hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1], a.pos[2] - b.pos[2]) > 12) return;
    car.pPos.set(b.pos); car.pQuat.set(b.quat);
    b.wheels.forEach((o, i) => { const w = car.wheels[i]; w.pComp = o.comp; w.pSpin = o.spin; w.pSteer = o.steer; });
    race.alpha = 1 - this.back / this.interval;
  }

  // (the run resumes from the newest snapshot itself, its own previous pose given back)
  release() {
    if (this.active && this.car) {
      const c = this.car, a = this.ring[this.ring.length - 1].car;
      c.pPos.set(a.pPos); c.pQuat.set(a.pQuat);
      a.wheels.forEach((o, i) => { const w = c.wheels[i]; w.pComp = o.pComp; w.pSpin = o.pSpin; w.pSteer = o.pSteer; });
    }
    this.active = false; this.back = 0; this.car = null;
  }
}

export { Flashback };
