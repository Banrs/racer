// Flashback (hotlap sessions): a ring of the player car's dynamic state and the race clock, taken every few frames.
// Holding the flashback control steps back through it (about three times real speed); releasing it resumes the run
// from that moment, with the lap timing restored with it.

// References and fixed data, not state: shared objects, parameters, the line and the AI (inactive for the player),
// scratch buffers that every step rewrites, and the gap marks (only used to compare cars).
const SKIP = new Set(['track', 'p', 'events', '_overtakeField', 'tire', 'input', 'assists', '_tf', '_loc', '_psurf', '_esf',
  '_frame', 'model', 'line', 'entry', '_humanAssists', 'ai', '_marks', '_e', '_dt']);
const RACE = ['time', 'clock', 'tick', 'acc', 'alpha', 'bestLap', 'bestLapCar'];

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
  }

  clear() { this.ring.length = 0; this.acc = this.interval; this.back = 0; this.used = 0; this.active = false; }

  record(car, race, dt, game) {
    this.acc += dt;
    if (this.acc < this.interval) return;
    this.acc = Math.min(this.acc - this.interval, this.interval);
    const snap = { car: {}, race: {} };
    for (const k of Object.keys(car)) if (!SKIP.has(k) && typeof car[k] !== 'function') snap.car[k] = copy(car[k]);
    for (const k of RACE) snap.race[k] = copy(race[k]);
    snap.race.bestSectors = copy(race.bestSectors);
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
    if ('_fcap' in car && !('_fcap' in snap.car)) delete car._fcap;
    for (const k of RACE) race[k] = snap.race[k];
    race.bestSectors = copy(snap.race.bestSectors);
    if (game && snap.game) {
      game.sectorState = snap.game.sectorState.slice();
      game.sectorTime = snap.game.sectorTime.slice();
      game.sectorClear = snap.game.sectorClear;
      if (game.trace && snap.game.trace) game.trace.set(snap.game.trace);
    }
    this.acc = 0;                             // the restored state is the newest snapshot
    return true;
  }

  release() { this.active = false; this.back = 0; }
}

export { Flashback };
