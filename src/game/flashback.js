// Flashback (hotlap sessions): a ring of the player car's dynamic state and the race clock, taken every few frames.
// Holding the flashback control steps back through it (about three times real speed); releasing it resumes the run
// from that moment, with the lap timing restored with it.

// References and fixed data, not state: shared objects, parameters, the line and the AI (inactive for the player),
// and the gap marks (only used to compare cars).
const SKIP = new Set(['track', 'p', 'events', 'tire', 'input', 'assists', 'model', 'line', '_humanAssists', 'ai', '_marks', '_e', '_dt']);
const RACE = ['time', 'tick', 'acc', 'alpha', 'bestLap', 'bestLapCar', 'bestSectors'];
const GAME = ['sectorState', 'sectorTime', 'sectorClear', 'trace'];
const INTERVAL = 1 / 20, KEPT = 300, SPEED = 3;       // s of race time between snapshots, how many (15 s), and the rewind's speed over real time

function copy(v) {
  if (v === null || typeof v !== 'object') return v;
  if (ArrayBuffer.isView(v)) return v.slice();
  if (Array.isArray(v)) return v.map(copy);
  return pick(v, Object.keys(v));
}
const pick = (o, keys) => Object.fromEntries(keys.map((k) => [k, copy(o[k])]));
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
  constructor() {
    this.ring = [];
    this.acc = INTERVAL;                      // race time since the last snapshot (the first step records at once)
    this.back = 0;                            // rewind time owed
    this.used = 0;                            // flashbacks taken this run
    this.active = false;
  }

  record(game, dt) {
    this.acc += dt;
    if (this.acc < INTERVAL) return;
    this.acc = Math.min(this.acc - INTERVAL, INTERVAL);
    const car = game.race.player;
    this.ring.push({ car: pick(car, Object.keys(car).filter((k) => !SKIP.has(k))), race: pick(game.race, RACE), game: pick(game, GAME) });
    if (this.ring.length > KEPT) this.ring.shift();
  }

  // One frame of rewinding while the control is held; at the oldest snapshot it waits. False with nothing to go back to.
  rewind(game, dt) {
    const { ring } = this, { race } = game;
    if (!this.active) {
      if (ring.length < 2) return false;
      this.active = true; this.used++; this.back = INTERVAL;
    } else this.back += dt * SPEED;
    while (this.back >= INTERVAL && ring.length > 1) { ring.pop(); this.back -= INTERVAL; }
    if (ring.length === 1) this.back = 0;
    const snap = ring.at(-1);
    restore(race.player, snap.car);
    Object.assign(race, pick(snap.race, RACE)); Object.assign(game, pick(snap.game, GAME));       // (copies: it may be restored again)
    this._blend(race, snap.car, ring.at(-2)?.car);
    this.acc = 0;                             // the restored state is the newest snapshot
    return true;
  }

  // Draws the rewind between two snapshots: the older one stands in as the car's previous pose, and race.alpha (worked
  // out anew by the next race step) runs back to it. Not across a jump (a car put back on the track).
  _blend(race, a, b) {
    race.alpha = 1;
    if (!b || Math.hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1], a.pos[2] - b.pos[2]) > 12) return;
    const car = race.player;
    car.pPos.set(b.pos); car.pQuat.set(b.quat);
    b.wheels.forEach((o, i) => { const w = car.wheels[i]; w.pComp = o.comp; w.pSpin = o.spin; w.pSteer = o.steer; });
    race.alpha = 1 - this.back / INTERVAL;
  }

  // The run resumes from the newest snapshot itself, its own previous pose given back.
  release(car) {
    if (!this.active) return;
    this.active = false;
    const a = this.ring.at(-1).car;
    car.pPos.set(a.pPos); car.pQuat.set(a.pQuat);
    a.wheels.forEach((o, i) => { const w = car.wheels[i]; w.pComp = o.pComp; w.pSpin = o.pSpin; w.pSteer = o.pSteer; });
  }
}

export { Flashback };
