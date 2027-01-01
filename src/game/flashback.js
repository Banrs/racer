// Solo time trials. Keep checkpoints and the controls between them for 15 seconds.
// Replaying a fraction of the last interval gives the real fixed-step state at
// the playhead, including suspension, gear changes and the interpolation phase.
const INTERVAL = 1 / 20, KEPT = 15, SPEED = 3;
const SKIP = new Set(['track', 'p', 'events', 'assists', 'model', 'line', '_humanAssists', 'ai', '_marks', '_e', '_dt']);
const RACE = ['time', 'tick', 'acc', 'alpha', 'bestLap', 'bestLapCar', 'bestSectors', '_prevUp', '_prevDown', '_gripNow', '_gapT'];
const GAME = ['sectorState', 'sectorTime', 'sectorClear', 'tracePoint', 'instruments', 'overtakeOn', 'overtakeRequested'];

// The keyboard integrator advances in place. Each playback needs its own cursor and springs.
const controls = input => input && { ...input, keyPath: input.keyPath?.clone() };

// Both capture and restore reuse the destination (including the live wheels,
// driver and physics buffers). Never keep a live reference in the history.
function copy(to, from, keys = Object.keys(from)) {
  for (const key of keys) {
    const v = from[key], old = to[key];
    if (key === 'compound' || !v || typeof v !== 'object') to[key] = v;
    else if (ArrayBuffer.isView(v)) {
      if (old?.length === v.length) old.set(v);
      else to[key] = v.slice();
    } else if (Array.isArray(v)) {
      const a = to[key] ??= [];
      a.length = v.length;
      copy(a, v);
    } else copy(to[key] ??= {}, v);
  }
}

class Flashback {
  constructor() {
    this.ring = [];
    this.t = this.oldest = this.rate = this.used = 0;
    this.active = false;
  }

  // Before a step, including any manual reset. On release start a new branch
  // exactly where the last rewind frame stopped.
  record(game, dt, input) {
    const { ring, t } = this, { race } = game, car = race.player;
    let s = ring.at(-1);
    if (!s || this.active || race.events.length || t - s.t >= INTERVAL - 1e-9) {
      if (s?.t === t) ring.pop();
      const oldest = this.oldest;
      s = ring[1]?.t <= oldest ? ring.shift() : { car: {}, race: {}, game: {}, head: {}, steps: [] };
      while (ring[1]?.t <= oldest) ring.shift();
      s.t = t; s.steps.length = 0;
      copy(s.car, car, Object.keys(car).filter(k => !SKIP.has(k)));
      copy(s.race, race, RACE);
      copy(s.game, game, GAME);
      copy(s.game.raceControl ??= {}, game.raceControl, ['greenUntil']);
      copy(s.head, game.heads[0]);
      ring.push(s);
    }
    s.steps.push({ dt, input: controls(input), assists: { ...car.assists } });
    this.active = false;
    this.t += dt;
    this.oldest = Math.max(this.oldest, this.t - KEPT);
  }

  rewind(game, dt) {
    const { ring } = this, { race } = game, car = race.player;
    if (!ring.length) return false;
    if (!this.active) { this.active = true; this.used++; }
    const was = this.t;
    this.t = Math.max(this.oldest, was - SPEED * dt);
    this.rate = (this.t - was) / dt;
    while (ring.length > 1 && ring.at(-1).t > this.t + 1e-9) ring.pop();
    const s = ring.at(-1), aids = car.assists;
    copy(car, s.car);
    copy(race, s.race);
    // First crossings form an append-only prefix. Undo only the marks past this
    // checkpoint instead of copying several thousand samples twenty times a second.
    const end = game.tracePoint.used;
    copy(game, s.game);
    if (game.tracePoint.used < end) {
      game.trace.fill(0, game.tracePoint.used, end);
      game.speeds?.fill(0, game.tracePoint.used, end);
    }
    copy(game.heads[0], s.head);
    race.clearEvents();
    let left = this.t - s.t;
    for (const step of s.steps) {
      if (left <= 1e-9) break;
      const h = left < step.dt - 1e-9 ? left : step.dt;
      car.assists = step.assists;
      game._advance(h, controls(step.input), true);
      left -= h;
    }
    car.assists = aids;
    return true;
  }
}

export { Flashback };
