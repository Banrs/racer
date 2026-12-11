// The race engineer: short radio lines for the driver, worked out from what the pit wall can see. One line at a time
// and never two close together, the most pressing first: the light left in a timed race (race control calls the
// time itself: main.js), the weather coming (read from the race's own weather timeline, so the forecast is exact a
// minute or two out), then the fight on track (a rival within reach ahead, one within striking distance behind), and
// at the line each lap where the driver stands.
//
// update(dt, view) takes plain data and returns the line to show (or null), so it can be tested without a race:
//   view: { phase, time (race clock, s), lap, laps, place, cars, lastLap, bestLap, gapAhead ({ code, gap } | null),
//     gapBehind, timeLeft (s; -1: not a timed race), flagged, rain(t) (mm/h at race time t; absent: no forecast),
//     fastest ({ code, time, mine } | null: the race's fastest lap as it stands) }
// A line is { text, kind ('info' | 'warn' | 'good' | 'flag'), seconds }. fmt: writes a lap time (ui/settings.js fmtLap).
const QUIET = 9;             // s between lines
const WET = 0.5;             // mm/h: rain that matters
const tenth = (g) => Math.max(0, g).toFixed(1);

class Engineer {
  constructor(fmt = (t) => t.toFixed(3)) { this.fmt = fmt; this.reset(); }
  reset() {
    this.quiet = 4; this.lap = 0; this.raining = null; this.warned = ''; this.ahead = ''; this.behind = ''; this.fastest = 0;
    this.light = Infinity; this.queue = [];
  }

  // The rain to come: 'rain' when a dry track gets rain within about two minutes, 'dry' when the rain now falling
  // stops within about two, '' when nothing changes. eta: seconds until it does.
  static forecast(rain, t) {
    const now = rain(t) > WET;
    for (let dt = 20; dt <= 130; dt += 10) if ((rain(t + dt) > WET) !== now) return { change: now ? 'dry' : 'rain', eta: dt };
    return { change: '', eta: 0 };
  }

  _say(text, kind = 'info', seconds = 4.5) { this.queue.push({ text, kind, seconds }); }

  update(dt, v) {
    if (v.phase !== 'racing') { if (v.phase !== 'finished') this.reset(); return null; }
    this.quiet -= dt;
    // ---- the light left (a timed race)
    if (v.timeLeft >= 0 && !v.flagged) {
      for (const mark of [120, 60]) if (v.timeLeft <= mark && this.light > mark && v.timeLeft > mark - 10) this._say(mark === 120 ? 'Two minutes of light left' : 'One minute of light left');
      this.light = v.timeLeft;
    }
    // ---- the weather coming
    if (v.rain) {
      const f = Engineer.forecast(v.rain, v.time), raining = v.rain(v.time) > WET;
      if (this.raining !== null && raining !== this.raining) { this.warned = ''; this._say(raining ? 'Rain on track now. Brake early, look for grip off line' : 'Rain has stopped. The line dries first', raining ? 'warn' : 'good'); }
      this.raining = raining;
      if (!f.change) this.warned = '';
      else if (this.warned !== f.change && f.eta <= 120) {      // (each change is forecast once)
        this.warned = f.change;
        const about = f.eta > 75 ? 'two minutes' : f.eta > 40 ? 'a minute' : 'thirty seconds';
        this._say(f.change === 'rain' ? `Rain in about ${about}` : `Rain easing in about ${about}`, f.change === 'rain' ? 'warn' : 'info');
      }
    }
    // ---- the fight: once per rival, when the gap first closes
    const a = v.gapAhead, b = v.gapBehind;
    if (a && a.gap < 1 && a.gap > 0 && this.ahead !== a.code) { this.ahead = a.code; this._say(`${a.code} is ${tenth(a.gap)} ahead. Use the tow`, 'good'); }
    else if (a && a.gap > 2.5 && this.ahead === a.code) this.ahead = '';
    if (b && b.gap < 0.6 && b.gap > 0 && this.behind !== b.code) { this.behind = b.code; this._say(`${b.code} is right behind, ${tenth(b.gap)}. Cover the inside`, 'warn'); }
    else if (b && b.gap > 2 && this.behind === b.code) this.behind = '';
    // ---- at the line: where the driver stands (from the second lap on; the last lap has its own banner)
    if (v.lap !== this.lap) {
      const first = this.lap === 0;
      this.lap = v.lap;
      if (!first && v.lastLap > 0 && !(v.timeLeft < 0 && v.lap >= v.laps)) {
        const parts = [`P${v.place}`];
        if (a) parts.push(`${a.code} +${tenth(a.gap)}`);
        if (b) parts.push(`${b.code} −${tenth(b.gap)}`);
        this._say(`${this.fmt(v.lastLap)}. ${parts.join(' · ')}`);
      }
    }
    // ---- the fastest lap changing hands (the driver's own has its banner)
    const fl = v.fastest;
    if (fl && fl.time > 0 && fl.time !== this.fastest) {
      if (this.fastest && !fl.mine) this._say(`${fl.code} takes fastest lap, ${this.fmt(fl.time)}`);
      this.fastest = fl.time;
    }
    if (this.quiet > 0 || !this.queue.length) { if (this.queue.length > 3) this.queue.length = 3; return null; }
    this.quiet = QUIET;
    return this.queue.shift();
  }
}

export { Engineer };
