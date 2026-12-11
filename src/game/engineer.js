// The race engineer: short radio lines for the driver, worked out from what the pit wall can see. One line at a time
// and never two close together, the most pressing first: the light left in a timed race (race control calls the
// time itself: main.js), the weather coming (read from the race's own weather timeline, so the forecast is exact a
// minute or two out), the tyres (a race on tyres that wear, sim/compound.js: the set coming up to temperature, one
// end of the car overheating, the tread going, the wrong tyre for the track as it is), then the fight on track (a
// rival within reach ahead, one within striking distance behind), and at the line each lap where the driver stands.
//
// update(dt, view) takes plain data and returns the line to show (or null), so it can be tested without a race:
//   view: { phase, time (race clock, s), lap, laps, place, cars, lastLap, bestLap, gapAhead ({ code, gap, tip (a
//     word about that rival, game/rivals.js; optional) } | null), gapBehind, timeLeft (s; -1: not a timed race), flagged, rain(t) (mm/h at race time t; absent: no forecast),
//     fastest ({ code, time, mine } | null: the race's fastest lap as it stands),
//     tyres ({ id, name, tread[4], state[4], dirt }: game.js snapshot; absent: tyres do not wear), water (0..1: the
//     water on the track now, sim/weather.js) }
// A line is { text, kind ('info' | 'warn' | 'good' | 'flag'), seconds }. fmt: writes a lap time (ui/settings.js fmtLap).
const QUIET = 9;             // s between lines
const WET = 0.5;             // mm/h: rain that matters
const tenth = (g) => Math.max(0, g).toFixed(1);
const WHEELS = ['front left', 'front right', 'rear left', 'rear right'];
const TREAD_MARKS = [0.5, 0.3, 0.1];   // tread left on the most worn tyre at which the engineer says so
const SLICK_WATER = 0.3;     // water on the track past which a slick is the wrong tyre (compound.js: the crossover is 0.15)
const TREAD_DRY = 0.06;      // and under which a treaded tyre is

class Engineer {
  constructor(fmt = (t) => t.toFixed(3)) { this.fmt = fmt; this.reset(); }
  reset() {
    this.quiet = 4; this.lap = 0; this.raining = null; this.warned = ''; this.ahead = ''; this.behind = ''; this.fastest = 0;
    this.light = Infinity; this.queue = [];
    this.ty = { fitted: false, cold: false, warm: false, hot: 0, cool: 0, hotSaid: false, mark: 0, wrong: '', wrongT: 0, dirt: 0 };
  }

  // The rain to come: 'rain' when a dry track gets rain within about two minutes, 'dry' when the rain now falling
  // stops within about two, '' when nothing changes. eta: seconds until it does.
  static forecast(rain, t) {
    const now = rain(t) > WET;
    for (let dt = 20; dt <= 130; dt += 10) if ((rain(t + dt) > WET) !== now) return { change: now ? 'dry' : 'rain', eta: dt };
    return { change: '', eta: 0 };
  }

  _say(text, kind = 'info', seconds = 4.5) { this.queue.push({ text, kind, seconds }); }

  // The tyres: t as game.js's snapshot gives them (front left, front right, rear left, rear right), water: on the track now.
  _tyres(dt, t, water) {
    const y = this.ty, st = t.state, slick = t.id !== 'inter' && t.id !== 'wet';
    if (!y.fitted) { y.fitted = true; y.cold = st.some((s) => s < 0); this._say(`${t.name}s fitted. ${y.cold ? 'Build the temperature before you lean on them' : 'They are ready to race'}`); }
    // up to temperature, once (a set that started cold)
    if (y.cold && !y.warm && st.every((s) => s >= 0)) { y.warm = true; this._say('Tyres are up to temperature', 'good'); }
    // one end of the car, or all of it, over its window for a few seconds: once per spell
    const hf = st[0] > 0 || st[1] > 0, hr = st[2] > 0 || st[3] > 0;
    if (hf || hr) {
      y.hot += dt; y.cool = 0;
      if (y.hot > 4 && !y.hotSaid) {
        y.hotSaid = true;
        this._say(hf && hr ? 'Tyres are overheating. Back off for a few corners' : hf ? 'Fronts are overheating. Ease the car into the corners' : 'Rears are overheating. Gently on the throttle out of the corners', 'warn');
      }
    } else { y.hot = 0; y.cool += dt; if (y.cool > 10) y.hotSaid = false; }
    // the tread going: at each mark, the most worn tyre by name
    let w = 0;
    for (let i = 1; i < 4; i++) if (t.tread[i] < t.tread[w]) w = i;
    while (y.mark < TREAD_MARKS.length && t.tread[w] <= TREAD_MARKS[y.mark]) {
      const m = y.mark++;
      if (y.mark < TREAD_MARKS.length && t.tread[w] <= TREAD_MARKS[y.mark]) continue;      // (two marks at once: only the later is said)
      this._say(m === 0 ? `Half the tread is gone on the ${WHEELS[w]}` : m === 1 ? `The ${WHEELS[w]} is down to its last third. Look after it` : `The ${WHEELS[w]} is nearly through. Bring it home`, m === 0 ? 'info' : 'warn');
    }
    // the wrong tyre for the track as it is, once the track has been that way for a few seconds
    const wrong = slick ? (water > SLICK_WATER ? 'wet' : '') : water < TREAD_DRY ? 'dry' : '';
    if (!wrong) { y.wrongT = 0; if (slick ? water < SLICK_WATER / 2 : water > TREAD_DRY * 2) y.wrong = ''; }
    else if (y.wrong !== wrong && (y.wrongT += dt) > 5) {
      y.wrong = wrong;
      this._say(wrong === 'wet' ? 'Too wet for slicks now. Brake early and keep off the kerbs' : `The track is dry. ${t.name}s overheat on it: keep them out of long slides`, 'warn');
    }
    // dirt on the tread, at most every half minute
    y.dirt -= dt;
    if (t.dirt > 0.5 && y.dirt <= 0) { y.dirt = 30; this._say('Dirt on the tyres. A few corners will clean them'); }
  }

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
    // ---- the tyres
    if (v.tyres) this._tyres(dt, v.tyres, v.water || 0);
    // ---- the fight: once per rival, when the gap first closes
    const a = v.gapAhead, b = v.gapBehind;
    if (a && a.gap < 1 && a.gap > 0 && this.ahead !== a.code) { this.ahead = a.code; this._say(`${a.code} is ${tenth(a.gap)} ahead. ${a.tip || 'Use the tow'}`, 'good'); }
    else if (a && a.gap > 2.5 && this.ahead === a.code) this.ahead = '';
    if (b && b.gap < 0.6 && b.gap > 0 && this.behind !== b.code) { this.behind = b.code; this._say(`${b.code} is right behind, ${tenth(b.gap)}. ${b.tip || 'Cover the inside'}`, 'warn'); }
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
