// Weather over a race: how hard it rains, how much of the sky the cloud closes, how much water lies on the track,
// the grip that leaves the tyres, and when and where lightning strikes. It is a pure function of the race's seed and
// clock, worked out once at 1 s steps: every machine in a network race (the race server too) and a flashback that
// winds the clock back all see the same sky.
//
// Kinds: 'clear', 'drying' and 'rain' hold still (the Race scales the tyres once). The others move:
//   storm       a downpour that gusts from heavy to torrential, with thunder all round the circuit.
//   changeable  showers come and go: the sky closes, rain sets in and builds, eases off, the cloud breaks, and the
//               track dries from its line outward. A race opens in one of three places in that cycle (dry with a
//               shower coming, raining with a break coming, or drying with the next shower further off), so
//               something always happens within the first laps.
//
// The water on the track relaxes toward what the rain can hold up against drainage, W = 1 - exp(-R / 5.3 mm/h) (10
// mm/h: 0.85, the 'rain' setting's wet through), over about a minute in heavy rain and several in a drizzle; with
// the rain gone it dries over several minutes, slower under cloud. That is a racing game's clock, not a
// meteorologist's: a real track takes half an hour, as DriveClub's weather also ran faster than life.
import { clamp, smoothstep, mulberry32, boxSmooth } from '../core/math.js';

const STEP = 1;                 // s between samples
const PRE = 900;                // s worked out before the start, so a race opens on a track that has settled
const SPAN = 6 * 3600;          // s of race covered (later times hold the last sample)
const KINDS = ['clear', 'drying', 'rain', 'storm', 'changeable'];
const DYNAMIC = new Set(['storm', 'changeable']);
// the still kinds: rain falling (mm/h), cloud (0 fair .. 0.5 broken and grey .. 1 a closed rain deck), water
const STILL = { clear: [0, 0, 0], drying: [0, 0.5, 0.55], rain: [10, 1, 0.85] };

// Tyre friction as a share of the dry against the water on the track: a damp track gives little away, standing water
// a fifth (the 'drying' and 'rain' settings' 0.93 and 0.78), a flooded one more again (aquaplaning at the margins).
const GRIP_W = [0, 0.15, 0.55, 0.85, 1];
const GRIP_G = [1, 0.995, 0.93, 0.78, 0.72];
function gripOf(w) {
  if (w <= 0) return 1;
  for (let i = 1; i < GRIP_W.length; i++) {
    if (w <= GRIP_W[i]) return GRIP_G[i - 1] + (GRIP_G[i] - GRIP_G[i - 1]) * (w - GRIP_W[i - 1]) / (GRIP_W[i] - GRIP_W[i - 1]);
  }
  return GRIP_G[GRIP_G.length - 1];
}
// The water a grip share stands for: gripOf() read backwards (0 on a dry track).
function waterOf(g) {
  if (g >= 1) return 0;
  for (let i = 1; i < GRIP_G.length; i++) {
    if (g >= GRIP_G[i]) return GRIP_W[i - 1] + (GRIP_W[i] - GRIP_W[i - 1]) * (GRIP_G[i - 1] - g) / (GRIP_G[i - 1] - GRIP_G[i]);
  }
  return 1;
}

// How much the field uses the line along the lap (0.12..1, per track station): the rubber row of the road's data
// (world/track/roadmesh.js), made once per track.
const USED = new WeakMap();
function lineUse(track) {
  let use = USED.get(track);
  if (use) return use;
  const n = track.n, ks = boxSmooth(track.curv, 12, 2), raw = new Float32Array(n);
  for (const c of track.corners) {
    if (c.radius > 170) continue;
    const len = Math.min(190, 40 + (170 - c.radius) * 1.15);
    for (let m = 0; m < len; m++) { const i = ((Math.floor(c.s0 / track.ds) - m) % n + n) % n; raw[i] = Math.max(raw[i], 1 - m / len * 0.4); }
  }
  const brake = boxSmooth(raw, 8, 2);
  use = Float32Array.from(ks, (k, i) => Math.min(1, Math.abs(k) * 75 + brake[i] * 0.85 + 0.12));
  USED.set(track, use);
  return use;
}

// The water (0..1) under a wheel at station i, d (m) across the road and edge (m) past its edge (track.surface; under 0
// on the road), with the racing line at lineD: the drying line and the wetter edges the road shader draws (roadmesh.js
// dryLine and waterOn's bias), without its noise.
// (The edges' share fades in over a damp track, so the first drops do not step the grip.)
function waterAt(track, i, d, edge, lineD, water) {
  const lo = d - lineD, load = 0.34 + 0.66 * lineUse(track)[i];
  const dry = (0.5 * Math.exp(-((lo / 1.05) ** 2)) + 0.6 * Math.exp(-((lo / 2.4) ** 2))) * load * 1.25 * (1 - smoothstep(0.62, 0.9, water));
  return clamp(water + (smoothstep(-2.4, -0.2, edge) * 0.22 * Math.min(1, water / 0.15) - dry) / 1.5, 0, 1);
}

const waterHeld = (rate) => (rate > 0.05 ? 1 - Math.exp(-rate / 5.3) : 0);

// Gusts in the rain: three incommensurate swells, -1..1
function squall(t, ph) {
  return 0.5 * Math.sin(6.2832 * t / 97 + ph[0]) + 0.3 * Math.sin(6.2832 * t / 41 + ph[1]) + 0.2 * Math.sin(6.2832 * t / 23 + ph[2]);
}

// The showers of a changeable race as keys [time, cloud, rain mm/h], from before the warm-up to past the end. A cycle:
// the cloud breaks (clear), a fair spell, the sky closes (build), the rain arrives (onset) and holds, then eases off.
function showerKeys(rnd) {
  const cycle = () => {
    const c = {
      clear: 70 + 90 * rnd(), fair: 90 + 230 * rnd(), fairCloud: 0.08 + 0.32 * rnd(),
      build: 60 + 70 * rnd(), onset: 40 + 50 * rnd(),
      peak: 3 + 22 * Math.pow(rnd(), 1.4), hold: 100 + 220 * rnd(), ease: 45 + 60 * rnd(),
    };
    c.wet = c.clear + c.fair + c.build;                       // the rain sets in this far into the cycle
    c.len = c.wet + c.onset + c.hold + c.ease;
    return c;
  };
  // where the race opens: how far into the first cycle the clock stands at t = 0
  const first = cycle(), open = rnd();
  let into;
  if (open < 0.4) into = first.clear + first.fair - (25 + 120 * rnd());                     // dry, a shower coming
  else if (open < 0.75) into = first.wet + first.onset + first.hold * (0.35 + 0.4 * rnd());  // raining, a break coming
  else into = first.len + 60 + 120 * rnd();                                                  // drying out
  let t = -into, c = first, from = first.fairCloud;
  const keys = [[Math.min(t, -PRE) - 1, from, 0]];
  while (t < SPAN + 600) {
    keys.push([t, from, 0]);
    keys.push([t += c.clear, c.fairCloud, 0]);
    keys.push([t += c.fair, c.fairCloud, 0]);
    keys.push([t += c.build, 1, 0]);
    keys.push([t += c.onset, 1, c.peak]);
    keys.push([t += c.hold, 1, c.peak]);
    keys.push([t += c.ease, from = 0.93, 0]);
    c = cycle();
  }
  return keys;
}

class Weather {
  // kind: one of KINDS (anything else is 'clear'); seed: the race's
  constructor(kind, seed = 1) {
    this.kind = KINDS.includes(kind) ? kind : 'clear';
    this.dynamic = DYNAMIC.has(this.kind);
    this.strikes = [];              // lightning: { t, dist (m), az (rad, from +x toward +z), ground (bool), strokes, seed }
    if (!this.dynamic) {
      const [rate, cloud, water] = STILL[this.kind];
      this._still = { rate, rain: clamp(rate / 10, 0, 1), cloud, water, grip: gripOf(water), storm: 0 };
      this.gripLo = this.gripHi = this._still.grip;
      return;
    }
    const rnd = mulberry32((seed ^ 0x3c6ef372) >>> 0);
    const n = Math.ceil((PRE + SPAN) / STEP) + 1;
    const rate = this.rate = new Float32Array(n), cloud = this.cloud = new Float32Array(n);
    const water = this.water = new Float32Array(n), grip = this.grip = new Float32Array(n);
    const ph = [rnd() * 6.3, rnd() * 6.3, rnd() * 6.3];
    if (this.kind === 'storm') {
      const base = 16 + 8 * rnd();
      for (let i = 0; i < n; i++) { rate[i] = base * (1 + 0.45 * squall(i * STEP - PRE, ph)); cloud[i] = 1; }
    } else {
      const keys = showerKeys(rnd);
      let k = 0;
      for (let i = 0; i < n; i++) {
        const t = i * STEP - PRE;
        while (k < keys.length - 2 && keys[k + 1][0] <= t) k++;
        const a = keys[k], b = keys[k + 1], f = b[0] > a[0] ? smoothstep(0, 1, clamp((t - a[0]) / (b[0] - a[0]), 0, 1)) : 1;
        cloud[i] = a[1] + (b[1] - a[1]) * f;
        const r = a[2] + (b[2] - a[2]) * f;
        rate[i] = r > 0 ? r * (1 + 0.3 * squall(t, ph)) : 0;
      }
    }
    // the water on the track, and the grip it leaves
    let w = 0;
    for (let i = 0; i < n; i++) {
      const R = rate[i], held = waterHeld(R);
      const tau = held > w ? 75 * Math.sqrt(10 / Math.max(R, 1)) : 260 * (1 + 0.6 * cloud[i]);
      w += (held - w) * (1 - Math.exp(-STEP / tau));
      water[i] = w; grip[i] = gripOf(w);
    }
    let lo = 1, hi = 0;
    for (let i = Math.floor(PRE / STEP); i < n; i++) { if (grip[i] < lo) lo = grip[i]; if (grip[i] > hi) hi = grip[i]; }
    this.gripLo = lo; this.gripHi = hi;
    // lightning: a thinned Poisson process on the rain's intensity (a storm's cells, a heavy shower's odd one)
    const lr = mulberry32((seed ^ 0x9e3779b9) >>> 0), storm = this.kind === 'storm';
    for (let i = 0; i < n; i++) {
      const R = rate[i];
      const lambda = storm ? Math.pow(R / 20, 1.5) / 18 : R > 12 ? Math.pow((R - 12) / 15, 1.5) / 25 : 0;
      if (lr() >= lambda * STEP) { lr(); lr(); lr(); lr(); continue; }
      const dist = 500 + 9500 * Math.pow(lr(), 1.7), az = lr() * 6.2832;
      const ground = lr() < (dist < 3000 ? 0.6 : 0.3);
      this.strikes.push({ t: i * STEP - PRE + lr() * STEP, dist, az, ground, strokes: 1 + Math.floor(lr() * 4), seed: (lr() * 4294967296) >>> 0 });
    }
  }

  // the weather at race time t (s): { rate (mm/h), rain (0..1, of 10 mm/h), cloud, water, grip, storm (0..1) }
  sample(t, out = {}) {
    if (!this.dynamic) return Object.assign(out, this._still);
    out.rate = this._at(this.rate, t); out.rain = clamp(out.rate / 10, 0, 1); out.cloud = this._at(this.cloud, t);
    out.water = this._at(this.water, t); out.grip = this._at(this.grip, t);
    out.storm = this.kind === 'storm' ? 1 : smoothstep(10, 20, out.rate);
    return out;
  }

  gripAt(t) { return this.dynamic ? this._at(this.grip, t) : this._still.grip; }
  _at(a, t) {
    const x = clamp((t + PRE) / STEP, 0, a.length - 1), i = Math.min(Math.floor(x), a.length - 2);
    return a[i] + (a[i + 1] - a[i]) * (x - i);
  }

  // the strikes with t0 < t <= t1, oldest first (empty when the clock went back)
  strikesBetween(t0, t1, out = []) {
    out.length = 0;
    const S = this.strikes;
    if (!(t1 > t0) || !S.length) return out;
    let lo = 0, hi = S.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (S[m].t <= t0) lo = m + 1; else hi = m; }
    for (let i = lo; i < S.length && S[i].t <= t1; i++) out.push(S[i]);
    return out;
  }
}

export { Weather, KINDS as WEATHER_KINDS, gripOf, waterOf, waterAt, waterHeld };
