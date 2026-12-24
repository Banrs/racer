// A circuit as a line in space: its real centreline over its real heights (world/circuits/shape.js), standing on a curtain
// that shows where it climbs, slowly turning. Drawn on a 2D canvas, so it needs neither the GPU nor the circuit's world.
// When the circuit is chosen it lies down flat into the title's plan of it (fly).
import { DEG, clamp, damp, smoothstep, wrapAngle } from '../core/math.js';

const START = { turn: -0.5, tilt: 34 * DEG }, TILT = [14 * DEG, 90 * DEG];       // (tilt: 90 degrees looks straight down)
const DRIFT = 0.06, IDLE = 3.5, TRACE = 1.3, FLY = 0.7;       // turning by itself (rad/s) once left alone this long (s); drawing the line, and lying down (s)
const TALL = 0.16;                                           // how high the highest point stands, as a share of the circuit's extent
const PACE = 0.055;                                          // laps a second of the light that runs round

const extent = (s) => Math.max(s.box[2] - s.box[0], s.box[3] - s.box[1], 1);
// how many times too tall the heights are drawn, so that they can be seen at all
const heightScale = (s) => clamp(Math.round(TALL * extent(s) / Math.max(s.rise, 1)), 1, 12);
const mix = (a, b, k) => a.map((v, i) => Math.round(v + (b[i] - v) * k));
const LOW = [120, 172, 235], HIGH = [255, 138, 91];

class Relief {
  constructor(canvas) {
    this.canvas = canvas; this.ctx = canvas.getContext('2d'); this.frame = null; this.still = false;
    this.turn = this.wantTurn = START.turn; this.tilt = this.wantTilt = START.tilt; this.spin = 0; this.idle = 0; this.held = false;
    this.shape = null; this.traced = 1; this.lap = 0; this.flight = null;
  }
  show(shape) {
    if (this.shape === shape) return;
    this.shape = shape; this.traced = this.still ? 1 : 0; this.lap = 0; this.flight = null;
    const n = shape.heights.length;
    this.at = new Float32Array(n * 3); this.tones = shape.heights.map((h) => Math.min(7, Math.floor(h / Math.max(shape.rise, 1) * 8)));
  }
  drag(dx, dy, dt = 1 / 60) {
    this.idle = 0; this.held = true;
    this.wantTurn -= dx * 3.4; this.wantTilt = clamp(this.wantTilt + dy * 1.9, ...TILT);
    this.spin = clamp(-dx * 3.4 / Math.max(dt, 1 / 240), -5, 5);
  }
  release() { this.held = false; }
  steer(turn, tilt) { if (turn || tilt) { this.idle = this.spin = 0; this.wantTurn += turn; this.wantTilt = clamp(this.wantTilt + tilt, ...TILT); } }

  // Lies down into the plan drawn in rect (CSS pixels) by front.js courseSvg. Resolves when it lies there.
  fly(rect) { return new Promise((done) => { this.flight = { t: 0, rect, turn: this.turn, tilt: this.tilt, done }; }); }

  update(dt) {
    this.traced = Math.min(1, this.traced + dt / TRACE);
    if (this.traced >= 1 && !this.still) this.lap = (this.lap + dt * PACE) % 1;
    const f = this.flight;
    if (f) {
      f.t = Math.min(1, f.t + dt / FLY);
      const k = smoothstep(0, 1, f.t);
      this.turn = f.turn - wrapAngle(f.turn) * k; this.tilt = f.tilt + (90 * DEG - f.tilt) * k;
      return;
    }
    this.idle += dt;
    if (!this.held && this.spin) { this.wantTurn += this.spin * dt; this.spin *= Math.exp(-dt * 3.2); if (Math.abs(this.spin) < 0.01) this.spin = 0; }
    if (this.idle > IDLE && !this.still) this.wantTurn += DRIFT * dt * clamp((this.idle - IDLE) / 1.5, 0, 1);
    this.turn = damp(this.turn, this.wantTurn, 14, dt); this.tilt = damp(this.tilt, this.wantTilt, 14, dt);
  }

  // Where every point stands in the picture, w x h pixels: x, y of the road, y of the ground under it (this.at)
  place(w, h) {
    const { shape: s, at, flight: f } = this, n = s.heights.length, tall = heightScale(s) * Math.cos(this.tilt), c = Math.cos(this.turn), q = Math.sin(this.turn), flat = Math.sin(this.tilt);
    const mx = (s.box[0] + s.box[2]) / 2, mz = (s.box[1] + s.box[3]) / 2;
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (let i = 0; i < n; i++) {
      const x = s.points[i * 2] - mx, z = s.points[i * 2 + 1] - mz, X = x * c - z * q, G = (x * q + z * c) * flat, Y = G - s.heights[i] * tall;
      at[i * 3] = X; at[i * 3 + 1] = Y; at[i * 3 + 2] = G;
      x0 = Math.min(x0, X); x1 = Math.max(x1, X); y0 = Math.min(y0, Y); y1 = Math.max(y1, G);
    }
    const F = this.frame ?? { left: 0.1, right: 0.9, top: 0.1, bottom: 0.9 }, wide = (F.right - F.left) * w, high = (F.bottom - F.top) * h;
    let k = 0.88 * Math.min(wide / Math.max(x1 - x0, 1), high / Math.max(y1 - y0, 1)), ox = (F.left + F.right) / 2 * w - (x0 + x1) / 2 * k, oy = (F.top + F.bottom) / 2 * h - (y0 + y1) / 2 * k;
    if (f) {
      const u = smoothstep(0, 1, f.t), long = 600 / extent(s), R = f.rect;
      const plan = Math.min(R.width / ((s.box[2] - s.box[0]) * long + 60), R.height / ((s.box[3] - s.box[1]) * long + 60));
      k += (plan * long - k) * u; ox += (R.left + R.width / 2 - ox) * u; oy += (R.top + R.height / 2 - oy) * u;
    }
    for (let i = 0; i < n * 3; i += 3) { at[i] = ox + at[i] * k; at[i + 1] = oy + at[i + 1] * k; at[i + 2] = oy + at[i + 2] * k; }
    return k;
  }

  draw(w, h, dpr) {
    const { ctx: c, canvas, shape: s } = this;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, w, h);
    if (!s || !w || !h) return;
    this.place(w, h);
    const { at, tones, flight } = this, n = tones.length, u = flight ? smoothstep(0, 1, flight.t) : 0, ease = smoothstep(0, 1, this.traced), upto = Math.round(ease * n), size = clamp(Math.min(w, h) / 900, 0.6, 2);
    c.lineJoin = c.lineCap = 'round';
    // the curtain, in eight tones from the lowest ground to the highest
    if (u < 1) for (let tone = 0; tone < 8; tone++) {
      c.beginPath();
      for (let i = 0; i < upto; i++) {
        if (tones[i] !== tone) continue;
        const a = i * 3, b = (i + 1) % n * 3;
        c.moveTo(at[a], at[a + 1]); c.lineTo(at[b], at[b + 1]); c.lineTo(at[b], at[b + 2]); c.lineTo(at[a], at[a + 2]);
      }
      c.fillStyle = 'rgba(' + mix(LOW, HIGH, tone / 7) + ',' + (0.26 * (1 - u)).toFixed(3) + ')';
      c.fill();
    }
    const line = (from, count, y = 1) => {
      c.beginPath();
      for (let i = 0; i <= count; i++) { const o = (from + i) % n * 3; if (i) c.lineTo(at[o], at[o + y]); else c.moveTo(at[o], at[o + y]); }
    };
    const stroke = (style, width) => { c.strokeStyle = style; c.lineWidth = width * size; c.stroke(); };
    line(0, upto, 2); stroke('rgba(190,210,235,' + (0.22 * (1 - u)).toFixed(3) + ')', 1);
    line(0, upto); stroke('rgba(5,9,16,.55)', 9); stroke('#f3efe8', 3.6);
    // a light that runs the lap, faster than any car, with what it has just passed still glowing
    if (this.traced >= 1 && !this.still && u < 1) {
      const head = Math.floor(this.lap * n), tail = Math.round(n * 0.05);
      c.globalAlpha = 1 - u;
      for (let k = 0; k < 4; k++) { line((head - Math.round(tail * (1 - k / 4)) + n) % n, Math.round(tail * (1 - k / 4))); stroke('rgba(255,133,86,' + (0.25 + k * 0.2) + ')', 4.4); }
      const o = head * 3;
      c.beginPath(); c.arc(at[o], at[o + 1], 5 * size, 0, 2 * Math.PI); c.fillStyle = '#ffd9c2'; c.fill();
      c.globalAlpha = 1;
    }
    const dot = (i, r, fill, edge) => { const o = i % n * 3; c.beginPath(); c.arc(at[o], at[o + 1], r * size, 0, 2 * Math.PI); c.fillStyle = fill; c.fill(); c.strokeStyle = edge; c.lineWidth = 1.6 * size; c.stroke(); };
    for (const i of s.sectorMarks) if (i < upto) dot(i, 4, '#fff', '#1a2130');
    dot(0, 6.4, '#ff8556', '#fff8ee');
  }

  // One frame; true once a flight has ended
  tick(dt, w, h, dpr) {
    this.update(dt); this.draw(w, h, dpr);
    const f = this.flight;
    if (f?.t >= 1 && f.done) { const { done } = f; f.done = null; done(); }
  }
}

export { Relief, heightScale };
