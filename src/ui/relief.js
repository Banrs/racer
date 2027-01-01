// A circuit as a solid relief: its real centreline over its real heights (world/circuits/shape.js), on walls that stand on
// a level base, slowly turning. Drawn on a 2D canvas, so it needs neither the GPU nor the circuit's world.
// The course is drawn piece by piece from the far side to the near one, each with its wall and then its stretch of road, so
// from any side what is in front covers what is behind. A wall is lit by the way it faces and coloured by its height.
// It turns about its middle in one scale, whichever way it is seen, and lies down flat into the title's plan of it when it is
// chosen (fly).
import { DEG, clamp, smoothstep, wrapAngle } from '../core/math.js';
import { Orbit } from '../game/orbit.js';

const START = { turn: -0.5, tilt: 34 * DEG }, TILT = [14 * DEG, 90 * DEG];       // (tilt: 90 degrees looks straight down)
const DRIFT = 0.06, IDLE = 3.5, TRACE = 1.3, FLY = 0.7;       // turning by itself (rad/s) once left alone this long (s); drawing the line, and lying down (s)
const TALL = 0.16, FOOT = 0.022;                              // how high the highest point stands over the lowest, and that over the base, as shares of the circuit's extent
const PACE = 0.055;                                          // laps a second of the light that runs round
const LIGHTS = 64, EVEN = 4;                                 // shades of a wall; over how many points either side the way it faces is evened out
const LIGHT = [-0.55, 0.835];                                // where the light comes from: over the viewer's left shoulder (right, toward the viewer)

const extent = (s) => Math.max(s.box[2] - s.box[0], s.box[3] - s.box[1], 1);
// how many times too tall the heights are drawn, so that they can be seen at all
const heightScale = (s) => clamp(Math.round(TALL * extent(s) / Math.max(s.rise, 1)), 1, 12);
// The middle of the course: of the smallest circle round it (found by stepping toward the farthest point, ever less), and how far
// the course reaches from there
function middle({ points: P }) {
  let x = P[0], z = P[1], reach = 0;
  for (let k = 1; k <= 400; k++) {
    let far = 0; reach = -1;
    for (let i = 0; i < P.length; i += 2) { const d = Math.hypot(P[i] - x, P[i + 1] - z); if (d > reach) { reach = d; far = i; } }
    if (k < 400) { x += (P[far] - x) / (k + 1); z += (P[far + 1] - z) / (k + 1); }
  }
  return { x, z, reach };
}
const RAMP = [[34, 48, 72], [58, 92, 134], [128, 122, 138], [226, 124, 84]];          // the base's rim, low ground, middle, high

class Relief extends Orbit {
  constructor(canvas) {
    super(TILT, 5);
    this.canvas = canvas; this.ctx = canvas.getContext('2d'); this.frame = null; this.still = false;
    this.resetOrbit(START);
    this.shape = null; this.traced = 1; this.lap = 0; this.flight = null;
  }
  show(shape) {
    if (this.shape === shape) return;
    this.shape = shape; this.traced = this.still ? 1 : 0; this.lap = 0; this.flight = null;
    const n = shape.heights.length, P = shape.points;
    this.at = new Float32Array(n * 3); this.depth = new Float32Array(n); this.order = Uint16Array.from({ length: n }, (_, i) => i);
    // the way each piece of wall faces, evened out along the course: the survey's points are a decimetre apart in doubt, and
    // each wall for itself would glitter
    this.normals = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) {
      const a = (i - EVEN + n) % n * 2, b = (i + 1 + EVEN) % n * 2, x = P[b] - P[a], z = P[b + 1] - P[a + 1], l = Math.hypot(x, z) || 1;
      this.normals[i * 2] = -z / l; this.normals[i * 2 + 1] = x / l;
    }
    this.marks = new Map(shape.sectorMarks.map(i => [i % n, 1]));
    this.marks.set(0, 2);
    this.middle = middle(shape);
  }
  steer(turn, tilt) { if (turn || tilt) { this.idle = this.spin = 0; this.wantTurn += turn; this.wantTilt = clamp(this.wantTilt + tilt, ...TILT); } }

  // Lies down into the plan drawn in rect (CSS pixels) by front.js courseSvg. Resolves when it lies there.
  fly(rect) { return new Promise((done) => { this.flight = { t: 0, rect, turn: this.turn, tilt: this.tilt, done }; }); }

  update(dt) {
    if (this.still && !this.flight) {
      this.traced = 1; this.spin = 0; this.turn = this.wantTurn; this.tilt = this.wantTilt;
      return;
    }
    this.traced = Math.min(1, this.traced + dt / TRACE);
    if (this.traced >= 1 && !this.still) this.lap = (this.lap + dt * PACE) % 1;
    const f = this.flight;
    if (f) {
      f.t = Math.min(1, f.t + dt / FLY);
      const k = smoothstep(0, 1, f.t);
      this.turn = f.turn - wrapAngle(f.turn) * k; this.tilt = f.tilt + (90 * DEG - f.tilt) * k;
      return;
    }
    this.orbit(dt, this.still, IDLE, DRIFT);
  }

  // Where every point stands in the picture, w x h pixels: x, y of the road, y of the base under it (this.at)
  place(w, h) {
    const { shape: s, at, flight: f } = this, n = s.heights.length, tall = heightScale(s) * Math.cos(this.tilt), c = Math.cos(this.turn), q = Math.sin(this.turn), flat = Math.sin(this.tilt), foot = FOOT * extent(s) * Math.cos(this.tilt);
    const M = this.middle, up = Math.max(s.rise, 1) * heightScale(s) + FOOT * extent(s);          // (up: how high it stands over its base)
    for (let i = 0; i < n; i++) {
      const x = s.points[i * 2] - M.x, z = s.points[i * 2 + 1] - M.z, X = x * c - z * q, G = (x * q + z * c) * flat, Y = G - s.heights[i] * tall - foot;
      at[i * 3] = X; at[i * 3 + 1] = Y; at[i * 3 + 2] = G;
    }
    const F = this.frame ?? { left: 0.1, right: 0.9, top: 0.1, bottom: 0.9 }, wide = (F.right - F.left) * w, high = (F.bottom - F.top) * h;
    // (as large as fits turned any way round, tilted up to 45 degrees. From straight above it may go on behind the page's edges)
    let k = 0.96 * Math.min(wide / (2 * M.reach), high * Math.SQRT2 / (2 * M.reach + up)), ox = (F.left + F.right) / 2 * w, oy = (F.top + F.bottom) / 2 * h + up * Math.cos(this.tilt) / 2 * k;
    if (f) {
      const u = smoothstep(0, 1, f.t), long = 600 / extent(s), R = f.rect;
      const plan = Math.min(R.width / ((s.box[2] - s.box[0]) * long + 60), R.height / ((s.box[3] - s.box[1]) * long + 60));
      const mx = M.x - (s.box[0] + s.box[2]) / 2, mz = M.z - (s.box[1] + s.box[3]) / 2;      // (the plan stands by the middle of its box)
      k += (plan * long - k) * u; ox += (R.left + R.width / 2 + mx * plan * long - ox) * u; oy += (R.top + R.height / 2 + mz * plan * long - oy) * u;
    }
    for (let i = 0; i < n * 3; i += 3) { at[i] = ox + at[i] * k; at[i + 1] = oy + at[i + 1] * k; at[i + 2] = oy + at[i + 2] * k; }
    this.ox = ox; this.oy = oy;
    return k;
  }

  // The pieces from the far side to the near one (a wall is upright: what stands nearer covers it)
  sort() {
    const { shape: s, depth, order } = this, n = depth.length, c = Math.cos(this.turn), q = Math.sin(this.turn);
    for (let i = 0; i < n; i++) { const a = i * 2, b = (i + 1) % n * 2; depth[i] = (s.points[a] + s.points[b]) * q + (s.points[a + 1] + s.points[b + 1]) * c; }
    return order.sort((a, b) => depth[a] - depth[b]);
  }
  // A wall's paint in each shade, over a height of 0 (the base) to 1 (the highest road)
  _paints() {
    const c = this.ctx, sole = FOOT / (FOOT + TALL);
    return this.paints ??= Array.from({ length: LIGHTS }, (_, k) => {
      const g = c.createLinearGradient(0, 0, 0, 1), lit = 0.34 + 0.74 * k / (LIGHTS - 1);
      [0, sole, sole + (1 - sole) * 0.45, 1].forEach((at, i) => g.addColorStop(at, 'rgb(' + RAMP[i].map((v) => Math.round(Math.min(255, v * lit))) + ')'));
      return g;
    });
  }

  draw(w, h, dpr) {
    const { ctx: c, canvas, shape: s } = this;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, w, h);
    if (!s || !w || !h) return;
    const scale = this.place(w, h);
    const { at, normals, flight } = this, n = s.heights.length, u = flight ? smoothstep(0, 1, flight.t) : 0, ease = smoothstep(0, 1, this.traced), upto = Math.round(ease * n), size = clamp(Math.min(w, h) / 900, 0.6, 2);
    const cos = Math.cos(this.turn), sin = Math.sin(this.turn), road = (from, to, y = 1) => {
      c.beginPath();
      for (let i = from; i <= to; i++) { const o = (i + n) % n * 3; if (i > from) c.lineTo(at[o], at[o + y]); else c.moveTo(at[o], at[o + y]); }
    };
    const stroke = (style, width) => { c.strokeStyle = style; c.lineWidth = width * size; c.stroke(); };
    c.lineJoin = c.lineCap = 'round';

    // the base: level ground inside the course, with a soft shadow round it, that the walls stand on
    if (u < 1) {
      // Square survey grid in the same projection as the ground. Space
      // the lines in metres and fade them out before the text and controls.
      const spacing = (extent(s) > 3000 ? 500 : 200) * scale;
      const radius = this.middle.reach * scale * 1.38;
      c.save();
      c.translate(this.ox, this.oy);
      c.scale(1, Math.sin(this.tilt));
      c.rotate(this.turn);
      const grid = c.createRadialGradient(0, 0, 0, 0, 0, radius);
      grid.addColorStop(0, 'rgba(147,186,221,.20)'); grid.addColorStop(1, 'rgba(147,186,221,0)');
      c.globalAlpha = 1 - u;
      c.beginPath();
      for (let i = -Math.floor(radius / spacing); i * spacing < radius; ++i) {
        const q = i * spacing;
        c.moveTo(q, -radius); c.lineTo(q, radius); c.moveTo(-radius, q); c.lineTo(radius, q);
      }
      stroke(grid, 1.2);
      c.restore();
      road(0, n, 2);
      c.globalAlpha = ease * (1 - u);
      stroke('rgba(0,0,0,.16)', 22); stroke('rgba(0,0,0,.2)', 12);
      c.fillStyle = 'rgba(27,38,55,.86)'; c.fill();
      c.globalAlpha = 1;
    }

    // the heights a wall's paint is spread over, in pixels
    const over = heightScale(s) * Math.cos(this.tilt) * scale, foot = FOOT * extent(s) * Math.cos(this.tilt) * scale, full = Math.max(s.rise * over + foot, 1e-3), paints = this._paints();
    const lap = this.traced >= 1 && !this.still && u < 1, head = Math.floor(this.lap * n), tail = Math.round(n * 0.05);
    const { marks } = this;
    const dot = (i, r, fill, edge) => { const o = i * 3; c.beginPath(); c.arc(at[o], at[o + 1], r * size, 0, 2 * Math.PI); c.fillStyle = fill; c.fill(); if (edge) stroke(edge, 1.6); };
    const mark = (i) => { if (marks.get(i) === 2) dot(i, 6.4, '#ff8655', '#fff8ee'); else dot(i, 4, '#fff', '#1a2130'); };
    for (const i of this.sort()) {
      if (i >= upto) continue;
      const a = i * 3, b = (i + 1) % n * 3, x0 = at[a], dx = at[b] - x0;
      if (full > 1 && Math.abs(dx) > 1e-3) {
        // the side of it that is seen, and how squarely that meets the light
        let nx = normals[i * 2] * cos - normals[i * 2 + 1] * sin, nz = normals[i * 2] * sin + normals[i * 2 + 1] * cos;
        if (dx < 0) { nx = -nx; nz = -nz; }
        const lit = clamp(0.5 + 0.5 * (nx * LIGHT[0] + nz * LIGHT[1]), 0, 1);
        // (drawn in the wall's own axes: along it, and up from the base, so one paint serves every wall. Two thirds of a pixel
        // longer than it is, or the canvas shows the joint)
        const more = 1 + 0.66 / Math.hypot(dx, at[b + 2] - at[a + 2]);
        c.save();
        c.transform(dx, at[b + 2] - at[a + 2], 0, -full, x0, at[a + 2]);
        c.beginPath(); c.moveTo(0, 0); c.lineTo(more, 0); c.lineTo(more, (at[b + 2] - at[b + 1]) / full); c.lineTo(0, (at[a + 2] - at[a + 1]) / full);
        c.fillStyle = paints[Math.round(lit * (LIGHTS - 1))]; c.fill();
        c.restore();
      }
      // its stretch of road, with a dark edge that parts it from whatever it passes in front of; the edge ends square, and the
      // road runs on a little into the stretches either side, so nothing shows where they meet
      c.lineCap = 'butt'; road(i, i + 1); stroke('rgba(5,9,16,.85)', 6.4);
      c.lineCap = 'round'; road(i === 0 ? 0 : i - 1, Math.min(i + 2, upto)); stroke('#f5f2ec', 3.4);
      if (lap) {
        const behind = (head - i + n) % n;                     // (what the light has just passed still glows)
        if (behind > 0 && behind <= tail) { c.globalAlpha = (1 - u) * (1 - behind / tail) ** 0.7; road(i, i + 1); stroke('#ff8655', 4.2); c.globalAlpha = 1; }
        if (!behind) { c.globalAlpha = 1 - u; dot(i, 5, '#ffd9c2'); c.globalAlpha = 1; }
      }
      if (marks.has(i)) mark(i);
    }
    // where the course runs behind higher ground it still shows through, faintly
    c.globalAlpha = 0.2;
    road(0, upto === n ? n : Math.max(0, upto - 1)); stroke('#f5f2ec', 2.2);
    c.globalAlpha = 0.35;
    for (const i of marks.keys()) if (i < upto) mark(i);
    c.globalAlpha = 1;
  }

  // One frame
  tick(dt, w, h, dpr) {
    this.update(dt); this.draw(w, h, dpr);
    const f = this.flight;
    if (f?.t >= 1 && f.done) { const { done } = f; f.done = null; done(); }
  }
}

export { Relief, heightScale };
