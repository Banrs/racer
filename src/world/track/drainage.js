// Where the rain that falls on a circuit runs, worked out on the road's own surface: each piece of it passes its water on
// to its lower neighbours, the steeper the fall the more of it (Freeman 1991, multiple flow directions), and what a
// place carries is the length of road above it that drains through it. Water leaves at the edges, except where a kerb
// stands: there it gathers and runs along its foot to the next gully or the kerb's end.
import { clamp, lerp } from '../../core/math.js';

const LANES = 13, MAX_ROWS = 8192;         // places across the road, and the longest texture they fit
const GULLY = 25;                          // m between the gullies along a kerb
const CROWN = 0.015;                       // fall to either side of a road drawn without a survey (a level one never drains)

const skipOf = (n) => Math.ceil(n / MAX_ROWS), rowsOf = (n) => Math.ceil(n / skipOf(n));
// The shader's look into texels(): at lap station s (0..1 round the lap) and v (0..1 from the right edge to the left)
const WGSL_DRAINAGE_AT = (n) => /* wgsl */`
fn drainageAt(s: f32, v: f32) -> vec4f {
  return textureSampleLevel(drainTex, dataSamp, vec2f((fract(s) * ${(n / skipOf(n)).toFixed(4)} + 0.5) / ${rowsOf(n)}.0, (clamp(v, 0.0, 1.0) * ${LANES - 1}.0 + 0.5) / ${LANES}.0), 0.0);
}`;

class Drainage {
  // run: m of road that drain through a place; along, across: the road's fall there (rising forward, and to the left)
  constructor(track) {
    const { n, ds, hw, edgeShift, surveyRoad: road } = track, skip = this.skip = skipOf(n), rows = this.rows = rowsOf(n);
    const dl = track.length / rows, N = rows * LANES, H = new Float32Array(N), wide = new Float32Array(rows);
    for (let j = 0; j < rows; j++) {
      const i = Math.min(n - 1, j * skip), l = hw[i] + edgeShift[i], r = hw[i] - edgeShift[i];
      wide[j] = (l + r) / (LANES - 1);
      for (let k = 0; k < LANES; k++) H[j * LANES + k] = road ? road.xyz[3 * (i * road.columns + 4 + k) + 1] : track.py[i] + track.slope[i] * (k * wide[j] - r) - CROWN * Math.abs(k * wide[j] - r);
    }
    const water = new Float32Array(N), run = new Float32Array(N), along = this.along = new Float32Array(N), across = this.across = new Float32Array(N);
    // the places from the lowest up (height in the key's whole part, the place in the rest: numbers sort far faster than indices)
    const order = Float64Array.from(H, (h, c) => Math.round((h + 1000) * 1e4) * N + c).sort();
    for (let j = 0; j < rows; j++) for (let k = 0; k < LANES; k++) water[j * LANES + k] = dl * wide[j];
    const to = new Uint32Array(8), share = new Float32Array(8);
    for (let o = N; o--;) {
      const c = order[o] % N;
      const j = Math.floor(c / LANES), k = c % LANES, w = wide[j], up = (j + 1) % rows * LANES, down = (j + rows - 1) % rows * LANES;
      const gs = along[c] = (H[up + k] - H[down + k]) / (2 * dl), a = Math.max(k - 1, 0), b = Math.min(k + 1, LANES - 1);
      const gd = across[c] = (H[j * LANES + b] - H[j * LANES + a]) / ((b - a) * w);
      run[c] = water[c] / Math.max(Math.hypot(dl * gd, w * gs) / Math.max(Math.hypot(gs, gd), 1e-6), 0.3);   // (per metre of the flow's width)
      let m = 0, sum = 0;
      const pass = (e, fall, width) => { if (fall > 0) { to[m] = e; sum += share[m++] = Math.pow(fall, 1.1) * width; } };
      for (const [row, dj] of [[j * LANES, 0], [up, 1], [down, 1]]) for (let dk = -1; dk <= 1; dk++) {
        const kk = k + dk;
        if ((!dj && !dk) || kk < 0 || kk >= LANES) continue;
        pass(row + kk, (H[c] - H[row + kk]) / Math.hypot(dj * dl, dk * w), dj && dk ? 0.35 * Math.min(dl, w) : dj ? 0.5 * w : 0.5 * dl);
      }
      // over the edge, or down the next gully if a kerb holds it
      const side = k === 0 ? 1 : k === LANES - 1 ? 0 : -1;
      let kept = 1;
      if (side >= 0 && (side ? gd : -gd) > 0) {
        const i = Math.min(n - 1, j * skip);
        if (road ? road.kerbReach[2 * i + side] > 0.04 : track.kerb[side][i]) kept = Math.exp(-dl / GULLY); else sum += Math.pow(Math.abs(gd), 1.1) * 0.5 * dl;
      }
      for (let q = 0; q < m; q++) water[to[q]] += water[c] * kept * share[q] / sum;
    }
    // (a drop's way over the stones wanders: neighbours share what runs down them)
    this.run = run.map((x, c) => { const j = Math.floor(c / LANES), k = c % LANES; let s = 0; for (const dj of [rows - 1, 0, 1]) for (let dk = -1; dk <= 1; dk++) s += run[(j + dj) % rows * LANES + clamp(k + dk, 0, LANES - 1)]; return Math.min(s / 9, 120); });
  }

  // d m left of the centreline of a station (track.frame): { run, fall } (the fall as a slope, 0.01 = 1 %)
  at(f, d, o = {}) {
    const { rows } = this, r = f.hw - f.edgeShift, x = (f.i + f.u) / this.skip, j = Math.floor(x) % rows, u = x - Math.floor(x), v = clamp((d + r) / (2 * f.hw), 0, 1) * (LANES - 1), k = Math.min(Math.floor(v), LANES - 2);
    const get = (a) => lerp(lerp(a[j * LANES + k], a[j * LANES + k + 1], v - k), lerp(a[(j + 1) % rows * LANES + k], a[(j + 1) % rows * LANES + k + 1], v - k), u);
    o.run = get(this.run); o.fall = Math.hypot(get(this.along), get(this.across));
    return o;
  }

  // The road shader's copy: LANES rows of [run, along, across, 0].
  texels() {
    const { rows, run, along, across } = this, out = new Float32Array(rows * LANES * 4);
    for (let j = 0; j < rows; j++) for (let k = 0; k < LANES; k++) { const c = j * LANES + k; out.set([run[c], along[c], across[c]], (k * rows + j) * 4); }
    return out;
  }
}

export { Drainage, LANES, WGSL_DRAINAGE_AT };
