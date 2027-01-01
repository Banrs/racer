// Where the rain that falls on a circuit runs, worked out on the road's own surface: each piece of it passes its water on
// to its lower neighbours, the steeper the fall the more of it (Freeman 1991, multiple flow directions), and what a
// place carries is the length of road above it that drains through it. Water leaves at the edges, except where a kerb
// stands: there it gathers and runs along its foot to the next gully or the kerb's end.
import { clamp, lerp, smoothstep } from '../../core/math.js';

// Keep optical pooling above the aggregate and the tyre's volume through
// the texture on the same drainage law. The tyre uses the mean texture
// of the pavement instead of sampling its sub-centimetre stone masks.
const REFERENCE_FILM = 0.0005; // m, calibration point for the entrained fractions
const WGSL_DRAINAGE = /* wgsl */`
// Drainage of the racing surface: the metric Gallaway equation (TII DN-GEO-03031, 11.3.2), for run metres of road that
// drain through a place and its fall (world/track/drainage.js). The water's depth above the tops of the stones, in mm.
fn filmDepth(run: f32, fall: f32, textureMM: f32) -> f32 {
  return 0.103 * pow(textureMM, 0.11) * pow(max(run, 0.25), 0.43) * pow(max(view.venue.y, 0.0), 0.59) / pow(max(100.0 * fall, 0.5), 0.42) - textureMM;
}
`;

// The water (m) a tyre meets where `run` metres of road drain with the slope `fall`: the depth from the base of the
// texture, as the tread squeezes the water out of the stones too. Keeps the slow stored water fraction through the
// onset and the end of a shower.
function sweptFilm({ run, fall }, rate, stored) {
  if (stored <= 0) return 0;
  const residual = REFERENCE_FILM * stored * stored;
  if (!(rate > 0.05)) return residual;
  const depth = 0.000103 * 0.71 ** 0.11 * Math.max(run, 0.25) ** 0.43 * rate ** 0.59 / Math.max(100 * fall, 0.5) ** 0.42;
  return residual + (depth * stored * stored - residual) * smoothstep(0.05, 2, rate);
}

const LANES = 13, MAX_ROWS = 8192;         // places across the road, and the longest texture they fit
const GULLY = 25;                          // m between the gullies along a kerb
const CROWN = 0.015;                       // fall to either side of a road drawn without a survey (a level one never drains)

const skipOf = (n) => Math.ceil(n / MAX_ROWS), rowsOf = (n) => Math.ceil(n / skipOf(n));
// The shader's look into texels(): at lap station s (0..1 round the lap) and v (0..1 from the right edge to the left)
const WGSL_DRAINAGE_AT = /* wgsl */`
fn drainageAt(s: f32, v: f32) -> vec4f {
  return textureSampleLevel(drainTex, dataSamp, vec2f((fract(s) * ru.drainCount + 0.5) / ru.drainRows, (clamp(v, 0.0, 1.0) * ${LANES - 1}.0 + 0.5) / ${LANES}.0), 0.0);
}`;

const blend = (z, a, b, v, t) => lerp(lerp(z[a], z[a + 1], v), lerp(z[b], z[b + 1], v), t);

class Drainage {
  // run: m of road that drain through a place; along, across: the road's fall there (rising forward, and to the left)
  constructor(track) {
    const { n, hw, edgeShift, surveyRoad: road } = track, skip = this.skip = skipOf(n), rows = this.rows = rowsOf(n);
    this.hw = hw; this.edgeShift = edgeShift;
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

  // Interpolate the same three channels as drainageAt, for track.frame,
  // track.locate or a tyre contact. Keep signed slopes through the blend.
  at({ i, u }, d, o = {}) {
    const { rows, hw, edgeShift } = this, next = (i + 1) % hw.length;
    const w = lerp(hw[i], hw[next], u), shift = lerp(edgeShift[i], edgeShift[next], u);
    const x = (i + u) / this.skip, j = Math.floor(x), t = x - j;
    const v = clamp(0.5 + 0.5 * (d - shift) / w, 0, 1) * (LANES - 1), k = Math.min(Math.floor(v), LANES - 2);
    const a = (j % rows) * LANES + k, b = ((j + 1) % rows) * LANES + k;
    o.run = blend(this.run, a, b, v - k, t);
    o.fall = Math.hypot(blend(this.along, a, b, v - k, t), blend(this.across, a, b, v - k, t));
    return o;
  }

  // The road shader's copy: LANES rows of [run, along, across, 0].
  texels() {
    const { rows, run, along, across } = this, out = new Float32Array(rows * LANES * 4);
    for (let j = 0; j < rows; j++) for (let k = 0; k < LANES; k++) { const c = j * LANES + k; out.set([run[c], along[c], across[c]], (k * rows + j) * 4); }
    return out;
  }
}

export { Drainage, LANES, WGSL_DRAINAGE_AT, WGSL_DRAINAGE, REFERENCE_FILM, sweptFilm };
