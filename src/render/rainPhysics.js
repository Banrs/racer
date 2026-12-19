import { clamp, smoothstep } from '../core/math.js';

// Keep optical pooling above the aggregate and the tyre's volume through
// the texture on the same drainage law. The tyre uses the mean texture
// of the pavement instead of sampling its sub-centimetre stone masks.
const REFERENCE_FILM = 0.0005; // m, calibration point for the entrained fractions
const WGSL_DRAINAGE = /* wgsl */`
// Drainage approximation for the racing surface. Metric Gallaway equation
// (TII DN-GEO-03031 §11.3.2). Returns depth above aggregate peaks in mm.
// Approximate path length on the local tangent plane, with a cambered
// centre crown on near-level sections and a single fall on banked turns.
fn filmDepth(normal: vec3f, lateral: vec2f, d: f32, halfWidth: f32, textureMM: f32) -> f32 {
  let fall = normal.xz / max(normal.y, 0.1);
  let across = dot(fall, lateral);
  let slope = length(fall);
  let single = smoothstep(0.006, 0.027, abs(across));
  let path = mix(abs(d), halfWidth + sign(across) * d, single);
  let run = clamp(path * max(1.0, slope / max(0.012, abs(across))), 0.25, 18.0);
  let grade = max(1.0, 100.0 * slope);
  let rate = max(0.0, view.venue.y);
  return 0.103 * pow(textureMM, 0.11) * pow(run, 0.43) * pow(rate, 0.59) / pow(grade, 0.42) - textureMM;
}
`;

// The track frame measures rise in the positive left direction. Reverse
// it to get the same downhill direction as the road normal in filmDepth.
// Retain the slow stored water fraction through the onset/end of a shower.
function sweptFilm(frame, lateral, rate, stored) {
  if (stored <= 0) return 0;
  const residual = REFERENCE_FILM * stored * stored;
  if (!frame || !(rate > 0.05)) return residual;
  const d = clamp(lateral - frame.edgeShift, -frame.hw, frame.hw);
  const across = -frame.slope, slope = Math.hypot(across, frame.grade);
  const single = smoothstep(0.006, 0.027, Math.abs(across));
  const path = Math.abs(d) * (1 - single) + (frame.hw + Math.sign(across) * d) * single;
  const run = clamp(path * Math.max(1, slope / Math.max(0.012, Math.abs(across))), 0.25, 18);
  const grade = Math.max(1, 100 * slope);
  // Depth from the base of the texture in metres. The tread also squeezes
  // water out of the aggregate where there is no continuous specular film.
  const depth = 0.000103 * 0.71 ** 0.11 * run ** 0.43 * rate ** 0.59 / grade ** 0.42;
  return residual + (depth * stored * stored - residual) * smoothstep(0.05, 2, rate);
}

// The eye's pupil (m) at the light it has adapted to (cd/m^2; Moon & Spencer 1944): about 3 mm on an overcast day,
// 4 under floodlights, 7 on a dark night. The adapted luminance is the scene's middle grey at the exposure in use
// (renderer.js: an exposure E puts a white surface under illuminance 0.55 / E lux)
const pupilOf = (r) => {
  const e = r.post?.meteredE > 0 ? r.post.meteredE : r.exposure;
  const L = 0.18 * 0.55 / (Math.PI * Math.max(e, 1e-9));
  return (4.9 - 3 * Math.tanh(0.4 * Math.log10(Math.max(L, 1e-4)))) * 1e-3;
};

// Terminal velocity of a drop d mm across (m/s; Gunn & Kinzer 1949, as WGSL_DROP gunnKinzer)
const GK = [[0.1, 0.27], [0.2, 0.72], [0.3, 1.17], [0.4, 1.62], [0.5, 2.06], [0.6, 2.47], [0.7, 2.87], [0.8, 3.27], [0.9, 3.67], [1.0, 4.03],
  [1.2, 4.64], [1.4, 5.17], [1.6, 5.65], [1.8, 6.09], [2.0, 6.49], [2.4, 7.18], [2.8, 7.71], [3.2, 8.14], [3.6, 8.46], [4.0, 8.83], [4.4, 8.98],
  [4.8, 9.07], [5.2, 9.12], [5.6, 9.16], [5.8, 9.17], [8.0, 9.17]];
function vTerminal(d) {
  let i = 0;
  while (i < GK.length - 2 && GK[i + 1][0] < d) i++;
  const a = GK[i], b = GK[i + 1];
  return a[1] + (b[1] - a[1]) * Math.min(1, Math.max(0, (d - a[0]) / (b[0] - a[0])));
}
// Marshall-Palmer: N(D) = 8000 exp(-L D) per m^3 per mm, L = 4.1 R^-0.21 per mm at R mm/h
const mpSlope = (rate) => 4.1 * Math.pow(Math.max(rate, 0.1), -0.21);

// Rain flux through a moving pane. D is airborne diameter (mm). V is mm³
// or equivalently µL. The exponential fit and terminal speeds are shared
// with the exterior field. Normalize its third moment to the weather's
// actual mm/h rather than applying a second visual intensity multiplier.
const CAP_VOLUME = 1.525; // V/r³ at cap height 0.8r, r = wet footprint radius
const PANE_BINS = 32;
const MIN_RESOLVED = 0.3; // mm. Resolve the rest by their water depth and area.
const QUADRATURE = 8;

// Integrate from large to small. Each cohort represents both number and
// volume by using the cube-mean diameter within that interval.
const sizes = [];
for (let j = 0; j <= PANE_BINS; j++) {
  const high = j < 8 ? 6 - (6 - 2.7) * j / 8 : MIN_RESOLVED + 0.1 * (PANE_BINS - j);
  const low = j === PANE_BINS ? 0.1 : j < 8 ? high - (6 - 2.7) / 8 : high - 0.1;
  const step = (high - low) / QUADRATURE;
  for (let k = 0; k < QUADRATURE; k++) {
    const d = low + step * (k + 0.5);
    sizes.push({ d, step, speed: vTerminal(d), volume: Math.PI / 6 * d ** 3 });
  }
}

class PaneRain {
  constructor() {
    this.spectrum = new Float64Array(sizes.length);
    this.carry = new Float64Array(PANE_BINS);
    this.reset();
  }

  reset() {
    // Different sub-drop phases avoid synchronizing rare large impacts.
    for (let i = 0; i < PANE_BINS; i++) this.carry[i] = (0.5 + 0.618033988749895 * i) % 1;
  }

  _spectrum(rate) {
    if (rate === this.rate) return;
    this.rate = rate;
    const lambda = mpSlope(rate);
    let vertical = 0;
    for (let j = 0; j < sizes.length; j++) {
      const { d, step, speed, volume } = sizes[j];
      const density = this.spectrum[j] = 8000 * Math.exp(-lambda * d) * step;
      vertical += density * speed * volume;
    }
    // 1 mm of water per m² = 10^6 mm³. Horizontal, stationary collector.
    this.scale = Math.max(0, rate) * 1e6 / (3600 * vertical);
  }

  // outward normal n. closing = (vehicle velocity − wind) · n in m/s.
  // ny is its vertical component. Area in m² and dt in seconds.
  integrate(out, rate, area, closing, ny, dt) {
    this._spectrum(rate);
    let assigned = 0, scheduled = 0, count = 0, total = 0, fine = 0, fineArea = 0;
    for (let i = 0; i <= PANE_BINS; i++) {
      let number = 0, water = 0;
      for (let j = QUADRATURE * i; j < QUADRATURE * (i + 1); j++) {
        const { speed, volume } = sizes[j];
        const flux = this.spectrum[j] * this.scale * Math.max(0, closing + ny * speed);
        const n = flux * area * dt;
        number += n;
        water += n * volume;
        if (i === PANE_BINS) fineArea += n * Math.PI * (volume / CAP_VOLUME) ** (2 / 3);
      }
      total += water;
      if (i === PANE_BINS) { fine = water; break; }
      count += number;
      const target = number + this.carry[i];
      const events = Math.floor(target);
      this.carry[i] = target - events;
      const v = number > 0 ? water / number : 0;
      assigned += events;
      scheduled += events * v;
      const base = i * 4;
      out[base] = assigned;
      out[base + 1] = 0.001 * Math.cbrt(v / CAP_VOLUME);
      out[base + 2] = v;
      out[base + 3] = scheduled;
    }
    this.expected = count;
    this.volume = total;
    this.events = assigned;
    this.resolvedVolume = scheduled;
    this.fineVolume = fine;
    this.fineArea = fineArea;
  }
}

export { REFERENCE_FILM, WGSL_DRAINAGE, sweptFilm, mpSlope, vTerminal, pupilOf, PaneRain, PANE_BINS, CAP_VOLUME, MIN_RESOLVED };
