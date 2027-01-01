// The eye's pupil (m) at the light it has adapted to (cd/m^2; Moon & Spencer 1944): about 3 mm on an overcast day,
// 4 under floodlights, 7 on a dark night. The adapted luminance is the scene's middle grey at the exposure in use
// (renderer.js: an exposure E puts a white surface under illuminance 0.55 / E lux)
const pupilOf = (r) => {
  const e = r.post?.meteredE > 0 ? r.post.meteredE : r.exposure;
  const L = 0.18 * 0.55 / (Math.PI * Math.max(e, 1e-9));
  return (4.9 - 3 * Math.tanh(0.4 * Math.log10(Math.max(L, 1e-4)))) * 1e-3;
};

// Gunn & Kinzer, 1949. Diameter knots in 0.1 mm steps to 1 mm,
// 0.2 to 2, 0.4 to 5.6 and a final step of 0.2. Speeds in m/s.
const FALL = [0, 0.27, 0.72, 1.17, 1.62, 2.06, 2.47, 2.87, 3.27, 3.67, 4.03,
  4.64, 5.17, 5.65, 6.09, 6.49, 7.18, 7.71, 8.14, 8.46, 8.83, 8.98, 9.07, 9.12, 9.16, 9.17];
function vTerminal(d) {
  if (d < 0.1) return 27 * Math.max(0, d) ** 2;
  const x = Math.min(d * 10, d * 5 + 5, d * 2.5 + 10) + 2.5 * Math.max(0, d - 5.6);
  if (x >= 25) return FALL[25];
  const i = Math.floor(x);
  return FALL[i] + (FALL[i + 1] - FALL[i]) * (x - i);
}

// Relative motion in air. Schiller–Naumann below Re 1000, constant
// drag coefficient above. Shared by airborne particles and glass capture.
const WGSL_DRAG = /* wgsl */`
const RHO_A = 1.2;
const MU_A = 1.8e-5;
const RHO_W = 1000.0;
const SIG_W = 0.072;
const MU_W = 1.0e-3;
fn dragRatio(re: f32) -> f32 {
  if (re >= 1000.0) { return (0.44 / 24.0) * re; }
  return 1.0 + 0.15 * pow(re, 0.687);
}
fn stokesRate(d: f32, rho: f32) -> f32 { return (18.0 * MU_A) / (rho * d * d); }
`;
const WGSL_RANDOM = /* wgsl */`
fn rh(n: u32) -> u32 { var x = n * 747796405u + 2891336453u; x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u; return (x >> 22u) ^ x; }
fn rf(n: u32) -> f32 { return f32(rh(n)) / 4294967296.0; }
`;
const WGSL_DROP = /* wgsl */`
${WGSL_DRAG}
const GRAV = vec3f(0.0, -9.81, 0.0);
const FALL = array<f32, ${FALL.length}>(${FALL.join(', ')});
fn gunnKinzer(d: f32) -> f32 {
  if (d < 0.1) { return 27.0 * d * d; }
  let x = min(d * 10.0, min(d * 5.0 + 5.0, d * 2.5 + 10.0)) + 2.5 * max(0.0, d - 5.6);
  let i = min(24u, u32(x));
  return mix(FALL[i], FALL[i+1u], min(1.0, x - f32(i)));
}
fn dropShape(d: f32) -> f32 {
  if (d <= 0.0008) { return 1.0; }
  let vt = gunnKinzer(1000.0 * d);
  return max(1.0, 9.81 / (vt * stokesRate(d, RHO_W) * dragRatio(vt * d * (RHO_A / MU_A))));
}
// Distance before a drop stops in still air, in units of its current
// speed times its Stokes time. Fit F + 0.687 m F' = 1/(1+m), F(0)=1.
// The difference of two stopping distances gives travel over a frame.
fn dragIntegral(m: f32) -> f32 {
  return (1.0 + m * (0.47543567 + m * 0.023761))
       / (1.0 + m * (1.06578946 + m * (0.2422114 + m * 0.00840693)));
}
// End and mean slip as fractions of the initial slip. z is time in
// Stokes units. The small-step expansion avoids loss of significance.
fn lowSlip(z: f32, ratio: f32) -> vec2f {
  let x = z * ratio;
  if (x < 0.06) {
    let slope = 1.687 - 0.687 / ratio;
    return 1.0 - x * (vec2f(1.0, 0.5) - x * slope * vec2f(0.5, 1.0 / 6.0));
  }
  let m = ratio - 1.0;
  let e = exp(-0.687 * z);
  let y = e / (1.0 + m * (1.0 - e));
  let h = pow(y, 1.0 / 0.687);
  return vec2f(h, (dragIntegral(m) - h * dragIntegral(m*y)) / z);
}
fn dragMotion(z: f32, re: f32, ratio: f32) -> vec2f {
  if (re < 1000.0) { return lowSlip(z, ratio); }
  // Quadratic drag up to the instant Re crosses 1000. Integrate
  // whatever time remains under the lower-speed law.
  let x = max(1e-8, z * ratio);
  let f = min(1.0, (0.001 * re - 1.0) / x);
  let h = 1.0 / (1.0 + f * x);
  let w = select(log(1.0 + f * x) / x, f * (1.0 - 0.5 * f * x), f * x < 0.001);
  if (f >= 1.0) { return vec2f(h, w); }
  let tail = lowSlip(z * (1.0 - f), 1.0 + 0.15 * pow(1000.0, 0.687));
  return vec2f(h * tail.x, w + h * (1.0 - f) * tail.y);
}
fn dragStep(pos: ptr<function, vec3f>, v: vec3f, air: vec3f, d: f32, rho: f32, shape: f32, dt: f32) -> vec3f {
  let u = v - air;
  let re = length(u) * d * (RHO_A / MU_A);
  let ratio = dragRatio(re);
  let rate = stokesRate(d, rho) * shape;
  let change = 1.0 - dragMotion(dt * rate, re, ratio);
  let fall = change / (rate * ratio);
  // Keep axial gravity in balance at terminal speed. Transverse gravity
  // turns the trajectory as drag decays. For a rate proportional to |u|^p
  // its first-order response is (fall + p * time) / (1+p). Below Re 1000
  // the local exponent decays as exp(-0.687 z). Use its midpoint estimate.
  let p = select(0.687 * (1.0 - 1.0 / ratio) / (1.0 + 0.3435 * dt * rate), 1.0, re >= 1000.0);
  let side = (GRAV - u * (dot(u, GRAV) / max(1e-10, dot(u, u)))) * (p / (1.0 + p));
  *pos += dt * (v - change.y * u + fall.y * GRAV + (0.5 * dt - fall.y) * side);
  return v - change.x * u + fall.x * GRAV + (dt - fall.x) * side;
}
${WGSL_RANDOM}
fn gauss2(n: u32) -> vec2f { let a = max(rf(n), 1e-7); let b = rf(n + 7919u); let r = sqrt(-2.0 * log(a)); return r * vec2f(cos(6.2831853 * b), sin(6.2831853 * b)); }
fn lognorm(n: u32, m: f32, s: f32) -> f32 { return m * exp(s * gauss2(n).x); }`;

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

export { WGSL_DRAG, WGSL_RANDOM, WGSL_DROP, mpSlope, vTerminal, pupilOf, PaneRain, PANE_BINS, CAP_VOLUME, MIN_RESOLVED };
