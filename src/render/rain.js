// Falling rain: GPU-simulated raindrops in near (8 m) and far (24 m) moving boxes around the camera, advected by the
// analytic multi-car wake & wind field (airflow.js), lit by sunlight + sky cubemap + floodlights/headlamps through a
// raindrop Mie phase function, and strictly occluded by venue roofs (rainOcc) AND closed cockpits (glassMeta + cabin).
// Each drop is drawn as the eye records it: its image (a disc millimetres across, blurred by the pixel and the eye's
// focus) swept along its path over the eye's integration time, which is a soft streak that fades in and out at its
// ends and across its width (see fs), not a lit rod.
import { gpu, shader, renderPipeline, uniformBuffer, buffer, bindGroup, entryBindGroup, sampler, computePassPipeline } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, transparentTargets, DEPTH_READ, RAIN_TOP, RAIN_RANGE } from './common.js';
import { WGSL_LIGHTS_CORE, LIGHTS_PER_CELL } from './lights.js';
import { WGSL_AIR, WGSL_CABIN } from './airflow.js';
import { WGSL_DROP, WGSL_SPLASH, NQ } from './particles.js';

const CAP_NEAR = 524288, CAP_FAR = 262144; // buffer capacity of each layer (Ultra's); the far layer starts at CAP_NEAR
const R_NEAR = 8, R_FAR = 24;           // half size of each layer's box (m)
// how far ahead of the camera each box's centre rides, in shares of its half size: the drops behind the camera are
// never seen, so the boxes sit mostly in front of it
const SHIFT_NEAR = 0.6, SHIFT_FAR = 0.5;
const PUPIL = 0.008;
const ONBOARD_FOCUS = 40;
// Active drops per layer [near, far]. Rain of 20 mm/h holds about a thousand drops of half a millimetre and more in
// every cubic metre: the near box draws a twentieth to a tenth of them (64 to 128 per cubic metre on High and
// Ultra), each standing for the rest (gain, _upload). The more there are, the finer the grain of the streaks: at
// a few per pixel's worth of view they read as the fine sheen of rain, at a tenth as a scatter of separate lines.
// (Simulating and drawing the 400 thousand of High costs about 0.3 ms at 1080p on a desktop GPU.)
const TIER_DROPS = { low: [32768, 32768], medium: [131072, 65536], high: [262144, 131072], ultra: [524288, 262144] };
// the near layer's drops whose landing splashes (particles.js splash): the splashes of this many, whatever the tier
const SPLASH_DROPS = 16384;
// The eye's integration time for a moving point (s: the smear a moving dot leaves, about 40 ms, Burr 1980), and the
// window over it (a Gaussian of this standard deviation, in shares of the streak): the streak fades in and out.
const T_EYE = 1 / 40, TAU = 0.25;
// A drawn drop's coverage, softly capped (see fs)
const A_MAX = 0.3;
// Raindrops 0.5 mm across and larger per cubic metre at a rainfall rate (mm/h): the Marshall-Palmer spectrum,
// N(D) = 8000 exp(-L D) per m^3 per mm with L = 4.1 R^-0.21 per mm, above the 0.5 mm the boxes draw from
const dropsPerM3 = (rate) => { const L = 4.1 * Math.pow(Math.max(rate, 0.1), -0.21); return 8000 / L * Math.exp(-0.5 * L); };

const WGSL_RAIN_U = /* wgsl */`
struct RainU {
  fall: vec4f,     // x Marshall-Palmer slope (1/mm), y road water film (m), z reset, w the share of landings that splash
  cam: vec4f,      // xyz camera velocity (m/s), w focus distance (m)
  cab: array<vec4f, 3>,  // camera's car world-to-car rows
  cabLo: vec4f,    // cabin box low corner, w = 1 if closed cabin
  cabHi: vec4f,    // cabin box high corner
  cabCut: vec4f,   // windscreen plane (outward normal, d)
  sim: vec4f,      // x dt, y frame, z active near drops, w active far drops
  gain: vec4f,     // x near layer's coverage gain, y far layer's
}
struct Drop { p: vec4f, v: vec4f, c: vec4f }`;

const WGSL_ROOF = /* wgsl */`
fn underRoof(p: vec3f) -> bool {
  if (view.rain.w < 0.5) { return false; }
  let uv = (p.xz - view.rain.xy) * view.rain.z;
  if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0))) { return false; }
  let dim = vec2i(textureDimensions(rainOcc));
  let top = ${RAIN_TOP}.0 - textureLoad(rainOcc, clamp(vec2i(uv * vec2f(dim)), vec2i(0), dim - 1), 0) * ${RAIN_RANGE}.0;
  return p.y < top - 0.3;
}
// the centre of a layer's box: the camera, moved ahead along its heading (level) by k of the half size R
fn boxAt(R: f32, k: f32) -> vec3f {
  let h = view.camFwd.xz;
  let l = length(h);
  return view.camPos.xyz + select(vec3f(0.0), vec3f(h.x, 0.0, h.y) * (R * k / max(l, 1e-3)), l > 1e-3);
}`;

// ---- simulation ------------------------------------------------------------------------------------------------
const SIM = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_RAIN_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> ru: RainU;
@group(0) @binding(2) var<storage, read_write> drops: array<Drop>;
@group(0) @binding(3) var<uniform> airU: AirU;
@group(0) @binding(4) var groundTex: texture_2d<f32>;
@group(0) @binding(5) var rainOcc: texture_depth_2d;
@group(0) @binding(6) var<uniform> lightU: LightU;
@group(0) @binding(7) var<storage, read> staticLights: array<Light>;
@group(0) @binding(8) var<storage, read> lightCells: array<vec4u>;
@group(0) @binding(9) var<storage, read_write> queue: array<P>;
@group(0) @binding(10) var<storage, read_write> ctl: array<atomic<u32>, 8>;
${WGSL_LIGHTS_CORE}
${WGSL_AIR}
${WGSL_DROP}
${WGSL_SPLASH}
${WGSL_ROOF}
const NQ = ${NQ}u;

fn dropPhase(c: f32) -> f32 { return mix(hg(c, 0.85), hg(c, -0.2), 0.16); }
fn lampOnDrop(l: Light, p: vec3f, toCam: vec3f) -> vec3f {
  let d3 = l.pos.xyz - p;
  let e = lightIrradiance(l, d3, dot(d3, d3), 0.3);
  if (all(e <= vec3f(0.0))) { return e; }
  return e * dropPhase(dot(-normalize(d3), toCam));
}
fn rainLight(p: vec3f, toCam: vec3f) -> vec3f {
  // Direct sunlight / moonlight forward+backward Mie scattering so daytime/dusk rain streaks sparkle cleanly
  var sum = vec3f(0.0);
  if (view.sunDir.w > 0.01) {
    sum += view.sunColor.rgb * (view.sunDir.w * 0.45 * dropPhase(dot(-view.sunDir.xyz, toCam)));
  }
  let cb = lampCell(p);
  if (cb >= 0) {
    for (var k = 0u; k < ${LIGHTS_PER_CELL}u; k++) {
      let id = cellLamp(cb, k);
      if (id == 0xffffu) { break; }
      let lv = staticLampLevel(id);
      if (lv <= 0.0) { break; }
      sum += lampOnDrop(staticLights[id], p, toCam) * lv;
    }
  }
  let n = i32(lightU.head2.x);
  for (var i = 0; i < n; i++) { sum += lampOnDrop(lightU.dyn[i], p, toCam); }
  return sum;
}

fn mpDiameter(s: u32) -> f32 { return min(0.5 - log(max(1.0 - rf(s), 1e-6)) / ru.fall.x, 6.0) * 1e-3; }
fn fresh(i: u32, k: u32) -> u32 { return i * 0x9E3779B9u + u32(ru.sim.y) * 0x85EBCA6Bu + k * 0xC2B2AE35u; }

@compute @workgroup_size(64) fn sim(@builtin(global_invocation_id) gid: vec3u) {
  let nearN = u32(ru.sim.z);
  let farN = u32(ru.sim.w);
  let idx = gid.x;
  if (idx >= nearN + farN) { return; }
  let near = idx < nearN;
  let i = select(${CAP_NEAR}u + (idx - nearN), idx, near);
  let R = select(${R_FAR.toFixed(1)}, ${R_NEAR.toFixed(1)}, near);
  let dt = ru.sim.x;
  let cam = view.camPos.xyz;
  let C = boxAt(R, select(${SHIFT_FAR.toFixed(2)}, ${SHIFT_NEAR.toFixed(2)}, near));
  var dr = drops[i];
  var p = dr.p.xyz; var v = dr.v.xyz; var d = dr.p.w;
  var born = false;
  if (ru.fall.z > 0.5 || d <= 0.0) {
    d = mpDiameter(fresh(i, 1u));
    p = C + (vec3f(rf(fresh(i, 2u)), rf(fresh(i, 3u)), rf(fresh(i, 4u))) * 2.0 - 1.0) * R;
    v = airAt(p) - vec3f(0.0, gunnKinzer(d * 1000.0), 0.0);
    born = true;
  } else {
    let ua = airAt(p);
    v = dragStep(v, ua, dragTau(d, RHO_W, length(v - ua), dropShape(d)), dt, GRAV);
    p += v * dt;
  }
  var rel = p - C;
  var wrapped = false;
  // (wrapped by whole box widths, so a drop left far behind by a camera cut comes back in one frame)
  if (abs(rel.x) > R) { rel.x -= 2.0 * R * round(rel.x / (2.0 * R)); rel.z = (rf(fresh(i, 5u)) * 2.0 - 1.0) * R; wrapped = true; }
  if (abs(rel.z) > R) { rel.z -= 2.0 * R * round(rel.z / (2.0 * R)); rel.x = (rf(fresh(i, 6u)) * 2.0 - 1.0) * R; wrapped = true; }
  if (rel.y > R) { rel.y -= 2.0 * R; wrapped = true; }
  if (wrapped) {
    rel.y = select(rel.y, (rf(fresh(i, 7u)) * 2.0 - 1.0) * R, abs(rel.x) <= R && abs(rel.z) <= R);
    d = mpDiameter(fresh(i, 8u));
    p = C + rel;
    v = airAt(p) - vec3f(0.0, gunnKinzer(d * 1000.0), 0.0);
    born = true;
  }
  let gr = groundAt(p.xz);
  var lq: vec3f;
  let car = carHit(p, &lq);
  let landed = p.y < gr.x || car >= 0 || underRoof(p);
  if (landed || rel.y < -R) {
    if (landed && !born && dr.v.w < 0.5 && near && rf(fresh(i, 14u)) < ru.fall.w) {
      if (car >= 0) {
        let c = airU.cars[car];
        splash(p, v - c.v.xyz, d, 1.0, c.u.xyz, 2e-4, fresh(i, 9u));
      } else if (p.y < gr.x) {
        splash(vec3f(p.x, gr.x, p.z), v, d, 1.0, vec3f(0.0, 1.0, 0.0), select(2e-4, ru.fall.y, gr.y < 1.5), fresh(i, 9u));
      }
    }
    d = mpDiameter(fresh(i, 10u));
    p = C + vec3f((rf(fresh(i, 11u)) * 2.0 - 1.0) * R, R * (1.0 - 0.05 * rf(fresh(i, 13u))), (rf(fresh(i, 12u)) * 2.0 - 1.0) * R);
    v = airAt(p) - vec3f(0.0, gunnKinzer(d * 1000.0), 0.0);
    born = true;
  }
  if (born && (p.y < groundAt(p.xz).x || underRoof(p))) { p.y = C.y + R; }
  let toCam = normalize(cam - p);
  drops[i] = Drop(vec4f(p, d), vec4f(v, select(0.0, 1.0, born)), vec4f(rainLight(p, toCam), 1.0));
}`;

// ---- drawing ---------------------------------------------------------------------------------------------------
const DRAW = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_RAIN_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> ru: RainU;
@group(0) @binding(2) var<storage, read> drops: array<Drop>;
@group(0) @binding(3) var rainOcc: texture_depth_2d;
@group(0) @binding(4) var skyCube: texture_cube<f32>;
@group(0) @binding(5) var lin: sampler;
@group(0) @binding(6) var cockpitGlass: texture_2d<f32>;
${WGSL_ROOF}
const WIN = ${TAU.toFixed(3)};
const A_MAX = ${A_MAX.toFixed(3)};
const EXT = 2.6 * WIN;          // the window drawn, either side of the streak's middle (shares of the streak)

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) @interpolate(flat) col: vec3f,
  @location(2) @interpolate(flat) c: vec4f,       // centre xyz, w the drop's radius (m)
  @location(3) @interpolate(flat) mv: vec4f,      // the streak (m, over the eye's time), w the image's sigma (m)
  @location(4) @interpolate(flat) k: vec4f,       // x gain (layer, fade, dilution), y..z the window kept, w unused
  @location(5) @interpolate(flat) osc: vec4f,     // the drop's oscillation along the streak: x depth, y rad per share, z phase
}
struct FOut { @location(0) color: vec4f, @location(1) vel: vec4f, @location(2) mask: vec4f }

${WGSL_CABIN('ru')}

fn envL(dir: vec3f) -> vec3f { return textureSampleLevel(skyCube, lin, dir, 2.0).rgb; }
fn across(x: vec3f, d: vec3f) -> f32 { return length(x - d * dot(x, d)); }

@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var o: VOut;
  let id = vi % 6u;
  let c = vec2f(select(-1.0, 1.0, id == 1u || id == 2u || id == 4u), select(-1.0, 1.0, id == 2u || id == 4u || id == 5u));
  let far = ii >= ${CAP_NEAR}u;
  let R = select(${R_NEAR.toFixed(1)}, ${R_FAR.toFixed(1)}, far);
  let dr = drops[ii];
  let pc = dr.p.xyz;
  let rel = pc - view.camPos.xyz;
  let dist = length(rel);
  let toCam = -rel / max(dist, 1e-3);
  // The streak: the drop's path against the eye over its integration time. At speed that is a line from the
  // vanishing point, as long as the drop is near, and as faint as it is long (the coverage below): at 250 km/h a
  // drop's light is spread over 1.7 m where at rest it falls 17 cm, a tenth as bright, and the lines barely show.
  let D = (dr.v.xyz - ru.cam.xyz) * ${T_EYE.toFixed(5)};
  let len = max(length(D), 1e-5);
  let axis = D / len;
  // the window drawn, cut where it enters the cabin or passes the near plane
  let a0 = pc - axis * (EXT * len);
  let span = 2.0 * EXT * len;
  var keep = outsideCabin(a0, a0 + axis * span);
  let za = dot(a0 - view.camPos.xyz, view.camFwd.xyz);
  let zb = za + dot(axis, view.camFwd.xyz) * span;
  let zn = select(0.35, 0.75, ru.cabLo.w > 0.5);
  if (za < zn) { keep.x = max(keep.x, select(2.0, (zn - za) / (zb - za), zb > zn)); }
  else if (zb < zn) { keep.y = min(keep.y, (zn - za) / (zb - za)); }
  if (keep.y <= keep.x || dr.p.w <= 0.0 || underRoof(pc)) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  // The drop's image: its disc, the pixel's footprint and the eye's blur circle, as one Gaussian (sigma, m at the drop)
  let r = 0.5 * dr.p.w;
  let px = dist * view.misc.y * 2.0 / view.size.y;
  let z = max(dot(rel, view.camFwd.xyz), zn);
  let coc = ${PUPIL} * abs(1.0 - z / max(ru.cam.w, 0.5));
  let sg = sqrt(0.2 * r * r + 0.18 * coc * coc + 0.3 * px * px);
  // Its share of the pixel at the middle of its streak, at most (fs), for culling the faint
  let dAcross = across(D, toCam);
  let peak = 0.5 * r * r / (sg * sg) / sqrt(1.0 + dAcross * dAcross * WIN * WIN / (sg * sg));
  // (the far box holds the near one: its drops take over where the near box's fade out, across its outer shell)
  let bn = abs(pc - boxAt(${R_NEAR.toFixed(1)}, ${SHIFT_NEAR.toFixed(2)}));
  let mn = max(bn.x, max(bn.y, bn.z));
  let bf = abs(pc - boxAt(${R_FAR.toFixed(1)}, ${SHIFT_FAR.toFixed(2)}));
  let m = select(mn, max(bf.x, max(bf.y, bf.z)), far);
  var fade = smoothstep(0.5, 1.4, dist) * (1.0 - smoothstep(R * 0.72, R * 0.98, m));
  if (far) { fade *= smoothstep(${R_NEAR.toFixed(1)} * 0.72, ${R_NEAR.toFixed(1)} * 0.98, mn); }
  let g = select(ru.gain.x, ru.gain.y, far) * fade;
  if (peak * g < 2e-3) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  let pm = a0 + axis * (span * 0.5 * (keep.x + keep.y));
  let hl = 0.5 * span * (keep.y - keep.x) + 2.5 * sg;
  let side = normalize(cross(axis, toCam) + vec3f(1e-5, 0.0, 0.0));
  let wp = pm + axis * (c.y * hl) + side * (c.x * 3.0 * sg);
  o.pos = view.viewProj * vec4f(wp, 1.0);
  o.wp = wp;
  o.col = dr.c.rgb;
  o.c = vec4f(pc, r);
  o.mv = vec4f(D, sg);
  o.k = vec4f(g, (keep.x - 0.5) * 2.0 * EXT, (keep.y - 0.5) * 2.0 * EXT, 0.0);
  // A falling drop rings at its lowest mode (Rayleigh: w^2 = 8 sigma / (rho r^3), 120 Hz for 2 mm across), and its
  // glints come and go along the streak (Garg & Nayar 2006): the larger drops' streaks bead
  let w = sqrt(8.0 * 0.0728 / (1000.0 * r * r * r));
  let ph = fract(sin(f32(ii) * 12.9898) * 43758.5453) * 6.2832;
  o.osc = vec4f(0.35 * smoothstep(0.35e-3, 1.0e-3, r), w * ${T_EYE.toFixed(5)}, ph, 0.0);
  return o;
}

@fragment fn fs(in: VOut) -> FOut {
  var o: FOut;
  // Pixel-exact closed-cockpit glazing barrier: ZERO raindrops can ever leak inside any curved canopy!
  let gDim = vec2i(textureDimensions(cockpitGlass));
  if (gDim.x > 1) {
    let gm = textureLoad(cockpitGlass, clamp(vec2i(in.pos.xy), vec2i(0), gDim - 1), 0);
    let fragZ = dot(in.wp - view.camPos.xyz, view.camFwd.xyz);
    if (gm.a > 0.5 && fragZ < gm.b + 0.05) { discard; }
  }
  let ray = normalize(in.wp - view.camPos.xyz);
  // The drop's image is a Gaussian of sigma sg about its centre, which moves along D over the eye's time (t, in shares
  // of the streak, weighted by a Gaussian of WIN): what this pixel's ray records is the integral over t of the image at
  // the ray's distance from the moving centre, |q0 + t qD|, closed form for the two Gaussians. Its share of the pixel
  // is the drop's disc over the image's 2 pi sg^2, times that.
  let sg = in.mv.w;
  let is2 = 1.0 / (sg * sg);
  let co = in.c.xyz - view.camPos.xyz;
  let q0 = co - ray * dot(co, ray);
  let qD = in.mv.xyz - ray * dot(in.mv.xyz, ray);
  let P = dot(qD, qD) * is2 + 1.0 / (WIN * WIN);
  let Bh = dot(q0, qD) * is2;
  let fmin = dot(q0, q0) * is2 - Bh * Bh / P;
  let mu = -Bh / P;
  var J = exp(-0.5 * fmin) / (WIN * sqrt(P));
  J *= smoothstep(in.k.y - 0.03, in.k.y + 0.06, mu) * (1.0 - smoothstep(in.k.z - 0.06, in.k.z + 0.03, mu));
  J *= 1.0 + in.osc.x * cos(in.osc.y * mu + in.osc.z);
  let cov = 0.5 * in.c.w * in.c.w * is2 * J;
  // A drawn drop stands for the many left out (k.x: the layer's drops are hundreds of times sparser than rain of
  // 10 mm/h, Marshall & Palmer 1948), so its coverage is scaled up, softly capped: where it would cover the pixel it
  // stays translucent, as the rain it stands for is spread across many pixels
  let a = A_MAX * (1.0 - exp(-cov * in.k.x / A_MAX));
  if (a < 2e-4) { discard; }
  // A drop is a wide-angle lens: it shows the scene over most of the sphere behind and around it, the bright sky
  // above it included (Garg & Nayar 2004), so it reads lighter than the trees behind it and darker than the sky
  let L = 0.85 * (0.6 * envL(vec3f(0.0, 1.0, 0.0)) + 0.4 * envL(ray)) + in.col;
  o.color = vec4f(hdr3(L * (a * view.preExp.x)), a);
  o.vel = vec4f(0.0);
  // The streak already holds the eye's 40 ms of the drop's flight: the temporal resolve must not average it again
  // over its history (a tenth of a second and more, which leaves of rain's fine grain only its mean). It has no motion
  // vectors of its own, so it is reactive, and transparent content, in proportion to its contrast, not its cover:
  // a streak covering a hundredth of a pixel against dark trees is plainly seen.
  o.mask = vec4f(sat(a * 25.0), sat(a * 25.0), 0.0, 0.0);
  return o;
}`;

class Rain {
  constructor() {
    this.amount = 0;              // the share of the boxes' drops in play (0..1)
    this.rate = 10;               // rainfall (mm/h): the drops' sizes (Marshall-Palmer)
    this.cabin = new Float32Array(24);
    this.u = new Float32Array(48);
    this.frame = 0;
    this.reset = true;
    this._cap = TIER_DROPS.high;
  }

  setQuality(q) { this._cap = TIER_DROPS[q] ?? TIER_DROPS.high; }

  async init() {
    const module = shader('rain', DRAW);
    // Disable velocity writes (target 1 writeMask: 0) so falling rain streaks NEVER disturb background surface motion vectors!
    const rainTargets = transparentTargets();
    rainTargets[1] = { ...rainTargets[1], writeMask: 0 };
    [this.pipeline, this.simPipe] = await Promise.all([renderPipeline({
      label: 'rain', layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: rainTargets },
      primitive: { topology: 'triangle-list' },
      depthStencil: DEPTH_READ,
    }), computePassPipeline('rain-sim', SIM, 'sim')]);
    this.ubo = uniformBuffer('rain-u', this.u.byteLength);
    this.drops = buffer('rain-drops', (CAP_NEAR + CAP_FAR) * 48, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  }

  _focus(r) {
    const C = r._cars(), w = r.main.world, i = C ? C.cabinCar ?? -1 : -1;
    if (!w || i < 0 || i >= C.count) return ONBOARD_FOCUS;
    const b = C.body, o = i * (b.length / C.count), dx = b[o + 3] - w[12], dy = b[o + 7] + 0.5 - w[13], dz = b[o + 11] - w[14];
    if (dx * dx + dy * dy + dz * dz < 2.5 * 2.5) return ONBOARD_FOCUS;
    return Math.max(1, -(dx * w[8] + dy * w[9] + dz * w[10]));
  }

  bindSim(r, fx) {
    const Li = r.lights, air = fx.air;
    this.simGroup = entryBindGroup(this.simPipe, SIM, 'sim', [
      r.main.ubo, this.ubo, { buffer: this.drops }, air.ubo, air.groundView,
      r.textures.rainOccView, Li.ubo, Li.staticBuf, Li.cellBuf, { buffer: fx.queue }, { buffer: fx.ctl },
    ], 'rain-sim');
  }

  // (the road water film and the camera's velocity come from the particle system that runs this sim, fx)
  _upload(r, dt, fx) {
    const u = this.u, cv = fx.camVel, [cn, cf] = this._cap, nn = Math.ceil(cn * this.amount), nf = Math.ceil(cf * this.amount);
    u[0] = 4.1 * Math.pow(Math.max(this.rate, 0.1), -0.21); u[1] = fx.film; u[2] = this.reset ? 1 : 0; u[3] = Math.min(1, SPLASH_DROPS / cn);
    u[4] = cv[0]; u[5] = cv[1]; u[6] = cv[2]; u[7] = this._focus(r);
    u.set(this.cabin, 8);
    u[32] = dt; u[33] = ++this.frame; u[34] = nn; u[35] = nf;
    // Each layer's gain. A drawn drop stands for G real ones (hundreds: the rain's drops over the layer's), and the
    // texture of the rain is their sum: its mean is G times one drop's coverage, its spread only sqrt(G) times (they
    // fall in different places). Drawn at G, each streak would be a line where the rain has a fine grain; drawn at
    // sqrt(G) the streaks have the rain's own contrast, and the mean they leave out is the veil of the rain, which
    // the haze holds at the spectrum's own extinction (main.js applySky).
    const N = dropsPerM3(this.rate);
    u[36] = Math.sqrt(N * (2 * R_NEAR) ** 3 / Math.max(nn, 1));
    u[37] = Math.sqrt(N * ((2 * R_FAR) ** 3 - (2 * R_NEAR) ** 3) / Math.max(nf, 1));
    gpu.device.queue.writeBuffer(this.ubo, 0, u);
    return nn + nf;
  }

  simulate(pass, r, dt, fx) {
    if (r.resetHistory) this.reset = true;              // (a camera cut: seed the boxes around the new view at once)
    if (!this.simGroup || (dt <= 0 && !this.reset && this.simulated)) return;
    const total = this._upload(r, dt, fx);
    if (total <= 0) return;
    pass.setPipeline(this.simPipe); pass.setBindGroup(0, this.simGroup);
    pass.dispatchWorkgroups(Math.ceil(total / 64));
    this.reset = false;
    this.simulated = true;
  }

  draw(pass, r) {
    if (this.amount <= 0.01) { this.reset = true; return; }
    if (!this.simulated) return;
    const glass = r.post.glass.glassMetaView;
    const sky = r.atmo.cubeView;
    if (this.group0 !== r.textures.rainOccView || this.group1 !== sky || this.group2 !== glass || !this.group) {
      this.group = bindGroup(this.pipeline, 0, [r.main.ubo, this.ubo, { buffer: this.drops }, r.textures.rainOccView, sky, sampler('linear'), glass], 'rain');
      this.group0 = r.textures.rainOccView; this.group1 = sky; this.group2 = glass;
    }
    pass.setPipeline(this.pipeline); pass.setBindGroup(0, this.group);
    const [cn, cf] = this._cap;
    pass.draw(6, Math.ceil(cn * this.amount), 0, 0);
    pass.draw(6, Math.ceil(cf * this.amount), 0, CAP_NEAR);
  }
}

export { Rain };
