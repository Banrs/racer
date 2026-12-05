// Rain: the falling water itself, simulated drop by drop and drawn in the transparent pass.
//
// Two populations of drops live around the camera: close ones within 7 m and a thinner veil out to 26 m. Each drop
// has its own diameter, drawn from Marshall & Palmer's (1948) distribution for the rain rate, N(D) = N0 exp(-L D)
// with L = 4.1 R^-0.21 per mm; drops under half a millimetre are left out (their streaks are too faint to see:
// Garg & Nayar 2005, "When does a camera see rain?"). It falls at its terminal velocity, Gunn & Kinzer's (1949) for its
// size (a 1 mm drop at 4 m/s, a 3 mm one at 8), through the air field of airflow.js: the wind, and the cars' wakes,
// which sweep the drops forward and up behind a car. A drop responds to the air over V_t / g, the time its own drag
// takes to balance its weight (0.4 s for a 1 mm drop). When it lands on the road or on a car it splashes, if the
// impact is hard enough (Cossali, Coghe & Marengo 1997; particles.js), into the particles' splash ring, and a fresh
// drop starts at the top of the box. A drop that leaves the box sideways (the camera has moved on) comes back on
// the far side as a new drop at a random height and size: the field never repeats, unlike a tiled box.
//
// A drop is drawn as the body it is, a refracting water sphere or flattened spheroid swept along its path during the
// exposure of a frame, seen from the moving camera: short and steep at rest, long and almost level at racing speed
// (particles.js WGSL_IMPOSTOR). It is a lens: it shows an inverted view of the sky and ground around it, and the
// lamps it passes through a raindrop's phase function. It never falls through the roofs of the venue (the
// rain occlusion map, renderer.js) nor into the closed cabin of the car the camera rides with (Cars.cabinOf).
import { gpu, shader, renderPipeline, uniformBuffer, buffer, bindGroup, entryBindGroup, sampler, computePassPipeline } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_BRDF, transparentTargets, DEPTH_READ, RAIN_TOP, RAIN_RANGE } from './common.js';
import { WGSL_LIGHTS, LIGHTS_PER_CELL } from './lights.js';
import { WGSL_AIR } from './airflow.js';
import { WGSL_DROP, WGSL_SPLASH, WGSL_IMPOSTOR, NQ } from './particles.js';

const NEAR = 16384, FAR = 16384;        // drops per layer at full intensity
const R_NEAR = 7, R_FAR = 26;           // half size of each layer's box (m)
// The camera's entrance pupil (m): a 24 mm lens at f/3 on a full-frame body. The scene itself is drawn sharp
// everywhere, which this pupil allows: focused on a car 6-8 m away, the far background is out of focus by
// A / s = 1 mrad, about a pixel at 1080 rows, while a drop half a metre from the lens is blurred over 7 mm.
const PUPIL = 0.008;
const ONBOARD_FOCUS = 40;               // (m) a camera on the car itself is focused down the road
// Rain rate (mm/h) at full intensity: heavy rain (over 7.6 mm/h in the usual scale), the rain a race is stopped for
const RATE = 10;

const WGSL_RAIN_U = /* wgsl */`
struct RainU {
  fall: vec4f,     // x Marshall-Palmer slope (1/mm), y water film on the road (m), z reset, w intensity 0..1
  cam: vec4f,      // xyz = velocity of the camera (m/s), w = the distance the camera is focused at (m)
  cab: array<vec4f, 3>,  // the camera's car: rows of the world-to-car transform
  cabLo: vec4f,    // its cabin box in the car (w = 1: it has a closed cabin)
  cabHi: vec4f,
  cabCut: vec4f,   // the windscreen: inside the cabin where dot(xyz, p) + w < 0
  sim: vec4f,      // x dt, y frame, z drops of the near layer now, w of the far layer
}
struct Drop { p: vec4f, v: vec4f, c: vec4f }   // position, diameter (m); velocity, w = 1 just spawned; radiance, w unused`;

const WGSL_ROOF = /* wgsl */`
// under a roof of the venue: below the top surface the rain occlusion map holds over this point
fn underRoof(p: vec3f) -> bool {
  if (view.rain.w < 0.5) { return false; }
  let uv = (p.xz - view.rain.xy) * view.rain.z;
  if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0))) { return false; }
  let dim = vec2i(textureDimensions(rainOcc));
  let top = ${RAIN_TOP}.0 - textureLoad(rainOcc, clamp(vec2i(uv * vec2f(dim)), vec2i(0), dim - 1), 0) * ${RAIN_RANGE}.0;
  return p.y < top - 0.3;
}`;

// ---- simulation ------------------------------------------------------------------------------------------------
const SIM = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_BRDF}
${WGSL_RAIN_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> ru: RainU;
@group(0) @binding(2) var<storage, read_write> drops: array<Drop>;
@group(0) @binding(3) var<uniform> airU: AirU;
@group(0) @binding(4) var airVel: texture_3d<f32>;
@group(0) @binding(5) var airRep: sampler;
@group(0) @binding(6) var groundTex: texture_2d<f32>;
@group(0) @binding(7) var rainOcc: texture_depth_2d;
@group(0) @binding(8) var irrCube: texture_cube<f32>;
@group(0) @binding(9) var lin: sampler;
@group(0) @binding(10) var<uniform> lightU: LightU;
@group(0) @binding(11) var<storage, read> staticLights: array<Light>;
@group(0) @binding(12) var<storage, read> lightCells: array<vec4u>;
@group(0) @binding(13) var<storage, read_write> queue: array<P>;
@group(0) @binding(14) var<storage, read_write> ctl: array<atomic<u32>, 8>;
${WGSL_LIGHTS}
${WGSL_AIR}
${WGSL_DROP}
${WGSL_SPLASH}
${WGSL_ROOF}
const NQ = ${NQ}u;

// The light of the lamps a drop sends toward the camera. A raindrop is a millimetre sphere of water, far larger than
// the wavelength: what it scatters is set by geometric optics, a strong forward lobe from the light refracted through
// it (asymmetry g = 0.85-0.87 for drops of 0.5-3 mm; Hansen & Travis 1974) plus what its surface reflects and the
// rainbow ray at 138 degrees send back, kept here as a weak backward lobe (15% of a g = -0.2 lobe). The radiance of the
// drop's disc is then E p(angle) (an isotropic drop would show E / 4 pi). A drop beside a floodlight or behind a
// headlamp returns a quarter to a third of what an isotropic one would; only the drops near the line to a lamp, lit
// from behind, flare (the halo rain draws round a lamp; Garg & Nayar 2006, "Photorealistic rendering of rain streaks").
fn dropPhase(c: f32) -> f32 { return mix(hg(c, 0.85), hg(c, -0.2), 0.15); }
fn lampOnDrop(l: Light, p: vec3f, toCam: vec3f) -> vec3f {
  let d3 = l.pos.xyz - p;
  let e = lightIrradiance(l, d3, dot(d3, d3), 0.3);
  if (all(e <= vec3f(0.0))) { return e; }
  return e * dropPhase(dot(-normalize(d3), toCam));
}
fn rainLamps(p: vec3f, toCam: vec3f) -> vec3f {
  var sum = vec3f(0.0);
  let level = lightU.head2.y;
  if (level > 0.0 || lightU.head2.z > 0.5) {
    let dim = i32(lightU.head.w);
    let c = vec2i(floor((p.xz - lightU.head.xy) / lightU.head.z));
    if (c.x >= 0 && c.y >= 0 && c.x < dim && c.y < dim) {
      let ci = u32(c.y * dim + c.x) * ${LIGHTS_PER_CELL / 8}u;
      for (var k = 0u; k < ${LIGHTS_PER_CELL}u; k++) {
        let id = (lightCells[ci + (k >> 3u)][(k >> 1u) & 3u] >> ((k & 1u) * 16u)) & 0xffffu;
        if (id == 0xffffu) { break; }
        let lv = select(level, 1.0, staticLights[id].pos.w < 0.0);
        if (lv <= 0.0) { break; }
        sum += lampOnDrop(staticLights[id], p, toCam) * lv;
      }
    }
  }
  let n = i32(lightU.head2.x);
  for (var i = 0; i < n; i++) { sum += lampOnDrop(lightU.dyn[i], p, toCam); }
  return sum;
}

// a Marshall-Palmer diameter above 0.5 mm (m): the exponential's tail, sampled by inversion
fn mpDiameter(s: u32) -> f32 { return min(0.5 - log(max(1.0 - rf(s), 1e-6)) / ru.fall.x, 6.0) * 1e-3; }
fn fresh(i: u32, k: u32) -> u32 { return i * 0x9E3779B9u + u32(ru.sim.y) * 0x85EBCA6Bu + k * 0xC2B2AE35u; }

@compute @workgroup_size(64) fn sim(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  let near = i < ${NEAR}u;
  let layerN = select(u32(ru.sim.w), u32(ru.sim.z), near);
  let li = select(i - ${NEAR}u, i, near);
  if (i >= ${NEAR + FAR}u || li >= layerN) { return; }
  let R = select(${R_FAR.toFixed(1)}, ${R_NEAR.toFixed(1)}, near);
  let dt = ru.sim.x;
  let cam = view.camPos.xyz;
  var dr = drops[i];
  var p = dr.p.xyz; var v = dr.v.xyz; var d = dr.p.w;
  var born = false;
  if (ru.fall.z > 0.5 || d <= 0.0) {
    // first fill: anywhere in the box above the ground
    d = mpDiameter(fresh(i, 1u));
    p = cam + (vec3f(rf(fresh(i, 2u)), rf(fresh(i, 3u)), rf(fresh(i, 4u))) * 2.0 - 1.0) * R;
    v = airAt(p) - vec3f(0.0, gunnKinzer(d * 1000.0), 0.0);
    born = true;
  } else {
    let ua = airAt(p);
    v = dragStep(v, ua, dragTau(d, RHO_W, length(v - ua), dropShape(d)), dt, GRAV);
    p += v * dt;
  }
  var rel = p - cam;
  // out of the box sideways or above it: a new drop on the opposite face
  var wrapped = false;
  if (abs(rel.x) > R) { rel.x -= 2.0 * R * sign(rel.x); rel.z = (rf(fresh(i, 5u)) * 2.0 - 1.0) * R; wrapped = true; }
  if (abs(rel.z) > R) { rel.z -= 2.0 * R * sign(rel.z); rel.x = (rf(fresh(i, 6u)) * 2.0 - 1.0) * R; wrapped = true; }
  if (rel.y > R) { rel.y -= 2.0 * R; wrapped = true; }
  if (wrapped) {
    rel.y = select(rel.y, (rf(fresh(i, 7u)) * 2.0 - 1.0) * R, abs(rel.x) <= R && abs(rel.z) <= R);
    d = mpDiameter(fresh(i, 8u));
    p = cam + rel;
    v = airAt(p) - vec3f(0.0, gunnKinzer(d * 1000.0), 0.0);
    born = true;
  }
  let gr = groundAt(p.xz);
  var lq: vec3f;
  let car = carHit(p, &lq);
  let landed = p.y < gr.x || car >= 0 || underRoof(p);
  if (landed || rel.y < -R) {
    // (a drop born below the ground or under a roof is no impact)
    if (landed && !born && dr.v.w < 0.5 && near) {
      if (car >= 0) {
        // on a car's bodywork: a thin film of water, the car's own motion under it
        let c = airU.cars[car];
        splash(p, v - c.v.xyz, d, 1.0, c.u.xyz, 2e-4, fresh(i, 9u));
      } else if (p.y < gr.x) {
        splash(vec3f(p.x, gr.x, p.z), v, d, 1.0, vec3f(0.0, 1.0, 0.0), select(2e-4, ru.fall.y, gr.y < 1.5), fresh(i, 9u));
      }
    }
    // a fresh drop at the top of the box, somewhere above the ground
    d = mpDiameter(fresh(i, 10u));
    p = cam + vec3f((rf(fresh(i, 11u)) * 2.0 - 1.0) * R, R * (1.0 - 0.05 * rf(fresh(i, 13u))), (rf(fresh(i, 12u)) * 2.0 - 1.0) * R);
    v = airAt(p) - vec3f(0.0, gunnKinzer(d * 1000.0), 0.0);
    born = true;
  }
  // a fresh drop below the ground or under a roof waits at the top instead
  if (born && (p.y < groundAt(p.xz).x || underRoof(p))) { p.y = cam.y + R; }
  // light: the sky all around the drop, and the lamps through its phase function (no facing term: a drop scatters
  // from any side)
  let toCam = normalize(cam - p);
  drops[i] = Drop(vec4f(p, d), vec4f(v, select(0.0, 1.0, born)), vec4f(rainLamps(p, toCam), 1.0));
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
@group(0) @binding(4) var irrCube: texture_cube<f32>;
@group(0) @binding(5) var lin: sampler;
${WGSL_ROOF}
${WGSL_IMPOSTOR}

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) @interpolate(flat) col: vec3f,      // the lamps' light through the drop's phase function (nits)
  @location(2) @interpolate(flat) c: vec4f,        // centre at mid-exposure, w = weight (the box's edges)
  @location(3) @interpolate(flat) mv: vec4f,       // motion over the exposure relative to the camera, w = radius
  @location(4) @interpolate(flat) rd: vec4f,       // drawn radius, axis ratio, the exposure kept (from, to)
}
struct FOut { @location(0) color: vec4f, @location(1) vel: vec4f, @location(2) mask: vec4f }

fn toCar(p: vec3f) -> vec3f {
  return vec3f(dot(ru.cab[0].xyz, p) + ru.cab[0].w, dot(ru.cab[1].xyz, p) + ru.cab[1].w, dot(ru.cab[2].xyz, p) + ru.cab[2].w);
}
// The part (fractions from..to) of the streak a..b that lies outside the closed cabin: the cabin is convex (a box cut
// by the windscreen), so it takes one interval out of the streak; the longer piece left over is kept.
fn outsideCabin(a: vec3f, b: vec3f) -> vec2f {
  if (ru.cabLo.w < 0.5) { return vec2f(0.0, 1.0); }
  let la = toCar(a);
  let lb = toCar(b);
  var s0 = 0.0;
  var s1 = 1.0;
  for (var k = 0; k < 7; k++) {
    var f0: f32; var f1: f32;          // > 0: outside this face
    if (k < 3) { f0 = ru.cabLo[k] - la[k]; f1 = ru.cabLo[k] - lb[k]; }
    else if (k < 6) { f0 = la[k - 3] - ru.cabHi[k - 3]; f1 = lb[k - 3] - ru.cabHi[k - 3]; }
    else { f0 = dot(ru.cabCut.xyz, la) + ru.cabCut.w; f1 = dot(ru.cabCut.xyz, lb) + ru.cabCut.w; }
    if (f0 > 0.0 && f1 > 0.0) { return vec2f(0.0, 1.0); }
    if (f0 > 0.0) { s0 = max(s0, f0 / (f0 - f1)); } else if (f1 > 0.0) { s1 = min(s1, f0 / (f0 - f1)); }
  }
  if (s0 >= s1) { return vec2f(0.0, 1.0); }
  return select(vec2f(s1, 1.0), vec2f(0.0, s0), s0 > 1.0 - s1);
}

@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var o: VOut;
  let id = vi % 6u;
  let c = vec2f(select(-1.0, 1.0, id == 1u || id == 2u || id == 4u), select(-1.0, 1.0, id == 2u || id == 4u || id == 5u));
  let far = ii >= ${NEAR}u;
  let R = select(${R_NEAR.toFixed(1)}, ${R_FAR.toFixed(1)}, far);
  let dr = drops[ii];
  let pc = dr.p.xyz;
  let rel = pc - view.camPos.xyz;
  let dist = length(rel);
  let toCam = -rel / max(dist, 1e-3);
  // the drop's path relative to the camera during the exposure, the same shutter the motion blur uses (a fraction of
  // the frame time), so a drop smears exactly as far as the scene does at any frame rate; held between 1/480 s and
  // 1/60 s so the drops neither shrink to dots nor sweep across the frame
  let D = (dr.v.xyz - ru.cam.xyz) * clamp(view.pad.x * view.camFwd.w, 1.0 / 480.0, 1.0 / 60.0);
  let len = max(length(D), 1e-4);
  let axis = D / len;
  // What is drawn of the path (fractions along it): not what a roof keeps off, nor the part in the cabin round the
  // camera, nor the part behind the lens. Each is decided for the whole drop, so that its six corners agree.
  let a0 = pc - axis * (0.5 * len);
  var keep = outsideCabin(a0, a0 + axis * len);
  let za = dot(a0 - view.camPos.xyz, view.camFwd.xyz);
  let zb = za + dot(axis, view.camFwd.xyz) * len;
  let zn = 0.3;
  if (za < zn) { keep.x = max(keep.x, select(2.0, (zn - za) / (zb - za), zb > zn)); }
  else if (zb < zn) { keep.y = min(keep.y, (zn - za) / (zb - za)); }
  if (keep.y <= keep.x || dr.p.w <= 0.0 || underRoof(pc)) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  let pm = pc + axis * (len * ((keep.x + keep.y) * 0.5 - 0.5));
  let lk = len * (keep.y - keep.x);
  let side = normalize(cross(axis, toCam) + vec3f(1e-5, 0.0, 0.0));
  // A drop is drawn as the refracting body it is (WGSL_IMPOSTOR), never thinner than about a pixel. Nor is it in
  // focus. The camera is focused on the car it follows (or down the road from on board), and a point at distance z
  // is spread over a disc of PUPIL |1 - z / s| at its own distance (the thin lens; Potmesil & Chakravarty 1981): 5-7 mm
  // for a drop within a metre of a chase camera, several times the drop. The disc it is drawn over widens by that
  // blur and the same light spreads over it, so the drops nearest the lens are wide, faint smears rather than bright
  // lines, and those closest are not seen at all (Garg & Nayar 2005, "When does a camera see rain?": a defocused
  // streak's contrast falls as the drop's width over the blur's).
  let px = dist * view.misc.y * 2.0 / view.size.y;
  let r = 0.5 * dr.p.w;
  let z = max(dot(pm - view.camPos.xyz, view.camFwd.xyz), zn);
  let coc = ${PUPIL} * abs(1.0 - z / max(ru.cam.w, 0.5));
  let rd = max(sqrt(r * r + 0.25 * coc * coc), px * 0.6);
  let wp = pm + axis * (c.y * (0.5 * lk + rd)) + side * (c.x * rd * 1.05);
  o.pos = view.viewProj * vec4f(wp, 1.0);
  o.wp = wp;
  // the edges of the box, and the nearest half metre
  let fade = smoothstep(0.5, 1.6, dist) * (1.0 - smoothstep(R * 0.72, R * 0.98, max(abs(rel.x), max(abs(rel.y), abs(rel.z))))) * select(1.0, 0.8, far);
  if (fade * r * r / (rd * rd) < 1e-4) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  o.col = dr.c.rgb;
  o.c = vec4f(pc, fade);
  o.mv = vec4f(D, r);
  o.rd = vec4f(rd, dropAxis(dr.p.w), keep.x - 0.5, keep.y - 0.5);
  return o;
}

@fragment fn fs(in: VOut) -> FOut {
  var o: FOut;
  let ray = normalize(in.wp - view.camPos.xyz);
  let hit = sweptBody(view.camPos.xyz, ray, in.c.xyz, in.mv.xyz, in.rd.x, in.rd.y, in.rd.z, in.rd.w);
  if (hit.w <= 0.0) { discard; }
  let k = in.mv.w / in.rd.x;
  let a = sat(hit.w * k * k * in.c.w);
  // the lens where it is resolved, its mean (the sky around it) where not; the lamps through its phase function
  let L = mix(envL(vec3f(0.0, 1.0, 0.0)) * 0.8, waterLook(ray, hit.xyz), k * k) + in.col;
  // premultiplied: while the drop covers the pixel it shows its own refracted view instead of what is behind it. Its
  // motion is already in its sweep, and it covers too little of a pixel to own its motion vector: the pixel keeps the
  // background's (zero weight), so the temporal filter and the motion blur neither smear the road along the drops
  // nor blur the drop a second time.
  o.color = vec4f(hdr3(L * (a * view.preExp.x)), a);
  o.vel = vec4f(0.0);
  // FSR's reactive mask: a drop is in this frame only (the next frame's drops are elsewhere), so the temporal filter
  // must not hold it as history; by its share of the pixel
  o.mask = vec4f(sat(a * 2.0), 0.0, 0.0, 0.0);
  return o;
}`;

class Rain {
  constructor() { this.amount = 0; this.wind = [0.9, 0, 0.6]; this.camVel = [0, 0, 0]; this.cabin = new Float32Array(24); this.u = new Float32Array(48); this.frame = 0; this.reset = true; this.film = 0; }
  async init() {
    const module = shader('rain', DRAW);
    [this.pipeline, this.simPipe] = await Promise.all([renderPipeline({
      label: 'rain', layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: transparentTargets() },
      primitive: { topology: 'triangle-list' },
      depthStencil: DEPTH_READ,
    }), computePassPipeline('rain-sim', SIM, 'sim')]);
    this.ubo = uniformBuffer('rain-u', this.u.byteLength);
    this.drops = buffer('rain-drops', (NEAR + FAR) * 48, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  }
  // The distance the camera is focused at: the car it follows, along the view axis (Cars.cabinCar is that car), or
  // down the road from a camera on the car itself.
  _focus(r) {
    const C = r._cars(), w = r.main.world, i = C ? C.cabinCar ?? -1 : -1;
    if (!w || i < 0 || i >= C.count) return ONBOARD_FOCUS;
    const b = C.body, o = i * (b.length / C.count), dx = b[o + 3] - w[12], dy = b[o + 7] + 0.5 - w[13], dz = b[o + 11] - w[14];
    if (dx * dx + dy * dy + dz * dz < 2.5 * 2.5) return ONBOARD_FOCUS;
    return Math.max(1, -(dx * w[8] + dy * w[9] + dz * w[10]));
  }
  // the simulation's bindings, on the particles' air and splash ring (Particles._bind calls it)
  bindSim(r, fx) {
    const Li = r.lights, air = fx.air;
    this.simGroup = entryBindGroup(this.simPipe, SIM, 'sim', [r.main.ubo, this.ubo, { buffer: this.drops }, air.ubo, air.velView, air.sampler, air.groundView,
      r.textures.rainOccView, r.atmo.irrView, sampler('linear'), Li.ubo, Li.staticBuf, Li.cellBuf, { buffer: fx.queue }, { buffer: fx.ctl }], 'rain-sim');
  }
  _upload(r, dt) {
    const u = this.u, cv = this.camVel;
    // Marshall-Palmer slope for the rain rate
    u[0] = 4.1 * Math.pow(Math.max(RATE * this.amount, 0.1), -0.21); u[1] = this.film; u[2] = this.reset ? 1 : 0; u[3] = this.amount;
    u[4] = cv[0]; u[5] = cv[1]; u[6] = cv[2]; u[7] = this._focus(r);
    u.set(this.cabin, 8);
    u[32] = dt; u[33] = ++this.frame; u[34] = Math.ceil(NEAR * this.amount); u[35] = Math.ceil(FAR * this.amount);
    gpu.device.queue.writeBuffer(this.ubo, 0, u);
  }
  // Inside the particles' compute pass (Particles.compute): move the drops.
  simulate(pass, r, dt) {
    if (!this.simGroup) return;
    this._upload(r, dt);
    pass.setPipeline(this.simPipe); pass.setBindGroup(0, this.simGroup);
    pass.dispatchWorkgroups(Math.ceil((NEAR + FAR) / 64));
    this.reset = false;
    this.simulated = true;
  }
  // Called inside the renderer's transparent pass. amount: 0 (none) .. 1 (steady rain).
  draw(pass, r) {
    if (this.amount <= 0.01) { this.reset = true; return; }
    if (!this.simulated) return;
    if (this.group0 !== r.textures.rainOccView || this.group1 !== r.atmo.irrView || !this.group) {
      this.group = bindGroup(this.pipeline, 0, [r.main.ubo, this.ubo, { buffer: this.drops }, r.textures.rainOccView, r.atmo.irrView, sampler('linear')], 'rain');
      this.group0 = r.textures.rainOccView; this.group1 = r.atmo.irrView;
    }
    pass.setPipeline(this.pipeline); pass.setBindGroup(0, this.group);
    pass.draw(6, Math.ceil(NEAR * this.amount), 0, 0);
    pass.draw(6, Math.ceil(FAR * this.amount), 0, NEAR);
  }
}

export { Rain };
