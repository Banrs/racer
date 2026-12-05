// Falling rain: GPU-simulated raindrops in near (7 m) and far (26 m) moving boxes around the camera, advected by the
// analytic multi-car wake & wind field (airflow.js), lit by sunlight + sky cubemap + floodlights/headlamps through a
// raindrop Mie phase function, and strictly occluded by venue roofs (rainOcc) AND closed cockpits (glassMeta + cabin).
import { gpu, shader, renderPipeline, uniformBuffer, buffer, bindGroup, entryBindGroup, sampler, texture, computePassPipeline } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_BRDF, transparentTargets, DEPTH_READ, RAIN_TOP, RAIN_RANGE } from './common.js';
import { WGSL_LIGHTS, LIGHTS_PER_CELL } from './lights.js';
import { WGSL_AIR } from './airflow.js';
import { WGSL_DROP, WGSL_SPLASH, WGSL_IMPOSTOR, NQ } from './particles.js';

const NEAR = 16384, FAR = 16384;        // buffer capacity per layer (Ultra max)
const R_NEAR = 7, R_FAR = 26;           // half size of each layer's box (m)
const PUPIL = 0.008;
const ONBOARD_FOCUS = 40;
const RATE = 10;
const TIER_DROPS = { low: [4096, 4096], medium: [8192, 8192], high: [12288, 12288], ultra: [16384, 16384] };

const WGSL_RAIN_U = /* wgsl */`
struct RainU {
  fall: vec4f,     // x Marshall-Palmer slope (1/mm), y road water film (m), z reset, w intensity 0..1
  cam: vec4f,      // xyz camera velocity (m/s), w focus distance (m)
  cab: array<vec4f, 3>,  // camera's car world-to-car rows
  cabLo: vec4f,    // cabin box low corner, w = 1 if closed cabin
  cabHi: vec4f,    // cabin box high corner
  cabCut: vec4f,   // windscreen plane (outward normal, d)
  sim: vec4f,      // x dt, y frame, z active near drops, w active far drops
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
@group(0) @binding(4) var groundTex: texture_2d<f32>;
@group(0) @binding(5) var rainOcc: texture_depth_2d;
@group(0) @binding(6) var<uniform> lightU: LightU;
@group(0) @binding(7) var<storage, read> staticLights: array<Light>;
@group(0) @binding(8) var<storage, read> lightCells: array<vec4u>;
@group(0) @binding(9) var<storage, read_write> queue: array<P>;
@group(0) @binding(10) var<storage, read_write> ctl: array<atomic<u32>, 8>;
${WGSL_LIGHTS}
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

fn mpDiameter(s: u32) -> f32 { return min(0.5 - log(max(1.0 - rf(s), 1e-6)) / ru.fall.x, 6.0) * 1e-3; }
fn fresh(i: u32, k: u32) -> u32 { return i * 0x9E3779B9u + u32(ru.sim.y) * 0x85EBCA6Bu + k * 0xC2B2AE35u; }

@compute @workgroup_size(64) fn sim(@builtin(global_invocation_id) gid: vec3u) {
  let nearN = u32(ru.sim.z);
  let farN = u32(ru.sim.w);
  let idx = gid.x;
  if (idx >= nearN + farN) { return; }
  let near = idx < nearN;
  let i = select(${NEAR}u + (idx - nearN), idx, near);
  let R = select(${R_FAR.toFixed(1)}, ${R_NEAR.toFixed(1)}, near);
  let dt = ru.sim.x;
  let cam = view.camPos.xyz;
  var dr = drops[i];
  var p = dr.p.xyz; var v = dr.v.xyz; var d = dr.p.w;
  var born = false;
  if (ru.fall.z > 0.5 || d <= 0.0) {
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
    if (landed && !born && dr.v.w < 0.5 && near) {
      if (car >= 0) {
        let c = airU.cars[car];
        splash(p, v - c.v.xyz, d, 1.0, c.u.xyz, 2e-4, fresh(i, 9u));
      } else if (p.y < gr.x) {
        splash(vec3f(p.x, gr.x, p.z), v, d, 1.0, vec3f(0.0, 1.0, 0.0), select(2e-4, ru.fall.y, gr.y < 1.5), fresh(i, 9u));
      }
    }
    d = mpDiameter(fresh(i, 10u));
    p = cam + vec3f((rf(fresh(i, 11u)) * 2.0 - 1.0) * R, R * (1.0 - 0.05 * rf(fresh(i, 13u))), (rf(fresh(i, 12u)) * 2.0 - 1.0) * R);
    v = airAt(p) - vec3f(0.0, gunnKinzer(d * 1000.0), 0.0);
    born = true;
  }
  if (born && (p.y < groundAt(p.xz).x || underRoof(p))) { p.y = cam.y + R; }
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
${WGSL_IMPOSTOR}

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) @interpolate(flat) col: vec3f,
  @location(2) @interpolate(flat) c: vec4f,
  @location(3) @interpolate(flat) mv: vec4f,
  @location(4) @interpolate(flat) rd: vec4f,
}
struct FOut { @location(0) color: vec4f, @location(1) vel: vec4f, @location(2) mask: vec4f }

fn toCar(p: vec3f) -> vec3f {
  return vec3f(dot(ru.cab[0].xyz, p) + ru.cab[0].w, dot(ru.cab[1].xyz, p) + ru.cab[1].w, dot(ru.cab[2].xyz, p) + ru.cab[2].w);
}
fn outsideCabin(a: vec3f, b: vec3f) -> vec2f {
  if (ru.cabLo.w < 0.5) { return vec2f(0.0, 1.0); }
  let la = toCar(a); let lb = toCar(b);
  var s0 = 0.0; var s1 = 1.0;
  for (var k = 0; k < 7; k++) {
    var f0: f32; var f1: f32;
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
  let D = (dr.v.xyz - ru.cam.xyz) * clamp(view.pad.x * view.camFwd.w, 1.0 / 480.0, 1.0 / 80.0);
  let len = max(length(D), 1e-4);
  let axis = D / len;
  let a0 = pc - axis * (0.5 * len);
  var keep = outsideCabin(a0, a0 + axis * len);
  let za = dot(a0 - view.camPos.xyz, view.camFwd.xyz);
  let zb = za + dot(axis, view.camFwd.xyz) * len;
  let zn = select(0.35, 0.75, ru.cabLo.w > 0.5);
  if (za < zn) { keep.x = max(keep.x, select(2.0, (zn - za) / (zb - za), zb > zn)); }
  else if (zb < zn) { keep.y = min(keep.y, (zn - za) / (zb - za)); }
  if (keep.y <= keep.x || dr.p.w <= 0.0 || underRoof(pc)) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  let pm = pc + axis * (len * ((keep.x + keep.y) * 0.5 - 0.5));
  let lk = len * (keep.y - keep.x);
  let side = normalize(cross(axis, toCam) + vec3f(1e-5, 0.0, 0.0));
  let px = dist * view.misc.y * 2.0 / view.size.y;
  let r = 0.5 * dr.p.w;
  let z = max(dot(pm - view.camPos.xyz, view.camFwd.xyz), zn);
  let coc = ${PUPIL} * abs(1.0 - z / max(ru.cam.w, 0.5));
  let rd = max(sqrt(r * r + 0.25 * coc * coc), px * 0.65);
  let wp = pm + axis * (c.y * (0.5 * lk + rd)) + side * (c.x * rd * 1.05);
  o.pos = view.viewProj * vec4f(wp, 1.0);
  o.wp = wp;
  let fade = smoothstep(0.55, 1.6, dist) * (1.0 - smoothstep(R * 0.72, R * 0.98, max(abs(rel.x), max(abs(rel.y), abs(rel.z))))) * select(1.0, 0.85, far);
  if (fade * r * r / (rd * rd) < 1e-4) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  o.col = dr.c.rgb;
  o.c = vec4f(pc, fade);
  o.mv = vec4f(D, r);
  o.rd = vec4f(rd, dropAxis(dr.p.w), keep.x - 0.5, keep.y - 0.5);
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
  let hit = sweptBody(view.camPos.xyz, ray, in.c.xyz, in.mv.xyz, in.rd.x, in.rd.y, in.rd.z, in.rd.w);
  if (hit.w <= 0.0) { discard; }
  let k = in.mv.w / in.rd.x;
  // Boost thin high-speed streak visibility slightly so falling rain reads cleanly at 250 km/h
  let a = sat(hit.w * k * k * in.c.w * 1.65);
  let L = mix(envL(vec3f(0.0, 1.0, 0.0)) * 0.85, waterLook(ray, hit.xyz), k * k) + in.col;
  o.color = vec4f(hdr3(L * (a * view.preExp.x)), a);
  o.vel = vec4f(0.0);
  o.mask = vec4f(sat(a * 2.0), 0.0, 0.0, 0.0);
  return o;
}`;

class Rain {
  constructor() {
    this.amount = 0;
    this.wind = [0.9, 0, 0.6];
    this.camVel = [0, 0, 0];
    this.cabin = new Float32Array(24);
    this.u = new Float32Array(48);
    this.frame = 0;
    this.reset = true;
    this.film = 0;
    this._nearCap = 12288;
    this._farCap = 12288;
    this._glassView = null;
  }

  setQuality(q) {
    const t = q === 'auto' || !q ? 'high' : q;
    const pair = TIER_DROPS[t] || TIER_DROPS.high;
    this._nearCap = pair[0];
    this._farCap = pair[1];
  }

  setCockpitGlass(view) {
    this._glassView = view || this._dummyGlassView;
  }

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
    this.drops = buffer('rain-drops', (NEAR + FAR) * 48, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this._dummyGlass = texture('rain-glass-dummy', 'rgba16float', 1, 1, { usage: GPUTextureUsage.TEXTURE_BINDING });
    this._dummyGlassView = this._dummyGlass.createView();
    this._glassView = this._dummyGlassView;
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

  _upload(r, dt) {
    const u = this.u, cv = this.camVel;
    const nearN = Math.ceil(this._nearCap * this.amount);
    const farN = Math.ceil(this._farCap * this.amount);
    u[0] = 4.1 * Math.pow(Math.max(RATE * this.amount, 0.1), -0.21); u[1] = this.film; u[2] = this.reset ? 1 : 0; u[3] = this.amount;
    u[4] = cv[0]; u[5] = cv[1]; u[6] = cv[2]; u[7] = this._focus(r);
    u.set(this.cabin, 8);
    u[32] = dt; u[33] = ++this.frame; u[34] = nearN; u[35] = farN;
    gpu.device.queue.writeBuffer(this.ubo, 0, u);
    return nearN + farN;
  }

  simulate(pass, r, dt) {
    if (!this.simGroup) return;
    const total = this._upload(r, dt);
    if (total <= 0) return;
    pass.setPipeline(this.simPipe); pass.setBindGroup(0, this.simGroup);
    pass.dispatchWorkgroups(Math.ceil(total / 64));
    this.reset = false;
    this.simulated = true;
  }

  draw(pass, r) {
    if (this.amount <= 0.01) { this.reset = true; return; }
    if (!this.simulated) return;
    const glass = this._glassView || this._dummyGlassView;
    const sky = r.atmo.cubeView;
    if (this.group0 !== r.textures.rainOccView || this.group1 !== sky || this.group2 !== glass || !this.group) {
      this.group = bindGroup(this.pipeline, 0, [r.main.ubo, this.ubo, { buffer: this.drops }, r.textures.rainOccView, sky, sampler('linear'), glass], 'rain');
      this.group0 = r.textures.rainOccView; this.group1 = sky; this.group2 = glass;
    }
    pass.setPipeline(this.pipeline); pass.setBindGroup(0, this.group);
    pass.draw(6, Math.ceil(this._nearCap * this.amount), 0, 0);
    pass.draw(6, Math.ceil(this._farCap * this.amount), 0, NEAR);
  }
}

export { Rain };
