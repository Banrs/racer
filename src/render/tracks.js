// Wheel tracks: what the tyres of the cars near the camera do to the ground, kept in two top-down maps around the
// camera that the ground shaders read (frame bindings 6 and 7, `wheelTracks()` and `waterShift()` in common.js).
//
// The game reports every wheel in contact with the ground (game.js -> wheel()) with its load, slip and size.
//
// MARKS (binding 6, rgba8). Each stretch a wheel covers on ground that takes a mark becomes a segment in a ring
// buffer. Every frame with one of them in the window the map is cleared and the whole ring redrawn with a `max` blend
// (so the window can follow the camera, and ageing needs no state on the GPU):
//   gravel   r = sinkage * (1 - q*q) across the mark, a = sinkage (of RUT_MAX). The depth is Bekker's pressure-
//            sinkage relation for a wheel of this width, diameter and load in loose gravel; a spinning or sliding
//            wheel digs further. Stays until the ring forgets it.
//   grass    g = pressed flat (stands up again within a minute or two), a = turf torn by a sliding wheel (stays).
//   asphalt  r = rubber laid by a tyre sliding on a dry road (stays).
//
// WATER (binding 7, r16float): a simulation, stepped every frame while the road is wet. The field is the depth of
// the water film relative to undisturbed (0), from -1 (pushed clear) upward (heaped). A tyre clears its footprint and
// heaps part of what it displaced along both sides (the rest leaves as spray); from then on the film levels under
// its own weight: flow between neighbouring cells goes with their difference in depth and with the depth available
// to flow (thin-film levelling), so a track closes from its edges inward, and falling rain fills what is missing.
import { gpu, texture, uniformBuffer, shader, renderPipeline, fullscreenPipeline, bindGroup } from '../gpu/device.js';

const RUT_MAX = 0.15;            // metres of sinkage a mark value of 1 stands for

const SIZE = 2048, SPAN = 192;          // texels and metres across the window (about 9 cm a texel)
const CAP = 16384;                      // marks remembered
const WCAP = 1024;                      // water segments one frame can lay
const MAX_WHEELS = 256, WF = 6;         // per wheel: segment start x, z, time last seen, kind, last x, z
const STEP = 0.3, STEP_RUBBER = 0.5, STEP_WATER = 0.25;        // a wheel lays a segment every so many metres

// Loose rounded gravel (a run-off bed), Bekker: p = (kc / b + kphi) * z^n
const SOIL_N = 1.1, SOIL_KC = 1.0e3, SOIL_KPHI = 9.0e5;
const WATER_D = 0.012;                  // m2/s: how fast a full-depth film levels (a tyre's track closes in seconds)
const RUBBER_WORK = 3000;               // J/m of sliding that leave a mark at 63 % of its full black (a locked slick: 9000)
const RAIN_FILL = 0.04;                 // of the film's depth a second that heavy rain adds (the flow does most of it)

const MARKS = /* wgsl */`
struct TU { win: vec4f, t: vec4f }      // win: xy = world xz of the window's corner, z = 1 / span; t: x = time (s)
@group(0) @binding(0) var<uniform> tu: TU;
struct VO {
  @builtin(position) pos: vec4f, @location(0) p: vec2f,
  @location(1) @interpolate(flat) seg: vec4f, @location(2) @interpolate(flat) prm: vec4f,
}
// seg: a.xz, b.xz; prm: x = half width (m), y = kind (1 gravel, 2 grass + 0.4 * torn, 3 rubber), z = time laid,
// w = strength
fn capsule(vi: u32, seg: vec4f, prm: vec4f, grow: f32, caps: f32) -> VO {
  var Q = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0), vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0));
  let a = seg.xy; let b = seg.zw; let hw = prm.x * grow;
  var dir = b - a; let len = length(dir);
  if (len > 1e-5) { dir = dir / len; } else { dir = vec2f(1.0, 0.0); }
  let nrm = vec2f(-dir.y, dir.x);
  let q = Q[vi];
  let p = a + dir * (q.x * (len + 2.0 * hw * caps) - hw * caps) + nrm * ((q.y * 2.0 - 1.0) * hw);
  let uv = (p - tu.win.xy) * tu.win.z;
  var o: VO;
  o.pos = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
  o.p = p; o.seg = seg; o.prm = prm;
  return o;
}
// distance from the segment in half widths: x = to the capsule, y = to the infinite line
fn across(in: VO) -> vec2f {
  let a = in.seg.xy; let ba = in.seg.zw - a; let pa = in.p - a;
  let l2 = max(dot(ba, ba), 1e-8); let h = dot(pa, ba) / l2;
  return vec2f(length(pa - ba * clamp(h, 0.0, 1.0)), length(pa - ba * h)) / in.prm.x;
}
@vertex fn vs(@builtin(vertex_index) vi: u32, @location(0) seg: vec4f, @location(1) prm: vec4f) -> VO { return capsule(vi, seg, prm, 1.0, 1.0); }
@fragment fn fs(in: VO) -> @location(0) vec4f {
  let d = across(in).x;
  if (d >= 1.0) { discard; }
  let s = in.prm.w; let par = 1.0 - d * d; let top = min(par * 3.0, 1.0);
  if (in.prm.y < 1.5) { return vec4f(s * par, 0.0, 0.0, s); }
  if (in.prm.y < 2.5) {
    let age = max(tu.t.x - in.prm.z, 0.0);
    return vec4f(0.0, s * top * (1.0 - smoothstep(50.0, 120.0, age)), 0.0, fract(in.prm.y) * 2.5 * top);
  }
  return vec4f(s * top, 0.0, 0.0, 0.0);
}

// ---- water: what a tyre does to the film (fs_cut is drawn with vs). prm: x = half width of the tyre, z = share
// pushed aside (not thrown up as spray), w = share of the film it clears
@fragment fn fs_cut(in: VO) -> @location(0) vec4f {            // blended with min: the footprint is cleared
  let d = across(in).x;
  if (d >= 1.0) { discard; }
  let d2 = d * d;
  return vec4f(-in.prm.w * (1.0 - d2 * d2), 0.0, 0.0, 1.0);
}
// (square ends: consecutive stretches of one wheel's path must not add twice where they meet)
@vertex fn vs_rim(@builtin(vertex_index) vi: u32, @location(0) seg: vec4f, @location(1) prm: vec4f) -> VO { return capsule(vi, seg, prm, 2.2, 0.0); }
@fragment fn fs_rim(in: VO) -> @location(0) vec4f {            // added: the water it pushed aside, as much as it cleared
  let q = across(in).y;
  if (q <= 1.0 || q >= 2.2) { discard; }
  let b = sin((q - 1.0) / 1.2 * 3.14159);
  return vec4f(in.prm.z * in.prm.w * 1.33 * b * b, 0.0, 0.0, 1.0);
}`;

const SIM = /* wgsl */`
struct SU { p: vec4f, q: vec4f }        // p: xy = texels the window moved, z = flow number (D dt / dx2), w = what
@group(0) @binding(0) var<uniform> su: SU;                      // stays of a disturbance; q: x = rain filling in
@group(0) @binding(1) var src: texture_2d<f32>;
fn at(c: vec2i) -> f32 {
  if (any(c < vec2i(0)) || any(c >= vec2i(${SIZE}))) { return 0.0; }
  return textureLoad(src, c, 0).r;
}
// flow from a neighbour: with the difference in depth, and with the square of the depth there is to flow
fn flow(u: f32, n: f32) -> f32 {
  let h = clamp(1.0 + 0.5 * (u + n), 0.25, 1.5);
  return su.p.z * h * h * (n - u);
}
@fragment fn fs_sim(in: FsOut) -> @location(0) vec4f {
  let c = vec2i(in.pos.xy) + vec2i(su.p.xy);
  let u = at(c);
  var n = u + flow(u, at(c + vec2i(1, 0))) + flow(u, at(c - vec2i(1, 0))) + flow(u, at(c + vec2i(0, 1))) + flow(u, at(c - vec2i(0, 1)));
  n = min(n + su.q.x, max(n, 0.0));                               // rain fills a cleared strip, no further than level
  return vec4f(clamp(n * su.p.w, -1.0, 1.5), 0.0, 0.0, 1.0);
}`;

class WheelTracks {
  constructor() {
    const d = gpu.device;
    this.tex = texture('wheel-tracks', 'rgba8unorm', SIZE, SIZE);
    this.view = this.tex.createView();
    this.data = new Float32Array(CAP * 8);
    this.buf = d.createBuffer({ label: 'wheel-tracks', size: CAP * 32, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.head = 0; this.count = 0; this.lo = -1; this.hi = -1;   // lo..hi: slots written since the last upload
    this.last = new Float32Array(MAX_WHEELS * WF);
    this.ubo = uniformBuffer('wheel-tracks-u', 32);
    this.u = new Float32Array(8);
    this.origin = [0, 0]; this.time = 0; this.cleared = false;
    this.near = false;                   // a mark lies in the window
    this._info = [0, 0, 1 / SPAN, 0];
    // water: lazily allocated on first wet frame (16 MB saved in dry races); 1x1 dummy keeps frame bind group valid
    this.water = null; this.scratch = null;
    this._dummyWater = texture('wheel-water-none', 'r16float', 1, 1, { usage: GPUTextureUsage.TEXTURE_BINDING });
    this.waterView = this._dummyWater.createView();
    this.scratchView = null;
    this.wdata = new Float32Array(WCAP * 8); this.wcount = 0;
    this.wbuf = d.createBuffer({ label: 'wheel-water', size: WCAP * 32, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.simU = uniformBuffer('wheel-water-u', 32);
    this.su = new Float32Array(8);
    this.wet = 0; this.rain = 0; this.dt = 0;
    this.waterOn = false;                // the field holds a simulation (the road is wet)
    this.waterOrigin = [0, 0]; this.waterFresh = true;
    this.simG = null;
  }

  async init() {
    const d = gpu.device;
    const module = shader('wheel-tracks', MARKS);
    const layout = [{ arrayStride: 32, stepMode: 'instance', attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x4' }, { shaderLocation: 1, offset: 16, format: 'float32x4' }] }];
    const bgl = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: {} }] });
    const pl = d.createPipelineLayout({ bindGroupLayouts: [bgl] });
    const pipe = (label, vs, fs, format, op) => renderPipeline({
      label, layout: pl, vertex: { module, entryPoint: vs, buffers: layout },
      fragment: { module, entryPoint: fs, targets: [{ format, blend: { color: { operation: op, srcFactor: 'one', dstFactor: 'one' }, alpha: { operation: op, srcFactor: 'one', dstFactor: 'one' } } }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    [this.pipeline, this.pipeCut, this.pipeRim, this.pipeSim] = await Promise.all([
      pipe('wheel-tracks', 'vs', 'fs', 'rgba8unorm', 'max'),
      pipe('wheel-water-cut', 'vs', 'fs_cut', 'r16float', 'min'),
      pipe('wheel-water-rim', 'vs_rim', 'fs_rim', 'r16float', 'add'),
      fullscreenPipeline('wheel-water-sim', SIM, [{ format: 'r16float' }], 'fs_sim'),
    ]);
    this.group = d.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: { buffer: this.ubo } }] });
  }

  // Lazily allocate the 2 x 2048^2 r16float water targets when the road first gets wet; returns true if waterView changed.
  ensureWater() {
    if (this.water) return false;
    const U = GPUTextureUsage;
    this.water = texture('wheel-water', 'r16float', SIZE, SIZE, { usage: U.TEXTURE_BINDING | U.RENDER_ATTACHMENT | U.COPY_SRC | U.COPY_DST });
    this.waterView = this.water.createView();
    this.scratch = texture('wheel-water-b', 'r16float', SIZE, SIZE);
    this.scratchView = this.scratch.createView();
    this.simG = bindGroup(this.pipeSim, 0, [this.simU, this.waterView]);
    return true;
  }

  // forget everything (a new world)
  reset() { this.head = 0; this.count = 0; this.near = false; this.lo = this.hi = -1; this.last.fill(0); this.wcount = 0; this.waterFresh = true; }

  // One wheel in contact with the ground this frame. id: stable per wheel; w: the wheel (cx, cz: contact point,
  // surface: SURF of the track, load: N, slip: 1 = at the tyre's peak, front); radius: of the wheel (m); wet: water
  // on the track 0..1.
  wheel(id, w, radius, wet) {
    if (id >= MAX_WHEELS) return;
    const x = w.cx, z = w.cz, sf = w.surface, load = Math.max(w.load || 0, 0), slip = w.slip || 0;
    const L = this.last, o = id * WF, t = this.time;
    const gone = t - L[o + 2];
    const speed = gone > 1e-4 && gone < 0.12 ? Math.hypot(x - L[o + 4], z - L[o + 5]) / gone : 0;
    // Rubber goes down where a tyre slides on a dry road, as much as the work it does on each metre of it: its force
    // times the metres it slides for one it travels (1 locked, a tenth or two scrubbing through a corner, several
    // spinning off the line, however slowly the car itself moves)
    const slid = sf !== 2 && sf !== 3 && wet < 0.3 ? Math.hypot(w.slipRatio || 0, Math.tan(w.slipAngle || 0)) * Math.hypot(w.Fa || 0, w.Fs || 0) : 0;
    const rubber = Math.min(1, Math.max(slip - 1.25, 0) * 2) * (1 - Math.exp(-slid / RUBBER_WORK));
    const kind = sf === 3 ? 1 : sf === 2 ? 2 : wet >= 0.3 ? 4 : rubber > 0.05 ? 3 : 0;
    const joined = L[o + 3] === kind && gone < 0.12;
    L[o + 2] = t; L[o + 4] = x; L[o + 5] = z;
    if (!joined || !kind) { L[o] = x; L[o + 1] = z; L[o + 3] = kind; return; }
    const dx = x - L[o], dz = z - L[o + 1], d2 = dx * dx + dz * dz;
    const step = kind === 4 ? STEP_WATER : kind === 3 ? STEP_RUBBER : STEP;
    if (d2 < step * step) return;
    const ax = L[o], az = L[o + 1];
    L[o] = x; L[o + 1] = z;
    if (d2 > 36) return;                                          // the car was moved, not driven
    const width = radius * (w.front ? 0.86 : 1.0);                // section width of the tyre: narrower at the front
    if (kind === 4) {
      if (this.wcount >= WCAP) return;
      const D = this.wdata, k = this.wcount++ * 8;
      D[k] = ax; D[k + 1] = az; D[k + 2] = x; D[k + 3] = z;
      D[k + 4] = width * 0.5;
      D[k + 6] = 1 - 0.65 * Math.min(1, speed / 50);              // the faster, the more of the water leaves as spray
      D[k + 7] = 0.92 * Math.min(1, load / 800) * Math.min(1, (wet - 0.3) * 2.5 + 0.5);
      return;
    }
    let half = width * 0.5, kd = kind, s = 1;
    if (kind === 1) {
      // Bekker: sinkage of a rigid wheel of width b and diameter D under load W in a soil of modulus k, exponent n
      const k = SOIL_KC / width + SOIL_KPHI;
      let sink = Math.pow(3 * load / ((3 - SOIL_N) * width * k * Math.sqrt(2 * radius)), 2 / (2 * SOIL_N + 1));
      sink *= 1 + 0.5 * Math.min(1, Math.max(slip - 1, 0));       // slip sinkage: a spinning wheel digs itself in
      s = Math.min(1, sink / RUT_MAX);
      if (s < 0.03) return;
      // the mark is the tyre's width, the bed's slope down to the rut's floor, and the heap beside it (see rutH)
      half = (width * 0.5 + 1.4 * s * RUT_MAX) / 0.6;
    } else if (kind === 2) {
      s = Math.min(1, load / 1200);
      if (s < 0.05) return;
      kd = 2 + 0.4 * Math.min(1, Math.max(slip - 1.1, 0) * 0.9) * Math.min(1, load / 1500);
    } else { s = rubber; half *= 0.9; }
    const k = this.head * 8, D = this.data;
    D[k] = ax; D[k + 1] = az; D[k + 2] = x; D[k + 3] = z;
    D[k + 4] = half; D[k + 5] = kd; D[k + 6] = t; D[k + 7] = s;
    if (this.lo < 0) this.lo = this.hi = this.head;
    else if (this.head === this.hi + 1) this.hi = this.head;
    else { this.lo = 0; this.hi = CAP - 1; }                      // the ring wrapped within one frame's writes
    this.head = (this.head + 1) % CAP;
    if (this.count < CAP) this.count++;
  }

  // camPos: the main camera; time: the renderer's clock (the one wheel() stamps segments with); wet: water on the
  // track 0..1; rain: falling now 0..1
  update(camPos, time, wet = 0, rain = 0) {
    if (time < this.time - 0.5) this.reset();          // the clock started again (a new session): old marks would never age
    this.dt = Math.min(Math.max(time - this.time, 0), 1 / 30);
    this.time = time; this.wet = wet; this.rain = rain;
    const texel = SPAN / SIZE, q = gpu.device.queue;
    this.origin[0] = Math.floor((camPos[0] - SPAN / 2) / texel) * texel;
    this.origin[1] = Math.floor((camPos[2] - SPAN / 2) / texel) * texel;
    if (this.lo >= 0) q.writeBuffer(this.buf, this.lo * 32, this.data, this.lo * 8, (this.hi - this.lo + 1) * 8);
    this.lo = this.hi = -1;
    // (a mark is up to 6 m long, and its start is what is looked at)
    const D = this.data, x0 = this.origin[0] - 8, z0 = this.origin[1] - 8, x1 = x0 + SPAN + 16, z1 = z0 + SPAN + 16;
    this.near = false;
    for (let k = 0, e = this.count * 8; k < e; k += 8) if (D[k] > x0 && D[k] < x1 && D[k + 1] > z0 && D[k + 1] < z1) { this.near = true; break; }
    const u = this.u;
    u[0] = this.origin[0]; u[1] = this.origin[1]; u[2] = 1 / SPAN; u[4] = time;
    q.writeBuffer(this.ubo, 0, u);
  }
  // what the ground shaders need: [corner x, corner z, 1 / span, 1 when the marks map holds anything + 2 when the
  // water field does]
  get info() {
    const out = this._info;
    out[0] = this.origin[0]; out[1] = this.origin[1]; out[3] = (this.near ? 1 : 0) + (this.wet > 0.02 && this.water ? 2 : 0);
    return out;
  }

  encode(enc) {
    if (this.near || !this.cleared) {
      const pass = enc.beginRenderPass({ label: 'wheel-tracks', colorAttachments: [{ view: this.view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }] });
      if (this.near) { pass.setPipeline(this.pipeline); pass.setBindGroup(0, this.group); pass.setVertexBuffer(0, this.buf); pass.draw(6, this.count); }
      pass.end();
      this.cleared = !this.near;
    }
    this._water(enc);
  }

  _water(enc) {
    const wet = this.wet > 0.02, q = gpu.device.queue;
    if (!wet) {
      this.wcount = 0;
      if (this.waterOn && this.water) {                           // the road dried: nothing left to level
        enc.beginRenderPass({ colorAttachments: [{ view: this.waterView, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }] }).end();
        this.waterOn = false;
      }
      this.waterFresh = true;
      return;
    }
    this.ensureWater();
    const texel = SPAN / SIZE, su = this.su, dt = this.dt;
    // from the field as the last frame left it, moved by as many texels as the window has
    su[0] = this.waterFresh ? 0 : Math.round((this.origin[0] - this.waterOrigin[0]) / texel);
    su[1] = this.waterFresh ? 0 : Math.round((this.origin[1] - this.waterOrigin[1]) / texel);
    su[2] = Math.min(WATER_D * dt / (texel * texel), 0.1);        // (four neighbours at up to 2.25 times this: below 1)
    su[3] = this.waterFresh ? 0 : Math.exp(-dt / 20);
    su[4] = this.rain * dt * RAIN_FILL;
    q.writeBuffer(this.simU, 0, su);
    this.waterOrigin[0] = this.origin[0]; this.waterOrigin[1] = this.origin[1];
    this.waterFresh = false; this.waterOn = true;
    const pass = enc.beginRenderPass({ label: 'wheel-water', colorAttachments: [{ view: this.scratchView, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }] });
    pass.setPipeline(this.pipeSim); pass.setBindGroup(0, this.simG); pass.draw(3);
    if (this.wcount) {
      // this frame's tyres: what they pushed aside first, then the strip they cleared
      q.writeBuffer(this.wbuf, 0, this.wdata, 0, this.wcount * 8);
      pass.setBindGroup(0, this.group); pass.setVertexBuffer(0, this.wbuf);
      pass.setPipeline(this.pipeRim); pass.draw(6, this.wcount);
      pass.setPipeline(this.pipeCut); pass.draw(6, this.wcount);
      this.wcount = 0;
    }
    pass.end();
    // (copied back, not swapped: the frame bind groups hold the one texture)
    enc.copyTextureToTexture({ texture: this.scratch }, { texture: this.water }, [SIZE, SIZE]);
  }
}

export { RUT_MAX, WheelTracks };
