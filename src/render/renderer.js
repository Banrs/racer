// Frame orchestration: owns render targets, per-view uniforms and the pass sequence.
import { gpu, texture, uniformBuffer } from '../gpu/device.js';
import { m4, v3, frustumPlanes, clamp, saturate, DEG } from '../core/math.js';
import { GBUFFER_FORMATS, DEPTH_FORMAT, HDR_FORMAT, VIEW_FLOATS, V, frameBindGroup, halton } from './common.js';
import { Atmosphere } from './atmosphere.js';
import { Shadows, CASCADES } from './shadows.js';
import { createLighting, MAX_CAR_OCC } from './lighting.js';
import { Post } from './post.js';
import { FarField } from './farfield.js';
import { Lights } from './lights.js';
import { SSAO } from './ssao.js';
import { Clouds } from './clouds.js';
import { Volumetrics } from './volumetrics.js';
import { SSR } from './ssr.js';
import { GI } from './gi.js';
import { SkyVis } from './skyvis.js';
import { WheelTracks } from './tracks.js';
import { TERRAIN } from '../world/terraingen.js';

// Per-view state: matrices, frustum planes and the uniform buffer scene shaders read.
class View {
  constructor(label) {
    this.label = label;
    this.data = new Float32Array(VIEW_FLOATS);
    this.ubo = uniformBuffer('view-' + label, VIEW_FLOATS * 4);
    this.view = m4.create(); this.proj = m4.create(); this.projNJ = m4.create();
    this.viewProj = m4.create(); this.viewProjNJ = m4.create(); this.prevViewProjNJ = m4.create();
    this.world = m4.create();
    this.planes = new Float32Array(24); this.planeCount = 5;
    this.pos = v3.create(); this.width = 1; this.height = 1; this.near = 0.1;
    this.jitter = [0, 0]; this.prevJitter = [0, 0];
    this.first = true;
    this.group = null;
  }
  // world: camera-to-world matrix; proj without jitter; jitter in NDC units (the image shifts by +jitter)
  set(world, proj, jx, jy, width, height, near) {
    m4.copy(this.prevViewProjNJ, this.viewProjNJ);
    this.prevJitter[0] = this.jitter[0]; this.prevJitter[1] = this.jitter[1];
    m4.copy(this.world, world);
    m4.invertRigid(this.view, world);
    m4.copy(this.projNJ, proj);
    m4.copy(this.proj, proj);
    // clip.xy += jitter * clip.w; for perspective w = -z_view, so the offset lives in column 2
    if (proj[11] !== 0) { this.proj[8] -= jx; this.proj[9] -= jy; } else { this.proj[12] += jx; this.proj[13] += jy; }
    m4.multiply(this.viewProj, this.proj, this.view);
    m4.multiply(this.viewProjNJ, this.projNJ, this.view);
    if (this.first) { m4.copy(this.prevViewProjNJ, this.viewProjNJ); this.first = false; }
    frustumPlanes(this.planes, this.viewProjNJ);
    this.planeCount = proj[11] !== 0 ? 5 : 4;
    this.pos[0] = world[12]; this.pos[1] = world[13]; this.pos[2] = world[14];
    this.jitter[0] = jx; this.jitter[1] = jy;
    this.width = width; this.height = height; this.near = near;
    const d = this.data;
    d.set(this.viewProj, V.viewProj); d.set(this.viewProjNJ, V.viewProjNJ); d.set(this.prevViewProjNJ, V.prevViewProjNJ);
    d[V.camPos] = world[12]; d[V.camPos + 1] = world[13]; d[V.camPos + 2] = world[14];
    d[V.camRight] = world[0]; d[V.camRight + 1] = world[1]; d[V.camRight + 2] = world[2]; d[V.camRight + 3] = near;
    d[V.camUp] = world[4]; d[V.camUp + 1] = world[5]; d[V.camUp + 2] = world[6];
    d[V.camFwd] = -world[8]; d[V.camFwd + 1] = -world[9]; d[V.camFwd + 2] = -world[10];
    d[V.size] = width; d[V.size + 1] = height; d[V.size + 2] = 1 / width; d[V.size + 3] = 1 / height;
    d[V.jitter] = jx; d[V.jitter + 1] = jy; d[V.jitter + 2] = this.prevJitter[0]; d[V.jitter + 3] = this.prevJitter[1];
    d[V.misc] = 1 / proj[0]; d[V.misc + 1] = 1 / proj[5];
  }
  upload() { gpu.device.queue.writeBuffer(this.ubo, 0, this.data); }
}

// Developer GPU profiler: wraps a command encoder so every pass records begin/end timestamps.
// results: { total, passes: [[label, ms], ...] } of the last resolved frame.
const PROF_MAX = 512;
class GpuProfiler {
  constructor() {
    const d = gpu.device;
    this.qs = d.createQuerySet({ type: 'timestamp', count: PROF_MAX * 2 });
    this.resolve = d.createBuffer({ size: PROF_MAX * 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    this.read = d.createBuffer({ size: PROF_MAX * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.busy = false; this.results = null; this.labels = [];
  }
  wrap(enc) {
    if (this.busy) return enc;
    const labels = this.labels = [], qs = this.qs;
    const tw = (desc) => {
      if (labels.length >= PROF_MAX) return desc;
      const i = labels.length; labels.push(desc.label || '?');
      return { ...desc, timestampWrites: { querySet: qs, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 } };
    };
    const self = this;
    const stats = this.stats = {};
    const countPass = (p, label) => {
      const s = stats[label] || (stats[label] = { draws: 0, tris: 0 });
      return new Proxy(p, {
        get(t, k) {
          if (k === 'draw') return (vc, ic = 1, ...r) => { s.draws++; s.tris += Math.floor(vc / 3) * ic; t.draw(vc, ic, ...r); };
          if (k === 'drawIndexed') return (xc, ic = 1, ...r) => { s.draws++; s.tris += Math.floor(xc / 3) * ic; t.drawIndexed(xc, ic, ...r); };
          const v = t[k];
          return typeof v === 'function' ? v.bind(t) : v;
        },
      });
    };
    return new Proxy(enc, {
      get(t, k) {
        if (k === 'beginRenderPass') return (desc) => (self.light ? t.beginRenderPass(tw(desc)) : countPass(t.beginRenderPass(tw(desc)), desc.label || '?'));
        if (k === 'beginComputePass') return (desc = {}) => t.beginComputePass(tw(desc));
        if (k === 'finish') return (desc) => {
          const n = labels.length * 2;
          if (n) { t.resolveQuerySet(qs, 0, n, self.resolve, 0); t.copyBufferToBuffer(self.resolve, 0, self.read, 0, n * 8); self.pending = labels.slice(); }
          return t.finish(desc);
        };
        const v = t[k];
        return typeof v === 'function' ? v.bind(t) : v;
      },
    });
  }
  collect() {
    if (this.busy || !this.pending) return;
    const labels = this.pending; this.pending = null; this.busy = true;
    this.read.mapAsync(GPUMapMode.READ).then(() => {
      const t = new BigUint64Array(this.read.getMappedRange().slice(0, labels.length * 16));
      const passes = []; let total = 0;
      for (let i = 0; i < labels.length; i++) { const ms = Number(t[i * 2 + 1] - t[i * 2]) / 1e6; if (ms >= 0 && ms < 1000) { passes.push([labels[i], ms]); total += ms; } }
      this.read.unmap(); this.results = { total, passes, span: Number(t[labels.length * 2 - 1] - t[0]) / 1e6 }; this.busy = false;
    }).catch(() => { this.busy = false; });
  }
}

class Renderer {
  constructor() {
    this.main = new View('main');
    this.outW = 0; this.outH = 0; this.width = 0; this.height = 0;
    this.renderScale = 1;
    this.frame = 0; this.time = 0;
    this.targets = null;
    this.drawables = [];
    this.debugMode = 0;
    this.wetness = 0;           // water on the track: 0 dry, about 0.55 damp with a dry line, 0.85 wet through
    this.rain = 0;              // rain falling now, 0..1 (drops ring the standing water; the streaks are drawn by rain.js)
    this.exposure = 1 / 9000;
    this.exposureBias = 1.0;
    this.sunDir = v3.normalize(v3.create(), [-0.83, 0.2, -0.5]);
    this.fog = [0.000035, 420, 0, 0];
    this.wind = [0.82, 0.57, 1.0, 0];
    this.fovY = 55 * DEG;
    this.near = 0.12;
    this.taa = true;
    this.resetHistory = true;
    this.lodBias = 1; this.lodScale = 1;
    this.shutter = 0.5; this.sharpen = 0.12; this.bloomMix = 0.045;
    this._proj = m4.create();
  }

  // textures: baked noise + material arrays; terrain: the result of generateTerrain(), or null to install a world
  // later with setTerrain() (before the first frame)
  async init(textures, terrain) {
    this.textures = textures; this.terrain = null;
    this.farfield = null;
    this.lights = new Lights();
    this.lightsVersion = -1;
    this.camLit = 1;
    this.ssao = new SSAO();
    this.ssr = new SSR();
    this.gi = new GI();
    this.skyvis = new SkyVis();
    this.carUbo = uniformBuffer('car-occluders', (4 + MAX_CAR_OCC * 16) * 4);
    this.carData = new Float32Array(4 + MAX_CAR_OCC * 16);
    // wheel tracks: the map every ground shader reads through the frame bind group
    this.tracks = new WheelTracks();
    textures.tracksView = this.tracks.view; textures.waterView = this.tracks.waterView;
    this.main.group = frameBindGroup(this.main.ubo, textures);
    this.atmo = new Atmosphere();
    this.shadows = new Shadows(View, 2048);
    for (const sv of this.shadows.views) sv.group = frameBindGroup(sv.ubo, textures);
    this.post = new Post();
    // volumetric clouds (+ panorama for the probe) and froxel light. Every pipeline compiles at once (the browser
    // compiles them side by side); the clouds bind to the atmosphere's textures once it is ready.
    this.clouds = new Clouds();
    this.vol = new Volumetrics();
    const atmoP = this.atmo.init();
    const [, lighting] = await Promise.all([atmoP, createLighting(), this.tracks.init(), this.post.init(), this.ssao.init(), this.ssr.init(), this.gi.init(), this.skyvis.init(),
      this.clouds.init(this.atmo, textures.noise, atmoP), this.vol.init()]);
    this.lighting = lighting;
    this.atmo.setCloudDome(this.clouds.domeView);
    this.atmo.onSky = (enc) => this.clouds.encodeDome(enc);
    if (terrain) await this.setTerrain(terrain);
  }

  // 'low' | 'medium' | 'high' | 'ultra' | 'auto' (= high): ray-marched clouds and volumetric light
  setVolumetricQuality(q) {
    this.clouds.setMode(q);
    this.vol.setQuality(q);
  }

  // 'low' | 'medium' | 'high' | 'ultra' | 'auto' (= high): the light-transport features of this renderer
  setLightQuality(q) {
    const t = this.lightTier = q === 'auto' || !q ? 'high' : q;
    // reflections: the roughest surface traced and the trace length
    this.ssr.enabled = t !== 'low';
    this.ssr.maxRough = { medium: 0.4, high: 0.62, ultra: 0.75 }[t] || 0.6;
    // rays the screen cannot answer are traced through the world on High and Ultra (Medium: screen space only)
    this.ssr.world = t === 'high' || t === 'ultra';
    // Ultra traces a ray for every pixel, the other tiers one per 2 x 2 (a new size means new bindings)
    if (this.ssr.setDivisor(t === 'ultra' ? 1 : 2) && this.targets) this._bindLighting();
    this.ssr.iterations = { medium: 36, high: 56, ultra: 80 }[t] || 56;
    // sun shadows: cascade resolution, and how far the last cascade reaches (large structures keep their shadows
    // out to 750 m on High and Ultra); a new resolution makes everything that sampled the cascades rebind
    const res = { low: 1024, medium: 2048, high: 2048, ultra: 4096 }[t] || 2048;
    // (the third cascade is the last that can hold something a metre high: it reaches 220 m, where a barrier's
    // shadow is a pixel or two)
    this.shadows.splits = t === 'low' || t === 'medium' ? [0.1, 13, 46, 180, 520] : [0.1, 14, 52, 220, 750];
    this.shadows.casterDistance = t === 'low' || t === 'medium' ? 700 : 950;
    if (this.shadows.setResolution(res)) {
      this.lights.version++;
      if (this.terrain) this.gi.setWorld(this.shadows, this.atmo.irrSkyView, this.terrain, this.gi._world.nearInfo);
    }
    // ground bounce: rays per pixel (Low: an analytic stand-in in the lighting pass)
    this.gi.enabled = t !== 'low';
    this.gi.rays = { medium: 1, high: 2, ultra: 8 }[t] || 2;
    // ambient occlusion: horizon slices x steps per pixel (the denoiser accumulates them over frames)
    [this.ssao.slices, this.ssao.steps] = { low: [2, 3], medium: [2, 4], high: [3, 5], ultra: [5, 7] }[t] || [3, 5];
    // sky occlusion traced through the venue (roofs, garages, walls): rays per pixel; Low and Medium go without
    const sky = t === 'high' || t === 'ultra';
    this.skyvis.rays = t === 'ultra' ? 4 : 1; this.skyvis.maxDist = t === 'ultra' ? 70 : 45;
    if (sky !== this.skyvis.enabled) { this.skyvis.enabled = sky; if (sky) this.skyvis.fresh = true; if (this.targets) this._bindLighting(); }
  }

  add(drawable) { this.drawables.push(drawable); }
  remove(drawable) { const i = this.drawables.indexOf(drawable); if (i >= 0) this.drawables.splice(i, 1); }

  // A new world: far-field services for its terrain, an empty light grid sized for it (add its lights, then
  // lights.build()), and fresh lighting bindings. The caller releases the old terrain's textures.
  async setTerrain(terrain) {
    this.terrain = terrain;
    this.rt = null; this.signTex = null;          // the old world's ray-tracing scene goes with it (setScene brings the new one)
    this.tracks.reset();
    this.shadows._last = []; this.shadows.refresh.fill(true);
    if (this.farfield) this.farfield.destroy();
    this.farfield = new FarField(terrain);
    await this.farfield.init();
    this.atmo.setFarfield(this.farfield, terrain);
    this.gi.setWorld(this.shadows, this.atmo.irrSkyView, terrain, [TERRAIN.nearOrigin[0], TERRAIN.nearOrigin[1], TERRAIN.nearSize, TERRAIN.nearRes]);
    this.lights.reset();
    if (this.targets) this._bindLighting();
    this.resetHistory = true;
  }

  // outW/outH: canvas backing size. The scene renders at renderScale of that and is upsampled in the final pass.
  resize(outW, outH) {
    outW = Math.max(8, outW | 0); outH = Math.max(8, outH | 0);
    const w = Math.max(8, Math.round(outW * this.renderScale)), h = Math.max(8, Math.round(outH * this.renderScale));
    if (w === this.width && h === this.height && outW === this.outW && outH === this.outH) return;
    this.outW = outW; this.outH = outH;
    this.width = w; this.height = h;
    if (this.targets) for (const t of Object.values(this.targets)) t.destroy();
    const g = GBUFFER_FORMATS.map((f, i) => texture('g' + i, f, w, h));
    this.targets = { g0: g[0], g1: g[1], g2: g[2], g3: g[3], depth: texture('depth', DEPTH_FORMAT, w, h), hdr: texture('hdr', HDR_FORMAT, w, h), lit: texture('lit', HDR_FORMAT, w, h) };
    const T = this.targets;
    this.gViews = [T.g0, T.g1, T.g2, T.g3].map((t) => t.createView());
    this.depthView = T.depth.createView();
    this.hdrView = T.hdr.createView();
    this.litView = T.lit.createView();
    this.ssao.resize(w, h, this.main.ubo, this.depthView, this.gViews[1], this.gViews[3]);
    this.skyvis.resize(w, h, this.main.ubo, this.depthView, this.gViews[1], this.gViews[3], this.ssao.tex);
    this.clouds.resize(w, h, this.main.ubo);
    this.post.resize(outW, outH, this.main.ubo, this.hdrView, this.gViews[3], this.depthView);
    this.ssr.resize(w, h, this.main.ubo, this.depthView, this.gViews[1], this.gViews[2], this.gViews[3], this.post.histViews, this.post.velHistViews);
    this.gi.resize(w, h, this.main.ubo, this.depthView, this.gViews[1], this.gViews[3], this.post.histViews, this.post.velHistViews);
    this._bindLighting();
    this.main.first = true;
    this.resetHistory = true;
  }

  // The built scene of the current world for ray-traced reflections: rt (RtScene, built) and the signage atlas.
  setScene(rt, signTex) {
    this.rt = rt; this.signTex = signTex;
    if (this.targets) this._bindLighting();
  }
  _cars() { return this.carSource || (this.carSource = this.drawables.find((d) => d.body && d.model && d.model.dims)); }

  _bindLighting() {
    this.skyvis.setScene(this.rt);
    this.lightGroup = this.lighting.bind({
      viewUbo: this.main.ubo, g0: this.gViews[0], g1: this.gViews[1], g2: this.gViews[2], depth: this.depthView, lit: this.litView,
      shadows: this.shadows, atmosphere: this.atmo, farfield: this.farfield, lights: this.lights, terrain: this.terrain, noise: this.textures.noise, ao: this.skyvis.active ? this.skyvis.view : this.ssao.view,
      clouds: this.clouds, vol: this.vol, ssr: this.ssr.view, carUbo: this.carUbo, gi: this.gi.view,
    });
    this.vol.bind({ viewUbo: this.main.ubo, shadows: this.shadows, farfield: this.farfield, lights: this.lights, clouds: this.clouds, atmosphere: this.atmo });
    this.ssr.bindWorld({
      rt: this.rt, cars: this._cars(), terrain: this.terrain, farfield: this.farfield, shadows: this.shadows, atmosphere: this.atmo,
      clouds: this.clouds, lights: this.lights, signTex: this.signTex,
    });
    this.lightsVersion = this.lights.version;
    this.volVersion = this.vol.version;
    this.cloudsVersion = this.clouds.version;
  }

  // Shadow views are orthographic boxes open toward the sun. Two extra planes keep only casters that can reach the
  // cascade's receivers: nothing behind the receiver sphere (seen from the sun), nothing farther up-sun than a
  // caster standing 90 m above the receivers could throw a shadow onto it.
  _shadowCasterPlanes() {
    const S = this.sunDir, sd = this.shadows.data, n = CASCADES * 16, sinE = Math.max(S[1], 0.02);
    for (let i = 0; i < CASCADES; i++) {
      const sv = this.shadows.views[i], pl = sv.planes;
      const cx = sd[n + i * 4], cy = sd[n + i * 4 + 1], cz = sd[n + i * 4 + 2], r = sd[n + i * 4 + 3];
      const c = cx * S[0] + cy * S[1] + cz * S[2];
      const reach = Math.min(this.shadows.casterDistance, r + 90 / sinE);
      pl[16] = S[0]; pl[17] = S[1]; pl[18] = S[2]; pl[19] = r - c;          // dot(p, S) >= c - r
      pl[20] = -S[0]; pl[21] = -S[1]; pl[22] = -S[2]; pl[23] = c + reach;   // dot(p, S) <= c + reach
      sv.planeCount = 6;
      sv.sphere = [cx, cy, cz, r];
    }
  }

  // Cars near the camera as analytic occluders for the lighting pass (the car renderer's instance data: 3x4 world
  // rows per car, model frame +X right, +Y up, -Z forward, origin on the ground at mid-wheelbase).
  _carOccluders() {
    const C = this._cars();
    const out = this.carData;
    let n = 0;
    if (C && this.carOcc !== false) {
      const P = this.main.pos, b = C.body, IF = b.length / C.count;
      for (let i = 0; i < C.visible && n < MAX_CAR_OCC; i++) {
        const o = i * IF, x = b[o + 3], y = b[o + 7], z = b[o + 11];
        if ((x - P[0]) ** 2 + (y - P[1]) ** 2 + (z - P[2]) ** 2 > 420 * 420) continue;      // (far enough for the cars' sun shadows down a straight)
        const D = C.models[C.modelIndex[i]].dims;
        const k = 4 + n * 16;
        out[k] = x; out[k + 1] = y; out[k + 2] = z; out[k + 3] = D.width / 2;
        out[k + 4] = b[o]; out[k + 5] = b[o + 4]; out[k + 6] = b[o + 8]; out[k + 7] = D.height;
        out[k + 8] = b[o + 1]; out[k + 9] = b[o + 5]; out[k + 10] = b[o + 9]; out[k + 11] = D.length / 2;
        out[k + 12] = b[o + 2]; out[k + 13] = b[o + 6]; out[k + 14] = b[o + 10]; out[k + 15] = 0;
        n++;
      }
      const D = C.model.dims;
      out[1] = D.width / 2; out[2] = D.height; out[3] = D.length / 2;
    }
    out[0] = n;
    gpu.device.queue.writeBuffer(this.carUbo, 0, out, 0, 4 + Math.max(n, 1) * 16);
  }

  // camWorld: camera-to-world matrix. Renders one frame to the canvas.
  render(camWorld, dt) {
    const d = gpu.device, view = this.main;
    this.frame++; this.time += dt;
    m4.perspective(this._proj, this.fovY, this.width / this.height, this.near);
    let jx = 0, jy = 0;
    if (this.taa) {
      // more jitter phases as the render scale drops, so every display pixel is visited by samples (TAAU)
      const s = Math.min(this.width / this.outW, 1), phases = Math.min(64, Math.max(16, Math.ceil(8 / (s * s))));
      const i = (this.frame % phases) + 1;
      jx = (halton(i, 2) - 0.5) * 2 / this.width; jy = (halton(i, 3) - 0.5) * 2 / this.height;
    }
    // camera cut (teleport, camera change, new subject): no reprojection across it, no blur streaks from it
    const W = view.world, mv = Math.hypot(camWorld[12] - W[12], camWorld[13] - W[13], camWorld[14] - W[14]);
    const turn = camWorld[8] * W[8] + camWorld[9] * W[9] + camWorld[10] * W[10];
    if (!view.first && (mv > Math.max(12, 160 * dt) || turn < 0.82)) { view.first = true; this.resetHistory = true; }
    view.set(camWorld, this._proj, jx, jy, this.width, this.height, this.near);
    // level-of-detail scale: how large a metre looks on screen relative to 1080 lines at a 55 degree field of view
    this.lodScale = clamp((this.height / 1080) * Math.tan(27.5 * DEG) / Math.tan(this.fovY / 2) * this.lodBias, 0.45, 3);
    const vd = view.data;
    vd[V.camPos + 3] = this.time; vd[V.camUp + 3] = this.frame; vd[V.camFwd + 3] = Math.max(dt, 1e-4);
    // the previous frame's motion vectors (velocity history) were measured over its own dt: frame times vary, and the
    // temporal passes compare them with this frame's after rescaling (or a whole wet road reads as disoccluded)
    vd[V.prevDt] = this._prevDt || Math.max(dt, 1e-4); this._prevDt = Math.max(dt, 1e-4);

    let enc = d.createCommandEncoder();
    if (this.profile && gpu.features.has('timestamp-query')) {
      const p = this.profiler || (this.profiler = new GpuProfiler());
      p.light = !!this.profileLight;
      enc = p.wrap(enc);
    }
    this.clouds.prepare(view.pos, this.sunDir, dt, this.time, this.resetHistory);
    this.vol.prepare(this.lights.level, dt, this.resetHistory);
    this.farfield.update(enc, this.sunDir, this.time);
    this.atmo.probeCam = view.pos;
    this.atmo.update(enc, this.sunDir, view.pos[1]);
    if (this.lights.version !== this.lightsVersion || this.vol.version !== this.volVersion || this.clouds.version !== this.cloudsVersion) this._bindLighting();
    this.lights.upload();
    const sunC = this.atmo.sunColor;
    // is the sun clear of the mountains around the camera? (far terrain only; the cascades resolve the rest)
    const P = view.pos, S = this.sunDir, ff = this.farfield;
    let lit = ff.sunLit(P[0], P[1] + 2, P[2], S);
    const lit0 = lit;
    for (const [ox, oz] of [[380, 0], [-380, 0], [0, 380], [0, -380]]) lit = Math.max(lit, ff.sunLit(P[0] + ox, P[1] + 30, P[2] + oz, S));
    this.camLit += (lit0 - this.camLit) * Math.min(1, dt * 3);
    // a closed rain deck lets nothing of the beam of the sun through: no sun colour for the passes that take it from
    // the view, no shadow cascades to render, and about a quarter of the light for the exposure estimate
    const over = this.clouds.overcast || 0;
    const sunUp = sunC[0] + sunC[1] + sunC[2] > 1 && lit > 0.004 && over < 0.98;        // cascades are worth rendering
    // incident-light exposure estimate; the post chain meters the image and stays within a band around this
    const eSun = (0.2126 * sunC[0] + 0.7152 * sunC[1] + 0.0722 * sunC[2]) * Math.max(this.sunDir[1], 0.0) * this.camLit * (1 - 0.75 * over);
    const eSky = 900 * saturate((this.sunDir[1] + 0.12) / 0.2) ** 2 + 0.4;
    this.exposure = this.exposureBias * 0.55 / (eSun * 0.55 + eSky + 60 * Math.max(this.sunDir[1], 0));
    // a high sun: the meter asks for more than the band around this estimate allowed, which left the road and the
    // verges a stop too dark under a bright sky. A quarter of a stop more by day, none toward dusk.
    this.exposure *= 1 + 0.22 * saturate((this.sunDir[1] - 0.12) / 0.3);
    vd.set(this.sunDir, V.sunDir); vd[V.sunDir + 3] = sunUp ? 1 : 0;
    vd[V.sunColor] = sunC[0] * (1 - over); vd[V.sunColor + 1] = sunC[1] * (1 - over); vd[V.sunColor + 2] = sunC[2] * (1 - over); vd[V.sunColor + 3] = this.exposure;
    vd.set(this.fog, V.fog);
    this.wind[3] = this.time * 0.21;
    vd.set(this.wind, V.wind);
    vd[V.outSize] = this.outW; vd[V.outSize + 1] = this.outH; vd[V.outSize + 2] = 1 / this.outW; vd[V.outSize + 3] = 1 / this.outH;
    // texture gradients follow the render scale (mip bias log2(scale)): the upscaler restores the detail
    vd[V.misc2] = clamp(this.width / this.outW, 0.5, 1);
    vd[V.misc2 + 1] = this.debugMode; vd[V.misc2 + 2] = this.resetHistory ? 1 : 0; vd[V.misc2 + 3] = this.renderScale;
    vd[V.misc + 2] = this.rain; vd[V.misc + 3] = this.wetness;
    vd[V.pad] = this.shutter;
    this.tracks.update(view.pos, this.time, this.wetness, this.rain);
    vd.set(this.tracks.info, V.tracks);
    view.upload();
    this.tracks.encode(enc);
    if (sunUp) {
      if (!this._sunWasUp) { this.shadows._last = []; this.shadows.refresh.fill(true); }
      this.shadows.update(view, this.sunDir, vd[V.misc], vd[V.misc + 1]);
      this._shadowCasterPlanes();
    } else {
      this.shadows.refresh.fill(false);
    }

    for (const dr of this.drawables) if (dr.prepare) dr.prepare(this, view, enc);
    this._carOccluders();

    if (sunUp) {
      const Sh = this.shadows;
      for (let i = 0; i < CASCADES; i++) {
        const sv = Sh.views[i], cached = Sh.cacheFrom && i >= Sh.cacheFrom;
        const casters = (label, target, load, which) => {
          const pass = enc.beginRenderPass({
            label, colorAttachments: [],
            depthStencilAttachment: { view: target, depthClearValue: 1, depthLoadOp: load, depthStoreOp: 'store' },
          });
          pass.setBindGroup(0, sv.group);
          for (const dr of this.drawables) if (which === 2 || (which === 1) === !!dr.dynamicShadow) dr.draw(pass, 'shadow', 1 + i, sv);
          pass.end();
        };
        if (!cached) { casters('shadow' + i, Sh.layerViews[i], 'clear', 2); continue; }
        if (Sh.refresh[i]) casters('shadow' + i + '-static', Sh.cacheViews[i - Sh.cacheFrom], 'clear', 0);
        enc.copyTextureToTexture({ texture: Sh.cache, origin: [0, 0, i - Sh.cacheFrom] }, { texture: Sh.tex, origin: [0, 0, i] }, [Sh.res, Sh.res, 1]);
        casters('shadow' + i + '-dynamic', Sh.layerViews[i], 'load', 1);
      }
    }
    this._sunWasUp = sunUp;
    {
      const pass = enc.beginRenderPass({
        label: 'gbuffer',
        colorAttachments: this.gViews.map((v) => ({ view: v, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] })),
        depthStencilAttachment: { view: this.depthView, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
      });
      pass.setBindGroup(0, view.group);
      for (const dr of this.drawables) dr.draw(pass, 'gbuffer', 0, view);
      pass.end();
    }
    this.ssao.run(enc, this.resetHistory);
    this.skyvis.run(enc, this.resetHistory);
    this.ssr.run(enc, 1 - this.post.flip, this.resetHistory);
    this.gi.run(enc, 1 - this.post.flip, this.resetHistory);
    this.clouds.run(enc);
    this.vol.run(enc);
    {
      const pass = enc.beginRenderPass({ label: 'lighting', colorAttachments: [{ view: this.litView, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] });
      pass.setPipeline(this.lighting.pipeline); pass.setBindGroup(0, this.lightGroup.lit); pass.draw(3); pass.end();
    }
    {
      // sky, lake, aerial perspective, cloud and froxel light over the lit surfaces
      const pass = enc.beginRenderPass({ label: 'atmosphere', colorAttachments: [{ view: this.hdrView, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] });
      pass.setPipeline(this.lighting.atmoPipeline); pass.setBindGroup(0, this.lightGroup.atmo); pass.draw(3); pass.end();
    }
    if (this.onTransparent) {
      // forward pass for particles: blends over the lit scene, tested against (but not writing) scene depth
      const pass = enc.beginRenderPass({
        // particles also blend their own motion into the velocity target, so TAA and motion blur follow them
        label: 'transparent', colorAttachments: [{ view: this.hdrView, loadOp: 'load', storeOp: 'store' }, { view: this.gViews[3], loadOp: 'load', storeOp: 'store' }],
        depthStencilAttachment: { view: this.depthView, depthReadOnly: true },
      });
      this.onTransparent(pass, this);
      pass.end();
    }
    this.post.bloomMix = this.bloomMix; this.post.sharpen = this.sharpen;
    {
      // the sun on screen (for the lens flare): its direction through the unjittered view-projection, fading out
      // near the frame edges and when it is below the horizon
      const M = view.viewProjNJ, S = this.sunDir;
      const cx = M[0] * S[0] + M[4] * S[1] + M[8] * S[2], cy = M[1] * S[0] + M[5] * S[1] + M[9] * S[2], cw = M[3] * S[0] + M[7] * S[1] + M[11] * S[2];
      const su = this.post.sunUV;
      if (cw > 1e-4) {
        su[0] = cx / cw * 0.5 + 0.5; su[1] = 0.5 - cy / cw * 0.5;
        const edge = Math.min(su[0], 1 - su[0], su[1], 1 - su[1]);
        su[2] = clamp((edge + 0.05) / 0.1, 0, 1) * clamp((S[1] + 0.02) / 0.04, 0, 1) * (sunUp ? 1 : 0);
      } else su[2] = 0;
    }
    this.post.update(this.exposure, this.sunDir[1], dt, this.resetHistory);
    this.post.run(enc, gpu.context.getCurrentTexture().createView(), this.exposure, this.resetHistory);
    d.queue.submit([enc.finish()]);
    if (this.profiler && this.profile) this.profiler.collect();
    this.resetHistory = false;
  }
}

export { Renderer };
