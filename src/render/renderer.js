// Frame orchestration: owns render targets, per-view uniforms and the pass sequence.
import { gpu, texture, uniformBuffer, drawFullscreen } from '../gpu/device.js';
import { m4, v3, frustumPlanes, clamp, saturate, DEG } from '../core/math.js';
import { GBUFFER_FORMATS, DEPTH_FORMAT, HDR_FORMAT, VIEW_FLOATS, V, frameBindGroup, halton, RAIN_TOP, RAIN_RANGE } from './common.js';
import { Atmosphere } from './atmosphere.js';
import { Shadows, CASCADES } from './shadows.js';
import { createLighting } from './lighting.js';
import { MAX_CAR_OCC, occluderData, indexOccluders, indexLampShadows } from './carProfile.js';
import { Post } from './post.js';
import { jitterPhaseCount } from './fsr3.js';
import { FarField } from './farfield.js';
import { Lights } from './lights.js';
import { Headlights } from './headlights.js';
import { SSAO } from './ssao.js';
import { Clouds } from './clouds.js';
import { flashRadiance } from './lightning.js';
import { Volumetrics } from './volumetrics.js';
import { SSR } from './ssr.js';
import { GI } from './gi.js';
import { DDGI } from './ddgi.js';
import { WheelTracks } from './tracks.js';
import { Mirrors } from './mirrors.js';
import { FarDepth } from './fardepth.js';
import { TERRAIN } from '../world/terrain/terraingen.js';

// Per-view state: matrices, frustum planes and the uniform buffer scene shaders read.
const RAIN_RES = 2048;
const SUN_OFFSETS = [[380, 0], [-380, 0], [0, 380], [0, -380]];

class View {
  constructor(label) {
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
// results: { span, passes: [[label, ms], ...] } of the last resolved frame.
const PROF_MAX = 512;
class GpuProfiler {
  constructor() {
    const d = gpu.device;
    this.qs = d.createQuerySet({ type: 'timestamp', count: PROF_MAX * 2 });
    this.resolve = d.createBuffer({ size: PROF_MAX * 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    this.read = d.createBuffer({ size: PROF_MAX * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.busy = false; this.results = null;
  }
  // Times enc's passes; false while the last results are still being read. cont: the same frame's next command
  // encoder (renderer._splitEncoder), its passes numbered on from the last one's. (Own methods on the encoder
  // instance shadow the prototype's.)
  wrap(enc, cont = false) {
    if (this.busy) return false;
    const labels = cont && this.labels ? this.labels : (this.labels = []), qs = this.qs;
    const tw = (desc) => {
      if (labels.length >= PROF_MAX) return desc;
      const i = labels.length; labels.push((this.prefix || '') + (desc.label || '?'));
      return { ...desc, timestampWrites: { querySet: qs, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 } };
    };
    const rp = enc.beginRenderPass.bind(enc), cp = enc.beginComputePass.bind(enc), fin = enc.finish.bind(enc);
    enc.beginRenderPass = (desc) => rp(tw(desc));
    enc.beginComputePass = (desc = {}) => cp(tw(desc));
    enc.finish = (desc) => {
      const n = labels.length * 2;
      // (hold: a command buffer the frame goes on from; the last one resolves every pass's timestamps)
      if (n && !this.hold) { enc.resolveQuerySet(qs, 0, n, this.resolve, 0); enc.copyBufferToBuffer(this.resolve, 0, this.read, 0, n * 8); this.pending = labels.slice(); }
      return fin(desc);
    };
    return true;
  }
  collect() {
    if (this.busy || !this.pending) return;
    const labels = this.pending; this.pending = null; this.busy = true;
    this.read.mapAsync(GPUMapMode.READ).then(() => {
      const t = new BigUint64Array(this.read.getMappedRange().slice(0, labels.length * 16));
      const passes = [];
      for (let i = 0; i < labels.length; i++) { const ms = Number(t[i * 2 + 1] - t[i * 2]) / 1e6; if (ms >= 0 && ms < 1000) passes.push([labels[i], ms]); }
      this.read.unmap(); this.results = { span: Number(t[labels.length * 2 - 1] - t[0]) / 1e6, passes }; this.busy = false;
    }).catch(() => { this.busy = false; });
  }
}

// The share of the shutter the motion blur shows: 1/600 s in all. A frame's whole exposure (1/60 s and up) wipes the road,
// the grass and the leaves off the picture at racing speed, and a sharp car over it looks cut out and pasted on; a screen
// held for a sixtieth of a second blurs what the eye follows by itself.
const BLUR = 0.2;
class Renderer {
  constructor() {
    this.main = new View('main');
    this.outW = 0; this.outH = 0; this.width = 0; this.height = 0;
    this.renderScale = 1;
    this.frame = 0; this.time = 0;
    this.targets = null;
    this.drawables = [];
    this.wetness = 0;           // water on the track: 0 dry, about 0.55 damp with a dry line, 0.85 wet through
    this.rainRate = 0;          // mm/h, including storms above the visual streak-density ceiling
    this.rain = 0;              // rain falling now, 0..1 (drops ring the standing water; the streaks are drawn by rain.js)
    this.flash = [0, 0];        // lightning (lightning.js): illuminance the lit cloud deck puts on the ground (lux), its bearing
    this.exposure = 1 / 9000;
    this.preExp = 0;            // what the HDR targets are scaled by (render(): pre-exposure, common.js hdr3)
    this.exposureBias = 1.0;
    this.sunDir = v3.normalize(v3.create(), [-0.83, 0.2, -0.5]);   // toward the light: the sun, or the moon (moonlit)
    this.sunSin = this.sunDir[1];  // sine of the sun's own elevation (exposure, grade, stars), whatever lights the scene
    this.moonlit = false;
    this.fog = [0.000035, 420, 0, 0];
    this.wind = [0.82, 0.57, 1.0, 0];
    this.fovY = 55 * DEG;
    // A raised sleeve passes within 12 cm of the visor on entry. Keep
    // one near distance through the whole shot for temporal reprojection.
    // Reversed infinite Z with float depth retains distance precision.
    this.near = 0.032;
    this.resetHistory = true;
    this.lodBias = 1; this.lodScale = 1;
    this.shutter = 0.5;
    this.shutterTravel = [0, 0, 0];
    this._proj = m4.create();
    this.dt = 1 / 60;
  }

  // textures: baked noise + material arrays; terrain: the result of generateTerrain(), or null to install a world
  // later with setTerrain() (before the first frame)
  async init(textures, terrain) {
    this.textures = textures; this.terrain = null; this.track = null;
    this.farfield = null;
    this.lights = new Lights();
    this.lightsVersion = -1;
    this.camLit = 1;
    this.boardLights = true;          // the LED advertising boards lit (settings: boardLights)
    this.ssao = new SSAO();
    this.ssr = new SSR();
    this.gi = new GI();
    this.ddgi = new DDGI();
    this.farDepth = new FarDepth();
    this.carData = occluderData();
    this.ssr.places = this.carData.places;
    this.carUbo = uniformBuffer('car-occluders', this.carData.byteLength);
    // wheel tracks: the map every ground shader reads through the frame bind group
    this.tracks = new WheelTracks();
    textures.tracksView = this.tracks.view; textures.waterView = this.tracks.waterView;
    // Rain occlusion: the venue's top surfaces seen from straight above (a depth map over the near terrain, 1.5 m
    // texels), so the rain wets only what it can reach (common.js WGSL_WET). Lazily allocated on the first wet frame.
    // (the 1 x 1 stand-in is never read: every reader returns early while view.rain.w, rainReady, is 0)
    const RT = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    this.rainDummyView = texture('rain-occlusion-none', 'depth32float', 1, 1, { usage: RT }).createView();
    this.rainTex = null;
    this.rainTexView = null;
    textures.rainOccView = this.rainDummyView;
    // (the rain view keeps the stand-in bound for good: it renders the map it would otherwise sample)
    this.rainView = new View('rain');
    this.rainView.group = frameBindGroup(this.rainView.ubo, textures);
    this.rainReady = false;
    this.atmo = new Atmosphere();
    this.shadows = new Shadows(View, 2048);
    this.lights.projectors = new Headlights(View);
    this.post = new Post();
    // volumetric clouds (+ panorama for the probe) and froxel light. Every pipeline compiles at once (the browser
    // compiles them side by side); the clouds bind to the atmosphere's textures once it is ready.
    this.clouds = new Clouds();
    this.vol = new Volumetrics();
    // the rear-view mirrors and rear-view camera screen of the followed car, with views of their own (mirrors.js)
    this.mirrors = new Mirrors(View);
    const atmoP = this.atmo.init();
    const [, lighting] = await Promise.all([atmoP, createLighting(), this.tracks.init(), this.post.init(this.lights), this.ssao.init(), this.ssr.init(), this.gi.init(), this.ddgi.init(), this.farDepth.init(),
      this.clouds.init(this.atmo, textures.noise, atmoP), this.vol.init(), this.mirrors.init(), this.shadows.init(), this.lights.projectors.init()]);
    this.lighting = lighting;
    this._refreshFrameGroups();
    this.atmo.setCloudDome(this.clouds.domeView);
    this.atmo.onSky = (enc) => this.clouds.encodeDome(enc);
    this.clouds.lamps = this.lights;   // the floodlit venue lights the cloud base and the haze above it at night
    if (terrain) await this.setTerrain(terrain);
  }

  // 'low' | 'medium' | 'high' | 'ultra': ray-marched clouds and volumetric light
  setVolumetricQuality(q) {
    this.clouds.setMode(q);
    this.vol.setQuality(q);
  }

  // Night: the directional light becomes the full moon's (atmosphere.js: the moonlit sky is the daylit sky scattered
  // from that much dimmer source). Switched once twilight is over, so the sky does not jump.
  setMoonlit(on) {
    if (on === this.moonlit) return;
    this.moonlit = on; this.atmo.moon = on; this.resetHistory = true; this._scaleChanged = false; this.ddgi.replaceAll();
  }

  // 'low' | 'medium' | 'high' | 'ultra': the light-transport features of this renderer
  setLightQuality(t) {
    let rebind = false;
    // Broad, low-contrast lobes are already integrated in the prefiltered
    // probe and local GI. Trace polished surfaces, with a small extension at
    // grazing angles for the stretched reflections on damp asphalt.
    this.ssr.maxRough = { medium: 0.4, high: 0.46, ultra: 0.52 }[t] || 0.4;
    this.ssr.grazing = { medium: 0.1, high: 0.12, ultra: 0.16 }[t] || 0;
    this.ssr.shareRough = t === 'ultra' ? 0.25 : 0;
    // rays the screen cannot answer are traced through the world on High and Ultra (Medium: screen space only)
    this.ssr.world = t === 'high' || t === 'ultra';
    // Ultra traces a ray for every pixel, the other tiers one per 2 x 2 (a new size or enable toggle means new bindings)
    this.lightTier = t;
    if (this._rayBudget()) rebind = true;
    this.ssr.iterations = { medium: 36, high: 56, ultra: 128 }[t] || 56;
    // sun shadows: cascade resolution, and how far the last cascade reaches (large structures keep their shadows
    // out to 750 m on High and Ultra); a new resolution makes everything that sampled the cascades rebind
    const res = { low: 1024, medium: 2048, high: 2048, ultra: 4096 }[t] || 2048;
    // (the third cascade is the last that can hold something a metre high: it reaches 220 m, where a barrier's
    // shadow is a pixel or two). Ultra draws the first cascade in tighter: its texels are 4-5 mm instead of a
    // centimetre, which is what the shadows on the followed car's own bodywork and in its cockpit are made of, and
    // the two cascades that are rendered most often hold a third of the trees they did.
    this.shadows.splits = t === 'low' || t === 'medium' ? [0.1, 13, 46, 180, 520] : t === 'ultra' ? [0.1, 8, 36, 170, 750] : [0.1, 14, 52, 220, 750];
    this.shadows.casterDistance = t === 'low' || t === 'medium' ? 700 : t === 'ultra' ? 1400 : 950;
    // PCSS taps [blocker search, filter] per cascade: finer texels put more of them under a penumbra, and the taps
    // must keep up or the penumbra turns to grain (Ultra's near cascades; the far ones filter a texel or two)
    this.shadows.taps = t === 'ultra' ? [[16, 24], [12, 18], [8, 14], [8, 14]] : t === 'high' ? [[12, 16], [8, 14], [8, 14], [8, 14]] : [[8, 14], [8, 14], [8, 14], [8, 14]];
    // only the first cascade is rendered whole every frame: the second keeps its static casters for two frames
    // (shadows.js), which halves the cost of the trees in it
    if (this.shadows.setResolution(res, 1)) rebind = true;
    // diffuse light at half resolution, from the probe volume, and traced on the cars (not on Low)
    if (this.gi.setTraced(t !== 'low', t === 'low' || t === 'medium')) rebind = true;
    // ambient occlusion: horizon slices x steps per pixel (the denoiser accumulates them over frames)
    [this.ssao.slices, this.ssao.steps] = { low: [2, 3], medium: [2, 4], high: [3, 5], ultra: [3, 5] }[t] || [3, 5];
    if (this.ddgi.setTier(t)) rebind = true;
    this.mirrors.setQuality(t);
    if (rebind && this.targets) this._bindLighting();
  }

  // How many rays the frame traces follows the render size up to about 1440p and stops there: beyond it (ultrawide,
  // 4K) Ultra's reflections go back to one ray per 2 x 2 pixels, which at 4K is still a 1080p grid of rays, and the
  // cars' diffuse light takes six rays per traced pixel instead of eight. Four times the pixels were costing four times
  // the rays for detail the denoisers and the upscaler average away. Returns whether the bindings changed.
  _rayBudget() {
    const t = this.lightTier || 'high', big = this.width * this.height > 4.4e6;
    this.ssr.giRays = { medium: 3, high: 5, ultra: big ? 6 : 8 }[t] || 3;
    return this.ssr.setQuality(t !== 'low', t === 'ultra' && !big ? 1 : 2);
  }

  // Footprints in cascade i of everything drawn over the cached cascades each frame (the moving casters' bounding
  // spheres, shadowSpheres), or null when a moving caster cannot say where it is (then the whole layer is copied).
  _dynamicFootprints(i) {
    const s = this._dynSpheres || (this._dynSpheres = []);
    s.length = 0;
    for (const dr of this.drawables) {
      if (!dr.dynamicShadow) continue;
      if (!dr.shadowSpheres) return null;
      dr.shadowSpheres(s, i);
    }
    return this.shadows.footprints(i, s);
  }

  // (while the garage is open these are the circuit's, which waits outside: setRoom)
  add(drawable, before = null) {
    const list = (this._outside ?? this).drawables, i = before ? list.indexOf(before) : -1;
    list.splice(i < 0 ? list.length : i, 0, drawable);
  }
  remove(drawable) {
    const list = (this._outside ?? this).drawables, i = list.indexOf(drawable);
    if (i >= 0) list.splice(i, 1);
    if (drawable === this.carSource) this.carSource = null;
  }

  // A new world: far-field services for its terrain, an empty light grid sized for it (add its lights, then
  // lights.build()), and fresh lighting bindings. The caller releases the old terrain's textures.
  async setTerrain(terrain) {
    // (the garage may be in the picture meanwhile: until the new services stand, the old ones serve)
    const old = this.farfield, farfield = new FarField(terrain);
    await farfield.init();
    this.terrain = terrain; this.track = null;    // (main.js names the new world's track once it stands)
    Object.assign(this._outside ?? this, { rt: null, signTex: null });      // the old world's ray-tracing scene goes with it (setScene brings the new one)
    this.tracks.reset();
    this.shadows.invalidate();
    this.rainReady = false;
    this.farfield = farfield;
    this.atmo.setFarfield(this.farfield, terrain);
    this.clouds.setTerrain(this.farfield, TERRAIN);
    this.gi.setWorld(this.atmo.irrSkyView);
    this.lights.reset();
    if (this.targets) this._bindLighting();
    old?.destroy();
    this.resetHistory = true; this._scaleChanged = false; this.ddgiReset = true;
  }

  // outW/outH: canvas backing size. The scene renders at renderScale of that and is upsampled in the final pass.
  resize(outW, outH) {
    outW = Math.max(8, outW | 0); outH = Math.max(8, outH | 0);
    const w = Math.max(8, Math.round(outW * this.renderScale)), h = Math.max(8, Math.round(outH * this.renderScale));
    if (w === this.width && h === this.height && outW === this.outW && outH === this.outH) return;
    // A new render scale at the same display size (Auto's resolution steps, main.js) is no camera cut: the camera's
    // motion holds across it, and last frame's lit surfaces go on to the reflections, resampled (ssr.js carryLit).
    const oldLit = this.targets && outW === this.outW && outH === this.outH ? this.targets.lit : null;
    this._scaleChanged = !!oldLit && !this.resetHistory;     // (a reset already asked for stays a whole one)
    this.outW = outW; this.outH = outH;
    this.width = w; this.height = h;
    if (this.targets) for (const t of Object.values(this.targets)) if (t !== oldLit) t.destroy();
    const g = GBUFFER_FORMATS.map((f, i) => texture('g' + i, f, w, h));
    const T = this.targets = { g0: g[0], g1: g[1], g2: g[2], g3: g[3], depth: texture('depth', DEPTH_FORMAT, w, h), hdr: texture('hdr', HDR_FORMAT, w, h), lit: texture('lit', HDR_FORMAT, w, h) };
    this.gViews = g.map((t) => t.createView());
    this.depthView = T.depth.createView();
    this.hdrView = T.hdr.createView();
    this.litView = T.lit.createView();
    // the forward transparents' reactive (r) and transparency & composition (g) masks for FSR (common.js transparentTargets)
    T.masks = texture('fsr-masks', 'rgba8unorm', w, h); this.masksView = T.masks.createView();
    this._litAtt = [this.litView, this.masksView]; this._hdrAtt = [this.hdrView];
    this._gColorAtt = this.gViews.map((view) => ({ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }));
    this._gDepthAtt = { view: this.depthView, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' };
    this._transColorAtt = [
      { view: this.hdrView, loadOp: 'load', storeOp: 'store' },
      { view: this.gViews[3], loadOp: 'load', storeOp: 'store' },
      { view: this.masksView, loadOp: 'load', storeOp: 'store' },
    ];
    this._transDepthAtt = { view: this.depthView, depthReadOnly: true };
    this.farDepth.resize(this.depthView);
    this.ssao.resize(w, h, this.main.ubo, this.depthView, this.gViews[1], this.gViews[3]);
    this.clouds.resize(w, h, this.main.ubo, this.depthView);
    this.post.resize(outW, outH, this.main.ubo, this.hdrView, this.gViews[3], this.depthView, w, h, this.masksView);
    // (the reflections and Ultra's traced bounce take their radiance from last frame's lit surfaces, before fog and
    // transparents)
    this._rayBudget();
    this.ssr.resize(w, h, this.main.ubo, this.depthView, this.gViews[1], this.gViews[2], this.gViews[3], this.litView, this.post.velHistViews);
    if (oldLit) this.ssr.carryLit(oldLit);
    this.gi.resize(w, h, this.main.ubo, this.depthView, this.gViews[1], this.gViews[2], this.gViews[3], this.post.velHistViews, this.carUbo);
    this._bindLighting();
    if (!oldLit) this.main.first = true;
    this.resetHistory = true;
  }

  _refreshFrameGroups() {
    for (const v of [this.main, ...this.lights.projectors.views, ...this.shadows.views, ...this.mirrors.views, this.mirrors.union]) {
      v.group = frameBindGroup(v.ubo, this.textures);
    }
  }

  // The rain occlusion map: everything that casts static shadows, from straight above (lazily allocated when wet).
  _renderRainOcclusion(enc) {
    const casters = this.drawables.filter((d) => d.rainCaster);
    if (!casters.length) return;
    if (!this.rainTex) {
      const RT = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
      this.rainTex = texture('rain-occlusion', 'depth32float', RAIN_RES, RAIN_RES, { usage: RT });
      this.rainTexView = this.rainTex.createView();
      this.textures.rainOccView = this.rainTexView;
      this._refreshFrameGroups();
    }
    const T = TERRAIN, size = T.nearSize, rv = this.rainView;
    const world = m4.fromBasis(m4.create(), [1, 0, 0], [0, 0, -1], [0, 1, 0], [T.nearOrigin[0] + size / 2, RAIN_TOP, T.nearOrigin[1] + size / 2]);
    const proj = m4.ortho(m4.create(), -size / 2, size / 2, -size / 2, size / 2, 0, RAIN_RANGE);
    rv.set(world, proj, 0, 0, RAIN_RES, RAIN_RES, 0.1);
    rv.upload();
    const pass = enc.beginRenderPass({ label: 'rain-occlusion', colorAttachments: [], depthStencilAttachment: { view: this.rainTexView, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } });
    pass.setBindGroup(0, rv.group);
    for (const dr of casters) dr.draw(pass, 'shadow', 1, rv);
    pass.end();
    this.rainReady = true;
  }

  // The built scene of the current world for ray-traced reflections: rt (RtScene, built) and the signage atlas.
  setScene(rt, signTex) {
    Object.assign(this._outside ?? this, { rt, signTex });
    if (this.targets) this._bindLighting();
  }
  // The garage: a closed room (faces: atmosphere.js setRoom) with its own drawables, reflection scene and exposure instead
  // of the circuit, which waits in memory or is changed for another meanwhile; null goes back to it. The sky, the sun and the probes that follow
  // the land rest meanwhile.
  setRoom(room) {
    if (room === this.room) return;
    if (room) { this._outside ??= { drawables: this.drawables, rt: this.rt, signTex: this.signTex }; Object.assign(this, { drawables: room.drawables, rt: room.rt, signTex: room.signTex }); }
    else { Object.assign(this, this._outside); this._outside = null; }
    this.room = room; this.post.fixed = !!room;
    this.atmo.setRoom(room ? room.faces : null);
    if (this.targets) this._bindLighting();
    this.shadows.invalidate();
    this.resetHistory = true; this._scaleChanged = false; this.ddgiReset = true;
  }
  // The plants' culling, all in one compute pass: a second one right behind it kept the GPU from overlapping the passes
  // around them: with one, the frame's median fell from 15.1 to 14.4 ms in the Nordschleife's woods (M4 Pro, ten runs each).
  cull(enc, drawables) {
    const pass = enc.beginComputePass({ label: 'cull' });
    for (const dr of drawables) dr.cull?.(pass);
    pass.end();
  }
  // Submits the frame's commands so far and goes on in a new encoder (the profiler's timestamps go on across it):
  // what the queue writes from here on (a drawable's culling for the mirrors' views) lands after those commands ran.
  _splitEncoder(enc) {
    const p = this._prof;
    if (p) p.hold = true;
    gpu.device.queue.submit([enc.finish()]);
    if (p) p.hold = false;
    const next = gpu.device.createCommandEncoder();
    if (p) p.wrap(next, true);
    return next;
  }

  _cars() { return this.carSource || (this.carSource = this.drawables.find((d) => d.body && d.model && d.model.dims)); }

  _bindLighting() {
    const base = {
      viewUbo: this.main.ubo, g0: this.gViews[0], g1: this.gViews[1], g2: this.gViews[2], depth: this.depthView, lit: this.litView,
      shadows: this.shadows, atmosphere: this.atmo, farfield: this.farfield, lights: this.lights, terrain: this.terrain, noise: this.textures.noise, ao: this.ssao.views[0],
      clouds: this.clouds, vol: this.vol, ssr: this.ssr.view, carUbo: this.carUbo, carShades: this._cars()?.shadeBuf, gi: this.gi.view, giSpec: this.gi.specView, around: this.ssr.surroundings.buffer,
    };
    this.lights.projectors.bind(base);
    // Cloud history and AO swap independently. The atmosphere only
    // samples the former and the lighting pass only the latter.
    const clouds = this.clouds;
    const other = clouds.traced && clouds.outViews ? { ...clouds, outView: clouds.outViews[1], outDView: clouds.outDViews[1] } : clouds;
    const groups = [this.lighting.bind(base), this.lighting.bind({ ...base, ao: this.ssao.views[1], clouds: other })];
    this.lightGroups = groups.map((g) => [g.lit]);
    this.atmoGroups = groups.map((g) => [g.atmo]);
    this.vol.bind({ viewUbo: this.main.ubo, shadows: this.shadows, farfield: this.farfield, lights: this.lights, clouds: this.clouds, atmosphere: this.atmo });
    this.ssr.bindWorld({
      rt: this.rt, cars: this._cars(), terrain: this.terrain, farfield: this.farfield, shadows: this.shadows, atmosphere: this.atmo,
      clouds: this.clouds, lights: this.lights, signTex: this.signTex, ddgi: this.ddgi, vol: this.vol,
    });
    this.ddgi.bindWorld({
      viewUbo: this.main.ubo, rt: this.rt, signTex: this.signTex, terrain: this.terrain, farfield: this.farfield, shadows: this.shadows,
      atmosphere: this.atmo, clouds: this.clouds, lights: this.lights,
    });
    this.gi.setProbes(this.ddgi.ready && this.ddgi.group ? this.ddgi : null);
    this.mirrors.invalidate();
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
      const sp = sv.sphere || (sv.sphere = [0, 0, 0, 0]);
      sp[0] = cx; sp[1] = cy; sp[2] = cz; sp[3] = r;
    }
  }

  // Cars near the camera as analytic occluders for the lighting pass (the car renderer's instance data: 3x4 world
  // rows per car, model frame +X right, +Y up, -Z forward, origin on the ground at mid-wheelbase).
  _carOccluders() {
    const C = this._cars();
    const out = this.carData, casters = out.casters;
    out.fill(0, 0, 12);
    const places = out.places;
    places.length = 0;
    let n = 0;
    if (C) {
      const P = this.main.pos, b = C.body, IF = b.length / C.count;
      // Wheel displays are defined by their centre and two half-edges in
      // the body frame. The panel turns about its own normal with the wheel.
      const seat = C.interior;
      const screen = seat >= 0 && seat < C.visible && C.models[C.modelIndex[seat]].anchors?.wheelDisplay;
      if (screen) {
        const { centre: p, right: x, up: y } = screen;
        const nx = x[1] * y[2] - x[2] * y[1], ny = x[2] * y[0] - x[0] * y[2], nz = x[0] * y[1] - x[1] * y[0];
        const area = Math.hypot(nx, ny, nz);
        const o = seat * IF;
        if (area > 1e-6) {
          for (let j = 0; j < 3; ++j) {
            const r = o + 4 * j;
            out[4 + j] = b[r] * p[0] + b[r + 1] * p[1] + b[r + 2] * p[2] + b[r + 3];
            out[8 + j] = (b[r] * nx + b[r + 1] * ny + b[r + 2] * nz) / area;
          }
          out[7] = 4 * area;
          out[11] = b[o + 37] / Math.max(b[o + 29], 0.1); // rpm / shift point
        }
      }
      for (let i = 0; i < C.visible && n < MAX_CAR_OCC; i++) {
        const o = i * IF, x = b[o + 3], y = b[o + 7], z = b[o + 11];
        if ((x - P[0]) ** 2 + (y - P[1]) ** 2 + (z - P[2]) ** 2 > 420 * 420) continue;      // (far enough for the cars' sun shadows down a straight)
        const D = C.models[C.modelIndex[i]].dims;
        const k = 12 + n * 16;
        out[k] = x; out[k + 1] = y; out[k + 2] = z; out[k + 3] = D.width / 2;
        out[k + 4] = b[o]; out[k + 5] = b[o + 4]; out[k + 6] = b[o + 8]; out[k + 7] = D.height;
        out[k + 8] = b[o + 1]; out[k + 9] = b[o + 5]; out[k + 10] = b[o + 9]; out[k + 11] = D.length / 2;
        out[k + 12] = b[o + 2]; out[k + 13] = b[o + 6]; out[k + 14] = b[o + 10];
        casters[n] = C.modelIndex[i] + Math.min(Math.hypot(x - b[o + 15], y - b[o + 19], z - b[o + 23]), 7.9) / 8;
        places[n++] = i;
      }
    }
    out[0] = n;
    indexOccluders(out, this.main.pos, this.sunDir);
    const words = indexLampShadows(out, this.lights?.data);
    this.lights?.indexShadows(out);
    // (each car's model and how far it moved in this frame: carModel, carTravel in carProfile.js)
    for (let j = 0; j < n; j++) out[12 + j * 16 + 15] = casters[j];
    gpu.device.queue.writeBuffer(this.carUbo, 0, out, 0, words);
  }

  // camWorld: camera-to-world matrix. Renders one frame to the canvas.
  render(camWorld, dt) {
    const d = gpu.device, view = this.main;
    this.frame++; this.time += dt;
    // A discontinuous clock change can leave sunlit probes behind the
    // car well into night. Test solar elevation independently of the
    // active directional light, which can also be the moon. A normal
    // sunset keeps the rolling probe updates.
    if (this._previousSunSin !== undefined && Math.abs(this.sunSin - this._previousSunSin) > 0.05) {
      this.ddgiReset = true;
      this.resetHistory = true; this._scaleChanged = false;
    }
    this._previousSunSin = this.sunSin;
    m4.perspective(this._proj, this.fovY, this.width / this.height, this.near);
    // a new anti-aliasing mode starts from no history. Post's targets are reallocated for it here, before anything
    // records commands or fsr.update reads its sizes; the velocity history that ssr and gi bind is kept (Post.resize
    // keeps it while the display size is the same).
    if (this.targets && this.post._aaAlloc !== this.post.aa) { this.post.resize(...this.post._resizeArgs); this.resetHistory = true; }
    // Halton(2, 3) jitter in render pixels, the image shifting by +jitter. FSR (fsr3.js): 8 x (display / render)^2
    // phases, a count fixed per render size (a resize resets the history), with its y offset downward (NDC y is up).
    // TAA: more phases as the render scale drops, so every display pixel is visited by samples (TAAU).
    const fsr = this.post.aa === 'fsr', s = Math.min(this.width / this.outW, 1);
    const phases = fsr ? (this.fsrPhases = jitterPhaseCount(this.width, this.outW))
      : Math.min(64, Math.max(16, Math.ceil(8 / (s * s))));
    const i = this.frame % phases + 1;
    const jx = (halton(i, 2) - 0.5) * 2 / this.width, jy = (halton(i, 3) - 0.5) * (fsr ? -2 : 2) / this.height;
    // camera cut (teleport, camera change, new subject): no reprojection across it, no blur streaks from it
    const W = view.world, mv = Math.hypot(camWorld[12] - W[12], camWorld[13] - W[13], camWorld[14] - W[14]);
    const turn = camWorld[8] * W[8] + camWorld[9] * W[9] + camWorld[10] * W[10];
    const cut = view.first || mv > Math.max(12, 160 * dt) || turn < 0.82;
    if (cut && !view.first) { view.first = true; this.resetHistory = true; }
    // Translation over the motion blur shutter. Geometry smaller than this
    // sweep can use a simpler silhouette in the direction of travel.
    const travel = !cut && !this.resetHistory && this.post.motionBlur ? this.shutter * BLUR / Math.max(0.15, dt * 60) : 0;
    for (let i = 0; i < 3; ++i) this.shutterTravel[i] = (camWorld[12 + i] - W[12 + i]) * travel;
    view.set(camWorld, this._proj, jx, jy, this.width, this.height, this.near);
    // level-of-detail scale: how large a metre looks on screen relative to 1080 lines at a 55 degree field of view
    this.lodScale = clamp((this.height / 1080) * Math.tan(27.5 * DEG) / Math.tan(this.fovY / 2) * this.lodBias, 0.45, 5);
    this.dt = dt;
    const vd = view.data;
    vd[V.camPos + 3] = this.time; vd[V.camUp + 3] = this.frame; vd[V.camFwd + 3] = Math.max(dt, 1e-4);
    // the previous frame's motion vectors (velocity history) were measured over its own dt: frame times vary, and the
    // temporal passes compare them with this frame's after rescaling (or a whole wet road reads as disoccluded)
    vd[V.prevDt] = this._prevDt || Math.max(dt, 1e-4); this._prevDt = Math.max(dt, 1e-4);
    vd[V.prevDt + 1] = this.flag || 0;      // the light panels (static.js SM.MATRIX): 0 dark, 1 yellow, -1 green

    let enc = d.createCommandEncoder();
    const timed = this.profile && gpu.features.has('timestamp-query') && (this.profiler ||= new GpuProfiler()).wrap(enc);
    this._prof = timed ? this.profiler : null;
    // The panorama and environment probes are independent of screen size.
    const refreshSky = cut || (this.resetHistory && !this._scaleChanged);
    this._scaleChanged = false;
    this.clouds.prepare(view.pos, this.sunDir, dt, this.time, this.resetHistory, refreshSky);
    this.vol.prepare(this.lights.level, dt, this.resetHistory);
    this.farfield.update(enc, this.sunDir, this.time);
    this.atmo.probeCam = view.pos; this.atmo.overcast = this.clouds.overcast || 0;
    this.atmo.standBy(this.track, view.pos);
    const afterDusk = saturate((-this.sunSin - 0.061) / 0.099);
    this.atmo.skyglow = afterDusk * afterDusk * (3 - 2 * afterDusk);
    this.atmo.update(enc, this.sunDir, view.pos[1], refreshSky, this.lightTier === 'ultra' ? 1 : this.lightTier === 'high' ? 2 : 3);
    if (this.lights.version !== this.lightsVersion || this.vol.version !== this.volVersion || this.clouds.version !== this.cloudsVersion) this._bindLighting();
    this.lights.upload(view.pos);
    const sunC = this.atmo.sunColor;
    // is the sun clear of the mountains around the camera? (far terrain only; the cascades resolve the rest)
    const P = view.pos, S = this.sunDir, ff = this.farfield;
    let lit = ff.sunLit(P[0], P[1] + 2, P[2], S);
    const lit0 = lit;
    for (let i = 0; i < 4; i++) lit = Math.max(lit, ff.sunLit(P[0] + SUN_OFFSETS[i][0], P[1] + 30, P[2] + SUN_OFFSETS[i][1], S));
    this.camLit += (lit0 - this.camLit) * (refreshSky ? 1 : Math.min(1, dt * 3));    // (a cut keeps none of the last place's light)
    // a closed rain deck lets nothing of the beam of the sun through: no sun colour for the passes that take it from
    // the view, no shadow cascades to render, and about a quarter of the light for the exposure estimate
    const over = this.clouds.overcast || 0;
    const sunUp = sunC[0] + sunC[1] + sunC[2] > (this.moonlit ? 1e-3 : 1) && lit > 0.004 && over < 0.98;   // cascades are worth rendering
    // incident-light exposure estimate; the post chain meters the image and stays within a band around this
    const eSun = (0.2126 * sunC[0] + 0.7152 * sunC[1] + 0.0722 * sunC[2]) * Math.max(this.sunDir[1], 0.0) * this.camLit * (1 - 0.75 * over);
    const sy = this.sunSin;
    const eSky = 900 * saturate((sy + 0.12) / 0.2) ** 2 + 2.0;
    // under the floodlights, the light they put around the camera (a venue lit for television is far brighter than
    // the twilight sky; without it the band around this estimate held the meter at a moonlit exposure)
    let eLamp = this.lights.level > 0 ? this.lights.illuminanceAt(P) * this.lights.level : 0;
    // A night driver meters the strip of road in front of the car. With no track lights, using
    // only the light at the eye would set the iris for moonlight and clip the entire beam.
    // Estimate grazing incidence on a level road 20 m ahead, fading to ambient for remote views.
    const lamps = this.lights.data;
    for (let i = 0; i < this.lights.projectorCount; i++) {
      const k = 8 + 16 * i;
      const d2 = (P[0] - lamps[k]) ** 2 + (P[1] - lamps[k + 1]) ** 2 + (P[2] - lamps[k + 2]) ** 2;
      eLamp += lamps[k + 5] * (0.5 / 20) / (20 * 20 + d2);
    }
    this.exposure = this.exposureBias * 0.55 / (eSun * 0.55 + eSky + 60 * Math.max(sy, 0) + eLamp * 0.4);
    // a high sun: the meter asks for more than the band around this estimate allowed, which left the road and the
    // verges a stop too dark under a bright sky. A quarter of a stop more by day, none toward dusk.
    this.exposure *= 1 + 0.22 * saturate((sy - 0.12) / 0.3);
    if (this.room) this.exposure = this.room.exposure;
    vd.set(this.sunDir, V.sunDir); vd[V.sunDir + 3] = sunUp ? 1 : 0;
    vd[V.sunColor] = sunC[0] * (1 - over); vd[V.sunColor + 1] = sunC[1] * (1 - over); vd[V.sunColor + 2] = sunC[2] * (1 - over); vd[V.sunColor + 3] = this.exposure;
    vd.set(this.fog, V.fog); vd[V.fog + 3] = sy; vd[V.pad + 1] = this.moonlit ? 1 : 0;
    // The LED boards' light at full white. Their sensors drive outdoor LED to match the day: about 2500 nits in sun
    // (it was 4500 whatever the light, so the boards outshone an overcast sky and glared through rain and dusk), half
    // that under a closed overcast, and down to 350 once the sun is low; none when switched off (static.js).
    const dk = saturate((0.11 - sy) / 0.095), dusk = dk * dk * (3 - 2 * dk);
    vd[V.venue] = this.boardLights ? (2500 - 2150 * dusk) * (1 - 0.5 * over * (1 - dusk)) : 0;
    vd[V.venue + 1] = this.rainRate;
    vd[V.venue + 2] = this.ssr.enabled ? this.ssr.maxRough + this.ssr.grazing : 0;
    vd[V.venue + 3] = this.post.motionBlur ? this.shutter * BLUR : 0;
    vd[V.follow + 3] = 0;
    if (this.chaseTarget) {
      const t = this.chaseTarget, x = t[0] - view.pos[0], y = t[1] - view.pos[1], z = t[2] - view.pos[2];
      const d = Math.hypot(x, y, z);
      if (d > 3 && d < 11) {
        vd[V.follow] = x / d; vd[V.follow + 1] = y / d; vd[V.follow + 2] = z / d; vd[V.follow + 3] = d;
      }
    }
    this.wind[3] = this.time * 0.21;
    vd.set(this.wind, V.wind);
    vd[V.outSize] = this.outW; vd[V.outSize + 1] = this.outH; vd[V.outSize + 2] = 1 / this.outW; vd[V.outSize + 3] = 1 / this.outH;
    // texture gradients follow the render scale (mip bias log2(scale)): the upscaler restores the detail
    vd[V.misc2] = clamp(this.width / this.outW, 0.5, 1);
    // (not on a step of the render scale: the meter's exposure and TAA's picture, held at display size, go on across it.
    // Reset there, every step of Auto showed one frame at the unmetered guide and a jump of the exposure)
    vd[V.misc2 + 1] = this.ssr.enabled ? this.ssr.div : 0; vd[V.misc2 + 2] = refreshSky ? 1 : 0; vd[V.misc2 + 3] = this.renderScale;
    vd[V.misc + 2] = this.rain; vd[V.misc + 3] = this.wetness;
    if (this.wetness > 0 && !this.rainReady) this._renderRainOcclusion(enc);
    if (this.wetness > 0.02 && this.tracks.ensureWater()) { this.textures.waterView = this.tracks.waterView; this._refreshFrameGroups(); }
    vd[V.rain] = TERRAIN.nearOrigin[0]; vd[V.rain + 1] = TERRAIN.nearOrigin[1]; vd[V.rain + 2] = 1 / TERRAIN.nearSize; vd[V.rain + 3] = this.rainReady ? 1 : 0;
    vd[V.pad] = this.shutter;
    // Pre-exposure (common.js hdr3): the HDR targets hold radiance times the metered exposure of a recent frame (read
    // back from the meter), as Unreal does with the previous frame's eye adaptation. Held within the meter's own band
    // around this frame's incident-light estimate, so a jump in the light (a cut, a new time of day) cannot push the
    // scene out of range before the read-back catches up; and 3 stops under it, so white sits at 1/8 and a pixel holds
    // up to 4.8e5 times white: the sun's disc at golden hour, some 1e5 times white, fits, while the darkest visible
    // values (1e-3 of white) stay above half precision's normal range (6.1e-5).
    {
      const eu = this.post._expoU, eM = this.post.meteredE > 0 ? this.post.meteredE : this.exposure;
      const pre = clamp(eM, this.exposure * 0.03, this.exposure * (eu[0] || 7.8)) / 8;
      const prev = this.preExp > 0 ? this.preExp : pre;
      this.preExp = pre;
      vd[V.prevDt + 2] = flashRadiance(this.flash[0], pre * 8, 1.35);
      vd[V.prevDt + 3] = this.flash[1];
      vd[V.preExp] = pre; vd[V.preExp + 1] = prev; vd[V.preExp + 2] = pre / prev; vd[V.preExp + 3] = 1 / prev;
    }
    this.tracks.update(view.pos, this.time, this.wetness, this.rain);
    vd.set(this.tracks.info, V.tracks);
    view.upload();
    this.tracks.encode(enc);
    if (sunUp) {
      if (!this._sunWasUp) this.shadows.invalidate();
      this.shadows.update(view, this.sunDir, vd[V.misc], vd[V.misc + 1], this.time);
      this._shadowCasterPlanes();
    } else {
      this.shadows.refresh.fill(false);
    }

    for (const dr of this.drawables) if (dr.prepare) dr.prepare(this, view, enc);
    this.cull(enc, this.drawables);
    this._carOccluders();

    if (sunUp) {
      const Sh = this.shadows;
      for (let i = 0; i < CASCADES; i++) {
        const sv = Sh.views[i], cached = Sh.cacheFrom && i >= Sh.cacheFrom;
        const casters = (label, target, load, which, restore) => {
          const pass = enc.beginRenderPass({
            label, colorAttachments: [],
            depthStencilAttachment: { view: target, depthClearValue: 1, depthLoadOp: load, depthStoreOp: 'store' },
          });
          if (restore) {
            pass.setPipeline(Sh.restorePipe); pass.setBindGroup(0, Sh.restoreGroups[i - Sh.cacheFrom]);
            for (const [x, y, w, h] of restore) { pass.setScissorRect(x, y, w, h); pass.draw(3); }
            pass.setScissorRect(0, 0, Sh.res, Sh.res);
          }
          pass.setBindGroup(0, sv.group);
          for (const dr of this.drawables) if (which === 2 || (which === 1) === !!dr.dynamicShadow) dr.draw(pass, 'shadow', 1 + i, sv);
          pass.end();
        };
        if (!cached) { casters('shadow' + i, Sh.layerViews[i], 'clear', 2); continue; }
        // The layer holds the cache plus last frame's moving casters. Unless the cache was re-rendered, only their
        // footprints differ from it: the cache is put back under those alone (a scissored draw each) instead of copying
        // the whole layer, and this frame's casters go on top in the same pass.
        const li = i - Sh.cacheFrom, prev = Sh.prevRects[li], now = Sh.restoreGroups ? this._dynamicFootprints(i) : null;
        if (Sh.refresh[i] || !prev || !now) {
          if (Sh.refresh[i]) casters('shadow' + i + '-static', Sh.cacheViews[li], 'clear', 0);
          enc.copyTextureToTexture({ texture: Sh.cache, origin: [0, 0, li] }, { texture: Sh.tex, origin: [0, 0, i] }, [Sh.res, Sh.res, 1]);
          casters('shadow' + i + '-dynamic', Sh.layerViews[i], 'load', 1);
        } else casters('shadow' + i + '-dynamic', Sh.layerViews[i], 'load', 1, prev);
        Sh.prevRects[li] = now;
      }
    }
    this._sunWasUp = sunUp;
    this.lights.projectors.render(enc, this.lights, this.drawables);
    this.mirrors.plan(this, dt);               // (before the particles: they light what its views can see)
    // Fog and spray depend on the current emitters and lamp depths, not
    // camera depth. Give their compute passes the whole G-buffer interval
    // to finish before reflections read the new medium.
    this.onBeforeVolume?.(enc, this);
    this.vol.run(enc);
    {
      const pass = enc.beginRenderPass({
        label: 'gbuffer',
        colorAttachments: this._gColorAtt,
        depthStencilAttachment: this._gDepthAtt,
      });
      pass.setBindGroup(0, view.group);
      for (const dr of this.drawables) dr.draw(pass, 'gbuffer', 0, view);
      pass.end();
    }
    for (const dr of this.drawables) dr.finishDepth?.(this, enc);
    this.farDepth.run(enc);
    this.lights.projectors.bounce(enc, this.lights);
    if (this.onGlassPrepass) this.onGlassPrepass(enc, this, view);
    // The followed car's mirrors and rear-view screen that are on screen: each a view of the scene of its own, through
    // the same G-buffer, lighting and sky (mirrors.js). In a command buffer of its own: the drawables that cull once a
    // frame on the GPU (the trees) cull again for these views.
    if (this.mirrors.rendering) {
      enc = this._splitEncoder(enc);
      this.mirrors.render(enc, this);
    }
    this.ssao.run(enc, this.resetHistory);
    // Invalidate old probe data before either reflection or diffuse
    // lookup. Smaller jumps refresh each row as its turn comes around.
    if (this.ddgiReset) { this.ddgi.reset(enc); this.ddgiReset = false; }
    const latest = 1 - this.post.flip;
    this.clouds.run(enc);
    this.ssr.run(enc, latest, this.resetHistory, cut, view.pos, this.wetness, this.sunSin);
    // the cars' rays, this frame's band of probes, then the light at every pixel (gi.run)
    const traced = !!this.gi.raw && this.ssr.runGI(enc, latest, this.gi.raw);
    if (!this.room) this.ddgi.update(enc, view.pos, this.sunDir);
    this.gi.run(enc, this.resetHistory, traced, latest);
    // (the lighting pass also starts FSR's masks: the composition share of moving reflections, lighting.js)
    drawFullscreen(enc, this.lighting.pipeline, this._litAtt, this.lightGroups[this.ssao.current], 'lighting', [0, 0, 0, 1]);
    // sky, lake, aerial perspective, cloud and froxel light over the lit surfaces
    drawFullscreen(enc, this.lighting.atmoPipeline, this._hdrAtt, this.atmoGroups[this.clouds.parity], 'atmosphere', [0, 0, 0, 1]);
    if (this.onBeforeTransparent) this.onBeforeTransparent(enc, this, view);
    const transparent = this.onTransparent && (this.onTransparent.hasWork?.() ?? true);
    if (transparent || this.mirrors.count) {
      // Glazing, rain and particles blend over the lit scene using read-only scene depth.
      const pass = enc.beginRenderPass({
        // particles also blend their own motion into the velocity target, so TAA and motion blur follow them, and
        // add to FSR's reactive and composition masks (max-blended over what the lighting pass wrote)
        label: 'transparent', colorAttachments: this._transColorAtt,
        depthStencilAttachment: this._transDepthAtt,
      });
      // (the mirrors first: the cabin's glazing lies between the eye and them)
      this.mirrors.composite(pass, this);
      if (transparent) this.onTransparent(pass, this);
      pass.end();
    }
    this.post.update(this.sunSin, dt, this._cars()?.interior >= 0);
    if (this.post.motionBlur) this.post.spin(this._cars(), view.pos, vd[V.venue + 3] / 60 / Math.max(dt, 1 / 400));
    this.post.heat.on = this.post.lens; this.post.heat.commit(view.pos[0], view.pos[1], view.pos[2], this.time);
    if (this.post.aa === 'fsr') this.post.fsr.update(this.near, this.fsrPhases, this.resetHistory, jx, jy);
    this.post.run(enc, gpu.context.getCurrentTexture().createView(), refreshSky);
    d.queue.submit([enc.finish()]);
    this.post.collect();
    if (this.profiler && this.profile) this.profiler.collect();
    this.resetHistory = false;
  }
}

export { Renderer };
