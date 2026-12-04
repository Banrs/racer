// Volumetric light: single scattering through the evening haze and ground mist, in a camera-aligned froxel grid.
// A compute pass fills each froxel with in-scattered sun light (shadowed by the cascades, the terrain horizon map and
// the cloud-shadow map) and with the floodlights and headlamps, blends it with the reprojected previous frame
// (jittered in depth, so the history integrates the slice), then a second pass integrates the grid front to back.
// The lighting pass reads the result with one trilinear tap: radiance added in rgb, transmittance in a.
import { gpu, texture, uniformBuffer, sampler, bindGroup, computePassPipeline, dispatch2D } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_BRDF, WGSL_VIEW_RAY, halton } from './common.js';
import { WGSL_SHADOW_U, WGSL_SHADOW_TAP } from './shadows.js';
import { WGSL_ATMO, WGSL_SUN_AT } from './atmosphere.js';
import { WGSL_FAR_U, WGSL_TERRAIN_SUN } from './farfield.js';
import { WGSL_LIGHTS, LIGHTS_PER_CELL } from './lights.js';
import { WGSL_CLOUD_U, WGSL_CLOUD_SHADOW } from './clouds.js';

const WGSL_VOL_U = /* wgsl */`
struct VolU {
  grid: vec4f,      // x, y, z froxel counts, w enabled
  depth: vec4f,     // x near (m), y far, z log(far / near), w history weight of the new frame
  medium: vec4f,    // x haze scale (x the height fog), y mist density (1/m), z mist height (m), w sun anisotropy
  jitter: vec4f,    // xy cell jitter, z depth jitter (0..1), w reset
  noise: vec4f,     // xyz noise drift (m), w noise strength
}`;

// Lighting-pass lookup. Expects vu (VolU), volTex (texture_3d), lin. uv: un-jittered screen uv, z: view depth (m).
const WGSL_VOL_APPLY = /* wgsl */`
fn volumetricAt(uv: vec2f, z: f32) -> vec4f {
  if (vu.grid.w < 0.5) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let s = log(max(z, vu.depth.x) / vu.depth.x) / vu.depth.z;
  let w = sat(s - 0.5 / vu.grid.z);
  let v = textureSampleLevel(volTex, lin, vec3f(uv, w), 0.0);
  // fade in over the first slice (the grid starts at the near distance)
  return mix(vec4f(0.0, 0.0, 0.0, 1.0), v, sat(s * vu.grid.z));
}`;

const INJECT_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_ATMO}
${WGSL_VOL_U}
${WGSL_CLOUD_U}
${WGSL_BRDF}
${WGSL_SHADOW_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> vu: VolU;
@group(0) @binding(2) var<uniform> shadowU: ShadowU;
@group(0) @binding(3) var shadowTex: texture_depth_2d_array;
@group(0) @binding(4) var shadowCmp: sampler_comparison;
@group(0) @binding(5) var<uniform> ff: FarU;
@group(0) @binding(6) var horizonTex: texture_2d<f32>;
@group(0) @binding(7) var farPyr: texture_2d<f32>;
@group(0) @binding(8) var lin: sampler;
@group(0) @binding(9) var<uniform> lightU: LightU;
@group(0) @binding(10) var<storage, read> staticLights: array<Light>;
@group(0) @binding(11) var<storage, read> lightCells: array<vec4u>;
@group(0) @binding(12) var noise3: texture_3d<f32>;
@group(0) @binding(13) var rep: sampler;
@group(0) @binding(14) var histTex: texture_3d<f32>;
@group(0) @binding(15) var outTex: texture_storage_3d<rgba16float, write>;
@group(0) @binding(16) var<uniform> cu: CloudU;
@group(0) @binding(17) var cloudShadowTex: texture_2d<f32>;
@group(0) @binding(18) var<uniform> au: AtmoU;
@group(0) @binding(19) var transTex: texture_2d<f32>;
${WGSL_VIEW_RAY}
${WGSL_SHADOW_TAP}
${WGSL_FAR_U}
${WGSL_TERRAIN_SUN}
${WGSL_SUN_AT}
${WGSL_LIGHTS}
${WGSL_CLOUD_SHADOW}
fn sliceZ(s: f32) -> f32 { return vu.depth.x * exp(s / vu.grid.z * vu.depth.z); }
// one hardware-filtered tap per froxel; the depth jitter and the history do the rest of the filtering
fn volSun(p: vec3f) -> f32 {
  let ts = terrainSun(p);
  if (view.sunDir.w < 0.5 || ts.y < 0.002) { return ts.x; }
  let st = shadowTap(p, vec3f(0.0, 0.0, 1.5));
  return select(ts.x, ts.y * st.x, st.y > 0.5);
}
fn lampPhase(Ld: vec3f, rd: vec3f) -> f32 { let c = dot(Ld, rd); return 0.6 * hg(c, 0.55) + 0.4 * hg(c, -0.15); }
fn addLamp(l: Light, p: vec3f, rd: vec3f, scale: f32) -> vec3f {
  let d3 = l.pos.xyz - p;
  let e = lightIrradiance(l, d3, dot(d3, d3), 1.0);
  if (all(e <= vec3f(0.0))) { return vec3f(0.0); }
  return e * (scale * lampPhase(normalize(d3), rd));
}
@compute @workgroup_size(4, 4, 4) fn inject(@builtin(global_invocation_id) id: vec3u) {
  let g = vu.grid.xyz;
  if (f32(id.x) >= g.x || f32(id.y) >= g.y || f32(id.z) >= g.z) { return; }
  let fuv = (vec2f(id.xy) + 0.5 + vu.jitter.xy) / g.xy;
  let zv = sliceZ(f32(id.z) + vu.jitter.z);
  let rayU = viewRayUV(fuv, vec2f(0.0));
  let p = view.camPos.xyz + rayU * zv;
  let rd = normalize(rayU);
  // ---- medium: the height fog the lighting pass already applies, scaled, plus mist pooling over the ground
  let ground = textureSampleLevel(farPyr, lin, (p.xz - ff.origin) / ff.size, 1.5).r;
  var sig = view.fog.x * vu.medium.x * exp(-(p.y - view.fog.z) / view.fog.y)
          + vu.medium.y * exp(-max(p.y - ground, 0.0) / vu.medium.z);
  let n = textureSampleLevel(noise3, rep, (p + vu.noise.xyz) / 70.0, 0.0);
  sig *= mix(1.0, sat(n.r * 1.7 - 0.25) * 1.6, vu.noise.w);
  // ---- light
  var Lin = vec3f(0.0);
  let L = view.sunDir.xyz;
  let sunE = sunAtAlt(p.y);
  if (luma(sunE) > 0.5) {
    let c = dot(rd, L);
    let ph = 0.7 * hg(c, vu.medium.w) + 0.3 * hg(c, 0.2);
    Lin += sunE * (volSun(p) * cloudShadow(p) * ph);
  }
  let level = lightU.head2.y;
  if (level > 0.0) {
    let dim = i32(lightU.head.w);
    let cc = vec2i(floor((p.xz - lightU.head.xy) / lightU.head.z));
    if (cc.x >= 0 && cc.y >= 0 && cc.x < dim && cc.y < dim) {
      let cell = lightCells[(cc.y * dim + cc.x) * ${LIGHTS_PER_CELL / 8}];       // the strongest eight of the cell
      for (var k = 0u; k < 8u; k++) {
        let lid = (cell[k >> 1u] >> ((k & 1u) * 16u)) & 0xffffu;
        if (lid == 0xffffu) { break; }
        Lin += addLamp(staticLights[lid], p, rd, level);
      }
    }
  }
  let nd = i32(lightU.head2.x);
  for (var i = 0; i < nd; i++) { Lin += addLamp(lightU.dyn[i], p, rd, 1.0); }
  var cur = vec4f(Lin * sig, sig);
  // ---- temporal: reproject the froxel centre into last frame's grid
  let pc = view.camPos.xyz + viewRayUV((vec2f(id.xy) + 0.5) / g.xy, vec2f(0.0)) * sliceZ(f32(id.z) + 0.5);
  let prev = view.prevViewProjNJ * vec4f(pc, 1.0);
  if (prev.w > 0.0 && vu.jitter.w < 0.5) {
    let puv = ndcToUv(prev.xy / prev.w);
    let pz = log(max(prev.w, 1e-3) / vu.depth.x) / vu.depth.z;
    if (all(puv > vec2f(0.0)) && all(puv < vec2f(1.0)) && pz > 0.0 && pz < 1.0) {
      let h = textureSampleLevel(histTex, lin, vec3f(puv, pz), 0.0);
      cur = mix(h, cur, vu.depth.w);
    }
  }
  textureStore(outTex, id, min(finite4(cur, vec4f(0.0)), vec4f(6.0e4)));
}`;

const INTEGRATE_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_VOL_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> vu: VolU;
@group(0) @binding(2) var scatTex: texture_3d<f32>;
@group(0) @binding(3) var outTex: texture_storage_3d<rgba16float, write>;
${WGSL_VIEW_RAY}
@compute @workgroup_size(8, 8) fn integrate(@builtin(global_invocation_id) id: vec3u) {
  let g = vu.grid.xyz;
  if (f32(id.x) >= g.x || f32(id.y) >= g.y) { return; }
  let rayLen = length(viewRayUV((vec2f(id.xy) + 0.5) / g.xy, vec2f(0.0)));
  var acc = vec3f(0.0); var T = 1.0;
  var z0 = vu.depth.x;
  let nz = i32(g.z);
  for (var z = 0; z < nz; z++) {
    let z1 = vu.depth.x * exp(f32(z + 1) / g.z * vu.depth.z);
    let s = textureLoad(scatTex, vec3i(vec2i(id.xy), z), 0);
    let ds = (z1 - z0) * rayLen;
    let tr = exp(-s.a * ds);
    acc += T * s.rgb * (1.0 - tr) / max(s.a, 1e-9);
    T *= tr;
    textureStore(outTex, vec3i(vec2i(id.xy), z), vec4f(acc, T));
    z0 = z1;
  }
}`;

const GRIDS = { medium: [96, 54, 48], high: [160, 90, 64], ultra: [320, 180, 128] };

class Volumetrics {
  constructor() {
    this.quality = 'high';
    this.near = 0.8; this.far = 600;
    this.haze = 20.0;               // x the height fog density, by day (sun shafts)
    this.hazeNight = 8.0;           // under the floodlights: visible cones without greying out the sky
    this.mistDay = 0.0001; this.mistNight = 0.0004; this.mistHeight = 28;
    this.anisotropy = 0.85;
    this.noise = 0.6;
    this.frame = 0;
    this.data = new Float32Array(20);
    this.drift = [0, 0, 0];
    this.version = 0;
  }

  get enabled() { return this.quality !== 'low'; }

  async init() {
    this.ubo = uniformBuffer('volumetrics', this.data.byteLength);
    this._dummyView = texture('vol-dummy', 'rgba16float', 1, 1, { layers: 1, dimension: '3d', usage: GPUTextureUsage.TEXTURE_BINDING }).createView({ dimension: '3d' });
    [this.pInject, this.pIntegrate] = await Promise.all([
      computePassPipeline('vol-inject', INJECT_CS, 'inject'),
      computePassPipeline('vol-integrate', INTEGRATE_CS, 'integrate'),
    ]);
    this._alloc();
  }

  // the froxel grid of the current quality, null when off
  get _gridSize() { return this.enabled ? GRIDS[this.quality] || GRIDS.high : null; }

  setQuality(q) {
    const old = this._gridSize;
    this.quality = q === 'auto' ? 'high' : q;
    if (this._gridSize !== old) this._alloc();
  }

  _alloc() {
    if (this.scat) {
      for (const t of [this.scat, this.hist, this.integ]) t.destroy();
      this.scat = this.hist = this.integ = null;
      this.scatterViews = this.groups = null;
    }
    if (!this.enabled) {
      this.grid = [1, 1, 1];
      this.integView = this._dummyView;
      this.reset = true;
      this.version++;
      return;
    }
    const [gx, gy, gz] = this.grid = this._gridSize;
    const U = GPUTextureUsage;
    const mk = (label, usage) => texture(label, 'rgba16float', gx, gy, { layers: gz, dimension: '3d', usage });
    this.scat = mk('vol-scatter', U.STORAGE_BINDING | U.TEXTURE_BINDING);
    this.hist = mk('vol-history', U.STORAGE_BINDING | U.TEXTURE_BINDING);
    this.scatterViews = [this.scat.createView(), this.hist.createView()];
    this.writeIndex = 0;
    this.integ = mk('vol-integrated', U.STORAGE_BINDING | U.TEXTURE_BINDING);
    this.integView = this.integ.createView({ dimension: '3d' });
    this.reset = true;
    this.version++;
    if (this.res) this.bind(this.res);
  }

  // res: { viewUbo, shadows, farfield, lights, clouds, atmosphere }
  bind(res) {
    this.res = res;
    if (!this.scat) return;
    const lin = sampler('linear'), Ff = res.farfield, Li = res.lights, C = res.clouds, A = res.atmosphere;
    const views = this.scatterViews;
    this.groups = views.map((out, i) => ({
      inject: bindGroup(this.pInject, 0, [
        res.viewUbo, this.ubo, res.shadows.ubo, res.shadows.arrayView, sampler('shadow'),
        Ff.ubo, Ff.horizonView, Ff.pyrView, lin, Li.ubo, Li.staticBuf, Li.cellBuf,
        C.detailView, sampler('linearRepeat'), views[1 - i], out,
        C.ubo, C.shadowView, A.ubo, A.transTex,
      ]),
      integrate: bindGroup(this.pIntegrate, 0, [res.viewUbo, this.ubo, out, this.integView]),
    }));
  }

  // night: 0 by day .. 1 when the floodlights are full on
  prepare(night, dt, reset) {
    this.frame++;
    if (reset) this.reset = true;
    const [gx, gy, gz] = this.grid, u = this.data;
    const i = (this.frame % 16) + 1;
    this.drift[0] += 0.82 * 1.6 * dt; this.drift[1] += 0.35 * dt; this.drift[2] += 0.57 * 1.6 * dt;
    const mist = this.mistDay + (this.mistNight - this.mistDay) * night;
    u.set([gx, gy, gz, this.enabled ? 1 : 0], 0);
    u.set([this.near, this.far, Math.log(this.far / this.near), 0.12], 4);
    u.set([this.haze + (this.hazeNight - this.haze) * night, mist, this.mistHeight, this.anisotropy], 8);
    u.set([(halton(i, 3) - 0.5) * 0.9, (halton(i, 5) - 0.5) * 0.9, halton(i, 2), this.reset ? 1 : 0], 12);
    u.set([this.drift[0], this.drift[1], this.drift[2], this.noise], 16);
    gpu.device.queue.writeBuffer(this.ubo, 0, u);
  }

  run(enc) {
    if (!this.enabled || !this.groups) return;
    const group = this.groups[this.writeIndex];
    const [gx, gy, gz] = this.grid;
    let c = enc.beginComputePass({ label: 'vol-inject' });
    c.setPipeline(this.pInject); c.setBindGroup(0, group.inject); c.dispatchWorkgroups(Math.ceil(gx / 4), Math.ceil(gy / 4), Math.ceil(gz / 4));
    c.end();
    c = enc.beginComputePass({ label: 'vol-integrate' });
    dispatch2D(c, this.pIntegrate, group.integrate, gx, gy);
    c.end();
    this.writeIndex = 1 - this.writeIndex;
    this.reset = false;
  }
}

export { WGSL_VOL_U, WGSL_VOL_APPLY, Volumetrics };
