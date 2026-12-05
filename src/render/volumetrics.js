// Volumetric light: single scattering through the evening haze and ground mist, in a camera-aligned froxel grid.
// A compute pass fills each froxel with in-scattered sun light (shadowed by the cascades, the terrain horizon map and
// the cloud-shadow map) and with the floodlights and headlamps, blends it with the reprojected previous frame
// (jittered in depth, so the history integrates the slice), then a second pass integrates the grid front to back.
// The lighting pass reads the result with one trilinear tap: radiance added in rgb, transmittance in a.
import { gpu, texture, uniformBuffer, sampler, bindGroup, computePassPipeline, dispatch2D } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_BRDF, WGSL_VIEW_RAY, halton } from './common.js';
import { WGSL_SHADOW_U, WGSL_SHADOW_TAP } from './shadows.js';
import { WGSL_ATMO, WGSL_SUN_AT, WGSL_SKY_RAD } from './atmosphere.js';
import { WGSL_FAR_U, WGSL_TERRAIN_SUN } from './farfield.js';
import { WGSL_LIGHTS, LIGHTS_PER_CELL } from './lights.js';
import { WGSL_CLOUD_U, WGSL_CLOUD_SHADOW } from './clouds.js';
import { WGSL_MIST } from './airflow.js';

const WGSL_VOL_U = /* wgsl */`
struct VolU {
  grid: vec4f,      // x, y, z froxel counts, w enabled
  depth: vec4f,     // x near (m), y far, z log(far / near), w history weight of the new frame
  medium: vec4f,    // x haze scale (x the height fog), y mist density (1/m), z mist height (m), w sun anisotropy
  jitter: vec4f,    // xy cell jitter, z depth jitter (0..1), w reset
  noise: vec4f,     // xyz noise drift (m), w noise strength
  valley: vec4f,    // morning valley fog: x extinction in the bank (1/m), y valley floor (world y), z bank depth (m)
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
@group(0) @binding(20) var irrCube: texture_cube<f32>;
@group(0) @binding(21) var skyTex: texture_2d<f32>;
${WGSL_VIEW_RAY}
${WGSL_SHADOW_TAP}
${WGSL_FAR_U}
${WGSL_TERRAIN_SUN}
${WGSL_SUN_AT}
${WGSL_SKY_RAD}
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
  // ---- medium. The haze is already in the picture twice over: the sky-view LUT integrates it for the sky and the
  // lighting pass's applyFog for every surface, both as if all of it stood in sunlight. So the grid does not add the
  // haze again (at twenty times its density it did: an aureole three to five times the clear sky's around the sun, a
  // grey disc 20 degrees across, where the sky model alone follows the indicatrix of the CIE standard clear sky of
  // low turbidity, Kittler, Perez & Darula 1998 / CIE S 011, to within 20 per cent from 5 to 45 degrees off the sun:
  // measured at a sun 66 degrees up, 4.9 / 3.6 / 1.9 / 1.3 times the radiance 45 degrees off at 5 / 10 / 20 / 30
  // degrees, against the indicatrix's 4.4 / 3.5 / 2.3 / 1.6; with the grid's haze added, 11 times at 10). What the grid
  // holds of it is what those two cannot know: its shadows. A froxel of haze that the terrain, the cascades or the
  // venue shade does not scatter the sun's share of the light applyFog gave it, so that share is taken back here
  // (a negative in-scatter), and the shafts are the haze's own, as bright as the aerial perspective around them
  // (the same participating medium for the sky, the fog and the shafts: Hillaire 2015; Bauer 2019).
  // On top of it: the excess of the haze over the clear day's where the floodlights' cones need it at night
  // (medium.x - 1), and mist pooling over the ground, which neither model has, in full.
  let ground = textureSampleLevel(farPyr, lin, (p.xz - ff.origin) / ff.size, 1.5).r;
  let y0 = max(p.y - view.fog.z, -200.0);
  let sigA = view.fog.x * (exp(-y0 / view.fog.y) + 1.5 * exp(-y0 / 1500.0));     // (applyFog's medium)
  var sig = sigA * max(vu.medium.x - 1.0, 0.0) + vu.medium.y * exp(-max(p.y - ground, 0.0) / vu.medium.z);
  let n = textureSampleLevel(noise3, rep, (p + vu.noise.xyz) / 70.0, 0.0);
  sig *= mix(1.0, sat(n.r * 1.7 - 0.25) * 1.6, vu.noise.w);
  // ---- morning valley fog: after a clear, calm night the ground radiates its heat away, the air above it cools to
  // its dew point and drains downhill, and a bank of radiation fog fills the valley floor up to the inversion a few
  // tens of metres up, flat-topped at a fixed altitude rather than following the ground (Whiteman, "Mountain
  // Meteorology", 2000). Inside it the visibility is a few hundred metres (fog: under 1 km, WMO). Its top undulates
  // with the noise; the grid fades it out over its last 40 per cent so the bank has no edge where the grid ends (the
  // distance fog of the lighting pass does not carry it beyond).
  var sigV = 0.0;
  if (vu.valley.x > 0.0) {
    let top = vu.valley.z * (0.75 + 0.5 * n.g);
    sigV = vu.valley.x * (1.0 - smoothstep(0.55 * top, top, p.y - vu.valley.y)) * mix(0.7, 1.3, n.r)
         * (1.0 - smoothstep(0.6 * vu.depth.y, vu.depth.y, zv));
  }
  // ---- light
  var Lin = vec3f(0.0); var Lst = vec3f(0.0);
  var shade = vec3f(0.0);
  let L = view.sunDir.xyz;
  let sunE = sunAtAlt(p.y);
  if (luma(sunE) > 0.5) {
    let c = dot(rd, L);
    // (droplets and the larger haze particles: a strong forward peak and a weaker broad lobe)
    let ph = 0.7 * hg(c, vu.medium.w) + 0.3 * hg(c, 0.2);
    let vis = volSun(p);
    Lin += sunE * (vis * cloudShadow(p) * ph);
    // the clear haze's light that this froxel, in shadow, does not scatter: applyFog's mist colour and its sun's
    // share (the same expressions; the clouds' shadow it already takes itself, from the crepuscular-ray term), none
    // of it under a closed deck, which leaves no beam
    let hd = normalize(vec3f(rd.x, max(rd.y, 0.0) * 0.4 + 0.012, rd.z));
    let toward = smoothstep(0.0, 1.0, c);
    shade = skyRad(hd) * ((0.55 + 0.35 * toward) * (1.0 - vis) * (1.0 - cu.extra.z) * sigA);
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
        Lst += addLamp(staticLights[lid], p, rd, level);
      }
    }
  }
  var Ldyn = vec3f(0.0);
  var dynNear = 0.0;
  let nd = i32(lightU.head2.x);
  for (var i = 0; i < nd; i++) {
    Ldyn += addLamp(lightU.dyn[i], p, rd, 1.0);
    dynNear = max(dynNear, 1.0 - smoothstep(8.0, 20.0, distance(lightU.dyn[i].pos.xyz, p)));
  }
  // the fog bank also scatters the light of the sky and of the ground below it (the irradiance probe holds E / pi,
  // the mean radiance over each hemisphere; isotropic scattering of both halves of the sphere)
  var amb = vec3f(0.0);
  if (sigV > 0.0) {
    amb = 0.5 * (textureSampleLevel(irrCube, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb + textureSampleLevel(irrCube, lin, vec3f(0.0, -1.0, 0.0), 0.0).rgb);
  }
  let sigT = sig + sigV;
  // (the lamps light the clear haze as well: neither the sky model nor applyFog holds their light)
  var cur = vec4f(Lin * sigT + (Lst + Ldyn) * (sigT + sigA) + amb * sigV - shade, sigT);
  // ---- temporal: reproject the froxel centre into last frame's grid. The history converges the depth jitter; where
  // the light of a moving car's lamps dominates, the history holds its last position, so the new frame weighs more
  // there (Hillaire, "Physically Based and Unified Volumetric Rendering in Frostbite", SIGGRAPH 2015: temporal
  // reprojection leaks moving lights). At 80 m/s the lit cone then trails by about one frame instead of eight. Where
  // the history is far brighter than the new frame (a lamp has moved on: more than the depth jitter's own spread),
  // it is let go as fast.
  let pc = view.camPos.xyz + viewRayUV((vec2f(id.xy) + 0.5) / g.xy, vec2f(0.0)) * sliceZ(f32(id.z) + 0.5);
  let prev = view.prevViewProjNJ * vec4f(pc, 1.0);
  if (prev.w > 0.0 && vu.jitter.w < 0.5) {
    let puv = ndcToUv(prev.xy / prev.w);
    let pz = log(max(prev.w, 1e-3) / vu.depth.x) / vu.depth.z;
    if (all(puv > vec2f(0.0)) && all(puv < vec2f(1.0)) && pz > 0.0 && pz < 1.0) {
      let h = textureSampleLevel(histTex, lin, vec3f(puv, pz), 0.0);
      let dynShare = luma(Ldyn) / max(luma(Lin + Lst + Ldyn), 1e-12);
      // (only without sun shafts, whose shadow edges the depth jitter moves from frame to frame; and only within
      // 8 to 20 m of a moving lamp, where the volume it leaves behind lies. A lamp moves a metre or two a frame and its
      // beam farther out shifts by little more, so beyond that the history is not the lamp's. Elsewhere the depth
      // jitter alone swings a froxel's light by far more than this test allows near a floodlight's head, where the
      // light falls as the square of the distance, and at the sharp edge of its cone close to the lamp: ungated, the
      // test let the history go there whenever any headlamp burned anywhere on the circuit, so the halo around a lamp
      // head and the near edges of the floodlights' cones followed the jitter from frame to frame.)
      let left = select(0.0, smoothstep(0.6, 0.9, 1.0 - luma(cur.rgb) / max(luma(h.rgb), 1e-12)) * dynNear, nd > 0 && luma(sunE) <= 0.5);
      cur = mix(h, cur, max(mix(vu.depth.w, 0.6, dynShare), 0.6 * left));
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
// the lit spray mist, tyre smoke and dust of particles.js (WGSL_MIST), and the mist's own transmittance for FSR's
// reactive mask
@group(0) @binding(4) var mistNear: texture_3d<f32>;
@group(0) @binding(5) var mistFar: texture_3d<f32>;
@group(0) @binding(6) var<uniform> mu: MistU;
@group(0) @binding(7) var mistRep: sampler;
@group(0) @binding(8) var mistLin: sampler;
@group(0) @binding(9) var mistTOut: texture_storage_3d<r32float, write>;
${WGSL_VIEW_RAY}
${WGSL_MIST}
@compute @workgroup_size(8, 8) fn integrate(@builtin(global_invocation_id) id: vec3u) {
  let g = vu.grid.xyz;
  if (f32(id.x) >= g.x || f32(id.y) >= g.y) { return; }
  let rayLen = length(viewRayUV((vec2f(id.xy) + 0.5) / g.xy, vec2f(0.0)));
  var acc = vec3f(0.0); var T = 1.0;
  var z0 = vu.depth.x;
  let nz = i32(g.z);
  let rayU = viewRayUV((vec2f(id.xy) + 0.5) / g.xy, vec2f(0.0));
  var Tm = 1.0;
  for (var z = 0; z < nz; z++) {
    let z1 = vu.depth.x * exp(f32(z + 1) / g.z * vu.depth.z);
    var s = textureLoad(scatTex, vec3i(vec2i(id.xy), z), 0);
    let ds = (z1 - z0) * rayLen;
    // The mist is sampled where the slice lies, not jittered nor kept from frame to frame (it moves with the air, and
    // the history would trail it): a slice deeper than the mist's half-metre cells takes up to eight samples.
    if (mu.near.w + mu.far.w > 0.5) {
      let nm = clamp(i32(ceil(ds / 0.5)), 1, 8);
      var m = vec4f(0.0);
      for (var k = 0; k < nm; k++) { m += mistAt(view.camPos.xyz + rayU * mix(z0, z1, (f32(k) + 0.5) / f32(nm))); }
      m /= f32(nm);
      s += m;
      Tm *= exp(-m.a * ds);
      textureStore(mistTOut, vec3i(vec2i(id.xy), z), vec4f(Tm, 0.0, 0.0, 0.0));
    } else { textureStore(mistTOut, vec3i(vec2i(id.xy), z), vec4f(1.0, 0.0, 0.0, 0.0)); }
    let tr = exp(-s.a * ds);
    // (in clear air, where the grid holds only the shade of the haze and no medium of its own, the step's source
    // integrates over its length: (1 - tr) / sigma loses all its digits as sigma goes to zero)
    acc += T * s.rgb * select((1.0 - tr) / max(s.a, 1e-9), ds, s.a * ds < 1e-3);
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
    // the haze as a multiple of the clear day's (applyFog's medium; the grid adds only the excess, see INJECT_CS):
    // by day the clear haze itself, whose shafts are its shadows; under the floodlights a damper night air, for
    // visible cones without greying out the sky
    this.haze = 1.0;
    this.hazeNight = 6.0;
    this.mistDay = 0.0001; this.mistNight = 0.0002; this.mistHeight = 28;   // (a clear night: a veil, not a fog bank)
    this.anisotropy = 0.85;
    this.noise = 0.6;
    // morning valley fog (see INJECT_CS): how developed it is (0..1, from setClock / setWeather), the altitude of the
    // valley floor it fills (world y: the lake's surface), its extinction (1/m: visibility 3 / 6e-3 = 500 m) and depth
    this.valleyFog = 0; this.valleyFloor = 0; this.valleyDensity = 6e-3; this.valleyDepth = 45;
    this._clock = 0; this._weather = 'clear';
    this.frame = 0;
    this.data = new Float32Array(24);
    this.drift = [0, 0, 0];
    this.version = 0;
  }

  get enabled() { return this.quality !== 'low'; }

  // The race's time (the evening scale of main.js setEvening; below -2 the clock, solar hours - 24) and the weather
  // set how far the valley fog has developed. Radiation fog forms in the small hours under a clear sky, is densest
  // around sunrise and burns off as the sun warms the ground, thinning from about 07:30 and gone by about 10:00
  // (Whiteman 2000); rain mixes the air and leaves none, while the clear, still night after rain ('drying', wet
  // ground) is the classic case.
  setClock(t) { this._clock = t; this._valley(); }
  setWeather(w) { this._weather = w; this._valley(); }
  _valley() {
    const h = this._clock < -2 ? this._clock + 24 : -1;
    const s = (a, b, x) => { const k = Math.min(Math.max((x - a) / (b - a), 0), 1); return k * k * (3 - 2 * k); };
    this.valleyFog = this._weather === 'rain' || h < 0 ? 0 : s(2, 5, h) * (1 - s(7.5, 10, h));
  }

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
      for (const t of [this.scat, this.hist, this.integ, this.mistT]) t.destroy();
      this.scat = this.hist = this.integ = this.mistT = this.mistTView = null;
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
    this.mistT = texture('vol-mist-t', 'r32float', gx, gy, { layers: gz, dimension: '3d', usage: U.STORAGE_BINDING | U.TEXTURE_BINDING });
    this.mistTView = this.mistT.createView({ dimension: '3d' });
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
    const M = this.mist || this._noMist();
    this.groups = views.map((out, i) => ({
      inject: bindGroup(this.pInject, 0, [
        res.viewUbo, this.ubo, res.shadows.ubo, res.shadows.arrayView, sampler('shadow'),
        Ff.ubo, Ff.horizonView, Ff.pyrView, lin, Li.ubo, Li.staticBuf, Li.cellBuf,
        C.detailView, sampler('linearRepeat'), views[1 - i], out,
        C.ubo, C.shadowView, A.ubo, A.transTex, A.irrView, A.skyTex,
      ]),
      integrate: bindGroup(this.pIntegrate, 0, [res.viewUbo, this.ubo, out, this.integView, M.near, M.far, M.ubo, sampler('linearRepeat'), lin, this.mistTView]),
    }));
  }

  // The lit mist, smoke and dust of particles.js: { near, far: 3D texture views, ubo: MistU }; without it, empty ones.
  setMist(m) { this.mist = m; if (this.res) this.bind(this.res); }
  _noMist() {
    if (!this._none) {
      const v = texture('vol-mist-none', 'rgba16float', 1, 1, { layers: 1, dimension: '3d', usage: GPUTextureUsage.TEXTURE_BINDING }).createView({ dimension: '3d' });
      this._none = { near: v, far: v, ubo: uniformBuffer('vol-mist-none', 32) };
    }
    return this._none;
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
    // (as it burns off, the bank thins and its top lifts a little)
    const vf = this.valleyFog;
    u.set([this.valleyDensity * vf, this.valleyFloor, this.valleyDepth * (1 + 0.4 * (1 - vf)), 0], 20);
    gpu.device.queue.writeBuffer(this.ubo, 0, u);
  }

  run(enc) {
    // (work that must follow the shadows and precede the froxels: the particles' air, simulation and lit grids)
    if (this.pre) this.pre(enc);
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
