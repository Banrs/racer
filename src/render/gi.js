// Indirect light: one bounce, per pixel at half resolution, from the surfaces on screen and from the ground.
//
// Every ray first walks the depth buffer (a short screen-space march): where it meets a surface on screen, that
// surface's light comes from the previous resolved frame (a sunlit wall lights the road at its foot, a red kerb
// tints a car's flank, the floor of a grandstand takes the light of its sunlit seats). The sky that such a surface
// hides is already gone from the ambient through the occlusion passes, so this is the light that replaces it.
// What the march does not meet, below the horizon, is the ground (below):
//
// WebGPU has no hardware ray tracing, and a probe volume either leaks through the thin roofs and walls of a circuit
// or needs a voxel scene we do not have. What a racing circuit's shade mostly lacks is light bounced off the sunlit
// (or floodlit) ground: under grandstand roofs, on walls and barriers beside the track, on car flanks, under trees.
// So every pixel shoots a few cosine-distributed rays into its lower hemisphere and intersects them with the local
// ground plane (the terrain height under the pixel). Where the hit point is visible on screen, its radiance comes
// from the previous resolved frame (true colour bleeding: red kerbs, green verges, lamp-lit asphalt at night);
// elsewhere the ground is shaded analytically: an average albedo lit by the sun through the shadow cascades (so the
// bounce respects the shadows of roofs, stands and trees) plus the sky. The upper hemisphere stays with the sky
// irradiance probe, which no longer contains a stand-in ground. A temporal/spatial denoiser makes it stable.
// Output (half resolution): rgb = ground-bounce irradiance / pi, a = view depth (0 where not computed).
import { gpu, texture, uniformBuffer, sampler, bindGroup, computePassPipeline, dispatch2D, clearTextures } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_VIEW_RAY, WGSL_TEMPORAL } from './common.js';
import { WGSL_SHADOW_U, WGSL_SHADOW_TAP } from './shadows.js';

const WGSL_GI_U = /* wgsl */`
struct GiU {
  p0: vec4f,       // x = rays per pixel, y = max ray length (m), z = temporal blend (1 = none), w = ground albedo scale
  p1: vec4f,       // x = screen march length (m), y = march steps, z = history clamp (sigmas), w = unused
  near: vec4f,     // xy = near height map origin (world xz), z = near map size (m), w = resolution
}`;

const TRACE_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_GI_U}
${WGSL_SHADOW_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> gu: GiU;
@group(0) @binding(2) var gDepth: texture_depth_2d;
@group(0) @binding(3) var gNormal: texture_2d<f32>;
@group(0) @binding(4) var prevColor: texture_2d<f32>;
@group(0) @binding(5) var lin: sampler;
@group(0) @binding(6) var<uniform> shadowU: ShadowU;
@group(0) @binding(7) var shadowTex: texture_depth_2d_array;
@group(0) @binding(8) var shadowCmp: sampler_comparison;
@group(0) @binding(9) var irrSky: texture_cube<f32>;
@group(0) @binding(10) var heightNear: texture_2d<f32>;
@group(0) @binding(11) var outTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var velPrevTex: texture_2d<f32>;    // prevColor's own motion vectors (the TAA writes both)
${WGSL_VIEW_RAY}
${WGSL_SHADOW_TAP}

fn groundHeight(xz: vec2f) -> f32 {
  let uv = (xz - gu.near.xy) / gu.near.z;
  let res = i32(gu.near.w);
  let t = clamp(vec2i(uv * gu.near.w), vec2i(0), vec2i(res - 1));
  return textureLoad(heightNear, t, 0).r;
}
// one comparison tap in the finest cascade that holds the point (bilinear PCF from the sampler)
fn sunTap(q: vec3f) -> f32 {
  if (view.sunDir.w < 0.5) { return 0.0; }
  return shadowTap(q, vec3f(1.0, 2.0, 0.0)).x;
}
// light last frame at a surface the march found on screen, at full-resolution pixel px of view depth zs
fn hitRadiance(px: vec2i, zs: f32) -> vec4f {
  let qh = view.camPos.xyz + viewRay((vec2f(px) + 0.5) / view.size.xy) * zs;
  let pc = view.prevViewProjNJ * vec4f(qh, 1.0);
  if (pc.w <= 0.0) { return vec4f(0.0, 0.0, 0.0, -1.0); }
  let pu = ndcToUv(pc.xy / pc.w);
  if (any(pu <= vec2f(0.0)) || any(pu >= vec2f(1.0))) { return vec4f(0.0, 0.0, 0.0, -1.0); }
  var Lh = textureSampleLevel(prevColor, lin, pu, 0.0).rgb;
  // keep lamp glare and sun glints from turning into fireflies
  Lh *= min(1.0, 4.0 / max(luma(Lh) * view.sunColor.w, 1e-6));
  return vec4f(Lh, 1.0);
}
// Walks the ray p + w t (0 < t < maxT) through the depth buffer, quadratically spaced steps. a = 1 and the radiance
// where it meets a surface, 0 where it ran its length unblocked, -1 where it left the screen first (unknown).
fn screenMarch(p: vec3f, w: vec3f, maxT: f32, jit: f32, full: vec2i) -> vec4f {
  let n = i32(gu.p1.y);
  for (var i = 0; i < n; i++) {
    let s = (f32(i) + jit) / f32(n);
    let t = maxT * s * s + 0.04;
    let c = view.viewProjNJ * vec4f(p + w * t, 1.0);
    if (c.w <= view.camRight.w) { return vec4f(0.0, 0.0, 0.0, -1.0); }
    let su = ndcToUv(c.xy / c.w);
    if (any(su <= vec2f(0.0)) || any(su >= vec2f(1.0))) { return vec4f(0.0, 0.0, 0.0, -1.0); }
    let px = clamp(vec2i(su * view.size.xy), vec2i(0), full - 1);
    let ds = textureLoad(gDepth, px, 0);
    if (ds <= 0.0) { continue; }
    let zs = view.camRight.w / ds;
    let dz = c.w - zs;                       // > 0: the step lies behind what the screen shows there
    if (dz > 0.02 + t * 0.015 && dz < 0.5 + t * 0.3) { return hitRadiance(px, zs); }
  }
  return vec4f(0.0);
}
@compute @workgroup_size(8, 8) fn trace(@builtin(global_invocation_id) id: vec3u) {
  let od = vec2i(textureDimensions(outTex));
  let q0 = vec2i(id.xy);
  if (q0.x >= od.x || q0.y >= od.y) { return; }
  let full = vec2i(view.size.xy);
  let pix = min(q0 * 2, full - 1);
  let depth = textureLoad(gDepth, pix, 0);
  if (depth <= 0.0) { textureStore(outTex, q0, vec4f(0.0)); return; }
  let zv = view.camRight.w / depth;
  let rayU = viewRay((vec2f(pix) + 0.5) / view.size.xy);
  let p = view.camPos.xyz + rayU * zv;
  let N = octDecode(textureLoad(gNormal, pix, 0).xy);
  // beyond the near height map (distant mountainsides) the lighting pass uses its analytic stand-in
  let nuv = (p.xz - gu.near.xy) / gu.near.z;
  if (zv > 600.0 || any(nuv < vec2f(0.0)) || any(nuv > vec2f(1.0))) { textureStore(outTex, q0, vec4f(0.0)); return; }
  let above = p.y - groundHeight(p.xz);
  // the ground itself (and anything lying on it) takes no light from the ground plane, only from what stands on it
  let onGround = above <= 0.12 || N.y >= 0.97;
  let march = gu.p1.x > 0.0 && zv < 250.0;
  if (onGround && !march) { textureStore(outTex, q0, vec4f(0.0)); return; }
  let ps = p + N * (0.02 + zv * 0.002);
  let jit = hash21(vec2f(q0) * 0.71 + fract(view.camUp.w * 0.381966) * 97.0);
  var sum = vec3f(0.0);
  let n = i32(gu.p0.x);
  // ground lit by the sun (where the cascades let it through) and the sky, seen from above
  let L = view.sunDir.xyz;
  let skyUp = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
  let alb = vec3f(0.11, 0.115, 0.09) * gu.p0.w;
  let onb = orthoBasis(N);
  let r0 = ign(vec2f(q0), view.camUp.w);
  let r1 = hash21(vec2f(q0) * 1.37 + fract(view.camUp.w * 0.618034) * 113.0);
  for (var i = 0; i < n; i++) {
    // stratified cosine-weighted directions, rotated per pixel and per frame
    let u = fract((f32(i) + r0) / f32(n));
    let v = fract(r1 + f32(i) * 0.618034);
    let w = sampleCosHemisphere(onb, u, v);
    let down = w.y <= -0.03 && !onGround;
    let tg = select(1e9, above / max(-w.y, 1e-4), down);
    if (march) {
      let h = screenMarch(ps, w, min(gu.p1.x, tg), fract(jit + f32(i) * 0.754877), full);
      if (h.a > 0.5) { sum += h.rgb; continue; }
    }
    if (!down) { continue; }                                      // open sky: the sky probe's
    let t = tg;
    if (t > gu.p0.y) { sum += alb * skyUp; continue; }            // far away: the ground at large, without sun
    let q = p + w * t;
    var Lg = vec3f(0.0);
    var found = false;
    if (gu.p0.z < 0.999) {
      let c = view.viewProjNJ * vec4f(q, 1.0);
      if (c.w > view.camRight.w) {
        let su = ndcToUv(c.xy / c.w);
        if (all(su > vec2f(0.0)) && all(su < vec2f(1.0))) {
          let ds = textureLoad(gDepth, clamp(vec2i(su * view.size.xy), vec2i(0), full - 1), 0);
          let zs = view.camRight.w / max(ds, 1e-7);
          if (ds > 0.0 && abs(zs - c.w) < c.w * 0.12 + 0.4) {
            let pc = view.prevViewProjNJ * vec4f(q, 1.0);
            if (pc.w > 0.0) {
              let pu = ndcToUv(pc.xy / pc.w);
              // the ground point stands still: last frame must have shown it moving as it does now, not a car that
              // covered it then (that car's colour would otherwise linger as bounce light where it has just left)
              let ps = vec2i(textureDimensions(velPrevTex));
              let vp = textureLoad(velPrevTex, clamp(vec2i(pu * vec2f(ps)), vec2i(0), ps - 1), 0).xy * clamp(view.camFwd.w / max(view.prevDt.x, 1e-4), 0.25, 4.0);
              if (all(pu > vec2f(0.0)) && all(pu < vec2f(1.0)) && prevVelSame(vp, su - pu, view.size.xy)) {
                Lg = textureSampleLevel(prevColor, lin, pu, 0.0).rgb;
                // keep lamp glare and sun glints from turning into fireflies
                Lg *= min(1.0, 4.0 / max(luma(Lg) * view.sunColor.w, 1e-6));
                found = true;
              }
            }
          }
        }
      }
    }
    if (!found) { Lg = alb * (view.sunColor.rgb * max(L.y, 0.0) * sunTap(q) / PI + skyUp); }
    sum += Lg;
  }
  textureStore(outTex, q0, vec4f(sum / f32(max(n, 1)), zv));
}`;

const DENOISE_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_GI_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> gu: GiU;
@group(0) @binding(2) var cur: texture_2d<f32>;
@group(0) @binding(3) var hist: texture_2d<f32>;
@group(0) @binding(4) var velTex: texture_2d<f32>;
@group(0) @binding(5) var outTex: texture_storage_2d<rgba16float, write>;
${WGSL_TEMPORAL}
@compute @workgroup_size(8, 8) fn denoise(@builtin(global_invocation_id) id: vec3u) {
  let od = vec2i(textureDimensions(outTex));
  let q = vec2i(id.xy);
  if (q.x >= od.x || q.y >= od.y) { return; }
  let c0 = textureLoad(cur, q, 0);
  let z = c0.a;
  if (z <= 0.0) { textureStore(outTex, q, vec4f(0.0)); return; }
  var sum = vec3f(0.0); var wsum = 0.0; var m1 = vec3f(0.0); var m2 = vec3f(0.0); var cnt = 0.0;
  for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) {
    let t = textureLoad(cur, clamp(q + vec2i(x, y), vec2i(0), od - 1), 0);
    if (t.a <= 0.0) { continue; }
    let w = exp(-0.3 * f32(x * x + y * y)) / (0.02 + abs(t.a - z) / z * 40.0);
    sum += t.rgb * w; wsum += w;
    if (abs(x) <= 1 && abs(y) <= 1) { m1 += t.rgb; m2 += t.rgb * t.rgb; cnt += 1.0; }
  } }
  var v = sum / max(wsum, 1e-6);
  if (gu.p0.z < 0.999) {
    let rp = reprojectPixel(q, od, 2);
    if (rp.valid) {
      let h = textureLoad(hist, rp.pq, 0);
      let pz = prevDepth(q, od, z, 2);
      if (h.a > 0.0 && abs(h.a - pz) < pz * 0.04) {
        let mean = m1 / max(cnt, 1.0);
        let sig = sqrt(max(m2 / max(cnt, 1.0) - mean * mean, vec3f(0.0)));
        let hv = clamp(h.rgb, mean - sig * gu.p1.z - vec3f(1e-3), mean + sig * gu.p1.z + vec3f(1e-3));
        v = mix(hv, v, mix(gu.p0.z, 0.4, sat(rp.speed * dtScale60() / 30.0)));
      }
    }
  }
  textureStore(outTex, q, vec4f(hdr3(max(v, vec3f(0.0))), z));
}`;

// Edge-aware spread after the temporal pass (a-trous, taps two texels apart): the history keeps the unspread result,
// the lighting pass reads this one. Weights fall with the depth and normal difference to the centre.
const BLUR_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var gNormal: texture_2d<f32>;
@group(0) @binding(3) var outTex: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn blur(@builtin(global_invocation_id) id: vec3u) {
  let od = vec2i(textureDimensions(outTex));
  let q = vec2i(id.xy);
  if (q.x >= od.x || q.y >= od.y) { return; }
  let c0 = textureLoad(src, q, 0);
  let z = c0.a;
  if (z <= 0.0) { textureStore(outTex, q, c0); return; }
  let full = vec2i(view.size.xy) - 1;
  let n0 = octDecode(textureLoad(gNormal, min(q * 2, full), 0).xy);
  var sum = vec3f(0.0); var wsum = 0.0;
  for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) {
    let p = clamp(q + vec2i(x, y) * 2, vec2i(0), od - 1);
    let t = textureLoad(src, p, 0);
    if (t.a <= 0.0) { continue; }
    let n = octDecode(textureLoad(gNormal, min(p * 2, full), 0).xy);
    let w = exp(-0.18 * f32(x * x + y * y)) * pow(sat(dot(n, n0)), 16.0) / (0.02 + abs(t.a - z) / z * 30.0);
    sum += t.rgb * w; wsum += w;
  } }
  textureStore(outTex, q, vec4f(sum / max(wsum, 1e-6), z));
}`;

class GI {
  constructor() { this.enabled = true; this.rays = 2; this.maxDist = 60; this.march = 10; this.steps = 12; this.albedo = 1; this.textures = []; }
  async init() {
    [this.pTrace, this.pDenoise, this.pBlur] = await Promise.all([
      computePassPipeline('gi-trace', TRACE_CS, 'trace'),
      computePassPipeline('gi-denoise', DENOISE_CS, 'denoise'),
      computePassPipeline('gi-blur', BLUR_CS, 'blur'),
    ]);
    this.ubo = uniformBuffer('gi', 48);
    this._dummyView = texture('gi-dummy', 'rgba16float', 1, 1, { usage: GPUTextureUsage.TEXTURE_BINDING }).createView();
    this.view = this._dummyView;
  }
  _free() {
    for (const t of this.textures) t.destroy();
    this.textures = [];
    this.raw = this.out = this.hist = this.final = null;
    this.gTrace = this.gDenoise = null;
    this.view = this._dummyView;
  }
  setEnabled(enabled) {
    enabled = !!enabled;
    if (enabled === this.enabled) return false;
    this.enabled = enabled;
    if (this._size) this.resize(...this._size);
    return true;
  }
  resize(w, h, viewUbo, depthView, normalView, velView, histViews, velHistViews) {
    this._size = [w, h, viewUbo, depthView, normalView, velView, histViews, velHistViews];
    this._free();
    this.hw = Math.max(1, w >> 1); this.hh = Math.max(1, h >> 1);
    this._res = { viewUbo, depthView, normalView, velView, histViews, velHistViews };
    this.cleared = false;
    if (!this.enabled) return;
    const U = GPUTextureUsage;
    const use = U.TEXTURE_BINDING | U.STORAGE_BINDING | U.COPY_SRC | U.COPY_DST | U.RENDER_ATTACHMENT;
    const mkTex = (label) => texture(label, 'rgba16float', this.hw, this.hh, { usage: use });
    this.raw = mkTex('gi-raw'); this.out = mkTex('gi-temporal'); this.hist = mkTex('gi-hist'); this.final = mkTex('gi');
    this.textures = [this.raw, this.out, this.hist, this.final];
    this.view = this.final.createView();
    this.gDenoise = bindGroup(this.pDenoise, 0, [viewUbo, this.ubo, this.raw, this.hist, velView, this.out]);
    this.gBlur = bindGroup(this.pBlur, 0, [viewUbo, this.out, normalView, this.final]);
    this.bindTrace();
  }
  // world-dependent inputs: shadows, the sky-only irradiance probe and the terrain's near height map
  setWorld(shadows, irrSkyView, terrain, nearInfo) {
    this._world = { shadows, irrSkyView, terrain, nearInfo };
    this.bindTrace();
  }
  // (also after the shadow cascades are re-created)
  bindTrace() {
    const R = this._res, W = this._world;
    if (!this.enabled || !this.raw || !R || !W) { this.gTrace = null; return; }
    this.gTrace = R.histViews.map((hv, i) => bindGroup(this.pTrace, 0, [
      R.viewUbo, this.ubo, R.depthView, R.normalView, hv, sampler('linear'),
      W.shadows.ubo, W.shadows.arrayView, sampler('shadow'), W.irrSkyView, W.terrain.heightNear, this.raw, R.velHistViews[i],
    ]));
  }
  // traced: the raw texture was filled by the ray-traced diffuse pass (ssr.runGI): denoise only, with a longer
  // history and a looser clamp (one or two rays a pixel are noisy)
  run(enc, latest, reset, traced = false) {
    if (!this.enabled || !this.out) return;
    const N = this._world?.nearInfo;
    gpu.device.queue.writeBuffer(this.ubo, 0, new Float32Array([this.rays, this.maxDist, reset ? 1 : traced ? 0.06 : 0.1, this.albedo, this.march, this.steps, traced ? 3 : 2, 0, ...(N || [0, 0, 1, 1])]));
    if (!this.gTrace) {
      if (!this.cleared) { clearTextures(enc, 'gi-clear', [this.out, this.hist, this.final]); this.cleared = true; }
      return;
    }
    this.cleared = false;
    const c = enc.beginComputePass({ label: 'gi' });
    if (!traced) dispatch2D(c, this.pTrace, this.gTrace[latest], this.hw, this.hh);
    dispatch2D(c, this.pDenoise, this.gDenoise, this.hw, this.hh);
    dispatch2D(c, this.pBlur, this.gBlur, this.hw, this.hh);
    c.end();
    enc.copyTextureToTexture({ texture: this.out }, { texture: this.hist }, [this.hw, this.hh]);
  }
}

export { GI };
