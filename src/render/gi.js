// Diffuse light at every pixel of a half-resolution grid: the irradiance / pi a surface receives from the whole sphere
// it faces (the sky, its occlusion by the venue, and the light bounced off the venue and the ground).
//   Low, Medium and High: read from the probe volume around the camera (ddgi.js), smooth by construction, so it
//   needs no denoising: written straight to the output.
//   Ultra: traced by the reflection tracer (ssr.js runGI, into `raw`) at one texel of every 2 x 2 per frame, then
//   upsampled and denoised here in the manner of SVGF (Schied et al., HPG 2017): a joint bilateral upsample, a
//   temporal pass (bilinear reprojection tested tap by tap, neighbourhood clamp, history length, luminance moments)
//   and an edge-aware spread guided by the variance those moments give.
// Output `view` (half resolution): rgb = irradiance / pi, a = view depth (negative where it is the probe volume's
// light), 0 where nothing was computed (the lighting pass then uses its analytic stand-in).
import { gpu, texture, uniformBuffer, sampler, bindGroup, entryBindGroup, computePassPipeline, dispatch2D, clearTextures } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_VIEW_RAY, WGSL_TEMPORAL } from './common.js';
import { WGSL_DDGI_U, WGSL_DDGI_SAMPLE } from './ddgi.js';

const WGSL_GI_U = /* wgsl */`
struct GiU {
  p0: vec4f,       // x = least temporal blend (1 = none), y = history clamp (sigmas), z = blend at speed, w = most frames
                   // of history counted
  p1: vec4f,       // x = 1 when the probe volume's light was written to the prior this frame (Ultra's fallback)
}`;

const DENOISE_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_GI_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> gu: GiU;
@group(0) @binding(2) var cur: texture_2d<f32>;           // this frame's traced samples (quarter resolution: rgb, view depth)
@group(0) @binding(3) var hist: texture_2d<f32>;
@group(0) @binding(4) var velTex: texture_2d<f32>;
@group(0) @binding(5) var outTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var gDepth: texture_depth_2d;
@group(0) @binding(7) var gNormal: texture_2d<f32>;
@group(0) @binding(8) var momHist: texture_2d<f32>;      // last frame's momOut
@group(0) @binding(9) var momOut: texture_storage_2d<rgba16float, write>;   // luminance moments, history length, variance
${WGSL_TEMPORAL}
// The texel of each 2 x 2 block of the half-resolution grid that the tracer took this frame (ssr.js giOffset).
fn giOffset() -> vec2i {
  let k = u32(view.camUp.w) & 3u;
  return vec2i(select(0, 1, k == 1u || k == 2u), select(0, 1, k == 1u || k == 3u));
}
// Last frame's light at q, reprojected: a bilinear tap of the four history texels around where the motion vector leads,
// each kept only where its depth is the depth this surface had there (Schied et al., "Spatiotemporal Variance-Guided
// Filtering", HPG 2017, section 4.1: a bilinear filter whose taps are tested one by one, so a silhouette neither drops
// the history of the surface beside it nor mixes the two). Nearest-texel reprojection, as before, shifted the history
// by up to half a texel every frame the camera moved, and the light crawled in half-resolution blocks.
struct HistTap { c: vec3f, m: vec3f, w: f32 }
fn historyAt(q: vec2i, od: vec2i, z: f32, puv: vec2f) -> HistTap {
  let pz = prevDepth(q, od, z, 2);
  let f = puv * vec2f(od) - 0.5;
  let i0 = vec2i(floor(f)); let fw = f - floor(f);
  var c = vec3f(0.0); var m = vec3f(0.0); var ws = 0.0;
  for (var k = 0; k < 4; k++) {
    let o = vec2i(k & 1, k >> 1);
    let p = i0 + o;
    if (any(p < vec2i(0)) || any(p >= od)) { continue; }
    let h = textureLoad(hist, p, 0);
    if (h.a <= 0.0 || abs(h.a - pz) >= pz * 0.04) { continue; }
    let w = select(1.0 - fw.x, fw.x, o.x == 1) * select(1.0 - fw.y, fw.y, o.y == 1);
    c += h.rgb * w; m += textureLoad(momHist, p, 0).xyz * w; ws += w;
  }
  return HistTap(c / max(ws, 1e-6), m / max(ws, 1e-6), ws);
}
// Upsample, then temporal accumulation. The tracer sampled one texel in four; every texel of the half-resolution grid
// gathers the 4 x 4 samples around it with a joint bilateral weight (Kopf et al., "Joint Bilateral Upsampling",
// SIGGRAPH 2007): distance, and the depth and normal of the traced texel against its own, so light does not cross a
// silhouette or a crease (the edge-stopping functions of SVGF, Schied et al., HPG 2017). The same weights give the
// local mean and spread that clamp the history. Over four frames the sample visits every texel of its block, and the
// history, reprojected and clamped, gathers them back to the full half-resolution detail where the view holds still.
// SVGF's bookkeeping rides along (Schied et al. 2017, section 4.2): the number of frames the history holds, so a texel
// the camera has just uncovered averages its first frames evenly (1 / n) instead of keeping a fixed 6% of its first,
// noisy estimate for a dozen frames as a blotch; and the first two moments of the luminance, whose variance tells the
// spatial pass how far to trust a neighbour's difference (with a short history, the variance of the neighbourhood).
// The moments are kept pre-exposed (times view.preExp.x: half precision holds neither a night's luminance squared nor
// a sunlit wall's), so last frame's are first scaled by the change of pre-exposure (view.preExp.z), as Unreal scales
// every history it keeps.
@compute @workgroup_size(8, 8) fn denoise(@builtin(global_invocation_id) id: vec3u) {
  let od = vec2i(textureDimensions(outTex));
  let q = vec2i(id.xy);
  if (q.x >= od.x || q.y >= od.y) { return; }
  let full = vec2i(view.size.xy) - 1;
  let pix = min(q * 2, full);
  let d = textureLoad(gDepth, pix, 0);
  if (d <= 0.0) { textureStore(outTex, q, vec4f(0.0)); textureStore(momOut, q, vec4f(0.0)); return; }
  let z = view.camRight.w / d;
  if (z > 900.0) { textureStore(outTex, q, vec4f(0.0)); textureStore(momOut, q, vec4f(0.0)); return; }
  let n0 = octDecode(textureLoad(gNormal, pix, 0).xy);
  let off = giOffset();
  let cd = vec2i(textureDimensions(cur));
  let kb = (q - off) >> vec2u(1u);
  let pe = view.preExp.x;
  var sum = vec3f(0.0); var wsum = 0.0; var m2 = vec3f(0.0); var l2 = 0.0;
  var near = vec3f(0.0); var nearN = 0.0;
  for (var y = -1; y <= 2; y++) { for (var x = -1; x <= 2; x++) {
    let k = kb + vec2i(x, y);
    if (any(k < vec2i(0)) || any(k >= cd)) { continue; }
    let t = textureLoad(cur, k, 0);
    if (t.a <= 0.0) { continue; }
    let hp = k * 2 + off;
    let dq = vec2f(hp - q);
    let nk = octDecode(textureLoad(gNormal, min(hp * 2, full), 0).xy);
    let w = exp(-0.12 * dot(dq, dq)) * pow(sat(dot(nk, n0)), 8.0) / (0.02 + abs(t.a - z) / z * 40.0);
    let lt = luma(t.rgb) * pe;
    sum += t.rgb * w; m2 += t.rgb * t.rgb * w; l2 += lt * lt * w; wsum += w;
    if (abs(dq.x) <= 2.0 && abs(dq.y) <= 2.0) { near += t.rgb; nearN += 1.0; }
  } }
  // (nothing alike nearby, a thin object whose own texels were not traced this frame: its nearest samples, or the
  // history alone where it has one)
  let ok = wsum > 1e-3;
  var v = select(near / max(nearN, 1.0), sum / max(wsum, 1e-6), ok);
  let mean = v;
  let sig = sqrt(max(m2 / max(wsum, 1e-6) - mean * mean, vec3f(0.0)));
  // this frame's luminance moments, and the neighbourhood's variance (the spatial estimate for a short history)
  let lc = luma(v) * pe;
  var mom = vec2f(lc, lc * lc);
  let varS = select(0.0, max(l2 / max(wsum, 1e-6) - lc * lc, 0.0), ok);
  var n = 1.0;
  var have = ok || nearN > 0.0;
  if (gu.p0.x < 0.999) {
    let vel = textureLoad(velTex, pix, 0).xy;
    let puv = (vec2f(q) + 0.5) / vec2f(od) - vel;
    if (all(puv > vec2f(0.0)) && all(puv < vec2f(1.0))) {
      let h = historyAt(q, od, z, puv);
      if (h.w > 0.05) {
        let hm = vec2f(h.m.x * view.preExp.z, h.m.y * view.preExp.z * view.preExp.z);
        let hv = clamp(h.c, mean - sig * gu.p0.y - vec3f(1e-3), mean + sig * gu.p0.y + vec3f(1e-3));
        // 1 / n while the history is young, then the floor; faster on the move, where the diffuse light under the
        // car and along the verges changes as the car does
        // (a reset, p0.x = 1, starts the count again: this frame's samples are all the history holds)
        n = select(select(h.m.z, min(h.m.z + 1.0, gu.p0.w), ok), 1.0, gu.p0.x >= 1.0 && ok);
        let speed = length(vel * view.size.xy);
        let blend = max(max(1.0 / max(n, 1.0), gu.p0.x), mix(0.0, gu.p0.z, sat(speed * dtScale60() / 30.0)));
        v = select(h.c, mix(hv, v, blend), ok);
        mom = select(hm, mix(hm, mom, max(blend, 0.2)), ok);
        have = true;
      }
    }
  }
  if (!have) { textureStore(outTex, q, vec4f(0.0)); textureStore(momOut, q, vec4f(0.0)); return; }
  // (variance: the temporal moments' once four frames are in, the neighbourhood's before, SVGF section 4.2)
  let varT = max(mom.y - mom.x * mom.x, 0.0);
  let vr = mix(varS, varT, sat((n - 1.0) / 3.0));
  textureStore(outTex, q, vec4f(hdr3(max(v, vec3f(0.0))), z));
  textureStore(momOut, q, vec4f(min(finite4(vec4f(mom, n, vr), vec4f(0.0)), vec4f(6.0e4))));
}`;

// Low, Medium and High: the diffuse light from the probe volume (ddgi.js) at every pixel of the half-resolution grid:
// the irradiance / pi from the whole sphere the surface faces (sky, its occlusion by the venue, and the bounce), which
// replaces the sky probe, the venue's baked occlusion and the ground bounce in the lighting pass. Where the probes do
// not reach (beyond the coarsest cascade, or columns not yet traced) the open-sky estimate takes over: the sky probe
// darkened by the baked occlusion, and the ground plane's light from below. a = -view depth (negative: probe light).
const PROBE_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_DDGI_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> ddU: DdgiU;
@group(0) @binding(2) var gDepth: texture_depth_2d;
@group(0) @binding(3) var gNormal: texture_2d<f32>;
@group(0) @binding(4) var gMaterial: texture_2d<f32>;
@group(0) @binding(5) var irrSky: texture_cube<f32>;
@group(0) @binding(6) var lin: sampler;
@group(0) @binding(7) var ddIrr: texture_2d_array<f32>;
@group(0) @binding(8) var ddDep: texture_2d_array<f32>;
@group(0) @binding(9) var<storage, read> ddMeta: array<vec4f>;
@group(0) @binding(10) var outTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(11) var specOut: texture_storage_2d<rgba16float, write>;   // r: sky visibility along the mirror direction
${WGSL_VIEW_RAY}
${WGSL_DDGI_SAMPLE}
@compute @workgroup_size(8, 8) fn probes(@builtin(global_invocation_id) id: vec3u) {
  let od = vec2i(textureDimensions(outTex));
  let q0 = vec2i(id.xy);
  if (q0.x >= od.x || q0.y >= od.y) { return; }
  let full = vec2i(view.size.xy);
  let pix = min(q0 * 2, full - 1);
  let depth = textureLoad(gDepth, pix, 0);
  if (depth <= 0.0) { textureStore(outTex, q0, vec4f(0.0)); textureStore(specOut, q0, vec4f(1.0)); return; }
  let zv = view.camRight.w / depth;
  let rayU = viewRay((vec2f(pix) + 0.5) / view.size.xy);
  let p = view.camPos.xyz + rayU * zv;
  let nr = textureLoad(gNormal, pix, 0);
  let N = octDecode(nr.xy);
  let pr = ddgiIrradiance(p, N, -normalize(rayU));
  // How much of the sky the mirror direction sees, for the environment cube's reflection where the screen-space rays
  // miss (Medium has no world rays): the probes' irradiance about R against the open sky's about R, the irradiance
  // normalisation of reflection probes (Lazarov, "Getting More Physical in Call of Duty: Black Ops II", SIGGRAPH 2013;
  // Lagarde & de Rousiers, "Moving Frostbite to PBR", SIGGRAPH 2014) taken along the reflection rather than the normal,
  // so a wet straight facing a stand or a pit wall stops mirroring the blue sky the cube holds. Darkening only, and
  // only for lobes narrow enough to show it (rougher ones already take the probes' diffuse light: lighting.js), and not
  // on High (three cascades), whose reflection rays go on into the world where the screen misses.
  var vis = 1.0;
  if (nr.z < 0.6 && ddU.grid.z < 2.5) {
    let R = reflect(normalize(rayU), N);
    let prR = ddgiIrradiance(p, R, -normalize(rayU));
    if (prR.a > 0.01) {
      let skyR = textureSampleLevel(irrSky, lin, R, 0.0).rgb;
      vis = mix(1.0, sat(luma(prR.rgb / prR.a) / max(luma(skyR), 1e-6)), prR.a * (1.0 - smoothstep(0.45, 0.6, nr.z)));
    }
  }
  textureStore(specOut, q0, vec4f(vis, 0.0, 0.0, 1.0));
  var E = pr.rgb;
  if (pr.a < 0.999) {
    let skyUp = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
    let ground = vec3f(0.11, 0.115, 0.09) * (view.sunColor.rgb * max(view.sunDir.y, 0.0) * view.sunDir.w / PI + skyUp) * sat(-N.y * 0.5 + 0.5) * 0.85;
    let occ = textureLoad(gMaterial, pix, 0).b;
    E += (textureSampleLevel(irrSky, lin, N, 0.0).rgb * occ + ground) * (1.0 - pr.a);
  }
  textureStore(outTex, q0, vec4f(hdr3(max(E, vec3f(0.0))), -zv));
}`;

// Edge-aware spread after the temporal pass (a-trous, taps two texels apart): the history keeps the unspread result,
// the lighting pass reads this one. Weights fall with the depth and normal difference to the centre, and with the
// luminance difference measured against the expected noise there: SVGF's variance-guided edge-stopping function
// (Schied et al., HPG 2017, eq. 3 with sigma_l = 4, the variance prefiltered by a 3 x 3 Gaussian), so a texel whose
// history has converged keeps its own detail (a soffit's shadow line, the light pooled under a car) while one that is
// still noisy (just uncovered, or on the move) is spread over the whole footprint. The spread used to be the same
// everywhere: the converged light was blurred for nothing and the fresh noise not enough.
const BLUR_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_GI_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var gNormal: texture_2d<f32>;
@group(0) @binding(3) var outTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var mom: texture_2d<f32>;           // the temporal pass's moments: z = history length, a = luminance variance (pre-exposed)
@group(0) @binding(5) var prior: texture_2d<f32>;         // the probe volume's light here (PROBE_CS), a < 0 where the probes answered
@group(0) @binding(6) var velTex: texture_2d<f32>;
@group(0) @binding(7) var<uniform> gu: GiU;
@compute @workgroup_size(8, 8) fn blur(@builtin(global_invocation_id) id: vec3u) {
  let od = vec2i(textureDimensions(outTex));
  let q = vec2i(id.xy);
  if (q.x >= od.x || q.y >= od.y) { return; }
  let c0 = textureLoad(src, q, 0);
  let z = c0.a;
  if (z <= 0.0) { textureStore(outTex, q, c0); return; }
  let full = vec2i(view.size.xy) - 1;
  let n0 = octDecode(textureLoad(gNormal, min(q * 2, full), 0).xy);
  // the variance at the centre, 3 x 3 Gaussian (1/4, 1/2, 1/4)
  var vs = 0.0; var vw = 0.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let p = clamp(q + vec2i(x, y), vec2i(0), od - 1);
    let w = select(0.5, 1.0, x == 0) * select(0.5, 1.0, y == 0);
    vs += textureLoad(mom, p, 0).a * w; vw += w;
  } }
  let pe = view.preExp.x;
  let l0 = luma(c0.rgb) * pe;
  let kl = 1.0 / (4.0 * sqrt(max(vs / vw, 0.0)) + 1e-4 * (1.0 + l0));
  var sum = vec3f(0.0); var wsum = 0.0;
  for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) {
    let p = clamp(q + vec2i(x, y) * 2, vec2i(0), od - 1);
    let t = textureLoad(src, p, 0);
    if (t.a <= 0.0) { continue; }
    let n = octDecode(textureLoad(gNormal, min(p * 2, full), 0).xy);
    let wl = exp(-abs(luma(t.rgb) * pe - l0) * kl);
    let w = exp(-0.18 * f32(x * x + y * y)) * pow(sat(dot(n, n0)), 16.0) / (0.02 + abs(t.a - z) / z * 30.0) * wl;
    sum += t.rgb * w; wsum += w;
  } }
  var res = sum / max(wsum, 1e-6);
  // The traced light is trusted as far as the frames it really holds: a texel the car has just uncovered, or one the
  // temporal pass keeps short at speed (a quarter of each frame new: four frames' worth), holds a sixteenth of a ray
  // per pixel per frame, which no spread turns into smooth light: the spread shapes it into blotches that move with the
  // jitter (on the road around a car at speed, the shade of a stand on a moving car). There the probe volume's light,
  // smooth by construction and updated every frame on Ultra too, stands in, and the traced light takes over as its
  // history grows (a dozen frames). The fallback of a screen-space trace to a world-space cache is Lumen's (Wright,
  // "Lumen: Real-time Global Illumination in Unreal Engine 5", SIGGRAPH 2022 course) and AMD's (Boisse et al., "GI-1.0",
  // 2022: the radiance cache where the screen probes have no history). The history itself stays the traced light's.
  if (gu.p1.x > 0.5) {
    let pr = textureLoad(prior, q, 0);
    if (pr.a < 0.0) {
      let nh = textureLoad(mom, q, 0).z;
      let vel = textureLoad(velTex, min(q * 2, full), 0).xy;
      let speed = length(vel * view.size.xy);
      let dt60 = clamp((1.0 / 60.0) / max(view.camFwd.w, 1e-4), 0.25, 4.0);     // (common.js dtScale60)
      let blendS = mix(0.0, gu.p0.z, sat(speed * dt60 / 30.0));
      let nEff = min(nh, 1.0 / max(blendS, 1.0 / max(gu.p0.w, 1.0)));
      res = mix(pr.rgb, res, sat((nEff - 1.0) / 11.0));
    }
  }
  textureStore(outTex, q, vec4f(res, z));
}`;

class GI {
  constructor() { this.enabled = true; this.textures = []; this.probes = null; }
  async init() {
    [this.pDenoise, this.pBlur, this.pProbe] = await Promise.all([
      computePassPipeline('gi-denoise', DENOISE_CS, 'denoise'),
      computePassPipeline('gi-blur', BLUR_CS, 'blur'),
      computePassPipeline('gi-probes', PROBE_CS, 'probes'),
    ]);
    this.ubo = uniformBuffer('gi', 32);
    this._dummyView = texture('gi-dummy', 'rgba16float', 1, 1, { usage: GPUTextureUsage.TEXTURE_BINDING }).createView();
    this.view = this.specView = this._dummyView;
  }
  _free() {
    for (const t of this.textures) t.destroy();
    this.textures = [];
    this.raw = this.out = this.hist = this.final = this.mom = this.momHist = this.prior = null;
    this.gDenoise = this.gProbe = this.gPrior = null;
    this.view = this.specView = this._dummyView;
  }
  setEnabled(enabled) {
    enabled = !!enabled;
    if (enabled === this.enabled) return false;
    this.enabled = enabled;
    if (this._size) this.resize(...this._size);
    return true;
  }
  resize(w, h, viewUbo, depthView, normalView, materialView, velView) {
    this._size = [w, h, viewUbo, depthView, normalView, materialView, velView];
    this._free();
    this.hw = Math.max(1, w >> 1); this.hh = Math.max(1, h >> 1);
    this._res = { viewUbo, depthView, normalView, materialView };
    this.cleared = false;
    if (!this.enabled) return;
    const U = GPUTextureUsage;
    const use = U.TEXTURE_BINDING | U.STORAGE_BINDING | U.COPY_SRC | U.COPY_DST | U.RENDER_ATTACHMENT;
    const mkTex = (label, w = this.hw, h = this.hh) => texture(label, 'rgba16float', w, h, { usage: use });
    // (the traced samples: one per 2 x 2 texels of the grid, ssr.js gi)
    this.raw = mkTex('gi-raw', Math.ceil(this.hw / 2), Math.ceil(this.hh / 2)); this.out = mkTex('gi-temporal'); this.hist = mkTex('gi-hist'); this.final = mkTex('gi');
    // (the temporal pass's luminance moments, history length and variance, and last frame's: SVGF's bookkeeping)
    this.mom = mkTex('gi-moments'); this.momHist = mkTex('gi-moments-hist');
    // (Ultra: the probe volume's light, the fallback while the traced light's history is short: BLUR_CS)
    this.prior = mkTex('gi-prior');
    this.textures = [this.raw, this.out, this.hist, this.final, this.mom, this.momHist, this.prior];
    this.view = this.final.createView();
    // (High and Medium: the probe pass's sky visibility along the mirror direction, in the texture the traced light's
    // temporal pass uses on Ultra; the lighting pass reads it only where the probes answered)
    this.specView = this.out.createView();
    this.gDenoise = bindGroup(this.pDenoise, 0, [viewUbo, this.ubo, this.raw, this.hist, velView, this.out, depthView, normalView, this.momHist, this.mom]);
    this.gBlur = bindGroup(this.pBlur, 0, [viewUbo, this.out, normalView, this.final, this.mom, this.prior, velView, this.ubo]);
    this.tracedLast = false;
    this.bindProbes();
  }
  // world-dependent input: the sky-only irradiance probe (the open-sky estimate beyond the probes)
  setWorld(irrSkyView) {
    this._irrSky = irrSkyView;
    this.bindProbes();
  }
  // The probe volume (ddgi.js, ready) whose light this pass reads on High and Medium, or null; call again whenever it
  // makes its textures anew.
  setProbes(ddgi) {
    this.probes = ddgi;
    this.bindProbes();
  }
  bindProbes() {
    const R = this._res, P = this.probes;
    this.gProbe = this.enabled && this.final && R && this._irrSky && P ? entryBindGroup(this.pProbe, PROBE_CS, 'probes', [
      R.viewUbo, P.ubo, R.depthView, R.normalView, R.materialView, this._irrSky, sampler('linear'), P.irrView, P.depView, P.tex.meta, this.final, this.out,
    ], 'gi-probes') : null;
    // Ultra: the same probe light into the prior (its mirror visibility goes to the temporal texture, which the traced
    // light's temporal pass then writes over in full)
    this.gPrior = this.gProbe && this.prior ? entryBindGroup(this.pProbe, PROBE_CS, 'probes', [
      R.viewUbo, P.ubo, R.depthView, R.normalView, R.materialView, this._irrSky, sampler('linear'), P.irrView, P.depView, P.tex.meta, this.prior, this.out,
    ], 'gi-prior') : null;
  }
  // The probe volume's light for another view's G-buffer (a mirror's, mirrors.js), into outView (rgba16float, half that
  // view's size) and its mirror-direction sky visibility into specView: the bind group, or null while the volume is
  // not bound. Dispatched with dispatch2D(pass, gi.pProbe, group, half width, half height).
  probeGroupFor(viewUbo, depthView, normalView, materialView, outView, specView) {
    const P = this.probes;
    if (!P || !this._irrSky || !this.pProbe) return null;
    return entryBindGroup(this.pProbe, PROBE_CS, 'probes', [
      viewUbo, P.ubo, depthView, normalView, materialView, this._irrSky, sampler('linear'), P.irrView, P.depView, P.tex.meta, outView, specView,
    ], 'gi-probes-mirror');
  }
  // traced: the raw texture was filled by the ray-traced diffuse pass (ssr.runGI, Ultra): denoise it, with a long
  // history and a loose clamp (a few rays a pixel are noisy). Otherwise the probe volume's light, where it is bound.
  run(enc, reset, traced = false) {
    if (!this.enabled || !this.out) return;
    if (!traced && !this.gProbe) {
      if (!this.cleared) { clearTextures(enc, 'gi-clear', [this.out, this.hist, this.final]); this.cleared = true; }
      this.tracedLast = false;
      return;
    }
    this.cleared = false;
    if (!traced) {
      this.tracedLast = false;
      const c = enc.beginComputePass({ label: 'gi' });
      dispatch2D(c, this.pProbe, this.gProbe, this.hw, this.hh);
      c.end();
      return;
    }
    // (the history is also void when last frame did not trace: on High and Medium the temporal texture holds the
    // probes' mirror visibility instead. At speed the blend rises to a quarter, no longer 0.4: the history length and
    // the variance-guided spread now take care of what the motion uncovers, and 0.4 left the light as noisy as two
    // and a half frames of rays whenever the car moved.)
    const fresh = reset || !this.tracedLast;
    this.tracedLast = true;
    gpu.device.queue.writeBuffer(this.ubo, 0, new Float32Array([fresh ? 1 : 0.06, 3, 0.25, 32, this.gPrior ? 1 : 0, 0, 0, 0]));
    const c = enc.beginComputePass({ label: 'gi' });
    if (this.gPrior) dispatch2D(c, this.pProbe, this.gPrior, this.hw, this.hh);
    dispatch2D(c, this.pDenoise, this.gDenoise, this.hw, this.hh);
    dispatch2D(c, this.pBlur, this.gBlur, this.hw, this.hh);
    c.end();
    enc.copyTextureToTexture({ texture: this.out }, { texture: this.hist }, [this.hw, this.hh]);
    enc.copyTextureToTexture({ texture: this.mom }, { texture: this.momHist }, [this.hw, this.hh]);
  }
}

export { GI };
