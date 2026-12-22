// Diffuse light at every pixel of a half-resolution grid: the irradiance / pi a surface receives from the whole sphere
// it faces (the sky, its occlusion by the venue, and the light bounced off the venue and the ground), stored pre-exposed
// (times view.preExp.x) so night GI stays well above FP16 subnormals and daytime values never clip.
// The standing world reads it from the probe volume around the camera (ddgi.js), on every tier: probes keep their light in
// the world, so it is as settled at 300 km/h as at rest, where a road that is on screen for a handful of frames gives rays
// no time to add up. The cars, which the probes do not know, are traced on Medium, High and Ultra: a car keeps its place on
// screen, so its rays do have a history, and they are few pixels. ssr.js runGI writes them into quarter-res `raw`; they are
// denoised by multi-pass SVGF (Schied et al., HPG 2017): symmetric tight quarter-to-half bilateral gather, normal/depth/
// velocity-aware temporal accumulation (zero-copy ping-pong), and a 4- or 5-pass 3x3 B3-spline à-trous filter (strides 1 ->
// 2 -> 4 -> 8 [-> 16]) with variance propagation. Every spatial weight stops at the surface's plane, not at view depth.
// What a car hides from the road beside it is baked (carshade.js).
// Output `view` (half resolution): rgb = pre-exposed irradiance / pi, a = view depth (negative for probe light,
// positive for traced light, 0 where nothing was computed).
import { gpu, texture, uniformBuffer, sampler, bindGroup, entryBindGroup, computePassPipeline, dispatch2D, clearTextures } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_VIEW_RAY, WGSL_TEMPORAL, MODEL } from './common.js';
import { WGSL_DDGI_U, WGSL_DDGI_SAMPLE } from './ddgi.js';
import { WGSL_CAR_U } from './carProfile.js';

// The texel of each 2 x 2 block of the half-resolution grid that the ray-traced GI takes this frame, cycling over 4
// frames: the tracer (ssr.js gi) and the denoiser here must agree on it.
const WGSL_GI_OFFSET = /* wgsl */`
fn giOffset() -> vec2i {
  let k = u32(view.camUp.w) & 3u;
  return vec2i(select(0, 1, k == 1u || k == 2u), select(0, 1, k == 1u || k == 3u));
}`;

const WGSL_GI_U = /* wgsl */`
struct GiU {
  p0: vec4f,       // x = least temporal blend (1 = reset), y = history clamp (sigmas), z = blend at speed, w = max history frames
}`;

// Edge stop by distance from the centre texel's tangent plane, not by view depth: on the road ahead of a car the view
// depth of neighbouring texels differs by several per cent a texel (the surface is seen at a grazing angle), so a
// depth test narrowed every filter there to a horizontal line and left the noise standing; the points are all in one
// plane. The tolerance grows with the distance between the two points, since the normal is a shading normal (bumped by
// the asphalt's grain), and with range.
const WGSL_GI_PLANE = /* wgsl */`
// camera-relative position of full-resolution pixel pix at view depth z
fn relPos(pix: vec2i, z: f32) -> vec3f { return viewRay((vec2f(pix) + 0.5) * view.size.zw) * z; }
fn planeWeight(p0: vec3f, n0: vec3f, z0: f32, p: vec3f) -> f32 {
  let d = p - p0;
  return exp(-abs(dot(n0, d)) / (0.006 * max(z0, 0.1) + 0.06 * length(d)));
}`;

const DENOISE_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_GI_U}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> gu: GiU;
@group(0) @binding(2) var cur: texture_2d<f32>;           // this frame's traced samples (quarter-res: pre-exposed rgb, view depth)
@group(0) @binding(3) var hist: texture_2d<f32>;          // last frame's temporal GI (pre-exposed rgb, view depth)
@group(0) @binding(4) var velTex: texture_2d<f32>;
@group(0) @binding(5) var outTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var gDepth: texture_depth_2d;
@group(0) @binding(7) var gNormal: texture_2d<f32>;
@group(0) @binding(8) var momHist: texture_2d<f32>;       // last frame's moments (m1, m2, historyLen, var)
@group(0) @binding(9) var momOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var prevNTex: texture_2d<u32>;     // last frame's packed octahedral normal (pack2x16snorm)
@group(0) @binding(11) var nOut: texture_storage_2d<r32uint, write>;
@group(0) @binding(12) var velPrevTex: texture_2d<f32>;   // last resolved frame's motion vectors
@group(0) @binding(13) var<uniform> carU: CarU;
${WGSL_CAR_U}
${WGSL_VIEW_RAY}
${WGSL_GI_PLANE}
${WGSL_TEMPORAL}
${WGSL_GI_OFFSET}
// Normal- and depth-aware bilinear history reprojection (SVGF section 4.1).
struct HistTap { c: vec3f, m: vec3f, w: f32 }
fn historyAt(pix: vec2i, od: vec2i, z: f32, n0: vec3f, vel: vec2f, puv: vec2f) -> HistTap {
  let pz = prevDepthVel(pix, z, vel);
  let fc = histCoord(puv, 2);
  let i0 = vec2i(floor(fc)); let fw = fc - floor(fc);
  var c = vec3f(0.0); var m = vec3f(0.0); var ws = 0.0;
  for (var k = 0; k < 4; k++) {
    let o = vec2i(k & 1, k >> 1);
    let p = i0 + o;
    if (any(p < vec2i(0)) || any(p >= od)) { continue; }
    let h = textureLoad(hist, p, 0);
    if (h.a <= 0.0 || abs(h.a - pz) >= pz * 0.03) { continue; }
    let hn = octDecode(unpack2x16snorm(textureLoad(prevNTex, p, 0).r));
    if (dot(hn, n0) < 0.82) { continue; }
    let w = select(1.0 - fw.x, fw.x, o.x == 1) * select(1.0 - fw.y, fw.y, o.y == 1);
    c += h.rgb * w; m += textureLoad(momHist, p, 0).xyz * w; ws += w;
  }
  return HistTap(c / max(ws, 1e-6), m / max(ws, 1e-6), ws);
}
@compute @workgroup_size(8, 8) fn denoise(@builtin(global_invocation_id) id: vec3u) {
  let od = vec2i(textureDimensions(outTex));
  let q = vec2i(id.xy);
  if (q.x >= od.x || q.y >= od.y) { return; }
  let full = vec2i(view.size.xy) - 1;
  let pix = min(q * 2, full);
  let d = textureLoad(gDepth, pix, 0);
  if (d <= 0.0) {
    textureStore(outTex, q, vec4f(0.0));
    textureStore(momOut, q, vec4f(0.0));
    textureStore(nOut, q, vec4u(0u));
    return;
  }
  let z = view.camRight.w / d;
  let p0 = relPos(pix, z);
  if (z > 900.0 || !onCarBody(view.camPos.xyz + p0)) {
    textureStore(outTex, q, vec4f(0.0));
    textureStore(momOut, q, vec4f(0.0));
    textureStore(nOut, q, vec4u(0u));
    return;
  }
  let oct0 = textureLoad(gNormal, pix, 0).xy;
  let n0 = octDecode(oct0);
  textureStore(nOut, q, vec4u(pack2x16snorm(clamp(oct0, vec2f(-1.0), vec2f(1.0))), 0u, 0u, 0u));

  // Symmetric tight quarter-to-half bilateral gather:
  //   - Traced texel (rel even, even): uses its own exact raw sample (zero pre-blur) + symmetric 3x3 for clamp/variance.
  //   - Untraced texels: symmetric 2x2 (4-tap) or 2x3 (6-tap) bilateral gather bracketing q cleanly with zero phase skew.
  let off = giOffset();
  let cd = vec2i(textureDimensions(cur));
  let rel = q - off;
  let evenX = (rel.x & 1) == 0;
  let evenY = (rel.y & 1) == 0;
  let isTraced = evenX && evenY;
  let k0 = vec2i(floor(vec2f(rel) * 0.5));
  let x0 = select(0, -1, evenX); let y0 = select(0, -1, evenY);

  var sum = vec3f(0.0); var wsum = 0.0;
  var m1 = vec3f(0.0); var m2 = vec3f(0.0); var l1 = 0.0; var l2 = 0.0; var sw = 0.0;
  var near = vec3f(0.0); var nearN = 0.0;
  var ownVal = vec3f(0.0); var hasOwn = false;

  for (var y = y0; y <= 1; y++) { for (var x = x0; x <= 1; x++) {
    let k = k0 + vec2i(x, y);
    if (any(k < vec2i(0)) || any(k >= cd)) { continue; }
    let t = textureLoad(cur, k, 0);
    if (t.a <= 0.0) { continue; }
    let hp = k * 2 + off;
    let dq = vec2f(hp - q);
    let fp = min(hp * 2, full);
    let nk = octDecode(textureLoad(gNormal, fp, 0).xy);
    let wn = pow(sat(dot(nk, n0)), 8.0);
    let wz = planeWeight(p0, n0, z, relPos(fp, t.a));
    let wt = wn * wz;
    let wd = exp(-0.35 * dot(dq, dq)) * wt;
    let lt = luma(t.rgb);
    if (isTraced && x == 0 && y == 0) { ownVal = t.rgb; hasOwn = true; }
    sum += t.rgb * wd; wsum += wd;
    // Un-blurred statistics weights (gentle spatial decay so clamp box & varS reflect real neighbor spread)
    let ws = exp(-0.15 * dot(dq, dq)) * wt;
    m1 += t.rgb * ws; m2 += t.rgb * t.rgb * ws; l1 += lt * ws; l2 += lt * lt * ws; sw += ws;
    if (abs(dq.x) <= 2.0 && abs(dq.y) <= 2.0) { near += t.rgb; nearN += 1.0; }
  } }

  let ok = hasOwn || wsum > 1e-4;
  var v = select(select(near / max(nearN, 1.0), sum / max(wsum, 1e-6), wsum > 1e-4), ownVal, hasOwn);
  let mean = select(v, m1 / max(sw, 1e-6), sw > 1e-4);
  let sig = select(vec3f(0.0), sqrt(max(m2 / max(sw, 1e-6) - mean * mean, vec3f(0.0))), sw > 1e-4);
  let lm = select(luma(v), l1 / max(sw, 1e-6), sw > 1e-4);
  let varS = select(0.0, max(l2 / max(sw, 1e-6) - lm * lm, 0.0), sw > 1e-4);
  let lc = luma(v);
  var mom = vec2f(lc, lc * lc);
  var n = 1.0;
  var have = ok || nearN > 0.0;

  if (gu.p0.x < 0.999) {
    let vel = textureLoad(velTex, pix, 0).xy;
    let puv = (vec2f(pix) + 0.5) * view.size.zw - vel;
    if (all(puv > vec2f(0.0)) && all(puv < vec2f(1.0))) {
      let ps = vec2i(textureDimensions(velPrevTex));
      let vp = textureLoad(velPrevTex, clamp(vec2i(puv * vec2f(ps)), vec2i(0), ps - 1), 0).xy * prevDtScale();
      if (prevVelSame(vp, vel, view.size.xy)) {
        let h = historyAt(pix, od, z, n0, vel, puv);
        if (h.w > 0.05) {
          let ez = view.preExp.z;
          let hc = h.c * ez;
          let hm = vec2f(h.m.x * ez, h.m.y * ez * ez);
          // Clamp in pre-exposed space (white = 0.125 -> 0.0015 padding is 1.2% of white day and night).
          let pad = vec3f(0.0015);
          let hv = clamp(hc, mean - sig * gu.p0.y - pad, mean + sig * gu.p0.y + pad);
          // Lighting-change disocclusion: flush stale under-car dark RTGI when a moving car leaves a road patch,
          // without perturbing steady static Monte Carlo convergence (where hc stays inside the variance box).
          let hl = luma(hc);
          let relDiff = abs(hl - lm) / max(max(hl, lm), 0.008);
          let clampDist = length(hc - hv) / max(length(sig) + 0.003, 0.003);
          let lightJump = smoothstep(0.38, 0.85, relDiff) * smoothstep(0.25, 1.25, clampDist);
          let hLen = mix(h.m.z, 0.0, lightJump);
          n = select(hLen, min(hLen + 1.0, gu.p0.w), ok);
          let speed = length(vel * view.size.xy);
          let spBlend = mix(0.0, gu.p0.z, sat(speed * dtScale60() / 30.0));
          // On steady untraced frames, keep more converged history so neighbor interpolation does not soften edges.
          let baseMin = select(min(gu.p0.x, 0.035), gu.p0.x, isTraced);
          let blend = max(max(max(1.0 / max(n, 1.0), baseMin), spBlend), lightJump * 0.80);
          v = select(hc, mix(hv, v, blend), ok);
          let mBlend = max(select(max(blend, 0.15), max(blend, 0.2), isTraced), lightJump * 0.85);
          mom = select(hm, mix(hm, mom, mBlend), ok);
          have = true;
        }
      }
    }
  }
  if (!have) { textureStore(outTex, q, vec4f(0.0)); textureStore(momOut, q, vec4f(0.0)); return; }
  let varT = max(mom.y - mom.x * mom.x, 0.0);
  // (n counts frames, and a texel has its own ray only every fourth: until it has had several, its moments say too little)
  let vr = mix(4.0 * max(varS, varT), varT, sat((n - 4.0) / 28.0));
  textureStore(outTex, q, vec4f(hdr3(max(v, vec3f(0.0))), z));
  textureStore(momOut, q, vec4f(min(finite4(vec4f(mom, n, vr), vec4f(0.0)), vec4f(6.0e4))));
}`;

// Diffuse light from the DDGI probe volume (ddgi.js), stored pre-exposed (* view.preExp.x), wherever no traced light is.
// a = -view depth (negative marks probe light for lighting.js).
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
@group(0) @binding(11) var specOut: texture_storage_2d<rgba16float, write>;   // r: sky visibility along mirror direction
@group(0) @binding(12) var tracedTex: texture_2d<f32>;    // the cars' denoised light, a = view depth (1 x 1 and empty: none)
${WGSL_VIEW_RAY}
${WGSL_DDGI_SAMPLE}
@compute @workgroup_size(8, 8) fn probes(@builtin(global_invocation_id) id: vec3u) {
  let od = vec2i(textureDimensions(outTex));
  let q0 = vec2i(id.xy);
  if (q0.x >= od.x || q0.y >= od.y) { return; }
  let sd = vec2i(textureDimensions(specOut));
  let full = vec2i(view.size.xy);
  let pix = min(q0 * 2, full - 1);
  let depth = textureLoad(gDepth, pix, 0);
  if (depth <= 0.0) {
    textureStore(outTex, q0, vec4f(0.0));
    if (q0.x < sd.x && q0.y < sd.y) { textureStore(specOut, q0, vec4f(1.0)); }
    return;
  }
  let traced = textureLoad(tracedTex, q0, 0);
  if (all(q0 < vec2i(textureDimensions(tracedTex))) && traced.a > 0.0) {
    textureStore(outTex, q0, traced);
    if (q0.x < sd.x && q0.y < sd.y) { textureStore(specOut, q0, vec4f(1.0)); }
    return;
  }
  let zv = view.camRight.w / depth;
  let ndc = vec2f((f32(pix.x) + 0.5) * 2.0 * view.size.z - 1.0, 1.0 - (f32(pix.y) + 0.5) * 2.0 * view.size.w) - view.jitter.xy;
  let rayU = view.camRight.xyz * ndc.x * view.misc.x + view.camUp.xyz * ndc.y * view.misc.y + view.camFwd.xyz;
  let p = view.camPos.xyz + rayU * zv;
  let nr = textureLoad(gNormal, pix, 0);
  let N = octDecode(nr.xy);
  let rdir = normalize(rayU);
  let vdir = -rdir;
  // The roof is thinner than the vertical probe spacing. A probe above
  // the canopy can see the sunlit roof skin in exactly the direction we
  // need for the ceiling below it. Estimate the broad ground return on
  // those downward-facing panels directly, with less exposure at the back.
  // Work lights are still evaluated in deferred lighting.
  // (by day only: after dark no sunlit skin is there to leak, and the probes carry what the floodlit track and the
  // stands send up to a pale roof)
  let material = textureLoad(gMaterial, pix, 0);
  let model = i32(material.r * 255.0 + 0.5);
  let daylight = smoothstep(0.015, 0.11, view.fog.w);
  // How much of a ceiling this is: all of it facing down, none facing up (the wing roofs turn through every angle).
  let ceiling = select(0.0, smoothstep(0.1, -0.4, N.y), model == ${MODEL.SOFFIT});
  var under = 0.0; var roofE = vec3f(0.0);
  if (ceiling * daylight > 0.0) {
    let sky = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
    let groundSun = view.sunColor.rgb * max(view.sunDir.y, 0.0) * view.sunDir.w / PI;
    roofE = (sky * 0.23 + groundSun * 0.037) * (0.4 + 0.6 * material.g);
    under = ceiling * daylight;
    if (under >= 1.0) {
      textureStore(outTex, q0, vec4f(hdr3(roofE * view.preExp.x), -zv));
      if (q0.x < sd.x && q0.y < sd.y) { textureStore(specOut, q0, vec4f(0.18, 0.0, 0.0, 1.0)); }
      return;
    }
  }
  // (after dark a roof reads the probes from 2.5 m below its skin, where the light is the same and a probe above it is
  // plainly hidden: right at the skin each one is neither seen nor hidden, and drew a star on it)
  let pr = ddgiIrradiance(p - vec3f(0.0, 2.5 * ceiling, 0.0), N, vdir);
  var vis = 1.0;
  // (not on High, three cascades: its reflection rays go on into the world where the screen misses)
  if (nr.z < 0.6 && ddU.grid.z < 2.5) {
    let R = reflect(rdir, N);
    let prR = ddgiIrradiance(p, R, vdir);
    if (prR.a > 0.01) {
      let skyR = textureSampleLevel(irrSky, lin, R, 0.0).rgb;
      vis = mix(1.0, sat(luma(prR.rgb / prR.a) / max(luma(skyR), 1e-6)), prR.a * (1.0 - smoothstep(0.45, 0.6, nr.z)));
    }
  }
  if (q0.x < sd.x && q0.y < sd.y) { textureStore(specOut, q0, vec4f(vis, 0.0, 0.0, 1.0)); }
  var E = pr.rgb;
  if (pr.a < 0.999) {
    let skyUp = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
    let ground = vec3f(0.11, 0.115, 0.09) * (view.sunColor.rgb * max(view.sunDir.y, 0.0) * view.sunDir.w / PI + skyUp) * sat(-N.y * 0.5 + 0.5) * 0.85;
    let occ = material.b;
    E += (textureSampleLevel(irrSky, lin, N, 0.0).rgb * occ + ground) * (1.0 - pr.a);
  }
  E = mix(E, roofE, under);
  textureStore(outTex, q0, vec4f(hdr3(max(E, vec3f(0.0)) * view.preExp.x), -zv));
}`;

// Multi-pass 3x3 B3-spline SVGF à-trous wavelet filter (strides 1 -> 2 -> 4 -> 8 [-> 16], Schied et al. HPG 2017):
//   - Pass 0 (step = 1): reads hist[cur] + plane/normal-masked 3x3 variance prefilter from mom[cur], writes (rgb, var).
//   - The passes between read (rgb, var) + hist[cur].a (z), propagate the variance and write (rgb, var).
//   - The last pass writes (rgb, +z) to `atA`, which PROBE_CS lays over the probes' light.
// Four passes reach +-15 half-res texels, five +-31 (GI.resize picks by resolution: the footprint is a share of the
// screen, so the same light is as smooth at 4K as at 1080p), with no holes: every stride doubles the last.
const ATROUS_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> atu: vec4f;           // x = stride (1, 2, 4, ...), y = pass index, z = 1 on the last pass
@group(0) @binding(2) var src: texture_2d<f32>;          // pass 0: (rgb, z), pass 1/2: (rgb, variance)
@group(0) @binding(3) var depthSrc: texture_2d<f32>;     // temporal output holding view depth z in .a
@group(0) @binding(4) var gNormal: texture_2d<f32>;
@group(0) @binding(5) var mom: texture_2d<f32>;          // pass 0: z = historyLen, a = variance (pre-exposed)
@group(0) @binding(6) var outTex: texture_storage_2d<rgba16float, write>;
${WGSL_VIEW_RAY}
${WGSL_GI_PLANE}
@compute @workgroup_size(8, 8) fn atrous(@builtin(global_invocation_id) id: vec3u) {
  let od = vec2i(textureDimensions(outTex));
  let q = vec2i(id.xy);
  if (q.x >= od.x || q.y >= od.y) { return; }
  let z0 = textureLoad(depthSrc, q, 0).a;
  if (z0 <= 0.0) { textureStore(outTex, q, vec4f(0.0)); return; }
  let c0 = textureLoad(src, q, 0);
  let full = vec2i(view.size.xy) - 1;
  let n0 = octDecode(textureLoad(gNormal, min(q * 2, full), 0).xy);
  let step = i32(atu.x);
  let passIdx = i32(atu.y);
  let l0 = luma(c0.rgb);
  let p0 = relPos(min(q * 2, full), z0);

  // Variance at center: on pass 0, depth- and normal-masked 3x3 Gaussian prefilter (ignoring sky / silhouette edges);
  // on passes 1 and 2, the propagated variance carried in src.a.
  var v0 = c0.a;
  if (passIdx == 0) {
    var vs = 0.0; var vw = 0.0;
    for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
      let p = q + vec2i(x, y);
      if (any(p < vec2i(0)) || any(p >= od)) { continue; }
      let mp = textureLoad(mom, p, 0);
      if (mp.z <= 0.0) { continue; }
      let zp = textureLoad(depthSrc, p, 0).a;
      if (zp <= 0.0 || planeWeight(p0, n0, z0, relPos(min(p * 2, full), zp)) < 0.2) { continue; }
      let np = octDecode(textureLoad(gNormal, min(p * 2, full), 0).xy);
      if (dot(np, n0) < 0.85) { continue; }
      let w = select(0.5, 1.0, x == 0) * select(0.5, 1.0, y == 0);
      vs += mp.a * w; vw += w;
    } }
    v0 = select(textureLoad(mom, q, 0).a, vs / max(vw, 1e-6), vw > 0.0);
  }

  let invSigL = 1.0 / (4.0 * sqrt(max(v0, 0.0)) + 0.0008 * (0.15 + l0));
  // 3x3 B3-spline kernel [1/4, 1/2, 1/4]
  var sum = c0.rgb * 0.25;
  var wsum = 0.25;
  var vsum = v0 * 0.0625;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    if (x == 0 && y == 0) { continue; }
    let p = q + vec2i(x, y) * step;
    if (any(p < vec2i(0)) || any(p >= od)) { continue; }
    let zp = textureLoad(depthSrc, p, 0).a;
    if (zp <= 0.0) { continue; }
    let t = textureLoad(src, p, 0);
    let np = octDecode(textureLoad(gNormal, min(p * 2, full), 0).xy);
    let kw = select(0.25, 0.5, x == 0) * select(0.25, 0.5, y == 0);
    let wn = pow(sat(dot(np, n0)), 16.0);
    let wz = planeWeight(p0, n0, z0, relPos(min(p * 2, full), zp));
    let wl = exp(-abs(luma(t.rgb) - l0) * invSigL);
    let w = kw * wn * wz * wl;
    let vp = select(t.a, textureLoad(mom, p, 0).a, passIdx == 0);
    sum += t.rgb * w; wsum += w; vsum += vp * w * w;
  } }
  let res = hdr3(max(sum / max(wsum, 1e-6), vec3f(0.0)));
  let vOut = min(vsum / max(wsum * wsum, 1e-12), 6.0e4);
  textureStore(outTex, q, vec4f(res, select(vOut, z0, atu.z > 0.5)));
}`;

class GI {
  constructor() {
    this.traced = false; this.specular = true; this.textures = []; this.probes = null;
    this.flip = 0; this._uboData = new Float32Array(4);
  }
  async init() {
    [this.pDenoise, this.pAtrous, this.pProbe] = await Promise.all([
      computePassPipeline('gi-denoise', DENOISE_CS, 'denoise'),
      computePassPipeline('gi-atrous', ATROUS_CS, 'atrous'),
      computePassPipeline('gi-probes', PROBE_CS, 'probes'),
    ]);
    this.ubo = uniformBuffer('gi', 16);
    // Static uniform buffers for the à-trous passes (strides 1, 2, 4, 8 and 16; a last-pass variant of the final two,
    // as either may end the chain: resize()) — uploaded once at init.
    const atUbo = (step, idx, last) => {
      const b = uniformBuffer('gi-atrous-' + step + (last ? '-last' : ''), 16);
      gpu.device.queue.writeBuffer(b, 0, new Float32Array([step, idx, last, 0]));
      return b;
    };
    this.atUbos = [1, 2, 4, 8, 16].map((step, idx) => [atUbo(step, idx, 0), atUbo(step, idx, 1)]);
    this._dummyView = texture('gi-dummy', 'rgba16float', 1, 1, { usage: GPUTextureUsage.TEXTURE_BINDING }).createView();
    this.view = this.specView = this._dummyView;
  }
  _free() {
    for (const t of this.textures) t.destroy();
    this.textures = [];
    this.raw = this.final = this.spec = this.atA = this.atB = null;
    this.hist = this.mom = this.prevN = null;
    this.gDenoise = this.gAtrous = this.gProbe = this.gBoth = null;
    this.view = this.specView = this._dummyView;
  }
  // With the cars traced (Medium, High, Ultra) or from the probes alone (Low), which spares the denoiser's targets.
  setTraced(on, specular) {
    on = !!on;
    if (on === this.traced && this.specular === specular) return false;
    this.traced = on; this.specular = specular;
    if (this._size) this.resize(...this._size);
    return true;
  }
  resize(w, h, viewUbo, depthView, normalView, materialView, velView, velHistViews, carUbo) {
    this._size = [w, h, viewUbo, depthView, normalView, materialView, velView, velHistViews, carUbo];
    this._free();
    this.hw = Math.max(1, w >> 1); this.hh = Math.max(1, h >> 1);
    this._res = { viewUbo, depthView, normalView, materialView };
    this.cleared = false;
    this.tracedLast = false;
    this.flip = 0;
    const U = GPUTextureUsage;
    const use = U.TEXTURE_BINDING | U.STORAGE_BINDING | U.COPY_SRC | U.COPY_DST | U.RENDER_ATTACHMENT;
    const mkTex = (label, tw = this.hw, th = this.hh) => texture(label, 'rgba16float', tw, th, { usage: use });
    const mkU32 = (label) => texture(label, 'r32uint', this.hw, this.hh, { usage: U.TEXTURE_BINDING | U.STORAGE_BINDING });

    this.final = mkTex('gi');
    // Three probe cascades already trace the world behind screen misses.
    // Bind a one-texel storage target instead of writing and reading an all-white half-size map.
    this.spec = this.specular ? mkTex('gi-spec') : mkTex('gi-spec-unused', 1, 1);
    this.textures = [this.final, this.spec];
    this.view = this.final.createView();
    this.specView = this.spec.createView();
    if (!this.traced) { this.bindProbes(); return; }

    // The cars' light: quarter-res raw + ping-pong temporal/moments/normals + 2 à-trous ping-pong targets.
    this.raw = mkTex('gi-raw', Math.ceil(this.hw / 2), Math.ceil(this.hh / 2));
    this.hist = [mkTex('gi-hist0'), mkTex('gi-hist1')];
    this.mom = [mkTex('gi-mom0'), mkTex('gi-mom1')];
    this.prevN = [mkU32('gi-n0'), mkU32('gi-n1')];
    this.atA = mkTex('gi-atrous-a');
    this.atB = mkTex('gi-atrous-b');
    this.textures.push(this.raw, ...this.hist, ...this.mom, ...this.prevN, this.atA, this.atB);

    // gDenoise[cur][latest]: writes into slot `cur`, reads history from `1 - cur` and previous velocity from
    // `velHistViews[latest]`.
    this.gDenoise = [0, 1].map((cur) => {
      const prev = 1 - cur;
      return velHistViews.map((vh) => bindGroup(this.pDenoise, 0, [
        viewUbo, this.ubo, this.raw, this.hist[prev], velView, this.hist[cur],
        depthView, normalView, this.mom[prev], this.mom[cur], this.prevN[prev], this.prevN[cur], vh, carUbo,
      ], 'gi-denoise'));
    });
    // gAtrous[cur][pass]: B3-spline à-trous from hist[cur], ping-ponging between atA and atB so that the last
    // pass lands in atA. Five passes from 1440p up (a half-resolution grid of 700 rows or more), four below.
    const passes = this.passes = this.hh >= 700 ? 5 : 4;
    this.gAtrous = [0, 1].map((cur) => Array.from({ length: passes }, (_, i) => {
      const dst = (passes - 1 - i) % 2 === 0 ? this.atA : this.atB;
      const src = i === 0 ? this.hist[cur] : dst === this.atA ? this.atB : this.atA;
      return bindGroup(this.pAtrous, 0, [viewUbo, this.atUbos[i][i === passes - 1 ? 1 : 0], src, this.hist[cur], normalView, this.mom[cur], dst], 'gi-atrous-' + (1 << i));
    }));
    this.bindProbes();
  }
  setWorld(irrSkyView) {
    this._irrSky = irrSkyView;
    this.bindProbes();
  }
  setProbes(ddgi) {
    this.probes = ddgi;
    this.bindProbes();
  }
  bindProbes() {
    const R = this._res;
    const group = (traced) => this.probeGroupFor(R.viewUbo, R.depthView, R.normalView, R.materialView, this.final, this.spec, traced);
    this.gProbe = this.final && R ? group() : null;                  // (without this frame's traced light, and with it)
    this.gBoth = this.gProbe && this.atA ? group(this.atA) : null;
  }
  // Probe volume light for a view (this one, and mirrors.js's).
  probeGroupFor(viewUbo, depthView, normalView, materialView, outView, specView, traced = this._dummyView) {
    const P = this.probes;
    if (!P || !this._irrSky || !this.pProbe) return null;
    return entryBindGroup(this.pProbe, PROBE_CS, 'probes', [
      viewUbo, P.ubo, depthView, normalView, materialView, this._irrSky, sampler('linear'), P.irrView, P.depView, P.tex.meta, outView, specView, traced,
    ], 'gi-probes');
  }
  // traced: whether runGI has written this frame's rays into `raw`.
  run(enc, reset, traced = false, latest = 0) {
    if (!this.final) return;
    if (!this.gProbe) {
      if (!this.cleared) { clearTextures(enc, 'gi-clear', [this.final]); this.cleared = true; }
      this.tracedLast = false;
      return;
    }
    this.cleared = false;
    const c = enc.beginComputePass({ label: 'gi' });
    if (traced) {
      const cur = this.flip, u = this._uboData;
      this.flip = 1 - cur;
      u[0] = reset || !this.tracedLast ? 1 : 0.06; u[1] = 1.85; u[2] = 0.25; u[3] = 32;
      gpu.device.queue.writeBuffer(this.ubo, 0, u);
      dispatch2D(c, this.pDenoise, this.gDenoise[cur][latest & 1], this.hw, this.hh);
      for (const g of this.gAtrous[cur]) dispatch2D(c, this.pAtrous, g, this.hw, this.hh);
    }
    this.tracedLast = traced;
    dispatch2D(c, this.pProbe, traced ? this.gBoth : this.gProbe, this.hw, this.hh);
    c.end();
  }
}

export { WGSL_GI_OFFSET, GI };
