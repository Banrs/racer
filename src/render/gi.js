// Half-resolution irradiance / pi, pre-exposed. Negative depth marks probe
// light, positive depth traced cars, zero the sky. Reproject quarter-resolution
// car samples and filter them in occupied tiles (after Schied et al., HPG 2017).
import { bindings, tex2d, depth2d, texCube, out16, uniform, read } from './bindings.js';
import { tileBuffer, tileWriter, tileEntry } from './tiles.js';
import { gpu, texture, uniformBuffer, sampler, bindGroup, entryBindGroup, computePassPipeline, dispatch2D, clearTextures } from '../gpu/device.js';
import { WGSL_VIEW_RAY, WGSL_TEMPORAL, MODEL, WGSL_SHARED } from './common.js';
import { WGSL_DDGI_U, WGSL_DDGI_SAMPLE } from './ddgi.js';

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

// Test distance from the receiver's tangent plane. Adjacent points
// on a grazing surface can be metres apart in depth and still coplanar.
const WGSL_GI_PLANE = /* wgsl */`
// camera-relative position of full-resolution pixel pix at view depth z
fn relPos(pix: vec2i, z: f32) -> vec3f { return viewRay((vec2f(pix) + 0.5) * view.size.zw) * z; }
fn planeLoss(p0: vec3f, n0: vec3f, z0: f32, p: vec3f) -> f32 {
  let d = p - p0;
  return abs(dot(n0, d)) / (0.006 * max(z0, 0.1) + 0.06 * length(d));
}
// A single record alongside radiance and depth. Two 11-bit octahedral
// coordinates, five bits for the car, five for history age.
// The second word holds temporal and spatial standard deviations in
// half precision. Squaring before storage loses dark cockpit detail.
fn recordCar(r: u32) -> i32 { return i32((r >> 22u) & 31u); }
fn recordNormal(r: u32) -> vec3f {
  let uv = vec2f(vec2u(r, r >> 11u) & vec2u(2047u));
  return octDecode((uv - 1023.0) * (1.0 / 1023.0));
}`;

const DENOISE_CS = /* wgsl */`
${WGSL_SHARED}
${WGSL_GI_U}
${bindings({
  view: uniform('View'), gu: uniform('GiU'),
  cur: tex2d,  // this frame's traced samples (quarter-res: pre-exposed rgb, view depth)
  hist: tex2d,  // last frame's temporal GI (pre-exposed rgb, view depth)
  velTex: tex2d, outTex: out16, gDepth: depth2d, gNormal: tex2d, prevRecords: 'texture_2d<u32>',
  recordOut: 'texture_storage_2d<rg32uint, write>',
  velPrevTex: tex2d,  // last resolved frame's motion vectors
  gMaterial: tex2d,
})}
${WGSL_VIEW_RAY}
${WGSL_GI_PLANE}
${WGSL_TEMPORAL}
${WGSL_GI_OFFSET}
// Normal- and depth-aware bilinear history reprojection (SVGF section 4.1).
struct HistTap { c: vec3f, age: f32, second: f32, w: f32 }
fn historyAt(pix: vec2i, od: vec2i, z: f32, n0: vec3f, vel: vec2f, puv: vec2f, car: i32) -> HistTap {
  let pz = prevDepthVel(pix, z, vel);
  let fc = histCoord(puv, 2);
  let i0 = vec2i(floor(fc)); let fw = fc - floor(fc);
  var c = vec3f(0.0); var age = 0.0; var second = 0.0; var ws = 0.0;
  for (var k = 0; k < 4; k++) {
    let o = vec2i(k & 1, k >> 1);
    let p = i0 + o;
    if (any(p < vec2i(0)) || any(p >= od)) { continue; }
    let h = textureLoad(hist, p, 0);
    if (h.a <= 0.0 || abs(h.a - pz) >= pz * 0.03) { continue; }
    let old = textureLoad(prevRecords, p, 0).rg;
    if (recordCar(old.x) != car || dot(recordNormal(old.x), n0) < 0.82) { continue; }
    let w = select(1.0 - fw.x, fw.x, o.x == 1) * select(1.0 - fw.y, fw.y, o.y == 1);
    let dev = unpack2x16float(old.y).x;
    second += (dev * dev + sq(luma(h.rgb))) * w;
    // Quarter-frame resolution for a reset or disocclusion. The last
    // code denotes a fully converged history.
    let t = f32(old.x >> 27u);
    age += select(max(0.25 * t, t - 6.0), gu.p0.w, t == 31.0) * w;
    c += h.rgb * w; ws += w;
  }
  return HistTap(c / max(ws, 1e-6), age / max(ws, 1e-6), second / max(ws, 1e-6), ws);
}
${tileWriter(12)}
fn accumulate(q: vec2i) -> bool {
  let od = vec2i(textureDimensions(outTex));
  if (any(q >= od)) { return false; }
  let full = vec2i(view.size.xy) - 1;
  let pix = min(q * 2, full);
  let d = textureLoad(gDepth, pix, 0);
  let z = view.camRight.w / max(d, 1e-12);
  let car = surfaceCar(textureLoad(gMaterial, pix, 0));
  if (z > 420.0 || car < 0) {
    textureStore(outTex, q, vec4f(0.0));
    // Only a positive depth makes a record valid.
    return false;
  }
  let p0 = relPos(pix, z);
  let nr = textureLoad(gNormal, pix, 0);
  let n0 = surfaceNormal(nr);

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
  var m1 = vec3f(0.0); var m2 = vec3f(0.0); var sw = 0.0;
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
    if (surfaceCar(textureLoad(gMaterial, fp, 0)) != car) { continue; }
    let nk = surfaceNormal(textureLoad(gNormal, fp, 0));
    let wn = sq(sq(sq(sat(dot(nk, n0)))));
    let loss = planeLoss(p0, n0, z, relPos(fp, t.a));
    let wd = exp(-0.35 * dot(dq, dq) - loss) * wn;
    if (isTraced && x == 0 && y == 0) { ownVal = t.rgb; hasOwn = true; }
    sum += t.rgb * wd; wsum += wd;
    // A slightly wider kernel estimates the radiance clamp.
    let ws = exp(-0.15 * dot(dq, dq) - loss) * wn;
    m1 += t.rgb * ws; m2 += t.rgb * t.rgb * ws; sw += ws;
    near += t.rgb; nearN += 1.0;
  } }

  let ok = hasOwn || wsum > 1e-4;
  var v = select(select(near / max(nearN, 1.0), sum / max(wsum, 1e-6), wsum > 1e-4), ownVal, hasOwn);
  let mean = select(v, m1 / max(sw, 1e-6), sw > 1e-4);
  let sig = select(vec3f(0.0), sqrt(max(m2 / max(sw, 1e-6) - mean * mean, vec3f(0.0))), sw > 1e-4);
  let lm = luma(mean);
  var n = 1.0;
  var variance = 0.0;
  var have = ok || nearN > 0.0;

  if (gu.p0.x < 0.999) {
    let vel = textureLoad(velTex, pix, 0).xy;
    let puv = (vec2f(pix) + 0.5) * view.size.zw - vel;
    if (all(puv > vec2f(0.0)) && all(puv < vec2f(1.0))) {
      let ps = vec2i(textureDimensions(velPrevTex));
      let vp = textureLoad(velPrevTex, clamp(vec2i(puv * vec2f(ps)), vec2i(0), ps - 1), 0).xy * prevDtScale();
      if (prevVelSame(vp, vel, view.size.xy)) {
        let h = historyAt(pix, od, z, n0, vel, puv, car);
        if (h.w > 0.05) {
          let ez = view.preExp.z;
          let hc = h.c * ez;
          // Clamp in pre-exposed space (white = 0.125 -> 0.0015 padding is 1.2% of white day and night).
          let pad = vec3f(0.0015);
          let hv = clamp(hc, mean - sig * gu.p0.y - pad, mean + sig * gu.p0.y + pad);
          // A large change outside the clamp box invalidates the old lighting.
          let hl = luma(hc);
          let relDiff = abs(hl - lm) / max(max(hl, lm), 0.008);
          let clampDist = length(hc - hv) / max(length(sig) + 0.003, 0.003);
          let lightJump = smoothstep(0.38, 0.85, relDiff) * smoothstep(0.25, 1.25, clampDist);
          let hLen = mix(h.age, 0.0, lightJump);
          n = select(hLen, min(hLen + 1.0, gu.p0.w), ok);
          let speed = length(vel * view.size.xy);
          let spBlend = mix(0.0, gu.p0.z, sat(speed * dtScale60() / 30.0));
          // On steady untraced frames, keep more converged history so neighbor interpolation does not soften edges.
          let baseMin = select(min(gu.p0.x, 0.035), gu.p0.x, isTraced);
          let blend = max(max(max(1.0 / max(n, 1.0), baseMin), spBlend), lightJump * 0.80);
          // Reproject the second moment, then update the variance
          // directly so that a small change survives a bright mean.
          variance = max(h.second * ez * ez - hl * hl, 0.0);
          if (ok) {
            let rate = max(blend, select(0.15, 0.2, isTraced));
            variance = (1.0 - rate) * (variance + rate * sq(luma(v) - hl));
          }
          v = select(hc, mix(hv, v, blend), ok);
          have = true;
        }
      }
    }
  }
  if (!have) { textureStore(outTex, q, vec4f(0.0)); return false; }
  let uv = vec2u(round(surfaceOct(nr) * 1023.0) + 1023.0);
  let age = u32(clamp(round(min(4.0 * n, n + 6.0)), 0.0, 31.0));
  let record = uv.x | (uv.y << 11u) | (u32(car) << 22u) | (age << 27u);
  let immature = 1.0 - sat((n - 4.0) / 28.0);
  let spread = max(sqrt(variance), luma(sig));
  let dev = sqrt(mix(variance, 4.0 * spread * spread, immature));
  let deviations = min(vec2f(sqrt(variance), dev), vec2f(6.0e4));
  textureStore(recordOut, q, vec4u(record, pack2x16float(deviations), 0u, 0u));
  textureStore(outTex, q, vec4f(hdr3(max(v, vec3f(0.0))), z));
  return true;
}
@compute @workgroup_size(8, 8) fn denoise(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  queueTile(id.xy, lane, accumulate(vec2i(id.xy)));
}`;

// Diffuse light from the DDGI probe volume (ddgi.js), stored pre-exposed (* view.preExp.x), wherever no traced light is.
// a = -view depth (negative marks probe light for lighting.js).
const PROBE_CS = /* wgsl */`
${WGSL_SHARED}
${WGSL_DDGI_U}
${bindings({
  view: uniform('View'), ddU: uniform('DdgiU'), gDepth: depth2d, gNormal: tex2d,
  gMaterial: tex2d, irrSky: texCube, lin: 'sampler', ddIrr: 'texture_2d_array<f32>',
  ddDep: 'texture_2d_array<f32>', ddMeta: read('array<vec4f>'), outTex: out16,
  specOut: 'texture_storage_2d<r32float, write>',  // r: sky visibility along mirror direction
  tracedTex: tex2d,  // positive a reserves a car pixel for the last à-trous pass
})}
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
  if (all(q0 < vec2i(textureDimensions(tracedTex))) && textureLoad(tracedTex, q0, 0).a > 0.0) {
    if (q0.x < sd.x && q0.y < sd.y) { textureStore(specOut, q0, vec4f(1.0)); }
    return;
  }
  let zv = view.camRight.w / depth;
  let ndc = vec2f((f32(pix.x) + 0.5) * 2.0 * view.size.z - 1.0, 1.0 - (f32(pix.y) + 0.5) * 2.0 * view.size.w) - view.jitter.xy;
  let rayU = view.camRight.xyz * ndc.x * view.misc.x + view.camUp.xyz * ndc.y * view.misc.y + view.camFwd.xyz;
  let p = view.camPos.xyz + rayU * zv;
  let nr = textureLoad(gNormal, pix, 0);
  let N = surfaceNormal(nr);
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
  let model = surfaceModel(material);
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

// 3×3 à-trous passes, doubling the stride each time. Current depth
// guards every read of sparse scratch and every write over probe light.
const ATROUS_CS = /* wgsl */`
${WGSL_SHARED}
// atu.xy gives stride and last-pass flag. depthSrc.a holds temporal view depth.
${bindings({
  view: uniform('View'), atu: uniform('vec4f'), src: tex2d, depthSrc: tex2d,
  records: 'texture_2d<u32>', outTex: out16,
})}
${WGSL_VIEW_RAY}
${WGSL_GI_PLANE}
${tileEntry('atrous', 6)}
  let od = vec2i(textureDimensions(outTex));
  let q = pix;
  if (any(q >= od)) { return; }
  let z0 = textureLoad(depthSrc, q, 0).a;
  if (z0 <= 0.0) { return; }
  let c0 = textureLoad(src, q, 0);
  let full = vec2i(view.size.xy) - 1;
  let record = textureLoad(records, q, 0).rg;
  let n0 = recordNormal(record.x);
  let step = i32(atu.x);
  let l0 = luma(c0.rgb);
  let p0 = relPos(min(q * 2, full), z0);

  // Variance is noisy itself. Prefilter it once along the surface.
  var dev0 = c0.a;
  if (step == 1) {
    var vs = 0.0; var vw = 0.0;
    for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
      let p = q + vec2i(x, y);
      if (any(p < vec2i(0)) || any(p >= od)) { continue; }
      let zp = textureLoad(depthSrc, p, 0).a;
      if (zp <= 0.0 || planeLoss(p0, n0, z0, relPos(min(p * 2, full), zp)) > 1.609438) { continue; }
      let r = textureLoad(records, p, 0).rg;
      if (recordCar(record.x) != recordCar(r.x) || dot(recordNormal(r.x), n0) < 0.85) { continue; }
      let w = select(0.5, 1.0, x == 0) * select(0.5, 1.0, y == 0);
      vs += sq(unpack2x16float(r.y).y) * w; vw += w;
    } }
    dev0 = sqrt(vs / max(vw, 1.0));
  }
  // Keep a tighter range near bright, changing lights.
  let width = mix(6.0, 4.0, smoothstep(0.008, 0.04, dev0));
  let invSigL = 1.0 / (width * dev0 + 0.0008 * (0.15 + l0));
  // 3x3 B3-spline kernel [1/4, 1/2, 1/4]
  var sum = c0.rgb * 0.25;
  var wsum = 0.25;
  var vsum = sq(dev0 * 0.25);
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    if (x == 0 && y == 0) { continue; }
    let p = q + vec2i(x, y) * step;
    if (any(p < vec2i(0)) || any(p >= od)) { continue; }
    let zp = textureLoad(depthSrc, p, 0).a;
    if (zp <= 0.0) { continue; }
    let r = textureLoad(records, p, 0).rg;
    if (recordCar(r.x) != recordCar(record.x)) { continue; }
    let np = recordNormal(r.x);
    let t = textureLoad(src, p, 0);
    let kw = select(0.25, 0.5, x == 0) * select(0.25, 0.5, y == 0);
    let wn = sq(sq(sq(sq(sat(dot(np, n0))))));
    let dz = planeLoss(p0, n0, z0, relPos(min(p * 2, full), zp));
    let w = kw * wn * exp(-dz - abs(luma(t.rgb) - l0) * invSigL);
    let dev = select(t.a, unpack2x16float(r.y).y, step == 1);
    sum += t.rgb * w; wsum += w; vsum += sq(w * dev);
  } }
  let a = select(sqrt(vsum) / wsum, z0, atu.y > 0.5);
  textureStore(outTex, q, vec4f(hdr3(sum / wsum), a));
}`;

class GI {
  constructor() {
    this.traced = false; this.specular = true; this.textures = []; this.probes = null;
    this._uboData = new Float32Array([1, 1.85, 0.25, 32]);
  }
  async init() {
    [this.pDenoise, this.pAtrous, this.pProbe] = await Promise.all([
      computePassPipeline('gi-denoise', DENOISE_CS, 'denoise'),
      computePassPipeline('gi-atrous', ATROUS_CS, 'atrous'),
      computePassPipeline('gi-probes', PROBE_CS, 'probes'),
    ]);
    this.ubo = uniformBuffer('gi', 16);
    const stride = (step, last = 0) => {
      const b = uniformBuffer('gi-atrous-' + step, 16);
      gpu.device.queue.writeBuffer(b, 0, new Float32Array([step, last, 0, 0]));
      return b;
    };
    const shared = [stride(1), stride(2), stride(4)];
    this.short = [...shared, stride(8, 1)];
    this.long = [...shared, stride(8), stride(16, 1)];
    this._dummyView = texture('gi-dummy', 'rgba16float', 1, 1, { usage: GPUTextureUsage.TEXTURE_BINDING }).createView();
    this.view = this.specView = this._dummyView;
  }
  _free() {
    for (const t of this.textures) t.destroy();
    this.textures = [];
    this.tiles?.destroy();
    this.tiles = this.raw = this.final = this.spec = null;
    this.hist = this.records = null;
    this.gDenoise = this.gAtrous = this.gProbe = this.gBoth = null;
    this.view = this.specView = this._dummyView;
  }
  // With the cars traced (Medium, High, Ultra) or from the probes alone (Low), which spares the denoiser's targets.
  setTraced(on, specular, defer = false) {
    on = !!on;
    if (on === this.traced && this.specular === specular) return false;
    this.traced = on; this.specular = specular;
    this.resizePending = true;
    if (!defer && this._size) this.resize(...this._size);
    return true;
  }
  resize(w, h, viewUbo, depthView, normalView, materialView, velView, prevVelocity) {
    this.resizePending = false;
    this._size = [w, h, viewUbo, depthView, normalView, materialView, velView, prevVelocity];
    this._free();
    this.hw = Math.max(1, w >> 1); this.hh = Math.max(1, h >> 1);
    this._res = { viewUbo, depthView, normalView, materialView };
    this.cleared = false;
    this.tracedLast = false;
    const U = GPUTextureUsage;
    const use = U.TEXTURE_BINDING | U.STORAGE_BINDING | U.COPY_SRC | U.COPY_DST | U.RENDER_ATTACHMENT;
    const mkTex = (label, tw = this.hw, th = this.hh) => texture(label, 'rgba16float', tw, th, { usage: use });
    const mkRecord = (label) => texture(label, 'rg32uint', this.hw, this.hh, { usage: U.TEXTURE_BINDING | U.STORAGE_BINDING });

    this.final = mkTex('gi');
    // Three probe cascades already trace the world behind screen misses.
    // Bind a one-texel storage target instead of writing and reading an all-white half-size map.
    this.spec = texture('gi-spec', 'r32float', this.specular ? this.hw : 1, this.specular ? this.hh : 1, { usage: use });
    this.textures = [this.final, this.spec];
    this.view = this.final.createView();
    this.specView = this.spec.createView();
    if (!this.traced) { this.bindProbes(); return; }

    this.raw = mkTex('gi-raw', Math.ceil(this.hw / 2), Math.ceil(this.hh / 2));
    this.hist = [mkTex('gi-hist0'), mkTex('gi-hist1')];
    this.records = [mkRecord('gi-records0'), mkRecord('gi-records1')];
    this.textures.push(this.raw, ...this.hist, ...this.records);
    this.tiles = tileBuffer('gi-tiles', this.hw, this.hh);
    this.gDenoise = [0, 1].map(cur => bindGroup(this.pDenoise, 0, [
      viewUbo, this.ubo, this.raw, this.hist[1 - cur], velView, this.hist[cur], depthView, normalView,
      this.records[1 - cur], this.records[cur], prevVelocity, materialView, this.tiles,
    ], 'gi-denoise'));

    // Probes write only the world. Alternate the untouched car pixels
    // of that same target with the previous history, ending on final.
    const steps = this.hh >= 700 ? this.long : this.short;
    this.gAtrous = [0, 1].map(cur => {
      const chain = [this.hist[cur], ...steps.map((_, i) => ((steps.length - i) & 1) ? this.final : this.hist[1 - cur])];
      return steps.map((ubo, i) => bindGroup(this.pAtrous, 0, [
        viewUbo, ubo, chain[i], this.hist[cur], this.records[cur], chain[i + 1], this.tiles,
      ], 'gi-atrous-' + (1 << i)));
    });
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
    this.gBoth = this.gProbe && this.hist ? this.hist.map(group) : null;
  }
  // Probe volume light for a view (this one, and mirrors.js's).
  probeGroupFor(viewUbo, depthView, normalView, materialView, outView, specView, traced = this._dummyView) {
    const P = this.probes;
    if (!P || !this._irrSky || !this.pProbe) return null;
    return entryBindGroup(this.pProbe, [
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
    const cur = 1 - latest;
    if (traced) enc.clearBuffer(this.tiles, 0, 16);
    const c = enc.beginComputePass({ label: 'gi' });
    if (traced) {
      this._uboData[0] = reset || !this.tracedLast ? 1 : 0.06;
      gpu.device.queue.writeBuffer(this.ubo, 0, this._uboData);
      dispatch2D(c, this.pDenoise, this.gDenoise[cur], this.hw, this.hh);
    }
    dispatch2D(c, this.pProbe, traced ? this.gBoth[cur] : this.gProbe, this.hw, this.hh);
    if (traced) {
      c.setPipeline(this.pAtrous);
      for (const g of this.gAtrous[cur]) {
        c.setBindGroup(0, g);
        c.dispatchWorkgroupsIndirect(this.tiles, 0);
      }
    }
    this.tracedLast = traced;
    c.end();
  }
}

export { WGSL_GI_OFFSET, GI };
