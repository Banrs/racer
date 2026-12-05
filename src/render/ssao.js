// Screen-space ambient occlusion (horizon-based, after Jimenez et al. "Practical Real-Time Strategies for Accurate
// Indirect Occlusion"), at half resolution, with bent normals, and a denoiser that makes it temporally stable.
// Trace output (rgba16float): r = visibility 0..1, g = view depth (m), ba = octahedral bent normal (world).
// The slice directions rotate every frame; the denoiser blurs this frame's result with depth-aware weights, then
// blends it with last frame's (reprojected by the G-buffer velocity, clamped to this frame's neighbourhood and
// dropped where the depth no longer matches). The lighting pass upsamples the result with depth-aware weights.
import { gpu, texture, fullscreenPipeline, uniformBuffer, bindGroup, computePassPipeline, dispatch2D, drawFullscreen } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_TEMPORAL } from './common.js';

const AO_FS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var gDepth: texture_depth_2d;
@group(0) @binding(2) var gNormal: texture_2d<f32>;
@group(0) @binding(3) var<uniform> aoU: vec4f;        // x = slices, y = steps, z = radius scale
fn viewPos(pix: vec2i, full: vec2f) -> vec3f {
  let z = view.camRight.w / max(textureLoad(gDepth, pix, 0), 1e-7);      // distance along the view axis
  let ndc = uvToNdc((vec2f(pix) + 0.5) / full);
  return vec3f(ndc.x * view.misc.x * z, ndc.y * view.misc.y * z, -z);
}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let full = view.size.xy;
  let pix = vec2i(in.pos.xy) * 2;
  if (textureLoad(gDepth, pix, 0) <= 0.0) { return vec4f(1.0, 6.0e4, 0.0, 0.0); }
  let P = viewPos(pix, full);
  let Nw = octDecode(textureLoad(gNormal, pix, 0).xy);
  let N = vec3f(dot(Nw, view.camRight.xyz), dot(Nw, view.camUp.xyz), -dot(Nw, view.camFwd.xyz));
  let V = normalize(-P);
  let dist = -P.z;
  let radius = clamp(1.1 + dist * 0.014, 1.1, 7.0) * aoU.z;               // metres; grows gently with distance
  let rpx = min(radius * full.y * 0.5 / (view.misc.y * dist), 170.0);     // in full-resolution pixels
  if (rpx < 3.0) { return vec4f(1.0, dist, octEncode(Nw)); }
  // slice rotation and step offset: two independent numbers per pixel and frame, low-discrepancy over the frames
  // (common.js ldNoise2). GTAO takes its rotation and its step offset as two separate spatial and temporal sequences
  // (Jimenez et al. 2016: six rotations, four offsets). An offset derived from the rotation (scaled, plus a little
  // white noise) would put the pairs a pixel takes over the frames along a line rather than over the square, and
  // the denoiser's history would converge to a pattern of its own.
  let nn = ldNoise2(in.pos.xy, view.camUp.w);
  let n1 = nn.x; let n2 = nn.y;
  let maxP = vec2i(full) - vec2i(1);
  var vis = 0.0;
  var bent = vec3f(0.0);
  let SLICES = i32(aoU.x); let STEPS = i32(aoU.y);
  for (var s = 0; s < SLICES; s++) {
    let phi = (f32(s) + n1) * PI / f32(SLICES);
    let dir = vec2f(cos(phi), sin(phi));
    let dirV = vec3f(dir.x, -dir.y, 0.0);
    let ortho = dirV - V * dot(dirV, V);
    let axis = normalize(cross(dirV, V));
    let projN = N - axis * dot(N, axis);
    let projLen = length(projN);
    let cosN = clamp(dot(projN / max(projLen, 1e-4), V), -1.0, 1.0);
    let n = sign(dot(ortho, projN)) * acos(cosN);
    var hc = vec2f(-1.0);                                                  // highest horizon cosine on each side
    for (var k = 0; k < STEPS; k++) {
      let t = (f32(k) + n2) / f32(STEPS);
      let off = dir * (t * t * rpx + 1.5);
      for (var side = 0; side < 2; side++) {
        let sp = pix + vec2i(off * (f32(side) * 2.0 - 1.0));
        if (sp.x < 0 || sp.y < 0 || sp.x > maxP.x || sp.y > maxP.y) { continue; }
        let dv = viewPos(sp, full) - P;
        let dl = length(dv);
        let c = dot(dv / max(dl, 1e-4), V);
        let fall = sat(1.0 - (dl * dl) / (radius * radius * 3.2));
        hc[side] = max(hc[side], mix(-1.0, c, fall));
      }
    }
    let h0 = n + max(-acos(clamp(hc.x, -1.0, 1.0)) - n, -0.5 * PI);
    let h1 = n + min(acos(clamp(hc.y, -1.0, 1.0)) - n, 0.5 * PI);
    let sn = sin(n);
    vis += projLen * ((cosN + 2.0 * h0 * sn - cos(2.0 * h0 - n)) + (cosN + 2.0 * h1 * sn - cos(2.0 * h1 - n))) * 0.25;
    // bent normal: the middle of the open arc of this slice (angles measured from V, positive toward +ortho)
    let ob = ortho / max(length(ortho), 1e-5);
    let ba = (h0 + h1) * 0.5;
    bent += (V * cos(ba) + ob * sin(ba)) * projLen;
  }
  // back to world space; a little of the geometric normal keeps it stable where the slices disagree
  let bv = normalize(bent + N * 0.15);
  let bw = normalize(view.camRight.xyz * bv.x + view.camUp.xyz * bv.y - view.camFwd.xyz * bv.z);
  return vec4f(sat(vis / f32(SLICES)), dist, octEncode(bw));
}`;

// Denoiser: 3x3 depth-aware blur of this frame, then the temporal blend.
const DENOISE_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var cur: texture_2d<f32>;
@group(0) @binding(2) var hist: texture_2d<f32>;
@group(0) @binding(3) var velTex: texture_2d<f32>;
@group(0) @binding(4) var outTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var<uniform> aoU: vec4f;         // w = temporal blend (1 = none)
${WGSL_TEMPORAL}
@compute @workgroup_size(8, 8) fn denoise(@builtin(global_invocation_id) id: vec3u) {
  let od = vec2i(textureDimensions(outTex));
  let q = vec2i(id.xy);
  if (q.x >= od.x || q.y >= od.y) { return; }
  let c0 = textureLoad(cur, q, 0);
  let z = c0.g;
  if (z >= 5.5e4) { textureStore(outTex, q, vec4f(1.0, 6.0e4, 0.0, 0.0)); return; }
  var sum = 0.0; var wsum = 0.0; var bsum = vec3f(0.0);
  var mn = 1.0; var mx = 0.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let t = textureLoad(cur, clamp(q + vec2i(x, y), vec2i(0), od - 1), 0);
    if (t.g >= 5.5e4) { continue; }
    let w = select(0.6, 1.0, x == 0 && y == 0) / (0.02 + abs(t.g - z) / max(z, 1e-3) * 40.0);
    sum += t.r * w; wsum += w; bsum += octDecode(t.ba) * w;
    if (abs(t.g - z) < z * 0.05) { mn = min(mn, t.r); mx = max(mx, t.r); }
  } }
  var v = sum / max(wsum, 1e-6);
  var b = normalize(bsum + vec3f(0.0, 1e-4, 0.0));
  if (aoU.w < 0.999) {
    let rp = reprojectPixel(q, od, 2);
    if (rp.valid) {
      // Bilinear over the four history texels around the reprojected point, each kept where its depth agrees with
      // where this surface was last frame (Schied et al., SVGF, HPG 2017, section 4.1). The nearest texel alone shifted
      // the occlusion by up to half a texel (a whole pixel) every frame the camera moved, and the creases crawled.
      let pz = prevDepth(q, od, z, 2);
      let f = rp.puv * vec2f(od) - 0.5;
      let i0 = vec2i(floor(f)); let fw = f - floor(f);
      var hr = 0.0; var hb = vec3f(0.0); var hw = 0.0;
      for (var k = 0; k < 4; k++) {
        let o = vec2i(k & 1, k >> 1);
        let p = i0 + o;
        if (any(p < vec2i(0)) || any(p >= od)) { continue; }
        let h = textureLoad(hist, p, 0);
        if (h.g >= 5.5e4 || abs(h.g - pz) >= pz * 0.035) { continue; }
        let w = select(1.0 - fw.x, fw.x, o.x == 1) * select(1.0 - fw.y, fw.y, o.y == 1);
        hr += h.r * w; hb += octDecode(h.ba) * w; hw += w;
      }
      if (hw > 0.05) {
        let hv = clamp(hr / hw, mn - 0.06, mx + 0.06);
        let a = mix(aoU.w, 0.35, sat(rp.speed * dtScale60() / 30.0));
        v = mix(hv, v, a);
        b = normalize(mix(normalize(hb + vec3f(0.0, 1e-4, 0.0)), b, a));
      }
    }
  }
  textureStore(outTex, q, finite4(vec4f(v, z, octEncode(b)), vec4f(1.0, z, 0.0, 0.0)));
}`;

class SSAO {
  constructor() { this.slices = 3; this.steps = 5; this.radius = 1; this.temporal = true; }
  async init() {
    this.pipeline = await fullscreenPipeline('ssao', AO_FS, [{ format: 'rgba16float' }]);
    this.pDenoise = await computePassPipeline('ssao-denoise', DENOISE_CS, 'denoise');
    this.ubo = uniformBuffer('ssao', 16);
  }
  // w, h: scene resolution. Views of the G-buffer depth, normal and velocity targets.
  resize(w, h, viewUbo, depthView, normalView, velView) {
    for (const t of [this.raw, this.tex, this.hist]) if (t) t.destroy();
    const hw = Math.max(1, w >> 1), hh = Math.max(1, h >> 1), U = GPUTextureUsage;
    this.raw = texture('ssao-raw', 'rgba16float', hw, hh);
    this.tex = texture('ssao', 'rgba16float', hw, hh, { usage: U.TEXTURE_BINDING | U.STORAGE_BINDING | U.COPY_SRC });
    this.hist = texture('ssao-hist', 'rgba16float', hw, hh, { usage: U.TEXTURE_BINDING | U.COPY_DST });
    this.hw = hw; this.hh = hh;
    this.rawView = this.raw.createView();
    this.view = this.tex.createView();
    this.group = bindGroup(this.pipeline, 0, [viewUbo, depthView, normalView, this.ubo]);
    this.gDenoise = bindGroup(this.pDenoise, 0, [viewUbo, this.rawView, this.hist, velView, this.tex, this.ubo]);
  }
  run(enc, reset) {
    gpu.device.queue.writeBuffer(this.ubo, 0, new Float32Array([this.slices, this.steps, this.radius, this.temporal && !reset ? 0.12 : 1]));
    drawFullscreen(enc, this.pipeline, [this.rawView], [this.group], 'ssao', [1, 6e4, 0, 0]);
    const c = enc.beginComputePass({ label: 'ssao-denoise' });
    dispatch2D(c, this.pDenoise, this.gDenoise, this.hw, this.hh);
    c.end();
    enc.copyTextureToTexture({ texture: this.tex }, { texture: this.hist }, [this.hw, this.hh]);
  }
}

export { SSAO };
