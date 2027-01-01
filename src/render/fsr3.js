// AMD FidelityFX Super Resolution 3.1.6 in WGSL. Native AA at scale 1, temporal upscale below.
// Source: GPUOpen-LibrariesAndSDKs/FidelityFX-SDK v2.4.0, commit 7539ae8b6568ad29ed78a753404351daf3b5cca7.
// Kits/FidelityFX/upscalers/fsr3/include/gpu/{fsr3upscaler/*.h,spd/ffx_spd.h,fsr1/ffx_fsr1.h}
// and api/internal/gpu/ffx_core*.h. Deviations from AMD's passes are noted inline.
/*! This file is part of the FidelityFX SDK.

 Copyright (C) 2026 Advanced Micro Devices, Inc.

 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files(the "Software"), to deal
 in the Software without restriction, including without limitation the rights
 to use, copy, modify, merge, publish, distribute, sublicense, and /or sell
 copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions :

 The above copyright notice and this permission notice shall be included in
 all copies or substantial portions of the Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 THE SOFTWARE.
*/
// Inputs (ffx_fsr3upscaler_callbacks_hlsl.h): pre-exposed HDR, reverse Z (near/d), negated render UV velocity
// and sky rotation at infinity. Halton (2,3), +jitter, 8 × (display/render)² phases.
// RGBA carries reactivity, composition including reflections, car shade and display changes. Forward
// transparency uses max. Clamp history in tone space, with a separate linear mean above 199× white to retain
// glare.
import { bindings, tex2d, depth2d, out16, uniform, read, readWrite } from './bindings.js';
import { gpu, texture, sampler, shader, computePipeline, fullscreenPipeline, entryBindGroup, drawFullscreen, uniformBuffer, FULLSCREEN_VS } from '../gpu/device.js';
import { WGSL_VIEW_RAY, WGSL_EXPO_STATE, WGSL_SHOWN_EXPO, WGSL_SHARED } from './common.js';

// FindDepthExtents' offsets in AMD's order (the first nearest wins a tie), with their N3 fields
const DEPTH_TAPS = [['zz', 0, 0], ['pz', 1, 0], ['zp', 0, 1], ['zm', 0, -1], ['mz', -1, 0], ['mp', -1, 1], ['pp', 1, 1], ['mm', -1, -1], ['pm', 1, -1]];
const TAPS = ['00', '01', '02', '10', '11', '12', '20', '21', '22'];
// Unroll the flipped 3×3 in AMD's order. Only the full path separates
// excess above the HDR knee and excludes taps outside the viewport.
function upsampleTaps(full, native) {
  return TAPS.map((k, i) => {
    const pair = `fsr.kernel[${i >> 1}].${i & 1 ? 'zw' : 'xy'}`;
    const [y, x] = k;
    const weight = native ? pair + '.x' : `Lanczos2ApproxSq(wx[${x}] + wy[${y}])`;
    const box = native ? pair + '.y' : `ex[${x}] * ey[${y}]`;
    return `    {` + (full ? `
      let fOnScreenFactor = f32(insideX[${x}] && insideY[${y}]);
      let base = baseOf(c${k});
      let excess = c${k} - base;
      let fSample = RGBToYCoCg(Tonemap(base));
      let fSampleWeight = select(fOnScreenFactor * ${weight}, 0.0, bIsInitialSample);
      let fBoxSampleWeight = ${box} * fOnScreenFactor;
      upX += excess * fSampleWeight; xBox += excess * fBoxSampleWeight; xMax = max(xMax, excess * fOnScreenFactor);` : `
      let fSample = RGBToYCoCg(Tonemap(c${k}));
      let fSampleWeight = ${weight};
      let fBoxSampleWeight = ${box};`) + `
      up += fSample * fSampleWeight; upW += fSampleWeight;
      // the rectification box (RectificationBoxAddSample; the first sample sets the bounds)
      bc += fSample * fBoxSampleWeight; bv += fSample * fSample * fBoxSampleWeight; bw += fBoxSampleWeight;
      ${k === '00' ? 'bmin = fSample; bmax = fSample;' : 'bmin = min(bmin, fSample); bmax = max(bmax, fSample);'}
    }`;
  }).join(String.fromCharCode(10));
}

const fsrShader = native => /* wgsl */`
${WGSL_SHARED}
struct FsrU {
  renderSize: vec2f, upscaleSize: vec2f,
  deviceToViewDepth: vec2f, previousSize: vec2f,
  frameIndex: f32, jitterSequenceLength: f32, rcasSharpness: f32,
  kernel: array<vec4f, 5>, // Native AA only, interleaved Lanczos and rectification weights
}
${WGSL_EXPO_STATE}
${bindings({
  view: uniform('View'), fsr: uniform('FsrU'), expo: read('ExpoState'), s_LinearClamp: 'sampler',
  r_input_color: tex2d, r_input_velocity: tex2d, r_input_depth: depth2d, r_input_masks: tex2d,
  skip8: null, rw_reconstructed_previous_nearest_depth: readWrite('array<atomic<u32>>'),
  r_dilated_motion_vectors: tex2d, r_dilated_depth: tex2d, skip12: null, r_current_luma: tex2d,
  r_previous_luma: tex2d, r_farthest_depth_mip1: tex2d, r_spd_mips: tex2d, rw_spd_mip0: out16,
  rw_spd_mip1: out16, rw_spd_mip2: out16, r_shading_change: tex2d, r_accumulation: tex2d,
  r_dilated_reactive_masks: tex2d, r_luma_history: tex2d, r_luma_instability: tex2d,
  // After reactivity, reuse the reconstructed depths for thin feature locks.
  rw_locks: readWrite('array<f32>'), r_internal_upscaled_color: tex2d, r_excess_history: tex2d,
  r_rcas_input: tex2d, r_rcas_excess: tex2d,
  // A read-only alias avoids interlocked operations on D3D.
  r_depth_or_lock: read('array<u32>'), s_PointClamp: 'sampler',
})}
${WGSL_VIEW_RAY}

// All current and previous textures use their full extent. Linear
// clamp-to-edge already replicates the outer texel at every mip.
const ACCUMULATION_STEP: f32 = 1.0 / 3.0;
fn RenderSize() -> vec2i { return vec2i(fsr.renderSize); }
fn UpscaleSize() -> vec2i { return vec2i(fsr.upscaleSize); }
// the jitter in render pixels, from the engine's NDC offset (the image shifts by +jitter: y flips from NDC to pixels)
fn JitterUv() -> vec2f { return view.jitter.xy * vec2f(0.5, -0.5); }
fn Jitter() -> vec2f { return JitterUv() * fsr.renderSize; }
fn PreviousJitterUv() -> vec2f { return view.jitter.zw * vec2f(0.5, -0.5); }
fn DownscaleFactor() -> vec2f { return fsr.renderSize / fsr.upscaleSize; }
// the exposure that shows the pre-exposed frame: the meter's (last frame's), or the incident-light guide before the
// meter has run; AMD's fallback to 1 below 2^-15
${WGSL_SHOWN_EXPO}
fn Exposure() -> f32 {
  var e = shownExposure();
  if (e < 0.000030517578) { e = 1.0; }
  return e;
}

// ---- resource callbacks ---------------------------------------------------------------------------------------------
fn LoadInputColor(p: vec2i) -> vec3f { return textureLoad(r_input_color, p, 0).rgb; }
// The engine's velocity is uv now minus uv then; FSR's vector goes from now to then. The sky's comes from the camera
// alone: the view direction at infinity, through last frame's unjittered view-projection.
fn LoadInputMotionVectorValue(p: vec2i, fDepth: f32) -> vec2f {
  var mv = -textureLoad(r_input_velocity, p, 0).xy;
  if (fDepth <= 0.0) {
    let uv = (vec2f(p) + 0.5) / fsr.renderSize;
    let pc = view.prevViewProjNJ * vec4f(viewRayUV(uv, vec2f(0.0)), 0.0);
    mv = ndcToUv(pc.xy / max(pc.w, 1e-4)) - uv;
  }
  return finite4(vec4f(mv, 0.0, 0.0), vec4f(0.0)).xy;
}
fn LoadInputMotionVector(p: vec2i) -> vec2f { return LoadInputMotionVectorValue(p, textureLoad(r_input_depth, p, 0)); }
// The buffer holds a score = bits(+inf) - bits(view depth): larger is nearer, nonzero for every stored texel; a
// cleared 0 decodes to exactly the view depth a cleared device-depth 0 did, with no division on stored entries.
fn StoreReconstructedDepth(p: vec2i, uScore: u32) {
  atomicMax(&rw_reconstructed_previous_nearest_depth[p.y * RenderSize().x + p.x], uScore);
}
fn LoadReconstructedPrevDepthView(p: vec2i) -> f32 {
  let sc = r_depth_or_lock[p.y * RenderSize().x + p.x];
  if (sc == 0u) { return GetViewSpaceDepth(0.0); }
  return bitcast<f32>(0x7f800000u - sc);
}
fn LoadDilatedMotionVector(p: vec2i) -> vec2f { return textureLoad(r_dilated_motion_vectors, p, 0).xy; }
fn LoadDilatedDepth(p: vec2i) -> f32 { return textureLoad(r_dilated_depth, p, 0).x; }
fn SampleCurrentLuma(uv: vec2f) -> f32 { return textureSampleLevel(r_current_luma, s_LinearClamp, uv, 0.0).x; }
fn SampleFarthestDepthMip1(uv: vec2f) -> f32 { return textureSampleLevel(r_farthest_depth_mip1, s_LinearClamp, uv, 0.0).x; }
fn SampleSPDMipLevel(uv: vec2f, mip: u32) -> vec2f { return textureSampleLevel(r_spd_mips, s_LinearClamp, uv, f32(mip)).xy; }
fn SampleShadingChange(uv: vec2f) -> f32 { return textureSampleLevel(r_shading_change, s_LinearClamp, uv, 0.0).x; }
fn SampleAccumulation(uv: vec2f) -> f32 { return textureSampleLevel(r_accumulation, s_LinearClamp, uv, 0.0).x; }
fn SampleDilatedReactiveMasks(uv: vec2f) -> vec4f { return textureSampleLevel(r_dilated_reactive_masks, s_LinearClamp, uv, 0.0); }
fn SampleLumaHistory(uv: vec2f) -> vec4f { return textureSampleLevel(r_luma_history, s_LinearClamp, uv, 0.0); }
fn SampleLumaInstability(uv: vec2f) -> f32 { return textureSampleLevel(r_luma_instability, s_LinearClamp, uv, 0.0).x; }
fn LoadHistory(p: vec2i) -> vec4f { return textureLoad(r_internal_upscaled_color, p, 0); }

// ---- ffx_fsr3upscaler_common.h -----------------------------------------------------------------------------------
${native ? `fn roundToF16(x: f32) -> f32 { return unpack2x16float(pack2x16float(vec2f(x, 0.0))).x; }` : ''}
const FSR3UPSCALER_FP16_MIN = 6.10e-05;
const FSR3UPSCALER_FP16_MAX = 65504.0;
const FSR3UPSCALER_EPSILON = FSR3UPSCALER_FP16_MIN;
const FSR3UPSCALER_TONEMAP_EPSILON = FSR3UPSCALER_FP16_MIN;
const FSR3UPSCALER_FP32_MIN = 1.175494351e-38;
const fReconstructedDepthBilinearWeightThreshold = FSR3UPSCALER_EPSILON * 10.0;
fn ReconstructedDepthMvPxThreshold(fNearestDepthInMeters: f32) -> f32 { return mix(0.25, 0.75, sat(fNearestDepthInMeters / 100.0)); }
const fUpsampleLanczosWeightScale = 1.0 / 16.0;
const fAverageLanczosWeightPerFrame = 0.74 * fUpsampleLanczosWeightScale;
const fLockThreshold = 1.0;
const fLockMax = 2.0;
const REACTIVE = 0;
const DISOCCLUSION = 1;
const SHADING_CHANGE = 2;
const ACCUMULATION = 3;
fn Get4KVelocity(fMotionVector: vec2f) -> f32 { return length(fMotionVector * vec2f(3840.0, 2160.0)); }
struct RectificationBox { boxCenter: vec3f, boxVec: vec3f, aabbMin: vec3f, aabbMax: vec3f, fBoxCenterWeight: f32 }
fn RectificationBoxComputeVarianceBoxData(box: ptr<function, RectificationBox>) {
  (*box).fBoxCenterWeight = select(1.0, (*box).fBoxCenterWeight, abs((*box).fBoxCenterWeight) > FSR3UPSCALER_FP32_MIN);
  (*box).boxCenter /= (*box).fBoxCenterWeight;
  (*box).boxVec /= (*box).fBoxCenterWeight;
  (*box).boxVec = sqrt(abs((*box).boxVec - (*box).boxCenter * (*box).boxCenter));
}
fn MinDividedByMax3(v0: f32, v1: f32, fOnZeroReturnValue: f32) -> f32 { let m = max(v0, v1); return select(fOnZeroReturnValue, min(v0, v1) / m, m != 0.0); }
fn MinDividedByMax(v0: f32, v1: f32) -> f32 { let m = max(v0, v1); return select(0.0, min(v0, v1) / m, m != 0.0); }
// Middle grey at a half (AMD: white at a half): from a fiftieth of white to five times white this stays within 0.07 of the
// code value the film gives a grey (cameraResponse.js film), so a pixel half covered is shown half way.
const MIDDLE = 0.18;
// Input samples and stored history are nonnegative, including RCAS's input.
fn Tonemap(c: vec3f) -> vec3f { return c / (max(c.r, max(c.g, c.b)) + MIDDLE); }
fn InverseTonemap(c: vec3f) -> vec3f { return c * (MIDDLE / max(FSR3UPSCALER_TONEMAP_EPSILON, 1.0 - max(c.r, max(c.g, c.b)))); }
fn IsUvInside(uv: vec2f) -> bool { return uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0; }
fn ClampLoad(p: vec2i, o: vec2i, size: vec2i) -> vec2i { return clamp(p + o, vec2i(0), size - 1); }
fn IsOnScreen(p: vec2i, size: vec2i) -> bool { return all(vec2u(p) < vec2u(size)); }
fn ComputeHrPosFromLrPos(iPxLrPos: vec2i) -> vec2i {
  let fSrcJitteredPos = vec2f(iPxLrPos) + 0.5 - Jitter();
  return vec2i(floor(fSrcJitteredPos / fsr.renderSize * fsr.upscaleSize));
}
fn GetViewSpaceDepth(fDeviceDepth: f32) -> f32 { let f = fsr.deviceToViewDepth; return f[1] / (fDeviceDepth - f[0]); }
// GetBilinearSamplingData: the base texel and the four bilinear weights
struct Bilinear { base: vec2i, w: vec4f }
fn GetBilinearSamplingData(uv: vec2f, size: vec2i) -> Bilinear {
  let s = uv * vec2f(size) - 0.5;
  let f = fract(s);
  return Bilinear(vec2i(floor(s)), vec4f((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y));
}
const BILINEAR_OFFSETS = array<vec2i, 4>(vec2i(0, 0), vec2i(1, 0), vec2i(0, 1), vec2i(1, 1));
// A 3x3 neighbourhood of one channel in four gathers instead of nine loads (the 3x3 loops below are bound by their
// fetches). Fields by offset: m = -1, z = 0, p = +1, x then y. The clamping sampler repeats the edge texels, as the
// clamped loads did; a gather at the corner q returns (q.x - 1, q.y), q, (q.x, q.y - 1), q - 1 in x, y, z, w.
struct N3 { mm: f32, zm: f32, pm: f32, mz: f32, zz: f32, pz: f32, mp: f32, zp: f32, pp: f32 }
fn N3FromGathers(g0: vec4f, g1: vec4f, g2: vec4f, g3: vec4f) -> N3 { return N3(g0.w, g0.z, g1.z, g0.x, g0.y, g1.y, g2.x, g2.y, g3.y); }
fn Gather3x3(t: texture_2d<f32>, p: vec2i, r: vec2f) -> N3 {
  let q = vec2f(p);
  return N3FromGathers(textureGather(0, t, s_LinearClamp, q * r), textureGather(0, t, s_LinearClamp, (q + vec2f(1.0, 0.0)) * r),
                       textureGather(0, t, s_LinearClamp, (q + vec2f(0.0, 1.0)) * r), textureGather(0, t, s_LinearClamp, (q + 1.0) * r));
}
fn Gather3x3G(t: texture_2d<f32>, p: vec2i, r: vec2f) -> N3 {
  let q = vec2f(p);
  return N3FromGathers(textureGather(1, t, s_LinearClamp, q * r), textureGather(1, t, s_LinearClamp, (q + vec2f(1.0, 0.0)) * r),
                       textureGather(1, t, s_LinearClamp, (q + vec2f(0.0, 1.0)) * r), textureGather(1, t, s_LinearClamp, (q + 1.0) * r));
}
fn Gather3x3Depth(t: texture_depth_2d, p: vec2i, r: vec2f) -> N3 {
  let q = vec2f(p);
  return N3FromGathers(textureGather(t, s_PointClamp, q * r), textureGather(t, s_PointClamp, (q + vec2f(1.0, 0.0)) * r),
                       textureGather(t, s_PointClamp, (q + vec2f(0.0, 1.0)) * r), textureGather(t, s_PointClamp, (q + 1.0) * r));
}

// Pass 1 (ffx_fsr3upscaler_prepare_inputs.h). Scatter the nearest depth across the previous bilinear footprint.
// A camera travelling at 300 km/h moves 1.4 m per frame at 60 Hz, so use the previous matrix for static
// surfaces. Assume dynamic surfaces maintain their distance.
fn PrevViewDepth(uv: vec2f, z: f32, mv: vec2f) -> f32 {
  if (z > 2000.0) { return z; }
  let pc = previousClip(viewRay(uv) * z);
  if (pc.w <= 1e-3) { return z; }
  let still = (ndcToUv(pc.xy / pc.w) - uv + JitterUv()) * fsr.renderSize;
  let len = length(still);
  return select(z, pc.w, length(still - mv * fsr.renderSize) < 0.75 + 0.08 * len && len > 0.5);
}
fn ReconstructPrevDepth(iPxPos: vec2i, fDepth: f32, fMotionVector0: vec2f) {
  let fView = PrevViewDepth((vec2f(iPxPos) + 0.5) / fsr.renderSize, GetViewSpaceDepth(fDepth), fMotionVector0);
  let fNearestDepthInMeters = min(fView, FSR3UPSCALER_FP16_MAX);
  let fMotionVector = fMotionVector0 * f32(Get4KVelocity(fMotionVector0) > ReconstructedDepthMvPxThreshold(fNearestDepthInMeters));
  let fUv = (vec2f(iPxPos) + 0.5) / fsr.renderSize;
  let bi = GetBilinearSamplingData(fUv + fMotionVector, RenderSize());
  let uScore = 0x7f800000u - bitcast<u32>(fView);
  let rs = RenderSize();
${['x', 'y', 'z', 'w'].map((channel, i) => `  if (bi.w.${channel} > fReconstructedDepthBilinearWeightThreshold) {
    let p = bi.base + BILINEAR_OFFSETS[${i}];
    if (IsOnScreen(p, rs)) { StoreReconstructedDepth(p, uScore); }
  }`).join('\n')}
}
struct PrepOut { @location(0) mv: vec4f, @location(1) depth: vec4f, @location(2) luma: vec4f }
@fragment fn fs_prepare_inputs(in: FsOut) -> PrepOut {
  let iPxPos = vec2i(in.pos.xy);
  let rs = RenderSize();
  // Reverse Z. The first largest sample wins without a dynamic index.
  let n = Gather3x3Depth(r_input_depth, iPxPos, 1.0 / vec2f(rs));
  var fNearestCoord = iPxPos; var fNearest = n.zz;
  // Missing cardinal taps clamp to the centre. Missing diagonals
  // clamp to a cardinal tap already tested. Ties keep the earlier tap.
${DEPTH_TAPS.slice(1).map(([f, x, y]) => `  if (n.${f} > fNearest) { fNearestCoord = iPxPos + vec2i(${x}, ${y}); fNearest = n.${f}; }`).join(String.fromCharCode(10))}
  let fDilatedMotionVector = LoadInputMotionVectorValue(fNearestCoord, fNearest);
  if (fsr.frameIndex > 0.0) { ReconstructPrevDepth(iPxPos, fNearest, fDilatedMotionVector); }
  let fLuma = luma(max(vec3f(0.0), LoadInputColor(iPxPos)));
  return PrepOut(vec4f(fDilatedMotionVector, 0.0, 0.0), vec4f(fNearest), vec4f(fLuma));
}

// Pass 3 (ffx_fsr3upscaler_shading_change_pyramid.h). Compare sorted luma crosses to their reprojected samples.
// Reduce the smallest signed relative difference through three 2×2 SPD means (ffx_spd.h).
struct SampleSet { s0: f32, s1: f32, s2: f32, s3: f32, s4: f32 }
fn SortSet(s: ptr<function, SampleSet>) {
  var a = *s;
  var t: f32;
  // CompareSwap(i, j): the smaller to i, the larger to j
  t = min(a.s0, a.s3); a.s3 = max(a.s0, a.s3); a.s0 = t;   t = min(a.s1, a.s4); a.s4 = max(a.s1, a.s4); a.s1 = t;
  t = min(a.s0, a.s2); a.s2 = max(a.s0, a.s2); a.s0 = t;   t = min(a.s1, a.s3); a.s3 = max(a.s1, a.s3); a.s1 = t;
  t = min(a.s0, a.s1); a.s1 = max(a.s0, a.s1); a.s0 = t;   t = min(a.s2, a.s4); a.s4 = max(a.s2, a.s4); a.s2 = t;
  t = min(a.s1, a.s2); a.s2 = max(a.s1, a.s2); a.s1 = t;   t = min(a.s3, a.s4); a.s4 = max(a.s3, a.s4); a.s3 = t;
  t = min(a.s2, a.s3); a.s3 = max(a.s2, a.s3); a.s2 = t;
  *s = a;
}
// Shift the smaller set forward, testing the second step against the
// updated first head (AMD's five comparisons). All samples are positive.
fn ComputeMinimumDifference(current: SampleSet, previous: SampleSet) -> f32 {
  var x = current; var y = previous;
  SortSet(&x); SortSet(&y);
  var a = vec4f(x.s0, x.s1, x.s2, x.s3); var b = vec4f(y.s0, y.s1, y.s2, y.s3);
  var best = 2.0;
  for (var i = 0; i < 5; i++) {
    let delta = a.x - b.x;
    if (abs(delta) <= FSR3UPSCALER_FP16_MIN) { return 0.0; }
    let change = sign(delta) * (1.0 - MinDividedByMax(a.x, b.x));
    best = select(best, change, abs(change) < abs(best));
    a = select(a, vec4f(a.yzw, x.s4), a.x < b.x);
    b = select(b, vec4f(b.yzw, y.s4), a.x >= b.x);
  }
  return best;
}
// Two gathers at opposite corners share the centre texel. Clamp-to-edge
// duplicates exactly the missing arms of the cross at the viewport boundary.
fn loadCross(t: texture_2d<f32>, p: vec2i, sz: vec2i, k: f32) -> SampleSet {
  let a = textureGather(0, t, s_LinearClamp, vec2f(p) / vec2f(sz));
  let b = textureGather(0, t, s_LinearClamp, vec2f(p + 1) / vec2f(sz));
  let sides = max(vec4f(a.x, b.z, a.z, b.x) * k, vec4f(FSR3UPSCALER_EPSILON));
  return SampleSet(max(a.y * k, FSR3UPSCALER_EPSILON), sides.x, sides.y, sides.z, sides.w);
}
var<workgroup> spd0: array<array<vec2f, 16>, 16>;
var<workgroup> spd1: array<array<vec2f, 8>, 8>;
fn changeAt(p: vec2i, jitter: vec2f, exposure: f32, previous: f32) -> vec2f {
  let size = RenderSize(); let ps = vec2i(fsr.previousSize);
  let a = min(p, size - 1);
  let uv = (vec2f(a) + 0.5) / vec2f(size) + jitter + LoadDilatedMotionVector(a);
  if (!IsUvInside(uv)) { return vec2f(0.0); }
  let b = vec2i(floor(uv * vec2f(ps)));
  let d = ComputeMinimumDifference(loadCross(r_current_luma, a, size, exposure), loadCross(r_previous_luma, b, ps, previous));
  return vec2f(d, sign(d));
}
fn Reduce4(a: vec2f, b: vec2f, c: vec2f, d: vec2f) -> vec2f { return (a + b + c + d) * 0.25; }
@compute @workgroup_size(16, 16) fn cs_shading_change_pyramid(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let l = vec2i(lid.xy);
  let g = vec2i(wg.xy);
  let t = (g * 16 + l) * 2;
  let fE = Exposure();
  let fPrevJitterUv = PreviousJitterUv();
  let fBox = view.preExp.z * fE;
  let v0 = Reduce4(changeAt(t, fPrevJitterUv, fE, fBox),
                   changeAt(t + vec2i(0, 1), fPrevJitterUv, fE, fBox),
                   changeAt(t + vec2i(1, 0), fPrevJitterUv, fE, fBox),
                   changeAt(t + vec2i(1, 1), fPrevJitterUv, fE, fBox));
  let c0 = g * 16 + l;
  if (all(c0 < vec2i(textureDimensions(rw_spd_mip0)))) { textureStore(rw_spd_mip0, c0, vec4f(v0, 0.0, 0.0)); }
  spd0[l.y][l.x] = v0;
  workgroupBarrier();
  if (all(l < vec2i(8))) {
    let v = Reduce4(spd0[l.y * 2][l.x * 2], spd0[l.y * 2][l.x * 2 + 1], spd0[l.y * 2 + 1][l.x * 2], spd0[l.y * 2 + 1][l.x * 2 + 1]);
    let c1 = g * 8 + l;
    if (all(c1 < vec2i(textureDimensions(rw_spd_mip1)))) { textureStore(rw_spd_mip1, c1, vec4f(v, 0.0, 0.0)); }
    spd1[l.y][l.x] = v;
  }
  workgroupBarrier();
  if (all(l < vec2i(4))) {
    let v = Reduce4(spd1[l.y * 2][l.x * 2], spd1[l.y * 2][l.x * 2 + 1], spd1[l.y * 2 + 1][l.x * 2], spd1[l.y * 2 + 1][l.x * 2 + 1]);
    let c2 = g * 4 + l;
    if (all(c2 < vec2i(textureDimensions(rw_spd_mip2)))) { textureStore(rw_spd_mip2, c2, vec4f(v, 0.0, 0.0)); }
  }
}

// ---- pass 4: shading change (ffx_fsr3upscaler_shading_change.h) -------------------------------------------------------
// At half resolution: the largest |difference x sign agreement| over mips 0 to 2, the share of a neighbourhood whose
// shading changed coherently in one direction (a light switched on, a shadow swept across), not noise.
struct ShadeOut { @location(0) change: vec4f, @location(1) farMip1: vec4f }
@fragment fn fs_shading_change(in: FsOut) -> ShadeOut {
  let iPxPos = vec2i(in.pos.xy);
  // Fuse the only required level of AMD's pass 2 into pass 4. The four
  // 3×3 windows of a 2×2 tile share one 4×4 footprint. Keep the four
  // farthest depths in metres at full precision until their mean is stored.
  let fp = vec2f(iPxPos * 2); let r = 1.0 / fsr.renderSize;
  let a = textureGather(r_input_depth, s_PointClamp, fp * r);
  let b = textureGather(r_input_depth, s_PointClamp, (fp + vec2f(2.0, 0.0)) * r);
  let c = textureGather(r_input_depth, s_PointClamp, (fp + vec2f(0.0, 2.0)) * r);
  let d = textureGather(r_input_depth, s_PointClamp, (fp + 2.0) * r);
  // Each window contains the central four texels, one column, one row and a corner.
  let center = min(min(a.y, b.x), min(c.z, d.w));
  let columns = min(vec2f(a.x, b.y), vec2f(c.w, d.z));
  let rows = min(vec2f(a.z, c.y), vec2f(b.w, d.x));
  let z = min(vec4f(center), min(vec4f(a.w, c.x, b.z, d.y), min(columns.xxyy, rows.xyxy)));
  let f = fsr.deviceToViewDepth;
  let far = min(f.y / (z - f.x), vec4f(FSR3UPSCALER_FP16_MAX));
  let farOut = vec4f((far.x + far.y + far.z + far.w) * 0.25, 0.0, 0.0, 0.0);
  let size = (RenderSize() / 2);
  let fUv = (vec2f(iPxPos) + 0.5) / vec2f(size);
  let fMipUv = fUv + JitterUv();
  var fShadingChange = 0.0;
  for (var m = 0u; m < 3u; m++) {
    let s = SampleSPDMipLevel(fMipUv, m);
    let v = abs(s.x * s.y);
    if (v > 0.0) { fShadingChange = max(fShadingChange, v); }      // (fScale = 1 + 0 / 3)
  }
  return ShadeOut(vec4f(sat(fShadingChange)), farOut);
}

// Pass 5 (ffx_fsr3upscaler_prepare_reactivity.h). Only measure slope on a plane. Device depth is linear there,
// so the differences either side should agree within 25%. Across an edge even a small allowance can leave a
// car's outline in the background.
fn PlanarDepthStep(d0: f32, d1: f32, d2: f32, z: f32) -> f32 {
  let a = d1 - d0; let b = d2 - d1;
  if (a * b <= 0.0 || abs(a - b) > 0.25 * max(abs(a), abs(b))) { return 0.0; }
  return min(abs(GetViewSpaceDepth(d0) - z), abs(GetViewSpaceDepth(d2) - z));
}
fn DepthSlope(iPxPos: vec2i, c: f32, z: f32) -> f32 {
  let rs = RenderSize();
  let l = LoadDilatedDepth(ClampLoad(iPxPos, vec2i(-1, 0), rs));
  let r = LoadDilatedDepth(ClampLoad(iPxPos, vec2i(1, 0), rs));
  let u = LoadDilatedDepth(ClampLoad(iPxPos, vec2i(0, -1), rs));
  let d = LoadDilatedDepth(ClampLoad(iPxPos, vec2i(0, 1), rs));
  return max(PlanarDepthStep(l, c, r, z), PlanarDepthStep(u, c, d, z));
}
fn ComputeDisocclusions(fUv: vec2f, fMotionVector0: vec2f, f4KVelocity: f32, fCurrentDepthViewSpace: f32, fDepthSlope: f32) -> f32 {
  let fNearestDepthInMeters = min(fCurrentDepthViewSpace, FSR3UPSCALER_FP16_MAX);
  let fMotionVector = fMotionVector0 * f32(f4KVelocity > ReconstructedDepthMvPxThreshold(fNearestDepthInMeters));
  let bi = GetBilinearSamplingData(fUv + fMotionVector, RenderSize());
  var fDisocclusion = 0.0; var fWeightSum = 0.0; var bPotentialDisocclusion = true;
  let fHalfViewportWidth = length(fsr.renderSize * 0.5);
  const Ksep = 1.37e-05;
  // At low render scales depth changes quickly along grazing surfaces. Allow the measured slope over two pixels
  // so neighbours on one plane keep history. Tighten at native resolution to catch the road emerging from
  // behind tyres and wings.
  let fSlopeAllowance = ${native ? '0.75 * fDepthSlope' : 'clamp(0.75 / max(DownscaleFactor().x, 0.5), 0.75, 1.5) * fDepthSlope'};
  // (unrolled, the four reconstructed depths loaded up front; the loop's early exit is the bPotentialDisocclusion test)
${[0, 1, 2, 3].map((i) => `  let z${i} = LoadReconstructedPrevDepthView(ClampLoad(bi.base, BILINEAR_OFFSETS[${i}], RenderSize()));`).join(String.fromCharCode(10))}
${[0, 1, 2, 3].map((i) => `  if (bPotentialDisocclusion && bi.w[${i}] > fReconstructedDepthBilinearWeightThreshold) {
    let fDepthDifference = fCurrentDepthViewSpace - z${i};
    bPotentialDisocclusion = fDepthDifference > FSR3UPSCALER_FP32_MIN;
    if (bPotentialDisocclusion) {
      let fRequiredDepthSeparation = Ksep * fHalfViewportWidth * max(fCurrentDepthViewSpace, z${i}) + fSlopeAllowance;
      fDisocclusion += sat(fRequiredDepthSeparation / fDepthDifference) * bi.w[${i}];
      fWeightSum += bi.w[${i}];
    }
  }`).join(String.fromCharCode(10))}
  return select(0.0, sat(1.0 - fDisocclusion / fWeightSum), bPotentialDisocclusion && fWeightSum > 0.0);
}
fn ComputeMotionDivergence(fUv: vec2f, fMotionVector: vec2f, f4KVelocity: f32, fCurrentDepthInMeters: f32) -> f32 {
  let iPxReprojectedPos = vec2i((fUv + fMotionVector) * fsr.renderSize);
  // (a load off the screen reads zero, as a D3D load does)
  let on = IsOnScreen(iPxReprojectedPos, RenderSize());
  let p = clamp(iPxReprojectedPos, vec2i(0), RenderSize() - 1);
  let fReprojectedDepth = select(0.0, LoadDilatedDepth(p), on);
  let fReprojectedMotionVector = select(vec2f(0.0), LoadDilatedMotionVector(p), on);
  let fReprojectedVelocity = Get4KVelocity(fReprojectedMotionVector);
  let fMaxVel = max(f4KVelocity, fReprojectedVelocity);
  if (fMaxVel <= 0.0) { return 0.0; }
  let fNucleusDepthInMeters = GetViewSpaceDepth(fReprojectedDepth);
  let fDistanceFactor = MinDividedByMax(fNucleusDepthInMeters, fCurrentDepthInMeters);
  // True vector motion divergence: catches opposing/angled velocities AND stationary road uncovering behind a fast car.
  let fVelDiff = Get4KVelocity(fMotionVector - fReprojectedMotionVector);
  let fVelocityFactor = sat(fMaxVel / 8.0);
  return sat(fVelDiff / max(fMaxVel, 1.0)) * fDistanceFactor * fVelocityFactor;
}
fn localMax(n: N3) -> f32 {
  let a = max(vec4f(n.mm, n.zm, n.pm, n.mz), vec4f(n.mp, n.zp, n.pp, n.pz));
  return max(n.zz, max(max(a.x, a.y), max(a.z, a.w)));
}
// a one-pixel ridge or valley in luma that no 2x2 block of similar pixels explains: a thin feature, whose history is
// locked so the rectification does not erase it in the frames the jitter misses it
fn thinFeature(n: N3, E: f32) -> f32 {
${['zz', 'mm', 'zm', 'pm', 'mz', 'pz', 'mp', 'zp', 'pp'].map((f, i) => `  let s${i} = n.${f} * E;`).join(String.fromCharCode(10))}
  let fLumaMin = min(min(min(s0, s1), min(s2, s3)), min(min(s4, s5), min(min(s6, s7), s8)));
  let fLumaMax = max(FSR3UPSCALER_FP32_MIN, max(max(max(s0, s1), max(s2, s3)), max(max(s4, s5), max(max(s6, s7), s8))));
  // With the 90% threshold every dissimilar neighbour must be on
  // the same side of the centre. A ridge survives only when each
  // 2x2 block around the centre has such a neighbour.
  let range = fLumaMax - fLumaMin;
  let sides = abs(vec4f(s2, s5, s7, s4) - s0);
  let block = max(abs(vec4f(s1, s3, s8, s6) - s0), max(sides, sides.wxyz));
  if (range <= 0.0 || any(block < vec4f(0.9 * range))) { return 0.0; }
  let confidence = 1.0 - fLumaMin / fLumaMax;
  return select(0.0, confidence, confidence > 0.01);
}
struct ReactOut { @location(0) masks: vec4f, @location(1) accumulation: vec4f }
@fragment fn fs_prepare_reactivity(in: FsOut) -> ReactOut {
  // A cut replaces the entire picture, including the locks protecting
  // thin features. No old luma, depth or comparison pyramid is valid.
  if (fsr.frameIndex == 0.0) {
    return ReactOut(vec4f(0.0, 0.0, 1.0, 0.0), vec4f(ACCUMULATION_STEP));
  }
  let iPxPos = vec2i(in.pos.xy);
  let fUv = (vec2f(iPxPos) + 0.5) / fsr.renderSize;
  let invR = 1.0 / fsr.renderSize;
  let fMotionVector = LoadDilatedMotionVector(iPxPos);
  let f4KVelocity = Get4KVelocity(fMotionVector);
  let fDilatedDepth = LoadDilatedDepth(iPxPos);
  let fDilatedDepthViewSpace = GetViewSpaceDepth(fDilatedDepth);
  let fDisocclusion = ComputeDisocclusions(fUv, fMotionVector, f4KVelocity, PrevViewDepth(fUv, fDilatedDepthViewSpace, fMotionVector), DepthSlope(iPxPos, fDilatedDepth, fDilatedDepthViewSpace));
  // ComputeShadingChange (the jitter is put back: the accumulation pass samples it at the jittered position)
  // A reflection that slides over a body which itself stands still on the screen (the car one follows) averages into the
  // streak it is: only a share of its mask counts. Over ground that moves (a wet road) the history holds another image.
  let slides = sat(f4KVelocity / 6.0);
  // (a = 1: a screen's picture that has changed in this very frame. It counts whether or not it moves: all of the history
  // there is of the old one.)
  let fDilatedReactive = max(localMax(Gather3x3(r_input_masks, iPxPos, invR)) * slides, textureLoad(r_input_masks, iPxPos, 0).a);
  let fShadingChange = max(fDilatedReactive, sat(SampleShadingChange(fUv - JitterUv())));
  let fMotionDivergence = ComputeMotionDivergence(fUv, fMotionVector, f4KVelocity, fDilatedDepthViewSpace);
  let fDilatedTransparencyAndComposition = localMax(Gather3x3G(r_input_masks, iPxPos, invR)) * mix(0.25, 1.0, slides);
  let fFinalReactiveness = max(fMotionDivergence, max(fDilatedReactive, fDilatedTransparencyAndComposition));
  // UpdateAccumulation: how many frames this pixel has gathered, a third more each frame, set back by a change of
  // shading and below zero by a disocclusion (frame 0 after a reset reads no history: the accumulation is cleared)
  let fReprojectedUv = fUv + fMotionVector;
  var fAccumulation = 0.0;
  if (IsUvInside(fReprojectedUv)) {
    fAccumulation = sat(SampleAccumulation(fReprojectedUv));
  }
  fAccumulation = mix(fAccumulation, 0.0, fShadingChange);
  fAccumulation = mix(fAccumulation, min(-ACCUMULATION_STEP, fAccumulation), fDisocclusion);
  fAccumulation *= f32(round(fAccumulation * 100.0) > 1.0);
  let fAccumulatedFramesToStore = sat(fAccumulation + ACCUMULATION_STEP);
  // (the unorm target clamps the negative accumulation of a disocclusion to 0, as AMD's R8G8B8A8_UNORM does)
  return ReactOut(vec4f(fFinalReactiveness, fDisocclusion, fShadingChange, fAccumulation), vec4f(fAccumulatedFramesToStore));
}

// ---- pass 6: luma instability (ffx_fsr3upscaler_luma_instability.h) --------------------------------------------------
// Four frames of luma at each pixel: a pixel that flips back toward an older value (a sub-pixel feature the jitter
// alternately hits and misses) is unstable, and its history is trusted over the rectification box.
struct InstabOut { @location(0) history: vec4f, @location(1) instability: vec4f }
// uvJit: the pixel's jittered uv now, uvPrev: its reprojected uv in the last frame's jitter, mv: its motion, m: its
// reactive masks, E: the exposure
fn LumaInstability(uvJit: vec2f, uvPrev: vec2f, mv: vec2f, m: vec4f, E: f32) -> InstabOut {
  var r = InstabOut(vec4f(0.0), vec4f(0.0));
  if (!IsUvInside(uvPrev) || sat(m[ACCUMULATION]) <= 0.9) { return r; }
  let fCurrentFrameLuma = SampleCurrentLuma(uvJit) * E;
  let fLumaHistory = SampleLumaHistory(uvPrev) * view.preExp.z * E;
  // ComputeLumaInstabilityFactor
  var fLumaInstability = 0.0;
  let fDiffs0 = fCurrentFrameLuma - fLumaHistory[0];
  let fSimilarity0 = MinDividedByMax3(fCurrentFrameLuma, fLumaHistory[0], 1.0);
  var fMaxSimilarity = fSimilarity0;
  if (fSimilarity0 < 1.0) {
    for (var i = 1; i <= 3; i++) {
      let fDiffs1 = fCurrentFrameLuma - fLumaHistory[i];
      let fSimilarity1 = MinDividedByMax(fCurrentFrameLuma, fLumaHistory[i]);
      if (sign(fDiffs0) == sign(fDiffs1)) { fMaxSimilarity = max(fMaxSimilarity, fSimilarity1); }
    }
    fLumaInstability = f32(fMaxSimilarity > fSimilarity0);
  }
  r.history = vec4f(fCurrentFrameLuma, fLumaHistory.x, fLumaHistory.y, fLumaHistory.z) / E;
  let fVelocityWeight = 1.0 - sat(Get4KVelocity(mv) / 20.0);
  r.instability = vec4f(fLumaInstability * f32(r.history[3] != 0.0)
    * (fVelocityWeight * (1.0 - sat(m[DISOCCLUSION])) * (1.0 - sat(m[REACTIVE])) * (1.0 - sat(m[SHADING_CHANGE]))));
  return r;
}
@fragment fn fs_luma_instability(in: FsOut) -> InstabOut {
  let iPxPos = vec2i(in.pos.xy);
  let mv = LoadDilatedMotionVector(iPxPos);
  let fUv = (vec2f(iPxPos) + 0.5) / fsr.renderSize;
  let uvJit = fUv + JitterUv();
  let uvPrev = fUv + PreviousJitterUv() + mv;
  let e = Exposure();
  rw_locks[iPxPos.y * RenderSize().x + iPxPos.x] = thinFeature(Gather3x3(r_current_luma, iPxPos, 1.0 / fsr.renderSize), e);
  return LumaInstability(uvJit, uvPrev, mv, SampleDilatedReactiveMasks(uvJit), e);
}

// Pass 7 (ffx_fsr3upscaler_accumulate.h, _reproject.h, _upsample.h, _sample.h), reference Lanczos2 (type 0).
// The common 2 sin(πf)/π² cancels across four taps. The second sine has two magnitudes.
fn HistoryWeights(f: f32) -> vec4f {
  let phase = sin(vec2f(f, 1.0 - f) * (0.5 * PI));
  let d = vec4f(1.0 + f, f, 1.0 - f, 2.0 - f);
  let w = vec4f(-phase.y, phase.x, phase.y, -phase.x) / max(d * d, vec4f(1e-20));
  if (f == 0.0) { return vec4f(0.0, 1.0, 0.0, 0.0); }
  return w / dot(w, vec4f(1.0));
}
// FSR1's Lanczos approximation (UPSAMPLE_USE_LANCZOS_TYPE 2): input x^2 <= 4
fn Lanczos2ApproxSqNoClamp(x2: f32) -> f32 {
  let a = (2.0 / 5.0) * x2 - 1.0; let b = (1.0 / 4.0) * x2 - 1.0;
  return ((25.0 / 16.0) * a * a - (25.0 / 16.0 - 1.0)) * (b * b);
}
fn Lanczos2ApproxSq(x2: f32) -> f32 { return Lanczos2ApproxSqNoClamp(min(x2, 4.0)); }
// Tone map before filtering, then dering against the central 2x2.
// Clamp each row and column once, also at the screen border.
fn HistoryTap(p: vec2i, k: f32) -> vec4f { let h = LoadHistory(p); return vec4f(Tonemap(h.rgb * k), h.w); }
struct HistoryRow { color: vec4f, lo: vec4f, hi: vec4f }
fn historyRow(x: vec4i, y: i32, w: vec4f, k: f32) -> HistoryRow {
  let a = HistoryTap(vec2i(x.x, y), k);
  let b = HistoryTap(vec2i(x.y, y), k);
  let c = HistoryTap(vec2i(x.z, y), k);
  let d = HistoryTap(vec2i(x.w, y), k);
  return HistoryRow(w.x * a + w.y * b + w.z * c + w.w * d, min(b, c), max(b, c));
}
fn HistorySample(uv: vec2f, size: vec2i, k: f32) -> vec4f {
  let p = uv * vec2f(size) - 0.5;
  let f = fract(p);
  let i = vec2i(clamp(p, vec2f(0.0), vec2f(size - 1)));
  let wx = HistoryWeights(f.x); let wy = HistoryWeights(f.y);
  const offsets = vec4i(-1, 0, 1, 2);
  let x = clamp(offsets + i.x, vec4i(1), vec4i(size.x - 2));
  let y = clamp(offsets + i.y, vec4i(1), vec4i(size.y - 2));
  // Retire the outer rows separately to bound live registers. Aligned
  // rows need only the central pair for the deringing bounds.
  var value = vec4f(0.0);
  if (f.y != 0.0) { value = wy.x * historyRow(x, y.x, wx, k).color; }
  let b = historyRow(x, y.y, wx, k);
  let c = historyRow(x, y.z, wx, k);
  value += wy.y * b.color;
  value += wy.z * c.color;
  if (f.y != 0.0) { value += wy.w * historyRow(x, y.w, wx, k).color; }
  return clamp(value, min(b.lo, c.lo), max(b.hi, c.hi));
}
struct Params {
  iPxHrPos: vec2i, fHrUv: vec2f, fLrUvJittered: vec2f, fMotionVector: vec2f, fReprojectedHrUv: vec2f,
  f4KVelocity: f32, fDisocclusion: f32, fReactiveMask: f32, fShadingChange: f32, fAccumulation: f32,
  fLumaInstabilityFactor: f32, fFarthestDepthInMeters: f32, bIsNewSample: bool,
}
struct Data {
  clippingBox: RectificationBox, fUpsampledColor: vec3f, fUpsampledWeight: f32, fHistoryColor: vec3f, fHistoryWeight: f32,
  fLock: f32, fLockContributionThisFrame: f32, fNewLock: f32,
  // the light above the knee (the addition): this frame's estimate with the upsampling weights, and the brightest sample
  fExcess: vec3f, fExcessMax: vec3f, fAlpha: f32,
}
// The knee of the resolve, in exposed units (white = 1): the tone-mapped blend holds light up to it, the rest goes
// around (see the header)
const KNEE = 199.0;
fn baseOf(c: vec3f) -> vec3f { return c * min(1.0, KNEE / max(max(c.r, max(c.g, c.b)), 1e-9)); }
fn UpdateLockStatus(p: Params, d: ptr<function, Data>) {
  let fLifetimeDecreaseFactor = max(sat(p.fShadingChange), max(p.fReactiveMask, max(p.fDisocclusion, sat(p.f4KVelocity / 30.0) * 0.5)));
  (*d).fLock = max(0.0, (*d).fLock - fLifetimeDecreaseFactor * fLockMax);
  (*d).fLockContributionThisFrame = sat(sat((*d).fLock - fLockThreshold) * (fLockMax - fLockThreshold));
  let fNewLockIntensity = (*d).fNewLock * (1.0 - max(max(p.fShadingChange, p.fReactiveMask), p.fDisocclusion));
  (*d).fLock = max(0.0, min((*d).fLock + fNewLockIntensity, fLockMax));
  let fLifetimeDecrease = (0.1 / fsr.jitterSequenceLength) * (1.0 - fLifetimeDecreaseFactor);
  (*d).fLock = max(0.0, (*d).fLock - fLifetimeDecrease);
  // kill a lock that next frame's motion would carry off the screen
  (*d).fLock *= f32(IsUvInside(p.fHrUv - p.fMotionVector));
}
fn ComputeUpsampledColorAndWeight(p: Params, d: ptr<function, Data>) {
  // a sliced 2-lobe Lanczos over this frame's 3x3 (the other slices accumulate over the jitter sequence)
${native ? `  let iSrcInputPos = p.iPxHrPos;
  let offset = -Jitter();` : `  let fSrcOutputPos = (vec2f(p.iPxHrPos) + 0.5) * DownscaleFactor();
  let iSrcInputPos = vec2i(floor(fSrcOutputPos));
  let offset = (vec2f(iSrcInputPos) + 0.5 - Jitter()) - fSrcOutputPos;`}
  // Orient the neighbourhood in AMD's tap order and clamp each axis once.
  let lr = RenderSize();
  let stride = select(vec2i(1), vec2i(-1), offset > vec2f(0.0));
  let xs = vec3i(-1, 0, 1) * stride.x;
  let ys = vec3i(-1, 0, 1) * stride.y;
  let qx = iSrcInputPos.x + xs; let qy = iSrcInputPos.y + ys;
  let tx = clamp(qx, vec3i(0), vec3i(lr.x - 1));
  let ty = clamp(qy, vec3i(0), vec3i(lr.y - 1));
  let insideX = tx == qx; let insideY = ty == qy;
  let bInterior = all(insideX) && all(insideY);
  let bIsInitialSample = p.fAccumulation == 0.0;
  let E = Exposure();
${native ? '' : `  let fKernelBiasMax = min(1.99, 1.0 / DownscaleFactor().x);
  let fKernelBiasMin = max(1.0, (1.0 + fKernelBiasMax) * 0.3);
  let fKernelBiasWeight = min(1.0 - p.fDisocclusion * 0.5, min(1.0 - p.fShadingChange, sat((*d).fHistoryWeight * 5.0)));
  let fKernelBias = mix(fKernelBiasMin, fKernelBiasMax, fKernelBiasWeight);
  // Factor the Gaussian weights and the squared radius by axis.
  let dx = offset.x + vec3f(xs); let dy = offset.y + vec3f(ys);
  let ox = dx * fKernelBias; let oy = dy * fKernelBias;
  let wx = ox * ox; let wy = oy * oy;
  let ex = exp(-2.3 * (dx * dx)); let ey = exp(-2.3 * (dy * dy));`}
  var up = vec3f(0.0); var upW = 0.0; var upX = vec3f(0.0);
  var bc = vec3f(0.0); var bv = vec3f(0.0); var bw = 0.0; var bmin = vec3f(0.0); var bmax = vec3f(0.0);
  var xBox = vec3f(0.0); var xMax = vec3f(0.0);
${TAPS.map((k) => `  let c${k} = max(vec3f(0.0), LoadInputColor(vec2i(tx[${k[1]}], ty[${k[0]}]))) * E;`).join(String.fromCharCode(10))}
${native ? `  // Native jitter maps every input to its own lock. The ridge test is
  // invariant to the two axis flips, so reuse these nine full-precision
  // samples and skip four more gathers from the half-float luma texture.
  let luma = N3(${TAPS.map(k => 'luma(c' + k + ')').join(', ')});
  (*d).fNewLock = thinFeature(luma, 1.0);` : `  // Only the nearest output pixel owns a feature. At scales up to 1
  // its input centre is within half a source pixel of the jittered
  // position. Check the forward map to reject all the other pixels.
  let owner = clamp(vec2i(floor(fSrcOutputPos + Jitter())), vec2i(0), lr - 1);
  let lock = bitcast<f32>(r_depth_or_lock[owner.y * lr.x + owner.x]);
  (*d).fNewLock = select(0.0, lock, all(ComputeHrPosFromLrPos(owner) == p.iPxHrPos));`}
  UpdateLockStatus(p, d);
  let cMax = ${TAPS.map((k) => `max3(c${k}.r, c${k}.g, c${k}.b)`).reduce((m, x) => `max(${m}, ${x})`)};
  if (bIsInitialSample || !bInterior || cMax > KNEE) {
${upsampleTaps(true, native)}
  } else {
    // (the common case, where the steps above change nothing: a pixel with history, all its taps on the screen and
    // none above the knee; the same arithmetic without them)
${upsampleTaps(false, native)}
  }
  var box = RectificationBox(bc, bv, bmin, bmax, bw);
  (*d).fUpsampledColor += up; (*d).fUpsampledWeight += upW; (*d).fExcess += upX;
  let xBoxW = bw;
  RectificationBoxComputeVarianceBoxData(&box);
  (*d).clippingBox = box;
  (*d).fExcessMax = xMax;
  (*d).fUpsampledWeight *= f32((*d).fUpsampledWeight > FSR3UPSCALER_EPSILON);
  if ((*d).fUpsampledWeight > FSR3UPSCALER_EPSILON) {
    // normalise for deringing (the colours are compared)
    (*d).fUpsampledColor = clamp((*d).fUpsampledColor / (*d).fUpsampledWeight, box.aabbMin, box.aabbMax);
    (*d).fExcess /= (*d).fUpsampledWeight;
    (*d).fUpsampledWeight *= fAverageLanczosWeightPerFrame;
  }
  if (bIsInitialSample) {
    (*d).fUpsampledColor = box.boxCenter;
    (*d).fUpsampledWeight = 1.0;
    (*d).fHistoryWeight = 0.0;
    (*d).fExcess = xBox / max(xBoxW, 1e-9);
  }
}
fn RectifyHistory(p: Params, d: ptr<function, Data>) {
  let f4kVelocityFactor = sat(p.f4KVelocity / 20.0);
  let fDistanceFactor = sat(0.75 - p.fFarthestDepthInMeters / 20.0);
  let fAccumulationFactor = 1.0 - p.fAccumulation;
  let fReactiveFactor = pow(p.fReactiveMask, 1.0 / 2.0);
  let fShadingChangeFactor = p.fShadingChange;
  let fBoxScaleT = max(f4kVelocityFactor, max(fDistanceFactor, max(fAccumulationFactor, max(fReactiveFactor, fShadingChangeFactor))));
  let fBoxScale = mix(3.0, 1.0, fBoxScaleT);
  let fScaledBoxVec = (*d).clippingBox.boxVec * vec3f(1.7, 1.0, 1.0) * fBoxScale;
  let fClampedScaledBoxVec = max(fScaledBoxVec, vec3f(1.193e-7));
  let fTransformedHistoryColor = ((*d).fHistoryColor - (*d).clippingBox.boxCenter) / fClampedScaledBoxVec;
  if (length(fTransformedHistoryColor) > 1.0) {
    let fFinalClampedHistoryColor = normalize(fTransformedHistoryColor) * fScaledBoxVec + (*d).clippingBox.boxCenter;
    let fHistoryContribution = max(p.fLumaInstabilityFactor, (*d).fLockContributionThisFrame) * p.fAccumulation * (1.0 - p.fDisocclusion) * (1.0 - p.fReactiveMask) * (1.0 - p.fShadingChange);
    (*d).fHistoryColor = mix(fFinalClampedHistoryColor, (*d).fHistoryColor, sat(fHistoryContribution));
  }
}
fn Accumulate(d: ptr<function, Data>) {
  // avoid invalid values when the accumulation and the upsampled weight are 0
  (*d).fHistoryWeight *= f32((*d).fHistoryWeight > FSR3UPSCALER_FP16_MIN);
  (*d).fHistoryWeight = max(FSR3UPSCALER_EPSILON, (*d).fHistoryWeight + (*d).fUpsampledWeight);
  let fAlpha = sat((*d).fUpsampledWeight / (*d).fHistoryWeight);
  (*d).fHistoryColor = InverseTonemap(YCoCgToRGB(mix((*d).fHistoryColor, (*d).fUpsampledColor, fAlpha)));
  (*d).fAlpha = fAlpha;
}
// Bilinear motion avoids steps on the road at low render scales. Keep only neighbours within 10% of the nearest
// depth. At 1:1 this reduces to AMD's single GetMotionVector load.
fn GetMotionVector(fHrUv: vec2f) -> vec2f {
  let rs = RenderSize();
  let bi = GetBilinearSamplingData(fHrUv, rs);
  let p0 = ClampLoad(bi.base, BILINEAR_OFFSETS[0], rs); let p1 = ClampLoad(bi.base, BILINEAR_OFFSETS[1], rs);
  let p2 = ClampLoad(bi.base, BILINEAR_OFFSETS[2], rs); let p3 = ClampLoad(bi.base, BILINEAR_OFFSETS[3], rs);
  let d = vec4f(LoadDilatedDepth(p0), LoadDilatedDepth(p1), LoadDilatedDepth(p2), LoadDilatedDepth(p3));
  // (inverted depth: the nearest is the largest; within 10% of its view depth is d >= dNearest / 1.1)
  let dn = max(max(d.x, d.y), max(d.z, d.w));
  let w = bi.w * vec4f(d >= vec4f(dn / 1.1));
  let mv = LoadDilatedMotionVector(p0) * w.x + LoadDilatedMotionVector(p1) * w.y + LoadDilatedMotionVector(p2) * w.z + LoadDilatedMotionVector(p3) * w.w;
  let ws = w.x + w.y + w.z + w.w;
  return select(LoadDilatedMotionVector(vec2i(fHrUv * vec2f(rs))), mv / ws, ws > 1e-6);
}
struct AccOut { @location(0) history: vec4f, @location(1) excess: vec4f, @location(2) vel: vec4f${native ? ', @location(3) lumaHist: vec4f' : ''} }
@fragment fn fs_accumulate(in: FsOut) -> AccOut {
  var p: Params; var d: Data;
  // InitPassData
  p.iPxHrPos = vec2i(in.pos.xy);
  p.fHrUv = (vec2f(p.iPxHrPos) + 0.5) / fsr.upscaleSize;
  p.fLrUvJittered = p.fHrUv + JitterUv();
  p.fMotionVector = ${native ? 'LoadDilatedMotionVector(p.iPxHrPos)' : 'GetMotionVector(p.fHrUv)'};
  p.f4KVelocity = Get4KVelocity(p.fMotionVector);
  p.fReprojectedHrUv = p.fHrUv + p.fMotionVector;
  p.fFarthestDepthInMeters = SampleFarthestDepthMip1(p.fLrUvJittered);
  p.bIsNewSample = !IsUvInside(p.fReprojectedHrUv) || fsr.frameIndex == 0.0;
  let m = SampleDilatedReactiveMasks(p.fLrUvJittered);
  p.fReactiveMask = sat(m[REACTIVE]); p.fDisocclusion = sat(m[DISOCCLUSION]);
  p.fShadingChange = sat(m[SHADING_CHANGE]); p.fAccumulation = sat(m[ACCUMULATION]);
  p.fAccumulation *= f32(round(p.fAccumulation * 100.0) > 1.0);
  let E = Exposure();
${native ? `  // (the luma instability in this pass: m is the jittered mask sample its own pass takes at 1:1; its factor is
  // rounded to the r16float the scaled path stores)
  let li = LumaInstability(p.fLrUvJittered, p.fHrUv + PreviousJitterUv() + p.fMotionVector, p.fMotionVector, m, E);
  p.fLumaInstabilityFactor = roundToF16(li.instability.x);` : `  p.fLumaInstabilityFactor = SampleLumaInstability(p.fHrUv);`}
  var xHist = vec3f(0.0);
  if (!p.bIsNewSample) {
    // ReprojectHistoryColor
    let h = HistorySample(p.fReprojectedHrUv, UpscaleSize(), view.preExp.z * E);
    d.fHistoryColor = RGBToYCoCg(h.rgb);
    d.fLock = h.w;
    xHist = textureSampleLevel(r_excess_history, s_LinearClamp, p.fReprojectedHrUv, 0.0).rgb * view.preExp.z * E;
  }
  // ComputeBaseAccumulationWeight
  d.fHistoryWeight = min(p.fAccumulation, mix(p.fAccumulation, 0.15, sat(max(0.0, p.f4KVelocity) / 0.5)));
  d.fHistoryWeight *= mix(1.0, 0.15, max(p.fReactiveMask, p.fShadingChange * 0.7));
  ComputeUpsampledColorAndWeight(p, &d);
  RectifyHistory(p, &d);
  Accumulate(&d);
  let color = max(d.fHistoryColor / E, vec3f(0.0));
  // Use the resolve weight for the linear excess above the knee. This keeps bright lamps from leaving trails.
  let xh = min(xHist, max(2.0 * d.fExcessMax, 0.75 * (1.0 - p.fDisocclusion) * (1.0 - sat(p.f4KVelocity / 20.0)) * xHist));
  let xo = max(mix(xh, d.fExcess, d.fAlpha), vec3f(0.0)) / E;
  var o: AccOut;
  o.history = vec4f(hdr3(color), d.fLock);
  o.excess = vec4f(hdr3(xo), 1.0);
  // Export undilated velocity from the same surface as MB_GATHER's depth. Dilated velocity at a car silhouette
  // pairs the moving road with the car's speed, leaving a sharp band.
  o.vel = vec4f(-${native ? 'LoadInputMotionVector(p.iPxHrPos)' : 'LoadInputMotionVector(min(vec2i(vec2f(p.iPxHrPos) * fsr.renderSize / fsr.upscaleSize), RenderSize() - 1))'}, 0.0, 0.0);
${native ? '  o.lumaHist = li.history;' : ''}
  return o;
}

// Pass 8 RCAS (ffx_fsr3upscaler_rcas.h, ffx_fsr1.h FsrRcasF, FSR_RCAS_DENOISE). Bound the four-neighbour
// negative lobe by channel range, ease off on noise, then restore light above the knee.
const FSR_RCAS_LIMIT = 0.25 - (1.0 / 16.0);
fn ffxApproximateReciprocalMedium(v: f32) -> f32 { let b = bitcast<f32>(0x7ef19fffu - bitcast<u32>(v)); return b * (-b * v + 2.0); }
fn FsrRcasLoadF(p: vec2i, fE: f32) -> vec3f {
  // (clamped at the frame's edge; a D3D load there reads zero; tonemapped into [0, 1) so RCAS limiters hold in HDR)
  return Tonemap(textureLoad(r_rcas_input, clamp(p, vec2i(0), UpscaleSize() - 1), 0).rgb * fE);
}
fn min3(a: f32, b: f32, c: f32) -> f32 { return min(a, min(b, c)); }
fn max3(a: f32, b: f32, c: f32) -> f32 { return max(a, max(b, c)); }
@fragment fn fs_rcas(in: FsOut) -> @location(0) vec4f {
  let sp = vec2i(in.pos.xy);
  let fE = Exposure();
  let b = FsrRcasLoadF(sp + vec2i(0, -1), fE); let dd = FsrRcasLoadF(sp + vec2i(-1, 0), fE);
  let e = FsrRcasLoadF(sp, fE); let f = FsrRcasLoadF(sp + vec2i(1, 0), fE); let h = FsrRcasLoadF(sp + vec2i(0, 1), fE);
  // luma times 2
  let bL = b.b * 0.5 + (b.r * 0.5 + b.g); let dL = dd.b * 0.5 + (dd.r * 0.5 + dd.g); let eL = e.b * 0.5 + (e.r * 0.5 + e.g);
  let fL = f.b * 0.5 + (f.r * 0.5 + f.g); let hL = h.b * 0.5 + (h.r * 0.5 + h.g);
  // noise detection (a flat ring and centre: 0 / 0, which a D3D saturate takes to 0)
  var nz = 0.25 * bL + 0.25 * dL + 0.25 * fL + 0.25 * hL - eL;
  let rng = max3(max3(bL, dL, eL), fL, hL) - min3(min3(bL, dL, eL), fL, hL);
  nz = select(0.0, sat(abs(nz) * ffxApproximateReciprocalMedium(rng)), rng > 0.0);
  nz = -0.5 * nz + 1.0;
  // min and max of the ring
  let mn4 = min(min(min(b, dd), f), h);
  let mx4 = max(max(max(b, dd), f), h);
  let peakC = vec2f(1.0, -1.0 * 4.0);
  // limiters (high precision reciprocals); a black ring has no limit to keep, and its output is black whatever
  let lmin = min(min3(bL, dL, fL), hL);
  let lowerLimiterMultiplier = select(f32(eL > 0.0), sat(eL / lmin), lmin > 0.0);
  let hitMin = mn4 / max(4.0 * mx4, vec3f(1e-30)) * lowerLimiterMultiplier;
  let hitMax = (peakC.x - mx4) / min(4.0 * mn4 + peakC.y, vec3f(-1e-6));
  let lobeRGB = max(-hitMin, hitMax);
  var lobe = max(-FSR_RCAS_LIMIT, min(max3(lobeRGB.r, lobeRGB.g, lobeRGB.b), 0.0)) * fsr.rcasSharpness;
  lobe *= nz;
  // resolve, with the medium-precision reciprocal (no visible tonality changes)
  let rcpL = ffxApproximateReciprocalMedium(4.0 * lobe + 1.0);
  let c = (lobe * b + lobe * dd + lobe * h + lobe * f + e) * rcpL;
  let x = textureLoad(r_rcas_excess, sp, 0).rgb;
  return vec4f(hdr3(InverseTonemap(max(c, vec3f(0.0))) / fE + x), 1.0);
}
`;

// ---- host side (ffx_fsr3upscaler.cpp): resources, constants and the dispatch sequence --------------------------------
const MV_FORMAT = 'rg16float';

// ffxFsr3UpscalerGetJitterPhaseCount: 8 x (display / render)^2
function jitterPhaseCount(renderWidth, displayWidth) { return Math.max(1, Math.floor(8 * (displayWidth / renderWidth) ** 2)); }

// At 1:1 both kernel biases above are exactly 1. The same 3x3 footprint
// applies to every pixel, independent of its history. Use the actual view
// jitter, since a history reset needn't reset the renderer's frame number.
function nativeKernel(u, jx, jy) {
  for (let i = 0; i < 9; i++) {
    const x = (i % 3 - 1) * (jx < 0 ? -1 : 1) - jx;
    const y = (Math.floor(i / 3) - 1) * (jy < 0 ? -1 : 1) - jy;
    const r2 = x * x + y * y, t = Math.min(4, r2);
    const a = 0.4 * t - 1, b = 0.25 * t - 1;
    u[12 + i * 2] = (25 / 16 * a * a - 9 / 16) * b * b;
    u[13 + i * 2] = Math.exp(-2.3 * r2);
  }
}

class Fsr3 {
  async init() {
    const code = fsrShader(false), nativeCode = fsrShader(true);
    this.excessFormat = gpu.features.has('rg11b10ufloat-renderable') ? 'rg11b10ufloat' : 'rgba16float';
    const fp = (label, entry, targets) => fullscreenPipeline(label, code, targets.map((format) => ({ format })), entry);
    const module = shader('fsr3', FULLSCREEN_VS + '\n' + code);
    [this.pPrepare, this.pScPyr, this.pShading, this.pReact, this.pInstab, this.pUpscale, this.pRcas, this.pNative] = await Promise.all([
      fp('fsr3-prepare-inputs', 'fs_prepare_inputs', [MV_FORMAT, 'r32float', 'r16float']),
      computePipeline({ label: 'fsr3-shading-change-pyramid', layout: 'auto', compute: { module, entryPoint: 'cs_shading_change_pyramid' } }),
      fp('fsr3-shading-change', 'fs_shading_change', ['r8unorm', 'r16float']),
      fp('fsr3-prepare-reactivity', 'fs_prepare_reactivity', ['rgba8unorm', 'r8unorm']),
      fp('fsr3-luma-instability', 'fs_luma_instability', ['rgba16float', 'r16float']),
      fp('fsr3-accumulate', 'fs_accumulate', ['rgba16float', this.excessFormat, MV_FORMAT]),
      fp('fsr3-rcas', 'fs_rcas', ['rgba16float']),
      fullscreenPipeline('fsr3-native', nativeCode, ['rgba16float', this.excessFormat, MV_FORMAT, 'rgba16float'].map(format => ({ format })), 'fs_accumulate'),
    ]);
    this.u = new Float32Array(32);
    this.ubo = uniformBuffer('fsr3-u', this.u.byteLength);
    this.frameIndex = 0;
    this.sharpness = 0.35;          // FfxFsr3UpscalerDispatchDescription.sharpness, 0..1 (crisp without amplifying subtle GI/SSR grain)
    this.textures = [];
  }

  // Each half of the pair can have its own render size. The next
  // frame still needs the last one at its original sample positions.
  _signals(i) {
    const make = (name, format) => texture('fsr3-' + name + i, format, this.rw, this.rh);
    const maps = [make('luma', 'r16float'), make('accumulation', 'r8unorm'), make('luma-history', 'rgba16float')];
    const [luma, accum, history] = maps.map(t => t.createView());
    this.textures.push(...maps);
    return { i, width: this.rw, height: this.rh, maps, luma, accum, history };
  }

  // rw, rh give the render size, dw, dh the display size. Write the resolved frame and its undilated motion.
  resize(rw, rh, dw, dh, io) {
    const d = gpu.device;
    const keep = this.dw === dw && this.dh === dh && this.outputTextures;
    if (!keep) { this.frameIndex = 0; this.last = null; }
    const held = this.last?.maps || [];
    for (const t of this.textures) if ((!keep || !keep.includes(t)) && !held.includes(t)) t.destroy();
    this.textures = [...held];
    const mk = (label, format, w, h, opts) => { const t = texture(label, format, w, h, opts); this.textures.push(t); return t; };
    const view = (t) => t.createView();
    this.rw = rw; this.rh = rh; this.dw = dw; this.dh = dh;
    const hw = Math.max(1, Math.floor(rw / 2)), hh = Math.max(1, Math.floor(rh / 2));
    const dmv = view(mk('fsr3-dilated-mv', MV_FORMAT, rw, rh));
    const ddepth = view(mk('fsr3-dilated-depth', 'r32float', rw, rh));
    this.signals = [0, 1].map(i => i === this.last?.i ? this.last : this._signals(i));
    const farMip1 = view(mk('fsr3-farthest-depth-mip1', 'r16float', hw, hh));
    const spd = mk('fsr3-spd-mips', 'rgba16float', hw, hh, { mips: 3, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING });
    const spdView = spd.createView();
    const spdMip = [0, 1, 2].map((m) => spd.createView({ baseMipLevel: m, mipLevelCount: 1 }));
    const shading = view(mk('fsr3-shading-change', 'r8unorm', hw, hh));
    // The last consumer of the normal buffer finished before post.
    // Its four bytes per pixel now hold the dilated masks.
    const rmasks = io.normals || view(mk('fsr3-dilated-reactive-masks', 'rgba8unorm', rw, rh));
    // Native accumulation consumes both signals in registers.
    const native = rw === dw && rh === dh;
    const instab = native ? null : view(mk('fsr3-luma-instability', 'r16float', rw, rh));
    let hist, excess;
    if (keep) {
      ({ hist, excess } = this.v);
      this.textures.push(...keep);
    } else {
      const start = this.textures.length;
      hist = [0, 1].map((i) => view(mk('fsr3-internal-upscaled' + i, 'rgba16float', dw, dh)));
      excess = [0, 1].map((i) => view(mk('fsr3-excess' + i, this.excessFormat, dw, dh)));
      this.outputTextures = this.textures.slice(start);
    }
    this.recon = d.createBuffer({ label: 'fsr3-reconstructed-prev-depth', size: Math.max(16, rw * rh * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.textures.push(this.recon);
    this.v = { dmv, ddepth, farMip1, spdView, spdMip, shading, rmasks, instab, hist, excess };
    this.io = io;
    this.pAccum = native ? this.pNative : this.pUpscale;
    this.groups = this.last ? [] : [0, 1].map(i => this._bind(i));
  }

  destroy() {
    for (const t of this.textures) t.destroy();
    this.textures = [];
    this.outputTextures = this.last = this.signals = null;
    this.recon = null;
    this.v = null; this.groups = null; this.io = null;
    this.rw = 0; this.rh = 0; this.dw = 0; this.dh = 0;
  }

  _bind(i) {
    const v = this.v, io = this.io, prev = this.signals[1 - i];
    const res = [io.viewUbo, this.ubo, io.expoBuf, sampler('linear'), io.color, io.velocity, io.depth, io.masks, null, this.recon,
      v.dmv, v.ddepth, null, this.signals[i].luma, prev.luma, v.farMip1, v.spdView, ...v.spdMip,
      v.shading, prev.accum, v.rmasks, prev.history, v.instab, this.recon, v.hist[1 - i], v.excess[1 - i],
      v.hist[i], v.excess[i], this.recon, sampler('nearest')];
    const g = (p, entry) => entryBindGroup(p, res, entry);
    return {
      prepare: g(this.pPrepare, 'fs_prepare_inputs'),
      scPyr: g(this.pScPyr, 'cs_shading_change_pyramid'), shading: g(this.pShading, 'fs_shading_change'),
      react: g(this.pReact, 'fs_prepare_reactivity'), instab: v.instab && g(this.pInstab, 'fs_luma_instability'),
      accum: g(this.pAccum, 'fs_accumulate'), rcas: g(this.pRcas, 'fs_rcas'),
    };
  }

  // Per-frame constants (fsr3upscalerDispatch). near: the camera's near plane (inverted infinite depth: view depth =
  // near / d); phases: the jitter sequence length in use; reset: a cut (frame index 0, no history).
  update(near, phases, reset, jx, jy) {
    if (reset) this.frameIndex = 0;
    const u = this.u;
    u[0] = this.rw; u[1] = this.rh; u[2] = this.dw; u[3] = this.dh;
    // setupDeviceDepthToViewSpaceDepthParams, inverted + infinite: d = -1, c = 0 + FLT_EPSILON, e = near
    u[4] = -1.1920929e-7; u[5] = near;
    u[6] = this.last?.width || this.rw; u[7] = this.last?.height || this.rh;
    u[8] = this.frameIndex; u[9] = phases;
    // FsrRcasCon: sharpness 0..1 is remapped to stops of reduction (-2 s + 2), then to a linear scale
    u[10] = 2 ** -(-2 * this.sharpness + 2);
    if (this.pAccum === this.pNative) nativeKernel(u, jx * 0.5 * this.rw, -jy * 0.5 * this.rh);
    gpu.device.queue.writeBuffer(this.ubo, 0, u);
    this.frameIndex++;
  }

  // Encodes the upscaler; i: the frame parity (which of the ping-ponged targets is this frame's).
  run(enc, i) {
    const dst = this.signals[i];
    if (dst.width !== this.rw || dst.height !== this.rh) {
      // Last frame consumed the old grid. Replace it only when it
      // becomes the write target, without allocating a third set.
      for (const t of dst.maps) t.destroy();
      this.textures = this.textures.filter(t => !dst.maps.includes(t));
      this.signals[i] = this._signals(i);
      this.groups.length = 0;
    }
    const G = this.groups[i] ??= this._bind(i);
    const v = this.v, io = this.io;
    this.last = this.signals[i];
    const { luma, accum, history } = this.last;
    const reuse = this.u[8] > 0;
    if (reuse) enc.clearBuffer(this.recon);
    drawFullscreen(enc, this.pPrepare, [v.dmv, v.ddepth, luma], [G.prepare], 'fsr3-prepare-inputs', [0, 0, 0, 0]);
    if (reuse) {
      const c = enc.beginComputePass({ label: 'fsr3-shading-change-pyramid' });
      c.setPipeline(this.pScPyr); c.setBindGroup(0, G.scPyr);
      c.dispatchWorkgroups(Math.ceil(Math.floor(this.rw / 2) / 16), Math.ceil(Math.floor(this.rh / 2) / 16));
      c.end();
      drawFullscreen(enc, this.pShading, [v.shading, v.farMip1], [G.shading], 'fsr3-shading-change', [0, 0, 0, 0]);
    }
    drawFullscreen(enc, this.pReact, [v.rmasks, accum], [G.react], 'fsr3-prepare-reactivity', [0, 0, 0, 0]);
    if (this.pAccum === this.pNative) {
      // native 1:1: the accumulate pass writes the luma history itself (fused fs_luma_instability)
      drawFullscreen(enc, this.pAccum, [v.hist[i], v.excess[i], io.vel, history], [G.accum], 'fsr3-accumulate', [0, 0, 0, 0]);
    } else {
      drawFullscreen(enc, this.pInstab, [history, v.instab], [G.instab], 'fsr3-luma-instability', [0, 0, 0, 0]);
      drawFullscreen(enc, this.pAccum, [v.hist[i], v.excess[i], io.vel], [G.accum], 'fsr3-accumulate', [0, 0, 0, 0]);
    }
    drawFullscreen(enc, this.pRcas, [io.out], [G.rcas], 'fsr3-rcas', [0, 0, 0, 1]);
  }
}

export { Fsr3, jitterPhaseCount };
