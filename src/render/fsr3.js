// AMD FidelityFX Super Resolution 3.1 (the analytic upscaler, FSR 3.1.6), ported to WGSL, run in Native AA mode
// (render size = display size) or as a temporal upscaler when the render scale drops below 1.
//
// Ported from the shader source of the AMD FidelityFX SDK 2.4.0 (GPUOpen-LibrariesAndSDKs/FidelityFX-SDK, tag v2.4.0,
// commit 7539ae8b6568ad29ed78a753404351daf3b5cca7; Kits/FidelityFX/upscalers/fsr3/include/gpu/fsr3upscaler/*.h,
// .../gpu/spd/ffx_spd.h, .../gpu/fsr1/ffx_fsr1.h and api/internal/gpu/ffx_core*.h; FFX_FSR3UPSCALER_VERSION 3.1.6),
// under the licence below. The pass order, constants and arithmetic are AMD's; what differs is said where it differs.
//
// This file is part of the FidelityFX SDK.
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files(the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and /or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions :
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//
// How the engine feeds it (the "callbacks" of ffx_fsr3upscaler_callbacks_hlsl.h):
// - colour: the lit frame at render resolution, pre-exposed (common.js hdr3), with the HDR flag on (the resolve
//   tone-maps with Tonemap() = rgb / (1 + max(rgb)) around its blends). Exposure() is the metered exposure over the
//   pre-exposure, the image as it will be shown; DeltaPreExposure() the change of pre-exposure since last frame.
// - depth: reverse-Z with an infinite far plane (the inverted + infinite depth flags): view depth = near / d.
// - motion: the engine's velocity holds uv now minus uv then; FSR's motion vector points from now to then, in uv
//   units at render resolution (the low-resolution motion vector option), so it is the velocity negated. The sky has
//   no velocity in the G-buffer: its vector is the camera's rotation, from the view direction at infinity.
// - jitter: Halton(2, 3), phase count 8 x (display / render)^2 (ffxFsr3UpscalerGetJitterPhaseCount), in pixels;
//   the image is shifted by +jitter, as FSR expects.
// - reactive mask (r) and transparency & composition mask (g): written by the forward transparents (particles,
//   rain, lamp lenses) into an rg8unorm target with max blending; the composition mask also takes the reflections of
//   moving things on the wet road (ssr.js alpha >= 2), which the motion vectors of the road cannot explain.
//
// One addition: light far above white (more than 199 times it, exposed) goes around the resolve as a linear running
// mean, as the legacy TAA's does (post.js TAA_KNEE): the tone-mapped blend and the rectification box would take the
// energy of a floodlight head or the sun's disc smaller than a pixel down with every jitter step that misses it, and
// that energy is what the bloom and the lens ghosts spread.
import { gpu, texture, sampler, shader, computePipeline, fullscreenPipeline, entryBindGroup, drawFullscreen, uniformBuffer, FULLSCREEN_VS } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_VIEW_RAY, WGSL_EXPO_STATE, WGSL_SHOWN_EXPO, halton } from './common.js';

// The upsampling taps of the accumulate pass (ComputeUpsampledColorAndWeight), unrolled in AMD's order (row, column of
// the flipped 3x3), each weighed as it is read. full: AMD's arithmetic, with the first sample's tone map, the factor for
// taps off the screen, and the light above the knee set aside; otherwise without those three steps, for the pixels
// where they change nothing.
// FindDepthExtents' offsets in AMD's order (the first nearest wins a tie), with their N3 fields
const DEPTH_TAPS = [['zz', 0, 0], ['pz', 1, 0], ['zp', 0, 1], ['zm', 0, -1], ['mz', -1, 0], ['mp', -1, 1], ['pp', 1, 1], ['mm', -1, -1], ['pm', 1, -1]];
const TAPS = ['00', '01', '02', '10', '11', '12', '20', '21', '22'];
function upsampleTaps(full, native) {
  return TAPS.map((k, i) => {
    const pair = `fsr.kernel[${i >> 1}].${i & 1 ? 'zw' : 'xy'}`;
    const weight = native ? pair + '.x' : 'Lanczos2ApproxSq(dot(ob, ob))';
    const box = native ? pair + '.y' : `ex${k[1]} * ey${k[0]}`;
    const sampleOffset = native ? '' : `
      let fSrcSampleOffset = fBaseSampleOffset + vec2f(s${k} - iSrcInputPos);
      let ob = fSrcSampleOffset * fKernelBias;`;
    return `    {` + sampleOffset + (full ? `
      let fOnScreenFactor = f32(IsOnScreen(s${k}, lr));
      let base = baseOf(c${k});
      let excess = c${k} - base;
      // HDR input: the first sample of a pixel is upsampled tone-mapped
      let fSample = RGBToYCoCg(select(base, Tonemap(base), bIsInitialSample));
      let fSampleWeight = select(fOnScreenFactor * ${weight}, 0.0, bIsInitialSample);
      let fBoxSampleWeight = ${box} * fOnScreenFactor;
      upX += excess * fSampleWeight; xBox += excess * fBoxSampleWeight; xMax = max(xMax, excess * fOnScreenFactor);` : `
      let fSample = RGBToYCoCg(c${k});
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
${WGSL_VIEW}
${WGSL_COMMON}
struct FsrU {
  renderSize: vec2f, upscaleSize: vec2f,
  deviceToViewDepth: vec4f,
  frameIndex: f32, jitterSequenceLength: f32, rcasSharpness: f32, reactivenessScale: f32,
  shadingChangeScale: f32, accumulationAddedPerFrame: f32, minDisocclusionAccumulation: f32, velocityFactor: f32,
  kernel: array<vec4f, 5>, // Native AA only, interleaved Lanczos and rectification weights
}
${WGSL_EXPO_STATE}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> fsr: FsrU;
@group(0) @binding(2) var<storage, read> expo: ExpoState;
@group(0) @binding(3) var s_LinearClamp: sampler;
@group(0) @binding(4) var r_input_color: texture_2d<f32>;
@group(0) @binding(5) var r_input_velocity: texture_2d<f32>;
@group(0) @binding(6) var r_input_depth: texture_depth_2d;
@group(0) @binding(7) var r_input_masks: texture_2d<f32>;
@group(0) @binding(9) var<storage, read_write> rw_reconstructed_previous_nearest_depth: array<atomic<u32>>;
@group(0) @binding(10) var r_dilated_motion_vectors: texture_2d<f32>;
@group(0) @binding(11) var r_dilated_depth: texture_2d<f32>;
@group(0) @binding(12) var r_farthest_depth: texture_2d<f32>;
@group(0) @binding(13) var r_current_luma: texture_2d<f32>;
@group(0) @binding(14) var r_previous_luma: texture_2d<f32>;
@group(0) @binding(15) var r_farthest_depth_mip1: texture_2d<f32>;
@group(0) @binding(16) var r_spd_mips: texture_2d<f32>;
@group(0) @binding(17) var rw_spd_mip0: texture_storage_2d<rgba16float, write>;
@group(0) @binding(18) var rw_spd_mip1: texture_storage_2d<rgba16float, write>;
@group(0) @binding(19) var rw_spd_mip2: texture_storage_2d<rgba16float, write>;
@group(0) @binding(20) var r_shading_change: texture_2d<f32>;
@group(0) @binding(21) var r_accumulation: texture_2d<f32>;
@group(0) @binding(22) var r_dilated_reactive_masks: texture_2d<f32>;
@group(0) @binding(23) var r_luma_history: texture_2d<f32>;
@group(0) @binding(24) var r_luma_instability: texture_2d<f32>;
@group(0) @binding(25) var<storage, read_write> rw_new_locks: array<f32>;
@group(0) @binding(26) var r_internal_upscaled_color: texture_2d<f32>;
@group(0) @binding(27) var r_excess_history: texture_2d<f32>;
@group(0) @binding(28) var r_rcas_input: texture_2d<f32>;
@group(0) @binding(29) var r_rcas_excess: texture_2d<f32>;
// (the reconstructed depth again, read-only for the passes that only read it: an atomic load compiles to an
// interlocked read-modify-write in the D3D backend)
@group(0) @binding(30) var<storage, read> r_reconstructed_previous_nearest_depth: array<u32>;
// (a depth texture pairs with a non-filtering sampler)
@group(0) @binding(31) var s_PointClamp: sampler;
${WGSL_VIEW_RAY}

// ---- constant buffer getters (ffx_fsr3upscaler_callbacks_hlsl.h) ----------------------------------------------------
fn RenderSize() -> vec2i { return vec2i(fsr.renderSize); }
fn MaxRenderSize() -> vec2i { return vec2i(fsr.renderSize); }
fn PreviousFrameRenderSize() -> vec2i { return vec2i(fsr.renderSize); }    // (a resize resets the history)
fn UpscaleSize() -> vec2i { return vec2i(fsr.upscaleSize); }
fn PreviousFrameUpscaleSize() -> vec2i { return vec2i(fsr.upscaleSize); }
// the jitter in render pixels, from the engine's NDC offset (the image shifts by +jitter: y flips from NDC to pixels)
fn Jitter() -> vec2f { return vec2f(view.jitter.x, -view.jitter.y) * 0.5 * fsr.renderSize; }
fn PreviousFrameJitter() -> vec2f { return vec2f(view.jitter.z, -view.jitter.w) * 0.5 * fsr.renderSize; }
fn DeviceToViewSpaceTransformFactors() -> vec4f { return fsr.deviceToViewDepth; }
fn DownscaleFactor() -> vec2f { return fsr.renderSize / fsr.upscaleSize; }
fn JitterSequenceLength() -> f32 { return fsr.jitterSequenceLength; }
fn DeltaPreExposure() -> f32 { return view.preExp.z; }
fn ViewSpaceToMetersFactor() -> f32 { return 1.0; }
fn FrameIndex() -> f32 { return fsr.frameIndex; }
fn VelocityFactor() -> f32 { return fsr.velocityFactor; }
fn AccumulationAddedPerFrame() -> f32 { return fsr.accumulationAddedPerFrame; }
fn MinDisocclusionAccumulation() -> f32 { return fsr.minDisocclusionAccumulation; }
// the exposure that shows the pre-exposed frame: the meter's (last frame's), or the incident-light guide before the
// meter has run; AMD's fallback to 1 below 2^-15
${WGSL_SHOWN_EXPO}
fn Exposure() -> f32 {
  var e = shownExposure();
  if (e < 0.000030517578) { e = 1.0; }
  return e;
}

// ---- resource callbacks ---------------------------------------------------------------------------------------------
fn LoadInputDepth(p: vec2i) -> f32 { return textureLoad(r_input_depth, clamp(p, vec2i(0), RenderSize() - 1), 0); }
fn LoadInputColor(p: vec2i) -> vec3f { return textureLoad(r_input_color, p, 0).rgb; }
// The engine's velocity is uv now minus uv then; FSR's vector goes from now to then. The sky's comes from the camera
// alone: the view direction at infinity, through last frame's unjittered view-projection (as the legacy TAA does).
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
  let sc = r_reconstructed_previous_nearest_depth[p.y * RenderSize().x + p.x];
  if (sc == 0u) { return GetViewSpaceDepth(0.0); }
  return bitcast<f32>(0x7f800000u - sc);
}
fn LoadDilatedMotionVector(p: vec2i) -> vec2f { return textureLoad(r_dilated_motion_vectors, p, 0).xy; }
fn LoadDilatedDepth(p: vec2i) -> f32 { return textureLoad(r_dilated_depth, p, 0).x; }
fn LoadFarthestDepth(p: vec2i) -> f32 { return textureLoad(r_farthest_depth, p, 0).x; }
fn LoadCurrentLuma(p: vec2i) -> f32 { return textureLoad(r_current_luma, p, 0).x; }
fn SampleCurrentLuma(uv: vec2f) -> f32 { return textureSampleLevel(r_current_luma, s_LinearClamp, uv, 0.0).x; }
fn LoadPreviousLuma(p: vec2i) -> f32 { return textureLoad(r_previous_luma, p, 0).x; }
fn SampleFarthestDepthMip1(uv: vec2f) -> f32 { return textureSampleLevel(r_farthest_depth_mip1, s_LinearClamp, uv, 0.0).x; }
fn GetFarthestDepthMip1ResourceDimensions() -> vec2i { return vec2i(textureDimensions(r_farthest_depth_mip1)); }
fn GetSPDMipDimensions(mip: u32) -> vec2i { return vec2i(textureDimensions(r_spd_mips, mip)); }
fn SampleSPDMipLevel(uv: vec2f, mip: u32) -> vec2f { return textureSampleLevel(r_spd_mips, s_LinearClamp, uv, f32(mip)).xy; }
fn SampleShadingChange(uv: vec2f) -> f32 { return textureSampleLevel(r_shading_change, s_LinearClamp, uv, 0.0).x * fsr.shadingChangeScale; }
fn SampleAccumulation(uv: vec2f) -> f32 { return textureSampleLevel(r_accumulation, s_LinearClamp, uv, 0.0).x; }
fn SampleDilatedReactiveMasks(uv: vec2f) -> vec4f { return textureSampleLevel(r_dilated_reactive_masks, s_LinearClamp, uv, 0.0); }
fn SampleLumaHistory(uv: vec2f) -> vec4f { return textureSampleLevel(r_luma_history, s_LinearClamp, uv, 0.0); }
fn SampleLumaInstability(uv: vec2f) -> f32 { return textureSampleLevel(r_luma_instability, s_LinearClamp, uv, 0.0).x; }
fn LoadHistory(p: vec2i) -> vec4f { return textureLoad(r_internal_upscaled_color, p, 0); }
fn newLockIndex(p: vec2i) -> i32 { return p.y * UpscaleSize().x + p.x; }
fn LoadRwNewLocks(p: vec2i) -> f32 { return rw_new_locks[newLockIndex(p)]; }
fn StoreNewLocks(p: vec2i, v: f32) { if (IsOnScreen(p, UpscaleSize())) { rw_new_locks[newLockIndex(p)] = v; } }

// ---- ffx_fsr3upscaler_common.h -----------------------------------------------------------------------------------
${native ? `fn roundToF16(x: f32) -> f32 { return unpack2x16float(pack2x16float(vec2f(x, 0.0))).x; }` : ''}
const FSR3UPSCALER_FP16_MIN = 6.10e-05;
const FSR3UPSCALER_FP16_MAX = 65504.0;
const FSR3UPSCALER_EPSILON = FSR3UPSCALER_FP16_MIN;
const FSR3UPSCALER_TONEMAP_EPSILON = FSR3UPSCALER_FP16_MIN;
const FSR3UPSCALER_FP32_MAX = 3.402823466e+38;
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
fn ShadingChangeRenderSize() -> vec2i { return vec2i(vec2f(RenderSize()) * 0.5); }
fn ShadingChangeMaxRenderSize() -> vec2i { return vec2i(vec2f(MaxRenderSize()) * 0.5); }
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
fn RGBToLuma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn Tonemap(c: vec3f) -> vec3f { return c / (max(max(0.0, c.r), max(c.g, c.b)) + 1.0); }
fn InverseTonemap(c: vec3f) -> vec3f { return c / max(FSR3UPSCALER_TONEMAP_EPSILON, 1.0 - max(c.r, max(c.g, c.b))); }
fn IsUvInside(uv: vec2f) -> bool { return uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0; }
fn ClampLoad(p: vec2i, o: vec2i, size: vec2i) -> vec2i { return clamp(p + o, vec2i(0), size - 1); }
fn ClampUv(uv: vec2f, iTextureSize: vec2i, iResourceSize: vec2i) -> vec2f {
  let loc = uv * vec2f(iTextureSize);
  return max(vec2f(0.5), min(loc, vec2f(iTextureSize) - 0.5)) / vec2f(iResourceSize);
}
fn IsOnScreen(p: vec2i, size: vec2i) -> bool { return all(vec2u(p) < vec2u(size)); }
fn ComputeHrPosFromLrPos(iPxLrPos: vec2i) -> vec2i {
  let fSrcJitteredPos = vec2f(iPxLrPos) + 0.5 - Jitter();
  return vec2i(floor(fSrcJitteredPos / vec2f(RenderSize()) * vec2f(UpscaleSize())));
}
fn GetViewSpaceDepth(fDeviceDepth: f32) -> f32 { let f = DeviceToViewSpaceTransformFactors(); return f[1] / (fDeviceDepth - f[0]); }
fn GetViewSpaceDepthInMeters(fDeviceDepth: f32) -> f32 { return GetViewSpaceDepth(fDeviceDepth) * ViewSpaceToMetersFactor(); }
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

// ---- pass 1: prepare inputs (ffx_fsr3upscaler_prepare_inputs.h) ------------------------------------------------------
// The nearest depth of the 3x3 neighbourhood and its motion vector (edges reproject with the surface in front), the
// farthest depth (in metres), this frame's luma, and the previous frame's depth reconstructed by pushing each
// pixel's nearest depth to where its vector says it was (InterlockedMax into every bilinear footprint).
fn ReconstructPrevDepth(iPxPos: vec2i, fDepth: f32, fMotionVector0: vec2f) {
  let fView = GetViewSpaceDepthInMeters(fDepth);
  let fNearestDepthInMeters = min(fView, FSR3UPSCALER_FP16_MAX);
  let fReconstructedDeptMvThreshold = ReconstructedDepthMvPxThreshold(fNearestDepthInMeters);
  // discard small mvs
  let fMotionVector = fMotionVector0 * f32(Get4KVelocity(fMotionVector0) > fReconstructedDeptMvThreshold);
  let fUv = (vec2f(iPxPos) + 0.5) / vec2f(RenderSize());
  let bi = GetBilinearSamplingData(fUv + fMotionVector, RenderSize());
  let uScore = 0x7f800000u - bitcast<u32>(fView);
  let rs = RenderSize();
  if (bi.w.x > fReconstructedDepthBilinearWeightThreshold) {
    if (IsOnScreen(bi.base, rs)) { StoreReconstructedDepth(bi.base, uScore); }
  }
  if (bi.w.y > fReconstructedDepthBilinearWeightThreshold) {
    let p = bi.base + vec2i(1, 0);
    if (IsOnScreen(p, rs)) { StoreReconstructedDepth(p, uScore); }
  }
  if (bi.w.z > fReconstructedDepthBilinearWeightThreshold) {
    let p = bi.base + vec2i(0, 1);
    if (IsOnScreen(p, rs)) { StoreReconstructedDepth(p, uScore); }
  }
  if (bi.w.w > fReconstructedDepthBilinearWeightThreshold) {
    let p = bi.base + vec2i(1, 1);
    if (IsOnScreen(p, rs)) { StoreReconstructedDepth(p, uScore); }
  }
}
struct PrepOut { @location(0) mv: vec4f, @location(1) depth: vec4f, @location(2) farthest: vec4f, @location(3) luma: vec4f }
@fragment fn fs_prepare_inputs(in: FsOut) -> PrepOut {
  let iPxPos = vec2i(in.pos.xy);
  let rs = RenderSize();
  // FindDepthExtents (inverted depth: nearest = largest). (Here and below no local array is indexed at run time: in
  // the D3D backend such an array leaves the registers for memory, which cost several times the arithmetic.)
  let n = Gather3x3Depth(r_input_depth, iPxPos, 1.0 / vec2f(rs));
  var fNearestCoord = iPxPos; var fNearest = n.zz; var fFarthest = n.zz;
  if (all(iPxPos >= vec2i(1)) && all(iPxPos < rs - vec2i(1))) {
${DEPTH_TAPS.slice(1).map(([f, x, y]) => `  { let iPos = iPxPos + vec2i(${x}, ${y});
    fFarthest = min(fFarthest, n.${f}); if (n.${f} > fNearest) { fNearestCoord = iPos; fNearest = n.${f}; } }`).join(String.fromCharCode(10))}
  } else {
${DEPTH_TAPS.slice(1).map(([f, x, y]) => `  { let iPos = iPxPos + vec2i(${x}, ${y});
    if (IsOnScreen(iPos, rs)) { fFarthest = min(fFarthest, n.${f}); if (n.${f} > fNearest) { fNearestCoord = iPos; fNearest = n.${f}; } } }`).join(String.fromCharCode(10))}
  }
  // DilateMotionVector (low-resolution motion vectors: read at the nearest texel; its depth is fNearest)
  let fDilatedMotionVector = LoadInputMotionVectorValue(fNearestCoord, fNearest);
  ReconstructPrevDepth(iPxPos, fNearest, fDilatedMotionVector);
  let fFarthestDepthInMeters = min(GetViewSpaceDepthInMeters(fFarthest), FSR3UPSCALER_FP16_MAX);
  // GetCurrentFrameLuma
  let fLuma = RGBToLuma(max(vec3f(0.0), LoadInputColor(iPxPos)));
  return PrepOut(vec4f(fDilatedMotionVector, 0.0, 0.0), vec4f(fNearest), vec4f(fFarthestDepthInMeters), vec4f(fLuma));
}

// ---- pass 2: luma pyramid (ffx_fsr3upscaler_luma_pyramid.h) ---------------------------------------------------------
// AMD's single-pass downsampler over the luma and the farthest depth. Of what it stores, the shaders here read only
// mip 1 of the farthest depth (its first reduction, the mean of 2x2): the deeper mips feed the automatic exposure,
// which the engine replaces with its own metered exposure (the FFX_FSR3UPSCALER_ENABLE_AUTO_EXPOSURE flag off).
@fragment fn fs_luma_pyramid(in: FsOut) -> @location(0) vec4f {
  let p = vec2i(in.pos.xy) * 2;
  let v = LoadFarthestDepth(ClampLoad(p, vec2i(0, 0), RenderSize())) + LoadFarthestDepth(ClampLoad(p, vec2i(0, 1), RenderSize()))
        + LoadFarthestDepth(ClampLoad(p, vec2i(1, 0), RenderSize())) + LoadFarthestDepth(ClampLoad(p, vec2i(1, 1), RenderSize()));
  return vec4f(v * 0.25);
}

// ---- pass 3: shading change pyramid (ffx_fsr3upscaler_shading_change_pyramid.h) ------------------------------------
// For each render pixel, the smallest signed relative difference between the sorted lumas of its 5-tap cross now and
// at its reprojected place last frame (a change of shading that motion does not explain), reduced over mips 0 to 2
// by the single-pass downsampler's 2x2 means (the mips the shading change pass reads; the LDS path of ffx_spd.h).
// a set of five samples (SampleSet), sorted by the network of SortSet (SHADING_CHANGE_SET_SIZE 5)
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
// fSamples[i] (the walk below can step past the last sample on its final iterations: the index is held at the last)
fn At(s: SampleSet, i: i32) -> f32 { return select(select(select(select(s.s4, s.s3, i == 3), s.s2, i == 2), s.s1, i == 1), s.s0, i <= 0); }
fn ComputeMinimumDifference(fSet0In: SampleSet, fSet1In: SampleSet) -> f32 {
  var fSet0 = fSet0In; var fSet1 = fSet1In;
  var fMinDiff = FSR3UPSCALER_FP16_MAX - 1.0;
  var a = 0; var b = 0;
  SortSet(&fSet0); SortSet(&fSet1);
  let fMax = min(fSet0.s4, fSet1.s4);
  if (fMax > FSR3UPSCALER_FP32_MIN) {
    for (var i = 0; i < 5 && fMinDiff < FSR3UPSCALER_FP16_MAX; i++) {
      let va = At(fSet0, a); let vb = At(fSet1, b);
      var fDiff = va - vb;
      if (abs(fDiff) > FSR3UPSCALER_FP16_MIN) {
        fDiff = sign(fDiff) * (1.0 - MinDividedByMax(va, vb));
        fMinDiff = select(fMinDiff, fDiff, abs(fDiff) < abs(fMinDiff));
        a += i32(va < vb);
        b += i32(At(fSet0, a) >= vb);
      } else {
        fMinDiff = FSR3UPSCALER_FP16_MAX;
      }
    }
  }
  return fMinDiff * f32(fMinDiff < FSR3UPSCALER_FP16_MAX - 1.0);
}
// the 5-tap cross (iSampleOffsets): centre, left, right, up, down; scaled, then at least FSR3UPSCALER_EPSILON
// (pow(x, fShadingChangeSamplePow = 1) is x)
fn CrossSet(c: f32, l: f32, r: f32, u: f32, d: f32, k: f32) -> SampleSet {
  return SampleSet(max(c * k, FSR3UPSCALER_EPSILON), max(l * k, FSR3UPSCALER_EPSILON), max(r * k, FSR3UPSCALER_EPSILON),
                   max(u * k, FSR3UPSCALER_EPSILON), max(d * k, FSR3UPSCALER_EPSILON));
}
// The 5-tap current-luma cross of each pixel shares texels across a 32 x 32 workgroup tile (with its 1-texel
// halo): each thread loads 34 x 34 / 256 texels once instead of 4 pixels x 5 texture loads.
var<workgroup> lumaTile: array<f32, 1156>;
var<workgroup> spd0: array<array<vec2f, 16>, 16>;
var<workgroup> spd1: array<array<vec2f, 8>, 8>;
fn ShadingDiff(iPxSamplePos: vec2i, origin: vec2i, fUv: vec2f, fPrevJitterUv: vec2f, fMotionVector: vec2f, fE: f32, fBox: f32) -> f32 {
  // (the cross's integer base is iPxSamplePos; the tile holds the clamped 1-texel neighbourhood)
  let q = iPxSamplePos - origin + vec2i(1, 1);
  let cur = CrossSet(lumaTile[q.y * 34 + q.x], lumaTile[q.y * 34 + q.x - 1], lumaTile[q.y * 34 + q.x + 1],
                     lumaTile[(q.y - 1) * 34 + q.x], lumaTile[(q.y + 1) * 34 + q.x], fE);
  // GetPreviousLumaBilinearSamples: nothing to compare where the reprojection leaves the screen
  let fReprojectedUv = fUv + fPrevJitterUv + fMotionVector;
  if (!IsUvInside(fReprojectedUv)) { return 0.0; }
  let ps = PreviousFrameRenderSize();
  let pb = vec2i(floor(fReprojectedUv * vec2f(ps)));
  let prev = CrossSet(LoadPreviousLuma(clamp(pb, vec2i(0), ps - 1)), LoadPreviousLuma(ClampLoad(pb, vec2i(-1, 0), ps)),
                      LoadPreviousLuma(ClampLoad(pb, vec2i(1, 0), ps)), LoadPreviousLuma(ClampLoad(pb, vec2i(0, -1), ps)),
                      LoadPreviousLuma(ClampLoad(pb, vec2i(0, 1), ps)), fBox);
  return ComputeMinimumDifference(cur, prev);
}
fn SpdLoadSourceImageShading(p: vec2i, origin: vec2i, fPrevJitterUv: vec2f, fE: f32, fBox: f32) -> vec2f {
  let iPxSamplePos = ClampLoad(p, vec2i(0), RenderSize());
  let fUv = (vec2f(iPxSamplePos) + 0.5) / vec2f(RenderSize());
  let d = ShadingDiff(iPxSamplePos, origin, fUv, fPrevJitterUv, LoadDilatedMotionVector(iPxSamplePos), fE, fBox);
  return vec2f(d, select(0.0, sign(d), d != 0.0));        // DIFFERENCE, SIGN_SUM (MIP0_INDICATOR is not stored)
}
// (16 x 16 threads, four source pixels each: mips 0 to 2 of 16 x 16, 8 x 8 and 4 x 4 per workgroup)
fn Reduce4(a: vec2f, b: vec2f, c: vec2f, d: vec2f) -> vec2f { return (a + b + c + d) * 0.25; }
@compute @workgroup_size(16, 16) fn cs_shading_change_pyramid(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let l = vec2i(lid.xy);
  let g = vec2i(wg.xy);
  let origin = g * 32;
  let rs = RenderSize();
  let lane = lid.y * 16u + lid.x;
  for (var k = 0u; k < 5u; k++) {
    let idx = k * 256u + lane;
    if (idx < 1156u) {
      let tx = i32(idx % 34u); let ty = i32(idx / 34u);
      let c = clamp(origin + vec2i(tx - 1, ty - 1), vec2i(0), rs - 1);
      lumaTile[idx] = LoadCurrentLuma(c);
    }
  }
  workgroupBarrier();
  let t = (g * 16 + l) * 2;
  let fE = Exposure();
  let fPrevJitterUv = PreviousFrameJitter() / vec2f(PreviousFrameRenderSize());
  let fBox = DeltaPreExposure() * fE;
  let v0 = Reduce4(SpdLoadSourceImageShading(t, origin, fPrevJitterUv, fE, fBox),
                   SpdLoadSourceImageShading(t + vec2i(0, 1), origin, fPrevJitterUv, fE, fBox),
                   SpdLoadSourceImageShading(t + vec2i(1, 0), origin, fPrevJitterUv, fE, fBox),
                   SpdLoadSourceImageShading(t + vec2i(1, 1), origin, fPrevJitterUv, fE, fBox));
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
  // the first (2x2) reduction of the farthest depth (formerly fs_luma_pyramid's own half-res pass)
  let fp = vec2i(in.pos.xy) * 2;
  let farV = LoadFarthestDepth(ClampLoad(fp, vec2i(0, 0), RenderSize())) + LoadFarthestDepth(ClampLoad(fp, vec2i(0, 1), RenderSize()))
           + LoadFarthestDepth(ClampLoad(fp, vec2i(1, 0), RenderSize())) + LoadFarthestDepth(ClampLoad(fp, vec2i(1, 1), RenderSize()));
  let farOut = vec4f(farV * 0.25, 0.0, 0.0, 0.0);
  let size = ShadingChangeRenderSize();
  if (!IsOnScreen(iPxPos, size)) { return ShadeOut(vec4f(0.0), farOut); }
  let fUv = (vec2f(iPxPos) + 0.5) / vec2f(size);
  let fUvJittered = fUv + Jitter() / vec2f(RenderSize());
  let fMipUv = ClampUv(fUvJittered, size, GetSPDMipDimensions(0u));
  var fShadingChange = 0.0;
  for (var m = 0u; m < 3u; m++) {
    let s = SampleSPDMipLevel(fMipUv, m);
    let v = abs(s.x * s.y);
    if (v > 0.0) { fShadingChange = max(fShadingChange, v); }      // (fScale = 1 + 0 / 3)
  }
  return ShadeOut(vec4f(sat(fShadingChange)), farOut);
}

// ---- pass 5: prepare reactivity (ffx_fsr3upscaler_prepare_reactivity.h) ---------------------------------------------
// The view depth's own change from one render pixel to the next on this surface: per axis the smaller of the two
// one-sided differences, the larger axis; an axis counts only where the three pixels lie on one plane (device depth,
// which is linear in screen space on a plane, steps the same way on both sides, within a quarter). Elsewhere it is 0:
// across an edge, and in depth that is noise rather than slope (grass blades, foliage, the ribs of a guardrail), where
// the one-sided differences are the gaps between unrelated surfaces, as large as the depth of a real disocclusion, and
// the allowance below would hide it (the background coming out from behind a car kept the car's history, a
// translucent copy of the bodywork the width of a frame's motion). (For the addition below.)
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
  let fNearestDepthInMeters = min(fCurrentDepthViewSpace * ViewSpaceToMetersFactor(), FSR3UPSCALER_FP16_MAX);
  let fMotionVector = fMotionVector0 * f32(f4KVelocity > ReconstructedDepthMvPxThreshold(fNearestDepthInMeters));
  let bi = GetBilinearSamplingData(fUv + fMotionVector, RenderSize());
  var fDisocclusion = 0.0; var fWeightSum = 0.0; var bPotentialDisocclusion = true;
  let fHalfViewportWidth = length(vec2f(RenderSize()) * 0.5);
  const Ksep = 1.37e-05;
  // (An addition. AMD's separation is a share of the depth that grows with the render width, while a surface seen at
  // a grazing angle (the road ahead, a guardrail alongside, the car's own flanks) changes depth from one render pixel
  // to the next by more the lower the render resolution. The reconstruction scatters each depth into its neighbours'
  // texels, so there the surface's own neighbours read as something it was hidden behind: false disocclusions, in
  // rows, every frame, which drop the history (blocky, aliased output at 50 to 67% render scale). The surface's own
  // change over two pixels is allowed where it is a plane's (DepthSlope); across an edge, or in depth that is noise,
  // nothing is, and the test is AMD's.)
  // Scale grazing plane allowance with downscale ratio: tight at native 1:1 AA so road pixels uncovered right behind
  // a fast-moving car's diffuser, tyres or wings still register as disoccluded, widening only when upscaling from <1x.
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
  let iPxReprojectedPos = vec2i((fUv + fMotionVector) * vec2f(RenderSize()));
  // (a load off the screen reads zero, as a D3D load does)
  let on = IsOnScreen(iPxReprojectedPos, RenderSize());
  let p = clamp(iPxReprojectedPos, vec2i(0), RenderSize() - 1);
  let fReprojectedDepth = select(0.0, LoadDilatedDepth(p), on);
  let fReprojectedMotionVector = select(vec2f(0.0), LoadDilatedMotionVector(p), on);
  let fReprojectedVelocity = Get4KVelocity(fReprojectedMotionVector);
  let fMaxVel = max(f4KVelocity, fReprojectedVelocity);
  if (fMaxVel <= 0.0) { return 0.0; }
  let fNucleusDepthInMeters = GetViewSpaceDepthInMeters(fReprojectedDepth);
  let fDistanceFactor = MinDividedByMax(fNucleusDepthInMeters, fCurrentDepthInMeters);
  // True vector motion divergence: catches opposing/angled velocities AND stationary road uncovering behind a fast car.
  let fVelDiff = Get4KVelocity(fMotionVector - fReprojectedMotionVector);
  let fVelocityFactor = sat(fMaxVel / 8.0);
  return sat(fVelDiff / max(fMaxVel, 1.0)) * fDistanceFactor * fVelocityFactor;
}
fn DilateReactiveMasks(iPxPos: vec2i, invR: vec2f) -> f32 {
  let n = Gather3x3(r_input_masks, iPxPos, invR);
  return max(max(max(max(n.mm, n.zm), max(n.pm, n.mz)), max(max(n.zz, n.pz), max(n.mp, n.zp))), max(0.0, n.pp)) * fsr.reactivenessScale;
}
fn DilateTCMasks(iPxPos: vec2i, invR: vec2f) -> f32 {
  let n = Gather3x3G(r_input_masks, iPxPos, invR);
  return max(max(max(max(n.mm, n.zm), max(n.pm, n.mz)), max(max(n.zz, n.pz), max(n.mp, n.zp))), max(0.0, n.pp));
}
// a one-pixel ridge or valley in luma that no 2x2 block of similar pixels explains: a thin feature, whose history is
// locked so the rectification does not erase it in the frames the jitter misses it
fn ComputeThinFeatureConfidence(iPxPos: vec2i, invR: vec2f) -> f32 {
  // (unrolled, the samples in registers: see fs_prepare_inputs)
  let E = Exposure();
  let n = Gather3x3(r_current_luma, iPxPos, invR);
${['zz', 'mm', 'zm', 'pm', 'mz', 'pz', 'mp', 'zp', 'pp'].map((f, i) => `  let s${i} = n.${f} * E;`).join(String.fromCharCode(10))}
  let fLumaMin = min(min(min(s0, s1), min(s2, s3)), min(min(s4, s5), min(min(s6, s7), s8)));
  let fLumaMax = max(FSR3UPSCALER_FP32_MIN, max(max(max(s0, s1), max(s2, s3)), max(max(s4, s5), max(max(s6, s7), s8))));
  // (a flat neighbourhood: every difference is 0 / 0, which compares false, so none is similar and it is no ridge)
  if (fLumaMax - fLumaMin <= 0.0) { return 0.0; }
  const fThreshold = 0.9;
  let rcpRange = 1.0 / (fLumaMax - fLumaMin);
  var fDissimilarLumaMin = FSR3UPSCALER_FP32_MAX; var fDissimilarLumaMax = 0.0;
  var uPatternMask = 1u;      // nucleus flagged as similar
${[1, 2, 3, 4, 5, 6, 7, 8].map((i) => `  if (abs(s${i} - s0) * rcpRange < fThreshold) { uPatternMask |= ${1 << i}u; } else { fDissimilarLumaMin = min(fDissimilarLumaMin, s${i}); fDissimilarLumaMax = max(fDissimilarLumaMax, s${i}); }`).join(String.fromCharCode(10))}
  let bIsRidge = s0 > fDissimilarLumaMax || s0 < fDissimilarLumaMin;
  if (!bIsRidge) { return 0.0; }
  // the four 2x2 blocks around the nucleus (upper left, upper right, lower left, lower right): one all similar to the
  // nucleus explains it
  const M0 = (1u << 1u) | (1u << 2u) | (1u << 4u) | 1u; const M1 = (1u << 2u) | (1u << 3u) | (1u << 5u) | 1u;
  const M2 = (1u << 4u) | (1u << 6u) | (1u << 7u) | 1u; const M3 = (1u << 5u) | (1u << 7u) | (1u << 8u) | 1u;
  if ((uPatternMask & M0) == M0 || (uPatternMask & M1) == M1 || (uPatternMask & M2) == M2 || (uPatternMask & M3) == M3) { return 0.0; }
  return 1.0 - fLumaMin / fLumaMax;
}
struct ReactOut { @location(0) masks: vec4f, @location(1) accumulation: vec4f }
@fragment fn fs_prepare_reactivity(in: FsOut) -> ReactOut {
  let iPxPos = vec2i(in.pos.xy);
  let fUv = (vec2f(iPxPos) + 0.5) / vec2f(RenderSize());
  let invR = 1.0 / vec2f(RenderSize());
  let fMotionVector = LoadDilatedMotionVector(iPxPos);
  let f4KVelocity = Get4KVelocity(fMotionVector);
  let fDilatedDepth = LoadDilatedDepth(iPxPos);
  let fDilatedDepthViewSpace = GetViewSpaceDepth(fDilatedDepth);
  let fDisocclusion = ComputeDisocclusions(fUv, fMotionVector, f4KVelocity, fDilatedDepthViewSpace, DepthSlope(iPxPos, fDilatedDepth, fDilatedDepthViewSpace));
  // ComputeShadingChange (the jitter is put back: the accumulation pass samples it at the jittered position)
  let fShadingChangeUv = ClampUv(fUv - Jitter() / vec2f(RenderSize()), ShadingChangeRenderSize(), ShadingChangeMaxRenderSize());
  let fDilatedReactive = DilateReactiveMasks(iPxPos, invR);
  let fShadingChange = max(fDilatedReactive, sat(SampleShadingChange(fShadingChangeUv)));
  let fMotionDivergence = ComputeMotionDivergence(fUv, fMotionVector, f4KVelocity, fDilatedDepthViewSpace);
  let fDilatedTransparencyAndComposition = DilateTCMasks(iPxPos, invR);
  let fFinalReactiveness = max(fMotionDivergence, max(fDilatedReactive, fDilatedTransparencyAndComposition));
  // UpdateAccumulation: how many frames this pixel has gathered, a third more each frame, set back by a change of
  // shading and below zero by a disocclusion (frame 0 after a reset reads no history: the accumulation is cleared)
  let fReprojectedUv = fUv + fMotionVector;
  var fAccumulation = 0.0;
  if (IsUvInside(fReprojectedUv) && FrameIndex() > 0.0) {
    fAccumulation = sat(SampleAccumulation(ClampUv(fReprojectedUv, PreviousFrameRenderSize(), MaxRenderSize())));
  }
  fAccumulation = mix(fAccumulation, 0.0, fShadingChange);
  fAccumulation = mix(fAccumulation, min(MinDisocclusionAccumulation(), fAccumulation), fDisocclusion);
  fAccumulation *= f32(round(fAccumulation * 100.0) > 1.0);
  let fAccumulatedFramesToStore = sat(fAccumulation + AccumulationAddedPerFrame());
${native ? '' : `  let fLockStrength = ComputeThinFeatureConfidence(iPxPos, invR);
  if (fLockStrength > (1.0 / 100.0)) { StoreNewLocks(ComputeHrPosFromLrPos(iPxPos), fLockStrength); }
`}  // (the unorm target clamps the negative accumulation of a disocclusion to 0, as AMD's R8G8B8A8_UNORM does)
  return ReactOut(vec4f(fFinalReactiveness, fDisocclusion, fShadingChange, fAccumulation), vec4f(fAccumulatedFramesToStore));
}

// ---- pass 6: luma instability (ffx_fsr3upscaler_luma_instability.h) --------------------------------------------------
// Four frames of luma at each pixel: a pixel that flips back toward an older value (a sub-pixel feature the jitter
// alternately hits and misses) is unstable, and its history is trusted over the rectification box.
struct InstabOut { @location(0) history: vec4f, @location(1) instability: vec4f }
@fragment fn fs_luma_instability(in: FsOut) -> InstabOut {
  let iPxPos = vec2i(in.pos.xy);
  var fLumaHistory = vec4f(0.0); var fLumaInstabilityFactor = 0.0;
  let fDilatedMotionVector = LoadDilatedMotionVector(iPxPos);
  let fUv = (vec2f(iPxPos) + 0.5) / vec2f(RenderSize());
  let fUvCurrFrameJittered = fUv + Jitter() / vec2f(RenderSize());
  let fUvPrevFrameJittered = fUv + PreviousFrameJitter() / vec2f(PreviousFrameRenderSize());
  let fReprojectedUv = fUvPrevFrameJittered + fDilatedMotionVector;
  if (IsUvInside(fReprojectedUv)) {
    let fUvReactive_HW = ClampUv(fUvCurrFrameJittered, RenderSize(), MaxRenderSize());
    let m = SampleDilatedReactiveMasks(fUvReactive_HW);
    let fReactiveMask = sat(m[REACTIVE]); let fDisocclusion = sat(m[DISOCCLUSION]);
    let fShadingChange = sat(m[SHADING_CHANGE]); let fAccumulation = sat(m[ACCUMULATION]);
    if (fAccumulation > 0.9) {
      let fCurrentFrameLuma = SampleCurrentLuma(ClampUv(fUvCurrFrameJittered, RenderSize(), MaxRenderSize())) * Exposure();
      fLumaHistory = SampleLumaHistory(ClampUv(fReprojectedUv, PreviousFrameRenderSize(), MaxRenderSize())) * DeltaPreExposure() * Exposure();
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
      fLumaHistory = vec4f(fCurrentFrameLuma, fLumaHistory.x, fLumaHistory.y, fLumaHistory.z) / Exposure();
      fLumaInstabilityFactor = fLumaInstability * f32(fLumaHistory[3] != 0.0);
      let fVelocityWeight = 1.0 - sat(Get4KVelocity(fDilatedMotionVector) / 20.0);
      fLumaInstabilityFactor *= fVelocityWeight * (1.0 - fDisocclusion) * (1.0 - fReactiveMask) * (1.0 - fShadingChange);
    }
  }
  return InstabOut(fLumaHistory, vec4f(fLumaInstabilityFactor));
}

// ---- pass 7: accumulate (ffx_fsr3upscaler_accumulate.h, _reproject.h, _upsample.h, _sample.h) -----------------------
// Lanczos2 (FFX_FSR3UPSCALER_OPTION_REPROJECT_USE_LANCZOS_TYPE 0, the reference kernel) for the history
fn Lanczos2(x0: f32) -> f32 {
  let x = min(abs(x0), 2.0);
  return select((sin(PI * x) / (PI * x)) * (sin(0.5 * PI * x) / (0.5 * PI * x)), 1.0, abs(x) < FSR3UPSCALER_EPSILON);
}
fn Lanczos2Row(c0: vec4f, c1: vec4f, c2: vec4f, c3: vec4f, t: f32) -> vec4f {
  let w0 = Lanczos2(-1.0 - t); let w1 = Lanczos2(-0.0 - t); let w2 = Lanczos2(1.0 - t); let w3 = Lanczos2(2.0 - t);
  return (w0 * c0 + w1 * c1 + w2 * c2 + w3 * c3) / (w0 + w1 + w2 + w3);
}
// FSR1's Lanczos approximation (UPSAMPLE_USE_LANCZOS_TYPE 2): input x^2 <= 4
fn Lanczos2ApproxSqNoClamp(x2: f32) -> f32 {
  let a = (2.0 / 5.0) * x2 - 1.0; let b = (1.0 / 4.0) * x2 - 1.0;
  return ((25.0 / 16.0) * a * a - (25.0 / 16.0 - 1.0)) * (b * b);
}
fn Lanczos2ApproxSq(x2: f32) -> f32 { return Lanczos2ApproxSqNoClamp(min(x2, 4.0)); }
fn ClampCoord(p: vec2i, o: vec2i, size: vec2i) -> vec2i { return clamp(p + o, vec2i(1), size - 2); }
// HistorySample: a 4x4 Lanczos2 of the history, clamped to its inner 2x2 (deringing)
fn HistorySample(fUvSample: vec2f, size: vec2i) -> vec4f {
  var fPxSample = fUvSample * vec2f(size) - 0.5;
  let fPxFrac = fract(fPxSample);
  fPxSample = clamp(fPxSample, vec2f(0.0), vec2f(size - 1));
  let ip = vec2i(floor(fPxSample));
  // (the four column weights are the same for every row; Lanczos2Row's normalised sum, hoisted)
  let wx0 = Lanczos2(-1.0 - fPxFrac.x); let wx1 = Lanczos2(-0.0 - fPxFrac.x);
  let wx2 = Lanczos2(1.0 - fPxFrac.x); let wx3 = Lanczos2(2.0 - fPxFrac.x);
  let wxs = wx0 + wx1 + wx2 + wx3;
  // (unrolled: the rows are weighted as they are filtered)
  var acc = vec4f(0.0); var wsum = 0.0;
  var c00: vec4f; var c10: vec4f; var c20: vec4f; var c30: vec4f;
  var c01: vec4f; var c11: vec4f; var c21: vec4f; var c31: vec4f;
  var c02: vec4f; var c12: vec4f; var c22: vec4f; var c32: vec4f;
  var c03: vec4f; var c13: vec4f; var c23: vec4f; var c33: vec4f;
  if (all(ip >= vec2i(2)) && all(ip <= size - vec2i(4))) {
${[0, 1, 2, 3].map((y) => `    c0${y} = LoadHistory(ip + vec2i(-1, ${y - 1})); c1${y} = LoadHistory(ip + vec2i(0, ${y - 1}));
    c2${y} = LoadHistory(ip + vec2i(1, ${y - 1})); c3${y} = LoadHistory(ip + vec2i(2, ${y - 1}));`).join(String.fromCharCode(10))}
  } else {
${[0, 1, 2, 3].map((y) => `    c0${y} = LoadHistory(ClampCoord(ip, vec2i(-1, ${y - 1}), size)); c1${y} = LoadHistory(ClampCoord(ip, vec2i(0, ${y - 1}), size));
    c2${y} = LoadHistory(ClampCoord(ip, vec2i(1, ${y - 1}), size)); c3${y} = LoadHistory(ClampCoord(ip, vec2i(2, ${y - 1}), size));`).join(String.fromCharCode(10))}
  }
${[0, 1, 2, 3].map((y) => `  { let wy = Lanczos2(${y - 1}.0 - fPxFrac.y); let row = (wx0 * c0${y} + wx1 * c1${y} + wx2 * c2${y} + wx3 * c3${y}) / wxs; acc += row * wy; wsum += wy; }`).join(String.fromCharCode(10))}
  let dmin = min(min(c11, c21), min(c12, c22)); let dmax = max(max(c11, c21), max(c12, c22));
  return clamp(acc / wsum, dmin, dmax);
}
struct Params {
  iPxHrPos: vec2i, fHrUv: vec2f, fLrUvJittered: vec2f, fLrUv_HwSampler: vec2f, fMotionVector: vec2f, fReprojectedHrUv: vec2f,
  f4KVelocity: f32, fDisocclusion: f32, fReactiveMask: f32, fShadingChange: f32, fAccumulation: f32,
  fLumaInstabilityFactor: f32, fFarthestDepthInMeters: f32, bIsExistingSample: bool, bIsNewSample: bool,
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
  (*d).fLock *= f32(!p.bIsNewSample);
  let fLifetimeDecreaseFactor = max(sat(p.fShadingChange), max(p.fReactiveMask, max(p.fDisocclusion, sat(p.f4KVelocity / 30.0) * 0.5)));
  (*d).fLock = max(0.0, (*d).fLock - fLifetimeDecreaseFactor * fLockMax);
  (*d).fLockContributionThisFrame = sat(sat((*d).fLock - fLockThreshold) * (fLockMax - fLockThreshold));
${native ? `  // A native Halton offset is strictly inside the pixel. Every input
  // maps to its own output lock, so compute it at the consumer and
  // avoid two storage writes and a read for each locked feature.
  let strength = ComputeThinFeatureConfidence(p.iPxHrPos, 1.0 / vec2f(RenderSize()));
  (*d).fNewLock = select(0.0, strength, strength > (1.0 / 100.0));` :
  '  (*d).fNewLock = LoadRwNewLocks(p.iPxHrPos);'}
  let fNewLockIntensity = (*d).fNewLock * (1.0 - max(max(p.fShadingChange, p.fReactiveMask), p.fDisocclusion));
  (*d).fLock = max(0.0, min((*d).fLock + fNewLockIntensity, fLockMax));
  let fLifetimeDecrease = (0.1 / JitterSequenceLength()) * (1.0 - fLifetimeDecreaseFactor);
  (*d).fLock = max(0.0, (*d).fLock - fLifetimeDecrease);
  // kill a lock that next frame's motion would carry off the screen
  (*d).fLock *= f32(IsUvInside(p.fHrUv - p.fMotionVector));
}
fn ComputeUpsampledColorAndWeight(p: Params, d: ptr<function, Data>) {
  // a sliced 2-lobe Lanczos over this frame's 3x3 (the other slices accumulate over the jitter sequence)
${native ? `  let fDstOutputPos = vec2f(p.iPxHrPos) + 0.5;
  let fSrcOutputPos = fDstOutputPos;
  let iSrcInputPos = p.iPxHrPos;
  let fSrcUnjitteredPos = vec2f(iSrcInputPos) + 0.5 - Jitter();
  let bFlipRow = fSrcUnjitteredPos.y > fSrcOutputPos.y;
  let bFlipCol = fSrcUnjitteredPos.x > fSrcOutputPos.x;` : `  let fDstOutputPos = vec2f(p.iPxHrPos) + 0.5;
  let fSrcOutputPos = fDstOutputPos * DownscaleFactor();
  let iSrcInputPos = vec2i(floor(fSrcOutputPos));
  let fSrcUnjitteredPos = vec2f(iSrcInputPos) + 0.5 - Jitter();
  let fBaseSampleOffset = fSrcUnjitteredPos - fSrcOutputPos;
  let bFlipRow = fSrcUnjitteredPos.y > fSrcOutputPos.y;
  let bFlipCol = fSrcUnjitteredPos.x > fSrcOutputPos.x;`}
  let offsetTL = vec2i(select(-1, -2, bFlipCol), select(-1, -2, bFlipRow));
  let bIsInitialSample = p.fAccumulation == 0.0;
  let E = Exposure();
  // (the kernel bias depends on nothing loaded, so the samples are weighed as they are loaded, in one loop without an
  // array of them; the order and the arithmetic are AMD's)
${native ? '' : `  let fKernelBiasMax = min(1.99, 1.0 + (1.0 / DownscaleFactor().x - 1.0));
  let fKernelBiasMin = max(1.0, (1.0 + fKernelBiasMax) * 0.3);
  let fKernelBiasWeight = min(1.0 - p.fDisocclusion * 0.5, min(1.0 - p.fShadingChange, sat((*d).fHistoryWeight * 5.0)));
  let fKernelBias = mix(fKernelBiasMin, fKernelBiasMax, fKernelBiasWeight);`}
  // (unrolled, with the sums in locals: as a loop through the pointer the pass cost half as much again)
  var up = vec3f(0.0); var upW = 0.0; var upX = vec3f(0.0);
  var bc = vec3f(0.0); var bv = vec3f(0.0); var bw = 0.0; var bmin = vec3f(0.0); var bmax = vec3f(0.0);
  var xBox = vec3f(0.0); var xMax = vec3f(0.0);
  let lr = RenderSize();
  // the box weight exp(-2.3 |offset|^2), separated into its x and y factors (3 + 3 exponentials, not 9)
${native ? '' : `  ${[0, 1, 2].map((k) => `let ex${k} = exp(-2.3 * sq(fBaseSampleOffset.x + f32(offsetTL.x + select(${k}, ${3 - k}, bFlipCol))));
  let ey${k} = exp(-2.3 * sq(fBaseSampleOffset.y + f32(offsetTL.y + select(${k}, ${3 - k}, bFlipRow))));`).join(String.fromCharCode(10))}`}
  // LoadPreparedColor: the 3x3 (the taps are always the input pixel and its eight neighbours, flipped or not)
${TAPS.map((k) => `  let s${k} = iSrcInputPos + offsetTL + vec2i(select(${k[1]}, ${3 - k[1]}, bFlipCol), select(${k[0]}, ${3 - k[0]}, bFlipRow));`).join(String.fromCharCode(10))}
  var c00: vec3f; var c01: vec3f; var c02: vec3f; var c10: vec3f; var c11: vec3f; var c12: vec3f; var c20: vec3f; var c21: vec3f; var c22: vec3f;
  let bInterior = all(iSrcInputPos >= vec2i(1)) && all(iSrcInputPos < lr - 1);
  if (bInterior) {
${TAPS.map((k) => `    c${k} = max(vec3f(0.0), LoadInputColor(s${k})) * E;`).join(String.fromCharCode(10))}
  } else {
${TAPS.map((k) => `    c${k} = max(vec3f(0.0), LoadInputColor(ClampLoad(s${k}, vec2i(0), lr))) * E;`).join(String.fromCharCode(10))}
  }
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
    (*d).fUpsampledColor = RGBToYCoCg(InverseTonemap(YCoCgToRGB(box.boxCenter)));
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
  // YCoCg -> RGB -> Tonemap -> YCoCg (the RGB tone map keeps the colour from desaturating)
  let up = RGBToYCoCg(Tonemap(YCoCgToRGB((*d).fUpsampledColor)));
  let hi = RGBToYCoCg(Tonemap(YCoCgToRGB((*d).fHistoryColor)));
  let fAlpha = sat((*d).fUpsampledWeight / (*d).fHistoryWeight);
  (*d).fHistoryColor = InverseTonemap(YCoCgToRGB(mix(hi, up, fAlpha)));
  (*d).fAlpha = fAlpha;
}
// GetMotionVector (low-resolution vectors). AMD reads the render pixel under the output pixel; when upscaling, every
// output pixel of a render pixel then takes its vector, and on a surface whose motion varies across the screen (the
// road and kerbs rushing past, a guardrail alongside) neighbouring blocks of the history are fetched with offsets that
// step at the block edges: a fast-moving edge comes out stair-stepped in blocks of the render pixel. (An addition:)
// here the four nearest render pixels are blended bilinearly, each only if it lies on the nearest surface among them
// (within 10% of its view depth), so an edge still moves with what is in front. At 1:1 the bilinear position falls
// on the pixel itself and this is AMD's load.
fn GetMotionVector(fHrUv: vec2f) -> vec2f {
  let rs = RenderSize();
  if (all(rs == UpscaleSize())) { return LoadDilatedMotionVector(vec2i(fHrUv * vec2f(rs))); }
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
  p.fHrUv = (vec2f(p.iPxHrPos) + 0.5) / vec2f(UpscaleSize());
  p.fLrUvJittered = p.fHrUv + Jitter() / vec2f(RenderSize());
  p.fLrUv_HwSampler = ClampUv(p.fLrUvJittered, RenderSize(), MaxRenderSize());
  p.fMotionVector = ${native ? 'LoadDilatedMotionVector(p.iPxHrPos)' : 'GetMotionVector(p.fHrUv)'};
  p.f4KVelocity = Get4KVelocity(p.fMotionVector);
  p.fReprojectedHrUv = p.fHrUv + p.fMotionVector;
  p.bIsExistingSample = IsUvInside(p.fReprojectedHrUv);
  p.fFarthestDepthInMeters = SampleFarthestDepthMip1(ClampUv(p.fLrUvJittered, RenderSize() / 2, GetFarthestDepthMip1ResourceDimensions()));
  p.bIsNewSample = !p.bIsExistingSample || FrameIndex() == 0.0;
  let m = SampleDilatedReactiveMasks(p.fLrUv_HwSampler);
  p.fReactiveMask = sat(m[REACTIVE]); p.fDisocclusion = sat(m[DISOCCLUSION]);
  p.fShadingChange = sat(m[SHADING_CHANGE]); p.fAccumulation = sat(m[ACCUMULATION]);
  p.fAccumulation *= f32(round(p.fAccumulation * 100.0) > 1.0);
  let E = Exposure();
${native ? `  var lumaHistOut = vec4f(0.0);
  // Fused luma-instability history (formerly fs_luma_instability at the same 1:1 grid): the mask sample m above
  // is the same jittered bilinear sample the separate pass read, and the factor is quantized to its old r16float.
  if (IsUvInside((p.fHrUv + PreviousFrameJitter() / vec2f(PreviousFrameRenderSize())) + p.fMotionVector)) {
    if (sat(m[ACCUMULATION]) > 0.9) {
      let fCurrentFrameLuma = SampleCurrentLuma(p.fLrUv_HwSampler) * E;
      var fLumaHistory = SampleLumaHistory(ClampUv((p.fHrUv + PreviousFrameJitter() / vec2f(PreviousFrameRenderSize())) + p.fMotionVector, PreviousFrameRenderSize(), MaxRenderSize())) * DeltaPreExposure() * E;
      var fLumaInstability = 0.0;
      let fDiffs0 = fCurrentFrameLuma - fLumaHistory[0];
      let fSimilarity0 = MinDividedByMax3(fCurrentFrameLuma, fLumaHistory[0], 1.0);
      var fMaxSimilarity = fSimilarity0;
      if (fSimilarity0 < 1.0) {
        for (var ii = 1; ii <= 3; ii++) {
          let fDiffs1 = fCurrentFrameLuma - fLumaHistory[ii];
          let fSimilarity1 = MinDividedByMax(fCurrentFrameLuma, fLumaHistory[ii]);
          if (sign(fDiffs0) == sign(fDiffs1)) { fMaxSimilarity = max(fMaxSimilarity, fSimilarity1); }
        }
        fLumaInstability = f32(fMaxSimilarity > fSimilarity0);
      }
      fLumaHistory = vec4f(fCurrentFrameLuma, fLumaHistory.x, fLumaHistory.y, fLumaHistory.z) / E;
      lumaHistOut = fLumaHistory;
      var fInst = fLumaInstability * f32(fLumaHistory[3] != 0.0);
      let fVelocityWeight = 1.0 - sat(Get4KVelocity(p.fMotionVector) / 20.0);
      fInst *= fVelocityWeight * (1.0 - p.fDisocclusion) * (1.0 - p.fReactiveMask) * (1.0 - p.fShadingChange);
      p.fLumaInstabilityFactor = roundToF16(fInst);
    } else {
      p.fLumaInstabilityFactor = 0.0;
    }
  } else {
    p.fLumaInstabilityFactor = 0.0;
  }` : `  p.fLumaInstabilityFactor = SampleLumaInstability(ClampUv(p.fHrUv, RenderSize(), MaxRenderSize()));`}
  d.fHistoryWeight = 1.0;
  var xHist = vec3f(0.0);
  if (p.bIsExistingSample && !p.bIsNewSample) {
    // ReprojectHistoryColor
    let h = HistorySample(p.fReprojectedHrUv, PreviousFrameUpscaleSize());
    d.fHistoryColor = RGBToYCoCg(h.rgb * DeltaPreExposure() * E);
    d.fLock = h.w;
    xHist = textureSampleLevel(r_excess_history, s_LinearClamp, p.fReprojectedHrUv, 0.0).rgb * DeltaPreExposure() * E;
  }
  UpdateLockStatus(p, &d);
  // ComputeBaseAccumulationWeight
  d.fHistoryWeight = min(p.fAccumulation, mix(p.fAccumulation, 0.15, sat(max(0.0, p.f4KVelocity * VelocityFactor()) / 0.5)));
  d.fHistoryWeight *= mix(1.0, 0.15, max(p.fReactiveMask, p.fShadingChange * 0.7));
  ComputeUpsampledColorAndWeight(p, &d);
  RectifyHistory(p, &d);
  Accumulate(&d);
  let color = max(d.fHistoryColor / E, vec3f(0.0));
  // the light above the knee: a linear running mean with the resolve's own blend weight. Where this neighbourhood
  // holds less (a light that has moved on), last frame's fades by a quarter a frame rather than at once: a light
  // smaller than a pixel is missed by some jitter positions and must not blink out with them (post.js TAA_FS).
  let xh = min(xHist, max(2.0 * d.fExcessMax, 0.75 * xHist));
  let xo = max(mix(xh, d.fExcess, d.fAlpha), vec3f(0.0)) / E;
${native ? '' : `  // The upscaler scatters locks sparsely. Clear just the ones set.
  if (d.fNewLock != 0.0) { StoreNewLocks(p.iPxHrPos, 0.0); }
`}  var o: AccOut;
  o.history = vec4f(finite3(color), d.fLock);
  o.excess = vec4f(min(finite3(xo), vec3f(6.0e4)), 1.0);
  // The motion of the resolved frame in the engine's convention, for the motion blur, the reflections and next frame's
  // TAA: each pixel's own surface's, from the render pixel the motion blur also reads its depth at (post.js MB_GATHER
  // linZ). (Not the dilated vector the history follows: along an edge that gives the background next to a car the
  // car's stillness with the background's depth, and the blur then leaves a sharp, stepped band of background beside
  // the car, smeared with the car's colour where the neighbourhood's motion drags it over.)
  o.vel = vec4f(-${native ? 'LoadInputMotionVector(p.iPxHrPos)' : 'LoadInputMotionVector(min(vec2i(vec2f(p.iPxHrPos) * vec2f(RenderSize()) / vec2f(UpscaleSize())), RenderSize() - 1))'}, 0.0, 0.0);
${native ? '  o.lumaHist = lumaHistOut;' : ''}
  return o;
}

// ---- pass 8: robust contrast-adaptive sharpening (ffx_fsr3upscaler_rcas.h, ffx_fsr1.h FsrRcasF, FSR_RCAS_DENOISE) ----
// On the exposed history: a negative lobe on the 4 neighbours, as strong as it can be without any channel leaving the
// neighbourhood's [0, 1] range, eased off where the centre looks like noise against the ring. The light above the
// knee joins after (it shows as white whatever the sharpening does).
const FSR_RCAS_LIMIT = 0.25 - (1.0 / 16.0);
fn ffxApproximateReciprocalMedium(v: f32) -> f32 { let b = bitcast<f32>(0x7ef19fffu - bitcast<u32>(v)); return b * (-b * v + 2.0); }
fn FsrRcasLoadF(p: vec2i, fE: f32) -> vec3f {
  // (clamped at the frame's edge; a D3D load there reads zero; tonemapped into [0, 1) so RCAS limiters hold in HDR)
  return Tonemap(max(textureLoad(r_rcas_input, clamp(p, vec2i(0), UpscaleSize() - 1), 0).rgb, vec3f(0.0)) * fE);
}
fn min3(a: f32, b: f32, c: f32) -> f32 { return min(a, min(b, c)); }
fn max3(a: f32, b: f32, c: f32) -> f32 { return max(a, max(b, c)); }
@fragment fn fs_rcas(in: FsOut) -> @location(0) vec4f {
  let sp = vec2i(in.pos.xy);
  let dbg = i32(view.misc2.y + 0.5);
  if (dbg == 9 || dbg == 10) {
    // debug views: 9 = disocclusion (red) / accumulation (green) / shading change (blue), 10 = velocity
    // (read them from the second frame after switching one on: the first frame's input differs from the last one's
    // everywhere, which shows as a change of shading over the whole screen)
    let uv = (vec2f(sp) + 0.5) / vec2f(UpscaleSize());
    let m = SampleDilatedReactiveMasks(uv);
    let mv = LoadDilatedMotionVector(vec2i(uv * vec2f(RenderSize())));
    let c = select(vec3f(m[DISOCCLUSION], m[ACCUMULATION], m[SHADING_CHANGE]), vec3f(min(abs(mv * fsr.upscaleSize) / 16.0, vec2f(1.0)), m[REACTIVE]), dbg == 10);
    return vec4f(c * 0.7 / Exposure(), 1.0);
  }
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
// ffxFsr3UpscalerGetJitterOffset: Halton(2, 3) at (index % phaseCount) + 1, minus 0.5 (render pixels)
function jitterOffset(index, phaseCount) {
  const i = (index % phaseCount) + 1;
  return [halton(i, 2) - 0.5, halton(i, 3) - 0.5];
}

// At 1:1 both kernel biases above are exactly 1. The same 3x3 footprint
// applies to every pixel, independent of its history. Use the actual view
// jitter, since a history reset needn't reset the renderer's frame number.
function nativeKernel(u, jx, jy) {
  for (let i = 0; i < 9; i++) {
    const x = (i % 3 - 1) * (jx < 0 ? -1 : 1) - jx;
    const y = (Math.floor(i / 3) - 1) * (jy < 0 ? -1 : 1) - jy;
    const r2 = x * x + y * y, t = Math.min(4, r2);
    const a = 0.4 * t - 1, b = 0.25 * t - 1;
    u[16 + i * 2] = (25 / 16 * a * a - 9 / 16) * b * b;
    u[17 + i * 2] = Math.exp(-2.3 * r2);
  }
}

class Fsr3 {
  async init() {
    const code = fsrShader(false), nativeCode = fsrShader(true);
    this.code = code;
    this.nativeCode = nativeCode;
    this.excessFormat = gpu.features.has('rg11b10ufloat-renderable') ? 'rg11b10ufloat' : 'rgba16float';
    const fp = (label, entry, targets) => fullscreenPipeline(label, code, targets.map((format) => ({ format })), entry);
    const module = shader('fsr3', FULLSCREEN_VS + '\n' + code);
    [this.pPrepare, this.pScPyr, this.pShading, this.pReact, this.pInstab, this.pUpscale, this.pRcas, this.pNative, this.pReactNative] = await Promise.all([
      fp('fsr3-prepare-inputs', 'fs_prepare_inputs', [MV_FORMAT, 'r32float', 'r16float', 'r16float']),
      computePipeline({ label: 'fsr3-shading-change-pyramid', layout: 'auto', compute: { module, entryPoint: 'cs_shading_change_pyramid' } }),
      fp('fsr3-shading-change', 'fs_shading_change', ['r8unorm', 'r16float']),
      fp('fsr3-prepare-reactivity', 'fs_prepare_reactivity', ['rgba8unorm', 'r8unorm']),
      fp('fsr3-luma-instability', 'fs_luma_instability', ['rgba16float', 'r16float']),
      fp('fsr3-accumulate', 'fs_accumulate', ['rgba16float', this.excessFormat, MV_FORMAT]),
      fp('fsr3-rcas', 'fs_rcas', ['rgba16float']),
      fullscreenPipeline('fsr3-native', nativeCode, ['rgba16float', this.excessFormat, MV_FORMAT, 'rgba16float'].map(format => ({ format })), 'fs_accumulate'),
      fullscreenPipeline('fsr3-react-native', nativeCode, [{ format: 'rgba8unorm' }, { format: 'r8unorm' }], 'fs_prepare_reactivity'),
    ]);
    this.u = new Float32Array(36);
    this.ubo = uniformBuffer('fsr3-u', this.u.byteLength);
    this.frameIndex = 0;
    this.sharpness = 0.35;          // FfxFsr3UpscalerDispatchDescription.sharpness, 0..1 (crisp without amplifying subtle GI/SSR grain)
    this.textures = [];
  }

  // rw, rh: render size; dw, dh: display size. io: { viewUbo, color, velocity, depth, masks, expoBuf, out: [2 views],
  // vel: [2 views] } (the resolved frame and its motion, ping-ponged by the caller's frame parity)
  resize(rw, rh, dw, dh, io) {
    const d = gpu.device;
    // On an internal scale change the history is invalid, but its
    // output-sized allocations are still right. FrameIndex 0 overwrites
    // every history pixel without reprojecting the previous image.
    const keep = this.dw === dw && this.dh === dh && this.outputTextures;
    for (const t of this.textures) if (!keep || !keep.includes(t)) t.destroy();
    this.textures = [];
    const mk = (label, format, w, h, opts) => { const t = texture(label, format, w, h, opts); this.textures.push(t); return t; };
    const view = (t) => t.createView();
    this.rw = rw; this.rh = rh; this.dw = dw; this.dh = dh;
    const hw = Math.max(1, Math.floor(rw / 2)), hh = Math.max(1, Math.floor(rh / 2));
    const dmv = view(mk('fsr3-dilated-mv', MV_FORMAT, rw, rh));
    const ddepth = view(mk('fsr3-dilated-depth', 'r32float', rw, rh));
    const far = view(mk('fsr3-farthest-depth', 'r16float', rw, rh));
    const luma = [0, 1].map((i) => view(mk('fsr3-luma' + i, 'r16float', rw, rh)));
    const farMip1 = view(mk('fsr3-farthest-depth-mip1', 'r16float', hw, hh));
    const spd = mk('fsr3-spd-mips', 'rgba16float', hw, hh, { mips: 3, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING });
    const spdView = spd.createView();
    const spdMip = [0, 1, 2].map((m) => spd.createView({ baseMipLevel: m, mipLevelCount: 1 }));
    const shading = view(mk('fsr3-shading-change', 'r8unorm', hw, hh));
    const rmasks = view(mk('fsr3-dilated-reactive-masks', 'rgba8unorm', rw, rh));
    const accum = [0, 1].map((i) => view(mk('fsr3-accumulation' + i, 'r8unorm', rw, rh)));
    const lumaHist = [0, 1].map((i) => view(mk('fsr3-luma-history' + i, 'rgba16float', rw, rh)));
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
    this.newLocks = native ? null : d.createBuffer({ label: 'fsr3-new-locks', size: Math.max(16, dw * dh * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.textures.push(this.recon);
    if (this.newLocks) this.textures.push(this.newLocks);
    this.v = { dmv, ddepth, far, luma, farMip1, spdView, spdMip, shading, rmasks, accum, lumaHist, instab, hist, excess };
    this.io = io;
    this.frameIndex = 0;
    this._bind();
  }

  destroy() {
    for (const t of this.textures) t.destroy();
    this.textures = [];
    this.outputTextures = null;
    this.recon = null; this.newLocks = null;
    this.v = null; this.groups = null; this.io = null;
    this.rw = 0; this.rh = 0; this.dw = 0; this.dh = 0;
  }

  _bind() {
    const v = this.v, io = this.io;
    if (!v || !io) return;
    const native = this.rw === this.dw && this.rh === this.dh;
    this.pAccum = native ? this.pNative : this.pUpscale;
    this.pReactivity = native ? this.pReactNative : this.pReact;
    const lin = sampler('linear'), pt = sampler('nearest');
    // resources by binding (FSR_WGSL), for frame parity i (current = i, previous = 1 - i)
    const res = (i) => [io.viewUbo, this.ubo, io.expoBuf, lin, io.color, io.velocity, io.depth, io.masks, null, { buffer: this.recon },
      v.dmv, v.ddepth, v.far, v.luma[i], v.luma[1 - i], v.farMip1, v.spdView, v.spdMip[0], v.spdMip[1], v.spdMip[2],
      v.shading, v.accum[1 - i], v.rmasks, v.lumaHist[1 - i], v.instab, { buffer: this.newLocks }, v.hist[1 - i], v.excess[1 - i],
      v.hist[i], v.excess[i], { buffer: this.recon }, pt];
    const g = (p, entry, i) => entryBindGroup(p, p === this.pNative || p === this.pReactNative ? this.nativeCode : this.code, entry, res(i), entry);
    this.groups = [0, 1].map((i) => ({
      prepare: g(this.pPrepare, 'fs_prepare_inputs', i),
      scPyr: g(this.pScPyr, 'cs_shading_change_pyramid', i), shading: g(this.pShading, 'fs_shading_change', i),
      react: g(this.pReactivity, 'fs_prepare_reactivity', i), instab: native ? null : g(this.pInstab, 'fs_luma_instability', i),
      accum: g(this.pAccum, 'fs_accumulate', i), rcas: g(this.pRcas, 'fs_rcas', i),
    }));
  }

  // Per-frame constants (fsr3upscalerDispatch). near: the camera's near plane (inverted infinite depth: view depth =
  // near / d); phases: the jitter sequence length in use; reset: a cut (frame index 0, no history).
  update(near, phases, reset, jx, jy) {
    if (reset) this.frameIndex = 0;
    const u = this.u;
    u[0] = this.rw; u[1] = this.rh; u[2] = this.dw; u[3] = this.dh;
    // setupDeviceDepthToViewSpaceDepthParams, inverted + infinite: d = -1, c = 0 + FLT_EPSILON, e = near
    u[4] = -1.1920929e-7; u[5] = near;
    u[6] = 0; u[7] = 0;
    u[8] = this.frameIndex; u[9] = phases;
    // FsrRcasCon: sharpness 0..1 is remapped to stops of reduction (-2 s + 2), then to a linear scale
    u[10] = 2 ** -(-2 * this.sharpness + 2);
    u[11] = 1; u[12] = 1; u[13] = 1 / 3; u[14] = -1 / 3; u[15] = 1;   // reactiveness, shading change, accumulation, velocity
    if (this.pAccum === this.pNative) nativeKernel(u, jx * 0.5 * this.rw, -jy * 0.5 * this.rh);
    gpu.device.queue.writeBuffer(this.ubo, 0, u);
    this.frameIndex++;
  }

  // Encodes the upscaler; i: the frame parity (which of the ping-ponged targets is this frame's).
  run(enc, i) {
    const G = this.groups[i], v = this.v, io = this.io;
    enc.clearBuffer(this.recon);          // reconstructed previous depth: 0 (inverted depth), every frame
    drawFullscreen(enc, this.pPrepare, [v.dmv, v.ddepth, v.far, v.luma[i]], [G.prepare], 'fsr3-prepare-inputs', [0, 0, 0, 0]);
    {
      const c = enc.beginComputePass({ label: 'fsr3-shading-change-pyramid' });
      c.setPipeline(this.pScPyr); c.setBindGroup(0, G.scPyr);
      c.dispatchWorkgroups(Math.ceil(Math.floor(this.rw / 2) / 16), Math.ceil(Math.floor(this.rh / 2) / 16));
      c.end();
    }
    drawFullscreen(enc, this.pShading, [v.shading, v.farMip1], [G.shading], 'fsr3-shading-change', [0, 0, 0, 0]);
    drawFullscreen(enc, this.pReactivity, [v.rmasks, v.accum[i]], [G.react], 'fsr3-prepare-reactivity', [0, 0, 0, 0]);
    if (this.pAccum === this.pNative) {
      // native 1:1: the accumulate pass writes the luma history itself (fused fs_luma_instability)
      drawFullscreen(enc, this.pAccum, [v.hist[i], v.excess[i], io.vel[i] || io.vel[0], v.lumaHist[i]], [G.accum], 'fsr3-accumulate', [0, 0, 0, 0]);
    } else {
      drawFullscreen(enc, this.pInstab, [v.lumaHist[i], v.instab], [G.instab], 'fsr3-luma-instability', [0, 0, 0, 0]);
      drawFullscreen(enc, this.pAccum, [v.hist[i], v.excess[i], io.vel[i] || io.vel[0]], [G.accum], 'fsr3-accumulate', [0, 0, 0, 0]);
    }
    drawFullscreen(enc, this.pRcas, [io.out[i] || io.out[0]], [G.rcas], 'fsr3-rcas', [0, 0, 0, 1]);
  }
}

export { Fsr3, jitterPhaseCount, jitterOffset };
