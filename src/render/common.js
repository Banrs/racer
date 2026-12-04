// Shared WGSL and layouts for every scene pipeline.
//
// Units are photometric: sunlight in lux, radiance in nits (cd/m^2); exposure is applied at tonemap.
// G-buffer:  RT0 rgba8unorm-srgb  albedo.rgb
//            RT1 rgba16float      octahedral normal.xy, roughness, metallic
//            RT2 rgba8unorm       shading model/255, model parameter, ambient occlusion, emissive code
//            RT3 rg16float        screen-space velocity (uv units, current - previous)
//            depth32float, reversed Z with an infinite far plane (clear 0, compare greater)
import { gpu, sampler } from '../gpu/device.js';

const GBUFFER_FORMATS = ['rgba8unorm-srgb', 'rgba16float', 'rgba8unorm', 'rg16float'];
const DEPTH_FORMAT = 'depth32float';
const HDR_FORMAT = 'rgba16float';
const SHADOW_FORMAT = 'depth32float';

// GRASS shades as foliage but takes little screen-space occlusion. ROAD: asphalt, a two-scale surface (param = the
// share of it that is the tyre-polished tops of the stones, a second, smoother specular lobe over the rough binder).
const MODEL = { LIT: 0, FOLIAGE: 1, CLEARCOAT: 2, GRASS: 3, ROAD: 4 };

// View uniform: mat4s then vec4s only, so the JS side writes plain float offsets.
const VIEW_FLOATS = 112;
const V = {
  viewProj: 0, viewProjNJ: 16, prevViewProjNJ: 32,
  camPos: 48, camRight: 52, camUp: 56, camFwd: 60, size: 64, jitter: 68,
  sunDir: 72, sunColor: 76, fog: 80, wind: 84, misc: 88, misc2: 92, prevDt: 96, pad: 100, outSize: 104, tracks: 108,
};

const WGSL_VIEW = /* wgsl */`
struct View {
  viewProj: mat4x4f,        // jittered
  viewProjNJ: mat4x4f,      // no jitter
  prevViewProjNJ: mat4x4f,  // previous frame, no jitter
  camPos: vec4f,            // xyz, w = time (s)
  camRight: vec4f,          // xyz, w = near plane
  camUp: vec4f,             // xyz, w = frame index
  camFwd: vec4f,            // xyz, w = dt
  size: vec4f,              // w, h, 1/w, 1/h
  jitter: vec4f,            // current xy and previous xy, in NDC units
  sunDir: vec4f,            // unit vector toward the sun, w = sun visibility at camera (0..1)
  sunColor: vec4f,          // direct illuminance at the ground (lux, rgb), w = exposure
  fog: vec4f,               // x = fog density scale, y = height falloff, z = base height, w = unused
  wind: vec4f,              // xy = direction (xz plane), z = strength, w = gust phase
  misc: vec4f,              // x = tan(fovX/2), y = tan(fovY/2), z = rain falling (0..1), w = water on the track (0 dry .. 1 soaked)
  misc2: vec4f,             // x = texture gradient scale (< 1 sharpens mips when upscaling), y = debug mode, z = history reset, w = render scale
  prevDt: vec4f,            // x = the previous frame's dt: motion vectors kept from it scale by camFwd.w / prevDt.x
  pad: vec4f,               // x = shutter
  outSize: vec4f,           // display (post) resolution: w, h, 1/w, 1/h; the scene renders at size and TAA upsamples
  tracks: vec4f,            // wheel-track map (tracks.js): xy = world xz of its corner, z = 1 / span (m), w = 1 when it holds anything
}`;

const WGSL_COMMON = /* wgsl */`
const PI = 3.14159265358979;
// NaN / infinity guards for anything that persists across frames (one bad value would otherwise live forever)
// (exponent 255 overflows to 0 when one is added to it: the same test as a mask compare, but not a pattern a fast-math
// compiler folds away as an fpclass check)
fn finite3(v: vec3f) -> vec3f { return select(v, vec3f(0.0), ((bitcast<vec3u>(v) + vec3u(0x00800000u)) & vec3u(0x7f800000u)) == vec3u(0u)); }
fn finite4(v: vec4f, fb: vec4f) -> vec4f { return select(v, fb, ((bitcast<vec4u>(v) + vec4u(0x00800000u)) & vec4u(0x7f800000u)) == vec4u(0u)); }
// radiance for a 16-bit float target: finite, and below half precision's 65504 (Metal stores anything above as inf)
fn hdr3(v: vec3f) -> vec3f { return min(finite3(v), vec3f(6.0e4)); }
const TAU = 6.28318530717959;
fn sat(x: f32) -> f32 { return clamp(x, 0.0, 1.0); }
fn sat3(x: vec3f) -> vec3f { return clamp(x, vec3f(0.0), vec3f(1.0)); }
fn sq(x: f32) -> f32 { return x * x; }
fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn remap(x: f32, a: f32, b: f32, c: f32, d: f32) -> f32 { let w = b - a; return c + (d - c) * sat((x - a) / select(w, 1e-6, abs(w) < 1e-6)); }

// ---- hashes and noise (no textures) ----
fn hash11(p: f32) -> f32 { var x = fract(p * 0.1031); x *= x + 33.33; x *= x + x; return fract(x); }
fn hash21(p: vec2f) -> f32 { var p3 = fract(vec3f(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
fn hash22(p: vec2f) -> vec2f { var p3 = fract(vec3f(p.xyx) * vec3f(0.1031, 0.1030, 0.0973)); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.xx + p3.yz) * p3.zy); }
fn vnoise2(p: vec2f) -> f32 {
  let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash21(i), hash21(i + vec2f(1.0, 0.0)), u.x), mix(hash21(i + vec2f(0.0, 1.0)), hash21(i + vec2f(1.0, 1.0)), u.x), u.y);
}
// Interleaved gradient noise (Jimenez); stable per pixel, decorrelated per frame via the golden ratio.
fn ign(pix: vec2f, frame: f32) -> f32 {
  let p = pix + 5.588238 * (frame % 64.0);
  return fract(52.9829189 * fract(0.06711056 * p.x + 0.00583715 * p.y));
}
fn hg(c: f32, g: f32) -> f32 { let g2 = g * g; return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5)); }

// ---- packing ----
fn octEncode(n: vec3f) -> vec2f {
  let a = abs(n.x) + abs(n.y) + abs(n.z);
  var o = n.xz / a;
  if (n.y < 0.0) { o = (1.0 - abs(o.yx)) * vec2f(select(-1.0, 1.0, o.x >= 0.0), select(-1.0, 1.0, o.y >= 0.0)); }
  return o;
}
fn octDecode(e: vec2f) -> vec3f {
  var n = vec3f(e.x, 1.0 - abs(e.x) - abs(e.y), e.y);
  let t = max(-n.y, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.z += select(t, -t, n.z >= 0.0);
  return normalize(n);
}
// Emissive is stored as a log2 code: radiance = albedo * 2^(code * 20 - 2) nits, code 0 = none.
fn emissiveEncode(nits: f32) -> f32 { return select(0.0, sat((log2(max(nits, 0.26)) + 2.0) / 20.0), nits > 0.0); }
fn emissiveDecode(code: f32) -> f32 { return select(0.0, exp2(code * 20.0 - 2.0), code > 0.002); }

// ---- normal mapping and coordinate helpers ----
fn ndcToUv(ndc: vec2f) -> vec2f { return ndc * vec2f(0.5, -0.5) + 0.5; }
fn uvToNdc(uv: vec2f) -> vec2f { return vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0); }
fn orthoBasis(N: vec3f) -> mat3x3f {
  let up = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(N.y) > 0.99);
  let T = normalize(cross(up, N));
  return mat3x3f(T, cross(N, T), N);
}
fn sampleCosHemisphere(onb: mat3x3f, u: f32, v: f32) -> vec3f {
  let r = sqrt(u); let ph = TAU * v;
  return onb * vec3f(r * cos(ph), r * sin(ph), sqrt(max(1.0 - u, 0.0)));
}
// Tangent frame from screen-space derivatives (no vertex tangents needed).
fn cotangentFrame(N: vec3f, p: vec3f, uv: vec2f) -> mat3x3f {
  let dp1 = dpdx(p); let dp2 = dpdy(p); let duv1 = dpdx(uv); let duv2 = dpdy(uv);
  let dp2perp = cross(dp2, N); let dp1perp = cross(N, dp1);
  let T = dp2perp * duv1.x + dp1perp * duv2.x;
  let B = dp2perp * duv1.y + dp1perp * duv2.y;
  let invmax = inverseSqrt(max(max(dot(T, T), dot(B, B)), 1e-20));
  return mat3x3f(T * invmax, B * invmax, N);
}
fn prevVelSame(vp: vec2f, v: vec2f, size: vec2f) -> bool {
  let dv = length((vp - v) * size);
  return dv < 2.0 || dv < 0.5 * max(length(v * size), length(vp * size));
}
`;

// Everything a G-buffer fragment shader needs to emit its outputs.
const WGSL_GBUFFER = /* wgsl */`
struct GOut {
  @location(0) albedo: vec4f,
  @location(1) normal: vec4f,
  @location(2) material: vec4f,
  @location(3) velocity: vec2f,
}
struct Surface {
  albedo: vec3f, N: vec3f, roughness: f32, metallic: f32, ao: f32,
  model: f32, param: f32, emissive: f32,   // emissive in nits, tinted by albedo
}
fn surfaceDefault() -> Surface {
  var s: Surface;
  s.albedo = vec3f(0.5); s.N = vec3f(0.0, 1.0, 0.0); s.roughness = 0.8; s.metallic = 0.0; s.ao = 1.0;
  s.model = 0.0; s.param = 0.0; s.emissive = 0.0;
  return s;
}
fn velocityFrom(cur: vec4f, prev: vec4f) -> vec2f {
  let v = (cur.xy / max(cur.w, 1e-4) - prev.xy / max(prev.w, 1e-4)) * vec2f(0.5, -0.5);
  return clamp(finite4(vec4f(v, 0.0, 0.0), vec4f(0.0)).xy, vec2f(-2.0), vec2f(2.0));
}
fn packG(s: Surface, vel: vec2f) -> GOut {
  var o: GOut;
  o.albedo = vec4f(finite3(s.albedo), 1.0);
  let nl = dot(s.N, s.N);
  let n = select(vec3f(0.0, 1.0, 0.0), s.N * inverseSqrt(max(nl, 1e-30)), nl > 1e-20);
  o.normal = vec4f(octEncode(n), clamp(s.roughness, 0.03, 1.0), sat(s.metallic));
  o.material = vec4f(s.model / 255.0, sat(s.param), sat(s.ao), emissiveEncode(s.emissive));
  o.velocity = vel;
  return o;
}`;

// Frame bind group (group 0) for scene pipelines.
const WGSL_FRAME_BINDINGS = /* wgsl */`
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var sampAniso: sampler;      // repeat, anisotropic
@group(0) @binding(2) var sampClamp: sampler;      // clamp, trilinear
@group(0) @binding(3) var noiseTex: texture_2d<f32>;           // tileable: r perlin fbm, g cellular, b fine grain, a ridged
@group(0) @binding(4) var matAlbedo: texture_2d_array<f32>;    // rgb albedo, a height
@group(0) @binding(5) var matNormal: texture_2d_array<f32>;    // rg normal.xy, b roughness, a ao
@group(0) @binding(6) var trackTex: texture_2d<f32>;           // wheel tracks around the camera (tracks.js)
@group(0) @binding(7) var waterTex: texture_2d<f32>;           // the water film's simulated depth around the camera
// What the wheels have left at a point on the ground (see tracks.js): on gravel r, a = the rut; on grass g = pressed
// flat, a = torn; on asphalt r = rubber. Each 0..1; nothing outside the map, fading in over its last few metres.
fn wheelTracks(xz: vec2f) -> vec4f {
  if (fract(view.tracks.w * 0.5) < 0.25) { return vec4f(0.0); }
  let uv = (xz - view.tracks.xy) * view.tracks.z;
  let e = min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y));
  if (e <= 0.0) { return vec4f(0.0); }
  return textureSampleLevel(trackTex, sampClamp, uv, 0.0) * clamp(e * 24.0, 0.0, 1.0);
}
// The water film on a wet road relative to undisturbed: -1 pushed clear by a tyre .. 0 .. above 0 heaped beside it
fn waterShift(xz: vec2f) -> f32 {
  if (view.tracks.w < 1.5) { return 0.0; }
  let uv = (xz - view.tracks.xy) * view.tracks.z;
  let e = min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y));
  if (e <= 0.0) { return 0.0; }
  return textureSampleLevel(waterTex, sampClamp, uv, 0.0).r * clamp(e * 24.0, 0.0, 1.0);
}
`;

let frameLayout = null;
function frameBindGroupLayout() {
  if (frameLayout) return frameLayout;
  const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
  frameLayout = gpu.device.createBindGroupLayout({
    label: 'frame',
    entries: [
      { binding: 0, visibility: VF, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 2, visibility: VF, sampler: { type: 'filtering' } },
      { binding: 3, visibility: VF, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d-array' } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d-array' } },
      { binding: 6, visibility: VF, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
    ],
  });
  return frameLayout;
}
function frameBindGroup(viewBuffer, textures) {
  return gpu.device.createBindGroup({
    label: 'frame',
    layout: frameBindGroupLayout(),
    entries: [
      { binding: 0, resource: { buffer: viewBuffer } },
      { binding: 1, resource: sampler('aniso') },
      { binding: 2, resource: sampler('linear') },
      { binding: 3, resource: textures.noise.createView() },
      { binding: 4, resource: textures.matAlbedo.createView({ dimension: '2d-array' }) },
      { binding: 5, resource: textures.matNormal.createView({ dimension: '2d-array' }) },
      { binding: 6, resource: textures.tracksView },
      { binding: 7, resource: textures.waterView },
    ],
  });
}

// Material-layer helpers shared by terrain and road shaders (need the frame bindings).
const WGSL_LAYERS = /* wgsl */`
struct Lay { c: vec3f, h: f32, n: vec2f, r: f32, ao: f32 }
fn gradK() -> f32 { return select(1.0, view.misc2.x, view.misc2.x > 0.0); }
fn lay(layer: i32, uv: vec2f, gx0: vec2f, gy0: vec2f) -> Lay {
  // (gradients shrink with the render scale: TAA rebuilds display-resolution detail from jittered frames)
  let gx = gx0 * gradK(); let gy = gy0 * gradK();
  let a = textureSampleGrad(matAlbedo, sampAniso, uv, layer, gx, gy);
  let b = textureSampleGrad(matNormal, sampAniso, uv, layer, gx, gy);
  var l: Lay; l.c = a.rgb; l.h = a.a; l.n = b.xy * 2.0 - 1.0; l.r = b.b; l.ao = b.a;
  return l;
}
fn layMix(a: Lay, b: Lay, t: f32) -> Lay {
  var l: Lay; l.c = mix(a.c, b.c, t); l.h = mix(a.h, b.h, t); l.n = mix(a.n, b.n, t); l.r = mix(a.r, b.r, t); l.ao = mix(a.ao, b.ao, t);
  return l;
}
// height-aware blend: the taller texture wins near the transition, so one material appears to sit in the other
fn hblend(a: Lay, b: Lay, t: f32) -> Lay {
  let k = sat((t - 0.5) * 2.2 + 0.5 + (b.h - a.h) * 1.1 * (1.0 - abs(t * 2.0 - 1.0)));
  return layMix(a, b, k);
}
struct Macro { m400: vec4f, m60: vec4f, m9: vec4f }
fn macroNoise(xz: vec2f, gx: vec2f, gy: vec2f) -> Macro {
  var m: Macro;
  m.m400 = textureSampleGrad(noiseTex, sampAniso, xz / 1900.0, gx / 1900.0, gy / 1900.0);
  m.m60 = textureSampleGrad(noiseTex, sampAniso, xz / 233.0 + vec2f(0.37, 0.11), gx / 233.0, gy / 233.0);
  m.m9 = textureSampleGrad(noiseTex, sampAniso, xz / 31.0 + vec2f(0.71, 0.53), gx / 31.0, gy / 31.0);
  return m;
}
// Meadow grass. Terrain and verges call this with the same inputs so they meet without a seam.
// beyond = metres outside the barrier line (negative inside the circuit corridor).
fn meadow(xz: vec2f, gx: vec2f, gy: vec2f, dist: f32, cav: f32, alpine: f32, beyond: f32, m: Macro) -> Lay {
  var grass = lay(3, xz / 2.3, gx / 2.3, gy / 2.3);
  let grassFar = lay(3, xz / 17.0, gx / 17.0, gy / 17.0);
  grass.c = mix(grass.c, grassFar.c, 0.45 * smoothstep(6.0, 60.0, dist));
  var gt = mix(vec3f(0.80, 1.0, 0.70), vec3f(1.25, 1.12, 0.62), sat(m.m60.g * 1.3 - 0.25 + m.m9.r * 0.3 - cav * 1.5));
  gt = mix(gt, vec3f(1.45, 1.22, 0.7), alpine * 0.7);
  gt *= 0.82 + 0.36 * m.m9.a;
  grass.c *= gt;
  let mown = 1.0 - smoothstep(4.0, 9.0, beyond);
  grass.c = mix(grass.c, grass.c * vec3f(1.05, 1.12, 0.86), mown * 0.6);
  return grass;
}`;

// Standard static vertex: position f32x3, normal snorm16x4, uv f32x2, colour unorm8x4  (32 bytes).
const VERTEX_STRIDE = 32;
const VERTEX_LAYOUT = {
  arrayStride: VERTEX_STRIDE,
  attributes: [
    { shaderLocation: 0, offset: 0, format: 'float32x3' },
    { shaderLocation: 1, offset: 12, format: 'snorm16x4' },
    { shaderLocation: 2, offset: 20, format: 'float32x2' },
    { shaderLocation: 3, offset: 28, format: 'unorm8x4' },
  ],
};

// Common state for the scene pass kinds.
function gbufferTargets() { return GBUFFER_FORMATS.map((format) => ({ format })); }
function transparentTargets() {
  return [
    { format: HDR_FORMAT, blend: { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'zero', dstFactor: 'one' } } },
    { format: GBUFFER_FORMATS[3], blend: { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'zero', dstFactor: 'one' } } },
  ];
}
const DEPTH_MAIN = { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'greater' };
const DEPTH_READ = { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: 'greater' };
function depthShadow(bias = 2, slope = 2.0) {
  return { format: SHADOW_FORMAT, depthWriteEnabled: true, depthCompare: 'less', depthBias: bias, depthBiasSlopeScale: slope, depthBiasClamp: 0 };
}
function shadowPrimitive(cullMode = 'none') {
  const p = { topology: 'triangle-list', cullMode };
  if (gpu.features.has('depth-clip-control')) p.unclippedDepth = true;
  return p;
}

// Physically based BRDF and split-sum IBL helpers (shared by lighting, SSR, volumetrics, particles, rain).
const WGSL_BRDF = /* wgsl */`
fn D_GGX(nh: f32, a: f32) -> f32 { let a2 = a * a; let d = nh * nh * (a2 - 1.0) + 1.0; return a2 / (PI * d * d + 1e-7); }
fn V_Smith(nv: f32, nl: f32, a: f32) -> f32 {
  let a2 = a * a;
  return 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2) + 1e-5);
}
fn F_Schlick(f0: vec3f, vh: f32) -> vec3f { let m = sat(1.0 - vh); let f = m * m * m * m * m; return f0 + (vec3f(1.0) - f0) * f; }
fn F_Schlick1(f0: f32, vh: f32) -> f32 { let m = sat(1.0 - vh); return f0 + (1.0 - f0) * (m * m * m * m * m); }
// split-sum environment BRDF, analytic fit (B. Karis)
fn envBRDF(f0: vec3f, rough: f32, nv: f32) -> vec3f {
  let c0 = vec4f(-1.0, -0.0275, -0.572, 0.022); let c1 = vec4f(1.0, 0.0425, 1.04, -0.04);
  let r = rough * c0 + c1;
  let a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
  let ab = vec2f(-1.04, 1.04) * a004 + r.zw;
  return f0 * ab.x + vec3f(ab.y);
}
fn specOcclusion(nv: f32, ao: f32, rough: f32) -> f32 { return sat(pow(nv + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao); }
`;

// View-ray reconstruction and temporal reprojection snippets (expect `view: View`; WGSL_TEMPORAL also expects `velTex`).
const WGSL_VIEW_RAY = /* wgsl */`
fn viewRayUV(uv: vec2f, jitter: vec2f) -> vec3f {
  let ndc = uvToNdc(uv) - jitter;
  return view.camRight.xyz * ndc.x * view.misc.x + view.camUp.xyz * ndc.y * view.misc.y + view.camFwd.xyz;
}
fn viewRay(uv: vec2f) -> vec3f { return viewRayUV(uv, view.jitter.xy); }`;

const WGSL_TEMPORAL = /* wgsl */`
fn dtScale60() -> f32 { return clamp((1.0 / 60.0) / max(view.camFwd.w, 1e-4), 0.25, 4.0); }
fn prevDtScale() -> f32 { return clamp(view.camFwd.w / max(view.prevDt.x, 1e-4), 0.25, 4.0); }
struct Reproj { pq: vec2i, puv: vec2f, speed: f32, valid: bool }
fn reprojectPixel(q: vec2i, od: vec2i, scale: i32) -> Reproj {
  let full = vec2i(view.size.xy);
  let vel = textureLoad(velTex, min(q * scale, full - 1), 0).xy;
  let puv = (vec2f(q) + 0.5) / vec2f(od) - vel;
  let pq = vec2i(floor(puv * vec2f(od)));
  let valid = all(puv > vec2f(0.0)) && all(puv < vec2f(1.0)) && all(pq >= vec2i(0)) && all(pq < od);
  return Reproj(pq, puv, length(vel * view.size.xy), valid);
}
// The view depth the surface at pixel q (view depth z now) had in the previous frame, for testing a history texel's
// stored depth. A point standing still moves on screen as the camera alone moves it: then its old depth follows from
// the previous camera. Anything else (a car) is taken at today's depth: cars move with the chase camera, and the
// tolerance covers the rest. (A speed-scaled tolerance instead lets the car's history pass for the road beside it.)
fn prevDepth(q: vec2i, od: vec2i, z: f32, scale: i32) -> f32 {
  let full = vec2i(view.size.xy);
  let vel = textureLoad(velTex, min(q * scale, full - 1), 0).xy;
  let uv = (vec2f(q) + 0.5) / vec2f(od);
  let ndc = uvToNdc(uv);
  let dir = view.camRight.xyz * ndc.x * view.misc.x + view.camUp.xyz * ndc.y * view.misc.y + view.camFwd.xyz;
  let pc = view.prevViewProjNJ * vec4f(view.camPos.xyz + dir * z, 1.0);
  if (pc.w <= 0.0) { return z; }
  let pu = ndcToUv(pc.xy / pc.w);
  let still = length((uv - pu - vel) * view.size.xy) < 1.5 + 0.1 * length(vel * view.size.xy);
  return select(z, pc.w, still);
}`;

// ---- shared pass helpers ----
function halton(i, b) { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; }

export { GBUFFER_FORMATS, DEPTH_FORMAT, HDR_FORMAT, SHADOW_FORMAT, MODEL, VIEW_FLOATS, V, WGSL_VIEW, WGSL_COMMON, WGSL_GBUFFER, WGSL_FRAME_BINDINGS, frameBindGroupLayout, frameBindGroup, WGSL_LAYERS, VERTEX_LAYOUT, gbufferTargets, transparentTargets, DEPTH_MAIN, DEPTH_READ, depthShadow, shadowPrimitive, WGSL_BRDF, WGSL_VIEW_RAY, WGSL_TEMPORAL, halton };
