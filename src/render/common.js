// Shared WGSL and layouts for every scene pipeline.
//
// Units are photometric: sunlight in lux, radiance in nits (cd/m^2); exposure is applied at tonemap.
// G-buffer:  RT0 rgba8unorm-srgb  albedo.rgb
//            RT1 rgba16float      octahedral normal.xy, roughness, metallic
//            RT2 rgba8unorm       shading model/255, model parameter, ambient occlusion, emissive code
//            RT3 rg16float        screen-space velocity (uv units, current - previous)
//            depth32float, reversed Z with an infinite far plane (clear 0, compare greater)
import { gpu, unscoped, sampler, dataTexture, vertexBuffer, indexBuffer } from '../gpu/device.js';
import { SURFACES } from './materials.js';

const GBUFFER_FORMATS = ['rgba8unorm-srgb', 'rgba16float', 'rgba8unorm', 'rg16float'];
const DEPTH_FORMAT = 'depth32float';
const HDR_FORMAT = 'rgba16float';
const SHADOW_FORMAT = 'depth32float';

// GRASS shades as foliage but takes little screen-space occlusion. ROAD: asphalt, a two-scale surface (param = the
// share of it that is the tyre-polished tops of the stones, a second, smoother specular lobe over the rough binder).
// LIT ground: its param is the share of the sun its own relief keeps from it, times this (above: bark, lighting.js)
const RELIEF_SHADE = 0.44;
const MODEL = { LIT: 0, FOLIAGE: 1, CLEARCOAT: 2, GRASS: 3, ROAD: 4, SOFFIT: 5, REFLECTOR: 6 };

// View uniform: mat4s then vec4s only, so the JS side writes plain float offsets.
const VIEW_FLOATS = 132;
// The rain occlusion map (renderer.js): the venue's top surfaces seen from straight above, as depth below RAIN_TOP over RAIN_RANGE (m).
const RAIN_TOP = 1500, RAIN_RANGE = 2000;
const V = {
  viewProj: 0, viewProjNJ: 16, prevViewProjNJ: 32,
  camPos: 48, camRight: 52, camUp: 56, camFwd: 60, size: 64, jitter: 68,
  sunDir: 72, sunColor: 76, fog: 80, wind: 84, misc: 88, misc2: 92, prevDt: 96, pad: 100, outSize: 104, tracks: 108, rain: 112, preExp: 116, venue: 120, follow: 124, shift: 128,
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
  jitter: vec4f,            // xy = what a view ray takes off the ndc: this frame's jitter, plus an off-axis view's shift; zw = previous jitter
  sunDir: vec4f,            // unit vector toward the sun, w = sun visibility at camera (0..1)
  sunColor: vec4f,          // direct illuminance at the ground (lux, rgb), w = exposure
  fog: vec4f,               // x = fog density scale, y = height falloff, z = base height, w = sine of the sun's elevation
  wind: vec4f,              // xy = direction (xz plane), z = strength, w = gust phase
  misc: vec4f,              // x = tan(fovX/2), y = tan(fovY/2), z = rain falling (0..1), w = water on the track (0 dry .. 1 soaked)
  misc2: vec4f,             // x = texture gradient scale (< 1 sharpens mips when upscaling), y = pixels per traced reflection (1 or 2; 0: none, ssr.js), z = 1 on a cut (a step of the render scale is none), w = render scale
  prevDt: vec4f,            // x = the previous frame's dt: motion vectors kept from it scale by camFwd.w / prevDt.x;
                            // y = the flag the marshal posts' light panels show (0 green, 1 yellow); z = lightning:
                            // the illuminance its lit cloud puts on the ground (lux), w = its bearing (rad, +x to +z)
  pad: vec4f,               // x = shutter, y = 1 when the light (sunDir, sunColor) is the moon's, w = 1 in a shadow cascade
                            // that leaves tree crowns to the next one (shadows.js), z = 1 in a mirror's
                            // view (mirrors.js: no screen-space passes, froxels or traced clouds of its own)
  outSize: vec4f,           // display (post) resolution: w, h, 1/w, 1/h; the scene renders at size and TAA upsamples
  tracks: vec4f,            // wheel-track map (tracks.js): xy = world xz of its corner, z = 1 / span (m), w = 1 when it holds anything
  rain: vec4f,              // rain occlusion map: xy = world xz of its corner, z = 1 / size (m), w = 1 when rendered
  preExp: vec4f,            // pre-exposure of the HDR targets (hdr3): x = this frame's, y = last frame's, z = x / y, w = 1 / y
  venue: vec4f,             // x = the LED boards' luminance at full white (nits; 0 when switched off: printed panels), y = rainfall (mm/h), z = max traced roughness, w = motion shutter (60 Hz frames)
  follow: vec4f,            // xyz = unit direction from the chase camera to the car, w = distance (zero for other views)
  shift: vec4f,             // xy = an off-axis view's frustum shift in NDC (mirrors.js), which jitter.xy also holds; zero elsewhere
}
// A chase camera sits inside its own car's wake, where the car would be all but hidden. The spray is thinned along the line
// of sight to the car's body only: the tyres' trails, the white road behind it and all that is ahead keep all their water.
fn chaseWater(rel: vec3f, follow: vec4f) -> f32 {
  if (follow.w <= 0.0) { return 1.0; }
  let t = dot(rel, follow.xyz);
  let side = rel - follow.xyz * t;
  let plume = (1.0 - smoothstep(0.05, 0.7, dot(side, side))) * (1.0 - smoothstep(follow.w - 3.3, follow.w - 0.45, t));
  return 1.0 - 0.7 * plume;
}`;

const WGSL_COMMON = /* wgsl */`
const PI = 3.14159265358979;
// Clear-coated paint (G-buffer material: model r, coat g) reflects through its coat, traced at COAT_ROUGH.
const COAT_ROUGH = 0.045;
fn coatedMat(m: vec4f) -> bool { return i32(m.r * 255.0 + 0.5) == ${MODEL.CLEARCOAT} && m.g > 0.3; }
// NaN / infinity guards for anything that persists across frames (one bad value would otherwise live forever)
// (exponent 255 overflows to 0 when one is added to it: the same test as a mask compare, but not a pattern a fast-math
// compiler folds away as an fpclass check)
fn finite3(v: vec3f) -> vec3f { return select(v, vec3f(0.0), ((bitcast<vec3u>(v) + vec3u(0x00800000u)) & vec3u(0x7f800000u)) == vec3u(0u)); }
fn finite4(v: vec4f, fb: vec4f) -> vec4f { return select(v, fb, ((bitcast<vec4u>(v) + vec4u(0x00800000u)) & vec4u(0x7f800000u)) == vec4u(0u)); }
// radiance for a 16-bit float target: finite, and below half precision's 65504 (Metal stores anything above as inf).
// The scene's HDR targets (lit, hdr, the TAA history and the post chain after it) hold radiance pre-exposed, times
// view.preExp.x (renderer.js), as Unreal's PreExposure does (Unreal Engine 4.25 documentation, "Pre-Exposure"): in
// nits, a 16-bit float holds nothing above 65504, which clipped the sun's disc (1.6e9 nits) and a floodlight's face
// to a few stops above white and took their glare and ghosts with them. Scaled near the image's own exposure, the same
// 16 bits span the night sky's 1e-4 nits and the sun alike. Writers pass hdr3(radiance * view.preExp.x); a reader of
// last frame's target divides by view.preExp.y (or scales by preExp.z to this frame's).
fn hdr3(v: vec3f) -> vec3f { return min(finite3(v), vec3f(6.0e4)); }
// the same for radiance in nits with an alpha (the clouds): too bright a colour keeps its hue
fn half4(v: vec4f, fb: vec4f) -> vec4f { let c = finite4(v, fb); return vec4f(c.rgb * min(1.0, 5.0e4 / max(max(c.r, max(c.g, c.b)), 1e-9)), c.a); }
const TAU = 6.28318530717959;
fn sat(x: f32) -> f32 { return clamp(x, 0.0, 1.0); }
fn sq(x: f32) -> f32 { return x * x; }
fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
// YCoCg, the space the temporal passes blend and clip history in
fn RGBToYCoCg(c: vec3f) -> vec3f { return vec3f(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b); }
fn YCoCgToRGB(c: vec3f) -> vec3f { return vec3f(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }
fn hasSun(e: vec3f, moon: f32) -> bool { return luma(e) > select(0.5, 1e-4, moon > 0.5); }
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
// Temporally-stable 4x4 ordered Bayer threshold in (0, 1) — prevents animated FSR/TAA fizz on dithered cutouts & LOD fades.
fn bayer4(p: vec2f) -> f32 {
  let q = vec2u(p) & vec2u(3u);
  let x = q.x ^ q.y;
  let b = ((x & 1u) << 3u) | ((q.y & 1u) << 2u) | (x & 2u) | ((q.y & 2u) >> 1u);
  return (f32(b) + 0.5) / 16.0;
}
// Dithered LOD cross-fade (render/carlod.js): share > 0 keeps incoming pixels, share < 0 keeps complementary outgoing pixels,
// 0 = no fade. Uses static bayer4 so FSR 3.1 resolves crisp transitions without animated speckle.
fn lodFadeKeep(pix: vec2f, share: f32) -> bool {
  if (share == 0.0) { return true; }
  let n = bayer4(pix);
  return select(n >= -share, (n < share), (share > 0.0));
}
// Two-dimensional spatiotemporal blue noise: per pixel an R2 additive recurrence over frames (Roberts 2018: low
// discrepancy over time) offset by a spatial pattern (Cranley-Patterson rotation).
// - ldNoise2: textureless fallback (for shaders at texture limits); uses decorrelated R2-hashed spatial offset
//   instead of transposed 1D IGN so quarter-res grids avoid diagonal striations.
// - WGSL_BLUE_NOISE / blueNoise2: true 64x64 tileable Void-and-Cluster 2D blue-noise texture + R2 temporal shift.
fn ldNoise2(pix: vec2f, frame: f32) -> vec2f {
  let k = f32(u32(max(frame, 0.0)) & 4095u);
  let s = vec2f(ign(pix, 0.0), ign(vec2f(pix.x * 0.71 + pix.y * 1.37 + 19.0, pix.y * 0.63 - pix.x * 1.19 + 47.0), 0.0));
  return fract(s + k * vec2f(0.7548776662, 0.5698402910));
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
// Screen-space motion (uv units) between two clip positions.
fn velocityFrom(cur: vec4f, prev: vec4f) -> vec2f {
  let v = (cur.xy / max(cur.w, 1e-4) - prev.xy / max(prev.w, 1e-4)) * vec2f(0.5, -0.5);
  return clamp(finite4(vec4f(v, 0.0, 0.0), vec4f(0.0)).xy, vec2f(-2.0), vec2f(2.0));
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
// The rasterizer already gives us the current pixel centre. Remove its
// projection jitter and carry only the previous clip x, y and w from the
// vertex shader, including previous-frame wind and suspension movement.
// (An off-axis view's shift stays in: the previous position has it too.)
fn pixelVelocity(pos: vec4f, prev: vec3f) -> vec2f {
  let ndc = uvToNdc(pos.xy * view.size.zw) - view.jitter.xy + view.shift.xy;
  return velocityFrom(vec4f(ndc, 0.0, 1.0), vec4f(prev.xy, 0.0, prev.z));
}
// Specular anti-aliasing (Tokuyoshi & Kaplanyan 2019): the GGX lobe widened by the variance of the shading normal
// across the pixel. Use the larger directional variance, as in Afterlight, so
// normal-mapped detail smaller than a pixel (asphalt aggregate, gravel, brushed metal, foliage) reads as the rougher
// surface it averages to instead of glinting pixel by pixel and crawling in motion. (Derivatives taken in whatever
// control flow the material branch left; a quad straddling two materials gets a little extra roughness at most.)
@diagnostic(off, derivative_uniformity)
fn specAA(n: vec3f, r: f32) -> f32 {
  let dx = dpdx(n); let dy = dpdy(n);
  let variance = max(dot(dx, dx), dot(dy, dy));
  let a2 = r * r * r * r + min(0.099 * variance, 0.066);
  return sqrt(sqrt(min(a2, 1.0)));
}
fn packG(s: Surface, vel: vec2f) -> GOut {
  var o: GOut;
  o.albedo = vec4f(finite3(s.albedo), 1.0);
  let nl = dot(s.N, s.N);
  let n = select(vec3f(0.0, 1.0, 0.0), s.N * inverseSqrt(max(nl, 1e-30)), nl > 1e-20);
  // (the road has widened its own lobe: roadmesh.js)
  let lobe = select(specAA(n, s.roughness), s.roughness, s.model == ${MODEL.ROAD}.0);
  o.normal = vec4f(octEncode(n), clamp(lobe, 0.03, 1.0), sat(s.metallic));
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
@group(0) @binding(8) var rainOcc: texture_depth_2d;           // the venue's top surfaces from above (see View.rain)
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

let frameLayout = null, frameLayoutDev = null;
function frameBindGroupLayout() {
  if (frameLayout && frameLayoutDev === gpu.device) return frameLayout;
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
      { binding: 8, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth', viewDimension: '2d' } },
    ],
  });
  frameLayoutDev = gpu.device;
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
      { binding: 3, resource: textures.noiseView },
      { binding: 4, resource: textures.albedoArrayView },
      { binding: 5, resource: textures.normalArrayView },
      { binding: 6, resource: textures.tracksView },
      { binding: 7, resource: textures.waterView },
      { binding: 8, resource: textures.rainOccView },
    ],
  });
}

// Rain on a surface (needs the frame bindings and the G-buffer chunk). Lagarde 2012, "Water drop 2: rendering wet
// surfaces", after Lekner & Dorf 1988: a porous material (rough dielectrics: concrete, soil, bark, paint gone chalky)
// soaks up water, and light trapped in the water filling its pores by total internal reflection darkens it to about
// half; any surface, porous or sealed, gathers a film of water over its roughness, more on flat ground than on a wall
// it drains from. Wet foliage darkens a little and takes a sheen. What stands above a surface keeps it dry: the rain
// occlusion map holds the venue's top surfaces seen from straight above (a roof, a stand, the pit building); a wall is
// tested a metre and a half out from its face, where the rain falls past it. Undersides stay dry.
const WGSL_RAIN_EXPOSURE = /* wgsl */`
fn rainExposure(p: vec3f, N: vec3f) -> f32 {
  if (view.rain.w < 0.5) { return 1.0; }
  let q = p + vec3f(N.x, 0.0, N.z) * 1.6;
  let uv = (q.xz - view.rain.xy) * view.rain.z;
  if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0))) { return 1.0; }
  let dim = vec2i(textureDimensions(rainOcc));
  let c = uv * vec2f(dim) - 0.5; let i = vec2i(floor(c)); let f = fract(c);
  var s = 0.0;
  for (var k = 0; k < 4; k++) {
    let o = vec2i(k & 1, k >> 1);
    let top = ${RAIN_TOP}.0 - textureLoad(rainOcc, clamp(i + o, vec2i(0), dim - 1), 0) * ${RAIN_RANGE}.0;
    let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
    s += w * smoothstep(-1.5, -0.4, q.y - top);          // (bilinear over the test: a soft line under an eave)
  }
  return s;
}
`;
const WGSL_WET = /* wgsl */`
${WGSL_RAIN_EXPOSURE}
fn wetAmount(s: Surface, p: vec3f, occluded: bool) -> f32 {
  if (view.misc.w <= 0.001 || s.emissive > 0.0) { return 0.0; }
  var wet = view.misc.w * smoothstep(-0.35, 0.1, s.N.y);
  if (occluded && wet > 0.0) { wet *= rainExposure(p, s.N); }
  return wet;
}
fn wetSurface(s0: Surface, wet: f32) -> Surface {
  var s = s0;
  if (wet <= 0.001) { return s; }
  if (s.model == ${MODEL.FOLIAGE}.0 || s.model == ${MODEL.GRASS}.0) {
    // a film of water on a leaf is a smooth dielectric skin over the waxy cuticle: the sheen of a wet leaf is that
    // of water, a lobe about as narrow as roughness 0.2 (Bousquet et al. 2005, specular reflection of leaves)
    // Blades of grass stand upright and turn every way: with the ground's normal, which they shade by, and a lobe that
    // narrow, a bank seen edge-on mirrored the sky and stood white as if in frost.
    s.albedo *= mix(1.0, 0.8, wet);
    s.roughness = mix(s.roughness, min(s.roughness, select(0.2, 0.55, s.model == ${MODEL.GRASS}.0)), wet);
    return s;
  }
  let porous = (1.0 - s.metallic) * smoothstep(0.3, 0.75, s.roughness);
  s.albedo *= mix(1.0, 0.5, porous * wet);
  let film = wet * mix(0.6, 1.0, smoothstep(0.4, 0.9, s.N.y));
  // (a porous wall drinks its film and what is left follows every grain: only on ground that lies flat does it begin to gloss)
  s.roughness = mix(s.roughness, mix(0.06, mix(0.46, 0.26, smoothstep(0.4, 0.9, s.N.y)), porous), film * mix(1.0, 0.75, porous));
  return s;
}
fn wetten(s0: Surface, p: vec3f, occluded: bool) -> Surface { return wetSurface(s0, wetAmount(s0, p, occluded)); }`;

// Standing water rain rings shared by ground shaders (road, terrain, venue paving).
// Needs WGSL_VIEW, WGSL_COMMON (hash22) and, for wettenPooled, WGSL_WET.
// Collision packets cover the wet surface within 14 m of the eye.
// A 32 m torus, in quarter-metre cells, is large enough to have no
// duplicates in the active disc. One 32-bit winner per cell (64 KiB).
const RAIN_HIT_BYTES = 128 * 128 * 4;
const WGSL_RAIN_HITS = /* wgsl */`
fn hitIndex(cell: vec2i) -> u32 {
  let c = vec2u(cell) & vec2u(127u);
  return c.x + 128u * c.y;
}
const HIT_LIFE = 0.375;
`;

const WGSL_RAIN_RINGS = /* wgsl */`
// Finite-depth capillary/gravity packets. Their envelope travels at dω/dk,
// independently of the crests at ω/k. Approximate the depth in metres from
// the local fill. Integrate unresolved slopes into roughness below.
fn ringSlope(d: vec2f, k: f32, age: f32, depth: f32, dx: vec2f, dy: vec2f) -> vec2f {
  let r = length(d);
  let sigma = 7.28e-5 * k * k;
  let th = tanh(k * depth);
  let omega = sqrt((9.81 + sigma) * k * th);
  let groupSpeed = 0.5 * omega * ((9.81 + 3.0 * sigma) / ((9.81 + sigma) * k) + depth * (1.0 - th * th) / th);
  let spread = 2.9 / k + age * 0.034;
  let x = (r - age * groupSpeed) / spread;
  // Filter along the wave's direction, preserving cross-road crests.
  let radial = d / max(r, 0.002);
  let projected = vec2f(dot(radial, dx), dot(radial, dy));
  let packet = exp(-0.5 * x * x - age * (5.4 + 2e-6 * k * k) - 0.10 * k * k * dot(projected, projected));
  return radial * (cos(k * r - omega * age) * packet * smoothstep(0.0, 0.009, age));
}
fn rainRings(p: vec2f, px: f32, fill: f32, dx: vec2f, dy: vec2f) -> vec2f {
  let narrow = min(length(dx), length(dy));
  if (narrow >= 0.018 || px > 0.13) { return vec2f(0.0); }
  let depth = mix(0.00028, 0.0038, fill);
  var n = vec2f(0.0);
  for (var l = 0; l < 2; l++) {
    let scale = select(0.215, 0.345, l == 1);
    let q = p / scale + vec2f(f32(l) * 17.3, f32(l) * 9.1);
    let c = floor(q);
    let h = hash22(c + f32(l) * 31.0);
    let period = mix(0.23, 0.44, h.x);
    let life = view.camPos.w / period + h.y;
    let age = fract(life) * period;
    let centre = 0.31 + 0.38 * hash22(c * 1.7 + floor(life) * 13.1);
    let d = (fract(q) - centre) * scale;
    let r = length(d);
    let k = select(461.0, 236.0, l == 1);
    let fade = (1.0 - smoothstep(0.23, 0.307, r / scale)) * (1.0 - smoothstep(0.73, 1.0, fract(life)));
    n += fade * ringSlope(d, k, age, depth, dx, dy);
  }
  return n * mix(0.053, 0.158, fill) * (1.0 - smoothstep(0.009, 0.018, narrow)) * (1.0 - smoothstep(0.052, 0.13, px));
}
fn rainRuffle(rough: f32, rain: f32, px: f32) -> f32 {
  return mix(rough, max(rough, 0.12), rain * smoothstep(0.003, 0.013, px));
}
`;

const WGSL_PUDDLES = /* wgsl */`
${WGSL_RAIN_RINGS}
// Standing water (Lagarde 2013, "Water drop 3b: physically based wet surfaces"): rain fills a surface's relief from
// the bottom up. On level ground the water first lies in the grooves between grains, where the relief shows through
// a flattened, glossier surface, then closes over them into a puddle: a still sheet with the ground's own normal (Ng)
// and the roughness of water over the soaked ground. h: the relief height at the pixel (0..1, the layer's height
// map); pool: how much water the spot gathers (0 where it drains, 1 in a hollow on level ground). turf: the share of
// the ground under grass or a canopy, whose surface is a tangle of wet blades and needles at every angle rather than
// a film over a grain: it darkens as foliage does and keeps its roughness (no mirror sheet over a wet meadow).
// Falling rain rings the open water (px: the pixel's footprint in metres).
fn wettenPooled(s0: Surface, p: vec3f, h: f32, pool: f32, Ng: vec3f, turf: f32, px: f32) -> Surface {
  let wet = wetAmount(s0, p, true);
  var s = wetSurface(s0, wet);
  s.albedo = mix(s.albedo, s0.albedo * mix(1.0, 0.8, wet), turf);
  s.roughness = mix(s.roughness, mix(s0.roughness, min(s0.roughness, 0.8), wet), turf);
  let lvl = wet * pool * smoothstep(0.94, 0.985, Ng.y) * 1.15;
  let sheet = smoothstep(h - 0.02, h + 0.06, lvl);
  if (lvl > 0.001) {
    let groove = smoothstep(h - 0.3, h, lvl);
    s.N = normalize(mix(s.N, Ng, max(groove * 0.5, sheet)));
    s.roughness = mix(mix(s.roughness, min(s.roughness, 0.1), groove), 0.02, sheet);
  }
  let rain = view.misc.z * sheet;
  if (rain <= 0.01) { return s; }
  let rr = rainRings(p.xz, px, sheet, vec2f(px, 0.0), vec2f(0.0, px)) * rain;
  s.N = normalize(s.N + vec3f(rr.x, 0.0, rr.y));
  s.roughness = rainRuffle(s.roughness, rain, px);
  return s;
}`;

// The sward: what the grass at a place is like. The ground, the verge's blades and the meadow's all ask this, so that a
// tuft stands on turf of its own colour and the clumps the ground shows are the clumps that stand on it.
//   n60, n9, n2: the tiling noise read at xz / 233, / 31 and / 9.1 m (macroNoise, meadow): moisture that drifts over a
//   slope, patches some 4 m across, and clumps of a metre with tussocks of a third of one.
// c: albedo, h: the clumps' height 0 .. 1, dry: how much of it has gone to straw. The colours are measured ones (linear,
// red green blue): a dense ryegrass sward in June about 0.05 0.09 0.03, a grazed or rough one 0.08 0.10 0.04, cured
// grass 0.16 0.13 0.07. A stretch of grass is far more even in colour than in height: what the eye reads as pattern on
// a real bank is the shade between the clumps, not a change of hue.
const WGSL_SWARD = /* wgsl */`
struct Sward { c: vec3f, h: f32, dry: f32 }
const GRASS_MEAN = vec3f(0.066, 0.092, 0.048);              // (mean albedo of the GRASS material)
fn swardAt(n60: vec4f, n9: vec4f, n2: vec4f, cav: f32, mown: f32) -> Sward {
  var s: Sward;
  let moist = sat(0.5 + (n60.r - 0.5) * 1.7 + (n9.r - 0.5) * 0.7 + cav * 1.2);
  let clump = (n2.r - 0.5) * 2.4 + (n9.r - 0.5) * 1.1;
  s.h = sat(0.5 + clump + (0.38 - n2.g) * 0.55);
  // broad-leaved grasses in the damp and the hollows, finer and paler ones where it dries out
  let broad = sat(moist * 0.75 + (n2.r - 0.5) * 1.5 + 0.1);
  var c = mix(vec3f(0.079, 0.099, 0.036), vec3f(0.046, 0.077, 0.024), broad);
  s.dry = smoothstep(0.5, 1.0, (1.0 - moist) * 0.75 + n2.g * 0.35 + (n9.g - 0.39) * 0.3) * (1.0 - 0.75 * mown);
  c = mix(c, vec3f(0.152, 0.128, 0.066), s.dry * 0.6);
  c = mix(c, vec3f(0.056, 0.09, 0.028), mown * 0.55);
  // the clumps' own shade: their feet dark, their heads in the light
  s.c = c * mix(0.68 + 0.6 * s.h, 0.9 + 0.2 * s.h, mown);
  return s;
}`;

// Material-layer helpers shared by terrain and road shaders (need the frame bindings).
const GRASS = SURFACES.findIndex((s) => s.key === 'GRASS'), GRASS_M = SURFACES[GRASS].metres, BLADES = SURFACES.findIndex((s) => s.key === 'BLADES');
const WGSL_LAYERS = /* wgsl */`
${WGSL_SWARD}
// s: the share of the sun that the material's own relief keeps from the point
struct Lay { c: vec3f, h: f32, n: vec2f, r: f32, ao: f32, s: f32 }
fn gradK() -> f32 { return select(1.0, view.misc2.x, view.misc2.x > 0.0); }
fn lay(layer: i32, uv: vec2f, gx0: vec2f, gy0: vec2f) -> Lay {
  // (gradients shrink with the render scale: TAA rebuilds display-resolution detail from jittered frames)
  let gx = gx0 * gradK(); let gy = gy0 * gradK();
  let a = textureSampleGrad(matAlbedo, sampAniso, uv, layer, gx, gy);
  let b = textureSampleGrad(matNormal, sampAniso, uv, layer, gx, gy);
  var l: Lay; l.c = a.rgb; l.h = a.a; l.n = b.xy * 2.0 - 1.0; l.r = b.b; l.ao = b.a; l.s = 0.0;
  return l;
}
fn layMix(a: Lay, b: Lay, t: f32) -> Lay {
  var l: Lay; l.c = mix(a.c, b.c, t); l.h = mix(a.h, b.h, t); l.n = mix(a.n, b.n, t); l.r = mix(a.r, b.r, t); l.ao = mix(a.ao, b.ao, t); l.s = mix(a.s, b.s, t);
  return l;
}
// height-aware blend: the taller texture wins near the transition, so one material appears to sit in the other
fn hblend(a: Lay, b: Lay, t: f32) -> Lay {
  let k = sat((t - 0.5) * 2.2 + 0.5 + (b.h - a.h) * 1.1 * (1.0 - abs(t * 2.0 - 1.0)));
  return layMix(a, b, k);
}
// Natural ground without its repeat. The contours of a slow noise cut the ground into patches one or two tiles across.
// Each patch reads the material from its own place in the tile, mirrored or not, and where two meet the taller texture
// wins, so there is neither a grid nor a visible join. Only for materials without a direction or a layout of their own
// (no planks, panels or concrete streaks): a patch may be flipped, never turned, so bedding in rock stays level.
struct Patch { id: f32, t: f32 }
fn patchOf(n: f32) -> Patch { let k = n * 10.0; return Patch(floor(k), smoothstep(0.62, 1.0, fract(k))); }
fn patchNoise(uv: vec2f) -> vec2f { return uv * 0.045 + vec2f(0.17, 0.43); }
// xy = the tile coordinates the patch reads, zw = its mirroring
fn patchUV(uv: vec2f, id: f32) -> vec4f {
  let h = hash22(vec2f(id * 3.7 + 1.0, id * 1.3 + 8.0));
  let m = select(vec2f(-1.0), vec2f(1.0), fract(h * 8.0) > vec2f(0.5));
  return vec4f(uv * m + h, m);
}
fn layPatch(layer: i32, uv: vec2f, gx: vec2f, gy: vec2f, id: f32) -> Lay {
  let q = patchUV(uv, id);
  var l = lay(layer, q.xy, gx * q.zw, gy * q.zw);
  l.n *= q.zw;
  return l;
}
fn layWild(layer: i32, uv: vec2f, gx: vec2f, gy: vec2f) -> Lay { return layDeep(layer, uv, gx, gy, Slant(vec2f(0.0), vec2f(0.0), 0.0, 0.0, 0.0, vec2f(0.0))); }

// Loose and growing ground has depth. Near the eye the line of sight is followed down into the height map, so that stones
// and leaves shift against one another and hide what lies behind them; from the point it meets, the sun's ray is followed
// back up, and what stands in its way casts its shadow. eye, sun: metres over the ground to each metre down the one and up
// the other. near, lit: how much of each is still to be seen in a pixel px metres long.
struct Slant { eye: vec2f, sun: vec2f, near: f32, lit: f32, sunny: f32, ray: vec2f }
const DEPTH = array<f32, ${SURFACES.length}>(${SURFACES.map((s) => (s.depth / s.metres).toFixed(6)).join(', ')});  // in tiles
fn slantAt(p: vec3f, N: vec3f, px: f32) -> Slant {
  let V = normalize(view.camPos.xyz - p); let L = view.sunDir.xyz; let rise = dot(L, N);
  var z: Slant;
  z.ray = N.xz - V.xz / max(dot(V, N), 0.05); z.eye = N.xz - V.xz / max(dot(V, N), 0.2); z.near = 1.0 - smoothstep(0.014, 0.045, px);
  z.sun = L.xz / max(rise, 0.2) - N.xz; z.sunny = select(0.0, smoothstep(0.0, 0.08, rise), hasSun(view.sunColor.rgb, view.pad.y));
  z.lit = (1.0 - smoothstep(0.03, 0.16, px)) * z.sunny;
  return z;
}
fn heightOf(layer: i32, uv: vec2f, lod: f32) -> f32 { return textureSampleLevel(matAlbedo, sampAniso, uv, layer, lod).a; }
fn patchDeep(layer: i32, uv: vec2f, gx: vec2f, gy: vec2f, id: f32, z: Slant) -> Lay {
  if (max(z.near, z.lit) <= 0.0) { return layPatch(layer, uv, gx, gy, id); }
  let q = patchUV(uv, id); let dx = gx * q.zw; let dy = gy * q.zw; var at = q.xy;
  let size = f32(textureDimensions(matAlbedo).x) * gradK();
  let lod = max(0.0, 0.5 * log2(max(min(dot(dx, dx), dot(dy, dy)), 1e-12) * size * size));
  if (z.near > 0.0) {
    // (the mesh lies halfway up the relief)
    let run = z.eye * q.zw * (DEPTH[layer] * z.near);
    var ray = 1.0; var was = 1.0 - heightOf(layer, at - 0.5 * run, lod);
    for (var i = 1; i <= 10; i++) {
      ray = 1.0 - 0.1 * f32(i); let gap = ray - heightOf(layer, at + (0.5 - ray) * run, lod);
      if (gap <= 0.0) { ray -= 0.1 * gap / max(was - gap, 1e-4); break; }
      was = gap;
    }
    at += (0.5 - ray) * run;
  }
  var l = lay(layer, at, dx, dy); l.n *= q.zw;
  if (z.lit > 0.0) {
    let up = z.sun * q.zw * DEPTH[layer]; var over = 0.0;
    for (var i = 1; i <= 5; i++) { let t = f32(i * i) * 0.04 * (1.0 - l.h); over = max(over, heightOf(layer, at + up * t, lod) - l.h - t); }
    // (the lit sides around it throw a part of the light back in: the more, the paler the ground)
    l.s = smoothstep(0.01, 0.16, over) * z.lit * (0.66 - 0.55 * sqrt(luma(l.c)));
    l.c *= mix(vec3f(1.0), vec3f(1.16, 1.02, 0.84), l.s);   // (that light has the ground's own colour, not the sky's)
  }
  return l;
}
fn layDeep(layer: i32, uv: vec2f, gx: vec2f, gy: vec2f, z: Slant) -> Lay {
  // a tile only a few pixels across has already melted into its average
  if (max(dot(gx, gx), dot(gy, gy)) > 0.03) { return lay(layer, uv, gx, gy); }
  let k = patchOf(textureSampleGrad(noiseTex, sampAniso, patchNoise(uv), gx * 0.045, gy * 0.045).r);
  let a = patchDeep(layer, uv, gx, gy, k.id, z);
  if (k.t <= 0.0) { return a; }
  return hblend(a, patchDeep(layer, uv, gx, gy, k.id + 1.0, z), k.t);
}
// Turf is no surface but a layer of blades some centimetres tall, looked into at a slant (after Habel, Wimmer and Jeschke
// 2007, Instant Animated Grass): rows of upright blades cross it both ways, ROWS apart, each a strip of the BLADES painting.
// The line of sight is followed down through them, from the nearest to the ground. ray: ground metres along it per metre of
// descent; px: the pixel's size (m); tall: the layer's height (m). c: the colour as a share of the blades' mean, with the
// shade that deepens toward the foot; h: how high in the layer the eye comes to rest (0 .. 1)
struct Stand { c: vec3f, h: f32 }
const ROWS = 0.034;
fn rowHash(k: i32, way: u32) -> vec4f {
  var h = (bitcast<u32>(k) * 0x27d4eb2du) ^ (way * 0x165667b1u + 0x9e3779b9u);
  h ^= h >> 15u; h *= 0x2c1b3c6du; h ^= h >> 12u; h *= 0x297a2d39u; h ^= h >> 15u;
  return vec4f(vec4u(h & 255u, (h >> 8u) & 255u, (h >> 16u) & 255u, h >> 24u)) / 255.0;
}
fn depthShade(h: f32) -> f32 { return 0.22 + 1.08 * h * (1.55 - 0.55 * h); }
fn standing(xz: vec2f, ray: vec2f, px: f32, tall: f32) -> Stand {
  let a = vec2f(0.829, 0.559); let b = vec2f(-a.y, a.x);
  let dir = vec2f(dot(ray, a), dot(ray, b)); let foot = vec2f(dot(xz, a), dot(xz, b)); let top = foot - dir * tall;
  let on = dir >= vec2f(0.0); let slow = max(abs(dir), vec2f(1e-4)); let pace = ROWS / slow;
  var k = select(floor(top / ROWS), ceil(top / ROWS), on); var fall = abs(k * ROWS - top) / slow;
  let lod = max(0.0, log2(max(px * f32(textureDimensions(matAlbedo).x) * gradK(), 1e-3)) - 0.6); let pad = min(0.3, exp2(lod) * 8.0 / f32(textureDimensions(matAlbedo).x));
  var o = Stand(vec3f(0.0), 0.0); var rest = 1.0; var h = 1.0;
  for (var i = 0; i < 10; i++) {
    let one = fall.x < fall.y; let row = rowHash(i32(select(k.y, k.x, one)), u32(one));
    // (no row runs straight: each winds about its line, or they would show as the lines of a comb)
    let at = select(fall.y, fall.x, one); let line = select(top.x + dir.x * at, top.y + dir.y * at, one);
    let wind = 0.30 * sin(line * 31.0 + row.w * 40.0) + 0.26 * sin(line * 73.0 + row.x * 50.0) + 0.5 * (row.w - 0.5);
    let d = max(0.0, at + wind * min(select(pace.y, pace.x, one), 0.5 * tall));
    h = 1.0 - d / tall;
    if (h <= 0.0) { h = 0.0; break; }
    let own = h / (0.62 + 0.38 * row.z);
    if (own < 1.0) {
      let along = select(foot.x - dir.x * h * tall, foot.y - dir.y * h * tall, one);
      let t = textureSampleLevel(matAlbedo, sampAniso, vec2f(along + row.y, (floor(row.x * 7.99) + clamp(1.0 - own, pad, 1.0 - pad)) / 8.0), ${BLADES}, lod);
      let w = rest * t.a; o.c += w * t.rgb / GRASS_MEAN * depthShade(h); o.h += w * h; rest -= w;
      if (rest < 0.04) { break; }
    }
    if (one) { fall.x += pace.x; k.x += select(-1.0, 1.0, on.x); } else { fall.y += pace.y; k.y += select(-1.0, 1.0, on.y); }
  }
  // (what is still open: thatch at the ground, or the average of the rows farther down the line)
  o.c += rest * mix(vec3f(1.20, 1.05, 0.95), vec3f(1.0), h) * depthShade(0.10 + 0.65 * h); o.h += rest * 0.75 * h;
  return o;
}
// No ground is a plane: humps and hollows from a hand's breadth to a few strides across. xy: its slope, z: its height (-1 .. 1)
fn uneven(xz: vec2f, gx: vec2f, gy: vec2f) -> vec3f {
  let o = vec2f(0.05, 0.0); let a = lump(xz, gx, gy);
  return vec3f((lump(xz + o.xy, gx, gy) - a) / o.x, (lump(xz + o.yx, gx, gy) - a) / o.x, a);
}
// (the noise's finest waves are left out: they are the stones' and blades' own)
fn lump(xz: vec2f, gx: vec2f, gy: vec2f) -> f32 {
  let lod = max(3.0, 0.5 * log2(max(max(dot(gx, gx), dot(gy, gy)), 1e-9) * 16384.0) + 1.0);
  return 2.6 * (textureSampleLevel(noiseTex, sampAniso, xz / 8.0, lod).r - 0.5) + 1.2 * (textureSampleLevel(noiseTex, sampAniso, xz.yx / 19.0 + 0.31, lod).r - 0.5);
}
struct Macro { m400: vec4f, m60: vec4f, m9: vec4f }
fn macroNoise(xz: vec2f, gx: vec2f, gy: vec2f) -> Macro {
  var m: Macro;
  m.m400 = textureSampleGrad(noiseTex, sampAniso, xz / 1900.0, gx / 1900.0, gy / 1900.0);
  m.m60 = textureSampleGrad(noiseTex, sampAniso, xz / 233.0 + vec2f(0.37, 0.11), gx / 233.0, gy / 233.0);
  m.m9 = textureSampleGrad(noiseTex, sampAniso, xz / 31.0 + vec2f(0.71, 0.53), gx / 31.0, gy / 31.0);
  return m;
}
// Meadow grass. Terrain and verges call this with the same inputs so they meet without a seam. look: the sine of the
// view's elevation over the ground; beyond: metres outside the barrier line (negative inside the circuit corridor).
fn meadow(xz: vec2f, gx: vec2f, gy: vec2f, dist: f32, look: f32, cav: f32, beyond: f32, m: Macro, z: Slant) -> Lay {
  // (by the pixel's shorter side: the blades' depth is gone when they are only two or three pixels tall)
  let px = sqrt(min(dot(gx, gx), dot(gy, gy))); let near = 1.0 - smoothstep(0.018, 0.050, px);
  var grass = Lay(GRASS_MEAN, 0.5, vec2f(0.0), 0.86, 1.0, 0.0);
  if (near < 1.0) {
    grass = layWild(${GRASS}, xz / ${GRASS_M}, gx / ${GRASS_M}, gy / ${GRASS_M});
    let grassFar = textureSampleGrad(matAlbedo, sampAniso, xz / 17.0, ${GRASS}, gx * (gradK() / 17.0), gy * (gradK() / 17.0));
    grass.c = mix(grass.c, grassFar.rgb, 0.4 * smoothstep(6.0, 60.0, dist));
  }
  let mown = 1.0 - smoothstep(4.0, 10.0, beyond + (m.m9.r - 0.5) * 8.0);
  let n2 = textureSampleGrad(noiseTex, sampAniso, xz / 9.1 + vec2f(0.13, 0.87), gx / 9.1, gy / 9.1);
  let sw = swardAt(m.m60, m.m9, n2, cav, mown);
  // the texture carries the blades and the thatch, the sward what grows there
  grass.c = sw.c * mix(vec3f(1.0), grass.c / GRASS_MEAN, 0.8);
  // seen from above one looks down between the blades into their shade; along the ground only the lit tips show
  grass.c *= mix(1.1, 0.72, smoothstep(0.03, 0.55, look));
  // Close to the camera the blades stand up from it (grass.js, meadow.js) and carry the relief: what is left to see
  // between them are lower tufts, lit at the head like the blades and dark at the foot, with thatch in the gaps.
  // Rough grass is deeper and drawn further out than the mown verge, so its thatch stays in shade further too.
  let stands = 1.0 - smoothstep(mix(45.0, 14.0, mown), mix(170.0, 45.0, mown), dist);
  grass.n *= mix(0.8, 0.32, stands);
  grass.c *= 1.0 - mix(0.36, 0.28, mown) * stands;
  grass.r = mix(grass.r, 0.94, 0.7);
  if (near > 0.0) {
    let sunlit = z.sunny * (1.0 - view.misc.w); let s = standing(xz, z.ray, px, mix(0.10, 0.05, mown) * (0.65 + 0.7 * sw.h));
    // (the sun shines through the standing blades, which the ground's matt shading does not know: they are a little paler and yellower)
    grass.c = mix(grass.c, sw.c * mix(vec3f(luma(s.c)), s.c, 0.85) * mix(vec3f(0.98, 0.93, 0.84), vec3f(1.44, 1.28, 1.12), sunlit), near); grass.n *= 1.0 - near;
    grass.s = 0.5 * (1.0 - s.h) * z.sunny * near; grass.ao = mix(grass.ao, mix(0.25, 0.45, sunlit) + 0.55 * s.h, near);
    grass.h = mix(grass.h, 0.8, near);      // (water stands under the blades, not over them)
  }
  grass.h = mix(grass.h, sw.h, 0.5);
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
    // FSR's reactive (r) and transparency & composition (g) masks (fsr3.js), the largest of the layers
    { format: 'rgba8unorm', blend: { color: { operation: 'max', srcFactor: 'one', dstFactor: 'one' }, alpha: { operation: 'max', srcFactor: 'one', dstFactor: 'one' } } },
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
fn specOcclusion(nv: f32, ao: f32, rough: f32) -> f32 { return sat(pow(nv + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao); }
`;

// View-ray reconstruction and temporal reprojection snippets (expect `view: View`; WGSL_TEMPORAL also expects `velTex`).
const WGSL_VIEW_RAY = /* wgsl */`
fn viewRayUV(uv: vec2f, jitter: vec2f) -> vec3f {
  let ndc = uvToNdc(uv) - jitter;
  return view.camRight.xyz * ndc.x * view.misc.x + view.camUp.xyz * ndc.y * view.misc.y + view.camFwd.xyz;
}
fn viewRay(uv: vec2f) -> vec3f { return viewRayUV(uv, view.jitter.xy); }`;

// A history resampled at uv in Catmull-Rom, in five bilinear taps (Jimenez 2016, Filmic SMAA): a bilinear history
// blurs a little more each frame of a moving camera. type: vec3f or vec4f; tap(uv): a WGSL expression of that type.
const wgslCatmull5 = (name, type, tap) => /* wgsl */`
fn ${name}(uv: vec2f, sz: vec2f) -> ${type} {
  let sp = uv * sz; let tc = floor(sp - 0.5) + 0.5; let f = sp - tc;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f)); let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f)); let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2;
  let t0 = (tc - 1.0) / sz; let t3 = (tc + 2.0) / sz; let t12 = (tc + w2 / w12) / sz;
  let c = ${tap('vec2f(t12.x, t0.y)')} * (w12.x * w0.y) + ${tap('vec2f(t0.x, t12.y)')} * (w0.x * w12.y)
    + ${tap('t12')} * (w12.x * w12.y) + ${tap('vec2f(t3.x, t12.y)')} * (w3.x * w12.y)
    + ${tap('vec2f(t12.x, t3.y)')} * (w12.x * w3.y);
  let ws = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
  return max(c / ws, ${type}(0.0));
}`;

const WGSL_TEMPORAL = /* wgsl */`
fn dtScale60() -> f32 { return clamp((1.0 / 60.0) / max(view.camFwd.w, 1e-4), 0.25, 4.0); }
fn prevDtScale() -> f32 { return clamp(view.camFwd.w / max(view.prevDt.x, 1e-4), 0.25, 4.0); }
// Continuous texel coordinate in a (1/scale)-resolution target whose texel k samples full-res pixel k * scale.
fn histCoord(puv: vec2f, scale: i32) -> vec2f { return (puv * view.size.xy - 0.5) / f32(scale); }
struct Reproj { pq: vec2i, puv: vec2f, speed: f32, valid: bool, vel: vec2f }
fn reprojectPixel(q: vec2i, od: vec2i, scale: i32) -> Reproj {
  let full = vec2i(view.size.xy);
  let pix = min(q * scale, full - 1);
  let vel = textureLoad(velTex, pix, 0).xy;
  let puv = (vec2f(pix) + 0.5) * view.size.zw - vel;
  let f = histCoord(puv, scale);
  let pq = vec2i(floor(f + 0.5));
  let valid = all(puv > vec2f(0.0)) && all(puv < vec2f(1.0)) && all(pq >= vec2i(0)) && all(pq < od);
  return Reproj(pq, puv, length(vel * view.size.xy), valid, vel);
}
// The view depth the surface at full-res pixel pix (view depth z now, velocity vel) had in the previous frame,
// matching the jittered camera ray used when gDepth was rendered.
fn prevDepthVel(pix: vec2i, z: f32, vel: vec2f) -> f32 {
  let uv = (vec2f(pix) + 0.5) * view.size.zw;
  let ndc = uvToNdc(uv) - view.jitter.xy;
  let dir = view.camRight.xyz * ndc.x * view.misc.x + view.camUp.xyz * ndc.y * view.misc.y + view.camFwd.xyz;
  let pc = view.prevViewProjNJ * vec4f(view.camPos.xyz + dir * z, 1.0);
  if (pc.w <= 0.0) { return z; }
  let pu = ndcToUv(pc.xy / pc.w);
  let uvnj = uv - view.jitter.xy * vec2f(0.5, -0.5);
  let still = length((uvnj - pu - vel) * view.size.xy) < 1.5 + 0.1 * length(vel * view.size.xy);
  return select(z, pc.w, still);
}`;

// The metered exposure state (post.js EXPO_CS writes it), and the exposure that shows the pre-exposed image: the
// meter's (last frame's), or the incident-light guide before the meter has run or on a cut. WGSL_SHOWN_EXPO expects
// `view: View` and `expo: ExpoState`.
const WGSL_EXPO_STATE = /* wgsl */`
struct ExpoState { e: f32, pad0: f32, pad1: f32, ev: f32 }`;
const WGSL_SHOWN_EXPO = /* wgsl */`
fn shownExposure() -> f32 { return select(view.sunColor.w, expo.e, expo.e > 0.0 && view.misc2.z < 0.5) / view.preExp.x; }`;

// Tileable 64x64 2-channel Void-and-Cluster blue noise (Ulichney 1993) + R2 temporal Cranley-Patterson rotation.
const WGSL_BLUE_NOISE = /* wgsl */`
fn blueNoise2(pix: vec2i, frame: f32) -> vec2f {
  let k = f32(u32(max(frame, 0.0)) & 4095u);
  let bn = textureLoad(blueNoiseTex, pix & vec2i(63), 0).rg;
  return fract(bn + k * vec2f(0.7548776662, 0.5698402910));
}`;

const BN_N = 64, BN_M = BN_N * BN_N, BN_R = 5, BN_W = BN_R * 2 + 1;
let _bnKernel = null;
function bnChannel(seed) {
  if (!_bnKernel) {
    _bnKernel = new Float32Array(BN_W * BN_W);
    for (let dy = -BN_R; dy <= BN_R; dy++) for (let dx = -BN_R; dx <= BN_R; dx++) {
      _bnKernel[(dy + BN_R) * BN_W + (dx + BN_R)] = Math.exp(-(dx * dx + dy * dy) / 4.5);
    }
  }
  const K = _bnKernel, mask = BN_N - 1;
  const bin = new Uint8Array(BN_M), e = new Float32Array(BN_M), rank = new Uint16Array(BN_M);
  const rMaxV = new Float32Array(BN_N), rMaxI = new Int32Array(BN_N);
  const rMinV = new Float32Array(BN_N), rMinI = new Int32Array(BN_N);
  const scanRow = (y) => {
    let bv = -1, bi = -1, lv = 1e9, li = -1;
    const base = y << 6;
    for (let x = 0; x < BN_N; x++) {
      const idx = base + x, v = e[idx];
      if (bin[idx]) { if (v > bv) { bv = v; bi = idx; } } else if (v < lv) { lv = v; li = idx; }
    }
    rMaxV[y] = bv; rMaxI[y] = bi; rMinV[y] = lv; rMinI[y] = li;
  };
  const splat = (idx, sign, updateRows) => {
    const cx = idx & mask, cy = idx >> 6;
    for (let dy = -BN_R; dy <= BN_R; dy++) {
      const y = (cy + dy) & mask, base = y << 6, kb = (dy + BN_R) * BN_W;
      for (let dx = -BN_R; dx <= BN_R; dx++) e[base + ((cx + dx) & mask)] += sign * K[kb + dx + BN_R];
      if (updateRows) scanRow(y);
    }
  };
  const tightest = () => { let bv = -1, bi = -1; for (let y = 0; y < BN_N; y++) if (rMaxV[y] > bv) { bv = rMaxV[y]; bi = rMaxI[y]; } return bi; };
  const voidest = () => { let lv = 1e9, li = -1; for (let y = 0; y < BN_N; y++) if (rMinV[y] < lv) { lv = rMinV[y]; li = rMinI[y]; } return li; };
  // Initial prototype binary pattern (~10% ones), relaxed via cluster-void swaps
  const K0 = Math.round(BN_M * 0.1);
  let s = seed >>> 0;
  const rnd = () => { s ^= s << 13; s ^= s >>> 17; s ^= s << 5; return s >>> 0; };
  for (let placed = 0; placed < K0;) {
    const idx = rnd() & (BN_M - 1);
    if (!bin[idx]) { bin[idx] = 1; splat(idx, 1, false); placed++; }
  }
  for (let y = 0; y < BN_N; y++) scanRow(y);
  for (let it = 0; it < 256; it++) {
    const c = tightest();
    bin[c] = 0; splat(c, -1, true);
    const v = voidest();
    bin[v] = 1; splat(v, 1, true);
    if (v === c) break;
  }
  const initBin = bin.slice(), initE = e.slice();
  // Phase 1: remove tightest clusters K0-1 .. 0
  for (let k = K0 - 1; k >= 0; k--) {
    const c = tightest();
    bin[c] = 0; rank[c] = k; splat(c, -1, true);
  }
  // Phase 2: insert into largest voids K0 .. M/2 - 1
  bin.set(initBin); e.set(initE);
  for (let y = 0; y < BN_N; y++) scanRow(y);
  const half = BN_M >> 1;
  for (let k = K0; k < half; k++) {
    const v = voidest();
    bin[v] = 1; rank[v] = k; splat(v, 1, true);
  }
  // Phase 3: invert (track voids of zeros = tightest clusters of zeros) half .. M - 1
  let kSum = 0;
  for (let i = 0; i < K.length; i++) kSum += K[i];
  for (let i = 0; i < BN_M; i++) { bin[i] ^= 1; e[i] = kSum - e[i]; }
  for (let y = 0; y < BN_N; y++) scanRow(y);
  for (let k = half; k < BN_M; k++) {
    const c = tightest();
    bin[c] = 0; rank[c] = k; splat(c, -1, true);
  }
  return rank;
}

let _bnData = null, _bnTex = null, _bnView = null, _bnDev = null;
function blueNoiseView() {
  if (_bnView && _bnDev === gpu.device) return _bnView;
  if (!_bnData) {
    const r0 = bnChannel(0x9e3779b9), r1 = bnChannel(0x7f4a7c15);
    _bnData = new Uint8Array(BN_M * 2);
    for (let i = 0; i < BN_M; i++) {
      _bnData[i * 2] = Math.min(255, Math.floor((r0[i] + 0.5) * 256 / BN_M));
      _bnData[i * 2 + 1] = Math.min(255, Math.floor((r1[i] + 0.5) * 256 / BN_M));
    }
  }
  _bnTex = unscoped(() => dataTexture('blue-noise-64', 'rg8unorm', BN_N, BN_N, _bnData, 2));
  _bnView = _bnTex.createView();
  _bnDev = gpu.device;
  return _bnView;
}

// ---- CPU static mesh builder (matches VERTEX_LAYOUT: pos f32x3 | normal snorm16x4 | uv f32x2 | color unorm8x4) ----
const snorm16 = (v) => Math.round(Math.max(-1, Math.min(1, v)) * 32767);
const unorm8 = (v) => Math.round(Math.min(Math.max(v, 0), 1) * 255);
class MeshBuilder {
  constructor(vcap = 4096, icap = 8192) {
    this.buf = new ArrayBuffer(vcap * VERTEX_STRIDE);
    this.f32 = new Float32Array(this.buf); this.i16 = new Int16Array(this.buf); this.u8 = new Uint8Array(this.buf);
    this.idx = new Uint32Array(icap);
    this.vcount = 0; this.icount = 0;
    this.min = [Infinity, Infinity, Infinity]; this.max = [-Infinity, -Infinity, -Infinity];
  }
  _growV() {
    const nb = new ArrayBuffer(this.buf.byteLength * 2);
    new Uint8Array(nb).set(this.u8);
    this.buf = nb; this.f32 = new Float32Array(nb); this.i16 = new Int16Array(nb); this.u8 = new Uint8Array(nb);
  }
  vertex(x, y, z, nx, ny, nz, u = 0, v = 0, r = 1, g = 1, b = 1, a = 1) {
    if ((this.vcount + 1) * VERTEX_STRIDE > this.buf.byteLength) this._growV();
    const i = this.vcount, o = i * 8, n = i * 16, c = i * 32;
    const f = this.f32, s = this.i16, u8 = this.u8;
    f[o] = x; f[o + 1] = y; f[o + 2] = z;
    s[n + 6] = snorm16(nx); s[n + 7] = snorm16(ny); s[n + 8] = snorm16(nz); s[n + 9] = 0;
    f[o + 5] = u; f[o + 6] = v;
    u8[c + 28] = unorm8(r); u8[c + 29] = unorm8(g); u8[c + 30] = unorm8(b); u8[c + 31] = unorm8(a);
    const mn = this.min, mx = this.max;
    if (x < mn[0]) mn[0] = x; if (y < mn[1]) mn[1] = y; if (z < mn[2]) mn[2] = z;
    if (x > mx[0]) mx[0] = x; if (y > mx[1]) mx[1] = y; if (z > mx[2]) mx[2] = z;
    return this.vcount++;
  }
  tri(a, b, c) {
    if (this.icount + 3 > this.idx.length) { const n = new Uint32Array(this.idx.length * 2); n.set(this.idx); this.idx = n; }
    this.idx[this.icount++] = a; this.idx[this.icount++] = b; this.idx[this.icount++] = c;
  }
  triN(a, b, c) {
    const f = this.f32, s = this.i16;
    const ax = f[a * 8], ay = f[a * 8 + 1], az = f[a * 8 + 2];
    const ux = f[b * 8] - ax, uy = f[b * 8 + 1] - ay, uz = f[b * 8 + 2] - az;
    const vx = f[c * 8] - ax, vy = f[c * 8 + 1] - ay, vz = f[c * 8 + 2] - az;
    const gx = uy * vz - uz * vy, gy = uz * vx - ux * vz, gz = ux * vy - uy * vx;
    if (gx * s[a * 16 + 6] + gy * s[a * 16 + 7] + gz * s[a * 16 + 8] >= 0) this.tri(a, b, c); else this.tri(a, c, b);
  }
  quadN(a, b, c, d) { this.triN(a, b, c); this.triN(a, c, d); }
  get vertexData() { return new Uint8Array(this.buf, 0, this.vcount * VERTEX_STRIDE); }
  get indexData() { return this.idx.subarray(0, this.icount); }
  upload(label) {
    return {
      vb: vertexBuffer(label + '-vb', this.vertexData), ib: indexBuffer(label + '-ib', this.indexData),
      indexCount: this.icount, vertexCount: this.vcount, min: this.min, max: this.max,
    };
  }
}

function uploadIndices(label, indices, vertexCount) {
  const narrow = vertexCount <= 65536;
  const data = narrow ? new Uint16Array(indices) : indices;
  return { ib: indexBuffer(label, data), indexCount: indices.length, indexFormat: narrow ? 'uint16' : 'uint32' };
}

// ---- shared pass helpers ----
function halton(i, b) { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; }

export { RAIN_HIT_BYTES, WGSL_RAIN_HITS, RAIN_TOP, RAIN_RANGE, WGSL_RAIN_EXPOSURE, WGSL_WET, WGSL_RAIN_RINGS, WGSL_PUDDLES, GBUFFER_FORMATS, DEPTH_FORMAT, HDR_FORMAT, SHADOW_FORMAT, MODEL, RELIEF_SHADE, VIEW_FLOATS, V, WGSL_VIEW, WGSL_COMMON, WGSL_GBUFFER, WGSL_FRAME_BINDINGS, frameBindGroupLayout, frameBindGroup, WGSL_LAYERS, WGSL_SWARD, VERTEX_LAYOUT, gbufferTargets, transparentTargets, DEPTH_MAIN, DEPTH_READ, depthShadow, shadowPrimitive, WGSL_BRDF, WGSL_VIEW_RAY, wgslCatmull5, WGSL_TEMPORAL, WGSL_EXPO_STATE, WGSL_SHOWN_EXPO, WGSL_BLUE_NOISE, blueNoiseView, MeshBuilder, uploadIndices, halton };
