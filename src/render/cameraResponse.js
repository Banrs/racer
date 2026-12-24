// Alpenglow camera. Afterlight's exposure, optical and film models expressed in the racing
// renderer's units. Incoming colour is cd/m² times view.preExp.x, not display-linear RGB.
// Keep the first 16 bytes of the meter compatible with the temporal resolvers and CPU readback.
import { WGSL_VIEW, WGSL_COMMON, WGSL_VIEW_RAY, WGSL_EXPO_STATE } from './common.js';
import { WGSL_LIGHT_TYPES } from './lights.js';
import { wgslLocalExposure } from './localexposure.js';
import { wgslHeat } from './heat.js';

const METER = /* wgsl */`
${WGSL_EXPO_STATE}
struct Meter {
  exposure: ExpoState,
  sensor: vec4f,       // optical lag, visible sun fraction, projected sun UV
}`;

// A single fixed-cost, stratified measurement on the resolved image before bloom.
// Only the two moving main lamps participate in highlight protection. Test the visible
// receiver in each cone, so a nearby white wall closes the aperture but a bright HUD never can.
const METER_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_LIGHT_TYPES}
${METER}
struct MeterU { v: vec4f }   // x the goal's upper clamp (times the guide), y dt (s), z 1 in the cockpit, w 1: the guide is the exposure
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var image: texture_2d<f32>;
@group(0) @binding(2) var lin: sampler;
@group(0) @binding(3) var<storage, read_write> meter: Meter;
@group(0) @binding(4) var depthTex: texture_depth_2d;
@group(0) @binding(5) var<uniform> lights: LightU;
@group(0) @binding(6) var<uniform> params: MeterU;
${WGSL_VIEW_RAY}
var<workgroup> sceneSum: array<vec4f, 256>;
var<workgroup> spotSum: array<vec4f, 256>;

fn readLight(uv: vec2f) -> f32 {
  let colour = textureSampleLevel(image, lin, uv, 0.0).rgb;
  return max(0.0, luma(finite3(colour)) * view.sunColor.w / view.preExp.x);
}

@compute @workgroup_size(256) fn measure(@builtin(local_invocation_index) lane: u32) {
  var totalLight = vec4f(0.0); var spot = vec4f(0.0);
  for (var i = lane; i < 2560u; i += 256u) {
    let cell = vec2f(f32(i & 63u), f32(i >> 6u));
    let jitter = fract(vec2f(0.754877666, 0.569840291) * f32(i) + 0.5);
    let st = (cell + jitter) / vec2f(64, 40);
    let y = readLight(st);
    // The roof, steering wheel and instruments are close, dark and often
    // occupy most of a cockpit frame. Meter through the opening. Use view Z
    // so distant cars and the open sky retain their full metering weight.
    let pix = clamp(vec2i(st * view.size.xy), vec2i(0), vec2i(view.size.xy) - 1);
    let depth = textureLoad(depthTex, pix, 0);
    let distanceZ = view.camRight.w / max(depth, 1e-7);
    let nearWeight = mix(0.12, 1.0, smoothstep(0.95, 2.6, distanceZ));
    let w = (1.1 - 0.91 * length(st - 0.5)) * mix(1.0, nearWeight, params.v.z);
    totalLight += vec4f(log2(0.0025 + min(1.96, y)), smoothstep(0.86, 4.0, y), 1.0, 0.0) * w;
    if (lights.head2.w < 0.5 || depth <= 0.0) { continue; }
    let world = view.camPos.xyz + viewRay((vec2f(pix) + 0.5) * view.size.zw) * distanceZ;
    var focus = 0.0; var proximity = 0.0;
    for (var j = 0; j < i32(lights.head2.w); j++) {
      let lamp = lights.dyn[j];
      let q = beamCoords(lamp, world - lamp.pos.xyz);
      if (q.z < 0.24 || q.z > lamp.pos.w) { continue; }
      let weight = 1.0 - smoothstep(0.17, 0.688, length(q.xy));
      if (weight > focus) { focus = weight; proximity = 1.0 - smoothstep(1.16, 4.7, q.z); }
    }
    let m = min(y, 3.8);
    spot += vec4f(m, m * m, proximity, 1.0) * focus;
  }
  let sun = view.viewProjNJ * vec4f(view.sunDir.xyz, 0.0);
  let uv = ndcToUv(sun.xy / max(0.001, sun.w));
  if (lane < 16u && sun.w > 0.0 && view.pad.y < 0.5 && view.sunDir.w > 0.5 && all(abs(uv - 0.5) < vec2f(0.5))) {
    let angle = f32(lane) * 2.39996323;
    let pixel = vec2f(cos(angle), sin(angle)) * (0.00095 * sqrt(f32(lane)));
    let aspect = vec2f(view.outSize.y / view.outSize.x, 1.0);
    let margin = (0.5 - abs(uv - 0.5)) / aspect;
    totalLight.w = smoothstep(8.7, 30.0, readLight(uv + pixel * aspect))
             * smoothstep(0.0, 0.094, min(margin.x, margin.y)) / 16.0;
  }
  sceneSum[lane] = totalLight; spotSum[lane] = spot;
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    workgroupBarrier();
    if (lane < stride) {
      sceneSum[lane] += sceneSum[lane + stride];
      spotSum[lane] += spotSum[lane + stride];
    }
  }
  if (lane != 0u) { return; }
  let sum = sceneSum[0]; let cone = spotSum[0];
  let grey = exp2(sum.x / sum.z);
  let power = 0.91 - 0.29 * smoothstep(0.017, 0.068, grey);
  // (calibrated against the incident-light guide; a night sky stays dark when no car or lamp fills the frame)
  var gain = pow(0.104 / grey, power) / (1.0 + 0.69 * smoothstep(0.064, 0.39, sum.y / sum.z));
  let moments = cone.xyz / max(16.0, cone.w);
  let close = smoothstep(0.03, 0.61, moments.z);
  if (cone.w > 0.0) {
    let highlight = mix(moments.x, sqrt(moments.y), 0.82);
    let nearMax = 0.138 + 0.27 / (0.076 + highlight);
    let farMax = 0.52 + 0.324 / (0.045 + highlight);
    gain = min(gain, mix(farMax, nearMax, close));
  }
  let guide = view.sunColor.w;
  // (by day white paint in the sun belongs just under the display's white. The local exposure in the final pass holds the
  // sky and the clouds, which used to be what kept the whole picture down)
  let daylight = smoothstep(-0.04, 0.14, view.fog.w);
  let goal = guide * select(clamp(gain * exp2(mix(0.45, 0.845, daylight)), 0.03, params.v.x), 1.0, params.v.w > 0.0);
  var ev = log2(goal);
  var coverage = sum.w;
  var lag = 0.0;
  let prev = meter.exposure;
  if (view.misc2.z < 0.5 && prev.e > 0.0) {
    let dt = params.v.y;
    let rate = select(5.18 + 11.0 * close, 2.32, ev > prev.ev);
    let step = (ev - prev.ev) * (1.0 - exp(-rate * dt));
    ev = prev.ev + clamp(step, -dt * (8.6 + 13.5 * close), 2.7 * dt);
    lag = (meter.sensor.x + exp2(ev) - prev.e) * exp(-1.72 * dt);
    coverage = mix(meter.sensor.y, coverage, 1.0 - exp(-31.0 * dt));
  }
  meter.exposure = ExpoState(exp2(ev), 0.0, 0.0, ev);
  meter.sensor = vec4f(lag, coverage, uv);
}`;

// The light a lens scatters: every pixel gives up the same small share, whatever its brightness, so there is no
// threshold here and FINAL_FS mixes the pyramid in instead of adding it. An evenly lit wall is unchanged; only a
// source much brighter than its surroundings shows a halo. Stored in exposed units.
// Exact 2:1 reductions can integrate the same tent with four bilinear reads.
const BLOOM_LEVELS = 6;
const BLOOM_FS = /* wgsl */`
${METER}
@group(0) @binding(0) var<uniform> prm: vec4f;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var lin: sampler;
@group(0) @binding(3) var<storage, read> meter: Meter;
@group(0) @binding(4) var<uniform> view: View;
${WGSL_VIEW}
fn tap(uv: vec2f) -> vec3f { return textureSampleLevel(src, lin, uv, 0.0).rgb; }
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  if (prm.w > 0.5 && prm.z < 0.5) {
    let d = 0.89 * prm.xy; let e = vec2f(d.x, -d.y);
    return vec4f(0.25 * (tap(in.uv - d) + tap(in.uv + d) + tap(in.uv - e) + tap(in.uv + e)), 1.0);
  }
  var sum = vec3f(0.0);
  let e = meter.exposure.e / view.preExp.x;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      var c = tap(in.uv + vec2f(f32(x), f32(y)) * (1.28 * prm.xy));
      // The first level converts to exposed units and rolls off a filament smoothly instead of clipping it to the
      // same value as its diffuser, with the shoulder applied to RGB together. The bound also keeps a single bright
      // glint from flashing the whole halo as it crosses a pixel.
      if (prm.z > 0.5) {
        c *= e;
        let peak = max(c.r, max(c.g, c.b));
        let extra = max(peak - 10.0, 0.0);
        let bound = 10.0 + 30.0 * extra / (30.0 + extra);
        c *= min(1.0, bound / max(0.0001, peak));
      }
      sum += c * f32((2 - abs(x)) * (2 - abs(y)));
    }
  }
  return vec4f(sum * 0.0625, 1.0);
}`;

// Compact high-intensity sources diffract around the same five aperture
// edges as the sun. Subtract a broader neighbourhood first. A bright sky,
// white panel or lit asphalt has little signal at this spatial frequency.
// Filtering in the exposed pyramid keeps subpixel headlights stable.
const GLARE_FS = /* wgsl */`
@group(0) @binding(0) var fine: texture_2d<f32>;
@group(0) @binding(1) var mediumGlow: texture_2d<f32>;
@group(0) @binding(2) var broad: texture_2d<f32>;
@group(0) @binding(3) var lin: sampler;
fn compact(uv: vec2f) -> vec3f {
  let a = textureSampleLevel(fine, lin, uv, 0.0).rgb;
  let b = textureSampleLevel(broad, lin, uv, 0.0).rgb;
  let peak = max(a.r, max(a.g, a.b));
  return max(a - 1.15 * b, vec3f(0.0)) * smoothstep(0.8, 3.5, peak);
}
fn outer(uv: vec2f, d: vec2f) -> vec3f {
  let mid = textureSampleLevel(mediumGlow, lin, uv + d, 0.0).rgb + textureSampleLevel(mediumGlow, lin, uv - d, 0.0).rgb;
  let far = textureSampleLevel(broad, lin, uv + d, 0.0).rgb + textureSampleLevel(broad, lin, uv - d, 0.0).rgb;
  return max(mid - 1.14 * far, vec3f(0.0)) * smoothstep(1.2, 5.0, max(mid.r, max(mid.g, mid.b)));
}
// Both arms of a spike, d apart from the source. The taps lie closer than a small lamp is wide in the levels they read:
// spaced wider, each leaves its own copy of the lamp and the star turns into a ring of dots.
fn wing(uv: vec2f, d: vec2f) -> vec3f {
  let near = 0.5 * (compact(uv + 0.5 * d) + compact(uv - 0.5 * d)) + 0.3 * (compact(uv + d) + compact(uv - d))
           + 0.2 * (compact(uv + 1.5 * d) + compact(uv - 1.5 * d));
  return 0.7 * near + 0.18 * outer(uv, 2.0 * d) + 0.12 * outer(uv, 3.0 * d);
}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let px = 1.0 / vec2f(textureDimensions(mediumGlow));
  var sum = vec3f(0.0);
  var axis = vec2f(0.99795, -0.06396);
  let radius = max(1.02, 0.0059 / px.y);
  for (var j = 0; j < 5; j++) {
    sum += wing(in.uv, px * axis * radius);
    axis = mat2x2f(0.809017, 0.587785, -0.587785, 0.809017) * axis;
  }
  return vec4f(sum * 0.1, 1.0);
}`;

// The visor already has geometry and the HUD is aligned to the pinhole projection. Leave
// straight lines straight. Apply dispersion, diffraction and the sensor response after AA.
const FINAL_FS = (hdr) => /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${METER}
// display: peak, paper white, detail gain (legacy TAA; 0 under FSR), 1 for the lens (flare, edge dispersion)
// flash.x: how far the picture is overexposed, 0 .. 1
struct PostU { display: vec4f, flash: vec4f }
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var scene: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> meter: Meter;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var<uniform> pu: PostU;
@group(0) @binding(5) var halo0: texture_2d<f32>;
@group(0) @binding(6) var halo1: texture_2d<f32>;
@group(0) @binding(7) var halo2: texture_2d<f32>;
@group(0) @binding(8) var halo3: texture_2d<f32>;
@group(0) @binding(9) var halo4: texture_2d<f32>;
@group(0) @binding(10) var halo5: texture_2d<f32>;
@group(0) @binding(11) var glare: texture_2d<f32>;
${wgslLocalExposure(12)}
${wgslHeat(13, 14)}

// Film. Each channel follows a sigmoid in log exposure with a firm toe and a long shoulder, but in a slightly narrowed
// gamut (Troy Sobotka's AgX inset and its inverse), so a saturated surface drifts towards white as it overexposes, the
// way dye layers do, instead of hitting the edge of sRGB one channel at a time. Exposed 0.18 is shown at 0.21 by
// day, with the shadows falling away steeply under it, and at 0.268 at night, on a softer curve.
const FILM_IN = mat3x3f(0.842479, 0.0423282, 0.0423757, 0.0784336, 0.8784686, 0.0784336, 0.0792237, 0.0791661, 0.879143);
const FILM_OUT = mat3x3f(1.196879, -0.0528969, -0.0529716, -0.0980209, 1.151903, -0.0980435, -0.0990297, -0.0989612, 1.1510737);
fn film(rgb: vec3f) -> vec3f {
  // Bound first to avoid overflow on the unobstructed solar disc.
  let linear = clamp(rgb, vec3f(0.0), vec3f(1e6));
  let peak = max(linear.x, max(linear.y, linear.z));
  // At night the toe is lifted and softened: the eye has adapted to the beam, and the unlit verge and the tyre under a
  // wing still have to be readable. By day black is black.
  let lowLight = 1.0 - smoothstep(-0.11, 0.05, view.fog.w);
  let toeWeight = 0.05 * lowLight * (1.0 - smoothstep(0.0, 0.135, luma(linear)));
  let inset = FILM_IN * linear;
  let x = inset + sqrt(inset) * toeWeight;
  let toe = mix(1.42, 1.2, lowLight);
  let slope = mix(1.5, 1.24, lowLight);
  let f = pow(0.18, slope) * (pow(mix(0.21, 0.268, lowLight), -1.0 / toe) - 1.0);
  let q = pow(max(x, vec3f(1e-6)), vec3f(slope));
  let shown = pow(q / (q + f), vec3f(toe));
  ${hdr ? `// the same picture up to paper white, then the display's headroom for what is brighter
  let excess = max(x - 0.63, vec3f(0.0));
  let extension = 1.0 - pow(1.0 + 0.185 * excess, vec3f(-0.72));
  let headroom = max(0.0, pu.display.x - 1.033 * pu.display.y);
  let c = clamp(FILM_OUT * (pu.display.y * shown + headroom * smoothstep(vec3f(0.0), vec3f(0.62), excess) * extension),
    vec3f(0.0), vec3f(pu.display.x));` :
  `let c = clamp(FILM_OUT * shown, vec3f(0.0), vec3f(1.0));`}
  // Overexposure bleaches a red lamp to pink and white. A nearly pure colour holds its hue instead; sky, sunlit paint and
  // skin are not that pure. Held channels only ever lose light to the plain curve, so a glow still brightens all the way
  // into its core.
  let hold = 0.88 * smoothstep(0.7, 0.95, 1.0 - min(linear.x, min(linear.y, linear.z)) / max(peak, 1e-4));
  return mix(c, min(c, linear * (max(c.x, max(c.y, c.z)) / max(peak, 1e-4))), hold);
}
// The print the negative is copied to. Its dyes stack up, so a pure colour comes out deeper where a screen would only make
// it brighter; its shadows lean to teal and its highlights to amber. Where it is fully exposed no dye is left, and white is
// the white of the paper.
fn printed(c: vec3f) -> vec3f {
  let hi = max(c.x, max(c.y, c.z));
  let pure = (hi - min(c.x, min(c.y, c.z))) / max(hi, 1e-5);
  let tone = smoothstep(0.02, 0.6, luma(c)${hdr ? ' / pu.display.y' : ''});
  let bare = smoothstep(0.72, 1.0, luma(c)${hdr ? ' / pu.display.y' : ''});
  let dye = mix(vec3f(0.925, 1.0, 1.02), vec3f(1.034, 1.0, 0.934), tone);
  return c * (1.0 - 0.22 * pure * pure) * mix(dye, vec3f(1.0), bare);
}
// The colour of the direct light at a luminance of one: nearly white at noon, orange when it is low.
fn sunHue() -> vec3f { return view.sunColor.rgb / max(luma(view.sunColor.rgb), 1e-3); }
fn diffraction(pos: vec2f, aspect: vec2f) -> vec3f {
  let visibility = meter.sensor.y * (0.72 * pu.display.w);
  if (visibility < 0.003) { return vec3f(0.0); }
  let sun = (meter.sensor.zw - 0.5) * aspect;
  let delta = pos - sun;
  let r2 = dot(delta, delta);
  let theta = atan2(delta.y, delta.x + 1e-7);
  // (diffraction scales with the wavelength, 620, 545 and 460 nm: blue fades first along a spike, red last)
  let reach = vec3f(1.14, 1.0, 0.84);
  let blades = pow(abs(cos(theta * 5.0 + 0.32)), 68.0) * 0.62 / (1.0 + r2 * 560.0 / reach);
  let veil = 0.037 / (0.019 + 235.0 * r2) + 0.18 * exp(-16.1 * sqrt(r2));
  let ring = 1.0 - smoothstep(0.028, 0.046, abs(length(pos + 0.77 * sun) - 0.073));
  let ghost = 1.0 - smoothstep(0.0, 0.137, length(pos - 0.42 * sun));
  return visibility * sunHue() * (0.588 * (blades + veil)
    + vec3f(0.23, 0.45, 0.36) * (0.012 * ring) + vec3f(0.95, 0.49, 0.21) * (0.056 * ghost));
}
fn colourAt(uv: vec2f) -> vec3f { return textureSampleLevel(scene, lin, uv, 0.0).rgb; }
// A cubic B-spline from four bilinear reads: the widest halos are magnified up to 64 times, where a bilinear read shows
// the texel grid as diamonds around a lamp.
fn haloSoft(t: texture_2d<f32>, uv: vec2f) -> vec3f {
  let size = vec2f(textureDimensions(t));
  let q = uv * size - 0.5;
  let i = floor(q); let f = q - i; let g = 1.0 - f;
  let w0 = g * g * g / 6.0;
  let w1 = 2.0 / 3.0 - 0.5 * f * f * (2.0 - f);
  let w3 = f * f * f / 6.0;
  let s0 = w0 + w1; let s1 = 1.0 - s0;
  let a = (i - 0.5 + w1 / s0) / size; let b = (i + 1.5 + w3 / s1) / size;
  return (textureSampleLevel(t, lin, a, 0.0).rgb * s0.x + textureSampleLevel(t, lin, vec2f(b.x, a.y), 0.0).rgb * s1.x) * s0.y
       + (textureSampleLevel(t, lin, vec2f(a.x, b.y), 0.0).rgb * s0.x + textureSampleLevel(t, lin, b, 0.0).rgb * s1.x) * s1.y;
}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let uv = in.uv; let px = view.outSize.zw;
  let bend = heatBend(uv); let seen = uv + bend;
  let p = uv * 2.0 - 1.0;
  let aspect = vec2f(view.outSize.x * px.y, 1.0);
  let r2 = dot(p * aspect, p * aspect) / dot(aspect, aspect);
  let e = meter.exposure.e / view.preExp.x;
  var rgb = textureLoad(scene, vec2i(in.pos.xy), 0).rgb;
  if (any(bend != vec2f(0.0))) { rgb = colourAt(seen); }
  var boost = vec3f(0.0);
  if (pu.display.z > 0.0) {
    let dx = vec2f(px.x, 0.0); let dy = vec2f(0.0, px.y);
    let mean = 0.25 * (colourAt(seen + dx) + colourAt(seen - dx) + colourAt(seen + dy) + colourAt(seen - dy));
    let high = rgb - mean;
    let edge = luma(abs(high)) / max(0.006 / e, luma(rgb + mean));
    var strength = 1.0 - 0.84 * smoothstep(0.075, 0.26, edge);
    boost = strength * clamp(high * pu.display.z, -0.2 * rgb, 0.29 * rgb);
  }
  if (r2 > 0.22 && pu.display.w > 0.0) {
    let drift = p * r2 * r2 * min(0.00042, 1.8 * px.x);
    let edge = smoothstep(0.22, 0.55, r2);
    rgb.r = mix(rgb.r, colourAt(seen + drift).r, 0.67 * edge);
    rgb.b = mix(rgb.b, colourAt(seen - drift).b, 0.72 * edge);
  }
  rgb = max(vec3f(0.0), rgb + boost) * e;
  // Scatter: the share leaving each pixel falls off by octaves of radius. Red spreads a little further than blue, in the
  // glass and in the film base, which is the warm edge around a lamp or a window.
  let glow = 0.22 * textureSampleLevel(halo0, lin, uv, 0.0).rgb + 0.20 * textureSampleLevel(halo1, lin, uv, 0.0).rgb
           + 0.18 * textureSampleLevel(halo2, lin, uv, 0.0).rgb + 0.16 * haloSoft(halo3, uv)
           + 0.13 * haloSoft(halo4, uv) + 0.11 * haloSoft(halo5, uv);
  rgb = mix(rgb, glow, vec3f(0.103, 0.074, 0.06));
  if (pu.display.w > 0.0) {
    let star = textureSampleLevel(glare, lin, uv, 0.0).rgb;
    rgb += star * (0.052 * (0.84 + 0.56 * view.misc.z));
  }
  rgb += diffraction(p * aspect * 0.5, aspect);
  let day = smoothstep(-0.04, 0.14, view.fog.w);
  rgb *= localGain(rgb, textureSampleLevel(halo5, lin, uv, 0.0).rgb, uv, 1.0 - day);
  let lag = clamp(meter.sensor.x / max(1e-8, meter.exposure.e), -0.5, 0.62);
  rgb *= exp2(0.21 * lag) * (1.0 + 0.12 * lag) * 1.06 * (1.0 - (0.44 + 0.25 * day) * r2 * (0.26 + 0.29 * r2));
  // Colour balance. The sky, the sun and the lamps are already the colours they should be, so the grade stays small: a
  // little cool in the shadows, most of it at night, a little warm under a low sun, and foliage and paint a touch less
  // vivid than their albedo. Lamps and reflections of the sun keep their full colour.
  let grey = luma(rgb);
  let toe = 1.0 - smoothstep(0.038, 0.43, grey);
  let amber = day * (1.0 - smoothstep(0.17, 0.43, view.fog.w)) * smoothstep(50.0, 4000.0, luma(view.sunColor.rgb));
  // A camera set for daylight sees white paint in the sun as nearly white. A third of the high sun's own tint is taken out,
  // none of a low sun's, whose colour is the point of the hour.
  let white = pow(max(sunHue(), vec3f(0.2)), vec3f(-0.3 * smoothstep(0.2, 0.45, view.fog.w) * view.sunDir.w * (1.0 - view.pad.y)));
  let balance = white * mix(vec3f(1.0), vec3f(0.93, 1.0, 1.09), toe * (0.6 - 0.5 * day)) * (1.0 + amber * vec3f(0.05, 0.006, -0.055));
  // Open shade under a clear sky is lit by the blue of the sky alone. The eye discounts most of that cast, and a camera
  // left at daylight shows it, so take out part of it.
  let skyCast = sat((rgb.b - max(rgb.r, rgb.g)) / max(rgb.b, 1e-4)) * toe * day;
  let saturation = (0.91 + 0.09 * smoothstep(0.6, 2.0, max(rgb.r, max(rgb.g, rgb.b)))) * (1.0 - 0.75 * skyCast);
  // The way out of the garage: the exposure runs away, then the light scattered in the lens fills the frame, the dark
  // places last. (After the meter, which would correct it.)
  let flash = pu.flash.x;
  let flood = exp2(3.6 * flash * flash) - 1.0;
  let graded = balance * max(mix(vec3f(grey), rgb, saturation), vec3f(0.0));
  rgb = printed(film(graded * (1.0 + flood) + vec3f(1.0, 0.965, 0.91) * (1.1 * flood * flash * flash * flash)));
  // (on an HDR display a full screen of it is paper white, never the peak)
  ${hdr ? `rgb = min(rgb, vec3f(mix(pu.display.x, pu.display.y, smoothstep(0.0, 0.45, flash))));` : ''}

  // Add grain after edge detection and optical diffusion. Preserve highlights and black outliers.
  let gain = smoothstep(0.64, 2.20, sqrt(meter.exposure.e / view.sunColor.w));
  // (the field jumps far from frame to frame: moved by a pixel at a time, the grain slides across the picture)
  let tick = u32(view.camUp.w);
  let roll = vec2f(f32((tick * 97u) & 1023u), f32((tick * 211u) & 1023u));
  let a = hash21(in.pos.xy + roll); let b = hash21(in.pos.yx + roll + 14.0);
  var code = pow(max(rgb, vec3f(0.0)), vec3f(1.0 / 2.2));
  let shadow = 1.0 - smoothstep(0.057, 0.58, luma(code));
  let chroma = vec3f(0.211, -0.096, 0.33) * (0.86 * (a + b - 1.0) * shadow);
  // At least one step of the display either way: with less, the rounding shows as bands in a clear sky.
  let grain = max(0.009 * (0.13 + shadow * (0.67 + 0.76 * gain)), ${hdr ? '1.0 / 1023.0' : '1.0 / 255.0'});
  code += (vec3f(a - b) + chroma) * grain;
  return vec4f(clamp(finite3(code), vec3f(0.0), vec3f(pow(pu.display.x, 1.0 / 2.2))), 1.0);
}`;

export { METER_CS, BLOOM_LEVELS, BLOOM_FS, GLARE_FS, FINAL_FS };
