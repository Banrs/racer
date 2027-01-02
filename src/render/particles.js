// One GPU system for spray, smoke, dust, debris, sparks and flames, driven by the multi-car wake in airflow.js.
// Mirrors and tiers without volumetrics use depth-faded sprites.
import { bindings, tex2d, depth2d, texCube, uniform, read, readWrite, shadowSlots, lightSlots } from './bindings.js';
import { WGSL_DROP, WGSL_RANDOM } from './rainPhysics.js';
import { smoothstep, mulberry32 } from '../core/math.js';
import { gpu, shader, renderPipeline, uniformBuffer, buffer, texture, sampler, computePassPipeline, entryBindGroup, bindGroup } from '../gpu/device.js';
import { transparentTargets, DEPTH_READ, WGSL_SHARED, WGSL_SCAN } from './common.js';
import { WGSL_SHADOW_U, WGSL_SHADOW_TAP } from './shadows.js';
import { WGSL_CLOUD_U, WGSL_CLOUD_SHADOW } from './clouds.js';
import { WGSL_PROJECTOR } from './headlights.js';
import { WGSL_LIGHTS_CORE } from './lights.js';
import { MIRROR_SLOTS } from './mirrors.js';
import { AirFlow, WGSL_AIR, WGSL_CABIN } from './airflow.js';

const N = 131072;            // total GPU particles (parcels + volumetric spray/smoke/dust puffs)
const NQ = 8192;             // GPU splash ring slots (last NQ slots)
const NCPU = N - NQ;         // CPU-emitted particle ring
const MAXE = 1024;           // emitters per frame
const EMF = 24;              // floats per emitter
const REAR_LAMPS = 24;       // rear lamps of nearest cars (rain light + tail lamps)
const PLANCK_N = 48, PLANCK_T0 = 600, PLANCK_DT = 60;
const SPLASH_LIFE = 1.4;
const MAX_LIFE = 6.5;        // longest particle life (s): stones and grass cuttings (emit, kinds 4 and 5)

// Particle kinds (q.a.x):
//   1 = coarse water drop, 4 = gravel stone, 5 = grass cutting, 6 = turf clod, 7 = titanium spark, 8 = exhaust flame
//   10 = fine spray mist puff, 11 = coarse tyre roostertail sheet, 12 = tyre smoke, 13 = light gravel dust, 14 = dark soil dust
// U floats: sim 0, sun 4, cam 8, cab 12 (3*4=12), cabLo 24, cabHi 28, cabCut 32, n 36, mirror 40 (5 planes per view), then lamps
const U_CAB = 12, U_N = 36, U_MIRROR = 40, U_LAMP = U_MIRROR + MIRROR_SLOTS * 20, U_FLOATS = U_LAMP + REAR_LAMPS * 12;

const WGSL_PU = /* wgsl */`
struct PU {
  sim: vec4f,      // x dt, y frame, z CPU ring head, w particles to emit this frame
  sun: vec4f,      // x sun visibility from far terrain, y road water film (m), z relative humidity, w emitter count
  cam: vec4f,      // xyz camera velocity (m/s), w first active CPU ring slot
  cab: array<vec4f, 3>, // world-to-car transform for camera's closed cabin
  cabLo: vec4f,    // cabin low corner, w = 1 if closed cabin
  cabHi: vec4f,    // cabin high corner
  cabCut: vec4f,   // windscreen plane (outward normal, d)
  n: vec4f,        // x rear lamps count, y 1 when the froxel volume draws the puffs in the main view (volume()),
                   // z unused CPU slot count, w number of mirror views due this frame
  mirror: array<vec4f, ${MIRROR_SLOTS * 5}>,
  lamp: array<vec4f, ${REAR_LAMPS * 3}>,
}
struct SkyUp { v: vec4f }`;

// How spray, smoke and dust scatter light, as sprites here and as the volume (volumetrics.js). The includer names its
// Henyey-Greenstein function and the uniform with the rear lamps, and has its own phWater. Species, in the order of the
// volume's channels: 0 water, 1 smoke, 2 light dust, 3 dark dust; 4 a solid, whose light is the irradiance itself.
const WGSL_MEDIA = (hg, u) => /* wgsl */`
const ALB = mat4x3f(vec3f(0.99), vec3f(0.86, 0.87, 0.89), vec3f(0.64, 0.57, 0.45), vec3f(0.38, 0.32, 0.22));
fn phaseOf(sp: u32, c: f32) -> f32 {
  if (sp == 0u) { return phWater(c); }
  if (sp == 4u) { return 1.0; }
  // (smoke and dust: their grains' single scattering, about 0.6 forward, and as much again scattered on through the
  // dense core of a fresh plume, which has lost its direction: a thick trail of smoke is white from either side)
  let g = select(vec2f(0.68, 0.32), vec2f(0.55, 0.25), sp == 1u);
  return mix((${hg}(c, g.x) + 0.5 * ${hg}(c, g.y)) / 1.5, 0.0796, 0.4);
}
// Rear lamp i from p, out to 16 m: the direction to it, and in w how much of its intensity arrives (1 / m^2)
fn rearLamp(i: i32, p: vec3f, soft2: f32) -> vec4f {
  let d3 = ${u}.lamp[i * 3].xyz - p;
  let d2 = dot(d3, d3);
  let Ld = d3 * inverseSqrt(max(d2, 1e-6));
  let ax = sat(dot(-Ld, ${u}.lamp[i * 3 + 2].xyz));
  let win = max(1.0 - d2 * d2 / 65536.0, 0.0);
  return vec4f(Ld, ax * ax * win * win / max(d2, soft2));
}`;

const WGSL_PLANCK = /* wgsl */`
const PLANCK = ${planckTable()};
fn planck(T: f32) -> vec3f {
  let x = clamp((T - ${PLANCK_T0}.0) / ${PLANCK_DT}.0, 0.0, ${PLANCK_N - 1}.0);
  let i = u32(floor(min(x, ${PLANCK_N - 2}.0)));
  return select(exp(mix(log(PLANCK[i]), log(PLANCK[i + 1u]), x - f32(i))), vec3f(0.0), T < ${PLANCK_T0}.0);
}`;
const WGSL_PLIGHT = /* wgsl */`
${WGSL_SHADOW_TAP}
fn sunVis(p: vec3f) -> f32 {
  if (view.sunDir.w < 0.5 || pu.sun.x < 0.003 || cu.extra.z >= 1.0) { return 0.0; }
  let base = pu.sun.x * cloudShadow(p);
  if (base < 0.003) { return 0.0; }
  return base * shadowTap(p + view.sunDir.xyz * 0.25, vec3f(0.0)).x;
}
fn phWater(c: f32) -> f32 { return mix((hg(c, 0.82) + 0.55 * hg(c, 0.38)) / 1.55, hg(c, -0.18), 0.16); }
${WGSL_MEDIA('hg', 'pu')}
fn lampsAt(p: vec3f, toCam: vec3f, soft2: f32, sp: u32) -> vec3f {
  var sum = vec3f(0.0);
  let cb = lampCell(p);
  for (var slots = cb.y; slots != 0u; slots &= slots - 1u) {
    let id = firstLamp(cb.x, slots);
    let lv = staticLampLevel(id);
    let l = staticLights[id];
    let d3 = l.pos.xyz - p;
    let e = lightIrradiance(l, d3, dot(d3, d3), soft2) * lv;
    if (any(e > vec3f(0.0))) { sum += e * phaseOf(sp, dot(-normalize(d3), toCam)); }
  }
  for (var candidates = dynamicMask(p); candidates != 0u; candidates &= candidates - 1u) {
    let i = i32(countTrailingZeros(candidates));
    let l = lightU.dyn[i];
    let d3 = l.pos.xyz - p;
    var e = movingIrradiance(i, l, d3, dot(d3, d3), soft2);
    if (any(e > vec3f(0.0))) {
      if (i < i32(lightU.head2.w)) { e *= beamVisibility(i, p, vec3f(0.0), false); }
      sum += e * phaseOf(sp, dot(-normalize(d3), toCam));
    }
  }
  // Rear rain-lights and brake lamps lighting the spray plume bright crimson!
  for (var i = 0; i < i32(pu.n.x); i++) {
    let l = rearLamp(i, p, soft2);
    if (l.w > 0.0) { sum += pu.lamp[i * 3 + 1].rgb * l.w * phaseOf(sp, dot(-l.xyz, toCam)); }
  }
  return sum;
}
${WGSL_PLANCK}`;

const WGSL_P = 'struct P { p: vec4f, v: vec4f, a: vec4f, b: vec4f }';
const WGSL_SPLASH = /* wgsl */`
${WGSL_P}
fn pushQueue(q: P) {
  let k = atomicAdd(&ctl[4], 1u);
  if (k < NQ) { queue[k] = q; }
}
fn splash(p: vec3f, worldVel: vec3f, surfaceVel: vec3f, d: f32, n: f32, nrm: vec3f, film: f32, seed: u32) -> bool {
  // Evaluate impact in the surface frame, then carry the rebound back into the world.
  let v = worldVel - surfaceVel;
  let vn = max(-dot(v, nrm), 0.0);
  let we = RHO_W * vn * vn * d / SIG_W;
  let oh = MU_W / sqrt(RHO_W * SIG_W * d);
  let K = we * pow(oh, -0.4);
  let Kc = 2100.0 + 5880.0 * pow(min(film / d, 1.0), 1.44);
  if (K < Kc) { return false; }
  let vt = v + nrm * vn;
  let ns = select(2u, 3u, K > 2.0 * Kc);
  for (var j = 0u; j < ns; j++) {
    var q: P;
    let ds = d * (0.1 + 0.25 * rf(seed + j * 13u));
    let az = 6.2831853 * (f32(j) + rf(seed + j * 17u)) / f32(ns);
    let t = normalize(cross(nrm, vec3f(0.31, 0.0, 0.95)));
    let b = cross(nrm, t);
    let out = (t * cos(az) + b * sin(az));
    q.p = vec4f(p + nrm * 0.004, ds);
    q.v = vec4f(surfaceVel + vt * 0.6 + (out * 0.35 + nrm * (0.3 + 0.4 * rf(seed + j * 23u))) * vn, 0.0);
    q.a = vec4f(1.0, ${SPLASH_LIFE}, n * 0.2 / f32(ns) * pow(d / ds, 3.0), rf(seed + j * 29u));
    q.b = vec4f(0.0);
    pushQueue(q);
  }
  return true;
}`;

// Shared divergence-free turbulence (Kraichnan 1970, Fung et al. 1992). Perpendicular plane waves keep nearby
// puffs moving together. Octave speeds scale as k^(−1/3) for a k^(−5/3) spectrum with unit variance per
// component.
const EDDY_MODES = 12;
const EDDIES_WGSL = (() => {
  const rnd = mulberry32(0x5eed1e), modes = [];
  for (let n = 0; n < EDDY_MODES; n++) {
    const y = 2 * rnd() - 1, a = 2 * Math.PI * rnd(), h = Math.sqrt(1 - y * y), d = [h * Math.cos(a), y, h * Math.sin(a)];
    const k = 2 * Math.PI / (3 * (0.3 / 3) ** (n / (EDDY_MODES - 1))), b = 2 * Math.PI * rnd();
    // two directions across d, turned by b
    const e = Math.abs(y) < 0.9 ? [d[2], 0, -d[0]] : [0, -d[2], d[1]], l = Math.hypot(...e), u = e.map((v) => v / l);
    const w = [d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]];
    modes.push({ k: d.map((v) => v * k), speed: k ** (-1 / 3), rate: 1.6 * k ** (2 / 3), a: u.map((v, i) => v * Math.cos(b) + w[i] * Math.sin(b)), b: u.map((v, i) => w[i] * Math.cos(b) - v * Math.sin(b)) });
  }
  const norm = Math.sqrt(3 / modes.reduce((sum, m) => sum + m.speed ** 2, 0)), v = (q) => q.map((x) => x.toFixed(5)).join(', ');
  return `fn eddies(p: vec3f, t: f32) -> vec3f {
  var u = vec3f(0.0); var a = 0.0;
${modes.map((m) => `  a = dot(p, vec3f(${v(m.k)})) + ${m.rate.toFixed(5)} * t; u += ${(m.speed * norm).toFixed(5)} * (vec3f(${v(m.a)}) * cos(a) + vec3f(${v(m.b)}) * sin(a));`).join('\n')}
  return u;
}`;
})();

// Main list for solids and glints. Only CPU emitters make puffs, and their fourth vector
// carries the shared lighting. Mirrors and non-volumetric views use the sorted indices.
const FX_KERNELS = ['emit', 'step', 'flush', 'ctlNext', 'orderPuffs', 'skyUpConst'];
const DRAW_LISTS = /* wgsl */`
struct Item { rgb: vec3f, id: u32 }
struct Lists { main: array<Item, ${N}>, puffs: array<u32, ${NCPU}>, keys: array<u32, ${NCPU}>, count: u32 }
`;

const CODE = /* wgsl */`
${WGSL_SHARED}
${WGSL_SHADOW_U}
${WGSL_CLOUD_U}
${WGSL_PU}
struct Emit { p: vec4f, v: vec4f, a: vec4f, b: vec4f, c: vec4f, h: vec4f }
${DRAW_LISTS}
${bindings({
  view: uniform('View'), pu: uniform('PU'), parts: readWrite('array<P>'),
  emits: read('array<Emit>'), ctl: readWrite('array<atomic<u32>, 12>'),
  drawList: readWrite('Lists'), airU: uniform('AirU'), groundTex: tex2d, ...shadowSlots,
  irrCube: texCube, lin: 'sampler', ...lightSlots, queue: readWrite('array<P>'),
  beamDepth: 'texture_depth_2d_array',
  cu: uniform('CloudU'), cloudShadowTex: tex2d, skyCube: texCube, skyUp: readWrite('SkyUp'),
})}
${WGSL_CLOUD_SHADOW}
${WGSL_LIGHTS_CORE}
${WGSL_PROJECTOR}
${WGSL_AIR}
${WGSL_DROP}
${WGSL_PLIGHT}
${WGSL_SPLASH}
const NCPU = ${NCPU}u;
const NQ = ${NQ}u;

fn rnd(i: u32, k: u32) -> f32 { return rf(i * 0x9E3779B9u + k * 0x85EBCA6Bu + u32(pu.sim.y) * 0xC2B2AE35u); }
fn rnd3(i: u32, k: u32) -> vec3f { return vec3f(rnd(i, k), rnd(i, k + 1u), rnd(i, k + 2u)); }

// The zenith sky term of every coarse water drop is the same. Sample it once
// per frame instead of in every covered fragment.
@compute @workgroup_size(1) fn skyUpConst() {
  let up = textureSampleLevel(skyCube, lin, vec3f(0.0, 1.0, 0.0), 1.0).rgb;
  skyUp.v = vec4f(0.8 * up, 0.0);
}

${EDDIES_WGSL}
@compute @workgroup_size(64) fn emit(@builtin(global_invocation_id) gid: vec3u) {
  // On overflow retain the last lap of the ring so every slot has one writer.
  let i = gid.x + u32(max(pu.sim.w - f32(NCPU), 0.0));
  if (f32(i) >= pu.sim.w) { return; }
  var lo = 0u; var hi = u32(pu.sun.w) - 1u;
  while (lo < hi) { let m = (lo + hi + 1u) >> 1u; if (emits[m].v.w <= f32(i)) { lo = m; } else { hi = m - 1u; } }
  let e = emits[lo];
  // Source 15 carries the short-lived water sheet. Once released it follows coarse spray physics.
  let sheet = e.p.w == 15.0;
  let ek = select(u32(e.p.w + 0.5), 11u, sheet);
  let s = i * 31u + u32(pu.sim.y) * 7919u;
  let r = rnd3(s, 1u);
  var q: P;
  q.v = vec4f(e.v.xyz, 0.0);
  q.b = vec4f(0.0);
  q.a.w = rnd(s, 9u);
  let U = length(e.v.xyz);
  let f = e.a.xyz; let up = e.b.xyz; let rt = e.c.xyz;

  // Stratify each source in time. The physical travel between ticks can exceed a car length.
  var end = pu.sim.w;
  if (lo + 1u < u32(pu.sun.w)) { end = emits[lo + 1u].v.w; }
  let phase = (f32(i) - e.v.w + 0.12 + 0.76 * rnd(s, 4u)) / max(end - e.v.w, 1.0);
  let sweep = pu.sim.x * phase;
  switch ek {
    case 1u: {
      // Coarse water drops off a tyre
      let R = e.a.w; let w = e.b.w; let vol = e.c.w;
      let hub = e.p.xyz + up * R;
      var d: f32; var share: f32;
      // The tread takes up what its grooves hold, about a millimetre of water over its width. Standing water deeper than
      // that it ploughs out to both sides, in a sheet that breaks up higher and further out the deeper the water is.
      let deep = smoothstep(0.0012, 0.005, e.h.y);
      let sides = mix(0.3, 0.6, deep);
      if (r.x < sides) {
        d = clamp(lognorm(s + 11u, 2.4e-3, 0.35), 1.0e-3, 5.0e-3);
        share = mix(0.4, 0.8, deep) / sides;
        let side = select(-1.0, 1.0, r.y < 0.5);
        q.p = vec4f(e.p.xyz + f * (0.12 + 0.15 * r.z) + rt * side * (0.5 * w + 0.03) + up * 0.03, 0.0);
        q.v = vec4f(e.v.xyz * (0.25 + 0.3 * rnd(s, 5u)) + normalize(rt * side * 0.9 + up * mix(0.2, 0.45, deep)) * U * (0.12 + 0.2 * rnd(s, 6u)), 0.0);
      } else {
        d = clamp(lognorm(s + 11u, 0.9e-3, 0.5), 0.25e-3, 3.8e-3);
        share = mix(0.6, 0.2, deep) / (1.0 - sides);
        // Tread acceleration U²/R empties a groove of depth g in √(2gR)/U. The tangent at release is √(2g/R)
        // radians past contact (8.5° for 4 mm on a 0.36 m tyre), independent of speed.
        let ph = min(-sqrt(0.008 / R) * log(max(r.y, 1e-3)), 1.3);
        q.p = vec4f(hub + R * (-f * sin(ph) - up * cos(ph)) + rt * (r.z - 0.5) * w, 0.0);
        q.v = vec4f(e.v.xyz + U * (-f * cos(ph) + up * sin(ph)) + rt * (rnd(s, 5u) - 0.5) * 0.1 * U, 0.0);
      }
      // A parcel retains its water volume. Changing diameter changes the number it represents.
      d = min(0.006, d * e.h.x);
      q.p.w = d;
      q.a = vec4f(1.0, 3.5, vol * share / (0.5236 * d * d * d), q.a.w);
    }
    case 2u: {
      // Coarse water drops thrown from the diffuser
      let hw = e.a.w; let vol = e.c.w;
      let d = clamp(lognorm(s + 11u, 0.45e-3, 0.55), 0.18e-3, 2.2e-3);
      let fr = 0.3 + 0.22 * r.x;
      q.p = vec4f(e.p.xyz + rt * (2.0 * r.y - 1.0) * hw + up * (0.14 * r.z), d);
      q.v = vec4f(e.v.xyz * fr + up * ((1.0 - fr) * U * tan(0.297 * (0.25 + 0.75 * r.z))) + rt * (rnd(s, 6u) - 0.5) * 2.2, 0.0);
      q.a = vec4f(1.0, 3.2, vol / (0.5236 * d * d * d), q.a.w);
    }
    case 3u: {
      // Locked wet tyre squeeze spray
      let vol = e.c.w;
      let d = clamp(lognorm(s + 11u, 0.35e-3, 0.6), 0.15e-3, 2.2e-3);
      let side = select(-1.0, 1.0, r.y < 0.5);
      q.p = vec4f(e.p.xyz + rt * side * (0.15 + 0.1 * r.z) - f * 0.1 + up * 0.03, d);
      q.v = vec4f(e.v.xyz * (0.15 + 0.2 * r.x) + rt * side * (1.0 + 2.5 * rnd(s, 5u)) + up * (0.4 + 1.2 * rnd(s, 6u)), 0.0);
      q.a = vec4f(1.0, 2.8, vol / (0.5236 * d * d * d), q.a.w);
    }
    case 6u: {
      // Emission follows power spent on loose ground. Most debris rides the tread off the rear of the contact
      // patch. The rest sprays forward and sideways.
      let surf = e.b.w; let wr = e.a.w; let R = max(e.c.w, 0.2); let tw = max(e.h.x, 0.2);
      var vel: vec3f;
      if (r.x < 0.75) {
        // (radians past the bottom of the wheel: a slick lets go of loose stones within a few degrees, of sticky soil
        // further round)
        let ph = min(-select(0.15, 0.08, surf > 2.5) * log(max(r.y, 1e-3)), 1.3);
        q.p = vec4f(e.p.xyz + up * R + R * (-f * sin(ph) - up * cos(ph)) + rt * (r.z - 0.5) * tw + up * 0.02, 0.0);
        vel = e.v.xyz + wr * (0.8 + 0.3 * rnd(s, 5u)) * (-f * cos(ph) + up * sin(ph)) + rt * (rnd(s, 7u) - 0.5) * (0.6 + 0.12 * abs(wr));
      } else {
        let side = select(-1.0, 1.0, r.y < 0.5);
        q.p = vec4f(e.p.xyz + f * (0.25 * R) + rt * side * (0.5 * tw) + up * 0.03, 0.0);
        vel = e.v.xyz * (0.45 + 0.4 * r.z) + (rt * side * (0.08 + 0.2 * rnd(s, 5u)) + up * (0.03 + 0.12 * rnd(s, 7u))) * U;
      }
      q.v = vec4f(vel, 0.0);
      if (surf > 2.5) {
        q.p.w = 0.004 + 0.012 * rnd(s, 6u) * rnd(s, 8u);
        q.a = vec4f(4.0, 4.0 + 2.5 * rnd(s, 7u), max(e.h.y, 1.0), q.a.w);
      } else if (rnd(s, 6u) < 0.65) {
        q.p.w = 0.01 + 0.025 * rnd(s, 8u);
        q.b = vec4f(normalize(rnd3(s, 20u) - 0.5), 0.0);
        q.a = vec4f(5.0, 4.0 + 2.5 * rnd(s, 7u), (rnd(s, 23u) - 0.5) * 60.0, q.a.w);
      } else {
        q.p.w = 0.015 + 0.035 * rnd(s, 8u) * rnd(s, 8u);
        q.a = vec4f(6.0, 3.5 + 2.0 * rnd(s, 7u), max(0.3 * e.h.y, 1.0), q.a.w);
      }
    }
    case 7u: {
      // Titanium skid-block sparks
      let spread = e.a.x; let upv = e.a.y;
      q.p = vec4f(e.p.xyz + vec3f(r.x - 0.5, 0.0, r.y - 0.5) * 0.2 + vec3f(0.0, 0.03, 0.0), 0.0001 + 0.0003 * r.z * r.z);
      q.v = vec4f(e.v.xyz * (0.5 + 0.45 * rnd(s, 5u)) + vec3f(rnd(s, 6u) - 0.5, 0.0, rnd(s, 8u) - 0.5) * spread + vec3f(0.0, 0.4 + rnd(s, 7u) * upv, 0.0), 0.0);
      q.a = vec4f(7.0, 1.8, mix(2230.0, 3030.0, q.a.w), q.a.w);
      q.b = vec4f(0.0, 0.0, 0.0, 0.12 + 1500.0 * q.p.w * (0.5 + rnd(s, 12u)));
    }
    case 8u: {
      // The flame at an exhaust, for the one frame it is placed in: its axis and reach, how strong, which one, how far on.
      q.p = vec4f(e.p.xyz, e.a.w);
      q.v = vec4f(e.v.xyz, 0.0);
      q.a = vec4f(8.0, 1.0, e.b.x, e.b.y);
      q.b = vec4f(e.a.xyz, e.b.z);
    }
    case 10u, 11u, 12u, 13u, 14u: {
      // Volumetric spray mist (10), coarse tyre roostertail (11), tyre smoke (12), gravel dust (13), soil dust (14)
      // e.a.w = half-width, e.b.w = height, e.c.w = optical density weight, e.h.x = base radius, e.h.y = life, e.h.z = back
      // e.h.w: positive for the tread (diameter scale), zero for a still source, negative for the floor.
      let hw = e.a.w; let ht = e.b.w; let back = e.h.z;
      let water = ek == 10u || ek == 11u;
      let tyre = water && e.h.w > 0.0;
      // Sample a band around each class mean. Weight its area inversely by diameter,
      // keeping area * diameter / 3 equal to the water volume assigned by the CPU.
      let spread = select(1.0, 0.72 + 0.56 * q.a.w, tyre);
      let area = e.c.w / spread;
      let mean = select(select(40e-6, 250e-6, ek == 11u), select(450e-6, 900e-6, tyre), sheet);
      let diameter = mean * spread * max(1.0, e.h.w);
      var hy = 0.08 + ht * r.y;
      var ph = 0.0;
      if (tyre) {
        // Off the tread the spray is a flat fan along the tyre's tangents (see kind 1): at a distance behind the
        // contact patch it stands as high as its tangent has climbed, not as high as the tyre
        ph = min(-0.15 * log(max(r.y, 1e-3)), 1.2);
        hy = min(0.04 + back * r.z * tan(ph), ht);
      }
      // (the sheets a tyre throws out to its sides break into mist too: its spray starts a quarter of a metre
      // wider than the tread on either side)
      let hwS = hw + select(0.0, select(0.25, 0.08, sheet), tyre);
      let across = select(r.x, fract(phase + rf(s - i * 31u + lo * 397u)), water);
      var pt = e.p.xyz + rt * ((2.0 * across - 1.0) * hwS) + up * hy - f * (back * r.z);
      // Resolve the outlet in the car's own frame, before moving it back to the birth time.
      // Projecting after the sweep collapsed all the arch samples onto one plane per frame.
      var lq: vec3f;
      let hit = carHit(pt, &lq);
      if (hit >= 0) {
        let c = airU.cars[hit];
        let tail = c.r.w - lq.z;
        if (tyre && c.b.x - abs(lq.x) < tail && lq.z < -0.4) {
          pt += c.r.xyz * (sign(lq.x) * (c.b.x + 0.06) - lq.x);
        } else {
          pt -= c.f.xyz * (tail + 0.12);
        }
      }
      var rad0 = e.h.x * (0.75 + 0.55 * rnd(s, 5u));
      // Widen fresh puffs until optical depth falls below 0.45 for spray and about one for smoke and dust. This
      // lets adjacent puffs overlap without adding water.
      let peak = select(1.2, select(0.24, 0.16, sheet), water);
      rad0 = max(rad0, sqrt(area / (0.865 * peak)));
      let life = e.h.y * (0.72 + 0.56 * rnd(s, 6u));
      var initV: vec3f;
      if (water) {
        // A puff of spray starts with what threw it and no more, and from there the air has it (step): the drops'
        // own drag stops the coarse ones within a metre and the mist within centimetres, and it is the diffuser's
        // upwash and the wing's vortex pair that lift the plume behind the car
        if (hit >= 0 || e.h.w == 0.0) {
          initV = e.v.xyz * 0.5;                                     // shed inside an arch, or squeezed from a locked tyre
        } else if (tyre) {
          let drop = e.v.xyz + U * (-f * cos(ph) + up * sin(ph));     // the tread's own velocity where the water left it
          initV = select(mix(e.v.xyz * 0.4, drop, 0.3), drop, ek == 11u);
        } else {
          // the floor's air leaves at about 0.7 U past the car, flat at the road and at the ramp's 17 degrees under it
          let fr = 0.3 + 0.2 * rnd(s, 7u);
          initV = e.v.xyz * fr + up * ((1.0 - fr) * U * tan(0.297 * r.y));
        }
        initV += rt * ((rnd(s, 8u) - 0.5) * 0.1 * U);
      } else {
        initV = e.v.xyz * 0.38 + up * (U * 0.32 * (0.45 + 0.7 * rnd(s, 7u)) + select(0.0, 0.9, ek == 12u))
              + rt * ((rnd(s, 8u) - 0.5) * max(U * 0.12, 1.5));
      }
      q.p = vec4f(pt, rad0);
      q.v = vec4f(initV, 0.0);
      // q.a: x = kind, y = life, z = peak opacity, w = random spin/texture seed
      q.a = vec4f(f32(ek), life, area, select(q.a.w, diameter, water));
    }
    default: { return; }
  }
  // (all but the exhaust's flame, which stays at its pipe: a car leaves over a metre of road behind it in a frame, and
  // stones and sparks born at one point of it flew as a clump a frame)
  if (ek != 8u) {
    q.p = vec4f(q.p.xyz - e.v.xyz * sweep, q.p.w);
    // step() advances a newly emitted parcel only for the part of this tick it existed.
    q.v.w = sweep - pu.sim.x;
  }
  parts[(u32(pu.sim.z) + i) % NCPU] = q;
}

fn litSolid(p: vec3f, alb: vec3f, toCam: vec3f, facing: f32) -> vec3f {
  let irr = textureSampleLevel(irrCube, lin, normalize(vec3f(0.0, 1.0, 0.0) + toCam * 0.5), 0.0).rgb;
  let ls = lampsAt(p, toCam, 0.3, 4u);
  return alb * (irr + (view.sunColor.rgb * sunVis(p) * facing + ls * 0.5) / PI);
}
fn pushDraw(i: u32, col: vec3f) {
  drawList.main[atomicAdd(&ctl[1], 1u)] = Item(col, i);
}

// A stone or a spark meets the ground. In a bounce friction takes mu (1 + e) of the speed it lands with, once, off the
// speed along the ground; at rest on it, mu g over the time.
fn rebound(v: vec3f, e: f32, mu: f32, dt: f32) -> vec3f {
  if (v.y >= 0.0) { return v; }
  let vt = vec3f(v.x, 0.0, v.z);
  let bounces = v.y < -0.3;
  let loss = mu * select(9.81 * dt, -(1.0 + e) * v.y, bounces);
  return vt * max(0.0, 1.0 - loss / max(length(vt), 1e-4)) + vec3f(0.0, select(0.0, -e * v.y, bounces), 0.0);
}

// Include the full shutter path, billboard width and a little slack for projection roundoff.
fn visible(p: vec3f, r: f32) -> bool {
  let c = projectLocal(view.viewProj, (p - view.camPos.xyz) - view.eyeLo.xyz);
  let k = 1.0 / view.misc.xy;
  let j = 1.0 + abs(view.jitter.xy);
  return c.w > 0.2 && all(abs(c.xy) <= c.w + (r + 0.01) * sqrt(k * k + j * j));
}
fn streakVisible(p: vec3f, v: vec3f, d: f32, water: bool, dist: f32) -> bool {
  let px = dist * view.misc.y * 2.0 / view.size.y;
  let path = length(v - pu.cam.xyz) * select(1.0 / 60.0, 0.00453, water);
  return visible(p, 2.1 * max(d, 1.6 * px) + 0.5 * path);
}

fn advance(i: u32, kind: u32, old: P) -> P {
  var q = old;
  let dt = pu.sim.x + min(0.0, q.v.w);
  let seed = i * 0x2545F491u + u32(pu.sim.y) * 0x9E3779B9u;
  q.v.w += pu.sim.x;
  if (q.v.w >= q.a.y) { return P(); }
  var p = q.p.xyz; var v = q.v.xyz;
  let ua = airAt(p);
  let wind = airU.wind.xyz;
  let gr = groundAt(p.xz);
  // Volumetric spray / smoke / dust puffs (kinds 10..14)
  if (kind >= 10u) {
    // Wake turbulence adds 18% of the velocity excess to 0.4 m/s. Split it evenly between advection and
    // spreading to keep mist continuous.
    let gusts = eddies(p - wind * view.camPos.w, view.camPos.w) * ((0.18 * length(ua - wind) + 0.4) * select(1.0, 0.5, kind <= 11u));
    let wallDamp = sat((p.y - gr.x) / 0.8);
    // (smoke leaves the tyre a few hundred degrees hot and mixes with the air within a second: it rises a little)
    let buoy = select(0.0, 0.5 * exp(-q.v.w / 0.8), kind == 12u);
    // (over the road the wake's eddies are flattened: its gusts along the ground run about a third stronger than
    // those up and down, as in any flow beside a wall, so a plume spreads wider than it does tall)
    let targetU = ua + gusts * vec3f(1.35, wallDamp, 1.35) + vec3f(0.0, buoy, 0.0);
    // A puff is air carrying its drops or grains, and moves as they do in that air: under their own drag and
    // weight. 40 um mist answers in 5 ms and falls at 5 cm/s, so it goes wherever the wake goes; a 250 um drop of
    // the roostertail carries about a metre at 250 km/h before the air has it, and falls at 1 m/s; smoke is the air
    var dP = q.a.w; var rhoP = RHO_W;
    if (kind == 12u) { dP = 2.0e-6; } else if (kind >= 13u) { dP = 50.0e-6; rhoP = 2650.0; }
    v = dragStep(&p, v, targetU, dP, rhoP, 1.0, dt);
    // Grow puff radius over lifetime, capped physically so plumes never turn into giant milky screen walls
    let growRate = select(select(0.68, 0.82, kind == 10u), 0.48, kind == 11u);
    let maxRad = select(select(2.2, 4.0, kind == 10u), 1.5, kind == 11u);
    var grow = growRate * (1.0 + 0.025 * length(ua - wind)) / (1.0 + q.p.w * 0.65);
    // Spread by diffusivity over puff radius. This fills gaps in the turbulent near wake.
    if (kind <= 11u) { grow = max(grow, 0.9 * (0.18 * length(ua - wind) + 0.4) * 0.35 / max(q.p.w, 0.2)); }
    // Smoke and dust are spread by the same turbulence alone (and the air's own, slow mixing), so a puff's width goes
    // as the root of its age: a lock's trail is a metre across a second behind the car, where the wake still stirs
    // it, and spreads far more slowly once the wake has died
    else { grow = 0.08 + 0.5 * (0.18 * length(ua - wind) + 0.4) * 0.35 / max(q.p.w, 0.15); }
    let rad = min(q.p.w + dt * grow, select(maxRad, 3.0, kind >= 12u));
    // Keep puffs skimming cleanly above the road surface (never sinking underneath asphalt)
    let floorY = gr.x + rad * 0.25;
    if (p.y < floorY) {
      p.y = floorY;
      if (v.y < 0.0) { v.y *= -0.15; }
    }
    // The roostertail's 250 um drops fall at about a metre a second: near the road the sheet loses them to it, over
    // the time they take to fall through it (the mist's 40 um drops, at 5 cm/s, hang)
    if (kind == 11u && p.y - gr.x < 1.5 * rad) { q.a.z *= exp(-dt * 0.5 * (dP / 250e-6) / max(rad, 0.15)); }
    // Dust settles: its fines, 20 to 60 um, fall at a decimetre or two a second, out of a cloud a metre or two tall
    if (kind >= 13u) { q.a.z *= exp(-dt * 0.2 / max(p.y - gr.x + rad, 0.3)); }
    q.p = vec4f(p, rad);
    q.v = vec4f(v, q.v.w);
    return q;
  }

  var uf = ua;
  if (kind == 1u) {
    q.b.w -= dt;
    if (q.b.w <= 0.0) {
      let sg = 0.4 * length(ua - wind) + 0.5;
      q.b = vec4f(vec3f(gauss2(seed), gauss2(seed + 3u).x) * sg, clamp(0.5 / sg, 0.03, 1.0));
    }
    uf = ua + q.b.xyz * vec3f(1.0, sat((p.y - gr.x) / 0.5), 1.0);
  }
  switch kind {
    case 1u: {
      var d = q.p.w; var n = q.a.z;
      let ur = length(v - uf);
      // A drop the air tears at with a Weber number over 12 does not survive: it bags and bursts into ones that do,
      // in about 5 (d / u) sqrt(rho_w / rho_a) (Pilch and Erdman). So nothing leaves a tyre at 70 m/s as a 2 mm drop
      // and flies off over the catch fence: it is a quarter-millimetre mist within a few hand-widths
      let dWe = 12.0 * SIG_W / (RHO_A * max(ur * ur, 1.0));
      if (d > dWe) {
        let dn = mix(d, dWe, 1.0 - exp(-dt * ur / (5.0 * d * 28.9)));
        n *= d * d * d / (dn * dn * dn);
        d = dn;
      }
      v = dragStep(&p, v, uf, d, RHO_W, dropShape(d), dt);
      let ur2 = length(v - uf);
      let re = RHO_A * ur2 * d / MU_A;
      let d2 = d * d - 8.0 * 2.5e-5 * 1.28e-5 * (1.0 - pu.sun.z) * (1.0 + 0.3 * sqrt(re) * 0.843) * dt;
      if (d2 < 2.25e-8) { return P(); }
      d = sqrt(d2);
      if (p.y < gr.x) {
        let film = select(0.0, pu.sun.y, gr.y < 1.5);
        splash(vec3f(p.x, gr.x, p.z), v, vec3f(0.0), d, n, vec3f(0.0, 1.0, 0.0), film, seed + 200u);
        return P();
      }
      var lq: vec3f;
      if (carHit(p, &lq) >= 0) { return P(); }
      q.p = vec4f(p, d); q.v = vec4f(v, q.v.w); q.a.z = n;
    }
    case 4u, 6u: {
      let d = q.p.w;
      let rho = select(2650.0, 1500.0, kind == 6u);
      v = dragStep(&p, v, ua, d, rho, 1.3, dt);
      let r = 0.5 * d;
      if (p.y < gr.x + r) {
        p.y = gr.x + r;
        let soft = gr.y > 1.5;
        let e = select(select(0.45, 0.2, soft), 0.1, kind == 6u);
        v = rebound(v, e, select(0.4, 0.7, soft), dt);
      }
      q.p = vec4f(p, d); q.v = vec4f(v, q.v.w);
    }
    case 5u: {
      let L = q.p.w;
      var nrm = q.b.xyz;
      let area = L * L * 0.25;
      let m = area * 0.25e-3 * 900.0;
      let urel = v - uf;
      let un = dot(urel, nrm);
      let ut = urel - un * nrm;
      let F = -0.5 * RHO_A * area * (1.17 * abs(un) * un * nrm + 0.05 * length(ut) * ut);
      v = v + dt * (F / m + GRAV);
      let ur = length(urel);
      var om = q.a.z;
      if (ur > 0.05) {
        let ud = urel / ur;
        let ax = cross(nrm, ud * sign(un));
        let s2 = length(ax);
        let I = m * L * L / 12.0;
        om += dt * (0.25 * RHO_A * ur * ur * area * L * s2 / I - 2.0 * ur / L * om);
        if (s2 > 1e-3) {
          let k = ax / s2;
          let a = om * dt;
          nrm = nrm * cos(a) + cross(k, nrm) * sin(a) + k * dot(k, nrm) * (1.0 - cos(a));
        }
      }
      om = clamp(om, -150.0, 150.0);
      p += v * dt;
      if (p.y < gr.x + 0.002) { p.y = gr.x + 0.002; v = vec3f(0.0); nrm = vec3f(0.0, 1.0, 0.0); om = 0.0; }
      q.p = vec4f(p, L); q.v = vec4f(v, q.v.w); q.b = vec4f(normalize(nrm), 0.0); q.a.z = om;
    }
    case 7u: {
      let d = q.p.w;
      let ur = length(v - ua);
      v = dragStep(&p, v, ua, d, 4500.0, 1.0, dt);
      if (p.y < gr.x + 0.001) {
        p.y = gr.x + 0.001;
        v = rebound(v, 0.35, 0.4, dt);
      }
      var T = q.a.z;
      q.b.w -= dt;
      if (q.b.w <= 0.0) {
        let re = RHO_A * ur * d / MU_A;
        let h = (2.0 + 0.6 * sqrt(re) * 0.89) * 0.066 / d;
        let loss = h * (T - 290.0) + 0.7 * 5.67e-8 * (T * T * T * T - 7.0e9);
        T -= loss * 6.0 / (4500.0 * 700.0 * d) * dt;
      }
      if (T < 750.0) { return P(); }
      q.p = vec4f(p, d); q.v = vec4f(v, q.v.w); q.a.z = T;
    }
    case 8u: {
      // (the next frame places the flame afresh at the pipe; while time stands still it stays)
      if (q.a.y < 0.9) { return P(); }
      q.a.y = 0.8;
    }
    default: { return P(); }
  }
  return q;
}

@compute @workgroup_size(64) fn step(@builtin(global_invocation_id) gid: vec3u) {
  let slot = gid.x + u32(pu.n.z);
  let i = select((gid.x + u32(pu.cam.w)) % NCPU, slot, slot >= NCPU);
  var q = parts[i];
  if (q.a.y <= 0.0) { return; }
  let kind = u32(q.a.x + 0.5);
  if (pu.sim.x > 0.0) {
    q = advance(i, kind, q);
    if (q.a.y <= 0.0) { parts[i].a.y = 0.0; return; }
    parts[i] = q;
  }
  // Cull and light the position the vertex stage will actually see, even in a paused race.
  let p = q.p.xyz;
  let toCam = view.camPos.xyz - p;
  let dist = length(toCam);
  let tc = toCam / max(dist, 1e-3);

  if (kind >= 10u) {
    let frac = sat(q.v.w / q.a.y);
    let rad = q.p.w;
    // The volume handles extinction. Near the tyres, resolve glints within a young
    // sheet as well. Their footprint travels and disperses with the parent parcel.
    let flecks = kind == 11u && dist < 16.0 && q.v.w < 0.18 && dot(-tc, view.camFwd.xyz) > 0.3;
    var mirrored = false;
    for (var m = 0; m < i32(pu.n.w) && !mirrored; m++) {
      mirrored = true;
      for (var k = 0; k < 5; k++) {
        if (dot(pu.mirror[5 * m + k], vec4f(p, 1.0)) <= -2.0 * rad) { mirrored = false; break; }
      }
    }
    if (!mirrored && ((pu.n.y > 0.5 && !flecks) || !visible(p, 2.1 * rad))) { return; }

    // Frustum & distance cull before lighting (keep puffs within 120 m behind the camera that a mirror can see)
    let behind = dot(-tc, view.camFwd.xyz) < -0.15;
    if (dist > 240.0 || (behind && (!mirrored || dist > 120.0))) { return; }
    // A fixed 50 ms fade keeps short tyre trails visible. Opacity falls with inverse area.
    let env = smoothstep(0.0, 0.012, q.v.w) * (1.0 - smoothstep(0.12, 1.0, frac));
    var op = 0.0;
    if (kind >= 12u) {
      // Smoke and dust carry a cross-section, q.a.z, as the spray does (below), and thin as they spread
      op = min((1.0 - exp(-q.a.z / (0.865 * rad * rad))) * smoothstep(0.0, 0.015 / max(q.a.y, 0.05), frac) * (1.0 - smoothstep(0.7, 1.0, frac)), 0.6);
    } else {
      // Extinction cross-section q.a.z = 3V/d in m². The clipped (1−r²)^2.15 profile integrates to 0.865
      // radius², so dividing by that area conserves water as a puff expands.
      op = min((1.0 - exp(-q.a.z / (0.865 * rad * rad))) * env, 0.38);
    }
    if (op < 0.004) { return; }

    // Species-specific Mie scattering: Sun (shadowed) + Sky/Ground ambient + Floodlights + Red Rain/Brake Lights
    let cSun = dot(-view.sunDir.xyz, tc);
    let sunE = view.sunColor.rgb * sunVis(p);
    // At road level assume 60% of open sky above and dark wet asphalt below. Each hemisphere contributes half
    // of the probe's E/π.
    let up = textureSampleLevel(irrCube, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
    let amb = 0.5 * (0.6 * up + min(textureSampleLevel(irrCube, lin, vec3f(0.0, -1.0, 0.0), 0.0).rgb, 0.12 * up));
    let sp = max(kind, 11u) - 11u;
    var ls = lampsAt(p, tc, 1.2, sp);
    if (sp == 0u) { ls /= 1.0 + max(ls.r, max(ls.g, ls.b)) * view.sunColor.w / 0.62; }
    let col = ALB[sp] * (sunE * phaseOf(sp, cSun) + amb + ls);
    let glint = select(0.0, (1.0 - smoothstep(0.055, 0.18, q.v.w)) * (1.0 - smoothstep(6.0, 16.0, dist)), flecks);
    parts[i].b = vec4f(col, op);
    if (mirrored || pu.n.y < 0.5) {
      let bin = 511u - min(511u, u32(dist * 2.0));
      drawList.keys[atomicAdd(&ctl[9], 1u)] = (bin << 17u) | i;
    }
    if (pu.n.y > 0.5 && glint > 0.0) { pushDraw(i, vec3f(glint)); }
    return;
  }

  if (kind == 8u) {
    if (visible(p, 2.0 * q.p.w)) { pushDraw(i, q.b.xyz); }
    return;
  }
  if (kind == 1u && (q.p.w <= 2.5e-4 || dist >= 35.0)) { return; }
  if (!streakVisible(p, q.v.xyz, q.p.w, kind == 1u, dist)) { return; }
  switch kind {
    case 1u: { pushDraw(i, lampsAt(p, tc, 0.3, 0u) + view.sunColor.rgb * sunVis(p) * phaseOf(0u, dot(-view.sunDir.xyz, tc))); }
    case 4u, 6u: {
      let alb = select(vec3f(0.42, 0.39, 0.34), vec3f(0.16, 0.12, 0.08), kind == 6u);
      if (dist < 110.0) { pushDraw(i, litSolid(p, alb, tc, 0.5)); }
    }
    case 5u: {
      let facing = 0.5 + 0.5 * abs(dot(q.b.xyz, view.sunDir.xyz));
      if (dist < 85.0) { pushDraw(i, litSolid(p, vec3f(0.10, 0.16, 0.05), tc, facing)); }
    }
    case 7u: { pushDraw(i, planck(q.a.z) * 0.7); }
    default: {}
  }
}

@compute @workgroup_size(64) fn flush(@builtin(global_invocation_id) gid: vec3u) {
  let n = min(atomicLoad(&ctl[4]), NQ);
  if (gid.x >= n) { return; }
  parts[NCPU + (atomicLoad(&ctl[5]) + gid.x) % NQ] = queue[gid.x];
}
@compute @workgroup_size(1) fn ctlNext() {
  atomicStore(&ctl[1], 0u);
  atomicStore(&ctl[9], 0u);
  drawList.count = 0u;
  if (pu.sim.x == 0.0) { return; }
  let n = min(atomicLoad(&ctl[4]), NQ);
  atomicStore(&ctl[5], (atomicLoad(&ctl[5]) + n) % NQ);
  atomicStore(&ctl[4], 0u);
}
// Half-metre radial bins. A single workgroup counts, scans and scatters the visible puffs.
var<workgroup> density: array<atomic<u32>, 512>;
${WGSL_SCAN}
@compute @workgroup_size(256) fn orderPuffs(@builtin(local_invocation_index) lid: u32) {
  let n = atomicLoad(&ctl[9]);
  if (lid == 0u) {
    drawList.count = n;
    if (pu.n.y < 0.5) { atomicAdd(&ctl[1], n); }
  }
  for (var i = lid; i < n; i += 256u) { atomicAdd(&density[drawList.keys[i] >> 17u], 1u); }
  workgroupBarrier();
  let k = lid * 2u;
  let a = atomicLoad(&density[k]);
  let start = exclusive256(a + atomicLoad(&density[k + 1u]), lid);
  atomicStore(&density[k], start);
  atomicStore(&density[k + 1u], start + a);
  workgroupBarrier();
  for (var i = lid; i < n; i += 256u) {
    let key = drawList.keys[i];
    drawList.puffs[atomicAdd(&density[key >> 17u], 1u)] = key & 0x1ffffu;
  }
}

`;

const DRAW = /* wgsl */`
${WGSL_SHARED}
${WGSL_RANDOM}
${WGSL_P}
@group(0) @binding(8) var<storage, read> parts: array<P>;
${WGSL_PU}
${DRAW_LISTS}
${bindings({
  view: uniform('View'), pu: uniform('PU'), drawList: read('Lists'), skyCube: texCube,
  lin: 'sampler', depthTex: depth2d, cockpitGlass: tex2d, skyUp: read('SkyUp'),
})}

// Integrate the projected Gaussian footprint over a Gaussian shutter. Return the time
// nearest the pixel, the normalized integral and its peak. Evaluating the residual there
// avoids subtracting two large numbers for very thin streaks at speed.
fn streakIntegral(offset: vec3f, path: vec3f, ray: vec3f, invSigma2: f32, window: f32) -> vec3f {
  let q = offset - ray * dot(offset, ray);
  let d = path - ray * dot(path, ray);
  let precisionT = dot(d, d) * invSigma2 + 1.0 / (window * window);
  let t = -dot(q, d) * invSigma2 / precisionT;
  let residual = q + d * t;
  let falloff = dot(residual, residual) * invSigma2 + (t * t) / (window * window);
  let peak = inverseSqrt(precisionT) / window;
  return vec3f(t, exp(-0.5 * falloff) * peak, peak);
}

// Swept-body impostors; a water drop refracts the sky cube
fn dropAxis(d: f32) -> f32 { let D = d * 100.0; return clamp(1.0048 + 0.0057 * D - 2.628 * D * D + 3.682 * D * D * D - 1.677 * D * D * D * D, 0.5, 1.0); }
fn sweptBody(d: vec3f, c: vec3f, D: vec3f, rd: f32, ab: f32, tlo: f32, thi: f32) -> vec4f {
  let S = vec3f(1.0, 1.0 / ab, 1.0);
  let co = c * S;
  let dn = normalize(d * S);
  let Ds = D * S;
  let q0 = co - dn * dot(co, dn);
  let qD = Ds - dn * dot(Ds, dn);
  let A = dot(qD, qD); let B = 2.0 * dot(q0, qD); let C = dot(q0, q0) - rd * rd;
  var t0 = tlo; var t1 = thi;
  if (A < 1e-14) {
    if (C > 0.0) { return vec4f(0.0); }
  } else {
    let disc = B * B - 4.0 * A * C;
    if (disc <= 0.0) { return vec4f(0.0); }
    let s = sqrt(disc);
    t0 = max(tlo, (-B - s) / (2.0 * A)); t1 = min(thi, (-B + s) / (2.0 * A));
    if (t1 <= t0) { return vec4f(0.0); }
  }
  let qm = q0 + (0.5 * (t0 + t1)) * qD;
  let h = sqrt(max(rd * rd - dot(qm, qm), 0.0));
  let P = -qm - dn * h;
  return vec4f(normalize(P * S), t1 - t0);
}
fn envL(dir: vec3f) -> vec3f { return textureSampleLevel(skyCube, lin, dir, 1.0).rgb; }
fn waterLook(d: vec3f, n: vec3f) -> vec3f {
  let c1 = sat(dot(-d, n));
  let F1 = 0.02 + 0.98 * pow(1.0 - c1, 5.0);
  let t1 = refract(d, n, 0.75);
  let n2 = normalize(n + t1 * (-2.0 * dot(t1, n)));
  var t2 = refract(t1, -n2, 1.333);
  if (dot(t2, t2) < 0.5) { t2 = reflect(t1, -n2); }
  let F2 = 0.02 + 0.98 * pow(1.0 - sat(dot(t1, n2)), 5.0);
  return F1 * envL(reflect(d, n)) + (1.0 - F1) * (1.0 - F2) * envL(t2);
}

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,  // eye-relative, as is the centre
  @location(1) @interpolate(flat) col: vec4f,
  @location(2) @interpolate(flat) c: vec4f,        // centre xyz, w kind
  @location(3) @interpolate(flat) mv: vec4f,       // motion xyz (or puff seed/frac/sheet), w true radius
  @location(4) @interpolate(flat) rd: vec4f,       // drawn radius, axis ratio / linZ, cutting half-w, flake/keep0
  @location(5) uv: vec2f,                          // quad local [-1..1] for volumetric puffs
  @location(6) @interpolate(flat) keep: vec2f,     // exposure interval kept outside cabin
}
struct FOut { @location(0) color: vec4f, @location(1) vel: vec4f, @location(2) mask: vec4f }

${WGSL_CABIN('pu')}

@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut { return projectFx(vi, ii, false); }
@vertex fn vs_mirror(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut { return projectFx(vi, ii, true); }
fn projectFx(vi: u32, ii: u32, mirror: bool) -> VOut {
  var o: VOut;
  var item: Item;
  let n = select(drawList.count, 0u, pu.n.y > 0.5);
  if (mirror || ii < n) { item.id = drawList.puffs[ii]; } else { item = drawList.main[ii - n]; }
  let d = parts[item.id];
  // B,C,A,D strip retains the original ABC / ACD diagonal and winding.
  let q = vec2f(select(-1.0, 1.0, vi < 2u), select(-1.0, 1.0, (vi & 1u) != 0u));
  let kind = d.a.x;
  let rel = (d.p.xyz - view.camPos.xyz) - view.eyeLo.xyz;
  let dist = length(rel);
  let linZ = dot(rel, view.camFwd.xyz);

  // Volumetric spray / smoke / dust puffs (kinds 10..14)
  if (mirror || kind >= 9.5) {
    let rad = d.p.w;
    let integrated = !mirror && pu.n.y > 0.5;
    if (linZ <= 1.3) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
    // A field of twenty cars carries thousands of puffs that have thinned to a few per cent, each a quad of soft,
    // noise-shaped fragments over the ones behind it: 8 ms of a frame. Together they are the wall of spray behind
    // pack. Thin only smoke and dust. Give each puff a fixed threshold so it cannot flicker with age.
    let pattern = select(d.a.w, rf(item.id * 7919u), kind < 11.5);
    let frac = sat(d.v.w / d.a.y);
    let sheet = kind == 11.0;
    var puffA = d.b.a;
    if (!mirror) { puffA *= mix(chaseWater(rel, view.follow), 1.0, select(smoothstep(0.25, 0.7, puffA), 0.0, kind < 11.5)); }
    if (kind >= 11.5 && puffA < 0.045) {
      if (fract(pattern * 7.31) * 0.045 > puffA) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
      puffA = 0.045;
    }
    // Velocity-elongated billboard for coarse tyre roostertails (kind 11) and spray sheets
    let camRelV = d.v.xyz - pu.cam.xyz;
    let spd = length(camRelV);
    let toCam = -rel / max(dist, 1e-3);
    var upAxis = view.camUp.xyz;
    var rtAxis = view.camRight.xyz;
    var rx = rad; var ry = rad;
    if (sheet && spd > 4.0) {
      let vProj = camRelV - toCam * dot(camRelV, toCam);
      let vl = length(vProj);
      if (vl > 1.0) {
        upAxis = vProj / vl;
        rtAxis = normalize(cross(upAxis, toCam));
        ry = rad * (1.0 + min(vl * 0.025, 0.85));
        rx = rad * 0.85;
        puffA *= rad * rad / (rx * ry);
      }
    } else {
      // Gentle per-puff rotation so no two billows look alike
      let ang = pattern * 6.2831853 + frac * 1.1;
      let ca = cos(ang); let sa = sin(ang);
      rtAxis = view.camRight.xyz * ca + view.camUp.xyz * sa;
      upAxis = -view.camRight.xyz * sa + view.camUp.xyz * ca;
    }
    // Bound the fragment test below. Outside this radius even the brightest
    // noise sample cannot reach the cutoff. Keep UVs in the original units
    // (including the spray flecks) and allow for world-space rounding.
    let peak = select(1.32, 0.87, kind < 11.5);
    let alphaMax = select(peak * min(puffA * smoothstep(1.3, 4.2, linZ), 0.8), 1.32 * puffA, integrated);
    if (alphaMax <= 0.004) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
    let edge2 = 1.0 - pow(0.004 / alphaMax, 1.0 / 2.15);
    let extent = min(1.0, sqrt(clamp(edge2, 0.0, 0.84)) + 0.005 + 0.003 / max(rx, 0.001));
    let uv = q * extent;
    let wp = rel + rtAxis * (uv.x * rx) + upAxis * (uv.y * ry);
    o.pos = projectLocal(view.viewProj, wp);
    o.wp = wp;
    o.col = vec4f(d.b.rgb, puffA);
    o.c = vec4f(rel, kind);
    o.mv = vec4f(pattern, frac, select(0.0, 1.0, sheet), rad);
    // Number of fleck cells across the radius and their projected size in pixels.
    let cells = max(3.0, rad / 0.036);
    let pixels = rx * view.size.y / (max(linZ, 0.1) * 2.0 * view.misc.y * cells);
    o.rd = vec4f(cells, max(linZ, 0.1), pixels, select(0.0, item.rgb.x, integrated));
    o.uv = uv;
    o.keep = vec2f(-0.5, 0.5);
    return o;
  }

  let toCam = -rel / max(dist, 1e-3);
  if (linZ < 0.25) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  if (kind > 7.5) {
    // The exhaust flame's box: a card across its middle, facing the camera, that holds all of it from any side.
    let mid = rel + item.rgb * (0.5 * d.p.w);
    let look = normalize(mid);
    let flat3 = item.rgb - look * dot(item.rgb, look); let slant = length(flat3);
    let up = select(view.camUp.xyz, flat3 / max(slant, 1e-4), slant > 0.02);
    let wide = FLAME_WIDE * d.p.w;
    let wp = mid + up * (q.y * (0.5 * d.p.w * slant + wide) * 1.1) + normalize(cross(up, look)) * (q.x * wide * 1.1);
    o.pos = projectLocal(view.viewProj, wp);
    o.wp = wp; o.col = vec4f(item.rgb, d.p.w); o.c = vec4f(rel, kind); o.mv = vec4f(d.b.w, d.a.z, d.a.w, 0.0); o.uv = q;
    return o;
  }
  // Afterlight's detached beads light up for a fraction of the shutter. Keep one
  // duration per bead throughout its flight, also for secondary road splashes.
  let shutter = clamp(view.pad.x * view.camFwd.w, 1.0 / 480.0, 1.0 / 60.0);
  let sh = select(shutter, min(shutter, 0.00261 + 0.00191 * d.a.w), kind < 1.5);
  let path = (d.v.xyz - pu.cam.xyz) * sh;
  let len = length(path);
  let axis = select(normalize(cross(toCam, view.camRight.xyz)), path / max(len, 1e-6), len > 1e-5);
  // Clip coarse water drop streaks strictly outside the closed cockpit cabin!
  var keep = vec2f(0.0, 1.0);
  if (kind < 1.5 && pu.cabLo.w > 0.5) {
    let a0 = d.p.xyz - axis * (0.5 * len);
    keep = outsideCabin(a0, a0 + axis * len);
    if (keep.y <= keep.x) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  }
  let pm = rel + axis * (len * ((keep.x + keep.y) * 0.5 - 0.5));
  let lk = len * (keep.y - keep.x);
  let px = dist * view.misc.y * 2.0 / view.size.y;
  let flake = kind > 4.5 && kind < 5.5;
  let r = 0.5 * d.p.w;
  let spark = kind > 6.5 && kind < 7.5;
  let width = select(select(max(d.a.z, 1.0), d.a.w, kind < 1.5 || spark), d.p.w * 0.25, flake);
  let rd = max(select(r, width, flake), px * select(0.7, 1.58, spark));
  let L = select(lk + 2.0 * rd, max(lk + 2.0 * r, 2.0 * rd), flake);
  let side = normalize(cross(axis, toCam) + vec3f(1e-5, 0.0, 0.0));
  let wp = pm + axis * (q.y * 0.5 * L) + side * (q.x * rd * 1.05);
  o.pos = projectLocal(view.viewProj, wp);
  o.wp = wp;
  let opacity = select(sat(d.a.y - d.v.w), min(d.a.z, 2.0), kind < 1.5);
  o.col = vec4f(item.rgb, select(opacity, 0.0, spark));
  if (kind < 1.5) { o.col.a *= chaseWater(rel, view.follow); }
  o.c = vec4f(rel, kind);
  o.mv = vec4f(path, r);
  o.rd = vec4f(rd, select(1.0, dropAxis(d.p.w), kind < 1.5), width, select(0.0, 1.0, flake));
  o.uv = q;
  o.keep = keep - 0.5;
  return o;
}

// Smoke and dust billow, in lumps from 0.42 to 1.32 of the mean; spray is an even mist.
fn puffDensity(uv: vec2f, seed: f32, frac: f32, water: bool, base: f32) -> f32 {
  if (water) { return sat(base * 0.87); }
  let p = uv * 3.0 + vec2f(seed * 23.7, seed * 41.3 - frac * 1.6);
  let n1 = vnoise2(p);
  let n2 = vnoise2(p * 2.25 + vec2f(7.3, -4.1));
  let billow = mix(0.42, 1.32, n1 * 0.62 + n2 * 0.38);
  return sat(base * billow);
}

// Afterlight resolves the silver flecks inside moving spray packets. Here the long
// axis follows tyre-water velocity. Integrate the footprint analytically so a
// subpixel glint converges to mean reflected light instead of blinking on and off.
fn sprayFlecks(uv: vec2f, seed: f32, cells: f32, pixels: f32) -> f32 {
  if (pixels <= 1.25) { return 0.0435; }
  let st = uv * cells * vec2f(1.0, 0.58) + seed * vec2f(37.1, 137.6);
  let tile = floor(st);
  let jitter = hash22(tile);
  let d = fract(st) - (0.25 + 0.5 * jitter);
  let radius = 0.048 + 0.066 * hash21(tile + vec2f(3.8, 16.1));
  let blur = 0.32 / max(0.1, pixels);
  let var2 = radius * radius + blur * blur;
  let spot = exp(-0.5 * dot(d, d) / var2) * radius * radius / var2;
  return mix(0.0435, spot, smoothstep(1.25, 3.5, pixels));
}

${WGSL_PLANCK}
// ---- The flame of fuel that lights behind an exhaust. A volume of burning gas, followed along each pixel's ray: a jet
// that leaves the lip, opens, is torn into tongues by eddies carried along it, and lifts off the pipe as it dies.
const FLAME_WIDE = 0.34;      // (its greatest radius, of its reach)
fn corner(c: vec3i, f: vec3f) -> f32 {
  var h = (u32(c.x) * 0x8da6b343u) ^ (u32(c.y) * 0xd8163841u) ^ (u32(c.z) * 0xcb1ab31fu);
  h = (h ^ (h >> 15u)) * 0x2c1b3c6du; h = (h ^ (h >> 12u)) * 0x297a2d39u; h ^= h >> 15u;
  let g = vec3f(vec3u(h, h >> 10u, h >> 20u) & vec3u(1023u)) / 511.5 - 1.0;
  return dot(g, f);
}
// Gradient noise, about -1 to 1.
fn curl3(p: vec3f) -> f32 {
  let c = vec3i(floor(p)); let f = fract(p); let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let o = vec2i(0, 1);
  let a = mix(mix(corner(c, f), corner(c + o.yxx, f - vec3f(o.yxx)), w.x), mix(corner(c + o.xyx, f - vec3f(o.xyx)), corner(c + o.yyx, f - vec3f(o.yyx)), w.x), w.y);
  let b = mix(mix(corner(c + o.xxy, f - vec3f(o.xxy)), corner(c + o.yxy, f - vec3f(o.yxy)), w.x), mix(corner(c + o.xyy, f - vec3f(o.xyy)), corner(c + o.yyy, f - vec3f(o.yyy)), w.x), w.y);
  return 1.4 * mix(a, b, w.z);
}
// At q (across, across, along; metres): x how much fuel burns there, 0 to 1; y the distance off the axis over the jet's radius.
fn burning(q: vec3f, reach: f32, age: f32, seed: f32) -> vec2f {
  let x = q.z / reach;
  let front = 1.0 - exp(-7.0 * (age + 0.05)); let lift = 0.75 * smoothstep(0.4, 1.0, age);
  if (x > front || x < lift - 0.12) { return vec2f(0.0, 9.0); }
  // (eddies ride with the gas at some 12 m/s, drawn out along it)
  let ride = vec3f(q.xy, 0.5 * q.z - 0.7 * age) + vec3f(seed * 17.3, seed * 9.1, seed * 31.7);
  let sway = vec2f(curl3(ride * vec3f(2.0, 2.0, 7.0)), curl3(ride * vec3f(2.0, 2.0, 7.0) + 41.0));
  let off = q.xy - sway * (0.16 * reach * x);
  let wide = 0.036 + reach * 0.24 * x * (1.0 - 0.45 * x);
  let r = length(off) / (wide * sqrt(sat((front - x) / 0.3)) + 1e-4);
  if (r > 2.2) { return vec2f(0.0, r); }
  let warp = ride + 0.035 * vec3f(curl3(ride * 11.0 + 5.0), curl3(ride * 11.0 + 19.0), 0.0);
  let eddy = 0.55 * curl3(warp * 13.0) + 0.3 * curl3(warp.yzx * 27.0) + 0.17 * curl3(warp.zxy * 55.0) + 0.09 * curl3(warp * 111.0);
  let torn = 1.0 - r + eddy * (0.5 + 2.2 * x) - 0.35 * x;
  return vec2f(smoothstep(0.0, 0.8, torn) * smoothstep(lift - 0.12, lift + 0.05, x + 0.1 * eddy + 1e-3), r);
}
fn flame(in: VOut) -> vec4f {
  let axis = in.col.xyz; let reach = in.col.w; let age = in.mv.x; let power = in.mv.y; let seed = in.mv.z;
  let ray = normalize(in.wp); let eye = -in.c.xyz;
  let ex = normalize(cross(axis, vec3f(0.0, 1.0, 0.0))); let ey = cross(ex, axis);
  let o = vec3f(dot(eye, ex), dot(eye, ey), dot(eye, axis)); let d = vec3f(dot(ray, ex), dot(ray, ey), dot(ray, axis));
  // the ray inside the cylinder round the jet, from the lip to its end, and in front of what stands there
  let wide = FLAME_WIDE * reach;
  let A = max(dot(d.xy, d.xy), 1e-6); let B = dot(o.xy, d.xy); let q = B * B - A * (dot(o.xy, o.xy) - wide * wide);
  if (q <= 0.0) { return vec4f(0.0); }
  let dz = select(d.z, 1e-5, abs(d.z) < 1e-5); let ends = vec2f(-o.z, reach - o.z) / dz;
  let near = max(max((-B - sqrt(q)) / A, min(ends.x, ends.y)), 0.05);
  var far = min((-B + sqrt(q)) / A, max(ends.x, ends.y));
  let depth = textureLoad(depthTex, clamp(vec2i(in.pos.xy), vec2i(0), vec2i(textureDimensions(depthTex)) - 1), 0);
  if (depth > 1e-6) { far = min(far, view.camRight.w / (depth * max(dot(ray, view.camFwd.xyz), 0.1))); }
  if (far <= near) { return vec4f(0.0); }
  const STEPS = 40;
  let dt = (far - near) / f32(STEPS);
  let start = fract(52.9829189 * fract(dot(floor(in.pos.xy), vec2f(0.06711056, 0.00583715))));
  var light = vec3f(0.0); var through = 1.0;
  for (var i = 0; i < STEPS; i++) {
    let at = o + d * (near + (f32(i) + start) * dt);
    let b = burning(at, reach, age, seed); let x = at.z / reach;
    // the premixed gas at the lip burns blue, before there is any soot
    let blue = exp(-3.0 * abs(b.y - 0.75)) * exp(-16.0 * x) * step(b.y, 2.0) * (1.0 - smoothstep(0.35, 0.6, age));
    light += through * dt * power * blue * vec3f(900.0, 2600.0, 9000.0);
    if (b.x <= 0.0) { continue; }
    // glowing soot: hottest where most burns, cooler towards the ragged end
    let soot = 3.6 * power * b.x * b.x * smoothstep(0.0, 0.12, x + 0.03);
    let kept = exp(-soot * dt);
    light += through * (1.0 - kept) * planck(1450.0 + 900.0 * b.x * b.x * (1.0 - 0.35 * x));
    through *= kept;
  }
  // A camera's film: each colour rolls off on its own, so the thick of the flame turns yellow and white, its thin edges orange.
  let film = 0.8 * log2(1.0 + light * view.sunColor.w) / view.sunColor.w;
  return vec4f(film, 1.0 - through);
}

fn shadeFx(in: VOut, mirror: bool) -> FOut {
  var o: FOut;
  o.vel = vec4f(0.0);
  let kind = in.c.w;
  let pix = vec2i(in.pos.xy);
  let fragZ = dot(in.wp, view.camFwd.xyz);

  // Pixel-exact closed-cockpit glazing occlusion: NEVER draw spray drops or mist inside the closed cabin!
  if (!mirror && (kind < 1.5 || kind >= 9.5)) {
    let gDim = vec2i(textureDimensions(cockpitGlass));
    if (gDim.x > 1) {
      let gm = textureLoad(cockpitGlass, clamp(pix, vec2i(0), gDim - 1), 0);
      if (gm.a > 0.5 && fragZ < gm.b + 0.06) { discard; }
    }
  }

  // Volumetric spray / smoke / dust puffs (kinds 10..14)
  if (mirror || kind >= 9.5) {
    // (the rim of a puff, under a fiftieth of its core, is cut before the noise and the depth read are paid for)
    let r2 = dot(in.uv, in.uv);
    if (r2 >= 0.84) { discard; }
    let base = pow(1.0 - r2, 2.15);
    if (in.col.a * base * 1.32 <= 0.004) { discard; }
    let dens = puffDensity(in.uv, in.mv.x, in.mv.y, kind < 11.5, base);
    if (dens <= 0.005) { discard; }
    let rad = in.mv.w;
    // Soft depth intersection against scene geometry so puffs never slice sharply through asphalt or cars
    let dDim = vec2i(textureDimensions(depthTex));
    let dz = textureLoad(depthTex, clamp(pix, vec2i(0), dDim - 1), 0);
    var soft = 1.0;
    if (dz > 1e-6) {
      let sceneZ = view.camRight.w / dz;
      soft = sat((sceneZ - fragZ + rad * 0.35) / max(rad * 0.85, 0.25));
    }
    // Wider near-camera fade prevents close puffs from turning into a flat milky veil across the windshield
    let nearFade = smoothstep(1.3, 4.2, in.rd.y);
    if (!mirror && in.rd.w > 0.0) {
      // Extinction has already been applied by the volume. These are specular returns only.
      let glitter = sprayFlecks(in.uv, in.mv.x, in.rd.x, in.rd.z);
      let e = in.col.rgb * (glitter * in.rd.w * dens * in.col.a * soft * nearFade * 3.5);
      o.color = vec4f(hdr3(e * view.preExp.x), 0.0);
      o.mask = vec4f(sat(luma(e) * view.sunColor.w * 2.0), 0.0, 0.0, 0.0);
      return o;
    }
    // Subtle top-to-bottom self-shading across each billow
    let shade = mix(0.84, 1.08, in.uv.y * 0.5 + 0.5);
    let a = sat(dens * in.col.a * soft * nearFade);
    if (a <= 0.004) { discard; }
    o.color = vec4f(hdr3(in.col.rgb * (shade * a * view.preExp.x)), a);
    // Calibrated reactive (r) + T&C (g) mask so FSR 3.1 never smears cars/road behind translucent spray
    // (velocity target writeMask is 0 on fx-draw so background surface motion vectors remain untouched!)
    o.mask = vec4f(sat(a * 2.2), sat(a * 0.9), 0.0, 0.0);
    return o;
  }

  if (kind > 7.5) {
    let f = flame(in);
    if (max(f.r, f.b) * view.sunColor.w < 0.002) { discard; }
    o.color = vec4f(hdr3(f.rgb * view.preExp.x), f.a);
    o.mask = vec4f(sat(2.0 * luma(f.rgb) * view.sunColor.w + f.a), 0.0, 0.0, 0.0);
    return o;
  }
  let ray = normalize(in.wp);
  if (in.rd.w > 0.5) {
    let a = sat(in.col.a * (in.mv.w * 2.0 * in.rd.z) / (in.rd.x * 2.0 * max(length(in.mv.xyz) + 2.0 * in.mv.w, 2.0 * in.rd.x)) * 4.0);
    o.color = vec4f(hdr3(in.col.rgb * (a * view.preExp.x)), a);
    o.mask = vec4f(a, 0.0, 0.0, 0.0);
    return o;
  }
  if (kind > 6.5 && kind < 7.5) {
    // A hot fragment is usually smaller than a pixel. Integrate it as a moving point
    // source and roll off its peak without clipping the cooler red end of the spectrum.
    let invSigma2 = 9.0 / (in.rd.x * in.rd.x);
    let streak = streakIntegral(in.c.xyz, in.mv.xyz, ray, invSigma2, 0.17);
    let radiance = in.col.rgb * (0.5 * in.mv.w * in.mv.w * invSigma2);
    // Compress the entire trail by its central intensity to preserve the Gaussian edges.
    let peak = max(radiance.r, max(radiance.g, radiance.b)) * streak.z;
    let limit = mix(1.25, 4.5, in.rd.z * in.rd.z);
    let e = radiance * (streak.y / (1.0 + peak * view.sunColor.w / limit));
    o.color = vec4f(hdr3(e * view.preExp.x), 0.0);
    o.mask = vec4f(sat(luma(e) * view.sunColor.w), 0.0, 0.0, 0.0);
    return o;
  }
  let hit = sweptBody(ray, in.c.xyz, in.mv.xyz, in.rd.x, in.rd.y, in.keep.x, in.keep.y);
  if (hit.w <= 0.0) { discard; }
  let k = in.mv.w / in.rd.x;
  let cover = hit.w * k * k;
  var L: vec3f;
  if (kind < 1.5) {
    let mean = skyUp.v.rgb;
    let silver = 0.464 + 3.71 * pow(in.rd.z, 7.0);
    L = mix(mean, waterLook(ray, hit.xyz), k * k) + silver * in.col.rgb;
  } else {
    L = in.col.rgb * (0.65 + 0.55 * sat(dot(hit.xyz, view.sunDir.xyz) * 0.5 + 0.5) * k);
  }
  // (a stone or clod stands for the m of its parcel, rd.z, that fly with it: under a pixel they cover m times its
  // share of it, gravel thrown up reading as the grey spray it is; nearer they are drawn as the one stone)
  var a = sat(cover * in.col.a);
  if (kind < 1.5) {
    let cap = 0.29 + 0.19 * in.rd.z;
    let area = 3.5 * a;
    a = cap * area / (cap + area);
  }
  if (kind > 3.5) { a = sat(min(cover * in.rd.z, hit.w) * in.col.a); }
  o.color = vec4f(hdr3(L * (a * view.preExp.x)), a);
  o.mask = vec4f(sat(a * 2.0), 0.0, 0.0, 0.0);
  return o;
}
@fragment fn fs(in: VOut) -> FOut { return shadeFx(in, false); }
@fragment fn fs_mirror(in: VOut) -> @location(0) vec4f { return shadeFx(in, true).color; }`;

// Keep logarithmic depth at every level. Wide Gaussians use coarser
// XY grids. Each tile lists only the levels reaching it.
const SPLAT_LEVELS = 7, SPLAT_TILE = 16;
const WGSL_SPLAT_U = /* wgsl */`
struct SplatU {
  lv: array<vec4u, ${SPLAT_LEVELS}>,   // per level: cells across, down, slices, and the index of its first cell
  depth: vec4f,          // x near (m), y far, z log(far / near), w log-depth step
  grid: vec4u,           // first mask word, words per cell, single species, masks per slice
  first: u32,
}`;

const SPLAT_CS = /* wgsl */`
${WGSL_SHARED}
${WGSL_SPLAT_U}
${WGSL_P}
${bindings({
  view: uniform('View'), su: uniform('SplatU'), parts: read('array<P>'),
  acc: readWrite('array<atomic<u32>>'), outTex: 'texture_storage_3d<rgba16float, write>',
})}
// Same buffer, read-only in the following dispatch. The resolve can
// fetch all four species together without atomic loads.
@group(0) @binding(5) var<storage, read> sums: array<vec4u>;
const FIX = 1048576.0;   // (extinction, 1/m, in 20-bit fixed point)

// The extinction cross-section (m^2) a puff carries now (step): its water drops', its smoke's or its dust's
fn crossSection(q: P, kind: u32) -> f32 {
  let frac = sat(q.v.w / q.a.y);
  let fadeIn = smoothstep(0.0, select(0.015, 0.012, kind <= 11u), q.v.w);
  // (the mist's drops settle out and are scavenged by the rain, the roostertail's fall: the cross-section a puff carries
  // goes from early in its life, not all at once at its end. Smoke's is all there till the air has spread it thin,
  // and dust's goes as it settles, in step)
  if (kind <= 11u) { return q.a.z * fadeIn * (1.0 - smoothstep(0.12, 1.0, frac)); }
  return q.a.z * fadeIn * (1.0 - smoothstep(0.7, 1.0, frac));
}

// One mask per slice for broad puffs and one per tile for local puffs.
const TILE = ${SPLAT_TILE}u;
fn slice(z: u32) -> u32 { return su.grid.x + su.grid.w * z; }
fn tileAt(xy: vec2u) -> u32 {
  return 1u + xy.x + xy.y * ((su.lv[0].x + TILE - 1u) / TILE);
}
fn mark(j: u32, flag: u32) {
  if ((atomicLoad(&acc[j]) & flag) == 0u) { atomicOr(&acc[j], flag); }
}
// A Gaussian of cross-section A (m^2) and width sg about p, into the grid.
fn deposit(p: vec3f, sg: f32, A: f32, ch: u32) {
  let rel = p - view.camPos.xyz;
  let z = dot(rel, view.camFwd.xyz);
  let near = su.depth.x;
  if (z + 2.0 * sg < near || z - 2.0 * sg > su.depth.y) { return; }
  // A puff the camera has driven into is all round it: what stands ahead is its share there (the normal distribution's, to
  // a hundredth), about as far off as it is wide.
  let ahead = smoothstep(-2.0, 2.0, (z - near) / sg);
  let zc = max(z, max(near, 0.8 * sg));
  let ndc = vec2f(dot(rel, view.camRight.xyz) / (zc * view.misc.x), dot(rel, view.camUp.xyz) / (zc * view.misc.y));
  let ext = (2.0 * sg / zc) / vec2f(view.misc.x, view.misc.y);
  if (any(abs(ndc) > vec2f(1.0) + ext)) { return; }
  let uv = vec2f(0.5 + 0.5 * ndc.x, 0.5 - 0.5 * ndc.y);
  let sN = log(zc / near) / su.depth.z;
  // metres per cell of the finest level at this depth (a slice: z (exp(D / n) - 1), about z D / n)
  let L0 = su.lv[0];
  let cx0 = 2.0 * view.misc.x * zc / f32(L0.x);
  let cy0 = 2.0 * view.misc.y * zc / f32(L0.y);
  let k = u32(clamp(ceil(log2(max(sg / min(cx0, cy0), 1.0))), 0.0, ${SPLAT_LEVELS - 1}.0));
  let lv = su.lv[k];
  // The shorter side of a level is rounded up. Use its real pitch here and in resolve.
  let pitch = 2.0 * vec2f(view.misc.x, view.misc.y) * zc / vec2f(lv.xy);
  let fc = vec3f(uv, sN) * vec3f(lv.xyz) - 0.5;
  let c0 = vec3i(round(fc));
  // Prefilter the Gaussian in cell units. In particular a distant sheet can be 1/20th
  // of a depth slice. Point sampling erased it between slices and flashed it back at the centre.
  let width = vec3f(sg) / vec3f(pitch, zc * su.depth.w);
  let variance = width * width + vec3f(0.22);
  let R = vec3i(clamp(ceil(2.4 * sqrt(variance)), vec3f(1.0), vec3f(3.0)));
  let inv = -0.5 / variance;
  let r = max(R.x, max(R.y, R.z));
  var weights: array<vec3f, 7>;
  var sum = vec3f(0.0);
  // Sum over the full support even at screen edges. The separable kernel needs at
  // most seven vector exponentials, independent of the number of cells touched.
  for (var j = -r; j <= r; j++) {
    let delta = (vec3f(c0) - fc) + f32(j);
    let w = select(vec3f(0.0), exp(delta * delta * inv), vec3i(abs(j)) <= R);
    weights[3 + j] = w;
    sum += w;
  }
  let norm = A * ahead * FIX / (sum.x * sum.y * sum.z * pitch.x * pitch.y);
  let lower = max(-R, -c0);
  let upper = min(R, vec3i(lv.xyz) - 1 - c0);
  // Include the bilinear footprint, even on odd-sized levels.
  let ratio = vec2f(L0.xy) / vec2f(lv.xy);
  let lo = vec2u(max((vec2f(c0.xy + lower.xy) - 0.5) * ratio - 0.5, vec2f(0.0))) / TILE;
  let hi = min(L0.xy - 1u, vec2u((vec2f(c0.xy + upper.xy) + 1.5) * ratio)) / TILE;
  let lane = select(0u, ch, su.grid.y == 4u);
  let first = near * (exp(su.depth.w) - 1.0);
  for (var dz = lower.z; dz <= upper.z; dz++) {
    // The integrator multiplies by this slice's length. Divide by the same length
    // so that crossing a logarithmic boundary doesn't change total optical depth.
    let thick = first * exp(f32(c0.z + dz) * su.depth.w);
    let wz = norm * weights[3 + dz].z / thick;
    for (var dy = lower.y; dy <= upper.y; dy++) {
      let wyz = wz * weights[3 + dy].y;
      for (var dx = lower.x; dx <= upper.x; dx++) {
        let c = c0 + vec3i(dx, dy, dz);
        let add = u32(wyz * weights[3 + dx].x + 0.5);
        if (add > 0u) { atomicAdd(&acc[(lv.w + (u32(c.z) * lv.y + u32(c.y)) * lv.x + u32(c.x)) * su.grid.y + lane], add); }
      }
    }
    let base = slice(u32(c0.z + dz));
    let flag = 1u << k;
    if (k >= 4u) { mark(base, flag); }
    else {
      for (var y = lo.y; y <= hi.y; y++) { for (var x = lo.x; x <= hi.x; x++) {
        mark(base + tileAt(vec2u(x, y)), flag);
      }}
    }
  }
}

@compute @workgroup_size(64) fn splat(@builtin(global_invocation_id) gid: vec3u) {
  let i = (gid.x + su.first) % ${NCPU}u;
  let q = parts[i];
  if (q.a.y <= 0.0 || q.v.w >= q.a.y) { return; }
  let kind = u32(q.a.x + 0.5);
  if (kind < 10u || kind > 14u) { return; }
  let A = crossSection(q, kind);
  if (A < 1e-6) { return; }
  let ch = select(select(select(0u, 1u, kind == 12u), 2u, kind == 13u), 3u, kind == 14u);
  let sg = max(0.45 * q.p.w, 0.04);
  let p = q.p.xyz;
  deposit(p, sg, A, ch);
}

fn word(j: u32) -> u32 { return sums[j >> 2u][j & 3u]; }
fn cellOf(k: u32, x: i32, y: i32, z: u32) -> vec4f {
  let lv = su.lv[k];
  let c = vec2u(clamp(vec2i(x, y), vec2i(0), vec2i(lv.xy) - 1));
  let j = lv.w + (z * lv.y + c.y) * lv.x + c.x;
  if (su.grid.y == 4u) { return vec4f(sums[j]); }
  return vec4f(f32(word(j)), 0.0, 0.0, 0.0);
}
@compute @workgroup_size(8, 8, 1) fn resolve(@builtin(global_invocation_id) id: vec3u) {
  let L0 = su.lv[0];
  if (any(id >= L0.xyz)) { return; }
  let base = slice(id.z);
  var levels = word(base) | word(base + tileAt(id.xy / TILE));
  var v = vec4f(0.0);
  if ((levels & 1u) != 0u) { v = cellOf(0u, i32(id.x), i32(id.y), id.z); }
  levels &= ~1u;
  while (levels != 0u) {
    let k = countTrailingZeros(levels);
    levels &= levels - 1u;
    let f = (vec2f(id.xy) + 0.5) * vec2f(su.lv[k].xy) / vec2f(L0.xy) - 0.5;
    let b = vec2i(floor(f)); let t = f - floor(f);
    let a0 = mix(cellOf(k, b.x, b.y, id.z), cellOf(k, b.x + 1, b.y, id.z), t.x);
    let a1 = mix(cellOf(k, b.x, b.y + 1, id.z), cellOf(k, b.x + 1, b.y + 1, id.z), t.x);
    v += mix(a0, a1, t.y);
  }
  if (su.grid.y == 1u && su.grid.z != 0u) {
    let value = v.x;
    v.x = 0.0; v[su.grid.z] = value;
  }
  textureStore(outTex, id, v / FIX);
}`;

// Daylight rain lights need much less output on an unlit straight at night. Use the same
// dimmer in the dynamic light list and its offscreen fallback, independent of the camera.
function rearLampScale(sunSin = 1) { return 0.09 + 0.91 * smoothstep(-0.07, 0.11, sunSin); }

// Both light lists use the same physical strips. A model can also name
// its centre warning lamp as a tail light (SF-26). Count it only once.
const strips = new WeakMap();
function rearStrips(anchors) {
  if (!strips.has(anchors)) {
    const { rainLight: r, taillights = [] } = anchors;
    strips.set(anchors, r ? taillights.filter(p => Math.hypot(p[0] - r[0], p[1] - r[1], p[2] - r[2]) >= 0.05) : taillights);
  }
  return strips.get(anchors);
}

// Per strip, separate from the much stronger central warning lamp.
function tailLampCd(running, brake, level) {
  return (14 * running + 135 * brake) * (0.32 + 0.68 * level);
}

function rainLed(state, time) {
  const c = (time + (state % 1)) % 1;
  switch (Math.floor(state)) {
    case 1: return 1;
    case 2: return (c * 5) % 1 < 0.5 ? 1 : 0;
    case 3: return c < 0.12 ? 1 : 0;
    case 4: return c < 0.1 || (c >= 0.22 && c < 0.32) ? 1 : 0;
    default: return 0;
  }
}

// The colour (cd/m^2, linear RGB) of a black body every PLANCK_DT kelvin, as a WGSL array
function planckTable() {
  const g = (x, m, s1, s2) => { const t = (x - m) / (x < m ? s1 : s2); return Math.exp(-0.5 * t * t); };
  const out = [];
  for (let k = 0; k < PLANCK_N; k++) {
    const T = PLANCK_T0 + k * PLANCK_DT;
    let X = 0, Y = 0, Z = 0;
    for (let l = 380; l <= 780; l += 5) {
      const lm = l * 1e-9;
      const B = 2 * 6.62607e-34 * 2.99792e8 ** 2 / lm ** 5 / (Math.exp(6.62607e-34 * 2.99792e8 / (lm * 1.380649e-23 * T)) - 1) * 5e-9;
      X += B * (1.056 * g(l, 599.8, 37.9, 31.0) + 0.362 * g(l, 442.0, 16.0, 26.7) - 0.065 * g(l, 501.1, 20.4, 26.2));
      Y += B * (0.821 * g(l, 568.8, 46.9, 40.5) + 0.286 * g(l, 530.9, 16.3, 31.1));
      Z += B * (1.217 * g(l, 437.0, 11.8, 36.0) + 0.681 * g(l, 459.0, 26.0, 13.8));
    }
    X *= 683; Y *= 683; Z *= 683;
    const rgb = [3.2406 * X - 1.5372 * Y - 0.4986 * Z, -0.9689 * X + 1.8758 * Y + 0.0415 * Z, 0.0557 * X - 0.2040 * Y + 1.0570 * Z];
    out.push(`vec3f(${rgb.map((v) => Math.max(v, 1e-12))})`);
  }
  return `array<vec3f, ${PLANCK_N}>(${out})`;
}

// Otxoterena et al. (2025): the mean drop size decreases with wheel speed. This is a
// bounded game fit, anchored to our 40 / 250 µm spray at 70 m/s. Do not extrapolate
// smaller and smaller diameters (and unbounded extinction) with wheelspin.
function spraySizeScale(treadSpeed) {
  return 1 + 0.74 * (1 - smoothstep(7, 70, Math.abs(treadSpeed)));
}

const TIER_SCALE = { low: 0.45, medium: 0.72, high: 0.92, ultra: 1.0 };

// The puffs of kinds 10 to 14, in the order of media's q: share of the count, half-width added (m), height scale and
// height added (m), first radius (m), life (s), share of the reach behind the source. Each puff carries its share of the
// cross-section (m^2) the source put out this frame, and is as opaque as that over its disc.
const MEDIA = [
  // Fine mist: at 40 um it settles at 5 cm/s and barely evaporates in rain, so it hangs over the track for a second or
  // two, thinning as the wake's turbulence spreads it and the rain sweeps it down, and the car behind drives into what
  // the one ahead threw up; at 3.4 s, a field of twenty left a fog over the whole track, a wall 150 m ahead
  [0.60, 0.10, 1, 0.10, 0.34, 1.6, 1],
  // Coarse roostertail: velocity-stretched, hugs the road and the rear wheel's wake
  [0.42, 0.04, 0.78, 0, 0.22, 0.58, 0.75],
  // Tyre smoke starts as wide as the tread and hangs until the air has spread it thin
  [0.55, 0, 1, 0, 0.14, 5.0, 1],
  // Gravel and soil dust start wider, from the ground the tyre throws up, and settle
  [0.5, 0, 1, 0, 0.25, 4.0, 1],
  [0.5, 0, 1, 0, 0.25, 3.5, 1],
];

class Particles {
  constructor() {
    this.u = new Float32Array(U_FLOATS);
    this.em = new Float32Array(MAXE * EMF);
    this.ne = 0; this.spawn = 0; this.head = 0;
    this.births = new Uint32Array(Math.ceil(MAX_LIFE) + 1);
    this.birthTime = this.slots = 0;
    this._flames = [];
    this.wind = [0.9, 0, 0.6];
    this.camVel = [0, 0, 0];
    this.cam = [0, 0, 0, 0, 1];
    this.film = 0;
    this.humidity = 0.95;
    this.live = this.splashLife = this.mediaLife = this.otherLife = this.species = 0;
    this.air = new AirFlow();
    this.frame = 0;
    this._needClear = false;
    this._tierScale = 0.92;
    this._nearIdx = new Int32Array(32);
    this._nearDist = new Float32Array(32);
    this.idle = true;
    this._hasDt = false;
    this._drawGroups = [];
    this._volOn = false;
    this._volGrid = null;
    this.sprayData = new Float32Array(4 + REAR_LAMPS * 12);   // the volume's lamps (Volumetrics' SprayU)
    this.splatData = new ArrayBuffer(SPLAT_LEVELS * 16 + 48);
    this.splatGrid = new Uint32Array(this.splatData, SPLAT_LEVELS * 16 + 16, 5);
    this.splatDepth = new Float32Array(this.splatData, SPLAT_LEVELS * 16, 4);
    this.rearLamps = this.u.subarray(U_LAMP, U_LAMP + REAR_LAMPS * 12);
  }

  setQuality(q) { this._tierScale = TIER_SCALE[q] ?? TIER_SCALE.high; }

  async init() {
    await this.air.init();
    const ps = await Promise.all(FX_KERNELS.map((n) => computePassPipeline('fx-' + n, CODE, n)));
    this.p = Object.fromEntries(FX_KERNELS.map((n, i) => [n, ps[i]]));
    const module = shader('fx-draw', DRAW), targets = transparentTargets();
    targets[1].writeMask = 0; // Spray and sparks must leave the background motion vectors intact.
    const draw = (label, suffix, outputs) => renderPipeline({
      label, layout: 'auto', primitive: { topology: 'triangle-strip' }, depthStencil: DEPTH_READ,
      vertex: { module, entryPoint: 'vs' + suffix },
      fragment: { module, entryPoint: 'fs' + suffix, targets: outputs },
    });
    [this.drawPipe, this.mirrorPipe] = await Promise.all([
      draw('fx-draw', '', targets), draw('fx-draw-mirror', '_mirror', [targets[0]]),
    ]);
    this.parts = buffer('fx-parts', N * 64, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);   // (copy source: developer read-backs)
    this.queue = buffer('fx-queue', NQ * 64, GPUBufferUsage.STORAGE);
    this.emitBuf = buffer('fx-emit', MAXE * EMF * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    // Main draw, splash counters, mirror draw. Both indirect draws are four-vertex strips.
    this.ctl = buffer('fx-ctl', 48, GPUBufferUsage.COPY_SRC | GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST);
    gpu.device.queue.writeBuffer(this.ctl, 0, new Uint32Array([4, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0]));
    this.drawList = buffer('fx-draw', N * 16 + NCPU * 8 + 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    this.ubo = uniformBuffer('fx-u', this.u.byteLength);
    [this.pSplat, this.pResolve] = await Promise.all([computePassPipeline('fx-splat', SPLAT_CS, 'splat'), computePassPipeline('fx-resolve', SPLAT_CS, 'resolve')]);
    this.sprayU = uniformBuffer('fx-spray-u', this.sprayData.byteLength);
    this.splatU = uniformBuffer('fx-splat-u', this.splatData.byteLength);
    this.skyUp = buffer('fx-sky', 16, GPUBufferUsage.STORAGE);
  }

  _freeVol(r) {
    this.accBuf?.destroy(); this.sprayTex?.destroy();
    this.accBuf = this.sprayTex = this.sprayView = this._volGrid = this._volUbo = this.gSplat = this.gResolve = null;
    r.vol.setSpray(null);
  }

  _allocVol(r, grid, lanes) {
    this.accBuf?.destroy();
    const [gx, gy, gz] = grid;
    const levels = new Uint32Array(this.splatData, 0, SPLAT_LEVELS * 4);
    let cells = 0;
    for (let k = 0; k < SPLAT_LEVELS; k++) {
      const x = Math.ceil(gx / 2 ** k), y = Math.ceil(gy / 2 ** k);
      levels.set([x, y, gz, cells], k * 4); cells += x * y * gz;
    }
    const masks = 1 + Math.ceil(gx / SPLAT_TILE) * Math.ceil(gy / SPLAT_TILE);
    const bytes = 16 * Math.ceil((cells * lanes + gz * masks) / 4);
    this.splatGrid.set([cells * lanes, lanes, this.species, masks]);
    this.accBuf = buffer('fx-splat-acc', bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    if (grid !== this._volGrid) {
      this._volGrid = grid;
      this.sprayTex?.destroy();
      this.sprayTex = texture('fx-spray', 'rgba16float', gx, gy, { layers: gz, dimension: '3d', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
      this.sprayView = this.sprayTex.createView();
      r.vol.setSpray({ view: this.sprayView, ubo: this.sprayU });
    }
    this._volUbo = null;
  }

  _usesGrid(r) {
    return !!(this.pSplat && r.vol.enabled && r.vol.groups && r.vol.grid?.[0] > 1);
  }

  // Before the volumetric light: the puffs into the grid (see SPLAT_CS) and the lamps that light them.
  volume(enc, r) {
    const V = r.vol, g = V.grid;
    const on = !this.idle && this.mediaLife > 0 && this._usesGrid(r);
    this.sprayData[1] = on ? 1 : 0;
    if (!on) {
      if (this._volOn && this.sprayU) gpu.device.queue.writeBuffer(this.sprayU, 0, this.sprayData, 0, 4);
      if (this._volGrid && (!V.enabled || this.live <= 0)) this._freeVol(r);
      this._volOn = false;
      return;
    }
    const lanes = this.otherLife > 0 ? 4 : 1;
    if (this._volGrid !== g || this.splatGrid[1] !== lanes) this._allocVol(r, g, lanes);
    this.splatGrid[2] = this.species;
    if (this._volUbo !== r.main.ubo) {
      const res = [r.main.ubo, this.splatU, this.parts, this.accBuf, this.sprayView, this.accBuf];
      this.gSplat = entryBindGroup(this.pSplat, res, 'fx-splat');
      this.gResolve = entryBindGroup(this.pResolve, res, 'fx-resolve');
      this._volUbo = r.main.ubo;
    }
    const dev = gpu.device, sd = this.sprayData;
    // Same pose and lights as the preceding simulation pass.
    sd[0] = this.u[U_N];
    sd.set(this.rearLamps, 4);
    dev.queue.writeBuffer(this.sprayU, 0, sd);
    const f = this.splatDepth;
    f[0] = V.near; f[1] = V.far; f[2] = Math.log(V.far / V.near); f[3] = f[2] / g[2];
    dev.queue.writeBuffer(this.splatU, 0, this.splatData);
    enc.clearBuffer(this.accBuf);
    const c = enc.beginComputePass({ label: 'fx-splat' });
    c.setPipeline(this.pSplat); c.setBindGroup(0, this.gSplat); c.dispatchWorkgroups(this.slots / 64);
    c.setPipeline(this.pResolve); c.setBindGroup(0, this.gResolve); c.dispatchWorkgroups(Math.ceil(g[0] / 8), Math.ceil(g[1] / 8), g[2]);
    c.end();
    this._volOn = true;
  }

  clear() {
    // A surface query and the active track can retain the whole survey.
    this.track = null; this.air.clear();
    this.ne = this.spawn = 0;
    this.births.fill(0); this.birthTime = this.slots = 0;
    this._flames.length = 0;
    // Clear GPU state on the next compute pass.
    this._needClear = true;
    this.live = this.splashLife = this.mediaLife = this.otherLife = this.species = 0;
    this.idle = true;
  }

  _e(kind, count, x, y, z, vx, vy, vz, a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, h0 = 0, h1 = 0, h2 = 0, h3 = 0) {
    if (count <= 0 || this.ne >= MAXE - 1) return;
    const o = this.ne * EMF, e = this.em;
    e[o] = x; e[o + 1] = y; e[o + 2] = z; e[o + 3] = kind;
    e[o + 4] = vx; e[o + 5] = vy; e[o + 6] = vz; e[o + 7] = this.spawn;
    e[o + 8] = a0; e[o + 9] = a1; e[o + 10] = a2; e[o + 11] = a3;
    e[o + 12] = b0; e[o + 13] = b1; e[o + 14] = b2; e[o + 15] = b3;
    e[o + 16] = c0; e[o + 17] = c1; e[o + 18] = c2; e[o + 19] = c3;
    e[o + 20] = h0; e[o + 21] = h1; e[o + 22] = h2; e[o + 23] = h3;
    this.ne++; this.spawn += count;
    this.live = Math.max(this.live, MAX_LIFE + 0.5);
    // Only these emitters create volume parcels (GPU splashes are kind 1).
    // emit() randomizes their lifetime up to 1.28 h1. Include both the
    // submitting tick and the fractional birth offset (each at most 50 ms).
    if (kind >= 10) {
      const species = kind >= 12 && kind <= 14 ? kind - 11 : 0;
      // Mist, sheets and drops share the same optical channel. Only
      // reserve four words per cell while different media can overlap.
      if (species !== this.species) { this.otherLife = this.mediaLife; this.species = species; }
      this.mediaLife = Math.max(this.mediaLife, h1 * 1.28 + 0.15);
    }
  }

  // Ballistic drops of kind 1, 2 or 3; a3 and b3 are the source's own sizes (emit)
  _drops(kind, x, y, z, vx, vy, vz, f, u, r, a3, b3, vol, count, scale, depth) {
    // (never rounded away: the callers count in whole drops, one a frame when they are few)
    const n = count > 0 ? Math.max(1, Math.round(count * this._tierScale)) : 0;
    if (n) this._e(kind, n, x, y, z, vx, vy, vz, f[0], f[1], f[2], a3, u[0], u[1], u[2], b3, r[0], r[1], r[2], vol / n, scale, depth);
  }
  // depth: of the water the tyre runs through (m)
  tyreWater(x, y, z, vx, vy, vz, f, u, r, R, w, vol, count, scale, depth) { this._drops(1, x, y, z, vx, vy, vz, f, u, r, R, w, vol, count, scale, depth); }
  floorWater(x, y, z, vx, vy, vz, f, u, r, hw, vol, count) { this._drops(2, x, y, z, vx, vy, vz, f, u, r, hw, 0, vol, count); }
  lockWater(x, y, z, vx, vy, vz, f, u, r, vol, count) { this._drops(3, x, y, z, vx, vy, vz, f, u, r, 0, 0, vol, count); }
  // mode: 0 squeeze or dry media, 1 rotating tyre, 2 diffuser. The sheet and individual
  // glints are two representations of the same water, with only the sheet contributing to extinction.
  media(x, y, z, vx, vy, vz, f, u, r, hw, ht, back, q, count, mode = 0, scale = 1, volume = 0, travel = 0) {
    if (count <= 0) return;
    const source = mode === 1 ? scale : mode === 2 ? -1 : 0;
    const sc = this._tierScale;
    if (volume > 0) {
      // Most of the bulk water strikes the road or wheel arch immediately. Only the part
      // that stays airborne contributes to the sheet, with cross-section 3 V / D.
      const airborne = 0.13 * Math.min(Math.hypot(vx, vy, vz) / 55, 1);
      const area = 3 * volume * airborne / (mode === 1 ? 900e-6 * scale : 450e-6);
      const n = Math.max(1, Math.ceil(Math.min(count / 2, 6) * sc * Math.min(3, travel / 1.25)));
      this._e(15, n, x, y, z, vx, vy, vz, f[0], f[1], f[2], hw, u[0], u[1], u[2], Math.min(ht, 0.32),
        r[0], r[1], r[2], area / n, 0.47, mode === 1 ? 0.26 : 0.32, back * 0.45, source);
    }
    // Spray hangs in one even veil: its puffs are laid so many to the metre of road, however far a frame reaches
    const per = travel > 0 ? Math.min(Math.max(travel / 1.25, 0.4), 3) : 1;
    for (let k = 0; k < MEDIA.length; k++) {
      if (!(q[k] > 1e-4)) continue;
      const [share, dw, kh, dh, rad, life, kb] = MEDIA[k];
      const n = Math.max(1, Math.round(count * share * sc * (k < 2 ? per : 1)));
      this._e(10 + k, n, x, y, z, vx, vy, vz, f[0], f[1], f[2], hw + dw, u[0], u[1], u[2], ht * kh + dh,
        r[0], r[1], r[2], q[k] / n, rad, life, back * kb, k < 2 ? source : 0);
    }
  }
  // Stones, clods and cuttings off a tyre at (x, y, z): its radius R, the tread's speed round it wr (m/s, w R) and
  // its width tw
  bits(x, y, z, vx, vy, vz, f, u, r, surface, count, R = 0.33, wr = 0, tw = 0.35, m = 1) {
    const n = count > 0 ? Math.max(1, Math.round(count * this._tierScale)) : 0;
    if (n) this._e(6, n, x, y, z, vx, vy, vz, f[0], f[1], f[2], wr, u[0], u[1], u[2], surface, r[0], r[1], r[2], R, tw, m * count / n);
  }
  sparks(x, y, z, vx, vy, vz, n, spread, up) {
    this._e(7, n, x, y, z, vx, vy, vz, spread, up, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
  }
  // An exhaust's flame, for this frame: from the lip along the unit axis a, its reach (m), strength, seed and age, 0 to 1
  flame(x, y, z, vx, vy, vz, a, reach, power, seed, age) {
    this._flames.push([8, 1, x, y, z, vx, vy, vz, a[0], a[1], a[2], reach, power, seed, age, 0, 0, 0, 0, 0]);
  }
  // A distant car's plume: wide soft puffs, so straights have realistic spray haze. plumeRate: how many a second; area:
  // the cross-section of one (m^2, as near), of water, smoke, gravel dust and soil dust.
  get plumeRate() { return 60 * Math.max(1, Math.round(2 * this._tierScale)); }
  farSource(x, y, z, v, f, u, r, n, area, [qW, qS, qL, qD]) {
    const kind = qS > qW && qS >= qL && qS >= qD ? 12 : qL > qW && qL >= qD ? 13 : qD > qW ? 14 : 10;
    this._e(kind, n, x, y, z, v[0] / 4, v[1] / 4, v[2] / 4, f[0], f[1], f[2], 1.375, u[0], u[1], u[2], 0.72, r[0], r[1], r[2], area, 0.95, kind === 10 ? 1.6 : 1.8, 1.2);
  }

  setCars(list) { this.air.setCars(list); }

  update(dt) {
    this._flames.length = 0;         // (the flames of an update that was never drawn)
    this.dt = dt;
    this._hasDt = true;
  }

  _rearLamps(r) {
    const C = r._cars(), u = this.u, c = this.cam;
    if (!C || !C.body) return 0;
    const b = C.body, IF = b.length / C.count, t = r.time;
    const idx = this._nearIdx, dists = this._nearDist;
    let cnt = 0;
    for (let i = 0; i < C.visible && cnt < 32; i++) {
      const o = i * IF, dx = b[o + 3] - c[0], dy = b[o + 7] - c[1], dz = b[o + 11] - c[2], d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < 150 * 150 && (b[o + 39] > 0 || b[o + 27] > 0 || b[o + 31] % 1 > 0)) {
        // Insertion sort small list with zero allocations
        let j = cnt;
        while (j > 0 && dists[j - 1] > d2) { dists[j] = dists[j - 1]; idx[j] = idx[j - 1]; j--; }
        dists[j] = d2; idx[j] = i; cnt++;
      }
    }
    let n = 0;
    const level = rearLampScale(r.sunSin);
    const put = (o, p, cd) => {
      if (cd <= 0 || n >= REAR_LAMPS) return;
      const q = U_LAMP + n * 12;
      u[q] = b[o] * p[0] + b[o + 1] * p[1] + b[o + 2] * p[2] + b[o + 3];
      u[q + 1] = b[o + 4] * p[0] + b[o + 5] * p[1] + b[o + 6] * p[2] + b[o + 7];
      u[q + 2] = b[o + 8] * p[0] + b[o + 9] * p[1] + b[o + 10] * p[2] + b[o + 11];
      u[q + 4] = cd; u[q + 5] = cd * 0.025; u[q + 6] = cd * 0.012;
      u[q + 8] = b[o + 2]; u[q + 9] = b[o + 6]; u[q + 10] = b[o + 10];
      n++;
    };
    const lim = Math.min(cnt, REAR_LAMPS / 3);
    for (let k = 0; k < lim; k++) {
      const i = idx[k], o = i * IF, an = C.models[C.modelIndex[i]].anchors || {};
      const warning = 300 * level * rainLed(b[o + 39], t);
      if (an.rainLight && !r.lights.rainCars?.has(i)) put(o, an.rainLight, warning);
      if (r.lights.tailCars?.has(i)) continue;
      const tail = tailLampCd(Math.min(1, (b[o + 31] % 1) * 2), b[o + 27], level);
      const lamps = rearStrips(an);
      for (const p of lamps) put(o, p, tail + (an.rainLight ? 0 : warning / lamps.length));
    }
    return n;
  }

  _bind(r, rain) {
    const sh = r.shadows, Li = r.lights, air = this.air, sky = r.atmo.cubeView ?? r.atmo.irrView;
    const res = [r.main.ubo, this.ubo, { buffer: this.parts }, { buffer: this.emitBuf }, { buffer: this.ctl }, { buffer: this.drawList },
      air.ubo, air.groundView, sh.ubo, sh.arrayView, sampler('shadow'), r.atmo.irrView, sampler('linear'),
      Li.ubo, Li.staticBuf, Li.cellBuf, { buffer: this.queue }, Li.projectors.depthView, r.clouds.ubo, r.clouds.shadowView,
      sky, { buffer: this.skyUp }];
    const g = (n) => entryBindGroup(this.p[n], res, 'fx-' + n);
    this.groups = {};
    for (const n of FX_KERNELS) this.groups[n] = g(n);
    this.bound = { sky, cloud: r.clouds.shadowView, sh: sh.arrayView, irr: r.atmo.irrView, lv: Li.version, cell: Li.cellBuf, beam: Li.projectors.depthView, rainOcc: r.textures.rainOccView };
    this._drawGroups.length = 0;
    if (rain) rain.bindSim(r, this);
  }

  // Keep at least seven seconds of births, in whole-second buckets. Both simulation and volume
  // visit the same 64-aligned span, including the wrap. Absolute slot IDs drive random streams.
  _span(dt) {
    const a = this.births;
    if (!this.live) { a.fill(0); this.slots = this.splatGrid[4] = 0; return; }
    this.birthTime += dt;
    if (this.birthTime >= 1) { this.birthTime--; a.copyWithin(1); a[0] = 0; }
    a[0] += this.spawn;
    let n = 0;
    for (let i = 0; i < a.length; i++) n += a[i];
    const first = (this.head + this.spawn + NCPU - Math.min(n, NCPU)) % NCPU;
    this.slots = Math.min(NCPU, Math.ceil((n + first % 64) / 64) * 64);
    this.splatGrid[4] = this.slots === NCPU ? 0 : first & ~63;
  }

  compute(enc, r, rain) {
    r._fx = this;
    const dev = gpu.device, sh = r.shadows, Li = r.lights;
    if (!this.groups || this.bound.sky !== (r.atmo.cubeView ?? r.atmo.irrView) || this.bound.cloud !== r.clouds.shadowView || this.bound.sh !== sh.arrayView || this.bound.irr !== r.atmo.irrView || this.bound.lv !== Li.version || this.bound.cell !== Li.cellBuf || this.bound.beam !== Li.projectors.depthView || this.bound.rainOcc !== r.textures.rainOccView) this._bind(r, rain);
    for (const f of this._flames) this._e(...f);
    this._flames.length = 0;
    const rawDt = this._hasDt ? this.dt : (Number.isFinite(r.dt) ? r.dt : 1 / 60);
    this._hasDt = false;
    const dt = rawDt > 0 ? Math.min(rawDt, 1 / 20) : 0;
    // (the activity window runs on the particles' own clock, so it never closes on particles still alive)
    this.live = Math.max(0, this.live - dt);
    this.mediaLife = Math.max(0, this.mediaLife - dt);
    this.otherLife = Math.max(0, this.otherLife - dt);
    const w = r.main.world;
    if (w) {
      this.cam[0] = w[12]; this.cam[1] = w[13]; this.cam[2] = w[14];
      const h = Math.hypot(w[8], w[10]) || 1;
      this.cam[3] = -w[8] / h; this.cam[4] = -w[10] / h;
    }
    const raining = rain && rain.amount > 0.01;
    if (rain) rain.beginFrame(enc, r, dt, raining);
    // Let impacts already in flight and their secondary drops finish after the rain stops.
    this.splashLife = raining ? 2 * SPLASH_LIFE + 0.15 : Math.max(0, this.splashLife - dt);
    const active = this.live > 0 || this.splashLife > 0;
    this.air.update(this.cam, this.wind, active ? this.track : null, r.dt);    // (the grass reads the cars' air in any weather)
    if (!active) {
      if (!this.idle) this._needClear = true;
      this.births.fill(0);
      this.idle = true;
      this.ne = 0; this.spawn = 0;
      return;
    }
    const u = this.u, grid = +this._usesGrid(r), views = r.mirrors?.renderList;
    // While paused, a moving free camera or a rear camera due on a later frame still needs a fresh list.
    if (!dt && !this._needClear && !this.ne && !this.idle && !r.resetHistory && grid === u[U_N + 1] &&
        !r.main.viewProjNJ?.some((v, i) => v !== r.main.prevViewProjNJ[i]) &&
        !views?.some(({ mv }, j) => j >= u[U_N + 3] || mv.planes.some((v, i) => i < 20 && v !== u[U_MIRROR + 20 * j + i]))) {
      // Frozen parcels keep their lighting, but the sky may still animate with the view.
      const c = enc.beginComputePass({ label: 'fx-sim' });
      c.setPipeline(this.p.skyUpConst); c.setBindGroup(0, this.groups.skyUpConst); c.dispatchWorkgroups(1);
      c.end();
      return;
    }
    this.idle = false;
    if (dt > 0) this.frame++;
    if (this._needClear) {
      enc.clearBuffer(this.parts);
      enc.clearBuffer(this.ctl, 16, 8);
      this._needClear = false;
    }
    u[0] = dt; u[1] = this.frame; u[2] = this.head; u[3] = this.spawn;
    u[4] = r.camLit; u[5] = this.film; u[6] = this.humidity; u[7] = this.ne;
    u[8] = this.camVel[0]; u[9] = this.camVel[1]; u[10] = this.camVel[2];
    if (rain?.cabin) u.set(rain.cabin, U_CAB);
    else u[U_CAB + 15] = 0;
    this._span(dt);
    u[11] = this.splatGrid[4];
    u[U_N] = this._rearLamps(r); u[U_N + 1] = grid;
    u[U_N + 2] = NCPU - this.slots; u[U_N + 3] = views?.length || 0;
    for (let i = 0; i < u[U_N + 3]; i++) u.set(views[i].mv.planes.subarray(0, 20), U_MIRROR + 20 * i);
    if (this.ne) dev.queue.writeBuffer(this.emitBuf, 0, this.em, 0, this.ne * EMF);
    dev.queue.writeBuffer(this.ubo, 0, u);

    const c = enc.beginComputePass({ label: 'fx-sim' });
    const go = (n, x) => { c.setPipeline(this.p[n]); c.setBindGroup(0, this.groups[n]); c.dispatchWorkgroups(x); };
    go('skyUpConst', 1);
    // Draws reference the live ring. Install last frame's queued splashes just before their first
    // step so they cannot overwrite a drop still being drawn by the main or mirror pass.
    if (dt > 0) go('flush', NQ / 64);
    go('ctlNext', 1);
    if (raining && dt > 0) rain.simulate(c, r, dt, this);
    if (this.spawn) go('emit', Math.ceil(Math.min(this.spawn, NCPU) / 64));
    go('step', (this.slots + NQ) / 64);
    if (this.mediaLife > 0 && (u[U_N + 3] || !grid)) go('orderPuffs', 1);
    c.end();
    this.head = (this.head + this.spawn) % NCPU;
    this.ne = 0; this.spawn = 0;
  }

  // Slot zero is the main view. Mirrors share the second indirect command.
  draw(pass, r, ubo = r.main.ubo, depth = r.depthView, slot = 0) {
    const pipe = slot ? this.mirrorPipe : this.drawPipe;
    if (this.idle || !pipe) return;
    const sky = r.atmo.cubeView, pane = r.post.glass;
    const glass = slot ? pane.dummyMetaView : pane.glassMetaView;
    let e = this._drawGroups[slot];
    if (!e || e.ubo !== ubo || e.depth !== depth || e.sky !== sky || e.glass !== glass) {
      const group = bindGroup(pipe, 0, [ubo, this.ubo, this.drawList, sky, sampler('linear'), depth, glass,
        this.skyUp, this.parts], slot ? 'fx-draw-mirror' : 'fx-draw');
      e = this._drawGroups[slot] = { ubo, depth, sky, glass, group };
    }
    pass.setPipeline(pipe);
    pass.setBindGroup(0, e.group);
    pass.drawIndirect(this.ctl, slot ? 32 : 0);
  }
}

export { Particles, rainLed, rearLampScale, rearStrips, tailLampCd, spraySizeScale, WGSL_SPLASH, WGSL_MEDIA, NQ, REAR_LAMPS };
