// Particles: tyre smoke, spray off a wet road, dust, thrown stones, sparks and exhaust flashes.
// A CPU pool feeds one instanced draw of camera-facing quads in a forward pass after the lighting pass. Smoke and
// dust are lit (sun through the shadow cascades, sky irradiance, floodlights and headlamps); sparks and flashes are
// emissive. Blending is premultiplied alpha, so emissive particles simply output zero alpha and add.
import { gpu, shader, renderPipeline, uniformBuffer, buffer, bindGroup, sampler } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_BRDF, transparentTargets, DEPTH_READ } from './common.js';
import { WGSL_SHADOW_U } from './shadows.js';
import { WGSL_LIGHTS } from './lights.js';
import { clamp, TAU } from '../core/math.js';

const MAX = 4096;       // pool size (power of two; its bits form the low half of the sort key)
const KEY_BITS = Math.round(Math.log2(MAX)), KEY_MASK = MAX - 1, KEY_MAX = 2 ** (32 - KEY_BITS) - 1;
const S = 23;           // floats of simulation state per particle
const F = 20;           // floats per instance
// kinds: 0 smoke / dust (soft, lit), 1 solid bit (lit), 2 spark (streak, emissive), 3 glow (emissive)

const CODE = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_BRDF}
${WGSL_SHADOW_U}
struct PU { sun: vec4f }       // x = sun visibility at the camera from distant terrain
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var gDepth: texture_depth_2d;
@group(0) @binding(2) var<uniform> shadowU: ShadowU;
@group(0) @binding(3) var shadowTex: texture_depth_2d_array;
@group(0) @binding(4) var shadowCmp: sampler_comparison;
@group(0) @binding(5) var irrCube: texture_cube<f32>;
@group(0) @binding(6) var lin: sampler;
@group(0) @binding(7) var<uniform> lightU: LightU;
@group(0) @binding(8) var<storage, read> staticLights: array<Light>;
@group(0) @binding(9) var<storage, read> lightCells: array<vec4u>;
@group(0) @binding(10) var noiseTex: texture_2d<f32>;
@group(0) @binding(11) var rep: sampler;
@group(0) @binding(12) var<uniform> pu: PU;
${WGSL_LIGHTS}

struct VIn {
  @builtin(vertex_index) vi: u32,
  @location(0) p: vec4f,      // centre, half size (m)
  @location(1) c: vec4f,      // albedo (lit) or radiance in nits (emissive), opacity
  @location(2) v: vec4f,      // spark: unit direction of travel; w = rotation (rad)
  @location(3) k: vec4f,      // kind, seed, age fraction, spark length (m)
  @location(4) w: vec4f,      // world velocity (m/s)
}
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) amb: vec3f,                       // ambient + local lights (lit) or radiance (emissive)
  @location(2) sun: vec3f,
  @location(3) ls: vec3f,                        // sun direction in the sprite's frame
  @location(4) @interpolate(flat) prm: vec4f,    // kind, seed, opacity, half size
  @location(5) vel: vec2f,                       // screen-space velocity (uv units), for temporal AA and motion blur
}
struct FOut { @location(0) color: vec4f, @location(1) vel: vec4f }

// Sun visibility of a puff: a few wide taps in the cascade that holds it.
fn sunVis(p: vec3f) -> f32 {
  let base = pu.sun.x;
  if (view.sunDir.w < 0.5 || base < 0.003) { return base; }
  for (var i = 0; i < 4; i++) {
    let s = shadowU.sphere[i];
    if (distance(p, s.xyz) < s.w * 0.92) {
      let c = shadowU.vp[i] * vec4f(p + view.sunDir.xyz * 0.25, 1.0);
      let uv = c.xy * vec2f(0.5, -0.5) + 0.5;
      let r = 1.7 / shadowU.params.x;
      var v = textureSampleCompareLevel(shadowTex, shadowCmp, uv + vec2f(r, r), i, c.z);
      v += textureSampleCompareLevel(shadowTex, shadowCmp, uv + vec2f(-r, r), i, c.z);
      v += textureSampleCompareLevel(shadowTex, shadowCmp, uv + vec2f(r, -r), i, c.z);
      v += textureSampleCompareLevel(shadowTex, shadowCmp, uv + vec2f(-r, -r), i, c.z);
      return base * v * 0.25;
    }
  }
  return base;
}

@vertex fn vs(in: VIn) -> VOut {
  var o: VOut;
  let id = in.vi % 6u;
  let c = vec2f(select(-1.0, 1.0, id == 1u || id == 2u || id == 4u), select(-1.0, 1.0, id == 2u || id == 4u || id == 5u));
  let kind = i32(in.k.x + 0.5);
  let pc = in.p.xyz;
  let toCam = normalize(view.camPos.xyz - pc);
  var ax = view.camRight.xyz; var ay = view.camUp.xyz;
  var wp: vec3f;
  if (kind == 1 || kind == 2) {
    let axis = in.v.xyz;
    let side = normalize(cross(axis, toCam) + vec3f(1e-5, 0.0, 0.0));
    wp = pc + axis * (c.y * in.k.w * 0.5) + side * (c.x * in.p.w);
  } else {
    let cs = cos(in.v.w); let sn = sin(in.v.w);
    ax = view.camRight.xyz * cs + view.camUp.xyz * sn;
    ay = view.camUp.xyz * cs - view.camRight.xyz * sn;
    wp = pc + (ax * c.x + ay * c.y) * in.p.w;
  }
  o.pos = view.viewProj * vec4f(wp, 1.0);
  let cc = view.viewProjNJ * vec4f(wp, 1.0);
  let pc0 = view.prevViewProjNJ * vec4f(wp - in.w.xyz * view.camFwd.w, 1.0);
  o.vel = (cc.xy / max(cc.w, 1e-3) - pc0.xy / max(pc0.w, 1e-3)) * vec2f(0.5, -0.5);
  o.uv = c;
  o.prm = vec4f(in.k.x, in.k.y, in.c.a, in.p.w);
  o.amb = in.c.rgb; o.sun = vec3f(0.0); o.ls = vec3f(0.0, 0.0, 1.0);
  if (kind < 2) {
    let L = view.sunDir.xyz;
    if (kind == 1) { ax = normalize(cross(in.v.xyz, toCam) + vec3f(1e-5, 0.0, 0.0)); ay = in.v.xyz; }
    let irr = textureSampleLevel(irrCube, lin, normalize(vec3f(0.0, 1.0, 0.0) + toCam * 0.5), 0.0).rgb;
    // a cloud scatters light arriving from any side: the lamps are evaluated without a facing term
    let loc = localLights(mix(pc, wp, 0.7), toCam, toCam, vec3f(1.0), vec3f(0.0), 1.0, 1.0, 1000.0);
    o.amb = in.c.rgb * (irr + loc);
    // multiple scattering inside the cloud washes the low sun's colour out a little
    o.sun = in.c.rgb * mix(vec3f(luma(view.sunColor.rgb)), view.sunColor.rgb, 0.72) * (sunVis(pc) / PI);
    o.ls = vec3f(dot(L, ax), dot(L, ay), dot(L, toCam));
  }
  return o;
}

// Colour (premultiplied) plus the particle's velocity, blended over the scene's velocity by its coverage
// (emissive streaks, which add light without covering anything, still claim half of their footprint).
@fragment fn fs(in: VOut) -> FOut {
  var o: FOut;
  let sh = shade(in);
  o.color = vec4f(hdr3(sh.rgb), sh.a);
  let r = 1.0 - sat(dot(in.uv, in.uv));
  let cover = select(sh.a, 0.5 * r * sat(in.prm.z), i32(in.prm.x + 0.5) >= 2);
  o.vel = vec4f(in.vel, 0.0, sat(cover * 1.5));
  return o;
}
fn shade(in: VOut) -> vec4f {
  let kind = i32(in.prm.x + 0.5);
  let r2 = dot(in.uv, in.uv);
  if (kind == 2) {
    let x = 1.0 - abs(in.uv.x); let y = 1.0 - in.uv.y * in.uv.y;
    return vec4f(in.amb * (x * x * y * in.prm.z), 0.0);
  }
  if (kind == 1) {
    // a chip of stone or turf: an irregular outline, drawn as a short streak along its flight
    let ang = atan2(in.uv.y, in.uv.x);
    let rim = 0.66 + 0.2 * sin(ang * 3.0 + in.prm.y * 40.0) + 0.1 * sin(ang * 5.0 + in.prm.y * 90.0);
    let zc = view.camRight.w / in.pos.z;
    let ac = in.prm.z * smoothstep(rim, rim * 0.72, sqrt(r2)) * sat((zc - 0.7) / 2.2);
    if (ac < 0.01) { discard; }
    return vec4f((in.amb + in.sun * 0.7) * ac, ac);
  }
  if (r2 >= 1.0) { discard; }
  if (kind == 3) { return vec4f(in.amb * (exp(-r2 * 4.0) * (1.0 - r2) * in.prm.z), 0.0); }
  let zs = view.camRight.w / max(textureLoad(gDepth, vec2i(in.pos.xy), 0), 1e-7);     // scene depth along the view axis (m)
  let zf = view.camRight.w / in.pos.z;
  let rr = sqrt(r2); let nz = sqrt(1.0 - r2);
  var a = in.prm.z;
  var shade = 1.0;
  if (kind == 0) {
    let q = in.uv * 0.27 + vec2f(in.prm.y * 7.13, in.prm.y * 3.71);
    let n1 = textureSampleLevel(noiseTex, rep, q, 0.5).r;
    let n2 = textureSampleLevel(noiseTex, rep, q * 2.7 + vec2f(0.37, 0.11), 0.5).a;
    a *= smoothstep(1.0, 0.25, rr) * smoothstep(0.26, 0.58, n1 * 0.7 + n2 * 0.3 + nz * 0.42 - 0.12);
    a *= sat((zs - zf) / (in.prm.w * 0.6 + 0.05)) * sat((zf - 0.6) / 3.5);            // soft where it meets the scene or the lens
    a /= 1.0 + max(in.prm.w / zf - 0.3, 0.0) * 5.0;                                     // a puff filling the view thins out
    // wrapped sun plus a bright rim when the sun is behind the cloud
    let nb = normalize(vec3f(in.uv + (vec2f(n1, n2) - 0.5) * 1.1, nz + 0.3));          // billows
    shade = mix(0.42, 1.0, sat(dot(nb, in.ls) * 0.5 + 0.5)) + pow(sat(-in.ls.z), 2.0) * pow(max(1.0 - nz, 0.0), 1.5) * 1.1;
  }
  let col = in.amb * (0.84 + 0.16 * nz) + in.sun * shade;
  return vec4f(col * a, a);
}`;

class Particles {
  constructor() {
    this.d = new Float32Array(MAX * S);
    this.inst = new Float32Array(MAX * F);
    this.keys = new Uint32Array(MAX);
    this.u = new Float32Array(4);
    this.next = 0; this.live = 0;
    this.wind = [0.9, 0, 0.6];          // air velocity (m/s)
    this.camVel = [0, 0, 0];            // streaks are drawn relative to the camera's motion
  }

  async init() {
    const module = shader('particles', CODE);
    this.pipeline = await renderPipeline({
      label: 'particles', layout: 'auto',
      vertex: {
        module, entryPoint: 'vs',
        buffers: [{ arrayStride: F * 4, stepMode: 'instance', attributes: [0, 1, 2, 3, 4].map((i) => ({ shaderLocation: i, offset: i * 16, format: 'float32x4' })) }],
      },
      fragment: { module, entryPoint: 'fs', targets: transparentTargets() },
      primitive: { topology: 'triangle-list' },
      depthStencil: DEPTH_READ,
    });
    this.buf = buffer('particles', MAX * F * 4, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    this.ubo = uniformBuffer('particles-u', 16);
  }

  clear() { for (let o = 7; o < MAX * S; o += S) this.d[o] = 0; this.live = 0; }

  // Low-level spawn; returns the particle's offset in this.d for the optional fields:
  // +17 drag (1/s), +18 gravity (m/s^2, negative = buoyant), +20 floor height, +21 fade-in fraction, +22 streak time (s).
  spawn(kind, x, y, z, vx, vy, vz, life, size0, size1, r, g, b, alpha) {
    const i = this.next; this.next = (i + 1) % MAX;
    const d = this.d, o = i * S;
    d[o] = x; d[o + 1] = y; d[o + 2] = z; d[o + 3] = vx; d[o + 4] = vy; d[o + 5] = vz; d[o + 6] = 0; d[o + 7] = life;
    d[o + 8] = size0; d[o + 9] = size1; d[o + 10] = Math.random() * TAU; d[o + 11] = (Math.random() - 0.5) * 1.3; d[o + 12] = kind;
    d[o + 13] = r; d[o + 14] = g; d[o + 15] = b; d[o + 16] = alpha;
    d[o + 17] = 1.5; d[o + 18] = 0; d[o + 19] = Math.random(); d[o + 20] = -1e9; d[o + 21] = 0.1; d[o + 22] = 0;
    return o;
  }

  // ---- emitters. (x, y, z): contact point; (vx, vy, vz): velocity of the car that raises it -----------------------
  // k: 0..1 how hard the tyre is sliding
  tyreSmoke(x, y, z, vx, vy, vz, k) {
    const R = Math.random, d = this.d;
    const o = this.spawn(0, x + (R() - 0.5) * 0.25, y + 0.1, z + (R() - 0.5) * 0.25,
      vx * (0.1 + 0.16 * R()) + (R() - 0.5) * 1.4, 0.5 + R() * 1.1 + k * 0.6, vz * (0.1 + 0.16 * R()) + (R() - 0.5) * 1.4,
      1.0 + R() * 1.2 + k * 0.7, 0.26 + R() * 0.2, 1.3 + (1.1 + R() * 1.5) * (0.5 + k), 0.8, 0.82, 0.85, 0.12 + 0.24 * k);
    d[o + 17] = 1.9; d[o + 18] = -0.45; d[o + 20] = y + 0.05;
  }
  // Water thrown up by a tyre on a wet road (k: 0..1 with speed): a fine pale mist that leaves with part of the car's
  // speed, rises to about the height of the car, spreads to a few metres and hangs for a second or two.
  spray(x, y, z, vx, vy, vz, k) {
    const R = Math.random, d = this.d;
    const o = this.spawn(0, x + (R() - 0.5) * 0.3, y + 0.12, z + (R() - 0.5) * 0.3,
      vx * (0.2 + 0.22 * R()) + (R() - 0.5) * 1.8, 1.0 + R() * 1.6 + k * 1.8, vz * (0.2 + 0.22 * R()) + (R() - 0.5) * 1.8,
      1.0 + R() * 0.9 + k * 0.9, 0.28 + R() * 0.2, 1.4 + (1.3 + R() * 1.7) * (0.5 + k), 0.6, 0.64, 0.68, 0.045 + 0.1 * k);
    d[o + 17] = 1.7; d[o + 18] = 1.3; d[o + 20] = y + 0.05; d[o + 21] = 0.12;
  }
  // Dust hangs low and thins fast: it rises less than a metre, settles under its own weight, grows to a few metres
  // at most and is gone within about two seconds, so a car sitting in a gravel bed never disappears in it.
  dust(x, y, z, vx, vy, vz, gravel, k) {
    const R = Math.random, d = this.d;
    const o = this.spawn(0, x + (R() - 0.5) * 0.4, y + 0.08, z + (R() - 0.5) * 0.4,
      vx * (0.12 + 0.18 * R()) + (R() - 0.5) * 1.6, 0.25 + R() * 0.7, vz * (0.12 + 0.18 * R()) + (R() - 0.5) * 1.6,
      (gravel ? 1.1 : 0.8) + R() * 0.9, 0.3 + R() * 0.2, (gravel ? 1.6 : 1.1) + R() * 1.0,
      gravel ? 0.6 : 0.36, gravel ? 0.54 : 0.31, gravel ? 0.44 : 0.21, (gravel ? 0.16 : 0.09) + (gravel ? 0.14 : 0.12) * k);
    d[o + 17] = 2.4; d[o + 18] = 0.6; d[o + 20] = y + 0.05; d[o + 21] = 0.07;
  }
  // stones from a gravel bed or clods of turf
  bits(x, y, z, vx, vy, vz, gravel) {
    const R = Math.random, d = this.d, g = 0.4 + R() * 0.16;
    const o = this.spawn(1, x, y + 0.05, z,
      vx * (0.25 + 0.3 * R()) + (R() - 0.5) * 5, 1.5 + R() * 4.5, vz * (0.25 + 0.3 * R()) + (R() - 0.5) * 5,
      0.45 + R() * 0.6, gravel ? 0.007 + R() * 0.011 : 0.012 + R() * 0.018, 0,
      gravel ? g : 0.12 + R() * 0.1, gravel ? g * 0.95 : 0.13 + R() * 0.08, gravel ? g * 0.86 : 0.05, 1);
    d[o + 17] = 0.25; d[o + 18] = 9.8; d[o + 20] = y + 0.02;
  }
  sparks(x, y, z, vx, vy, vz, n, spread, up) {
    const R = Math.random, d = this.d;
    for (let i = 0; i < n; i++) {
      const o = this.spawn(2, x + (R() - 0.5) * 0.2, y + 0.03, z + (R() - 0.5) * 0.2,
        vx * (0.5 + 0.45 * R()) + (R() - 0.5) * spread, 0.4 + R() * up, vz * (0.5 + 0.45 * R()) + (R() - 0.5) * spread,
        0.2 + R() * R() * 0.9, 0.014 + R() * 0.014, 0, 1, 0.6 + R() * 0.22, 0.2 + R() * 0.16, 1);
      d[o + 17] = 2.2 + R() * 2.6; d[o + 18] = 9.8; d[o + 20] = y + 0.01; d[o + 22] = 0.012;
    }
  }
  // exhaust pop: stays with the car; (fx, fy, fz) = the car's forward axis
  flash(x, y, z, vx, vy, vz, fx, fy, fz) {
    const R = Math.random, d = this.d;
    for (let i = 0; i < 3; i++) {
      // a short jet: a pale core at the pipe, orange further back
      const back = 0.03 + i * 0.1, sz = 0.03 + i * 0.02, u = 4 + i * 3;
      const o = this.spawn(3, x - fx * back, y - fy * back, z - fz * back, vx - fx * u, vy - fy * u + 0.3 * i, vz - fz * u,
        0.045 + R() * 0.04, sz, sz * 1.7, 1, i === 0 ? 0.75 : 0.42, i === 0 ? 0.6 : 0.1, 1);
      d[o + 17] = 0;
    }
  }

  update(dt) {
    const d = this.d, wx = this.wind[0], wy = this.wind[1], wz = this.wind[2];
    let live = 0;
    for (let o = 0; o < MAX * S; o += S) {
      const life = d[o + 7];
      if (life <= 0) continue;
      const age = d[o + 6] + dt;
      if (age >= life) { d[o + 7] = 0; continue; }
      d[o + 6] = age; live++;
      const k = Math.exp(-d[o + 17] * dt);              // drag is relative to the moving air
      let vx = wx + (d[o + 3] - wx) * k, vy = wy + (d[o + 4] - wy) * k - d[o + 18] * dt;
      let vz = wz + (d[o + 5] - wz) * k;
      let y = d[o + 1] + vy * dt;
      const fl = d[o + 20];
      if (y < fl) { y = fl + (fl - y) * 0.3; vy = -vy * 0.32; const damp = Math.pow(0.75, dt * 60); vx *= damp; vz *= damp; }
      d[o] += vx * dt; d[o + 1] = y; d[o + 2] += vz * dt;
      d[o + 3] = vx; d[o + 4] = vy; d[o + 5] = vz;
      d[o + 10] += d[o + 11] * dt;
    }
    this.live = live;
  }

  // Sorts the live particles far to near and writes the instance buffer. Returns how many to draw.
  _build(view, exposure) {
    const d = this.d, keys = this.keys, w = view.world;
    const cx = w[12], cy = w[13], cz = w[14], fx = -w[8], fy = -w[9], fz = -w[10];
    let n = 0;
    for (let i = 0, o = 0; i < MAX; i++, o += S) {
      if (d[o + 7] <= 0) continue;
      const depth = (d[o] - cx) * fx + (d[o + 1] - cy) * fy + (d[o + 2] - cz) * fz;
      if (depth < -4 || depth > 900) continue;
      keys[n++] = (clamp(depth * 32, 0, KEY_MAX) | 0) * MAX + i;
    }
    if (!n) return 0;
    const sub = keys.subarray(0, n);
    sub.sort();
    // emissive particles keep a steady apparent brightness: the eye (and the exposure) adapts as the light fades
    // (capped below half-float range: the transparent pass blends into an rgba16float target)
    const sparkL = Math.min(clamp(3.5e5 * exposure, 9, 70) / exposure, 2.5e4), glowL = Math.min(clamp(1.2e5 * exposure, 2.5, 9) / exposure, 2.5e4);
    const out = this.inst, cv = this.camVel;
    let q = 0;
    for (let j = n - 1; j >= 0; j--) {
      const o = (sub[j] & KEY_MASK) * S;
      const t = d[o + 6] / d[o + 7], kind = d[o + 12], it = 1 - t;
      let size = d[o + 8], r = d[o + 13], g = d[o + 14], b = d[o + 15], a = d[o + 16], ax = 0, ay = 1, az = 0, len = 0;
      if (kind === 0) {
        size += (d[o + 9] - size) * (1 - it * it);
        a *= Math.min(1, t / d[o + 21]) * it * Math.sqrt(it);
      } else if (kind === 1 || kind === 2) {
        const rx = d[o + 3] - cv[0], ry = d[o + 4] - cv[1], rz = d[o + 5] - cv[2], rl = Math.hypot(rx, ry, rz) || 1;
        ax = rx / rl; ay = ry / rl; az = rz / rl;
        if (kind === 1) {
          len = Math.max(rl * 0.007, size * 2);
          a *= Math.min(1, it * 5);
        } else {
          len = Math.max(rl * d[o + 22], size * 3);
          const heat = it * Math.sqrt(it) * sparkL;
          r *= heat; g *= heat * (1 - 0.5 * t); b *= heat * (1 - 0.85 * t);
        }
      } else {
        size += (d[o + 9] - size) * t;
        r *= glowL * it; g *= glowL * it; b *= glowL * it;
      }
      out[q] = d[o]; out[q + 1] = d[o + 1]; out[q + 2] = d[o + 2]; out[q + 3] = size;
      out[q + 4] = r; out[q + 5] = g; out[q + 6] = b; out[q + 7] = a;
      out[q + 8] = ax; out[q + 9] = ay; out[q + 10] = az; out[q + 11] = d[o + 10];
      out[q + 12] = kind; out[q + 13] = d[o + 19]; out[q + 14] = t; out[q + 15] = len;
      out[q + 16] = d[o + 3]; out[q + 17] = d[o + 4]; out[q + 18] = d[o + 5]; out[q + 19] = 0;
      q += F;
    }
    return n;
  }

  // Called inside the renderer's transparent pass.
  draw(pass, r) {
    if (!this.live) return;
    const n = this._build(r.main, r.exposure);
    if (!n) return;
    const dev = gpu.device, Li = r.lights;
    if (this.depthView !== r.depthView || this.lightsVersion !== Li.version) {
      const sh = r.shadows;
      this.group = bindGroup(this.pipeline, 0, [
        r.main.ubo, r.depthView, sh.ubo, sh.arrayView, sampler('shadow'), r.atmo.irrView, sampler('linear'),
        Li.ubo, Li.staticBuf, Li.cellBuf, r.textures.noise.createView(), sampler('linearRepeat'), this.ubo,
      ], 'particles');
      this.depthView = r.depthView; this.lightsVersion = Li.version;
    }
    this.u[0] = r.camLit;
    dev.queue.writeBuffer(this.ubo, 0, this.u);
    dev.queue.writeBuffer(this.buf, 0, this.inst, 0, n * F);
    pass.setPipeline(this.pipeline); pass.setBindGroup(0, this.group); pass.setVertexBuffer(0, this.buf); pass.draw(6, n);
  }
}

export { Particles };
