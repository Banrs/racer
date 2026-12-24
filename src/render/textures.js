// Procedural texture baking: every surface texture in the game is synthesised here on the GPU at load.
//   noise     1024^2 rgba8, tileable: r = perlin fbm, g = cellular F1, b = fine grain, a = ridged fbm
//   matAlbedo 1024^2 desktop / 512^2 mobile x MAT_COUNT rgba8unorm-srgb array: rgb albedo, a = height
//   matNormal 1024^2 desktop / 512^2 mobile x MAT_COUNT rgba8unorm array: rg = tangent normal xy, b = roughness, a = ao
import { gpu, texture, mipCount, fullscreenPipeline, bindGroup, drawFullscreen, sampler, uniformBuffer, WGSL_DOWN_COLOR, downsampleMips } from '../gpu/device.js';
import { WGSL_COMMON } from './common.js';

const MAT = {
  ASPHALT: 0, CONCRETE: 1, ROCK: 2, GRASS: 3, GRAVEL: 4, BARK: 5, FOREST_FLOOR: 6, SNOW: 7, DIRT: 8, GALV: 9, WOOD: 10,
};
const MAT_COUNT = 11;
// PHONE: a phone or tablet (coarse primary pointer, multi-touch); main.js caps the Auto tier on it too.
const PHONE = typeof navigator !== 'undefined' && (navigator.maxTouchPoints || 0) > 1 && typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches;
// Material resolution: 1024 on desktop (sub-millimetre grit and pores resolve at 4K close to the camera; ~120 MB),
// 512 on phones and tablets. MAT_LOD_SHIFT: mip levels above the 512 baseline (fixed-level samples add it).
const MAT_SIZE = PHONE ? 512 : 1024;
const MAT_LOD_SHIFT = Math.log2(MAT_SIZE / 512);
const NOISE_SIZE = 1024;

const WGSL_PERIODIC = /* wgsl */`
// Periodic noise: lattice coordinates wrap at an integer period per axis, so textures tile exactly.
fn pwrap(i: vec2f, per: vec2f) -> vec2f { return i - per * floor(i / per); }
fn ph2(i: vec2f, per: vec2f) -> vec2f { return hash22(pwrap(i, per) + vec2f(11.3, 47.7)); }
fn pgrad(i: vec2f, per: vec2f) -> vec2f { let a = ph2(i, per).x * TAU; return vec2f(cos(a), sin(a)); }
// periodic gradient noise, ~[-1, 1]
fn pnoise2(p: vec2f, per: vec2f) -> f32 {
  let i = floor(p); let f = fract(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let a = dot(pgrad(i, per), f);
  let b = dot(pgrad(i + vec2f(1.0, 0.0), per), f - vec2f(1.0, 0.0));
  let c = dot(pgrad(i + vec2f(0.0, 1.0), per), f - vec2f(0.0, 1.0));
  let d = dot(pgrad(i + vec2f(1.0, 1.0), per), f - vec2f(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y) * 1.42;
}
fn pnoise(p: vec2f, per: f32) -> f32 { return pnoise2(p, vec2f(per)); }
fn pfbm2(p: vec2f, per: vec2f, oct: i32, gain: f32) -> f32 {
  var s = 0.0; var a = 0.5; var f = 1.0; var n = 0.0;
  for (var i = 0; i < oct; i++) { s += a * pnoise2(p * f + vec2f(f32(i) * 13.0), per * f); n += a; a *= gain; f *= 2.0; }
  return s / n;
}
fn pfbm(p: vec2f, per: f32, oct: i32, gain: f32) -> f32 { return pfbm2(p, vec2f(per), oct, gain); }
fn pridged2(p: vec2f, per: vec2f, oct: i32) -> f32 {
  var s = 0.0; var a = 0.5; var f = 1.0; var n = 0.0; var w = 1.0;
  for (var i = 0; i < oct; i++) {
    var r = 1.0 - abs(pnoise2(p * f + vec2f(f32(i) * 7.0), per * f)); r = r * r * w; w = sat(r * 2.0);
    s += a * r; n += a; a *= 0.5; f *= 2.0;
  }
  return s / n;
}
fn pridged(p: vec2f, per: f32, oct: i32) -> f32 { return pridged2(p, vec2f(per), oct); }
// periodic cellular noise: x = F1, y = F2, z = cell id hash
fn pworley2(p: vec2f, per: vec2f) -> vec3f {
  let i = floor(p); let f = fract(p);
  var f1 = 8.0; var f2 = 8.0; var id = 0.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let g = vec2f(f32(x), f32(y));
    let o = ph2(i + g, per);
    let d = length(g + o - f);
    if (d < f1) { f2 = f1; f1 = d; id = hash21(pwrap(i + g, per) + vec2f(3.1, 5.9)); } else if (d < f2) { f2 = d; }
  } }
  return vec3f(f1, f2, id);
}
fn pworley(p: vec2f, per: f32) -> vec3f { return pworley2(p, vec2f(per)); }
// Oriented fibre pattern k (0..5): integer lattice transforms keep the stretched noise tileable.
fn fibre(uv: vec2f, k: i32, seed: f32) -> f32 {
  var q: vec2f; var per: vec2f;
  switch (k) {
    case 0 { q = vec2f(256.0 * uv.x, 32.0 * uv.y); per = vec2f(256.0, 32.0); }
    case 1 { q = vec2f(256.0 * uv.y, 32.0 * uv.x); per = vec2f(256.0, 32.0); }
    case 2 { q = vec2f(192.0 * uv.x + 192.0 * uv.y, -24.0 * uv.x + 24.0 * uv.y); per = vec2f(192.0, 24.0); }
    case 3 { q = vec2f(192.0 * uv.x - 192.0 * uv.y, 24.0 * uv.x + 24.0 * uv.y); per = vec2f(192.0, 24.0); }
    case 4 { q = vec2f(240.0 * uv.x + 120.0 * uv.y, -15.0 * uv.x + 30.0 * uv.y); per = vec2f(120.0, 15.0); }
    default { q = vec2f(120.0 * uv.x + 240.0 * uv.y, -30.0 * uv.x + 15.0 * uv.y); per = vec2f(120.0, 15.0); }
  }
  return pnoise2(q + vec2f(seed * 17.0, seed * 5.0), per);
}
`;

const NOISE_FS = /* wgsl */`
${WGSL_COMMON}
${WGSL_PERIODIC}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let uv = in.uv;
  let r = pfbm(uv * 8.0, 8.0, 6, 0.5) * 0.5 + 0.5;
  let w = pworley(uv * 24.0, 24.0);
  let w2 = pworley(uv * 64.0 + vec2f(5.2, 1.3), 64.0);
  let g = sat(w.x * 0.75 + w2.x * 0.25);
  let b = sat((pnoise(uv * 256.0, 256.0) * 0.6 + pnoise(uv * 512.0 + vec2f(9.1, 3.3), 512.0) * 0.4) * 0.5 + 0.5);
  let a = pridged(uv * 6.0, 6.0, 6);
  return vec4f(r, g, b, a);
}`;

// Material definitions. Each returns albedo (linear), height 0..1, roughness, ao.
const MATERIAL_FS = /* wgsl */`
${WGSL_COMMON}
${WGSL_PERIODIC}
struct Params { layer: f32, pad0: f32, pad1: f32, pad2: f32 }
@group(0) @binding(0) var<uniform> params: Params;
struct M { c: vec3f, h: f32, r: f32, ao: f32 }

fn mAsphalt(uv: vec2f) -> M {
  // Stone mastic as laid on a circuit, tiled at about 0.9 m (1.8 mm per texel): crushed stone of 6 to 10 mm, finer
  // grit between, in a surface resurfaced this season, so the bitumen is still near black and still films part of
  // the stones. The contrast is kept low: beyond a few metres the surface reads as one even dark grey with a fine
  // tooth, never as gravel.
  var m: M;
  let w1 = pworley(uv * 104.0, 104.0);                              // main stones, ~8.6 mm cells
  let w2 = pworley(uv * 212.0 + vec2f(3.7, 9.2), 212.0);            // grit, ~4 mm
  let e1 = w1.y - w1.x;                                             // distance from the cell border: flat-topped stones
  let s1 = smoothstep(0.03, 0.2, e1) * step(0.12, w1.z);
  let s2 = smoothstep(0.05, 0.22, w2.y - w2.x) * step(0.3, w2.z) * (1.0 - s1);
  let binder = pfbm(uv * 12.0, 12.0, 5, 0.6) * 0.5 + 0.5;
  let grain = pnoise(uv * 256.0, 256.0) * 0.5 + 0.5;
  let top = pfbm(uv * 150.0, 150.0, 2, 0.5);                        // pitting on the stone faces
  m.h = sat(s1 * (0.74 + 0.12 * w1.z + top * 0.07) + s2 * (0.42 + 0.14 * w2.z) + binder * 0.08 + grain * 0.07);
  // mineral mix: mostly grey basalt and greywacke, a few paler and a few brown stones
  var stone = mix(vec3f(0.070, 0.070, 0.072), vec3f(0.128, 0.126, 0.120), w1.z);
  stone = mix(stone, vec3f(0.185, 0.180, 0.168), step(0.9, w1.z));
  stone = mix(stone, vec3f(0.105, 0.088, 0.070), step(w1.z, 0.24) * 0.8);
  let grit = mix(vec3f(0.058, 0.058, 0.060), vec3f(0.108, 0.105, 0.098), w2.z);
  var c = vec3f(0.024, 0.024, 0.026) * (0.8 + 0.4 * binder);
  c = mix(c, grit * 0.8, s2 * 0.9);
  // (the film of binder still on the stones: about a third of each face)
  let film = smoothstep(0.55, 0.8, pfbm(uv * 60.0 + vec2f(1.3, 7.1), 60.0, 3, 0.5) * 0.5 + 0.5);
  c = mix(c, mix(stone * (0.93 + 0.14 * top), vec3f(0.03), film * 0.7), s1);
  m.c = c * (0.94 + 0.12 * grain);
  m.r = mix(0.84, mix(mix(0.7, 0.58, w1.z), 0.5, film), s1) - s2 * 0.08;
  m.ao = mix(0.66, 1.0, smoothstep(0.08, 0.55, m.h));
  return m;
}
fn mConcrete(uv: vec2f) -> M {
  var m: M;
  let blot = pfbm(uv * 4.0, 4.0, 5, 0.55);
  let fine = pfbm(uv * 48.0, 48.0, 4, 0.6);
  let pores = pworley(uv * 110.0, 110.0);
  let pore = smoothstep(0.16, 0.05, pores.x) * step(0.7, pores.z);
  let streak = pfbm2(vec2f(uv.x * 30.0, uv.y * 2.0), vec2f(30.0, 2.0), 3, 0.5);
  m.h = sat(0.6 + fine * 0.18 - pore * 0.55 + blot * 0.1);
  m.c = vec3f(0.37, 0.367, 0.355) * (1.0 + blot * 0.06 + fine * 0.06 + streak * 0.015) * (1.0 - pore * 0.4);
  m.r = sat(0.84 + fine * 0.06 - blot * 0.05);
  m.ao = 1.0 - pore * 0.5;
  return m;
}
fn mRock(uv: vec2f) -> M {
  var m: M;
  let warp = vec2f(pfbm(uv * 3.0, 3.0, 3, 0.5), pfbm(uv * 3.0 + vec2f(4.2, 1.7), 3.0, 3, 0.5)) * 0.08;
  let strata = pridged2((uv + warp) * vec2f(3.0, 9.0), vec2f(3.0, 9.0), 5);
  let big = pridged(uv * 4.0 + warp * 2.0, 4.0, 5);
  let crack = pworley((uv + warp) * 9.0, 9.0);
  let edge = smoothstep(0.0, 0.07, crack.y - crack.x);
  let fine = pfbm(uv * 64.0, 64.0, 4, 0.6);
  m.h = sat(big * 0.5 + strata * 0.32 + fine * 0.09 + 0.14) * mix(0.55, 1.0, edge);
  let tone = pfbm(uv * 5.0 + vec2f(2.0, 8.0), 5.0, 4, 0.5) * 0.5 + 0.5;
  var c = mix(vec3f(0.17, 0.16, 0.15), vec3f(0.33, 0.31, 0.28), tone);
  c = mix(c, vec3f(0.24, 0.20, 0.15), sat(strata * 1.4 - 0.7) * 0.6);
  c *= mix(0.5, 1.0, edge) * (0.82 + 0.3 * m.h);
  let lichen = smoothstep(0.62, 0.8, pfbm(uv * 14.0 + vec2f(7.7, 3.1), 14.0, 4, 0.6) * 0.5 + 0.5) * edge;
  m.c = mix(c, vec3f(0.30, 0.33, 0.19), lichen * 0.45);
  m.r = sat(0.86 - fine * 0.05);
  m.ao = mix(0.5, 1.0, edge) * mix(0.75, 1.0, m.h);
  return m;
}
fn mGrass(uv: vec2f) -> M {
  var m: M;
  var blades = 0.0;
  for (var i = 0; i < 6; i++) { blades += abs(fibre(uv, i, f32(i) + 1.0)); }
  blades = sat(1.0 - blades * 0.36);
  let clump = pfbm(uv * 12.0, 12.0, 4, 0.55) * 0.5 + 0.5;
  let patchy = pfbm(uv * 3.0 + vec2f(5.5, 2.5), 3.0, 4, 0.5) * 0.5 + 0.5;
  let fine = pnoise(uv * 200.0, 200.0) * 0.5 + 0.5;
  m.h = sat(clump * 0.55 + blades * 0.35 + fine * 0.1);
  // measured grass reflects about 0.06 / 0.10 / 0.035 (linear): green, but nowhere near pure
  var c = mix(vec3f(0.036, 0.064, 0.034), vec3f(0.082, 0.118, 0.06), clump);
  c = mix(c, vec3f(0.122, 0.13, 0.07), patchy * 0.35);
  c = mix(c, vec3f(0.2, 0.18, 0.1), smoothstep(0.78, 0.95, fine * blades + patchy * 0.2) * 0.5);
  m.c = c * (0.7 + 0.5 * blades);
  m.r = 0.86;
  m.ao = mix(0.6, 1.0, m.h);
  return m;
}
fn mGravel(uv: vec2f) -> M {
  var m: M;
  let w1 = pworley(uv * 44.0, 44.0);
  let w2 = pworley(uv * 90.0 + vec2f(2.3, 7.1), 90.0);
  let st1 = sat(1.0 - w1.x * 1.9);
  let st2 = sat(1.0 - w2.x * 1.9) * 0.6;
  let fine = pnoise(uv * 240.0, 240.0) * 0.5 + 0.5;
  m.h = sat(max(sqrt(st1), sqrt(st2) * 0.75) * 0.9 + fine * 0.08);
  let id = select(w2.z, w1.z, st1 > st2);
  var c = mix(vec3f(0.30, 0.28, 0.25), vec3f(0.52, 0.49, 0.43), id);
  c = mix(c, vec3f(0.62, 0.60, 0.56), step(0.86, id) * 0.8);
  c = mix(c, vec3f(0.19, 0.18, 0.17), step(id, 0.12) * 0.8);
  m.c = c * mix(0.45, 1.05, smoothstep(0.0, 0.55, m.h)) * (0.92 + 0.16 * fine);
  m.r = 0.9;
  m.ao = mix(0.5, 1.0, smoothstep(0.05, 0.6, m.h));
  return m;
}
fn mBark(uv: vec2f) -> M {
  var m: M;
  let warp = pfbm2(uv * vec2f(6.0, 3.0), vec2f(6.0, 3.0), 3, 0.5) * 0.06;
  let w = pworley2(vec2f((uv.x + warp) * 18.0, uv.y * 6.0), vec2f(18.0, 6.0));
  let plate = smoothstep(0.0, 0.16, w.y - w.x);
  let fine = pfbm2(vec2f(uv.x * 80.0, uv.y * 20.0), vec2f(80.0, 20.0), 4, 0.6) * 0.5 + 0.5;
  m.h = sat(plate * (0.5 + 0.4 * w.z) + fine * 0.2);
  var c = mix(vec3f(0.07, 0.05, 0.04), vec3f(0.19, 0.15, 0.12), w.z * 0.7 + fine * 0.3);
  c = mix(vec3f(0.03, 0.025, 0.02), c, plate);
  c = mix(c, vec3f(0.24, 0.22, 0.2), smoothstep(0.7, 0.95, fine) * plate * 0.5);
  m.c = c;
  m.r = 0.9;
  m.ao = mix(0.4, 1.0, plate);
  return m;
}
fn mForestFloor(uv: vec2f) -> M {
  var m: M;
  var needles = 0.0;
  for (var i = 0; i < 6; i++) { needles = max(needles, 1.0 - sat(abs(fibre(uv, i, f32(i) + 9.0)) * 4.5)); }
  let soil = pfbm(uv * 9.0, 9.0, 5, 0.55) * 0.5 + 0.5;
  let twig = pworley(uv * 20.0, 20.0);
  let fine = pnoise(uv * 180.0, 180.0) * 0.5 + 0.5;
  m.h = sat(soil * 0.5 + needles * 0.3 + fine * 0.1);
  var c = mix(vec3f(0.045, 0.032, 0.02), vec3f(0.11, 0.075, 0.04), soil);
  c = mix(c, vec3f(0.24, 0.13, 0.05), needles * 0.55 * (0.5 + 0.5 * twig.z));
  c = mix(c, vec3f(0.07, 0.10, 0.03), smoothstep(0.62, 0.8, pfbm(uv * 5.0 + vec2f(3.3, 8.8), 5.0, 4, 0.5) * 0.5 + 0.5) * 0.6);
  m.c = c * (0.8 + 0.3 * fine);
  m.r = 0.9;
  m.ao = mix(0.6, 1.0, m.h);
  return m;
}
fn mSnow(uv: vec2f) -> M {
  var m: M;
  let drift = pfbm(uv * 4.0, 4.0, 5, 0.5) * 0.5 + 0.5;
  let fine = pfbm(uv * 60.0, 60.0, 4, 0.6) * 0.5 + 0.5;
  let spark = pworley(uv * 200.0, 200.0);
  m.h = sat(drift * 0.8 + fine * 0.15);
  m.c = vec3f(0.86, 0.89, 0.93) * (0.94 + 0.08 * drift);
  m.r = mix(0.62, 0.25, step(0.93, spark.z) * smoothstep(0.3, 0.1, spark.x));
  m.ao = mix(0.85, 1.0, m.h);
  return m;
}
fn mDirt(uv: vec2f) -> M {
  var m: M;
  let soil = pfbm(uv * 7.0, 7.0, 6, 0.6) * 0.5 + 0.5;
  let w = pworley(uv * 30.0, 30.0);
  let peb = smoothstep(0.34, 0.1, w.x) * step(0.55, w.z);
  let w2 = pworley(uv * 9.0 + vec2f(4.1, 2.2), 9.0);
  let rockb = smoothstep(0.3, 0.12, w2.x) * step(0.75, w2.z);
  let fine = pnoise(uv * 220.0, 220.0) * 0.5 + 0.5;
  m.h = sat(soil * 0.45 + peb * 0.3 + rockb * 0.5 + fine * 0.08);
  var c = mix(vec3f(0.085, 0.066, 0.046), vec3f(0.19, 0.155, 0.11), soil);
  c = mix(c, mix(vec3f(0.2, 0.19, 0.17), vec3f(0.4, 0.38, 0.34), w.z), peb * 0.85);
  c = mix(c, vec3f(0.3, 0.29, 0.27), rockb * 0.9);
  m.c = c * (0.85 + 0.25 * fine);
  m.r = 0.9;
  m.ao = mix(0.62, 1.0, m.h);
  return m;
}
fn mGalv(uv: vec2f) -> M {
  var m: M;
  let w = pworley(uv * 14.0, 14.0);
  let fine = pfbm(uv * 90.0, 90.0, 3, 0.6) * 0.5 + 0.5;
  let stain = pfbm2(vec2f(uv.x * 6.0, uv.y * 22.0), vec2f(6.0, 22.0), 4, 0.55) * 0.5 + 0.5;
  m.h = sat(0.5 + (w.z - 0.5) * 0.05 + fine * 0.05);
  m.c = vec3f(0.5, 0.515, 0.53) * (0.9 + 0.12 * w.z) * (0.84 + 0.22 * stain);
  m.r = sat(0.5 + w.z * 0.1 + fine * 0.1);
  m.ao = 1.0;
  return m;
}
fn mWood(uv: vec2f) -> M {
  var m: M;
  let plank = floor(uv.x * 8.0);
  let pid = hash21(vec2f(plank, 3.0));
  let px = fract(uv.x * 8.0);
  let seam = smoothstep(0.0, 0.035, px) * smoothstep(1.0, 0.965, px);
  let g1 = pnoise2(vec2f(uv.x * 160.0, (uv.y + pid * 7.0) * 4.0), vec2f(160.0, 4.0));
  let g2 = pfbm2(vec2f(uv.x * 40.0 + floor(pid * 9.0), uv.y * 3.0), vec2f(40.0, 3.0), 4, 0.55);
  let grain = sat(0.5 + g1 * 0.3 + g2 * 0.4);
  m.h = sat(grain * 0.5 + 0.4) * seam;
  let base = mix(vec3f(0.16, 0.095, 0.05), vec3f(0.30, 0.19, 0.10), pid);
  m.c = base * (0.6 + 0.6 * grain) * mix(0.3, 1.0, seam);
  m.r = 0.78;
  m.ao = mix(0.5, 1.0, seam);
  return m;
}
struct BakeOut { @location(0) albedoH: vec4f, @location(1) aux: vec4f }
@fragment fn fs_main(in: FsOut) -> BakeOut {
  var m: M;
  let l = i32(params.layer + 0.5);
  switch (l) {
    case 0 { m = mAsphalt(in.uv); }
    case 1 { m = mConcrete(in.uv); }
    case 2 { m = mRock(in.uv); }
    case 3 { m = mGrass(in.uv); }
    case 4 { m = mGravel(in.uv); }
    case 5 { m = mBark(in.uv); }
    case 6 { m = mForestFloor(in.uv); }
    case 7 { m = mSnow(in.uv); }
    case 8 { m = mDirt(in.uv); }
    case 9 { m = mGalv(in.uv); }
    default { m = mWood(in.uv); }
  }
  var o: BakeOut;
  o.albedoH = vec4f(max(m.c, vec3f(0.0)), sat(m.h));
  o.aux = vec4f(sat(m.r), sat(m.ao), 0.0, 1.0);
  return o;
}`;

// Height -> tangent-space normal, packed with roughness and ao.
const NORMAL_FS = /* wgsl */`
struct Params { strength: f32, texel: f32, pad0: f32, pad1: f32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var heightTex: texture_2d<f32>;
@group(0) @binding(3) var auxTex: texture_2d<f32>;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let t = params.texel;
  let hl = textureSampleLevel(heightTex, samp, in.uv - vec2f(t, 0.0), 0.0).a;
  let hr = textureSampleLevel(heightTex, samp, in.uv + vec2f(t, 0.0), 0.0).a;
  let hd = textureSampleLevel(heightTex, samp, in.uv - vec2f(0.0, t), 0.0).a;
  let hu = textureSampleLevel(heightTex, samp, in.uv + vec2f(0.0, t), 0.0).a;
  let n = normalize(vec3f((hl - hr) * params.strength, (hd - hu) * params.strength, 1.0));
  let aux = textureSampleLevel(auxTex, samp, in.uv, 0.0);
  return vec4f(n.xy * 0.5 + 0.5, aux.r, aux.g);
}`;

// Normal-map downsample: averages normals, and converts the lost variance into extra roughness (Toksvig).
const DOWN_NORMAL_FS = /* wgsl */`
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var src: texture_2d<f32>;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let d = vec2f(textureDimensions(src));
  let o = 0.5 / d;
  var n = vec3f(0.0); var r2 = 0.0; var ao = 0.0;
  for (var i = 0; i < 4; i++) {
    let uv = in.uv + vec2f(select(-o.x, o.x, (i & 1) == 1), select(-o.y, o.y, (i & 2) == 2));
    let s = textureSampleLevel(src, samp, uv, 0.0);
    let xy = s.xy * 2.0 - 1.0;
    n += vec3f(xy, sqrt(max(1.0 - dot(xy, xy), 0.0)));
    r2 += s.b * s.b; ao += s.a;
  }
  n *= 0.25;
  let len = max(length(n), 1e-4);
  let variance = (1.0 - len) / len;
  let rough = sqrt(clamp(r2 * 0.25 + variance * 0.35, 0.0, 1.0));
  let nn = n / len;
  return vec4f(nn.xy * 0.5 + 0.5, rough, ao * 0.25);
}`;

async function bakeTextures() {
  const d = gpu.device;
  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT;
  const noise = texture('noise', 'rgba8unorm', NOISE_SIZE, NOISE_SIZE, { mips: mipCount(NOISE_SIZE, NOISE_SIZE), usage });
  const matAlbedo = texture('matAlbedo', 'rgba8unorm-srgb', MAT_SIZE, MAT_SIZE, { layers: MAT_COUNT, mips: mipCount(MAT_SIZE, MAT_SIZE), usage });
  const matNormal = texture('matNormal', 'rgba8unorm', MAT_SIZE, MAT_SIZE, { layers: MAT_COUNT, mips: mipCount(MAT_SIZE, MAT_SIZE), usage });
  const aux = texture('matAux', 'rgba8unorm', MAT_SIZE, MAT_SIZE, { usage });
  const auxView = aux.createView();

  const [pNoise, pMat, pNormal, pDownSrgb, pDownLin, pDownNormal] = await Promise.all([
    fullscreenPipeline('bake-noise', NOISE_FS, [{ format: 'rgba8unorm' }]),
    fullscreenPipeline('bake-material', MATERIAL_FS, [{ format: 'rgba8unorm-srgb' }, { format: 'rgba8unorm' }]),
    fullscreenPipeline('bake-normal', NORMAL_FS, [{ format: 'rgba8unorm' }]),
    fullscreenPipeline('mip-srgb', WGSL_DOWN_COLOR, [{ format: 'rgba8unorm-srgb' }]),
    fullscreenPipeline('mip-lin', WGSL_DOWN_COLOR, [{ format: 'rgba8unorm' }]),
    fullscreenPipeline('mip-normal', DOWN_NORMAL_FS, [{ format: 'rgba8unorm' }]),
  ]);

  const strengths = [1.5, 1.4, 4.6, 2.4, 3.6, 4.2, 2.4, 0.8, 3.0, 0.35, 2.0];
  const stride = 256, ubo = uniformBuffer('bake-params', MAT_COUNT * stride), ubo2 = uniformBuffer('normal-params', MAT_COUNT * stride);
  const mData = new Float32Array(MAT_COUNT * 64), nData = new Float32Array(MAT_COUNT * 64);
  for (let layer = 0; layer < MAT_COUNT; layer++) {
    mData[layer * 64] = layer;
    nData[layer * 64] = strengths[layer] * (MAT_SIZE / 512); nData[layer * 64 + 1] = 1 / MAT_SIZE;
  }
  d.queue.writeBuffer(ubo, 0, mData);
  d.queue.writeBuffer(ubo2, 0, nData);

  const rep = sampler('linearRepeat'), enc = d.createCommandEncoder();
  drawFullscreen(enc, pNoise, [noise.createView({ baseMipLevel: 0, mipLevelCount: 1 })], [], 'noise');
  downsampleMips(enc, noise, pDownLin, 0, 'noise-mip');
  for (let layer = 0; layer < MAT_COUNT; layer++) {
    const albedoMip0 = matAlbedo.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: 0, mipLevelCount: 1 });
    const normalMip0 = matNormal.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: 0, mipLevelCount: 1 });
    drawFullscreen(enc, pMat, [albedoMip0, auxView], [bindGroup(pMat, 0, [{ buffer: ubo, offset: layer * stride, size: 16 }])], 'bake-mat');
    drawFullscreen(enc, pNormal, [normalMip0], [bindGroup(pNormal, 0, [{ buffer: ubo2, offset: layer * stride, size: 16 }, rep, albedoMip0, auxView])], 'bake-normal');
    downsampleMips(enc, matAlbedo, pDownSrgb, layer, 'albedo-mip');
    downsampleMips(enc, matNormal, pDownNormal, layer, 'normal-mip');
  }
  d.queue.submit([enc.finish()]);
  ubo.destroy(); ubo2.destroy(); aux.destroy();
  return {
    noise, matAlbedo, matNormal, noiseView: noise.createView(),
    albedoArrayView: matAlbedo.createView({ dimension: '2d-array' }), normalArrayView: matNormal.createView({ dimension: '2d-array' }),
  };
}

export { MAT, MAT_LOD_SHIFT, PHONE, bakeTextures };
