// The surface textures, made at load:
//   noise     1024^2 rgba8, tileable: r = perlin fbm, g = cellular F1, b = fine grain, a = ridged fbm
//   matAlbedo 1024^2 desktop / 512^2 mobile x MAT_COUNT rgba8unorm-srgb array: rgb albedo, a = height
//   matNormal 1024^2 desktop / 512^2 mobile x MAT_COUNT rgba8unorm array: rg = tangent normal xy, b = roughness, a = ao
// The materials are scans of real surfaces (tools/materials.py), graded to the reflectances the lighting works with.
import { gpu, texture, mipCount, fullscreenPipeline, bindGroup, drawFullscreen, sampler, WGSL_DOWN_COLOR, downsampleMips } from '../gpu/device.js';
import { assetBytes } from '../core/assets.js';
import { WGSL_COMMON } from './common.js';

const MAT = {
  ASPHALT: 0, CONCRETE: 1, ROCK: 2, GRASS: 3, GRAVEL: 4, BARK: 5, FOREST_FLOOR: 6, SNOW: 7, DIRT: 8, GALV: 9, WOOD: 10,
};
const MAT_COUNT = 11;
// Metres of the real surface a scan covers: the scale its stones, blades and leaves are right at.
const MAT_M = { ASPHALT: 2, CONCRETE: 2.5, ROCK: 2.7, GRASS: 1.6, GRAVEL: 2, BARK: 1, FOREST_FLOOR: 2.3, SNOW: 2, DIRT: 2, WOOD: 1.5 };
// WGSL: that material on level ground (world p, screen derivatives gx and gy), laid straight or without its repeat
const layAt = (name, fn = 'lay') => { const m = MAT_M[name]; return `${fn}(${MAT[name]}, p.xz / ${m}, gx / ${m}, gy / ${m})`; };
const wildAt = (name) => layAt(name, 'layWild');
// PHONE: a phone or tablet (coarse primary pointer, multi-touch); main.js caps the Auto tier on it too.
const PHONE = typeof navigator !== 'undefined' && (navigator.maxTouchPoints || 0) > 1 && typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches;
// Material resolution: 1024 on desktop (sub-millimetre grit and pores resolve at 4K close to the camera; ~120 MB),
// 512 on phones and tablets. MAT_LOD_SHIFT: mip levels above the 512 baseline (fixed-level samples add it).
const MAT_SIZE = PHONE ? 512 : 1024;
const MAT_LOD_SHIFT = Math.log2(MAT_SIZE / 512);
const NOISE_SIZE = 1024;

const NOISE_FS = /* wgsl */`
${WGSL_COMMON}
// Periodic noise: lattice coordinates wrap at an integer period, so the texture tiles exactly.
fn ph2(i: vec2f, per: f32) -> vec2f { return hash22(i - per * floor(i / per) + vec2f(11.3, 47.7)); }
fn pgrad(i: vec2f, per: f32) -> vec2f { let a = ph2(i, per).x * TAU; return vec2f(cos(a), sin(a)); }
// gradient noise, ~[-1, 1]
fn pnoise(p: vec2f, per: f32) -> f32 {
  let i = floor(p); let f = fract(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let a = dot(pgrad(i, per), f);
  let b = dot(pgrad(i + vec2f(1.0, 0.0), per), f - vec2f(1.0, 0.0));
  let c = dot(pgrad(i + vec2f(0.0, 1.0), per), f - vec2f(0.0, 1.0));
  let d = dot(pgrad(i + vec2f(1.0, 1.0), per), f - vec2f(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y) * 1.42;
}
fn pfbm(p: vec2f, per: f32) -> f32 {
  var s = 0.0; var a = 0.5; var f = 1.0; var n = 0.0;
  for (var i = 0; i < 6; i++) { s += a * pnoise(p * f + vec2f(f32(i) * 13.0), per * f); n += a; a *= 0.5; f *= 2.0; }
  return s / n;
}
fn pridged(p: vec2f, per: f32) -> f32 {
  var s = 0.0; var a = 0.5; var f = 1.0; var n = 0.0; var w = 1.0;
  for (var i = 0; i < 6; i++) {
    var r = 1.0 - abs(pnoise(p * f + vec2f(f32(i) * 7.0), per * f)); r = r * r * w; w = sat(r * 2.0);
    s += a * r; n += a; a *= 0.5; f *= 2.0;
  }
  return s / n;
}
// distance to the nearest point of a jittered lattice
fn pworley(p: vec2f, per: f32) -> f32 {
  let i = floor(p); let f = fract(p);
  var near = 8.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let g = vec2f(f32(x), f32(y));
    near = min(near, length(g + ph2(i + g, per) - f));
  } }
  return near;
}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let uv = in.uv;
  let r = pfbm(uv * 8.0, 8.0) * 0.5 + 0.5;
  let g = sat(pworley(uv * 24.0, 24.0) * 0.75 + pworley(uv * 64.0 + vec2f(5.2, 1.3), 64.0) * 0.25);
  let b = sat((pnoise(uv * 256.0, 256.0) * 0.6 + pnoise(uv * 512.0 + vec2f(9.1, 3.3), 512.0) * 0.4) * 0.5 + 0.5);
  return vec4f(r, g, b, pridged(uv * 6.0, 6.0));
}`;

// One layer of the two arrays from the three pictures of a scan.
const MATERIAL_FS = /* wgsl */`
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var colour: texture_2d<f32>;
@group(0) @binding(2) var normalRough: texture_2d<f32>;
@group(0) @binding(3) var heightAo: texture_2d<f32>;
struct BakeOut { @location(0) albedoH: vec4f, @location(1) normal: vec4f }
@fragment fn fs_main(in: FsOut) -> BakeOut {
  let h = textureSampleLevel(heightAo, samp, in.uv, 0.0);
  return BakeOut(vec4f(textureSampleLevel(colour, samp, in.uv, 0.0).rgb, h.r), vec4f(textureSampleLevel(normalRough, samp, in.uv, 0.0).rgb, h.g));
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

// The pictures of assets/materials.bin (its layout: tools/materials.py), three to a layer, decoded side by side.
async function scans() {
  const bytes = await assetBytes('materials.bin'), head = new DataView(bytes.buffer, bytes.byteOffset), n = head.getUint32(0, true) * 3;
  let at = 4 + n * 4;
  return Promise.all(Array.from({ length: n }, (_, i) => {
    const blob = new Blob([bytes.subarray(at, at += head.getUint32(4 + i * 4, true))], { type: 'image/avif' });
    return createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  }));
}

// The textures, still empty: the renderer binds them and compiles its passes while bakeTextures draws them.
function createTextures() {
  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT;
  const noise = texture('noise', 'rgba8unorm', NOISE_SIZE, NOISE_SIZE, { mips: mipCount(NOISE_SIZE, NOISE_SIZE), usage });
  const matAlbedo = texture('matAlbedo', 'rgba8unorm-srgb', MAT_SIZE, MAT_SIZE, { layers: MAT_COUNT, mips: mipCount(MAT_SIZE, MAT_SIZE), usage });
  const matNormal = texture('matNormal', 'rgba8unorm', MAT_SIZE, MAT_SIZE, { layers: MAT_COUNT, mips: mipCount(MAT_SIZE, MAT_SIZE), usage });
  return {
    noise, matAlbedo, matNormal, noiseView: noise.createView(),
    albedoArrayView: matAlbedo.createView({ dimension: '2d-array' }), normalArrayView: matNormal.createView({ dimension: '2d-array' }),
  };
}
async function bakeTextures({ noise, matAlbedo, matNormal }) {
  const d = gpu.device;
  const [pictures, pNoise, pMat, pDownSrgb, pDownLin, pDownNormal] = await Promise.all([
    scans(),
    fullscreenPipeline('bake-noise', NOISE_FS, [{ format: 'rgba8unorm' }]),
    fullscreenPipeline('bake-material', MATERIAL_FS, [{ format: 'rgba8unorm-srgb' }, { format: 'rgba8unorm' }]),
    fullscreenPipeline('mip-srgb', WGSL_DOWN_COLOR, [{ format: 'rgba8unorm-srgb' }]),
    fullscreenPipeline('mip-lin', WGSL_DOWN_COLOR, [{ format: 'rgba8unorm' }]),
    fullscreenPipeline('mip-normal', DOWN_NORMAL_FS, [{ format: 'rgba8unorm' }]),
  ]);

  const enc = d.createCommandEncoder();
  drawFullscreen(enc, pNoise, [noise.createView({ baseMipLevel: 0, mipLevelCount: 1 })], [], 'noise');
  downsampleMips(enc, noise, pDownLin, 0, 'noise-mip');
  d.queue.submit([enc.finish()]);
  const size = [pictures[0].width, pictures[0].height], usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_DST;
  const taken = ['rgba8unorm-srgb', 'rgba8unorm', 'rgba8unorm'].map((format) => texture('scan', format, ...size, { usage }));
  const group = bindGroup(pMat, 0, [sampler('linearRepeat'), ...taken.map((t) => t.createView())]);
  for (let layer = 0; layer < MAT_COUNT; layer++) {
    taken.forEach((t, i) => {
      const picture = pictures[layer * 3 + i];
      d.queue.copyExternalImageToTexture({ source: picture }, { texture: t }, size);
      picture.close();
    });
    const enc = d.createCommandEncoder();
    drawFullscreen(enc, pMat, [matAlbedo, matNormal].map((t) => t.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: 0, mipLevelCount: 1 })), [group], 'bake-mat');
    downsampleMips(enc, matAlbedo, pDownSrgb, layer, 'albedo-mip');
    downsampleMips(enc, matNormal, pDownNormal, layer, 'normal-mip');
    d.queue.submit([enc.finish()]);
  }
  for (const t of taken) t.destroy();
}

export { MAT, MAT_M, layAt, wildAt, MAT_LOD_SHIFT, PHONE, createTextures, bakeTextures };
