// The surface textures, made at load:
//   noise     1024^2 rgba8, tileable: r = perlin fbm, g = cellular F1, b = fine grain, a = ridged fbm
//   matAlbedo 1024^2 desktop / 512^2 mobile x MAT_COUNT sRGB (BC3 where available): rgb albedo, a = height (BLADES: cover)
//   matNormal 1024^2 desktop / 512^2 mobile x MAT_COUNT rgba8unorm array: rg = tangent normal xy, b = roughness, a = ao
// The materials are painted by the GPU, stone by stone and blade by blade (materials.js).
import { bindings, tex2d, uniform } from './bindings.js';
import { gpu, texture, mipCount, fullscreenPipeline, bindGroup, drawFullscreen, sampler, uniformBuffer, layerView, WGSL_DOWN_COLOR, downsampleMips } from '../gpu/device.js';
import { WGSL_COMMON } from './common.js';
import { SURFACES, WGSL_PERIODIC, WGSL_SURFACES } from './materials.js';
import { albedoArray, albedoEncoder, paintAlbedo } from '../gpu/albedo.js';

// A material's layer in the arrays, and the metres its tile covers.
const MAT = Object.fromEntries(SURFACES.map(({ key }, layer) => [key, layer])), MAT_COUNT = SURFACES.length;
const MAT_M = Object.fromEntries(SURFACES.map(({ key, metres }) => [key, metres]));
// WGSL: that material on level ground (world p, screen derivatives gx and gy), laid straight or without its repeat
const layAt = (name, fn = 'lay') => { const m = MAT_M[name]; return `${fn}(${MAT[name]}, p.xz / ${m}, gx / ${m}, gy / ${m})`; };
const wildAt = (name) => layAt(name, 'layWild');
// (and with its depth: slant, common.js)
const deepAt = (name) => layAt(name, 'layDeep').replace(/\)$/, ', slant)');
// PHONE: a phone or tablet (coarse primary pointer, multi-touch); main.js caps the Auto tier on it too.
const PHONE = typeof navigator !== 'undefined' && (navigator.maxTouchPoints || 0) > 1 && typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches;
// Material resolution: 1024 on desktop (sub-millimetre grit and pores resolve at 4K close to the camera; ~120 MB),
// 512 on phones and tablets. MAT_LOD_SHIFT: mip levels above the 512 baseline (fixed-level samples add it).
const MAT_SIZE = PHONE ? 512 : 1024;
const MAT_LOD_SHIFT = Math.log2(MAT_SIZE / 512);
const NOISE_SIZE = 1024;

const NOISE_FS = /* wgsl */`
${WGSL_COMMON}
${WGSL_PERIODIC}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let uv = in.uv;
  let r = pfbm(uv * 8.0, 8.0, 6, 0.5) * 0.5 + 0.5;
  let g = sat(pworley(uv * 24.0, 24.0) * 0.75 + pworley(uv * 64.0 + vec2f(5.2, 1.3), 64.0) * 0.25);
  let b = sat((pnoise(uv * 256.0, 256.0) * 0.6 + pnoise(uv * 512.0 + vec2f(9.1, 3.3), 512.0) * 0.4) * 0.5 + 0.5);
  return vec4f(r, g, b, pridged(uv * 6.0, 6.0, 6));
}`;

// One entry per surface in one module. Four subtexel samples retain fine edges.
// Convert height to texels here so finite differences in the grading pass are slopes.
const paintEntry = ({ paint, metres }) => /* wgsl */`
@fragment fn fs_${paint}(in: FsOut) -> Painted {
  var c = vec3f(0.0); var z = 0.0; var r = 0.0;
  for (var k = 0; k < 4; k++) {
    let m = ${paint}(in.uv + (vec2f(f32(k & 1), f32(k >> 1)) - 0.5) * ${0.5 / MAT_SIZE});
    c += max(m.c, vec3f(0.0)) * 0.25;
    z += m.z * ${(0.25 * MAT_SIZE / metres).toFixed(3)};
    r += m.r * 0.25;
  }
  return Painted(vec4f(c, z), vec4f(z * z, r, 0.0, 1.0));
}`;
const PAINT_FS = /* wgsl */`
${WGSL_COMMON}
${WGSL_PERIODIC}
${WGSL_SURFACES}
struct Painted { @location(0) colour: vec4f, @location(1) more: vec4f }
${SURFACES.map(paintEntry).join('\n')}`;

// Graded: colour, roughness and height to the means asked for (their own means are the last mips), the normal from the
// slopes, and the shade of a hollow from how far the ground around it stands above it.
const GRADE_FS = /* wgsl */`
struct Aim { albedo: vec3f, rough: f32, height: f32, spread: f32 }
${bindings({ aim: uniform('Aim'), samp: 'sampler', colour: tex2d, more: tex2d })}
struct Graded { @location(0) albedoH: vec4f, @location(1) normal: vec4f }
@fragment fn fs_main(in: FsOut) -> Graded {
  let own = textureSampleLevel(colour, samp, in.uv, 0.0); let mean = textureSampleLevel(colour, samp, in.uv, 16.0); let rest = textureSampleLevel(more, samp, in.uv, 16.0);
  let t = 1.0 / vec2f(textureDimensions(colour));
  let slope = 0.5 * vec2f(textureSampleLevel(colour, samp, in.uv - vec2f(t.x, 0.0), 0.0).a - textureSampleLevel(colour, samp, in.uv + vec2f(t.x, 0.0), 0.0).a,
                          textureSampleLevel(colour, samp, in.uv - vec2f(0.0, t.y), 0.0).a - textureSampleLevel(colour, samp, in.uv + vec2f(0.0, t.y), 0.0).a);
  var shade = 0.0;
  for (var mip = 1; mip < 6; mip++) { shade += clamp((textureSampleLevel(colour, samp, in.uv, f32(mip)).a - own.a) / exp2(f32(mip)), 0.0, 1.0); }
  // (no spread: what the painting gives is no height but a share of cover, for a tile of one metre)
  let height = select(aim.height + (own.a - mean.a) / sqrt(max(rest.r - mean.a * mean.a, 1e-8)) * aim.spread, own.a * t.x, aim.spread == 0.0);
  let rough = textureSampleLevel(more, samp, in.uv, 0.0).g - rest.g + aim.rough;
  return Graded(vec4f(own.rgb / mean.rgb * aim.albedo, clamp(height, 0.0, 1.0)), vec4f(normalize(vec3f(slope, 1.0)).xy * 0.5 + 0.5, clamp(rough, 0.05, 1.0), exp(-1.1 * shade)));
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

// The textures, still empty: the renderer binds them and compiles its passes while bakeTextures draws them.
function createTextures() {
  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT;
  const noise = texture('noise', 'rgba8unorm', NOISE_SIZE, NOISE_SIZE, { mips: mipCount(NOISE_SIZE, NOISE_SIZE), usage });
  const matAlbedo = albedoArray('matAlbedo', MAT_SIZE, MAT_SIZE, MAT_COUNT, mipCount(MAT_SIZE, MAT_SIZE));
  const matNormal = texture('matNormal', 'rgba8unorm', MAT_SIZE, MAT_SIZE, { layers: MAT_COUNT, mips: mipCount(MAT_SIZE, MAT_SIZE), usage });
  return {
    noise, matAlbedo, matNormal, noiseView: noise.createView(),
    albedoArrayView: matAlbedo.createView({ dimension: '2d-array' }), normalArrayView: matNormal.createView({ dimension: '2d-array' }),
  };
}
async function bakeTextures({ noise, matAlbedo, matNormal }) {
  const [encode, pNoise, pGrade, pDownSrgb, pDownLin, pDownNormal, pDownPaint, ...paints] = await Promise.all([
    albedoEncoder(), fullscreenPipeline('bake-noise', NOISE_FS, [{ format: 'rgba8unorm' }]),
    fullscreenPipeline('grade', GRADE_FS, [{ format: 'rgba8unorm-srgb' }, { format: 'rgba8unorm' }]),
    fullscreenPipeline('mip-srgb', WGSL_DOWN_COLOR, [{ format: 'rgba8unorm-srgb' }]),
    fullscreenPipeline('mip-lin', WGSL_DOWN_COLOR, [{ format: 'rgba8unorm' }]),
    fullscreenPipeline('mip-normal', DOWN_NORMAL_FS, [{ format: 'rgba8unorm' }]),
    fullscreenPipeline('mip-paint', WGSL_DOWN_COLOR, [{ format: 'rgba16float' }]),
    ...SURFACES.map(({ key, paint }) => fullscreenPipeline('paint ' + key, PAINT_FS, [{ format: 'rgba16float' }, { format: 'rgba16float' }], 'fs_' + paint)),
  ]);
  const queue = gpu.device.queue, enc = gpu.device.createCommandEncoder();
  drawFullscreen(enc, pNoise, [noise.createView({ baseMipLevel: 0, mipLevelCount: 1 })], [], 'noise');
  downsampleMips(enc, noise, pDownLin, 0, 'noise-mip');
  queue.submit([enc.finish()]);
  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT, mips = mipCount(MAT_SIZE, MAT_SIZE);
  const wet = ['colour', 'more'].map((name) => texture('paint ' + name, 'rgba16float', MAT_SIZE, MAT_SIZE, { mips, usage })), aim = uniformBuffer('grade', 32);
  const group = bindGroup(pGrade, 0, [aim, sampler('linearRepeat'), ...wet.map((t) => t.createView())]);
  const paint = paintAlbedo(matAlbedo, encode);
  SURFACES.forEach(({ albedo, rough, height }, layer) => {
    queue.writeBuffer(aim, 0, new Float32Array([...albedo, rough, ...height]));
    const enc = gpu.device.createCommandEncoder();
    drawFullscreen(enc, paints[layer], wet.map((t) => layerView(t)), [], 'paint');
    for (const t of wet) downsampleMips(enc, t, pDownPaint, 0, 'paint-mip');
    drawFullscreen(enc, pGrade, [layerView(paint.image, paint.layer(layer)), layerView(matNormal, layer)], [group], 'grade');
    downsampleMips(enc, paint.image, pDownSrgb, paint.layer(layer), 'albedo-mip');
    downsampleMips(enc, matNormal, pDownNormal, layer, 'normal-mip');
    paint.store(enc, layer);
    queue.submit([enc.finish()]);
  });
  paint.destroy();
  for (const t of [...wet, aim]) t.destroy();
}

export { MAT, MAT_M, layAt, wildAt, deepAt, MAT_LOD_SHIFT, PHONE, createTextures, bakeTextures };
