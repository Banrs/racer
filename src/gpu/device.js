// WebGPU device bring-up and small helpers shared by every render module.
// `gpu` is a singleton populated by initGPU(); modules read gpu.device etc. after boot.

const gpu = {
  adapter: null, device: null, canvas: null, context: null, format: 'bgra8unorm',
  features: new Set(), limits: null, errors: [], onError: null, onLost: null,
};

class GpuUnsupportedError extends Error {}

function report(kind, message) {
  const text = `[${kind}] ${message}`;
  gpu.errors.push(text);
  if (gpu.errors.length > 200) gpu.errors.shift();
  console.error(text);
  if (gpu.onError) gpu.onError(text);
}

// Largest 2D texture side this game asks for (and relies on: textures derived from a lap's length are paged or folded
// to fit, roadmesh.js).
const MAX_TEXTURE_2D = 8192;

async function initGPU(canvas) {
  if (!navigator.gpu) throw new GpuUnsupportedError('This browser does not expose WebGPU.');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new GpuUnsupportedError('No WebGPU adapter is available on this device.');
  const wanted = ['float32-filterable', 'timestamp-query', 'depth-clip-control', 'rg11b10ufloat-renderable', 'float32-blendable', 'indirect-first-instance'];
  const requiredFeatures = wanted.filter((f) => adapter.features.has(f));
  const L = adapter.limits;
  const requiredLimits = {
    maxTextureDimension2D: Math.min(L.maxTextureDimension2D, MAX_TEXTURE_2D),
    maxColorAttachmentBytesPerSample: Math.min(L.maxColorAttachmentBytesPerSample, 64),
    // Extra slot for the compacted reflection rays where the adapter allows it.
    maxStorageBuffersPerShaderStage: Math.min(L.maxStorageBuffersPerShaderStage, 9),
    maxStorageBufferBindingSize: Math.min(L.maxStorageBufferBindingSize, 1 << 30),
    maxBufferSize: Math.min(L.maxBufferSize, 1 << 30),
    maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize,
    // the reflection rays read 17 textures (ssr.js builds a reduced shader where only the base 16 are allowed)
    maxSampledTexturesPerShaderStage: Math.min(L.maxSampledTexturesPerShaderStage, 24),
  };
  const device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
  device.addEventListener('uncapturederror', (e) => report('gpu', e.error && e.error.message ? e.error.message : String(e.error)));
  // (a lost device is not recreated: gpu.onLost tells the player to reload)
  device.lost.then((info) => { if (info.reason === 'destroyed') return; report('gpu', 'device lost: ' + info.message); gpu.onLost?.(info); });
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });
  Object.assign(gpu, { adapter, device, canvas, context, format, features: new Set(requiredFeatures), limits: device.limits });
  trackAllocations(device);
  return gpu;
}

// ---- allocation tracking -----------------------------------------------------------------------
// Every buffer and texture is counted (gpu.mem: live objects and approximate bytes). While gpu.scope is an array,
// new buffers and textures are also pushed into it, so a world can release everything it created in one go.
const BPP = { r8unorm: 1, rg8unorm: 2, rgba8unorm: 4, 'rgba8unorm-srgb': 4, rgba8snorm: 4, bgra8unorm: 4, r16uint: 2, rg16uint: 4, r16float: 2, rg16float: 4, rgba16float: 8, r32float: 4, rg32float: 8, rgba32float: 16, depth32float: 4, depth24plus: 4, rg11b10ufloat: 4, r32uint: 4 };
gpu.mem = { buffers: 0, textures: 0, bytes: 0 };
gpu.scope = null;
function trackAllocations(device) {
  const mem = gpu.mem;
  const wrap = (obj, bytes, kind) => {
    mem[kind]++; mem.bytes += bytes;
    if (gpu.scope) gpu.scope.push(obj);
    const destroy = obj.destroy.bind(obj);
    let live = true;
    obj.destroy = () => { if (live) { live = false; mem[kind]--; mem.bytes -= bytes; } destroy(); };
    return obj;
  };
  const cb = device.createBuffer.bind(device), ct = device.createTexture.bind(device);
  device.createBuffer = (desc) => wrap(cb(desc), desc.size, 'buffers');
  device.createTexture = (desc) => {
    const s = Array.isArray(desc.size) ? desc.size : [desc.size.width, desc.size.height || 1, desc.size.depthOrArrayLayers || 1];
    const mips = desc.mipLevelCount || 1;
    const bytes = Math.round(s[0] * (s[1] || 1) * (s[2] || 1) * (BPP[desc.format] || 4) * (mips > 1 ? 4 / 3 : 1) * (desc.sampleCount || 1));
    return wrap(ct(desc), bytes, 'textures');
  };
}

// ---- shaders -----------------------------------------------------------------------------------
const moduleCache = new Map();
const samplers = new Map();
const fsPipelines = new Map();
let _cacheDev = null;
function ensureCache() {
  if (_cacheDev !== gpu.device) {
    moduleCache.clear(); samplers.clear(); fsPipelines.clear();
    _cacheDev = gpu.device;
  }
}
function shader(label, code) {
  ensureCache();
  const hit = moduleCache.get(code);
  if (hit) return hit;
  const module = gpu.device.createShaderModule({ label, code });
  moduleCache.set(code, module);
  module.getCompilationInfo().then((info) => {
    const lines = code.split('\n');
    for (const m of info.messages) {
      if (m.type !== 'error') continue;
      const ctx = [];
      for (let i = Math.max(0, m.lineNum - 3); i < Math.min(lines.length, m.lineNum + 2); i++) ctx.push(`${i + 1 === m.lineNum ? '>' : ' '}${String(i + 1).padStart(4)} ${lines[i]}`);
      report('wgsl', `${label}:${m.lineNum}:${m.linePos} ${m.message}\n${ctx.join('\n')}`);
    }
  });
  return module;
}

// Async pipeline creation so shaders compile during the loading screen instead of hitching mid-race.
const reported = (desc, p) => p.catch((e) => { report('pipeline', `${desc.label}: ${e.message}`); throw e; });
const renderPipeline = (desc) => reported(desc, gpu.device.createRenderPipelineAsync(desc));
const computePipeline = (desc) => reported(desc, gpu.device.createComputePipelineAsync(desc));

// ---- resources ---------------------------------------------------------------------------------
const TU = () => GPUTextureUsage;
function texture(label, format, width, height, opts = {}) {
  const usage = opts.usage ?? (TU().TEXTURE_BINDING | TU().RENDER_ATTACHMENT | TU().COPY_SRC);   // (copy source: developer read-backs)
  return gpu.device.createTexture({
    label, format, usage,
    size: [Math.max(1, width | 0), Math.max(1, height | 0), opts.layers || 1],
    mipLevelCount: opts.mips || 1, dimension: opts.dimension || '2d', sampleCount: 1,
  });
}
function mipCount(w, h) { return 1 + Math.floor(Math.log2(Math.max(w, h))); }

function buffer(label, sizeOrData, usage) {
  const isData = typeof sizeOrData !== 'number';
  const size = isData ? sizeOrData.byteLength : sizeOrData;
  const buf = gpu.device.createBuffer({ label, size: Math.max(16, Math.ceil(size / 4) * 4), usage, mappedAtCreation: isData });
  if (isData) {
    const src = sizeOrData instanceof ArrayBuffer ? new Uint8Array(sizeOrData) : new Uint8Array(sizeOrData.buffer, sizeOrData.byteOffset, sizeOrData.byteLength);
    new Uint8Array(buf.getMappedRange()).set(src);
    buf.unmap();
  }
  return buf;
}
const vertexBuffer = (label, data) => buffer(label, data, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
const indexBuffer = (label, data) => buffer(label, data, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST);
const uniformBuffer = (label, size) => buffer(label, size, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
const storageBuffer = (label, sizeOrData) => buffer(label, sizeOrData, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);

function sampler(key) {
  ensureCache();
  let s = samplers.get(key);
  if (s) return s;
  const d = gpu.device;
  switch (key) {
    case 'nearest': s = d.createSampler({ magFilter: 'nearest', minFilter: 'nearest' }); break;
    case 'linear': s = d.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' }); break;
    case 'linearURepeat': s = d.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'clamp-to-edge' }); break;
    case 'linearRepeat': s = d.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', addressModeW: 'repeat' }); break;
    case 'aniso': s = d.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: 16 }); break;
    case 'anisoClamp': s = d.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', maxAnisotropy: 8 }); break;
    case 'shadow': s = d.createSampler({ magFilter: 'linear', minFilter: 'linear', compare: 'less-equal' }); break;
    default: throw new Error('unknown sampler ' + key);
  }
  samplers.set(key, s);
  return s;
}

// ---- fullscreen passes -------------------------------------------------------------------------
const FULLSCREEN_VS = /* wgsl */`
struct FsOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex fn vs_full(@builtin(vertex_index) i: u32) -> FsOut {
  var o: FsOut;
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2f(p.x, 1.0 - p.y);
  return o;
}`;

// One-off or per-frame fullscreen fragment pass. `fragment` WGSL must define `fs_main(in: FsOut)`.
// targets: [{ format, blend? }], bindGroupLayouts inferred ('auto').
// (memoised on source, entry point and targets: identical passes, and every world rebuilt on a circuit switch, reuse
// the compiled pipeline)
async function fullscreenPipeline(label, fragment, targets, entry = 'fs_main') {
  ensureCache();
  const key = fragment + '\u0000' + entry + JSON.stringify(targets);
  let p = fsPipelines.get(key);
  if (!p) {
    const module = shader(label, FULLSCREEN_VS + '\n' + fragment);
    p = renderPipeline({
      label, layout: 'auto',
      vertex: { module, entryPoint: 'vs_full' },
      fragment: { module, entryPoint: entry, targets },
      primitive: { topology: 'triangle-list' },
    });
    fsPipelines.set(key, p); p.catch(() => fsPipelines.delete(key));
  }
  return p;
}

const asResource = (r) => r instanceof GPUBuffer ? { buffer: r } : r instanceof GPUTexture ? r.createView() : r;
function bindGroup(pipeline, index, entries, label) {
  return gpu.device.createBindGroup({
    label, layout: pipeline.getBindGroupLayout(index),
    entries: entries.map((resource, binding) => ({ binding, resource: asResource(resource) })),
  });
}

// Bindings of the given group that an entry point statically reaches (its call graph, comments stripped): with layout 'auto'
// a pipeline's bind group layout holds exactly these, so several entry points can share one module's declarations
// and each still stays within the per-stage limits.
function usedBindings(code, entry, group) {
  code = code.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g, '');
  const res = new Map();
  for (const m of code.matchAll(/@group\((\d+)\)\s*@binding\((\d+)\)\s*var(?:<[^>]*>)?\s+(\w+)/g)) {
    if (+m[1] === group) res.set(m[3], +m[2]);
  }
  const fns = new Map(), re = /\bfn\s+(\w+)\s*\(/g;
  let m;
  while ((m = re.exec(code))) {
    const i = code.indexOf('{', re.lastIndex);
    let depth = 0, j = i;
    for (; j < code.length; j++) { const c = code[j]; if (c === '{') depth++; else if (c === '}' && --depth === 0) break; }
    fns.set(m[1], code.slice(i, j + 1));
  }
  const seen = new Set(), used = new Set(), stack = [entry];
  while (stack.length) {
    const f = stack.pop();
    if (seen.has(f)) continue;
    seen.add(f);
    for (const w of (fns.get(f) || '').match(/\b\w+\b/g) || []) {
      if (res.has(w)) used.add(res.get(w));
      else if (fns.has(w) && !seen.has(w)) stack.push(w);
    }
  }
  return used;
}
// A bind group holding only the bindings `entry` uses; resources[i] is the resource at binding i.
function entryBindGroup(pipeline, code, entry, resources, label, group = 0) {
  const sets = pipeline._used || (pipeline._used = []);
  const used = sets[group] || (sets[group] = usedBindings(code, entry, group));
  return gpu.device.createBindGroup({
    label, layout: pipeline.getBindGroupLayout(group),
    entries: [...used].sort((a, b) => a - b).map((binding) => ({ binding, resource: asResource(resources[binding]) })),
  });
}

// Draws a fullscreen triangle with `pipeline` into the given colour views.
function drawFullscreen(encoder, pipeline, views, groups, label, clear = null) {
  const pass = encoder.beginRenderPass({
    label,
    colorAttachments: views.map((view) => ({ view, loadOp: clear ? 'clear' : 'load', storeOp: 'store', clearValue: clear || [0, 0, 0, 0] })),
  });
  pass.setPipeline(pipeline);
  groups.forEach((g, i) => pass.setBindGroup(i, g));
  pass.draw(3);
  pass.end();
}

const WGSL_DOWN_COLOR = /* wgsl */`
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var src: texture_2d<f32>;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f { return textureSampleLevel(src, samp, in.uv, 0.0); }`;

function downsampleMips(enc, tex, pipeline, layer = 0, label = 'mip') {
  const lin = sampler('linear');
  const view = (mip) => tex.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: mip, mipLevelCount: 1 });
  for (let m = 1; m < tex.mipLevelCount; m++) drawFullscreen(enc, pipeline, [view(m)], [bindGroup(pipeline, 0, [lin, view(m - 1)])], label);
}

function computePassPipeline(label, code, entryPoint) {
  return computePipeline({ label, layout: 'auto', compute: { module: shader(label, code), entryPoint } });
}
function dispatch2D(pass, pipeline, group, w, h, gx = 8, gy = 8) {
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  pass.dispatchWorkgroups(Math.ceil(w / gx), Math.ceil(h / gy));
}
function clearTextures(enc, label, textures) {
  for (const t of textures) {
    enc.beginRenderPass({ label, colorAttachments: [{ view: t.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }] }).end();
  }
}

// Reads back a 2D float texture (r32float / rgba32float / rgba16float) into a typed array.
async function readTexture(tex, bytesPerPixel, ArrayType = Float32Array) {
  const w = tex.width, h = tex.height;
  const bytesPerRow = Math.ceil((w * bytesPerPixel) / 256) * 256;
  const prevScope = gpu.scope;
  gpu.scope = null;
  let buf;
  try { buf = gpu.device.createBuffer({ size: bytesPerRow * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }); }
  finally { gpu.scope = prevScope; }
  const enc = gpu.device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow, rowsPerImage: h }, [w, h, 1]);
  gpu.device.queue.submit([enc.finish()]);
  await buf.mapAsync(GPUMapMode.READ);
  const src = new Uint8Array(buf.getMappedRange());
  const out = new ArrayType((w * h * bytesPerPixel) / ArrayType.BYTES_PER_ELEMENT);
  const dst = new Uint8Array(out.buffer);
  for (let y = 0; y < h; y++) dst.set(src.subarray(y * bytesPerRow, y * bytesPerRow + w * bytesPerPixel), y * w * bytesPerPixel);
  buf.unmap();
  buf.destroy();
  return out;
}

// ---- half floats (for rgba16float data textures) -------------------------------------------------
const f32buf = new Float32Array(1), u32buf = new Uint32Array(f32buf.buffer);
function toHalf(v) {
  f32buf[0] = v;
  const x = u32buf[0], sign = (x >> 16) & 0x8000, exp = ((x >> 23) & 0xff) - 112, mant = x & 0x7fffff;
  if (exp <= 0) { if (exp < -10) return sign; const m = (mant | 0x800000) >> (1 - exp); return sign | ((m + 0x1000) >> 13); }
  if (exp >= 31) return sign | (exp === 143 && mant ? 0x7e00 : 0x7c00);
  return sign | ((exp << 10) + ((mant + 0x1000) >> 13));
}
// IEEE half-float bits -> number (the inverse of toHalf).
function fromHalf(h) {
  const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}
function halfArray(src) {
  const out = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) out[i] = toHalf(src[i]);
  return out;
}
// Creates a 2D texture from CPU data. `data` must already be in the texture's byte layout.
function dataTexture(label, format, width, height, data, bytesPerPixel) {
  const tex = gpu.device.createTexture({ label, format, size: [width, height], usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  gpu.device.queue.writeTexture({ texture: tex }, data, { bytesPerRow: width * bytesPerPixel, rowsPerImage: height }, [width, height]);
  return tex;
}

// Upload a canvas or take ownership of a bitmap. Share linear mip generation
// between model textures and procedural material masks.
async function imageTexture(label, format, image, fallback) {
  const hasImage = !!(image && image.width > 0 && image.height > 0);
  const d = gpu.device, width = hasImage ? image.width : 1, height = hasImage ? image.height : 1;
  const mips = mipCount(width, height);
  const tex = texture(label, format, width, height, {
    mips, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  if (hasImage) {
    d.queue.copyExternalImageToTexture({ source: image }, { texture: tex, premultipliedAlpha: false }, [width, height]);
    image.close?.();
    if (mips > 1) {
      const pipeline = await fullscreenPipeline('image-mip', WGSL_DOWN_COLOR, [{ format }]);
      const enc = d.createCommandEncoder({ label });
      downsampleMips(enc, tex, pipeline, 0, label);
      d.queue.submit([enc.finish()]);
    }
  } else {
    d.queue.writeTexture({ texture: tex }, new Uint8Array(fallback), { bytesPerRow: 4 }, [1, 1]);
  }
  return tex.createView();
}

export { gpu, imageTexture, GpuUnsupportedError, MAX_TEXTURE_2D, initGPU, shader, renderPipeline, computePipeline, texture, mipCount, buffer, vertexBuffer, indexBuffer, uniformBuffer, storageBuffer, sampler, FULLSCREEN_VS, fullscreenPipeline, bindGroup, entryBindGroup, drawFullscreen, WGSL_DOWN_COLOR, downsampleMips, computePassPipeline, dispatch2D, clearTextures, readTexture, fromHalf, halfArray, dataTexture };
