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
  const wanted = ['float32-filterable', 'timestamp-query', 'depth-clip-control', 'rg11b10ufloat-renderable', 'indirect-first-instance'];
  // Software adapters may emulate compressed sampling in the fragment shader.
  if (!adapter.info?.isFallbackAdapter && !adapter.isFallbackAdapter) wanted.push('texture-compression-bc');
  const requiredFeatures = wanted.filter((f) => adapter.features.has(f));
  const L = adapter.limits;
  const requiredLimits = {
    maxTextureDimension2D: Math.min(L.maxTextureDimension2D, MAX_TEXTURE_2D),
    maxColorAttachmentBytesPerSample: Math.min(L.maxColorAttachmentBytesPerSample, 64),
    maxStorageBufferBindingSize: Math.min(L.maxStorageBufferBindingSize, 1 << 30),
    maxBufferSize: Math.min(L.maxBufferSize, 1 << 30),
    maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize,
    // the reflection rays read 17 textures (ssr.js builds a reduced shader where only the base 16 are allowed)
    maxSampledTexturesPerShaderStage: Math.min(L.maxSampledTexturesPerShaderStage, 24),
  };
  // (a browser may run on the integrated graphics of a machine with a better card, and says so nowhere: the FPS counter does)
  gpu.card = [adapter.info?.vendor, adapter.info?.architecture].filter(Boolean).join(' ');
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
// Every buffer and texture is counted (gpu.mem: live objects). While gpu.scope is an array, new buffers and textures
// are also pushed into it, so a world can release everything it created in one go.
gpu.mem = { buffers: 0, textures: 0 };
gpu.scope = null;
// Runs fn with no allocation scope: what it creates outlives the world being built.
function unscoped(fn) {
  const prev = gpu.scope;
  gpu.scope = null;
  try { return fn(); } finally { gpu.scope = prev; }
}
function trackAllocations(device) {
  const mem = gpu.mem;
  const wrap = (obj, kind) => {
    mem[kind]++;
    if (gpu.scope) gpu.scope.push(obj);
    const destroy = obj.destroy.bind(obj);
    let live = true;
    obj.destroy = () => { if (live) { live = false; mem[kind]--; } destroy(); };
    return obj;
  };
  const cb = device.createBuffer.bind(device), ct = device.createTexture.bind(device);
  device.createBuffer = (desc) => wrap(cb(desc), 'buffers');
  device.createTexture = (desc) => wrap(ct(desc), 'textures');
}

// ---- shaders -----------------------------------------------------------------------------------
const moduleCache = new Map();
const samplers = new Map();
const pipelines = new Map();
const identifiers = new WeakMap();
let nextId = 1;
let _cacheDev = null;
function ensureCache() {
  if (_cacheDev !== gpu.device) {
    moduleCache.clear(); samplers.clear(); pipelines.clear();
    _cacheDev = gpu.device;
  }
}
// Resolve our shared WGSL once per module. Every entry point is attributed.
// Keep attributed helpers too (e.g. @diagnostic). Ordinary helpers that no
// entry can call need never cross into the driver. The same walk tells us
// which resources WebGPU puts in each automatic layout.
const moduleBindings = new WeakMap(), pipelineBindings = new WeakMap();
function link(source) {
  const code = source.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g, ' ');
  const slots = new Map(), fns = new Map(), entries = new Map();
  for (const m of code.matchAll(/@group\((\d+)\)\s*@binding\((\d+)\)\s*var(?:<[^>]*>)?\s+(\w+)/g)) {
    slots.set(m[3], [+m[1], +m[2]]);
  }
  for (const m of code.matchAll(/\bfn\s+(\w+)\s*\(/g)) {
    const start = m.index, body = code.indexOf('{', start);
    let prev = start - 1, depth = 1, end = body + 1;
    while (prev >= 0 && /\s/.test(code[prev])) prev--;
    for (; end < code.length && depth; end++) {
      if (code[end] === '{') depth++;
      if (code[end] === '}') depth--;
    }
    fns.set(m[1], { start, body, end, attributed: prev >= 0 && !';}'.includes(code[prev]) });
  }
  function visit(f) {
    if (f.used) return f.used;
    const used = f.used = new Set();
    // Only calls can introduce a helper's bindings. A local or a struct
    // field can legally have the same name as another entry point.
    const tokens = code.slice(f.body, f.end).match(/(?:\.\s*)?\b[a-zA-Z_]\w*(?:\s*\()?/g);
    for (const token of tokens || []) {
      if (token.endsWith('(')) {
        const called = fns.get(token.slice(0, -1).trimEnd());
        if (called) for (const pair of visit(called)) used.add(pair);
      } else if (slots.has(token)) used.add(slots.get(token));
    }
    return used;
  }
  for (const [name, f] of fns) if (f.attributed) entries.set(name, visit(f));
  let from = 0, live = '';
  for (const f of fns.values()) if (!f.used) {
    live += code.slice(from, f.start) + '\n';
    from = f.end;
  }
  return { code: live + code.slice(from), entries };
}

function reflect(pipeline, desc) {
  const groups = [];
  for (const stage of [desc.compute, desc.vertex, desc.fragment]) if (stage) {
    for (const [g, b] of moduleBindings.get(stage.module)?.get(stage.entryPoint) || []) (groups[g] ??= new Set()).add(b);
  }
  pipelineBindings.set(pipeline, groups.map(set => [...set].sort((a, b) => a - b)));
}

function shader(label, source) {
  ensureCache();
  const hit = moduleCache.get(source);
  if (hit) return hit;
  const { code, entries } = link(source);
  const module = gpu.device.createShaderModule({ label, code });
  moduleCache.set(source, module);
  moduleBindings.set(module, entries);
  module.getCompilationInfo().then((info) => {
    let lines;
    for (const m of info.messages) {
      if (m.type !== 'error') continue;
      lines ??= code.split('\n');
      const ctx = [];
      for (let i = Math.max(0, m.lineNum - 3); i < Math.min(lines.length, m.lineNum + 2); i++) ctx.push(`${i + 1 === m.lineNum ? '>' : ' '}${String(i + 1).padStart(4)} ${lines[i]}`);
      report('wgsl', `${label}:${m.lineNum}:${m.linePos} ${m.message}\n${ctx.join('\n')}`);
    }
  });
  return module;
}

// Cache immutable layouts and pipelines across circuit changes. Keep bind
// groups local to their world. WebGPU handles look identical in JSON, so
// identify modules and layouts by object identity inside the descriptor.
function handleId(handle) {
  if (!identifiers.has(handle)) identifiers.set(handle, nextId++);
  return identifiers.get(handle);
}
function descriptorKey(k, v) {
  if (k === 'bindGroupLayouts') return v.map(handleId);
  if ((k === 'module' || k === 'layout') && v && typeof v === 'object') return handleId(v);
  return v;
}
function cachedPipeline(method, desc) {
  ensureCache();
  // Distinct pass labels can share a pipeline, e.g. the mip chains for images and sky.
  const key = method + JSON.stringify({ ...desc, label: undefined }, descriptorKey);
  if (pipelines.has(key)) return pipelines.get(key);
  const result = gpu.device[method](desc);
  pipelines.set(key, result);
  result.then?.(pipeline => reflect(pipeline, desc), (e) => {
    if (pipelines.get(key) === result) pipelines.delete(key);
    report('pipeline', `${desc.label}: ${e.message}`);
  });
  return result;
}
const bindLayout = desc => cachedPipeline('createBindGroupLayout', desc);
const pipelineLayout = (...bindGroupLayouts) => cachedPipeline('createPipelineLayout', { bindGroupLayouts });
const renderPipeline = desc => cachedPipeline('createRenderPipelineAsync', desc);
const computePipeline = desc => cachedPipeline('createComputePipelineAsync', desc);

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

// A writer can populate a large allocation in place, avoiding a second contiguous copy.
function buffer(label, data, usage, write) {
  const size = typeof data === 'number' ? data : data.byteLength;
  const mappedAtCreation = !!write || typeof data !== 'number';
  const buf = gpu.device.createBuffer({ label, size: Math.max(16, Math.ceil(size / 4) * 4), usage, mappedAtCreation });
  if (mappedAtCreation) {
    try {
      const dest = buf.getMappedRange();
      if (write) write(dest);
      else new Uint8Array(dest).set(data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      buf.unmap();
    } catch (error) {
      buf.destroy();
      throw error;
    }
  }
  return buf;
}
const vertexBuffer = (label, data) => buffer(label, data, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
const indexBuffer = (label, data) => buffer(label, data, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST);
const uniformBuffer = (label, size) => buffer(label, size, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
const storageBuffer = (label, data, write) => buffer(label, data, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, write);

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
fn fullscreenVertex(i: u32) -> FsOut {
  var o: FsOut;
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2f(p.x, 1.0 - p.y);
  return o;
}
@vertex fn vs_full(@builtin(vertex_index) i: u32) -> FsOut { return fullscreenVertex(i); }`;

function fullscreenPipeline(label, fragment, targets, entryPoint = 'fs_main', vertex = 'vs_full') {
  const module = shader(label, FULLSCREEN_VS + '\n' + fragment);
  return renderPipeline({
    label, layout: 'auto', vertex: { module, entryPoint: vertex }, fragment: { module, entryPoint, targets },
  });
}

const asResource = (r) => r instanceof GPUBuffer ? { buffer: r } : r instanceof GPUTexture ? r.createView() : r;
// Resources are indexed by binding. Use null for an unused slot in an
// explicit layout. Automatic layouts take only the slots reached by the pass.
function layoutGroup(layout, resources, label, used) {
  const entries = [];
  const add = binding => {
    const r = resources[binding];
    if (r == null) throw new Error(`${label || 'GPU bind group'} needs binding ${binding}`);
    entries.push({ binding, resource: asResource(r) });
  };
  if (used) used.forEach(add);
  else resources.forEach((r, i) => { if (r !== null) add(i); });
  return gpu.device.createBindGroup({ label, layout, entries });
}
function bindGroup(pipeline, index, resources, label) {
  return layoutGroup(pipeline.getBindGroupLayout(index), resources, label);
}
function entryBindGroup(pipeline, resources, label, group = 0) {
  return layoutGroup(pipeline.getBindGroupLayout(group), resources, label, pipelineBindings.get(pipeline)[group] || []);
}

// Draws a fullscreen triangle with `pipeline` into the given colour views.
function drawFullscreen(encoder, pipeline, views, groups, label, clear = null, firstInstance = 0) {
  const pass = encoder.beginRenderPass({
    label,
    colorAttachments: views.map((view) => ({ view, loadOp: clear ? 'clear' : 'load', storeOp: 'store', clearValue: clear || [0, 0, 0, 0] })),
  });
  pass.setPipeline(pipeline);
  for (let i = 0; i < groups.length; i++) pass.setBindGroup(i, groups[i]);
  pass.draw(3, 1, 0, firstInstance);
  pass.end();
}

const WGSL_DOWN_COLOR = /* wgsl */`
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var src: texture_2d<f32>;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let size = textureDimensions(src);
  let odd = size & vec2u(1u);
  if (all(odd == vec2u(0u))) { return textureSampleLevel(src, samp, in.uv, 0.0); }
  // With 2n+1 texels, output i spans [2i+i/n, 2i+2+(i+1)/n].
  // Weight the third texel separately so a small lamp cannot vanish.
  let p = floor(in.pos.xy);
  let extra = vec2f(odd) / max(floor(vec2f(size) * 0.5), vec2f(1.0));
  let t = p * extra;
  let w = (t + extra) / (2.0 + extra);
  let centre = 2.0 * p + 0.5;
  let a = (centre + 1.0 / (2.0 - t)) / vec2f(size);
  let b = (centre + 2.0) / vec2f(size);
  var c = textureSampleLevel(src, samp, a, 0.0) * ((1.0 - w.x) * (1.0 - w.y));
  if (odd.x != 0u) { c += textureSampleLevel(src, samp, vec2f(b.x, a.y), 0.0) * (w.x * (1.0 - w.y)); }
  if (odd.y != 0u) { c += textureSampleLevel(src, samp, vec2f(a.x, b.y), 0.0) * ((1.0 - w.x) * w.y); }
  if (all(odd != vec2u(0u))) { c += textureSampleLevel(src, samp, b, 0.0) * (w.x * w.y); }
  return c;
}`;

function layerView(tex, layer = 0, mip = 0) {
  return tex.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: mip, mipLevelCount: 1 });
}

function downsampleMips(enc, tex, pipeline, layer = 0, label = 'mip') {
  const lin = sampler('linear');
  const view = (mip) => layerView(tex, layer, mip);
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
    enc.beginRenderPass({ label, colorAttachments: [{ view: t.createView({ baseMipLevel: 0, mipLevelCount: 1 }), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }] }).end();
  }
}

// Reads back a 2D float texture (r32float / rgba32float / rgba16float) into a typed array.
// (of mip level `mip`)
async function readTexture(tex, bytesPerPixel, ArrayType = Float32Array, mip = 0) {
  const w = Math.max(1, tex.width >> mip), h = Math.max(1, tex.height >> mip);
  const bytesPerRow = Math.ceil((w * bytesPerPixel) / 256) * 256;
  const buf = gpu.device.createBuffer({ size: bytesPerRow * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = gpu.device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: tex, mipLevel: mip }, { buffer: buf, bytesPerRow, rowsPerImage: h }, [w, h, 1]);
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
    mips, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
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
  return tex;
}

export { gpu, unscoped, imageTexture, layerView, GpuUnsupportedError, MAX_TEXTURE_2D, initGPU, shader, bindLayout, pipelineLayout, renderPipeline, computePipeline, texture, mipCount, buffer, vertexBuffer, indexBuffer, uniformBuffer, storageBuffer, sampler, FULLSCREEN_VS, fullscreenPipeline, layoutGroup, bindGroup, entryBindGroup, drawFullscreen, WGSL_DOWN_COLOR, downsampleMips, computePassPipeline, dispatch2D, clearTextures, readTexture, toHalf, fromHalf, halfArray, dataTexture };
