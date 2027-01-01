import test from 'node:test';
import assert from 'node:assert/strict';
import { installDevHooks } from '../src/devhooks.js';
import { gpu, fromHalf, bindLayout, pipelineLayout, computePipeline, renderPipeline, shader, entryBindGroup } from '../src/gpu/device.js';
import { albedoArray, paintAlbedo } from '../src/gpu/albedo.js';
import { Terrain, gridIndices } from '../src/world/terrain/terrain.js';
import { TERRAIN } from '../src/world/terrain/terraingen.js';
import { ARVENNE } from '../src/world/circuits/arvenne.js';
import { flashRadiance } from '../src/render/lightning.js';
import { Clouds } from '../src/render/clouds.js';
import { FarField } from '../src/render/farfield.js';
import { Atmosphere, PROBE_MIPS, PROBE_SIZE } from '../src/render/atmosphere.js';
import { DDGI } from '../src/render/ddgi.js';
import { Volumetrics } from '../src/render/volumetrics.js';
import { GI } from '../src/render/gi.js';
import { SSR } from '../src/render/ssr.js';
import { Lights } from '../src/render/lights.js';
import { integrateGGX } from '../src/render/reflectance.js';
import { WheelTracks } from '../src/render/tracks.js';
import { Rain } from '../src/render/rain.js';
import { Windscreen, LensWater } from '../src/render/windscreen.js';
import { Particles } from '../src/render/particles.js';
import { m4, wrapAngle } from '../src/core/math.js';
import { CarCamera } from '../src/game/camera.js';
import { Renderer } from '../src/render/renderer.js';
import { applyTier, configureScale, sceneScale } from '../src/render/quality.js';
import { PausedFrames } from '../src/render/paused.js';
import { SETTINGS_SCHEMA } from '../src/ui/settings.js';
import { Post } from '../src/render/post.js';
import { CASCADES, Shadows } from '../src/render/shadows.js';
import { VIEW_FLOATS, V, lightTableView, shadowPipelines } from '../src/render/common.js';
import { createLighting } from '../src/render/lighting.js';
import { Mirrors } from '../src/render/mirrors.js';
import { CAR_WGSL } from '../src/render/cars.js';
import { CAR_FERRARI_SF26 } from '../src/world/cars/ferrari_sf26.js';
import { CAR_FERRARI_499P } from '../src/world/cars/ferrari_499p.js';
import { buildRB17Car } from '../src/world/cars/rb17.js';
import { finish } from '../src/core/pieces.js';

test('every car material reads only fields passed from the vertex shader', () => {
  // The mock GPU accepts any shader. Even a material absent from the current
  // mesh (e.g. the placeholder's rims) must compile for every car at startup.
  const rb17 = buildRB17Car({ sections: ['wheels'] });
  for (const model of [CAR_FERRARI_SF26, CAR_FERRARI_499P, rb17]) {
    const code = CAR_WGSL(model, model.haloPart).replace(/\/\/[^\n]*/g, '');
    const output = code.match(/struct VOut\s*\{([^}]+)\}/)[1];
    const fields = new Set(Array.from(output.matchAll(/(\w+)\s*:/g), m => m[1]));
    const fragment = code.match(/fn fs_gbuffer\(in: VOut\b[\s\S]*?\n\}/)[0];
    const reads = new Set(Array.from(fragment.matchAll(/\bin\.(\w+)/g), m => m[1]));
    assert.ok(reads.size > 0);
    for (const name of reads) assert.ok(fields.has(name), `${model.id}: VOut has no field ${name}`);
  }
});

function installMockGpu(t) {
  const prev = {
    device: gpu.device,
    GPUTextureUsage: globalThis.GPUTextureUsage,
    GPUBufferUsage: globalThis.GPUBufferUsage,
    GPUBuffer: globalThis.GPUBuffer,
    GPUTexture: globalThis.GPUTexture,
    GPUMapMode: globalThis.GPUMapMode,
    format: gpu.format,
    features: gpu.features,
  };
  globalThis.GPUTextureUsage = { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
  globalThis.GPUBufferUsage = { COPY_SRC: 1, COPY_DST: 2, INDEX: 4, VERTEX: 8, UNIFORM: 16, STORAGE: 32, MAP_READ: 64, QUERY_RESOLVE: 128, INDIRECT: 256 };
  globalThis.GPUMapMode = { READ: 1 };
  gpu.format = 'bgra8unorm';
  gpu.features = new Set();
  class MockBuffer {
    constructor(desc) { this.label = desc.label; this.size = desc.size; this.destroyed = false; }
    getMappedRange() { return new ArrayBuffer(this.size); }
    unmap() {}
    destroy() { this.destroyed = true; }
  }
  class MockTexture {
    constructor(desc) { Object.assign(this, desc); this.width = desc.size[0]; this.height = desc.size[1]; this.destroyed = false; }
    createView(opts) { return { texture: this, opts }; }
    destroy() { this.destroyed = true; }
  }
  globalThis.GPUBuffer = MockBuffer;
  globalThis.GPUTexture = MockTexture;

  const createdTextures = [];
  const createdBuffers = [];
  const pipeline = { getBindGroupLayout: () => ({}) };
  gpu.device = {
    limits: { maxSampledTexturesPerShaderStage: 24 },
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createRenderPipelineAsync: async desc => ({ ...pipeline, ...desc }),
    createComputePipelineAsync: async desc => ({ ...pipeline, ...desc }),
    createSampler: () => ({}),
    createBindGroup: (desc) => desc,
    createBuffer: (desc) => { const b = new MockBuffer(desc); createdBuffers.push(b); return b; },
    createTexture: (desc) => { const tex = new MockTexture(desc); createdTextures.push(tex); return tex; },
    queue: { writeBuffer() {}, writeTexture() {} },
  };
  t.after(() => {
    gpu.device = prev.device;
    globalThis.GPUTextureUsage = prev.GPUTextureUsage;
    globalThis.GPUBufferUsage = prev.GPUBufferUsage;
    globalThis.GPUBuffer = prev.GPUBuffer;
    globalThis.GPUTexture = prev.GPUTexture;
    globalThis.GPUMapMode = prev.GPUMapMode;
    gpu.format = prev.format;
    gpu.features = prev.features;
  });
  return { createdTextures, createdBuffers };
}

test('new worlds reuse immutable pipelines only for matching modules, layouts and devices', async t => {
  installMockGpu(t);
  const device = gpu.device;
  device.createBindGroupLayout = () => ({});
  device.createPipelineLayout = () => ({});
  function build(code = 'first', visibility = 4, label = 'terrain') {
    const layout = bindLayout({ entries: [{ binding: 0, visibility, buffer: {} }] });
    return computePipeline({ label, layout: pipelineLayout(layout),
      compute: { module: shader('terrain', code), entryPoint: 'main' } });
  }
  const a = build(), b = build();
  assert.equal(await b, await a);
  assert.equal(await build('first', 4, 'another pass'), await a);
  assert.notEqual(await build('other'), await a);
  assert.notEqual(await build('first', 6), await a);
  gpu.device = { ...device };
  assert.notEqual(await build(), await a);
});

test('shader linking reflects sparse resources across both stages and drops unreachable helpers', async t => {
  installMockGpu(t);
  let compiled;
  gpu.device.createShaderModule = ({ code }) => {
    compiled = code;
    return { getCompilationInfo: async () => ({ messages: [] }) };
  };
  const module = shader('nested', `
    @group(0) @binding(0) var<uniform> size: f32;
    @group(0) @binding(3) var<uniform> light: f32;
    @group(1) @binding(1) var<uniform> scale: f32;
    @group(1) @binding(2) var<uniform> speed: f32;
    struct Node { speed: f32 }
    fn unused() -> f32 { return speed; }
    fn resize(v: f32) -> f32 { return scale * v; }
    @vertex fn vs() -> @builtin(position) vec4f { return vec4f(resize(size)); }
    @fragment fn fs() -> @location(0) vec4f { return vec4f(lit()); }
    fn lit() -> f32 {
      // These must not count. } unused() speed
      let unused = Node(light);
      let step = unused . speed;
      if (step > 0.) { return resize (step); }
      return 0.;
    }
    @compute @workgroup_size(1) fn step() { let delta = speed; }`);
  assert.doesNotMatch(compiled, /fn unused/);
  assert.match(compiled, /fn lit/);
  const draw = await renderPipeline({ layout: 'auto', vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs' } });
  const step = await computePipeline({ layout: 'auto', compute: { module, entryPoint: 'step' } });
  const entries = (pipe, group) => entryBindGroup(pipe, ['a', 'b', 'c', 'd'], 'test', group).entries;
  assert.deepEqual(entries(draw, 0), [{ binding: 0, resource: 'a' }, { binding: 3, resource: 'd' }]);
  assert.deepEqual(entries(draw, 1), [{ binding: 1, resource: 'b' }]);
  assert.throws(() => entryBindGroup(draw, ['a'], 'missing'), /missing needs binding 3/);
  assert.deepEqual(entries(step, 1), [{ binding: 2, resource: 'c' }]);
});

test('probe staging packs one band per updated row and wraps each cascade independently', async t => {
  installMockGpu(t);
  const p = new DDGI();
  await p.init();
  for (const [tier, counts] of [['ultra', [8, 4, 2]], ['medium', [4, 2]], ['low', [2]]]) {
    assert.equal(p.setTier(tier), true);
    if (tier === 'ultra') assert.equal(p.setTier('high'), false);
    p.group = {};
    const bands = counts.reduce((a, b) => a + b), col = 32 * 8;
    const { dep, irr, stDep, stIrr, stMeta, meta } = p.tex;
    assert.equal(dep.format, 'rg16float');
    assert.equal(stDep.size, bands * col * 12 * 12 * 4);
    assert.equal(stIrr.height, bands * 8);
    assert.equal(stMeta.size, bands * col * 32);
    for (let i = 0; i <= 16; i++) {
      let c = 0, band = 0;
      const row = () => i * counts[c] % 32;
      const enc = {
        beginComputePass: () => ({
          setPipeline() {}, setBindGroup() {}, end() {},
          dispatchWorkgroups: (x, y) => assert.deepEqual([x, y], [col, bands]),
        }),
        copyTextureToTexture(src, dst, size) {
          assert.equal(src.texture, stIrr);
          assert.equal(dst.texture, irr);
          assert.deepEqual(src.origin, [0, band * 8]);
          assert.deepEqual(dst.origin, [0, row() * 8, c]);
          assert.deepEqual(size, [col * 8, counts[c] * 8, 1]);
        },
        copyBufferToTexture(src, dst, size) {
          assert.equal(src.buffer, stDep);
          assert.equal(src.bytesPerRow, col * 12 * 4);
          assert.equal(src.bytesPerRow % 256, 0);
          assert.equal(src.offset, band * 12 * src.bytesPerRow);
          assert.equal(dst.texture, dep);
          assert.deepEqual(dst.origin, [0, row() * 12, c]);
          assert.deepEqual(size, [col * 12, counts[c] * 12, 1]);
        },
        copyBufferToBuffer(src, from, dst, to, size) {
          assert.equal(src, stMeta);
          assert.equal(dst, meta);
          assert.equal(from, band * col * 32);
          assert.equal(to, (c * 32 + row()) * col * 32);
          assert.equal(size, counts[c] * col * 32);
          band += counts[c++];
        },
      };
      p.update(enc, [-7, 1, i], i ? [0, 0, 1] : [0, 1, 0]);
      if (i === 1) assert.equal(p.data[5], (1 << counts.length) - 1);
      assert.equal(band, bands);
    }
  }
  const old = Object.values(p.tex);
  p.setTier(null);
  assert.equal(p.ready, false);
  assert.ok(old.every(t => t.destroyed));
});

test('compressed procedural layers use padded block rows through the smallest mip', t => {
  const { createdBuffers, createdTextures } = installMockGpu(t);
  const make = () => albedoArray('array', 512, 1024, 12, 11);
  const plain = make(), direct = paintAlbedo(plain);
  assert.equal(plain.format, 'rgba8unorm-srgb');
  assert.equal(direct.layer(2), 2);
  direct.store(null, 2); direct.destroy();
  assert.equal(direct.image, plain);
  assert.ok(!plain.destroyed);
  gpu.features.add('texture-compression-bc');
  const out = make(), paint = paintAlbedo(out, { getBindGroupLayout: () => ({}) });
  assert.equal(out.format, 'bc3-rgba-unorm-srgb');
  assert.equal(paint.layer(11), 0);
  assert.equal(createdTextures.length, 3);
  let copies = 0;
  paint.store({
    beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
    copyBufferToTexture({ buffer, bytesPerRow }, { texture, mipLevel, origin }, [w, h]) {
      assert.equal(texture, out);
      assert.deepEqual(origin, [0, 0, 11]);
      assert.equal(mipLevel, copies++);
      assert.equal(w, Math.max(4, 512 >> mipLevel));
      assert.equal(h, Math.max(4, 1024 >> mipLevel));
      assert.equal(bytesPerRow % 256, 0);
      assert.ok(bytesPerRow >= w * 4 && bytesPerRow * h / 4 <= buffer.size);
    },
  }, 11);
  assert.equal(copies, 11);
  paint.destroy();
  assert.ok(!out.destroyed && paint.image.destroyed && createdBuffers[0].destroyed);
});

test('clearing the particle system releases the survey, active car wakes and queued emissions', () => {
  const fx = new Particles();
  fx.air._track = fx.track = {};
  fx.ne = fx.spawn = fx.air.carCount = fx.air.moving = 3;
  fx.clear();
  assert.equal(fx.track, null); assert.equal(fx.air._track, null);
  assert.deepEqual([fx.ne, fx.spawn, fx.air.carCount, fx.air.moving], [0, 0, 0, 0]);
});

test('water follows drawn contact, scrolls without copy, freezes when paused and forgets off-camera tracks', t => {
  installMockGpu(t);
  const track = new WheelTracks(), draws = [];
  track.pipeSim = { getBindGroupLayout() { return {}; } };
  const enc = { beginRenderPass({ label, colorAttachments }) {
    const pass = { label, view: colorAttachments[0].view, setPipeline() {}, setBindGroup() {}, setVertexBuffer() {}, draw() {}, end() {},
      setScissorRect(...v) { this.clip = v; } };
    if (label === 'wheel-water') draws.push(pass);
    return pass;
  } };
  const step = (x = 0, dt = 1/60, wet = 1) => { track.update([x, 0, 0], dt, wet, wet); track.encode(enc); };
  const wheel = { cx: 0, cz: 0, load: 2400, surface: 1 };
  track.wheel(0, wheel, 0.33, 1, 0.15);
  step();
  assert.equal(track.waterViews.length, 1);
  wheel.cx = 1;
  track.wheel(0, wheel, 0.33, 1, 0.15);
  step();
  assert.ok(Math.abs(track.wdata[2] - 1.15) < 1e-5);
  assert.equal(draws.length, 1);
  assert.equal(draws[0].view, track.waterViews[track.current]);
  const [x, z, w, h] = draws[0].clip;
  assert.ok(w < 24 && h < 10 && w >= 17 && h >= 8);
  assert.equal(track.info[3], 2);
  step(0, 0);
  assert.equal(draws.length, 1);
  step(3);
  assert.notEqual(draws[0].view, draws[1].view);
  assert.deepEqual(draws[1].clip, [x - 33, z - 1, w + 2, h + 2]);
  step(200);
  assert.equal(track.info[3], 0);
  step();
  assert.equal(draws.length, 2);
  const allocated = track.water;
  step(0, 1/60, 0);
  assert.ok(allocated.every(t => t.destroyed));
  assert.equal(track.waterViews.length, 1);
});

test('Hi-Z borrows G-buffer depth when a texture slot is available and keeps the folded odd edges', async t => {
  installMockGpu(t);
  const a = {}, depth = {};
  for (const limit of [16, 20, 21, 24]) {
    gpu.device.limits.maxSampledTexturesPerShaderStage = limit;
    const r = new SSR();
    await r.init();
    r.resize(1921, 1081, a, depth, a, a, a, a, a, a);
    const direct = limit >= 21;
    assert.deepEqual([r.hiz.width,r.hiz.height], direct ? [960,540] : [1921,1081]);
    const [first, ...tail] = r.depthPasses;
    assert.equal(first.group.entries.length, direct ? 2 : 3);
    assert.equal(first.group.entries[0].resource, depth);
    assert.equal(first.group.entries[1].resource.opts.baseMipLevel, direct ? 0 : 1);
    assert.equal(r.gTrace[0].entries.some(e => e.binding === 16 && e.resource === depth), direct);
    for (const [m, p] of tail.entries()) {
      assert.deepEqual(p.group.entries.map(e => e.resource.opts.baseMipLevel), [m + !direct,m + !direct + 1]);
    }
    r.resize(1920, 1080, a, depth, a, a, a, a, a, a);
    assert.equal(r.depthPasses.length, direct ? 6 : 8);
    const [tile, next] = r.depthPasses;
    assert.equal(tile.pipe, direct ? r.pTiled : r.pCopy);
    assert.deepEqual([tile.w, tile.h], [960, 540]);
    if (direct) assert.deepEqual(tile.group.entries.slice(2).map(e => e.resource.opts.baseMipLevel), [0, 1, 2]);
    assert.equal(next.group.entries[0].resource.opts.baseMipLevel, direct ? 2 : 1);
  }
});

test('reflection misses share a bounded indirect queue without carrying work across frames or tier changes', async t => {
  installMockGpu(t);
  const d = gpu.device, empty = {};
  Object.assign(d.limits, { maxStorageBuffersPerShaderStage: 8, maxStorageBufferBindingSize: 128 << 20, maxComputeWorkgroupsPerDimension: 65535 });
  const ssr = new SSR();
  await ssr.init();
  const velocity = {};
  const resize = (w, h) => ssr.resize(w, h, empty, empty, empty, empty, empty, empty, velocity, empty);
  const calls = [];
  let label = '';
  const pass = {
    setPipeline(p) { label = p.label; }, setBindGroup() {}, end() {},
    dispatchWorkgroups(...args) { if (label.startsWith('ssr-')) calls.push([label, ...args]); },
    dispatchWorkgroupsIndirect(b, offset) { assert.equal(b, label === 'ssr-world' ? ssr.rayQueue : ssr.coatTiles); calls.push([label, offset]); },
  };
  const enc = {
    clearBuffer(b, offset, bytes) {
      assert.ok(b === ssr.rayQueue || b === ssr.coatTiles);
      calls.push([b === ssr.rayQueue ? 'reset' : 'tile-reset', offset, bytes]);
    },
    beginComputePass() { return pass; },
  };
  resize(1921, 1081);
  ssr.gWorld = {};
  for (const i of [0, 1]) {
    calls.length = 0;
    ssr.run(enc, i, !i);
    const get = (g, n) => g.entries.find(e => e.binding === n).resource;
    assert.equal(get(ssr.gSettle[i], 2).texture, ssr.views[1 - i].texture);
    assert.equal(get(ssr.gSettle[i], 6).texture, ssr.views[i].texture);
    assert.equal(get(ssr.gBlur7[i], 5).texture, ssr.views[i].texture);
    assert.equal(get(ssr.gBlur7[i], 5).opts.baseMipLevel, 1);
    assert.deepEqual(calls.slice(-6, -3), [['ssr-blur', 121, 68], ['ssr-blur-3', 0], ['ssr-blur-7', 0]]);
    for (const [g, slot] of [[ssr.gBlur, 7], [ssr.gBlur3, 6], [ssr.gBlur7, 6]]) assert.equal(get(g[i], slot).buffer, ssr.coatTiles);
    assert.equal(ssr.coatTiles.size, 16 + 4 * 241 * 136);
    assert.deepEqual(calls.slice(-3), [['tile-reset', 0, 16], ['lacquer', 0], ['lacquer-settle', 0]]);
    assert.equal(get(ssr.gSettle[i], 7).buffer, ssr.coatTiles);
    assert.equal(get(ssr.gTemporal[i], 7), velocity);
    assert.equal(get(ssr.gLacquer, 15).buffer, ssr.coatTiles);
    assert.equal(ssr.rayQueue.size, 32 + 961 * 541 * 24);
    assert.deepEqual(calls.slice(0, 5), [
      ['reset', 0, 32], ['tile-reset', 0, 16], ['ssr-screen', 121, 68], ['ssr-dispatch', 1], ['ssr-world', 0],
    ]);
    for (const [g, binding] of [[ssr.gScreen[i], 12], [ssr.gRays[i], 13], [ssr.gArgs, 12]]) {
      assert.equal(g.entries.find(e => e.binding === binding).resource.buffer, ssr.rayQueue);
    }
  }
  const q = ssr.rayQueue;
  ssr.world = false;
  ssr.setQuality(true, 2);
  calls.length = 0;
  ssr.run(enc, 0, false);
  assert.ok(q.destroyed);
  assert.equal(ssr.rayQueue, null);
  assert.deepEqual(calls[1], ['ssr-trace', 121, 68]);
  ssr.world = true;
  ssr.shareRough = 0.25;
  ssr.setQuality(true, 1);
  calls.length = 0;
  ssr.run(enc, 1, false);
  assert.deepEqual(calls[2], ['ssr-screen', 121, 68]);
  const full = ssr.rayQueue, tiles = ssr.coatTiles;
  assert.equal(full.size, 32 + 1921 * 1081 * 24);
  resize(2560, 1440);
  assert.ok(full.destroyed && tiles.destroyed);
  ssr.run(enc, 1, false);
  const qhd = ssr.rayQueue;
  assert.equal(qhd.size, 32 + 2560 * 816 * 24);
  resize(3840, 2160);
  assert.ok(qhd.destroyed);
  calls.length = 0;
  ssr.run(enc, 1, false);
  assert.deepEqual(calls.slice(2, 14), [34, 34, 34, 33].flatMap(n =>
    [['ssr-screen', 240, n], ['ssr-dispatch', 1], ['ssr-world', 0]]));
  for (const [w, h] of [[2561, 1441], [3839, 2159], [4096, 3072], [8191, 4095], [16384, 8193]]) {
    for (const share of [0, 0.25]) {
      ssr.shareRough = share;
      resize(w, h);
      calls.length = 0;
      ssr.run(enc, 0, false);
      const tile = share ? 16 : 8, step = ssr._uboData[19];
      assert.ok(ssr.rayQueue.size <= (48 << 20));
      assert.equal(step % 16, 0);
      assert.equal(ssr.rayQueue.size, 32 + step * w * 24);
      const batches = calls.filter(([name]) => name === 'ssr-screen');
      assert.equal(batches.length, Math.ceil(h / step));
      for (const [i, [, x, y]] of batches.entries()) {
        assert.equal(x, Math.ceil(w / tile));
        assert.equal(y, Math.ceil(Math.min(h - i * step, step) / tile));
      }
    }
  }
});

test('reflection car boxes pack each body\'s world bounds, capped at the traced slots, with the overflow count kept', async (t) => {
  installMockGpu(t);
  const ssr = new SSR();
  await ssr.init();
  ssr.out = {}; ssr.cleared = true;
  const count = 23, stride = 48, body = new Float32Array(count * stride);
  for (let i = 0; i < count; i++) {
    const p = i * stride;
    body.set([0.8, 0.6, 0, 7 * i, -0.6, 0.8, 0, 1 + i, 0, 0, 1, -200 + i], p);
    body[p + 25] = 2.5 + i / 16;
  }
  ssr.cars = { count, visible: count, body, modelIndex: new Uint8Array(count) };
  ssr._modelBounds = [new Float32Array([-1, -0.5, -2, 1, 0.5, 2])];
  let words;
  gpu.device.queue.writeBuffer = (b, offset, a, start, size) => {
    if (b === ssr.rtUbo) words = a.slice(start, start + size);
  };
  ssr.run({}, 0, false);
  const start = 12 + 20 * 24, bins = 64;
  assert.equal(words.length, start + bins * 8);
  assert.equal(words[0], 20);
  assert.equal(words[2], count);
  // Rotated half extents: 0.8 * 1 + 0.6 * 0.5 across, 0.6 * 1 + 0.8 * 0.5 up, 2 along; plus the 5 cm margin.
  const near = (a, b) => a.every((v, k) => Math.abs(v - b[k]) < 1e-4);
  for (let i = 0; i < 20; i++) {
    const p = 12 + i * 24;
    assert.ok(near([...words.slice(p, p + 3), ...words.slice(p + 4, p + 7)],
      [7 * i - 1.15, 1 + i - 1.05, -200 + i - 2.05, 7 * i + 1.15, 1 + i + 1.05, -200 + i + 2.05]), `car ${i}`);
  }
  ssr.cars.visible = 0;
  ssr.run({}, 0, false);
  assert.equal(words.length, 12);
  assert.equal(words[0], 0);

  // Far origins retain the full field. For origins within 256 m, the CPU
  // can rule out a distant car even at full reach.
  const eye = [3000, 0, -1000];
  ssr.cars.visible = count;
  ssr.run({}, 0, false, false, eye);
  assert.equal(words[9], 0);
  ssr.cars.visible = 6;
  for (const [i, distance] of [1700, 955, 1200, 959, 2, 1001].entries()) {
    body[stride * i + 3] = eye[0] + distance;
    body[stride * i + 7] = 0;
    body[stride * i + 11] = eye[2];
  }
  ssr.run({}, 0, false, false, eye);
  assert.equal(words[9], 0b011010);
  assert.equal(words[0], 6);
  // Project a segment to the bins used in the shader. End bins continue
  // to infinity, and a grazing contact on either side must survive.
  const masks = new Uint32Array(words.buffer, start * 4);
  for (let axis = 0; axis < 3; axis++) {
    const unit = axis === 1 ? 4 : 0.25;
    for (let lo = 0; lo < bins; lo++) for (let hi = lo; hi < bins; hi++) {
      const a = lo ? eye[axis] + (lo - bins / 2) / unit : -Infinity;
      const b = hi < bins - 1 ? eye[axis] + (hi + 1 - bins / 2) / unit : Infinity;
      const mask = masks[8 * lo + 4 + axis] & masks[8 * hi + axis];
      for (let i = 0; i < 6; i++) {
        const k = 12 + 24 * i + axis;
        if (a <= words[k + 4] && b >= words[k]) assert.ok(mask & 1 << i);
        if (a > words[k + 4] + 0.07 || b < words[k] - 0.07) assert.equal(mask & 1 << i, 0);
      }
    }
  }
});

test('lightning preserves stroke order, daylight response and headroom for the channel at night', () => {
  for (const limit of [1.35, 44]) {
    for (const exposure of [0.00002, 0.02, 0.1]) {
      assert.equal(flashRadiance(0, exposure, limit), 0);
      let last = 0;
      for (const energy of [1, 100, 1000, 2500, 45000, 250000]) {
        const light = flashRadiance(energy, exposure, limit);
        assert.ok(light > last && light <= energy);
        assert.ok(light * exposure < limit);
        last = light;
      }
    }
  }
  assert.ok(flashRadiance(1000, 0.00002, 1.35) > 980);
});

test('the sky dome updates in place and publishes only complete maps of cloud transmission', t => {
  installMockGpu(t);
  const c = new Clouds(), log = [];
  const enc = {
    beginComputePass({ label }) {
      return { setPipeline() {}, setBindGroup() {}, end() {}, dispatchWorkgroups: (x, y) => log.push([label, x, y]) };
    },
    copyBufferToTexture({ bytesPerRow }, _, size) { log.push(['publish', bytesPerRow, ...size]); },
  };
  const step = reset => {
    log.length = 0;
    c.prepare([0, 0, 0], [0, 1, 0], [1, 0, 0, 1], 0, reset);
    c.encodeDome(enc);
    return log;
  };
  const publish = ['publish', 512, 256, 256];
  assert.deepEqual(step(true), [['cloud-shadow', 32, 32], publish, ['cloud-dome', 64, 16]]);
  for (let i = 0; i < 4; i++) {
    assert.deepEqual(step(false), [['cloud-shadow', 32, 8], ...(i === 3 ? [publish] : []), ['cloud-dome', 32, 8]]);
    assert.equal(c.quarter, i);
  }
  c.overcast = 1;
  assert.deepEqual(step(false), [['cloud-dome', 32, 8]]);
});

test('cloud tracing covers odd targets, alternates the High checkerboard and seeds cuts at full detail', t => {
  installMockGpu(t);
  const clouds = new Clouds();
  Object.assign(clouds, { ubo: {}, shadowView: {}, terrView: {}, domeView: {}, marchRes: Array(10).fill({}) });
  clouds.pTrace = clouds.pResolve = { getBindGroupLayout() {} };
  clouds.resize(1601, 901, {}, {});
  const full = clouds.traceC;
  const step = (reset = false) => {
    clouds.prepare([0, 2, 0], [0, 1, 0], [0.6, -0.8, 1.6, 10], 1, reset);
    assert.deepEqual([...clouds.data.slice(20, 22)], [-42, 56]);
    return [...clouds.dims.slice(2), ...clouds.data.slice(8, 10)];
  };
  assert.deepEqual(step(true), [801, 451, 0, 0]);
  assert.deepEqual(step(), [401, 451, 0, 0]);
  assert.deepEqual(step(), [401, 451, 1, 0]);
  clouds.setMode('medium');
  assert.ok(full.destroyed);
  for (const buf of [clouds.traceC, clouds.traceD]) assert.deepEqual(buf.size.slice(0, 2), [401, 226]);
  assert.equal(clouds.out[0].width, 801);
  const phases = new Set();
  for (let i = 0; i < 4; ++i) {
    const [w, h, x, y] = step();
    assert.deepEqual([w, h], [401, 226]);
    phases.add(x + 2 * y);
  }
  assert.deepEqual(phases, new Set([0, 1, 2, 3]));
  clouds.setMode('ultra');
  assert.deepEqual(clouds.traceC.size.slice(0, 2), [801, 451]);
  assert.deepEqual(step(), [801, 451, 0, 0]);
  assert.deepEqual(step(), [801, 451, 0, 0]);
  clouds.prepare([0, 2, 0], [0, -1, 0], [0.6, -0.8, 1.6, 15], 1, false);
  assert.deepEqual([...clouds.data.slice(28, 30)], [-21, 28]);
  step(true);
  assert.deepEqual([...clouds.data.slice(28, 30)], [0, 0]);
  clouds.setMode('low');
  assert.equal(clouds.traceC, null);
});

test('terrain strips visit the same triangles in the same winding across all grid densities', () => {
  for (const n of [16, 20]) for (const step of [1, 2, 4]) {
    const idx = gridIndices(n, step), seen = new Set();
    for (let i = 0; i < idx.length; i += 3) seen.add(idx.subarray(i, i + 3).join());
    assert.equal(seen.size, 2 * (n / step) ** 2);
    assert.equal(idx.length, 3 * seen.size);
    for (let x = 0; x < n; x += step) for (let z = 0; z < n; z += step) {
      const a = z * (n + 1) + x, b = a + step, c = (z + step) * (n + 1) + x, d = c + step;
      const faces = (x + z) % 2 ? [[a, c, b], [b, c, d]] : [[a, c, d], [a, d, b]];
      for (const face of faces) assert.ok(seen.has(face.join()));
    }
  }
});

test('terrain detail moves continuously through a zoom and stays inside the quadtree limits', () => {
  const terrain = new Terrain({}, ARVENNE.env);
  const radii = [];
  terrain._writeUbo = () => radii.push(terrain.r0);
  terrain.select = () => {};
  for (const lodScale of [0.4, 1.016, 1.017, 1.018, 2]) terrain.prepare({ lodScale, shadows: { views: [] } }, {});
  assert.deepEqual(radii, [140, 152.4, 152.55, 152.7, 225].map(Math.fround));
});

test('terrain quadrants cover the world once and only collapse beyond the morph band', t => {
  installMockGpu(t);
  const { nearRes, farRes, center, farSize, leafSize } = TERRAIN;
  const ground = new Terrain({ cpu: { nearH: new Float32Array(nearRes ** 2), farH: new Float32Array(farRes ** 2) } }, ARVENNE.env);
  finish(ground._buildMinMax());
  ground.nodeData = new Float32Array(5600 * 4);
  ground.nodeDataEven = new Float32Array(5600 * 4);
  const camera = [center[0] + 7, 2, center[1] + 5];
  for (const radius of [140, 225]) {
    ground.r0 = radius;
    ground.select([], 0, camera);
    const seen = new Set();
    let area = 0;
    for (const [data, count, even] of [[ground.nodeData, ground.count, false], [ground.nodeDataEven, ground.countEven, true]]) {
      for (let i = 0; i < count * 4; i += 4) {
        const [ox, oz, size, tag] = data.subarray(i, i + 4);
        const x = ox + (tag & 1) * size / 2, z = oz + ((tag >> 1) & 1) * size / 2, level = tag >> 2;
        assert.equal(size, leafSize * 2 ** level);
        seen.add([x, z, size].join());
        area += size * size / 4;
        if (even) {
          const d = p => Math.max(p, -p - size / 2, 0);
          const u = Math.min(1, Math.max(0, (level - 2) / 3));
          const range = radius * 2 ** level * (1 + 1.2 * u * u * (3 - 2 * u));
          assert.ok(Math.hypot(d(x - camera[0]), d(z - camera[2])) >= 0.96 * range);
        }
      }
    }
    assert.equal(seen.size, ground.count + ground.countEven);
    assert.equal(area, farSize ** 2);
    assert.ok(ground.count > 0 && ground.countEven > 0);
  }
});

test('Atmosphere seeds irrCube before onSky on boot and time-slices 1 probe face per steady frame', async (t) => {
  installMockGpu(t);
  const atmo = new Atmosphere();
  await atmo.init();
  atmo.setCloudDome({});
  const events = [], slots = [], views = [];
  assert.equal(atmo.rawCube.width, PROBE_SIZE / 2);
  assert.equal(atmo.rawCube.mipLevelCount, PROBE_MIPS - 1);
  atmo.onSky = () => events.push('onSky');
  const encoder = {
    beginRenderPass(desc) {
      events.push(desc.label);
      return { setPipeline() {}, setBindGroup() {}, end() {}, draw(n, count, start, slot) {
        if (desc.label === 'probe-face') {
          slots.push(slot);
          views.push(desc.colorAttachments[0].view);
        }
        if (desc.label === 'probe-prefilter') {
          const { texture, opts } = desc.colorAttachments[0].view;
          assert.equal(texture, atmo.cube);
          assert.equal(opts.baseMipLevel, 1 + Math.floor(slot / 6));
          assert.equal(opts.baseArrayLayer, slot % 6);
        }
      } };
    },
  };

  // Seed irradiance first. Render the actual probe directly into the mirror mip.
  atmo.update(encoder, [0, 0.5, -0.866], 10, true);
  const onSkyIdx = events.indexOf('onSky');
  assert.ok(onSkyIdx > 0, 'onSky must run after sky-view and irrCube seed');
  const beforeSky = events.slice(0, onSkyIdx);
  const afterSky = events.slice(onSkyIdx + 1);
  assert.equal(beforeSky.filter((e) => e === 'probe-face').length, 6);
  assert.equal(beforeSky.filter((e) => e === 'probe-down').length, 18);
  assert.equal(beforeSky.filter((e) => e === 'probe-irr').length, 6);
  assert.equal(afterSky.length, 60);
  assert.deepEqual(slots, [6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5]);
  views.forEach(({ texture, opts }, i) => {
    assert.equal(texture, atmo.cube);
    assert.equal(opts.baseMipLevel, 0);
    assert.equal(opts.baseArrayLayer, i % 6);
  });

  // Frame 2 (steady state): no seed before onSky; only 1 cubemap face (10 probe passes) after onSky.
  events.length = 0;
  atmo.update(encoder, [0, 0.501, -0.865], 10.5, false);
  const onSkyIdx2 = events.indexOf('onSky');
  assert.deepEqual(events.slice(0, onSkyIdx2), ['atmo-sky']);
  const probe2 = events.slice(onSkyIdx2 + 1);
  assert.equal(probe2.length, 10);
  assert.equal(probe2.filter((e) => e === 'probe-face').length, 1);
  assert.equal(probe2.filter((e) => e === 'probe-down').length, 4);
  assert.equal(probe2.filter((e) => e === 'probe-prefilter').length, 4);
  assert.equal(probe2.filter((e) => e === 'probe-irr').length, 1);
  assert.equal(atmo._probeFace, 1);

  // Explicit reset triggers a full 6-face probe rebuild without re-seeding irrCube when sun didn't jump.
  events.length = 0;
  atmo.update(encoder, [0, 0.501, -0.865], 10.5, true);
  const onSkyIdx3 = events.indexOf('onSky');
  assert.deepEqual(events.slice(0, onSkyIdx3), ['atmo-sky']);
  assert.equal(events.slice(onSkyIdx3 + 1).length, 60);
  assert.equal(atmo._probeFace, 0);
});

test('GI allocates only its mode\'s targets and SSR lazy-allocates, exposing a 1x1 dummy view when disabled', async (t) => {
  const { createdTextures } = installMockGpu(t);
  const gi = new GI();
  const ssr = new SSR();
  await Promise.all([gi.init(), ssr.init()]);
  assert.equal(createdTextures.length, 2, 'only two 1x1 dummy textures allocated at init');

  // SSR disabled before the first resize (simulating Low preset boot): no full-res SSR targets.
  ssr.setQuality(false, 2);
  const dummy = {};
  gi.resize(1920, 1080, dummy, dummy, dummy, dummy, dummy, dummy);
  ssr.resize(1920, 1080, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy);
  assert.deepEqual(ssr.views, [ssr._dummyView, ssr._dummyView]);

  // Neither mode needs a separate full-size scratch image for the clear coat.
  assert.equal(ssr.setQuality(true, 2), true);
  assert.equal(gi.textures.length, 2);
  assert.equal(ssr.textures.length, 5);
  const half = [...ssr.textures];
  ssr.setQuality(true, 1);
  assert.ok(half.every((tex) => tex.destroyed));
  assert.equal(ssr.textures.length, 5);
  ssr.setQuality(true, 2);
  assert.notEqual(gi.view, gi._dummyView);
  assert.ok(ssr.views.every(v => v !== ssr._dummyView));

  // With the cars traced: the old targets go, and the rays' target, SVGF's four and the two finished pictures come.
  const prevProbe = [...gi.textures];
  assert.equal(gi.setTraced(true, false), true);
  assert.ok(prevProbe.every((tex) => tex.destroyed), 'switching to traced mode destroys prior probe targets');
  assert.equal(gi.textures.length, 7);
  assert.deepEqual(gi.records.map(tex => tex.format), ['rg32uint', 'rg32uint']);

  // Back to the probes alone: the two finished pictures.
  const prevUltra = [...gi.textures];
  assert.equal(gi.setTraced(false, true), true);
  assert.ok(prevUltra.every((tex) => tex.destroyed), 'switching back to the probes destroys the denoiser targets');
  assert.equal(gi.textures.length, 2);

  // Disable SSR again: its targets are destroyed and the 1x1 dummy view is restored.
  const prevAllocated = [...ssr.textures];
  assert.equal(ssr.setQuality(false, 2), true);
  assert.ok(prevAllocated.every((tex) => tex.destroyed), 'all disabled targets must be destroyed');
  assert.deepEqual(ssr.views, [ssr._dummyView, ssr._dummyView]);
});

test('fog integrates into spent history, never into the next history or the volume used by reflections', async t => {
  installMockGpu(t);
  const v = new Volumetrics();
  await v.init();
  v.bind({
    viewUbo: {}, shadows: { ubo: {}, arrayView: {} }, farfield: { ubo: {}, horizonView: {}, pyrView: {} },
    lights: { ubo: {}, staticBuf: {}, cellBuf: {}, projectors: { depthView: {} } },
    clouds: { ubo: {}, detailView: {}, shadowView: {} }, atmosphere: { ubo: {}, transTex: {}, irrView: {}, skyTex: {} },
  });
  const passes = [], get = (g, i) => g.entries[i].resource;
  const pass = { setPipeline() {}, setBindGroup(_, g) { passes.push(g); }, dispatchWorkgroups() {}, end() {} };
  const enc = { beginComputePass: () => pass };
  for (const quality of ['ultra', 'low', 'medium', 'high']) {
    const old = v.volumes, sky = v.sky;
    v.setQuality(quality);
    assert.ok(old?.every(t => t.destroyed) ?? true);
    if (sky) assert.ok(sky.destroyed);
    assert.ok(v.reset);
    for (const i of [1, 0, 1]) {
      passes.length = 0;
      v.run(enc, i);
      if (!v.enabled) {
        assert.equal(passes.length, 0);
        assert.equal(v.integratedView(i), v.emptyView);
        continue;
      }
      const [inject, integrate, resolve] = passes;
      assert.equal(get(resolve, 0), v.integratedView(i));
      assert.equal(get(resolve, 2), v.skyView);
      assert.equal(v.volumes.length, 3);
      assert.equal(get(inject, 14), v.integratedView(i));
      assert.equal(get(inject, 15), v.integratedView(1 - i));
      assert.equal(get(inject, 23), v.mediumView);
      assert.equal(get(integrate, 2), v.mediumView);
      assert.equal(get(integrate, 3), v.integratedView(i));
      assert.equal(new Set([get(inject, 14), get(inject, 15), v.mediumView]).size, 3);
    }
  }
});

test('tier and scale changes allocate screen targets once at their final size', async t => {
  const { createdTextures } = installMockGpu(t);
  const gi = new GI(), ssr = new SSR(), clouds = new Clouds();
  await Promise.all([gi.init(), ssr.init()]);
  Object.assign(clouds, { ubo: {}, shadowView: {}, terrView: {}, domeView: {}, marchRes: Array(10).fill({}) });
  clouds.pTrace = clouds.pResolve = { getBindGroupLayout() {} };
  let bindings = 0;
  const r = Object.assign(Object.create(Renderer.prototype), {
    gi, ssr, clouds, renderScale: 1, main: { ubo: {} }, carUbo: {},
    ddgi: { setTier() {} }, shadows: { setResolution() {} }, vol: { setQuality() {} }, mirrors: { setQuality() {} },
    ssao: { resize() {} }, farDepth: { resize() {} }, post: { resize() {}, velocity: {} },
    _bindLighting() { ++bindings; },
  });
  const images = label => createdTextures.filter(t => t.label === label).map(t => [t.width, t.height]);
  const checkCoat = target => {
    assert.ok(!target.destroyed && (target.usage & GPUTextureUsage.STORAGE_BINDING));
    const raw = ssr.gLacquer.entries.find(e => e.binding === 7).resource;
    assert.equal(raw.texture, target);
    for (const g of ssr.gSettle) assert.equal(g.entries[1].resource, raw);
    assert.deepEqual(images('lacquer'), []);
  };
  r.setQuality('medium');
  r.resize(1920, 1080);
  checkCoat(r.targets.hdr);
  assert.equal(bindings, 1);
  createdTextures.length = 0;
  const prev = [...gi.textures, ...ssr.textures, ...clouds.out, r.targets.hdr];
  r.setQuality('ultra');
  assert.equal(createdTextures.length, 0);
  assert.ok(prev.every(tex => !tex.destroyed));
  r.resize(3840, 2160);
  assert.ok(prev.every(tex => tex.destroyed));
  checkCoat(r.targets.hdr);
  assert.equal(bindings, 2);
  assert.deepEqual(images('ssr-out'), [[1920, 1080]]);
  assert.deepEqual(images('gi'), [[1920, 1080]]);
  assert.deepEqual(images('cloud-trace'), [[1920, 1080]]);
  createdTextures.length = 0;
  r.renderScale = 0.5;
  r.resize(3840, 2160);
  checkCoat(ssr.out);
  assert.equal(bindings, 3);
  assert.deepEqual(images('ssr-out'), [[1920, 1080]]);
  assert.deepEqual(images('gi'), [[960, 540]]);
  createdTextures.length = 0;
  for (const q of ['high', 'high']) { r.setQuality(q); r.resize(3840, 2160); }
  checkCoat(r.targets.hdr);
  assert.equal(bindings, 4);
  assert.deepEqual(images('ssr-out'), [[960, 540]]);
  for (const label of ['gi', 'cloud-trace', 'g0']) assert.deepEqual(images(label), []);
  r.setQuality('low');
  r.resize(3840, 2160);
  assert.equal(bindings, 5);
  assert.equal(clouds.traceC, null);
  assert.equal(ssr.out, null);
  assert.equal(gi.textures.length, 2);
  const hdr = r.targets.hdr;
  r.setQuality('medium');
  r.resize(3840, 2160);
  checkCoat(hdr);
});

test('GI filters only occupied tiles, safely reusing old histories after reprojection', async t => {
  installMockGpu(t);
  const gi = new GI(), vel = {};
  await gi.init();
  gi.setWorld({});
  gi.setProbes({ tex: { meta: {} }, ubo: {}, irrView: {}, depView: {} });
  gi.setTraced(true, true);
  const alpha = [];
  gpu.device.queue.writeBuffer = (ubo, _, data) => alpha.push(data[0]);
  for (const [h, n] of [[1081, 4], [1440, 5]]) {
    gi.resize(1921, h, {}, {}, {}, {}, {}, vel);
    const tiles = gi.tiles;
    assert.equal(tiles.size, 16 + 4 * 120 * Math.ceil((h >> 1) / 8));
    for (const [latest, traced, reset, fresh] of [[1, true, false, true], [0, true, false, false],
      [1, false], [0, true, false, true], [1, true, true, true]]) {
      let g;
      const calls = [], clear = [];
      const pass = {
        setPipeline() {}, setBindGroup(_, group) { g = group; }, end() {},
        dispatchWorkgroups() { calls.push(g); },
        dispatchWorkgroupsIndirect(buf, offset) { assert.equal(buf, tiles); assert.equal(offset, 0); calls.push(g); },
      };
      gi.run({ beginComputePass: () => pass, clearBuffer: (...args) => clear.push(args) }, reset, traced, latest);
      assert.deepEqual(clear, traced ? [[tiles, 0, 16]] : []);
      if (!traced) { assert.deepEqual(calls, [gi.gProbe]); continue; }
      assert.equal(alpha.at(-1), Math.fround(fresh ? 1 : 0.06));
      const cur = 1 - latest, [resolve, probe, ...chain] = calls;
      const get = (g, i) => g.entries.find(e => e.binding === i).resource;
      assert.equal(get(resolve, 10), vel);
      assert.equal(get(resolve, 8).texture, gi.records[latest]);
      assert.equal(get(resolve, 9).texture, gi.records[cur]);
      assert.equal(get(resolve, 3).texture, gi.hist[latest]);
      assert.equal(get(probe, 12).texture, gi.hist[cur]);
      assert.equal(chain.length, n);
      let src = gi.hist[cur];
      for (const [i, step] of chain.entries()) {
        assert.equal(get(step, 2).texture, src);
        assert.equal(get(step, 3).texture, gi.hist[cur]);
        assert.equal(get(step, 4).texture, gi.records[cur]);
        src = get(step, 5).texture;
        assert.equal(src, ((n - i) & 1) ? gi.final : gi.hist[latest]);
      }
    }
    assert.equal(tiles.destroyed, false);
    gi._free();
    assert.equal(tiles.destroyed, true);
  }
});

test('Lights.reset replaces a destroyed staticBuf with a live placeholder buffer', (t) => {
  installMockGpu(t);
  const lights = new Lights();
  lights.staticBuf.destroy();
  assert.equal(lights.staticBuf.destroyed, true);
  lights.reset();
  assert.equal(lights.staticBuf.destroyed, false);
  assert.equal(lights.cellBuf.destroyed, false);
});

test('GPU timing counts distinct samples, sums repeated passes and reports missing queries', async t => {
  installMockGpu(t);
  gpu.device.queue.onSubmittedWorkDone = async () => {};
  const profiler = {}, app = { renderer: { width: 960, height: 540, profiler, profile: 'frame' }, paused: false };
  let n = 0;
  installDevHooks(app, { frame() {
    const span = ++n;
    if (span < 8) profiler.done = new Promise(resolve => setImmediate(() => {
      profiler.results = { span, passes: [['mip', 1], ['mip', 2], ['rest', span - 3]] };
      resolve();
    }));
  } });
  const times = await app.gpuTime(10);
  assert.equal(times.samples, 2);
  assert.equal(times.p95, 7);
  assert.deepEqual(times.passes, { mip: 3, rest: 3.5 });
  assert.equal(app.renderer.profile, 'frame');
  assert.equal(app.paused, false);
  assert.equal((await app.gpuTime(6)).median, null);
  assert.equal((await app.gpuBest()).span, null);
});

test('shutter bins cover the wheel rim and inner face and reset between views', async (t) => {
  installMockGpu(t);
  const p = new Post();
  await p.init({ ubo: {} });
  const world = Float32Array.from({ length: 16 }, (_, i) => +(i % 5 === 0));
  const view = { world, pos: [0, 0, 0], proj: [1.25, 0, 0, 0, 0, 1.7] };
  const W = new Float32Array(4 * 28), cars = { visible: 1, wheels: W, wheelAt: (_, k) => 28 * k, wheelTurn: [1, 1, 1, 1] };
  const bins = p._bins, n = bins.length / 2;
  for (let j = 0; j < 4; j++) {
    const o = 28 * j;
    W[o] = 1; W[o + 24] = 0.36; W[o + 25] = 0.12;
    W[o + 3] = [1, -4, 0.13, 14][j]; W[o + 7] = [1, -2, 0, 0][j]; W[o + 11] = [-6, -5, -0.4, -3][j];
  }
  p.spin(cars, view, 1);
  assert.ok(bins.every(b => !(b & 8)), 'off-screen');
  assert.ok(bins.some(b => !(b & 1)), 'bounded coverage');
  for (let j = 0; j < 3; j++) for (let i = 0; i < 64; i++) {
    const o = j * 28, a = i * Math.PI / 32;
    const x = W[o + 3] - Math.sign(W[o + 3]) * (0.12 - (i % 2 ? 0.44 : 0));
    const r = i % 2 ? 0.24 : 0.34, z = -W[o + 11] + r * Math.sin(a);
    const u = Math.floor((1 + 1.25 * x / z) * n / 2);
    const v = Math.floor((1 - 1.7 * (W[o + 7] + r * Math.cos(a)) / z) * n / 2);
    if (u >= 0 && u < n && v >= 0 && v < n) assert.ok(bins[u] & bins[n + v] & (1 << j));
  }
  p.spin(cars, view, 0);
  assert.ok(bins.every(b => !b));
});

test('Auto scale steps reuse display targets and rebind scene inputs, even across Native AA', async (t) => {
  installMockGpu(t);
  const p = new Post(), view = {};
  await p.init({ ubo: {} });
  const resize = (w, h, scale) => p.resize(w, h, view, {}, {}, {}, Math.round(w * scale), Math.round(h * scale), {});
  resize(1920, 1080, 1);
  const display = [...p.textures, ...p.fsr.outputTextures];
  assert.equal(p.dropsView, p.bloomViews[0]);
  assert.deepEqual(p.srcViews.slice(1), p.fsr.v.hist);
  const output = p.fsr.v.hist;
  for (const s of [0.75, 0.6, 1]) {
    const motion = p.gMotion, meter = p.gMeter, old = p.fsr.recon;
    resize(1920, 1080, s);
    assert.equal(p.fsr.v.hist, output);
    assert.ok(display.every(texture => !texture.destroyed));
    assert.equal(p.fsr.rw, Math.round(s * 1920));
    assert.ok(old.destroyed);
    assert.notEqual(motion, p.gMotion);
    assert.notEqual(meter, p.gMeter);
    assert.equal(p.fsr.frameIndex, 0);
  }
  resize(1601, 901, 0.75);
  assert.ok(display.every(texture => texture.destroyed));
  assert.notEqual(p.fsr.v.hist, output);
});

test('FSR reprojects the previous grid across scale changes and drops it after use', async t => {
  const { createdTextures, createdBuffers } = installMockGpu(t);
  const post = new Post(), view = {};
  await post.init({ ubo: {} });
  const fsr = post.fsr;
  const labels = [], pass = { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, draw() {}, end() {} };
  function start({ label }) { labels.push(label); return pass; }
  const enc = { clearBuffer() { labels.push('clear'); }, beginComputePass: start, beginRenderPass: start };
  const resize = (w, h, out = 1279) => {
    const normals = {};
    post.resize(out, 721, view, {}, {}, {}, w, h, {}, normals);
    assert.equal(fsr.v.rmasks, normals);
  };
  let i = 0;
  function frame(index, w, h, cut = false) {
    labels.length = 0;
    const prev = fsr.last;
    fsr.update(0.05, 8, cut, 0.001, -0.0005);
    assert.deepEqual([...fsr.u.slice(6, 9)], [w, h, index]);
    fsr.run(enc, i);
    assert.equal(labels.includes('fsr3-shading-change-pyramid'), !!index);
    assert.equal(labels.includes('fsr3-shading-change'), !!index);
    assert.equal(labels.includes('clear'), !!index);
    if (prev) {
      const g = fsr.groups[i], get = (bg, slot) => bg.entries.find(e => e.binding === slot).resource;
      assert.equal(get(g.scPyr, 14), prev.luma);
      assert.equal(get(g.react, 21), prev.accum);
      assert.equal(get(g.instab || g.accum, 23), prev.history);
    }
    assert.ok(fsr.last.maps.every(t => !t.destroyed && t.width === fsr.rw && t.height === fsr.rh));
    i = 1 - i;
  }
  resize(1279, 721);
  frame(0, 1279, 721);
  const native = fsr.last;
  resize(959, 541);
  resize(895, 505); // a second change before submission
  frame(1, 1279, 721);
  assert.ok(native.maps.every(t => !t.destroyed));
  frame(2, 895, 505);
  assert.ok(native.maps.every(t => t.destroyed));
  resize(1279, 721);
  frame(3, 895, 505);
  frame(0, 1279, 721, true);
  resize(1024, 576, 1280);
  frame(0, 1024, 576);
  fsr.destroy();
  assert.ok([...createdTextures, ...createdBuffers].filter(t => t.label.startsWith('fsr3-') && t !== fsr.ubo).every(t => t.destroyed));
});

test('Post picks the resolve kernel for the sizes and releases what a new display size replaces', async (t) => {
  installMockGpu(t);
  const p = new Post();
  const d = {};
  await p.init({ ubo: d });
  p.resize(1920, 1080, d, d, d, d, 960, 540, d);
  assert.equal(p.fsr.rw, 960);
  assert.equal(p.fsr.dw, 1920);
  assert.equal(p.fsr.pAccum, p.fsr.pUpscale);
  const old = [...p.textures, ...p.fsr.textures], vel = p.velocity;

  assert.equal(p.gMotion.entries[3].resource, vel);
  assert.equal(p.fsr.io.vel, vel);
  assert.equal(p.textures.filter(t => t.label.startsWith('velocity')).length, 1);

  // Native AA uses a single kernel per frame, even immediately after a
  // reset. In tap order a negative jitter reverses the corresponding axis.
  p.resize(1280, 720, d, d, d, d, 1280, 720, d);
  const fsr = p.fsr;
  assert.notEqual(p.velocity, vel);
  assert.ok(old.length && old.every((r) => r.destroyed));
  assert.equal(fsr.pAccum, fsr.pNative);
  assert.notEqual(fsr.pNative, fsr.pUpscale);
  assert.equal(fsr.v.instab, null);
  assert.ok(fsr.groups.every(g => !g.instab));
  for (const x of [0, -0.375, 0.25]) for (const y of [0.125, -0.25]) {
    fsr.update(0.05, 8, true, 2 * x / 1280, -2 * y / 720);
    for (let i = 0; i < 9; i++) {
      const d2 = (i % 3 - 1 - Math.abs(x)) ** 2 + (Math.floor(i / 3) - 1 - Math.abs(y)) ** 2;
      const t = Math.min(d2, 4);
      const weight = ((5 * (0.4 * t - 1)) ** 2 - 9) / 16 * (1 - 0.25 * t) ** 2;
      assert.ok(Math.abs(fsr.u[12 + i * 2] - weight) < 1e-6);
      assert.ok(Math.abs(fsr.u[13 + i * 2] - Math.exp(-2.3 * d2)) < 1e-6);
    }
  }
  p.resize(1280, 720, d, d, d, d, 1280, 716, d);
  assert.equal(fsr.pAccum, fsr.pUpscale);
  assert.ok(fsr.v.instab);
  const get = (g, i) => g.entries.find(e => e.binding === i).resource.buffer;
  for (const g of fsr.groups) {
    assert.equal(get(g.prepare, 9), fsr.recon);
    assert.equal(get(g.react, 30), fsr.recon);
    assert.equal(get(g.instab, 25), fsr.recon);
    assert.equal(get(g.accum, 30), fsr.recon);
  }
});

test('Shadow cascades cover the whole view frustum, and the first one does not fade toward the second near the eye', (t) => {
  installMockGpu(t);
  // The sun shader's cascade choice and fade band (sunShadowW), mirrored here.
  const smooth = (a, b, x) => { const u = Math.min(1, Math.max(0, (x - a) / (b - a))); return u * u * (3 - 2 * u); };
  const pick = (sph, p) => {
    for (let i = 0; i < CASCADES; i++) {
      const s = sph[i], d = Math.hypot(p[0] - s[0], p[1] - s[1], p[2] - s[2]);
      if (d < s[3] * 0.94) {
        const lo = i === 0 ? 0.92 + (0.80 - 0.92) * smooth(0.3 * s[3], 0.55 * s[3], Math.hypot(...p)) : 0.80;
        return { ci: i, fade: smooth(s[3] * lo, s[3] * 0.94, d) };
      }
    }
    return { ci: -1, fade: 0 };
  };
  class MockView {
    constructor() { this.data = new Float32Array(VIEW_FLOATS); this.viewProj = new Float32Array(16); }
    set() {}
    upload() {}
  }
  const sh = new Shadows(MockView, 2048);
  // (the camera at the origin, looking down -z)
  const main = { world: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]), pos: new Float32Array(3), data: new Float32Array(VIEW_FLOATS) };
  const sunDir = [0.3, 0.8, 0.5].map((x, _, a) => x / Math.hypot(...a));
  const tiers = { low: [0.1, 13, 46, 180, 520], high: [0.1, 14, 52, 220, 750], ultra: [0.1, 8, 36, 170, 750] };
  const grid = [-1, -0.5, 0, 0.5, 1];
  for (const [tier, splits] of Object.entries(tiers)) {
    for (const vfov of [30, 55, 75, 100]) {
      for (const aspect of [9 / 16, 1, 16 / 9, 21 / 9]) {
        sh.splits = splits; sh.invalidate();
        const tanY = Math.tan(vfov * Math.PI / 360), tanX = tanY * aspect;
        sh.update(main, sunDir, tanX, tanY, 0);
        const sph = Array.from({ length: CASCADES }, (_, i) => sh.data.subarray(CASCADES * 16 + i * 4, CASCADES * 16 + i * 4 + 4));
        const far = 0.8 * splits[CASCADES], depths = splits.slice(1, CASCADES);
        for (let z = splits[0]; z < far; z *= 1.1) depths.push(z);
        for (const z of depths) {
          for (const u of grid) {
            for (const v of grid) {
              const p = [u * z * tanX, v * z * tanY, -z];
              const { ci, fade } = pick(sph, p);
              const where = `${tier}, vfov ${vfov}, aspect ${aspect.toFixed(2)}, point ${p.map((x) => x.toFixed(2))}`;
              assert.ok(ci >= 0, `no cascade: ${where}`);
              if (Math.hypot(...p) < 2) assert.ok(fade <= 0.05, `fade ${fade.toFixed(3)} near the eye: ${where}`);
            }
          }
        }
      }
    }
  }
});

test('sun cascades bound rounding to a fraction of one texel and keep float headlight depth', async t => {
  installMockGpu(t);
  const main = { pos: [0, 1, 0], world: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,1,0,1], data: new Float32Array(VIEW_FLOATS) };
  class MockView {
    constructor() { this.data = new Float32Array(VIEW_FLOATS); this.viewProj = new Float32Array(16); }
    set() {}
    upload() {}
  }
  for (const compact of [false, true]) {
    if (compact) gpu.features.add('depth-clip-control');
    const pair = await shadowPipelines('caster', 'auto', { module: {}, entryPoint: 'vs' });
    const sh = new Shadows(MockView, 4096);
    await sh.init();
    assert.equal(pair.lamp.depthStencil.format, 'depth32float');
    assert.equal(sh.tex.format, compact ? 'depth16unorm' : 'depth32float');
    assert.equal(sh.tex.format, pair.shadow.depthStencil.format);
    assert.equal(sh.tex.format, sh.restorePipe.depthStencil.format);
    assert.equal(sh.tiles.reduce((bytes, t) => bytes + (t?.saved.size || 0), 0), (compact ? 10.5 : 21) * 1024 ** 2);
    if (!compact) continue;
    assert.ok(pair.shadow.primitive.unclippedDepth);
    sh.casterDistance = 1400;
    for (const resolution of [1024, 2048, 3072, 4096]) for (const x of [1.2, 3.2]) {
      sh.setResolution(resolution);
      sh.invalidate();
      sh.update(main, [0, 0.6, 0.8], x, .7, 0);
      const d = sh.data;
      for (let c = 0; c < CASCADES; c++) {
        const radius = d[67 + c * 4], texel = d[80 + c * 4], range = d[81 + c * 4];
        assert.ok(range / 65535 <= 0.201 * texel);
        assert.ok(range >= 2 * radius);
        assert.ok(sh.casterReach(radius, 0.6) >= radius);
        assert.ok(sh.casterReach(radius, 0.6) <= radius + 150);
        if (range < (sh.casterDistance + radius) * 0.99999) {
          assert.ok((range - 2 * radius) * d[99] >= 2 * d[98] * texel - .00001);
        }
      }
    }
  }
});

test('shadow backups retain the original static tiles, handle oversized casters and release on a tier change', async t => {
  installMockGpu(t);
  const sh = new Shadows(class { constructor() { this.viewProj = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]; } }, 4096);
  await sh.init();
  const cache = sh.tiles[1], dispatch = [];
  assert.equal(sh.tiles[0], null);
  assert.equal(sh.tiles.reduce((n, t) => n + (t?.saved.size ?? 0), 0), 21 * 1024 ** 2);
  const enc = { beginComputePass() { return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups(n) { dispatch.push(n); }, end() {} }; } };
  const car = [0, 0, 0, 0.03];
  cache.save(enc, sh, 1, [...car, ...car, 3, 0, 0, 0.2]);
  assert.equal(cache.restoreCount, 0);
  const before = cache.count;
  assert.deepEqual(dispatch, [before]);
  sh.refresh[1] = false;
  cache.save(enc, sh, 1, car);
  assert.equal(cache.restoreCount, before);
  assert.equal(dispatch.length, 1);
  cache.save(enc, sh, 1, [0.01, 0, 0, 0.03]);
  assert.equal(cache.list[1], before);
  assert.ok(dispatch[1] > 0 && dispatch[1] < before);
  assert.equal(cache.count, before + dispatch[1]);
  cache.save(enc, sh, 1, [0, 0, 0, 2]);
  assert.ok(cache.overflow);
  assert.equal(cache.restoreCount, cache.count);
  sh.refresh[1] = true;
  cache.save(enc, sh, 1, []);
  assert.equal(cache.restoreCount, 0);
  assert.equal(cache.overflow, false);
  sh.setResolution(1024);
  assert.ok(cache.saved.destroyed && cache.ids.destroyed);
});

test('the rolling terrain horizon never drifts half a milliradian, including cuts and reversals', (t) => {
  installMockGpu(t);
  const sky = new FarField(), az = new Float64Array(768).fill(NaN);
  let rows = 0;
  const encoder = {
    beginComputePass() { return this; }, setPipeline() {}, setBindGroup() {}, end() {},
    dispatchWorkgroups(x, y) {
      assert.equal(x * 8, az.length);
      rows += y * 8;
      const u = sky.data;
      for (let k = 0; k < y * 8; k++) az[(u[12] + k) % az.length] = Math.atan2(u[5], u[4]);
    },
  };
  const step = (a, slope = 0.16) => {
    rows = 0;
    sky.update(encoder, [Math.cos(a), slope, Math.sin(a)], 0);
    assert.ok(az.every(x => Math.abs(wrapAngle(x - a)) < 0.0005));
    return rows;
  };
  assert.equal(step(1), 768);
  assert.equal(step(1), 0);
  for (let i = 1; i <= 480; i++) assert.ok(step(1 + i * 0.00002) <= 48);
  for (let i = 1; i <= 240; i++) step(1.0096 - i * 0.00007);
  assert.equal(step(-2), 768);
  assert.equal(step(-2, 0.4), 768);
  // The afternoon sun passes due west. Crossing atan2's seam is not a cut.
  for (const sign of [-1, 1]) {
    sky.dirty = true;
    step(sign * (Math.PI - 0.001));
    for (let i = -49; i <= 50; i++) assert.ok(step(sign * (Math.PI + i * 0.00002)) <= 48);
  }
});

test('At speed one cached cascade is drawn again a frame, none waits long, and a cut draws them all', (t) => {
  installMockGpu(t);
  const sh = new Shadows(class { constructor() { this.data = new Float32Array(VIEW_FLOATS); this.viewProj = new Float32Array(16); } set() {} upload() {} }, 2048);
  const main = { world: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]), pos: new Float32Array(3), data: new Float32Array(VIEW_FLOATS) };
  const sun = [0.3, 0.8, 0.5].map((x, _, a) => x / Math.hypot(...a));
  for (const fps of [30, 60, 144]) {
    const age = new Array(CASCADES).fill(0), worst = new Array(CASCADES).fill(0);
    sh.invalidate();
    for (let n = 0; n < 6 * fps; n++) {
      // 324 km/h, and a hairpin's 90 degrees a second for half of the time
      const time = n / fps, turn = Math.PI / 2 * Math.max(0, time - 3);
      main.pos[2] = -90 * time;
      main.world[0] = main.world[10] = Math.cos(turn); main.world[8] = Math.sin(turn); main.world[2] = -Math.sin(turn);
      sh.update(main, sun, 0.92, 0.52, time);
      assert.equal(sh.refresh[0], true);
      const drawn = sh.refresh.slice(1).filter(Boolean).length;
      assert.ok(n ? drawn <= 1 : drawn === CASCADES - 1);
      for (let i = 1; i < CASCADES; i++) { age[i] = sh.refresh[i] ? 0 : age[i] + 1 / fps; worst[i] = Math.max(worst[i], age[i]); }
    }
    assert.ok(worst[1] <= 0.101 && worst[2] <= 0.134 && worst[3] <= 0.2, fps + ' fps: ' + worst.map((x) => x.toFixed(3)));
  }
  main.pos[0] += 300;
  sh.update(main, sun, 0.92, 0.52, 6);
  assert.deepEqual([...sh.refresh], [true, true, true, true]);
});

test('sub-millimetre travel survives a long lap and camera cuts reset both eyes and jitter', t => {
  installMockGpu(t);
  const view = new Renderer().main, d = view.data, p = m4.create();
  const cam = new CarCamera({ cockpit: [0, 1, 0], chase: [0, 2, 5] }, { length: 5, height: 1.3, wheelbase: 3 });
  m4.perspective(p, Math.PI / 3, 16 / 9, 0.032);
  let previous, jitter;
  for (let i = 0; i < 64; ++i) {
    const cut = i % 32 === 0;
    if (cut) view.first = true;
    const eye = [5317.02 + i * 0.00007, 72.015 - i * 0.0001, (i < 32 ? -4403 : 3609) + i * 0.00005];
    const sample = [Math.fround((i % 7 - 3) / 8000), Math.fround((i % 5 - 2) / 4000)];
    cam.eye.set(eye);
    cam.world.set(cam.eye, 12);
    view.set(cam.world, p, ...sample, 1920, 1080, 0.032);
    for (let k = 0; k < 3; ++k) {
      const current = d[V.camPos + k] + d[V.eyeLo + k];
      const last = d[V.prevEye + k] + d[V.prevEyeLo + k];
      assert.ok(Math.abs(current - eye[k]) < 1e-10);
      assert.ok(Math.abs(last - (cut ? eye : previous)[k]) < 1e-10);
    }
    assert.deepEqual([...d.slice(V.jitter, V.jitter + 4)], [...sample, ...cut ? sample : jitter]);
    if (cut) assert.deepEqual(view.prevViewProjNJ, view.viewProjNJ);
    previous = eye; jitter = sample;
  }
});

test('rear views bind a persistent empty volume instead of a main camera fog history', async t => {
  installMockGpu(t);
  const mirrors = new Mirrors(class { ubo = {}; }), vol = new Volumetrics();
  const [lighting] = await Promise.all([createLighting(), vol.init(), mirrors.init()]);
  mirrors._targets(320, 120);
  const renderer = {
    lighting, vol, main: { ubo: {} }, _cars: () => null, gi: { probeGroupFor() {} },
    shadows: { ubo: {}, arrayView: {} }, atmo: { ubo: {}, cubeView: {}, irrSkyView: {}, skyTex: {}, transTex: {} },
    farfield: { ubo: {}, pyrView: {}, horizonView: {} }, terrain: { normalFar: {} }, textures: { noise: {} },
    lights: { ubo: {}, staticBuf: {}, cellBuf: {}, shadowUbo: {}, projectors: { depthView: {}, field: {} } },
    clouds: { ubo: {}, outView: {}, outDView: {}, domeView: {}, shadowView: {} }, carUbo: {}, ssr: { surroundings: { buffer: {} } },
  };
  const empty = vol.emptyView;
  for (const quality of ['ultra', 'low', 'medium']) {
    vol.setQuality(quality);
    mirrors._bind(renderer);
    for (const { atmo } of mirrors.lightGroups) assert.equal(atmo.entries.find(e => e.binding === 30).resource, empty);
    assert.equal(empty.texture.destroyed, false);
  }
});

test('a side mirror can appear between captures without blanking a 30 Hz screen', t => {
  installMockGpu(t);
  const main = new Renderer().main, mirrors = new Mirrors(main.constructor);
  main.pos.fill(0);
  main.viewProjNJ.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, -1, 0, 0, 0.05, 0]);
  main.planeCount = 0;
  const screen = { C: [0, 0, -1], U: [1, 0, 0], V: [0, 1, 0], N: [0, 0, 1], hu: .10, hv: .055,
    kind: 2, camera: { lcd: [800, 480], active: [.2, .11], hfov: 78, pos: [0, .8, 2] } };
  const glass = { ...screen, C: [2, 0, -1], hu: .23, hv: .14, ku: .5, kv: .5, front: .01, kind: 1, camera: null };
  const cars = { body: [1,0,0,0, 0,1,0,0, 0,0,1,0], slots: [], models: [{}], modelIndex: [0], count: 1, cabinCar: 0, interior: 0 };
  const r = { main, frame: 0, terrain: {}, width: 1920, outW: 1920, outH: 1080, _cars: () => cars };
  mirrors.pipe = {};
  mirrors._faces = () => [screen, glass];
  mirrors._bind = mirrors._upload = () => {};
  mirrors.setQuality('medium');
  const step = () => {
    r.frame++; mirrors.plan(r, 1/60);
    return mirrors.active.map(slot => slot.held ? 'held' : slot.w);
  };
  assert.deepEqual(step(), [96]);
  const first = mirrors.t;
  glass.C[0] = .62;
  assert.deepEqual(step(), ['held', 128]);
  assert.equal(mirrors.t, first);
  main.viewProjNJ[0] = 1.003;
  assert.deepEqual(step(), [96, 222]);
  assert.notEqual(mirrors.t, first);
  assert.deepEqual(step(), ['held', 222]);
  main.viewProjNJ[0] = 1.09;
  assert.deepEqual(step(), [105, 241]);
  mirrors.setQuality('low');
  for (let i = 0; i < 3; i++) assert.deepEqual(step(), ['held']);
  assert.deepEqual(step(), [84]);
});

test('each mirror culls around its own shifted projection, including jitter at circuit scale', t => {
  installMockGpu(t);
  const main = new Renderer().main, mirrors = new Mirrors(main.constructor);
  const eye = [4840.37, 567.3, -5258.14], x = [1, 0, 0], y = [0, 1, 0], z = [0, 0, 1];
  const slopes = [[.53, .71, -.04, .065], [-.91, -.74, -.06, .042], [-.36, .36, -.07, .07]];
  for (let frame = 0; frame < 8; frame++) for (const [k, mv] of mirrors.views.entries()) {
    mirrors._setView(mv, { main, frame }, eye, x, y, z, slopes[k], .05, 93, 19, false);
    const P = mv.proj, q = mv.planes;
    for (const d of [.05, 10000]) for (const a of [-1, 1]) for (const b of [-1, 1]) {
      const u = eye[0] + d * (a + P[8]) / P[0], v = eye[1] + d * (b + P[9]) / P[5];
      for (let j = 0; j < 20; j += 4) {
        assert.ok(q[j] * u + q[j + 1] * v + q[j + 2] * (eye[2] - d) + q[j + 3] >= 0);
      }
    }
  }
});

test('a still point seen in an off-axis mirror has no motion, whatever the jitter of the frame', () => {
  // (the fragment's side of pixelVelocity in common.js: the pixel's ndc, less the jitter slot, plus the view's shift,
  // against the same point through the unjittered projection, which is what the previous frame's position carries)
  const mv = { data: new Float32Array(VIEW_FLOATS), set(world, proj, jx, jy) { this.nj = Float32Array.from(proj); this.proj = Float32Array.from(proj); this.proj[8] -= jx; this.proj[9] -= jy; } };
  const main = { data: new Float32Array(VIEW_FLOATS) }, x = [1, 0, 0], y = [0, 1, 0], z = [0, 0, 1];
  for (const tan of [[0.25, 0.6, -0.2, 0.02], [-0.3, 0.1, -0.05, 0.12], [-0.6, 0.6, -0.3, 0.3]]) {
    for (let frame = 0; frame < 8; frame++) {
      Mirrors.prototype._setView.call({}, mv, { main, frame }, [0, 0, 0], x, y, z, tan, 0.05, 256, 128, false);
      const p = [(tan[0] + tan[1]) * 7, (tan[2] + tan[3]) * 9, -20], d = mv.data;
      for (const k of [0, 1]) {
        const ndc = (P) => (P[5 * k] * p[k] + P[8 + k] * p[2]) / -p[2];
        assert.ok(Math.abs(ndc(mv.proj) - d[V.jitter + k] + d[V.shift + k] - ndc(mv.nj)) < 1e-6, `tan ${tan}, frame ${frame}, axis ${k}`);
      }
    }
  }
});

test('The camera measures the resolved scene before its six bloom passes and shares one exposure', async (t) => {
  installMockGpu(t);
  const p = new Post(), lights = new Lights(), depth = {};
  await p.init(lights);
  p.resize(1279, 719, {}, {}, {}, depth, 1279, 719, {});
  assert.equal(p.gMeter[0].entries[4].resource, depth);
  assert.equal(p.gMeter[0].entries[5].resource.buffer, lights.ubo);
  assert.equal(p.gMeter[0].entries[3].resource.buffer, p.gFinal[0].entries[2].resource.buffer);
  const passes = [], target = {}, grid = [];
  const pass = {
    setPipeline() {}, setBindGroup() {}, draw() {}, end() {},
    dispatchWorkgroups(...n) { const at = passes.at(-1); if (at === 'tone-grid') grid.push(n); else if (at === 'exposure') assert.deepEqual(n, [1]); },
  };
  p.run({
    beginComputePass(d) { passes.push(d.label); return pass; },
    beginRenderPass(d) { passes.push(d.colorAttachments[0].view); return pass; },
    clearBuffer() {},
    copyBufferToBuffer(buffer, from, dest, to, bytes) { assert.equal(buffer, p.expoBuf); assert.equal(bytes, 16); },
  }, target, true);
  // the local exposure grid: one group per tile (17 rows, columns by the image's aspect), then a blur in groups of 4
  assert.deepEqual(grid, [[30, 17], [8, 5, 8]]);
  assert.equal(p.bloom.length, 6);
  assert.deepEqual(passes.slice(passes.indexOf('exposure') - 1), [p.srcViews[0], 'exposure', ...p.bloomViews, 'tone-grid', p.glareView, target]);
  assert.deepEqual(p.bloom.map((tex) => tex.width), [639, 319, 159, 79, 39, 19]);
});

test('the pane and shutter never overwrite the current temporal history or their source', async t => {
  installMockGpu(t);
  const p = new Post(), d = {};
  await p.init({ ubo: d });
  const pass = { setPipeline() {}, setBindGroup() {}, draw() {}, dispatchWorkgroups() {}, end() {} };
  const enc = { beginComputePass: () => pass, beginRenderPass: () => pass, clearBuffer() {}, copyBufferToBuffer() {} };
  for (const h of [1081, 2160, 1080]) {
    p.resize(h * 2, h, d, d, d, d, h * 2, h, d);
    p.glass.active = true;
    for (const motion of [true, false]) for (const cut of [true, false, false]) {
      const current = p.fsr.v.hist[p.flip], spare = p.fsr.v.hist[1 - p.flip];
      const input = motion && !cut ? spare : p.srcViews[0];
      p.motionBlur = motion;
      p.onAfterAA = (_, v) => assert.equal(v, input);
      let pane = null;
      p.glass.run = (_, src, target) => { assert.equal(p.srcViews[src], input); pane = target; return true; };
      p.run(enc, d, cut);
      assert.notEqual(pane, current);
      assert.notEqual(pane, input);
      assert.equal(pane, h > 1600 ? p.bloomViews[0] : input === spare ? p.srcViews[0] : spare);
    }
  }
});

test('plant culling opens one pass only for views with participating drawables', () => {
  const calls = [], r = Object.create(Renderer.prototype);
  const enc = { beginComputePass() { calls.push('begin'); return { end() { calls.push('end'); } }; } };
  r.drawables = [{}];
  r.cull(enc);
  r.drawables.push({ skipMirror: true, cull() { calls.push('main'); } });
  r.cull(enc, true);
  assert.deepEqual(calls, []);
  r.drawables.push({ cull() { calls.push('both'); } });
  r.cull(enc); r.cull(enc, true);
  assert.deepEqual(calls, ['begin', 'main', 'both', 'end', 'begin', 'both', 'end']);
});

test('cockpit masks follow particles and pane water, survive short cuts and retire while idle', async t => {
  const { createdTextures } = installMockGpu(t), glass = new Windscreen(), lens = new LensWater();
  await glass.init();
  const cars = { cockpitGlassOf: () => ({ glass: glass.frame, mesh: {} }) }, view = { width: 1279, height: 719, ubo: {} };
  glass.setInputs(view.ubo, {}, {}, [{}]); glass.sky = {};
  const pass = { setPipeline() {}, setBindGroup() {}, setVertexBuffer() {}, setIndexBuffer() {}, drawIndexed() {}, draw() {}, dispatchWorkgroups() {}, end() {} };
  const stores = [], enc = { beginComputePass: () => pass, clearBuffer() {}, beginRenderPass(d) {
    if (d.label === 'glass-meta') stores.push(d.colorAttachments[1].storeOp);
    return pass;
  } };
  const draw = (particles = false, i = 0) => {
    glass.renderGlassPrepass(enc, cars, view, i, {}, particles);
    return glass.glassMetaView;
  };
  assert.equal(draw(), glass.dummyMetaView);
  assert.ok(!createdTextures.some(t => t.label === 'glass-meta'));
  const mask = draw(true), normals = glass._glassNormals;
  assert.equal(draw(true, -1), glass.dummyMetaView);
  glass.set(glass.frame, 1, 20, 1/60);
  assert.equal(draw(), mask);
  assert.deepEqual(stores, ['discard', 'store']);
  assert.ok(glass.run(enc, 0, {}));
  glass.set(null); glass.set(glass.frame, 0, 0, 0);
  assert.equal(draw(), mask, 'the same pane stays wet through a paused camera cut');
  lens.set(1, 20, 1/60);
  glass.clear(); lens.clear();
  glass.set(glass.frame, 0, 0, 1/60); lens.set(0, 0, 1/60);
  assert.ok(!glass.active && !lens.active, 'a new dry race starts clean');
  for (let i = 0; i < 90; i++) assert.equal(draw(), glass.dummyMetaView);
  assert.ok(mask.texture.destroyed && normals.destroyed);
  glass.set(glass.frame, 1, 20, 1/60);
  assert.notEqual(draw(), mask);
  view.width--;
  assert.equal(draw().texture.width, view.width);
  assert.ok(glass.run(enc, 0, {}));
  assert.equal(glass._boundMeta, glass.glassMetaView);
  glass.releaseMeta();
  assert.equal(glass.glassMetaView, glass.dummyMetaView);
  assert.equal(glass.run(enc, 0, {}), false);
});

test('only wet cameras build the drop filter and each level reads its predecessor', async t => {
  installMockGpu(t);
  const post = new Post(), d = {};
  await post.init({ ubo: d });
  const seen = [];
  const pass = { setPipeline() {}, setBindGroup() {}, draw() {}, dispatchWorkgroups() {}, end() {} };
  const enc = { beginComputePass: () => pass, clearBuffer() {}, copyBufferToBuffer() {},
    beginRenderPass(desc) {
      const v = desc.colorAttachments[0].view;
      if (v.texture === post.wC) seen.push(v.opts.baseMipLevel);
      return pass;
    } };
  for (const [w, h] of [[1281, 721], [3840, 2160], [43, 31]]) {
    post.resize(w, h, d, d, d, d, w, h, d);
    const n = Math.min(4, 1 + Math.floor(Math.log2(Math.max(post.wC.width, post.wC.height))));
    assert.equal(post.wC.mipLevelCount, n);
    assert.equal(post.lensWater._inputs[3].texture, post.wC);
    assert.equal(post.glass._coarseView, post.lensWater._inputs[3]);
    for (const [i, group] of post.gWaterMips.entries()) assert.equal(group.entries[1].resource, post.waterLevels[i]);
    post.lensWater.run = () => true;
    post.glass.run = () => true;
    post.glass._glassDrawn = true;
    for (const wet of [0, 1, 2, 2, 1, 0]) {
      seen.length = 0;
      post.lensWater.active = wet === 1;
      post.glass.active = wet === 2;
      // A render scale change can replace the glass mask without a display resize.
      const mask = post.glass._glassMetaView = {};
      post.run(enc, d, true);
      if (wet) assert.equal(post.gWDownC.entries[3].resource, wet === 2 ? mask : post._dummyMaskView);
      assert.deepEqual(seen, wet ? Array.from({ length: n }, (_, i) => i) : []);
    }
  }
});

test('the shared texture preserves both noise ranks and the filtered GGX domain on baseline WebGPU', t => {
  installMockGpu(t);
  gpu.device.limits.maxSampledTexturesPerShaderStage = 16;
  let data;
  gpu.device.queue.writeTexture = (_, src) => { data = src; };
  const table = lightTableView();
  assert.equal(lightTableView(), table);
  assert.equal(table.texture.format, 'rg16float');
  assert.deepEqual(table.texture.size, [128, 192]);
  for (let c = 0; c < 2; c++) {
    const counts = new Uint16Array(256);
    for (let j = 0; j < 64; j++) for (let i = 0; i < 64; i++) counts[fromHalf(data[(128 * j + i) * 2 + c])]++;
    assert.ok(counts.every(n => n === 16));
  }
  const ggx = integrateGGX();
  const packed = data.subarray(64 * 128 * 2);
  assert.equal(packed.length, ggx.length);
  assert.ok(packed.every((h, i) => Math.abs(fromHalf(h) - ggx[i]) <= 1 / 4096));
});

test('Integrated GGX stays energy bounded and matches the analytic limits at normal incidence', () => {
  const lut = integrateGGX();
  assert.equal(lut.length, 128 * 128 * 2);
  for (let i = 0; i < lut.length; i += 2) {
    const a = lut[i], b = lut[i + 1];
    assert.ok(a >= 0 && b >= 0 && a + b <= 1.000001);
  }
  const normal = 2 * 127;
  assert.ok(Math.abs(lut[normal] - 1) < 1e-5);
  assert.ok(lut[normal + 1] < 1e-6);
  // For alpha = 1, V = N, F = 1, the hemispherical integral is integral_0^1 mu/(1+mu) dmu.
  assert.ok(Math.abs(lut.at(-2) + lut.at(-1) - (1 - Math.LN2)) < 0.001);
});

test('rain keeps the preset budget and draws exactly once across fixed and Auto levels, scales and AA changes', async t => {
  installMockGpu(t);
  const rain = new Rain(), fx = new Particles(), settings = { motionBlur: true };
  const commands = new Map();
  gpu.device.queue.writeBuffer = (b, offset, a) => { if (b?.label === 'fx-ctl' || b?.label === 'rain-field-draw') commands.set(b.label, Array.from(a)); };
  await rain.init();
  await fx.init();
  assert.deepEqual(commands.get('fx-ctl'), [4, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0]);
  assert.equal(commands.get('rain-field-draw')[0], 4);
  assert.ok(!rain.cellRec && !rain.cellN && !rain.cellPre);
  assert.equal(fx.drawPipe.primitive.topology, 'triangle-strip');
  assert.equal(fx.mirrorPipe.primitive.topology, 'triangle-strip');
  rain.amount = 1; rain.rate = 60;
  fx.camVel[2] = -55;
  const r = Object.assign(Object.create(Renderer.prototype), {
    _cars: () => null, post: { glass: { glassMetaView: {} } }, main: { ubo: {}, world: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 3200, 1, -2500, 1] },
    textures: { rainOccView: {} }, lights: { ubo: {}, staticBuf: {}, cellBuf: {}, projectors: { depthView: {} } },
    atmo: { cubeView: {} }, shadows: { ubo: {}, arrayView: {}, setResolution(res) { this.res = res; } },
    clouds: { ubo: {}, shadowView: {}, setMode() {} }, vol: { setQuality() {} }, gi: { setTraced() {} },
    ssao: {}, ddgi: { setTier() {} }, mirrors: { setQuality() {} }, ssr: new SSR(), depthView: {}, farDepth: { view: {} },
    outW: 1920, outH: 1080, fovY: 55 * Math.PI / 180, dt: 1 / 60, exposure: 1,
  });
  const app = { ui: { settings }, renderer: r, rainFx: rain, fx };
  let pipe, depth, lastBuffer, draws = 0, dispatches = 0;
  const pass = {
    setPipeline(p) { pipe = p; }, setBindGroup(i, g) { assert.ok(g.entries.every(e => e.resource)); }, end() {},
    dispatchWorkgroups(n) { assert.ok(n > 0 && n <= 65535); },
    dispatchWorkgroupsIndirect(b) { assert.equal(b, rain.fdisp); dispatches++; },
    drawIndirect(b) { assert.equal(b, rain.fdraw); draws++; },
  };
  const enc = { beginComputePass: () => pass, beginRenderPass(d) { depth = d.depthStencilAttachment; return pass; } };
  const budgets = { low: [100000, .45, 1024], medium: [250000, .72, 2048], high: [500000, .92, 2048], ultra: [1000000, 1, 4096] };
  for (const [quality] of SETTINGS_SCHEMA.quality.options) {
    settings.quality = quality;
    for (const tier of quality === 'auto' ? ['high', 'ultra', 'high', 'medium', 'low', 'medium'] : [quality]) {
      app.autoTier = tier;
      const [cap, density, shadow] = budgets[tier];
      for (const [scale] of SETTINGS_SCHEMA.renderScale.options) {
        settings.renderScale = scale;
        assert.equal(configureScale(app), tier);
        const s = sceneScale(app, r.outW, r.outH);
        r.width = Math.round(r.outW * s); r.height = Math.round(r.outH * s);
        applyTier(app, tier);
        assert.equal(r.ssr.enabled, tier !== 'low');
        assert.equal(r.ssr.world, tier === 'high' || tier === 'ultra');
        assert.equal(r.ssr.div, tier === 'ultra' ? 1 : 2);
        assert.equal(r.shadows.res, shadow);
        assert.equal(fx._tierScale, density);
        assert.equal(r.post.motionBlur, tier !== 'low');
        depth = null; draws = dispatches = 0;
        rain.field(enc, r, fx);
        assert.equal(rain._fi[12], cap);
        assert.equal(rain.fieldDrops.size, cap * 32);
        if (lastBuffer?.size === cap * 32) assert.equal(rain.fieldDrops, lastBuffer);
        else if (lastBuffer) assert.ok(lastBuffer.destroyed);
        lastBuffer = rain.fieldDrops;
        assert.ok(rain.drawn > 0 && rain.drawn <= cap);
        assert.equal(dispatches, 1);
        assert.equal(rain._fg.cells.entries.find(e => e.binding === 8).resource.buffer, fx.air.ubo);
        rain.drawPost(enc, {}, r);
        assert.equal(draws, 1);
        assert.equal(pipe.primitive.topology, 'triangle-strip');
        assert.equal(pipe.label, s === 1 ? 'rain-native' : 'rain-post');
        if (s === 1) {
          assert.equal(depth.view, r.depthView);
          assert.equal(depth.depthReadOnly, true);
          assert.equal(pipe.depthStencil.depthCompare, 'greater-equal');
        } else assert.ok(!depth);
      }
    }
  }
  const cells = [rain.cellRec, rain.cellN, rain.cellPre];
  rain.amount = 0; draws = dispatches = 0;
  rain.field(enc, r, fx); rain.drawPost(enc, {}, r);
  assert.equal(draws + dispatches, 0);
  assert.equal(rain.fieldDrops, lastBuffer);
  for (let i = 1; i < 90; i++) rain.field(enc, r, fx);
  assert.ok(lastBuffer.destroyed);
  assert.ok(cells.every(b => b.destroyed));
  assert.equal(rain.fieldDrops, null);
  rain.amount = 1; rain.field(enc, r, fx); rain.drawPost(enc, {}, r);
  assert.equal(draws, 1);
  assert.notEqual(rain.fieldDrops, lastBuffer);
  assert.ok(rain.cellRec && rain.cellN && rain.cellPre && rain.cellRec !== cells[0]);
});

test('a stationary offline pause reuses the canvas, but resize, settings, HDR and online play stay live', () => {
  const gate = new PausedFrames(), size = { w: 1920, h: 1080 }, post = {};
  const app = { ui: { screen: 'pause' }, game: { paused: true, race: {} }, renderer: { post }, online: { active: false } };
  const tick = () => gate.reuse(app, size, 1);
  assert.equal(tick(), false);
  for (let i = 0; i < 600; i++) assert.equal(tick(), true);
  for (const change of [() => gate.invalidate(), () => size.w++, () => { post.outputVersion = 1; }, () => { post.headroom = 2; }]) {
    change();
    for (let i = 0; i < 8; i++) assert.equal(tick(), false);
    assert.equal(tick(), true);
  }
  for (const [obj, key] of [[app, 'freeCam'], [app.online, 'active'], [app.ui, 'online']]) {
    obj[key] = true;
    assert.equal(tick(), false); assert.equal(tick(), false);
    obj[key] = false;
    assert.equal(tick(), false); assert.equal(tick(), true);
  }
  app.ui.screen = 'hud'; app.game.paused = false;
  assert.equal(tick(), false); assert.equal(gate.active, false);
});

test('a full-screen circuit map covers the room and a still garage wakes for every change', () => {
  const frames = new PausedFrames(), ui = { screen: 'browse', page: 'tracks' }, input = { keys: new Set(), pad: {} };
  const camera = { settled: true }, studio = { on: true, camera, model: 1 };
  const app = { ui, studio, input, renderer: { post: {} } };
  const idle = (calm = true) => frames.reuse(app, { w: 1280, h: 720 }, 1, calm);
  assert.ok(idle(false));
  ui.page = 'garage';
  assert.equal(idle(false), false);
  for (const change of [() => {}, () => studio.model++, () => frames.invalidate()]) {
    change();
    for (let i = 0; i < 8; i++) assert.equal(idle(), false);
    assert.ok(idle());
  }
  for (const obj of [input.pad, camera, studio]) {
    const key = obj === input.pad ? 'turn' : obj === camera ? 'settled' : 'slide';
    obj[key] = !obj[key];
    assert.equal(idle(), false);
    obj[key] = !obj[key];
    for (let i = 0; i < 8; i++) idle();
    assert.ok(idle());
  }
  input.keys.add('KeyA');
  assert.equal(idle(), false);
  ui.page = 'tracks'; studio.film = {};
  assert.equal(idle(), false);
});

test('rain alone steps just the GPU splash ring and the volume lasts through the last possible spray parcel', async t => {
  installMockGpu(t);
  const fx = new Particles(), rain = new Rain();
  await fx.init(); await rain.init();
  const r = {
    main: { ubo: {} }, atmo: { irrView: {}, cubeView: {} }, _cars: () => null, exposure: 1, dt: 1 / 20,
    depthView: {}, post: { glass: { glassMetaView: {}, dummyMetaView: {} } },
    lights: { ubo: {}, cellBuf: {}, staticBuf: {}, projectors: { depthView: {} } },
    textures: { rainOccView: {} }, shadows: { ubo: {}, arrayView: {} }, clouds: { ubo: {}, shadowView: {} },
    vol: { enabled: true, groups: [{}], grid: [160, 90, 48], near: .5, far: 180, setSpray() {} },
  };
  let pipe;
  const calls = new Map(), clears = [];
  const enc = { clearBuffer(b, offset, size) { if (b === fx.ctl) clears.push([offset, size]); }, beginComputePass() { return {
    setPipeline(p) { pipe = p.label; }, setBindGroup() {}, end() {},
    dispatchWorkgroups(n) { calls.set(pipe, n); },
  }; } };
  function tick(dt = r.dt) {
    calls.clear(); fx.update(dt); fx.compute(enc, r, rain); fx.volume(enc, r);
  }
  rain.amount = 1; tick();
  assert.equal(calls.get('fx-step'), 8192 / 64);
  assert.equal(calls.get('rain-sim'), 16384 / 64);
  assert.deepEqual([...calls.keys()].filter(k => ['fx-flush', 'fx-ctlNext', 'rain-sim', 'fx-step'].includes(k)),
    ['fx-flush', 'fx-ctlNext', 'rain-sim', 'fx-step']);
  assert.ok(!calls.has('fx-orderPuffs'));
  rain.amount = 0;
  for (let i = 0; i < 29; i++) tick();
  assert.equal(calls.get('fx-step'), 8192 / 64, 'secondary splashes outlast the shower');
  for (let i = 0; i < 36; i++) tick();
  assert.ok(fx.idle && !calls.has('fx-step'));
  rain.amount = 1;
  tick();
  assert.deepEqual(clears, [[16, 8]], 'discard old splash counters on restart');
  assert.equal(calls.has('fx-splat'), false);
  fx.media(0, 0, 0, 0, 0, -40, [0, 0, -1], [0, 1, 0], [1, 0, 0], .4, .3, .8, [1, 1], 8);
  tick();
  assert.equal(calls.get('fx-step'), 8192 / 64 + 1);
  assert.equal(calls.get('fx-splat'), 1);
  assert.ok(!calls.has('fx-orderPuffs'));
  r.mirrors = { renderList: [{ mv: { planes: new Float32Array(20) } }] };
  r.resetHistory = true;
  tick(0);
  r.resetHistory = false;
  assert.ok(calls.has('fx-orderPuffs') && !calls.has('fx-flush'), 'paused camera cut, preserve queued impacts');
  const draws = [], pass = { setPipeline() {}, setBindGroup() {}, drawIndirect(b, offset) { assert.equal(b, fx.ctl); draws.push(offset); } };
  fx.draw(pass, r);
  fx.draw(pass, r, {}, {}, 1);
  assert.deepEqual(draws, [0, 32]);
  tick(0);
  assert.ok(!calls.has('fx-step'));
  r.mirrors.renderList[0].mv.planes[7] = .5;
  tick(0);
  assert.ok(calls.has('fx-orderPuffs') && !calls.has('fx-flush'));
  r.mirrors.renderList.length = 0;
  r.main.viewProjNJ = [1]; r.main.prevViewProjNJ = [0];
  tick(0);
  assert.ok(calls.has('fx-step') && !calls.has('fx-orderPuffs') && !calls.has('fx-flush'));
  r.main.prevViewProjNJ[0] = 1;
  assert.ok(calls.has('fx-splat') && calls.has('fx-resolve'));
  const life = fx.mediaLife;
  tick(0);
  assert.equal(fx.mediaLife, life, 'paused');
  // (the mist's 1.6 s, up to 1.28 times that)
  for (let i = 0; i < 41; i++) tick();
  assert.equal(fx._volOn, true);
  for (let i = 0; i < 4; i++) tick();
  assert.equal(fx._volOn, false);
  assert.equal(fx.sprayData[1], 0);
  assert.equal(calls.has('fx-splat'), false);
  assert.equal(calls.get('fx-step'), 8192 / 64 + 1, 'other particle lifetimes are independent');
  const water = fx.accBuf;
  fx.clear(); tick();
  assert.equal(calls.get('fx-step'), 8192 / 64);
  assert.ok(water.destroyed && !fx.sprayView);

  const emit = q => fx.media(0, 0, 0, 0, 0, -40, [0, 0, -1], [0, 1, 0], [1, 0, 0], .4, .3, .8, q, 8);
  emit([0, 1]); tick();
  const single = fx.accBuf, grid = fx.sprayTex;
  assert.deepEqual([...fx.splatGrid.slice(1, 3)], [1, 0]);
  emit([0, 0, 1]); tick();
  const mixed = fx.accBuf;
  assert.equal(fx.sprayTex, grid, 'only change the temporary buffer');
  assert.ok(single.destroyed && mixed.size > 3.9 * single.size);
  assert.equal(fx.splatGrid[1], 4);
  for (let i = 0; i < 20; i++) tick(0);
  assert.equal(fx.accBuf, mixed, 'frozen water still present');
  for (let i = 0; i < 20; i++) tick();
  assert.ok(mixed.destroyed && fx.accBuf.size === single.size);
  assert.deepEqual([...fx.splatGrid.slice(1, 3)], [1, 1], 'smoke remains');
  r.vol.enabled = false; tick();
  assert.ok(grid.destroyed && !fx.accBuf);
  assert.equal(calls.get('fx-orderPuffs'), 1, 'sprite fallback also sorts without mirrors');
  r.vol.enabled = true; tick();
  assert.ok(fx._volOn && fx.accBuf.size === single.size);
  assert.deepEqual([...fx.splatGrid.slice(1, 3)], [1, 1]);
});

test('particle dispatch covers every live birth across ring wrap, overflow, slow frames and rest', () => {
  const fx = new Particles(), capacity = 131072 - 8192, queue = [];
  fx.head = capacity - 3;
  let time = 0;
  for (let i = 0; i < 1400; i++) {
    const dt = [0, .02, .05, .034, .005][i % 5];
    const n = i === 120 ? capacity + 9 : i % 500 < 45 ? 83 : i % 11;
    time += dt;
    if (n) queue.push([time, n]);
    while (queue.length && time - queue[0][0] > 6.6) queue.shift();
    fx.live = 1; fx.spawn = n; fx._span(dt);
    fx.head = (fx.head + n) % capacity;
    const slots = fx.slots, first = fx.splatGrid[4];
    assert.ok(!(slots % 64 || first % 64) && slots <= capacity && first < capacity);
    const live = Math.min(capacity, queue.reduce((a, v) => a + v[1], 0));
    const offset = (fx.head - live + capacity - first + capacity) % capacity;
    assert.ok(slots === capacity || offset + live <= slots);
  }
  assert.ok(fx.slots < 8192, 'expired births release their range');
});
