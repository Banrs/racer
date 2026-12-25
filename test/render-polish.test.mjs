import test from 'node:test';
import assert from 'node:assert/strict';
import { gpu } from '../src/gpu/device.js';
import { Terrain } from '../src/world/terrain/terrain.js';
import { TERRAIN } from '../src/world/terrain/terraingen.js';
import { ARVENNE } from '../src/world/circuits/arvenne.js';
import { flashRadiance } from '../src/render/lightning.js';
import { Clouds } from '../src/render/clouds.js';
import { Atmosphere } from '../src/render/atmosphere.js';
import { GI } from '../src/render/gi.js';
import { SSR } from '../src/render/ssr.js';
import { Lights } from '../src/render/lights.js';
import { integrateGGX } from '../src/render/reflectance.js';
import { Rain } from '../src/render/rain.js';
import { Particles } from '../src/render/particles.js';
import { Renderer } from '../src/render/renderer.js';
import { applyTier, configureScale, sceneScale } from '../src/render/quality.js';
import { PausedFrames } from '../src/render/paused.js';
import { SETTINGS_SCHEMA } from '../src/ui/settings.js';
import { Post } from '../src/render/post.js';
import { CASCADES, Shadows } from '../src/render/shadows.js';
import { VIEW_FLOATS, V } from '../src/render/common.js';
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
    constructor(desc) { this.label = desc.label; this.size = desc.size; this.width = desc.size[0]; this.height = desc.size[1]; this.destroyed = false; }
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

test('reflection misses share a bounded indirect queue without carrying work across frames or tier changes', async t => {
  installMockGpu(t);
  const d = gpu.device, empty = {};
  Object.assign(d.limits, { maxStorageBuffersPerShaderStage: 9, maxStorageBufferBindingSize: 128 << 20, maxComputeWorkgroupsPerDimension: 65535 });
  const ssr = new SSR();
  await ssr.init();
  const resize = (w, h) => ssr.resize(w, h, empty, empty, empty, empty, empty, [empty, empty], [empty, empty]);
  const calls = [];
  let label = '';
  const pass = {
    setPipeline(p) { label = p.label; }, setBindGroup() {}, end() {},
    dispatchWorkgroups(...args) { if (label.startsWith('ssr-')) calls.push([label, ...args]); },
    dispatchWorkgroupsIndirect(b, offset) { assert.equal(b, ssr.rayQueue); calls.push([label, offset]); },
  };
  const enc = {
    clearBuffer(b, offset, bytes) { assert.equal(b, ssr.rayQueue); calls.push(['reset', offset, bytes]); },
    beginComputePass() { return pass; }, copyTextureToTexture() {},
  };
  resize(1921, 1081);
  ssr.gWorld = {};
  for (const i of [0, 1]) {
    calls.length = 0;
    ssr.run(enc, i, !i);
    assert.equal(ssr.rayQueue.size, 16 + 961 * 541 * 48);
    assert.deepEqual(calls.slice(0, 4), [
      ['reset', 0, 16], ['ssr-screen', 121, 68], ['ssr-dispatch', 1], ['ssr-world', 0],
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
  assert.deepEqual(calls[0], ['ssr-trace', 121, 68]);
  ssr.world = true;
  ssr.shareRough = 0.25;
  ssr.setQuality(true, 1);
  calls.length = 0;
  ssr.run(enc, 1, false);
  assert.deepEqual(calls[1], ['ssr-screen', 121, 68]);
  const full = ssr.rayQueue;
  assert.equal(full.size, 16 + 1921 * 1081 * 48);
  resize(3840, 2160);
  assert.ok(full.destroyed);
  calls.length = 0;
  ssr.run(enc, 1, false);
  assert.equal(ssr.rayQueue, null);
  assert.deepEqual(calls[0], ['ssr-trace', 240, 135]);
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
  assert.equal(words.length, 12 + 20 * 24);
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
  assert.equal(words[9], 3);
  assert.deepEqual([words[15], words[39], words[63]], [1, 3, 4]);
  assert.equal(words[0], 6);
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

test('cloud tracing covers odd targets, alternates the High checkerboard and seeds cuts at full detail', t => {
  installMockGpu(t);
  const clouds = new Clouds();
  clouds.size = [801, 451];
  const step = (reset = false) => {
    clouds.prepare([0, 2, 0], [0, 1, 0], 1 / 60, 1, reset);
    return [...clouds.dims.slice(2), ...clouds.data.slice(8, 10)];
  };
  assert.deepEqual(step(true), [801, 451, 0, 0]);
  assert.deepEqual(step(), [401, 451, 0, 0]);
  assert.deepEqual(step(), [401, 451, 1, 0]);
  clouds.setMode('medium');
  const phases = new Set();
  for (let i = 0; i < 4; ++i) {
    const [w, h, x, y] = step();
    assert.deepEqual([w, h], [401, 226]);
    phases.add(x + 2 * y);
  }
  assert.deepEqual(phases, new Set([0, 1, 2, 3]));
  clouds.setMode('ultra');
  assert.deepEqual(step(), [801, 451, 0, 0]);
  assert.deepEqual(step(), [801, 451, 0, 0]);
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
  const events = [];
  atmo.onSky = () => events.push('onSky');
  const encoder = {
    beginRenderPass(desc) {
      events.push(desc.label);
      return { setPipeline() {}, setBindGroup() {}, draw() {}, end() {} };
    },
  };

  // Frame 1: seeds clear-sky irrCube (6 face + 18 down + 6 irr) before onSky, then full 6-face probe (66 passes).
  atmo.update(encoder, [0, 0.5, -0.866], 10, true);
  const onSkyIdx = events.indexOf('onSky');
  assert.ok(onSkyIdx > 0, 'onSky must run after sky-view and irrCube seed');
  const beforeSky = events.slice(0, onSkyIdx);
  const afterSky = events.slice(onSkyIdx + 1);
  assert.equal(beforeSky.filter((e) => e === 'probe-face').length, 6);
  assert.equal(beforeSky.filter((e) => e === 'probe-down').length, 18);
  assert.equal(beforeSky.filter((e) => e === 'probe-irr').length, 6);
  assert.equal(afterSky.length, 66);

  // Frame 2 (steady state): no seed before onSky; only 1 cubemap face (11 probe passes) after onSky.
  events.length = 0;
  atmo.update(encoder, [0, 0.501, -0.865], 10.5, false);
  const onSkyIdx2 = events.indexOf('onSky');
  assert.deepEqual(events.slice(0, onSkyIdx2), ['atmo-sky']);
  const probe2 = events.slice(onSkyIdx2 + 1);
  assert.equal(probe2.length, 11);
  assert.equal(probe2.filter((e) => e === 'probe-face').length, 1);
  assert.equal(probe2.filter((e) => e === 'probe-down').length, 4);
  assert.equal(probe2.filter((e) => e === 'probe-prefilter').length, 5);
  assert.equal(probe2.filter((e) => e === 'probe-irr').length, 1);
  assert.equal(atmo._probeFace, 1);

  // Explicit reset triggers a full 6-face probe rebuild without re-seeding irrCube when sun didn't jump.
  events.length = 0;
  atmo.update(encoder, [0, 0.501, -0.865], 10.5, true);
  const onSkyIdx3 = events.indexOf('onSky');
  assert.deepEqual(events.slice(0, onSkyIdx3), ['atmo-sky']);
  assert.equal(events.slice(onSkyIdx3 + 1).length, 66);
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
  gi.resize(1920, 1080, dummy, dummy, dummy, dummy, [dummy, dummy], [dummy, dummy]);
  ssr.resize(1920, 1080, dummy, dummy, dummy, dummy, dummy, [dummy, dummy], [dummy, dummy]);
  assert.equal(ssr.view, ssr._dummyView);

  // Probe-mode GI allocates only 2 targets (final + spec). Reflections: the depth pyramid, the half-resolution rays'
  // three, the lacquer's two and the finished picture; at full resolution the rays' own target is the picture.
  assert.equal(ssr.setQuality(true, 2), true);
  assert.equal(gi.textures.length, 2);
  assert.equal(ssr.textures.length, 7);
  const half = [...ssr.textures];
  ssr.setQuality(true, 1);
  assert.ok(half.every((tex) => tex.destroyed));
  assert.equal(ssr.textures.length, 6);
  ssr.setQuality(true, 2);
  assert.notEqual(gi.view, gi._dummyView);
  assert.notEqual(ssr.view, ssr._dummyView);

  // With the cars traced: the old targets go, and the rays' target, SVGF's eight and the two finished pictures come.
  const prevProbe = [...gi.textures];
  assert.equal(gi.setTraced(true, false), true);
  assert.ok(prevProbe.every((tex) => tex.destroyed), 'switching to traced mode destroys prior probe targets');
  assert.equal(gi.textures.length, 11);

  // Back to the probes alone: the two finished pictures.
  const prevUltra = [...gi.textures];
  assert.equal(gi.setTraced(false, true), true);
  assert.ok(prevUltra.every((tex) => tex.destroyed), 'switching back to the probes destroys the denoiser targets');
  assert.equal(gi.textures.length, 2);

  // Disable SSR again: its targets are destroyed and the 1x1 dummy view is restored.
  const prevAllocated = [...ssr.textures];
  assert.equal(ssr.setQuality(false, 2), true);
  assert.ok(prevAllocated.every((tex) => tex.destroyed), 'all disabled targets must be destroyed');
  assert.equal(ssr.view, ssr._dummyView);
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

test('Auto scale steps reuse display targets and rebind scene inputs, even across Native AA', async (t) => {
  installMockGpu(t);
  const p = new Post(), view = {};
  await p.init({ ubo: {} });
  const resize = (w, h, scale) => p.resize(w, h, view, {}, {}, {}, Math.round(w * scale), Math.round(h * scale), {});
  resize(1920, 1080, 1);
  const display = [...p.textures, p.glass.tex, ...p.fsr.outputTextures];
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

test('Post picks the resolve kernel for the sizes and releases what a new display size replaces', async (t) => {
  installMockGpu(t);
  const p = new Post();
  const d = {};
  await p.init({ ubo: d });
  p.resize(1920, 1080, d, d, d, d, 960, 540, d);
  assert.equal(p.fsr.rw, 960);
  assert.equal(p.fsr.dw, 1920);
  assert.equal(p.fsr.pAccum, p.fsr.pUpscale);
  const old = [...p.textures, ...p.fsr.textures], vel = p.velHistViews;

  // Native AA uses a single kernel per frame, even immediately after a
  // reset. In tap order a negative jitter reverses the corresponding axis.
  p.resize(1280, 720, d, d, d, d, 1280, 720, d);
  const fsr = p.fsr;
  assert.notEqual(p.velHistViews, vel);
  assert.ok(old.length && old.every((r) => r.destroyed));
  assert.equal(fsr.pAccum, fsr.pNative);
  assert.notEqual(fsr.pNative, fsr.pUpscale);
  assert.equal(fsr.pReactivity, fsr.pReactNative);
  assert.equal(fsr.newLocks, null);
  assert.equal(fsr.v.instab, null);
  assert.ok(fsr.groups.every(g => !g.instab));
  for (const x of [0, -0.375, 0.25]) for (const y of [0.125, -0.25]) {
    fsr.update(0.05, 8, true, 2 * x / 1280, -2 * y / 720);
    for (let i = 0; i < 9; i++) {
      const d2 = (i % 3 - 1 - Math.abs(x)) ** 2 + (Math.floor(i / 3) - 1 - Math.abs(y)) ** 2;
      const t = Math.min(d2, 4);
      const weight = ((5 * (0.4 * t - 1)) ** 2 - 9) / 16 * (1 - 0.25 * t) ** 2;
      assert.ok(Math.abs(fsr.u[16 + i * 2] - weight) < 1e-6);
      assert.ok(Math.abs(fsr.u[17 + i * 2] - Math.exp(-2.3 * d2)) < 1e-6);
    }
  }
  p.resize(1280, 720, d, d, d, d, 1280, 716, d);
  assert.equal(fsr.pAccum, fsr.pUpscale);
  assert.equal(fsr.pReactivity, fsr.pReact);
  assert.ok(fsr.newLocks && fsr.v.instab);
  assert.ok(fsr.groups.every(g => g.instab));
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
  p.resize(1279, 719, {}, {}, {}, depth);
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
  assert.deepEqual(passes.slice(passes.indexOf('exposure') - 1), [p.srcViews[0], 'exposure', ...p.bloomViews, 'tone-grid', target]);
  assert.deepEqual(p.bloom.map((tex) => tex.width), [639, 319, 159, 79, 39, 19]);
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
  gpu.device.queue.writeBuffer = (b, offset, a) => { if (b?.label === 'fx-ctl' || b?.label === 'rain-field-draw') commands.set(b.label, a[0]); };
  await rain.init();
  await fx.init();
  assert.equal(commands.get('fx-ctl'), 4);
  assert.equal(commands.get('rain-field-draw'), 4);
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
        assert.equal(rain.fieldDrops.size, cap * 48);
        if (lastBuffer?.size === cap * 48) assert.equal(rain.fieldDrops, lastBuffer);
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
  rain.amount = 0; draws = dispatches = 0;
  rain.field(enc, r, fx); rain.drawPost(enc, {}, r);
  assert.equal(draws + dispatches, 0);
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

test('rain alone steps just the GPU splash ring and the volume lasts through the last possible spray parcel', async t => {
  installMockGpu(t);
  const fx = new Particles(), rain = new Rain();
  await fx.init(); await rain.init();
  const r = {
    main: { ubo: {} }, atmo: { irrView: {} }, lights: { projectors: {} }, _cars: () => null,
    textures: {}, shadows: {}, clouds: {}, exposure: 1, dt: 1 / 20, post: {},
    vol: { enabled: true, groups: [{}], grid: [160, 90, 48], near: .5, far: 180, setSpray() {} },
  };
  let pipe;
  const calls = new Map();
  const enc = { clearBuffer() {}, beginComputePass() { return {
    setPipeline(p) { pipe = p.label; }, setBindGroup() {}, end() {},
    dispatchWorkgroups(n) { calls.set(pipe, n); },
  }; } };
  function tick(dt = r.dt) {
    calls.clear(); fx.update(dt); fx.compute(enc, r, rain); fx.volume(enc, r);
  }
  rain.amount = 1; tick();
  assert.equal(calls.get('fx-step'), 8192 / 64);
  assert.equal(calls.get('rain-sim'), 16384 / 64);
  assert.equal(calls.has('fx-splat'), false);
  fx.media(0, 0, 0, 0, 0, -40, [0, 0, -1], [0, 1, 0], [1, 0, 0], .4, .3, .8, [1, 1], 8);
  tick();
  assert.equal(calls.get('fx-step'), 131072 / 64);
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
  assert.equal(calls.get('fx-step'), 131072 / 64, 'other particle lifetimes are independent');
  fx.clear(); tick();
  assert.equal(calls.get('fx-step'), 8192 / 64);
});
