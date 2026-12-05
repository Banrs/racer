import test from 'node:test';
import assert from 'node:assert/strict';
import { gpu } from '../src/gpu/device.js';
import { Atmosphere } from '../src/render/atmosphere.js';
import { GI } from '../src/render/gi.js';
import { SSR } from '../src/render/ssr.js';
import { Lights } from '../src/render/lights.js';

function installMockGpu(t) {
  const prev = {
    device: gpu.device,
    GPUTextureUsage: globalThis.GPUTextureUsage,
    GPUBufferUsage: globalThis.GPUBufferUsage,
    GPUBuffer: globalThis.GPUBuffer,
    GPUTexture: globalThis.GPUTexture,
  };
  globalThis.GPUTextureUsage = { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
  globalThis.GPUBufferUsage = { COPY_SRC: 1, COPY_DST: 2, INDEX: 4, VERTEX: 8, UNIFORM: 16, STORAGE: 32 };
  class MockBuffer {
    constructor(desc) { this.label = desc.label; this.size = desc.size; this.destroyed = false; }
    getMappedRange() { return new ArrayBuffer(this.size); }
    unmap() {}
    destroy() { this.destroyed = true; }
  }
  class MockTexture {
    constructor(desc) { this.label = desc.label; this.size = desc.size; this.destroyed = false; }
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
    createRenderPipelineAsync: async () => pipeline,
    createComputePipelineAsync: async () => pipeline,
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
  });
  return { createdTextures, createdBuffers };
}

test('Atmosphere seeds irrCube before onSky on boot and time-slices 1 probe face per steady frame', async (t) => {
  installMockGpu(t);
  const atmo = new Atmosphere();
  await atmo.init();
  const events = [];
  atmo.onSky = () => events.push('onSky');
  const encoder = {
    beginRenderPass(desc) {
      events.push(desc.label);
      return { setPipeline() {}, setBindGroup() {}, draw() {}, end() {} };
    },
  };

  // Frame 1: seeds clear-sky irrCube (6 face + 18 down + 6 irr) before onSky, then full 6-face probe (72 passes).
  atmo.update(encoder, [0, 0.5, -0.866], 10, true);
  const onSkyIdx = events.indexOf('onSky');
  assert.ok(onSkyIdx > 0, 'onSky must run after sky-view and irrCube seed');
  const beforeSky = events.slice(0, onSkyIdx);
  const afterSky = events.slice(onSkyIdx + 1);
  assert.equal(beforeSky.filter((e) => e === 'probe-face').length, 6);
  assert.equal(beforeSky.filter((e) => e === 'probe-down').length, 18);
  assert.equal(beforeSky.filter((e) => e === 'probe-irr').length, 6);
  assert.equal(afterSky.length, 72);

  // Frame 2 (steady state): no seed before onSky; only 1 cubemap face (12 probe passes) after onSky.
  events.length = 0;
  atmo.update(encoder, [0, 0.501, -0.865], 10.5, false);
  const onSkyIdx2 = events.indexOf('onSky');
  assert.deepEqual(events.slice(0, onSkyIdx2), ['atmo-sky']);
  const probe2 = events.slice(onSkyIdx2 + 1);
  assert.equal(probe2.length, 12);
  assert.equal(probe2.filter((e) => e === 'probe-face').length, 1);
  assert.equal(probe2.filter((e) => e === 'probe-down').length, 4);
  assert.equal(probe2.filter((e) => e === 'probe-prefilter').length, 5);
  assert.equal(probe2.filter((e) => e === 'probe-irr').length, 1);
  assert.equal(probe2.filter((e) => e === 'probe-irr-sky').length, 1);
  assert.equal(atmo._probeFace, 1);

  // Explicit reset triggers a full 6-face probe rebuild without re-seeding irrCube when sun didn't jump.
  events.length = 0;
  atmo.update(encoder, [0, 0.501, -0.865], 10.5, true);
  const onSkyIdx3 = events.indexOf('onSky');
  assert.deepEqual(events.slice(0, onSkyIdx3), ['atmo-sky']);
  assert.equal(events.slice(onSkyIdx3 + 1).length, 72);
  assert.equal(atmo._probeFace, 0);
});

test('GI and SSR lazy-allocate targets only when enabled and expose 1x1 dummy views when disabled', async (t) => {
  const { createdTextures } = installMockGpu(t);
  const gi = new GI();
  const ssr = new SSR();
  await Promise.all([gi.init(), ssr.init()]);
  assert.equal(createdTextures.length, 2, 'only two 1x1 dummy textures allocated at init');

  // Disable before first resize (simulating Low preset boot): zero full-res targets allocated.
  gi.setEnabled(false);
  ssr.setQuality(false, 2);
  const dummy = {};
  gi.resize(1920, 1080, dummy, dummy, dummy, dummy, [dummy, dummy], [dummy, dummy]);
  ssr.resize(1920, 1080, dummy, dummy, dummy, dummy, dummy, [dummy, dummy], [dummy, dummy]);
  assert.equal(createdTextures.length, 2);
  assert.equal(gi.view, gi._dummyView);
  assert.equal(ssr.view, ssr._dummyView);

  // Enable both: probe-mode GI allocates only 2 targets (final + spec); SSR allocates 4.
  assert.equal(gi.setEnabled(true), true);
  assert.equal(ssr.setQuality(true, 2), true);
  assert.equal(gi.textures.length, 2);
  assert.equal(ssr.textures.length, 4);
  assert.notEqual(gi.view, gi._dummyView);
  assert.notEqual(ssr.view, ssr._dummyView);

  // Switch GI to Ultra SVGF traced mode: destroys probe targets and allocates full 9-texture SVGF ping-pong set.
  const prevProbe = [...gi.textures];
  assert.equal(gi.setTraced(true), true);
  assert.ok(prevProbe.every((tex) => tex.destroyed), 'switching to traced mode destroys prior probe targets');
  assert.equal(gi.textures.length, 9);
  assert.equal(gi.specView, gi._dummyView);

  // Switch GI back to probe mode: destroys Ultra targets and returns to compact 2-texture allocation.
  const prevUltra = [...gi.textures];
  assert.equal(gi.setTraced(false), true);
  assert.ok(prevUltra.every((tex) => tex.destroyed), 'switching back to probe mode destroys Ultra SVGF targets');
  assert.equal(gi.textures.length, 2);

  // Disable again: all allocated targets are destroyed and 1x1 dummy views are restored.
  const prevAllocated = [...gi.textures, ...ssr.textures];
  assert.equal(gi.setEnabled(false), true);
  assert.equal(ssr.setQuality(false, 2), true);
  assert.ok(prevAllocated.every((tex) => tex.destroyed), 'all disabled targets must be destroyed');
  assert.equal(gi.view, gi._dummyView);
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
