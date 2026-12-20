// Run after npm run build. Requires Chrome with WebGPU. All requests stay in the
// test browser. The controlled water inputs replace the weather in this throwaway page.
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { LENS_MAX_TILE } from '../src/render/windscreen.js';

const [file = 'Alpenglow.html', quality = 'high', antiAlias = 'fsr', car = 'redbull_rb17'] = process.argv.slice(2);
const browser = await chromium.launch({ channel: 'chrome', args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'] });
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  const url = 'http://127.0.0.1:8756/';
  await page.route('**/*', (route) => route.request().url() === url
    ? route.fulfill({ path: file, contentType: 'text/html' })
    : route.fulfill({ status: 204 }));
  await page.addInitScript(([quality, antiAlias, car]) => localStorage.setItem('alpenglow.settings.v1', JSON.stringify({
    circuit: 'sarthe', car, quality, antiAlias, motionBlur: antiAlias !== 'taa', weather: 'rain', hdr: false,
  })), [quality, antiAlias, car]);
  await page.goto(url);
  await page.waitForFunction(() => window.__ag?.ready || document.querySelector('.ag-error.on'), null, { timeout: 150000 });
  assert.deepEqual(errors, []);
  const report = await page.evaluate(async () => {
    const a = window.__ag, dev = a.gpu.device, post = a.renderer.post;
    const lens = post.lensWater, glass = post.glass;
    a.devRace(5, 0.3, 'rain', true);
    const g = a.game;
    g.paused = false;
    a.sizeOverride = [960, 540];
    g.race.player.reset(3260, 0, 48);
    // Track both blend paths in this isolated browser. TAA with no blur
    // must copy the scene to avoid baking the water into temporal history.
    const passes = new Set();
    const begin = GPUCommandEncoder.prototype.beginRenderPass;
    GPUCommandEncoder.prototype.beginRenderPass = function (descriptor) {
      if (descriptor.label?.startsWith('water-')) passes.add(descriptor.label);
      return begin.call(this, descriptor);
    };
    const expectLayer = (name) => {
      const path = post.aa === 'taa' && !post.motionBlur ? 'copy' : 'comp';
      if (!passes.has('water-' + path + '-' + name)) throw Error('Missing water pass for ' + name);
    };
    const show = async (mode, steps) => {
      passes.clear();
      g.camera.mode = mode; g.camera.reset();
      for (let i = 0; i < steps; i++) a.tick(1 / 30);
      await dev.queue.onSubmittedWorkDone();
    };
    // Inspect actual fragment outputs. An active simulation with a missing
    // composite or an empty bin list must not pass a visibility check.
    const module = dev.createShaderModule({ code: `
      @group(0) @binding(0) var layer: texture_2d<f32>;
      @group(0) @binding(1) var glazing: texture_2d<f32>;
      @group(0) @binding(2) var<storage, read_write> stats: array<atomic<u32>, 10>;
      @compute @workgroup_size(8,8) fn count(@builtin(global_invocation_id) p: vec3u) {
        let size = textureDimensions(layer);
        if (any(p.xy >= size)) { return; }
        let uv = (vec2f(p.xy) + 0.5) / vec2f(size);
        let gm = textureLoad(glazing, vec2u(uv * vec2f(textureDimensions(glazing))), 0);
        let value = textureLoad(layer, p.xy, 0);
        let zone = select(0u, select(2u, 4u, gm.y < -0.06), gm.a > 0.5);
        atomicAdd(&stats[zone], 1u);
        if (value.a > 0.05) {
          atomicAdd(&stats[zone+1u], 1u);
          atomicAdd(&stats[6], 1u);
          if (distance(uv, vec2f(0.5)) < 0.115) { atomicAdd(&stats[7], 1u); }
          if (dot(value.rgb, vec3f(1)) > 1e-6) { atomicAdd(&stats[8], 1u); }
        }
        if (value.a > 0.7) { atomicAdd(&stats[9], 1u); }
      }` });
    const pipeline = await dev.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'count' } });
    const size = 40, buffer = dev.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const staging = dev.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    async function sample(layer, width, height) {
      const group = dev.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: layer }, { binding: 1, resource: glass.glassMetaView }, { binding: 2, resource: { buffer } },
      ] });
      const enc = dev.createCommandEncoder();
      enc.clearBuffer(buffer);
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline); pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8)); pass.end();
      enc.copyBufferToBuffer(buffer, 0, staging, 0, size); dev.queue.submit([enc.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const [opaque, spill, front, wiped, side, door, wet, middle, lit, dense] = new Uint32Array(staging.getMappedRange());
      staging.unmap();
      return { opaque, spill, front, wiped, side, door, wet, middle, lit, dense };
    }
    const exterior = async () => {
      expectLayer('drops');
      if (!lens.active || !post._gDrops || glass.active) throw Error('No exterior lens water');
      return sample(post.dropsView, post.drops.width, post.drops.height);
    };
    async function read(src) {
      const dst = dev.createBuffer({ size: src.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = dev.createCommandEncoder();
      enc.copyBufferToBuffer(src, 0, dst, 0, src.size); dev.queue.submit([enc.finish()]);
      await dst.mapAsync(GPUMapMode.READ);
      const data = dst.getMappedRange().slice(0);
      dst.unmap(); dst.destroy();
      return data;
    }
    await show(0, 16);
    const hits = new Uint32Array(await read(a.rainFx.impacts)).filter(v => v >>> 26);
    const ages = new Set(hits.map(v => (v >>> 18) & 255)).size;
    const chase = await exterior();
    await show(4, 14);
    const closed = glass.active;
    const cabin = closed ? await sample(glass.view, 960, 540) : await exterior();
    if (closed) {
      expectLayer('glass');
      if (Array.from(passes).some(key => key.endsWith('-drops'))) throw Error('Unexpected interior overlay');
    }
    const mode = lens.mode, overlay = lens.active;
    let open;
    // Only the RB17 has a driver-controlled door. The 499P is also a
    // closed cockpit, with a separate glass mask and no RoadControls.
    if (closed && g.roadControls) {
      g.roadControls.left = 1;
      await show(4, 2);
      open = await sample(glass.view, 960, 540);
    }
    post.lens = false;
    await show(0, 8);
    const returned = await exterior();
    GPUCommandEncoder.prototype.beginRenderPass = begin;
    // Keep only the lens running for 30 seconds of simulated road spray.
    // A saturated pool can look fine on a still while new impacts disappear.
    for (let i = 0; i < 900; i++) {
      lens.set(1, 48, 1 / 30, 'lens', 'stress', 4e-7, 10, 0.003);
      const enc = dev.createCommandEncoder();
      lens.run(enc); dev.queue.submit([enc.finish()]);
      if (!(i % 60)) await dev.queue.onSubmittedWorkDone();
    }
    const drops = new Float32Array(await read(lens.dropsBufs[lens.trailIndex]));
    const maxTile = Math.max(...new Uint32Array(await read(lens.tileCount)));
    const live = drops.filter((v, i) => i % 12 === 6 && v > 0).length;
    const spray = { live, slots: drops.length / 12, maxTile };
    buffer.destroy(); staging.destroy();
    return { chase, closed, cabin, mode, overlay, open, hits: hits.length, ages, spray, returned, aa: post.aa, blur: post.motionBlur, errors: a.gpu.errors.length };
  });
  console.log(JSON.stringify(report));
  assert.deepEqual(errors, []);
  assert.equal(report.errors, 0);
  assert.equal(report.aa, antiAlias);
  assert.ok(report.hits > 0 && report.ages > 1, 'impacts reach the road and persist across frames');
  const { live, slots, maxTile } = report.spray;
  assert.ok(live > 0 && live < slots * 0.9 && maxTile <= LENS_MAX_TILE, 'the lens keeps room for incoming water');
  for (const f of [report.chase, report.returned]) {
    assert.ok(f.wet > 500 && f.lit > 400 && f.middle > 20, 'lens is lit and covers the axis as well as the edges');
    assert.ok(f.dense < f.opaque * 0.16, 'a readable sightline remains');
  }
  if (car === 'redbull_rb17') {
    const f = report.cabin;
    assert.ok(report.closed && !report.overlay, 'the driver sees only water on the glazing');
    assert.ok(f.wiped > 100 && f.door > 50, 'both the front and door windows receive water');
    assert.equal(f.spill, 0, 'the opaque cabin masks the rain');
    assert.ok(report.open, 'RB17 door controls available');
    assert.equal(report.open.spill, 0, 'the moving door keeps its glass mask');
    assert.ok(report.open.side < f.side, 'the near door has rotated away');
  } else if (car === 'ferrari_499p') {
    const f = report.cabin;
    assert.ok(report.closed && !report.overlay, 'the 499P uses the glass layer alone');
    assert.ok(f.wiped > 100 && f.lit > 100, 'the 499P windscreen receives visible rain');
    assert.equal(f.spill, 0, '499P cockpit trim stays dry');
  } else {
    assert.ok(report.overlay && report.mode === 'visor' && report.cabin.lit > 200);
  }
} finally { await browser.close(); }
