// Run after npm run build. Requires Chrome with WebGPU. The controlled water inputs replace the weather in this throwaway page.
import assert from 'node:assert/strict';
import { openGame } from './gamepage.mjs';
import { LENS_MAX_TILE } from '../src/render/windscreen.js';

const [file = 'Alpenglow.html', quality = 'high', car = 'redbull_rb17'] = process.argv.slice(2);
const { browser, page, errors } = await openGame({ file, onTrack: true,
  settings: { circuit: 'sarthe', weather: 'rain', car, quality, motionBlur: true } });
try {
  const report = await page.evaluate(async () => {
    const a = window.__ag, dev = a.gpu.device, post = a.renderer.post;
    const lens = post.lensWater, glass = post.glass;
    a.devRace(5, 0.3, 'rain', true);
    const g = a.game;
    g.paused = false;
    a.sizeOverride = [960, 540];
    g.race.player.reset(3260, 0, 48);
    const passes = new Set();
    // Both water targets are borrowed. Sample them in the command stream
    // before compositing, while they still hold water instead of bloom.
    let capture = false, layer = null, measured = null;
    const begin = GPUCommandEncoder.prototype.beginRenderPass;
    GPUCommandEncoder.prototype.beginRenderPass = function (descriptor) {
      const label = descriptor.label;
      if (capture && (label === 'glass-water' || label === 'lens-water')) layer = descriptor.colorAttachments[0].view;
      if (label?.startsWith('water-comp-')) {
        passes.add(label);
        if (capture && layer) {
          measure(this, layer);
          measured = label;
          layer = null;
        }
      }
      return begin.call(this, descriptor);
    };
    const expectLayer = (name) => {
      if (!passes.has('water-comp-' + name)) throw Error('Missing water pass for ' + name);
    };
    const show = async (mode, steps) => {
      passes.clear(); measured = layer = null;
      g.camera.mode = mode; g.camera.reset();
      for (let i = 0; i < steps; i++) {
        capture = i === steps - 1;
        a.tick(1 / 30);
      }
      capture = false;
      await dev.queue.onSubmittedWorkDone();
    };
    // Inspect actual fragment outputs. An active simulation with a missing
    // composite or an empty bin list must not pass a visibility check.
    const module = dev.createShaderModule({ code: `
      @group(0) @binding(0) var layer: texture_2d<f32>;
      @group(0) @binding(1) var glazing: texture_2d<f32>;
      @group(0) @binding(2) var<storage, read_write> stats: array<atomic<u32>, 11>;
      @group(0) @binding(3) var sceneDepth: texture_depth_2d;
      @compute @workgroup_size(8,8) fn count(@builtin(global_invocation_id) p: vec3u) {
        let size = textureDimensions(layer);
        if (any(p.xy >= size)) { return; }
        let uv = (vec2f(p.xy) + 0.5) / vec2f(size);
        let gm = textureLoad(glazing, vec2u(uv * vec2f(textureDimensions(glazing))), 0);
        let value = textureLoad(layer, p.xy, 0);
        // The 296 GT3's opaque sun strip follows its glazing within a few mm.
        if (gm.a > 0.5 && uv.y < 0.4) {
          let z = textureLoad(sceneDepth, vec2u(uv * vec2f(textureDimensions(sceneDepth))), 0);
          if (z * (gm.z + 0.008) > ${a.renderer.main.near}) { atomicAdd(&stats[10], 1u); }
        }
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
    const size = 44, buffer = dev.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const staging = dev.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    function measure(enc, layer) {
      const group = dev.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: layer }, { binding: 1, resource: glass.glassMetaView }, { binding: 2, resource: { buffer } },
        { binding: 3, resource: a.renderer.depthView },
      ] });
      enc.clearBuffer(buffer);
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline); pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(post.outW / 8), Math.ceil(post.outH / 8)); pass.end();
      enc.copyBufferToBuffer(buffer, 0, staging, 0, size);
    }
    async function sample(name) {
      if (measured !== 'water-comp-' + name) throw Error('No current water layer for ' + name);
      await staging.mapAsync(GPUMapMode.READ);
      const [opaque, spill, front, wiped, side, door, wet, middle, lit, dense, trim] = new Uint32Array(staging.getMappedRange());
      staging.unmap();
      return { opaque, spill, front, wiped, side, door, wet, middle, lit, dense, trim };
    }
    const exterior = async () => {
      expectLayer('drops');
      if (!lens.active || !lens.gDrops || glass.active) throw Error('No exterior lens water');
      return sample('drops');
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
    await show(3, 16);        // (the chase view's lens is dry)
    const hits = new Uint32Array(await read(a.rainFx.impacts)).filter(v => v >>> 26);
    const ages = new Set(hits.map(v => (v >>> 18) & 255)).size;
    const onboard = await exterior();
    await show(4, 14);
    const closed = glass.active;
    const cabin = closed ? await sample('glass') : await exterior();
    if (closed) {
      expectLayer('glass');
      if (Array.from(passes).some(key => key.endsWith('-drops'))) throw Error('Unexpected interior overlay');
    }
    const mode = lens.mode, overlay = lens.active;
    let open;
    // Only the RB17 has a driver-controlled door.
    if (closed && g.roadControls) {
      g.roadControls.left = 1;
      await show(4, 2);
      open = await sample('glass');
    }
    post.lens = false;
    await show(3, 8);
    const returned = await exterior();
    GPUCommandEncoder.prototype.beginRenderPass = begin;
    // Keep only the lens running for 30 seconds of simulated road spray.
    // A saturated pool can look fine on a still while new impacts disappear.
    lens.setPlume(null);
    for (let i = 0; i < 900; i++) {
      lens.set(1, 48, 1 / 30, 'lens', 'stress', 4e-7, 10, 0.003);
      const enc = dev.createCommandEncoder();
      lens._stepSim(enc); dev.queue.submit([enc.finish()]);
      if (!(i % 60)) await dev.queue.onSubmittedWorkDone();
    }
    const drops = new Float32Array(await read(lens.dropsBufs[lens.trailIndex]));
    const maxTile = Math.max(...new Uint32Array(await read(lens.tileCount)));
    const live = drops.filter((v, i) => i % 12 === 6 && v > 0).length;
    const spray = { live, slots: drops.length / 12, maxTile };
    buffer.destroy(); staging.destroy();
    return { onboard, closed, cabin, mode, overlay, open, hits: hits.length, ages, spray, returned, blur: post.motionBlur, errors: a.gpu.errors.length };
  });
  console.log(JSON.stringify(report));
  assert.deepEqual(errors, []);
  assert.equal(report.errors, 0);
  assert.ok(report.hits > 0 && report.ages > 1, 'impacts reach the road and persist across frames');
  const { live, slots, maxTile } = report.spray;
  assert.ok(live > 0 && live < slots * 0.9 && maxTile <= LENS_MAX_TILE, 'the lens keeps room for incoming water');
  for (const f of [report.onboard, report.returned]) {
    assert.ok(f.wet > 500 && f.lit > 400 && f.middle > 20, 'lens is lit and covers the axis as well as the edges');
    assert.ok(f.dense < f.opaque * 0.16, 'a readable sightline remains');
  }
  const f = report.cabin;
  if (car === 'ferrari_sf26') {
    assert.ok(report.overlay && report.mode === 'visor' && f.lit > 200);
  } else {
    assert.ok(report.closed && !report.overlay, 'the driver sees only water on the glazing');
    assert.ok(f.wiped > 100 && f.lit > 100, 'the windscreen receives visible rain');
    assert.equal(f.spill, 0, 'the opaque cabin masks the rain');
    if (car === 'ferrari_296gt3') assert.equal(f.trim, 0, 'the opaque sun strip stays dry');
    if (car === 'redbull_rb17') {
      assert.ok(f.door > 50, 'the door windows receive water');
      assert.ok(report.open, 'RB17 door controls available');
      assert.equal(report.open.spill, 0, 'the moving door keeps its glass mask');
      assert.ok(report.open.side < f.side, 'the near door has rotated away');
    }
  }
} finally { await browser.close(); }
