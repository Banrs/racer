// Run after npm run build. Requires Chrome with WebGPU. All requests stay in the
// test browser. The controlled water inputs replace the weather in this throwaway page.
import assert from 'node:assert/strict';
import { chromium } from 'playwright';

const [file = 'Alpenglow.html', quality = 'high'] = process.argv.slice(2);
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
  await page.addInitScript((quality) => localStorage.setItem('alpenglow.settings.v1', JSON.stringify({
    circuit: 'sarthe', car: 'redbull_rb17', quality, weather: 'rain', hdr: false,
  })), quality);
  await page.goto(url);
  await page.waitForFunction(() => window.__ag?.ready || document.querySelector('.ag-error.on'), null, { timeout: 150000 });
  assert.deepEqual(errors, []);
  const test = await page.evaluate(async () => {
    const a = window.__ag, dev = a.gpu.device, b = a.renderer.post.glass;
    a.devRace(5, 0.3, 'rain', true);
    a.game.paused = false;
    a.game.camera.mode = 4;
    a.game.camera.reset();
    a.game.roadControls.wiperMode = 2;
    a.sizeOverride = [960, 540];
    for (let i = 0; i < 8; i++) a.tick(1 / 30);
    const overlay = a.renderer.post.lensWater.active;
    if (!b.active || !b._glassDrawn || overlay) throw Error('Expected only pane water in the RB17');
    const read = async (src, size = src.size) => {
      const staging = dev.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const e = dev.createCommandEncoder();
      e.copyBufferToBuffer(src, 0, staging, 0, size);
      dev.queue.submit([e.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const result = new Float32Array(staging.getMappedRange().slice(0));
      staging.unmap(); staging.destroy();
      return result;
    };
    const u = b.u;
    const step = (p = 0, q = 0, reset = false, release = 0, reach = null) => {
      u.fill(0, 44);
      u[52] = u[54] = u[14] * u[18]; u[53] = u[55] = u[14];
      if (reach) u.set(reach, 52);
      u[2] = 0; u[4] = 1 / 60; u[5] = u[6] = u[7] = 0;
      u[15] = Number(p !== q); u[16] = p; u[17] = q; u[19] = (q - p) * 60;
      u[32] = p; u[33] = -Math.sign(q - p);
      u[36] = u[37] = u[40] = u[41] = 0;
      u[38] = release; u[39] = Number(reset);
      const e = dev.createCommandEncoder();
      b._stepSim(e);
      dev.queue.submit([e.finish()]);
    };
    const drops = () => b.dropsBufs[b._trailFlip];
    const probe = dev.createBuffer({ size: 512 * 512 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const mod = dev.createShaderModule({ code: `
      @group(0) @binding(0) var wet: texture_2d<f32>;
      @group(0) @binding(1) var<storage,read_write> outDepth: array<f32>;
      @compute @workgroup_size(8,8) fn samplePane(@builtin(global_invocation_id) p:vec3u) {
        outDepth[p.x + p.y * 512u] = textureLoad(wet, p.xy, 0).a;
      }` });
    const pipeline = await dev.createComputePipelineAsync({ layout: 'auto', compute: { module: mod, entryPoint: 'samplePane' } });
    const film = async () => {
      const g = dev.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: b.trailViews[b._trailFlip] }, { binding: 1, resource: { buffer: probe } },
      ] });
      const e = dev.createCommandEncoder(), c = e.beginComputePass();
      c.setPipeline(pipeline); c.setBindGroup(0, g); c.dispatchWorkgroups(64, 64); c.end();
      dev.queue.submit([e.finish()]);
      const data = await read(probe);
      let sum = 0, m = 0;
      for (let i = 0; i < data.length; i++) { sum += data[i]; m += data[i] * (i >> 9); }
      return { volume: sum * 1e6 * u[0] * u[1] / data.length, y: sum ? m / sum : 0 };
    };
    const load = (cells) => cells.reduce((total, x, i) => total + (i % 4 === 0 ? x : 0), 0);

    // A dry pass and a dry reversal must create no water.
    step(0, 0, true);
    step(0, 0.04);
    step(0.04, 0, false, 0.84);
    const dry = load(await read(b.blade)) + (await film()).volume;
    // Sweep through one 2 mm bead. Its full spherical-cap volume reaches the rubber.
    const x = u[12] + 0.009 / u[0], y = u[13] + 0.46 / u[1];
    dev.queue.writeBuffer(drops(), 0, new Float32Array([x, y, x, y, 0, 0, 0.002, 1, 0, 0.5, 0, 0]));
    step(0, 0.04);
    const caught = load(await read(b.blade));
    step(0.04, 0, false, 0.84);
    const left = load(await read(b.blade));
    const start = await film();
    for (let i = 0; i < 12; i++) step();
    const drained = await film();

    // A known amount at the outer end must leave as travelling beads.
    step(0, 0, true);
    dev.queue.writeBuffer(b.blade, 63 * 16, new Float32Array([72, 0.35, 0, 0]));
    step(0, 0.04);
    const tip = await read(b.blade), caps = await read(drops());
    let emitted = 0, outside = 0;
    for (let i = 0; i < caps.length; i += 12) {
      const r = caps[i + 6];
      if (r <= 0) continue;
      emitted += 1.525 * (1000 * r) ** 3;
      if (Math.hypot((caps[i] - u[12]) * u[0], (caps[i + 1] - u[13]) * u[1]) > u[14]) outside++;
    }
    // A chain of overlapping caps must neither duplicate nor lose its middle member.
    step(0, 0, true);
    for (let i = 0; i < 3; i++) {
      const px = x + i * 0.0014;
      dev.queue.writeBuffer(drops(), i * 48, new Float32Array([px, y, px, y, 0, 0, 0.001, 1, 0, 0.5, 0, 0]));
    }
    step(); step();
    const merged = await read(drops(), 3 * 48);
    const mergedVolume = [6, 18, 30].reduce((v, i) => v + (merged[i] * 1000) ** 3, 0);
    // Traverse the last six degrees in a single frame. The tip shortens
    // as it rolls over the shoulder. It should catch the first drop but
    // miss a second at the same radius close to the stop.
    step(0, 0, true);
    const rig = a.game.carModels[a.game.race.playerIndex].wiper;
    const deg = Math.PI / 180, at = (d) => rig.reach[Math.round(d * deg / rig.max * (rig.cols - 1))];
    const marks = [[27, .775], [31.8, .775], [31.5, .746], [33, .6]];
    for (const [i, [angle, radius]] of marks.entries()) {
      const x = u[12] + radius * Math.sin(angle * deg) / u[0];
      const y = u[13] + radius * Math.cos(angle * deg) / u[1];
      dev.queue.writeBuffer(drops(), i * 48, new Float32Array([x, y, x, y, 0, 0, .001, 1, 0, .5, 0, 0]));
    }
    u[14] = at(32)[1]; u[18] = at(32)[0] / u[14];
    step(26 * deg, 32 * deg, false, 0, [...at(26), ...at(29)]);
    const after = await read(drops(), 4 * 48);
    const removed = marks.map((_, i) => after[i * 12 + 6] === 0);

    // Inject one second of incident rain onto a fresh pane. Compare the
    // actual GPU caps and excess film with the independently integrated inlet.
    const area = u[0] * u[1];
    const fill = async (speed) => {
      b.rain.reset();
      b.rain.integrate(b.bins, 10, area, speed * 0.38, 0.925, 1);
      const { events, resolvedVolume, fineVolume } = b.rain;
      u[2] = u[7] = u[15] = u[38] = 0;
      u[39] = 1;
      u[44] = events; u[45] = resolvedVolume;
      u[46] = fineVolume / (1000 * area); u[47] = 0.003;
      const e = dev.createCommandEncoder();
      b._stepSim(e);
      dev.queue.submit([e.finish()]);
      const records = await read(drops()), diameters = [];
      let water = 0;
      for (let i = 6; i < records.length; i += 12) {
        const r = records[i] * 1000;
        if (r <= 0) continue;
        water += 1.525 * r ** 3;
        diameters.push(2 * r);
      }
      diameters.sort((a, b) => a - b);
      const tiles = new Uint32Array((await read(b.tileCount)).buffer);
      const capacity = b.tileIdx.size / b.tileCount.size;
      const overflow = (await film()).volume;
      return { events, count: diameters.length, median: diameters[diameters.length >> 1],
        p90: diameters[Math.floor(diameters.length * 0.9)], peak: Math.max(...tiles), capacity,
        water, overflow, resolvedVolume, fineVolume };
    };
    const incident = await fill(20), saturated = await fill(95);
    return { incident, saturated, removed, dry, caught, left, start, drained, tip: { emitted, outside, total: emitted + load(tip) + tip[254] },
      mergedVolume, errors: a.gpu.errors.length };
  });
  console.log(test);
  assert.deepEqual(errors, []);
  assert.equal(test.errors, 0);
  assert.equal(test.dry, 0);
  assert.deepEqual(test.removed, [true, false, true, false]);
  const { incident, saturated } = test;
  assert.equal(incident.events, incident.count);
  assert.ok(incident.peak <= incident.capacity);
  assert.ok(incident.median > 0.8 && incident.median < 1 && incident.p90 < 2);
  assert.ok(Math.abs(incident.water - incident.resolvedVolume) < 0.01);
  assert.equal(incident.overflow, 0);
  assert.ok(saturated.events > saturated.count && saturated.overflow > 0);
  assert.ok(Math.abs(saturated.water + saturated.overflow - saturated.resolvedVolume) < saturated.overflow * 0.002,
    'all excess water reached the film within half-float precision');
  assert.ok(Math.abs(test.caught - 12.2) < 0.01);
  assert.ok(Math.abs(test.left - test.caught * 0.16) < 0.01);
  assert.ok(Math.abs(test.start.volume + test.left - test.caught) < test.caught * 0.01, 'reversal volume');
  assert.ok(test.drained.y < test.start.y, 'released film should run downhill');
  assert.ok(Math.abs(test.drained.volume / test.start.volume - Math.exp(-0.16 * 0.2)) < 0.025, 'film transport');
  assert.ok(test.tip.outside > 0 && test.tip.emitted > 0 && Math.abs(test.tip.total - 72) < 0.01);
  assert.ok(Math.abs(test.mergedVolume - 3) < 0.02);
} finally {
  await browser.close();
}
