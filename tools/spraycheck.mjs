// Run after npm run build. Requires Chrome with WebGPU. All requests stay in the
// test browser. The synthetic parcel replaces the particles in this throwaway page.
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
    const a = window.__ag, r = a.renderer, fx = a.fx, dev = a.gpu.device;
    a.devRace(5, 0.2, 'rain', true);
    a.game.paused = false;
    for (let k = 0; k < 4; k++) a.tick(1 / 60);
    await dev.queue.onSubmittedWorkDone();
    if (!fx._volOn) throw Error('Select a preset with volumetric spray enabled');
    const [nx, ny, nz] = fx.lv[0], { near, far } = r.vol;
    const step = Math.log(far / near) / nz;
    const size = nx * ny * nz * 4;
    const out = dev.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const cpu = dev.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const module = dev.createShaderModule({ code: `
      @group(0) @binding(0) var grid: texture_3d<f32>;
      @group(0) @binding(1) var<storage, read_write> v: array<f32>;
      @compute @workgroup_size(4,4,4) fn read(@builtin(global_invocation_id) p: vec3u) {
        let n = textureDimensions(grid);
        if (all(p < n)) { v[(p.z * n.y + p.y) * n.x + p.x] = textureLoad(grid, p, 0).x; }
      }` });
    const pipe = await dev.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'read' } });
    const group = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: fx.sprayView }, { binding: 1, resource: { buffer: out } },
    ] });
    const reset = dev.createCommandEncoder();
    reset.clearBuffer(fx.parts);
    dev.queue.submit([reset.finish()]);
    const m = r.main.world;
    const area = 0.1, ratio = [];
    const start = Math.floor(Math.log(40 / near) / step);
    for (let j = 0; j <= 16; j++) {
      // Walk through a whole slice, including both boundaries and the centre.
      const z = near * Math.exp((start + j / 16) * step);
      const p = [0, 1, 2].map((k) => m[12 + k] - z * m[8 + k]);
      // P: centre and radius, velocity and age, species/life/cross-section/diameter, eddy state
      dev.queue.writeBuffer(fx.parts, 0, new Float32Array([...p, 0.34, 0, 0, 0, 0.06, 10, 1.6, area, 40e-6, 0, 0, 0, 0]));
      const enc = dev.createCommandEncoder();
      fx.volume(enc, r);
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(nx / 4), Math.ceil(ny / 4), Math.ceil(nz / 4));
      pass.end();
      enc.copyBufferToBuffer(out, 0, cpu, 0, size);
      dev.queue.submit([enc.finish()]);
      await cpu.mapAsync(GPUMapMode.READ);
      const v = new Float32Array(cpu.getMappedRange());
      let sum = 0;
      for (let k = 0; k < nz; k++) {
        let slice = 0;
        for (let i = k * nx * ny; i < (k + 1) * nx * ny; i++) slice += v[i];
        sum += slice * near * Math.exp(k * step) * Math.expm1(step);
      }
      cpu.unmap();
      // Project integrated extinction back onto the plane of the parcel.
      const pixelArea = 4 * z * z / (nx * ny * r.main.projNJ[0] * r.main.projNJ[5]);
      ratio.push(sum * pixelArea / area);
    }
    cpu.destroy();
    out.destroy();
    return { grid: [nx, ny, nz], samples: ratio.length, min: Math.min(...ratio), max: Math.max(...ratio), errors: a.gpu.errors.length };
  });
  console.log(test);
  assert.deepEqual(errors, []);
  assert.equal(test.errors, 0);
  assert.ok(test.min > 0.98 && test.max < 1.02, 'a slice crossing changed the apparent area by more than 2%');
} finally {
  await browser.close();
}
