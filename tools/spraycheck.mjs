// Run after npm run build. Requires Chrome with WebGPU. The synthetic parcel replaces the particles in this throwaway page.
import assert from 'node:assert/strict';
import { V } from '../src/render/common.js';
import { WGSL_DROP } from '../src/render/rainPhysics.js';
import { openGame } from './gamepage.mjs';

const [file = 'Alpenglow.html', quality = 'high'] = process.argv.slice(2);
const { browser, page, errors } = await openGame({ file, onTrack: true, settings: { circuit: 'sarthe', car: 'redbull_rb17', weather: 'rain', quality } });
try {
  const test = await page.evaluate(async ({ drop, follow }) => {
    const a = window.__ag, r = a.renderer, fx = a.fx, dev = a.gpu.device;
    a.devRace(5, 9, 'rain', true); // Get past the lights. The grid sleeps until tyres throw spray.
    a.game.paused = false;
    for (let k = 0; k < 4; k++) a.tick(1 / 60);
    await dev.queue.onSubmittedWorkDone();
    if (!fx._usesGrid(r)) throw Error('Select a preset with volumetric spray enabled');
    if (!fx._volOn) throw Error('Moving tyres did not emit volumetric spray');
    const [nx, ny, nz] = r.vol.grid, { near, far } = r.vol;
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
      }
      @group(0) @binding(2) var medium: texture_3d<f32>;
      @group(0) @binding(3) var background: texture_3d<f32>;
      @compute @workgroup_size(1) fn wake() {
        let p = vec3u(textureDimensions(grid).xy / 2u, ${Math.floor(Math.log(2 / near) / step)}u);
        v[0] = textureLoad(grid, p, 0).x;
        v[1] = textureLoad(medium, p, 0).w - textureLoad(background, p, 0).w;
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
      dev.queue.writeBuffer(fx.parts, fx.splatGrid[4] * 64, new Float32Array([...p, 0.34, 0, 0, 0, 0.06, 10, 1.6, area, 40e-6, 0, 0, 0, 0]));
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
    // Put a parcel two metres down the camera ray, between the car and its chase camera.
    // The actual lighting pass must thin the water along this ray by 70% even far from (0,0,0).
    const wake = await dev.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'wake' } });
    const d = near * Math.exp((Math.floor(Math.log(2 / near) / step) + 0.5) * step);
    const dir = [-m[8], -m[9], -m[10]], center = dir.map((x, k) => m[12 + k] + x * d);
    dev.queue.writeBuffer(r.main.ubo, 4 * follow, new Float32Array([...dir, 8]));
    dev.queue.writeBuffer(fx.parts, fx.splatGrid[4] * 64, new Float32Array([...center, 0.1]));
    const sample = dev.createCommandEncoder(), latest = 1 - r.post.flip, background = r.vol.scatterViews[latest];
    fx.volume(sample, r);
    r.vol.run(sample, latest);
    const probe = sample.beginComputePass();
    probe.setPipeline(wake);
    const inputs = [fx.sprayView, { buffer: out }, r.vol.mediumView, background];
    probe.setBindGroup(0, dev.createBindGroup({ layout: wake.getBindGroupLayout(0), entries: inputs.map((resource, binding) => ({ binding, resource })) }));
    probe.dispatchWorkgroups(1);
    probe.end();
    sample.copyBufferToBuffer(out, 0, cpu, 0, 8);
    dev.queue.submit([sample.finish()]);
    await cpu.mapAsync(GPUMapMode.READ);
    const [density, thinned] = new Float32Array(cpu.getMappedRange(0, 8));
    const chase = thinned / density;
    cpu.unmap();
    // Vehicle-speed launch of four droplets in still air, from mist to large spray.
    const motion = await dev.createComputePipelineAsync({ layout: 'auto', compute: {
      module: dev.createShaderModule({ code: `${drop}
        @group(0) @binding(0) var<storage, read_write> result: array<vec4f>;
        @compute @workgroup_size(4) fn fly(@builtin(local_invocation_index) i: u32) {
          let d = vec4f(40e-6, 250e-6, 800e-6, 4e-3)[i];
          var p = vec3f(0.0);
          let u = dragStep(&p, vec3f(68, 4, 0), vec3f(0), d, RHO_W, dropShape(d), 1.0 / 60.0);
          result[i] = vec4f(p.xy, u.xy);
        }` }), entryPoint: 'fly',
    } });
    const enc = dev.createCommandEncoder(), flight = enc.beginComputePass();
    flight.setPipeline(motion);
    flight.setBindGroup(0, dev.createBindGroup({ layout: motion.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: out } }] }));
    flight.dispatchWorkgroups(1);
    flight.end();
    enc.copyBufferToBuffer(out, 0, cpu, 0, 64);
    dev.queue.submit([enc.finish()]);
    await cpu.mapAsync(GPUMapMode.READ);
    const drops = Array.from(new Float32Array(cpu.getMappedRange(0, 64)));
    cpu.unmap();
    cpu.destroy(); out.destroy();

    // Fill both rings and force sprite fallback. The first ring holds puffs in interleaved
    // half-metre bins. The second holds ballistic drops, which only the main camera draws.
    const n = fx.parts.size / 64, np = n - fx.queue.size / 64, data = new Float32Array(n * 16);
    for (let i = 0; i < n; i++) {
      const j = i * 16, z = 6.25 + (i % 48) * 0.5;
      for (let k = 0; k < 3; k++) data[j + k] = m[k + 12] - z * m[k + 8];
      data[j + 3] = i < np ? .15 : .001;
      data[j + 7] = .06; data[j + 8] = i < np ? 10 : 1;
      data[j + 9] = 1.6; data[j + 10] = .1; data[j + 11] = 40e-6;
    }
    const u = fx.u.slice();
    u[0] = u[11] = u[37] = u[38] = 0; u[39] = 1;
    for (let j = 0; j < 5; j++) u.set([0, 0, 0, 1], 40 + j * 4);
    dev.queue.writeBuffer(fx.parts, 0, data);
    dev.queue.writeBuffer(fx.ubo, 0, u);
    const list = dev.createBuffer({ size: 48 + np * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const e = dev.createCommandEncoder(), c = e.beginComputePass();
    for (const k of ['ctlNext', 'step', 'orderPuffs']) {
      c.setPipeline(fx.p[k]); c.setBindGroup(0, fx.groups[k]); c.dispatchWorkgroups(k === 'step' ? n / 64 : 1);
    }
    c.end();
    e.copyBufferToBuffer(fx.ctl, 0, list, 0, 48);
    e.copyBufferToBuffer(fx.drawList, n * 16, list, 48, np * 4);
    dev.queue.submit([e.finish()]);
    await list.mapAsync(GPUMapMode.READ);
    const raw = new Uint32Array(list.getMappedRange()), ids = raw.subarray(12);
    if (raw[1] !== n || raw[9] !== np || new Set(ids).size !== np) throw Error('truncated or duplicated spray');
    if (ids.some((id, i) => id >= np || (i && id % 48 > ids[i - 1] % 48))) throw Error('spray order');
    list.unmap(); list.destroy();
    return { drops, chase, sprites: n, puffs: np, grid: [nx, ny, nz], samples: ratio.length, min: Math.min(...ratio), max: Math.max(...ratio), errors: a.gpu.errors.length };
  }, { drop: WGSL_DROP, follow: V.follow });
  // Independent RK4 integration of dv/dt = g - k(Re) v with 1024 substeps.
  const reference = [[.094234, .005111, .179165, -.029636], [.624843, .035789, 21.36462, 1.153044],
    [.899358, .051722, 43.53606, 2.426855], [1.059359, .061011, 59.50134, 3.346796]];
  for (const [i, [x, y, u, v]] of reference.entries()) {
    const [px, py, vx, vy] = test.drops.slice(i * 4);
    assert.ok(Math.hypot(px - x, py - y) < 0.0006, `drop ${i} travelled more than 0.6 mm off course`);
    assert.ok(Math.hypot(vx - u, vy - v) < 0.04, `drop ${i} speed deviated by more than 4 cm/s`);
  }
  console.log(test);
  assert.deepEqual(errors, []);
  assert.equal(test.errors, 0);
  assert.ok(Math.abs(test.chase - 0.3) < 0.01, `chase ray retained ${test.chase} of the spray`);
  assert.ok(test.min > 0.98 && test.max < 1.02, 'a slice crossing changed the apparent area by more than 2%');
} finally {
  await browser.close();
}
