// Run after npm run build. Requires Chrome with WebGPU. Example:
// node tools/graphicsbench.mjs Alpenglow.html --levels=low,medium,high,ultra,auto --view=chase --aa=fsr --frames=120
// Optional second HTML compares builds. --view=grid|cockpit, --aa=taa, --scale=.75,
// --live=10000 (ms of normal animation after the fixed simulation, default 10 s for Auto).
// --work skips timing and reads the 49th frame's GPU work counters. --dry uses
// the sunny 20-car Alpine race in place of the night storm. With multiple
// builds, --work replays the first game's camera on the same simulation.
// Everything stays local. A fresh page per case keeps settings and histories independent.
import assert from 'node:assert/strict';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright';

const { positionals: files, values: opt } = parseArgs({
  allowPositionals: true,
  options: {
    levels: { type: 'string', default: 'low,medium,high,ultra,auto' }, view: { type: 'string', default: 'chase' },
    aa: { type: 'string', default: 'fsr' }, scale: { type: 'string', default: '1' },
    frames: { type: 'string', default: '120' }, live: { type: 'string' }, work: { type: 'boolean' }, dry: { type: 'boolean' },
  },
});
const levels = opt.levels.split(','), frames = Number(opt.frames), scale = Number(opt.scale);
if (!files.length) files.push('Alpenglow.html');
assert.ok(levels.every(q => ['low', 'medium', 'high', 'ultra', 'auto'].includes(q)));
assert.ok(['chase', 'cockpit', 'grid'].includes(opt.view) && ['taa', 'fsr'].includes(opt.aa));
assert.ok([.5, .67, .75, .85, 1].includes(scale) && Number.isInteger(frames) && frames > 0);
assert.ok(opt.live === undefined || (Number.isFinite(+opt.live) && +opt.live >= 0));

// Instrument only the temporary browser used for --work. Count the main
// pass's indexed submissions, including GPU-compacted indirect lists,
// without adding readbacks or buffer flags to the game or timed tests.
function instrument() {
  const create = GPUDevice.prototype.createBuffer;
  GPUDevice.prototype.createBuffer = function (desc) {
    if (desc.usage & GPUBufferUsage.INDIRECT) desc = { ...desc, usage: desc.usage | GPUBufferUsage.COPY_SRC };
    return create.call(this, desc);
  };
  window.sampleWork = async (app) => {
    const calls = [], proto = GPURenderPassEncoder.prototype, device = app.gpu.device;
    const direct = proto.drawIndexed, indirect = proto.drawIndexedIndirect;
    let triangles = 0;
    proto.drawIndexed = function (count, instances = 1, ...rest) {
      if (this.label === 'gbuffer') triangles += Math.floor(count / 3) * instances;
      return direct.call(this, count, instances, ...rest);
    };
    proto.drawIndexedIndirect = function (buffer, offset) {
      if (this.label === 'gbuffer') calls.push([buffer, offset]);
      return indirect.call(this, buffer, offset);
    };
    try { app.tick(1 / 60); }
    finally { proto.drawIndexed = direct; proto.drawIndexedIndirect = indirect; }
    const { ssr } = app.renderer, rain = app.rainFx;
    const size = 16 + calls.length * 8;
    const out = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    if (ssr.rayQueue) enc.copyBufferToBuffer(ssr.rayQueue, 12, out, 0, 4);
    if (rain.fdraw && rain.amount > 0.01) {
      enc.copyBufferToBuffer(rain.fdraw, 20, out, 4, 4);
      enc.copyBufferToBuffer(rain.fdraw, 4, out, 8, 4);
    }
    calls.forEach(([b, off], i) => enc.copyBufferToBuffer(b, off, out, 16 + i * 8, 8));
    device.queue.submit([enc.finish()]);
    await out.mapAsync(GPUMapMode.READ);
    const words = new Uint32Array(out.getMappedRange());
    for (let i = 4; i < words.length; i += 2) triangles += Math.floor(words[i] / 3) * words[i + 1];
    const work = { frame: 49, indexedTriangles: triangles, indirectDraws: calls.length,
      queuedWorldRays: ssr.rayQueue ? words[0] : null, rainCandidates: words[1], rainStreaks: words[2] };
    out.unmap();
    out.destroy();
    return work;
  };
}

async function measure({ frames, view, live, car, weather, seed, work, replay }) {
  const a = window.__ag, r = a.renderer, queue = a.gpu.device.queue;
  const done = () => queue.onSubmittedWorkDone();
  Math.random = () => (seed = Math.imul(1664525, seed) + 1013904223 >>> 0) / 4294967296;
  a.devRace(5, .3, weather, true);
  const g = a.game, race = g.race;
  g.paused = false;
  if (view !== 'grid') {
    const lead = g.carModels.findIndex((m, i) => m.id === car && i !== race.playerIndex);
    if (lead < 0) throw Error('Missing lead car');
    race.cars[lead].reset(3268, -.45, 54);
    race.player.reset(3250, 0, 55);
  }
  g.camera.mode = view === 'cockpit' ? 4 : 0;
  g.camera.reset();
  const path = [];
  if (work) {
    // Replay all 49 poses including warmup, so velocity, disocclusion,
    // screen-space detail and histories see the same camera motion too.
    const c = g.camera, update = c.update;
    c.update = function (...args) {
      const result = update.apply(this, args);
      if (replay) {
        const p = replay[path.length];
        c.world.set(p.world);
        c.eye.set(p.world.slice(12, 15));
        c.fovY = p.fovY;
      }
      path.push({ world: [...c.world], fovY: c.fovY, cars: poses() });
      return result;
    };
  }
  const poses = () => race.cars.map(c => [...c.pos, ...c.quat]);
  const state = () => ({
    tier: r.lightTier, input: [r.width, r.height], output: [r.outW, r.outH], aa: r.post.aa,
    camera: g.camera.view, seed: race.seed, cars: race.cars.length, rate: r.rainRate,
    sun: r.sunSin, lamps: r.lights.projectorCount, drops: a.rainFx.drawn,
  });
  // Queue at most two frames, matching the game. Exclude boot, warmup and
  // timestamp-query readbacks. This measures throughput independent of vsync.
  async function pump(n) {
    const pending = [], start = performance.now();
    for (let i = 0; i < n; i++) {
      a.tick(1 / 60);
      pending.push(done());
      if (pending.length === 2) await pending.shift();
    }
    await Promise.all(pending);
    return performance.now() - start;
  }
  if (work) {
    await pump(48);
    const counts = await window.sampleWork(a);
    if (a.gpu.errors.length) throw Error(a.gpu.errors[0]);
    return { scene: state(), work: counts, poses: poses(), path };
  }
  await pump(49);
  const scene = state(), snapshot = poses();
  const duration = await pump(frames);
  const gpu = a.gpu.features.has('timestamp-query') ? (await a.gpuTime(21)).median : null;
  const result = { scene, poses: snapshot, frames, fps: +(1000 * frames / duration).toFixed(2), ms: +(duration / frames).toFixed(2), gpu };
  // Only the live loop adapts Auto. Count completed frames, record real
  // resolution changes and leave the fixed-throughput measurement separate.
  if (live) {
    const render = r.render, completed = [], steps = [];
    r.render = function (...args) {
      const out = render.apply(this, args);
      const level = this.lightTier + ' ' + this.width + 'x' + this.height;
      if (steps.at(-1) !== level) steps.push(level);
      done().then(() => completed.push(performance.now()));
      return out;
    };
    a.paused = false;
    try {
      const t0 = performance.now();
      await new Promise(resolve => requestAnimationFrame(function sample(t) {
        if (t - t0 < live) requestAnimationFrame(sample);
        else resolve();
      }));
    } finally { a.paused = true; r.render = render; }
    await done();
    if (completed.length < 2) throw Error('No live frames');
    result.live = { steps, fps: +((completed.length - 1) * 1000 / (completed.at(-1) - completed[0])).toFixed(2) };
  }
  if (a.gpu.errors.length) throw Error(a.gpu.errors[0]);
  return result;
}

for (const [i, quality] of levels.entries()) {
  let first, replay;
  for (const file of !opt.work && i % 2 ? files.slice().reverse() : files) {
    // Retire the whole GPU process between builds, including its pipeline caches.
    const browser = await chromium.launch({ channel: 'chrome', args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--disable-background-networking'] });
    try {
      const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
      const url = 'http://127.0.0.1:8756/', errors = [];
      page.on('pageerror', e => errors.push(e.message));
      page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
      await page.route('**/*', route => route.request().url() === url
        ? route.fulfill({ path: file, contentType: 'text/html' }) : route.fulfill({ status: 204 }));
      const settings = { circuit: 'sarthe', car: 'redbull_rb17', weather: 'storm', timeOfDay: 'night', quality,
        antiAlias: opt.aa, renderScale: scale, hdr: false, motionBlur: true };
      if (opt.dry) Object.assign(settings, { circuit: 'arvenne', car: 'ferrari_sf26', weather: 'clear', timeOfDay: 'afternoon' });
      if (opt.work) await page.addInitScript(instrument);
      const seed = 1782123;
      await page.addInitScript(({ settings, seed }) => {
        Math.random = () => (seed = Math.imul(1664525, seed) + 1013904223 >>> 0) / 4294967296;
        localStorage.setItem('alpenglow.settings.v1', JSON.stringify(settings));
        const raf = window.requestAnimationFrame;
        window.requestAnimationFrame = f => raf(t => {
          if (window.__ag?.ready && !window.benchReady) window.__ag.paused = window.benchReady = true;
          f(t);
        });
      }, { settings, seed });
      await page.goto(url);
      await page.waitForFunction(() => window.benchReady || document.querySelector('.ag-error.on'), null, { timeout: 150000 });
      assert.deepEqual(errors, []);
      if (await page.$('.ag-error.on')) throw Error(await page.textContent('.ag-error'));
      const live = Number(opt.live ?? (quality === 'auto' ? 10000 : 0));
      // (a build from before the title went without a circuit has one standing already)
      await page.evaluate(async () => { const a = window.__ag; if (!a.world) await a.switchCircuit(a.ui.settings.circuit); });
      const data = await page.evaluate(measure, { ...settings, seed, view: opt.view, frames, live, work: opt.work, replay });
      assert.deepEqual(errors, []);
      const s = data.scene;
      assert.equal(s.cars, 20);
      if (opt.dry) assert.ok(s.rate === 0 && s.sun > 0 && s.lamps === 0);
      else assert.ok(s.rate > 0 && s.sun < 0 && s.lamps === 2 && s.drops > 0);
      assert.deepEqual(s.output, [1920, 1080]);
      assert.equal(s.aa, opt.aa);
      if (quality !== 'auto') assert.equal(s.tier, quality);
      // Check every car. The sampled streak count depends on the
      // renderer, while precipitation rate is part of the scene.
      const inputs = { ...s, drops: undefined, poses: data.poses };
      delete data.poses;
      if (first) assert.deepEqual(inputs, first, 'The two builds ran different scenes');
      first = inputs;
      if (opt.work) {
        assert.ok(data.work.indexedTriangles > 0 && data.work.indirectDraws > 0);
        if (!opt.dry) assert.ok(data.work.rainCandidates > 0 && data.work.rainStreaks > 0);
        assert.equal(data.path.length, data.work.frame);
        if (replay) {
          for (const [k, frame] of data.path.entries()) assert.deepEqual(frame, replay[k], 'Camera or cars changed on frame ' + (k + 1));
        } else replay = data.path;
        data.work.fovY = +(replay.at(-1).fovY * 180 / Math.PI).toFixed(3);
        delete data.path;
      }
      console.log(JSON.stringify({ file, quality, browser: browser.version(), ...data }));
    } finally { await browser.close(); }
  }
}
