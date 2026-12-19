// Run after npm run build. Requires Chrome with WebGPU. Example:
// node tools/graphicsbench.mjs Alpenglow.html --levels=low,medium,high,ultra,auto --view=chase --aa=fsr --frames=120
// Optional second HTML compares builds. --view=grid|cockpit, --aa=taa, --scale=.75,
// --live=10000 (ms of normal animation after the fixed simulation, default 10 s for Auto).
// Everything stays local. A fresh page per case keeps settings and histories independent.
import assert from 'node:assert/strict';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright';

const { positionals: files, values: opt } = parseArgs({
  allowPositionals: true,
  options: {
    levels: { type: 'string', default: 'low,medium,high,ultra,auto' }, view: { type: 'string', default: 'chase' },
    aa: { type: 'string', default: 'fsr' }, scale: { type: 'string', default: '1' },
    frames: { type: 'string', default: '120' }, live: { type: 'string' },
  },
});
const levels = opt.levels.split(','), frames = Number(opt.frames), scale = Number(opt.scale);
if (!files.length) files.push('Alpenglow.html');
assert.ok(levels.every(q => ['low', 'medium', 'high', 'ultra', 'auto'].includes(q)));
assert.ok(['chase', 'cockpit', 'grid'].includes(opt.view) && ['taa', 'fsr'].includes(opt.aa));
assert.ok([.5, .67, .75, .85, 1].includes(scale) && Number.isInteger(frames) && frames > 0);
assert.ok(opt.live === undefined || (Number.isFinite(+opt.live) && +opt.live >= 0));

async function measure({ frames, view, live, car, weather, seed }) {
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
  await pump(49);
  const scene = state();
  const duration = await pump(frames);
  const gpu = a.gpu.features.has('timestamp-query') ? (await a.gpuTime(21)).median : null;
  const result = { scene, frames, fps: +(1000 * frames / duration).toFixed(2), ms: +(duration / frames).toFixed(2), gpu };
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
  let first;
  for (const file of i % 2 ? files.slice().reverse() : files) {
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
      const data = await page.evaluate(measure, { ...settings, seed, view: opt.view, frames, live });
      assert.deepEqual(errors, []);
      const s = data.scene;
      assert.equal(s.cars, 20);
      assert.ok(s.rate > 0 && s.sun < 0 && s.lamps === 2 && s.drops > 0);
      assert.deepEqual(s.output, [1920, 1080]);
      assert.equal(s.aa, opt.aa);
      if (quality !== 'auto') assert.equal(s.tier, quality);
      if (first) assert.deepEqual(s, first, 'The two builds ran different scenes');
      first = s;
      console.log(JSON.stringify({ file, quality, browser: browser.version(), ...data }));
    } finally { await browser.close(); }
  }
}
