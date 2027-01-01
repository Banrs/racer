// Run after npm run build. Requires Chrome with WebGPU. Example:
// node tools/graphicsbench.mjs Alpenglow.html --levels=low,medium,high,ultra,auto --view=chase --frames=120
// Optional second HTML compares builds. --view=grid|cockpit, --scale=.75,
// --size=1920x1080, --warmup=48, --software (Chromium CI checks only),
// --scene=grid|straight|storm|forest selects a repeatable 20-car scenario,
// including the circuit, field, camera and weather, in place of --dry and --view.
// --live=10000 (ms of normal animation after the fixed simulation, default 10 s for Auto).
// --work skips timing and reads the first frame after warmup. --dry uses
// the sunny 20-car Alpine race in place of the night storm. With multiple
// builds, --work replays the first game's camera, sun, car, aero and wheel
// poses. --replay also does this for the timed pass. Physics, particle
// emitters and controllers keep running. The live loop is always independent.
// Everything stays local. A fresh page per case keeps settings and histories independent.
import assert from 'node:assert/strict';
import { parseArgs } from 'node:util';
import { openGame } from './gamepage.mjs';

const { positionals: files, values: opt } = parseArgs({
  allowPositionals: true,
  options: {
    levels: { type: 'string', default: 'low,medium,high,ultra,auto' }, view: { type: 'string', default: 'chase' },
    scene: { type: 'string' }, scale: { type: 'string', default: '1' }, size: { type: 'string', default: '1920x1080' },
    warmup: { type: 'string', default: '48' }, software: { type: 'boolean' },
    frames: { type: 'string', default: '120' }, live: { type: 'string' }, work: { type: 'boolean' }, dry: { type: 'boolean' }, replay: { type: 'boolean' },
  },
});
const levels = opt.levels.split(','), frames = Number(opt.frames), scale = Number(opt.scale);
const [width, height] = opt.size.split('x').map(Number), warmup = Number(opt.warmup);
assert.ok(/^\d+x\d+$/.test(opt.size) && width > 0 && height > 0);
assert.ok(Number.isSafeInteger(warmup) && warmup >= 0);
if (!files.length) files.push('Alpenglow.html');
assert.ok(levels.every(q => ['low', 'medium', 'high', 'ultra', 'auto'].includes(q)));
assert.ok(['chase', 'cockpit', 'grid'].includes(opt.view));
assert.ok([.5, .67, .75, .85, 1].includes(scale) && Number.isInteger(frames) && frames > 0);
assert.ok(opt.live === undefined || (Number.isFinite(+opt.live) && +opt.live >= 0));

const alpine = { circuit: 'arvenne', car: 'ferrari_sf26' };
const scenarios = {
  grid: { ...alpine, view: 'grid' },
  straight: { ...alpine, view: 'chase', station: 3380, speed: 47 },
  storm: { circuit: 'sarthe', car: 'ferrari_499p', view: 'cockpit', station: 3250, speed: 54, field: 'mixed' },
  forest: { circuit: 'nordschleife', car: 'ferrari_296gt3', view: 'chase', station: 8960, speed: 57, field: 'mixed' },
};
if (opt.scene !== undefined) assert.ok(Object.hasOwn(scenarios, opt.scene), 'Unknown --scene');
const dry = opt.scene ? opt.scene !== 'storm' : opt.dry;
const { view, station, speed, ...cars } = scenarios[opt.scene] || {
  view: opt.view, ...dry ? alpine : { circuit: 'sarthe', car: 'redbull_rb17' },
};

// Only the temporary --work browser adds readbacks. Capture the indirect
// counts immediately after each pass, before a mirror reuses those slots.
function instrument() {
  const create = GPUDevice.prototype.createBuffer;
  GPUDevice.prototype.createBuffer = function (desc) {
    if (desc.usage & GPUBufferUsage.INDIRECT) desc = { ...desc, usage: desc.usage | GPUBufferUsage.COPY_SRC };
    return create.call(this, desc);
  };
  window.sampleWork = async (app, frame) => {
    const proto = GPURenderPassEncoder.prototype, dev = GPUCommandEncoder.prototype, device = app.gpu.device;
    const { drawIndexed, drawIndexedIndirect, setPipeline, end } = proto, { beginRenderPass } = dev;
    const passes = new WeakMap(), pending = [], byPipeline = {}, mirrorPipelines = {};
    const readback = size => device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const add = (dst, name, n, instances) => { dst[name] = (dst[name] || 0) + Math.floor(n / 3) * instances; };
    let indirectDraws = 0, mirrorDraws = 0, mirrorViews = 0;
    dev.beginRenderPass = function (desc) {
      const pass = beginRenderPass.call(this, desc);
      const mirror = desc.label === 'mirror-gbuffer';
      if (mirror) mirrorViews++;
      if (mirror || desc.label === 'gbuffer' || desc.label === 'tufts') {
        passes.set(pass, { enc: this, dst: mirror ? mirrorPipelines : byPipeline, calls: [] });
      }
      return pass;
    };
    proto.setPipeline = function (p) {
      const pass = passes.get(this);
      if (pass) pass.name = p.label || this.label;
      return setPipeline.call(this, p);
    };
    proto.drawIndexed = function (count, instances = 1, ...rest) {
      const pass = passes.get(this);
      if (pass) add(pass.dst, pass.name, count, instances);
      return drawIndexed.call(this, count, instances, ...rest);
    };
    proto.drawIndexedIndirect = function (buffer, offset) {
      const pass = passes.get(this);
      if (pass) pass.calls.push([buffer, offset, pass.name]);
      return drawIndexedIndirect.call(this, buffer, offset);
    };
    proto.end = function () {
      end.call(this);
      const pass = passes.get(this);
      if (!pass?.calls.length) return;
      const { enc, dst, calls } = pass, out = readback(calls.length * 8);
      if (dst === byPipeline) indirectDraws += calls.length;
      else mirrorDraws += calls.length;
      calls.forEach(([b, off], i) => enc.copyBufferToBuffer(b, off, out, i * 8, 8));
      pending.push({ out, dst, calls });
    };
    try { app.tick(1 / 60); }
    finally {
      Object.assign(proto, { drawIndexed, drawIndexedIndirect, setPipeline, end });
      dev.beginRenderPass = beginRenderPass;
    }
    const { ssr } = app.renderer, rain = app.rainFx;
    const panels = ssr.cars?.blas?.panels;
    const out = readback(16 + (panels?.size ?? 0));
    const enc = device.createCommandEncoder();
    if (panels) enc.copyBufferToBuffer(panels, 0, out, 16, panels.size);
    if (ssr.rayQueue) enc.copyBufferToBuffer(ssr.rayQueue, 12, out, 0, 4);
    if (ssr.coatTiles) enc.copyBufferToBuffer(ssr.coatTiles, 12, out, 12, 4);
    if (rain.fdraw && rain.amount > 0.01) {
      enc.copyBufferToBuffer(rain.fdraw, 20, out, 4, 4);
      enc.copyBufferToBuffer(rain.fdraw, 4, out, 8, 4);
    }
    device.queue.submit([enc.finish()]);
    await Promise.all([out.mapAsync(GPUMapMode.READ), ...pending.map(async ({ out, calls, dst }) => {
      await out.mapAsync(GPUMapMode.READ);
      const words = new Uint32Array(out.getMappedRange());
      calls.forEach(([, , name], i) => add(dst, name, words[i * 2], words[i * 2 + 1]));
      out.unmap();
      out.destroy();
    })]);
    const words = new Uint32Array(out.getMappedRange());
    const total = counts => Object.values(counts).reduce((a, b) => a + b, 0);
    const work = { frame, indexedTriangles: total(byPipeline), byPipeline, indirectDraws,
      mirrors: { views: mirrorViews, indexedTriangles: total(mirrorPipelines), byPipeline: mirrorPipelines, indirectDraws: mirrorDraws },
      coatTiles: ssr.coatTiles ? words[3] : null,
      queuedWorldRays: ssr.rayQueue ? words[0] : null, rainCandidates: words[1], rainStreaks: words[2] };
    if (panels) {
      // A simultaneous reservation may take count past capacity. Only real jobs may stay
      // locked until the bake, and the completed frame must leave none locked.
      const first = words.length - (2 << 18);
      let cached = 0;
      for (let i = first; i < words.length; i += 2) {
        const state = words[i] & 15;
        if (state === 8 || state > 9) throw Error(`Invalid panel slot after ${words[4]} requests`);
        if (state === 9) cached++;
      }
      work.panels = { requests: words[4], baked: Math.min(words[4], (first - 6) / 2), cached };
    }
    out.unmap();
    out.destroy();
    return work;
  };
}

// The same dice in every build, and no live frame before the measurement.
function hold(seed) {
  Math.random = () => (seed = Math.imul(1664525, seed) + 1013904223 >>> 0) / 4294967296;
  const raf = window.requestAnimationFrame;
  let held = false;
  window.requestAnimationFrame = f => raf(t => {
    if (window.__ag?.ready && !held) window.__ag.paused = held = true;
    f(t);
  });
}

async function measure({ frames, warmup, view, pack, station, speed, live, car, weather, seed, work, lock, replay }) {
  const a = window.__ag, r = a.renderer, queue = a.gpu.device.queue;
  const done = () => queue.onSubmittedWorkDone();
  // The requested backend can differ from the adapter Chrome actually picked.
  const info = a.gpu.adapter.info;
  const adapter = { vendor: info?.vendor, architecture: info?.architecture,
    fallback: info?.isFallbackAdapter ?? a.gpu.adapter.isFallbackAdapter, bc: a.gpu.features.has('texture-compression-bc') };
  Math.random = () => (seed = Math.imul(1664525, seed) + 1013904223 >>> 0) / 4294967296;
  a.devRace(pack ? 7 : 5, 0, weather, true);
  const g = a.game, race = g.race;
  // Sample halfway between physics ticks. At the exact boundary, earlier
  // builds lost a tick to roundoff and sampled different storm conditions.
  race.acc = race.h * 0.5;
  race.alpha = 0.5;
  a.sim(pack ? 9 : .3, true);
  g.paused = false;
  if (station) {
    race.cars.forEach((c, i) => c.reset(station + (race.playerIndex - i) * 12, i % 2 ? 1.3 : -1.3, speed));
    r.resetHistory = true;
  } else if (view !== 'grid') {
    const lead = g.carModels.findIndex((m, i) => m.id === car && i !== race.playerIndex);
    if (lead < 0) throw Error('Missing lead car');
    race.cars[lead].reset(3268, -.45, 54);
    race.player.reset(3250, 0, 55);
  }
  g.camera.mode = view === 'cockpit' ? 4 : 0;
  g.camera.reset();
  // Apply before headlights, shadows and culling. Record the transforms
  // actually handed to the renderer, including warmup and timestamp frames.
  function lockPoses(g, replay) {
    const c = g.camera, update = c.update, evening = g.setEvening, path = [], changes = [];
    const hook = (obj, key, f) => { const original = obj[key]; changes.push(() => obj[key] = original); obj[key] = f; };
    // The source can have a double-precision chase camera. Keep the
    // captured pose exact even in a build that usually rounds it to float.
    if (replay) for (const key of ['world', 'eye']) {
      const original = c[key];
      c[key] = Float64Array.from(original);
      changes.push(() => { original.set(c[key]); c[key] = original; });
    }
    if (replay) g.race.cars.forEach((car, i) => {
      const sample = car.sampleRender;
      hook(car, 'sampleRender', function (alpha, out) {
        sample.call(this, alpha, out);
        const { body, wheels, aero } = replay[path.length].cars[i];
        out.pos.set(body.slice(0, 3)); out.quat.set(body.slice(3));
        Object.assign(out.aero, aero);
        out.wheels.forEach((w, j) => {
          const v = wheels[j];
          w.pos.set(v.slice(0, 3));
          [w.steer, w.spin, w.comp, w.press, w.side] = v.slice(3);
        });
      });
    });
    hook(c, 'update', function (...args) {
      const result = update.apply(this, args);
      if (replay) {
        const p = replay[path.length];
        c.world.set(p.world); c.eye.set(p.world.slice(12, 15)); c.fovY = p.fovY;
      }
      const cars = g.rs.map(s => ({ body: [...s.pos, ...s.quat], aero: { ...s.aero },
        wheels: s.wheels.map(w => [...w.pos, w.steer, w.spin, w.comp, w.press, w.side]) }));
      path.push({ world: [...c.world], fovY: c.fovY, cars });
      return result;
    });
    hook(g, 'setEvening', function (t) {
      const f = path.at(-1);
      f.sun = replay ? replay[path.length - 1].sun : t;
      return evening.call(this, f.sun);
    });
    return { path, stop() { for (const restore of changes) restore(); } };
  }
  const recording = lock ? lockPoses(g, replay) : null;
  const poses = () => g.rs.map(c => [...c.pos, ...c.quat]);
  const state = () => ({
    tier: r.lightTier, input: [r.width, r.height], output: [r.outW, r.outH],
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
    await pump(warmup);
    const counts = await window.sampleWork(a, warmup + 1);
    if (a.gpu.errors.length) throw Error(a.gpu.errors[0]);
    return { adapter, scene: state(), work: counts, poses: poses(), path: recording.path };
  }
  await pump(warmup + 1);
  const scene = state(), snapshot = poses();
  const duration = await pump(frames);
  const timing = a.gpu.features.has('timestamp-query') ? await a.gpuTime(21) : null;
  const result = { adapter, scene, poses: snapshot, frames, fps: +(1000 * frames / duration).toFixed(2), ms: +(duration / frames).toFixed(2),
    gpu: timing?.median ?? null, gpuP95: timing?.p95 ?? null, gpuSamples: timing?.samples ?? null, passes: timing?.passes };
  if (recording) { result.path = recording.path; recording.stop(); }
  // Only the live loop adapts Auto. Count completed frames, record real
  // resolution changes and leave the fixed-throughput measurement separate.
  if (live) {
    // Completion callbacks can arrive in a batch. Measure pacing between
    // render starts, leaving queue completions for sustained throughput.
    const render = r.render, completed = [], steps = [], gaps = [];
    let previous;
    r.render = function (...args) {
      const now = performance.now();
      if (previous !== undefined) gaps.push(now - previous);
      previous = now;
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
    gaps.sort((a, b) => a - b);
    const percentile = p => +gaps[Math.ceil(p * gaps.length) - 1].toFixed(2);
    const duration = completed.at(-1) - completed[0];
    result.live = { steps, fps: duration > 0 ? +((completed.length - 1) * 1000 / duration).toFixed(2) : null,
      renderIntervals: gaps.length, p50Ms: percentile(.5), p95Ms: percentile(.95), p99Ms: percentile(.99) };
  }
  if (a.gpu.errors.length) throw Error(a.gpu.errors[0]);
  return result;
}

for (const [i, quality] of levels.entries()) {
  let first, replay;
  const lock = opt.work || opt.replay;
  for (const file of !lock && i % 2 ? files.slice().reverse() : files) {
    const settings = { ...cars, quality, renderScale: scale, hdr: false, motionBlur: true,
      weather: dry ? 'clear' : 'storm', timeOfDay: dry ? 'afternoon' : 'night' };
    const seed = 1782123;
    // Retire the whole GPU process between builds, including its pipeline caches.
    const { browser, page, errors } = await openGame({ file, settings, onTrack: true, software: opt.software, page: { viewport: { width, height } },
      scripts: [[hold, seed], ...opt.work ? [[instrument]] : []] });
    try {
      assert.deepEqual(errors, []);
      const live = Number(opt.live ?? (quality === 'auto' ? 10000 : 0));
      const data = await page.evaluate(measure, { ...settings, seed, view, pack: !!opt.scene, station, speed,
        warmup, frames, live, work: opt.work, lock, replay });
      assert.deepEqual(errors, []);
      const s = data.scene;
      assert.equal(s.cars, 20);
      if (dry) assert.ok(s.rate === 0 && s.sun > 0 && s.lamps === 0);
      else assert.ok(s.rate > 0 && s.sun < 0 && s.lamps === 2 && s.drops > 0);
      assert.deepEqual(s.output, [width, height]);
      if (quality !== 'auto') assert.equal(s.tier, quality);
      // Check every car. The sampled streak count depends on the
      // renderer, while precipitation rate is part of the scene.
      const inputs = { ...s, drops: undefined, poses: data.poses };
      delete data.poses;
      if (first) assert.deepEqual(inputs, first, 'The two builds ran different scenes');
      first = inputs;
      if (opt.work) {
        assert.ok(data.work.indexedTriangles > 0 && data.work.indirectDraws > 0);
        if (!dry) assert.ok(data.work.rainCandidates > 0 && data.work.rainStreaks > 0);
        assert.equal(data.path.length, data.work.frame);
        data.work.fovY = +(data.path.at(-1).fovY * 180 / Math.PI).toFixed(3);
      }
      if (lock) {
        if (replay) {
          assert.equal(data.path.length, replay.length);
          for (const [k, frame] of data.path.entries()) assert.deepEqual(frame, replay[k], 'Camera or cars changed on frame ' + (k + 1));
        } else replay = data.path;
        data.lockedFrames = data.path.length;
        delete data.path;
      }
      console.log(JSON.stringify({ file, quality, scenario: opt.scene, software: !!opt.software, browser: browser.version(), ...data }));
    } finally { await browser.close(); }
  }
}
