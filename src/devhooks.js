// Developer, capture, and GPU profiling hooks attached to `app` (`window.__ag`).
import { gpu, fromHalf } from './gpu/device.js';
import { m4, v3 } from './core/math.js';

function installDevHooks(app, { canvas, frame, flowTick, feedAudio, handlers, switchCircuit, startRace, applyWeather, nextTick }) {
  // the free camera (app.freeCam): from pos toward target
  app.cam = m4.create();
  app.look = (pos, target) => {
    const back = v3.normalize([0, 0, 0], [pos[0] - target[0], pos[1] - target[1], pos[2] - target[2]]);
    const right = v3.normalize([0, 0, 0], v3.cross([0, 0, 0], [0, 1, 0], back));
    m4.fromBasis(app.cam, right, v3.cross([0, 0, 0], back, right), back, pos);
  };
  // camera placed in track coordinates: at (s, d) raised by h, looking at a point `ahead` metres further along
  app.lookTrack = (s, d = 0, h = 1.3, ahead = 40, d2 = 0, h2 = 0.6) => {
    const a = app.track.toWorld(s, d), b = app.track.toWorld(s + ahead, d2);
    app.look([a[0], a[1] + h, a[2]], [b[0], b[1] + h2, b[2]]);
  };
  async function profileFrames(n, warmup, onSample) {
    const r = app.renderer, wasPaused = app.paused;
    app.paused = true; r.profile = true;
    try {
      for (let i = 0; i < n; i++) {
        frame(1 / 60);
        await gpu.device.queue.onSubmittedWorkDone();
        await nextTick();
        const p = r.profiler && r.profiler.results;
        if (p && i > warmup) onSample(p);
      }
      return r;
    } finally {
      r.profile = false; app.paused = wasPaused;
    }
  }
  // GPU timing from timestamp queries: renders n frames and returns the median frame time with a per-pass breakdown.
  // Uses the current camera (set freeCam / sizeOverride first).
  app.gpuTime = async (n = 60) => {
    const totals = [], acc = {};
    const r = await profileFrames(n, 4, (p) => {
      totals.push(p.span);
      for (const [l, ms] of p.passes) acc[l] = (acc[l] || 0) + ms;
    });
    totals.sort((a, b) => a - b);
    const k = totals.length || 1, passes = {};
    for (const l in acc) passes[l] = +(acc[l] / k).toFixed(3);
    return { median: +(totals[totals.length >> 1] || 0).toFixed(3), scale: r.renderScale, size: [r.width, r.height], passes };
  };
  // Like gpuTime, but the best of n frames for every pass and for the whole frame: other tabs sharing the GPU stretch
  // the averages, never the minimum.
  app.gpuBest = async (n = 30) => {
    const best = {};
    let span = Infinity;
    const r = await profileFrames(n, 3, (p) => {
      span = Math.min(span, p.span);
      for (const [l, ms] of p.passes) best[l] = Math.min(best[l] ?? Infinity, ms);
    });
    for (const l in best) best[l] = +best[l].toFixed(3);
    return { span: +span.toFixed(3), size: [r.width, r.height], passes: best };
  };
  // Renders views into one contact sheet and stores it under shots/ via the dev server.
  // views: [{ pos, target } | { s, d, h, ahead, d2, h2 } | { game: true }, ...], each with an optional fn() run first
  // and optional probe uvs whose radiance (nits) is stored on the view as nits
  app.sheet = async (name, views, cols = 2, w = 960, h = 540, frames = 12) => {
    const rows = Math.ceil(views.length / cols);
    const sheet = document.createElement('canvas');
    sheet.width = cols * w; sheet.height = rows * h;
    const ctx = sheet.getContext('2d');
    const wasPaused = app.paused, gamePaused = app.game ? app.game.paused : false;
    app.paused = true; app.sizeOverride = [w, h];
    if (app.game) app.game.paused = true;
    try {
      for (let i = 0; i < views.length; i++) {
        const v = views[i];
        app.freeCam = !v.game;
        if (v.game) { /* car camera */ } else if (v.pos) app.look(v.pos, v.target); else app.lookTrack(v.s, v.d, v.h, v.ahead, v.d2, v.h2);
        if (v.fn) v.fn();
        app.renderer.resetHistory = true;
        for (let k = 0; k < frames; k++) frame(1 / 60);
        if (v.probe) v.nits = await app.pixels(v.probe);     // (uvs: the HDR radiance there, kept on the view)
        ctx.drawImage(canvas, (i % cols) * w, Math.floor(i / cols) * h);
      }
    } finally {
      app.sizeOverride = null; app.paused = wasPaused; app.freeCam = false;
      if (app.game) app.game.paused = gamePaused;
    }
    const blob = await new Promise((r) => sheet.toBlob(r, 'image/png'));
    const res = await fetch('/__save?name=' + name, { method: 'POST', body: blob });
    return `${await res.text()} ${sheet.width}x${sheet.height}` + (gpu.errors.length ? ` errors:${gpu.errors.length}` : '');
  };
  // Fast-forwards the race without rendering (seconds of game time).
  // auto: the AI drives the player's car (the green hands it to the player, so it is taken back there).
  app.sim = (seconds, auto = false, dt = 1 / 60) => {
    const g = app.game, pl = g.race.player;
    for (let t = 0; t < seconds; t += dt) { g.update(dt); if (auto && pl && !pl.aiActive && g.race.phase === 'racing') g.race.takeOver(pl); }
    return g.race.phase + ' t=' + g.race.time.toFixed(1);
  };
  // A race from grid slot `slot`, past the formation lap and `seconds` in, with the loop paused (for captures).
  // weather: a 'Weather' setting to race in; auto: the player's car is driven by the AI, so the camera travels at speed.
  app.devRace = (slot = 7, seconds = 9, weather, auto = false) => {
    if (weather) app.ui.settings.weather = weather;
    startRace({ playerSlot: slot, difficulty: 0.62, assists: {}, weather: app.ui.settings.weather });
    app.opening = app.flash = null; app.renderer.post.whiteout = 0;      // (measured and looked at from the driving view, with nothing over it)
    handlers.onSkipIntro(); app.game.skipFormation(); app.paused = true;
    return app.sim(seconds, auto);
  };
  // One step of the whole loop, for driving the game from a script when the tab is not animating.
  app.tick = (dt = 1 / 60) => { if (app.switching) return; frame(dt, flowTick(dt)); if (app.game && !app.studio.on) feedAudio(dt); }; // like loop(): no frames mid-switch
  // Stands on a circuit behind the title: a field of AI cars on it, the player's among them. (The game itself builds a
  // circuit only for a race: the title is the studio.) The choice of circuit is saved.
  app.switchCircuit = async (id) => {
    app.ui.setSetting('circuit', id);
    await switchCircuit(id);
    app.demo();
    return { id: app.world.id, ms: app.timings.switch, mem: { ...gpu.mem } };
  };
  app.demo = () => {
    const { weather, timeOfDay, car } = app.ui.settings;
    app.studio.hide();
    app.game.start({ car, weather, timeOfDay });
    app.game.race.player.aiActive = true;
    app.weather = weather; applyWeather(weather);
    app.ui.showTitle(); app.flow = 'title';
    frame(1 / 60);
  };
  // HDR radiance (nits, before exposure) of the last rendered frame at screen points uv = [[u, v], ...] (0..1, top left).
  app.pixels = async (uvs) => {
    const r = app.renderer, tex = r.targets.hdr, d = gpu.device;
    const buf = d.createBuffer({ size: 256 * uvs.length, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      const enc = d.createCommandEncoder();
      uvs.forEach(([u, v], i) => enc.copyTextureToBuffer(
        { texture: tex, origin: [Math.max(0, Math.min(r.width - 1, Math.floor(u * r.width))), Math.max(0, Math.min(r.height - 1, Math.floor(v * r.height)))] },
        { buffer: buf, offset: 256 * i, bytesPerRow: 256 }, [1, 1]));
      d.queue.submit([enc.finish()]);
      await buf.mapAsync(GPUMapMode.READ);
      const h = new Uint16Array(buf.getMappedRange().slice(0));
      buf.unmap();
      // (the target holds radiance pre-exposed: back to nits)
      return uvs.map((_, i) => [0, 1, 2].map((c) => Math.round(fromHalf(h[i * 128 + c]) / (r.preExp || 1))));
    } finally { buf.destroy(); }
  };
}

export { installDevHooks };
