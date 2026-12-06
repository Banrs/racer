// Developer, capture, and GPU profiling hooks attached to `app` (`window.__ag`).
import { gpu } from './gpu/device.js';
import { v3 } from './core/math.js';

function installDevHooks(app, { canvas, frame, flowTick, feedAudio, handlers, switchCircuit, isSwitching, nextTick }) {
  app.look = (pos, target) => {
    v3.copy(app.cam.pos, pos);
    const dx = target[0] - pos[0], dy = target[1] - pos[1], dz = target[2] - pos[2];
    app.cam.yaw = Math.atan2(-dx, -dz);
    app.cam.pitch = Math.atan2(dy, Math.hypot(dx, dz));
  };
  // camera placed in track coordinates: at (s, d) raised by h, looking at a point `ahead` metres further along
  app.lookTrack = (s, d = 0, h = 1.3, ahead = 40, d2 = 0, h2 = 0.6) => {
    const a = app.track.toWorld(s, d), b = app.track.toWorld(s + ahead, d2);
    app.look([a[0], a[1] + h, a[2]], [b[0], b[1] + h2, b[2]]);
  };
  app.renderFrames = async (n = 1, dt = 1 / 60) => {
    for (let i = 0; i < n; i++) frame(dt);
    await gpu.device.queue.onSubmittedWorkDone();
  };
  async function profileFrames(n, warmup, onSample) {
    const r = app.renderer, wasPaused = app.paused;
    app.paused = true; r.profile = true; r.profileLight = false;
    try {
      for (let i = 0; i < n; i++) {
        frame(1 / 60);
        await gpu.device.queue.onSubmittedWorkDone();
        await nextTick();
        const p = r.profiler && r.profiler.results;
        if (p && i > warmup) onSample(p, r.profiler.stats);
      }
      return r;
    } finally {
      r.profile = false; app.paused = wasPaused;
    }
  }
  // GPU timing from timestamp queries: renders n frames and returns the median frame time with a per-pass breakdown
  // and draw-call / triangle counts. Uses the current camera (set freeCam / sizeOverride first).
  app.gpuTime = async (n = 60) => {
    const totals = [], acc = {};
    let stats = null;
    const r = await profileFrames(n, 4, (p, st) => {
      totals.push(p.span);
      for (const [l, ms] of p.passes) acc[l] = (acc[l] || 0) + ms;
      stats = st;
    });
    totals.sort((a, b) => a - b);
    const k = totals.length || 1, passes = {};
    for (const l in acc) passes[l] = +(acc[l] / k).toFixed(3);
    let draws = 0, tris = 0;
    for (const l in stats || {}) { draws += stats[l].draws; tris += stats[l].tris; }
    return { median: +(totals[totals.length >> 1] || 0).toFixed(3), scale: r.renderScale, size: [r.width, r.height], passes, draws, tris, stats };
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
  async function saveShot(name, sheet, withSize) {
    const blob = await new Promise((r) => sheet.toBlob(r, 'image/png'));
    const res = await fetch('/__save?name=' + name, { method: 'POST', body: blob });
    return (await res.text()) + (withSize ? ` ${sheet.width}x${sheet.height}` : '') + (gpu.errors.length ? ` errors:${gpu.errors.length}` : '');
  }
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
    return saveShot(name, sheet, true);
  };
  // Filmstrip: steps the whole loop with tick(dt) at a fixed canvas size and stores every `every`-th frame (n tiles).
  // crop: [x, y, w, h] of the canvas to keep per tile (default: whole canvas scaled into the tile).
  app.film = async (name, n = 6, cols = 3, w = 960, h = 540, every = 1, dt = 1 / 60, crop = null) => {
    const tw = crop ? crop[2] : w, th = crop ? crop[3] : h, rows = Math.ceil(n / cols);
    const sheet = document.createElement('canvas'); sheet.width = cols * tw; sheet.height = rows * th;
    const ctx = sheet.getContext('2d'), wasPaused = app.paused;
    app.paused = true; app.sizeOverride = [w, h];
    try {
      for (let i = 0; i < n; i++) {
        for (let k = 0; k < every; k++) app.tick(dt);
        const sx = crop ? crop[0] : 0, sy = crop ? crop[1] : 0;
        ctx.drawImage(canvas, sx, sy, tw, th, (i % cols) * tw, Math.floor(i / cols) * th, tw, th);
      }
    } finally {
      app.sizeOverride = null; app.paused = wasPaused;
    }
    return saveShot(name, sheet, false);
  };
  // Fast-forwards the race without rendering (seconds of game time).
  app.sim = (seconds, dt = 1 / 60) => {
    const g = app.game;
    for (let t = 0; t < seconds; t += dt) g.update(dt);
    return g.race.phase + ' t=' + g.race.time.toFixed(1);
  };
  // A race from grid slot `slot`, past the formation lap and `seconds` in, with the loop paused (for captures).
  // weather: a 'Weather' setting to race in; auto: the player's car is driven by the AI, so the camera travels at speed.
  app.devRace = (slot = 7, seconds = 9, weather, auto = false) => {
    if (weather) app.ui.settings.weather = weather;
    handlers.onStart({ playerSlot: slot, difficulty: 0.62, assists: {}, weather: app.ui.settings.weather });
    handlers.onSkipIntro(); app.game.skipFormation(); app.paused = true;
    if (auto) app.game.race.player.aiActive = true;
    return app.sim(seconds);
  };
  // One full-size capture of a single view (see sheet for the view forms).
  app.shot = (name, view, w = 1600, h = 900, frames = 24) => app.sheet(name, [view], 1, w, h, frames);
  // A view from the car camera's side: lookCar wrapped as a sheet view.
  app.carView = (right, up, back, tUp = 0.45, i = -1) => ({ pos: [0, 0, 0], target: [0, 0, 1], fn: () => app.lookCar(i < 0 ? app.game.race.playerIndex : i, right, up, back, tUp) });
  // A view relative to a car (index in grid order): offset in the car's frame (right, up, back), looking at the car.
  app.lookCar = (i, right, up, back, tUp = 0.5) => {
    const rs = app.game.rs[i], c = app.game.race.cars[i];
    const p = [rs.pos[0] + c.right[0] * right + c.up[0] * up - c.fwd[0] * back, rs.pos[1] + c.right[1] * right + c.up[1] * up - c.fwd[1] * back, rs.pos[2] + c.right[2] * right + c.up[2] * up - c.fwd[2] * back];
    app.look(p, [rs.pos[0], rs.pos[1] + tUp, rs.pos[2]]);
  };
  // One step of the whole loop, for driving the game from a script when the tab is not animating.
  app.tick = (dt = 1 / 60) => { if (app.switching) return; flowTick(dt); frame(dt); feedAudio(dt); }; // like loop(): no frames mid-switch
  // Standard sheet views for sky and light checks: pit straight, lakeside toward the sun, forest straight, high valley
  // toward and away from the sun.
  app.skyViews = (t) => {
    const a = app.track.toWorld(60, 0), fn = () => app.dusk(t);
    return [
      { s: 60, d: 0, h: 1.6, ahead: 60, d2: 0, h2: 4, fn }, { s: 3350, d: 0, h: 1.6, ahead: 60, d2: 0, h2: 6, fn },
      { s: 1500, d: 2, h: 1.5, ahead: 25, d2: 6, h2: 0.4, fn },
      { pos: [a[0] + 600, a[1] + 380, a[2] + 900], target: [a[0] - 1500, a[1] + 900, a[2] - 1200], fn },
      { pos: [a[0] + 600, a[1] + 380, a[2] + 900], target: [a[0] + 3000, a[1] + 1400, a[2] + 1500], fn },
    ];
  };
  // A view from track position s looking toward the sun (yaw: radians to the side), for sun shafts and backlit clouds.
  app.sunView = (s, t, h = 1.6, yaw = 0) => ({ pos: [0, 0, 0], target: [0, 0, 1], fn: () => {
    app.dusk(t);
    const a = app.track.toWorld(s, 0), S = app.renderer.sunDir, c = Math.cos(yaw), sn = Math.sin(yaw);
    app.look([a[0], a[1] + h, a[2]], [a[0] + (S[0] * c - S[2] * sn) * 100, a[1] + h + S[1] * 100 + 3, a[2] + (S[0] * sn + S[2] * c) * 100]);
  } });
  // Sets the evening directly while the game is paused (developer sheets). (The race's own arc is pinned to it too:
  // on the grid the race pulls the evening back toward the start of its arc every frame.)
  app.dusk = (t) => { const g = app.game; g.evening = g.eveningTarget = t; if (g.sunArc) g.sunArc = [t, t]; app.setEvening(t); app.renderer.farfield.dirty = true; };
  // Circuit switch as the title menu does it (also persists the choice); resolves when the new world is up.
  app.switchCircuit = async (id) => {
    app.ui.setSetting('circuit', id);
    if (app.flow !== 'title') await switchCircuit(id);
    else while (isSwitching() || app.switching) {
      if (!isSwitching() && app.switching) throw new Error('circuit switch failed');
      await new Promise((r) => setTimeout(r, 50));
    }
    return { id: app.world.id, ms: app.timings.switch, mem: { ...gpu.mem } };
  };
  app.gpuMem = () => ({ ...gpu.mem });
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
      const f16 = (x) => { const e = (x >> 10) & 31, m = x & 1023, s = x >> 15 ? -1 : 1; return s * (e === 0 ? m / 1024 * 2 ** -14 : e === 31 ? Infinity : (1 + m / 1024) * 2 ** (e - 15)); };
      // (the target holds radiance pre-exposed: back to nits)
      return uvs.map((_, i) => [0, 1, 2].map((c) => Math.round(f16(h[i * 128 + c]) / (r.preExp || 1))));
    } finally { buf.destroy(); }
  };
  // Graphics benchmark: median GPU frame time (ms, native resolution, no upscaling) for every quality x size x view,
  // in a race paused 9 s after the start. views: sheet views (default: chase camera, pit straight, forest straight).
  // Returns { '<quality> <w>x<h>': { '<view>': { ms, top: [[pass, ms] x 6] } } } and restores the quality setting.
  app.bench = async ({ qualities = ['medium', 'high', 'ultra'], sizes = [[3840, 2160], [2560, 1440], [1920, 1080]], views, frames = 40 } = {}) => {
    const wasPaused = app.paused;
    if (!app.game || !app.game.race || app.game.demo) app.devRace(7, 9, 'clear');
    views = views || { chase: { game: true }, pit: { s: 60, d: 0, h: 1.6, ahead: 60, d2: 0, h2: 4 }, forest: { s: 1500, d: 2, h: 1.5, ahead: 25, d2: 6, h2: 0.4 } };
    const set = (k, v) => { app.ui.settings[k] = v; handlers.onSetting(k, v); };
    const was = app.ui.settings.quality, out = {}, gamePaused = app.game.paused;
    app.paused = true; app.game.paused = true;
    try {
      for (const q of qualities) {
        set('quality', q);
        for (const [w, h] of sizes) {
          app.sizeOverride = [w, h];
          const row = out[`${q} ${w}x${h}`] = {};
          for (const [name, v] of Object.entries(views)) {
            app.freeCam = !v.game;
            if (!v.game) { if (v.pos) app.look(v.pos, v.target); else app.lookTrack(v.s, v.d, v.h, v.ahead, v.d2, v.h2); }
            app.renderer.resetHistory = true;
            for (let k = 0; k < 12; k++) frame(1 / 60);
            const r = await app.gpuTime(frames);
            row[name] = { ms: r.median, top: Object.entries(r.passes).sort((a, b) => b[1] - a[1]).slice(0, 6) };
          }
        }
      }
    } finally {
      app.sizeOverride = null; app.freeCam = false; app.game.paused = gamePaused; app.paused = wasPaused;
      set('quality', was);
    }
    return out;
  };
}

export { installDevHooks };
