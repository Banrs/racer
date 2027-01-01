// Keep polling menus while the canvas holds the last presentation. Render
// enough new samples after each change to converge the temporal filters.
class PausedFrames {
  constructor() { this.active = false; this.remaining = 0; }
  invalidate() { this.remaining = 8; }
  reuse(app, size, dpr, calm = false) {
    const { ui, studio, input } = app;
    const room = studio?.on && !studio.slide && !studio.film && !app.freeCam;
    if (room && ui.page === 'tracks') return true;    // the map covers the entire canvas
    const paused = ui.screen === 'pause' && app.game.paused && !ui.online && !app.online.active && !app.freeCam;
    const idle = room && calm && studio.camera.settled && (ui.screen === 'title' || (ui.page === 'garage' &&
      !input.keys.size && !input.pad.turn && !input.pad.tilt && !input.pad.zoom));
    if (!paused && !idle) {
      this.active = false;
      this.remaining = 0;
      return false;
    }
    const post = app.renderer.post;
    const w = app.sizeOverride?.[0] ?? size.w, h = app.sizeOverride?.[1] ?? size.h;
    if (idle && (!this.active || this.screen !== ui.screen || studio.model !== this.model)) this.invalidate();
    else if (!this.active) this.remaining = Math.max(1, this.remaining);
    else if (w !== this.w || h !== this.h || dpr !== this.dpr ||
             post.outputVersion !== this.output || post.headroom !== this.headroom) this.invalidate();
    this.active = true; this.screen = ui.screen; this.model = studio?.model;
    this.w = w; this.h = h; this.dpr = dpr;
    this.output = post.outputVersion; this.headroom = post.headroom;
    if (!this.remaining) return true;
    this.remaining--;
    return false;
  }
}

export { PausedFrames };
