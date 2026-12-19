// The WebGPU canvas keeps its last presentation while the DOM pause menu
// responds to input. A resize or a display/graphics change needs fresh
// temporal samples. Never freeze a network race behind the menu.
class PausedFrames {
  constructor() { this.active = false; this.remaining = 0; }
  invalidate() { this.remaining = 8; }
  reuse(app, size, dpr) {
    if (app.ui.screen !== 'pause' || !app.game.paused || app.ui.online || app.online.active ||
        app.freeCam || app.game.race.planning) {
      this.active = false;
      this.remaining = 0;
      return false;
    }
    const post = app.renderer.post;
    const w = app.sizeOverride?.[0] ?? size.w, h = app.sizeOverride?.[1] ?? size.h;
    if (!this.active) this.remaining = Math.max(1, this.remaining);
    else if (w !== this.w || h !== this.h || dpr !== this.dpr ||
             post.outputVersion !== this.output || post.headroom !== this.headroom) this.invalidate();
    this.active = true;
    this.w = w; this.h = h; this.dpr = dpr;
    this.output = post.outputVersion; this.headroom = post.headroom;
    if (!this.remaining) return true;
    this.remaining--;
    return false;
  }
}

export { PausedFrames };
