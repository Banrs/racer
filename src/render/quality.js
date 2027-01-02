import { clamp } from '../core/math.js';

// ---- quality: the scene renders to a pixel budget and is upsampled to the canvas ---------------------------------
// Fixed qualities render to a pixel budget (never below 0.6 of the canvas except on Low), times the user's scale;
// Auto starts at full resolution where it fits and lets measured GPU time move the scale between 0.5 and 1. Below 1
// FSR (fsr3.js) reconstructs display resolution from the jittered frames.
const BUDGET = { low: 1440 * 810, medium: 1920 * 1080, high: 2560 * 1440, ultra: 3840 * 2160 };
const LOD_BIAS = { low: 0.75, medium: 0.9, high: 1, ultra: 1.6 };
const SCALE_MIN = 0.5;
const FIXED_MIN = 0.35;                                // (the upscaler takes at most 3x)
const roundStep = s => Math.round(s * 20) / 20;

// Both a fixed preset and an Auto transition pass the resolved level to
// every renderer, including weather.
function applyTier(app, tier) {
  if (app.renderer) {
    app.renderer.lodBias = LOD_BIAS[tier] || 1;
    app.renderer.setQuality(tier);
    const post = app.renderer.post;
    post.motionBlur = !!app.ui.settings.motionBlur && tier !== 'low';
    if (app.studio?.kept) app.studio.kept.blur = post.motionBlur;  // restored after the drive out
    app.renderer.boardLights = app.ui.settings.boardLights !== false;
    post.lens = tier !== 'low';                        // flare ghosts and chromatic aberration
  }
  app.grass?.setQuality(tier);
  app.meadow?.setQuality(tier);
  app.trees?.setQuality(tier);
  app.rainFx?.setQuality(tier);
  app.fx?.setQuality(tier);
}

function configureScale(app) {
  const s = app.ui.settings, q = s.quality, user = s.renderScale || 1;
  // 0 = choose a starting point on the next resize; any other option keeps the scale Auto had settled on
  if (app.quality !== q || app.userScale !== user) app.dynScale = 0;
  app.quality = q;
  app.autoScale = !BUDGET[q];
  app.pixelBudget = BUDGET[q] || BUDGET.high;
  app.userScale = user;
  return q === 'auto' ? (app.autoTier || 'high') : q;
}

function sceneScale(app, w, h) {
  if (app.sizeOverride) return 1;
  const fit = Math.sqrt(app.pixelBudget / (w * h));
  let scale;
  if (app.autoScale) {
    if (!app.dynScale) app.dynScale = clamp(fit, SCALE_MIN, 1);
    scale = app.dynScale;
  } else scale = clamp(fit, app.quality === 'low' ? FIXED_MIN : 0.6, 1);
  // (the budget's own floor comes before the user's scale, which would otherwise do nothing on a 4K canvas)
  const floor = app.autoScale ? Math.min(SCALE_MIN, app.userScale) : FIXED_MIN;
  const requested = clamp(scale * app.userScale, floor, 1);
  return app.autoScale ? roundStep(requested) : requested;
}

// The display-sized reconstruction, motion blur, bloom and presentation
// buffers remain full size even as the scene resolution falls. Limit only
// the extra Retina pixels on Auto. Keep at least the CSS resolution.
function outputRatio(dpr, cssW, cssH, auto) {
  const ratio = Math.min(dpr || 1, 2);
  return auto ? Math.min(ratio, Math.max(1, Math.sqrt(3.15e6 / Math.max(1, cssW * cssH)))) : ratio;
}

// Submission pacing in milliseconds. WebGPU reports completion, not
// presentation. Estimate service from consecutive queue completions,
// excluding time the GPU spent waiting for a submission.
// Completions can be reported late, or only once per refresh: then the queue looks full while the GPU stands idle, and two
// frames in flight are not enough to hide the report's delay. The frames that start come through no report. So every few
// seconds a handful start as early as they can, with one more in flight, and if that makes more of them, the pacer gives
// up some of its wait (PACE: share of the wait, frames in flight), latency for frames. When it gains nothing, it takes it back.
const PACE = [[1, 2], [0.5, 2], [0, 2], [0, 3]], TOP = PACE.length - 1;
class FramePacer {
  constructor() {
    this.inflight = this.began = this.submitted = this.finished = 0;
    this.service = this.deviation = this.lateness = 0;
    this.level = 0;
    this.trial = false;
    this.span = this.patience = 1200;  // ms until the next trial; until the next step back down
    this.since = this.calm = this.held = 0;
    this._clear();
  }

  get depth() { return PACE[this.trial ? TOP : this.level][1]; }

  _clear() { this.sum = this.frames = this.worst = 0; }

  _judge(start) {
    const interval = start - this.began;
    if (!this.since || interval > 250) { this.since = this.calm = start; this.trial = false; this._clear(); return; }
    if (start - this.since < 4 * interval) return;                 // (the queue is settling to the new pace)
    this.sum += interval; this.frames++; this.worst = Math.max(this.worst, interval);
    if (this.frames < 24 || (!this.trial && start - this.since < this.span)) return;
    const mean = (this.sum - this.worst) / (this.frames - 1);
    if (this.trial) {
      this.trial = false;
      if (this.held > mean * 1.03) {
        // a step down that has just been tried and failed waits twice as long for its next turn
        this.patience = start - this.calm < 4000 ? Math.min(this.patience * 2, 40000) : 1200;
        this.level = Math.min(this.level + (this.held > mean * 1.1 ? 2 : 1), TOP);
        this.calm = start; this.span = 600;
      } else {
        this.span = Math.min(this.span * 1.6, 8000);
        if (this.level && start - this.calm > this.patience) { this.level--; this.calm = start; this.span = 600; }
      }
    } else if (this.level < TOP) { this.held = mean; this.trial = true; }
    else if (start - this.calm > this.patience) { this.level--; this.calm = start; this.span = 600; }
    this.since = start;
    this._clear();
  }

  submit(start, time) {
    this._judge(start);
    this.inflight++;
    this.began = start;
    this.submitted = time;
  }

  complete(submission, now) {
    this.inflight--;
    const busy = now - Math.max(submission, this.finished);
    this.finished = now;
    if (this.service > 0) {
      this.deviation += 0.2 * (Math.min(12, Math.abs(busy - this.service)) - this.deviation);
      this.service += 0.12 * (Math.min(busy, 100) - this.service);
    } else this.service = Math.min(busy, 50);
    return busy;
  }

  // Target a short overlap to cover completion reporting and GPU jitter.
  // Correct gradually to keep alternating loads (e.g. cached sun layers)
  // out of the movement step. Recover immediately if the queue ran dry.
  due(now = 0) {
    const overlap = Math.max(0, this.finished - this.submitted);
    const error = overlap - 3.5 - Math.min(8, this.deviation * 1.35);
    const correction = error * (error > 0 ? 0.22 : 0.33) - Math.max(0, 2.7 - overlap);
    const due = this.began + this.service + correction - this.lateness;
    return due > now ? now + (this.trial ? 0 : PACE[this.level][0]) * (due - now) : due;
  }

  woke(due, now) { this.lateness += 0.2 * (clamp(now - due, 0, 4) - this.lateness); }
}

// common display rates (Hz)
const RATES = [30, 50, 60, 72, 75, 90, 100, 120, 144, 165, 240];
const TIERS = ['low', 'medium', 'high', 'ultra'];
const MIN_DETAIL = [SCALE_MIN, 0.6, 0.7, 0.8];

// Work in seconds. Separate sustained missed frames from isolated stalls
// and from timer noise. The queue completion already used by the frame
// pacer supplies service time when GPU timestamps are unavailable.
class AutoQuality {
  constructor() { this.ticks = []; this.reset(); }

  reset() {
    this.cooldown = this.hold = this.cost = 0;
    // A step up that does not last (the woods come round every lap) costs a hitch and a frame without history each way.
    // Each one doubles the headroom's proving time, up to eight times; a step down after a long calm halves it.
    this.patience = 1; this.risen = Infinity;
    this._settle();
  }

  _settle() {
    this.warmup = 0.24;
    this.over = this.spare = 0;
    this._clear();
  }

  _clear() {
    this.elapsed = this.frames = this.busy = this.submits = 0;
    this.gpu = this.samples = this.longest = this.peak = 0;
  }

  // The interval (s) between two display ticks. Every 120 of them, the display's rate is what the fastest tenth shows. A
  // slower one (another monitor, a low-power mode) has to show twice, on a GPU that would keep up with the rate held so
  // far: one that is behind holds the ticks back too.
  tick(app, interval) {
    if (interval > 0.002) this.ticks.push(interval);
    if (this.ticks.length < 120) return;
    const seen = 1 / this.ticks.sort((a, b) => a - b)[12], now = app.refreshHz || 60, before = this.slower;
    const hz = RATES.reduce((a, b) => (Math.abs(b - seen) < Math.abs(a - seen) ? b : a));
    this.ticks.length = 0;
    this.slower = seen < now / 1.15 && this.cost > 0 && this.cost * now < 0.85 ? hz : 0;
    if (seen > now * 1.15 || (this.slower && before === hz)) { app.refreshHz = hz; this.reset(); }
  }

  update(app, dt, service, sample, phone) {
    const hz = clamp(app.refreshHz || 60, 30, 240);
    const period = 1 / Math.min(hz, (app.ui.settings.autoFps ?? 60) || hz);
    const elapsed = clamp(dt, 0, 0.075);
    this.cooldown -= elapsed;
    this.hold -= elapsed;
    this.risen += elapsed;
    if (this.warmup > 0) { this.warmup -= elapsed; return false; }
    this.frames++;
    this.elapsed += elapsed;
    this.longest = Math.max(this.longest, elapsed);
    if (service > 0) {
      const busy = Math.min(service, 0.075);
      this.busy += busy;
      this.peak = Math.max(this.peak, busy);
      this.submits++;
    }
    if (sample > 0 && sample < 0.1) { this.gpu += sample; this.samples++; }
    if (this.elapsed < 0.45 || this.frames < 9) return false;
    // Drop one outlier per window. A resize, shader compilation or an
    // unrelated task occupying the device briefly should not cost detail.
    const window = this.elapsed;
    const interval = (window - this.longest) / (this.frames - 1);
    const queue = this.submits > 1 ? (this.busy - this.peak) / (this.submits - 1) : 0;
    const gpu = this.samples ? this.gpu / this.samples : 0;
    this._clear();
    if (!queue && !gpu) return false;
    // Timestamp samples can include work from concurrent Metal command
    // buffers. Bound their influence using the measured queue throughput.
    const cost = this.cost = gpu && queue ? clamp(gpu, queue * 0.78, queue * 1.12) : gpu || queue;
    const tier = TIERS.indexOf(app.autoTier);
    const s = roundStep(clamp(app.dynScale * app.userScale, SCALE_MIN, 1));
    const top = roundStep(app.userScale);
    const floor = Math.min(top, MIN_DETAIL[tier]);
    const late = interval > period * 1.065 && Math.max(cost, queue) > period * 0.8;
    this.over = late ? this.over + window : 0;
    this.spare = !late && this.hold <= 0 && cost < period * 0.76 ? this.spare + window : 0;
    let next = s, level = tier;
    if (this.over >= 0.86) {
      // About a quarter of frame time (geometry, output passes) persists
      // across scale changes. Estimate a useful step in one resize.
      const budget = period * 0.95 / Math.max(cost, interval * 0.9);
      const fit = roundStep(s * Math.sqrt(Math.max(0.16, (budget - 0.27) / 0.73)));
      if (s > floor) next = Math.max(floor, Math.min(s - 0.05, fit));
      else if (tier > 0) {
        // Changing the lighting tier is preferable to starving the
        // reconstruction filter of samples while tracing expensive effects.
        level--;
        this.cooldown = 10;
      }
    } else if (this.spare >= 2.6 * this.patience && s < top) {
      const step = cost < period * 0.54 ? 0.15 : cost < period * 0.64 ? 0.1 : 0.05;
      next = Math.min(top, s + step);
    } else if (s >= top && this.spare >= 5.5 * this.patience && this.cooldown <= 0 && tier < (phone ? 2 : 3) &&
               cost < period * [0.54, 0.62, 0.36][tier]) {
      level++;
    }
    next = roundStep(next);
    if (next === s && tier === level) return false;
    if (level < tier || next < s) {
      this.hold = 2.5;
      this.patience = clamp(this.patience * (this.risen < 40 ? 2 : 0.5), 1, 8);
    } else { this.hold = 0.6; this.risen = 0; }
    this._settle();
    app.dynScale = next / app.userScale;
    app.autoTier = TIERS[level];
    return true;
  }
}

export { applyTier, configureScale, sceneScale, outputRatio, FramePacer, AutoQuality };
