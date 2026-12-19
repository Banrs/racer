import { clamp } from '../core/math.js';

// ---- quality: the scene renders to a pixel budget and is upsampled to the canvas ---------------------------------
// Fixed qualities render to a pixel budget (never below 0.6 of the canvas except on Low or an explicit user scale);
// Auto starts at full resolution where it fits and lets measured GPU time move the scale between 0.5 and 1. Below 1
// the TAA pass reconstructs display resolution from the jittered frames (temporal upscaling).
const BUDGET = { low: 1.15e6, medium: 2.1e6, high: 3.7e6, ultra: 8.3e6 };
const LOD_BIAS = { low: 0.75, medium: 0.9, high: 1, ultra: 1.6 };
// Supersampling cap: FSR 3.1.6 is an upscaler/Native-AA filter (renderScale <= 1.0); TAAU allows supersampling on Auto->Ultra.
const SS_MAX = 1.5, SS_PIXELS = 12e6, SCALE_MIN = 0.5;
const scaleMax = (app, w, h) => {
  if (app.renderer?.post?.aa === 'fsr') return 1;
  return app.quality === 'auto' && app.autoTier === 'ultra' ? clamp(Math.sqrt(SS_PIXELS / (w * h)), 1, SS_MAX) : 1;
};

// Both a fixed preset and an Auto transition pass the resolved level to
// every renderer, including weather. No AA choice changes these budgets.
function applyTier(app, tier) {
  if (app.renderer) {
    app.renderer.lodBias = LOD_BIAS[tier] || 1;
    app.renderer.setVolumetricQuality(tier);           // Low: cloud panorama only, no froxel light
    app.renderer.setLightQuality(tier);                // reflections, occlusion, bounce light, shadow detail
    const post = app.renderer.post;
    post.motionBlur = !!app.ui.settings.motionBlur && tier !== 'low';
    app.renderer.boardLights = app.ui.settings.boardLights !== false;
    post.lens = tier !== 'low';                        // flare ghosts and chromatic aberration
  }
  if (app.grass) { app.grass.density = tier === 'low' ? 0 : tier === 'medium' ? 0.6 : 1; app.grass.setQuality(tier); }
  if (app.trees) app.trees.setQuality(tier);
  app.rainFx?.setQuality?.(tier);
  app.fx?.setQuality?.(tier);
}

function configureScale(app) {
  const s = app.ui.settings, q = s.quality;
  app.quality = q;
  app.autoScale = !BUDGET[q];
  app.pixelBudget = BUDGET[q] || BUDGET.high;
  app.userScale = s.renderScale || 1;
  app.dynScale = 0;                                    // 0 = choose a starting point on the next resize
  app.tierMax = undefined;
  app.tierCooldown = 0;
  app.tierClock = 0;
  return q === 'auto' ? (app.autoTier || 'high') : q;
}

function sceneScale(app, w, h) {
  if (app.sizeOverride) return 1;
  const fit = Math.sqrt(app.pixelBudget / (w * h));
  let scale;
  if (app.autoScale) {
    if (!app.dynScale) app.dynScale = clamp(fit, SCALE_MIN, 1);
    scale = app.dynScale;
  } else scale = Math.min(1, fit);
  const floor = app.quality === 'low' ? 0.35 : Math.min(app.autoScale ? SCALE_MIN : 0.6, app.userScale);
  return Math.round(clamp(scale * app.userScale, floor, scaleMax(app, w, h)) * 20) / 20;
}

export { SCALE_MIN, applyTier, configureScale, sceneScale, scaleMax };
