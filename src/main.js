// Alpenglow — boot, game flow, main loop and developer hooks.
import { gpu, initGPU, GpuUnsupportedError } from './gpu/device.js';
import { m4, v3, clamp, DEG } from './core/math.js';
import { sunAt } from './core/sun.js';
import { getTrack } from './world/track/track.js';
import { prepareCircuit } from './world/track/surveyedroad.js';
import { circuitById, CIRCUITS } from './world/circuits/index.js';
import { bakeTextures, PHONE } from './render/textures.js';
import { generateTerrain, TerrainSampler, configureTerrain } from './world/terrain/terraingen.js';
import { Terrain } from './world/terrain/terrain.js';
import { Road } from './world/track/roadmesh.js';
import { Trees } from './world/vegetation/trees.js';
import { Grass } from './world/vegetation/grass.js';
import { Renderer } from './render/renderer.js';
import { Cars } from './render/cars.js';
import { People } from './render/people.js';
import { Particles } from './render/particles.js';
import { Rain } from './render/rain.js';
import { StaticScene } from './render/static.js';
import { RtScene } from './render/rtscene.js';
import { buildTrackside } from './world/trackside/trackside.js';
import { createSignAtlas } from './world/trackside/signs.js';
import { installDevHooks } from './devhooks.js';
import { prototypeCar } from './world/carslot.js';
import { loadCarModels } from './world/carassets.js';
import { loadDriverBody, loadDriverHelmet } from './world/people/assets.js';
import { DriverRig } from './world/people/rig.js';
import { Game, raceSeed } from './game/game.js';
import { Input } from './game/input.js';
import { CAMERA_MODES } from './game/camera.js';
import { createOnline } from './game/online.js';
import { loadProfile, saveProfile, bestOf, raceReport, applyReport } from './game/profile.js';
import { loadSeason, saveSeason, recordRound, setGrid, standings, seasonSummary } from './game/season.js';
import { loadTrace, saveTrace } from './game/trial.js';
import { classify, lapTargets } from './game/qualifying.js';
import { Engineer } from './game/engineer.js';
import { createUI, fmtLap, AID_KEYS, ASSIST_KEYS, assistsOf } from './ui/ui.js';
import { GameAudio } from './audio/audio.js';
import { steerLevel } from './sim/aids.js';
import { WEATHER_GRIP } from './sim/params.js';
import { Weather } from './sim/weather.js';
import { Lightning } from './render/lightning.js';

const canvas = document.getElementById('gfx');
const diag = document.getElementById('diag');
const DEV = location.hostname === 'localhost' || location.hostname === '127.0.0.1';

const app = {
  ready: false, renderer: null, track: null, terrain: null, sampler: null, ui: null, audio: null, game: null,
  cam: { pos: v3.create(60, 60, 300), yaw: 0, pitch: -0.2, world: m4.create() },
  sizeOverride: null, paused: false, timings: {}, flow: 'boot', introClock: 0, lastOptions: null,
  pixelBudget: 3.0e6, autoScale: true, userScale: 1, dynScale: 1, scaleClock: 0, scaleHold: 0, gpuBusy: false, _polled: false,
  engineer: new Engineer(fmtLap), engineerT: 0,
};
if (DEV) window.__ag = app;
if (DEV) app.gpu = gpu;        // (developer read-backs)

function showError(text) {
  if (!DEV && app.ready) return;                       // after boot, players never see raw diagnostics
  diag.hidden = false;
  diag.textContent = (diag.textContent ? diag.textContent + '\n\n' : '') + text;
}
window.addEventListener('error', (e) => showError(`${e.message}\n${e.filename}:${e.lineno}`));
window.addEventListener('unhandledrejection', (e) => showError(String((e.reason && e.reason.stack) || e.reason)));

const nextTick = () => new Promise((r) => setTimeout(r, 0));

// Sun position from the race's time parameter (core/sun.js): a compressed evening, t = -1 mid-afternoon .. 0 golden
// hour .. 1 deep blue hour .. 2 night, or below -2 the clock of a summer day (morning, midday).
// Once the twilight has gone (the sun 12 degrees down) the scene's light is a full moon, high in the south-east
// (risen opposite the sunset), with the stars.
const MOON_EL = 31 * DEG, MOON_AZ = 62 * DEG;
app.setEvening = (t) => {
  const { dir, el } = sunAt(t);
  app.evening = t;
  if (app.renderer) {
    const r = app.renderer, moon = el < -12 * DEG;
    r.sunSin = Math.sin(el);
    r.setMoonlit(moon);
    if (moon) v3.set(r.sunDir, Math.cos(MOON_EL) * Math.cos(MOON_AZ), Math.sin(MOON_EL), Math.cos(MOON_EL) * Math.sin(MOON_AZ));
    else v3.set(r.sunDir, dir[0], dir[1], dir[2]);
    // floodlights come up as the sun gets low (matches the lamp materials in static.js)
    const k = clamp((0.11 - Math.sin(el)) / 0.095, 0, 1);
    app.renderer.lights.level = k * k * (3 - 2 * k);
    r.vol.setClock(t);                                 // morning valley fog by the clock (volumetrics.js)
  }
};

function updateCamera() {
  const c = app.cam;
  const cy = Math.cos(c.yaw), sy = Math.sin(c.yaw), cp = Math.cos(c.pitch), sp = Math.sin(c.pitch);
  // yaw 0 looks toward -Z (north); positive yaw turns left (toward -X, west)
  const fwd = [-sy * cp, sp, -cy * cp];
  const right = v3.normalize([0, 0, 0], v3.cross([0, 0, 0], fwd, [0, 1, 0]));
  const up = v3.cross([0, 0, 0], right, fwd);
  m4.fromBasis(c.world, right, up, [-fwd[0], -fwd[1], -fwd[2]], c.pos);
}

// ---- quality: the scene renders to a pixel budget and is upsampled to the canvas ---------------------------------
// Fixed qualities render to a pixel budget (never below 0.6 of the canvas except on Low or an explicit user scale);
// Auto starts at full resolution where it fits and lets measured GPU time move the scale between 0.5 and 1. Below 1
// the TAA pass reconstructs display resolution from the jittered frames (temporal upscaling).
const BUDGET = { low: 1.15e6, medium: 2.1e6, high: 3.7e6, ultra: 8.3e6 };
const LOD_BIAS = { low: 0.75, medium: 0.9, high: 1, ultra: 1.6 };
// Supersampling cap: FSR 3.1.6 is an upscaler/Native-AA filter (renderScale <= 1.0); TAAU allows supersampling on Auto->Ultra.
const SS_MAX = 1.5, SS_PIXELS = 12e6, SCALE_MIN = 0.5;
const scaleMax = (w, h) => {
  if (app.renderer?.post?.aa === 'fsr') return 1;
  return app.quality === 'auto' && app.autoTier === 'ultra' ? clamp(Math.sqrt(SS_PIXELS / (w * h)), 1, SS_MAX) : 1;
};
// a fresh start for the measured GPU cost, with no scale change for `hold` seconds
const restartScale = (hold) => { app.gpuAvg = 0; app.latAvg = 0; app.scaleClock = 0; app.scaleHold = hold; app._profTimer = 0.5; app._profBurst = 0; };
// Weather ('Weather' setting): water on the track (0 dry .. 1 soaked), rain falling (0..1), cloud cover (above 1.1
// the layer has no gaps), a closed deck lit from within (overcast), the altitude of the layer's base and top (m: a rain
// deck hangs low enough to take the summits), how much of the sun the cloud shadow takes, and how much the camera
// opens up under the cloud (the haze follows the rain itself: applySky). genus: the other cloud genera
// (stratocumulus share of the low layer, altocumulus, altostratus, cirrostratus; see clouds.js). (The tyres' grip in
// each is WEATHER_GRIP, in sim/params.js.)
const WEATHER = {
  clear: { wet: 0, rain: 0, cover: 0.55, cirrus: 0.55, genus: [0.35, 0.5, 0.15, 0.2], overcast: 0, shade: 0.82, expose: 1 },
  drying: { wet: 0.55, rain: 0, cover: 0.72, cirrus: 0.8, genus: [0.65, 0.55, 0.5, 0.45], overcast: 0, shade: 0.86, expose: 1.1 },
  rain: { wet: 0.85, rain: 1, cover: 1.2, cirrus: 0, genus: [0, 0, 0, 0], overcast: 1, shade: 1, expose: 1.1 },
};
// Circuit cloud altitudes (m ASL) and genus multipliers per regional summer climate (base/top per weather: clear/drying/rain).
const CLIMATE = {
  arvenne: { zero: 750, base: [2700, 2300, 1600], top: [5300, 4900, 4800], mid: 5000, high: 9800, cover: 0, genus: [0.55, 1.2, 0.7, 0.9], cirrus: 1 },
  sarthe: { zero: null, base: [1350, 1050, 650], top: [4000, 3700, 3800], mid: 4200, high: 9500, cover: -0.05, genus: [0.8, 0.8, 0.8, 1.2], cirrus: 1.25 },
  spa: { zero: null, base: [1550, 1250, 750], top: [4200, 3800, 3800], mid: 4200, high: 9500, cover: 0.08, genus: [1.6, 1, 1.4, 1], cirrus: 0.9 },
  eifel: { zero: null, base: [1650, 1350, 850], top: [4300, 3900, 3900], mid: 4200, high: 9500, cover: 0.06, genus: [1.5, 1, 1.3, 1], cirrus: 0.9 },
};
const climateOf = (id) => CLIMATE[id] || (id === 'nordschleife' || id === 'nurburgring24h' ? CLIMATE.eifel : CLIMATE.arvenne);
const CLEAR_HAZE = 0.000035;
const SKIES = [WEATHER.clear, WEATHER.drying, WEATHER.rain];       // a weather state's cloud 0, 0.5 and 1 (sim/weather.js)
const wxNow = {}, wxGenus = [0, 0, 0, 0], wxStrikes = [];
// The session's weather (by default: a hotlap is always clear, whatever the setting). Weather that moves (storm,
// changeable) is the race's own timeline (sim/weather.js), which weatherFrame() follows from then on.
function applyWeather(weather = app.weather ?? app.ui.settings.weather) {
  const race = app.game?.race;
  app.wx = race && race.weather.kind === weather ? race.weather : new Weather(weather);
  app.wxT = null;
  app.lightning?.clear();
  applySky(app.wx.sample(race ? race.time : 0, wxNow));
}
// The sky, the air and the track for a weather state: the presets above at cloud 0, 0.5 and 1 and blends between (the
// still settings land on their own preset exactly), the rain's rate and the water on the track as they are.
function applySky(st) {
  const r = app.renderer;
  if (!r) return;
  const k = clamp(st.cloud, 0, 1) * 2, i = Math.min(Math.floor(k), 1), f = k - i, A = SKIES[i], B = SKIES[i + 1];
  const mix = (a, b) => a + (b - a) * f;
  r.wetness = st.water; r.rain = st.rain;
  r.clouds.overcast = mix(A.overcast, B.overcast); r.clouds.shadowStrength = mix(A.shade, B.shade);
  // cloud heights for this circuit, as world y
  const C = climateOf(app.world ? app.world.def.id : 'arvenne'), zero = C.zero ?? (app.track ? app.track.datum : 0);
  r.clouds.coverage = mix(A.cover, B.cover) + C.cover; r.clouds.cirrus = Math.min(mix(A.cirrus, B.cirrus) * C.cirrus, 1);
  for (let j = 0; j < 4; j++) wxGenus[j] = Math.min(mix(A.genus[j], B.genus[j]) * C.genus[j], 1);
  r.clouds.genus = wxGenus;
  r.clouds.base = mix(C.base[i], C.base[i + 1]) - zero; r.clouds.top = mix(C.top[i], C.top[i + 1]) - zero;
  r.clouds.mid = C.mid - zero; r.clouds.high = C.high - zero;
  // The haze: the clear day's, a little more under a grey deck and over a wet track's evaporation, and the falling
  // rain's own. Raindrops are millimetres across, so they take twice their cross-section out of a beam, half of it
  // diffracted within a fraction of a degree, which still reaches the eye: what dims and greys the view is the
  // other half, pi N0 / (2 L^3) over the Marshall-Palmer spectrum (N0 8e6 per m^4, L = 4100 R^-0.21 per m): 1.8e-4
  // per metre at 1 mm/h, 7.9e-4 at 10 and 1.25e-3 at 21, visibilities of 16, 3.8 and 2.4 km (Atlas 1953 measured
  // about 2 km in 20 mm/h). It is the rain's, so it goes when a shower ends, under a sky that stays closed for
  // minutes. (fog.x is the extinction at the base of a height fog whose two layers sum to 2.5 times it there.)
  const L = 4100 * Math.pow(Math.max(st.rate, 0.1), -0.21);
  const rainExt = st.rate > 0.05 ? Math.PI * 8e6 / (2 * L * L * L) : 0;
  const clearAir = CLEAR_HAZE * (1 + 0.4 * clamp(st.cloud, 0, 1) + 0.3 * st.water);
  r.fog[0] = clearAir + rainExt / 2.5;
  r.vol.clearShare = clearAir / r.fog[0];
  r.vol.setWeather(st.rate);              // (the valley fog thins with the rain's rate)
  r.exposureBias = mix(A.expose, B.expose);
  if (app.rainFx) { app.rainFx.amount = Math.pow(st.rain, 0.7); app.rainFx.rate = st.rate; }
  if (app.game) app.game.wet = st.water;
}
// Weather that moves, once a frame: the race's clock sets the sky, and the lightning that struck since the last frame
// flashes (and, a distance's worth of seconds later, thunders). A clock wound back (a flashback) strikes nothing.
function weatherFrame(race) {
  const wx = app.wx;
  if (!wx || !wx.dynamic || !race || race.weather !== wx) return;
  const t = race.time;
  applySky(wx.sample(t, wxNow));
  if (app.wxT !== null && t > app.wxT && t - app.wxT < 1) {
    const cam = app.game.camera.world;
    for (const s of wx.strikesBetween(app.wxT, t, wxStrikes)) {
      app.lightning.strike(s, [cam[12], cam[13], cam[14]], app.renderer.clouds.base);
      app.audio?.thunder(s.dist, s.az, cam, s.ground);
    }
  }
  app.wxT = t;
}
function applyTier(tier) {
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
function applyQuality() {
  const s = app.ui.settings, q = s.quality;
  app.quality = q;
  app.autoScale = !BUDGET[q];
  app.pixelBudget = BUDGET[q] || BUDGET.high;
  app.userScale = s.renderScale || 1;
  app.dynScale = 0;                                    // 0 = choose a starting point on the next resize
  app.tierMax = undefined;
  app.tierCooldown = 0;
  app.tierClock = 0;
  restartScale(2);
  const tier = q === 'auto' ? (app.autoTier || 'high') : q;
  if (app.renderer) {
    const post = app.renderer.post;
    post.aa = s.antiAlias === 'taa' ? 'taa' : 'fsr';  // FSR 3.1 Native AA, or the legacy TAA (a switch resets the history)
    if (post.hdrWanted !== (s.hdr !== false)) {
      post.hdrWanted = s.hdr !== false;
      post.setOutput(post.hdrWanted);
    }
    post.hdrSettings = s;                              // the HDR peak and paper white (read every frame: post.hdrPeak)
    if (!app.hdrWatch && typeof matchMedia === 'function') {
      // the window moved to (or from) an HDR display: re-check support and re-pick the output
      app.hdrWatch = matchMedia('(dynamic-range: high)');
      app.hdrWatch.addEventListener?.('change', () => post.setOutput(post.hdrWanted));
    }
  }
  applyTier(tier);
  applyWeather();
}
// the canvas's CSS size, kept by a ResizeObserver (reading clientWidth every frame forced a layout after the HUD's writes)
const cssSize = { w: 0, h: 0 };
if (typeof ResizeObserver === 'function') new ResizeObserver(() => { cssSize.w = canvas.clientWidth; cssSize.h = canvas.clientHeight; }).observe(canvas);
function resize() {
  let w, h;
  if (app.sizeOverride) { [w, h] = app.sizeOverride; } else {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    w = Math.floor((cssSize.w || canvas.clientWidth) * dpr); h = Math.floor((cssSize.h || canvas.clientHeight) * dpr);
  }
  w = Math.max(16, w); h = Math.max(16, h);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const r = app.renderer;
  if (!app.sizeOverride) {
    const fit = Math.sqrt(app.pixelBudget / (w * h));
    let scale;
    if (app.autoScale) {
      if (!app.dynScale) app.dynScale = clamp(fit, SCALE_MIN, 1);
      scale = app.dynScale;
    } else scale = Math.min(1, fit);
    const floor = app.quality === 'low' ? 0.35 : Math.min(app.autoScale ? SCALE_MIN : 0.6, app.userScale);
    r.renderScale = Math.round(clamp(scale * app.userScale, floor, scaleMax(w, h)) * 20) / 20;
  } else r.renderScale = 1;
  r.resize(w, h);
}
// In Auto, trade resolution for frame rate, calmly: GPU time comes from timestamp queries (submit-to-done latency
// as a fallback, which also counts queueing, so it is only trusted when frames are actually late). The scale drops
// a step after 1.5 s over budget and climbs only after 4 s with clear headroom at the next step up, 6 s after a drop.
// The budget follows the display: the refresh interval is measured at boot (an idle rAF cadence) and the GPU may use
// 85% of it (60 Hz: 14 ms, 120 Hz: 7 ms, 144 Hz: 5.9 ms; never asked to beat 165 Hz or allowed past 30 Hz).
let GPU_BUDGET = 0.0125, GPU_HEADROOM = 0.0095;
// phones and tablets (coarse primary pointer, multi-touch): Auto starts at Medium and stops at High
app.autoTier = PHONE ? 'medium' : 'high';
function setRefresh(hz) {
  app.refreshHz = hz;
  const period = 1 / clamp(hz, 30, 165);
  GPU_BUDGET = period * 0.85; GPU_HEADROOM = period * 0.66;
}
// common display rates, and the one nearest hz
const RATES = [30, 50, 60, 72, 75, 90, 100, 120, 144, 165, 240];
const nearestRate = (hz, rates) => rates.reduce((a, b) => (Math.abs(b - hz) < Math.abs(a - hz) ? b : a));
// median rAF interval over n idle frames, snapped to a common display rate
async function measureRefresh(n = 40) {
  const ts = [];
  // (a background tab gets no frames: give up after 1.5 s and assume 60 Hz)
  await new Promise((done) => {
    let raf = 0, settled = false;
    const finish = () => { if (settled) return; settled = true; clearTimeout(timer); cancelAnimationFrame(raf); done(); };
    const timer = setTimeout(finish, 1500);
    const f = (t) => { ts.push(t); if (ts.length > n) finish(); else raf = requestAnimationFrame(f); };
    raf = requestAnimationFrame(f);
  });
  const d = ts.slice(2).map((t, i) => t - ts[i + 1]).filter((x) => x > 2 && x < 60).sort((a, b) => a - b);
  if (d.length < 8) return 60;
  return nearestRate(1000 / d[d.length >> 1], RATES);
}
function adaptScale(dt) {
  const r = app.renderer;
  if (!app.autoScale || app.sizeOverride || document.hidden) { r.profile = false; return; }
  const step = Math.min(dt, 0.05);
  let sample = 0;
  if (gpu.features.has('timestamp-query')) {
    // Duty-cycle GPU timestamp queries in Auto: sample a 4-frame burst every 0.5 s instead of wrapping every frame.
    app._profTimer = (app._profTimer || 0) + step;
    if (app._profBurst > 0) {
      r.profile = true; r.profileLight = true;
      app._profBurst--;
    } else if (app._profTimer >= 0.5) {
      app._profTimer = 0;
      app._profBurst = 3;
      r.profile = true; r.profileLight = true;
    } else {
      r.profile = false;
    }
    const res = r.profiler && r.profiler.results;
    if (res && res !== app.lastProf) { app.lastProf = res; sample = res.span / 1000; }
  } else if (!app.gpuBusy) {
    const t0 = performance.now();
    app.gpuBusy = true;
    gpu.device.queue.onSubmittedWorkDone().then(() => {
      app.gpuBusy = false;
      const lat = Math.min(performance.now() - t0, 100) / 1000;
      // (a frame is late when it took over 1.5 refresh intervals, whatever the display's rate)
      app.latAvg = (app.latAvg || 0) + (Math.min(lat, dt > 1.5 / (app.refreshHz || 60) ? lat : GPU_BUDGET * 0.9) - (app.latAvg || 0)) * 0.1;
    }, () => { app.gpuBusy = false; });
  }
  if (sample > 0) app.gpuAvg = app.gpuAvg ? app.gpuAvg + (Math.min(sample, 0.05) - app.gpuAvg) * 0.35 : sample;
  else if (app.latAvg) app.gpuAvg = app.latAvg;
  app.scaleHold -= step;
  const s = app.dynScale || 1, cost = app.gpuAvg, sMax = scaleMax(canvas.width, canvas.height);
  if (!cost) return;
  if (cost > GPU_BUDGET && s > SCALE_MIN) app.scaleClock += step;
  else if (s < sMax && app.scaleHold <= 0 && cost * ((s + 0.05) / s) ** 2 < GPU_HEADROOM) app.scaleClock -= step;
  else app.scaleClock *= Math.max(0, 1 - step * 2);
  // Auto moves across all four tiers (low..ultra): up after 6 s at full resolution with headroom, down after 3 s
  // over budget at low scale. After a step-down, cool down for 20 s instead of permanently locking out higher tiers.
  if (app.quality === 'auto') {
    const TIERS = ['low', 'medium', 'high', 'ultra'], ti = TIERS.indexOf(app.autoTier || 'high');
    if (app.tierCooldown > 0) {
      app.tierCooldown -= step;
      if (app.tierCooldown <= 0) app.tierMax = undefined;
    }
    const top = Math.min(app.tierMax ?? 3, PHONE ? 2 : 3);
    if (s >= 1 && app.scaleHold <= 0 && cost < GPU_HEADROOM * 0.75 && ti < top) app.tierClock = (app.tierClock || 0) + step;
    else if (s <= 0.6 && cost > GPU_BUDGET && ti > 0) app.tierClock = (app.tierClock || 0) - step;
    else app.tierClock = (app.tierClock || 0) * Math.max(0, 1 - step);
    if (app.tierClock > 6 || app.tierClock < -3) {
      if (app.tierClock < 0) { app.tierMax = ti - 1; app.tierCooldown = 20; }
      app.autoTier = TIERS[ti + (app.tierClock > 0 ? 1 : -1)];
      applyTier(app.autoTier);
      app.tierClock = 0; restartScale(4);
      return;
    }
  }
  if (app.scaleClock > 1.5) {
    // (straight to the scale the measured cost asks for: every change restarts the temporal filters, and a staircase
    // of small steps showed as shadows and exposure settling again and again)
    app.dynScale = Math.max(SCALE_MIN, Math.min(s - 0.05, Math.floor(s * Math.sqrt(GPU_BUDGET * 0.92 / cost) * 20) / 20));
    restartScale(6);
  } else if (app.scaleClock < -4) {
    app.dynScale = Math.min(sMax, s + 0.05);
    restartScale(2);
  }
}

// ---- audio feed ---------------------------------------------------------------------------------------------------
const audioSnap = {
  listener: { pos: [0, 0, 0], vel: [0, 0, 0], fwd: [0, 0, -1], right: [1, 0, 0], interior: 0 },
  player: null, rivals: [], env: { evening: 0, crowd: 0, forest: 0, open: 1 },
};
const audioPlayer = { rpm: 0, rpmIdle: 3000, rpmMax: 15000, carClass: 'lmh', cylinders: 10, turboSpool: 0, throttle: 0, brake: 0, gear: 1, shifting: false, speed: 0, boost: 0, regen: 0, tc: false, limiter: false, kerb: 0, draft: 0, wheels: null, airBrake: 0, aeroMove: 0 };
const audioRivalPool = Array.from({ length: 20 }, () => ({ pos: null, vel: null, fwd: null, rpm: 0, throttle: 0, speed: 0, shifting: false, carClass: 'lmh', cylinders: 10, s: 0, id: 0 }));
const AUDIO_REFL = [0.55, 0.9, 0.75, 0.3, 0.95, 0];   // barrier reflectivity by track BARRIER code: armco, wall, wall+fence, tyres, pit wall, none
let audioWing = -1;
function feedAudio(dt) {
  const g = app.game, race = g.race, au = app.audio;
  if (!au || !au.ok || !race) return;
  const cam = g.camera, w = cam.world, li = audioSnap.listener, pl = race.player, fc = race.cars[pl ? race.playerIndex : g.follow];
  li.pos[0] = w[12]; li.pos[1] = w[13]; li.pos[2] = w[14];
  li.right[0] = w[0]; li.right[1] = w[1]; li.right[2] = w[2];
  li.fwd[0] = -w[8]; li.fwd[1] = -w[9]; li.fwd[2] = -w[10];
  li.vel[0] = fc.vel[0]; li.vel[1] = fc.vel[1]; li.vel[2] = fc.vel[2];
  // (at a Le Mans start the camera is in the cabin only once the driver is: g.lmCam, cam.lmInCabin)
  li.interior = cam.orbit > 0 ? 0 : g.lmCam ? (cam.lmInCabin ? 1 : 0) : cam.mode === 0 ? 0 : (cam.lookBack || cam.view === 'tcam') ? 0.35 : 1;
  li.nose = li.interior >= 0.9 && !g.lmCam && (cam.view === 'nose' || cam.view === 'wing') ? 1 : 0;
  const hud = app.ui.screen === 'hud' || app.ui.screen === 'intro';
  if (pl && hud) {
    const p = pl.p, a = audioPlayer, ae = pl.aero;
    a.rpm = pl.rpm; a.rpmIdle = p.idleRpm; a.rpmMax = p.limiterRpm; a.carClass = p.carClass; a.cylinders = p.cylinders; a.turboSpool = pl.turboSpool || 0;
    a.throttle = pl.throttle; a.brake = pl.brake; a.gear = pl.gear;
    a.shifting = pl.shiftTimer > 0; a.speed = pl.speed; a.boost = p.boostPower > 0 ? pl.motorPower / p.boostPower : 0; a.regen = p.regenPower > 0 ? pl.regenPower / p.regenPower : 0; a.tc = pl.tcActive;
    a.limiter = pl.rpm >= p.redline && pl.throttle > 0.5; a.kerb = pl.kerbRumble; a.draft = pl.draft; a.wheels = pl.wheels;
    if (ae) {
      const wing = ae.frontFlap + ae.rearWing + ae.lowDrag;
      a.airBrake = ae.airBrake; a.aeroMove = audioWing < 0 ? 0 : clamp(Math.abs(wing - audioWing) / Math.max(dt, 1e-3) * 0.5, 0, 1);
      audioWing = wing;
    }
    audioSnap.player = a;
  } else { audioSnap.player = null; audioWing = -1; }
  const rv = audioSnap.rivals;
  rv.length = 0;
  for (let i = 0; i < race.cars.length; i++) {
    const c = race.cars[i];
    if (c === pl && hud) continue;
    const o = audioRivalPool[rv.length] || (audioRivalPool[rv.length] = {});
    o.pos = c.pos; o.vel = c.vel; o.fwd = c.fwd; o.rpm = c.rpm; o.throttle = c.throttle; o.speed = c.speed;
    o.shifting = c.shiftTimer > 0; o.carClass = c.p.carClass; o.cylinders = c.p.cylinders; o.s = c.s; o.id = i;
    rv.push(o);
  }
  const e = audioSnap.env, tr = app.track, L = tr.length, s = fc.s;
  const near = s > L - 90 || s < 300 ? 1 : 0;
  e.crowd += (near - e.crowd) * Math.min(1, dt * 1.5);
  const f = app.sampler.forest(fc.pos[0], fc.pos[2]);
  e.forest += (f - e.forest) * Math.min(1, dt * 2);
  e.open = 1 - e.forest * 0.7; e.evening = g.evening; e.speedWind = fc.speed;
  // the barriers beside the car (they throw its own sound back), and where along the lap the listener is (occlusion)
  const ti = Math.floor(tr.wrapS(s) / tr.ds) % tr.n, tL = tr.barType[0][ti], tR = tr.barType[1][ti];
  e.wallL = tr.wall[0][ti] - fc.d; e.wallR = tr.wall[1][ti] + fc.d;
  e.reflL = AUDIO_REFL[tL] ?? 0.5; e.reflR = AUDIO_REFL[tR] ?? 0.5; e.postsL = tL === 0; e.postsR = tR === 0;
  e.s = s; e.trackLen = L;
  e.rain = wxNow.rate ? wxNow.rate / 10 : 0; e.wet = app.renderer.wetness;
  li.roof = li.interior > 0.5 && app.behindGlass;
  au.update(dt, audioSnap);
}

// ---- game flow ----------------------------------------------------------------------------------------------------
const QUALITY_KEYS = new Set(['quality', 'renderScale', 'antiAlias', 'motionBlur', 'boardLights', 'hdr']);
const STEER_KEYS = new Set(AID_KEYS);
const ASSIST_SET = new Set(ASSIST_KEYS);

// ?hotlap[=circuit]&car=<id>: one flying lap alone (run-up from 1 km before the line; circuit defaults to Spa)
const HOTLAP = (() => {
  const q = new URLSearchParams(location.search);
  return q.has('hotlap') ? { circuit: q.get('hotlap') || 'spa', car: q.get('car') } : null;
})();

// Audio plays again on a title, a race's start or its results, unless the tab is hidden or the GPU is lost (app.paused).
function wakeAudio() { app.audio?.setPaused(document.hidden || !!app.paused); }
// o: the race as the menus set it (ui.js start, ui/career.js): car, cars, playerSlot, difficulty, assists, field, start,
// weather, timeOfDay, laps or duration (a timed race) in place of the circuit's own laps, hotlap (a time trial),
// season ({ index, name, rounds }: a season's round, with its grid order and seed; qualified: the grid is one the
// driver qualified for), qualify ({ rivals }: with hotlap, the round's qualifying lap), net (a network race).
function startRace(o) {
  const g = app.game, ui = app.ui, def = app.world.def;
  app.lastOptions = o;
  const weather = o.weather ?? ui.settings.weather;
  g.inputEnabled = false;
  g.haloInCockpit = ui.settings.haloInCockpit;
  const timeOfDay = o.timeOfDay || ui.settings.timeOfDay, car = o.car || ui.settings.car, laps = o.hotlap ? 1 : o.laps ?? def.laps;
  g.start({ car, playerSlot: o.playerSlot, cars: o.cars, difficulty: o.difficulty, assists: o.assists,
    field: o.field ?? ui.settings.field,
    start: o.start, startF1: o.startF1 ?? ui.settings.startF1, startLM: o.startLM ?? ui.settings.startLM, laps, duration: o.duration, hotlap: o.hotlap, qualify: o.qualify,
    order: o.order, best: o.hotlap ? loadTrace(def.id, car) : null,            // (a time trial runs against the best lap on record)
    tyres: o.net || o.hotlap ? null : o.tyres ?? ui.settings.tyres,            // (tyres that wear: a race against rivals on this machine)
    weather, grip: WEATHER_GRIP[weather] ?? 1, timeOfDay, seed: o.seed ?? raceSeed(), ...o.net });     // (an online race: the server's seed)
  app.engineer.reset(); app.engineerT = 0;
  ui.online = !!o.net;
  app.weather = weather;
  applyWeather(weather);
  wakeAudio();
  app.input.shaper.level = steerLevel(o.assists || {});
  ui.restrictSetting('camera', g.camera.views);
  g.camera.mode = Math.max(0, CAMERA_MODES.indexOf(ui.settings.camera));
  g.camera.reset();
  ui.showIntro({ grid: g.race.playerIndex + 1, circuit: def.name, length: def.officialLength ?? app.track.length, laps, duration: g.race.duration, cars: g.race.cars.length, weather, timeOfDay,
    tyres: g.race.player?.tyres?.compound.name,
    kicker: o.net ? 'Online race' : o.season ? `${g.quali ? 'Qualifying · ' : ''}Round ${o.season.index + 1} of ${o.season.rounds} · ${o.season.name}` : o.hotlap ? 'Time trial' : undefined,
    quali: g.quali && lapTargets(g.quali),
    medals: g.medals, medal: g.medals ? bestOf(loadProfile(), def.id, car)?.medal : undefined });
  app.flow = 'intro'; app.introClock = 0; app.countLast = 99; app.lastStartLights = 0;
}
// keepDemo: the demo race warmUp() just started is kept (building a race costs up to a second on a phone)
// keepMenu: the title menu stays on the page it was on (after a circuit chosen there has loaded)
// lobby: the title menu opens on the network lobby (back from a network race)
function toTitle(focus, keepDemo = false, keepMenu = false, lobby = false) {
  if (!app.world) return; // a circuit switch is under way; it shows the title when the new world is up
  const def = app.world.def;
  if (!keepDemo) startDemo();
  app.ui.online = false;
  app.ui.showTitle({ circuit: def.name, length: def.officialLength ?? app.track.length, laps: def.laps, focus, keepMenu, lobby });
  app.flow = 'title';
  wakeAudio();                                        // (out of a pause menu too: an online race can end behind it)
}
function enterHud() {
  app.ui.showHud(); app.flow = 'race';
  if (app.game) app.game.inputEnabled = true;
  if (app.game?.isLeMansBoarding()) {
    try { canvas.requestPointerLock?.()?.catch?.(() => {}); } catch { /* ignore */ }
  }
  const race = app.game.race;
  // (online the server holds the car until the green, so there is no launch to prime)
  if (race.lemans && race.phase === 'grid') app.ui.message('Wait for lights out · WASD sprint · E door · C eye cam', 'info', 5);
  else if (race.standingStart && race.phase === 'grid' && !app.ui.online) app.ui.message('Hold throttle for lights out', 'info', 4);
}

function startDemo(car = app.ui.settings.car) {
  const { weather, timeOfDay } = app.ui.settings;
  // the backdrop shows the chosen conditions: the weather, and the middle of the chosen time of day's sun path
  app.game.start({ demo: true, car, weather, timeOfDay, grip: WEATHER_GRIP[weather] ?? 1 });
  app.weather = weather;
  applyWeather(weather);
  app.ui.restrictSetting('camera', app.game.camera.views);
}
// In a network race the room's AI drives this car while the driver cannot see the road: the tab hidden, or the
// pause menu over it. Back in view, the car comes back where the AI has it.
const netAway = () => app.online.away(document.hidden || app.ui.screen === 'pause');
// (in a network race the host asks the server; the others cannot skip)
const skipFormation = () => (app.ui.online ? app.online.skip() : app.game.skipFormation());

const handlers = {
  onStart(o) {
    if (!app.audio.ok) app.audio.init().then(applyVolumes);
    // (a season's round on another circuit: the race starts when its world is up)
    if (switching) switching.then(() => startRace(o), () => {}); else startRace(o);
  },
  onRestart() { startRace(app.lastOptions); },
  // a network race: from its results back to the lobby; from the pause menu, out of it altogether
  onQuit() {
    if (!app.ui.online) toTitle();
    else if (app.flow === 'results') app.online.backToLobby();
    else { app.online.leave(); toTitle(); }
  },
  // (a network race goes on behind the pause menu, with the room's AI driving this car until the menu closes)
  onPause() { if (!app.ui.online) app.game.paused = true; app.audio.setPaused(true); netAway(); },
  onResume() { app.game.paused = false; app.audio.setPaused(false); netAway(); },
  onSkipIntro() { if (app.flow === 'intro') enterHud(); },
  onRespawn() { app.game.respawn(); },
  onSkipFormation() { if (app.flow === 'race') skipFormation(); },
  onConnect({ address, name }) { if (!app.audio.ok) app.audio.init().then(applyVolumes); app.online.connect(address, name); },
  onLobbyStart() { app.online.start(); },
  onLeave() { app.online.leave(); toTitle(1); },
  hdrNote: () => app.renderer?.post?.hdrNote || '',   // why HDR output is not on, for the Graphics menu
  onSetting(key, value) {
    const g = app.game, canDemo = app.flow === 'title' && !app.switching && app.world && g;
    if (key === 'camera' && g) { g.camera.mode = Math.max(0, CAMERA_MODES.indexOf(value)); g.camera.reset(); }
    else if (key === 'haloInCockpit' && g) g.haloInCockpit = value;
    else if (QUALITY_KEYS.has(key)) applyQuality();
    else if (key === 'weather' && canDemo) startDemo();          // (a race keeps the weather it started with)
    else if (key === 'timeOfDay' && canDemo) startDemo();
    else if (key.startsWith('vol')) applyVolumes();
    else if (ASSIST_SET.has(key)) {
      const assists = assistsOf(app.ui.settings);
      if (app.lastOptions) app.lastOptions.assists = assists;
      if (g?.race && g.player) g.race.setAssists(assists);
    }
    else if (key === 'circuit' && app.flow === 'title') switchCircuit(value).catch((e) => console.error(e));
    else if (key === 'car' && canDemo) startDemo(value);
    if (STEER_KEYS.has(key)) app.input.shaper.level = steerLevel(app.ui.settings);   // key ramps per steering level
    if (app.online.active) { app.online.setting(key, value); if (key === 'car') app.online.profile(); }
    if (app.audio.ok) app.audio.ui('select');
  },
};

// ---- worlds: everything that depends on the circuit, built and released as a unit ------------------------------
// GPU buffers and textures created while a world is built are recorded (gpu.scope) and destroyed with it.
async function buildWorld(id, progress) {
  const def = circuitById(id), w = { id, def }, t0 = performance.now();
  gpu.scope = w.gpu = [];
  try {
    await prepareCircuit(def);
    w.track = getTrack(id);
    configureTerrain(def.env);
    await progress(0.05, def.env.kind === 'alpine' ? 'Sculpting the valley' : 'Sculpting the countryside');
    w.terrainTex = await generateTerrain(w.track);
    w.sampler = new TerrainSampler(w.terrainTex.cpu);
    w.terrain = new Terrain(w.terrainTex, def.env);
    await progress(0.4, 'Laying the circuit');
    w.road = new Road(w.track);
    // All three allocate into the current world. Finish them before releasing that scope on error.
    const built = await Promise.allSettled([w.terrain.init(), app.renderer.setTerrain(w.terrainTex), w.road.init()]);
    for (const result of built) if (result.status === 'rejected') throw result.reason;
    await progress(0.55, 'Raising the grandstands');
    w.rt = new RtScene();                               // the venue's triangles, for ray-traced reflections
    w.scene = new StaticScene(w.rt);
    w.trackside = buildTrackside(w.track, w.sampler, w.scene);
    w.rt.build();
    // These signal overlays are switched at draw time. Only the permanent gantry is in the static reflection BVH.
    w.scene.rt = null;
    const startLamps = w.trackside.startLamps.map((mesh) => {
      w.scene.add(mesh, false, 'start lamp');
      return { chunk: w.scene.chunks.at(-1), count: mesh.icount };    // switched off once the scene is packed
    });
    let lit = 0;
    w.setStartLights = (count) => {
      if (count === lit) return;
      lit = count;
      startLamps.forEach(({ chunk, count: indices }, i) => { chunk.mesh.indexCount = i < lit ? indices : 0; });
    };
    for (const L of w.trackside.lights) app.renderer.lights.addStatic(L);
    app.renderer.lights.build();
    await w.scene.init(await createSignAtlas(def.signs)); await progress(0.7, 'Planting the forest');
    for (const L of startLamps) L.chunk.mesh.indexCount = 0;      // (packing needs the real counts)
    w.trees = new Trees(w.track, w.sampler);
    await w.trees.init();
    w.grass = new Grass(w.track, w.sampler);
    await w.grass.init();
  } catch (e) {
    for (const o of w.gpu) { try { o.destroy(); } catch (x) { /* already gone */ } }
    throw e;
  } finally { gpu.scope = null; }
  w.buildMs = Math.round(performance.now() - t0);
  return w;
}
function installWorld(w) {
  const r = app.renderer;
  w.drawables = [w.terrain, w.road, w.scene, w.trees, w.grass];
  // world geometry draws before the cars, as it always has
  for (const d of w.drawables) { const i = r.drawables.indexOf(app.cars); if (i >= 0) r.drawables.splice(i, 0, d); else r.add(d); }
  app.world = w;
  r.setScene(w.rt, w.scene.signTex);
  Object.assign(app, { track: w.track, sampler: w.sampler, terrain: w.terrain, terrainTex: w.terrainTex, road: w.road, scene: w.scene, trackside: w.trackside, trees: w.trees, grass: w.grass });
  app.game = new Game({ track: w.track, cars: app.cars, people: app.people, driverRig: app.driverRig, models: app.carModels, sampler: w.sampler, input: app.input, setEvening: app.setEvening, setStartLights: w.setStartLights, lights: r.lights, renderer: r, fx: app.fx, dev: DEV });
  // circuit outline for the minimap
  const tr = w.track, step = 6, np = Math.floor(tr.n / step), pts = new Float32Array(np * 2);
  for (let i = 0; i < np; i++) { pts[i * 2] = tr.px[i * step]; pts[i * 2 + 1] = tr.pz[i * step]; }
  const idx = (s) => Math.min(np - 1, Math.round(tr.wrapS(s) / tr.length * np));
  app.ui.setTrack({ points: pts, sectorMarks: [idx(tr.sectors[0]), idx(tr.sectors[1])], name: w.def.name, length: tr.length, corners: tr.corners.filter((c) => c.name && !c.minor).map((c) => ({ name: c.name, index: idx(c.apex) })) });
  applyQuality();
}
function disposeWorld(w) {
  if (!w) return;
  for (const d of w.drawables ?? []) app.renderer.remove(d);          // (none if it was never installed)
  for (const o of w.gpu) o.destroy();
  w.gpu.length = 0;
  if (app.world === w) app.world = null;
}
// The first frame bakes the impostor atlas. Wait for that draw before showing the title.
async function warmUp() {
  app.setEvening(0.34);
  startDemo();
  frame(1 / 60);
  await gpu.device.queue.onSubmittedWorkDone();
}
// (beforeInstall: at boot, the cars, whose models may still be building in their worker. It runs once buildWorld has
// closed the world's allocation scope, so what it allocates is not released with the world.)
async function loadWorld(id, progress, beforeInstall) {
  const w = await buildWorld(id, progress);
  try {
    await beforeInstall?.();
    installWorld(w);
    await warmUp();
    return w;
  } catch (e) {
    disposeWorld(w);
    throw e;
  }
}
// Rebuilds the world in place for another circuit (the page is never reloaded). Requests made while a switch is
// running are queued; only the latest one is built.
let switching = null, switchWanted = null;
async function switchCircuit(id) {
  switchWanted = id;
  if (switching) return switching;
  const wasAudioPaused = app.audio?.paused;
  app.audio?.setPaused(true);
  let failed = false;
  switching = (async () => {
    while (switchWanted && (!app.world || switchWanted !== app.world.id)) {
      const next = switchWanted, def = circuitById(next), t0 = performance.now();
      app.switching = true;
      app.ui.setLoading(0.02, 'Leaving the circuit', def.name);
      await nextTick();
      disposeWorld(app.world);
      try {
        await loadWorld(next, (p, label) => { app.ui.setLoading(0.05 + p * 0.9, label, def.name); return nextTick(); });
      } catch (e) {
        switchWanted = null;
        app.ui.showError('This circuit could not be built', 'Reload the page to try again. ' + (e && e.message ? e.message : String(e)));
        throw e;
      }
      app.timings.switch = Math.round(performance.now() - t0);
      app.switching = false;
    }
    toTitle(undefined, true, true);
  })();
  try { await switching; } catch (e) { failed = true; throw e; } finally {
    switching = null; app.switching = failed;
    if (!failed && !wasAudioPaused && !document.hidden) app.audio?.setPaused(false);
  }
}
// A finished session goes on record, and what it earned onto its results (r: game.results()): a season's round into
// the season's tables (r.season: the round's summary and the player's championship place), the drive onto the
// driver's card (r.report, r.card: game/profile.js), a time trial's new best lap into storage with its trace.
// A network race is not entered.
function finishSession(r) {
  const o = app.lastOptions || {}, g = app.game, id = app.world.def.id, car = o.car || app.ui.settings.car;
  if (o.net) return r;
  const profile = loadProfile(), season = o.season && loadSeason(), waiting = season && season.rounds.length === o.season.index;
  // (qualifying: the grid the lap earned is the round's; a lap run again replaces it)
  if (waiting && r.qualifying) { if (setGrid(season, r.qualifying.grid)) saveSeason(season); }
  // (the round is entered once: the season must still be waiting for it)
  else if (waiting) {
    const round = recordRound(season, r.classification);
    saveSeason(season);
    r.season = { ...round, standing: standings(season).drivers.find((d) => d.isPlayer).place };
    if (round.over) profile.seasons.push(seasonSummary(season));
  }
  r.report = raceReport({ mode: r.trial ? 'trial' : o.season ? 'season' : 'race', circuit: id, car, place: r.place, cars: r.cars, bestLap: r.bestLap, fastest: r.bestLapIsFastest,
    dsq: r.dsq, difficulty: o.difficulty ?? app.ui.settings.difficulty, medal: r.trial?.medal, medals: r.trial?.medals, counted: !(r.trial?.flashbacks > 0), ...r.drive,
    pole: !!o.season?.qualified && r.drive.grid === 1 });
  r.card = applyReport(profile, r.report);
  saveProfile(profile);
  if (r.trial?.newBest) saveTrace(id, car, g.bestLap, g.bestTrace);
  return r;
}
// What the pit wall sees, for the race engineer (game/engineer.js): the HUD's last snapshot, the rain to come when the
// weather moves, the water on the track now (a race on tyres that wear), and the race's fastest lap.
const wxAhead = {};
function engineerView(g) {
  const s = g.snap, race = g.race, wx = race.weather, fl = race.bestLapCar;
  return { phase: s.phase, time: race.time, lap: s.lap, laps: s.laps, place: s.place, cars: s.cars, lastLap: s.lastLap, bestLap: s.bestLap, gapAhead: s.gapAhead, gapBehind: s.gapBehind,
    timeLeft: s.timeLeft, flagged: s.flagged, rain: wx.dynamic ? (t) => wx.sample(t, wxAhead).rate : null,
    tyres: s.tyres, water: s.tyres ? wx.sample(race.time, wxAhead).water : 0,
    fastest: fl >= 0 ? { code: g.entries[fl].code, time: race.bestLap, mine: fl === race.playerIndex } : null };
}
function applyVolumes() {
  const s = app.ui.settings;
  app.audio.setVolume({ master: s.volMaster, engine: s.volEngine, effects: s.volEffects, ambience: s.volEffects });
}

function flowTick(dt) {
  const g = app.game, ui = app.ui, inp = app.input, race = g.race, pl = race.player;
  const onHud = ui.screen === 'hud';
  const lmBoarding = g.isLeMansBoarding();
  if (app._wasLmBoarding && !lmBoarding && onHud) {
    const camName = CAMERA_MODES[g.camera.mode];
    if (camName && ui.settings.camera !== camName) ui.setSetting('camera', camName, false);
  }
  app._wasLmBoarding = lmBoarding;
  const mouseLockActive = onHud && !g.paused && !app.freeCam && lmBoarding;
  inp.mouseCapture = mouseLockActive;
  const wantCursor = mouseLockActive ? 'none' : '';
  if (document.body.style.cursor !== wantCursor) {
    document.body.style.cursor = wantCursor;
    canvas.style.cursor = wantCursor;
  }
  if (!mouseLockActive && document.pointerLockElement === canvas) {
    try { document.exitPointerLock?.(); } catch { /* ignore */ }
  }
  g.inputEnabled = onHud;
  inp.touch = ui.touch;
  inp.poll(dt, pl ? pl.speed : 0);
  app._polled = true; app._pollHud = onHud;           // (a poll taken on a menu never drives the car, see frame())
  // gamepad drives the menus through ui.nav; the keyboard is handled by the UI itself
  const pad = inp.pad;
  for (const k of ['up', 'down', 'left', 'right', 'accept', 'back']) if (pad[k] && !onHud) ui.nav(k);
  if (pad.pause) ui.nav('pause');
  const a = inp.actions;
  if (onHud && !g.paused) {
    if (a.camera) {
      const lmView = g.cycleCamera();
      if (lmView) ui.message(lmView === 'eye' ? 'Eye cam' : 'Chase cam', 'info', 1.5);
      else ui.setSetting('camera', CAMERA_MODES[g.camera.mode]);
    }
    if (a.respawn) g.respawn();
    if (a.skip) skipFormation();
  }
  if (a.netStats) app.netStats = !app.netStats;
  const st = app.netStats && app.online.active ? app.online.net.stats : null;
  ui.setNetStats(st && `round trip ${st.rtt} ms · jitter ${st.jitter} ms\nothers predicted ${Math.round(st.extrapolatedMs)} ms ahead of their newest state\n`
    + `${st.snapshotsPerSecond} snapshots/s · in ${st.inKBps} KB/s · out ${st.outKBps} KB/s`);
  if (app.flow === 'intro') { app.introClock += dt; if (app.introClock > 5) enterHud(); }
  // countdown beeps on the rolling start
  if (onHud && pl && !race.standingStart && race.phase === 'formation' && app.audio.ok) {
    const c = Math.ceil(race.timeToGreen);
    if (c !== app.countLast && c >= 1 && c <= 3) app.audio.ui('count');
    app.countLast = c;
  }
  if (onHud && pl && race.startLights !== app.lastStartLights) {
    if (race.startLights > 0 && app.audio.ok) app.audio.ui('count');
    app.lastStartLights = race.startLights;
  }
  const cw = g.camera.world;
  for (const e of g.events) {
    const mine = pl && e.car === race.playerIndex;
    const myCol = e.type === 'collision' && pl && (e.a === race.playerIndex || e.b === race.playerIndex);
    const nearCol = e.type === 'collision' && !myCol && e.x !== undefined && Math.hypot(e.x - cw[12], e.z - cw[14]) < 120;
    const isFinalLapCross = e.type === 'lap' && e.lap >= race.laps;
    const isGreen = e.type === 'green' && !g.demo && onHud;
    if (app.audio.ok && !isFinalLapCross) {
      if ((e.type === 'lap' && mine && e.lap === race.laps - 1 && race.laps > 1 && !e.best && !race.duration) || e.type === 'timeUp') app.audio.ui('final');
      else if (mine || myCol || nearCol || isGreen) app.audio.event(e, mine || isGreen || myCol);
    }
    if (!pl) continue;
    if (e.type === 'jumpStart' && mine) ui.message(e.dsq ? 'Jump start — DISQUALIFIED' : 'Jump start  +' + e.penalty + ' s', 'warn', e.dsq ? 9 : 6);
    if (e.type === 'doorPrompt' && mine) ui.message('Press E to open door', 'info', 4);
    if (e.type === 'respawn' && mine && e.limits) ui.message('Put back where you left the circuit', 'warn', 4);
    if (e.type === 'flashback' && mine) ui.message('Flashback ' + e.count + '  (hold F)', 'info', 2);
    // a timed race: the time is up (the lap the leader is on is the last), then the leader takes the flag
    if (e.type === 'timeUp') ui.message(pl.place === 1 ? 'Time is up · Final lap' : 'Time is up · The leader’s lap is the last', 'flag', 5);
    if (e.type === 'flag' && !mine && !pl.finished) ui.message('The leader has the flag · Finish this lap', 'flag', 4);
    if (e.type === 'lap' && mine && e.lap <= race.laps) {
      if (g.quali) { const q = classify(g.quali, e.time); ui.message(q.place === 1 ? 'Pole position  ' + fmtLap(e.time) : 'P' + q.place + ' on the grid · +' + q.rows[q.place - 1].gap.toFixed(3) + ' to pole', q.place === 1 ? 'best' : 'good', 5); }
      else if (e.overallBest) ui.message('Fastest lap  ' + fmtLap(e.time), 'best', 4);
      else if (e.best && e.lap > 1) ui.message('Personal best  ' + fmtLap(e.time), 'good', 3.5, 'time');
    }      // (a place gained needs no banner: the tower's rows and the place figure move)
  }
  if (app.game.lapSaved) { app.game.lapSaved = false; ui.message('Lap saved for analysis', 'info', 5); }
  // the race engineer's radio, twice a second (not in a time trial)
  if (onHud && !g.paused && pl && g.snap && ui.settings.engineer && !g.opts.hotlap && (app.engineerT += dt) >= 0.5) {
    const line = app.engineer.update(app.engineerT, engineerView(g));
    app.engineerT = 0;
    if (line) ui.message(line.text, line.kind, line.seconds, 'radio');
  }
  if (app.flow === 'race' && g.state === 'finished' && g.finishClock > 4.5) {
    ui.showResults(finishSession(g.results())); app.flow = 'results';
    wakeAudio();                                        // (an online race finishes behind the pause menu too)
  }
}

// One rendered frame. With a game running the car camera drives the view unless a developer view (freeCam) is active.
function frame(dt) {
  resize();
  const g = app.game;
  const polled = app._polled; app._polled = false;
  app.renderer.simDt = dt;                            // game time this frame: 0 while a race is paused (cars.js wipers)
  app.lightning.update(dt, app.renderer, wxNow.rate || 0);   // (the flashes of strikes before this frame's)
  if (g && g.race) {
    // the road lays its rubber along the race's racing line (built with the race; once per line)
    const line = g.race.line, t = g.race.track;
    if (app.road && app.road.track === t) {
      app.road.setLeMans(g.race.lemans);
      if (line && t && t._rubberLine !== line) {
        t._rubberLine = line;
        t.lineD = Float32Array.from({ length: t.n }, (_, i) => line.offsetAt(i * t.ds));
        app.road.updateData();
      }
    }
    g.camera.aspect = app.renderer.width / app.renderer.height;
    // (a pad press that closed a menu this frame, B to resume or A to skip the intro, is not also a shift or Overtake)
    const extInp = polled ? (app._pollHud && app.ui.screen === 'hud' && !g.paused && g.race.player ? app.input.state : null) : undefined;
    app.online.update(dt);              // (a network race: the other cars and the race clock, before the step)
    g.update(dt, extInp);
    weatherFrame(g.race);
    if (g.paused) { app.fx.update(0); app.renderer.simDt = 0; }   // (a paused race freezes its spray, sparks, rain and wipers)
    const ui = app.ui;
    // Project the halo from the camera and car pose used for this render, then upload the wheel display.
    if (ui.screen === 'hud') ui.update(g.snapshot());
    const wd = ui.onboard.display;
    if (wd.dirty) { wd.dirty = false; app.cars.updateDisplay(wd.levels); }
    if (!app.freeCam) {
      app.renderer.fovY = g.camera.fovY;
      const pl = g.race.player, post = app.renderer.post;
      // rain on the lens of a camera outside the car (none from the driver's seat), driven back by the air when the
      // camera rides on the car
      // From the seat of a closed car the rain is on its windscreen (render/windscreen.js); from an open car's it is on
      // the helmet's visor, a lens of its own a few centimetres from the eye.
      const fi = app.cars.cabinCar ?? -1, glass = g.inCabin && app.cars.glassOf(fi, post.glass.frame);
      app.behindGlass = !!glass;                       // (and the rain drums on its glass and roof: feedAudio)
      const spray = post.glass.sprayAhead(g.race, pl, app.renderer.wetness), ride = pl && !(g.camera.orbit > 0) ? pl.speed : 0;
      post.glass.sky = app.renderer.atmo.cubeView;
      const fxDt = app.renderer.simDt;                 // (and the water on the lens, visor and glass)
      post.lensWater.set(glass ? 0 : app.rainFx.amount, ride, fxDt, g.inCabin ? 'visor' : 'lens', glass ? 'glass' : g.camera.view, spray);
      post.glass.set(glass ? post.glass.frame : null, app.rainFx.amount, pl ? pl.speed : 0, fxDt, glass ? app.cars.modelIndex[fi] + ':' + fi : '', app.renderer.time + dt, fi, spray, g.race.cars[fi]?.accel);
      app.renderer.render(g.camera.world, dt);
      return;
    }
  }
  // (the free camera and the capture sheets have no lens out in the rain)
  app.renderer.post.glass.set(null); app.renderer.post.lensWater.set(0); app.behindGlass = false;
  updateCamera();
  app.renderer.fovY = (app.fovOverride || 55) * DEG;
  app.renderer.render(app.cam.world, dt);
}

let last = 0, lastRaf = 0, inflight = 0;
const dtWin = [];
// Frames in flight: submitted to the GPU and not yet finished. Without a cap the loop kept submitting while the GPU
// was behind, and up to six frames queued between an input and its picture (measured: 54 ms from the input poll to
// the GPU finishing that frame at 1080p, 131 ms at 2160p, at five to six frames each). A frame that would exceed the
// cap is skipped whole, input poll included, so the next one samples the controls when the GPU can take it (the
// frame-latency cap of DXGI's SetMaximumFrameLatency and NVIDIA Reflex, which keep the render queue near empty).
// Two keep the GPU fed while the CPU builds the next frame; one is the lowest latency, with a bubble each frame.
app.maxInflight = 2;
// When the GPU is still busy at a display tick, the next frame is not queued behind it there and then: it starts just
// before the GPU comes free (predicted from how long the last frames took from submission to completion), or when it
// does. Queued at the tick, a frame sat behind the one in flight for whatever that one still had to run: with frames
// of 20 ms on a 60 Hz display that wait cycled between 0 and 17 ms, 8 ms on average, of controls sampled and then
// left waiting. Started late, the controls are read a millisecond or two before the GPU takes the frame, and the GPU
// is as busy as before (the frame rate is the same). At most one frame per display tick, as before.
let pendingStart = false, startTimer = 0, lastSubmit = 0, lastDone = 0, busyAvg = 0;
const canRun = () => app.ready && !app.paused && !app.switching;
function startFrame(t) {
  pendingStart = false;
  if (startTimer) { clearTimeout(startTimer); startTimer = 0; }
  const dt = last ? clamp((t - last) / 1000, 0, 0.1) : 1 / 60; last = t;
  flowTick(dt);
  frame(dt);
  feedAudio(dt);
  adaptScale(dt);
  inflight++;
  const sub = lastSubmit = performance.now();
  const done = () => {
    inflight--;
    // (how long the GPU had the frame: from its submission, or from when the frame before it finished)
    const now = performance.now(), busy = now - Math.max(sub, lastDone);
    lastDone = now;
    busyAvg = busyAvg ? busyAvg + (Math.min(busy, 100) - busyAvg) * 0.2 : busy;
    if (pendingStart && inflight === 0 && canRun() && !document.hidden) startFrame(now);
  };
  gpu.device.queue.onSubmittedWorkDone().then(done, done);
}
function loop(t) {
  requestAnimationFrame(loop);
  const rdt = lastRaf ? clamp((t - lastRaf) / 1000, 0, 0.1) : 1 / 60; lastRaf = t;
  // the display can be faster than measured at boot (a throttled iframe before the first tap, low-power mode):
  // every 2 s, if the 10th-percentile frame interval beats the current rate, adopt the faster one
  if (rdt > 0.002) {
    dtWin.push(rdt);
    if (dtWin.length >= 120) {
      const q = dtWin.sort((a, b) => a - b)[12], hz = 1 / q;
      if (hz > (app.refreshHz || 60) * 1.15) setRefresh(nearestRate(hz, RATES.slice(2)));
      dtWin.length = 0;
    }
  }
  if (!canRun()) { last = t; pendingStart = false; return; }
  if (inflight === 0) { startFrame(t); return; }
  if (inflight >= app.maxInflight) return;          // (the next frame's step spans the skipped interval)
  // (a second tick with the frame still waiting: completion is slow to be reported here, so queue it as before)
  if (pendingStart || !(busyAvg > 0)) { startFrame(t); return; }
  pendingStart = true;
  // 4 ms ahead of the predicted completion: the report of it trails the GPU by 2-3 ms, and the frame takes about one
  // to build. (Already due: the completion itself starts it.)
  const wait = lastSubmit + busyAvg - 4 - performance.now();
  // (Its predicted completion already past: the GPU is free and only the report is still on its way. Waiting for the
  // report there held every frame back by those 2-3 ms when a frame takes about one display tick, as at 1440p:
  // 17.5 ms from submission to completion against 15.2 ms without the wait.)
  if (wait <= 0.5) { startFrame(t); return; }
  if (!startTimer) startTimer = setTimeout(() => { startTimer = 0; if (pendingStart && inflight < app.maxInflight && canRun()) startFrame(performance.now()); }, wait);
}

async function initRenderer(mark) {
  app.textures = await bakeTextures();
  await mark('textures', 0.12, 'Compiling the light');
  app.renderer = new Renderer();
  await app.renderer.init(app.textures, null);
}

// (models: loadCarModels(), started early at boot; see the hook passed to loadWorld there)
async function initCars(models) {
  app.carModels = [...models, prototypeCar()];
  app.cars = new Cars(app.carModels, 20);
  await app.cars.init();
}

async function initDrivers() {
  const [body, helmet] = await Promise.all([loadDriverBody(), loadDriverHelmet()]);
  app.people = new People(body, helmet, 20);
  app.driverRig = new DriverRig(body);
  await app.people.init();
}

function hasTransparentDraws() {
  return app.rainFx.amount > 0 || app.fx.live || app.cars.hasGlazing() || app.lightning.hasWork;
}

async function boot() {
  const t0 = performance.now();
  const ui = app.ui = createUI(document.getElementById('ui'), handlers);
  app.handlers = handlers;
  app.online = createOnline({
    ui, game: () => app.game, startRace: handlers.onStart, toTitle: () => toTitle(undefined, false, false, true),
    onGo: () => { if (app.flow === 'intro') enterHud(); },
    switchCircuit: (id) => (app.world?.id === id && !switching ? Promise.resolve() : switchCircuit(id)),
  });
  ui.setLoading(0.02, 'Waking the GPU');
  const hzP = measureRefresh();                      // (runs alongside the boot; read before the first race frame)
  document.getElementById('preload')?.remove();
  if (document.fonts && document.fonts.load) document.fonts.load('800 64px Archivo').catch(() => {});
  try {
    await initGPU(canvas);
    gpu.onError = DEV ? showError : null;
    gpu.onLost = (info) => {
      app.paused = true; app.audio?.setPaused(true);
      ui.showError('The graphics device was lost', 'Reload the page to continue. ' + (info.message || ''));
    };
    const mark = (k, p, label) => { app.timings[k] = Math.round(performance.now() - t0); ui.setLoading(p, label); return nextTick(); };
    // the circuit chosen last time (settings fall back to the default without storage)
    let id = HOTLAP ? HOTLAP.circuit : ui.settings.circuit;
    if (!CIRCUITS.some((c) => c.id === id)) id = CIRCUITS[0].id;
    ui.setLoading(0.03, 'Waking the GPU', circuitById(id).name);
    app.fx = new Particles();
    app.rainFx = new Rain();
    app.lightning = new Lightning();
    // The car models are wanted only once the circuit is built: the RB17 builds in a worker meanwhile
    // (world/cars/rb17worker.js). Their GPU objects are made after the circuit, outside its allocation scope (gpu.scope).
    const modelsReady = loadCarModels();
    modelsReady.catch(() => {});                     // (reported where it is awaited, below)
    await Promise.all([initRenderer(mark), initDrivers(), app.fx.init(), app.rainFx.init(), app.lightning.init()]);
    app.renderer.onGlassPrepass = (enc, r, view) => {
      const carIdx = !app.freeCam && app.cars.interior >= 0 ? app.cars.interior : -1;
      r.post.glass.renderGlassPrepass?.(enc, app.cars, view, carIdx, r.depthView);
    };
    app.renderer.onBeforeVolume = (enc, r) => app.fx.volume(enc, r);
    app.renderer.onBeforeTransparent = (enc, r) => {
      app.cars.cabinOf(app.cars.cabinCar ?? -1, app.rainFx.cabin);
      app.fx.compute(enc, r, app.rainFx);
      app.rainFx.field(enc, r, app.fx);
    };
    app.renderer.onTransparent = (pass, r) => {
      app.cars.drawGlazing(pass, r);
      app.rainFx.draw(pass, r);
      app.lightning.draw(pass, r);
      app.fx.draw(pass, r);
    };
    app.renderer.onTransparent.hasWork = hasTransparentDraws;
    app.renderer.post.onAfterAA = (enc, target) => app.rainFx.drawPost(enc, target, app.renderer);
    app.input = new Input();
    app.audio = new GameAudio(); await mark('renderer', 0.25, 'Sculpting the land');
    const w = await loadWorld(id, (p, label) => mark('world', 0.25 + p * 0.7, label), async () => {
      await mark('cars', 0.8, 'Rolling out the cars');
      await initCars(await modelsReady);
      app.renderer.add(app.cars);                    // (the world's drawables go in before the cars, see installWorld)
      app.renderer.add(app.people);
    });
    app.timings.world = w.buildMs;
    setRefresh(await hzP);
    await mark('ready', 1, 'Ready');
    app.ready = true;
    toTitle(undefined, true);
    if (HOTLAP) {
      // ?hotlap: straight onto the circuit alone for one flying lap; Restart runs it again, the fastest is kept
      const st = ui.settings;
      handlers.onStart({ hotlap: true, car: HOTLAP.car || st.car, weather: 'clear', timeOfDay: st.timeOfDay, assists: assistsOf(st) });
    }
    // the first key or click anywhere starts audio (browsers require a user gesture); keeps listening until it runs
    const WAKE = ['pointerdown', 'click', 'keydown', 'touchend'];
    const unwake = () => { for (const t of WAKE) window.removeEventListener(t, wake); };
    const wake = () => {
      if (app.audio.ok) { unwake(); return; }
      app.audio.init().then((ok) => { if (ok) { applyVolumes(); unwake(); } });
    };
    for (const t of WAKE) window.addEventListener(t, wake, { passive: true });
    canvas.addEventListener('mousedown', () => {
      if (app.ui.screen === 'hud' && app.game && !app.game.paused && !app.freeCam && app.game.isLeMansBoarding() && document.pointerLockElement !== canvas) {
        try { canvas.requestPointerLock?.()?.catch?.(() => {}); } catch { /* ignore */ }
      }
    });
    document.addEventListener('visibilitychange', () => {
      if (document.hidden && app.flow === 'race' && app.ui.screen === 'hud' && app.game.state !== 'finished') { app.ui.showPause(); handlers.onPause(); }
      netAway();                                   // a hidden tab stops driving: the room's AI holds the car
      // (title, intro and results keep the demo engines running otherwise; the pause menu stays silent when shown again)
      // (before the audio starts too: a page opened in a background tab is paused at its title)
      app.audio?.setPaused(document.hidden || app.paused || app.ui.screen === 'pause');
    });
    requestAnimationFrame(loop);
  } catch (e) {
    if (e instanceof GpuUnsupportedError) { ui.showError('WebGPU is not available', 'Alpenglow renders with WebGPU. Open it in a current desktop Chrome or Edge. ' + e.message); return; }
    ui.showError('Alpenglow could not start', (e && e.message) ? e.message : String(e));
    console.error(e);
  }
}

// ---- developer hooks (used for automated visual checks; localhost only) -------------------------
if (DEV) installDevHooks(app, { canvas, frame, flowTick, feedAudio, handlers, switchCircuit, isSwitching: () => switching, nextTick });

boot();
