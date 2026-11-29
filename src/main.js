// Alpenglow — boot, game flow, main loop and developer hooks.
import { gpu, initGPU, GpuUnsupportedError } from './gpu/device.js';
import { m4, v3, clamp, DEG } from './core/math.js';
import { getTrack } from './world/track.js';
import { prepareCircuit } from './world/surveyedroad.js';
import { circuitById, CIRCUITS } from './world/circuits/index.js';
import { bakeTextures } from './render/textures.js';
import { generateTerrain, TerrainSampler, configureTerrain } from './world/terraingen.js';
import { Terrain } from './world/terrain.js';
import { Road } from './world/roadmesh.js';
import { Trees } from './world/trees.js';
import { Grass } from './world/grass.js';
import { Renderer } from './render/renderer.js';
import { Cars } from './render/cars.js';
import { People } from './render/people.js';
import { Particles } from './render/particles.js';
import { Rain } from './render/rain.js';
import { StaticScene } from './render/static.js';
import { RtScene } from './render/rtscene.js';
import { buildTrackside } from './world/trackside.js';
import { createSignAtlas } from './world/signs.js';
import { getCarModel, setCarModels, prototypeCar } from './world/carslot.js';
import { loadCarModels } from './world/carassets.js';
import { loadDriverBody } from './world/people/driverasset.js';
import { loadDriverHelmet } from './world/people/helmetasset.js';
import { DriverRig } from './world/people/rig.js';
import { Game } from './game/game.js';
import { Input } from './game/input.js';
import { CAMERA_MODES } from './game/camera.js';
import { createOnline } from './game/online.js';
import { createUI, fmtLap, AID_KEYS, ASSIST_KEYS, assistsOf } from './ui/ui.js';
import { GameAudio } from './audio/audio.js';
import { steerLevel } from './sim/aids.js';
import { WEATHER_GRIP } from './sim/params.js';

const canvas = document.getElementById('gfx');
const diag = document.getElementById('diag');
const DEV = location.hostname === 'localhost' || location.hostname === '127.0.0.1';

const app = {
  ready: false, renderer: null, track: null, terrain: null, sampler: null, ui: null, audio: null, game: null,
  cam: { pos: v3.create(60, 60, 300), yaw: 0, pitch: -0.2, world: m4.create() },
  sizeOverride: null, paused: false, timings: {}, flow: 'boot', introClock: 0, lastOptions: null,
  pixelBudget: 3.0e6, autoScale: true, userScale: 1, dynScale: 1, scaleClock: 0, scaleHold: 0, gpuBusy: false, _polled: false,
};
window.__ag = app;
app.gpu = gpu;                 // (developer read-backs)

function showError(text) {
  if (!DEV && app.ready) return;                       // after boot, players never see raw diagnostics
  diag.hidden = false;
  diag.textContent = (diag.textContent ? diag.textContent + '\n\n' : '') + text;
}
window.addEventListener('error', (e) => showError(`${e.message}\n${e.filename}:${e.lineno}`));
window.addEventListener('unhandledrejection', (e) => showError(String((e.reason && e.reason.stack) || e.reason)));

const nextTick = () => new Promise((r) => setTimeout(r, 0));

// Sun position from a compressed evening: t = -1 mid-afternoon .. 0 golden hour .. 1 deep blue hour.
app.setEvening = (t) => {
  const el = (t < 0 ? 11 - 22 * t : 11 - 17.5 * t) * DEG;     // +33 deg (afternoon) .. +11 deg (golden hour) .. -6.5 deg
  const az = (t < 0 ? 203 + 28 * t : 203 + 14 * t) * DEG;     // from west-south-west round past west to north-west; 0 = east, 90 = south
  app.evening = t;
  if (app.renderer) {
    v3.set(app.renderer.sunDir, Math.cos(el) * Math.cos(az), Math.sin(el), Math.cos(el) * Math.sin(az));
    // floodlights come up as the sun gets low (matches the lamp materials in static.js)
    const k = clamp((0.11 - Math.sin(el)) / 0.095, 0, 1);
    app.renderer.lights.level = k * k * (3 - 2 * k);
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
const LOD_BIAS = { low: 0.75, medium: 0.9, high: 1, ultra: 1.6, auto: 1 };
// Ultra holds the display's refresh rate the way Auto does, with the light transport fixed at its top tier: where
// the GPU has time to spare the scene renders above the canvas size (supersampling, up to SS_MAX or SS_PIXELS),
// where it has not the TAA upscales, as in Auto. Auto supersamples too once it has climbed to the Ultra tier.
const SS_MAX = 1.5, SS_PIXELS = 12e6;
const scaleMax = (w, h) => (app.quality === 'ultra' || (app.quality === 'auto' && app.autoTier === 'ultra') ? clamp(Math.sqrt(SS_PIXELS / (w * h)), 1, SS_MAX) : 1);
// (Ultra is a choice of image over frame rate: it gives up a fifth of the resolution at most, where Auto goes to half.
// Half resolution upscaled to a 4K panel reads as a broken image, and that is where a 120 Hz budget drove it.)
const scaleMin = () => (app.quality === 'ultra' ? 0.8 : 0.5);
// a fresh start for the measured GPU cost, with no scale change for `hold` seconds
const restartScale = (hold) => { app.gpuAvg = 0; app.latAvg = 0; app.scaleClock = 0; app.scaleHold = hold; };
// Weather ('Weather' setting): water on the track (0 dry .. 1 soaked), rain falling (0..1), cloud cover (above 1.1
// the layer has no gaps), a closed deck lit from within (overcast), the altitude of the layer's base and top (m: a rain
// deck hangs low enough to take the summits), how much of the sun the cloud shadow takes, mist as a
// multiple of the clear-day haze, and how much the camera opens up under the cloud. (The tyres' grip in each is
// WEATHER_GRIP, in sim/params.js.)
const WEATHER = {
  clear: { wet: 0, rain: 0, cover: 0.6, cirrus: 0.55, overcast: 0, base: 2600, top: 5300, shade: 0.82, mist: 1, expose: 1 },
  drying: { wet: 0.55, rain: 0, cover: 0.76, cirrus: 0.8, overcast: 0, base: 2300, top: 5000, shade: 0.86, mist: 1.4, expose: 1.1 },
  rain: { wet: 0.85, rain: 1, cover: 1.2, cirrus: 0, overcast: 1, base: 1250, top: 4200, shade: 1, mist: 3.2, expose: 1.1 },
};
const CLEAR_HAZE = 0.000035;
function applyWeather(weather = app.ui.settings.weather) {
  const W = WEATHER[weather] || WEATHER.clear, r = app.renderer;
  if (!r) return;
  r.wetness = W.wet; r.rain = W.rain;
  r.clouds.coverage = W.cover; r.clouds.cirrus = W.cirrus; r.clouds.overcast = W.overcast; r.clouds.shadowStrength = W.shade;
  r.clouds.base = W.base; r.clouds.top = W.top;
  r.fog[0] = CLEAR_HAZE * W.mist;
  r.exposureBias = W.expose;
  if (app.rainFx) app.rainFx.amount = W.rain;
  if (app.game) app.game.wet = W.wet;
}
function applyTier(tier, quality = app.quality) {
  if (app.renderer) {
    app.renderer.lodBias = LOD_BIAS[quality === 'auto' ? tier : quality] || 1;
    app.renderer.setVolumetricQuality(tier);           // Low: cloud panorama only, no froxel light
    app.renderer.setLightQuality(tier);                // reflections, occlusion, bounce light, shadow detail
  }
  if (app.grass) app.grass.density = tier === 'low' ? 0 : tier === 'medium' ? 0.6 : 1;
  if (app.trees) app.trees.setQuality(quality === 'auto' ? tier : quality);
}
function applyQuality() {
  const s = app.ui.settings, q = s.quality;
  app.quality = q;
  app.autoScale = !BUDGET[q] || q === 'ultra';
  app.pixelBudget = BUDGET[q] || BUDGET.high;
  app.userScale = s.renderScale || 1;
  app.dynScale = 0;                                    // 0 = choose a starting point on the next resize
  restartScale(2);
  const tier = !q || q === 'auto' ? (app.autoTier || 'high') : q;
  if (app.renderer) {
    const post = app.renderer.post;
    post.motionBlur = !!s.motionBlur && q !== 'low';
    post.lens = q !== 'low';                           // flare ghosts and chromatic aberration
    if (post.hdrWanted !== (s.hdr !== false)) {
      post.hdrWanted = s.hdr !== false;
      post.setOutput(post.hdrWanted);
    }
    if (!app.hdrWatch && typeof matchMedia === 'function') {
      // the window moved to (or from) an HDR display: re-check support and re-pick the output
      app.hdrWatch = matchMedia('(dynamic-range: high)');
      app.hdrWatch.addEventListener?.('change', () => post.setOutput(post.hdrWanted));
    }
  }
  applyTier(tier, q);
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
      if (!app.dynScale) app.dynScale = clamp(fit, scaleMin(), 1);
      scale = app.dynScale;
    } else scale = Math.min(1, fit);
    const floor = app.quality === 'low' ? 0.35 : Math.min(app.autoScale ? scaleMin() : 0.6, app.userScale);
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
const IS_PHONE = (navigator.maxTouchPoints || 0) > 1 && typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches;
app.autoTier = IS_PHONE ? 'medium' : 'high';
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
  let sample = 0;
  if (gpu.features.has('timestamp-query')) {
    r.profile = true; r.profileLight = true;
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
    });
  }
  if (sample > 0) app.gpuAvg = app.gpuAvg ? app.gpuAvg + (Math.min(sample, 0.05) - app.gpuAvg) * 0.1 : sample;
  else if (app.latAvg) app.gpuAvg = app.latAvg;
  const step = Math.min(dt, 0.05);
  app.scaleHold -= step;
  const s = app.dynScale || 1, cost = app.gpuAvg, sMax = scaleMax(canvas.width, canvas.height);
  if (!cost) return;
  if (cost > GPU_BUDGET && s > scaleMin()) app.scaleClock += step;
  else if (s < sMax && app.scaleHold <= 0 && cost * ((s + 0.05) / s) ** 2 < GPU_HEADROOM) app.scaleClock -= step;
  else app.scaleClock *= Math.max(0, 1 - step * 2);
  // Auto also moves between light-transport tiers: up (to Ultra) after 6 s at full resolution with clear headroom,
  // down after 3 s at the lowest scale still over budget
  // (a tier that had to be left is not climbed back into this session; phones stop at High: Ultra's 4096 cascades
  // alone are ~400 MB)
  if (app.quality === 'auto') {
    const TIERS = ['medium', 'high', 'ultra'], ti = TIERS.indexOf(app.autoTier || 'high');
    const top = Math.min(app.tierMax ?? 2, IS_PHONE ? 1 : 2);
    if (s >= 1 && app.scaleHold <= 0 && cost < GPU_HEADROOM * 0.75 && ti < top) app.tierClock = (app.tierClock || 0) + step;
    else if (s <= 0.6 && cost > GPU_BUDGET && ti > 0) app.tierClock = (app.tierClock || 0) - step;
    else app.tierClock = (app.tierClock || 0) * Math.max(0, 1 - step);
    if (app.tierClock > 6 || app.tierClock < -3) {
      if (app.tierClock < 0) app.tierMax = ti - 1;
      app.autoTier = TIERS[ti + (app.tierClock > 0 ? 1 : -1)];
      applyTier(app.autoTier, app.quality);
      app.tierClock = 0; restartScale(4);
      return;
    }
  }
  if (app.scaleClock > 1.5) {
    // (straight to the scale the measured cost asks for: every change restarts the temporal filters, and a staircase
    // of small steps showed as shadows and exposure settling again and again)
    app.dynScale = Math.max(scaleMin(), Math.min(s - 0.05, Math.floor(s * Math.sqrt(GPU_BUDGET * 0.92 / cost) * 20) / 20));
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
const AUDIO_REFL = [0.55, 0.9, 0.75, 0.3, 0.95];      // barrier reflectivity by track BARRIER code: armco, wall, wall+fence, tyres, pit wall
let audioWing = -1;
function feedAudio(dt) {
  const g = app.game, race = g.race, au = app.audio;
  if (!au || !au.ok || !race) return;
  const cam = g.camera, w = cam.world, li = audioSnap.listener, pl = race.player, fc = race.cars[pl ? race.playerIndex : g.follow];
  li.pos[0] = w[12]; li.pos[1] = w[13]; li.pos[2] = w[14];
  li.right[0] = w[0]; li.right[1] = w[1]; li.right[2] = w[2];
  li.fwd[0] = -w[8]; li.fwd[1] = -w[9]; li.fwd[2] = -w[10];
  li.vel[0] = fc.vel[0]; li.vel[1] = fc.vel[1]; li.vel[2] = fc.vel[2];
  li.interior = cam.orbit > 0 || cam.mode === 0 ? 0 : (cam.lookBack || cam.view === 'tcam') ? 0.35 : 1;
  li.nose = li.interior >= 0.9 && (cam.view === 'nose' || cam.view === 'wing') ? 1 : 0;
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
  } else audioSnap.player = null;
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
  e.open = 1 - e.forest * 0.7; e.evening = g.evening;
  // the barriers beside the car (they throw its own sound back), and where along the lap the listener is (occlusion)
  const ti = Math.floor(tr.wrapS(s) / tr.ds) % tr.n, tL = tr.barType[0][ti], tR = tr.barType[1][ti];
  e.wallL = tr.wall[0][ti] - fc.d; e.wallR = tr.wall[1][ti] + fc.d;
  e.reflL = AUDIO_REFL[tL] ?? 0.5; e.reflR = AUDIO_REFL[tR] ?? 0.5; e.postsL = tL === 0; e.postsR = tR === 0;
  e.s = s; e.trackLen = L;
  au.update(dt, audioSnap);
}

// ---- game flow ----------------------------------------------------------------------------------------------------
const QUALITY_KEYS = new Set(['quality', 'renderScale', 'motionBlur', 'hdr']);
const STEER_KEYS = new Set(AID_KEYS);
const ASSIST_SET = new Set(ASSIST_KEYS);

// ?hotlap[=circuit]&car=<id>: one flying lap alone (run-up from 1 km before the line; circuit defaults to Spa)
const HOTLAP = (() => {
  const q = new URLSearchParams(location.search);
  return q.has('hotlap') ? { circuit: q.get('hotlap') || 'spa', car: q.get('car') } : null;
})();

function startRace(o) {
  const g = app.game, ui = app.ui, def = app.world.def;
  app.lastOptions = o;
  const weather = o.weather ?? ui.settings.weather;
  g.inputEnabled = false;
  g.haloInCockpit = ui.settings.haloInCockpit;
  const timeOfDay = o.timeOfDay || ui.settings.timeOfDay;
  g.start({ car: o.car || ui.settings.car, playerSlot: o.playerSlot, cars: o.cars, difficulty: o.difficulty, assists: o.assists,
    setup: o.setup ?? ui.settings.setup, field: o.field ?? ui.settings.field,
    start: o.start, startF1: o.startF1 ?? ui.settings.startF1, startLM: o.startLM ?? ui.settings.startLM, laps: o.hotlap ? 1 : def.laps, hotlap: o.hotlap,
    weather, grip: WEATHER_GRIP[weather] ?? 1, timeOfDay, ...o.net });
  ui.online = !!o.net;
  applyWeather(weather);
  app.input.shaper.level = steerLevel(o.assists || {});
  ui.restrictSetting('camera', g.camera.views);
  g.camera.mode = Math.max(0, CAMERA_MODES.indexOf(ui.settings.camera));
  g.camera.reset();
  ui.showIntro({ grid: g.race.playerIndex + 1, circuit: def.name, length: def.officialLength ?? app.track.length, laps: o.hotlap ? 1 : def.laps, cars: g.race.cars.length, weather, timeOfDay,
    kicker: o.net ? 'Online race' : undefined });
  app.flow = 'intro'; app.introClock = 0; app.countLast = 99; app.lastStartLights = 0;
}
// keepDemo: the demo race warmUp() just started is kept (building a race costs up to a second on a phone)
// keepMenu: the title menu stays on the page it was on (after a circuit chosen there has loaded)
function toTitle(focus, keepDemo = false, keepMenu = false) {
  if (!app.world) return; // a circuit switch is under way; it shows the title when the new world is up
  const def = app.world.def;
  if (!keepDemo) startDemo();
  app.ui.online = false;
  app.ui.showTitle({ circuit: def.name, length: def.officialLength ?? app.track.length, laps: def.laps, cars: Math.max(1, app.ui.settings.gridSize ?? 20), focus, keepMenu });
  app.flow = 'title';
}
function enterHud() {
  app.ui.showHud(); app.flow = 'race';
  if (app.game?.isLeMansBoarding()) {
    try { canvas.requestPointerLock?.()?.catch?.(() => {}); } catch { /* ignore */ }
  }
  const race = app.game.race;
  // (online the server holds the car until the green, so there is no launch to prime)
  if (race.lemans && race.phase === 'grid') app.ui.message('Wait for lights out · WASD sprint · E door · C eye cam', 'info', 5);
  else if (race.standingStart && race.phase === 'grid' && !app.ui.online) app.ui.message('Hold throttle for lights out', 'info', 4);
}

function startDemo(car = app.ui.settings.car) {
  const weather = app.ui.settings.weather;
  app.game.start({ demo: true, evening: 0.34, car, weather, grip: WEATHER_GRIP[weather] ?? 1 });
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
    startRace(o);
  },
  onRestart() { app.audio.setPaused(false); startRace(app.lastOptions); },
  // a network race: from its results back to the lobby; from the pause menu, out of it altogether
  onQuit() {
    app.audio.setPaused(false);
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
  onSetting(key, value) {
    const g = app.game;
    if (key === 'camera') { g.camera.mode = Math.max(0, CAMERA_MODES.indexOf(value)); g.camera.reset(); }
    else if (key === 'haloInCockpit') g.haloInCockpit = value;
    else if (QUALITY_KEYS.has(key)) applyQuality();
    else if (key === 'weather') {
      applyWeather();
      if (app.flow === 'title' && app.game) startDemo();
    }
    else if (key.startsWith('vol')) applyVolumes();
    else if (ASSIST_SET.has(key)) {
      const assists = assistsOf(app.ui.settings);
      if (app.lastOptions) app.lastOptions.assists = assists;
      if (g.race && g.player) g.race.setAssists(assists);
    }
    else if (key === 'circuit' && app.flow === 'title') switchCircuit(value);
    else if (key === 'car' && app.flow === 'title' && app.game) startDemo(value);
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
    w.terrain = new Terrain(w.terrainTex, w.sampler, def.env);
    await w.terrain.init();
    await app.renderer.setTerrain(w.terrainTex); await progress(0.4, 'Laying the circuit');
    w.road = new Road(w.track);
    await w.road.init(); await progress(0.55, 'Raising the grandstands');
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
  app.game = new Game({ track: w.track, cars: app.cars, people: app.people, driverRig: app.driverRig, model: app.carModel, models: app.carModels, sampler: w.sampler, input: app.input, setEvening: app.setEvening, setStartLights: w.setStartLights, lights: r.lights, renderer: r, fx: app.fx, dev: DEV });
  // circuit outline for the minimap
  const tr = w.track, step = 6, np = Math.floor(tr.n / step), pts = new Float32Array(np * 2);
  for (let i = 0; i < np; i++) { pts[i * 2] = tr.px[i * step]; pts[i * 2 + 1] = tr.pz[i * step]; }
  const idx = (s) => Math.min(np - 1, Math.round(tr.wrapS(s) / tr.length * np));
  app.ui.setTrack({ points: pts, sectorMarks: [idx(tr.sectors[0]), idx(tr.sectors[1])], name: w.def.name, length: tr.length, corners: tr.corners.filter((c) => c.name && !c.minor).map((c) => ({ name: c.name, index: idx(c.apex) })) });
  applyQuality();
}
function disposeWorld(w) {
  if (!w) return;
  for (const d of w.drawables) app.renderer.remove(d);
  for (const o of w.gpu) o.destroy();
  w.gpu.length = 0;
  if (app.world === w) app.world = null;
}
// warm up: a few frames so pipelines and LUTs are ready before the title appears
async function warmUp() {
  app.setEvening(0.34);
  startDemo();
  resize();
  for (let i = 0; i < 3; i++) frame(1 / 60);
  await gpu.device.queue.onSubmittedWorkDone();
}
// Rebuilds the world in place for another circuit (the page is never reloaded). Requests made while a switch is
// running are queued; only the latest one is built.
let switching = null, switchWanted = null;
async function switchCircuit(id) {
  switchWanted = id;
  if (switching) { try { await switching; } catch { /* handled by primary caller */ } return; }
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
      let w;
      try {
        w = await buildWorld(next, (p, label) => { app.ui.setLoading(0.05 + p * 0.9, label, def.name); return nextTick(); });
      } catch (e) {
        // (the loop stays paused: the old world is gone and the new one did not come up)
        app.world = null; switchWanted = null; failed = true;
        app.ui.showError('This circuit could not be built', 'Reload the page to try again. ' + (e && e.message ? e.message : String(e)));
        throw e;
      }
      installWorld(w);
      await warmUp();
      app.timings.switch = Math.round(performance.now() - t0);
      app.switching = false;
    }
    toTitle(undefined, true, true);
  })();
  try { await switching; } catch (e) { failed = true; console.error(e); } finally {
    switching = null; app.switching = failed;
    if (!failed && !wasAudioPaused && !document.hidden) app.audio?.setPaused(false);
  }
}
function applyVolumes() {
  const s = app.ui.settings;
  app.audio.setVolume({ master: s.volMaster, engine: s.volEngine, effects: s.volEffects, ambience: s.volEffects });
}

function flowTick(dt) {
  const g = app.game, ui = app.ui, inp = app.input, race = g.race, pl = race.player;
  const onHud = ui.screen === 'hud';
  const mouseLockActive = onHud && !g.paused && !app.freeCam && g.isLeMansBoarding();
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
  app._polled = true;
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
      if (e.type === 'lap' && mine && e.lap === race.laps - 1 && race.laps > 1 && !e.best) app.audio.ui('final');
      else if (mine || myCol || nearCol || isGreen) app.audio.event(e, mine || isGreen || myCol);
    }
    if (!pl) continue;
    if (e.type === 'jumpStart' && mine) ui.message(e.dsq ? 'Jump start — DISQUALIFIED' : 'Jump start  +' + e.penalty + ' s', 'warn', e.dsq ? 9 : 6);
    if (e.type === 'doorPrompt' && mine) ui.message('Press E to open door', 'info', 4);
    if (e.type === 'flashback' && mine) ui.message('Flashback ' + e.count + '  (hold F)', 'info', 2);
    if (e.type === 'lap' && mine && e.lap <= race.laps) {
      if (e.overallBest) ui.message('Fastest lap  ' + fmtLap(e.time), 'best', 4);
      else if (e.best && e.lap > 1) ui.message('Personal best  ' + fmtLap(e.time), 'good', 3.5, 'time');
    }      // (a place gained needs no banner: the tower's rows and the place figure move)
  }
  if (app.game.lapSaved) { app.game.lapSaved = false; ui.message('Lap saved for analysis', 'info', 5); }
  if (app.flow === 'race' && g.state === 'finished' && g.finishClock > 4.5) { ui.showResults(g.results()); app.flow = 'results'; }
}

// One rendered frame. With a game running the car camera drives the view unless a developer view (freeCam) is active.
function frame(dt) {
  resize();
  const g = app.game;
  const polled = app._polled; app._polled = false;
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
    const extInp = polled ? (app.ui.screen === 'hud' && !g.paused && g.race.player ? app.input.state : null) : undefined;
    app.online.update(dt);              // (a network race: the other cars and the race clock, before the step)
    g.update(dt, extInp);
    const ui = app.ui;
    // Project the halo from the camera and car pose used for this render, then upload the wheel display.
    if (ui.screen === 'hud') ui.update(g.snapshot());
    const wd = ui.onboard.display;
    if (wd.dirty) { wd.dirty = false; app.cars.updateDisplay(wd.levels); }
    if (!app.freeCam) {
      app.renderer.fovY = g.camera.fovY;
      // pace in the lens (vignette, fringing) from about 140 km/h to 300 km/h, eased; none in orbit/replay views
      const pl = g.race.player, want = pl && g.camera.orbit <= 0 ? clamp((pl.speed - 39) / 44, 0, 1) : 0;
      const post = app.renderer.post;
      post.speedFx = (post.speedFx || 0) + (want * want * (3 - 2 * want) - (post.speedFx || 0)) * Math.min(1, dt * 3);
      app.renderer.render(g.camera.world, dt);
      return;
    }
  }
  updateCamera();
  app.renderer.fovY = (app.fovOverride || 55) * DEG;
  app.renderer.render(app.cam.world, dt);
}

let last = 0;
const dtWin = [];
function loop(t) {
  requestAnimationFrame(loop);
  const dt = last ? clamp((t - last) / 1000, 0, 0.1) : 1 / 60; last = t;
  // the display can be faster than measured at boot (a throttled iframe before the first tap, low-power mode):
  // every 2 s, if the 10th-percentile frame interval beats the current rate, adopt the faster one
  if (dt > 0.002) {
    dtWin.push(dt);
    if (dtWin.length >= 120) {
      const q = dtWin.sort((a, b) => a - b)[12], hz = 1 / q;
      if (hz > (app.refreshHz || 60) * 1.15) setRefresh(nearestRate(hz, RATES.slice(2)));
      dtWin.length = 0;
    }
  }
  if (!app.ready || app.paused || app.switching) return;
  flowTick(dt);
  frame(dt);
  feedAudio(dt);
  adaptScale(dt);
}

async function boot() {
  const t0 = performance.now();
  const ui = app.ui = createUI(document.getElementById('ui'), handlers);
  app.handlers = handlers;
  app.online = createOnline({
    ui, game: () => app.game, startRace: handlers.onStart, toTitle: () => toTitle(),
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
    const mark = (k, p, label) => { app.timings[k] = Math.round(performance.now() - t0); ui.setLoading(p, label); return nextTick(); };
    // the circuit chosen last time (settings fall back to the default without storage)
    let id = HOTLAP ? HOTLAP.circuit : ui.settings.circuit;
    if (!CIRCUITS.some((c) => c.id === id)) id = CIRCUITS[0].id;
    ui.setLoading(0.03, 'Waking the GPU', circuitById(id).name);
    const carModelsP = loadCarModels();               // (decompresses in the browser while the textures bake)
    const driverBodyP = loadDriverBody();
    const driverHelmetP = loadDriverHelmet();
    const textures = await bakeTextures(); await mark('textures', 0.12, 'Compiling the light');
    app.renderer = new Renderer();
    const rendererP = app.renderer.init(textures, null);     // (its shaders compile while the cars' meshes are prepared)
    app.fx = new Particles();
    app.rainFx = new Rain();
    const [loadedCars, driverBody, driverHelmet] = await Promise.all([carModelsP, driverBodyP, driverHelmetP]);
    app.carModels = [...loadedCars, prototypeCar()];
    setCarModels(app.carModels);
    app.carModel = getCarModel();
    app.cars = new Cars(app.carModels, 20);
    app.people = new People(driverBody, driverHelmet, 20);
    app.driverRig = new DriverRig(driverBody, driverHelmet);
    await Promise.all([rendererP, app.fx.init(), app.rainFx.init(), app.cars.init(), app.people.init()]);
    // rain first (it is everywhere), then the smoke, spray and sparks in front of it; both share the wind and the
    // camera's motion
    app.renderer.onTransparent = (pass, r) => { app.cars.drawGlazing(pass, r); app.rainFx.wind = app.fx.wind; app.rainFx.camVel = app.fx.camVel; app.rainFx.draw(pass, r); app.fx.draw(pass, r); };
    app.textures = textures;
    app.renderer.add(app.cars);
    app.renderer.add(app.people);
    app.input = new Input();
    app.audio = new GameAudio(); await mark('renderer', 0.25, 'Sculpting the land');
    const w = await buildWorld(id, (p, label) => mark('world', 0.25 + p * 0.7, label));
    installWorld(w);
    app.timings.world = w.buildMs;
    await warmUp();
    setRefresh(await hzP);
    await mark('ready', 1, 'Ready');
    app.ready = true;
    toTitle(undefined, true);
    if (HOTLAP) {
      // ?hotlap: straight onto the circuit alone for one flying lap; Restart runs it again, the fastest is kept
      const st = ui.settings;
      handlers.onStart({ hotlap: true, car: HOTLAP.car || st.car, setup: st.setup, weather: 'clear', timeOfDay: st.timeOfDay, assists: assistsOf(st) });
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
      if (app.audio && app.audio.ok) app.audio.setPaused(document.hidden || app.ui.screen === 'pause');
    });
    requestAnimationFrame(loop);
  } catch (e) {
    if (e instanceof GpuUnsupportedError) { ui.showError('WebGPU is not available', 'Alpenglow renders with WebGPU. Open it in a current desktop Chrome or Edge. ' + e.message); return; }
    ui.showError('Alpenglow could not start', (e && e.message) ? e.message : String(e));
    console.error(e);
  }
}

// ---- developer hooks (used for automated visual checks) -----------------------------------------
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
  handlers.onStart({ playerSlot: slot, difficulty: 0.62, grid: slot + 1, assists: {}, weather: app.ui.settings.weather });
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
// Sets the evening directly while the game is paused (developer sheets).
app.dusk = (t) => { const g = app.game; g.evening = g.eveningTarget = t; app.setEvening(t); app.renderer.farfield.dirty = true; };
// Circuit switch as the title menu does it (also persists the choice); resolves when the new world is up.
app.switchCircuit = async (id) => { app.ui.setSetting('circuit', id); if (app.flow !== 'title') await switchCircuit(id); else while (switching || app.switching) await new Promise((r) => setTimeout(r, 50)); return { id: app.world.id, ms: app.timings.switch, mem: { ...gpu.mem } }; };
app.gpuMem = () => ({ ...gpu.mem });

boot();
