// Alpenglow — boot, game flow, main loop and developer hooks.
import { gpu, unscoped, initGPU, GpuUnsupportedError } from './gpu/device.js';
import { v3, clamp, DEG } from './core/math.js';
import { sunAt } from './core/sun.js';
import { getTrack, dropTrack } from './world/track/track.js';
import { prepareCircuit, releaseCircuit } from './world/track/surveyedroad.js';
import { circuitById } from './world/circuits/index.js';
import { pace, breathe, finish, inPieces } from './core/pieces.js';
import { createFoliageTextures } from './world/vegetation/foliagetex.js';
import { growVegetation } from './world/vegetation/treegen.js';
import { circuitShape } from './world/circuits/shape.js';
import { bakeTextures, createTextures, PHONE } from './render/textures.js';
import { generateTerrain, noTerrain, TerrainSampler, configureTerrain } from './world/terrain/terraingen.js';
import { Terrain } from './world/terrain/terrain.js';
import { Road } from './world/track/roadmesh.js';
import { Trees } from './world/vegetation/trees.js';
import { Grass } from './world/vegetation/grass.js';
import { ParkedCars } from './world/trackside/parkedcars.js';
import { Meadow } from './world/vegetation/meadow.js';
import { applyTier, configureScale, sceneScale, outputRatio, FramePacer, AutoQuality } from './render/quality.js';
import { PausedFrames } from './render/paused.js';
import { V } from './render/common.js';
import { Renderer } from './render/renderer.js';
import { Cars } from './render/cars.js';
import { People } from './render/people.js';
import { Particles } from './render/particles.js';
import { Rain } from './render/rain.js';
import { pupilOf } from './render/rainPhysics.js';
import { StaticScene } from './render/static.js';
import { RtScene } from './render/rtscene.js';
import { raiseTrackside } from './world/trackside/trackside.js';
import { createSignAtlas } from './world/trackside/signs.js';
import { installDevHooks } from './devhooks.js';
import { loadCarModels } from './world/carassets.js';
import { loadFigure } from './world/people/assets.js';
import { DRIVER_BODY } from './world/people/driverbody.js';
import { DriverRig } from './world/people/rig.js';
import { Game, raceSeed } from './game/game.js';
import { rehearse } from './sim/rehearse.js';
import { Studio } from './game/studio.js';
import { OpeningShot, OpeningRevs } from './game/openingshot.js';
import { Input } from './game/input.js';
import { Vibration } from './game/vibration.js';
import { CAMERA_MODES, CarCamera } from './game/camera.js';
import { createOnline } from './game/online.js';
import { loadProfile, bestOf } from './game/profile.js';
import { loadTrace } from './game/trial.js';
import { classify, lapTargets } from './game/qualifying.js';
import { SessionRecord } from './game/record.js';
import { Engineer } from './game/engineer.js';
import { createUI } from './ui/ui.js';
import { fmtLap, jumpStartText, AID_KEYS, ASSIST_KEYS, MENU_CARS, assistsOf } from './ui/settings.js';
import { modelClass } from './sim/race.js';
import { GameAudio } from './audio/audio.js';
import { surroundings } from './audio/surroundings.js';
import { steerLevel } from './sim/aids.js';
import { Weather } from './sim/weather.js';
import { Lightning } from './render/lightning.js';

const canvas = document.getElementById('gfx');
const pausedFrames = new PausedFrames();
const diag = document.getElementById('diag');
const DEV = location.hostname === 'localhost' || location.hostname === '127.0.0.1';

const app = {
  ready: false, renderer: null, track: null, terrain: null, sampler: null, ui: null, audio: null, game: null,
  sizeOverride: null, paused: false, timings: {}, flow: 'boot', introClock: 0, lastOptions: null,
  pixelBudget: 3.0e6, autoScale: true, userScale: 1, dynScale: 1,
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
  const { dir, el } = sunAt(t, climateOf(app.world ? app.world.def.id : 'arvenne').lat);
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

const autoQuality = new AutoQuality();
// The sky at a weather state's cloud 0, 0.5 and 1 (sim/weather.js): clear, drying and rain. cover: the cloud cover (above
// 1.1 the layer has no gaps); genus: the other cloud genera (stratocumulus share of the low layer, altocumulus,
// altostratus, cirrostratus; see clouds.js); overcast: a closed deck lit from within; shade: how much of the sun the
// cloud shadow takes (a clear day is mostly clear: a few heaps of cumulus over a clean blue sky, a trace of cirrus);
// expose: how much the camera opens up under the cloud (the haze follows the rain: applySky).
const SKIES = [
  { cover: 0.48, cirrus: 0.3, genus: [0.16, 0.1, 0, 0.18], overcast: 0, shade: 0.82, expose: 1 },
  { cover: 0.72, cirrus: 0.8, genus: [0.65, 0.55, 0.5, 0.45], overcast: 0, shade: 0.86, expose: 1.1 },
  { cover: 1.2, cirrus: 0, genus: [0, 0, 0, 0], overcast: 1, shade: 1, expose: 1.1 },
];
// What each circuit's region makes of them in summer. Altitudes (m above sea level): the low layer's base and top under
// each of the three skies (a rain deck hangs low enough to take the summits), the middle and high clouds, and zero, that
// of world y = 0 (null: the survey's datum). cover is added; genus and cirrus multiply. lat: degrees north; haze: the
// low haze at y = 0 (atmosphere.js setAir; none: the alpine valley's), for a clear day's visibility at the track of about 35 km
// at Le Mans, 50 at Spa and 45 half-way up the Nordschleife, 200 m above its datum (33 in its valleys, 58 at the start).
const CLIMATE = {
  arvenne: { lat: 46, zero: 750, base: [2700, 2300, 1600], top: [5300, 4900, 4800], mid: 5000, high: 9800, cover: 0, genus: [0.55, 1.2, 0.7, 0.9], cirrus: 1 },
  sarthe: { lat: 48, haze: 21, zero: null, base: [1350, 1050, 650], top: [4000, 3700, 3800], mid: 4200, high: 9500, cover: -0.05, genus: [0.8, 0.8, 0.8, 1.2], cirrus: 1.25 },
  spa: { lat: 50.4, haze: 16, zero: null, base: [1550, 1250, 750], top: [4200, 3800, 3800], mid: 4200, high: 9500, cover: 0.08, genus: [1.6, 1, 1.4, 1], cirrus: 0.9 },
  eifel: { lat: 50.3, haze: 25, zero: null, base: [1650, 1350, 850], top: [4300, 3900, 3900], mid: 4200, high: 9500, cover: 0.06, genus: [1.5, 1, 1.3, 1], cirrus: 0.9 },
};
const climateOf = (id) => CLIMATE[id] || (id === 'nordschleife' || id === 'nurburgring24h' ? CLIMATE.eifel : CLIMATE.arvenne);
const CLEAR_HAZE = 0.000046;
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
  r.wetness = st.water; r.rain = st.rain; r.rainRate = st.rate;
  // Keep the fair-weather breeze. Let the front and then the local squall strengthen it.
  r.wind[2] = 1 + 0.22 * st.cloud + 0.52 * clamp(st.rate / 25, 0, 1);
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
  r.vol.clearShare = clearAir / r.fog[0]; r.vol.rainExt = rainExt;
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
function applyQuality() {
  const s = app.ui.settings, tier = configureScale(app);
  autoQuality.reset();
  if (app.renderer) {
    const post = app.renderer.post;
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
  applyTier(app, tier);
  applyWeather();
}
// the canvas's CSS size, kept by a ResizeObserver (reading clientWidth every frame forced a layout after the HUD's writes)
// px, py: its size in the screen's own pixels, where the browser tells. At 125 or 150 % scaling the CSS size is no whole number,
// and a canvas a pixel off is stretched by it: a band of blur across the middle of a finished picture.
const cssSize = { w: 0, h: 0, px: 0, py: 0 };
if (typeof ResizeObserver === 'function') {
  const seen = new ResizeObserver(([e]) => {
    cssSize.w = canvas.clientWidth; cssSize.h = canvas.clientHeight;
    const own = e?.devicePixelContentBoxSize?.[0];
    cssSize.px = own?.inlineSize || 0; cssSize.py = own?.blockSize || 0;
  });
  try { seen.observe(canvas, { box: 'device-pixel-content-box' }); } catch { seen.observe(canvas); }
}
function resize() {
  let w, h;
  if (app.sizeOverride) { [w, h] = app.sizeOverride; } else {
    const cw = cssSize.w || canvas.clientWidth, ch = cssSize.h || canvas.clientHeight;
    const dpr = outputRatio(window.devicePixelRatio, cw, ch, app.autoScale);
    w = Math.floor(cw * dpr); h = Math.floor(ch * dpr);
    // (not while the observer is a step behind the window, nor where the ratio is capped)
    if (dpr === window.devicePixelRatio && Math.abs(cssSize.px - cw * dpr) < 2 && Math.abs(cssSize.py - ch * dpr) < 2) { w = cssSize.px; h = cssSize.py; }
  }
  w = Math.max(16, w); h = Math.max(16, h);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const r = app.renderer;
  r.renderScale = sceneScale(app, w, h);
  r.resize(w, h);
}
// phones and tablets (coarse primary pointer, multi-touch): Auto starts at Medium and stops at High
app.autoTier = PHONE ? 'medium' : 'high';
function adaptScale(dt) {
  const r = app.renderer;
  if (!app.autoScale || app.sizeOverride || document.hidden) {
    // (on a fixed tier the two timestamps serve the FPS counter alone)
    r.profile = app.ui.settings.showFps && !app.sizeOverride && !document.hidden ? 'frame' : false;
    return;
  }
  let sample = 0;
  r.profile = 'frame';
  const res = r.profiler?.results;
  if (res && res !== app.lastProf) { app.lastProf = res; sample = res.span / 1000; }
  const prior = app.autoTier;
  const changed = autoQuality.update(app, dt, app.frameService, sample, PHONE);
  app.frameService = 0;
  if (changed && app.autoTier !== prior) applyTier(app, app.autoTier);
}

// ---- audio feed ---------------------------------------------------------------------------------------------------
const deck = {};
function acousticGround(x, z) {
  if (app.track.surveyRoad) return app.track.surveyedGround(x, z).y;
  return app.sampler.height(x, z) + (app.sampler.info(x, z, deck)?.lift || 0);
}
const audioFrame = {
  listener: { pos: [0, 0, 0], vel: [0, 0, 0], fwd: [0, 0, -1], right: [1, 0, 0], interior: 0, nose: 0, roof: false },
  player: null, cars: null, env: { crowd: 0, forest: 0, ground: acousticGround },
};
const AUDIO_REFL = [0.55, 0.9, 0.75, 0.3, 0.95, 0];   // barrier reflectivity by track BARRIER code: armco, wall, wall+fence, tyres, pit wall, none
function feedAudio(dt) {
  const g = app.game, race = g.race, au = app.audio;
  if (!au || !au.ok || !race) return;
  const cam = g.camera, w = cam.world, li = audioFrame.listener, pl = race.player;
  li.pos[0] = w[12]; li.pos[1] = w[13]; li.pos[2] = w[14];
  li.right[0] = w[0]; li.right[1] = w[1]; li.right[2] = w[2];
  li.fwd[0] = -w[8]; li.fwd[1] = -w[9]; li.fwd[2] = -w[10];
  li.vel[0] = pl.vel[0]; li.vel[1] = pl.vel[1]; li.vel[2] = pl.vel[2];
  // (at a Le Mans start the camera is in the cabin only once the driver is: g.lmCam, cam.lmInCabin)
  li.interior = g.lmCam ? (cam.lmInCabin ? 1 : 0) : cam.mode === 0 ? 0 : (cam.lookBack || cam.view === 'tcam') ? 0.35 : 1;
  li.nose = li.interior >= 0.9 && !g.lmCam && (cam.view === 'nose' || cam.view === 'wing') ? 1 : 0;
  audioFrame.player = app.ui.screen === 'hud' || app.ui.screen === 'intro' ? pl : null;
  audioFrame.cars = race.cars;
  if (app.revs && !g.paused) { audioFrame.revs = pl && app.revs.update(dt, pl); if (!audioFrame.revs) app.revs = null; }
  const e = audioFrame.env, tr = app.track, s = pl.s;
  e.sightLines = tr.sightLines;
  const lastCrowd = e.crowd;
  surroundings(tr).at(s, pl.d, e);
  e.crowd = lastCrowd + (e.crowd - lastCrowd) * -Math.expm1(-dt * 1.5);
  const f = app.sampler.forest(pl.pos[0], pl.pos[2]);
  e.forest += (f - e.forest) * -Math.expm1(-dt * 2);
  e.evening = g.evening; e.wind = pl.speed;
  // Nearby barriers reflect the player's engine.
  const ti = Math.floor(tr.wrapS(s) / tr.ds) % tr.n, tL = tr.barType[0][ti], tR = tr.barType[1][ti];
  e.wallL = tr.wall[0][ti] - pl.d; e.wallR = tr.wall[1][ti] + pl.d;
  e.reflL = AUDIO_REFL[tL] ?? 0.5; e.reflR = AUDIO_REFL[tR] ?? 0.5; e.postsL = tL === 0; e.postsR = tR === 0;
  // the stands and buildings behind them, a bridge overhead, and the trees some way behind each barrier
  const F = tr.frame(s), trees = (d) => app.sampler.forest(F.x + F.lx * d, F.z + F.lz * d);
  e.treesL = trees(tr.wall[0][ti] + 12); e.treesR = trees(-tr.wall[1][ti] - 12);
  e.rain = wxNow.rate ? wxNow.rate / 10 : 0; e.wet = app.renderer.wetness;
  li.roof = li.interior > 0.5 && app.behindGlass;
  au.update(dt, audioFrame);
}

// The studio is silent but for the menus, until the car leaves: then it is heard from the camera, between the walls
const filmCar = { p: null, aero: { trim: 1, lowDrag: 0, airBrake: 0 }, brake: 0, gear: 1, shiftTimer: 0, turboSpool: 0, motorPower: 0, regenPower: 0, draft: 0, kerbRumble: 0,
  wheels: Array.from({ length: 4 }, () => ({ onGround: true, load: 2600, surface: 0, slip: 0, slipRatio: 0, slipAngle: 0 })), runner: { state: 'fire', fireT: 0 } };
const filmEnv = { evening: 0, crowd: 0, forest: 0, wind: 0, rain: 0, wet: 0, wallL: 8, wallR: 8, reflL: 0.9, reflR: 0.9, postsL: false, postsR: false, hall: 1 };
function feedStudio(dt) {
  const F = app.studio.film, au = app.audio, li = audioFrame.listener, w = app.studio.world;
  if (!au?.ok) return;
  li.pos.splice(0, 3, w[12], w[13], w[14]); li.right.splice(0, 3, w[0], w[1], w[2]); li.fwd.splice(0, 3, -w[8], -w[9], -w[10]); li.vel.fill(0);
  li.interior = li.nose = 0; li.roof = false;
  if (F) { Object.assign(filmCar, { p: F.p, speed: F.speed, rpm: F.rpm, throttle: F.throttle }); filmCar.runner.fireT = F.running ? 1 : 0; }
  au.update(dt, { listener: li, player: F ? filmCar : null, cars: [], env: filmEnv });
}

// ---- game flow ----------------------------------------------------------------------------------------------------
const QUALITY_KEYS = new Set(['quality', 'autoFps', 'renderScale', 'motionBlur', 'boardLights', 'hdr']);
const STEER_KEYS = new Set(AID_KEYS);
const ASSIST_SET = new Set(ASSIST_KEYS);

// Audio plays again on a title, a race's start or its results, unless the tab is hidden or the GPU is lost (app.paused).
function wakeAudio() { app.audio?.setPaused(document.hidden || !!app.paused ); }
// o: the race as the menus set it (ui.js start, ui/career.js): car, cars, playerSlot, difficulty, assists, field, start,
// weather, timeOfDay, laps or duration (a timed race) in place of the circuit's own laps, hotlap (a time trial),
// season ({ index, name, rounds }: a season's round, with its grid order and seed; qualified: the grid is one the
// driver qualified for), qualify ({ rivals }: with hotlap, the round's qualifying lap), net (a network race).
// The card for the race ahead: what of it is known (ui.js showFilm, showIntro). length: the circuit's; grid: the place on it
function raceCard(o, def, length, grid) {
  const { settings } = app.ui, cars = o.hotlap ? 1 : clamp(Math.round(o.cars ?? 20), 1, 20);
  return { circuit: def.name, length: def.officialLength ?? length, laps: o.hotlap ? 1 : o.laps ?? def.laps, duration: o.duration, cars, grid,
    weather: o.weather ?? settings.weather, timeOfDay: o.timeOfDay || settings.timeOfDay, hotlap: !!o.hotlap,
    best: o.hotlap && !o.qualify ? bestOf(loadProfile(), def.id, o.car || settings.car)?.trial : 0,
    kicker: o.net ? 'Online race' : o.season ? `${o.qualify ? 'Qualifying · ' : ''}Round ${o.season.index + 1} of ${o.season.rounds} · ${o.season.name}` : o.hotlap ? 'Time trial' : undefined };
}
// How long a race's card stands before the driving begins (s): over the opening shot, without one, and where there is no card
const CARD = 3.4, STILL_CARD = 5, NO_CARD = 1;
function raceOptions(o) {
  const ui = app.ui, def = app.world.def;
  const weather = o.weather ?? ui.settings.weather;
  const timeOfDay = o.timeOfDay || ui.settings.timeOfDay, car = o.car || ui.settings.car, laps = o.hotlap ? 1 : o.laps ?? def.laps;
  return { car, playerSlot: o.playerSlot, cars: o.cars, difficulty: o.difficulty, assists: o.assists,
    field: o.field ?? ui.settings.field,
    start: o.start, startF1: o.startF1 ?? ui.settings.startF1, startLM: o.startLM ?? ui.settings.startLM, laps, duration: o.duration, hotlap: o.hotlap, qualify: o.qualify,
    order: o.order, best: o.hotlap ? loadTrace(def.id, car) : null,            // (a time trial runs against the best lap on record)
    tyres: o.net || o.hotlap ? null : o.tyres ?? ui.settings.tyres,            // (tyres that wear: a race against rivals on this machine)
    weather, timeOfDay, seed: o.seed ?? raceSeed(), ...o.net };     // (an online race: the server's seed)
}
// again: the same race once more. Its card has been read, and it opens in the driver's own view
function startRace(o, again = false, prepared = finish(app.game.prepare(raceOptions(o)))) {
  const g = app.game, ui = app.ui, def = app.world.def;
  const lit = !!app.film;                             // (out of the garage: its last picture, full of light, stays until the race's first)
  if (!lit) ui.cover('dark');
  audioFrame.revs = null;
  app.revs = lit && app.studio.film ? new OpeningRevs(app.studio.film) : null;
  app.studio.hide(); app.film = null;
  app.flash = lit ? { hold: 3, t: 0 } : null;
  app.renderer.post.whiteout = lit ? 1 : 0;
  app.lastOptions = o; app.session = null;
  app.renderer.tracks.reset();
  app.renderer.post.glass.clear(); app.renderer.post.lensWater.clear();
  const { weather, car } = prepared.opts;
  g.haloInCockpit = ui.settings.haloInCockpit;
  g.enter(prepared);
  app.engineer.reset(); app.engineerT = 0;
  ui.online = !!o.net;
  app.weather = weather;
  applyWeather(weather);
  wakeAudio();
  app.input.shaper.level = steerLevel(o.assists || {});
  ui.restrictSetting('camera', g.camera.views);
  // An onboard start without a card cuts to the selected seat in the
  // garage flare. Never switch mounts after handing control to the driver.
  const bare = again || (lit && !g.medals && !g.quali);
  const drive = ownView();
  app.opening = again || calm.matches || g.race.lemans || (bare && drive !== 0) ? null : new OpeningShot();
  g.camera.mode = app.opening ? 0 : drive;
  g.camera.reset();
  ui.showIntro({ ...raceCard(o, def, app.track.length, g.race.playerIndex + 1), bare, tyres: g.race.player?.tyres?.compound.name, quali: g.quali && lapTargets(g.quali),
    medals: g.medals, medal: g.medals ? bestOf(loadProfile(), def.id, car)?.medal : undefined });
  app.flow = 'intro'; app.introClock = 0; app.introFor = bare ? NO_CARD : app.opening && !o.net ? CARD : STILL_CARD; app.countLast = 99; app.lastStartLights = 0;
}
// From the title to a race the car drives out of the garage (game/driveout.js), and the circuit is built behind that. Where
// movement is unwelcome or the page is hidden, behind the loading screen. (A network race builds its own first: game/online.js.)
// PIECE: how long the building may keep the picture waiting at a time (ms), here and at the title
const PIECE = 5;
let leaving = false;
async function goRacing(o) {
  if (leaving) return;                                // (Start pressed twice)
  leaving = true;
  const id = app.ui.settings.circuit;
  try {
    await releasing;
    if (calm.matches || document.hidden) { pace.piece = Infinity; await switchCircuit(id); startRace(o); return; }
    const film = app.film = { loaded: 0, skip: false }, shape = circuitShape(id), card = raceCard(o, circuitById(id), shape.length);
    // (a mixed field lines up by class: the place in it is known once it stands)
    if (!o.hotlap && o.field !== 'mixed') card.grid = Math.min(o.playerSlot ?? 15, card.cars - 1) + 1;
    app.ui.showFilm(shape, card);
    pace.piece = PIECE;
    const end = new Promise((done) => { film.end = done; });
    await app.studio.leave(o.car || app.ui.settings.car);       // (its room is made before the circuit is begun: what is made meanwhile belongs to that)
    await switchCircuit(id);
    const prepared = await inPieces(app.game.prepare(raceOptions(o)));
    film.ready = true;
    await end;
    startRace(o, false, prepared);
  } catch (e) { console.error(e); app.film = null; app.studio.hide(); }      // (switchCircuit has said what went wrong)
  finally { leaving = false; pace.piece = Infinity; }
}
// One frame of the way out. The controls are only read for the key that ends it.
function filmFrame(dt) {
  const { film, input, studio } = app;
  unscoped(resize);   // A window resize during the build replaces targets needed after this circuit is released.
  input.poll(dt, 0);
  if (input.pad.accept || input.pad.back) handlers.onSkipFilm();
  app.renderer.simDt = dt; app.behindGlass = false;
  const ready = !!film.ready;
  film.loaded = Math.max(film.loaded, ready ? 1 : film.progress ?? 0);
  app.ui.filmReady(ready);
  if (film.over) return;
  // (the frames drawn while a circuit is being built allocate nothing for it)
  unscoped(() => studio.roll(dt, film.loaded));
  const show = studio.film;
  if (film.skip && ready) show.hurry();
  if (show.flash > 0.02) app.ui.filmOut();
  if (show.done) { film.over = true; setTimeout(film.end, 20); }      // (the picture stands, all light, while the race is set up)
}
// The title: the driver's car in the studio, with no circuit in memory (the one raced on is released). A circuit is built
// when a race on it starts. focus: the page whose row is focused; lobby: the menu opens on the network lobby.
let releasing = null;                                  // the last circuit on its way out of memory; the next one waits for it
function toTitle(focus, lobby = false) {
  if (switching) return;                              // (a circuit is being built: whoever asked for it goes on from there)
  const { ui } = app, back = !!app.world;
  if (back) ui.cover('dark');
  app.game = null; app.opening = app.film = app.flash = app.revs = audioFrame.revs = null; app.session = null; app.flow = 'title';
  ui.online = false;
  ui.showTitle({ focus, lobby });
  wakeAudio();                                        // (out of a pause menu too: an online race can end behind it)
  const last = releasing;
  releasing = (async () => {
    await last; await showCar(ui.settings.car);
    if (back) await noCircuit();
  })().catch((e) => console.error(e));
}
// While the title stands still, what the next race needs whatever else is chosen is made ready, a little at a time: the way
// out of the garage, the trees as they grow, and the survey of the circuit selected. A race that starts meanwhile waits for
// the step in hand and makes the rest itself.
let ahead = Promise.resolve(), aheadOf = null, chosen = null, still = 0;
function readAhead(dt) {
  const id = app.ui.settings.circuit;
  if (id === aheadOf) return;
  still = id !== chosen || app.studio.slide || !app.studio.on || app.world || switching || leaving ? 0 : still + dt;
  chosen = id;
  if (still < 1) return;
  still = 0;
  const def = circuitById(id), last = ahead, of = aheadOf;
  aheadOf = id;
  ahead = (async () => {
    await last; letGo(of);
    if (leaving || switching) return;
    pace.piece = PIECE;
    const garage = async () => {
      for (const step of [() => app.studio.wayOut(), createFoliageTextures, () => inPieces(growVegetation(def.env.trees.species === 'country' ? 'country' : 'alpine'))]) {
        if (leaving || switching) return;
        await step(); await nextTick();
      }
    };
    try {
      await together([prepareCircuit(def), garage()]);
      if (!leaving && !switching) getTrack(id);
    } finally { if (!leaving) pace.piece = Infinity; }
  })().catch((e) => console.warn(e));                 // (the race makes it again, and says so if it cannot)
}
// (the survey of a circuit that is not raced on after all)
function letGo(id) { if (id) { dropTrack(id); releaseCircuit(circuitById(id)); } }
// The renderer without a circuit, and whatever was built of the last one let go
async function noCircuit() {
  const w = app.world;
  app.world = null;
  await app.renderer.setTerrain(unscoped(noTerrain));
  disposeWorld(w);
}
// The car on show at the title, in the part of the picture the menu leaves free (of the garage's size, so that going there
// does not change the lens), and the cameras it has for the settings
const titleFrame = () => (app.renderer.width > app.renderer.height * 1.2 ? { left: 0.38, right: 0.98, top: 0.12, bottom: 0.8 } : { left: 0.05, right: 0.95, top: 0.1, bottom: 0.42 });
async function showCar(id, dir = 0) {
  const m = app.carModels.find((c) => c.id === id) ?? app.carModels[0];
  app.ui.restrictSetting('camera', new CarCamera(m.anchors, m.dims, modelClass(m)).views);
  app.studio.camera.frame = titleFrame();
  return app.studio.show(id, calm.matches ? 0 : dir);
}
// The view the driver has chosen. The opening shot leads to the chase view: where another is chosen, it is cut to at the end
const ownView = () => Math.max(0, CAMERA_MODES.indexOf(app.ui.settings.camera));
function endOpening() {
  app.opening = null;
  if (ownView() !== app.game.camera.mode) { app.game.camera.mode = ownView(); app.game.camera.reset(); }
}
// now: the driver asked for it, or the race is on. Otherwise the opening goes on to its end behind the instruments
function enterHud(now = true) {
  if (app.opening && ownView() !== app.game.camera.mode) endOpening();
  else if (now) app.opening?.hurry();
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

// In a network race the room's AI drives this car while the driver cannot see the road: the tab hidden, or the
// pause menu over it. Back in view, the car comes back where the AI has it.
const netAway = () => app.online.away(document.hidden || app.ui.screen === 'pause');
// (in a network race the host asks the server; the others cannot skip)
const skipFormation = () => (app.ui.online ? app.online.skip() : app.game.skipFormation());

const handlers = {
  onStart(o) {
    if (!app.audio.ok) app.audio.init().then(applyVolumes);
    settleSession();
    if (app.game) startRace(o); else goRacing(o);
  },
  onRestart() { settleSession(); startRace(app.lastOptions, true); },
  // a network race: from its results back to the lobby; from the pause menu, out of it altogether
  onQuit() {
    settleSession();
    if (!app.ui.online) toTitle();
    else if (app.flow === 'results') app.online.backToLobby();
    else { app.online.leave(); toTitle(); }
  },
  // (a network race goes on behind the pause menu, with the room's AI driving this car until the menu closes)
  onPause() { if (!app.ui.online) app.game.paused = true; app.audio.setPaused(true); netAway(); },
  onResume() { app.game.paused = false; app.audio.setPaused(false); netAway(); },
  onSkipFilm() { if (app.film) app.film.skip = true; },
  onSkipIntro() { if (app.flow === 'intro') enterHud(); },
  onRespawn() { app.game.respawn(); },
  onSkipFormation() { if (app.flow === 'race') skipFormation(); },
  onConnect({ address, name }) { if (!app.audio.ok) app.audio.init().then(applyVolumes); app.online.connect(address, name); },
  onLobbyStart() { app.online.start(); },
  onLeave() { app.online.leave(); toTitle('online'); },
  hdrNote: () => app.renderer?.post?.hdrNote || '',   // why HDR output is not on, for the Graphics menu
  // the garage: a car on show in the studio (resolves to its camera), or none: the player's own again
  // dir: from which side the car comes in, 0: at once
  onStudio(id, dir = 0) {
    if (app.flow !== 'title' || app.world || app.film || switching) return null;
    return id === null ? showCar(app.ui.settings.car, 1) : app.studio.show(id, calm.matches ? 0 : dir);
  },
  onSetting(key, value) {
    if (app.ui.screen === 'pause' || QUALITY_KEYS.has(key)) pausedFrames.invalidate();
    const g = app.game;
    if (key === 'camera' && g) { app.opening = null; g.camera.mode = Math.max(0, CAMERA_MODES.indexOf(value)); g.camera.reset(); }
    else if (key === 'haloInCockpit' && g) g.haloInCockpit = value;
    else if (QUALITY_KEYS.has(key)) applyQuality();
    else if (key.startsWith('vol')) applyVolumes();
    else if (ASSIST_SET.has(key)) {
      const assists = assistsOf(app.ui.settings);
      if (app.lastOptions) app.lastOptions.assists = assists;
      if (g?.race && g.player) g.race.setAssists(assists);
    }
    else if (key === 'car') handlers.onStudio(null);
    if (STEER_KEYS.has(key)) app.input.shaper.level = steerLevel(app.ui.settings);   // key ramps per steering level
    if (app.online.active) { app.online.setting(key, value); if (key === 'car') app.online.profile(); }
    if (app.audio.ok) app.audio.ui('select');
  },
};

// ---- worlds: everything that depends on the circuit, built and released as a unit ------------------------------
// Make one outline as soon as the centreline is ready, before building the
// scenery. Loading, the title and the HUD all follow the same stations.
function courseMap(tr, def) {
  const np = Math.round(tr.n / 6), pts = new Float32Array(np * 2), f = {};
  for (let i = 0; i < np; i++) {
    tr.frame(i * tr.length / np, f);
    pts[i * 2] = f.x; pts[i * 2 + 1] = f.z;
  }
  const xs = pts.filter((v, i) => i % 2 === 0), zs = pts.filter((v, i) => i % 2 === 1);
  const idx = (s) => Math.min(np - 1, Math.round(tr.wrapS(s) / tr.length * np));
  return { points: pts, box: [Math.min(...xs), Math.min(...zs), Math.max(...xs), Math.max(...zs)], sectorMarks: [idx(tr.sectors[0]), idx(tr.sectors[1])], name: def.name, length: tr.length, corners: tr.corners.filter((c) => c.name && !c.minor).map((c) => ({ name: c.name, index: idx(c.apex) })) };
}
// What is made side by side allocates into the same world. All of it is done before an error releases that scope.
async function together(parts) {
  const results = await Promise.allSettled(parts);
  for (const result of results) if (result.status === 'rejected') throw result.reason;
  return results.map(r => r.value);
}
// GPU buffers and textures created while a world is built are recorded (gpu.scope) and destroyed with it.
// progress: how much of the time it takes has gone, as measured (driveout.js goes by it), and what is made next
async function buildWorld(id, progress) {
  const def = circuitById(id), w = { id, def }, t0 = performance.now();
  gpu.scope = w.gpu = [];
  try {
    await prepareCircuit(def);
    w.track = getTrack(id);
    w.planned = w.track.showPlanned(app.ui.settings.futureBuildings) ? app.ui.settings.futureBuildings : null;   // (null: this circuit plans none)
    w.map = courseMap(w.track, def);
    // (in the waits for the graphics card. A race can do without it: it only starts less smoothly)
    const { car, field } = app.ui.settings, raced = app.carModels.filter((m) => field === 'mixed' || m.id === car);
    const rehearsed = rehearse(w.track, raced, nextTick).catch(console.error);
    configureTerrain(def.env);
    await progress(0.01, def.env.kind === 'alpine' ? 'Sculpting the valley' : 'Sculpting the countryside');
    w.terrainTex = await generateTerrain(w.track);
    w.sampler = new TerrainSampler(w.terrainTex.cpu);
    await breathe();
    w.terrain = new Terrain(w.terrainTex, def.env);
    await progress(0.13, 'Laying the circuit');
    w.road = new Road(w.track, app.rainFx.impacts);
    // (each begins with work of its own: the picture gets its turn between them)
    const begun = [];
    for (const begin of [() => w.terrain.init(), () => app.renderer.setTerrain(w.terrainTex), () => w.road.init(w.terrainTex.normalNear)]) {
      const work = begin(); work.catch(() => {});          // (reported by together)
      begun.push(work); await breathe();
    }
    await together(begun);
    await progress(0.31, 'Raising the grandstands');
    w.rt = new RtScene();                               // the venue's triangles, for ray-traced reflections
    w.scene = new StaticScene(w.rt);
    w.trackside = await inPieces(raiseTrackside(w.track, w.sampler, w.scene));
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
    await breathe();
    app.renderer.lights.build();
    await breathe();
    await w.scene.init(await createSignAtlas(def.signs), app.renderer.atmo.cubeView); await progress(0.47, 'Planting the forest');
    for (const L of startLamps) L.chunk.mesh.indexCount = 0;      // (packing needs the real counts)
    w.parked = new ParkedCars(w.trackside.parked);
    w.trees = new Trees(w.track, w.sampler);
    await breathe();
    w.grass = new Grass(w.track, w.sampler, app.fx.air);
    w.meadow = new Meadow(w.terrainTex, w.track, w.grass, app.renderer.textures.noiseView);
    const depth = app.renderer.farDepth.view;
    const [standing] = await together([w.trees.init(depth, app.renderer.main), w.grass.init(depth).then(() => w.meadow.init(w.road.groundPages)), w.parked.init(depth, app.renderer.main)]);
    await progress(0.7);
    await inPieces(w.rt.building(standing));
    await progress(0.98);
    w.mould = await rehearsed;
  } catch (e) {
    for (const o of w.gpu) { try { o.destroy(); } catch (x) { /* already gone */ } }
    throw e;
  } finally { gpu.scope = null; }
  w.buildMs = Math.round(performance.now() - t0);
  return w;
}
function installWorld(w) {
  const r = app.renderer;
  // Submit the cars before the expensive ground shaders so their depth
  // masks the landscape, especially through the cockpit and on the grid.
  w.drawables = [w.road, w.scene, w.parked, w.trees, w.grass, w.meadow, w.terrain];
  for (const d of w.drawables) r.add(d, app.people);
  app.world = w;
  r.setScene(w.rt, w.scene.signTex); r.track = w.track;
  const air = climateOf(w.def.id);
  if (air.haze) r.atmo.setAir(air.haze, w.track.datum / 1000); else r.atmo.setAir();
  surroundings(w.track);                              // (what echoes is worked out here, not on a race's first frame)
  Object.assign(app, { track: w.track, sampler: w.sampler, terrain: w.terrain, road: w.road, scene: w.scene, trees: w.trees, grass: w.grass, meadow: w.meadow });
  app.game = new Game({ track: w.track, posts: w.trackside.posts, cars: app.cars, people: app.people, driverRig: app.driverRig, models: app.carModels, sampler: w.sampler, setEvening: app.setEvening, setStartLights: w.setStartLights, lights: r.lights, renderer: r, fx: app.fx });
  app.ui.setTrack(w.map);
  applyQuality();
}
function disposeWorld(w) {
  if (!w) return;
  for (const d of w.drawables ?? []) app.renderer.remove(d);          // (none if it was never installed)
  for (const o of w.gpu) o.destroy();
  w.gpu.length = 0;
  if (app.world === w) app.world = null;
  if (app.world) return;
  app.game = audioFrame.player = audioFrame.cars = audioFrame.revs = null;
  audioFrame.env.sightLines = null;
  audioFrame.env.crowd = audioFrame.env.forest = 0;
  app.rainFx.releaseField();
  app.renderer.post.glass.releaseMeta();
  app.fx.clear();
  for (const k of ['track', 'sampler', 'terrain', 'road', 'scene', 'trees', 'grass', 'meadow']) app[k] = null;
  dropTrack(w.id); releaseCircuit(w.def);
}
async function loadWorld(id, progress) {
  const w = await buildWorld(id, progress);
  try {
    installWorld(w);
    await progress(0.99, 'Preparing the first frame');
    return w;
  } catch (e) {
    disposeWorld(w);
    throw e;
  }
}
// Builds a circuit's world, in place of one that stands (the page is never reloaded). Requests made while a switch is
// running are queued; only the latest one is built. The caller goes on to the race: nothing else shows the new world.
let switching = null, switchWanted = null;
// (up: with the buildings its circuit plans shown or left out as the setting says)
const isUp = (id) => app.world?.id === id && (app.world.planned === null || app.world.planned === app.ui.settings.futureBuildings);
async function switchCircuit(id) {
  switchWanted = id;
  if (switching) return switching;
  const film = app.film;
  let failed = false;
  switching = (async () => {
    await releasing; await ahead;
    if (!film) { app.studio.hide(); app.audio?.setPaused(true); }
    while (switchWanted && !isUp(switchWanted)) {
      const next = switchWanted, def = circuitById(next), t0 = performance.now();
      app.switching = true;
      app.ui.setLoading(0.02, 'Loading circuit data', def.name);
      app.ui.loadingTrack(circuitShape(next));
      await nextTick();
      disposeWorld(app.world);
      if (aheadOf !== next) letGo(aheadOf);
      aheadOf = null;                                   // (its survey goes with the world from here on)
      try {
        await loadWorld(next, (p, label) => { app.ui.setLoading(0.05 + p * 0.9, label); if (film) film.progress = 0.96 * p; return nextTick(); });
        app.ui.setLoading(1, 'Ready');
        await nextTick();
      } catch (e) {
        switchWanted = null;
        app.ui.showError('This circuit could not be built', 'Reload the page to try again. ' + (e && e.message ? e.message : String(e)));
        throw e;
      }
      app.timings.switch = Math.round(performance.now() - t0);
      app.switching = false;
    }
  })();
  try { await switching; } catch (e) { failed = true; throw e; } finally { switching = null; app.switching = failed; }
}
// The session just run, for its results screen: entered on record (game/record.js) once, when its results are final
// or when the driver leaves them before that (settleSession: the results screen's way out, or the page closing).
function sessionRecord() {
  const o = app.lastOptions || {};
  return new SessionRecord({ game: app.game, opts: o, circuit: app.world.def.id, car: o.car || app.ui.settings.car, difficulty: o.difficulty ?? app.ui.settings.difficulty });
}
const settleSession = () => app.session?.results(true);
// What the pit wall sees, for the race engineer (game/engineer.js): the HUD's last snapshot, the rain to come when the
// weather moves, the water on the track now (a race on tyres that wear), and the race's fastest lap.
const wxAhead = {};
function engineerView(g) {
  const s = g.snap, race = g.race, wx = race.weather, fl = race.bestLapCar;
  return { phase: s.phase, time: race.time, lap: s.lap, laps: s.laps, place: s.place, lastLap: s.lastLap, gapAhead: s.gapAhead, gapBehind: s.gapBehind,
    timeLeft: s.timeLeft, flagged: s.flagged, rain: wx.dynamic ? (t) => wx.sample(t, wxAhead).rate : null,
    tyres: s.tyres, water: s.tyres ? wx.sample(race.time, wxAhead).water : 0,
    fastest: fl >= 0 ? { code: g.entries[fl].code, time: race.bestLap, mine: fl === race.playerIndex } : null };
}
function applyVolumes() {
  const s = app.ui.settings;
  app.audio.setVolume({ master: s.volMaster, engine: s.volEngine, effects: s.volEffects, ambience: s.volEffects });
}

// The title and the pages beside it, with no race under them: the gamepad's way through the menus and the turning of the
// track selector's picture.
function menuTick(dt) {
  const { ui, input: inp } = app, { keys } = inp, held = (code) => (keys.has(code) ? 1 : 0);
  inp.mouseCapture = false;
  inp.poll(dt, 0);
  const pad = inp.pad;
  for (const k of ['up', 'down', 'left', 'right', 'accept', 'back']) if (pad[k]) ui.nav(k);
  readAhead(dt);
  if (ui.screen === 'browse') ui.look((held('KeyD') - held('KeyA') + pad.turn) * 1.9 * dt, (held('KeyW') - held('KeyS') - pad.tilt) * 0.9 * dt);
  return null;
}
// Input, menus, messages and results. Returns the driving state for this frame, or null.
function flowTick(dt) {
  if (!app.game?.race) return menuTick(dt);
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
  inp.poll(dt, pl ? pl.speed : 0, performance.now(), onHud && !g.paused && pl ? race : null);
  // gamepad drives the menus through ui.nav; the keyboard is handled by the UI itself
  const pad = inp.pad;
  for (const k of ['up', 'down', 'left', 'right', 'accept', 'back']) if (pad[k] && !onHud) ui.nav(k);
  if (pad.pause) ui.nav('pause');
  const a = inp.actions;
  if (onHud && !g.paused) {
    if (a.camera) {
      app.opening = null;
      const lmView = g.cycleCamera();
      if (lmView) ui.message(lmView === 'eye' ? 'Eye cam' : 'Chase cam', 'info', 1.5);
      else ui.setSetting('camera', CAMERA_MODES[g.camera.mode]);
    }
    if (a.dashboard) g.brakePage = !g.brakePage;
    if (pl && g.roadControls) {
      const msg = g.roadControls.handle(a, pl.speed);
      if (msg) ui.message(msg, 'info', 1.5);
    }
    if (a.respawn) handlers.onRespawn();
    if (a.skip) skipFormation();
  }
  if (a.netStats) app.netStats = !app.netStats;
  const st = app.netStats && app.online.active ? app.online.net.stats : null;
  ui.setNetStats(st && `round trip ${st.rtt} ms · jitter ${st.jitter} ms\nothers predicted ${Math.round(st.extrapolatedMs)} ms ahead of their newest state\n`
    + `in ${st.inKBps} KB/s · out ${st.outKBps} KB/s`);
  if (app.flow === 'intro') { app.introClock += dt; if (app.introClock > app.introFor) enterHud(false); }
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
    const isGreen = e.type === 'green' && onHud;
    if (app.audio.ok && !isFinalLapCross) {
      if ((e.type === 'lap' && mine && e.lap === race.laps - 1 && race.laps > 1 && !e.best && !race.duration) || e.type === 'timeUp') app.audio.ui('final');
      else if (mine || myCol || nearCol || isGreen) app.audio.event(e, mine || isGreen || myCol);
    }
    if (!pl) continue;
    app.vibration.feel(e, pl, race.playerIndex);
    if (e.type === 'jumpStart' && mine) ui.message(jumpStartText(e, pl), 'warn', e.dsq ? 9 : 6);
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
  // (at rest in menus, in a pause, on foot, and while the keyboard drives)
  app.vibration.update(dt, pl, onHud && !g.paused && !lmBoarding && inp.usingPad && ui.settings.vibration ? inp.device : null);
  // the race engineer's radio, twice a second (not in a time trial)
  if (onHud && !g.paused && pl && g.snap && ui.settings.engineer && !g.opts.hotlap && (app.engineerT += dt) >= 0.5) {
    const line = app.engineer.update(app.engineerT, engineerView(g));
    app.engineerT = 0;
    if (line) ui.message(line.text, line.kind, line.seconds, 'radio');
  }
  if (app.flow === 'race' && g.state === 'finished' && g.finishClock > 4.5) {
    app.session = sessionRecord();
    app.session.show(ui); app.flow = 'results';
    wakeAudio();                                        // (an online race finishes behind the pause menu too)
  } else app.session?.update(dt, ui);
  // (a poll taken on a menu never drives the car: a pad's B that resumed or A that skipped the intro is not also a shift)
  return onHud && ui.screen === 'hud' && !g.paused && pl ? inp.state : null;
}

// The light the car drove out into falls again in the race, once the first pictures of that are drawn (they take longer)
const FLASH = 0.9;                                    // (s)
function flashFrame(dt) {
  const f = app.flash;
  if (!f) return;
  if (f.hold) f.hold--; else f.t += Math.min(dt, 1 / 30);
  app.renderer.post.whiteout = Math.max(0, 1 - f.t / FLASH) ** 1.4;
  if (f.t >= FLASH) app.flash = null;
}
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const NO_KEYS = new Set(), NO_PAD = { turn: 0, tilt: 0, zoom: 0 };
// The car passes have committed both poses of every wiper here. Use those
// poses to clear the pane and the observed car's speed and wake for spray.
function cameraWater(r) {
  const g = app.game, { glass, lensWater } = r.post;
  if (r.room || app.freeCam || !g?.race) {
    glass.set(null); lensWater.set(0); app.behindGlass = false;
    return;
  }
  const fi = app.cars.cabinCar ?? -1, driver = g.race.cars[fi] ?? g.race.player;
  const pane = g.inCabin && app.cars.glassOf(fi, glass.frame);
  app.behindGlass = g.inCabin && (pane || !!g.carModels[fi]?.interiorCut);
  // The chase lens is hooded. An open cockpit uses the helmet's visor.
  const dry = app.behindGlass || g.camera.view === 'chase';
  const spray = pane || !dry ? glass.sprayAhead(g.race, driver, r.wetness, g.sprayDepths) : 0;
  const { amount, rate } = app.rainFx, dt = r.simDt, pupil = pupilOf(r), wind = app.fx?.wind;
  // (the water on the bodywork takes them with the next frame's poses)
  app.cars.spray = glass.sprayAhead(g.race, driver, r.wetness, g.sprayDepths);
  if (wind) app.cars.wind = wind;
  lensWater.set(dry ? 0 : amount, driver.speed, dt, g.inCabin ? 'visor' : 'lens',
    dry ? 'glass' : g.camera.view, dry ? 0 : spray, rate, pupil, g.camera.world, driver, wind,
    r.fovY, r.main.data[V.venue + 3] / 60, !dry && r.wetness > 0.05 && app.fx?._volOn);
  glass.sky = r.atmo.cubeView;
  glass.set(pane ? glass.frame : null, amount, driver.speed, dt,
    pane ? app.cars.modelIndex[fi] + ':' + fi : '', spray, driver.accel, driver.vel, wind, rate, pupil);
}

// One rendered frame. With a game running the car camera drives the view unless a developer view (freeCam) is active.
function frame(dt, inp = null) {
  resize(); flashFrame(dt);
  const g = app.game;
  app.renderer.chaseTarget = null;
  if (app.studio.on) {
    app.renderer.simDt = dt;
    const garage = app.ui.page === 'garage';
    if (!garage) app.studio.camera.frame = titleFrame();
    app.studio.frame(dt, garage ? app.input.keys : NO_KEYS, garage ? app.input.pad : NO_PAD, calm.matches);
    return;
  }
  app.renderer.simDt = dt;                            // game time this frame: 0 while a race is paused (cars.js wipers)
  if (!g && !app.freeCam) return;                      // (between a race and the title)
  app.lightning.update(dt, app.renderer, wxNow.rate || 0);   // (the flashes of strikes before this frame's)
  if (g && g.race) {
    // the road lays its rubber along the race's racing line (built with the race; once per line)
    const line = g.race.line, t = g.race.track;
    if (app.road && app.road.track === t) {
      app.road.setLeMans(g.race.lemans);
      if (line && t && t._rubberLine !== line) {
        t._rubberLine = line; t.rubber = line.rubber;
        t.lineD = Float32Array.from({ length: t.n }, (_, i) => line.offsetAt(i * t.ds));
        app.road.updateData();
      }
    }
    g.camera.aspect = app.renderer.width / app.renderer.height;
    app.online.update(dt);              // (a network race: the other cars and the race clock, before the step)
    g.update(dt, inp);
    weatherFrame(g.race);
    if (g.paused) { app.fx.update(0); app.renderer.simDt = 0; }   // (a paused race freezes its spray, sparks, rain and wipers)
    const ui = app.ui;
    // Project the halo from the camera and car pose used for this render, then upload the wheel display.
    if (ui.screen === 'hud') {
      gpuLoad.ms = app.renderer.profile ? app.renderer.profiler?.results?.span : 0; gpuLoad.card = gpu.card;
      ui.update(g.snapshot(), app.renderer.width, app.renderer.height, gpuLoad);
    }
    const wd = ui.onboard.display;
    if (wd.dirty) { app.cars.updateDisplay(wd.levels, wd.rows); wd.dirty = false; }
    if (!app.freeCam) {
      let world = g.camera.world;
      app.renderer.fovY = g.camera.fovY;
      // The rear view is a cut. Interpolating opposite directions would
      // take the camera through the car and can collapse the view basis.
      if (g.camera.lookBack) app.opening = null;
      if (app.opening) {
        world = app.opening.update(g.paused || app.flash?.hold ? 0 : dt, world, g.camera.fovY, g.rs[g.race.playerIndex], g.camera.aspect);
        app.renderer.fovY = app.opening.fovY;
      }
      if (g.camera.view === 'chase' && !g.camera.lookBack && !g.lmCam) {
        app.renderer.chaseTarget = g.rs[app.cars.cabinCar]?.pos;
      }
      app.renderer.render(world, dt, g.camera.cut);
      if (app.opening?.done) endOpening();
      return;
    }
  }
  app.renderer.fovY = 55 * DEG;
  app.renderer.render(app.cam, dt);
}

let last = 0, lastRaf = 0, startTimer = 0;
const pacer = new FramePacer(), gpuLoad = { ms: 0, card: '' };      // (the HUD's FPS counter)
app.pacer = pacer;
app.maxInflight = 3;  // at most: the pacer asks for two, one on the GPU and one being prepared, where that loses nothing
const queueFull = () => pacer.inflight >= Math.min(pacer.depth, app.maxInflight);
const canRun = () => app.ready && !app.paused && (!app.switching || !!app.studio.film) && (!document.hidden || app.online.active);
function cancelStart() {
  if (startTimer) clearTimeout(startTimer);
  startTimer = 0;
}
function startFrame(t) {
  cancelStart();
  const begin = performance.now();
  const dt = last ? clamp((t - last) / 1000, 0, 0.1) : 1 / 60; last = t;
  const film = app.film && app.studio.film, inp = film ? null : flowTick(dt);
  // Keep menu navigation live. A pad action may also have switched worlds.
  const reveal = (app.studio.on || app.game?.race) && app.ui.reveal;
  if (!canRun() || (!reveal && pausedFrames.reuse(app, cssSize, window.devicePixelRatio, calm.matches))) return;
  if (film) filmFrame(dt); else frame(dt, inp);
  if (app.studio.on) feedStudio(dt); else if (app.game) feedAudio(dt);
  if (!pausedFrames.active && !app.studio.on) adaptScale(dt);
  const sub = performance.now();
  pacer.submit(begin, sub);
  const done = () => {
    const now = performance.now();
    app.frameService = pacer.complete(sub, now) / 1000;
    if (reveal) reveal();
    if (!canRun() || document.hidden) return;
    if (startTimer) { if (!pacer.inflight) startFrame(now); }
    // A GPU slower than the display: the next frame is due by now, not at the display's next tick
    else if (pacer.service * (app.refreshHz || 60) > 1000) schedule(now, now);
  };
  gpu.device.queue.onSubmittedWorkDone().then(done, done);
}
function loop(t) {
  requestAnimationFrame(loop);
  autoQuality.tick(app, lastRaf ? clamp((t - lastRaf) / 1000, 0, 0.1) : 1 / 60);
  lastRaf = t;
  if (!canRun()) { last = performance.now(); cancelStart(); return; }
  const now = performance.now();
  // The display stamp removes callback jitter. Remote cars use the
  // monotonic clock, as does a tick immediately after a delayed start.
  schedule(now, t > last + 2 && t <= now && !app.online?.active ? t : now);
}
// Starts a frame, at time t, now or when it is due.
function schedule(now, t) {
  // A pending launch already owns the next free slot, even if multiple
  // display ticks pass while the GPU is occupied.
  if (startTimer || queueFull()) return;
  const due = pacer.due(now);
  if (pacer.inflight && pacer.service && due > now + 0.5) {
    startTimer = setTimeout(() => {
      startTimer = 0;
      const wake = performance.now();
      pacer.woke(due, wake);
      if (!queueFull() && canRun()) startFrame(wake);
    }, due - now);
    return;
  }
  startFrame(t);
}

async function initCars(models) {
  app.carModels = await models;
  app.cars = new Cars(app.carModels, 20);
  await app.cars.init();
}

async function initDrivers() {
  app.people = new People(await loadFigure(), 20);
  app.driverRig = new DriverRig(DRIVER_BODY);
  await app.people.init();
}

function hasTransparentDraws() {
  return (!app.renderer.room && app.scene.wires.length > 0) || !app.fx.idle || app.cars.hasGlazing() || app.lightning.hasWork;
}

async function boot() {
  const t0 = performance.now();
  // (the lap telemetry of earlier versions: megabytes of the room the driver's card and the season need)
  try { for (const lap of ['lastLap', 'bestLap']) localStorage.removeItem('alpenglow.' + lap); } catch { /* no storage */ }
  const ui = app.ui = createUI(document.getElementById('ui'), handlers);
  app.online = createOnline({
    ui, game: () => app.game, startRace: handlers.onStart, toTitle: () => toTitle(undefined, true),
    onGo: () => { if (app.flow === 'intro') enterHud(); },
    switchCircuit: (id) => (isUp(id) && !switching ? Promise.resolve() : switchCircuit(id)),
  });
  // Only the studio and the cars are made here. A circuit is built when a race on it starts.
  ui.setLoading(0.02, 'Preparing graphics', MENU_CARS.find((c) => c.id === ui.settings.car)?.name ?? 'Alpenglow', 'Opening the garage');
  document.getElementById('preload')?.remove();
  if (document.fonts && document.fonts.load) document.fonts.load('italic 820 64px Archivo').catch(() => {});
  try {
    const models = loadCarModels();                  // (unpacked while the graphics device is on its way)
    models.catch(() => {});                          // (reported where it is awaited, below)
    await initGPU(canvas);
    gpu.onError = DEV ? showError : null;
    gpu.onLost = (info) => {
      app.paused = true; app.audio?.setPaused(true);
      ui.showError('The graphics device was lost', 'Reload the page to continue. ' + (info.message || ''));
    };
    const mark = (k, p, label) => { app.timings[k] = Math.round(performance.now() - t0); ui.setLoading(p, label); return nextTick(); };
    ui.setLoading(0.03, 'Preparing graphics');
    app.fx = new Particles();
    app.rainFx = new Rain();
    app.lightning = new Lightning();
    app.textures = createTextures();
    app.renderer = new Renderer();
    // None of these waits for another, and the browser compiles pipelines side by side, so they all start at once.
    const parts = { textures: bakeTextures(app.textures), renderer: app.renderer.init(app.textures, null), cars: initCars(models), drivers: initDrivers(), effects: Promise.all([app.fx.init(), app.rainFx.init(), app.lightning.init()]) };
    let done = 0;
    await Promise.all(Object.entries(parts).map(([k, part]) => part.then(() => mark(k, 0.05 + 0.15 * ++done, 'Compiling shaders'))));
    app.renderer.onGlassPrepass = (enc, r, view) => {
      // Particles.compute includes active rain and pending splashes in this frame's activity.
      r.post.glass.renderGlassPrepass(enc, app.cars, view, app.freeCam ? -1 : app.cars.interior, r.depthView, !app.fx.idle);
    };
    // Projector shadows are ready here. Resolve impacts before shading
    // the road so the ripple and its secondary droplets share a frame.
    app.renderer.onBeforeVolume = (enc, r) => {
      cameraWater(r);
      app.cars.cabinOf(app.cars.cabinCar ?? -1, app.rainFx.cabin);
      app.fx.compute(enc, r, app.rainFx);
      app.fx.volume(enc, r);
      const spray = app.fx._volOn ? app.fx.sprayView : null;
      r.post.glass.setPlume(spray, r.vol);
      r.post.lensWater.setPlume(spray, r.vol);
    };
    app.renderer.onBeforeTransparent = (enc, r) => app.rainFx.field(enc, r, app.fx);
    app.renderer.onTransparent = (pass, r) => {
      if (!r.room) app.scene.draw(pass, 'wire', 0, r.main);
      app.cars.drawGlazing(pass, r);
      app.lightning.draw(pass, r);
      app.fx.draw(pass, r);
    };
    app.renderer.onTransparent.hasWork = hasTransparentDraws;
    app.renderer.post.onAfterAA = (enc, target) => app.rainFx.drawPost(enc, target, app.renderer);
    app.studio = new Studio(app); app.input = new Input(window, ui.touch); app.vibration = new Vibration();
    app.audio = new GameAudio();
    app.renderer.add(app.cars);
    app.renderer.add(app.people);
    ui.setLoading(0.82, 'Lighting the studio');
    await noCircuit();
    applyQuality();
    await showCar(ui.settings.car);
    await mark('studio', 0.92, 'Preparing the first frame');
    frame(1 / 60);
    await gpu.device.queue.onSubmittedWorkDone();
    await mark('ready', 1, 'Ready');
    app.ready = true;
    toTitle();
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
      if (!document.hidden) pausedFrames.invalidate();
      if (document.hidden && app.flow === 'race' && app.ui.screen === 'hud' && app.game.state !== 'finished') { app.ui.showPause(); handlers.onPause(); }
      netAway();                                   // a hidden tab stops driving: the room's AI holds the car
      // (intro and results keep the engines running otherwise; the pause menu stays silent when shown again)
      // (before the audio starts too: a page opened in a background tab is paused at its title)
      // (a circuit being built keeps its silence: switchCircuit starts the audio again when the new world is up)
      app.audio?.setPaused(document.hidden || app.paused || app.switching || app.ui.screen === 'pause');
    });
    window.addEventListener('pagehide', settleSession);      // (results still coming in go on record as they stand)
    requestAnimationFrame(loop);
  } catch (e) {
    if (e instanceof GpuUnsupportedError) { ui.showError('WebGPU is not available', 'Alpenglow renders with WebGPU. Open it in a current desktop Chrome or Edge. ' + e.message); return; }
    ui.showError('Alpenglow could not start', (e && e.message) ? e.message : String(e));
    console.error(e);
  }
}

// ---- developer hooks (used for automated visual checks; localhost only) -------------------------
if (DEV) installDevHooks(app, { canvas, frame, flowTick, feedAudio, handlers, switchCircuit, startRace, applyWeather });

boot();
