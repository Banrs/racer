// Alpenglow UI layer: boot, error, title menu, settings, pre-race intro, in-race HUD, pause, results, touch pads.
// All DOM is created inside the root passed to createUI (the shell's #ui); all CSS comes from styles.js.
//
// ------------------------------------------------------------------------------------------- API
// const ui = createUI(document.getElementById('ui'), handlers)
//   handlers (all optional):
//     onStart(options)        "Start race" on the title menu. options = { difficulty, grid (1-based), playerSlot (0-based),
//                             assists: { abs, tc, sc, steerHelp, autoGears, autoBoost }, settings: {...copy} }. The game then calls
//                             ui.showIntro(...) and/or ui.showHud().
//     onRestart()             "Restart race" (pause) / "Race again" (results). The game restarts and calls showIntro/showHud.
//     onQuit()                "Quit to title" / "Back to title". The game calls ui.showTitle().
//     onPause() / onResume()  fired AFTER the UI has switched screens itself (hud -> pause, pause -> hud).
//     onSkipIntro()           Enter / Space / Esc / tap / nav('accept') on the intro card.
//     onRespawn()             the "Reset to track" hint was tapped (keyboard R is the game's own binding).
//     onSkipFormation()       "Skip to the start" was tapped on the rolling-start panel (touch screens).
//     onSetting(key, value)   any setting changed (menu or ui.setSetting).
//     onConnect({ address, name })  "Connect" on the Multiplayer page (address '' = the server this page came from)
//     onLobbyStart() / onLeave()    the lobby's "Start race" (host) / "Leave"; onQuit() from the results of a network race
//                                   means back to the lobby
//   ui.setLoading(progress01, label)   boot screen; ui.showError(title, detail)
//   ui.setTrack(track)                 once, before the first HUD frame (see contract below)
//   ui.showTitle(info?)                info = { circuit, length (m), laps, cars, focus, keepMenu } (defaults from setTrack)
//   ui.showIntro(info?)                info = { circuit, length (m), laps, cars, grid (1-based), weather, timeOfDay, kicker }; resets the HUD
//   ui.showHud()                       in-race HUD (also the way back from intro)
//   ui.showPause()                     pause menu over the dimmed HUD (no handler fired; use it for blur/visibility auto-pause)
//   ui.showResults(results)
//   ui.update(snap)                    every frame; ignored unless the HUD is the current screen
//   ui.message(text, kind, seconds, icon)  banner; kind 'info' | 'good' | 'best' | 'warn' | 'flag'; icon 'up' | 'time' |
//                                      'warn' | 'flag' | '' (by default the kind picks it)
//   ui.nav(action)                     gamepad: 'up' | 'down' | 'left' | 'right' | 'accept' | 'back' | 'pause'
//   ui.setSetting(key, value, persist?) programmatic change (e.g. the C key cycling the camera); fires onSetting
//   ui.showLobby(view)                 the Multiplayer lobby: view = { lobby (server's lobby message) | null, me (id), isHost,
//                                      status (text), connected }
//   ui.online                          true while a network race is up: the pause and results menus change to suit
//   ui.setNetStats(text | null)        a small read-out of the connection over the HUD (null hides it)
//   ui.restrictSetting(key, allowed)   keep only these choices of a setting (camera views the car model offers)
//   ui.onboard                         the steering wheel's screen (ui/onboard.js); ui.onboard.display is its image
//   ui.settings / ui.screen / ui.touch { active, steer -1..1 (+ = right), throttle, brake, boost }
// Keyboard owned by the UI (the game must not bind these): menus = arrows/WASD, Enter/Space, Esc/Backspace;
// intro = Enter/Space/Esc; HUD = Esc/P (pause). Shown automatically from the snapshot: formation prompt and
// countdown, GREEN FLAG flash, FINAL LAP, CHEQUERED FLAG, WRONG WAY, the reset hint, lap-time freeze.
// Everything else (fastest lap, overtakes, track limits...) is the game's call via ui.message().
//
// ------------------------------------------------------------------------------------------- contracts
// snap (ui.update): {
//   phase: 'formation' | 'racing' | 'finished', timeToGreen (s), raceTime (s), evening 0..1 (as setEvening),
//   speed (m/s), gear (-1 R, 0 N, 1..8), topGear?, rpm, rpmMax, rpmShift, throttle 0..1, brake 0..1,
//   boostEnergy 0..1, boostActive, tc (bool, intervening), abs (bool, intervening),
//   lap (1-based, 0 before the line), laps, place (1-based), cars,
//   lapTime (s, current lap), lastLap, bestLap (s or 0/null), delta (s vs personal best at this point, or null),
//   sector (0..2), sectors: [{ time (s or 0), state: 'none' | 'slower' | 'pb' | 'best' } x3],
//   gapAhead: { name, gap (s) } | null, gapBehind: { name, gap (s) } | null,
//   standings: [{ place, code, name, team, color (css), gap (s to leader, or 'LAP'), isPlayer, lastLap }] leader first,
//   minimap: { cars: Float32Array [x, z, ...] world metres ordered by place, playerIndex },
//   wrongWay, offTrack,
//   optional: view ('cockpit' | ...), wheelDisplay (bool), displayPx (apparent height of the wheel's screen, CSS px),
//   isF1, haloHud { x, y, width } in viewport fractions, straightMode, zoneAvailable, overtake,
//   topGear, regen (bool), aeroMode 'high' | 'low' | 'brake', energyName, energyState }
// HUD layout: the driving read-outs sit bottom centre under the car (rev lamps; a band of brake, hybrid charge and
// throttle; revs, gear, speed); the timing tower is top left (lap, race clock, standings), the lap
// timing panel top right (sectors, position, lap clock, last and best lap, delta), the map bottom left (the whole
// circuit or zoomed on the road ahead, one or the other: the Track map setting) and the car's systems bottom right (aero mode,
// aids, pedal trace). In F1 T-cam the drive cluster sits under the projected halo. In the F1 cockpit the wheel
// carries the drive info. Le Mans keeps the HUD readout when the wheel screen is too small.
// track (ui.setTrack): { points: Float32Array [x, z, ...] closed centreline (world metres, +x east, +z south),
//   sectorMarks: [point index...], name, length (m), corners: [{ name, index }] }
// results (ui.showResults): { place, cars, laps, totalTime (s), bestLap (s), bestLapIsFastest, topSpeed (m/s),
//   classification: [{ place, code, name, team, color, time (s), gap (s or string), bestLap (s), isPlayer }],
//   fastestLap: { code, time } }
import { UI_CSS } from './styles.js';
import { createOnboard } from './onboard.js';
import { AID_KEYS, ASSIST_KEYS, carClassOf, assistsOf, circuitOf, lapsText, conditionsText, kickerText, introSunT, MENU_CARS, SETTINGS_SCHEMA, MINUS, DASH, NOLAP, AERO_NAMES, el, addStat, fmtLap, fmtRun, fmtClock, fmtGap, ordinal, validSetting, loadSettings, saveSettings } from './settings.js';
import { markHtml, DIAL_SVG, placeSun, buildLegend, drawTopo, createMenu } from './menu.js';
import { createMinimap } from './minimap.js';
import { clamp } from '../core/math.js';
import { CIRCUITS } from '../world/circuits/index.js';
import { PROTOTYPE } from '../world/carslot.js';
import { AID_PRESETS, aidsPreset } from '../sim/aids.js';

// a single-player build (tools/build.mjs --single-player) has no Multiplayer
// eslint-disable-next-line no-undef
const SINGLE_PLAYER = typeof __SINGLE_PLAYER !== 'undefined' && __SINGLE_PLAYER === true;

const HUD_HTML = `<div class="hud-pos">
  <div class="tw-top"><div class="tw-band tw-ses"><b class="ses">Race</b>${DIAL_SVG}</div>
  <div class="tw-band"><div class="hud-lap"><span class="ag-cap" data-r="lapLab">Lap</span><b data-r="lap"></b><span data-r="laps"></span></div><span class="rt" data-r="raceTime">0:00</span></div></div>
  <div class="hud-gaps"><div><i>▲</i><span data-r="ga">${DASH}</span></div><div><i>▼</i><span data-r="gb">${DASH}</span></div></div>
  <div class="hud-tower" data-r="tower"></div></div>
  <div class="hud-time"><div class="tm-card">
  <div class="hud-sectors"><div class="sc" data-r="s0"><i></i><span>S1</span></div><div class="sc" data-r="s1"><i></i><span>S2</span></div><div class="sc" data-r="s2"><i></i><span>S3</span></div></div>
  <div class="tm-main"><div class="hud-place"><b class="n" data-r="place">${DASH}</b><span class="of" data-r="cars"></span></div><div class="hud-clock" data-r="clock">0:00.000</div></div>
  <div class="tm-row"><span class="ag-cap">Last</span><b class="nil" data-r="last">${NOLAP}</b></div><div class="tm-row"><span class="ag-cap">Best</span><b class="nil" data-r="best">${NOLAP}</b></div>
  <div class="tm-row tm-delta" data-r="delta"><span class="ag-cap">Delta</span><b data-r="deltaTxt">${DASH}</b></div></div></div>
  <div class="hud-map"><div class="hud-corner" data-r="corner"></div><canvas data-r="map"></canvas></div>
  <div class="hud-car"><div class="car-row"><span class="car-aero" data-r="aero" data-m="high"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2.5 20h13M8.5 20v-5.2M3 15.8l9-2.4"/><path class="fl" d="M13 12.6h8.2"/></svg><b data-r="aeroTxt"></b></span><span class="car-aids"><i data-r="tc">TC</i><i data-r="abs">ABS</i></span></div>
  <canvas data-r="trace" aria-hidden="true"></canvas></div>
  <div class="hud-drive" data-r="drive"><div class="rev" data-r="rev"></div>
  <div class="dr-band"><span class="dbar br"><i data-r="brk"></i></span>
  <span class="hy"><i data-r="hybBar"></i><b data-r="hybTxt">Hybrid 0%</b></span>
  <span class="dbar th"><i data-r="thr"></i></span></div>
  <div class="dr-main">
  <div class="rpm"><b data-r="rpm">0</b><span class="ag-cap">rpm</span></div><div class="gearbox"><b class="gear" data-r="gear">N</b></div>
  <div class="spd"><b data-r="speed">0</b><span class="ag-cap" data-r="unit">km/h</span></div></div></div>
  <div class="hud-green" data-r="green"><b>Green flag</b></div>
  <pre class="hud-net" data-r="net" title="Click to copy" hidden></pre>
  <div class="hud-start" data-r="startLights" role="status" aria-label="Starting lights"><i></i><i></i><i></i><i></i><i></i></div>
  <div class="hud-mid"><div class="hud-msg" data-r="msg"><i data-r="msgIc"></i><span data-r="msgTxt"></span></div><div class="hud-warn" data-r="warn">Wrong way</div>
  <div class="hud-reset" data-r="reset"><kbd>R</kbd>Reset to track</div>
  <div class="hud-form" data-r="form"><div class="t" data-r="formTitle">Rolling start</div><div class="s ag-cap" data-r="formHint">Hold position until the line</div><div class="c" data-r="formC"></div><div class="k" data-r="formSkip" role="button" tabindex="-1">Skip to the start</div></div></div>`;

const TOWER_ROWS = 7;
const KEYNAV = {
  ArrowUp: 'up', KeyW: 'up', ArrowDown: 'down', KeyS: 'down', ArrowLeft: 'left', KeyA: 'left', ArrowRight: 'right', KeyD: 'right',
  Enter: 'accept', NumpadEnter: 'accept', Space: 'accept', Escape: 'back', Backspace: 'back',
};

function driveHudLayout(s) {
  if (s.rearView) return 'normal';
  if (s.view === 'tcam' && s.isF1 && s.haloHud) return 'halo';
  if (s.view === 'cockpit' && s.wheelDisplay && (s.isF1 || s.displayPx >= 70)) return 'wheel';
  return 'normal';
}

function createUI(root, handlers) {
  handlers = handlers || {};
  const call = (name, a, b) => { if (typeof handlers[name] === 'function') handlers[name](a, b); };
  const reduce = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  if (!document.getElementById('ag-ui-css')) {
    const st = document.createElement('style');
    st.id = 'ag-ui-css'; st.textContent = UI_CSS;
    document.head.appendChild(st);
  }
  const settings = loadSettings();
  const ui = { settings, screen: '', online: false, touch: { active: false, steer: 0, throttle: 0, brake: 0, boost: false } };

  // ---------------------------------------------------------------- DOM
  const ag = el('div', 'ag');
  ag.innerHTML = `<section class="ag-sec ag-hud" aria-hidden="true">${HUD_HTML}</section>
    <div class="ag-scrim"></div><canvas class="ag-topo" aria-hidden="true"></canvas>
    <section class="ag-sec ag-boot" role="status"><div class="bt-in">${markHtml(false)}
    <div class="ag-cap bt-sub" data-r="bootSub">Circuit du Val d’Arvenne</div><div class="bt-bar"><i data-r="bootBar"></i></div>
    <div class="bt-row ag-cap"><span data-r="bootLab">Starting</span><span data-r="bootPct">0%</span></div></div></section>
    <section class="ag-sec ag-error" role="alert"><div class="er-in">${markHtml(true)}<h1 data-r="errT"></h1><p data-r="errD"></p></div></section>
    <section class="ag-sec ag-title"><div class="ag-col"><div class="ag-brand">${markHtml(false)}<p class="tl-tag" data-r="tag"></p></div>
    <div class="tl-side"><div class="ag-menu" data-r="titleMenu"></div><p class="ag-hint" data-r="titleHint"></p>
    <p class="ag-hint tl-cred" data-r="credits"></p></div></div></section>
    <section class="ag-sec ag-intro"><div class="in-card"><div class="ag-cap in-kick" data-r="inKick"></div><h1 data-r="inName"></h1>
    <div class="in-facts" data-r="inFacts"></div><div class="in-cond">${DIAL_SVG}<span data-r="inCond"></span></div>
    <div class="in-skip ag-cap" data-r="inSkip" role="button" tabindex="0"><kbd>Enter</kbd><span>Skip</span></div></div><div class="in-map" data-r="inMap"></div></section>
    <section class="ag-sec ag-pause" role="dialog" aria-label="Paused"><div class="ag-col ps-col"><div><div class="ps-head">Paused</div><div class="ag-cap ps-sub" data-r="psSub"></div></div>
    <div class="tl-side"><div class="ag-menu" data-r="pauseMenu"></div><p class="ag-hint" data-r="pauseHint"></p></div></div></section>
    <section class="ag-sec ag-results" role="dialog" aria-label="Race results"><div class="rs-wrap"><div class="rs-side"><div class="rs-top">
    <div class="rs-place"><span class="p">P</span><b class="n" data-r="rsPlace"></b><span class="of" data-r="rsOf"></span></div>
    <div class="rs-head" data-r="rsHead"></div></div><div class="rs-stats" data-r="rsStats"></div>
    <div class="ag-menu" data-r="resultsMenu"></div></div><div class="rs-table"><div class="rs-row hd"><span class="pl">Pos</span><span></span><span>Car</span><span>Driver</span>
    <span class="tm">Team</span><span class="bl">Best lap</span><span class="tt">Time</span></div><div class="rs-scroll" data-r="rsRows"></div></div></div></section>
    <div class="ag-touch"><div class="tc-pad tc-steer" data-r="tSteer"><i data-r="tMark"></i></div><div class="tc-pad tc-brk" data-r="tBrk">BRAKE</div>
    <div class="tc-pad tc-gas" data-r="tGas">GAS</div><div class="tc-pad tc-bst" data-r="tBst">BOOST</div>
    <div class="tc-pad tc-pause" data-r="tPause" aria-label="Pause">II</div></div>`;
  root.appendChild(ag);
  const R = {};
  ag.querySelectorAll('[data-r]').forEach((n) => { R[n.dataset.r] = n; });
  const secs = {};
  for (const k of ['hud', 'boot', 'error', 'title', 'intro', 'pause', 'results']) secs[k] = ag.querySelector('.ag-' + k);
  const topo = ag.querySelector('.ag-topo');
  const sun = secs.hud.querySelector('.sun');
  const introSun = secs.intro.querySelector('.sun');
  const startLampEls = Array.from(R.startLights.children);
  placeSun(introSun, introSunT(settings.timeOfDay));

  // tower rows
  const tower = [];
  for (let i = 0; i < TOWER_ROWS; i++) {
    const row = el('div', 'tw-row'), pl = el('span', 'pl'), cb = el('span', 'cb'), cd = el('span', 'cd'), gp = el('span', 'gp');
    row.append(pl, cb, cd, gp);
    R.tower.append(row);
    tower.push({ row, pl, cb, cd, gp, vOn: null, vPl: '', vCd: '', vGp: '', vC: '', vCls: '' });
  }
  // rev lamps: a row of dots, as along the top of a steering wheel
  const LAMPS = 15, lamps = [];
  for (let i = 0; i < LAMPS; i++) { const d = el('i'); R.rev.append(d); lamps.push(d); }
  const sectorEls = [R.s0, R.s1, R.s2].map((n) => ({ n, txt: n.lastChild, vCls: '', vTxt: '' }));

  const speedScale = () => (settings.units === 'mph' ? 2.236936 : 3.6);
  // the steering wheel's screen (ui/onboard.js)
  const onboard = ui.onboard = createOnboard({ unitK: speedScale, unitName: () => (settings.units === 'mph' ? 'mph' : 'km/h') });
  // ---------------------------------------------------------------- settings
  const restricted = {};
  const preferred = { camera: settings.camera };
  let titleCondEl = null;
  const activeClass = () => ui.assistClass || carClassOf(settings.car);
  const classLabel = (cls) => (cls === 'f1' ? 'Formula 1' : 'Le Mans / RB17');
  const syncActiveAssists = (cls = activeClass()) => Object.assign(settings, settings.assistsByClass[cls]);
  ui.assistClass = null;
  ui.setAssistClass = (cls) => { ui.assistClass = cls || null; syncActiveAssists(); };
  const optionsFor = (key) => restricted[key] || SETTINGS_SCHEMA[key].options;
  const stepOptionsFor = (key) => {
    const opts = optionsFor(key);
    return key === 'aids' ? opts.filter((o) => o[0] !== 'custom') : opts;
  };
  const activeMenu = () => (ui.screen === 'title' ? titleMenu : ui.screen === 'pause' ? pauseMenu : null);
  function applySetting(key) {
    if (key === 'units') { S.unitK = speedScale(); R.unit.textContent = settings.units === 'mph' ? 'mph' : 'km/h'; S.speed = -1; }
    else if (key === 'circuit') showCredits();
    else if ((key === 'weather' || key === 'timeOfDay') && titleCondEl && ui.screen === 'title') titleCondEl.textContent = conditionsText(settings.timeOfDay, settings.weather);
  }
  function setSetting(key, value, persist = true) {
    if (!SETTINGS_SCHEMA[key]) return;
    value = validSetting(key, value);
    if (restricted[key] && !restricted[key].some((o) => o[0] === value)) value = restricted[key][0][0];
    if (settings[key] === value) return;
    settings[key] = value;
    if (persist && key in preferred) preferred[key] = value;
    if (key === 'car') {
      syncActiveAssists(carClassOf(value));
    } else {
      // the aids preset sets the four levels; changing one of them makes the preset follow (or 'custom')
      if (key === 'aids' && AID_PRESETS[value]) Object.assign(settings, AID_PRESETS[value]);
      else if (AID_KEYS.includes(key)) settings.aids = aidsPreset(settings);
      if (ASSIST_KEYS.includes(key)) settings.assistsByClass[activeClass()] = Object.fromEntries(ASSIST_KEYS.map((k) => [k, settings[k]]));
    }
    if (persist) {
      const toSave = Object.assign({}, settings, { assistsByClass: { f1: { ...settings.assistsByClass.f1 }, lmh: { ...settings.assistsByClass.lmh } } });
      for (const pk in preferred) toSave[pk] = preferred[pk];
      saveSettings(toSave);
    }
    applySetting(key);
    call('onSetting', key, value);
  }
  ui.setSetting = (key, value, persist = true) => {
    setSetting(key, value, persist);
    const m = activeMenu();
    if (m && m.pages) m.show(m.page, m.index);
  };
  // Leave out the choices of a setting that cannot work here (the camera views the car model has no eye point for).
  ui.restrictSetting = (key, allowed) => {
    const sc = SETTINGS_SCHEMA[key];
    if (!sc || !sc.options) return;
    const opts = allowed.map((v) => sc.options.find((o) => o[0] === v)).filter(Boolean);
    restricted[key] = opts.length ? opts : sc.options;
    const pref = key in preferred ? preferred[key] : settings[key];
    const target = restricted[key].some((o) => o[0] === pref) ? pref : restricted[key][0][0];
    if (settings[key] !== target) setSetting(key, target, false);
  };
  const api = {
    get: (k) => settings[k],
    options: optionsFor,
    stepOptions: stepOptionsFor,
    set: (k, v) => {
      setSetting(k, v);
      const m = activeMenu();
      if (AID_KEYS.includes(k) && m && m.pages && m.page === 'aids') m.show(m.page, m.index);
      if (k === 'car' && m && m.pages && (m.page === 'single' || m.page === 'online')) m.show(m.page, m.index);
      if (k === 'field' && m && m.pages && m.page === 'grid') m.show(m.page, m.index);      // (the Start row follows the kind of field)
    },
  };

  // ---------------------------------------------------------------- menus
  const titleMenu = createMenu(R.titleMenu, R.titleHint, api);
  const pauseMenu = createMenu(R.pauseMenu, R.pauseHint, api);
  const resultsMenu = createMenu(R.resultsMenu, null, api);
  const back = { back: true, hint: '' };
  const credits = () => {
    const list = el('div', 'ag-model-credits');
    const extraCredits = [
      { name: 'MakeHuman Base Mesh, Rig & Morph Targets', author: 'MakeHuman Team', licence: 'CC0 1.0', source: 'https://github.com/makehumancommunity/makehuman' },
      { name: 'F1 Helmet Austrian GP 2018 (modified)', author: 'VTX (@VTX_car)', licence: 'CC BY-NC-SA 4.0', source: 'https://sketchfab.com/3d-models/f1-helmet-austrian-gp-2018-4c655f55a60a4600a21a90f47edae638' },
    ];
    for (const item of [...MENU_CARS, ...extraCredits]) {
      if (!item.author && !item.licence && !item.source) continue;
      const entry = el('div', 'credit-model'), label = el(item.source ? 'a' : 'strong', '', item.name);
      if (item.source) { label.href = item.source; label.target = '_blank'; label.rel = 'noopener noreferrer'; }
      entry.append(label, el('span', '', [item.author, item.licence].filter(Boolean).join(' · ')));
      list.append(entry);
    }
    if (!list.children.length) list.append(el('p', '', 'Alpenglow Prototype'));
    return list;
  };
  const pct = (k) => Math.round(settings[k] * 100) + '%';
  const subPages = {
    settings: { title: 'Settings', items: [
      { label: 'Driving aids', page: 'aids', detail: () => classLabel(activeClass()) + ' · ' + optionText('aids') + ' aids · ' + optionText('autoGears') + ' gears', hint: 'ABS, traction and stability control, steering help, gearbox and energy deploy.' },
      { label: 'Camera & HUD', page: 'view', detail: () => optionText('camera') + ' camera · ' + optionText('units'), hint: 'Camera view, halo, track map and speed units.' },
      { label: 'Graphics', page: 'graphics', detail: () => optionText('quality') + ' quality · ' + optionText('renderScale') + ' resolution', hint: 'Quality, resolution scale, motion blur and HDR.' },
      { label: 'Sound', page: 'sound', detail: () => 'Master ' + pct('volMaster'), hint: 'Master, engine and effects volume.' },
      { label: 'Controls', page: 'controls', hint: 'Keyboard and gamepad layout.' },
      { label: 'Credits', page: 'credits', hint: 'Car model authors and licences.' },
      back,
    ] },
    aids: { title: () => 'Driving aids · ' + classLabel(activeClass()), items: [{ key: 'aids' }, { key: 'abs' }, { key: 'tc' }, { key: 'sc' }, { key: 'steerHelp' }, { key: 'autoGears' }, { key: 'autoBoost' }, back] },
    view: { title: 'Camera & HUD', items: [{ key: 'camera' }, { key: 'haloInCockpit' }, { key: 'hudMap' }, { key: 'units' }, back] },
    graphics: { title: 'Graphics', items: [{ key: 'quality' }, { key: 'renderScale' }, { key: 'motionBlur' }, { key: 'hdr' }, back] },
    sound: { title: 'Sound', items: [{ key: 'volMaster' }, { key: 'volEngine' }, { key: 'volEffects' }, back] },
    controls: { title: 'Controls', items: [{ node: buildLegend }, back] },
    credits: { title: 'Credits', items: [{ node: credits }, back] },
  };
  // the cars in a single-player race: you, and AI rivals up to the grid size
  const soloCars = () => Math.max(1, settings.gridSize);
  function start() {
    const n = soloCars(), grid = Math.min(settings.grid, n);
    call('onStart', {
      car: settings.car, difficulty: settings.difficulty, grid, playerSlot: grid - 1, cars: n, weather: settings.weather, timeOfDay: settings.timeOfDay,
      field: settings.field, startF1: settings.startF1, startLM: settings.startLM,
      assists: assistsOf(settings, carClassOf(settings.car)),
      settings: Object.assign({}, settings),
    });
  }
  const NAVHINT = '↑↓ select · ←→ change · Enter confirm';
  // ---- Multiplayer: the connection, then the lobby (the server's players and the host's settings)
  const NAME_KEY = 'alpenglow.name', SERVER_KEY = 'alpenglow.server';
  const stored = (k) => { try { return localStorage.getItem(k) || ''; } catch { return ''; } };
  const store = (k, v) => { try { localStorage.setItem(k, v); } catch { /* storage unavailable */ } };
  let lobbyView = { connected: false, status: '' };
  const textField = (label, key, placeholder) => () => {
    const row = el('label', 'ag-row ag-field'), input = el('input');
    input.value = stored(key); input.placeholder = placeholder; input.maxLength = 64; input.spellcheck = false;
    input.addEventListener('input', () => store(key, input.value.trim()));
    row.append(el('span', 'lab', label), input);
    return row;
  };
  const optionText = (k) => (SETTINGS_SCHEMA[k].options.find((o) => o[0] === settings[k]) || [0, String(settings[k])])[1];
  const carOf = () => MENU_CARS.find((c) => c.id === settings.car);
  const lobbyHasF1 = () => !!(lobbyView.connected && lobbyView.lobby?.players?.some((p) => p.car && MENU_CARS.find((c) => c.id === p.car)?.class === 'f1'));
  const startKey = () => (carOf()?.class === 'f1' || settings.field === 'mixed' || lobbyHasF1() ? 'startF1' : 'startLM');
  const classText = () => {
    const c = carOf();
    if (!c) return '';
    if (c.id === PROTOTYPE.id) return 'Prototype';
    return { f1: 'Formula 1', track: 'Track hypercar' }[c.class] ?? 'Le Mans Hypercar';
  };
  // a room setting: in a lobby only the host changes it, everyone else sees it
  const canSet = () => !lobbyView.connected || (lobbyView.isHost && lobbyView.lobby?.state === 'lobby');
  const roomRow = (k, extra) => (canSet() ? Object.assign({ key: k }, extra) : { label: SETTINGS_SCHEMA[k].label, detail: () => optionText(k), hint: 'The host chooses.' });
  const gridText = () => (settings.gridSize === 0 ? 'Drivers only' : settings.gridSize + ' cars') + ' · ' + optionText('grid');
  const raceRows = () => [
    // (a list to pick from, not a stepper: every circuit change loads a new world)
    canSet() ? { label: 'Circuit', page: 'circuits', detail: () => circuitOf(settings.circuit).shortName + ' · ' + lapsText(circuitOf(settings.circuit).laps),
      hint: () => circuitOf(settings.circuit).blurb || '' } : roomRow('circuit'),
    { key: 'car', hint: () => classText() + '. ' + SETTINGS_SCHEMA.car.hint },
    { label: 'Conditions', page: 'conditions', detail: () => optionText('timeOfDay') + ' · ' + optionText('weather'), hint: 'Weather and time of day.' },
    { label: 'Grid', page: 'grid', detail: gridText, hint: 'Grid size, your starting place, the rivals and the start.' },
  ];
  // ---- a race server on this computer: looked for (GET /status) while the Multiplayer pages are open, so the page can
  // say whether one runs and Connect can find it with the Server field left empty
  const PORT = 8642, served = location.protocol.startsWith('http');
  let localServer = null, probing = 0;
  const probeUrl = () => (served ? location.origin : `http://127.0.0.1:${PORT}`) + '/status';
  async function probe() {
    let found = null;
    try {
      const r = await fetch(probeUrl(), { cache: 'no-store', signal: AbortSignal.timeout(1500) });
      const s = r.ok && await r.json();
      if (s && s.app === 'alpenglow') found = s;
    } catch { /* nothing there */ }
    const changed = JSON.stringify(found) !== JSON.stringify(localServer);
    localServer = found;
    if (changed && ui.screen === 'title' && !lobbyView.connected && (titleMenu.page === 'online' || titleMenu.page === 'host')) titleMenu.show(titleMenu.page, titleMenu.index);
  }
  function watchLocal(on) {
    if (on === !!probing) return;
    clearInterval(probing); probing = 0;
    if (on) { probe(); probing = setInterval(() => (ui.screen === 'title' ? probe() : watchLocal(false)), 2000); }
  }
  titleMenu.onShow = (page) => watchLocal(!lobbyView.connected && (page === 'online' || page === 'host'));
  // eslint-disable-next-line no-undef
  const BUILD = typeof __BUILD === 'string' ? __BUILD : '';
  const otherVersion = (s) => !!(s && BUILD && s.build && s.build !== BUILD);
  const localText = () => (!localServer ? 'No race server running on this computer.'
    : otherVersion(localServer) ? `The race server on this computer (${localServer.name}) runs a different version of the game: start it from this copy of the file`
      : `Race server running on this computer (${localServer.name})` + (localServer.players ? ` · ${localServer.players} in the lobby` : ''));
  // the command that starts the server carried in this file (tools/build.mjs): node reads the file and runs it
  const filePath = () => {
    const p = decodeURIComponent(location.pathname);
    return /^\/[A-Za-z]:\//.test(p) ? p.slice(1).replace(/\//g, '\\') : p;
  };
  const hostCommand = () => `node -e "const f=process.argv[1],h=require('fs').readFileSync(f,'utf8'),m='<script type=text/plain id=alpenglow-server>',a=h.lastIndexOf(m)+m.length;new Function('require','gameFile',h.slice(a,h.indexOf('<\/script>',a)))(require,f)" '${filePath()}'`;   // (<\/: this is inside the game's own script)
  const isWindows = /Windows/.test(navigator.userAgent);
  function hostNode() {
    const box = el('div', 'ag-lobby');
    if (localServer) box.append(el('p', 'st' + (otherVersion(localServer) ? '' : ' ok'), localText()));
    const steps = el('ol');
    const step = (...parts) => { const li = el('li'); li.append(...parts); steps.append(li); return li; };
    step(el('b', '', 'Install Node.js'), ' once, from nodejs.org (the LTS download). Many computers already have it.');
    const run = step(el('b', '', isWindows ? 'Open PowerShell' : 'Open Terminal'), isWindows ? ' (Start menu, type PowerShell) and run:' : ' (Spotlight, type Terminal) and run:');
    run.append(el('code', 'cmd', hostCommand()));
    step(el('b', '', 'Keep that window open'), ': it is the server. Closing it stops the race.');
    step(el('b', '', 'Back here, Connect'), ': this page finds the server on this computer by itself.');
    step(el('b', '', 'Other players'), ' on your network open their copy of this file, Multiplayer, and enter the address the server window shows (your computer’s address, port ' + PORT + ').');
    box.append(steps);
    return box;
  }
  function copyCommand() {
    const text = hostCommand();
    (navigator.clipboard?.writeText(text) ?? Promise.reject()).then(() => ui.message('Command copied', 'info', 2), () => ui.message('Select the command and copy it', 'warn', 3));
  }
  function lobbyNode() {
    const v = lobbyView, l = v.lobby, box = el('div', 'ag-lobby');
    if (!v.connected) box.append(el('p', 'st' + (localServer && !otherVersion(localServer) ? ' ok' : ''), localText()));
    if (v.connected && l?.server) box.append(el('p', 'st', 'Hosted by ' + l.server + (l.host ? '' : ' · anyone here can set up and start the race')));
    if (v.connected && l?.join?.length) box.append(el('p', 'st', 'Others on your network join with ' + l.join.join(' or ')));
    if (v.status) box.append(el('p', 'st', v.status));
    for (const p of (v.connected && l?.players) || []) {
      const tags = [p.id === l.host ? 'Host' : '', p.racing && l.state !== 'lobby' ? 'Racing' : ''].filter(Boolean).join(' · ');
      const row = el('div', 'pl' + (p.id === v.me ? ' me' : ''));
      row.append(el('span', '', p.name), el('span', 'ag-cap', tags));
      box.append(row);
    }
    if (v.connected && l && l.state !== 'lobby') box.append(el('p', 'st', 'A race is under way: you join the next one.'));
    return box;
  }
  const onlinePage = {
    get title() { return lobbyView.connected ? 'Lobby' : 'Multiplayer'; },
    get items() {
      const v = lobbyView;
      if (!v.connected) return [{ node: lobbyNode }, { node: textField('Name', NAME_KEY, 'Driver') },
        { node: textField('Server', SERVER_KEY, served ? 'This page’s server' : localServer ? 'This computer' : 'address:port') },
        { label: 'Connect', primary: true, run: connect,
          hint: 'Join a race server. Leave Server empty to join the one on this computer.' },
        ...(served ? [] : [{ label: 'Host a race', page: 'host', hint: 'Run a race server on this computer for players on your network.' }]),
        back];
      const host = v.isHost && v.lobby?.state === 'lobby';
      return [{ node: lobbyNode },
        ...(host ? [{ label: 'Start race', primary: true, run: () => call('onLobbyStart'), hint: 'Everyone in the lobby races; rivals fill the rest of the grid.' }] : []),
        ...raceRows(),
        { label: 'Leave', run: () => call('onLeave'), hint: 'Disconnect from the race server.' }];
    },
  };
  function connect() {
    const address = stored(SERVER_KEY) || (served ? '' : localServer ? `127.0.0.1:${localServer.port}` : '');
    if (!address && !served) { ui.message('No race server on this computer: enter an address, or host a race', 'warn', 4); return; }
    call('onConnect', { address, name: stored(NAME_KEY) || 'Driver' });
  }
  const hostPage = { title: 'Host a race', get items() { return [
    { node: hostNode },
    { label: 'Copy command', primary: true, run: copyCommand, hint: 'Copies the command in step 2.' },
    ...(localServer ? [{ label: 'Connect', run: () => { titleMenu.back(); connect(); }, hint: 'Join the server on this computer.' }] : []),
    back,
  ]; } };
  ui.showLobby = (view) => {
    lobbyView = view;
    if (ui.screen !== 'title') return;
    if (['online', 'conditions', 'grid', 'start'].includes(titleMenu.page)) titleMenu.show(titleMenu.page, Math.min(titleMenu.index, Math.max(0, titleMenu.rows.length - 1)));
  };
  const rivalsText = () => { const r = soloCars() - 1; return r === 0 ? 'Alone on track.' : r === 1 ? 'One rival.' : `${r} rivals.`; };
  const titlePages = Object.assign({
    // the title menu: three ways in; the rest is one level down
    main: { items: [
      { label: 'Singleplayer', primary: true, page: 'single', hint: () => circuitOf(settings.circuit).name + ': ' + lapsText(circuitOf(settings.circuit).laps).toLowerCase() + '. ' + rivalsText() + ' ' + NAVHINT },
      ...(SINGLE_PLAYER ? [] : [{ label: 'Multiplayer', page: 'online', hint: 'Race friends on your network or your own server.' }]),
      { label: 'Settings', page: 'settings', hint: 'Driving aids, camera & HUD, graphics, sound, controls and credits.' },
    ] },
    single: { title: 'Singleplayer', get items() { return [
      { label: 'Start race', primary: true, run: start, hint: () => lapsText(circuitOf(settings.circuit).laps) + (settings.timeOfDay === 'dusk' ? ' into the dusk' : settings.timeOfDay === 'golden' ? ' at golden hour' : ' in the afternoon') + '. ' + rivalsText() + ' ' + NAVHINT },
      ...raceRows(),
      back,
    ]; } },
    circuits: { title: 'Circuit', start: () => Math.max(0, CIRCUITS.findIndex((c) => c.id === settings.circuit)), get items() { return [
      ...CIRCUITS.map((c) => ({ label: c.name, detail: () => (c.id === settings.circuit ? 'Selected' : ''), hint: c.blurb || '', run: () => {
        if (c.id !== settings.circuit) setSetting('circuit', c.id);
        titleMenu.back();
      } })),
      back,
    ]; } },
    conditions: { title: 'Conditions', get items() { return [roomRow('weather'), roomRow('timeOfDay'), back]; } },
    grid: { title: 'Grid', get items() {
      const sk = startKey();
      const startRow = canSet()
        ? { label: 'Start', page: 'start', detail: () => optionText(sk), hint: 'How the race starts (Le Mans start is available for Le Mans Hypercar fields).' }
        : roomRow(sk);
      return [roomRow('gridSize'), roomRow('grid'), roomRow('difficulty'), roomRow('field'), startRow, ...(lobbyView.connected ? [roomRow('contact')] : []), back];
    } },
    start: { title: 'Start', get items() {
      const sk = startKey(), allowLM = sk === 'startLM';
      const choices = [
        ['rolling', 'Rolling start', 'A run-up to the line at pace.'],
        ['standing', 'Standing start', 'The race begins from a standstill on the grid.'],
        ['formation', 'Formation lap', 'Follow the field around a full lap behind the pace first.'],
        ['lemans', 'Le Mans start', allowLM
          ? 'Cars stand in echelon along the pit wall; drivers sprint across the tarmac, climb in and drive away.'
          : 'Available for Le Mans Hypercar fields only (disabled for Formula 1 and mixed fields).'],
      ];
      return [
        ...choices.map(([id, label, hint]) => {
          const disabled = id === 'lemans' && !allowLM;
          return {
            label, disabled, hint,
            detail: () => (disabled ? 'LMH only' : settings[sk] === id ? 'Selected' : ''),
            run: () => { if (disabled) return; setSetting(sk, id); titleMenu.back(); },
          };
        }),
        back,
      ];
    } },
    online: onlinePage,
    host: hostPage,
  }, subPages);
  function resume() { ui.showHud(); call('onResume'); }
  function pause() { if (ui.screen !== 'hud') return; ui.showPause(); call('onPause'); }
  const pausePages = Object.assign({
    // (a network race runs on behind the menu, and cannot be restarted from here)
    main: { onBack: resume, get items() { return [
      { label: 'Resume', primary: true, run: resume, hint: ui.online ? 'The race goes on: the AI drives your car while this menu is open.' : '' },
      ...(ui.online ? [] : [{ label: 'Restart race', run: () => call('onRestart'), hint: 'Return to the start.' }]),
      { label: 'Settings', page: 'settings', hint: 'Driving aids, camera & HUD, graphics, sound and controls. Changes apply immediately.' },
      { label: ui.online ? 'Leave race' : 'Quit to title', run: () => call('onQuit'), hint: ui.online ? 'Disconnect: the server’s AI drives your car home.' : '' },
    ]; } },
  }, subPages);
  const resultsPages = { main: { get items() {
    return ui.online ? [{ label: 'Back to lobby', primary: true, run: () => call('onQuit') }] : [
      { label: 'Race again', primary: true, run: () => call('onRestart') },
      { label: 'Back to title', run: () => call('onQuit') },
    ];
  } } };

  // ---------------------------------------------------------------- HUD state
  const S = {
    unitK: 3.6, speed: -1, rpm: -1, gear: null, lit: -1, shift: false, thr: -1, brk: -1,
    phase: '', lap: -1, place: 0, freezeUntil: 0, clock: '', delta: '', deltaCls: '',
    t30: 0, t20: 0, t10: 0, t4: 0, t1: 0, hyb: -1, hybTxt: '', hybCls: '', aero: '', aeroM: '', aeroReady: false, driveLayout: '',
    tc: null, abs: null, warn: false, reset: false, stuck: 0, lastNow: 0,
    cars: '', lapTxt: '', lapsTxt: '', lapLab: '', ga: '', gb: '', last: NOLAP, best: NOLAP, raceTime: '', corner: '', form: '', formBig: null,
    msgAnim: null, msgTimer: 0, greenAnim: null, startLights: -1, startOn: false, lastSnap: null,
  };
  const minimap = createMinimap(R.map);
  const drawAnyMap = (s, now) => minimap.draw(settings.hudMap, s, now);
  const setText = (node, key, str) => { if (S[key] !== str) { S[key] = str; node.textContent = str; } };

  function resetHud() {
    S.phase = ''; S.lap = -1; S.place = 0; S.twInit = false; S.twMe = 0; S.twPl = {}; S.twMk = {}; S.freezeUntil = 0; S.stuck = 0; S.t20 = S.t10 = S.t4 = S.t1 = 0;
    S.gear = null; S.lit = -1; S.startLights = -1; S.startOn = false; minimap.reset();
    R.clock.classList.remove('pb');
    R.warn.classList.remove('on'); R.reset.classList.remove('on'); R.form.classList.remove('on');
    R.startLights.classList.remove('on'); R.aero.style.color = '';
    for (const el0 of startLampEls) el0.classList.remove('lit');
    S.warn = false; S.reset = false; S.aeroReady = false;
    trThr.fill(0); trBrk.fill(0);
    if (S.msgAnim) { S.msgAnim.cancel(); S.msgAnim = null; }
    if (S.greenAnim) { S.greenAnim.cancel(); S.greenAnim = null; }
    clearTimeout(S.msgTimer); R.msg.style.opacity = '';
  }

  // ---------------------------------------------------------------- pedal trace
  // Throttle (line) and brake (filled) over the last five seconds, newest at the right.
  const TRACE_N = 150, trThr = new Float32Array(TRACE_N), trBrk = new Float32Array(TRACE_N);
  const trace = { head: 0, ctx: null, w: 0, h: 0, cw: 0, ch: 0, ro: null };
  function drawTrace() {
    if (!trace.ro) {
      trace.cw = R.trace.clientWidth; trace.ch = R.trace.clientHeight;
      if (typeof ResizeObserver === 'function') (trace.ro = new ResizeObserver(() => { trace.cw = R.trace.clientWidth; trace.ch = R.trace.clientHeight; })).observe(R.trace);
    }
    const cw = trace.cw, ch = trace.ch;
    if (!cw || !ch) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 3), w = Math.round(cw * dpr), h = Math.round(ch * dpr);
    if (w !== trace.w || h !== trace.h) { trace.w = R.trace.width = w; trace.h = R.trace.height = h; trace.ctx = R.trace.getContext('2d'); }
    const c = trace.ctx, N = TRACE_N, head = trace.head, line = Math.max(1, Math.round(dpr));
    const top = 5 * dpr, bot = h - 5 * dpr, y = (v) => bot - v * (bot - top), x = (k) => (k / (N - 1)) * w;
    c.clearRect(0, 0, w, h);
    c.fillStyle = 'rgba(243,239,232,.07)';
    for (let g = 0; g <= 2; g++) c.fillRect(0, Math.round(y(g / 2)) - (g === 0 ? 0 : line), w, line);     // 0, 50, 100 %
    const lane = (buf, rgb) => {
      c.beginPath(); c.moveTo(0, bot);
      for (let k = 0; k < N; k++) c.lineTo(x(k), y(buf[(head + k) % N]));
      c.lineTo(w, bot); c.closePath();
      const g = c.createLinearGradient(0, top, 0, bot);
      g.addColorStop(0, 'rgba(' + rgb + ',.1)'); g.addColorStop(1, 'rgba(' + rgb + ',0)');
      c.fillStyle = g; c.fill();
      c.beginPath();
      let pen = false;
      for (let k = 0; k < N; k++) {
        const v = buf[(head + k) % N], on = v > 0.004 || (k + 1 < N && buf[(head + k + 1) % N] > 0.004) || (k > 0 && buf[(head + k - 1) % N] > 0.004);
        if (!on) { pen = false; continue; }
        if (pen) c.lineTo(x(k), y(v)); else { c.moveTo(x(k), y(v)); pen = true; }
      }
      c.lineJoin = c.lineCap = 'round'; c.lineWidth = 1.6 * dpr; c.strokeStyle = 'rgb(' + rgb + ')'; c.stroke();
    };
    lane(trBrk, '255,110,100');
    lane(trThr, '98,230,160');
  }

  // ---------------------------------------------------------------- minimap
  ui.setTrack = (track) => {
    minimap.setTrack(track);
    R.inMap.innerHTML = minimap.trackSvg();
  };

  // ---------------------------------------------------------------- banners
  const MSG_ICONS = {
    up: '<path d="M5 12l7-7 7 7M5 19.5l7-7 7 7"/>',
    time: '<circle cx="12" cy="14" r="7.2"/><path d="M12 14v-4M9.6 3h4.8M12 3v3.8"/>',
    warn: '<path d="M12 4l9 15.5H3zM12 10v4.5M12 17.3v.1"/>',
    flag: '<path d="M5.5 21V4M5.5 4.6c4.6-2.2 8 2.2 13 0v8.6c-5 2.2-8.4-2.2-13 0"/>',
  };
  const MSG_KIND_ICON = { good: 'up', best: 'time', warn: 'warn' };
  ui.message = (text, kind, seconds, icon) => {
    R.msg.dataset.kind = kind || 'info';
    R.msgTxt.textContent = text;
    const ic = MSG_ICONS[icon === undefined ? MSG_KIND_ICON[kind] : icon] || '';
    if (ic !== S.msgIc) { S.msgIc = ic; R.msgIc.innerHTML = ic ? '<svg viewBox="0 0 24 24" aria-hidden="true">' + ic + '</svg>' : ''; }
    const dur = Math.max(0.8, seconds || 3) * 1000;
    if (S.msgAnim) S.msgAnim.cancel();
    clearTimeout(S.msgTimer);
    if (reduce || !R.msg.animate) {
      R.msg.style.opacity = '1';
      S.msgTimer = setTimeout(() => { R.msg.style.opacity = ''; }, dur);
      return;
    }
    const a = Math.min(0.2, 260 / dur), b = 1 - Math.min(0.25, 380 / dur);
    S.msgAnim = R.msg.animate([
      { opacity: 0, transform: 'translateY(-40%) scaleX(.9)' }, { opacity: 1, transform: 'none', offset: a },
      { opacity: 1, transform: 'none', offset: b }, { opacity: 0, transform: 'translateY(25%)' },
    ], { duration: dur, easing: 'ease-out' });
  };
  function greenFlash() {
    if (reduce || !R.green.animate) { ui.message('Green flag', 'good', 2.5, 'flag'); return; }
    if (S.greenAnim) S.greenAnim.cancel();
    S.greenAnim = R.green.animate([
      { opacity: 0, transform: 'scaleX(.6)' }, { opacity: 1, transform: 'scaleX(1)', offset: 0.12 },
      { opacity: 1, transform: 'scaleX(1)', offset: 0.68 }, { opacity: 0, transform: 'scaleX(1.08)' },
    ], { duration: 2100, easing: 'ease-out' });
  }

  // ---------------------------------------------------------------- per-frame update
  function updateTower(s) {
    const st = s.standings;
    if (!st || !st.length) return;
    const n = st.length;
    let me = -1;
    for (let i = 0; i < n; i++) if (st[i].isPlayer) { me = i; break; }
    const rest = TOWER_ROWS - 1, start = clamp(me - 3, 1, Math.max(1, n - rest));
    const meGap = me >= 0 ? st[me].gap : null, racing = s.phase === 'racing' || s.phase === 'finished';
    // a place gained or lost marks the driver for a few seconds (an arrow in the row, the number in its colour)
    const tNow = S.t4, places = S.twPl || (S.twPl = {}), marks = S.twMk || (S.twMk = {});
    for (let i = 0; i < n; i++) {
      const e = st[i], pl = e.place || i + 1, old = places[e.code];
      if (racing && S.twInit && old && old !== pl) marks[e.code] = { cls: pl < old ? ' gain' : ' loss', until: tNow + 1800 };
      places[e.code] = pl;
    }
    // where each driver's row was, so the rows can slide to their new slot when the order changes
    let was = null, meRow = null;
    if (racing && S.twInit && !reduce && tower[0].row.animate) { was = {}; for (let k = 0; k < TOWER_ROWS; k++) if (tower[k].vOn) was[tower[k].vCd] = k; }
    for (let k = 0; k < TOWER_ROWS; k++) {
      const row = tower[k], idx = k === 0 ? 0 : start + k - 1, e = idx < n ? st[idx] : null;
      const on = !!e;
      if (row.vOn !== on) { row.vOn = on; row.row.style.visibility = on ? '' : 'hidden'; }
      if (e && e.isPlayer) meRow = row;
      const mk = e ? marks[e.code] : null;
      const cls = !e ? 'tw-row' : 'tw-row' + (e.isPlayer ? ' me' : '') + (k === 0 && start > 1 ? ' sep' : '') + (mk && tNow < mk.until ? mk.cls : '');
      if (row.vCls !== cls) { row.vCls = cls; row.row.className = cls; }
      if (!e) continue;
      const pl = String(e.place || idx + 1);
      if (row.vPl !== pl) { row.vPl = pl; row.pl.textContent = pl; }
      if (row.vCd !== e.code) { row.vCd = e.code; row.cd.textContent = e.code; }
      if (row.vC !== e.color) { row.vC = e.color; row.cb.style.setProperty('--c', e.color || '#8a8f9c'); }
      let gp = '';
      if (racing && !e.isPlayer) {
        if (typeof e.gap === 'number' && typeof meGap === 'number') gp = fmtGap(e.gap - meGap, 3);
        else if (typeof e.gap === 'number') gp = idx === 0 ? 'LEAD' : fmtGap(e.gap, 3);
        else if (typeof e.gap === 'string') gp = fmtGap(e.gap, 3);
      }
      if (row.vGp !== gp) { row.vGp = gp; row.gp.textContent = gp; }
    }
    const mp = me >= 0 ? st[me].place || me + 1 : 0;
    if (was) {
      let rh = 0;
      for (let k = 0; k < TOWER_ROWS; k++) {
        const row = tower[k], j = row.vOn ? was[row.vCd] : k;
        if (j === k) continue;
        if (j === undefined) { row.row.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 320, easing: 'ease-out' }); continue; }
        if (!rh) rh = row.row.offsetHeight;
        row.row.animate([{ transform: 'translateY(' + (j - k) * rh + 'px)' }, { transform: 'none' }], { duration: 440, easing: 'cubic-bezier(.2,.8,.2,1)' });
      }
      // the player's row often keeps its slot while the others move round it: it flashes as its place changes
      if (meRow && S.twMe && mp && mp !== S.twMe) meRow.row.animate([{ filter: 'brightness(' + (mp < S.twMe ? 1.55 : 0.7) + ')' }, { filter: 'none' }], { duration: 800, easing: 'ease-out' });
    }
    S.twMe = mp;
    if (racing) S.twInit = true;
  }

  function updateFast(s, now) {
    // rev lamps: they come on one by one from 60% of the shift point up to it
    const rmax = s.rpmMax || 15000, rshift = s.rpmShift || rmax * 0.97, from = rshift * 0.6;
    const lit = s.rpm > from ? Math.min(LAMPS, Math.floor((s.rpm - from) / (rshift - from) * LAMPS + 0.5)) : 0;
    if (lit !== S.lit) { S.lit = lit; for (let i = 0; i < LAMPS; i++) lamps[i].classList.toggle('on', i < lit); }
    const sh = s.rpm >= rshift && s.gear > 0 && s.gear < (s.topGear || 7);
    if (sh !== S.shift) { S.shift = sh; R.drive.classList.toggle('shift', sh); }
    const v = Math.round(s.speed * S.unitK);
    if (v !== S.speed) { S.speed = v; R.speed.textContent = v; }
    if (s.gear !== S.gear) {
      if (S.gear != null && !reduce) { const cl = R.gear.classList; cl.remove('pop'); void R.gear.offsetWidth; cl.add('pop'); }
      S.gear = s.gear; R.gear.textContent = s.gear < 0 ? 'R' : s.gear === 0 ? 'N' : s.gear;
    }
    if (S.mapSlow === false) drawAnyMap(s, now);
    const th = Math.round(clamp(s.throttle, 0, 1) * 40), bk = Math.round(clamp(s.brake, 0, 1) * 40);
    if (th !== S.thr) { S.thr = th; R.thr.style.transform = 'scaleX(' + th / 40 + ')'; }
    if (bk !== S.brk) { S.brk = bk; R.brk.style.transform = 'scaleX(' + bk / 40 + ')'; }
    if (now >= S.freezeUntil) {
      if (S.freezeUntil) { S.freezeUntil = 0; R.clock.classList.remove('pb'); }
      setText(R.clock, 'clock', s.phase === 'racing' ? fmtRun(s.lapTime) : s.phase === 'finished' ? fmtLap(s.lastLap) : '0:00.000');
    }

    if (s.phase !== S.phase) {
      const prev = S.phase;
      if (s.phase === 'formation' && prev) resetHud();
      S.phase = s.phase;
      R.form.classList.toggle('on', s.phase === 'formation');
      if ((prev === 'formation' || prev === 'grid') && s.phase === 'racing') greenFlash();
      if (prev === 'racing' && s.phase === 'finished') ui.message('Chequered flag', 'flag', 6);
      S.t4 = S.t10 = 0;
    }
    const gridOn = s.phase === 'grid';
    if (gridOn !== S.startOn) { S.startOn = gridOn; R.startLights.classList.toggle('on', gridOn); }
    const sl = gridOn ? (s.startLights | 0) : 0;
    if (sl !== S.startLights) {
      S.startLights = sl;
      for (let i = 0; i < startLampEls.length; i++) startLampEls[i].classList.toggle('lit', i < sl);
    }
    if (s.lap !== S.lap) {
      if (S.lap >= 1 && s.lap > S.lap && s.lastLap > 0) {
        S.freezeUntil = now + 2800;
        const pb = !(s.bestLap > 0) || s.lastLap <= s.bestLap + 1e-4;
        R.clock.classList.toggle('pb', pb);
        setText(R.clock, 'clock', fmtLap(s.lastLap));
        if (s.lap === s.laps && s.laps > 1 && s.phase === 'racing') ui.message('Final lap', 'flag', 3.5);
      }
      S.lap = s.lap; S.t4 = 0;
    }
    if (s.place !== S.place) {
      if (S.place && s.phase !== 'formation' && !reduce) {
        const cl = R.place.classList;
        cl.remove('up', 'dn'); void R.place.offsetWidth; cl.add(s.place < S.place ? 'up' : 'dn');
      }
      S.place = s.place; R.place.textContent = s.place || DASH; S.t4 = 0;
    }
  }

  function updateThrottled(s, now) {
    // ---- 30 Hz: pedal trace
    if (now - S.t30 >= 33) {
      S.t30 = now;
      trThr[trace.head] = clamp(s.throttle, 0, 1); trBrk[trace.head] = clamp(s.brake, 0, 1); trace.head = (trace.head + 1) % TRACE_N;
      drawTrace();
    }
    // ---- 20 Hz: minimap, hybrid charge
    if (now - S.t20 >= 48) {
      S.t20 = now;
      // (phones redraw the map at 20 Hz; pointer devices every frame, so the dots glide at high refresh rates)
      S.mapSlow = ag.classList.contains('touch');
      if (S.mapSlow) drawAnyMap(s, now);
      const e = Math.round(clamp(s.boostEnergy, 0, 1) * 100);
      if (e !== S.hyb) { S.hyb = e; R.hybBar.style.transform = 'scaleX(' + e / 100 + ')'; }
      const rp = Math.round(s.rpm / 50) * 50;
      if (rp !== S.rpm) { S.rpm = rp; R.rpm.textContent = rp; }
      // the charge's colour says what the store is doing: spending (white), harvesting (green), nearly empty (amber)
      // F1: deploying +100 kW Push-to-Pass replaces the store's name while active
      const ot = s.isF1 ? s.overtake | 0 : 0;
      setText(R.hybTxt, 'hybTxt', (ot === 2 ? 'Overtake' : s.energyName || 'Hybrid') + ' ' + e + '%');
      const hybCls = ot === 2 || s.boostActive ? 'dep' : s.regen ? 'gen' : e < 15 ? 'low' : '';
      if (hybCls !== S.hybCls) { const cl = R.drive.classList; if (S.hybCls) cl.remove(S.hybCls); if (hybCls) cl.add(hybCls); S.hybCls = hybCls; }
    }
    // ---- 10 Hz: delta, formation countdown
    if (now - S.t10 >= 95) {
      S.t10 = now;
      const dl = s.delta;
      if (typeof dl === 'number' && isFinite(dl) && s.phase === 'racing') {
        setText(R.deltaTxt, 'delta', (dl < 0 ? MINUS : '+') + Math.abs(dl).toFixed(3));
        const cls = dl < 0 ? 'neg' : 'pos';
        if (cls !== S.deltaCls) { S.deltaCls = cls; R.delta.className = 'tm-row tm-delta ' + cls; }
      } else if (S.delta !== DASH) {
        S.delta = DASH; R.deltaTxt.textContent = DASH; S.deltaCls = ''; R.delta.className = 'tm-row tm-delta';
      }
      if (s.phase === 'formation') {
        R.formTitle.textContent = s.standingStart || s.start === 'formation' ? 'Formation lap' : 'Rolling start';
        R.formHint.textContent = s.standingStart ? 'Follow the field back to the grid' : 'Hold position until the line';
        const t = s.timeToGreen, big = !s.standingStart && t <= 10.5;
        if (big !== S.formBig) { S.formBig = big; R.formC.className = big ? 'c big' : 'c'; }
        setText(R.formC, 'form', s.standingStart ? '' : big ? String(Math.max(1, Math.ceil(t))) : 'Green in ' + fmtClock(Math.ceil(t)));
      }
    }
    // ---- 4 Hz: position block, tower, sectors, lap times, aids, warnings, corner call-out
    if (now - S.t4 >= 240) {
      const dt = S.lastNow ? Math.min(1, (now - S.lastNow) / 1000) : 0;
      S.t4 = now; S.lastNow = now;
      setText(R.cars, 'cars', '/' + (s.cars || 20));
      const formation = s.phase === 'formation';
      const beforeStart = formation || s.phase === 'grid';
      setText(R.lapLab, 'lapLab', formation ? 'Formation' : beforeStart ? 'Grid' : 'Lap');
      setText(R.lap, 'lapTxt', beforeStart ? '' : String(clamp(s.lap || 1, 1, s.laps || 1)));
      setText(R.laps, 'lapsTxt', beforeStart ? '' : '/' + (s.laps || 1));
      setText(R.ga, 'ga', s.gapAhead && !beforeStart ? (s.gapAhead.code || s.gapAhead.name) + ' ' + Math.abs(s.gapAhead.gap).toFixed(3) : DASH);
      setText(R.gb, 'gb', s.gapBehind && !beforeStart ? (s.gapBehind.code || s.gapBehind.name) + ' ' + Math.abs(s.gapBehind.gap).toFixed(3) : DASH);
      updateTower(s);
      const secsIn = s.sectors || [];
      for (let i = 0; i < 3; i++) {
        const se = sectorEls[i], d = secsIn[i], state = d && d.state && d.state !== 'none' ? d.state : '';
        const cls = 'sc' + (state ? ' ' + state : i === s.sector && s.phase === 'racing' ? ' cur' : '');
        if (cls !== se.vCls) { se.vCls = cls; se.n.className = cls; }
        const txt = d && d.time > 0 ? d.time.toFixed(3) : 'S' + (i + 1);
        if (txt !== se.vTxt) { se.vTxt = txt; se.txt.textContent = txt; }
      }
      if (S.last !== (S.last = fmtLap(s.lastLap))) { R.last.textContent = S.last; R.last.classList.toggle('nil', !(s.lastLap > 0)); }
      if (S.best !== (S.best = fmtLap(s.bestLap))) { R.best.textContent = S.best; R.best.classList.toggle('nil', !(s.bestLap > 0)); }
      const am = s.aeroMode || 'high';
      if (am !== S.aeroM) { S.aeroM = am; R.aero.dataset.m = am; }
      const aeroLabel = s.isF1
        ? (s.straightMode ? 'Straight mode' : s.zoneAvailable ? 'SM ready [F]' : 'Corner mode')
        : (AERO_NAMES[am] || am);
      setText(R.aeroTxt, 'aero', aeroLabel);
      const aeroReady = !!(s.isF1 && s.zoneAvailable && !s.straightMode);
      if (aeroReady !== S.aeroReady) { S.aeroReady = aeroReady; R.aero.style.color = aeroReady ? 'var(--green)' : ''; }
      if (!!s.tc !== S.tc) { S.tc = !!s.tc; R.tc.classList.toggle('on', S.tc); }
      if (!!s.abs !== S.abs) { S.abs = !!s.abs; R.abs.classList.toggle('on', S.abs); }
      const warn = !!s.wrongWay && s.phase === 'racing';
      if (warn !== S.warn) { S.warn = warn; R.warn.classList.toggle('on', warn); }
      // stranded: off the road, pointing the wrong way or stationary for a few seconds -> offer the reset
      const bad = s.phase === 'racing' && (s.offTrack || s.wrongWay || s.speed < 3);
      S.stuck = bad ? S.stuck + dt : 0;
      const reset = S.stuck > 3.5;
      if (reset !== S.reset) { S.reset = reset; R.reset.classList.toggle('on', reset); }
      if (s.minimap && s.minimap.cars && s.minimap.playerIndex >= 0) {
        const mi = s.minimap.playerIndex * 2, name = minimap.cornerAt(s.minimap.cars[mi], s.minimap.cars[mi + 1]);
        if (name !== S.corner) { S.corner = name; if (name) R.corner.textContent = name; R.corner.classList.toggle('on', !!name); }
      }
    }
    // ---- 1 Hz: evening dial, race clock
    if (now - S.t1 >= 1000) {
      S.t1 = now;
      placeSun(sun, s.evening || 0);
      setText(R.raceTime, 'raceTime', fmtClock(s.phase === 'formation' ? 0 : s.raceTime));
    }
  }

  ui.update = (s) => {
    if (ui.screen !== 'hud' || !s) return;
    const now = performance.now();
    S.lastSnap = s;
    updateFast(s, now);
    updateThrottled(s, now);
    const driveLayout = driveHudLayout(s);
    if (driveLayout !== S.driveLayout) R.drive.dataset.layout = S.driveLayout = driveLayout;
    if (driveLayout === 'halo') {
      const halo = s.haloHud;
      R.drive.style.setProperty('--halo-x', (halo.x * 100).toFixed(2) + '%');
      R.drive.style.setProperty('--halo-y', (halo.y * 100).toFixed(2) + '%');
      R.drive.style.setProperty('--halo-span', (halo.width * 100).toFixed(2) + 'vw');
    }
    onboard.update(s, now);
  };

  // ---------------------------------------------------------------- screens
  let topoKey = '';
  function refreshTopo() {
    const sc = ui.screen;
    if (sc !== 'boot' && sc !== 'error' && sc !== 'title' && sc !== 'pause' && sc !== 'results') return;
    const key = topo.clientWidth + 'x' + topo.clientHeight;
    if (key !== topoKey) { topoKey = key; drawTopo(topo); }
  }
  function setScreen(name) {
    if (name !== 'hud') for (const reset of resetPads) reset();
    ui.screen = name;
    ag.dataset.screen = name;
    for (const k in secs) secs[k].classList.toggle('on', k === name || (k === 'hud' && name === 'pause'));
    refreshTopo();
  }
  ui.setLoading = (p, label, sub) => {
    p = clamp(p || 0, 0, 1);
    if (sub != null) R.bootSub.textContent = sub;
    R.bootBar.style.transform = 'scaleX(' + p.toFixed(3) + ')';
    R.bootPct.textContent = Math.round(p * 100) + '%';
    if (label != null) R.bootLab.textContent = label;
    if (ui.screen !== 'boot') setScreen('boot');
  };
  ui.showError = (title, detail) => {
    R.errT.textContent = title || 'Something went wrong';
    R.errD.textContent = detail || '';
    setScreen('error');
  };
  const km = (m) => (m / 1000).toFixed(3) + ' km';
  // attribution for the selected circuit's data, under the title menu
  function showCredits() {
    const c = circuitOf(settings.circuit).credits || [];
    R.credits.textContent = c.join(' · ');
    R.credits.hidden = !c.length;
  }
  ui.showTitle = (info) => {
    info = info || {};
    const laps = info.laps || 3, cars = info.cars || 20;
    titleCondEl = el('span', '', conditionsText(settings.timeOfDay, settings.weather));
    R.tag.textContent = '';
    R.tag.append(el('b', '', info.circuit || minimap.track.name), el('br'), km(info.length || minimap.track.length) + ' · ' + laps + (laps === 1 ? ' lap · ' : ' laps · ') + cars + ' cars', el('br'), titleCondEl);
    if (info.keepMenu && titleMenu.pages === titlePages) titleMenu.show(titleMenu.page, titleMenu.index);
    else { titleMenu.open(titlePages, 'main'); if (info.focus) titleMenu.focus(info.focus); }
    showCredits();
    setScreen('title');
  };
  ui.showIntro = (info) => {
    info = info || {};
    const laps = info.laps || 3, len = info.length || minimap.track.length, grid = info.grid || settings.grid;
    const tod = info.timeOfDay || settings.timeOfDay, wx = info.weather || settings.weather;
    R.inKick.textContent = info.kicker || kickerText(tod);
    R.inName.textContent = info.circuit || minimap.track.name;
    R.inFacts.textContent = '';
    addStat(R.inFacts, 'Laps', String(laps));
    addStat(R.inFacts, 'Distance', (laps * len / 1000).toFixed(1) + ' km');
    addStat(R.inFacts, 'Field', (info.cars || 20) + ' cars');
    addStat(R.inFacts, 'You start', 'P' + grid, 'me');
    placeSun(introSun, introSunT(tod));
    R.inCond.textContent = conditionsText(tod, wx);
    resetHud();
    setScreen('intro');
  };
  ui.setNetStats = (text) => {
    R.net.hidden = !text;
    if (text && R.net.textContent !== text) R.net.textContent = text;
  };
  R.net.addEventListener('click', () => {
    navigator.clipboard?.writeText(R.net.textContent).then(() => ui.message('Connection report copied', 'info', 2), () => {});
  });
  ui.showHud = () => {
    S.t30 = S.t20 = S.t10 = S.t4 = S.t1 = 0; S.lastNow = 0;
    setScreen('hud');
  };
  ui.showPause = () => {
    const s = S.lastSnap;
    R.psSub.textContent = s && s.phase !== 'formation' ? 'Lap ' + clamp(s.lap || 1, 1, s.laps || 1) + '/' + (s.laps || 1) + ' · P' + (s.place || DASH) : minimap.track.name;
    pauseMenu.open(pausePages, 'main');
    setScreen('pause');
  };
  ui.showResults = (r) => {
    r = r || {};
    const place = r.place || 0, mph = settings.units === 'mph';
    R.rsPlace.textContent = place || DASH;
    R.rsOf.textContent = 'of ' + (r.cars || 20);
    R.rsHead.textContent = place === 1 ? 'Victory' : place > 1 && place <= 3 ? 'Podium finish' : ordinal(place || 0) + ' place';
    R.rsStats.textContent = '';
    addStat(R.rsStats, 'Race time', fmtLap(r.totalTime));
    addStat(R.rsStats, r.bestLapIsFastest ? 'Fastest lap' : 'Best lap', fmtLap(r.bestLap), r.bestLapIsFastest ? 'best' : '');
    addStat(R.rsStats, 'Top speed', String(Math.round((r.topSpeed || 0) * speedScale())), '', mph ? 'MPH' : 'KM/H');
    if (r.fastestLap) addStat(R.rsStats, 'Race fastest', fmtLap(r.fastestLap.time), '', r.fastestLap.code);
    R.rsRows.textContent = '';
    const fl = r.fastestLap ? r.fastestLap.code : null;
    let meRow = null;
    for (const e of r.classification || []) {
      const row = el('div', 'rs-row' + (e.isPlayer ? ' me' : ''));
      const cb = el('span', 'cb'); cb.style.setProperty('--c', e.color || '#8a8f9c');
      const lead = e.place === 1 || e.gap === 0 || e.gap == null;
      row.append(el('span', 'pl', String(e.place)), cb, el('span', 'cd', e.code), el('span', 'nm', e.name), el('span', 'tm', e.team || ''),
        el('span', 'bl' + (fl && e.code === fl ? ' best' : ''), e.bestLap > 0 ? fmtLap(e.bestLap) : DASH), el('span', 'tt', lead ? fmtLap(e.time) : fmtGap(e.gap, 3)));
      R.rsRows.append(row);
      if (e.isPlayer) meRow = row;
    }
    resultsMenu.open(resultsPages, 'main');
    setScreen('results');
    if (meRow) {
      const a = meRow.getBoundingClientRect(), b = R.rsRows.getBoundingClientRect();
      if (a.bottom > b.bottom) R.rsRows.scrollTop += a.bottom - b.bottom + a.height * 2;
    }
  };

  // ---------------------------------------------------------------- input
  function skipIntro() { call('onSkipIntro'); }
  ui.nav = (a) => {
    const sc = ui.screen;
    if (a === 'pause') { if (sc === 'hud') pause(); else if (sc === 'pause') resume(); return; }
    if (sc === 'intro') { if (a === 'accept' || a === 'back') skipIntro(); return; }
    const m = sc === 'title' ? titleMenu : sc === 'pause' ? pauseMenu : sc === 'results' ? resultsMenu : null;
    if (m) m.nav(a);
  };
  function onKey(e) {
    if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target?.tagName === 'INPUT' && e.code !== 'Escape') return;      // typing a name or a server address
    const sc = ui.screen, k = e.code;
    if (e.target?.closest?.('.ag-model-credits a') && (k === 'Enter' || k === 'NumpadEnter')) return;
    if (sc === 'title' || sc === 'pause' || sc === 'results') {
      const a = sc === 'pause' && k === 'KeyP' ? 'pause' : KEYNAV[k];
      if (!a) return;
      if (!(e.repeat && (a === 'accept' || a === 'back' || a === 'pause'))) ui.nav(a);
    } else if (sc === 'intro') {
      if (k !== 'Enter' && k !== 'NumpadEnter' && k !== 'Space' && k !== 'Escape') return;
      if (!e.repeat) skipIntro();
    } else if (sc === 'hud') {
      if (k !== 'Escape' && k !== 'KeyP') return;
      if (!e.repeat) pause();
    } else return;
    e.preventDefault();
  }
  window.addEventListener('keydown', onKey);
  R.inSkip.addEventListener('click', skipIntro);
  R.reset.addEventListener('click', () => call('onRespawn'));
  R.formSkip.addEventListener('click', () => call('onSkipFormation'));     // touch: the keyboard's Enter

  // touch pads: shown after the first touch; analog steer pad on the left, pedals on the right
  const tc = ui.touch, resetPads = [];
  function pad(node, down, up, move) {
    let pid = null;
    const reset = () => { if (pid === null && !node.classList.contains('on')) return; pid = null; node.classList.remove('on'); up(); };
    resetPads.push(reset);
    node.addEventListener('pointerdown', (e) => {
      if (pid !== null) return;
      pid = e.pointerId;
      try { node.setPointerCapture(pid); } catch (x) { /* synthetic pointer */ }
      node.classList.add('on'); down(e); e.preventDefault();
    });
    if (move) node.addEventListener('pointermove', (e) => { if (e.pointerId === pid) move(e); });
    const end = (e) => { if (e.pointerId !== pid) return; reset(); };
    node.addEventListener('pointerup', end); node.addEventListener('pointercancel', end);
  }
  const steerTo = (e) => {
    const r = R.tSteer.getBoundingClientRect();
    tc.steer = clamp((e.clientX - r.left - r.width / 2) / (r.width * 0.4), -1, 1);
    R.tMark.style.transform = 'translateX(' + (tc.steer * r.width * 0.4).toFixed(1) + 'px)';
  };
  pad(R.tSteer, steerTo, () => { tc.steer = 0; R.tMark.style.transform = ''; }, steerTo);
  pad(R.tGas, () => { tc.throttle = 1; }, () => { tc.throttle = 0; });
  pad(R.tBrk, () => { tc.brake = 1; }, () => { tc.brake = 0; });
  pad(R.tBst, () => { tc.boost = true; }, () => { tc.boost = false; });
  R.tPause.addEventListener('click', pause);
  function onFirstTouch(e) {
    if (e.pointerType !== 'touch' || tc.active) return;
    tc.active = true; ag.classList.add('touch'); minimap.invalidate();
  }
  window.addEventListener('pointerdown', onFirstTouch, { passive: true });

  let resizeTimer = 0;
  function onResize() {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { minimap.invalidate(); refreshTopo(); }, 120);
  }
  window.addEventListener('resize', onResize);

  applySetting('units');
  return ui;
}

export { AID_KEYS, ASSIST_KEYS, carClassOf, assistsOf, fmtLap, createUI };
