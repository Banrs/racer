// Alpenglow UI layer: boot, error, title/multiplayer menus, settings, intro, HUD, pause, results, touch pads.
// (The season, time trial and driver pages of the title menu are ui/career.js.)
// createUI(root, handlers) -> { settings, screen, online, touch, onboard, setLoading, showError, setTrack,
//   showTitle, showIntro, showHud, showPause, showResults, showLobby, update, message, nav, setSetting,
//   restrictSetting, setNetStats, updateResults }
import { UI_CSS } from './styles.js';
import { wordmark, titleHtml, bootHtml, titlePage, courseSvg, drawAlps } from './front.js';
import { createOnboard } from './onboard.js';
import { AID_KEYS, ASSIST_KEYS, assistsOf, circuitOf, lapsText, raceLength, lengthText, carsText, conditionsText, kickerText, introSunT, MENU_CARS, SETTINGS_SCHEMA, MINUS, DASH, NOLAP, AERO_NAMES, gearText, el, addStat, fmtLap, fmtRun, fmtClock, fmtGap, resultsView, jumpStartText, validSetting, loadSettings, saveSettings } from './settings.js';
import { DIAL_SVG, placeSun, buildLegend, drawTopo, navGuard, createMenu } from './menu.js';
import { createMinimap } from './minimap.js';
import { createCareer } from './career.js';
import { startSetting } from '../game/game.js';
import { MEDALS } from '../game/profile.js';
import { clamp } from '../core/math.js';
import { TIME_OF_DAY } from '../core/sun.js';
import { CIRCUITS } from '../world/circuits/index.js';
import { PROTOTYPE } from '../world/carslot.js';
import { AID_PRESETS, aidsPreset } from '../sim/aids.js';
import { DRIVER_BODY } from '../world/people/driverbody.js';
import { HELMET_DATA } from '../world/people/helmetdata.js';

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
  <div class="tm-row tm-delta" data-r="delta"><span class="ag-cap">Delta</span><b data-r="deltaTxt">${DASH}</b></div></div>
  <div class="tm-rate" data-r="rate" hidden><span><b data-r="fps"></b> FPS</span><span data-r="sceneSize"></span></div></div>
  <div class="hud-map"><div class="hud-corner" data-r="corner"></div><canvas data-r="map"></canvas></div>
  <div class="hud-car"><div class="car-row"><span class="car-aero" data-r="aero" data-m="high"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2.5 20h13M8.5 20v-5.2M3 15.8l9-2.4"/><path class="fl" d="M13 12.6h8.2"/></svg><b data-r="aeroTxt"></b></span><span class="car-aids"><i data-r="tc">TC</i><i data-r="abs">ABS</i></span></div>
  <div class="car-row car-ty" data-r="tyres" hidden><span class="ty-name"><b data-r="tyC"></b><span data-r="tyName"></span></span><span class="ty-set" aria-hidden="true"><i data-r="ty0"></i><i data-r="ty1"></i><i data-r="ty2"></i><i data-r="ty3"></i></span></div>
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
  // (saved: the player's own choices, as stored; settings: what is in force, which a lobby can change for the session)
  const saved = loadSettings();
  const settings = { ...saved };
  const km = (m) => (m / 1000).toFixed(3) + ' km';
  const ui = { settings, screen: '', online: false, touch: { active: false, steer: 0, throttle: 0, brake: 0, boost: false } };

  // ---------------------------------------------------------------- DOM
  const ag = el('div', 'ag');
  ag.innerHTML = `<section class="ag-sec ag-hud" aria-hidden="true">${HUD_HTML}</section>
    <div class="ag-scrim"></div><canvas class="ag-topo" aria-hidden="true"></canvas>
    ${bootHtml}
    <section class="ag-sec ag-error" role="alert"><div class="er-in">${wordmark}<h1 data-r="errT"></h1><p data-r="errD"></p></div></section>
    ${titleHtml}
    <section class="ag-sec ag-intro"><div class="in-card"><div class="ag-cap in-kick" data-r="inKick"></div><h1 data-r="inName"></h1>
    <div class="in-facts" data-r="inFacts"></div><div class="in-cond">${DIAL_SVG}<span data-r="inCond"></span></div>
    <div class="in-skip ag-cap" data-r="inSkip" role="button" tabindex="0"><kbd>Enter</kbd><span>Skip</span></div></div><div class="in-map" data-r="inMap"></div></section>
    <section class="ag-sec ag-pause" role="dialog" aria-label="Paused"><div class="ag-col ps-col"><div><div class="ps-head">Paused</div><div class="ag-cap ps-sub" data-r="psSub"></div></div>
    <div class="tl-side"><div class="ag-menu" data-r="pauseMenu"></div><p class="ag-hint" data-r="pauseHint"></p></div></div></section>
    <section class="ag-sec ag-results" role="dialog" aria-label="Race results"><div class="rs-wrap"><div class="rs-side"><div class="rs-top">
    <div class="rs-place"><span class="p">P</span><b class="n" data-r="rsPlace"></b><span class="of" data-r="rsOf"></span></div>
    <div class="rs-head" data-r="rsHead"></div></div><div class="rs-stats" data-r="rsStats"></div><p class="rs-note" data-r="rsNote" hidden></p>
    <div class="ag-menu" data-r="resultsMenu"></div></div><div class="rs-table"><div class="rs-row hd"><span class="pl">Pos</span><span></span><span>Car</span><span>Driver</span>
    <span class="tm">Team</span><span class="bl">Best lap</span><span class="tt">Time</span></div><div class="rs-scroll" data-r="rsRows"></div></div></div></section>
    <div class="ag-toast"><div class="hud-msg" data-r="toast"><i data-r="toastIc"></i><span data-r="toastTxt"></span></div></div>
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
    tower.push({ row, pl, cb, cd, gp, vOn: null, vId: null, vPl: '', vCd: '', vGp: '', vC: '', vCls: '', vT: '' });
  }
  // the car panel's tyres: front left, front right, rear left, rear right
  const tyreEls = [R.ty0, R.ty1, R.ty2, R.ty3].map((n) => ({ n, vP: -1, vCls: null }));
  // rev lamps: a row of dots, as along the top of a steering wheel
  const LAMPS = 15, lamps = [];
  for (let i = 0; i < LAMPS; i++) { const d = el('i'); R.rev.append(d); lamps.push(d); }
  const sectorEls = [R.s0, R.s1, R.s2].map((n) => ({ n, txt: n.lastChild, vCls: '', vTxt: '' }));

  const speedScale = () => (settings.units === 'mph' ? 2.236936 : 3.6);
  // the steering wheel's screen (ui/onboard.js)
  const onboard = ui.onboard = createOnboard({ unitK: speedScale, unitName: () => (settings.units === 'mph' ? 'mph' : 'km/h') });
  // ---------------------------------------------------------------- settings
  const restricted = {};
  const optionsFor = (key) => restricted[key] || SETTINGS_SCHEMA[key].options;
  const stepOptionsFor = (key) => {
    const opts = optionsFor(key);
    return key === 'aids' ? opts.filter((o) => o[0] !== 'custom') : opts;
  };
  const activeMenu = () => (ui.screen === 'title' ? titleMenu : ui.screen === 'pause' ? pauseMenu : null);
  function applySetting(key) {
    if (key === 'units') { S.unitK = speedScale(); R.unit.textContent = settings.units === 'mph' ? 'mph' : 'km/h'; S.speed = -1; }
    else if ((key === 'car' || key === 'gridSize' || key === 'weather' || key === 'timeOfDay' || key === 'raceLength') && ui.screen === 'title') titleTag();
  }
  // the aids preset sets the four levels; changing one of them makes the preset follow (or 'custom')
  function assign(to, key, value) {
    to[key] = value;
    if (key === 'aids' && AID_PRESETS[value]) Object.assign(to, AID_PRESETS[value]);
    else if (AID_KEYS.includes(key)) to.aids = aidsPreset(to);
  }
  // Returns whether the setting in force changed. Only a persisted change is stored as the player's own.
  function setSetting(key, value, persist = true) {
    if (!SETTINGS_SCHEMA[key]) return false;
    value = validSetting(key, value);
    if (restricted[key] && !restricted[key].some((o) => o[0] === value)) value = restricted[key][0][0];
    if (persist && saved[key] !== value) { assign(saved, key, value); saveSettings(saved); }
    if (settings[key] === value) return false;
    assign(settings, key, value);
    applySetting(key);
    call('onSetting', key, value);
    return true;
  }
  ui.setSetting = (key, value, persist = true) => {
    if (!setSetting(key, value, persist)) return;
    const m = activeMenu();
    if (m?.pages) m.show(m.page, m.index);
  };
  // Leave out the choices of a setting that cannot work here (the camera views the car model has no eye point for).
  ui.restrictSetting = (key, allowed) => {
    const sc = SETTINGS_SCHEMA[key];
    if (!sc || !sc.options) return;
    const opts = allowed.map((v) => sc.options.find((o) => o[0] === v)).filter(Boolean);
    restricted[key] = opts.length ? opts : sc.options;
    const pref = saved[key];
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
      if ((k === 'car' || k === 'raceLength') && m && m.pages && (m.page === 'single' || m.page === 'online' || m.page === 'trial' || m.page === 'format')) m.show(m.page, m.index);
      if ((k === 'field' || k === 'gridSize') && m && m.pages && m.page === 'grid') m.show(m.page, m.index);      // (the Start row follows the kind of field)
    },
  };

  // ---------------------------------------------------------------- menus
  const titleMenu = createMenu(R.titleMenu, R.titleHint, api);
  const pauseMenu = createMenu(R.pauseMenu, R.pauseHint, api);
  const resultsMenu = createMenu(R.resultsMenu, null, api);
  resultsMenu.guard = navGuard();                    // (the results come up mid-drive, with keys and buttons still down)
  const back = { back: true, hint: '' };
  const credits = () => {
    const list = el('div', 'ag-model-credits');
    const sources = new Map();
    for (const c of CIRCUITS) {
      if (!c.credits?.length) continue;
      const key = c.credits.join('\n');
      if (!sources.has(key)) sources.set(key, { names: [], lines: c.credits });
      sources.get(key).names.push(c.name);
    }
    list.append(el('h3', 'ag-cap', 'Circuits'));
    for (const { names, lines } of sources.values()) {
      const entry = el('div', 'credit-model');
      entry.append(el('strong', '', names.join(' · ')), ...lines.map((line) => el('span', '', line)));
      list.append(entry);
    }
    list.append(el('h3', 'ag-cap', 'Cars & drivers'));
    const extraCredits = [DRIVER_BODY, HELMET_DATA].map(({ name, author, licence, source }) => ({ name, author, licence, source }));
    for (const item of [...MENU_CARS, ...extraCredits]) {
      if (!item.author && !item.licence && !item.source) continue;
      const entry = el('div', 'credit-model'), label = el(item.source ? 'a' : 'strong', '', item.name);
      if (item.source) { label.href = item.source; label.target = '_blank'; label.rel = 'noopener noreferrer'; }
      entry.append(label, el('span', '', [item.author, item.licence].filter(Boolean).join(' · ')));
      list.append(entry);
    }
    return list;
  };
  const pct = (k) => Math.round(settings[k] * 100) + '%';
  const subPages = {
    settings: { title: 'Settings', items: [
      { label: 'Driving aids', page: 'aids', detail: () => optionText('aids') + ' aids · ' + optionText('autoGears') + ' gears', hint: 'Braking, steering, gears and boost.' },
      { label: 'Camera & HUD', page: 'view', detail: () => optionText('camera') + ' camera · ' + optionText('units'), hint: 'View, track map, radio and units.' },
      { label: 'Graphics', page: 'graphics', detail: () => settings.quality === 'auto' ? 'Auto · ' + optionText('autoFps') + ' target' : optionText('quality') + ' quality · ' + optionText('renderScale') + ' resolution', hint: 'Image quality, resolution and HDR.' },
      { label: 'Sound', page: 'sound', detail: () => 'Master ' + pct('volMaster'), hint: 'Master, engine and effects volume.' },
      { label: 'Controls', page: 'controls', hint: 'Keyboard and gamepad layout.' },
      { label: 'Credits', page: 'credits', hint: 'Circuit data, models and licences.' },
      back,
    ] },
    aids: { title: 'Driving aids', items: [{ key: 'aids' }, { key: 'abs' }, { key: 'tc' }, { key: 'sc' }, { key: 'steerHelp' }, { key: 'autoGears' }, { key: 'autoBoost' }, back] },
    view: { title: 'Camera & HUD', items: [{ key: 'camera' }, { key: 'haloInCockpit' }, { key: 'hudMap' }, { key: 'engineer' }, { key: 'units' }, back] },
    // (the HDR rows say why HDR output is not on when it was asked for: post.js hdrNote)
    graphics: { title: 'Graphics', items: [{ key: 'quality' },
      { key: 'autoFps', hint: () => settings.quality === 'auto' ? SETTINGS_SCHEMA.autoFps.hint : 'Choose Auto under Graphics quality to use this target.' },
      { key: 'renderScale' }, { key: 'showFps' }, { key: 'antiAlias' }, { key: 'motionBlur' }, { key: 'boardLights' },
      { key: 'hdr', hint: () => handlers.hdrNote?.() || SETTINGS_SCHEMA.hdr.hint },
      { label: 'HDR calibration', page: 'calibration', hint: 'Set display brightness and white levels.' }, back] },
    calibration: { title: 'HDR calibration', items: [
      ...['hdrPeak', 'hdrPaper', 'hdrSys'].map((key) => ({ key, hint: () => (handlers.hdrNote?.() || !settings.hdr) ? 'Enable HDR output to use these controls.' : SETTINGS_SCHEMA[key].hint })), back] },
    sound: { title: 'Sound', items: [{ key: 'volMaster' }, { key: 'volEngine' }, { key: 'volEffects' }, back] },
    controls: { title: 'Controls', items: [back, { node: buildLegend }] },
    credits: { title: 'Credits', items: [back, { node: credits }] },
  };
  // the cars in a single-player race: you, and AI rivals up to the grid size
  const soloCars = () => Math.max(1, settings.gridSize);
  // the race's length as the menus set it: its laps, or a timed race into the dusk (which brings its own time of day)
  const lengthNow = () => raceLength(settings.circuit, settings.raceLength);
  function start() {
    const n = soloCars(), grid = Math.min(settings.grid, n);
    call('onStart', {
      car: settings.car, difficulty: settings.difficulty, grid, playerSlot: grid - 1, cars: n, weather: settings.weather, timeOfDay: settings.timeOfDay, ...lengthNow(),
      field: settings.field, startF1: settings.startF1, startLM: settings.startLM,
      assists: assistsOf(settings),
      settings: Object.assign({}, settings),
    });
  }
  // ---- Multiplayer: the connection, then the lobby (the server's players and the host's settings)
  const NAME_KEY = 'alpenglow.name', SERVER_KEY = 'alpenglow.server';
  const stored = (k) => { try { return localStorage.getItem(k) || ''; } catch { return ''; } };
  const store = (k, v) => { try { localStorage.setItem(k, v); } catch { /* storage unavailable */ } };
  let lobbyView = { connected: false, status: '' };
  const textField = (label, key, placeholder) => () => {
    const row = el('label', 'ag-row ag-field'), input = el('input');
    input.value = stored(key); input.placeholder = placeholder; input.maxLength = 64; input.spellcheck = false;
    input.addEventListener('input', () => store(key, input.value));
    input.addEventListener('change', () => store(key, input.value.trim()));
    row.append(el('span', 'lab', label), input);
    return row;
  };
  const optionText = (k) => (SETTINGS_SCHEMA[k].options.find((o) => o[0] === settings[k]) || [0, String(settings[k])])[1];
  const carOf = () => MENU_CARS.find((c) => c.id === settings.car);
  // the Start setting the race will follow (game.js startSetting): by the drivers' cars (in a lobby everyone's) and
  // the field, which in a lobby is as large as the room makes it (server/room.mjs _start)
  const lobbyPlayers = () => (lobbyView.connected && lobbyView.lobby?.players) || [];
  const raceCars = () => (lobbyView.connected ? Math.min(20, Math.max(settings.gridSize, lobbyPlayers().length, 1)) : soloCars());
  const startKey = () => startSetting([settings.car, ...lobbyPlayers().map((p) => p.car)].map((id) => MENU_CARS.find((c) => c.id === id)?.class),
    settings.field === 'mixed' && MENU_CARS.some((c) => c.class === 'f1'), raceCars());
  const classText = () => {
    const c = carOf();
    if (!c) return '';
    if (c.id === PROTOTYPE.id) return 'Prototype';
    return { f1: 'Formula 1', track: 'Track hypercar' }[c.class] ?? 'Le Mans Hypercar';
  };
  // a room setting: in a lobby only the host changes it, everyone else sees it
  const canSet = () => !lobbyView.connected || (lobbyView.isHost && lobbyView.lobby?.state === 'lobby');
  const roomRow = (k, extra) => (canSet() ? Object.assign({ key: k }, extra) : { label: SETTINGS_SCHEMA[k].label, detail: () => optionText(k), hint: 'The host chooses.' });
  const gridText = () => (settings.gridSize === 0 ? 'Drivers only' : carsText(settings.gridSize)) + ' · ' + optionText('grid');
  // (a network race runs the circuit's own laps: the Race length setting is the single-player race's)
  const lastLight = () => !lobbyView.connected && !!lengthNow().duration;
  const lengthNowText = () => (lobbyView.connected ? lapsText(circuitOf(settings.circuit).laps) : lengthText(settings.circuit, settings.raceLength));
  const circuitRow = () => canSet()
    ? { label: 'Circuit', page: 'circuits', detail: () => circuitOf(settings.circuit).shortName, hint: 'Select a circuit to load it.' }
    : roomRow('circuit');
  const carRow = { key: 'car', hint: classText };
  const weatherHints = {
    clear: 'Dry track and full grip.', drying: 'Follow the dry line for more grip.',
    rain: 'Standing water and spray reduce visibility.', storm: 'Heavy rain, lightning and reduced grip.',
    changeable: 'Passing showers change the racing line.',
  };
  const weatherRow = () => roomRow('weather', { hint: () => weatherHints[settings.weather] });
  const gridRow = { label: 'Grid & rivals', page: 'grid', detail: gridText, hint: 'Set your position, field and AI pace.' };
  const startRow = () => canSet()
    ? { label: 'Start', page: 'start', detail: () => optionText(startKey()), hint: 'Choose how the race begins.' }
    : roomRow(startKey());
  // The server owns conditions, grid and start. Only the host can change them.
  const raceRows = () => [
    circuitRow(), carRow,
    { label: 'Conditions', page: 'conditions', detail: () => optionText('timeOfDay') + ' · ' + optionText('weather'), hint: 'Weather and time of day.' },
    gridRow,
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
    const typing = document.activeElement?.tagName === 'INPUT' && R.titleMenu.contains(document.activeElement);
    if (changed && !typing && ui.screen === 'title' && !lobbyView.connected && (titleMenu.page === 'online' || titleMenu.page === 'host')) titleMenu.show(titleMenu.page, titleMenu.index);
  }
  function watchLocal(on) {
    if (on === !!probing) return;
    clearInterval(probing); probing = 0;
    if (on) { probe(); probing = setInterval(() => (ui.screen === 'title' ? probe() : watchLocal(false)), 2000); }
  }
  titleMenu.onShow = (page) => {
    titlePage(titleMenu, page);
    watchLocal(!lobbyView.connected && (page === 'online' || page === 'host'));
  };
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
  const isWindows = /Windows/.test(navigator.userAgent);
  const quotedPath = () => (isWindows ? filePath().replace(/'/g, "''") : filePath().replace(/'/g, "'\\''"));
  const hostCommand = () => `node -e "const f=process.argv[1],h=require('fs').readFileSync(f,'utf8'),m='<script type=text/plain id=alpenglow-server>',a=h.lastIndexOf(m)+m.length;new Function('require','gameFile',h.slice(a,h.indexOf('<\/script>',a)))(require,f)" '${quotedPath()}'`;   // (<\/: this is inside the game's own script)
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
          hint: 'Leave Server blank for a local race.' },
        ...(served ? [] : [{ label: 'Host a race', page: 'host', hint: 'Start a server on your network.' }]),
        back];
      const host = v.isHost && v.lobby?.state === 'lobby';
      return [{ node: lobbyNode },
        ...(host ? [{ label: 'Start race', primary: true, run: () => call('onLobbyStart'), hint: 'AI fills the remaining grid slots.' }] : []),
        ...raceRows(),
        { label: 'Leave', run: () => call('onLeave'), hint: 'Disconnect from the race server.' }];
    },
  };
  function connect() {
    const address = stored(SERVER_KEY).trim() || (served ? '' : localServer ? `127.0.0.1:${localServer.port}` : '');
    if (!address && !served) { ui.message('No race server on this computer: enter an address, or host a race', 'warn', 4); return; }
    call('onConnect', { address, name: stored(NAME_KEY).trim() || 'Driver' });
  }
  const hostPage = { title: 'Host a race', get items() { return [
    { node: hostNode },
    { label: 'Copy command', primary: true, run: copyCommand, hint: 'Copies the command in step 2.' },
    ...(localServer ? [{ label: 'Connect', run: () => { titleMenu.back(); connect(); }, hint: 'Join the server on this computer.' }] : []),
    back,
  ]; } };
  const LOBBY_PAGES = ['online', 'circuits', 'conditions', 'grid', 'start'];
  ui.showLobby = (view) => {
    const wasConnected = lobbyView.connected;
    lobbyView = view;
    if (ui.screen !== 'title' || !LOBBY_PAGES.includes(titleMenu.page)) return;
    if (!view.connected && wasConnected && titleMenu.page !== 'online') {
      while (titleMenu.stack.length && titleMenu.page !== 'online') titleMenu.back();
      if (titleMenu.page === 'online') titleMenu.show('online', 0);
      return;
    }
    titleMenu.show(titleMenu.page, Math.min(titleMenu.index, Math.max(0, titleMenu.rows.length - 1)));
  };
  const career = createCareer({ settings, setSetting, call, menu: titleMenu, back });
  const titlePages = Object.assign({
    main: { items: [
      { label: 'Singleplayer', page: 'single', hint: 'Set up a race against AI or drive solo.' },
      ...career.mainRows.slice(0, 2),
      ...(SINGLE_PLAYER ? [] : [{ label: 'Multiplayer', page: 'online', hint: 'Host a race or join a server.' }]),
      { ...career.mainRows[2], horizontal: true },
      { label: 'Settings', page: 'settings', horizontal: true, hint: 'Driving, display, sound and controls.' },
    ] },
    single: { title: 'Singleplayer', get items() { return [
      { label: 'Start race', primary: true, run: start, hint: () => lengthNowText() + ' · ' + optionText(startKey()) },
      circuitRow(), carRow, weatherRow(),
      lastLight() ? { label: 'Time of day', detail: () => TIME_OF_DAY.dusk.label, hint: 'Last light races always finish at dusk.' } : { key: 'timeOfDay' },
      { label: 'Race format', page: 'format', detail: lengthNowText, hint: 'Race length, start and tyres.' },
      gridRow, back,
    ]; } },
    format: { title: 'Race format', get items() { return [
      { key: 'raceLength', hint: () => lastLight() ? 'Finish the leader’s lap when time runs out.' : lengthNowText() + ' at ' + circuitOf(settings.circuit).shortName },
      startRow(), { key: 'tyres' }, back,
    ]; } },
    circuits: { title: 'Circuit', start: () => Math.max(0, CIRCUITS.findIndex((c) => c.id === settings.circuit)), get items() { return [
      ...CIRCUITS.map((c) => ({ label: c.name, detail: () => (c.id === settings.circuit ? 'Selected' : ''), hint: [c.officialLength && km(c.officialLength), lapsText(c.laps) + ' standard'].filter(Boolean).join(' · '), run: () => {
        if (c.id !== settings.circuit) setSetting('circuit', c.id);
        titleMenu.back();
      } })),
      back,
    ]; } },
    conditions: { title: 'Conditions', get items() { return [weatherRow(), roomRow('timeOfDay'), back]; } },
    grid: { title: 'Grid & rivals', get items() { return [
      roomRow('gridSize'), roomRow('grid'), roomRow('difficulty'), roomRow('field'),
      ...(lobbyView.connected ? [startRow(), roomRow('contact')] : []), back,
    ]; } },
    start: { title: 'Start', get items() {
      const sk = startKey(), allowLM = sk === 'startLM';
      const choices = [
        ['rolling', 'Rolling start', 'A run-up to the line at pace.'],
        ['standing', 'Standing start', 'The race begins from a standstill on the grid.'],
        ['formation', 'Formation lap', 'Follow the field for a lap before the start.'],
        ['lemans', 'Le Mans start', allowLM
          ? 'Sprint across the track and climb into the car.'
          : 'Requires a Le Mans Hypercar field.'],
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
  }, career.pages, subPages);
  function resume() { ui.showHud(); call('onResume'); }
  function pause() { if (ui.screen !== 'hud') return; ui.showPause(); call('onPause'); }
  const pausePages = Object.assign({
    // (a network race runs on behind the menu, and cannot be restarted from here)
    main: { onBack: resume, get items() { return [
      { label: 'Resume', primary: true, run: resume, hint: ui.online ? 'The race goes on: the AI drives your car while this menu is open.' : '' },
      ...(ui.online ? [] : [{ label: 'Restart race', run: () => call('onRestart'), hint: 'Return to the start.' }]),
      { label: 'Settings', page: 'settings', hint: 'Changes apply immediately.' },
      { label: ui.online ? 'Leave race' : 'Quit to title', run: () => call('onQuit'), hint: ui.online ? 'Disconnect: the server’s AI drives your car home.' : '' },
    ]; } },
  }, subPages);
  let shown = null;            // the results on screen (ui.showResults)
  const resultsPages = { main: { get items() {
    if (ui.online) return [{ label: 'Back to lobby', primary: true, run: () => call('onQuit') }];
    // (qualifying: on to the race from the place the lap earned, or the lap again)
    if (shown?.qualifying) return [
      { label: 'Start the race', primary: true, run: career.raceRound, hint: 'You start P' + shown.qualifying.place + ' of ' + shown.qualifying.cars + '.' },
      { label: 'Qualify again', run: () => call('onRestart'), hint: 'The new lap replaces this one, quicker or not.' },
      { label: 'Back to title', run: () => call('onQuit') },
    ];
    // (a season's round is raced once: on from it to the season's page, for the next round or the final tables; round:
    // the season's round this was, known before what it paid is entered)
    const round = shown?.round;
    return [
      round ? { label: round.index + 1 >= round.rounds ? 'Season review' : 'Next round', primary: true, run: () => { call('onQuit'); titleMenu.enter('season'); } }
        : { label: shown?.trial ? 'Another lap' : 'Race again', primary: true, run: () => call('onRestart') },
      { label: 'Back to title', run: () => call('onQuit') },
    ];
  } } };

  // ---------------------------------------------------------------- HUD state
  const S = {
    unitK: 3.6, speed: -1, rpm: -1, gear: null, lit: -1, shift: false, thr: -1, brk: -1,
    phase: '', lap: -1, place: 0, freezeUntil: 0, clock: '', delta: '', deltaCls: '',
    t30: 0, t20: 0, t10: 0, t4: 0, t1: 0, hyb: -1, hybTxt: '', hybCls: '', aero: '', aeroM: '', driveLayout: '',
    tc: null, abs: null, warn: false, reset: false, stuck: 0, lastNow: 0,
    cars: '', lapTxt: '', lapsTxt: '', lapLab: '', ga: '', gb: '', last: NOLAP, best: NOLAP, raceTime: '', corner: '', form: '', formBig: null,
    msgHold: 0, msgQ: 0, greenAnim: null, startLights: -1, startOn: false, lastSnap: null,
  };
  const minimap = createMinimap(R.map);
  const drawAnyMap = (s, now) => minimap.draw(settings.hudMap, s, now);
  const setText = (node, key, str) => { if (S[key] !== str) { S[key] = str; node.textContent = str; } };
  // a gap as the tower writes it, without its sign (the strip's arrows say ahead or behind)
  const gapAbs = (g) => { const t = fmtGap(Math.abs(g), 3); return t.charAt(0) === '+' ? t.slice(1) : t; };
  // a timed race once its time is up: the leader's lap is the last, and so is everyone's who has the flag out
  const timeUpText = (s) => (s.flagged || s.place === 1 ? 'Final lap' : 'Time up');

  function resetHud() {
    S.phase = ''; S.lap = -1; S.place = 0; S.twInit = false; S.twMe = 0; S.twPl = {}; S.twMk = {}; S.freezeUntil = 0; S.stuck = 0; S.t20 = S.t10 = S.t4 = S.t1 = 0;
    S.gear = null; S.lit = -1; S.startLights = -1; S.startOn = false; S.tyOn = null; S.tyC = ''; minimap.reset();
    R.clock.classList.remove('pb');
    R.warn.classList.remove('on'); R.reset.classList.remove('on'); R.form.classList.remove('on');
    R.startLights.classList.remove('on');
    for (const el0 of startLampEls) el0.classList.remove('lit');
    S.warn = false; S.reset = false;
    trThr.fill(0); trBrk.fill(0);
    stopBanner(banners.hud);
    clearTimeout(S.msgQ); S.msgHold = 0;
    if (S.greenAnim) { S.greenAnim.cancel(); S.greenAnim = null; }
  }

  // ---------------------------------------------------------------- pedal trace
  // Throttle (line) and brake (filled) over the last five seconds, newest at the right.
  const TRACE_BRK = '255,110,100', TRACE_THR = '98,230,160';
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
    const top = 5 * dpr, bot = h - 5 * dpr, y = (v) => bot - v * (bot - top), x = (k) => (k / (N - 1)) * w;
    if (w !== trace.w || h !== trace.h) {
      trace.w = R.trace.width = w; trace.h = R.trace.height = h; trace.ctx = R.trace.getContext('2d');
      // each lane's fill fades down to nothing at the bottom
      const fill = (rgb) => { const g = trace.ctx.createLinearGradient(0, top, 0, bot); g.addColorStop(0, 'rgba(' + rgb + ',.1)'); g.addColorStop(1, 'rgba(' + rgb + ',0)'); return g; };
      trace.fillBrk = fill(TRACE_BRK); trace.fillThr = fill(TRACE_THR);
    }
    const c = trace.ctx, N = TRACE_N, head = trace.head, line = Math.max(1, Math.round(dpr));
    c.clearRect(0, 0, w, h);
    c.fillStyle = 'rgba(243,239,232,.07)';
    for (let g = 0; g <= 2; g++) c.fillRect(0, Math.round(y(g / 2)) - (g === 0 ? 0 : line), w, line);     // 0, 50, 100 %
    const lane = (buf, rgb, fill) => {
      c.beginPath(); c.moveTo(0, bot);
      for (let k = 0; k < N; k++) c.lineTo(x(k), y(buf[(head + k) % N]));
      c.lineTo(w, bot); c.closePath();
      c.fillStyle = fill; c.fill();
      c.beginPath();
      let pen = false;
      for (let k = 0; k < N; k++) {
        const v = buf[(head + k) % N], on = v > 0.004 || (k + 1 < N && buf[(head + k + 1) % N] > 0.004) || (k > 0 && buf[(head + k - 1) % N] > 0.004);
        if (!on) { pen = false; continue; }
        if (pen) c.lineTo(x(k), y(v)); else { c.moveTo(x(k), y(v)); pen = true; }
      }
      c.lineJoin = c.lineCap = 'round'; c.lineWidth = 1.6 * dpr; c.strokeStyle = 'rgb(' + rgb + ')'; c.stroke();
    };
    lane(trBrk, TRACE_BRK, trace.fillBrk);
    lane(trThr, TRACE_THR, trace.fillThr);
  }

  // ---------------------------------------------------------------- minimap
  ui.setTrack = (track) => {
    minimap.setTrack(track);
    R.inMap.innerHTML = minimap.trackSvg();
    R.titlePlan.innerHTML = courseSvg(track, false);
  };

  // ---------------------------------------------------------------- banners
  const MSG_ICONS = {
    up: '<path d="M5 12l7-7 7 7M5 19.5l7-7 7 7"/>',
    time: '<circle cx="12" cy="14" r="7.2"/><path d="M12 14v-4M9.6 3h4.8M12 3v3.8"/>',
    warn: '<path d="M12 4l9 15.5H3zM12 10v4.5M12 17.3v.1"/>',
    flag: '<path d="M5.5 21V4M5.5 4.6c4.6-2.2 8 2.2 13 0v8.6c-5 2.2-8.4-2.2-13 0"/>',
    radio: '<path d="M4.5 14.5v-2.2a7.5 7.5 0 0 1 15 0v2.2M4.5 14h2.6v5.2H6a1.5 1.5 0 0 1-1.5-1.5zM19.5 14h-2.6v5.2H18a1.5 1.5 0 0 0 1.5-1.5z"/>',
  };
  const MSG_KIND_ICON = { good: 'up', best: 'time', warn: 'warn' };
  // one banner slot in the HUD (also shown under the pause menu), and a toast over every other screen
  const banner = (box, ic, txt) => ({ box, ic, txt, icon: '', anim: null, timer: 0, shown: null, until: 0 });
  const banners = { hud: banner(R.msg, R.msgIc, R.msgTxt), toast: banner(R.toast, R.toastIc, R.toastTxt) };
  function stopBanner(m) {
    if (m.anim) { m.anim.cancel(); m.anim = null; }
    clearTimeout(m.timer); m.box.style.opacity = ''; m.until = 0;
  }
  ui.message = (text, kind, seconds, icon) => {
    const onHud = ui.screen === 'hud' || ui.screen === 'pause', m = onHud ? banners.hud : banners.toast;
    // a flag banner (final lap, chequered flag) holds the HUD slot for a moment: what comes next waits for it
    if (onHud) {
      const now = performance.now();
      if (kind !== 'flag' && S.msgHold > now) {
        clearTimeout(S.msgQ);
        S.msgQ = setTimeout(() => ui.message(text, kind, seconds, icon), S.msgHold - now);
        return;
      }
      if (kind === 'flag') S.msgHold = now + 1500;
    }
    m.box.dataset.kind = kind || 'info';
    m.box.dataset.icon = icon || '';
    m.txt.textContent = text;
    const ic = MSG_ICONS[icon === undefined ? MSG_KIND_ICON[kind] : icon] || '';
    if (ic !== m.icon) { m.icon = ic; m.ic.innerHTML = ic ? '<svg viewBox="0 0 24 24" aria-hidden="true">' + ic + '</svg>' : ''; }
    const dur = Math.max(0.8, seconds || 3) * 1000;
    stopBanner(m);
    m.shown = [text, kind, icon]; m.until = performance.now() + dur;
    if (reduce || !m.box.animate) {
      m.box.style.opacity = '1';
      m.timer = setTimeout(() => { m.box.style.opacity = ''; }, dur);
      return;
    }
    const a = Math.min(0.2, 260 / dur), b = 1 - Math.min(0.25, 380 / dur);
    m.anim = m.box.animate([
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
    const meGap = me >= 0 ? st[me].gap : 0, racing = s.phase === 'racing' || s.phase === 'finished';
    // a place gained or lost marks the driver for a few seconds (an arrow in the row, the number in its colour)
    const tNow = S.t4, places = S.twPl || (S.twPl = {}), marks = S.twMk || (S.twMk = {});
    for (let i = 0; i < n; i++) {
      const e = st[i], id = e.id, pl = e.place, old = places[id];
      if (racing && S.twInit && old && old !== pl) marks[id] = { cls: pl < old ? ' gain' : ' loss', until: tNow + 1800 };
      places[id] = pl;
    }
    // where each driver's row was, so the rows can slide to their new slot when the order changes
    let was = null, meRow = null;
    if (racing && S.twInit && !reduce && tower[0].row.animate) { was = {}; for (let k = 0; k < TOWER_ROWS; k++) if (tower[k].vOn) was[tower[k].vId] = k; }
    for (let k = 0; k < TOWER_ROWS; k++) {
      const row = tower[k], idx = k === 0 ? 0 : start + k - 1, e = idx < n ? st[idx] : null;
      const on = !!e, id = e ? e.id : null;
      if (row.vOn !== on) { row.vOn = on; row.row.style.visibility = on ? '' : 'hidden'; }
      row.vId = id;
      if (e && e.isPlayer) meRow = row;
      const mk = e ? marks[id] : null;
      const cls = !e ? 'tw-row' : 'tw-row' + (e.isPlayer ? ' me' : '') + (k === 0 && start > 1 ? ' sep' : '') + (mk && tNow < mk.until ? mk.cls : '');
      if (row.vCls !== cls) { row.vCls = cls; row.row.className = cls; }
      if (!e) continue;
      const pl = String(e.place);
      if (row.vPl !== pl) { row.vPl = pl; row.pl.textContent = pl; }
      if (row.vCd !== e.code) { row.vCd = e.code; row.cd.textContent = e.code; }
      if (row.vC !== e.color) { row.vC = e.color; row.cb.style.setProperty('--c', e.color || '#8a8f9c'); }
      // (a race on tyres that wear: the compound each driver is on, as a letter in its colour)
      const tyre = e.tyre || '';
      if (row.vT !== tyre) { row.vT = tyre; if (tyre) row.cd.dataset.t = tyre; else delete row.cd.dataset.t; }
      const gp = racing && !e.isPlayer ? fmtGap(e.gap - meGap, 3) : '';
      if (row.vGp !== gp) { row.vGp = gp; row.gp.textContent = gp; }
    }
    const mp = me >= 0 ? st[me].place : 0;
    if (was) {
      let rh = 0;
      for (let k = 0; k < TOWER_ROWS; k++) {
        const row = tower[k], j = row.vOn ? was[row.vId] : k;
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
    const sh = !!s.shift;
    if (sh !== S.shift) { S.shift = sh; R.drive.classList.toggle('shift', sh); }
    const v = Math.round(s.speed * S.unitK);
    if (v !== S.speed) { S.speed = v; R.speed.textContent = v; }
    if (s.gear !== S.gear) {
      if (S.gear != null && !reduce) { const cl = R.gear.classList; cl.remove('pop'); void R.gear.offsetWidth; cl.add('pop'); }
      S.gear = s.gear; R.gear.textContent = gearText(s.gear);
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
        if (s.lap === s.laps && s.laps > 1 && s.phase === 'racing' && !(s.timeLeft >= 0)) ui.message('Final lap', 'flag', 3.5);   // (a timed race: main.js)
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
      // F1: Overtake armed (ice) / deploying the extra 100 kW (white, pulsing) replaces the store's name
      const ot = s.isF1 ? s.overtake | 0 : 0;
      setText(R.hybTxt, 'hybTxt', (ot ? 'Overtake' : s.energyName || 'Hybrid') + ' ' + e + '%');
      const hybCls = ot === 2 || (!s.isF1 && s.boostActive) ? 'dep' : s.regen ? 'gen' : ot === 1 ? 'ot' : e < 15 ? 'low' : '';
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
        setText(R.formTitle, 'formT', s.standingStart || s.start === 'formation' ? 'Formation lap' : 'Rolling start');
        setText(R.formHint, 'formH', s.standingStart ? 'Follow the field back to the grid' : 'Hold position until the line');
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
      // (a timed race counts its time down, not its laps: when it is up, the lap the leader is on is the last)
      const timed = s.timeLeft >= 0 && !beforeStart, left = timed && s.timeLeft > 0;
      setText(R.lapLab, 'lapLab', formation ? 'Formation' : beforeStart ? 'Grid' : left ? 'Light left' : timed ? timeUpText(s) : 'Lap');
      setText(R.lap, 'lapTxt', beforeStart || (timed && !left) ? '' : left ? fmtClock(Math.ceil(s.timeLeft)) : String(clamp(s.lap || 1, 1, s.laps || 1)));
      setText(R.laps, 'lapsTxt', beforeStart || timed ? '' : '/' + (s.laps || 1));
      setText(R.ga, 'ga', s.gapAhead && !beforeStart ? (s.gapAhead.code || s.gapAhead.name) + ' ' + gapAbs(s.gapAhead.gap) : DASH);
      setText(R.gb, 'gb', s.gapBehind && !beforeStart ? (s.gapBehind.code || s.gapBehind.name) + ' ' + gapAbs(s.gapBehind.gap) : DASH);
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
      setText(R.aeroTxt, 'aero', (s.aeroNames || AERO_NAMES)[am] || am);
      if (!!s.tc !== S.tc) { S.tc = !!s.tc; R.tc.classList.toggle('on', S.tc); }
      if (!!s.abs !== S.abs) { S.abs = !!s.abs; R.abs.classList.toggle('on', S.abs); }
      // the tyres (a race on tyres that wear): the compound, and for each tyre a bar of the tread left, in blue while
      // it is below its temperature window and amber above it; outlined in red once the tread is nearly gone
      const ty = s.tyres;
      if (!!ty !== S.tyOn) { S.tyOn = !!ty; R.tyres.hidden = !ty; }
      if (ty) {
        if (ty.code !== S.tyC) { S.tyC = ty.code; R.tyC.textContent = ty.code; R.tyC.dataset.t = ty.code; R.tyName.textContent = ty.name; }
        for (let i = 0; i < 4; i++) {
          const c = tyreEls[i], pct = Math.round(clamp(ty.tread[i], 0, 1) * 20) * 5, cls = (ty.state[i] < 0 ? 'cold' : ty.state[i] > 0 ? 'hot' : '') + (ty.tread[i] < 0.3 ? ' low' : '');
          if (c.vP !== pct) { c.vP = pct; c.n.style.setProperty('--t', pct + '%'); }
          if (c.vCls !== cls) { c.vCls = cls; c.n.className = cls; }
        }
      }
      // out of the circuit (beyond the barriers): the seconds left to rejoin before the car is put back
      const out = !!s.outside && s.phase === 'racing', warn = out || (!!s.wrongWay && s.phase === 'racing');
      if (warn) setText(R.warn, 'warnTxt', out ? 'Rejoin the circuit · ' + Math.ceil(s.outLeft || 0) : 'Wrong way');
      if (warn !== S.warn) { S.warn = warn; R.warn.classList.toggle('on', warn); }
      // stranded: off the road, pointing the wrong way or stationary for a few seconds -> offer the reset
      // (not while the driver runs to the car at a Le Mans start)
      const bad = s.phase === 'racing' && !s.boarding && (s.offTrack || s.wrongWay || s.speed < 3);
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

  // One HUD update per drawn race frame. Count intervals in wall time so
  // slow frames, missed display ticks and simulation clamping cannot inflate it.
  let rateStart = null, frameCount = 0;
  ui.update = (s, width, height) => {
    if (ui.screen !== 'hud' || !s) return;
    const now = performance.now();
    if (settings.showFps && width && height) {
      if (rateStart === null) { rateStart = now; frameCount = 0; }
      else frameCount++;
      if (now - rateStart >= 1000) {
        setText(R.fps, 'fps', String(Math.round(frameCount * 1000 / (now - rateStart))));
        setText(R.sceneSize, 'sceneSize', width + '×' + height);
        R.rate.hidden = false;
        rateStart = now;
        frameCount = 0;
      }
    } else if (rateStart !== null) {
      rateStart = null;
      R.rate.hidden = true;
    }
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
    if (sc === 'boot') { drawAlps(R.sky); return; }
    if (sc !== 'error' && sc !== 'pause' && sc !== 'results') return;
    const key = topo.clientWidth + 'x' + topo.clientHeight;
    if (key !== topoKey) { topoKey = key; drawTopo(topo); }
  }
  function setScreen(name) {
    rateStart = null; R.rate.hidden = true;
    if (name !== 'hud') for (const reset of resetPads) reset();
    // (a toast still up when the HUD comes in, such as 'All drivers ready' over the intro, carries on in its banner)
    const toHud = name === 'hud' || name === 'pause', t = banners.toast, left = (t.until - performance.now()) / 1000;
    if (toHud) stopBanner(t); else clearTimeout(S.msgQ);
    ui.screen = name;
    ag.dataset.screen = name;
    secs.title.inert = name !== 'title';
    for (const k in secs) secs[k].classList.toggle('on', k === name || (k === 'hud' && name === 'pause'));
    if (toHud && left > 0.3) ui.message(t.shown[0], t.shown[1], left, t.shown[2]);
    refreshTopo();
  }
  ui.loadingTrack = (track, length) => {
    R.bootPlan.innerHTML = courseSvg(track, true);
    R.bootStats.textContent = km(length) + '  /  ' + (track.sectorMarks.length + 1) + ' sectors';
  };
  ui.setLoading = (p, label, sub) => {
    p = clamp(p || 0, 0, 1);
    if (sub != null && sub !== R.bootSub.textContent) {
      R.bootSub.textContent = sub;
      R.bootPlan.replaceChildren();
      R.bootStats.textContent = '';
    }
    R.bootPlan.style.setProperty('--loaded', p.toFixed(3));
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
  // The session summary is independent of pointer focus.
  let titleInfo = {};
  function titleTag() {
    const i = titleInfo;
    const when = lastLight() ? 'dusk' : settings.timeOfDay;
    const length = lobbyView.connected ? lapsText(i.laps || 3) : lengthNowText();
    R.tag.replaceChildren(el('b', '', i.circuit || minimap.track.name),
      el('span', '', [km(i.length || minimap.track.length), length, carsText(raceCars())].join('  ·  ')),
      el('span', '', conditionsText(when, settings.weather)));
  }
  ui.showTitle = (info) => {
    info = titleInfo = info || {};
    titleTag();
    // (lobby: back from a network race, on the lobby page it left, or else on the lobby one level down from main)
    const keep = titleMenu.pages === titlePages && (info.keepMenu || (info.lobby && LOBBY_PAGES.includes(titleMenu.page)));
    if (keep) titleMenu.show(titleMenu.page, titleMenu.index);
    else {
      titleMenu.open(titlePages, 'main');
      if (info.lobby) titleMenu.enter('online');
      else if (info.focus) {
        const i = typeof info.focus === 'number' ? info.focus : titleMenu.rows.findIndex(r => r.item.page === info.focus);
        if (i >= 0) titleMenu.focus(i);
      }
    }
    setScreen('title');
  };
  ui.showIntro = (info) => {
    info = info || {};
    const laps = info.laps || 3, len = info.length || minimap.track.length, grid = info.grid || settings.grid;
    const tod = info.timeOfDay || settings.timeOfDay, wx = info.weather || settings.weather;
    R.inKick.textContent = info.kicker || kickerText(tod);
    R.inName.textContent = info.circuit || minimap.track.name;
    R.inFacts.textContent = '';
    // qualifying: the laps to beat; a time trial: the medal times, the next one to earn marked; a race: its length,
    // the field and the grid slot
    if (info.quali) info.quali.forEach((q, i) => addStat(R.inFacts, q.label, fmtLap(q.time), i ? '' : 'me', q.code));
    else if (info.medals) info.medals.forEach((t, i) => addStat(R.inFacts, MEDALS[i][0], fmtLap(t), i === (info.medal ?? -1) + 1 ? 'me' : ''));
    else {
      if (info.duration) { addStat(R.inFacts, 'Race time', fmtClock(info.duration)); addStat(R.inFacts, 'Finish', 'Last light'); }
      else { addStat(R.inFacts, 'Laps', String(laps)); addStat(R.inFacts, 'Distance', (laps * len / 1000).toFixed(1) + ' km'); }
      addStat(R.inFacts, 'Field', carsText(info.cars || 20));
      addStat(R.inFacts, 'You start', 'P' + grid, 'me');
    }
    placeSun(introSun, introSunT(tod));
    R.inCond.textContent = conditionsText(tod, wx) + (info.tyres ? ' · ' + info.tyres + ' tyres' : '');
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
    R.formSkip.hidden = ui.online && !lobbyView.isHost;      // (in a network race only the host can skip)
    setScreen('hud');
  };
  ui.showPause = () => {
    const s = S.lastSnap;
    const lap = !s ? '' : s.timeLeft > 0 ? fmtClock(Math.ceil(s.timeLeft)) + ' left' : s.timeLeft === 0 ? timeUpText(s) : 'Lap ' + clamp(s.lap || 1, 1, s.laps || 1) + '/' + (s.laps || 1);
    R.psSub.textContent = s && s.phase !== 'formation' ? lap + ' · P' + (s.place || DASH) : minimap.track.name;
    pauseMenu.open(pausePages, 'main');
    setScreen('pause');
  };
  // results: the page shows resultsView (settings.js) with the career's part (career.js: a time trial's medal and
  // targets, a season round's points, what the driver's card gained), writing only what differs from what it shows
  // already, so a refresh while cars are still coming home leaves the menu, its focus and the table's scroll as they are
  const rsRows = [];
  function fillResults(r) {
    r = shown = r || {};
    const v = resultsView(r, speedScale(), settings.units === 'mph' ? 'MPH' : 'KM/H', career.results(r)), stats = JSON.stringify(v.stats);
    R.rsPlace.parentNode.hidden = !v.placeShown;            // (a time trial has a medal, not a place)
    setText(R.rsPlace, 'rsPlace', v.place); setText(R.rsOf, 'rsOf', v.of); setText(R.rsHead, 'rsHead', v.head);
    setText(R.rsNote, 'rsNote', v.note); R.rsNote.hidden = !v.note;
    if (S.rsStats !== stats) { S.rsStats = stats; R.rsStats.textContent = ''; for (const st of v.stats) addStat(R.rsStats, st[0], st[1], st[2], st[3]); }
    let meRow = null;
    for (let i = 0; i < v.rows.length; i++) {
      const e = v.rows[i];
      let row = rsRows[i];
      if (!row) {
        row = rsRows[i] = { row: el('div'), pl: el('span', 'pl'), cb: el('span', 'cb'), cd: el('span', 'cd'), nm: el('span', 'nm'), tm: el('span', 'tm'), bl: el('span'), tt: el('span', 'tt'), v: {} };
        row.row.append(row.pl, row.cb, row.cd, row.nm, row.tm, row.bl, row.tt);
        R.rsRows.append(row.row);
      }
      const was = row.v;
      if (was.cls !== e.cls) row.row.className = e.cls;
      if (was.pos !== e.pos) row.pl.textContent = e.pos;
      if (was.color !== e.color) row.cb.style.setProperty('--c', e.color);
      if (was.code !== e.code) row.cd.textContent = e.code;
      if (was.name !== e.name) row.nm.textContent = e.name;
      if (was.tyre !== e.tyre) { if (e.tyre) row.nm.dataset.t = e.tyre; else delete row.nm.dataset.t; }      // (the compound each driver ran)
      if (was.team !== e.team) row.tm.textContent = e.team;
      if (was.bestCls !== e.bestCls) row.bl.className = e.bestCls;
      if (was.best !== e.best) row.bl.textContent = e.best;
      if (was.time !== e.time) row.tt.textContent = e.time;
      row.v = e;
      if (e.me) meRow = row.row;
    }
    while (rsRows.length > v.rows.length) rsRows.pop().row.remove();
    return meRow;
  }
  ui.showResults = (r) => {
    const meRow = fillResults(r);
    R.rsRows.scrollTop = 0;
    resultsMenu.guard.arm(performance.now());
    resultsMenu.open(resultsPages, 'main');
    setScreen('results');
    if (meRow) {
      const a = meRow.getBoundingClientRect(), b = R.rsRows.getBoundingClientRect();
      if (a.bottom > b.bottom) R.rsRows.scrollTop += a.bottom - b.bottom + a.height * 2;
    }
  };
  // the classification moved on behind the results (cars coming home): the page follows it
  ui.updateResults = (r) => { if (ui.screen === 'results') fillResults(r); };

  // ---------------------------------------------------------------- input
  function skipIntro() { call('onSkipIntro'); }
  // key, repeat: the keydown behind it (none from a gamepad)
  ui.nav = (a, key, repeat) => {
    const sc = ui.screen;
    if (a === 'pause') { if (sc === 'hud') pause(); else if (sc === 'pause') resume(); return; }
    if (sc === 'intro') { if (a === 'accept' || a === 'back') skipIntro(); return; }
    const m = sc === 'title' ? titleMenu : sc === 'pause' ? pauseMenu : sc === 'results' ? resultsMenu : null;
    if (m) m.nav(a, key, repeat);
  };
  function onKey(e) {
    if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
    const sc = ui.screen, k = e.code;
    // typing a name or a server address: Enter leaves the field (and connects from it), Up/Down leave it for the
    // menu, Escape only leaves it; other keys are the field's
    if (e.target?.tagName === 'INPUT') {
      if (k === 'Enter' || k === 'NumpadEnter') {
        e.target.blur(); e.preventDefault();
        if (sc === 'title' && titleMenu.page === 'online' && !lobbyView.connected) connect();
        return;
      }
      if (k !== 'ArrowUp' && k !== 'ArrowDown' && k !== 'Escape') return;
      e.target.blur();
      if (k === 'Escape') { e.preventDefault(); return; }
    }
    if (e.target?.closest?.('.ag-model-credits a') && (k === 'Enter' || k === 'NumpadEnter')) return;
    if (sc === 'title' || sc === 'pause' || sc === 'results') {
      const a = sc === 'pause' && k === 'KeyP' ? 'pause' : KEYNAV[k];
      if (!a) return;
      if (!(e.repeat && (a === 'accept' || a === 'back' || a === 'pause'))) ui.nav(a, k, e.repeat);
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

export { AID_KEYS, ASSIST_KEYS, assistsOf, fmtLap, jumpStartText, createUI };
