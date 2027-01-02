// The page over the picture: the title and its menus, loading, the intro, the pause, the results, the banner, the keys and
// the touch pads. It is built once; screens are sections that fade. The HUD is hud.js, the garage and the track selector
// browse.js, the season, the time trial and the driver career.js, Multiplayer lobby.js.
// createUI(root, handlers) -> { settings, screen, page, online, touch, onboard, setLoading, loadingTrack, showError, setTrack,
//   showTitle, showFilm, filmReady, filmOut, showIntro, showHud, showPause, showResults, updateResults, showLobby,
//   wipe, look, update, message, nav, setSetting, restrictSetting, setNetStats }
import { UI_CSS } from './styles.js';
import { ICONS, wordmark, titleHtml, bootHtml, courseSvg, drawAlps } from './front.js';
import { createOnboard } from './onboard.js';
import { AID_KEYS, assistsOf, circuitOf, lapsText, raceLength, lengthText, carsText, conditionsText, kickerText, introSunT, MENU_CARS, SETTINGS_SCHEMA, el, addStat, UNITS, km3, fmtLap, fmtClock, resultsView, validSetting, loadSettings, saveSettings } from './settings.js';
import { DIAL_SVG, placeSun, buildLegend, navGuard, createMenu } from './menu.js';
import { hudHtml, createHud } from './hud.js';
import { createCareer } from './career.js';
import { createLobby } from './lobby.js';
import { browseHtml, createBrowse } from './browse.js';
import { createGarage } from './garage.js';
import { createTracks } from './tracks.js';
import { startSetting } from '../game/game.js';
import { className } from '../game/carfacts.js';
import { MEDALS } from '../game/profile.js';
import { clamp, mod } from '../core/math.js';
import { TIME_OF_DAY } from '../core/sun.js';
import { CIRCUITS } from '../world/circuits/index.js';
import { circuitShape } from '../world/circuits/shape.js';
import { AID_PRESETS, aidsPreset } from '../sim/aids.js';
import { DRIVER_BODY } from '../world/people/driverbody.js';

// a single-player build (tools/build.mjs --single-player) has no Multiplayer
// eslint-disable-next-line no-undef
const SINGLE_PLAYER = typeof __SINGLE_PLAYER !== 'undefined' && __SINGLE_PLAYER === true;

const skip = (name) => `<div class="ag-skip ag-prompt ag-cap" data-r="${name}" role="button" tabindex="0"><kbd>Enter</kbd><kbd class="pad">A</kbd>Skip</div>`;
// The race's card, its parts under names that begin with `at` (fillCard)
const cardHtml = (at) => `<p class="ag-kick" data-r="${at}Kick"></p><h1 class="ag-name" data-r="${at}Name"></h1><div class="in-facts" data-r="${at}Facts"></div><div class="in-cond">${DIAL_SVG}<span data-r="${at}Cond"></span></div>`;
const pageHtml = `${hudHtml}
  <div class="ag-scrim"></div>
  ${bootHtml}
  <section class="ag-sec ag-error" role="alert"><div class="bt-sky" aria-hidden="true"><canvas></canvas></div>${wordmark}<div class="bt-course"><div class="bt-copy"><h1 class="ag-name" data-r="errT"></h1><p data-r="errD"></p></div></div></section>
  ${titleHtml}
  ${browseHtml}
  <section class="ag-sec ag-film" aria-label="Leaving the garage"><div class="in-card">${cardHtml('fm')}
    <div class="fm-foot"><div class="fm-load" data-r="fmLoad" role="progressbar" aria-label="Loading"><div class="ap-plan" data-r="fmPlan"></div><span data-r="fmLab"></span></div>${skip('fmSkip')}</div></div></section>
  <section class="ag-sec ag-intro"><div class="in-card">${cardHtml('in')}${skip('inSkip')}</div><div class="in-map" data-r="inMap"></div></section>
  <section class="ag-sec ag-pause" role="dialog" aria-modal="true" aria-label="Paused"><div class="ap-content"><div class="ag-menu" data-r="pauseMenu"></div><p class="ag-hint" data-r="pauseHint"></p></div></section>
  <section class="ag-sec ag-results" role="dialog" aria-modal="true" aria-label="Race results"><div class="rs-wrap">
    <div class="rs-side"><div class="rs-top"><div class="rs-place" data-r="rsPlaced"><span class="p">P</span><b class="n" data-r="rsPlace"></b><span class="of" data-r="rsOf"></span></div><h1 class="ag-mhead" data-r="rsHead"></h1></div>
      <div class="rs-stats" data-r="rsStats"></div><p class="ag-note" data-r="rsNote" hidden></p><div class="ag-menu" data-r="resultsMenu"></div></div>
    <div class="rs-table"><div class="rs-row hd"><span class="pl">Pos</span><span class="mv"></span><span></span><span>Car</span><span>Driver</span><span class="tm">Team</span><span class="bl">Best lap</span><span class="tt">Time</span></div><div class="rs-scroll" data-r="rsRows"></div></div></div></section>
  <div class="ag-over"><div class="hud-msg" data-r="msg"><i data-r="msgIc"></i><span data-r="msgTxt"></span></div></div>
  <div class="ag-cover" data-r="cover" aria-hidden="true"></div>
  <div class="ag-over ag-touch"><div class="tc-pad tc-steer" data-r="tSteer"><i data-r="tMark"></i></div><div class="tc-pad tc-brk" data-r="tBrk">BRAKE</div><div class="tc-pad tc-gas" data-r="tGas">GAS</div><div class="tc-pad tc-bst" data-r="tBst">BOOST</div><button type="button" class="tc-pad tc-pause" data-r="tPause" aria-label="Pause">II</button></div>
  <p class="ag-live" data-r="live" aria-live="polite"></p>`;
const SCREENS = ['hud', 'boot', 'error', 'title', 'browse', 'film', 'intro', 'pause', 'results'];

const KEYNAV = {
  ArrowUp: 'up', KeyW: 'up', ArrowDown: 'down', KeyS: 'down', ArrowLeft: 'left', KeyA: 'left', ArrowRight: 'right', KeyD: 'right',
  Enter: 'accept', NumpadEnter: 'accept', Space: 'accept', Escape: 'back', Backspace: 'back', KeyP: 'pause',
};
const FIELD_KEYS = ['Enter', 'NumpadEnter', 'ArrowUp', 'ArrowDown', 'Escape'];      // (what a text field leaves to the menu)

const MSG_ICONS = {
  up: '<path d="M5 12l7-7 7 7M5 19.5l7-7 7 7"/>',
  time: '<circle cx="12" cy="14" r="7.2"/><path d="M12 14v-4M9.6 3h4.8M12 3v3.8"/>',
  warn: '<path d="M12 4l9 15.5H3zM12 10v4.5M12 17.3v.1"/>',
  flag: '<path d="M5.5 21V4M5.5 4.6c4.6-2.2 8 2.2 13 0v8.6c-5 2.2-8.4-2.2-13 0"/>',
  radio: '<path d="M4.5 14.5v-2.2a7.5 7.5 0 0 1 15 0v2.2M4.5 14h2.6v5.2H6a1.5 1.5 0 0 1-1.5-1.5zM19.5 14h-2.6v5.2H18a1.5 1.5 0 0 0 1.5-1.5z"/>',
};
const KIND_ICON = { good: 'up', best: 'time', warn: 'warn' };

const WEATHER_HINTS = {
  clear: 'Dry track and full grip.', drying: 'Follow the dry line for more grip.',
  rain: 'Standing water and spray reduce visibility.', storm: 'Heavy rain, lightning and reduced grip.',
  changeable: 'Passing showers change the racing line.',
};
const STARTS = [
  ['rolling', 'Rolling start', 'A run-up to the line at pace.'],
  ['standing', 'Standing start', 'The race begins from a standstill on the grid.'],
  ['formation', 'Formation lap', 'Follow the field for a lap before the start.'],
  ['lemans', 'Le Mans start', 'Sprint across the track and climb into the car.'],
];
const LOBBY_PAGES = ['online', 'conditions', 'grid', 'start'];

// The circuits' data and the models, with who made them and what was changed
function creditsCard() {
  const box = el('div', 'ag-card text ag-model-credits');
  const link = (text, href) => Object.assign(el('a', '', text), { href, target: '_blank', rel: 'noopener noreferrer' });
  const entry = (...kids) => { const n = el('div', 'credit-model'); n.append(...kids); box.append(n); };
  box.append(el('h3', '', 'Circuits'));
  const sources = Map.groupBy(CIRCUITS.filter((c) => c.credits?.length), (c) => c.credits.join('\n'));
  for (const list of sources.values()) entry(el('strong', '', list.map((c) => c.name).join(' · ')), ...list[0].credits.map((line) => el('span', '', line)));
  box.append(el('h3', '', 'Cars & drivers'));
  for (const item of [...MENU_CARS, DRIVER_BODY]) {
    if (!item.source) continue;                                  // (the game's own cars)
    const by = el('span', '', item.author + ' · ');
    by.append(link(item.licence, item.licenceUrl));
    entry(link(item.name, item.source), by, el('span', '', item.changes));
  }
  return box;
}

function createUI(root, handlers) {
  const call = (name, a, b) => handlers[name](a, b);
  if (!document.getElementById('ag-ui-css')) document.head.append(Object.assign(el('style', '', UI_CSS), { id: 'ag-ui-css' }));
  // (saved: the player's own choices, as stored; settings: what is in force, which a lobby can change for the session)
  const saved = loadSettings(), settings = { ...saved }, restricted = {};
  const ui = { settings, screen: '', online: false, touch: { active: false, steer: 0, throttle: 0, brake: 0, boost: false }, onboard: createOnboard(() => UNITS[settings.units]) };

  const ag = el('div', 'ag'), R = {}, secs = {};
  ag.innerHTML = pageHtml;
  root.append(ag);
  for (const n of ag.querySelectorAll('[data-r]')) R[n.dataset.r] = n;
  for (const k of SCREENS) secs[k] = ag.querySelector('.ag-' + k);

  // ---------------------------------------------------------------- settings
  const optionsFor = (key) => restricted[key] || SETTINGS_SCHEMA[key].options;
  const optionText = (key) => SETTINGS_SCHEMA[key].options.find((o) => o[0] === settings[key])[1];
  const percent = (key) => Math.round(settings[key] * 100) + '%';
  // (Custom is what the four levels make of the preset, not a choice)
  const steps = (key) => { const list = optionsFor(key).filter((o) => o[0] !== 'custom'); return { list, at: list.findIndex((o) => o[0] === settings[key]) }; };
  const rowApi = {
    // a setting as its row shows it: its value in words and, of a range, how far along; whether it is the first or last choice
    show(key) {
      const { range } = SETTINGS_SCHEMA[key], v = settings[key];
      if (range) return { text: percent(key), share: (v - range[0]) / (range[1] - range[0]), first: v <= range[0], last: v >= range[1] };
      const { list, at } = steps(key);
      return { text: optionText(key), first: at === 0, last: at === list.length - 1 };
    },
    step(key, dir, wrap) {
      const { range } = SETTINGS_SCHEMA[key];
      if (range) { ui.setSetting(key, settings[key] + dir * range[2]); return; }
      const { list, at } = steps(key), n = list.length;
      ui.setSetting(key, list[at < 0 ? (dir > 0 ? n - 1 : 0) : wrap ? mod(at + dir, n) : clamp(at + dir, 0, n - 1)][0]);
    },
  };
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
    if (ui.screen === 'title') titleTag();
    call('onSetting', key, value);
    return true;
  }
  // (one setting can change other rows: the page is shown again)
  ui.setSetting = (key, value, persist) => {
    if (!setSetting(key, value, persist)) return;
    if (ui.screen === 'browse') browse.refresh();
    else if (ui.screen === 'title') titleMenu.show(titleMenu.page, titleMenu.index);
    else if (ui.screen === 'pause') pauseMenu.show(pauseMenu.page, pauseMenu.index);
  };
  // Leave out the choices of a setting that cannot work here (the camera views the car model has no eye point for).
  ui.restrictSetting = (key, allowed) => {
    restricted[key] = SETTINGS_SCHEMA[key].options.filter((o) => allowed.includes(o[0])).toSorted((a, b) => allowed.indexOf(a[0]) - allowed.indexOf(b[0]));
    setSetting(key, saved[key], false);
  };

  // ---------------------------------------------------------------- the banner, over every screen
  let fade = null, shownUntil = 0, heldUntil = 0;
  const waiting = [];
  function clearBanner() {
    fade?.cancel(); shownUntil = heldUntil = 0;
    for (const timer of waiting.splice(0)) clearTimeout(timer);
  }
  const inRace = () => ui.screen === 'hud' || ui.screen === 'pause';
  // In a race a flag (final lap, chequered flag) takes the banner at once and holds it for a moment, as does each that had to
  // wait; an engineer's line waits for any banner to end. What would come over 6 s late is stale and dropped.
  // asked: when a message that had to wait was first asked for
  ui.message = (text, kind = 'info', seconds = 3, icon = KIND_ICON[kind], asked = performance.now()) => {
    const now = performance.now(), duration = Math.max(0.8, seconds) * 1000;
    if (inRace()) {
      const free = kind === 'flag' ? 0 : icon === 'radio' ? shownUntil : heldUntil;
      if (free > now) {
        if (free <= asked + 6000) waiting.push(setTimeout(ui.message, free - now, text, kind, seconds, icon, asked));
        return;
      }
      if (kind === 'flag' || asked < now) heldUntil = now + 1500;
    }
    R.msg.dataset.kind = kind; R.msg.dataset.icon = icon ?? '';
    R.msgIc.innerHTML = MSG_ICONS[icon] ? '<svg viewBox="0 0 24 24" aria-hidden="true">' + MSG_ICONS[icon] + '</svg>' : '';
    R.msgTxt.textContent = R.live.textContent = text;
    shownUntil = now + duration;
    fade?.cancel();
    const calm = matchMedia('(prefers-reduced-motion: reduce)').matches, on = { opacity: 1, translate: '0 0', scale: '1 1' };
    fade = R.msg.animate([
      { opacity: 0, translate: calm ? '0 0' : '0 -40%', scale: calm ? '1 1' : '.9 1' }, { ...on, offset: Math.min(0.2, 260 / duration) },
      { ...on, offset: 1 - Math.min(0.25, 380 / duration) }, { opacity: 0, translate: calm ? '0 0' : '0 25%', scale: '1 1' },
    ], { duration, easing: 'ease-out' });
  };

  // ---------------------------------------------------------------- menus
  const hud = createHud(secs.hud, R, { settings, touch: ui.touch, message: ui.message });
  const titleMenu = createMenu(R.titleMenu, R.titleHint, rowApi), pauseMenu = createMenu(R.pauseMenu, R.pauseHint, rowApi), resultsMenu = createMenu(R.resultsMenu, null, rowApi);
  resultsMenu.guard = navGuard();                    // (the results come up mid-drive, with keys and buttons still down)
  const back = { back: true, hint: '' };
  const keys = (...list) => list.map((key) => ({ key }));
  const subPages = {
    settings: { title: 'Settings', items: [
      { label: 'Driving aids', page: 'aids', detail: () => optionText('aids') + ' aids · ' + optionText('autoGears') + ' gears', hint: 'Braking, steering, gears and boost.' },
      { label: 'Camera & HUD', page: 'view', detail: () => optionText('camera') + ' camera · ' + optionText('units'), hint: 'View, track map, radio and units.' },
      { label: 'Graphics', page: 'graphics', detail: () => settings.quality === 'auto' ? 'Auto · ' + optionText('autoFps') + ' target' : optionText('quality') + ' quality · ' + optionText('renderScale') + ' resolution', hint: 'Image quality, resolution and HDR.' },
      { label: 'Sound', page: 'sound', detail: () => 'Master ' + percent('volMaster'), hint: 'Master, engine and effects volume.' },
      { label: 'Controls', page: 'controls', hint: 'Keyboard and gamepad layout.' },
      { label: 'Credits', page: 'credits', hint: 'Circuit data, models and licences.' },
      back,
    ] },
    aids: { title: 'Driving aids', items: [...keys('aids', 'abs', 'tc', 'sc', 'steerHelp', 'autoGears', 'autoBoost'), back] },
    view: { title: 'Camera & HUD', items: [...keys('camera', 'haloInCockpit', 'hudMap', 'engineer', 'units'), back] },
    // (the HDR rows say why HDR output is not on when it was asked for: post.js hdrNote)
    graphics: { title: 'Graphics', get items() { return [{ key: 'quality' },
      { key: 'autoFps', hint: settings.quality === 'auto' ? undefined : 'Choose Auto under Graphics quality to use this target.' },
      ...keys('renderScale', 'showFps', 'motionBlur', 'boardLights'),
      // (the circuit is built anew for it, so not under a session)
      ui.screen === 'pause' ? { label: SETTINGS_SCHEMA.futureBuildings.label, detail: () => optionText('futureBuildings'), hint: 'Change this from the title screen.' } : { key: 'futureBuildings' },
      { key: 'hdr', hint: handlers.hdrNote() || undefined },
      { label: 'HDR calibration', page: 'calibration', hint: 'Set display brightness and white levels.' }, back]; } },
    calibration: { title: 'HDR calibration', get items() {
      const hint = handlers.hdrNote() || !settings.hdr ? 'Enable HDR output to use these controls.' : undefined;
      return [...['hdrPeak', 'hdrPaper', 'hdrSys'].map((key) => ({ key, hint })), back];
    } },
    sound: { title: 'Sound', items: [...keys('volMaster', 'volEngine', 'volEffects'), back] },
    controls: { title: 'Controls', items: [{ key: 'vibration' }, back, { node: buildLegend }] },
    credits: { title: 'Credits', items: [back, { node: creditsCard }] },
  };

  // ---- the race as the menus set it: alone, or in a lobby, where the server owns conditions, grid and start and only the
  // host changes them
  const lobby = createLobby({ call, message: ui.message, menu: titleMenu, back, raceRows, open: () => ui.screen === 'title' });
  const { canSet } = lobby;
  titleMenu.onShow = () => lobby.watch();
  const connected = () => lobby.view.connected;
  // the cars in a single-player race: you, and AI rivals up to the grid size; a lobby's is as large as the room makes it (server/room.mjs _start)
  const soloCars = () => Math.max(1, settings.gridSize);
  const raceCars = () => (connected() ? Math.min(20, Math.max(soloCars(), lobby.players().length)) : soloCars());
  const raceClasses = () => [settings.car, ...lobby.players().map((p) => p.car)].map((id) => MENU_CARS.find((c) => c.id === id)?.class);
  const startKey = () => startSetting(raceClasses(), settings.field === 'mixed', raceCars());       // (which Start setting the race follows)
  // its laps, or a timed race into the dusk, which brings its own time of day (a network race runs the circuit's own laps)
  const lengthNow = () => raceLength(settings.circuit, settings.raceLength);
  const lastLight = () => !connected() && !!lengthNow().duration;
  const lengthNowText = () => (connected() ? lapsText(circuitOf(settings.circuit).laps) : lengthText(settings.circuit, settings.raceLength));
  function start() {
    const cars = soloCars(), grid = Math.min(settings.grid, cars);
    call('onStart', {
      car: settings.car, difficulty: settings.difficulty, grid, playerSlot: grid - 1, cars, weather: settings.weather, timeOfDay: settings.timeOfDay, ...lengthNow(),
      field: settings.field, startF1: settings.startF1, startLM: settings.startLM, assists: assistsOf(settings), settings: { ...settings },
    });
  }
  const roomRow = (key, extra) => (canSet() ? { key, ...extra } : { label: SETTINGS_SCHEMA[key].label, detail: () => optionText(key), hint: 'The host chooses.' });
  const circuitRow = () => (canSet() ? { label: 'Circuit', page: 'circuits', detail: () => circuitOf(settings.circuit).shortName, hint: 'See the circuits and choose one.' } : roomRow('circuit'));
  const car = () => MENU_CARS.find((c) => c.id === settings.car);
  const carRow = { label: 'Car', page: 'garage', detail: () => car().name, hint: () => className(car()) };
  const weatherRow = () => roomRow('weather', { hint: () => WEATHER_HINTS[settings.weather] });
  const gridRow = { label: 'Grid & rivals', page: 'grid', detail: () => (settings.gridSize ? carsText(settings.gridSize) : 'Drivers only') + ' · ' + optionText('grid'), hint: 'Set your position, field and AI pace.' };
  const startRow = () => (canSet() ? { label: 'Start', page: 'start', detail: () => optionText(startKey()), hint: 'Choose how the race begins.' } : roomRow(startKey()));
  function raceRows() {
    return [circuitRow(), carRow, { label: 'Conditions', page: 'conditions', detail: () => optionText('timeOfDay') + ' · ' + optionText('weather'), hint: 'Weather and time of day.' }, gridRow];
  }

  // the garage and the track selector: a screen of their own beside the title menu, which waits where it was
  const browse = createBrowse(secs.browse, R, rowApi, () => { setScreen('title'); titleTag(); titleMenu.show(titleMenu.page, titleMenu.index); });
  const browsePage = (page) => ({ open: () => { setScreen('browse'); browse.open(page); } });
  const garage = createGarage({ settings, setSetting, call });
  // (a time trial is always dry, and a Last light race always at dusk)
  const tracks = createTracks({ settings, setSetting, canSet,
    fixed: (key) => (!canSet() ? optionText(key) : key === 'weather' && titleMenu.page === 'trial' ? 'Clear' : key === 'timeOfDay' && titleMenu.page === 'single' && lastLight() ? TIME_OF_DAY.dusk.label : ''),
    plan: () => R.titlePlan.getBoundingClientRect() });
  Object.defineProperty(ui, 'page', { get: () => browse.page?.name ?? '' });       // (which of the two is open, or '')
  ui.wipe = browse.wipe;
  ui.look = (turn, tilt) => { if (ui.screen === 'browse') browse.page?.turn?.(turn, tilt); };

  const career = createCareer({ settings, setSetting, call, menu: titleMenu, back });
  const [seasonRow, trialRow, driverRow] = career.mainRows;
  const titlePages = {
    main: { items: [
      { label: 'Singleplayer', page: 'single', hint: 'Set up a race against AI or drive solo.' }, seasonRow, trialRow,
      ...(SINGLE_PLAYER ? [] : [{ label: 'Multiplayer', page: 'online', hint: 'Host a race or join a server.' }]),
      { label: 'Garage', page: 'garage', horizontal: true, icon: ICONS.garage, hint: 'See and choose your car.' },
      { label: 'Circuits', page: 'circuits', horizontal: true, icon: ICONS.circuits, hint: 'See and choose the circuit.' },
      { ...driverRow, horizontal: true, icon: ICONS.driver },
      { label: 'Settings', page: 'settings', horizontal: true, icon: ICONS.settings, hint: 'Driving, display, sound and controls.' },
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
    conditions: { title: 'Conditions', get items() { return [weatherRow(), roomRow('timeOfDay'), back]; } },
    grid: { title: 'Grid & rivals', get items() { return [
      roomRow('gridSize'), roomRow('grid'), roomRow('difficulty'), roomRow('field'),
      ...(connected() ? [startRow(), roomRow('contact')] : []), back,
    ]; } },
    start: { title: 'Start', get items() {
      const key = startKey(), noRun = key !== 'startLM' || raceClasses().includes('gt3');
      return [...STARTS.map(([id, label, hint]) => (id === 'lemans' && noRun
        ? { label, disabled: true, hint: 'Requires a Le Mans Hypercar field.', detail: () => 'LMH only' }
        : { label, hint, detail: () => (settings[key] === id ? 'Selected' : ''), run: () => { setSetting(key, id); titleMenu.back(); } })), back];
    } },
    garage: browsePage(garage), circuits: browsePage(tracks), ...lobby.pages, ...career.pages, ...subPages,
  };

  let session = 'Race';        // what the HUD's header calls it: a race, or a lap alone ('Trial', 'Quali')
  function resume() { ui.showHud(); call('onResume'); }
  function pause() { ui.showPause(); call('onPause'); }
  const pausePages = {
    // (a network race runs on behind the menu, and cannot be restarted from here)
    paused: { title: 'Paused', onBack: resume, get items() { return [
      { node: () => el('p', 'ag-card', hud.status()) },
      { label: 'Resume', primary: true, run: resume, hint: ui.online ? 'The race goes on: the AI drives your car while this menu is open.' : '' },
      ...(ui.online ? [] : [{ label: session === 'Race' ? 'Restart race' : 'Restart lap', run: () => call('onRestart'), hint: 'Return to the start.' }]),
      { label: 'Settings', page: 'settings', hint: 'Changes apply immediately.' },
      { label: ui.online ? 'Leave race' : 'Quit to title', run: () => call('onQuit'), hint: ui.online ? 'Disconnect: the server’s AI drives your car home.' : '' },
    ]; } },
    ...subPages,
  };
  let shown = {};              // the results on screen (game.results())
  // (horizontal: in portrait the buttons stand side by side)
  const resultsPages = { after: { get items() {
    const go = (label, run, primary) => ({ label, run, primary, horizontal: true }), quit = go('Back to title', () => call('onQuit'));
    if (ui.online) return [go('Back to lobby', () => call('onQuit'), true)];
    // (qualifying: on to the race from the place the lap earned, or the lap again)
    if (shown.qualifying) return [go('Start the race', career.raceRound, true), go('Qualify again', () => call('onRestart')), quit];
    // (a season's round is raced once: on from it to the season's page, for the next round or the final tables; round:
    // the season's round this was, known before what it paid is entered)
    const { round } = shown;
    if (round) return [go(round.index + 1 >= round.rounds ? 'Season review' : 'Next round', () => { call('onQuit'); titleMenu.enter('season'); }, true), quit];
    return [go(shown.trial ? 'Another lap' : 'Race again', () => call('onRestart'), true), quit];
  } } };

  // ---------------------------------------------------------------- screens
  function refreshSky() {
    const sky = secs[ui.screen]?.querySelector('.bt-sky');
    if (sky) drawAlps(sky.firstChild);
  }
  function setScreen(name) {
    const raced = inRace();
    ui.screen = ag.dataset.screen = name;
    if (ui.reveal && name !== 'title' && name !== 'intro' && name !== 'hud') ui.cover(null);
    if (raced && !inRace()) clearBanner();
    if (name !== 'hud') for (const reset of resetPads) reset();
    if (name !== 'browse') browse.closed();
    secs.title.inert = name !== 'title'; secs.browse.inert = name !== 'browse';
    for (const k of SCREENS) secs[k].classList.toggle('on', k === name || (k === 'hud' && name === 'pause'));
    refreshSky();
  }
  ui.setTrack = (track) => { hud.setTrack(track); R.inMap.innerHTML = courseSvg(track, 'corners'); };
  // shape: world/circuits/shape.js
  ui.loadingTrack = (shape) => {
    R.bootPlan.innerHTML = R.fmPlan.innerHTML = courseSvg(shape, 'progress');
    R.bootStats.textContent = km3(shape.length) + '  /  ' + (shape.sectorMarks.length + 1) + ' sectors';
  };
  // p: 0..1; label: the step under way; sub: what is being loaded, with kind over it
  ui.setLoading = (p, label, sub, kind = 'Loading circuit') => {
    const percent = Math.round(p * 100);
    for (const n of [R.bootPlan, R.fmPlan]) n.style.setProperty('--loaded', p.toFixed(3));
    for (const n of [R.bootProgress, R.fmLoad]) n.setAttribute('aria-valuenow', percent);
    R.bootBar.style.transform = 'scaleX(' + p.toFixed(3) + ')';
    R.bootPct.textContent = percent + '%';
    if (label) R.bootLab.textContent = R.fmLab.textContent = label;
    if (sub && sub !== R.bootSub.textContent) {
      R.bootSub.textContent = sub; R.bootKind.textContent = kind;
      R.bootPlan.replaceChildren();
      R.bootStats.textContent = '';
    }
    if (ui.screen !== 'boot' && ui.screen !== 'film') setScreen('boot');
  };
  // The car on its way out of the garage (main.js goRacing). It can be cut short once the circuit stands.
  // The race's card stands there while its circuit is loaded: that is the time to read it.
  ui.showFilm = (shape, info) => { secs.film.classList.remove('out'); ui.filmReady(false); ui.loadingTrack(shape); fillCard('fm', info); setScreen('film'); };
  ui.filmReady = (ready) => { if (R.fmSkip.hidden !== !ready) { R.fmSkip.hidden = !ready; R.fmLoad.classList.toggle('done', ready); } };
  ui.filmOut = () => secs.film.classList.add('out');          // (its frame opens to the race's before the light has filled the picture)
  // Black over the picture while a race is set up behind it, or the title. kind: 'dark', or null to open
  // Only completed frames of the new scene count. A second switch, a
  // garage departure or an error retires callbacks still on the GPU queue.
  ui.cover = (kind) => {
    if (!kind) { ui.reveal = null; delete R.cover.dataset.kind; return; }
    R.cover.dataset.kind = kind;
    let left = matchMedia('(prefers-reduced-motion: reduce)').matches ? 1 : 2;
    const ready = () => { if (ui.reveal === ready && --left === 0) ui.cover(null); };
    ui.reveal = ready;
  };
  ui.showError = (title, detail) => { R.errT.textContent = title; R.errD.textContent = detail; setScreen('error'); };

  let planned = null;           // the circuit whose plan is drawn there
  function titleTag() {
    const c = circuitOf(settings.circuit), shape = circuitShape(c.id);
    if (planned !== shape) { planned = shape; R.titlePlan.innerHTML = courseSvg(shape); }
    R.tag.replaceChildren(el('b', '', c.name),
      el('span', '', [km3(shape.length), lengthNowText(), carsText(raceCars())].join('  ·  ')),
      el('span', '', conditionsText(lastLight() ? 'dusk' : settings.timeOfDay, settings.weather)));
  }
  // focus: the page whose row is focused; lobby: back from a network race, on the lobby page it left, or else on the lobby
  // (a screen comes first and then its menu: a row can only take the focus where it can be seen)
  ui.showTitle = ({ focus, lobby: toLobby } = {}) => {
    setScreen('title');
    if (toLobby && titleMenu.pages === titlePages && LOBBY_PAGES.includes(titleMenu.page)) titleMenu.show(titleMenu.page, titleMenu.index);
    else {
      titleMenu.open(titlePages);
      if (toLobby) titleMenu.enter('online');
      else if (focus) titleMenu.focus(titleMenu.rows.findIndex((r) => r.item.page === focus));
    }
    titleTag();
  };
  ui.showLobby = (view) => {
    const left = connected() && !view.connected;
    lobby.view = view;
    browse.refresh();
    if (ui.screen !== 'title') return;
    titleTag();
    if (!LOBBY_PAGES.includes(titleMenu.page)) return;
    if (left) while (titleMenu.page !== 'online' && titleMenu.stack.length) titleMenu.back();
    titleMenu.show(titleMenu.page, left ? 0 : titleMenu.index);
  };
  // The card of the race ahead (main.js raceCard), on the way out of the garage ('fm') and as the race opens ('in').
  function fillCard(at, info) {
    const { laps, length, timeOfDay, medals, quali } = info, fact = (...stat) => addStat(R[at + 'Facts'], ...stat);
    R[at + 'Kick'].textContent = info.kicker || kickerText(timeOfDay);
    R[at + 'Name'].textContent = info.circuit;
    R[at + 'Facts'].replaceChildren();
    // qualifying: the laps to beat; a time trial: the medal times, the next one to earn marked; before either is known,
    // the lap and the driver's best; a race: its length, the field and the grid slot
    if (quali) quali.forEach((q, i) => fact(q.label, fmtLap(q.time), i ? '' : 'me', q.code));
    else if (medals) medals.forEach((t, i) => fact(MEDALS[i][0], fmtLap(t), i === (info.medal ?? -1) + 1 ? 'me' : ''));
    else if (info.hotlap) { fact('One lap', km3(length)); if (info.best > 0) fact('Your best', fmtLap(info.best), 'me'); }
    else {
      if (info.duration) { fact('Race time', fmtClock(info.duration)); fact('Finish', 'Last light'); }
      else { fact('Laps', String(laps)); fact('Distance', (laps * length / 1000).toFixed(1) + ' km'); }
      fact('Field', carsText(info.cars));
      if (info.grid) fact('You start', 'P' + info.grid, 'me');
    }
    placeSun(secs[at === 'fm' ? 'film' : 'intro'].querySelector('.sun'), introSunT(timeOfDay));
    R[at + 'Cond'].textContent = conditionsText(timeOfDay, info.weather) + (info.tyres ? ' · ' + info.tyres + ' tyres' : '');
  }
  // bare: the card has been read, and only the picture opens
  ui.showIntro = (info) => {
    fillCard('in', info);
    secs.intro.classList.toggle('bare', !!info.bare);
    R.session.textContent = session = info.quali ? 'Quali' : info.medals ? 'Trial' : 'Race';
    hud.reset();
    setScreen('intro');
  };
  ui.showHud = () => {
    hud.resetRate();
    R.formSkip.hidden = ui.online && !lobby.view.isHost;      // (in a network race only the host can skip)
    setScreen('hud');
  };
  // One HUD update per drawn race frame. width, height: the picture as rendered
  ui.update = (s, width, height, load) => {
    if (ui.screen !== 'hud' || !s) return;
    const now = performance.now();
    hud.update(s, now, width, height, load);
    ui.onboard.update(s, now);
  };
  ui.setNetStats = (str) => {           // (every frame, nearly always with nothing to show)
    if (R.net.hidden !== !str) R.net.hidden = !str;
    if (str) R.net.textContent = str;
  };
  ui.showPause = () => { setScreen('pause'); pauseMenu.open(pausePages, 'paused'); };

  // The results: resultsView (settings.js) with the career's part (career.js: a time trial's medal and targets, a season
  // round's points, what the driver's card gained). While cars are still coming home they are asked for again and again: only
  // a page that differs is written, and it leaves the menu, its focus and the table's scroll as they are.
  let written = '';
  ui.updateResults = (r) => {
    if (ui.screen !== 'results') return;
    const [scale, unit] = UNITS[settings.units], v = resultsView(r, scale, unit.toUpperCase(), career.results(r)), page = JSON.stringify(v);
    shown = r;
    if (written === page) return;
    written = page;
    R.rsPlaced.hidden = !v.placeShown;                      // (a time trial has a medal, not a place)
    R.rsPlace.textContent = v.place; R.rsOf.textContent = v.of; R.rsHead.textContent = v.head;
    R.rsNote.textContent = v.note; R.rsNote.hidden = !v.note;
    R.rsStats.replaceChildren();
    for (const stat of v.stats) addStat(R.rsStats, ...stat);
    R.rsRows.replaceChildren(...v.rows.map((e) => {
      const row = el('div', e.cls), bar = el('span', 'cb'), name = el('span', 'nm', e.name);
      bar.style.setProperty('--c', e.color);
      name.dataset.t = e.tyre;                              // (the compound each driver ran)
      row.append(el('span', 'pl', e.pos), el('span', 'mv' + (e.moved > 0 ? ' up' : e.moved < 0 ? ' dn' : ''), e.moved ? String(Math.abs(e.moved)) : ''), bar,
        el('span', 'cd', e.code), name, el('span', 'tm', e.team), el('span', e.bestCls, e.best), el('span', 'tt', e.time));
      return row;
    }));
  };
  ui.showResults = (r) => {
    shown = r;
    setScreen('results');
    resultsMenu.guard.arm(performance.now());
    resultsMenu.open(resultsPages, 'after');
    ui.updateResults(r);
    // the player's row in the middle of the table, where that is longer than the screen
    const me = R.rsRows.querySelector('.me');
    if (me) R.rsRows.scrollTop = me.offsetTop - R.rsRows.offsetTop - R.rsRows.clientHeight / 2;
  };

  // ---------------------------------------------------------------- input
  // a: up, down, left, right, accept, back or pause; key, repeat: the keydown behind it (none from a gamepad). false: not
  // this screen's
  ui.nav = (a, key, repeat) => {
    if (!key) ag.dataset.pad = '1';                  // (the prompts show the gamepad's buttons until a key is pressed)
    const sc = ui.screen, menu = { title: titleMenu, pause: pauseMenu, results: resultsMenu }[sc], leaves = a === 'accept' || a === 'back';
    if (sc === 'hud' && (a === 'pause' || a === 'back')) pause();
    else if (sc === 'pause' && a === 'pause') resume();
    else if (menu && a !== 'pause') menu.nav(a, key, repeat);
    else if (sc === 'browse' && a !== 'pause') return browse.nav(a);
    else if (sc === 'film' && leaves) call('onSkipFilm');
    else if (sc === 'intro' && leaves) call('onSkipIntro');
    else return false;
  };
  window.addEventListener('keydown', (e) => {
    delete ag.dataset.pad;
    if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.code, node = e.target;
    let a = KEYNAV[k];
    // a name or a server address: Enter connects, up and down leave the field for the row beyond it, Escape only leaves it
    if (node?.tagName === 'INPUT') {
      if (!FIELD_KEYS.includes(k)) return;
      node.blur();
      if (a === 'accept') { lobby.connect(); a = ''; }
      if (a === 'back') a = '';
    } else if (!a || (ui.screen === 'browse' && k.startsWith('Key'))) return;                     // (letters turn the picture: main.js)
    else if (a === 'accept' && node?.closest?.('a,button:not([role=radio])')) return;             // (it presses itself)
    if (a && !(e.repeat && (a === 'accept' || a === 'back' || a === 'pause')) && ui.nav(a, k, e.repeat) === false) return;
    e.preventDefault();
  });
  secs.film.addEventListener('click', () => call('onSkipFilm'));
  R.inSkip.addEventListener('click', () => call('onSkipIntro'));
  R.reset.addEventListener('click', () => call('onRespawn'));
  R.formSkip.addEventListener('click', () => call('onSkipFormation'));     // (touch: the keyboard's Enter)
  R.net.addEventListener('click', () => { navigator.clipboard?.writeText(R.net.textContent).then(() => ui.message('Connection report copied', 'info', 2), () => {}); });

  // touch pads: shown after the first touch; analog steer pad on the left, pedals on the right
  const tc = ui.touch, resetPads = [];
  function pad(node, down, up, move) {
    let id = null;
    const reset = (e) => { if (id === null) return; id = null; node.classList.remove('on'); up(e); };
    const lift = (e) => { if (e.pointerId === id) reset(e); };
    resetPads.push(reset);
    node.addEventListener('pointerdown', (e) => {
      if (id !== null) return;
      id = e.pointerId;
      try { node.setPointerCapture(id); } catch { /* synthetic pointer */ }
      node.classList.add('on'); down(e); e.preventDefault();
    });
    if (move) node.addEventListener('pointermove', (e) => { if (e.pointerId === id) move(e); });
    for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) node.addEventListener(type, lift);
  }
  const steerTo = (e) => {
    const r = R.tSteer.getBoundingClientRect();
    tc.steer = clamp((e.clientX - r.left - r.width / 2) / (r.width * 0.4), -1, 1);
    R.tMark.style.transform = 'translateX(' + (tc.steer * r.width * 0.4).toFixed(1) + 'px)';
  };
  pad(R.tSteer, steerTo, () => { tc.steer = 0; R.tMark.style.transform = ''; }, steerTo);
  for (const [node, key] of [[R.tGas, 'throttle'], [R.tBrk, 'brake'], [R.tBst, 'boost']]) {
    const set = (e, down) => { tc[key] = down; tc.change?.(e, key === 'boost' && down); };
    pad(node, e => set(e, true), e => set(e, false));
  }
  window.addEventListener('blur', e => { for (const reset of resetPads) reset(e); });
  R.tPause.addEventListener('click', pause);
  window.addEventListener('pointerdown', (e) => { if (e.pointerType === 'touch') { tc.active = true; ag.classList.add('touch'); } }, { passive: true });

  let resized = 0;
  window.addEventListener('resize', () => { clearTimeout(resized); resized = setTimeout(refreshSky, 120); });
  return ui;
}

export { createUI };
