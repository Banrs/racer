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
//   speed (m/s), gear (-1 R, 0 N, 1..7), gears? (7), rpm, rpmMax, rpmShift, throttle 0..1, brake 0..1,
//   boostEnergy 0..1, boostActive, tc (bool, intervening), abs (bool, intervening),
//   lap (1-based, 0 before the line), laps, place (1-based), cars,
//   lapTime (s, current lap), lastLap, bestLap (s or 0/null), delta (s vs personal best at this point, or null),
//   sector (0..2), sectors: [{ time (s or 0), state: 'none' | 'slower' | 'pb' | 'best' } x3],
//   gapAhead: { name, gap (s) } | null, gapBehind: { name, gap (s) } | null,
//   standings: [{ place, code, name, team, color (css), gap (s to leader, or 'LAP'), isPlayer, lastLap }] leader first,
//   minimap: { cars: Float32Array [x, z, ...] world metres ordered by place, playerIndex },
//   wrongWay, offTrack,
//   optional: view ('cockpit' | ...), wheelDisplay (bool), displayPx (apparent height of the wheel's screen, CSS px),
//   isF1, haloHud { x, y, width } in viewport fractions, straightMode, overtake,
//   topGear, regen (bool), aeroMode 'high' | 'low' | 'brake', aeroNames { high, low, brake }, energyName, energyState }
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
import { clamp } from '../core/math.js';
import { CIRCUITS, DEFAULT_CIRCUIT } from '../world/circuits/index.js';
import { CAR_CATALOG } from '../world/carassets.js';
import { PROTOTYPE } from '../world/carslot.js';
import { AID_PRESETS, aidsPreset } from '../sim/aids.js';

const STORE_KEY = 'alpenglow.settings.v1';
const AID = [[0, 'Off'], [1, 'Medium'], [2, 'Full']];
const AID_KEYS = ['aids', 'abs', 'tc', 'sc', 'steerHelp'];
const ASSIST_KEYS = [...AID_KEYS, 'autoGears', 'autoBoost'];
const assistsOf = (s) => Object.fromEntries(ASSIST_KEYS.map((k) => [k, s[k]]));
const ONOFF = [[false, 'Off'], [true, 'On']];
const circuitOf = (id) => CIRCUITS.find((c) => c.id === id) || CIRCUITS[0];
const lapsText = (n) => n + (n === 1 ? ' lap' : ' laps');
const conditionsText = (tod, weather) => {
  const light = tod === 'afternoon' ? 'Afternoon sun' : tod === 'golden' ? 'Golden hour' : 'Golden hour → blue hour';
  return light + (weather === 'rain' ? ' · Rain' : weather === 'drying' ? ' · Drying track' : '');
};
const kickerText = (tod) => (tod === 'afternoon' ? 'Afternoon race' : tod === 'golden' ? 'Golden hour race' : 'Tonight’s race');
const introSunT = (tod) => (tod === 'afternoon' ? -0.9 : tod === 'golden' ? -0.15 : 0.12);
const CAR_GROUPS = [
  ['Formula 1', CAR_CATALOG.filter((c) => c.class === 'f1')],
  ['Le Mans', CAR_CATALOG.filter((c) => c.class !== 'f1' && c.class !== 'track')],
  ['Track hypercars', CAR_CATALOG.filter((c) => c.class === 'track')],
  ['Prototype', [PROTOTYPE]],
];
const MENU_CARS = CAR_GROUPS.flatMap(([, cars]) => cars);

// Every persisted setting: its choices (or [min, max, step] range), default and menu copy.
const SETTINGS_SCHEMA = {
  circuit: { label: 'Circuit', def: DEFAULT_CIRCUIT, options: CIRCUITS.map((c) => [c.id, c.shortName]), hint: '' },
  car: { label: 'Car', def: MENU_CARS[0].id, options: MENU_CARS.map((c) => [c.id, c.name]), hint: 'Choose a Formula 1 car, Le Mans car, track hypercar or the Alpenglow Prototype.' },
  field: { label: 'Rivals', def: 'same', options: [['same', 'My class'], ['mixed', 'Mixed (F1 + Le Mans)']], hint: 'My class: rivals in the same kind of car as yours. Mixed: Formula 1 and Le Mans cars together, F1 at the front.' },
  // the start, kept per kind of field: a grid with a Formula 1 car in it (startF1), or Le Mans cars only (startLM)
  startF1: { label: 'Start', def: 'standing', options: [['standing', 'Standing start'], ['formation', 'Formation lap'], ['rolling', 'Rolling start']], hint: 'Standing start: the race begins on the grid. Formation lap: follow the field around a lap first, then the grid. Rolling start: a run-up to the line at pace.' },
  startLM: { label: 'Start', def: 'rolling', options: [['rolling', 'Rolling start'], ['lemans', 'Le Mans start'], ['standing', 'Standing start'], ['formation', 'Formation lap']], hint: 'Rolling start: a run-up to the line at pace. Le Mans start: cars in echelon along the pit wall as drivers sprint across and climb in. Standing start: the race begins on the grid. Formation lap: a whole lap behind the pace first.' },
  setup: { label: 'Tyres', def: 'circuit', options: [['circuit', 'Circuit default'], ['standard', 'Race slick'], ['qualifying', 'Quali slick']], hint: 'Le Mans cars and the prototype. Quali slick: more grip, a sharper limit. Spa defaults to the quali slick.' },
  gridSize: { label: 'Grid size', def: 20, options: [[0, 'Drivers only'], [4, '4 cars'], [8, '8 cars'], [12, '12 cars'], [16, '16 cars'], [20, '20 cars']], hint: 'Drivers only: no AI rivals (alone on track in single player). Otherwise AI rivals fill the grid up to this many cars.' },
  difficulty: { label: 'AI difficulty', def: 0.62, options: [[0.45, 'Rookie'], [0.62, 'Pro'], [0.78, 'Ace'], [0.92, 'Legend']], hint: 'How hard the AI rivals push.' },
  weather: { label: 'Weather', def: 'clear', options: [['clear', 'Clear'], ['drying', 'Drying'], ['rain', 'Rain']], hint: 'Drying: a dry line on a damp track. Rain: standing water, spray and about a fifth less grip for everyone.' },
  timeOfDay: { label: 'Time of day', def: 'afternoon', options: [['afternoon', 'Afternoon'], ['golden', 'Golden hour'], ['dusk', 'Dusk']], hint: 'Afternoon: a high sun and crisp shadows. Golden hour: a low, warm sun through the trees. Dusk: from golden hour into sunset and the blue hour, under the floodlights.' },
  grid: { label: 'Grid position', def: 16, options: [[20, 'P20'], [16, 'P16'], [12, 'P12'], [8, 'P8'], [4, 'P4'], [1, 'Pole']], hint: 'Choose your starting position (on a smaller grid, at most last). Mixed fields keep your car within its class on the grid.' },
  aids: { label: 'Driving aids', def: 'full', options: [['off', 'Off'], ['medium', 'Medium'], ['full', 'Full'], ['custom', 'Custom']], hint: 'Full: the car goes where the keys ask (recommended on keyboard). Medium: the electronics of a real track car. Off: the raw car.' },
  abs: { label: 'ABS', def: 2, options: AID, hint: 'Stops the wheels locking under heavy braking.' },
  tc: { label: 'Traction control', def: 2, options: AID, hint: 'Trims power when the rear tyres spin up.' },
  sc: { label: 'Stability control', def: 2, options: AID, hint: 'Catches slides before they become spins.' },
  steerHelp: { label: 'Steering help', def: 2, options: AID, hint: 'Full: a key asks for a share of the grip and the car follows. Medium: grip-scaled lock.' },
  autoGears: { label: 'Gearbox', def: true, options: [[false, 'Manual'], [true, 'Auto']], hint: 'Manual: shift with Q / E, or X / B on a gamepad.' },
  autoBoost: { label: 'Energy deploy', def: true, options: [[false, 'Manual'], [true, 'Auto']], hint: 'Auto spends the battery at full throttle where it gains most. Shift always boosts by hand.' },
  camera: { label: 'Camera', def: 'chase', options: [['chase', 'Chase'], ['cockpit', 'Cockpit'], ['tcam', 'T-cam'], ['bonnet', 'Bonnet'], ['nose', 'Nose'], ['wing', 'Wing']], hint: 'Cycle with C or the Y button while driving. Hold B to look back.' },
  haloInCockpit: { label: 'Halo in cockpit view', def: true, options: ONOFF, hint: 'Show the halo from the driver’s seat in Formula 1 cars.' },
  quality: { label: 'Graphics quality', def: 'auto', options: [['auto', 'Auto'], ['low', 'Low'], ['medium', 'Medium'], ['high', 'High'], ['ultra', 'Ultra']], hint: 'Auto matches your display\'s refresh rate: it scales resolution and lighting detail (up to Ultra) to hold it.' },
  renderScale: { label: 'Resolution scale', def: 1, options: [[0.5, '50%'], [0.67, '67%'], [0.75, '75%'], [0.85, '85%'], [1, '100%']], hint: 'Below 100% the image is rebuilt at full resolution from several frames (temporal upscaling).' },
  motionBlur: { label: 'Motion blur', def: true, options: ONOFF, hint: '' },
  hdr: { label: 'HDR output', def: true, options: ONOFF, hint: 'Used only when the display and browser support high dynamic range.' },
  units: { label: 'Speed units', def: 'kmh', options: [['kmh', 'km/h'], ['mph', 'mph']], hint: '' },
  volMaster: { label: 'Master volume', def: 0.8, range: [0, 1, 0.1], hint: '' },
  volEngine: { label: 'Engine volume', def: 0.9, range: [0, 1, 0.1], hint: '' },
  volEffects: { label: 'Effects volume', def: 0.8, range: [0, 1, 0.1], hint: '' },
  contact: { label: 'Contact', def: 'ghost', options: [['ghost', 'Ghost cars'], ['full', 'Full contact']], hint: 'Network races. Ghost cars: drivers pass through each other and the rivals. Full contact: everyone collides.' },
  hudMap: { label: 'Track map', def: 'zoom', options: [['zoom', 'Zoomed'], ['full', 'Circuit']], hint: 'Zoomed follows the car with the road ahead pointing up, so the next corners can be read early; it draws back as the speed rises. Circuit shows the whole lap.' },
};

// a single-player build (tools/build.mjs --single-player) has no Multiplayer
// eslint-disable-next-line no-undef
const SINGLE_PLAYER = typeof __SINGLE_PLAYER !== 'undefined' && __SINGLE_PLAYER === true;
const MINUS = '−', DASH = '–';
const AERO_NAMES = { high: 'High DF', low: 'Low drag', brake: 'Air brake' };

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}
function addStat(parent, label, value, cls, small) {
  const d = el('div'), b = el('b', cls || '', value);
  if (small) b.append(el('small', '', small));
  d.append(el('span', 'ag-cap', label), b);
  parent.append(d);
}
const two = (n) => (n < 10 ? '0' : '') + n;
// 1:42.318
const fmtMs = (ms) => ((ms / 60000) | 0) + ':' + two(((ms % 60000) / 1000) | 0) + '.' + String(ms % 1000).padStart(3, '0');
const fmtLap = (t) => (t > 0 && isFinite(t) ? fmtMs(Math.round(t * 1000)) : DASH + ':' + DASH + DASH + '.' + DASH + DASH + DASH);
// (running clock: truncated, so it never shows a time not yet reached)
const fmtRun = (t) => (t > 0 && isFinite(t) ? fmtMs(Math.floor(t * 1000)) : '0:00.000');
// 3:21
function fmtClock(t) {
  if (!(t > 0) || !isFinite(t)) return '0:00';
  const s = Math.floor(t);
  return ((s / 60) | 0) + ':' + two(s % 60);
}
// +12.482 / −0.8 / +1:02.4 / "+1 LAP"
function fmtGap(g, digits) {
  if (typeof g === 'string') return g === 'LAP' ? '+1 LAP' : g;
  if (typeof g !== 'number' || !isFinite(g)) return DASH;
  const a = Math.abs(g), sign = g < 0 ? MINUS : '+';
  if (a >= 60) return sign + ((a / 60) | 0) + ':' + two(Math.floor(a % 60)) + '.' + Math.floor((a * 10) % 10);
  return sign + a.toFixed(digits);
}
function ordinal(n) {
  const v = n % 100;
  return n + (v > 10 && v < 14 ? 'th' : ['th', 'st', 'nd', 'rd'][Math.min(n % 10, 4)] || 'th');
}

function validSetting(key, v) {
  const sc = SETTINGS_SCHEMA[key];
  if (sc.range) {
    if (typeof v !== 'number' || !isFinite(v)) return sc.def;
    return Math.round(Math.round(clamp(v, sc.range[0], sc.range[1]) / sc.range[2]) * sc.range[2] * 1000) / 1000;
  }
  return sc.options.some((o) => o[0] === v) ? v : sc.def;
}
function loadSettings() {
  let saved = null;
  try { saved = JSON.parse(window.localStorage.getItem(STORE_KEY) || 'null'); } catch (e) { saved = null; }
  const out = {};
  if (saved && typeof saved === 'object' && saved.circuit === 'sauvenay') saved.circuit = 'sarthe'; // circuit id before the rename
  // (the start was one on/off setting that only Formula 1 fields followed)
  if (saved && typeof saved === 'object' && saved.skipFormationLap === false && !('startF1' in saved)) saved.startF1 = 'formation';
  for (const k in SETTINGS_SCHEMA) out[k] = validSetting(k, saved && typeof saved === 'object' ? saved[k] : undefined);
  // settings saved before the aids preset existed adopt the default preset; a named preset always sets its four levels
  if (!saved || typeof saved !== 'object' || !('aids' in saved)) out.aids = SETTINGS_SCHEMA.aids.def;
  if (AID_PRESETS[out.aids]) Object.assign(out, AID_PRESETS[out.aids]); else out.aids = aidsPreset(out);
  return out;
}
function saveSettings(s) {
  try { window.localStorage.setItem(STORE_KEY, JSON.stringify(s)); } catch (e) { /* storage unavailable: settings last for the session */ }
}

let uid = 0;
// Ridge line whose summits catch the last light; sits on the word-mark's horizon line.
function ridgeSvg() {
  const id = 'ag-rg' + (++uid);
  return '<svg viewBox="0 0 112 25" aria-hidden="true"><defs><linearGradient id="' + id + '" x1="0" y1="0" x2="0" y2="1">'
    + '<stop offset="0" stop-color="#ffc39a"/><stop offset=".6" stop-color="#ff8a5b" stop-opacity="0"/></linearGradient></defs>'
    + '<path d="M0 25 L13 14 L20 18 L36 3 L47 13 L55 8 L70 21 L80 16 L92 23 L112 25" stroke="rgba(243,239,232,.36)"/>'
    + '<path d="M13 14 L20 18 L36 3 L47 13 L55 8 L70 21" stroke="url(#' + id + ')" stroke-width="1.5"/></svg>';
}
const markHtml = (small) => '<div class="ag-mark' + (small ? ' sm' : '') + '"><b>Alpenglow</b><i></i>' + ridgeSvg() + '</div>';

// Evening dial: the sun sliding down its path toward the horizon line. t follows the game's evening (as main.js
// setEvening: -1 high afternoon sun at 33 deg, 0 golden hour at 11 deg, 1 deep blue hour at -6.5 deg); the arc spans
// 33 deg .. -6.5 deg and crosses the horizon line 33/39.5 of the way along.
const DIAL_SVG = '<svg viewBox="0 0 64 32" aria-hidden="true"><path class="arc" d="M5 4.5 L59 30.75"/><line class="hz" x1="0" y1="26.4" x2="64" y2="26.4"/><circle class="sun" r="3.2" cx="5" cy="4.5" fill="#ffd98a"/></svg>';
const sunElevDeg = (t) => (t < 0 ? 11 - 22 * t : 11 - 17.5 * t);
function placeSun(c, t) {
  const el0 = sunElevDeg(clamp(t, -1, 1)), p = clamp((33 - el0) / 39.5, 0, 1);
  c.setAttribute('cx', (5 + 54 * p).toFixed(1));
  c.setAttribute('cy', (4.5 + 26.25 * p).toFixed(1));
  if (el0 < -0.6) { c.setAttribute('fill', 'none'); c.setAttribute('stroke', '#9fd8ff'); c.setAttribute('stroke-width', '1.4'); }
  else { c.setAttribute('fill', el0 > 15 ? '#fff1c9' : el0 > 4 ? '#ffd98a' : '#ff8a5b'); c.removeAttribute('stroke'); }
  return el0 > 16 ? 'Afternoon' : el0 > 4 ? 'Golden hour' : el0 > -1 ? 'Sunset' : 'Blue hour';
}

function buildLegend() {
  const g = el('div', 'ag-keys');
  g.setAttribute('role', 'group');
  g.setAttribute('aria-label', 'Controls');
  const rows = [
    ['Steer', ['←', '→', '/', 'A', 'D'], ['L stick']],
    ['Throttle', ['↑', '/', 'W'], ['RT']],
    ['Brake', ['↓', '/', 'S', '/', 'Space'], ['LT']],
    ['Hybrid boost · F1 Overtake on/off', ['Shift'], ['A']],
    ['Shift down · up', ['Q', 'E', '/', 'Z', 'X'], ['X', 'B', '/', 'LB', 'RB']],
    ['Handbrake', ['H'], null],
    ['Flashback (hotlap, hold)', ['F'], ['R3']],
    ['Camera', ['C'], ['Y']],
    ['Look back', ['B'], ['L3']],
    ['Reset to track', ['R'], ['Back']],
    ['Pause', ['Esc', '/', 'P'], ['Start']],
  ];
  g.append(el('span', 'h', 'Controls'), el('span', 'h', 'Keyboard'), el('span', 'h', 'Gamepad'));
  for (const [name, keys, pad] of rows) {
    g.append(el('span', 'a', name));
    const k = el('span');
    for (const key of keys) k.append(key === '/' ? el('span', 'or', '/') : el('kbd', '', key));
    g.append(k);
    const p = el('span');
    if (pad) for (const key of pad) p.append(key === '/' ? el('span', 'or', '/') : el('kbd', 'pad', key)); else p.append(el('span', 'or', DASH));
    g.append(p);
  }
  return g;
}

const MS_SEG = [null, [3, 0], [0, 1], [3, 1], [1, 2], [3, 0, 1, 2], [0, 2], [3, 2], [3, 2], [0, 2], [0, 1, 3, 2], [1, 2], [3, 1], [0, 1], [3, 0]];

// Contour-map backdrop: iso-lines of a smooth height field; index contours are stronger and the summits glow coral.
function drawTopo(canvas) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const cs = clamp(Math.min(w, h) / 46, 9, 22), nx = Math.ceil(w / cs) + 1, ny = Math.ceil(h / cs) + 1;
  const hash = (i, j) => { const s = Math.sin(i * 127.1 + j * 311.7) * 43758.5453; return s - Math.floor(s); };
  const noise = (x, y) => {
    const i = Math.floor(x), j = Math.floor(y), fx = x - i, fy = y - j;
    const u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy);
    return (hash(i, j) * (1 - u) + hash(i + 1, j) * u) * (1 - v) + (hash(i, j + 1) * (1 - u) + hash(i + 1, j + 1) * u) * v;
  };
  const f = new Float32Array(nx * ny);
  const scale = 1 / (cs * 17);
  let lo = 1e9, hi = -1e9;
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const x = i * cs * scale + 3.1, y = j * cs * scale + 7.7;
    const v = noise(x, y) * 0.62 + noise(x * 2.1 + 9, y * 2.1 + 4) * 0.27 + noise(x * 4.3 + 2, y * 4.3 + 13) * 0.11;
    f[i + j * nx] = v; if (v < lo) lo = v; if (v > hi) hi = v;
  }
  const LEVELS = 17;
  ctx.lineWidth = 1; ctx.lineJoin = 'round';
  for (let l = 1; l < LEVELS; l++) {
    const L = lo + (hi - lo) * (l / LEVELS), top = l >= LEVELS - 3, major = l % 4 === 0;
    ctx.strokeStyle = top ? 'rgba(255,138,91,' + (0.2 + 0.1 * (l - LEVELS + 3)) + ')' : 'rgba(243,239,232,' + (major ? 0.15 : 0.075) + ')';
    ctx.beginPath();
    for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
      const a = f[i + j * nx], b = f[i + 1 + j * nx], c = f[i + 1 + (j + 1) * nx], d = f[i + (j + 1) * nx];
      const idx = (a > L ? 1 : 0) | (b > L ? 2 : 0) | (c > L ? 4 : 0) | (d > L ? 8 : 0);
      if (idx === 0 || idx === 15) continue;
      const x0 = i * cs, y0 = j * cs;
      const tx = x0 + cs * (L - a) / (b - a), rx = y0 + cs * (L - b) / (c - b), bx = x0 + cs * (L - d) / (c - d), lx = y0 + cs * (L - a) / (d - a);
      const seg = (e1, e2) => {
        ctx.moveTo(e1 === 0 ? tx : e1 === 1 ? x0 + cs : e1 === 2 ? bx : x0, e1 === 0 ? y0 : e1 === 1 ? rx : e1 === 2 ? y0 + cs : lx);
        ctx.lineTo(e2 === 0 ? tx : e2 === 1 ? x0 + cs : e2 === 2 ? bx : x0, e2 === 0 ? y0 : e2 === 1 ? rx : e2 === 2 ? y0 + cs : lx);
      };
      const edges = MS_SEG[idx];
      seg(edges[0], edges[1]);
      if (edges.length > 2) seg(edges[2], edges[3]);
    }
    ctx.stroke();
  }
  // spot heights on the summits
  ctx.font = '600 9px Archivo, Arial, sans-serif'; ctx.fillStyle = 'rgba(243,239,232,.34)';
  let marks = 0;
  for (let j = 2; j < ny - 2 && marks < 6; j += 2) for (let i = 2; i < nx - 4 && marks < 6; i += 2) {
    const v = f[i + j * nx];
    if (v < lo + (hi - lo) * 0.84) continue;
    let peak = true;
    for (let q = -2; q <= 2 && peak; q++) for (let p = -2; p <= 2; p++) if (f[i + p + (j + q) * nx] > v) { peak = false; break; }
    if (!peak) continue;
    const x = i * cs, y = j * cs;
    ctx.fillRect(x - 3.5, y - 0.5, 7, 1); ctx.fillRect(x - 0.5, y - 3.5, 1, 7);
    ctx.fillText(String(Math.round(1500 + (v - lo) / (hi - lo) * 1740)), x + 7, y + 3);
    marks++;
  }
}

// Menu: one focusable column of rows (actions, sub-pages, settings) with page stack and scroll-into-view.
function createMenu(host, hintEl, api) {
  const m = { pages: null, page: '', stack: [], rows: [], index: 0 };
  host.setAttribute('role', 'menu');
  host.setAttribute('aria-orientation', 'vertical');

  function refresh(row) {
    const key = row.item.key;
    if (!key) return;
    const sc = SETTINGS_SCHEMA[key], v = api.get(key);
    let atMin = false, atMax = false;
    if (sc.range) {
      row.valEl.textContent = Math.round(v * 100) + '%';
      row.fill.style.transform = 'scaleX(' + ((v - sc.range[0]) / (sc.range[1] - sc.range[0])).toFixed(3) + ')';
      atMin = v <= sc.range[0]; atMax = v >= sc.range[1];
    } else {
      const opts = api.options(key), stepOpts = api.stepOptions(key);
      const found = opts.find((o) => o[0] === v) || sc.options.find((o) => o[0] === v) || opts[0];
      row.valEl.textContent = found ? found[1] : String(v);
      const si = stepOpts.findIndex((o) => o[0] === v);
      atMin = si === 0; atMax = si >= 0 && si === stepOpts.length - 1;
    }
    row.prev.classList.toggle('off', atMin);
    row.next.classList.toggle('off', atMax);
    row.node.setAttribute('aria-label', sc.label + ': ' + row.valEl.textContent);
  }
  function step(row, dir, wrap) {
    const key = row.item.key, sc = SETTINGS_SCHEMA[key], v = api.get(key);
    let nv;
    if (sc.range) nv = Math.round(clamp(v + dir * sc.range[2], sc.range[0], sc.range[1]) * 1000) / 1000;
    else {
      const opts = api.stepOptions(key), n = opts.length;
      if (!n) return;
      const cur = opts.findIndex((o) => o[0] === v);
      const i = cur < 0 ? (dir > 0 ? n - 1 : 0) : (wrap ? (cur + dir + n) % n : clamp(cur + dir, 0, n - 1));
      nv = opts[i][0];
    }
    if (nv !== v) { api.set(key, nv); refresh(row); if (typeof row.item.hint === 'function' && hintEl) hintEl.textContent = row.item.hint(); }
  }

  m.show = (name, focus) => {
    const def = m.pages[name];
    m.page = name; m.rows = [];
    host.textContent = '';
    host.setAttribute('aria-label', def.title || 'Main menu');
    if (def.title) { const hd = el('div', 'ag-mhead', def.title); hd.setAttribute('role', 'presentation'); host.append(hd); }
    for (const it of def.items) {
      if (it.node) { host.append(it.node()); continue; }
      const node = el('div', 'ag-row' + (it.primary ? ' primary' : '') + (it.back ? ' back' : '') + (it.cls ? ' ' + it.cls : ''));
      node.setAttribute('role', 'menuitem'); node.tabIndex = -1;
      const row = { node, item: it };
      // Three kinds of row, each with its own look on the right:
      //   a setting: its value in a boxed ‹ value › stepper, changed in place
      //   a further page: a › alone, with a summary of what is inside under the label
      //   an action: nothing (the page's main action: →); a setting shown but not changeable here: its value, dimmed
      const lab = el('span', 'lab', it.back ? '‹ Back' : it.key ? SETTINGS_SCHEMA[it.key].label : it.label);
      node.append(lab);
      if (it.key) {
        const val = el('span', 'val'), box = el('span', 'step');
        row.prev = el('span', 'arr', '‹'); row.next = el('span', 'arr', '›'); row.valEl = el('em');
        if (SETTINGS_SCHEMA[it.key].range) { const sl = el('span', 'sl'); row.fill = el('i'); sl.append(row.fill); val.append(sl); }
        box.append(row.prev, row.valEl, row.next);
        val.append(box);
        node.append(val);
        refresh(row);
      } else if (it.detail && it.page) { node.classList.add('sub'); lab.append(el('small', 'sum', it.detail())); }
      else if (it.detail) node.append(el('span', 'val ro', it.detail()));
      if (it.primary || it.page) node.append(el('span', 'go', it.primary ? '→' : '›'));
      if (it.disabled) { node.style.opacity = '0.42'; node.setAttribute('aria-disabled', 'true'); }
      const i = m.rows.length;
      node.addEventListener('pointerenter', (e) => { if (e.pointerType !== 'touch') m.focus(i, true); });
      node.addEventListener('click', (e) => {
        m.focus(i, true);
        if (it.disabled) return;
        if (it.key) step(row, e.target === row.prev ? -1 : 1, e.target !== row.prev && e.target !== row.next);
        else m.accept();
      });
      m.rows.push(row);
      host.append(node);
    }
    host.scrollTop = 0;
    m.focus(focus || 0);
    m.onShow?.(name);
  };
  m.focus = (i, quiet) => {
    const n = m.rows.length;
    if (!n) return;
    i = ((i % n) + n) % n;
    m.index = i;
    for (let k = 0; k < n; k++) m.rows[k].node.classList.toggle('focus', k === i);
    const row = m.rows[i], it = row.item;
    if (hintEl) hintEl.textContent = typeof it.hint === 'function' ? it.hint() : it.hint != null ? it.hint : it.key ? SETTINGS_SCHEMA[it.key].hint : '';
    if (quiet) return;
    try { row.node.focus({ preventScroll: true }); } catch (e) { /* focus is a nicety */ }
    const r = row.node.getBoundingClientRect(), hr = host.getBoundingClientRect();
    if (r.top < hr.top) host.scrollTop -= hr.top - r.top; else if (r.bottom > hr.bottom) host.scrollTop += r.bottom - hr.bottom;
  };
  m.move = (dir) => {
    const n = m.rows.length;
    let i = m.index;
    for (let k = 0; k < n; k++) { i = (i + dir + n) % n; if (m.rows[i].node.offsetParent !== null) break; }
    m.focus(i);
  };
  m.accept = () => {
    const row = m.rows[m.index];
    if (!row || row.item.disabled) return;
    const it = row.item;
    if (it.key) step(row, 1, true);
    else if (it.back) m.back();
    else if (it.page) m.enter(it.page);
    else if (it.run) it.run();
  };
  m.enter = (name) => { m.stack.push([m.page, m.index]); m.show(name, m.pages[name].start?.() ?? 0); };
  m.back = () => {
    if (m.stack.length) { const top = m.stack.pop(); m.show(top[0], top[1]); return; }
    const def = m.pages[m.page];
    if (def && def.onBack) def.onBack();
  };
  m.nav = (a) => {
    if (a === 'up') m.move(-1);
    else if (a === 'down') m.move(1);
    else if (a === 'left' || a === 'right') { const row = m.rows[m.index]; if (row && row.item.key) step(row, a === 'left' ? -1 : 1, false); }
    else if (a === 'accept') m.accept();
    else if (a === 'back') m.back();
  };
  m.open = (pages, name) => { m.pages = pages; m.stack = []; m.show(name || 'main', 0); };
  return m;
}

const NOLAP = fmtLap(0);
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
    // the aids preset sets the four levels; changing one of them makes the preset follow (or 'custom')
    if (key === 'aids' && AID_PRESETS[value]) Object.assign(settings, AID_PRESETS[value]);
    else if (AID_KEYS.includes(key)) settings.aids = aidsPreset(settings);
    if (persist) {
      const toSave = Object.assign({}, settings);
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
      { label: 'Driving aids', page: 'aids', detail: () => optionText('aids') + ' aids · ' + optionText('autoGears') + ' gears', hint: 'ABS, traction and stability control, steering help, gearbox and energy deploy.' },
      { label: 'Camera & HUD', page: 'view', detail: () => optionText('camera') + ' camera · ' + optionText('units'), hint: 'Camera view, halo, track map and speed units.' },
      { label: 'Graphics', page: 'graphics', detail: () => optionText('quality') + ' quality · ' + optionText('renderScale') + ' resolution', hint: 'Quality, resolution scale, motion blur and HDR.' },
      { label: 'Sound', page: 'sound', detail: () => 'Master ' + pct('volMaster'), hint: 'Master, engine and effects volume.' },
      { label: 'Controls', page: 'controls', hint: 'Keyboard and gamepad layout.' },
      { label: 'Credits', page: 'credits', hint: 'Car model authors and licences.' },
      back,
    ] },
    aids: { title: 'Driving aids', items: [{ key: 'aids' }, { key: 'abs' }, { key: 'tc' }, { key: 'sc' }, { key: 'steerHelp' }, { key: 'autoGears' }, { key: 'autoBoost' }, back] },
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
      car: settings.car, difficulty: settings.difficulty, grid, playerSlot: grid - 1, cars: n, setup: settings.setup, weather: settings.weather, timeOfDay: settings.timeOfDay,
      field: settings.field, startF1: settings.startF1, startLM: settings.startLM,
      assists: assistsOf(settings),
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
    ...(carOf()?.class === 'f1' ? [] : [roomRow('setup')]),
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
    t30: 0, t20: 0, t10: 0, t4: 0, t1: 0, hyb: -1, hybTxt: '', hybCls: '', aero: '', aeroM: '', driveLayout: '',
    tc: null, abs: null, warn: false, reset: false, stuck: 0, lastNow: 0,
    cars: '', lapTxt: '', lapsTxt: '', lapLab: '', ga: '', gb: '', last: NOLAP, best: NOLAP, raceTime: '', corner: '', form: '', formBig: null,
    msgAnim: null, msgTimer: 0, greenAnim: null, startLights: -1, startOn: false, lastSnap: null,
  };
  const T = { points: null, n: 0, name: 'Circuit du Val d’Arvenne', length: 5199, corners: [], sectorMarks: [], minX: 0, minZ: 0, maxX: 1, maxZ: 1 };
  const map = { sc: 1, ox: 0, oz: 0, px: 0, layer: null, ctx: null, near: -1, ang: null, look: 300, tPrev: 0 };
  const setText = (node, key, str) => { if (S[key] !== str) { S[key] = str; node.textContent = str; } };

  function resetHud() {
    S.phase = ''; S.lap = -1; S.place = 0; S.twInit = false; S.twMe = 0; S.twPl = {}; S.twMk = {}; S.freezeUntil = 0; S.stuck = 0; S.t20 = S.t10 = S.t4 = S.t1 = 0;
    S.gear = null; S.lit = -1; S.startLights = -1; S.startOn = false; map.near = -1; map.ang = null;
    R.clock.classList.remove('pb');
    R.warn.classList.remove('on'); R.reset.classList.remove('on'); R.form.classList.remove('on');
    R.startLights.classList.remove('on');
    for (const el0 of startLampEls) el0.classList.remove('lit');
    S.warn = false; S.reset = false;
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
  function mapLayout() {
    if (!map.ro && typeof ResizeObserver === 'function') { map.ro = new ResizeObserver(() => { map.css = R.map.clientWidth; }); map.ro.observe(R.map); }
    const css = map.ro ? (map.css ?? (map.css = R.map.clientWidth)) : R.map.clientWidth;
    if (!css || !T.points) return false;
    const px = Math.round(css * Math.min(window.devicePixelRatio || 1, 3));
    if (px === map.px) return true;
    map.px = px; R.map.width = R.map.height = px;
    map.ctx = R.map.getContext('2d');
    const pad = px * 0.1, sc = Math.min((px - 2 * pad) / (T.maxX - T.minX), (px - 2 * pad) / (T.maxZ - T.minZ));
    map.sc = sc; map.ox = (px - (T.maxX - T.minX) * sc) / 2 - T.minX * sc; map.oz = (px - (T.maxZ - T.minZ) * sc) / 2 - T.minZ * sc;
    const layer = map.layer || (map.layer = document.createElement('canvas'));
    layer.width = layer.height = px;
    const c = layer.getContext('2d'), P = T.points;
    c.beginPath();
    for (let i = 0; i < T.n; i++) { const x = P[2 * i] * sc + map.ox, y = P[2 * i + 1] * sc + map.oz; if (i) c.lineTo(x, y); else c.moveTo(x, y); }
    c.closePath();
    c.lineJoin = 'round';
    c.strokeStyle = 'rgba(7,10,18,.62)'; c.lineWidth = px * 0.05; c.stroke();
    c.strokeStyle = 'rgba(243,239,232,.92)'; c.lineWidth = Math.max(1.5, px * 0.017); c.stroke();
    const tick = (idx, len, color, width) => {
      const i = ((idx % T.n) + T.n) % T.n, j = (i + 1) % T.n;
      const x = P[2 * i] * sc + map.ox, y = P[2 * i + 1] * sc + map.oz;
      let dx = P[2 * j] - P[2 * i], dy = P[2 * j + 1] - P[2 * i + 1];
      const d = Math.hypot(dx, dy) || 1; dx /= d; dy /= d;
      c.beginPath(); c.moveTo(x - dy * len, y + dx * len); c.lineTo(x + dy * len, y - dx * len);
      c.strokeStyle = color; c.lineWidth = width; c.stroke();
    };
    for (const sm of T.sectorMarks) if (sm % T.n !== 0) tick(sm, px * 0.035, 'rgba(159,216,255,.95)', Math.max(1.5, px * 0.012));
    tick(0, px * 0.05, '#ff8a5b', Math.max(2, px * 0.02));
    return true;
  }
  const disc = (c, x, y, r, fill) => { c.fillStyle = fill; c.beginPath(); c.arc(x, y, r, 0, 6.2832); c.fill(); };
  function drawMap(mm, st) {
    if (!mm || !mm.cars || !mapLayout()) return;
    const c = map.ctx, px = map.px, cars = mm.cars, n = cars.length >> 1, me = mm.playerIndex, sc = map.sc;
    c.clearRect(0, 0, px, px);
    c.drawImage(map.layer, 0, 0);
    const r = Math.max(2, px * 0.019);
    // the other cars in their team colours, last place first so the leaders sit on top
    for (let i = n - 1; i >= 0; i--) {
      if (i === me) continue;
      const x = cars[2 * i] * sc + map.ox, y = cars[2 * i + 1] * sc + map.oz;
      disc(c, x, y, r * 1.4, 'rgba(11,13,20,.85)');
      disc(c, x, y, r, (st && st[i] && st[i].color) || '#c9cedb');
    }
    if (me >= 0 && me < n) {
      const x = cars[2 * me] * sc + map.ox, y = cars[2 * me + 1] * sc + map.oz;
      disc(c, x, y, r * 3.1, 'rgba(255,138,91,.28)');
      disc(c, x, y, r * 1.75, '#0b0d14');
      disc(c, x, y, r * 1.3, '#ff8a5b');
    }
  }
  // Centreline point nearest (x, z): a short search around the last answer (which also keeps to the right piece of
  // road where two run side by side), the whole lap when that one is lost.
  function nearIdx(x, z) {
    const P = T.points, n = T.n;
    let best = -1, bd = Infinity;
    const scan = (from, count) => {
      for (let k = 0; k < count; k++) { const i = ((from + k) % n + n) % n, dx = P[2 * i] - x, dz = P[2 * i + 1] - z, d = dx * dx + dz * dz; if (d < bd) { bd = d; best = i; } }
    };
    if (map.near >= 0) scan(map.near - 24, 49);
    if (best < 0 || bd > 3600) scan(0, n);
    map.near = best;
    return best;
  }
  // Zoomed map: the road around the car, drawn heading-up with the car low in the frame so most of it is road
  // still to come. It looks further ahead as the speed rises (about four and a half seconds of road, 180 to 420 m)
  // and fades out at its rim.
  function drawZoom(mm, st, speed, now) {
    if (!mm || !mm.cars || !mapLayout()) return;
    const cars = mm.cars, me = mm.playerIndex, nc = cars.length >> 1;
    if (!(me >= 0 && me < nc)) return;
    const c = map.ctx, px = map.px, P = T.points, n = T.n;
    const x0 = cars[2 * me], z0 = cars[2 * me + 1], i0 = nearIdx(x0, z0);
    const dt = map.tPrev ? Math.min(0.25, (now - map.tPrev) / 1000) : 0;
    map.tPrev = now;
    // heading: the road's own direction here (steadier than the car's), eased so the map turns smoothly
    const ia = ((i0 - 2) % n + n) % n, ib = (i0 + 3) % n;
    const target = -Math.PI / 2 - Math.atan2(P[2 * ib + 1] - P[2 * ia + 1], P[2 * ib] - P[2 * ia]);
    if (map.ang == null || !dt) map.ang = target;
    else { let d = (target - map.ang) % 6.283185; if (d > Math.PI) d -= 6.283185; else if (d < -Math.PI) d += 6.283185; map.ang += d * (1 - Math.exp(-dt / 0.14)); }
    const want = clamp((speed || 0) * 4.5, 180, 420);
    map.look += (want - map.look) * (dt ? 1 - Math.exp(-dt / 0.9) : 1);
    const cx = px / 2, cy = px * 0.72, sc = (cy - px * 0.08) / map.look, co = Math.cos(map.ang) * sc, si = Math.sin(map.ang) * sc;
    const X = (x, z) => cx + (x - x0) * co - (z - z0) * si, Y = (x, z) => cy + (x - x0) * si + (z - z0) * co;
    c.clearRect(0, 0, px, px);
    // the road: from a little behind the car to well past the top of the frame
    const perM = n / T.length, from = i0 - Math.ceil(map.look * 0.45 * perM), count = Math.min(n, Math.ceil(map.look * 2.1 * perM));
    c.beginPath();
    for (let k = 0; k <= count; k++) { const i = ((from + k) % n + n) % n, x = X(P[2 * i], P[2 * i + 1]), y = Y(P[2 * i], P[2 * i + 1]); if (k) c.lineTo(x, y); else c.moveTo(x, y); }
    const road = Math.max(px * 0.068, 12 * sc);
    c.lineJoin = c.lineCap = 'round';
    c.strokeStyle = 'rgba(7,10,18,.8)'; c.lineWidth = road + px * 0.034; c.stroke();
    c.strokeStyle = 'rgba(243,239,232,.94)'; c.lineWidth = road; c.stroke();
    // the line and the sector marks, where they are in view
    const tick = (idx, color) => {
      const i = ((idx % n) + n) % n, d = ((i - from) % n + n) % n;
      if (d > count) return;
      const j = (i + 1) % n, x = X(P[2 * i], P[2 * i + 1]), y = Y(P[2 * i], P[2 * i + 1]);
      let dx = X(P[2 * j], P[2 * j + 1]) - x, dy = Y(P[2 * j], P[2 * j + 1]) - y;
      const len = Math.hypot(dx, dy) || 1, h = road * 0.5 + px * 0.03; dx /= len; dy /= len;
      c.beginPath(); c.moveTo(x - dy * h, y + dx * h); c.lineTo(x + dy * h, y - dx * h);
      c.strokeStyle = color; c.lineWidth = Math.max(2, px * 0.016); c.lineCap = 'butt'; c.stroke();
    };
    for (const sm of T.sectorMarks) if (sm % n !== 0) tick(sm, 'rgba(159,216,255,.95)');
    tick(0, '#ff8a5b');
    // the other cars in their team colours, last place first so the leaders sit on top
    const r = Math.max(3, px * 0.03);
    for (let i = nc - 1; i >= 0; i--) {
      if (i === me) continue;
      const x = X(cars[2 * i], cars[2 * i + 1]), y = Y(cars[2 * i], cars[2 * i + 1]);
      if (x < -r || y < -r || x > px + r || y > px + r) continue;
      disc(c, x, y, r * 1.38, 'rgba(11,13,20,.9)');
      disc(c, x, y, r, (st && st[i] && st[i].color) || '#c9cedb');
    }
    // fade the rim, so the road dissolves instead of being cut off
    const fade = c.createRadialGradient(cx, px * 0.5, px * 0.36, cx, px * 0.5, px * 0.49);
    fade.addColorStop(0, 'rgba(0,0,0,1)'); fade.addColorStop(1, 'rgba(0,0,0,0)');
    c.globalCompositeOperation = 'destination-in'; c.fillStyle = fade; c.fillRect(0, 0, px, px);
    c.globalCompositeOperation = 'source-over';
    // the player: an arrowhead pointing up the road
    const a = px * 0.062;
    c.beginPath(); c.moveTo(cx, cy - a * 1.25); c.lineTo(cx + a * 0.88, cy + a * 0.85); c.lineTo(cx, cy + a * 0.38); c.lineTo(cx - a * 0.88, cy + a * 0.85); c.closePath();
    c.lineJoin = 'round'; c.strokeStyle = '#0b0d14'; c.lineWidth = Math.max(3, px * 0.03); c.stroke();
    c.fillStyle = '#ff8a5b'; c.fill();
  }
  const drawAnyMap = (s, now) => { if (settings.hudMap === 'full') drawMap(s.minimap, s.standings); else drawZoom(s.minimap, s.standings, s.speed, now); };
  // Corner call-out: the name of the corner the player is approaching or in.
  function cornerAt(x, z) {
    if (!T.points || !T.corners.length) return '';
    const n = T.n, best = nearIdx(x, z);
    const perM = n / T.length, ahead = 170 * perM, behind = 55 * perM;
    for (const c of T.corners) {
      const d = ((c.index - best) % n + n) % n;
      if (d <= ahead || n - d <= behind) return c.name;
    }
    return '';
  }

  function trackSvg() {
    // the loop sits between two margins wide enough for the corner names
    const P = T.points, n = T.n, W = 470, padX = 120, pad = 14;
    const sc = (W - 2 * padX) / Math.max(T.maxX - T.minX, 1), H = Math.round((T.maxZ - T.minZ) * sc + 2 * pad);
    const X = (i) => (P[2 * i] - T.minX) * sc + padX, Y = (i) => (P[2 * i + 1] - T.minZ) * sc + pad;
    const step = Math.max(1, Math.floor(n / 420));
    let d = '';
    for (let i = 0; i < n; i += step) d += (i ? 'L' : 'M') + X(i).toFixed(1) + ' ' + Y(i).toFixed(1);
    d += 'Z';
    let cx = 0, cy = 0;
    for (let i = 0; i < n; i += step) { cx += X(i); cy += Y(i); }
    const cnt = Math.ceil(n / step); cx /= cnt; cy /= cnt;
    let s = '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Circuit map"><path d="' + d + '" fill="none" stroke="rgba(7,10,18,.6)" stroke-width="7" stroke-linejoin="round"/>'
      + '<path d="' + d + '" fill="none" stroke="rgba(243,239,232,.92)" stroke-width="2" stroke-linejoin="round"/>'
      + '<circle cx="' + X(0).toFixed(1) + '" cy="' + Y(0).toFixed(1) + '" r="3.6" fill="#ff8a5b"/>';
    // corner names sit outside the loop on the side of their corner, nudged apart so they never stack
    const seen = {}, sides = [[], []], ends = [], boxes = [];
    const dot = (x, y) => '<circle cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="1.7" fill="#ffc39a"/>';
    const label = (x, y, anchor, name) => {
      const w = name.length * 5.4 + 4, x0 = anchor === 'start' ? x : anchor === 'end' ? x - w : x - w / 2;
      boxes.push([x0, y - 9, x0 + w, y + 2]);
      return '<text x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" text-anchor="' + anchor + '">' + name + '</text>';
    };
    for (const c of T.corners) {
      if (seen[c.name]) continue;
      seen[c.name] = 1;
      const i = ((c.index % n) + n) % n, x = X(i), y = Y(i), name = String(c.name).replace(/[<>&]/g, '');
      if (Math.abs(y - cy) > Math.abs(x - cx) * 1.6) ends.push({ x, y, name, up: y < cy });   // top or bottom of the loop
      else sides[x > cx ? 1 : 0].push({ x, y, ty: y + 3, east: x > cx, name });
    }
    for (const side of sides) {
      side.sort((a, b) => a.ty - b.ty);
      for (let k = 1; k < side.length; k++) if (side[k].ty - side[k - 1].ty < 12) side[k].ty = side[k - 1].ty + 12;
      for (const c of side) s += dot(c.x, c.y) + label(c.x + (c.east ? 9 : -9), c.ty, c.east ? 'start' : 'end', c.name);
    }
    // names at the loop's ends go beyond it, stepping further out while they would touch another name
    for (const c of ends) {
      const w = c.name.length * 5.4 + 4;
      let ty = c.up ? c.y - 7 : c.y + 14;
      for (let tries = 0; tries < 4; tries++) {
        const hit = boxes.some((b) => c.x - w / 2 < b[2] && c.x + w / 2 > b[0] && ty - 9 < b[3] && ty + 2 > b[1]);
        if (!hit) break;
        ty += c.up ? -12 : 12;
      }
      s += dot(c.x, c.y) + label(c.x, ty, 'middle', c.name);
    }
    return s + '</svg>';
  }

  ui.setTrack = (track) => {
    const P = track.points;
    T.points = P; T.n = P.length >> 1;
    T.name = track.name || T.name; T.length = track.length || T.length;
    T.corners = (track.corners || []).slice().sort((a, b) => a.index - b.index);
    T.sectorMarks = track.sectorMarks || [];
    T.minX = T.minZ = Infinity; T.maxX = T.maxZ = -Infinity;
    for (let i = 0; i < T.n; i++) {
      const x = P[2 * i], z = P[2 * i + 1];
      if (x < T.minX) T.minX = x; if (x > T.maxX) T.maxX = x; if (z < T.minZ) T.minZ = z; if (z > T.maxZ) T.maxZ = z;
    }
    map.px = 0; map.near = -1; map.ang = null;
    R.inMap.innerHTML = trackSvg();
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
    const sh = s.rpm >= rshift && s.gear > 0 && s.gear < (s.topGear || s.gears || 7);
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
      setText(R.aeroTxt, 'aero', (s.aeroNames || AERO_NAMES)[am] || am);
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
        const mi = s.minimap.playerIndex * 2, name = cornerAt(s.minimap.cars[mi], s.minimap.cars[mi + 1]);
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
    R.tag.append(el('b', '', info.circuit || T.name), el('br'), km(info.length || T.length) + ' · ' + laps + (laps === 1 ? ' lap · ' : ' laps · ') + cars + ' cars', el('br'), titleCondEl);
    if (info.keepMenu && titleMenu.pages === titlePages) titleMenu.show(titleMenu.page, titleMenu.index);
    else { titleMenu.open(titlePages, 'main'); if (info.focus) titleMenu.focus(info.focus); }
    showCredits();
    setScreen('title');
  };
  ui.showIntro = (info) => {
    info = info || {};
    const laps = info.laps || 3, len = info.length || T.length, grid = info.grid || settings.grid;
    const tod = info.timeOfDay || settings.timeOfDay, wx = info.weather || settings.weather;
    R.inKick.textContent = info.kicker || kickerText(tod);
    R.inName.textContent = info.circuit || T.name;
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
    R.psSub.textContent = s && s.phase !== 'formation' ? 'Lap ' + clamp(s.lap || 1, 1, s.laps || 1) + '/' + (s.laps || 1) + ' · P' + (s.place || DASH) : T.name;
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
    tc.active = true; ag.classList.add('touch'); map.px = 0;
  }
  window.addEventListener('pointerdown', onFirstTouch, { passive: true });

  let resizeTimer = 0;
  function onResize() {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { map.px = 0; refreshTopo(); }, 120);
  }
  window.addEventListener('resize', onResize);

  applySetting('units');
  return ui;
}

export { AID_KEYS, ASSIST_KEYS, assistsOf, fmtLap, createUI };
