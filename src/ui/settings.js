// Settings schema, persistence, circuit/conditions copy, formatters and DOM helpers for the UI layer.
import { clamp } from '../core/math.js';
import { loadJSON, saveJSON } from '../core/store.js';
import { TIME_OF_DAY, TIME_OF_DAY_IDS } from '../core/sun.js';
import { CIRCUITS, DEFAULT_CIRCUIT } from '../world/circuits/index.js';
import { CAR_CATALOG } from '../world/carassets.js';
import { PROTOTYPE } from '../world/carslot.js';
import { AID_PRESETS, aidsPreset } from '../sim/aids.js';
import { LAST_LIGHT } from '../game/season.js';

const STORE_KEY = 'alpenglow.settings.v1';
const AID = [[0, 'Off'], [1, 'Medium'], [2, 'Full']];
const AID_KEYS = ['aids', 'abs', 'tc', 'sc', 'steerHelp'];
const ASSIST_KEYS = [...AID_KEYS, 'autoGears', 'autoBoost'];
const assistsOf = (s) => Object.fromEntries(ASSIST_KEYS.map((k) => [k, s[k]]));
const ONOFF = [[false, 'Off'], [true, 'On']];
const circuitOf = (id) => CIRCUITS.find((c) => c.id === id) || CIRCUITS[0];
const lapsText = (n) => n + (n === 1 ? ' lap' : ' laps');
// The Race length setting on a circuit: { laps } or, for Last light, { duration (s), timeOfDay } (a timed race through
// the dusk, whatever the Time of day setting says), and how the menus write it.
const LENGTH_LAPS = { sprint: 0.5, standard: 1, long: 2 };
const raceLength = (circuit, length) => (length === 'lastlight' ? { duration: LAST_LIGHT, timeOfDay: 'dusk' }
  : { laps: Math.max(1, Math.round(circuitOf(circuit).laps * (LENGTH_LAPS[length] || 1))) });
const minutesText = (s) => Math.round(s / 60) + ' minutes';
const lengthText = (circuit, length) => { const l = raceLength(circuit, length); return l.duration ? minutesText(l.duration) + ' into the dusk' : lapsText(l.laps); };
const carsText = (n) => n + (n === 1 ? ' car' : ' cars');
const todOf = (tod) => TIME_OF_DAY[tod] || TIME_OF_DAY.dusk;
const WEATHER_TEXT = { rain: ' · Rain', drying: ' · Drying track', storm: ' · Thunderstorm', changeable: ' · Changeable' };
const conditionsText = (tod, weather) => todOf(tod).light + (WEATHER_TEXT[weather] || '');
const kickerText = (tod) => todOf(tod).kicker;
const introSunT = (tod) => todOf(tod).intro;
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
  gridSize: { label: 'Grid size', def: 20, options: [[0, 'Drivers only'], [4, '4 cars'], [8, '8 cars'], [12, '12 cars'], [16, '16 cars'], [20, '20 cars']], hint: 'Drivers only: no AI rivals (alone on track in single player). Otherwise AI rivals fill the grid up to this many cars.' },
  raceLength: { label: 'Race length', def: 'standard', options: [['sprint', 'Sprint'], ['standard', 'Standard'], ['long', 'Long'], ['lastlight', 'Last light']], hint: 'Sprint: half the circuit’s usual laps. Long: twice as many. Last light: a timed race from golden hour into the dusk; when the time is up, the lap the leader is on is the last.' },
  // (sim/compound.js: one set for the race; main.js leaves them out of a time trial and a network race)
  tyres: { label: 'Tyres', def: 'auto', options: [['auto', 'Engineer’s choice'], ['soft', 'Soft'], ['medium', 'Medium'], ['hard', 'Hard'], ['inter', 'Intermediate'], ['wet', 'Wet'], ['off', 'No wear']], hint: 'One set for the whole race: it comes up to temperature, wears with every slide and suits the weather or does not. Soft is quickest and fades first, Hard gives a little away and lasts. Intermediates are for a damp track, Wets for standing water; both overheat in the dry. Engineer’s choice weighs the race’s length, the rivals’ pace and the forecast. No wear: every tyre stays as new.' },
  difficulty: { label: 'AI difficulty', def: 0.62, options: [[0.45, 'Rookie'], [0.62, 'Pro'], [0.78, 'Ace'], [0.92, 'Legend']], hint: 'How hard the AI rivals push: Legend drives the car at its limit, Rookie about 12 % slower for beginners.' },
  weather: { label: 'Weather', def: 'clear', options: [['clear', 'Clear'], ['drying', 'Drying'], ['rain', 'Rain'], ['storm', 'Storm'], ['changeable', 'Changeable']], hint: 'Drying: a dry line on a damp track. Rain: standing water, spray and about a fifth less grip for everyone. Storm: a downpour with thunder and lightning, and a little less grip again. Changeable: showers come and go during the race; the track wets, then dries from the racing line out, and the grip follows.' },
  timeOfDay: { label: 'Time of day', def: 'afternoon', options: TIME_OF_DAY_IDS.map((id) => [id, TIME_OF_DAY[id].label]), hint: 'Morning: the sun climbing over the great wall in the east, long shadows. Midday: the sun high in the south, short shadows. Afternoon: a high sun and crisp shadows. Golden hour: a low, warm sun through the trees. Dusk: from golden hour into sunset and the blue hour, under the floodlights. Night: under the floodlights and a full moon.' },
  grid: { label: 'Grid position', def: 16, options: [[20, 'P20'], [16, 'P16'], [12, 'P12'], [8, 'P8'], [4, 'P4'], [1, 'Pole']], hint: 'Choose your starting position (on a smaller grid, at most last). Mixed fields keep your car within its class on the grid.' },
  aids: { label: 'Driving aids', def: 'full', options: [['off', 'Off'], ['medium', 'Medium'], ['full', 'Full'], ['custom', 'Custom']], hint: 'Full: the car goes where the keys ask (recommended on keyboard). Medium: the electronics of a real track car. Off: the raw car.' },
  abs: { label: 'ABS', def: 2, options: AID, hint: 'Stops the wheels locking under heavy braking.' },
  tc: { label: 'Traction control', def: 2, options: AID, hint: 'Trims power when the rear tyres spin up.' },
  sc: { label: 'Stability control', def: 2, options: AID, hint: 'Catches slides before they become spins.' },
  steerHelp: { label: 'Steering help', def: 2, options: AID, hint: 'Full: a key asks for a share of the grip and the car follows. Medium: grip-scaled lock.' },
  autoGears: { label: 'Gearbox', def: true, options: [[false, 'Manual'], [true, 'Auto']], hint: 'Manual: shift with Q / E, or X / B on a gamepad.' },
  autoBoost: { label: 'Energy deploy', def: true, options: [[false, 'Manual'], [true, 'Auto']], hint: 'Auto spends the battery where it gains most lap time. Shift always boosts by hand. F1: the nominal 100 kW always runs; Manual leaves the push-to-pass to Shift.' },
  camera: { label: 'Camera', def: 'chase', options: [['chase', 'Chase'], ['cockpit', 'Cockpit'], ['tcam', 'T-cam'], ['bonnet', 'Bonnet'], ['nose', 'Nose'], ['wing', 'Wing']], hint: 'Cycle with C or the Y button while driving. Hold B to look back.' },
  haloInCockpit: { label: 'Halo in cockpit view', def: true, options: ONOFF, hint: 'Show the halo from the driver’s seat in Formula 1 cars.' },
  quality: { label: 'Graphics quality', def: 'auto', options: [['auto', 'Auto'], ['low', 'Low'], ['medium', 'Medium'], ['high', 'High'], ['ultra', 'Ultra']], hint: 'Auto matches your display\'s refresh rate: it scales resolution and lighting detail (up to Ultra) to hold it.' },
  renderScale: { label: 'Resolution scale', def: 1, options: [[0.5, '50%'], [0.67, '67%'], [0.75, '75%'], [0.85, '85%'], [1, '100%']], hint: 'Below 100% the image is rebuilt at full resolution from several frames (temporal upscaling).' },
  antiAlias: { label: 'Anti-aliasing', def: 'fsr', options: [['fsr', 'FSR 3.1 Native AA'], ['taa', 'TAA (legacy)']], hint: 'FSR 3.1 Native AA: AMD FidelityFX Super Resolution 3.1 at full resolution, with its own sharpening (it also rebuilds the image below 100% resolution). TAA (legacy): the earlier temporal anti-aliasing.' },
  motionBlur: { label: 'Motion blur', def: true, options: ONOFF, hint: '' },
  boardLights: { label: 'LED boards', def: true, options: ONOFF, hint: 'The trackside and grandstand advertising boards lit, dimmed to the daylight as real ones are. Off: unlit printed boards.' },
  hdr: { label: 'HDR output', def: true, options: ONOFF, hint: 'Used only when the display and browser support high dynamic range.' },
  // (HDR output only; a browser that reports the display's headroom overrides these: post.js hdrPeak)
  hdrPeak: { label: 'HDR peak brightness', def: 1000, options: [[400, '400 nits'], [600, '600 nits'], [800, '800 nits'], [1000, '1000 nits'], [1500, '1500 nits'], [2000, '2000 nits']], hint: 'HDR output only: the brightest your display can show (its DisplayHDR rating or measured peak). Highlights roll off toward it.' },
  hdrPaper: { label: 'HDR paper white', def: 203, options: [[100, '100 nits'], [130, '130 nits'], [160, '160 nits'], [203, '203 nits'], [250, '250 nits'], [300, '300 nits']], hint: 'HDR output only: how bright the game’s whites are. Lower leaves more of the display’s range for highlights. The HDR reference is 203 nits (ITU-R BT.2408).' },
  hdrSys: { label: 'System SDR white', def: 240, options: [[80, '80 nits'], [120, '120 nits'], [160, '160 nits'], [200, '200 nits'], [240, '240 nits'], [280, '280 nits'], [320, '320 nits'], [400, '400 nits'], [480, '480 nits']], hint: 'HDR output only: your system’s SDR white level, the brightness the browser shows white at. On Windows it is the SDR content brightness slider: 80 nits plus 4 per step (40 = 240 nits).' },
  units: { label: 'Speed units', def: 'kmh', options: [['kmh', 'km/h'], ['mph', 'mph']], hint: '' },
  volMaster: { label: 'Master volume', def: 0.8, range: [0, 1, 0.1], hint: '' },
  volEngine: { label: 'Engine volume', def: 0.9, range: [0, 1, 0.1], hint: '' },
  volEffects: { label: 'Effects volume', def: 0.8, range: [0, 1, 0.1], hint: '' },
  contact: { label: 'Contact', def: 'ghost', options: [['ghost', 'Ghost cars'], ['full', 'Full contact']], hint: 'Network races. Ghost cars: drivers pass through each other and the rivals. Full contact: everyone collides.' },
  engineer: { label: 'Race engineer', def: true, options: ONOFF, hint: 'Radio lines from the pit wall during a race: your lap and the gaps at the line, a rival within reach, rain on the way, the state of your tyres, the light left.' },
  hudMap: { label: 'Track map', def: 'zoom', options: [['zoom', 'Zoomed'], ['full', 'Circuit']], hint: 'Zoomed follows the car with the road ahead pointing up, so the next corners can be read early; it draws back as the speed rises. Circuit shows the whole lap.' },
};

const MINUS = '−', DASH = '–';
const AERO_NAMES = { high: 'High DF', low: 'Low drag', brake: 'Air brake' };
const gearText = (g) => (g < 0 ? 'R' : g === 0 ? 'N' : String(g));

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
// +12.482 / −0.8 / +1:02.4
function fmtGap(g, digits) {
  if (typeof g !== 'number' || !isFinite(g)) return DASH;
  const a = +Math.abs(g).toFixed(digits), sign = g < 0 ? MINUS : '+';      // (rounded first: 59.9996 is +1:00.0)
  if (a >= 60) return sign + ((a / 60) | 0) + ':' + two(Math.floor(a % 60)) + '.' + Math.floor((a * 10) % 10);
  return sign + a.toFixed(digits);
}
function ordinal(n) {
  const v = n % 100;
  return n + (v > 10 && v < 14 ? 'th' : ['th', 'st', 'nd', 'rd'][Math.min(n % 10, 4)] || 'th');
}
const NOLAP = fmtLap(0);

// What the results screen shows for Game.results(): the headline, the stats and the table's rows, as text. A car still
// running (provisional) has no result: its row gives the lap it is on and is dimmed ('prov') or, once the race is over
// (final), the laps it completed. A driver without a result reads Not classified, with the laps completed where the
// race time would be. In a timed race the flag has fallen for every car still running (flagged), and a car that took
// it laps down reads so. career: what the session earned (ui/career.js results: { stats, note, head }), set in after
// the race's own figures: a time trial shows its lap and medals in place of the race time and best lap (and no place;
// qualifying its place on the grid), a season's round its points in place of the speeds.
function resultsView(r, speedK, speedUnit, career) {
  r = r || {};
  const place = r.place || 0, laps = r.laps || 0, fl = r.fastestLap || null, out = !r.dsq && !!r.provisional;
  const stats = r.trial ? [] : [
    out ? ['Laps completed', (r.lapsDone || 0) + '/' + laps] : ['Race time', r.dsq ? 'DSQ' : fmtLap(r.totalTime)],
    [r.bestLapIsFastest ? 'Fastest lap' : 'Best lap', fmtLap(r.bestLap), r.bestLapIsFastest ? 'best' : ''],
  ];
  if (career) stats.push(...career.stats);
  if (!r.season) stats.push(['Top speed', String(Math.round((r.topSpeed || 0) * speedK)), '', speedUnit]);
  if (fl && !r.season && !r.trial) stats.push(['Race fastest', fmtLap(fl.time), '', fl.code]);
  // (a race on tyres that wear: the set the driver ran, and the tread left on its most worn tyre)
  const set = r.drive?.tyres;
  if (set) stats.push(['Tyres', set.name, set.tread < 0.3 ? 'worn' : '', Math.round(clamp(set.tread, 0, 1) * 100) + '% LEFT']);
  const rows = (r.classification || []).map((e) => {
    const running = !e.dsq && !!e.provisional, done = e.lapsDone || 0;
    const isFl = !!fl && (fl.car != null && e.car != null ? e.car === fl.car : e.code === fl.code);
    return {
      me: !!e.isPlayer, cls: 'rs-row' + (e.isPlayer ? ' me' : '') + (running && !r.final ? ' prov' : ''), pos: String(e.place), color: e.color || '#8a8f9c',
      code: e.code, name: e.name, team: e.team || '', tyre: e.tyre || '', best: e.bestLap > 0 ? fmtLap(e.bestLap) : DASH, bestCls: 'bl' + (isFl ? ' best' : ''),
      time: e.dsq ? 'DSQ' : e.noTime ? 'No time' : running ? (r.final ? done + '/' + laps + ' laps' : r.flagged ? 'Final lap' : 'Lap ' + Math.min(done + 1, laps) + '/' + laps)
        : e.lapsDown > 0 ? '+' + lapsText(e.lapsDown) : e.gap === 0 || e.gap == null ? fmtLap(e.time) : fmtGap(e.gap, 3),
    };
  });
  return {
    place: !r.dsq && !out && place ? String(place) : DASH, of: 'of ' + (r.cars || 20), stats, rows, placeShown: !r.trial || !!r.qualifying, note: career?.note || '',
    head: career?.head || (r.dsq ? 'Disqualified' : out ? 'Not classified' : place === 1 ? 'Victory' : place > 1 && place <= 3 ? 'Podium finish' : ordinal(place) + ' place'),
  };
}
// The banner for a jump start: the seconds added are the ones the race gave (its event; without them the car's own
// penalty), to the millisecond and without trailing zeros.
function jumpStartText(e, car) {
  if (e.dsq) return 'Jump start — DISQUALIFIED';
  const p = e.penalty > 0 && isFinite(e.penalty) ? e.penalty : car ? car.penalty : 0;
  return p > 0 && isFinite(p) ? 'Jump start  +' + +p.toFixed(3) + ' s' : 'Jump start';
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
  const saved = loadJSON(STORE_KEY), out = {};
  if (saved && typeof saved === 'object' && saved.circuit === 'sauvenay') saved.circuit = 'sarthe'; // circuit id before the rename
  // (the start was one on/off setting that only Formula 1 fields followed)
  if (saved && typeof saved === 'object' && saved.skipFormationLap === false && !('startF1' in saved)) saved.startF1 = 'formation';
  for (const k in SETTINGS_SCHEMA) out[k] = validSetting(k, saved && typeof saved === 'object' ? saved[k] : undefined);
  // settings saved before the aids preset existed adopt the default preset; a named preset always sets its four levels
  if (!saved || typeof saved !== 'object' || !('aids' in saved)) out.aids = SETTINGS_SCHEMA.aids.def;
  if (AID_PRESETS[out.aids]) Object.assign(out, AID_PRESETS[out.aids]); else out.aids = aidsPreset(out);
  return out;
}
const saveSettings = (s) => { saveJSON(STORE_KEY, s); };      // (storage unavailable: settings last for the session)

export { AID_KEYS, ASSIST_KEYS, assistsOf, circuitOf, lapsText, raceLength, minutesText, lengthText, carsText, conditionsText, kickerText, introSunT, MENU_CARS, SETTINGS_SCHEMA, MINUS, DASH, NOLAP, AERO_NAMES, gearText, el, addStat, fmtLap, fmtRun, fmtClock, fmtGap, ordinal, resultsView, jumpStartText, validSetting, loadSettings, saveSettings };
