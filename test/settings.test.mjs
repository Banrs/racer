import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

// settings.js reads and writes window.localStorage: a small in-memory one stands in for it
const store = new Map();
globalThis.window = { localStorage: { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, String(v)) } };
const { loadSettings, saveSettings, validSetting, SETTINGS_SCHEMA, fmtLap, fmtRun, fmtClock, fmtGap, ordinal, lapsText, carsText, resultsView, jumpStartText, MINUS, DASH } = await import('../src/ui/settings.js');
const KEY = 'alpenglow.settings.v1';
const load = (saved) => { if (saved === undefined) store.delete(KEY); else store.set(KEY, JSON.stringify(saved)); return loadSettings(); };

test('loadSettings: defaults without storage, or with storage that does not parse', () => {
  const def = load();
  for (const k in SETTINGS_SCHEMA) if (!['abs', 'tc', 'sc', 'steerHelp'].includes(k)) assert.equal(def[k], SETTINGS_SCHEMA[k].def, k);
  assert.equal(def.aids, 'full');
  assert.deepEqual([def.abs, def.tc, def.sc, def.steerHelp], [2, 2, 2, 2]);
  store.set(KEY, '{not json');
  assert.deepEqual(loadSettings(), def);
});

test('loadSettings: ranges round to their step, unknown choices fall back to the default', () => {
  const s = load({ volMaster: 0.37, volEngine: 7, volEffects: 'loud', gridSize: 7, car: 'no-such-car', units: 'mph', camera: 'cockpit' });
  assert.equal(s.volMaster, 0.4);
  assert.equal(s.volEngine, 1);
  assert.equal(s.volEffects, SETTINGS_SCHEMA.volEffects.def);
  assert.equal(s.gridSize, 20);
  assert.equal(s.car, SETTINGS_SCHEMA.car.def);
  assert.equal(s.units, 'mph');
  assert.equal(s.camera, 'cockpit');
  assert.equal(validSetting('renderScale', 0.75), 0.75);
  assert.equal(validSetting('renderScale', 0.7), 1);
});

test('loadSettings: older saved settings are migrated', () => {
  assert.equal(load({ circuit: 'sauvenay' }).circuit, 'sarthe');
  assert.equal(load({ skipFormationLap: false }).startF1, 'formation');
  assert.equal(load({ skipFormationLap: false, startF1: 'rolling' }).startF1, 'rolling');
  assert.equal(load({ skipFormationLap: true }).startF1, SETTINGS_SCHEMA.startF1.def);
  // saved before the aids preset existed: the default preset sets the four levels
  const old = load({ abs: 0, tc: 1, sc: 0, steerHelp: 0 });
  assert.equal(old.aids, 'full');
  assert.deepEqual([old.abs, old.tc, old.sc, old.steerHelp], [2, 2, 2, 2]);
});

test('loadSettings: a named aids preset sets its levels, custom levels name their preset', () => {
  const med = load({ aids: 'medium', abs: 2, tc: 0, sc: 2, steerHelp: 0 });
  assert.deepEqual([med.aids, med.abs, med.tc, med.sc, med.steerHelp], ['medium', 1, 1, 1, 1]);
  const custom = load({ aids: 'custom', abs: 2, tc: 0, sc: 1, steerHelp: 2 });
  assert.deepEqual([custom.aids, custom.abs, custom.tc, custom.sc, custom.steerHelp], ['custom', 2, 0, 1, 2]);
  assert.equal(load({ aids: 'custom', abs: 0, tc: 0, sc: 0, steerHelp: 0 }).aids, 'off');
});

test('saveSettings round-trips through loadSettings', () => {
  const s = load({ circuit: 'spa', gridSize: 8, weather: 'rain', aids: 'medium' });
  saveSettings(s);
  assert.deepEqual(loadSettings(), s);
});

test('time and gap formatters', () => {
  const NOLAP = DASH + ':' + DASH + DASH + '.' + DASH + DASH + DASH;
  assert.equal(fmtLap(102.318), '1:42.318');
  assert.equal(fmtLap(59.9996), '1:00.000');
  assert.equal(fmtLap(0), NOLAP);
  assert.equal(fmtLap(Infinity), NOLAP);
  assert.equal(fmtRun(61.9999), '1:01.999');                     // (a running clock never rounds up)
  assert.equal(fmtRun(0), '0:00.000');
  assert.equal(fmtClock(201.7), '3:21');
  assert.equal(fmtClock(-1), '0:00');
  assert.equal(fmtClock(Infinity), '0:00');
  assert.equal(fmtGap(12.4823, 3), '+12.482');
  assert.equal(fmtGap(-0.8, 1), MINUS + '0.8');
  assert.equal(fmtGap(0, 3), '+0.000');
  assert.equal(fmtGap(62.43, 3), '+1:02.4');
  assert.equal(fmtGap(-95.12, 3), MINUS + '1:35.1');
  assert.equal(fmtGap(59.9996, 3), '+1:00.0');
  assert.equal(fmtGap(59.9994, 3), '+59.999');
  assert.equal(fmtGap(Infinity, 3), DASH);
  assert.equal(fmtGap(NaN, 3), DASH);
});

test('ordinals and counts', () => {
  const want = { 1: '1st', 2: '2nd', 3: '3rd', 4: '4th', 11: '11th', 12: '12th', 13: '13th', 21: '21st', 22: '22nd', 101: '101st', 111: '111th' };
  for (const n in want) assert.equal(ordinal(+n), want[n]);
  assert.equal(lapsText(1), '1 lap');
  assert.equal(lapsText(3), '3 laps');
  assert.equal(carsText(1), '1 car');
  assert.equal(carsText(20), '20 cars');
});

test('results: a car without a result shows its laps, never a time', () => {
  const row = (place, code, o) => ({ car: place, place, code, name: code, team: 'T', color: '#fff', time: 0, gap: null, bestLap: 0, isPlayer: false, finished: false, provisional: false, dsq: false, lapsDone: 0, ...o });
  const home = (place, code, time, gap, o) => row(place, code, { time, gap, finished: true, lapsDone: 5, bestLap: 80, ...o });
  const table = (v) => v.rows.map((e) => [e.pos, e.code, e.time, e.cls]);
  // the flag has fallen for the driver, two rivals are still on their last lap and one is a lap down
  const r = {
    place: 2, cars: 5, laps: 5, totalTime: 412.5, dsq: false, provisional: false, lapsDone: 5, final: false, bestLap: 80.2, bestLapIsFastest: false, topSpeed: 90,
    fastestLap: { car: 1, code: 'MAR', time: 79.9 },
    classification: [home(1, 'MAR', 410, 0, { bestLap: 79.9 }), home(2, 'YOU', 412.5, 2.5, { isPlayer: true }), row(3, 'HAR', { provisional: true, lapsDone: 4 }),
      row(4, 'LIN', { provisional: true, lapsDone: 4 }), row(5, 'ROM', { provisional: true, lapsDone: 3 })],
  };
  let v = resultsView(r, 3.6, 'KM/H');
  assert.deepEqual([v.place, v.of, v.head], ['2', 'of 5', 'Podium finish']);
  assert.deepEqual(v.stats, [['Race time', '6:52.500'], ['Best lap', '1:20.200', ''], ['Top speed', '324', '', 'KM/H'], ['Race fastest', '1:19.900', '', 'MAR']]);
  assert.deepEqual(table(v), [['1', 'MAR', '6:50.000', 'rs-row'], ['2', 'YOU', '+2.500', 'rs-row me'], ['3', 'HAR', 'Lap 5/5', 'rs-row prov'], ['4', 'LIN', 'Lap 5/5', 'rs-row prov'], ['5', 'ROM', 'Lap 4/5', 'rs-row prov']]);
  assert.equal(v.rows[0].bestCls, 'bl best');
  // places won and lost since the grid (a car's index is its slot): not in qualifying, nor for a car thrown out
  const moved = (o, more) => resultsView({ ...r, ...more, classification: [home(1, 'HAR', 410, 0, { car: 3 }), home(2, 'YOU', 412, 2, { car: 1 }), home(3, 'MAR', 415, 5, { car: 0, ...o })] }, 3.6, 'KM/H').rows.map((e) => e.moved);
  assert.deepEqual(moved(), [3, 0, -2]);
  assert.deepEqual(moved({ dsq: true }), [3, 0, 0]);
  assert.deepEqual(moved({}, { qualifying: {} }), [0, 0, 0]);
  assert.equal(v.rows[2].best, DASH);
  // a rival comes home ahead on time (a penalty for the driver): the same page, one place down
  r.place = 3; r.totalTime = 417.5;
  r.classification = [r.classification[0], home(2, 'HAR', 415, 5), home(3, 'YOU', 417.5, 7.5, { isPlayer: true }), r.classification[3], r.classification[4]];
  v = resultsView(r, 3.6, 'KM/H');
  assert.deepEqual([v.place, v.head, v.stats[0][1]], ['3', 'Podium finish', '6:57.500']);
  assert.deepEqual(table(v).slice(1, 4), [['2', 'HAR', '+5.000', 'rs-row'], ['3', 'YOU', '+7.500', 'rs-row me'], ['4', 'LIN', 'Lap 5/5', 'rs-row prov']]);
  // the race is over: who never reached the flag keeps the laps completed
  r.final = true;
  assert.deepEqual(table(resultsView(r, 3.6, 'KM/H')).slice(3), [['4', 'LIN', '4/5 laps', 'rs-row'], ['5', 'ROM', '3/5 laps', 'rs-row']]);
  // the driver parked: no place, no race time
  const out = { place: 3, cars: 3, laps: 5, totalTime: 0, dsq: false, provisional: true, lapsDone: 2, final: true, bestLap: 81, bestLapIsFastest: false, topSpeed: 50, fastestLap: null,
    classification: [home(1, 'MAR', 410, 0), home(2, 'HAR', 415, 5), row(3, 'YOU', { isPlayer: true, provisional: true, lapsDone: 2, bestLap: 81 })] };
  v = resultsView(out, 2.236936, 'MPH');
  assert.deepEqual([v.place, v.head], [DASH, 'Not classified']);
  assert.deepEqual(v.stats, [['Laps completed', '2/5'], ['Best lap', '1:21.000', ''], ['Top speed', '112', '', 'MPH']]);
  assert.deepEqual(table(v)[2], ['3', 'YOU', '2/5 laps', 'rs-row me']);
  // disqualified, as before
  v = resultsView({ ...out, provisional: false, dsq: true, classification: [out.classification[0], row(2, 'YOU', { isPlayer: true, dsq: true, time: Infinity, gap: Infinity })] }, 3.6, 'KM/H');
  assert.deepEqual([v.place, v.head, v.stats[0], v.rows[1].time], [DASH, 'Disqualified', ['Race time', 'DSQ'], 'DSQ']);
  assert.deepEqual(resultsView(null, 3.6, 'KM/H').rows, []);
});

test('jump start banner: the seconds the race gave', () => {
  assert.equal(jumpStartText({ penalty: 5 }, { penalty: 5 }), 'Jump start  +5 s');
  assert.equal(jumpStartText({ penalty: 5.35 }, { penalty: 0 }), 'Jump start  +5.35 s');
  assert.equal(jumpStartText({ penalty: 5 + 0.1 + 0.2 }, null), 'Jump start  +5.3 s');          // (5.300000000000001)
  assert.equal(jumpStartText({ penalty: 6.4826 }, null), 'Jump start  +6.483 s');
  // an event without the figure: the car's own penalty
  assert.equal(jumpStartText({}, { penalty: 5.8 }), 'Jump start  +5.8 s');
  assert.equal(jumpStartText({ penalty: 0 }, { penalty: 7.25 }), 'Jump start  +7.25 s');
  assert.equal(jumpStartText({}, null), 'Jump start');
  assert.equal(jumpStartText({}, { penalty: 0 }), 'Jump start');
  assert.equal(jumpStartText({ dsq: true, penalty: 0 }, { penalty: 9999 }), 'Jump start — DISQUALIFIED');
  // main.js needs a browser, so read it: the banner is this text for the event and the driver's car
  assert.match(readFileSync(new URL('../src/main.js', import.meta.url), 'utf8'), /e\.type === 'jumpStart' && mine\) ui\.message\(jumpStartText\(e, pl\),/);
});
