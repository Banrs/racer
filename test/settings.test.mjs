import { test } from 'node:test';
import assert from 'node:assert/strict';

// settings.js reads and writes window.localStorage: a small in-memory one stands in for it
const store = new Map();
globalThis.window = { localStorage: { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, String(v)) } };
const { loadSettings, saveSettings, validSetting, SETTINGS_SCHEMA, fmtLap, fmtRun, fmtClock, fmtGap, ordinal, lapsText, carsText, MINUS, DASH } = await import('../src/ui/settings.js');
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
