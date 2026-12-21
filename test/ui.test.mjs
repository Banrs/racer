// The whole UI (src/ui/ui.js createUI) over a stand-in DOM: what the player does and what the page then shows.
import { mock, test } from 'node:test';
import assert from 'node:assert/strict';
import { El, fire, storage } from './dom.mjs';
import { createUI } from '../src/ui/ui.js';
import { CAR_CATALOG } from '../src/world/carassets.js';
import { DRIVER_BODY } from '../src/world/people/driverbody.js';
import { HELMET_DATA } from '../src/world/people/helmetdata.js';

mock.timers.enable({ apis: ['setTimeout', 'setInterval'] });
let clock = 1000;
performance.now = () => clock;
const wait = (ms) => { clock += ms; mock.timers.tick(ms); };

// what main.js tells the title and the intro
const TITLE = { circuit: 'Test', length: 5000, laps: 3 };
const INTRO = { ...TITLE, grid: 4, cars: 20, weather: 'clear', timeOfDay: 'dusk' };

// a UI of its own for each test: calls lists the handlers it called, at(name) is an element by its data-r
function start() {
  storage.clear();
  storage.refuse = false;
  const root = new El('div'), calls = [];
  const ui = createUI(root, new Proxy({}, { get: (_, name) => (...args) => { calls.push([name, ...args]); } }));
  ui.setTrack({ name: 'Test', length: 5000, points: new Float32Array([0, 0, 10, 0, 10, 10, 0, 10]), box: [0, 0, 10, 10], corners: [], sectorMarks: [1, 2] });
  const at = (name) => root.querySelector('[data-r=' + name + ']');
  const labels = (menu) => at(menu).querySelectorAll('.ag-row').map((r) => r.querySelector('.lab').firstChild.textContent);
  const click = (menu, label) => { const i = labels(menu).indexOf(label); assert.ok(i >= 0, 'no ' + label + ' in ' + labels(menu)); fire(at(menu).querySelectorAll('.ag-row')[i], 'click'); };
  return { ui, calls, at, labels, click };
}

test('without browser storage the name and the server address typed are used', () => {
  const { ui, calls, at, click } = start();
  storage.refuse = true;
  ui.showTitle(TITLE);
  click('titleMenu', 'Multiplayer');
  const fields = at('titleMenu').querySelectorAll('.ag-field').map((row) => row.lastChild);
  ['Ada', '192.168.1.20:8642'].forEach((value, i) => { fields[i].value = value; fire(fields[i], 'input'); });
  click('titleMenu', 'Connect');
  assert.deepEqual(calls.find(([name]) => name === 'onConnect')?.[1], { address: '192.168.1.20:8642', name: 'Ada' });
});

test('changing a setting keeps the page where it is scrolled and every row up to date', () => {
  const { ui, at, click } = start(), menu = at('titleMenu');
  ui.showTitle(TITLE);
  click('titleMenu', 'Settings');
  click('titleMenu', 'Driving aids');
  menu.scrollTop = 140;
  click('titleMenu', 'Stability control');
  assert.equal(menu.scrollTop, 140);
  assert.match(menu.textContent, /Driving aids‹Custom›/, 'the preset follows the level');
  ui.nav('back');
  assert.equal(menu.scrollTop, 0, 'another page opens at its top');
  click('titleMenu', 'Sound');
  menu.scrollTop = 40;
  ui.showTitle(TITLE);
  assert.equal(menu.scrollTop, 0);
});

test('banners take turns: a flag at once, the engineer once the banner up is over, nothing stale', () => {
  const { ui, at } = start();
  // the banners that come up over ms, with the time each did
  const seen = (ms) => {
    const list = [];
    for (let t = 0; t <= ms; t += 100) { if (list.at(-1)?.[1] !== at('msgTxt').textContent) list.push([t, at('msgTxt').textContent]); wait(100); }
    return list;
  };
  ui.showHud();
  ui.message('Personal best', 'good', 3.5, 'time');
  ui.message('Gap ahead 1.2', 'info', 4, 'radio');
  assert.deepEqual(seen(5000), [[0, 'Personal best'], [3500, 'Gap ahead 1.2']]);
  wait(5000);
  ui.message('Final lap', 'flag', 3.5);
  ui.message('Personal best', 'good', 3.5, 'time');
  ui.message('Fastest lap', 'best', 2);
  ui.message('Gap ahead 0.9', 'info', 4, 'radio');
  assert.deepEqual(seen(8000), [[0, 'Final lap'], [1500, 'Personal best'], [3000, 'Fastest lap'], [5000, 'Gap ahead 0.9']]);
  ui.message('Chequered flag', 'flag', 6);
  assert.equal(at('msgTxt').textContent, 'Chequered flag');
  ui.message('Disqualified', 'warn', 9);
  wait(2000);
  ui.message('Box this lap', 'info', 4, 'radio');
  assert.deepEqual(seen(12000).map(([, text]) => text), ['Disqualified'], 'a line that would come over 6 s late is dropped');
  ui.message('Final lap', 'flag', 3.5);
  ui.message('Personal best', 'good', 3.5, 'time');
  ui.showResults({});
  ui.showHud();
  assert.deepEqual(seen(3000).map(([, text]) => text), ['Final lap'], 'what waited is dropped with the HUD');
});

test('the title\'s race summary follows the lobby and the race length', () => {
  const { ui, at } = start(), summary = () => at('tag').children.map((n) => n.textContent);
  ui.showTitle(TITLE);
  ui.setSetting('timeOfDay', 'noon');
  ui.setSetting('raceLength', 'lastlight');
  const alone = ['Test', '5.000 km  ·  10 minutes into the dusk  ·  20 cars', 'Golden hour → blue hour'];
  assert.deepEqual(summary(), alone);
  ui.showLobby({ connected: true, isHost: true, me: 1, status: '', lobby: { host: 1, state: 'lobby', players: [{ id: 1, name: 'Ada', car: 'ferrari_499p' }] } });
  assert.deepEqual(summary(), ['Test', '5.000 km  ·  3 laps  ·  20 cars', 'Midday sun']);
  ui.showLobby({ connected: false, status: '' });
  assert.deepEqual(summary(), alone);
});

test('the HUD\'s header and the pause menu name the session: a race, a time trial or qualifying', () => {
  const { ui, at, labels } = start(), header = () => at('session').textContent;
  const paused = () => { ui.showHud(); ui.showPause(); return labels('pauseMenu')[1]; };
  ui.showIntro({ ...INTRO, medals: [90, 80, 70], medal: 0 });
  assert.deepEqual([header(), paused()], ['Trial', 'Restart lap']);
  ui.showIntro({ ...INTRO, quali: [{ label: 'Pole', time: 90, code: 'ABC' }] });
  assert.deepEqual([header(), paused()], ['Quali', 'Restart lap']);
  ui.showIntro(INTRO);
  assert.deepEqual([header(), paused()], ['Race', 'Restart race']);
});

test('the tower marks the car just ahead or behind while it is within a second', () => {
  const { ui, at } = start();
  const update = (gaps, phase = 'racing') => {
    wait(1000);
    ui.update({
      phase, standings: gaps.map((gap, i) => ({ id: i, place: i + 1, code: 'C' + i, gap, isPlayer: i === 2 })), place: 3, cars: gaps.length, lap: 1, laps: 3, timeLeft: -1, raceTime: 60, lapTime: 60, lastLap: 0, bestLap: 0,
      sector: 0, sectors: [0, 1, 2].map(() => ({ time: 0, state: 'none' })), minimap: { playerIndex: 0, cars: [0, 0], n: 1 }, speed: 60, rpm: 9000, rpmShift: 12000, gear: 4, throttle: 1, brake: 0, boostEnergy: 1,
      energyName: 'Hybrid', aeroMode: 'high', evening: -1, startLights: 0,
    });
    return at('tower').querySelectorAll('.near').map((n) => n.textContent);
  };
  ui.showIntro(INTRO);
  ui.showHud();
  assert.deepEqual(update([0, 4.2, 5, 5.9, 5.95]), ['−0.800', '+0.900'], 'the two next to the player, not a third within the second');
  assert.deepEqual(update([0, 3.9, 5, 5.4, 5.95]), ['+0.400']);
  assert.deepEqual(update([0, 4.9, 5, 5.1, 5.95], 'formation'), []);
});

test('left and right move between the results\' two buttons, which stand side by side in portrait', () => {
  const { ui, at } = start(), focused = () => at('resultsMenu').querySelector('.focus').textContent;
  ui.showIntro(INTRO);
  ui.showResults({ classification: [], cars: 4, place: 2, laps: 3 });
  wait(1100);
  const [first, second] = at('resultsMenu').querySelectorAll('.ag-row').map((r) => r.textContent);
  ui.nav('right');
  assert.equal(focused(), second);
  ui.nav('left');
  assert.equal(focused(), first);
});

test('the prompts show the gamepad\'s buttons from its first press until a key is pressed', () => {
  const { ui, at } = start(), ag = at('titleMenu').parentNode.parentNode.parentNode, pad = () => ag.dataset.pad;
  ui.showTitle(TITLE);
  assert.equal(pad(), undefined);
  ui.nav('down');
  assert.equal(pad(), '1');
  fire(window, 'keydown', { code: 'ArrowDown' });
  assert.equal(pad(), undefined);
});

test('the results take no key or button for their first second, and later finishers refresh them in place', () => {
  const { ui, calls, at } = start(), key = (code, repeat = false) => fire(window, 'keydown', { code, repeat });
  const results = (place) => ({ classification: [], cars: 4, place, laps: 3 });
  ui.showHud();
  ui.showResults(results(2));
  const place = at('rsPlace').textContent, asked = () => calls.filter(([name]) => name === 'onRestart').length;
  key('Enter');
  ui.nav('accept');
  assert.equal(asked(), 0, 'held or pressed as they came up');
  wait(1100);
  key('ArrowDown', true);
  const rows = at('resultsMenu').querySelectorAll('.ag-row'), focus = rows.findIndex((r) => r.classes.has('focus'));
  assert.equal(focus, 0, 'a key still down from the drive repeats: not the menu\'s');
  ui.updateResults(results(3));
  assert.notEqual(at('rsPlace').textContent, place);
  assert.deepEqual([ui.screen, at('resultsMenu').querySelectorAll('.ag-row')[0] === rows[0]], ['results', true], 'the menu is left alone');
  key('Enter');
  assert.equal(asked(), 1);
});

test('the credits link each model\'s licence and state what was changed in it', () => {
  const { ui, at, click } = start();
  ui.showTitle(TITLE);
  click('titleMenu', 'Settings');
  click('titleMenu', 'Credits');
  const entries = at('titleMenu').querySelectorAll('.credit-model');
  for (const model of [...CAR_CATALOG.filter((c) => c.source), DRIVER_BODY, HELMET_DATA]) {
    const entry = entries.find((n) => n.firstChild.textContent === model.name), licence = entry.children[1].lastChild;
    assert.deepEqual([entry.firstChild.href, licence.textContent, licence.href], [model.source, model.licence, model.licenceUrl]);
    assert.match(licence.href, /^https:\/\/creativecommons\.org\//);
    assert.equal(entry.lastChild.textContent, model.changes);
  }
});

test('a screen reader gets rows it can read, one tab stop in a menu, the banners and the loading progress', () => {
  const { ui, at, click } = start(), menu = at('titleMenu');
  const rows = () => menu.querySelectorAll('.ag-row'), stops = () => rows().map((r) => r.tabIndex);
  ui.setLoading(0.42, 'Planting the forest');
  assert.equal(at('bootProgress').getAttribute('aria-valuenow'), '42');
  ui.showTitle(TITLE);
  click('titleMenu', 'Settings');
  click('titleMenu', 'Sound');
  assert.equal(menu.getAttribute('role'), 'group', 'a menu would hold nothing but its items');
  const [volume] = rows(), said = () => ['role', 'aria-label', 'aria-valuetext'].map((k) => volume.getAttribute(k));
  assert.deepEqual(said(), ['spinbutton', 'Master volume', '80%']);
  assert.equal(rows().at(-1).getAttribute('role'), 'button');
  ui.nav('down');
  assert.deepEqual(stops(), [-1, 0, -1, -1]);
  ui.showHud();
  ui.message('Final lap', 'flag', 3.5);
  ui.message('Personal best', 'good', 3.5);
  assert.equal(at('live').textContent, 'Final lap', 'said as its banner comes up');
  assert.equal(at('live').getAttribute('aria-live'), 'polite');
});
