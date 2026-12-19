// The menus' input guard (src/ui/menu.js navGuard): a menu that comes up mid-drive does not take the car's keys.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

// createMenu builds its rows from DOM elements: the few members it uses stand in for them
const node = () => ({
  children: [], listeners: {}, className: '', textContent: '', tabIndex: 0, scrollTop: 0, offsetParent: {}, style: {},
  classes: new Set(), attrs: {},
  get classList() { return { toggle: (name, on) => on ? this.classes.add(name) : this.classes.delete(name), add: name => this.classes.add(name) }; },
  setAttribute(key, value) { this.attrs[key] = value; }, focus() {}, getBoundingClientRect: () => ({ top: 0, bottom: 0 }),
  append(...kids) { this.children.push(...kids); },
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
});
globalThis.document ??= { createElement: node };
const { navGuard, createMenu } = await import('../src/ui/menu.js');

test('navGuard: nothing for a second, and a key held since before only once it is pressed anew', () => {
  const g = navGuard();
  assert.deepEqual([g.blocks(100, 'Enter', false), g.blocks(100, 'KeyW', true), g.blocks(100)], [false, false, false], 'not armed: everything passes');
  g.arm(5000);
  // within the second: a new press of Space (the brake), Enter, a click or a gamepad button
  assert.equal(g.blocks(5010, 'Space', false), true);
  assert.equal(g.blocks(5400), true);
  assert.equal(g.blocks(5999, 'Enter', false), true);
  assert.equal(g.blocks(5999.9), true);
  // W held since the drive only repeats: ignored within the second and after it, until it is pressed anew
  for (const t of [5030, 5500, 6000, 6500, 9000]) assert.equal(g.blocks(t, 'KeyW', true), true, 'W still held at ' + t);
  assert.equal(g.blocks(9100, 'KeyW', false), false);
  assert.equal(g.blocks(9600, 'KeyW', true), false);
  // past the second everything else acts, and so does the repeat of a key first pressed within it
  assert.equal(g.blocks(6000), false);
  assert.equal(g.blocks(6001, 'ArrowDown', false), false);
  assert.equal(g.blocks(6400, 'ArrowDown', true), false);
  assert.equal(g.blocks(6400, 'Space', true), false);
  // armed again (the next results): all of it starts over
  g.arm(20000);
  assert.equal(g.blocks(20500, 'KeyW', true), true);
  assert.equal(g.blocks(21500, 'KeyW', true), true);
  assert.equal(g.blocks(21500, 'Enter', false), false);
  const short = navGuard(250);
  short.arm(1000);
  assert.deepEqual([short.blocks(1249), short.blocks(1250)], [true, false]);
});

test('a menu with a guard asks it before a key, a gamepad button or a click acts', () => {
  const ran = [], pages = { main: { items: [{ label: 'Race again', primary: true, run: () => ran.push('again') }, { label: 'Back to title', run: () => ran.push('title') }] } };
  const m = createMenu(node(), null, {});
  const click = (i) => { for (const fn of m.rows[i].node.listeners.click) fn({ target: m.rows[i].node }); };
  // the results as they come up, the driver still braking with S and Space
  m.guard = navGuard();
  m.guard.arm(performance.now());
  m.open(pages, 'main');
  m.nav('down', 'KeyS', true); m.nav('accept', 'Space', false); m.nav('accept'); click(1);
  assert.deepEqual([m.index, ran], [0, []], 'nothing moved, nothing ran');
  // over a second later (the guard was armed that long ago): S, never let go, still does nothing; new input acts
  m.guard.arm(performance.now() - 1001);
  m.nav('down', 'KeyS', true);
  assert.equal(m.index, 0);
  m.nav('down', 'KeyS', false);
  assert.equal(m.index, 1);
  m.nav('down', 'KeyS', true);
  assert.equal(m.index, 0, 'a key pressed anew repeats');
  m.nav('accept', 'Enter', false); click(1); m.nav('accept');
  assert.deepEqual(ran, ['again', 'title', 'title']);
  // a menu without a guard (title, pause) acts at once
  const plain = createMenu(node(), null, {});
  plain.open(pages, 'main');
  plain.nav('down', 'KeyS', true); plain.nav('accept');
  assert.deepEqual(ran.slice(3), ['title']);
});

test('each menu reserves all description rows and exposes just the focused one', () => {
  const hints = node(), m = createMenu(node(), hints, {});
  let text = 'One line';
  const items = [{ label: 'A', hint: () => text }, { label: 'B', hint: 'A considerably longer sentence that wraps on a phone.' }, { label: 'C' }];
  m.open({ main: { items } });
  const selected = () => hints.children.filter(n => n.classes.has('current'));
  const [a, b, c] = hints.children;
  assert.equal(hints.children.length, 3);
  assert.deepEqual(selected(), [a]);
  for (const r of m.rows) assert.equal(r.node.attrs['aria-describedby'], r.hint.id);
  m.nav('down');
  assert.deepEqual(selected(), [b]);
  const hover = (i, pointerType) => m.rows[i].node.listeners.pointerenter[0]({ pointerType });
  hover(2, 'touch');
  assert.deepEqual(selected(), [b]);
  hover(2, 'mouse');
  assert.deepEqual(selected(), [c]);
  text = 'A changed description';
  m.nav('down');
  assert.deepEqual(selected(), [a]);
  assert.equal(a.textContent, text);
  assert.equal(b.textContent, items[1].hint);
  assert.equal(c.textContent, '');
});

test('the results menu is guarded from the moment the results come up', () => {
  // ui.js needs a browser, so read it: the guard is armed when the results are shown, and a key's code and repeat reach it
  const ui = readFileSync(new URL('../src/ui/ui.js', import.meta.url), 'utf8');
  assert.match(ui, /const resultsMenu = createMenu\(R\.resultsMenu, null, api\);\n\s*resultsMenu\.guard = navGuard\(\);/);
  const show = ui.slice(ui.indexOf('ui.showResults = '), ui.indexOf('ui.updateResults = '));
  assert.ok(show.indexOf('resultsMenu.guard.arm(performance.now())') > 0 && show.indexOf('resultsMenu.guard.arm(') < show.indexOf('setScreen('), 'armed before the screen changes');
  assert.match(ui, /ui\.nav = \(a, key, repeat\) => \{[\s\S]{0,600}if \(m\) m\.nav\(a, key, repeat\);/);
  assert.match(ui, /ui\.nav\(a, k, e\.repeat\)/);
});
