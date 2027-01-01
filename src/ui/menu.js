// The menu widget, the controls as a table, and the dial of the evening's sun.
import { clamp, mod } from '../core/math.js';
import { sunElevDeg, isClock } from '../core/sun.js';
import { SETTINGS_SCHEMA, DASH, el } from './settings.js';

let uid = 0;
// The evening's dial: the sun on its way down to the horizon. t: the game's scale of the evening (core/sun.js); the path
// spans 33 degrees of elevation to 6.5 below the horizon, which it crosses 33 / 39.5 of the way along.
const DIAL_SVG = '<svg class="ag-dial" viewBox="0 0 64 32" aria-hidden="true"><path class="arc" d="M5 4.5 L59 30.75"/><path class="hz" d="M0 26.4H64"/><circle class="sun" r="3.2" stroke-width="1.4"/></svg>';
function placeSun(c, t) {
  const high = sunElevDeg(isClock(t) ? t : clamp(t, -1, 2)), p = clamp((33 - high) / 39.5, 0, 1), cx = (5 + 54 * p).toFixed(1), down = high < -0.6;
  if (c.getAttribute('cx') === cx) return;
  c.setAttribute('cx', cx); c.setAttribute('cy', (4.5 + 26.25 * p).toFixed(1));
  c.setAttribute('fill', down ? 'none' : high > 15 ? '#fff1c9' : high > 4 ? '#ffd98a' : '#ff8655'); c.setAttribute('stroke', down ? '#9fd8ff' : 'none');
}

// The controls, as key caps and gamepad buttons ('/': or)
const CONTROLS = [
  ['Steer', '← → / A D', 'L\u00a0stick'],
  ['Throttle', '↑ / W', 'RT'],
  ['Brake', '↓ / S / Space', 'LT'],
  ['Hybrid boost · F1 Overtake on/off', 'Shift', 'A'],
  ['Shift down · up', 'Q E / Z X', 'X B / LB RB'],
  ['Handbrake', 'H'],
  ['Flashback (hotlap, hold)', 'F', 'R3'],
  ['Camera', 'C', 'Y'],
  ['Look back', 'B', 'L3'],
  ['Cockpit dash page', 'M', 'D-pad ↑'],
  ['RB17 doors · left / right when stopped', 'U / I'],
  ['RB17 wiper / lights · auto, on, off', 'K / L'],
  ['Reset to track', 'R', 'Back'],
  ['Pause', 'Esc / P', 'Start'],
];
function buildLegend() {
  const g = el('div', 'ag-card ag-keys');
  g.setAttribute('role', 'group');
  g.setAttribute('aria-label', 'Controls');
  const caps = (keys, cls) => {
    const n = el('span');
    for (const key of keys.split(' ')) n.append(key === '/' || key === DASH ? el('span', 'or', key) : el('kbd', cls, key));
    return n;
  };
  g.append(...['Controls', 'Keyboard', 'Gamepad'].map((name) => el('h3', '', name)));
  for (const [name, keys, pad = DASH] of CONTROLS) g.append(el('b', '', name), caps(keys), caps(pad, 'pad'));
  return g;
}

// A menu that comes up under a driver's hands (the results) must not take the car's keys. navGuard() ignores every
// input for ms after arm(now); a key held since before then (the keyboard only repeats it) is ignored until it is
// pressed anew. blocks(now, key, repeat): true to ignore; key and repeat are a keydown's code and repeat flag, and a
// click or a gamepad button (which reports presses only) gives none. Before the first arm() nothing is ignored.
function navGuard(ms = 1000) {
  let until = 0, armed = false;
  const pressed = new Set();
  return {
    arm(now) { until = now + ms; armed = true; pressed.clear(); },
    blocks(now, key, repeat) {
      if (!armed) return false;
      if (key != null) { if (!repeat) pressed.add(key); else if (!pressed.has(key)) return true; }
      return now < until;
    },
  };
}

// Menu: one focusable column of rows (actions, sub-pages, settings) with page stack and scroll-into-view.
// api: a setting as its row shows it, and its step (ui.js); m.guard (a navGuard, optional) can refuse the menu's input.
function createMenu(host, hintEl, api) {
  const m = { pages: null, page: '', stack: [], rows: [], index: 0, guard: null };
  host.setAttribute('role', 'group');
  const hintId = hintEl && 'ag-hint-' + (++uid) + '-';
  const hintText = (it) => (typeof it.hint === 'function' ? it.hint() : it.hint ?? (it.key ? SETTINGS_SCHEMA[it.key].hint : ''));

  // Three kinds of row, each with its own look on the right:
  //   a setting: its value in a ‹ value › stepper, changed in place
  //   a further page: a › alone, with a summary of what is inside beside the label
  //   an action: nothing (the page's main action: →); a setting shown but not changeable here: its value, dimmed
  function makeRow(it, i) {
    const name = it.back ? '‹ Back' : it.key ? SETTINGS_SCHEMA[it.key].label : it.label;
    const node = el('div', 'ag-row' + (it.primary ? ' primary' : '') + (it.back ? ' back' : '') + (it.horizontal ? ' quick' : '') + (it.disabled ? ' disabled' : ''));
    const lab = el('span', 'lab', name), row = { node, item: it };
    node.setAttribute('role', it.key ? 'spinbutton' : 'button');
    if (it.disabled) node.setAttribute('aria-disabled', 'true');
    node.append(lab);
    if (it.icon) node.insertAdjacentHTML('afterbegin', it.icon);
    if (it.key) {
      const { text, share, first, last } = api.show(it.key), val = el('span', 'val'), box = el('span', 'step');
      if (share !== undefined) { const bar = el('span', 'sl'), part = el('i'); part.style.transform = 'scaleX(' + share.toFixed(3) + ')'; bar.append(part); val.append(bar); }
      row.prev = el('span', 'arr' + (first ? ' off' : ''), '‹'); row.next = el('span', 'arr' + (last ? ' off' : ''), '›');
      box.append(row.prev, el('b', '', text), row.next);
      val.append(box);
      node.append(val);
      node.setAttribute('aria-label', name); node.setAttribute('aria-valuetext', text);
    } else if (it.detail && it.page) { node.classList.add('sub'); lab.append(el('small', 'sum', it.detail())); }
    else if (it.detail) node.append(el('span', 'val ro', it.detail()));
    if (it.primary || it.page) node.append(el('span', 'go', it.primary ? '→' : '›'));
    if (hintEl) {
      row.hint = el('span', '', hintText(it));
      row.hint.id = hintId + i;
      node.setAttribute('aria-describedby', row.hint.id);
      hintEl.append(row.hint);
    }
    node.addEventListener('pointerenter', (e) => { if (e.pointerType !== 'touch') m.focus(i, true); });
    node.addEventListener('click', (e) => {
      if (m.guard?.blocks(performance.now())) return;
      m.focus(i, true);
      if (it.key && (e.target === row.prev || e.target === row.next)) api.step(it.key, e.target === row.prev ? -1 : 1);
      else m.accept();
    });
    return row;
  }

  m.show = (name, focus = 0) => {
    const def = m.pages[name], top = name === m.page ? host.scrollTop : 0;      // (a page shown again stays where it is)
    m.page = name; m.rows = [];
    host.textContent = '';
    if (hintEl) hintEl.textContent = '';
    host.setAttribute('data-page', name);
    host.setAttribute('aria-label', def.title || 'Main menu');
    if (def.title) { const hd = el('div', 'ag-mhead', def.title); hd.setAttribute('role', 'presentation'); host.append(hd); }
    for (const it of def.items) {
      if (it.node) { host.append(it.node()); continue; }
      const row = makeRow(it, m.rows.length);
      m.rows.push(row);
      host.append(row.node);
    }
    host.scrollTop = top;
    m.focus(focus);
    m.onShow?.(name);
  };
  m.focus = (i, quiet) => {
    const row = m.rows[m.index = mod(i, m.rows.length)];
    for (const r of m.rows) {
      r.node.classList.toggle('focus', r === row);
      r.node.tabIndex = r === row ? 0 : -1;
      r.hint?.classList.toggle('current', r === row);
    }
    if (row.hint && typeof row.item.hint === 'function') row.hint.textContent = hintText(row.item);
    if (quiet) return;
    row.node.focus({ preventScroll: true });
    const r = row.node.getBoundingClientRect(), hr = host.getBoundingClientRect();
    if (r.top < hr.top) host.scrollTop -= hr.top - r.top; else if (r.bottom > hr.bottom) host.scrollTop += r.bottom - hr.bottom;
  };
  m.move = (dir) => {
    const n = m.rows.length, i = m.index + dir;
    // past the first or last row: what lies beyond it (a card or a table under the rows) scrolls into view half a
    // page at a time before the focus wraps round
    const room = dir < 0 ? host.scrollTop : host.scrollHeight - host.clientHeight - host.scrollTop;
    if ((i < 0 || i >= n) && room > (n === 1 ? 1 : host.clientHeight * 0.25)) { host.scrollTop += dir * Math.min(room, host.clientHeight * 0.5); return; }
    m.focus(i);
  };
  m.accept = () => {
    const it = m.rows[m.index].item;
    if (it.disabled) return;
    if (it.key) api.step(it.key, 1, true);
    else if (it.back) m.back();
    else if (it.page) m.enter(it.page);
    else it.run?.();
  };
  // (a page with an open() of its own is a screen beside the menu, which stays where it is: ui/browse.js)
  m.enter = (name) => { if (m.pages[name].open) { m.pages[name].open(); return; } m.stack.push([m.page, m.index]); m.show(name); };
  m.back = () => { if (m.stack.length) m.show(...m.stack.pop()); else m.pages[m.page].onBack?.(); };
  m.nav = (a, key, repeat) => {
    if (m.guard?.blocks(performance.now(), key, repeat)) return;
    if (a === 'up') m.move(-1);
    else if (a === 'down') m.move(1);
    else if (a === 'left' || a === 'right') {
      const { item } = m.rows[m.index], dir = a === 'left' ? -1 : 1;
      if (item.key) api.step(item.key, dir);
      else if (item.horizontal && m.rows[m.index + dir]?.item.horizontal) m.focus(m.index + dir);
    }
    else if (a === 'accept') m.accept();
    else if (a === 'back') m.back();
  };
  m.open = (pages, name = 'main') => { m.pages = pages; m.page = ''; m.stack = []; m.show(name); };
  return m;
}

export { DIAL_SVG, placeSun, buildLegend, navGuard, createMenu };
