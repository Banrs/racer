// The page the garage and the track selector share: something to look at, a strip of choices in groups under it, and
// what is known of the one on show beside it. Moving along the strip only shows; the choice is made with Select, and
// Back leaves everything as it was.
// A page (garage.js, tracks.js) is an object with
//   title, groups() -> [{ label, items: [{ id, name, mark? }] }], current() -> the id chosen now
//   show(id, parts, dir)   dir: which way along the strip it was reached (-1, 1), 0: opened on it. Fills parts.kicker, .name, .facts, .note and .stage for a choice
//   leaving?(id) -> a promise for the end of the picture's own way out, once it is selected, or null
//   choose(id)        makes it the player's; blocked?(id) -> why it cannot be chosen, or ''
//   open?(id), close?()
//   rows?             settings kept with it: [key, ...], each a stepper
//   turn?(turn, tilt)  held keys and sticks turn the picture (where the game does not do it itself: ui.look)
//   look?             { drag(dx, dy, dt), release(), zoom(k) }: the picture turns under a hand; layout?(free) says which
//                     part of the screen the panels leave free, as shares of it
//   help              [[keys, pad button or null, what they do], ...]
import { SETTINGS_SCHEMA, el } from './settings.js';
import { clamp } from '../core/math.js';

const browseHtml = `<section class="ag-sec ag-browse" role="group">
  <div class="br-stage" data-r="brStage"></div>
  <div class="br-wipe" data-r="brWipe" aria-hidden="true" hidden></div>
  <div class="br-top"><button type="button" class="br-back" data-r="brBack"><i aria-hidden="true">‹</i> Back</button><h1 data-r="brTitle"></h1></div>
  <div class="br-info" data-r="brInfo">
    <div class="br-head" aria-live="polite"><p class="br-kick" data-r="brKick"></p><h2 data-r="brName"></h2></div>
    <dl class="br-facts" data-r="brFacts"></dl>
    <div class="br-rows" data-r="brRows"></div>
    <p class="br-note" data-r="brNote"></p>
  </div>
  <div class="br-free" data-r="brFree"></div>
  <div class="br-foot">
    <div class="br-strip" role="radiogroup" data-r="brStrip"></div>
    <button type="button" class="br-go" data-r="brGo"></button>
  </div>
  <div class="ap-help br-help" aria-hidden="true" data-r="brHelp"></div>
</section>`;

const KEYS = { ArrowLeft: 'left', ArrowRight: 'right', ArrowUp: 'up', ArrowDown: 'down', Enter: 'accept', NumpadEnter: 'accept', Space: 'accept', Escape: 'back', Backspace: 'back' };

// R: the page's nodes by name; api: the settings (ui.js); onLeave(): back to the menu that opened it
function createBrowse(section, R, api, onLeave) {
  const b = { page: null, id: null };
  let items = [], rows = [], row = 0, left = false;       // (left: selected, on its way out)

  // ---- the strip
  function fillStrip() {
    items = [];
    R.brStrip.replaceChildren(...b.page.groups().map(({ label, items: list }) => {
      const g = el('div', 'br-group');
      if (label) g.append(el('span', 'br-cls', label));
      const line = el('div', 'br-line');
      for (const it of list) {
        const n = el('button', 'br-item'), at = items.length;
        n.type = 'button';
        n.setAttribute('role', 'radio');
        if (label) n.setAttribute('aria-label', it.name + ', ' + label);
        if (it.mark) { const m = el('span', 'br-mark'); m.innerHTML = it.mark; n.append(m); }
        n.append(el('span', '', it.name));
        n.addEventListener('click', () => { focusRow(0, true); show(at); });
        n.addEventListener('focus', () => { row = 0; });
        items.push({ id: it.id, node: n });
        line.append(n);
      }
      g.append(line);
      return g;
    }));
  }
  function show(at, dir = Math.sign(at - items.findIndex((it) => it.id === b.id))) {
    const it = items[at];
    if (!it) return;
    b.id = it.id;
    items.forEach(({ node }, k) => {
      node.setAttribute('aria-checked', String(k === at));
      node.tabIndex = k === at ? 0 : -1;
    });
    it.node.focus({ preventScroll: true });
    centre();
    fill(dir);
  }
  // the strip scrolls sideways where it is wider than the screen: the choice on show in the middle of it
  function centre() {
    const node = items.find((it) => it.id === b.id)?.node;
    if (!node) return;
    const r = node.getBoundingClientRect(), h = R.brStrip.getBoundingClientRect();
    R.brStrip.scrollLeft += r.left + r.width / 2 - h.left - h.width / 2;
  }
  // what the page says of the choice on show, and whether it can be made
  function fill(dir = 0) {
    const p = b.page;
    p.show(b.id, { kicker: R.brKick, name: R.brName, facts: R.brFacts, note: R.brNote, stage: R.brStage }, dir);
    const no = p.blocked?.(b.id) || '';
    R.brGo.textContent = no || (b.id === p.current() ? 'Selected' : 'Select');
    R.brGo.disabled = !!no;
    R.brGo.classList.toggle('now', b.id === p.current());
    layout();
  }

  // ---- the settings kept with it, as steppers
  const optionOf = (key) => { const v = api.get(key), at = api.stepOptions(key).findIndex((o) => o[0] === v); return { at, text: (api.options(key).find((o) => o[0] === v) ?? SETTINGS_SCHEMA[key].options.find((o) => o[0] === v) ?? [v, String(v)])[1] }; };
  function step(key, dir) {
    const opts = api.stepOptions(key), to = opts[clamp(optionOf(key).at + dir, 0, opts.length - 1)];
    if (to && to[0] !== api.get(key)) { api.set(key, to[0]); fillRows(); fill(); }
  }
  function fillRows() {
    const want = b.page.rows?.() ?? [];
    if (want.map((w) => w.key + !!w.fixed).join() !== rows.map((r) => r.key + !!r.fixed).join()) {
      R.brRows.replaceChildren(...(rows = want.map(({ key, fixed }, k) => {
        const node = el('div', 'br-set'), prev = el('i', 'arr', '‹'), val = el('b'), next = el('i', 'arr', '›');
        node.append(el('span', '', SETTINGS_SCHEMA[key].label), prev, val, next);
        if (!fixed) {
          node.setAttribute('role', 'spinbutton');
          node.setAttribute('aria-label', SETTINGS_SCHEMA[key].label);
          node.tabIndex = 0;
          prev.addEventListener('click', () => step(key, -1));
          next.addEventListener('click', () => step(key, 1));
          node.addEventListener('focus', () => { row = k + 1; });
        }
        return { key, fixed, node, prev, val, next };
      })).map((r) => r.node));
    }
    rows.forEach((r, k) => {
      const { at, text } = optionOf(r.key), last = api.stepOptions(r.key).length - 1;
      r.val.textContent = want[k].fixed || text;
      r.node.classList.toggle('fixed', !!r.fixed);
      r.node.setAttribute('aria-valuetext', r.val.textContent);
      r.prev.classList.toggle('off', !!r.fixed || at <= 0); r.next.classList.toggle('off', !!r.fixed || at >= last);
    });
    row = Math.min(row, rows.length);
  }
  function focusRow(k, quiet) {
    row = k;
    if (!quiet) (k ? rows[k - 1].node : items.find((it) => it.id === b.id)?.node)?.focus({ preventScroll: true });
  }

  // ---- opening and leaving
  b.open = (page) => {
    b.page = page; row = 0; rows = []; left = false; b.id = null;
    section.setAttribute('aria-label', page.title);
    section.dataset.page = page.name;
    R.brTitle.textContent = page.title;
    R.brStrip.setAttribute('aria-label', page.title);
    R.brStage.replaceChildren(); R.brRows.replaceChildren(); R.brStrip.scrollLeft = 0;
    R.brStage.classList.toggle('hand', !!page.look);
    R.brHelp.replaceChildren(...page.help.map(([keys, pad, text]) => {
      const n = el('span');
      keys.forEach((k) => n.append(el('kbd', '', k)));
      if (pad) n.append(el('kbd', 'pad', pad));
      n.append(text);
      return n;
    }));
    fillStrip(); fillRows();
    const id = page.current();
    page.open?.(id);
    show(Math.max(0, items.findIndex((it) => it.id === id)), 0);
  };
  // The page is gone, by its own Back or Select or because another screen came up.
  b.closed = () => {
    const p = b.page;
    if (!p) return;
    b.page = null; section.classList.remove('gone'); R.brWipe.hidden = true; hands.clear();
    p.close?.();
  };
  // (chosen first: the circuit it makes the player's may already have put the loading screen up)
  const leave = (chosen) => {
    const p = b.page;
    if (!p || left) return;
    const end = () => { if (b.page !== p) return; if (chosen !== null) p.choose(chosen); b.closed(); onLeave(); };
    const way = chosen !== null && p.leaving?.(chosen);
    if (!way) { end(); return; }
    left = true; section.classList.add('gone');
    way.then(end);
  };
  const accept = () => { if (!b.page.blocked?.(b.id)) leave(b.id); };
  // something it shows changed elsewhere (a lobby's settings)
  b.refresh = () => { if (b.page) { fillRows(); fill(); } };

  // ---- input: a = left, right, up, down, accept, back
  b.nav = (a) => {
    if (!b.page || left) return;
    if (a === 'accept') accept();
    else if (a === 'back') leave(null);
    else if (a === 'left' || a === 'right') {
      const dir = a === 'left' ? -1 : 1, n = items.length;
      if (row) { if (!rows[row - 1].fixed) step(rows[row - 1].key, dir); }
      else show((items.findIndex((it) => it.id === b.id) + dir + n) % n, dir);
    } else if (rows.length) {
      // (from the strip, at the foot of the page, up to the steppers and round)
      const free = [0, ...rows.flatMap((r, k) => (r.fixed ? [] : [k + 1]))], at = free.indexOf(row);
      focusRow(free[(at + (a === 'up' ? -1 : 1) + free.length) % free.length]);
    }
  };
  // A keydown: true when it was the page's. The keys that turn the picture are left to the game's input.
  b.key = (e) => {
    const a = KEYS[e.code], t = e.target?.tagName;
    if (!a || (!rows.length && b.page.look && (a === 'up' || a === 'down'))) return false;
    if (a === 'accept' && (t === 'A' || t === 'BUTTON') && e.target.getAttribute('role') !== 'radio') return false;      // (it presses itself)
    if (!(e.repeat && (a === 'accept' || a === 'back'))) b.nav(a);
    return true;
  };
  R.brBack.addEventListener('click', () => leave(null));
  R.brGo.addEventListener('click', accept);

  // The wall between two studios, crossing the picture: x from 1, its right edge, to -1, its left; null: none
  b.wipe = (x) => {
    R.brWipe.hidden = x === null;
    if (x !== null) R.brWipe.style.transform = 'translateX(' + (x * 130).toFixed(1) + '%)';
  };

  // ---- the picture under a hand: one finger or the mouse turns it, two fingers or the wheel zoom
  const hands = new Map();
  const spread = () => { const [p, q] = [...hands.values()]; return Math.hypot(p.x - q.x, p.y - q.y); };
  R.brStage.addEventListener('pointerdown', (e) => {
    if (!b.page?.look || hands.size > 1) return;
    try { R.brStage.setPointerCapture(e.pointerId); } catch { /* synthetic pointer */ }
    hands.set(e.pointerId, { x: e.clientX, y: e.clientY, t: e.timeStamp });
    R.brStage.classList.add('held');
  });
  R.brStage.addEventListener('pointermove', (e) => {
    const h = hands.get(e.pointerId), look = b.page?.look;
    if (!h || !look) return;
    const wide = hands.size === 2 && spread(), dx = e.clientX - h.x, dy = e.clientY - h.y, dt = (e.timeStamp - h.t) / 1000;
    h.x = e.clientX; h.y = e.clientY; h.t = e.timeStamp;
    if (wide) { look.zoom(wide / Math.max(1, spread())); return; }
    const tall = section.clientHeight || 1;
    look.drag(dx / tall, dy / tall, dt);
  });
  const lift = (e) => { if (hands.delete(e.pointerId) && !hands.size) { R.brStage.classList.remove('held'); b.page?.look?.release(); } };
  R.brStage.addEventListener('pointerup', lift);
  R.brStage.addEventListener('pointercancel', lift);
  R.brStage.addEventListener('wheel', (e) => { b.page?.look?.zoom(Math.exp(clamp(e.deltaY * (e.deltaMode ? 16 : 1), -120, 120) * 0.0016)); }, { passive: true });

  function layout() {
    const s = section.getBoundingClientRect(), f = R.brFree.getBoundingClientRect();
    if (s.width && s.height) b.page?.layout?.({ left: (f.left - s.left) / s.width, right: (f.left + f.width - s.left) / s.width, top: (f.top - s.top) / s.height, bottom: (f.top + f.height - s.top) / s.height });
  }
  new ResizeObserver(() => { if (b.page) layout(); }).observe(R.brFree);
  new ResizeObserver(() => { if (b.page) centre(); }).observe(R.brStrip);       // (a phone turned round)
  return b;
}

// A figure of the facts: what it is, the figure with its unit, and a word on it
function fact(label, value, unit, detail) {
  const n = el('div'), dd = el('dd', '', value);
  if (unit) dd.append(el('small', '', ' ' + unit));
  n.append(el('dt', '', label), dd);
  if (detail) n.append(el('dd', 'br-more', detail));
  return n;
}

export { browseHtml, createBrowse, fact };
