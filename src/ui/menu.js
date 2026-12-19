// Focusable menu widget, controls legend, evening sun dial, and contour-map backdrop.
import { clamp } from '../core/math.js';
import { sunElevDeg, isClock } from '../core/sun.js';
import { SETTINGS_SCHEMA, DASH, el } from './settings.js';

let uid = 0;
// Evening dial: the sun sliding down its path toward the horizon line. t follows the game's evening (as main.js
// setEvening: -1 high afternoon sun at 33 deg, 0 golden hour at 11 deg, 1 deep blue hour at -6.5 deg); the arc spans
// 33 deg .. -6.5 deg and crosses the horizon line 33/39.5 of the way along.
const DIAL_SVG = '<svg viewBox="0 0 64 32" aria-hidden="true"><path class="arc" d="M5 4.5 L59 30.75"/><line class="hz" x1="0" y1="26.4" x2="64" y2="26.4"/><circle class="sun" r="3.2" cx="5" cy="4.5" fill="#ffd98a"/></svg>';
function placeSun(c, t) {
  const el0 = sunElevDeg(isClock(t) ? t : clamp(t, -1, 2)), p = clamp((33 - el0) / 39.5, 0, 1);
  c.setAttribute('cx', (5 + 54 * p).toFixed(1));
  c.setAttribute('cy', (4.5 + 26.25 * p).toFixed(1));
  if (el0 < -0.6) { c.setAttribute('fill', 'none'); c.setAttribute('stroke', '#9fd8ff'); c.setAttribute('stroke-width', '1.4'); }
  else { c.setAttribute('fill', el0 > 15 ? '#fff1c9' : el0 > 4 ? '#ffd98a' : '#ff8a5b'); c.removeAttribute('stroke'); }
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
    ['RB17 doors · left / right when stopped', ['U', '/', 'I'], null],
    ['RB17 wiper / lights · auto, on, off', ['K', '/', 'L'], null],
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
// m.guard (a navGuard, optional) can refuse the menu's input: nav and a row's click ask it first.
function createMenu(host, hintEl, api) {
  const m = { pages: null, page: '', stack: [], rows: [], index: 0, guard: null };
  host.setAttribute('role', 'menu');
  host.setAttribute('aria-orientation', 'vertical');
  // All descriptions share one grid cell. Its height follows the tallest
  // wrapped description on this page, even after a font or viewport change.
  // Moving the pointer can then change the description without moving a row
  // back under the pointer and triggering a second pointerenter.
  const hintText = (it) => typeof it.hint === 'function' ? it.hint() : it.hint ?? (it.key ? SETTINGS_SCHEMA[it.key].hint : '');
  const hintId = hintEl && 'ag-hint-' + (++uid) + '-';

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
    if (nv !== v) {
      api.set(key, nv);
      if (m.rows[m.index] !== row) return;  // a setting can rebuild this page
      refresh(row);
      if (hintEl) for (const r of m.rows) if (typeof r.item.hint === 'function') r.hint.textContent = hintText(r.item);
    }
  }

  m.show = (name, focus) => {
    const def = m.pages[name];
    m.page = name; m.rows = [];
    host.textContent = '';
    if (hintEl) hintEl.textContent = '';
    host.setAttribute('data-page', name);
    host.setAttribute('aria-label', def.title || 'Main menu');
    if (def.title) { const hd = el('div', 'ag-mhead', def.title); hd.setAttribute('role', 'presentation'); host.append(hd); }
    for (const it of def.items) {
      if (it.node) { host.append(it.node()); continue; }
      const node = el('div', 'ag-row' + (it.primary ? ' primary' : '') + (it.back ? ' back' : '') + (it.horizontal ? ' quick' : '') + (it.cls ? ' ' + it.cls : ''));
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
      if (hintEl) {
        row.hint = el('span', '', hintText(it));
        row.hint.id = hintId + i;
        node.setAttribute('aria-describedby', row.hint.id);
        hintEl.append(row.hint);
      }
      node.addEventListener('pointerenter', (e) => { if (e.pointerType !== 'touch') m.focus(i, true); });
      node.addEventListener('click', (e) => {
        if (m.guard && m.guard.blocks(performance.now())) return;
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
    for (let k = 0; k < n; k++) {
      m.rows[k].node.classList.toggle('focus', k === i);
      m.rows[k].hint?.classList.toggle('current', k === i);
    }
    const row = m.rows[i];
    if (row.hint && typeof row.item.hint === 'function') row.hint.textContent = hintText(row.item);
    if (quiet) return;
    try { row.node.focus({ preventScroll: true }); } catch (e) { /* focus is a nicety */ }
    const r = row.node.getBoundingClientRect(), hr = host.getBoundingClientRect();
    if (r.top < hr.top) host.scrollTop -= hr.top - r.top; else if (r.bottom > hr.bottom) host.scrollTop += r.bottom - hr.bottom;
  };
  m.move = (dir) => {
    const n = m.rows.length;
    let i = m.index;
    for (let k = 0; k < n; k++) { i = (i + dir + n) % n; if (m.rows[i].node.offsetParent !== null) break; }
    // past the first or last row: what lies beyond it (a card or a table under the rows) scrolls into view half a
    // page at a time before the focus wraps round
    const room = dir < 0 ? host.scrollTop : host.scrollHeight - host.clientHeight - host.scrollTop;
    if ((i - m.index) * dir <= 0 && room > (n === 1 ? 1 : host.clientHeight * 0.25)) { host.scrollTop += dir * Math.min(room, host.clientHeight * 0.5); return; }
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
  m.nav = (a, key, repeat) => {
    if (m.guard && m.guard.blocks(performance.now(), key, repeat)) return;
    if (a === 'up') m.move(-1);
    else if (a === 'down') m.move(1);
    else if (a === 'left' || a === 'right') {
      const row = m.rows[m.index], dir = a === 'left' ? -1 : 1;
      if (row?.item.key) step(row, dir, false);
      else if (row?.item.horizontal && m.rows[m.index + dir]?.item.horizontal) m.focus(m.index + dir);
    }
    else if (a === 'accept') m.accept();
    else if (a === 'back') m.back();
  };
  m.open = (pages, name) => { m.pages = pages; m.stack = []; m.show(name || 'main', 0); };
  return m;
}

export { DIAL_SVG, placeSun, buildLegend, drawTopo, navGuard, createMenu };
