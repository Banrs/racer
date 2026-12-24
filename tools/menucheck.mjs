// node tools/menucheck.mjs [Alpenglow.html] [optional screenshot directory]
// Check the actual built game. Chrome gets a fresh profile and no network.
import assert from 'node:assert/strict';
import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import { chromium } from 'playwright';

const [file = 'Alpenglow.html', dir] = process.argv.slice(2);
const sizes = [[1920, 1080], [1440, 900], [1280, 800], [1024, 768], [768, 1024], [667, 375], [1366, 768], [1024, 576], [844, 390], [390, 844], [320, 568], [1280, 720]];
const settings = ['Settings'];
const pages = [[], settings, ...['Camera & HUD', 'Driving aids', 'Graphics', 'Sound', 'Controls', 'Credits'].map(k => [...settings, k]), [...settings, 'Graphics', 'HDR calibration']];
const single = ['Singleplayer'];
if (dir) await mkdir(dir, { recursive: true });

function menuCheck({ which, paths }) {
  const host = document.querySelector('[data-r="' + which + 'Menu"]');
  const hint = document.querySelector('[data-r="' + which + 'Hint"]');
  const rows = () => [...host.querySelectorAll('.ag-row[role]')];
  const rect = n => { const b = n.getBoundingClientRect(); return [b.left, b.top, b.width, b.height]; };
  const layout = () => [...rect(host), ...rect(hint), ...rows().flatMap(rect)];
  const u = window.__ag.ui;
  let movement = 0, count = 0;
  const problems = new Set();
  for (const path of paths) {
    for (const item of path) {
      const target = rows().find(r => r.querySelector('.lab')?.firstChild.textContent === item);
      if (!target) throw Error('Missing menu item ' + item);
      target.click();
    }
    const before = layout(), problem = message => problems.add([which, innerWidth, innerHeight, path.join('/'), message].join(' '));
    if (host.scrollWidth > host.clientWidth + 1) problem('Horizontal overflow');
    if (host.querySelector('.ag-model-credits') && !path.includes('Credits')) problem('Credits visible');
    if (path.includes('Credits')) {
      for (const expected of ['OpenStreetMap', 'IGN', 'GeoBasis', 'Cars & drivers']) {
        if (!host.textContent.includes(expected)) problem('Missing ' + expected);
      }
    }
    for (const row of rows()) {
      row.dispatchEvent(new PointerEvent('pointerenter', { pointerType: 'mouse' }));
      const active = hint.querySelector('.current');
      if (!row.classList.contains('focus') || !active || active.id !== row.getAttribute('aria-describedby')) {
        throw Error('Missing description for ' + row.textContent);
      }
      if (hint.offsetHeight && (active.getBoundingClientRect().bottom > innerHeight + 1 || hint.scrollWidth > hint.clientWidth + 1)) {
        throw Error('Clipped description for ' + row.textContent);
      }
      if (row.scrollWidth > row.clientWidth + 1) problem('Clipped row ' + row.textContent);
      if (active.textContent.length > 85) problem('Long hint ' + active.textContent);
      for (const label of row.querySelectorAll('.lab, .sum, .step, .val')) {
        if (label.scrollWidth > label.clientWidth + 1) problem('Clipped label ' + label.textContent);
      }
      movement = Math.max(movement, ...layout().map((v, i) => Math.abs(v - before[i])));
      count++;
    }
    // With a keyboard, long lists scroll the focused row into view. Only the
    // bounds of the container and description must remain fixed.
    for (let i = 0; i < rows().length; i++) {
      u.nav('down');
      movement = Math.max(movement, ...layout().slice(0, 8).map((v, j) => Math.abs(v - before[j])));
    }
    for (const item of path) u.nav('back');
  }
  return { movement, count, problems: [...problems] };
}

// The garage and the track selector: nothing cut off or outside the screen, no text over another, the way on in reach.
async function browseCheck(page, name) {
  await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
  const problems = await page.evaluate(() => {
    const out = [], box = n => n.getBoundingClientRect(), shown = n => n.offsetWidth && n.offsetHeight;
    const one = s => document.querySelector('.ag-browse ' + s), all = s => [...document.querySelectorAll('.ag-browse ' + s)].filter(shown);
    for (const n of [one('.br-back'), one('.br-go'), one('.br-head h2'), ...all('.br-facts dd'), ...all('.br-facts dt'), ...all('.br-set b'), ...all('.br-set span')]) {
      const b = box(n);
      if (b.left < -1 || b.right > innerWidth + 1 || b.top < -1 || b.bottom > innerHeight + 1) out.push('off screen: ' + n.textContent);
      if (n.scrollWidth > n.clientWidth + 1 && getComputedStyle(n).display !== 'inline') out.push('cut off: ' + n.textContent);
    }
    const info = one('.br-info'), foot = box(one('.br-foot')), top = box(one('.br-top'));
    if (info.scrollHeight > info.clientHeight + 1) out.push('the figures do not fit');
    if (box(info).bottom > foot.top + 1 || box(info).top < top.bottom - 1) out.push('the figures meet the strip or the title');
    const at = box(one('.br-item[aria-checked="true"]'));
    if (at.left < -1 || at.right > innerWidth + 1) out.push('the choice on show is out of sight');
    for (const n of [one('.br-go'), one('.br-back')]) if (box(n).height < 40) out.push('small target: ' + n.textContent);
    return out;
  });
  cramped.push(...problems.map(v => name + ': ' + v));
}
const cramped = [];            // (all of them, so one run shows every size that needs work)

// Run the real animation loop. A developer race normally holds it for
// single-stepping, which would hide a broken pause or resume path.
async function checkPause(page) {
  const read = () => page.evaluate(() => {
    const { game, renderer: r, ui } = window.__ag;
    return { frame: r.frame, screen: ui.screen, paused: game.paused, time: game.race.time,
      input: [r.width, r.height], output: [r.outW, r.outH] };
  });
  const settle = async () => {
    const a = await read();
    await page.evaluate(() => new Promise(resolve => {
      let ticks = 0;
      const loop = () => ++ticks === 16 ? resolve() : requestAnimationFrame(loop);
      requestAnimationFrame(loop);
    }));
    assert.equal(a.screen, 'pause');
    assert.equal(a.paused, true);
    assert.deepEqual(await read(), a, 'Pause kept rendering');
    return a;
  };
  await page.setViewportSize({ width: 1920, height: 1080 });
  const start = await page.evaluate(() => {
    const a = window.__ag;
    a.devRace(5, .3, 'storm', true);
    a.game.paused = false;
    a.paused = false;
    return a.renderer.frame;
  });
  const wait = frame => page.waitForFunction(n => window.__ag.renderer.frame >= n, frame);
  await wait(start + 12);
  await page.keyboard.press('Escape');
  await page.waitForFunction(() => window.__ag.ui.screen === 'pause');
  await page.waitForTimeout(500);
  const a = await settle();
  await page.evaluate(() => window.__ag.ui.setSetting('quality', 'low', false));
  await wait(a.frame + 8);
  const b = await settle();
  assert.deepEqual(b.input, [1440, 810]);
  await page.setViewportSize({ width: 1280, height: 720 });
  await wait(b.frame + 8);
  const c = await settle();
  assert.deepEqual(c.output, [1280, 720]);
  assert.equal(a.time, c.time);
  await page.keyboard.press('Escape');
  await wait(c.frame + 8);
  const d = await read();
  assert.ok(d.screen === 'hud' && !d.paused && d.time > c.time);
  const rate = page.locator('[data-r=rate]');
  assert.ok(await rate.isHidden());
  await page.evaluate(() => window.__ag.ui.setSetting('showFps', true));
  await rate.waitFor({ state: 'visible' });
  assert.ok(await page.evaluate(() => {
    const { width, height } = window.__ag.renderer;
    return document.querySelector('[data-r=sceneSize]').textContent === width + '×' + height &&
      Number(document.querySelector('[data-r=fps]').textContent) > 0;
  }));
  console.log('Offline pause, graphics change, resize, resume and FPS counter passed');
}

// Mouse events from Chrome's real hit testing, at a fixed size with motion enabled.
async function mouseCheck(page) {
  const host = page.locator('.ag-title .ag-menu');
  const rows = host.locator('.ag-row');
  const read = () => rows.evaluateAll(list => list.map(row => {
    const b = row.getBoundingClientRect();
    return [b.left, b.top, b.width, b.height];
  }));
  const before = await read();
  for (let i = 0; i < before.length; i++) {
    const [x, y, w, h] = before[i];
    // Sit just inside the bottom of a row, where a vertical shift retriggers hover.
    await page.mouse.move(x + w * .6, y + h - 2);
    await page.waitForTimeout(145);
    assert.equal(await rows.nth(i).evaluate(r => r.classList.contains('focus')), true, 'Unexpected mouse focus on row ' + i);
    assert.deepEqual(await read(), before, 'Mouse movement resized a row');
  }
  return before.length;
}

const browser = await chromium.launch({ channel: 'chrome', args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'] });
try {
  const page = await browser.newPage({ reducedMotion: 'reduce' });
  const errors = [], url = 'http://127.0.0.1:8756/';
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', e => { if (e.type() === 'error') errors.push(e.text()); });
  await page.route('**/*', r => r.request().url() === url
    ? r.fulfill({ path: file, contentType: 'text/html' }) : r.fulfill({ status: 204 }));
  await page.addInitScript(() => localStorage.setItem('alpenglow.settings.v1', JSON.stringify({
    quality: 'high', circuit: 'sarthe', car: 'redbull_rb17', hdr: false, weather: 'storm', timeOfDay: 'night',
  })));
  await page.addInitScript(() => {
    window.steps = [];
    const observe = () => {
      const screen = document.querySelector('.ag-boot.on');
      if (!screen) return;
      const circuit = screen.querySelector('h1').textContent;
      const p = parseInt(screen.querySelector('[data-r=bootPct]').textContent, 10);
      const map = !!screen.querySelector('.bt-trace');
      if (window.steps.at(-1)?.p !== p) window.steps.push({ circuit, p, map });
    };
    new MutationObserver(observe).observe(document, { childList: true, subtree: true });
  });
  await page.goto(url);
  await page.waitForFunction(() => window.__ag?.ready || document.querySelector('.ag-error.on'), null, { timeout: 120000 });
  if (await page.$('.ag-error.on')) throw Error(await page.textContent('.ag-error'));
  await page.evaluate(async () => { window.__ag.paused = true; await document.fonts.ready; });
  let checks = 0, maxMove = 0;
  const header = page.locator('.ag-title .ag-menu'), screen = page.locator('.ag');
  const take = async name => {
    if (dir) await page.screenshot({ path: join(dir, name + '.png'), animations: 'disabled' });
  };
  const choose = label => header.locator('.ag-row').filter({ has: page.locator('.lab', { hasText: label }) }).first().click();
  await page.setViewportSize({ width: 1920, height: 1080 });
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await take('main');
  const mainCount = await mouseCheck(page);
  await choose('Singleplayer');
  await page.mouse.move(1800, 900);
  await take('setup');
  const setupCount = await mouseCheck(page);
  await page.keyboard.press('Escape');
  await choose('Settings');
  const settingsCount = await mouseCheck(page);
  await page.keyboard.press('Escape');
  console.log(mainCount + setupCount + settingsCount + ' real pointer checks at 1920x1080');
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.mouse.move(0, 0);
  const spa = 'Circuit de Spa-Francorchamps';
  const checkLoad = async circuit => {
    const steps = await page.evaluate(name => window.steps.filter(s => s.circuit === name), circuit);
    assert.ok(steps.length >= 5, JSON.stringify(steps));
    assert.ok(steps.every(v => v.map), 'No track outline during load');
    assert.equal(steps.at(-1).p, 100);
    for (let i = 1; i < steps.length; i++) assert.ok(steps[i].p > steps[i - 1].p);
    console.log(circuit, steps.map(s => s.p).join(' → '));
  };
  assert.equal(await page.evaluate(() => window.__ag.world ?? null), null, 'The title holds a circuit');
  await choose('Singleplayer');
  await choose('Circuit');
  const original = await page.locator('.ap-plan .ap-outline').getAttribute('d');
  // the track selector: a screen of its own, which only shows until Select, and then goes back to the page it came from
  const item = name => page.locator('.br-item').filter({ hasText: name });
  await item('Spa').click();
  assert.equal(await page.locator('.br-head h2').textContent(), spa);
  assert.equal(await page.evaluate(() => window.__ag.ui.settings.circuit), 'sarthe');
  for (const [width, height] of sizes) {
    await page.setViewportSize({ width, height });
    await browseCheck(page, 'circuits ' + width + 'x' + height);
    if ([1920, 390, 844].includes(width)) await take('circuits-' + width);
  }
  await page.setViewportSize({ width: 1920, height: 1080 });
  await page.locator('.br-go').click();
  assert.equal(await page.evaluate(() => window.__ag.world ?? null), null, 'Selecting a circuit built it');
  assert.equal(await header.getAttribute('data-page'), 'single');
  assert.notEqual(await page.locator('.ap-plan .ap-outline').getAttribute('d'), original);
  assert.equal(await page.locator('.ap-course b').textContent(), spa);
  await page.keyboard.press('Escape');
  await choose('Garage');
  const cars = await page.locator('.br-item').count();
  for (let i = 0; i < cars; i++) {
    await page.locator('.br-item').nth(i).click();
    for (const [width, height] of sizes) { await page.setViewportSize({ width, height }); await browseCheck(page, 'garage car ' + i + ' ' + width + 'x' + height); }
  }
  await page.setViewportSize({ width: 1920, height: 1080 });
  await page.keyboard.press('Escape');
  assert.equal(await page.evaluate(() => window.__ag.ui.settings.car), 'redbull_rb17', 'Looking at a car chose it');
  assert.deepEqual(cramped, []);
  console.log('Garage: ' + cars + ' cars, and the track selector, clear at ' + sizes.length + ' sizes');
  await page.evaluate(() => window.__ag.switchCircuit('spa'));
  await checkLoad(spa);
  if (dir) {
    await page.evaluate(() => window.__ag.ui.setLoading(.68, 'Planting the forest'));
    await take('loading');
    await page.evaluate(() => window.__ag.ui.showTitle());
  }
  await page.mouse.move(0, 0);
  for (const which of ['title', 'pause']) {
    if (which === 'pause') await page.evaluate(() => {
      const a = window.__ag;
      a.devRace(5, .3, 'storm', true); a.ui.showPause();
    });
    const paths = which === 'pause' ? pages : [...pages, single,
      ...['Race format', 'Grid & rivals'].map(k => [...single, k]),
      [...single, 'Race format', 'Start'], ['Season'], ['Season', 'Rivals'], ['Time trial'], ['Driver'],
      ...(mainCount === 8 ? [['Multiplayer']] : [])];
    for (const [width, height] of sizes) {
      await page.setViewportSize({ width, height });
      const { movement, count, problems } = await page.evaluate(menuCheck, { which, paths });
      if (problems.length) { console.log(problems.join('\n')); errors.push(...problems); }
      maxMove = Math.max(maxMove, movement); checks += count;
      assert.ok(movement < .05, [which, width, height, movement].join(' '));
      if (which === 'title') assert.ok(await page.evaluate(() => {
        window.__ag.ui.message('No race server found: enter an address or host a race', 'warn', 1);
        const toast = document.querySelector('[data-r=toast]');
        return toast.scrollWidth <= toast.clientWidth + 1;
      }), 'Clipped toast at ' + width + 'x' + height);
    }
  }
  console.log(checks + ' menu focus checks, maximum movement ' + maxMove + ' px');
  assert.equal(await screen.count(), 1);
  await checkPause(page);
  // A long engineer call shares the top edge with the tower and sector
  // clock. The longest aero mode shares a row with the assist lights.
  await page.evaluate(() => {
    const a = window.__ag;
    a.paused = true;
    a.ui.message('Softs fitted. Build the temperature before you lean on them.', 'info', 30, 'radio');
    document.querySelector('[data-r=aeroTxt]').textContent = 'Straight mode';
    for (const animation of document.querySelector('[data-r=msg]').getAnimations()) {
      animation.pause();
      animation.currentTime = 15000;
    }
  });
  for (const [width, height] of [...sizes, [1512, 945], [721, 1024]]) {
    await page.setViewportSize({ width, height });
    const conflicts = await page.evaluate(() => {
      const rect = selector => document.querySelector(selector).getBoundingClientRect();
      const overlap = (a, b) => a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;
      const msg = rect('[data-r=msgTxt]'), problems = [];
      if (!msg.width || !msg.height) problems.push('radio text missing');
      const rate = document.querySelector('[data-r=rate]');
      if (!rate.offsetWidth || rate.scrollWidth > rate.clientWidth + 1) problems.push('FPS counter');
      if (overlap(rect('[data-r=rate]'), rect('.hud-car'))) problems.push('counter and car panel');
      for (const selector of ['.hud-pos', '.hud-time']) if (overlap(msg, rect(selector))) problems.push(selector);
      if (overlap(rect('[data-r=aeroTxt]'), rect('.car-aids'))) problems.push('assist lights');
      if (overlap(rect('.hud-drive'), rect('.hud-car'))) problems.push('engine panel');
      return problems;
    });
    assert.deepEqual(conflicts, [], 'HUD at ' + width + 'x' + height + ' overlaps ' + conflicts.join(', '));
    if (width === 1512) await take('radio');
  }
  console.log('HUD radio and car status clear at ' + (sizes.length + 2) + ' sizes');
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
