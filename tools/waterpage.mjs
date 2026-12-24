// The built game open in Chrome (WebGPU) in the rain, for the water checks: lenscheck, glasscheck, spraycheck. Every
// request stays in the test browser. Resolves once the game is up; the caller closes the browser.
import assert from 'node:assert/strict';
import { chromium } from 'playwright';

async function openGame(file, settings) {
  const browser = await chromium.launch({ channel: 'chrome', args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'] });
  try {
    const page = await browser.newPage({ viewport: { width: 960, height: 540 } }), errors = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
    const url = 'http://127.0.0.1:8756/';
    await page.route('**/*', (route) => route.request().url() === url
      ? route.fulfill({ path: file, contentType: 'text/html' })
      : route.fulfill({ status: 204 }));
    await page.addInitScript((s) => localStorage.setItem('alpenglow.settings.v1', JSON.stringify(s)),
      { circuit: 'sarthe', car: 'redbull_rb17', weather: 'rain', hdr: false, ...settings });
    await page.goto(url);
    await page.waitForFunction(() => window.__ag?.ready || document.querySelector('.ag-error.on'), null, { timeout: 150000 });
    await page.evaluate(() => window.__ag.switchCircuit(window.__ag.ui.settings.circuit));       // (the title has none)
    assert.deepEqual(errors, []);
    return { browser, page, errors };
  } catch (e) { await browser.close(); throw e; }
}

export { openGame };
