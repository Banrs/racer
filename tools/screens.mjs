#!/usr/bin/env node
// Trackside contact sheets of the surveyed circuits in headless Chromium (software WebGPU), for checking geometry
// by eye without a GPU (CI: the opt-in 'screens' job of .github/workflows/ci.yml). Serves the repository with
// tools/devserver.mjs, boots Alpenglow.html, and for each circuit renders a sheet of fixed views with app.sheet
// (developer hooks, localhost only) into shots/<name>.png. Views are lap stations (s, d: + left of the centreline).
//
//   node tools/screens.mjs [--only spa,sarthe] [--frames 10]   (software WebGPU: ~11 s a frame on a CI runner)
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import { chromium } from 'playwright';

const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const only = arg('--only', '')?.split(',').filter(Boolean);
const FRAMES = +arg('--frames', 10);
const t0 = Date.now(), log = (...a) => console.log(`[${Math.round((Date.now() - t0) / 1000)}s]`, ...a);
const MIN = 60000;
const v = (s, d, h, ahead, d2, h2) => ({ s, d, h, ahead, d2, h2 });
// [s, d, h, ahead, d2, h2]: camera at (s, d) raised h, looking at (s + ahead, d2) raised h2
const SHEETS = {
  spa: [v(60, 0, 1.4, 40, 0, 0.6), v(700, 0, 1.6, 50, 0, 0.6), v(2530, -2, 1.6, 60, -6, 0.5), v(5280, -2, 1.6, 40, -6, 0.5),
    v(1170, 3, 1.6, 50, 8, 0.5), v(2400, 3, 1.6, 50, 8, 0.5)],
  sarthe: [v(30, 0, 1.4, 40, 0, 0.6), v(6410, -2, 1.6, 50, -6, 0.5), v(7640, -2, 1.6, 50, -6, 0.5), v(9420, 2, 1.6, 60, 6, 0.5),
    v(6140, 2, 1.6, 60, 7, 0.5), v(4040, -2, 1.6, 60, -7, 0.5)],
  nordschleife: [v(-230, 0, 4, 180, 0, 1), v(-80, -1, 1.6, 40, -5, 0.6), v(1850, 0, 1.4, 40, 0, 0.6), v(12000, -2, 1.6, 60, -5, 0.5),
    v(19340, -2, 1.6, 60, -7, 0.5), v(170, 0, 1.4, 40, 0, 0.6)],
  nurburgring24h: [v(30, 0, 1.6, 40, 0, 0.6), v(650, 2, 1.6, 60, 6, 0.5), v(2370, 2, 1.6, 50, 5, 0.5), v(24950, -2, 1.6, 40, -6, 0.5),
    v(3840, 2, 1.4, 40, 3, 0.6), v(280, -3, 2, 60, -9, 0.5)],
};

fs.mkdirSync('shots', { recursive: true });
const port = 8650 + Math.floor(Math.random() * 300);
const server = spawn(process.execPath, ['tools/devserver.mjs', '--port', String(port)], { stdio: 'inherit' });
await new Promise((r) => setTimeout(r, 1500));
process.on('exit', () => server.kill());
const browser = await chromium.launch({
  args: ['--enable-unsafe-webgpu', '--enable-unsafe-swiftshader', '--enable-features=Vulkan', '--use-vulkan=swiftshader',
    '--use-webgpu-adapter=swiftshader', '--use-angle=swiftshader', '--ignore-gpu-blocklist'],
});
const page = await browser.newPage({ viewport: { width: 960, height: 540 } });
await page.addInitScript(() => {
  try { localStorage.setItem('alpenglow.settings.v1', JSON.stringify({ quality: 'low', renderScale: 1, motionBlur: false, hdr: false })); } catch { /* no storage */ }
});
page.setDefaultTimeout(30 * MIN);
const errors = [];
let pageErrors = 0;
page.on('pageerror', (e) => { pageErrors++; errors.push(e.message); });
// a sheet that reports render errors, or the game's error banner after a switch, fails the job (black frames)
const check = async (id, r) => {
  if (/errors:\s*[1-9]/.test(String(r)) || await page.$('.ag-error.on')) { log('FAILED', id, 'render errors'); process.exitCode = 1; }
};
page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
try {
  await page.goto(`http://127.0.0.1:${port}/Alpenglow.html`);
  await page.waitForFunction(() => window.__ag?.ready || document.querySelector('.ag-error.on'), null, { timeout: 30 * MIN, polling: 1000 });
  if (await page.$('.ag-error.on')) throw new Error('the game showed an error: ' + await page.textContent('.ag-error'));
  log('booted');
  for (const [id, views] of Object.entries(SHEETS)) {
    if (only.length && !only.includes(id)) continue;
    try {
      const sw = await page.evaluate((id) => window.__ag.switchCircuit(id), id);
      log('switched', id, JSON.stringify(sw));
      const r = await page.evaluate(([id, views, f]) => window.__ag.sheet(id, views, 2, 960, 540, f), [id, views, FRAMES]);
      log(id, r);
      await check(id, r);
      if (id === 'nordschleife') {
        // the grid behind the T13 gantry, with the field on it
        const r = await page.evaluate(([f]) => { window.__ag.devRace(19, 0); return window.__ag.sheet('nordschleife-grid',
          [{ s: -225, d: 0, h: 5, ahead: 190, d2: 0, h2: 1 }, { s: -30, d: 3, h: 3, ahead: -40, d2: -1, h2: 0.5 }], 2, 960, 540, f); }, [FRAMES]);
        log('grid', r);
        await check('nordschleife-grid', r);
      }
    } catch (e) { log('FAILED', id, e.message.split('\n')[0]); process.exitCode = 1; }
  }
} catch (e) {
  log('FAILED', e.message.split('\n')[0]);
  await page.screenshot({ path: 'shots/failure.png' }).catch(() => {});
  process.exitCode = 1;
} finally {
  if (errors.length) log('page errors:\n' + errors.slice(0, 20).join('\n'));
  if (pageErrors) process.exitCode = 1;
  await browser.close();
  server.kill();
}
