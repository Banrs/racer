#!/usr/bin/env node
// Browser smoke test of a network race (CI: .github/workflows/ci.yml). Starts a race server, opens the game in
// headless Chromium (software WebGPU), hosts a lobby from the page with one bot driver joining, starts the race and
// drives off the grid. Fails on any page error, or if a step does not happen in time. Screenshots go to --out.
//
//   node tools/smoke.mjs [--out smoke]        (needs Playwright's Chromium: npx playwright install chromium)
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';
import { startServer } from '../server/server.mjs';
import { startBot } from './bots.mjs';

const outIdx = process.argv.indexOf('--out');
if (outIdx >= 0 && outIdx + 1 >= process.argv.length) throw new Error('missing value for --out');
const out = path.resolve(outIdx >= 0 ? process.argv[outIdx + 1] : 'smoke');
fs.mkdirSync(out, { recursive: true });
const t0 = Date.now(), log = (...a) => console.log(`[${Math.round((Date.now() - t0) / 1000)}s]`, ...a);
const MIN = 60000;

const server = await startServer({ game: path.resolve('Alpenglow.html'), port: 0, bind: '127.0.0.1', quiet: true });
const browser = await chromium.launch({
  args: ['--enable-unsafe-webgpu', '--enable-unsafe-swiftshader', '--enable-features=Vulkan', '--use-vulkan=swiftshader',
    '--use-webgpu-adapter=swiftshader', '--use-angle=swiftshader', '--ignore-gpu-blocklist'],
});
// software WebGPU takes seconds per frame: the cheapest settings, a small window, and patient waits
const page = await browser.newPage({ viewport: { width: 960, height: 540 } });
await page.addInitScript(() => {
  try { localStorage.setItem('alpenglow.settings.v1', JSON.stringify({ quality: 'low', renderScale: 0.5, motionBlur: false, hdr: false })); } catch { /* no storage */ }
});
page.setDefaultTimeout(3 * 60000);
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
let bot = null;
// (a screenshot waits for a fresh frame; it is evidence, not a step, so one that times out is only logged)
const shot = (name) => page.screenshot({ path: path.join(out, name + '.png'), timeout: 5 * 60000 }).catch((e) => log(`no ${name} screenshot: ${e.message.split('\n')[0]}`));
const until = (what, fn, ms, arg) => page.waitForFunction(fn, arg, { timeout: ms, polling: 500 }).catch((e) => { throw new Error(`${what}: ${e.message.split('\n')[0]}`); });

try {
  await page.goto(`http://127.0.0.1:${server.port}/`);
  await until('the game to boot', () => window.__ag?.ready || document.querySelector('.ag-error.on'), 25 * MIN);
  if (await page.$('.ag-error.on')) throw new Error('the game showed an error: ' + await page.textContent('.ag-error'));
  log('booted');
  await shot('1-title');

  await page.evaluate(() => localStorage.setItem('alpenglow.name', 'Smoke'));
  await page.getByText('Multiplayer', { exact: true }).click();
  await page.getByText('Connect', { exact: true }).click();
  await until('the lobby', () => document.querySelector('.ag-lobby .pl.me'), MIN);
  bot = startBot({ url: `ws://127.0.0.1:${server.port}/net`, name: 'Bot', log });
  await until('the bot in the lobby', () => document.querySelectorAll('.ag-lobby .pl').length === 2, MIN);
  log('lobby with two drivers');
  await shot('2-lobby');

  await page.getByText('Start race', { exact: true }).click();
  await until('the race to start', () => ['intro', 'race'].includes(window.__ag.flow) && window.__ag.ui.online, 10 * MIN);
  log('race built');
  await until('the green and the handover', () => { const pl = window.__ag.game.race.player; return pl && !pl.remote; }, 5 * MIN);
  log('driving');
  await page.keyboard.press('Enter');                // past the intro card
  await page.keyboard.press('F8');                   // connection read-out
  await page.keyboard.down('ArrowUp');
  await until('the car to move', () => window.__ag.game.race.player.speed > 15, 3 * MIN);
  const st = await page.evaluate(() => ({ ...window.__ag.online.net.stats, speed: window.__ag.game.race.player.speed }));
  log('moving', JSON.stringify(st));
  await shot('3-race');
  if (!(await page.textContent('.hud-net'))?.includes('round trip')) throw new Error('no connection read-out');
  const car = server.room.race.cars[await page.evaluate(() => window.__ag.game.race.playerIndex)];
  if (!car.remote || car.speed < 5) throw new Error(`the server does not see the page's car driving (remote ${car.remote}, ${car.speed} m/s)`);
  if (errors.length) throw new Error('page errors:\n' + errors.join('\n'));
  log('ok');
} catch (e) {
  await shot('failure');
  console.error('smoke test failed:', e.message);
  if (errors.length) console.error('page errors:\n' + errors.slice(0, 20).join('\n'));
  process.exitCode = 1;
} finally {
  await page.keyboard.up('ArrowUp').catch(() => {});
  bot?.stop();
  await browser.close();
  await server.close();
}
