#!/usr/bin/env node
// Browser smoke test of a network race (CI: .github/workflows/ci.yml). Starts a race server, opens the game in
// headless Chromium (software WebGPU), hosts a lobby from the page with one bot driver joining, starts the race and
// drives off the grid. Fails on any page error, or if a step does not happen in time. Screenshots go to --out.
//
//   node tools/smoke.mjs [--out smoke]        (needs Playwright's Chromium: npx playwright install chromium)
import fs from 'node:fs';
import path from 'node:path';
import { startServer } from '../server/server.mjs';
import { startBot } from './bots.mjs';
import { openGame } from './gamepage.mjs';
import { checkMaterials } from './checkmaterials.mjs';

const outIdx = process.argv.indexOf('--out');
if (outIdx >= 0 && outIdx + 1 >= process.argv.length) throw new Error('missing value for --out');
const out = path.resolve(outIdx >= 0 ? process.argv[outIdx + 1] : 'smoke');
fs.mkdirSync(out, { recursive: true });
const t0 = Date.now(), log = (...a) => console.log(`[${Math.round((Date.now() - t0) / 1000)}s]`, ...a);
const MIN = 60000;

const server = await startServer({ game: path.resolve('Alpenglow.html'), port: 0, bind: '127.0.0.1', quiet: true });
// software WebGPU takes seconds per frame: the cheapest settings, a small window, and patient waits
const { browser, page, errors } = await openGame({ url: `http://127.0.0.1:${server.port}/`, software: true, settings: { quality: 'low', renderScale: 0.5, motionBlur: false } })
  .catch(async (e) => { await server.close(); throw e; });
log('booted');
page.setDefaultTimeout(3 * MIN);
let bot = null;
// (a screenshot waits for a fresh frame; it is evidence, not a step, so one that times out is only logged)
const shot = (name) => page.screenshot({ path: path.join(out, name + '.png'), timeout: 5 * 60000 }).catch((e) => log(`no ${name} screenshot: ${e.message.split('\n')[0]}`));
const until = (what, fn, ms, arg) => page.waitForFunction(fn, arg, { timeout: ms, polling: 500 }).catch((e) => { throw new Error(`${what}: ${e.message.split('\n')[0]}`); });

try {
  await checkMaterials(page);
  await shot('1-title');

  // A cold circuit can take longer than the server's loading deadline on SwiftShader.
  // Prepare it before connecting, and drain the GPU before the room starts its clock.
  await page.evaluate(async () => {
    const a = window.__ag;
    a.paused = true;
    await a.switchCircuit(a.ui.settings.circuit);
    await a.gpu.device.queue.onSubmittedWorkDone();
    localStorage.setItem('alpenglow.name', 'Smoke');
  });
  log('circuit ready');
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
  // One software frame can exceed the two-second AI takeover timer. Coalesce the
  // drawings during launch, keeping real keyboard, physics, HUD and network updates.
  const slot = await page.evaluate(() => {
    const a = window.__ag, r = a.renderer, draw = r.render;
    let latest;
    r.render = (...args) => { latest = args; };
    window.presentLaunch = async () => {
      a.paused = true;
      r.render = draw;
      if (!latest) throw new Error('no driving frame to present');
      r.render(latest[0], latest[1], true);
      await a.gpu.device.queue.onSubmittedWorkDone();
    };
    a.paused = false;
    return a.game.race.playerIndex;
  });
  await until('the green and the handover', () => {
    const pl = window.__ag.game?.race?.player;
    return pl && !pl.remote && !pl.aiActive;
  }, 5 * MIN);
  log('driving');
  await page.keyboard.press('Enter');                // past the intro card
  await page.keyboard.press('F8');                   // connection read-out
  await page.keyboard.down('ArrowUp');
  await until('the player to drive', () => {
    const a = window.__ag, pl = a.game?.race?.player;
    return pl && !pl.remote && !pl.aiActive && a.input.state.throttle > 0 && pl.speed > 15;
  }, MIN);
  const st = await page.evaluate(() => ({ ...window.__ag.online.net.stats, speed: window.__ag.game.race.player.speed }));
  log('moving', JSON.stringify(st));
  // raw is cleared at each handover and populated only by an accepted client record.
  const car = server.room.race?.cars[slot];
  if (!car?.remote || !server.room.raw[slot] || car.speed < 5) throw new Error(`the server did not see the player drive (${car?.speed} m/s)`);
  if (!(await page.textContent('.hud-net'))?.includes('round trip')) throw new Error('no connection read-out');
  await page.evaluate(() => window.presentLaunch());
  await shot('3-race');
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
