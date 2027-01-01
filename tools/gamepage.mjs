// The built game open in a browser, for the checks and benches. Resolves once it is up, with the list the page's errors go
// to; the caller closes the browser.
//   file      the page, served to this browser alone: none of its requests leaves the machine (or url: a server that runs)
//   settings  the player's, as an earlier visit stored them
//   scripts   [function, argument] pairs that run in the page before the game does
//   page      Playwright's options for the page
//   onTrack   leave the title: stand on the circuit of the settings
//   software  Chromium's software WebGPU for CI. Default with SOFTWARE_GPU=1 and optionally CHROMIUM_PATH.
import { chromium } from 'playwright';

const GPU = { channel: 'chrome', args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--disable-background-networking'] };
const SOFTWARE = { executablePath: process.env.CHROMIUM_PATH, args: ['--disable-gpu-watchdog', '--enable-unsafe-webgpu', '--enable-unsafe-swiftshader', '--enable-features=Vulkan', '--use-vulkan=swiftshader',
  '--use-webgpu-adapter=swiftshader', '--use-angle=swiftshader', '--ignore-gpu-blocklist'] };

async function openGame({ file, url = 'http://127.0.0.1:8756/', settings, scripts = [], page: options = {}, onTrack = false, software = process.env.SOFTWARE_GPU === '1' }) {
  const browser = await chromium.launch(software ? SOFTWARE : GPU), errors = [];
  try {
    const page = await browser.newPage({ viewport: { width: 960, height: 540 }, ...options });
    page.setDefaultTimeout((software ? 30 : 2.5) * 60000);
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
    if (file) await page.route('**/*', (route) => (route.request().url() === url ? route.fulfill({ path: file, contentType: 'text/html' }) : route.fulfill({ status: 204 })));
    await page.addInitScript((s) => localStorage.setItem('alpenglow.settings.v1', JSON.stringify(s)), { hdr: false, ...settings });
    for (const script of scripts) await page.addInitScript(...script);
    await page.goto(url);
    await page.waitForFunction(() => window.__ag?.ready || document.querySelector('.ag-error.on'), null, { polling: 250 });
    if (await page.$('.ag-error.on')) throw new Error('the game showed an error: ' + await page.textContent('.ag-error'));
    if (onTrack) await page.evaluate(() => window.__ag.switchCircuit(window.__ag.ui.settings.circuit));
    return { browser, page, errors };
  } catch (e) { await browser.close(); throw new Error([e.message, ...errors.slice(0, 20)].join('\n')); }
}

export { openGame };
