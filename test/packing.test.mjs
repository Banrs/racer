import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { runInNewContext } from 'node:vm';
import { deflateRawSync } from 'node:zlib';
import { randomBytes } from 'node:crypto';
import { BuildError, build, buildDate, bytesText, textBytes, checkHtml, packedBlocks, unpackHtml } from '../tools/build.mjs';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const BUILD_SCRIPT = path.join(ROOT, 'tools/build.mjs');

// Re-pack unpacked code blocks (and assets) as the build lays them out, at another zlib level.
function repack({ segments, blocks, assets }, level = 6) {
  const packed = packedBlocks(blocks, assets, level);
  let out = segments[0];
  for (let i = 0; i < packed.length; i++) out += packed[i] + segments[i + 1];
  return out;
}

// One build of each kind serves every test that reads it; none changes it.
let page, soloPage;
const fullBuild = () => page ??= build();
const soloBuild = () => soloPage ??= build({ level: 1, singlePlayer: true });

test('packed text round-trips any bytes and is printable ASCII without <', () => {
  for (let length = 0; length < 300; length++) {
    for (const bytes of [Buffer.alloc(length), Buffer.alloc(length, 0x3c), Buffer.alloc(length, 13), Buffer.alloc(length, 10), Buffer.alloc(length, 255), randomBytes(length)]) {
      const text = bytesText(bytes);
      assert.ok(/^[!-~]*$/.test(text) && !/[<>&]/.test(text), `length ${length}: character outside the alphabet`);
      assert.equal(text.length, Math.ceil(length * 16 / 13));
      assert.deepEqual(textBytes(text), new Uint8Array(bytes));
    }
  }
  for (const bad of ['ab\u0300cd', 'abc<d', 'a', 'abcdef', '~~~~~']) assert.throws(() => textBytes(bad), /Invalid packed text/, bad);
  // A valid byte stream cannot have extra high bits set, or use one
  // of the 89 pairs beyond the end of the 13-bit range.
  for (const bad of ['~~', '!~', '!!!~', '!!~', '!!\u0100', '!!!<', '!!!!!&', '!!!!!>!!']) {
    assert.throws(() => textBytes(bad), /Invalid packed text/, bad);
  }
  // the file's packed blocks are printable ASCII: no line ending conversion or text filter can change them
  const html = readFileSync(new URL('../Alpenglow.html', import.meta.url), 'utf8');
  for (const m of html.matchAll(/<script type=text\/plain data-(?:ag|asset)=[^>]*>([^<]*)<\/script>/g)) assert.ok(/^[!-~]*$/.test(m[1]));
});

// The page's bootstrap script, run against a stub document whose packed nodes hold `code` and one asset. A code entry is
// a block's source, or { text } for raw packed text.
async function runBootstrap(code) {
  const { html } = soloBuild();
  const bootstrap = html.match(/<script>\n(\{\nconst fail[\s\S]*?)<\/script>/)[1];
  const removed = [], observed = [], listeners = new Set();
  const node = (text, i, dataset) => ({ textContent: text, dataset, remove() { removed.push(i); } });
  const codeNodes = code.map((c, i) => {
    return node(c.text ?? bytesText(deflateRawSync(c)), i, { ag: 'client' });
  });
  const assetNodes = [node(bytesText(Buffer.from([0, 13, 60, 255, 1])), 'a', { asset: 'a.bin' })];
  const elements = { diag: { hidden: true, textContent: '' }, preload: { remove() { elements.preload = null; } } };
  // A browser runs an appended inline script at once and reports its errors to window's 'error' listeners.
  const window = { addEventListener(type, f) { listeners.add(f); }, removeEventListener(type, f) { listeners.delete(f); } };
  const document = {
    querySelectorAll(selector) { return selector === 'script[data-asset]' ? assetNodes : codeNodes; },
    getElementById(id) { return elements[id]; },
    createElement() { return { remove() {} }; },
    body: {
      append(script) {
        try { runInNewContext(script.textContent, { window, observe: (...args) => observed.push(args) }); } catch (e) {
          const event = { message: 'Uncaught ' + e.message, error: e, stopped: false, stopImmediatePropagation() { this.stopped = true; } };
          for (const f of [...listeners]) { f(event); if (event.stopped) break; }
        }
      },
    },
  };
  await runInNewContext(bootstrap, { window, document, Blob, DecompressionStream, Response });
  await new Promise((resolve) => setTimeout(resolve, 10));
  return { observed: JSON.parse(JSON.stringify(observed)), removed, elements, listeners, window, buildHash: /const __BUILD = '([a-f0-9]+)';/.exec(html)[1] };   // (values from another realm)
}

test('standalone bootstrap restores shared and client modules in order and hands out each asset once', async () => {
  const code = ['__m.first = "café";', 'observe(__m.first, __BUILD); observe(typeof window.__agAsset); __ASSET("a.bin").then((b) => observe(Array.from(b)));'];
  const { observed, removed, elements, listeners, buildHash } = await runBootstrap(code);
  assert.deepEqual(observed, [["café", buildHash], ["undefined"], [[0, 13, 60, 255, 1]]]);
  assert.deepEqual(removed, ['a', 0, 1]);
  assert.equal(elements.diag.hidden, true);
  assert.equal(listeners.size, 0);
});

test('standalone bootstrap shows unpack failures and module errors in #diag', async () => {
  const unpack = await runBootstrap([{ text: bytesText(Buffer.from([0xff, 0xff, 0xff, 0xff, 0xff])) }]);
  assert.equal(unpack.elements.diag.hidden, false);
  assert.match(unpack.elements.diag.textContent, /^Could not unpack Alpenglow\. /);
  assert.equal(unpack.elements.preload, null);
  for (const code of ['throw new Error("top level");', 'const = ;']) {
    const start = await runBootstrap([code]);
    assert.equal(start.elements.diag.hidden, false, code);
    assert.match(start.elements.diag.textContent, /^Could not start Alpenglow\. Uncaught /, code);
    assert.equal(start.elements.preload, null, code);
    assert.equal(start.listeners.size, 0, code);
  }
  // main.js reports errors with a window listener of its own: a start-up error still shows once
  const own = await runBootstrap(['window.addEventListener("error", (e) => observe("main.js saw " + e.message)); throw new Error("after main");']);
  assert.match(own.elements.diag.textContent, /^Could not start Alpenglow\. Uncaught Error: after main$|^Could not start Alpenglow\. Uncaught after main$/);
  assert.deepEqual(own.observed, []);
});

test('the build rejects module shapes it cannot transform', (t) => {
  const dir = mkdtempSync(path.join(tmpdir(), 'alpenglow-shape-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const source = readFileSync(path.join(ROOT, 'src/world/carassets.js'), 'utf8');
  const variant = (name, text) => { const file = path.join(dir, name); writeFileSync(file, text); return file; };
  const exportLine = source.trimEnd().split('\n').pop();
  assert.match(exportLine, /^export \{ [\w, ]+ \};$/);
  const cases = [
    [source.replace(/^import /m, '  import '), /must start at column 0/],
    [source.replace(exportLine, '  ' + exportLine), /must start at column 0/],
    ["import CAT from './cars.js';\n" + source, /unsupported import form/],
    [source.replace(exportLine, exportLine + '\nconst late = 1;'), /exports must be one/],
    ["import { start } from '../main.js';\n" + source, /import cycle: main\.js -> .*world\/carassets\.js -> main\.js/],
    [source.replace(exportLine, 'await 0;\n' + exportLine), /world\/carassets\.js: .*await/],
  ];
  for (const [i, [text, error]] of cases.entries()) {
    assert.throws(() => build({ carassets: variant(`bad${i}.js`, text), singlePlayer: true, level: 1 }), (e) => e instanceof BuildError && error.test(e.message), String(error));
  }
  // An export alias becomes a property of the module's registry entry.
  const tricky = [
    'const url = "https://example.org"; // outside',
    'const raw = `// non-shader text`;',
    'const shader = /* wgsl */`',
    '  let value = 1; // inside',
    '  let other = 2; // ${url}',
    '`;',
    'const pattern = /[//]/; // after regex',
  ].join('\n');
  const aliased = source.replace(exportLine, tricky + '\n' + exportLine).replace('const CAR_CATALOG', 'const CATALOG').replaceAll(/\bCAR_CATALOG\b/g, 'CATALOG').replace('export { CATALOG,', 'export { CATALOG as CAR_CATALOG,');
  const built = build({ carassets: variant('alias.js', aliased), singlePlayer: true, level: 1 });
  const entry = built.blocks.map((b) => b.body).join('\n').split('/* ==== world/carassets.js ==== */')[1].split('/* ==== ')[0];
  assert.doesNotMatch(entry, /outside|inside|after regex/);
  for (const s of ['https://example.org', '// non-shader text', '// ${url}', '/[//]/']) assert.ok(entry.includes(s));
  assert.ok(built.blocks.some(b => b.body.includes('Copyright (C) 2026 Advanced Micro Devices')));
  assert.match(entry, /return \{ CAR_CATALOG: CATALOG, [\w, ]*loadCarModels \};/);
});

test('page embeds every asset once and prepares the embedded race server', async () => {
  const built = fullBuild();
  assert.deepEqual(built.assets.map((a) => a.name), readdirSync(new URL('../src/assets/', import.meta.url)).sort());
  // The generators of what tools/bake.mjs bakes stay out of it.
  assert.doesNotMatch(built.blocks.map((b) => b.body).join(''), /^\/\* ==== world\/(cars\/(rb17|arete)[./]|people\/(figure|gear|helmet|form)\.)/m);
  // Run the server block as Multiplayer › Host a race does, up to (not including) starting the server.
  const dir = mkdtempSync(path.join(tmpdir(), 'alpenglow-host-'));
  try {
    const file = path.join(dir, 'Alpenglow.html');
    writeFileSync(file, built.html);
    const marker = '<script type=text/plain id=alpenglow-server>';
    const at = built.html.lastIndexOf(marker) + marker.length;
    const code = built.html.slice(at, built.html.indexOf('</script>', at));
    const registry = new Function('require', 'gameFile', code.slice(0, code.lastIndexOf('const { run }')) + 'return __m;');
    const __m = registry((await import('node:module')).createRequire(import.meta.url), file);
    assert.equal(typeof __m['../server/server.mjs'].run, 'function');
    const fromPage = __m['world/circuits/index.js'].CIRCUITS.find((c) => c.id === 'spa'), fromSource = circuitById('spa');
    await __m['world/track/surveyedroad.js'].prepareCircuit(fromPage);
    await prepareCircuit(fromSource);
    assert.deepEqual(fromPage.env.heightfield.dataBytes, fromSource.env.heightfield.dataBytes, 'heights');
    assert.ok(fromPage.course.tiles.length && fromPage.course.field.length);
    assert.deepEqual(fromPage.course, fromSource.course, 'road, material field and markings');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('the check passes across zlib levels and catches every kind of stale build', () => {
  // The full page with each block cut to two modules and all but two assets left out: each damaged copy packs at once.
  const { segments, blocks, assets } = unpackHtml(fullBuild().html), modules = (body) => body.split(/(?=^\/\* ==== )/m);
  const small = {
    segments: [...segments.slice(0, blocks.length + 2), segments.at(-1)],
    blocks: blocks.map((b) => ({ ...b, body: modules(b.body).slice(0, 2).join('') })),
    assets: assets.filter((a) => /_forest/.test(a.name)).slice(0, 2),
  };
  const built = { ...small, html: repack(small, 9) };
  const check = (html) => checkHtml(html, built), changed = (change) => repack({ ...small, ...change });
  const at = small.blocks.findIndex((b) => b.kind === 'shared' && modules(b.body).length > 1);
  const oneBlock = (change) => changed({ blocks: small.blocks.with(at, { ...small.blocks[at], ...change(small.blocks[at]) }) });
  const damaged = (from, to) => { const html = built.html.replace(from, to); assert.notEqual(html, built.html); return html; };

  // Another zlib level gives other bytes of the same contents
  assert.notEqual(repack(small, 1), built.html);
  check(repack(small, 1));

  assert.throws(() => check(null), BuildError);
  assert.throws(() => check(oneBlock((b) => ({ body: b.body + '\n// stale' }))), /contents differ/);
  assert.throws(() => check(oneBlock((b) => ({ body: modules(b.body).reverse().join('') }))), /contents differ/, 'modules in another order');
  assert.throws(() => check(oneBlock(() => ({ kind: 'client' }))), /expected/);
  assert.throws(() => check(changed({ segments: small.segments.toSpliced(1, 1), blocks: small.blocks.slice(1) })), /packed blocks/);
  for (const [from, to] of [['<title>Alpenglow</title>', '<title>Alpenglow Old</title>'], [/const __BUILD = '\w+';/, "const __BUILD = '0000000000';"],
    ['id=alpenglow-server>\n', 'id=alpenglow-server>\n// stale server\n']]) {
    assert.throws(() => check(damaged(from, to)), /template, bootstrap, or server block differs/);
  }
  const payload = (text) => damaged(/(data-ag=\w+>)[^<]+/, (_, tag) => tag + text);
  assert.throws(() => check(payload(bytesText(Buffer.alloc(7, 0xff)))), /failed to inflate/);
  assert.throws(() => check(payload('\u0300')), /not valid packed text/);
  const [first, ...rest] = small.assets;
  assert.throws(() => check(changed({ assets: [{ ...first, bytes: Buffer.concat([first.bytes, Buffer.from([1])]) }, ...rest] })), /asset .* differs/);
  assert.throws(() => check(changed({ segments: small.segments.toSpliced(-2, 1), assets: rest })), /assets .*expected/);
});

test('the build command: a page without changes keeps its date, and --check fails on a stale one', (t) => {
  assert.equal(buildDate(new Date(2027, 0, 5, 7, 9)), '05/01/27/07/09');
  const { html } = fullBuild(), shown = /<p id="version">Version (\d\d(?:\/\d\d){4})<\/p>/;
  const older = html.replace(shown, '<p id="version">Version 05/01/27/07/09</p>');
  assert.notEqual(older, html);
  const dir = mkdtempSync(path.join(tmpdir(), 'alpenglow-date-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const file = path.join(dir, 'Alpenglow.html'), run = (...options) => execFileSync(process.execPath, [BUILD_SCRIPT, '--out', file, ...options], { encoding: 'utf8', stdio: 'pipe' });
  writeFileSync(file, older);
  assert.match(run(), /Version 05\/01\/27\/07\/09 \(unchanged\)/);
  assert.equal(readFileSync(file, 'utf8'), older);
  run('--date', '06/01/27/08/10');
  assert.equal(shown.exec(readFileSync(file, 'utf8'))[1], '06/01/27/08/10');
  assert.throws(() => run('--date', 'today'), /is not day\/month\/year\/hour\/minute/);
  writeFileSync(file, html.replace('<title>Alpenglow<', '<title>Old<'));
  assert.throws(() => run('--check'), (err) => err.status === 1 && /out of date/.test(err.stderr));
});

test('a page without the race server is no copy of the full one', () => {
  const full = fullBuild(), solo = soloBuild();
  checkHtml(solo.html, solo);
  assert.throws(() => checkHtml(solo.html, full), BuildError);
  assert.throws(() => checkHtml(full.html, solo), BuildError);
});
