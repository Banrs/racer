import assert from 'node:assert/strict';
import { execFile, execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { runInNewContext } from 'node:vm';
import { deflateRawSync } from 'node:zlib';
import { promisify } from 'node:util';
import { randomBytes } from 'node:crypto';
import { readdirSync } from 'node:fs';
import { BuildError, build, buildDate, bytesText, checkHtml, packedBlocks, unpackHtml } from '../tools/build.mjs';
import { textBytes } from '../src/core/binary.js';
import { CIRCUITS } from '../src/world/circuits/index.js';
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

let page;   // (one full build serves every test that reads it; none changes it)
const fullBuild = () => page ??= build();

test('packed text round-trips any bytes and is printable ASCII without <', () => {
  for (let length = 0; length < 300; length++) {
    for (const bytes of [Buffer.alloc(length), Buffer.alloc(length, 0x3c), Buffer.alloc(length, 13), Buffer.alloc(length, 10), Buffer.alloc(length, 255), randomBytes(length)]) {
      const text = bytesText(bytes);
      assert.ok(/^[!-~]*$/.test(text) && !text.includes('<'), `length ${length}: character outside the alphabet`);
      assert.equal(text.length, Math.floor(length / 4) * 5 + (length % 4 && length % 4 + 1));
      assert.deepEqual(textBytes(text), new Uint8Array(bytes));
    }
  }
  for (const bad of ['ab\u0300cd', 'abc<d', 'a', 'abcdef', '~~~~~']) assert.throws(() => textBytes(bad), /Invalid packed text/, bad);
  // the file's packed blocks are printable ASCII: no line ending conversion or text filter can change them
  const html = readFileSync(new URL('../Alpenglow.html', import.meta.url), 'utf8');
  for (const m of html.matchAll(/<script type=text\/plain data-(?:ag|asset)=[^>]*>([^<]*)<\/script>/g)) assert.ok(/^[!-~]*$/.test(m[1]));
});

// The page's bootstrap script, run against a stub document whose packed nodes hold `code` and one asset. A code entry is
// a client block's source, or { kind, code } for another kind, or { text } for raw packed text.
let bootstrapPage;   // (one build serves every run)
async function runBootstrap(code) {
  const html = bootstrapPage ??= build({ level: 1, singlePlayer: true }).html;
  const bootstrap = html.match(/<script>\n(\{\nconst fail[\s\S]*?)<\/script>/)[1];
  const removed = [], observed = [], listeners = new Set();
  const node = (text, i, dataset) => ({ textContent: text, dataset, remove() { removed.push(i); } });
  const codeNodes = code.map((c, i) => {
    const { kind = 'client', code: source = c, text } = typeof c === 'string' ? {} : c;
    return node(text ?? bytesText(deflateRawSync(source)), i, { ag: kind });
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

test('standalone bootstrap hands the page the car worker\'s script, made of the car and core blocks', async () => {
  const code = [{ kind: 'core', code: '__m.a = 1;' }, { kind: 'car', code: '__m.b = 2;' }, 'observe(__m.a + __m.b, typeof window.__agWorker, __WORKER);'];
  const { observed, buildHash } = await runBootstrap(code);
  const [[sum, left, script]] = observed;
  assert.equal(sum, 3);
  assert.equal(left, 'undefined', 'the page script takes the worker script off window');
  assert.ok(script.startsWith(`'use strict';\nconst __BUILD = '${buildHash}';`), 'its own prologue');
  assert.ok(script.includes('\n__m.a = 1;\n__m.b = 2;\n'), 'the core and car blocks in page order, and nothing else');
  assert.ok(!script.includes('observe('));
  assert.ok(script.endsWith('__m["world/cars/rb17worker.js"].serve();'), 'then the call to its entry');
  const none = await runBootstrap(['observe(__WORKER);']);
  assert.deepEqual(none.observed, [[null]], 'no car blocks, no worker script');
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
  const aliased = source.replace('const CAR_CATALOG', 'const CATALOG').replaceAll(/\bCAR_CATALOG\b/g, 'CATALOG').replace('export { CATALOG,', 'export { CATALOG as CAR_CATALOG,');
  const built = build({ carassets: variant('alias.js', aliased), singlePlayer: true, level: 1 });
  const entry = built.blocks.map((b) => b.body).join('\n').split('/* ==== world/carassets.js ==== */')[1];
  assert.match(entry, /return \{ CAR_CATALOG: CATALOG, [\w, ]*loadCarModels \};/);
});

test('the headless race repeats exactly (a separate process each time)', async () => {
  const run = () => promisify(execFile)(process.execPath, [path.join(ROOT, 'tools/headless.mjs'), '--seconds', '12', '--cars', '3']);
  const [a, b] = (await Promise.all([run(), run()])).map(({ stdout }) => JSON.parse(stdout));
  assert.equal(a.phase, 'racing');
  assert.match(a.hash, /^[0-9a-f]{16}$/);
  assert.equal(a.hash, b.hash);
});

test('page embeds every active asset once, omits retired surveys and prepares the embedded race server', async () => {
  const built = fullBuild();
  // Retain the old source files for the original offline survey tools.
  // Do not load any of those three derived formats in the game.
  const retired = /^(spa|sarthe|nordschleife|nurburgring24h)_(centerline|sections|profile)\.bin$/;
  const active = readdirSync(new URL('../src/assets/', import.meta.url)).filter(file => !retired.test(file));
  assert.deepEqual(built.assets.map((a) => a.name), active.sort());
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
    for (const id of ['spa', 'sarthe', 'nordschleife', 'nurburgring24h']) {
      const fromPage = __m['world/circuits/index.js'].CIRCUITS.find((c) => c.id === id);
      const fromSource = CIRCUITS.find((c) => c.id === id);
      await __m['world/track/surveyedroad.js'].prepareCircuit(fromPage);
      await prepareCircuit(fromSource);
      assert.deepEqual(fromPage.env.heightfield.dataBytes, fromSource.env.heightfield.dataBytes, `${id} heights`);
      assert.ok(fromPage.course?.tiles.length && fromPage.course.field.length);
      assert.deepEqual(fromPage.course, fromSource.course, `${id} road, material field and markings`);
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('semantic --check passes across zlib compression levels and catches stale builds', (t) => {
  const built = fullBuild();
  const unpacked = unpackHtml(built.html);
  assert.ok(unpacked.blocks.length >= 2, 'expected shared and client blocks');

  // Re-compressing with different zlib levels changes raw bytes but remains semantically identical
  const level1 = repack(unpacked, 1);
  const level6 = repack(unpacked, 6);
  assert.notEqual(level1, built.html, 'level 1 output should differ in raw compressed bytes');
  assert.notEqual(level6, built.html, 'level 6 output should differ in raw compressed bytes');
  assert.doesNotThrow(() => checkHtml(level1, built));
  assert.doesNotThrow(() => checkHtml(level6, built));

  // Missing file
  assert.throws(() => checkHtml(null, built), BuildError);

  // Stale module body inside a packed block
  const staleBody = {
    segments: unpacked.segments,
    assets: unpacked.assets,
    blocks: unpacked.blocks.map((b, i) => (i === 0 ? { ...b, body: b.body + '\n// stale' } : b)),
  };
  assert.throws(() => checkHtml(repack(staleBody), built), /contents differ/);

  // Reordered modules within a packed block
  const multiIdx = unpacked.blocks.findIndex((b) => b.body.split('\n/* ==== ').length > 1);
  assert.ok(multiIdx >= 0, 'expected a block containing multiple modules');
  const parts = unpacked.blocks[multiIdx].body.split(/(?=^\/\* ==== )/m);
  assert.ok(parts.length >= 2);
  const swapped = [parts[1], parts[0], ...parts.slice(2)].join('');
  const reordered = {
    segments: unpacked.segments,
    assets: unpacked.assets,
    blocks: unpacked.blocks.map((b, i) => (i === multiIdx ? { ...b, body: swapped } : b)),
  };
  assert.throws(() => checkHtml(repack(reordered), built), /contents differ/);

  // Wrong block kind (shared vs client)
  const flippedKind = {
    segments: unpacked.segments,
    assets: unpacked.assets,
    blocks: unpacked.blocks.map((b, i) => (i === 0 ? { ...b, kind: b.kind === 'shared' ? 'client' : 'shared' } : b)),
  };
  assert.throws(() => checkHtml(repack(flippedKind), built), /expected/);

  // Missing packed block
  const missingBlock = {
    segments: [unpacked.segments[0], ...unpacked.segments.slice(2)],
    assets: unpacked.assets,
    blocks: unpacked.blocks.slice(1),
  };
  assert.throws(() => checkHtml(repack(missingBlock), built), /packed blocks/);

  // Stale template / CSS
  const staleTemplate = built.html.replace('<title>Alpenglow</title>', '<title>Alpenglow Old</title>');
  assert.throws(() => checkHtml(staleTemplate, built), /template, bootstrap, or server block differs/);

  // Stale __BUILD hash
  const staleHash = built.html.replace(`const __BUILD = '${built.version}';`, "const __BUILD = '0000000000';");
  assert.throws(() => checkHtml(staleHash, built), /template, bootstrap, or server block differs/);

  // Stale server block
  const staleServer = built.html.replace('id=alpenglow-server>\n', 'id=alpenglow-server>\n// stale server\n');
  assert.throws(() => checkHtml(staleServer, built), /template, bootstrap, or server block differs/);

  // Corrupt payloads
  const corrupt = built.html.replace(
    /<script type=text\/plain data-ag=(shared|client)>[^<]+<\/script>/,
    `<script type=text/plain data-ag=$1>${bytesText(Buffer.from([0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]))}</script>`,
  );
  assert.throws(() => checkHtml(corrupt, built), /failed to inflate/);
  const badText = built.html.replace(
    /<script type=text\/plain data-ag=(shared|client)>[^<]+<\/script>/,
    '<script type=text/plain data-ag=$1>\u0300</script>',
  );
  assert.throws(() => checkHtml(badText, built), /not valid packed text/);

  // Stale, missing and extra assets
  const staleAsset = { ...unpacked, assets: unpacked.assets.map((a, i) => (i === 0 ? { ...a, bytes: Buffer.concat([a.bytes, Buffer.from([1])]) } : a)) };
  assert.throws(() => checkHtml(repack(staleAsset), built), /asset .* differs/);
  const missingAsset = { ...unpacked, segments: [...unpacked.segments.slice(0, -2), unpacked.segments.at(-1)], assets: unpacked.assets.slice(0, -1) };
  assert.throws(() => checkHtml(repack(missingAsset), built), /assets .*expected/);

  // End-to-end CLI --check with temp file (level 1 passes, stale fails with exit code 1)
  const dir = mkdtempSync(path.join(tmpdir(), 'alpenglow-pack-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const tmpFile = path.join(dir, 'Alpenglow.html');

  writeFileSync(tmpFile, level1);
  const okOut = execFileSync(process.execPath, [BUILD_SCRIPT, '--check', '--out', tmpFile], { encoding: 'utf8' });
  assert.match(okOut, /is up to date/);

  writeFileSync(tmpFile, staleTemplate);
  assert.throws(
    () => execFileSync(process.execPath, [BUILD_SCRIPT, '--check', '--out', tmpFile], { stdio: 'pipe' }),
    (err) => err.status === 1 && /out of date/.test(err.stderr.toString('utf8')),
  );
});

test('the page shows the date of its build, which a build without changes keeps', (t) => {
  assert.equal(buildDate(new Date(2027, 0, 5, 7, 9)), '05/01/27/07/09');
  const built = fullBuild(), shown = /<p id="version">Version (\d\d(?:\/\d\d){4})<\/p>/;
  assert.match(built.html, shown);
  const older = built.html.replace(shown, '<p id="version">Version 05/01/27/07/09</p>');
  assert.notEqual(older, built.html);
  assert.doesNotThrow(() => checkHtml(older, built));
  const dir = mkdtempSync(path.join(tmpdir(), 'alpenglow-date-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const file = path.join(dir, 'Alpenglow.html'), run = (...options) => execFileSync(process.execPath, [BUILD_SCRIPT, '--out', file, ...options], { encoding: 'utf8', stdio: 'pipe' });
  writeFileSync(file, older);
  assert.match(run(), /Version 05\/01\/27\/07\/09 \(unchanged\)/);
  assert.equal(readFileSync(file, 'utf8'), older);
  run('--date', '06/01/27/08/10');
  assert.equal(shown.exec(readFileSync(file, 'utf8'))[1], '06/01/27/08/10');
  assert.throws(() => run('--date', 'today'), /is not day\/month\/year\/hour\/minute/);
});

test('semantic --check supports --single-player builds and rejects mismatched modes', () => {
  const full = build();
  const sp = build({ singlePlayer: true });
  const spLevel1 = repack(unpackHtml(sp.html), 1);
  assert.doesNotThrow(() => checkHtml(spLevel1, sp));
  assert.throws(() => checkHtml(sp.html, full), BuildError);
  assert.throws(() => checkHtml(full.html, sp), BuildError);
});
