import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { runInNewContext } from 'node:vm';
import { deflateRawSync } from 'node:zlib';
import { BuildError, build, checkHtml, unpackHtml } from '../tools/build.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const BUILD_SCRIPT = path.join(ROOT, 'tools/build.mjs');

function repack({ segments, blocks }, level = 6) {
  let out = segments[0];
  for (let i = 0; i < blocks.length; i++) {
    const { kind, body } = blocks[i];
    out += `<script type=text/plain data-ag=${kind}>${deflateRawSync(Buffer.from(body), { level }).toString('base64')}</script>`;
    out += segments[i + 1];
  }
  return out;
}

test('standalone bootstrap restores shared and client modules in order', async () => {
  const html = readFileSync(new URL('../Alpenglow.html', import.meta.url), 'utf8');
  const bootstrap = html.match(/<script>\n(\(async \(\) => \{[\s\S]*?)<\/script>/)[1];
  const removed = [];
  const nodes = ['__m.first = "café";', 'observe(__m.first, __BUILD);'].map((code, i) => ({
    textContent: deflateRawSync(code).toString('base64'),
    remove() { removed.push(i); },
  }));
  const buildHash = /const __BUILD = '([a-f0-9]+)';/.exec(html)[1];
  const observed = [];
  const document = {
    querySelectorAll() { return nodes; },
    createElement() { return { remove() {} }; },
    body: { append(script) { runInNewContext(script.textContent, { observe: (...args) => observed.push(args) }); } },
  };
  await runInNewContext(bootstrap, { document, Blob, DecompressionStream, Response, atob });
  assert.deepEqual(observed, [['café', buildHash]]);
  assert.deepEqual(removed, [0, 1]);
});

test('semantic --check passes across zlib compression levels and catches stale builds', (t) => {
  const built = build();
  const unpacked = unpackHtml(built.html);
  assert.ok(unpacked.blocks.length >= 2, 'expected shared and client blocks');

  // Re-compressing with different zlib levels changes raw bytes but remains semantically identical
  const level1 = repack(unpacked, 1);
  const level9 = repack(unpacked, 9);
  assert.notEqual(level1, built.html, 'level 1 output should differ in raw compressed bytes');
  assert.notEqual(level9, built.html, 'level 9 output should differ in raw compressed bytes');
  assert.doesNotThrow(() => checkHtml(level1, built));
  assert.doesNotThrow(() => checkHtml(level9, built));

  // Missing file
  assert.throws(() => checkHtml(null, built), BuildError);

  // Stale module body inside a packed block
  const staleBody = {
    segments: unpacked.segments,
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
    blocks: unpacked.blocks.map((b, i) => (i === multiIdx ? { ...b, body: swapped } : b)),
  };
  assert.throws(() => checkHtml(repack(reordered), built), /contents differ/);

  // Wrong block kind (shared vs client)
  const flippedKind = {
    segments: unpacked.segments,
    blocks: unpacked.blocks.map((b, i) => (i === 0 ? { ...b, kind: b.kind === 'shared' ? 'client' : 'shared' } : b)),
  };
  assert.throws(() => checkHtml(repack(flippedKind), built), /expected/);

  // Missing packed block
  const missingBlock = {
    segments: [unpacked.segments[0], ...unpacked.segments.slice(2)],
    blocks: unpacked.blocks.slice(1),
  };
  assert.throws(() => checkHtml(repack(missingBlock), built), /packed blocks/);

  // Stale template / CSS
  const staleTemplate = built.html.replace('<title>Alpenglow</title>', '<title>Alpenglow Old</title>');
  assert.throws(() => checkHtml(staleTemplate, built), /template, bootstrap, or server block differs/);

  // Stale __BUILD hash
  const staleHash = built.html.replace(`const __BUILD = '${built.version}';`, "const __BUILD = '0000000000';");
  assert.throws(() => checkHtml(staleHash, built), /__BUILD hash mismatch/);

  // Stale server block
  const staleServer = built.html.replace('id=alpenglow-server>\n', 'id=alpenglow-server>\n// stale server\n');
  assert.throws(() => checkHtml(staleServer, built), /template, bootstrap, or server block differs/);

  // Corrupt payload
  const corrupt = built.html.replace(
    /<script type=text\/plain data-ag=(shared|client)>[^<]+<\/script>/,
    '<script type=text/plain data-ag=$1>not-valid-base64!!!</script>',
  );
  assert.throws(() => checkHtml(corrupt, built), /valid base64/);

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

test('semantic --check supports --single-player builds and rejects mismatched modes', () => {
  const full = build();
  const sp = build({ singlePlayer: true });
  const spLevel1 = repack(unpackHtml(sp.html), 1);
  assert.doesNotThrow(() => checkHtml(spLevel1, sp));
  assert.throws(() => checkHtml(sp.html, full), BuildError);
  assert.throws(() => checkHtml(full.html, sp), BuildError);
});
