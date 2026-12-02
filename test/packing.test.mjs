import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';
import { deflateRawSync } from 'node:zlib';

test('standalone bootstrap restores shared and client modules in order', async () => {
  const html = readFileSync(new URL('../Alpenglow.html', import.meta.url), 'utf8');
  const bootstrap = html.match(/<script>\n(\(async \(\) => \{[\s\S]*?)<\/script>/)[1];
  const removed = [];
  const nodes = ['__m.first = "café";', 'observe(__m.first, __BUILD);'].map((code, i) => ({
    textContent: deflateRawSync(code).toString('base64'),
    remove() { removed.push(i); },
  }));
  const build = /const __BUILD = '([a-f0-9]+)';/.exec(html)[1];
  const observed = [];
  const document = {
    querySelectorAll() { return nodes; },
    createElement() { return { remove() {} }; },
    body: { append(script) { runInNewContext(script.textContent, { observe: (...args) => observed.push(args) }); } },
  };
  await runInNewContext(bootstrap, { document, Blob, DecompressionStream, Response, atob });
  assert.deepEqual(observed, [['café', build]]);
  assert.deepEqual(removed, [0, 1]);
});
