import { test } from 'node:test';
import assert from 'node:assert/strict';
import { runInNewContext } from 'node:vm';
import { createHash } from 'node:crypto';
import { build } from '../tools/build.mjs';
import { ARETE_META, buildAreteCar } from '../src/world/cars/arete.js';
import { RB17_META, buildRB17Car } from '../src/world/cars/rb17.js';
import { buildModelLods } from '../src/render/carlod.js';

// A digest of everything in a model: its typed arrays' bytes and its other values, keys sorted. (Works across realms.)
function digest(model) {
  const h = createHash('sha256');
  const walk = (v, key) => {
    h.update(key + ':');
    if (ArrayBuffer.isView(v)) h.update(v.constructor.name + v.length).update(new Uint8Array(v.buffer, v.byteOffset, v.byteLength));
    else if (v && typeof v === 'object') for (const k of Object.keys(v).sort()) walk(v[k], key + '.' + k);
    else h.update(JSON.stringify(v) ?? String(v));
  };
  walk(model, '');
  return h.digest('hex');
}

// The car worker's script, as the built page's own bootstrap hands it out.
async function fromPage() {
  const { html } = build({ level: 1 });
  const bootstrap = html.match(/<script>\n(\{\nconst fail[\s\S]*?)<\/script>/)[1];
  const packed = (type) => Array.from(html.matchAll(new RegExp(`<script type=text/plain data-${type}=([^\\s>]+)>([^<]*)</script>`, 'g')),
    ([, name, text]) => ({ textContent: text, dataset: { [type]: name }, remove() {} }));
  const codeNodes = packed('ag'), assetNodes = packed('asset');
  const window = { addEventListener() {}, removeEventListener() {} };
  const document = {
    querySelectorAll: (selector) => (selector === 'script[data-asset]' ? assetNodes : codeNodes),
    getElementById: () => null,
    createElement: () => ({ remove() {} }),
    body: { append() {} },                           // (the page script is not run here)
  };
  await runInNewContext(bootstrap, { window, document, Blob, DecompressionStream, Response });
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.equal(typeof window.__agWorker, 'string', 'the bootstrap assembled a worker script');
  return window.__agWorker;
}

for (const [id, build] of [[RB17_META.id, buildRB17Car], [ARETE_META.id, buildAreteCar]]) test(`the page's car worker builds the same ${id} and LODs as the main thread, and sends them back movable`, async () => {
  const script = await fromPage();
  // A worker scope: the script sets self.onmessage, and its reply goes through a structured clone with its transfer
  // list, as postMessage does (a buffer listed twice, or anything not cloneable, throws).
  let reply;
  const self = { postMessage(message, transfer = []) { reply = { message: structuredClone(message, { transfer }), transfer }; } };
  new Function('self', script)(self);                // (a new vm context runs the same script several times slower)
  assert.equal(typeof self.onmessage, 'function', 'serve() is listening');
  await self.onmessage({ data: { id } });
  assert.ok(reply && !reply.message.error, reply?.message.error);
  const { model } = reply.message;
  const arrays = [];
  (function collect(v) { if (ArrayBuffer.isView(v)) arrays.push(v); else if (v && typeof v === 'object') Object.values(v).forEach(collect); })(model);
  assert.equal(new Set(reply.transfer).size, reply.transfer.length);
  assert.equal(reply.transfer.length, new Set(arrays.map((a) => a.buffer)).size, 'every array buffer is moved, once');
  assert.equal(model.lods.body[0], model.body, 'the full LOD is still the body itself (Cars.init swaps it for the wiper)');
  const pack = model.lods.pack;                       // only a dense body has one
  assert.equal(!!pack, model.body.indices.length > 1500000);
  if (pack) {
    assert.equal(pack.positions, model.body.positions, 'the pack uses the exact same vertices');
    assert.ok(pack.indices.length < model.body.indices.length * 0.7);
    assert.ok(pack.indices.length > model.lods.body[1].indices.length);
    assert.ok(pack.indices.every(i => i >= 0 && i < model.body.zones.length));
  }
  const local = await build();
  local.lods = buildModelLods(local);
  assert.equal(digest(model), digest(local), 'the same model and LODs as a build on the main thread');
});
