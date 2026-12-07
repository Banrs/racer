#!/usr/bin/env node
// Builds Alpenglow.html from src/: every module reachable from src/main.js, in depth-first dependency order (imports in
// source order), each wrapped as an entry of the __m registry inside src/index.html.
//
//   node tools/build.mjs [--out <file>] [--carassets <file>] [--single-player] [--check]
//
//   --out        output file (default: Alpenglow.html at the repository root)
//   --carassets  use this file as world/carassets.js instead of src/world/carassets.js (another set of car models)
//   --single-player  no Multiplayer on the title menu (for a hosted copy that cannot reach a race server)
//                    and no embedded race server
//   --check      build in memory and exit 1 if the file on disk differs semantically (ignoring raw deflate bytes)
//
// Code and assets are carried as text, 7 bits to a character (textBytes in src/core/binary.js): each run of modules is
// deflated into a <script type=text/plain data-ag=client|shared> block, and each asset in src/assets/ that a module
// names (as a quoted string, e.g. assetBytes('spa_heights.bin')) rides as it is in a <script type=text/plain
// data-asset=name> block. Assets are compressed already (or not worth compressing), so they are not deflated again. In
// the page, src/core/assets.js is replaced by a module that reads those blocks (once each) instead of the files.
//
// The race server rides along in the same file (unless --single-player): server/server.mjs and the server modules
// it imports, as an inert <script type=text/plain> block at the end. It does not repeat the game modules it shares
// (the race simulation, tracks, net codec): it inflates just the shared blocks of the game's module registry.
// The Multiplayer › Host a race page gives the one-line `node -e` command that reads the file and runs the block.
//
// The build is a text transform, so modules keep to a shape it can rely on (anything else is an error):
//  - imports are single lines at column 0: `import { a, b as c } from './x.js';` (named imports, relative paths;
//    server modules may also import Node's own modules, `import x from 'node:x';` or named),
//  - a module exports with at most one `export { a, b };` line, which is the last line of the file.
import fs from 'node:fs';
import { deflateRawSync, inflateRawSync } from 'node:zlib';
import { textBytes } from '../src/core/binary.js';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SRC = path.join(ROOT, 'src');
const ASSETS = path.join(SRC, 'assets');
const ASSET_MODULE = 'core/assets.js';                    // (replaced in the page: see GENERATED_ASSET_MODULE)
const ENTRY = 'main.js';
const PLACEHOLDER = '<!-- @game -->';
const SERVER_ENTRY = '../server/server.mjs';              // (registry ids are relative to src/)
const SERVER_TAG = '<script type=text/plain id=alpenglow-server>';

const IMPORT = /^import \{([^}]*)\} from '([^']+)';$/;
const IMPORT_DEFAULT = /^import (\w+) from '(node:[^']+)';$/;
const EXPORT = /^export \{([^}]*)\};$/;

class BuildError extends Error {}

const names = (list) => list.split(',').map((s) => s.trim()).filter(Boolean);

// The inverse of textBytes: bytes as text, 7 bits to a character (see src/core/binary.js).
const ESCAPED = [0, 10, 13, 60];                          // NUL, LF, CR and '<'
function bytesText(bytes) {
  const groups = Math.ceil(bytes.length * 8 / 7), group = new Uint8Array(groups);
  let acc = 0, bits = 0, i = 0;
  for (let g = 0; g < groups; g++) {
    if (bits < 7) { acc = acc << 8 | (i < bytes.length ? bytes[i++] : 0); bits += 8; }
    group[g] = acc >>> (bits -= 7) & 127;
    acc &= (1 << bits) - 1;
  }
  const codes = new Uint16Array(groups);
  let n = 0;
  for (let g = 0; g < groups; g++) {
    const w = ESCAPED.indexOf(group[g]);
    codes[n++] = w < 0 ? group[g] : g + 1 < groups ? 128 + 128 * w + group[++g] : 640 + w;
  }
  return Buffer.from(codes.buffer, 0, n * 2).toString('utf16le');
}

// The page's src/core/assets.js: the bootstrap (or the race server) provides __ASSET.
const GENERATED_ASSET_MODULE = { deps: [], code: 'const assetBytes = (name) => __ASSET(name);\nreturn { assetBytes };\n' };

// The registry id of an import specifier, relative to src/ (server modules: ../server/x.mjs).
function resolve(from, spec) {
  if (!spec.startsWith('./') && !spec.startsWith('../')) throw new BuildError(`${from}: only relative imports are bundled (${spec})`);
  let id = path.posix.normalize(path.posix.join(path.posix.dirname(from), spec));
  if (id.startsWith('../src/')) id = id.slice(7);
  if (id.startsWith('../') && !(from.startsWith('../server/') && id.startsWith('../server/'))) throw new BuildError(`${from}: ${spec} is outside src/`);
  return id;
}

// One ES module -> { deps, code } where code is the body of its registry entry.
function transform(id, text, node = false) {
  const lines = text.split('\n');
  if (lines.at(-1) === '') lines.pop();
  const deps = [];
  let exported = null;
  const out = lines.map((line, i) => {
    if (line.startsWith('import ')) {
      const d = node && IMPORT_DEFAULT.exec(line);
      if (d) return `const ${d[1]} = require('${d[2]}');`;
      const m = IMPORT.exec(line);
      if (!m) throw new BuildError(`${id}:${i + 1}: unsupported import form`);
      const bindings = names(m[1]).map((n) => n.replace(/^(\S+) as (\S+)$/, '$1: $2'));
      if (node && m[2].startsWith('node:')) return `const { ${bindings.join(', ')} } = require('${m[2]}');`;
      const dep = resolve(id, m[2]);
      deps.push(dep);
      return `const { ${bindings.join(', ')} } = __m["${dep}"];`;
    }
    if (line.startsWith('export ')) {
      const m = EXPORT.exec(line);
      if (!m || i !== lines.length - 1) throw new BuildError(`${id}:${i + 1}: exports must be one \`export { ... };\` line at the end`);
      exported = names(m[1]);
      return null;
    }
    return line;
  }).filter((line) => line !== null);
  out.push(exported && exported.length ? `return { ${exported.join(', ')} };` : 'return {};');
  return { deps, code: out.join('\n') + '\n' };
}

function build({ carassets, singlePlayer, level = 9 } = {}) {
  const modules = new Map();
  const order = [];
  const visit = (id, chain) => {
    if (modules.has(id)) {
      if (!order.includes(id)) throw new BuildError(`import cycle: ${[...chain, id].join(' -> ')}`);
      return;
    }
    const file = id === 'world/carassets.js' && carassets ? path.resolve(carassets) : path.join(SRC, id);
    if (!fs.existsSync(file)) throw new BuildError(`${chain.at(-1) ?? 'entry'}: cannot find ${id}`);
    const mod = id === ASSET_MODULE ? GENERATED_ASSET_MODULE : transform(id, fs.readFileSync(file, 'utf8'));
    modules.set(id, mod);
    for (const dep of mod.deps) visit(dep, [...chain, id]);
    order.push(id);
  };
  visit(ENTRY, []);
  const template = fs.readFileSync(path.join(SRC, 'index.html'), 'utf8')
    .replace('/* @font-license */', () => '/*\n' + fs.readFileSync(path.join(SRC, 'ui/fonts/OFL.txt'), 'utf8') + '*/')
    .replace(/url\((ui\/fonts\/[a-z-]+\.woff2)\)/g, (_, file) =>
      'url(data:font/woff2;base64,' + fs.readFileSync(path.join(SRC, file)).toString('base64') + ')');
  if (template.split(PLACEHOLDER).length !== 2) throw new BuildError(`src/index.html must contain ${PLACEHOLDER.trim()} once`);
  const server = singlePlayer ? null : serverModules(modules);
  const assets = usedAssets(order.map((id) => modules.get(id).code).join('\n'));
  // the build's version: a hash of all the code (game and server) and assets. Network players must have the same one.
  const hash = createHash('sha256');
  for (const id of order) hash.update(modules.get(id).code);
  for (const id of server?.order || []) hash.update(server.own.get(id).code);
  for (const { name, bytes } of assets) hash.update(name).update(bytes);
  const version = hash.digest('hex').slice(0, 10);
  const flags = `const __BUILD = '${version}';\n` + (singlePlayer ? 'const __SINGLE_PLAYER = true;\n' : '');
  // Preserve execution order. A standalone host can read the shared blocks without unpacking renderer assets.
  const rawBlocks = [];
  for (const id of order) {
    const kind = server?.shared.has(id) ? 'shared' : 'client';
    if (rawBlocks.at(-1)?.kind !== kind) rawBlocks.push({ kind, entries: [] });
    rawBlocks.at(-1).entries.push(`/* ==== ${id} ==== */\n__m["${id}"] = (() => {\n${modules.get(id).code}})();\n`);
  }
  const blocks = rawBlocks.map(({ kind, entries }) => ({ kind, body: entries.join('\n') }));
  const packed = [
    ...blocks.map(({ kind, body }) => `<script type=text/plain data-ag=${kind}>${bytesText(deflateRawSync(Buffer.from(body), { level }))}</script>`),
    ...assets.map(({ name, bytes }) => `<script type=text/plain data-asset=${name}>${bytesText(bytes)}</script>`),
  ].join('\n');
  const prologue = "(() => {\n'use strict';\n" + flags + 'const __ASSET = window.__agAsset;\ndelete window.__agAsset;\nconst __m = Object.create(null);';
  const bootstrap = `<script>
(async () => {
  ${textBytes}
  // Each asset is read once (its reader keeps what it decodes), so its text is let go as soon as it is read.
  const assets = new Map();
  for (const node of document.querySelectorAll('script[data-asset]')) {
    assets.set(node.dataset.asset, node.textContent);
    node.remove();
  }
  window.__agAsset = async (name) => {
    const text = assets.get(name);
    if (text === undefined) throw new Error(\`Alpenglow has no asset \${name} (or it was read already)\`);
    assets.delete(name);
    return textBytes(text);
  };
  const nodes = document.querySelectorAll('script[data-ag]');
  const parts = await Promise.all(Array.from(nodes, node => {
    const bytes = textBytes(node.textContent);
    node.remove();
    return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate-raw'))).text();
  }));
  const script = document.createElement('script');
  script.textContent = [${JSON.stringify(prologue)}, ...parts, '})();'].join('\\n');
  document.body.append(script);
  script.remove();
})().catch(error => {
  const diagnostic = document.getElementById('diag');
  diagnostic.hidden = false;
  diagnostic.textContent = 'Could not unpack Alpenglow. ' + error.message;
});
</script>`;
  const game = [packed, bootstrap, server && serverBlock(server, version)].filter(Boolean).join('\n');
  const html = template.replace(PLACEHOLDER, () => game);
  return { html, count: order.length, version, blocks, assets };
}

// The files of src/assets/ that the bundled modules name, in name order.
function usedAssets(code) {
  if (!fs.existsSync(ASSETS)) return [];
  return fs.readdirSync(ASSETS).sort()
    .filter((name) => code.includes(`'${name}'`) || code.includes(`"${name}"`))
    .map((name) => {
      if (!/^[\w.-]+$/.test(name)) throw new BuildError(`asset file name ${name} has characters other than letters, digits, '_', '.' and '-'`);
      return { name, bytes: fs.readFileSync(path.join(ASSETS, name)) };
    });
}

// The embedded race server's own modules (server/), and the game modules it shares, in dependency order.
function serverModules(game) {
  const own = new Map(), order = [], shared = new Set();
  const share = (id) => { if (shared.has(id)) return; shared.add(id); for (const d of game.get(id).deps) share(d); };
  const visit = (id) => {
    if (own.has(id) || shared.has(id)) return;
    if (!id.startsWith('../')) {
      if (!game.has(id)) throw new BuildError(`the server needs ${id}, which the game does not include`);
      share(id);
      return;
    }
    const file = path.join(SRC, id);
    if (!fs.existsSync(file)) throw new BuildError(`cannot find ${id}`);
    const mod = transform(id, fs.readFileSync(file, 'utf8'), true);
    own.set(id, mod);
    for (const dep of mod.deps) visit(dep);
    order.push(id);
  };
  visit(SERVER_ENTRY);
  return { own, order, shared };
}

// The race host reads the same dependency-closed simulation blocks as the browser.
function serverBlock({ own, order }, version) {
  const code = `'use strict';
// Alpenglow race server (embedded from server/server.mjs), run by the command on Multiplayer › Host a race.
const __BUILD = '${version}';
const __m = Object.create(null);
{
  const html = require('node:fs').readFileSync(gameFile, 'utf8');
  ${textBytes}
  const assets = new Map(Array.from(html.matchAll(/<script type=text[/]plain data-asset=([^\\s>]+)>([^<]*)<[/]script>/g), (m) => [m[1], m[2]]));
  const __ASSET = async (name) => {
    if (!assets.has(name)) throw new Error('the game file has no asset ' + name);
    return textBytes(assets.get(name));
  };
  const blocks = html.matchAll(/<script type=text[/]plain data-ag=shared>([^<]+)<[/]script>/g);
  const inflate = require('node:zlib').inflateRawSync;
  for (const match of blocks) new Function('__m', '__ASSET', '"use strict";\\n' + inflate(textBytes(match[1])).toString('utf8'))(__m, __ASSET);
}
` + order.map((id) => `/* ==== ${id.slice(3)} ==== */\n__m["${id}"] = (() => {\n${own.get(id).code}})();\n`).join('\n') + `
const { startServer, options } = __m["../server/server.mjs"];
startServer(options(process.argv.slice(2), { game: gameFile, build: __BUILD })).catch((e) => {
  console.error(e.code === 'EADDRINUSE' ? 'A server is already running on this port (another window?).' : 'server: ' + e.message);
  process.exit(1);
});
`;
  if (code.includes('</script')) throw new BuildError('the server code must not contain "</script"');
  return `${SERVER_TAG}\n${code}</script>\n`;
}

const PACKED_BLOCK = /<script type=text\/plain data-(ag|asset)=([^\s>]+)>([^<]*)<\/script>/g;

// Unpack an Alpenglow HTML bundle into its surrounding segments, inflated module blocks and assets.
function unpackHtml(html) {
  const segments = [];
  const blocks = [];
  const assets = [];
  let cursor = 0;
  for (const match of html.matchAll(PACKED_BLOCK)) {
    const [full, type, kind, payload] = match;
    if (type === 'ag' && kind !== 'shared' && kind !== 'client') {
      throw new BuildError(`unexpected packed block kind "${kind}"`);
    }
    const what = type === 'ag' ? `packed block ${blocks.length} (${kind})` : `asset ${kind}`;
    let bytes;
    try {
      bytes = textBytes(payload);
    } catch (e) {
      throw new BuildError(`${what} is not valid packed text: ${e.message}`);
    }
    if (type === 'asset') {
      assets.push({ name: kind, bytes });
    } else {
      let body;
      try {
        body = inflateRawSync(bytes).toString('utf8');
      } catch (e) {
        throw new BuildError(`${what} failed to inflate: ${e.message}`);
      }
      blocks.push({ kind, body });
    }
    segments.push(html.slice(cursor, match.index));
    cursor = match.index + full.length;
  }
  segments.push(html.slice(cursor));
  return { segments, blocks, assets };
}

// Verify an HTML bundle semantically against a fresh build, ignoring differences in deflate compression bytes.
function checkHtml(current, built, label = 'Alpenglow.html') {
  if (current === null) throw new BuildError(`${label} does not exist: run node tools/build.mjs`);
  const actual = unpackHtml(current);
  const expected = unpackHtml(built.html);
  if (actual.blocks.length !== built.blocks.length) {
    throw new BuildError(`${label} is out of date (expected ${built.blocks.length} packed blocks, found ${actual.blocks.length}): run node tools/build.mjs`);
  }
  for (let i = 0; i < built.blocks.length; i++) {
    const a = actual.blocks[i], e = built.blocks[i];
    if (a.kind !== e.kind) {
      throw new BuildError(`${label} is out of date (block ${i} is ${a.kind}, expected ${e.kind}): run node tools/build.mjs`);
    }
    if (a.body !== e.body) {
      throw new BuildError(`${label} is out of date (block ${i} (${e.kind}) contents differ): run node tools/build.mjs`);
    }
  }
  const assetNames = (list) => list.map((a) => a.name).join(', ');
  if (assetNames(actual.assets) !== assetNames(built.assets)) {
    throw new BuildError(`${label} is out of date (assets ${assetNames(actual.assets) || 'none'}, expected ${assetNames(built.assets) || 'none'}): run node tools/build.mjs`);
  }
  for (let i = 0; i < built.assets.length; i++) {
    if (!Buffer.from(actual.assets[i].bytes).equals(built.assets[i].bytes)) {
      throw new BuildError(`${label} is out of date (asset ${built.assets[i].name} differs): run node tools/build.mjs`);
    }
  }
  const buildHashes = (segs) => [...segs.join('').matchAll(/const __BUILD = '([a-f0-9]+)';/g)].map((m) => m[1]);
  const actualBuilds = buildHashes(actual.segments);
  const expectedBuilds = buildHashes(expected.segments);
  if (actualBuilds.length !== expectedBuilds.length || actualBuilds.some((h) => h !== built.version)) {
    throw new BuildError(`${label} is out of date (__BUILD hash mismatch, expected ${built.version}): run node tools/build.mjs`);
  }
  if (actual.segments.length !== expected.segments.length || actual.segments.some((seg, i) => seg !== expected.segments[i])) {
    throw new BuildError(`${label} is out of date (template, bootstrap, or server block differs): run node tools/build.mjs`);
  }
}

function main(argv) {
  const opt = { out: path.join(ROOT, 'Alpenglow.html'), carassets: null, singlePlayer: false, check: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => { if (i + 1 >= argv.length) throw new BuildError(`missing value for ${a}`); return argv[++i]; };
    if (a === '--out') opt.out = path.resolve(next());
    else if (a === '--carassets') opt.carassets = next();
    else if (a === '--check') opt.check = true;
    else if (a === '--single-player') opt.singlePlayer = true;
    else throw new BuildError(`unknown option ${a}`);
  }
  const built = build(opt);
  const { html, count, version } = built;
  const current = fs.existsSync(opt.out) ? fs.readFileSync(opt.out, 'utf8') : null;
  const rel = path.relative(process.cwd(), opt.out);
  if (opt.check) {
    checkHtml(current, built, rel);
    console.log(`${rel} is up to date (${count} modules, version ${version})`);
    return;
  }
  if (current !== html) fs.writeFileSync(opt.out, html);
  console.log(`${rel}: ${count} modules, ${(Buffer.byteLength(html) / 1e6).toFixed(2)} MB, version ${version}${current === html ? ' (unchanged)' : ''}`);
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  try {
    main(process.argv.slice(2));
  } catch (e) {
    if (!(e instanceof BuildError)) throw e;
    console.error('build: ' + e.message);
    process.exit(1);
  }
}

export { BuildError, build, bytesText, unpackHtml, checkHtml };
