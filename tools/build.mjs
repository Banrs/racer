#!/usr/bin/env node
// Builds Alpenglow.html from src/: every module reachable from src/main.js, in depth-first dependency order (imports in
// source order), each wrapped as an entry of the __m registry inside src/index.html.
//
//   node tools/build.mjs [--out <file>] [--split <dir>] [--carassets <file>] [--single-player] [--date <version>] [--compact] [--check]
//
//   --out        output file (default: Alpenglow.html at the repository root)
//   --split      for a host that caps the size of a page: write <dir>/index.html without the assets, which it fetches
//                from <dir>/assets/NAME.txt (the same text), single-player. It needs a web server, not file://
//   --carassets  use this file as world/carassets.js instead of src/world/carassets.js (another set of car models)
//   --single-player  no Multiplayer on the title menu (for a hosted copy that cannot reach a race server)
//                    and no embedded race server
//   --date       the version that the page shows, day/month/year/hour/minute (default: now). A build that changes nothing
//                else keeps the date of the file on disk
//   --compact    try Zopfli for the code blocks (optional Python dependency, as in bake.mjs)
//   --check      build in memory and exit 1 if the file on disk differs semantically (ignoring its date and raw deflate bytes)
//
// Code and assets are carried as printable text, base 91 (textBytes below): each run of modules is
// deflated into a <script type=text/plain data-ag=KIND> block, and each asset in src/assets/ that a module names (as a
// quoted string, e.g. assetBytes('spa_heights.bin')) rides as it is in a <script type=text/plain data-asset=name>
// block. Assets are compressed already (or not worth compressing), so they are not deflated again. In the page,
// src/core/assets.js is replaced by a module that reads those blocks (once each) instead of the files.
//
// The page runs every block. A block's kind says who else reads it: shared, the race server; client, nobody. The server's
// modules are closed under imports, so it takes whole blocks and none is repeated.
//
// The race server rides along in the same file (unless --single-player): server/server.mjs and the server modules
// it imports, as an inert <script type=text/plain> block at the end. It does not repeat the game modules it shares
// (the race simulation, tracks, net codec): it inflates just the shared blocks of the game's module registry.
// The Multiplayer › Host a race page gives the one-line `node -e` command that reads the file and runs the block.
//
// The build is a text transform, so modules keep to a shape it can rely on (anything else is an error):
//  - imports are single lines at column 0: `import { a, b as c } from './x.js';` (named imports, relative paths;
//    server modules may also import Node's own modules, `import x from 'node:x';` or named),
//  - a module exports with at most one `export { a, b as c };` line, which is the last line of the file,
//  - each module body must parse as a function body (no top-level await or import.meta).
import fs from 'node:fs';
import { execFileSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { deflateRawSync, inflateRawSync } from 'node:zlib';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SRC = path.join(ROOT, 'src');
const ASSETS = path.join(SRC, 'assets');
const ASSET_MODULE = 'core/assets.js';                    // replaced in the page by the bootstrap
const ENTRY = 'main.js';
const PLACEHOLDER = '<!-- @game -->';
const SERVER_ENTRY = '../server/server.mjs';              // (registry ids are relative to src/)
const SERVER_TAG = '<script type=text/plain id=alpenglow-server>';
const KINDS = ['client', 'shared'];

const IMPORT = /^import \{([^}]*)\} from '([^']+)';$/;
const IMPORT_DEFAULT = /^import (\w+) from '(node:[^']+)';$/;
const EXPORT = /^export \{([^}]*)\};$/;

class BuildError extends Error {}

const names = (list) => list.split(',').map((s) => s.trim()).filter(Boolean);

// Fixed 13-bit pairs in printable ASCII. Exclude < > & from the script
// body. A single last digit carries up to six bits. Refuse nonzero
// padding and spare pairs so a damaged block fails before inflation.
const B91 = "!\"#$%'()*+,-./0123456789:;=?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~";
function textBytes(text) {
  const n = text.length, size = Math.floor(n * 13 / 16);
  if (n !== Math.ceil(size * 16 / 13)) throw new Error('Invalid packed text');
  const d = new Uint8Array(65536).fill(255);
  for (let i = 0; i < 91; i++) d[B91.charCodeAt(i)] = i;
  function pair(i) {
    const a = d[text.charCodeAt(i)], b = d[text.charCodeAt(i + 1)];
    const v = a + 91 * b;
    if ((a | b) & 128 || v > 8191) throw new Error('Invalid packed text');
    return v;
  }
  const out = new Uint8Array(size);
  let bits = 0, shift = 0, j = 0, i = 0;
  // 26 new bits plus 0, 2, 4 or 6 pending bits fit one word.
  for (; i + 3 < n; i += 4) {
    const v = bits | (pair(i) | pair(i + 2) << 13) << shift;
    out[j++] = v; out[j++] = v >>> 8; out[j++] = v >>> 16;
    bits = v >>> 24; shift += 2;
    if (shift === 8) { out[j++] = bits; bits = shift = 0; }
  }
  if (i + 1 < n) { bits |= pair(i) << shift; shift += 13; i += 2; }
  if (i < n) bits |= d[text.charCodeAt(i)] << shift;
  while (j < size) { out[j++] = bits; bits >>>= 8; }
  if (bits) throw new Error('Invalid packed text');
  return out;
}

// Write low bits first. One short digit
// suffices for 1–6 bits, two digits for 7–13 bits (91² > 8192).
function bytesText(bytes) {
  const out = Buffer.alloc(Math.ceil(bytes.length * 16 / 13));
  let bits = 0, length = 0, i = 0;
  for (const byte of bytes) {
    bits |= byte << length;
    length += 8;
    if (length < 13) continue;
    const v = bits & 8191;
    out[i++] = B91.charCodeAt(v % 91); out[i++] = B91.charCodeAt(v / 91);
    bits >>>= 13; length -= 13;
  }
  if (length) out[i++] = B91.charCodeAt(bits % 91);
  if (length > 6) out[i] = B91.charCodeAt(bits / 91);
  return out.toString('latin1');
}

// Only the asset source changes between development and a bundled page.
const embeddedAssets = { deps: [], code: 'const assetBytes = (name) => __ASSET(name);\nreturn { assetBytes };\n' };

// The registry id of an import specifier, relative to src/ (server modules: ../server/x.mjs).
function resolve(from, spec) {
  if (!spec.startsWith('./') && !spec.startsWith('../')) throw new BuildError(`${from}: only relative imports are bundled (${spec})`);
  let id = path.posix.normalize(path.posix.join(path.posix.dirname(from), spec));
  if (id.startsWith('../src/')) id = id.slice(7);
  if (id.startsWith('../') && !(from.startsWith('../server/') && id.startsWith('../server/'))) throw new BuildError(`${from}: ${spec} is outside src/`);
  return id;
}

// Drops `//` comments and indentation from code, and from WGSL templates (`/* wgsl */` before the backtick),
// but nowhere else: other templates, strings, block comments and regular expressions keep every character.
function strip(id, code) {
  const out = [], stack = [{ wgsl: null, braces: 0 }];   // code (wgsl null) and `${` frames, and the templates around
  let inner = null, prev = '', word = '';                // inner: a quote, '*' (block comment) or '/' (regex)
  for (const line of code.split('\n')) {
    const top = stack.at(-1), body = line.trimStart();
    const free = !inner && (top.wgsl === null || (top.wgsl && !/[`\\]|\$\{|\*\//.test(body)));
    if (free && body.startsWith('//')) continue;
    const text = !inner && top.wgsl !== false ? body : line;
    out.push(text);
    let regexClass = false;
    prev += ' ';
    for (let i = 0; i < text.length; i++) {
      const c = text[i], frame = stack.at(-1);
      if (inner === '*') { if (c === '*' && text[i + 1] === '/') inner = null, i++; continue; }
      if (inner) {
        if (c === '\\') i++;
        else if (inner === '/' && (c === '[' || c === ']')) regexClass = c === '[';
        else if (c === inner && !(inner === '/' && regexClass)) inner = null, prev = word = 'x';
        continue;
      }
      // Never consume an interpolation, template boundary or escape in
      // a shader comment. Ordinary templates include raw data and URLs.
      if (c === '/' && text[i + 1] === '/' && (frame.wgsl === null ||
          (frame.wgsl && !/[`\\]|\$\{|\*\//.test(text.slice(i))))) {
        out[out.length - 1] = text.slice(0, i).trimEnd();
        break;
      }
      if (frame.wgsl !== null) {
        if (c === '\\') i++;
        else if (c === '`') stack.pop(), prev = word = 'x';
        else if (c === '$' && text[i + 1] === '{') stack.push({ wgsl: null, braces: 0 }), i++, prev = '{';
        continue;
      }
      if (c === '/' && text[i + 1] === '*') { inner = '*'; i++; continue; }
      if (c === '/' && (/^\s*$|[(,=:[!&|?{};+\-*%<>~^]\s*$/.test(prev)
        || /^(return|typeof|case|in|of|new|delete|void|throw|yield|await)$/.test(word))) { inner = '/'; continue; }
      if (c === "'" || c === '"') { inner = c; continue; }
      if (c === '`') { stack.push({ wgsl: /\/\* wgsl \*\/\s*$/.test(text.slice(0, i)) }); continue; }
      if (c === '{') frame.braces++;
      if (c === '}' && frame.braces-- === 0) { stack.pop(); continue; }
      if (/\s/.test(c)) { prev += ' '; continue; }
      word = /[\w$]/.test(c) ? (/[\w$]$/.test(prev) ? word : '') + c : '';
      prev = c;
    }
    const open = inner === '/' || ((inner === "'" || inner === '"') && !text.endsWith('\\'));
    if (open) throw new BuildError(`${id}: strip lost track of a literal`);
  }
  if (inner || stack.length !== 1 || stack[0].braces) throw new BuildError(`${id}: strip lost track of a literal`);
  return out.join('\n');
}

// One ES module -> { deps, code } where code is the body of its registry entry.
function transform(id, text, node = false) {
  const lines = text.split('\n');
  if (lines.at(-1) === '') lines.pop();
  const deps = [];
  let exported = null;
  const out = lines.map((line, i) => {
    if (/^\s+(import|export)[\s{]/.test(line)) throw new BuildError(`${id}:${i + 1}: imports and exports must start at column 0`);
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
      exported = names(m[1]).map((n) => n.replace(/^(\S+) as (\S+)$/, '$2: $1'));
      return null;
    }
    return line;
  }).filter((line) => line !== null);
  out.push(exported && exported.length ? `return { ${exported.join(', ')} };` : 'return {};');
  const code = strip(id, out.join('\n') + '\n');
  // Whatever the line rules miss (top-level await, import.meta, ...) would stop the whole bundle from parsing.
  try { new Function('"use strict";\n' + code); } catch (e) { throw new BuildError(`${id}: ${e.message}`); }
  return { deps, code };
}

// The version that the page shows: day/month/year/hour/minute of the build, on this computer's clock.
function buildDate(at = new Date()) {
  return [at.getDate(), at.getMonth() + 1, at.getFullYear() % 100, at.getHours(), at.getMinutes()].map((n) => String(n).padStart(2, '0')).join('/');
}
const DATE = /^\d\d(\/\d\d){4}$/, SHOWN_DATE = /(<p id="version">Version )[\d/]*(<\/p>)/;
// The page without that date, which alone does not make two builds different.
const undated = (html) => html.replace(SHOWN_DATE, '$1$2');

function build({ carassets, singlePlayer, split, level = 9, date = buildDate() } = {}) {
  const modules = new Map();
  const order = [];
  const visit = (id, chain) => {
    if (modules.has(id)) {
      if (!order.includes(id)) throw new BuildError(`import cycle: ${[...chain, id].join(' -> ')}`);
      return;
    }
    const file = id === 'world/carassets.js' && carassets ? path.resolve(carassets) : path.join(SRC, id);
    if (!fs.existsSync(file)) throw new BuildError(`${chain.at(-1) ?? 'entry'}: cannot find ${id}`);
    const mod = id === ASSET_MODULE ? embeddedAssets : transform(id, fs.readFileSync(file, 'utf8'));
    modules.set(id, mod);
    for (const dep of mod.deps) visit(dep, [...chain, id]);
    order.push(id);
  };
  visit(ENTRY, []);
  const template = fs.readFileSync(path.join(SRC, 'index.html'), 'utf8')
    .replace('<!-- @version -->', () => 'Version ' + date)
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
  const packed = packedBlocks(blocks, split ? [] : assets, level).join('\n');
  const prologue = "(() => {\n'use strict';\n" + flags + 'const __ASSET = window.__agAsset;\ndelete window.__agAsset;\nconst __m = Object.create(null);';
  const bootstrap = `<script>
{
const fail = (prefix, error) => {
  const diagnostic = document.getElementById('diag');
  diagnostic.hidden = false;
  diagnostic.textContent = prefix + (error?.message || error);
  document.getElementById('preload')?.remove();
};
(async () => {
  const B91 = ${JSON.stringify(B91)};
  ${textBytes}
  // Each asset is read once (its reader keeps what it decodes), so its text is let go as soon as it is read.
  const assets = new Map();
  for (const node of document.querySelectorAll('script[data-asset]')) {
    assets.set(node.dataset.asset, node.textContent);
    node.remove();
  }
  window.__agAsset = async (name) => {
    ${split ? `const response = await fetch('assets/' + name + '.txt');
    if (!response.ok) throw new Error('Alpenglow could not load ' + name);
    return textBytes(await response.text());` : `const text = assets.get(name);
    if (text === undefined) throw new Error(\`Alpenglow has no asset \${name} (or it was read already)\`);
    assets.delete(name);
    return textBytes(text);`}
  };
  const nodes = document.querySelectorAll('script[data-ag]');
  const parts = await Promise.all(Array.from(nodes, node => {
    const bytes = textBytes(node.textContent);
    node.remove();
    return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate-raw'))).text();
  }));
  const script = document.createElement('script');
  script.textContent = [${JSON.stringify(prologue)}, ...parts, '})();'].join('\\n');
  // The script runs as it is appended: a parse error or a module's top-level throw goes to window, not here. This
  // listener comes first, so it keeps main.js's own error listener from reporting the same start-up error again.
  const failStart = (event) => { event.stopImmediatePropagation(); fail('Could not start Alpenglow. ', event); };
  window.addEventListener('error', failStart);
  document.body.append(script);
  window.removeEventListener('error', failStart);
  script.remove();
})().catch(error => fail('Could not unpack Alpenglow. ', error));
}
</script>`;
  const game = [packed, bootstrap, server && serverBlock(server, version)].filter(Boolean).join('\n');
  const html = template.replace(PLACEHOLDER, () => game);
  return { html, count: order.length, version, blocks, assets };
}

// The release build uses the same optional raw DEFLATE optimiser as bake.mjs.
// Only compressed bytes change. Keep the checked-in assets and module hash intact.
function packedBlocks(blocks, assets, level = 9) {
  const compact = level === 'compact';
  const data = blocks.map(({ body }) => deflateRawSync(body, { level: compact ? 9 : level }));
  if (compact) {
    const dir = fs.mkdtempSync(path.join(tmpdir(), 'alpenglow-'));
    try {
      const files = data.map((_, i) => path.join(dir, i + '.bin'));
      files.forEach((file, i) => fs.writeFileSync(file, data[i]));
      execFileSync(process.env.PYTHON || 'python3',
        [path.join(ROOT, 'tools/reconstruction/deflate.py'), ...files], { stdio: 'inherit' });
      files.forEach((file, i) => { data[i] = fs.readFileSync(file); });
    } finally { fs.rmSync(dir, { recursive: true, force: true }); }
  }
  return [
    ...blocks.map(({ kind }, i) => `<script type=text/plain data-ag=${kind}>${bytesText(data[i])}</script>`),
    ...assets.map(({ name, bytes }) => `<script type=text/plain data-asset=${name}>${bytesText(bytes)}</script>`),
  ];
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
  const visit = (id, chain) => {
    if (own.has(id)) {
      if (!order.includes(id)) throw new BuildError(`import cycle: ${[...chain, id].join(' -> ')}`);
      return;
    }
    if (shared.has(id)) return;
    if (!id.startsWith('../')) {
      if (!game.has(id)) throw new BuildError(`the server needs ${id}, which the game does not include`);
      share(id);
      return;
    }
    const file = path.join(SRC, id);
    if (!fs.existsSync(file)) throw new BuildError(`${chain.at(-1) ?? 'server'}: cannot find ${id}`);
    const mod = transform(id, fs.readFileSync(file, 'utf8'), true);
    own.set(id, mod);
    for (const dep of mod.deps) visit(dep, [...chain, id]);
    order.push(id);
  };
  visit(SERVER_ENTRY, []);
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
  const B91 = ${JSON.stringify(B91)};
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
const { run } = __m["../server/server.mjs"];
run(process.argv.slice(2), { game: gameFile, build: __BUILD });
`;
  if (code.includes('</script')) throw new BuildError('the server code must not contain "</script"');
  return `${SERVER_TAG}\n${code}</script>\n`;
}

const PACKED_BLOCK = /<script type=text\/plain data-(ag|asset)=([^\s>]+)>([^<]*)<\/script>/g;

// The text of an HTML bundle around its packed blocks (template, bootstrap and server block).
function segmentsOf(html) {
  const segments = [];
  let cursor = 0;
  for (const match of html.matchAll(PACKED_BLOCK)) {
    segments.push(html.slice(cursor, match.index));
    cursor = match.index + match[0].length;
  }
  segments.push(html.slice(cursor));
  return segments;
}

// Migration only. Older pages use big-endian base 85, with n+1 digits for
// the last n bytes. Complete a short group with 84s before extracting bytes.
function read85(text) {
  const alphabet = '!#%()*+,-.0123456789:;=?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[]^_abcdefghijklmnopqrstuvwxyz{|}~';
  const out = new Uint8Array(Math.floor(text.length * 4 / 5));
  for (let i = 0, j = 0; i < text.length; i += 5) {
    const n = Math.min(5, text.length - i);
    let v = 0;
    for (let k = 0; k < 5; k++) {
      const digit = k < n ? alphabet.indexOf(text[i + k]) : 84;
      if (digit < 0) throw new Error('Invalid base 85 digit');
      v = v * 85 + digit;
    }
    if (n === 1 || v > 0xffffffff) throw new Error('Invalid base 85 group');
    for (let k = 1; k < n; k++) out[j++] = v >>> (32 - 8 * k);
  }
  return out;
}

// Unpack an Alpenglow HTML bundle into its surrounding segments, inflated module blocks and assets.
function unpackHtml(html) {
  const decode = html.includes('const B85 = ') ? read85 : textBytes;
  const blocks = [];
  const assets = [];
  for (const [, type, kind, payload] of html.matchAll(PACKED_BLOCK)) {
    if (type === 'ag' && !KINDS.includes(kind)) {
      throw new BuildError(`unexpected packed block kind "${kind}"`);
    }
    const what = type === 'ag' ? `packed block ${blocks.length} (${kind})` : `asset ${kind}`;
    let bytes;
    try {
      bytes = decode(payload);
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
  }
  return { segments: segmentsOf(html), blocks, assets };
}

// Verify an HTML bundle semantically against a fresh build, ignoring its date and differences in deflate compression bytes.
function checkHtml(current, built, label = 'Alpenglow.html') {
  if (current === null) throw new BuildError(`${label} does not exist: run node tools/build.mjs`);
  const actual = unpackHtml(undated(current));
  const expected = segmentsOf(undated(built.html));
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
  if (actual.segments.length !== expected.length || actual.segments.some((seg, i) => seg !== expected[i])) {
    throw new BuildError(`${label} is out of date (template, bootstrap, or server block differs): run node tools/build.mjs`);
  }
}

function main(argv) {
  const opt = { out: path.join(ROOT, 'Alpenglow.html'), carassets: null, singlePlayer: false, split: null, check: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => { if (i + 1 >= argv.length) throw new BuildError(`missing value for ${a}`); return argv[++i]; };
    if (a === '--out') opt.out = path.resolve(next());
    else if (a === '--split') Object.assign(opt, { split: path.resolve(next()), singlePlayer: true });
    else if (a === '--carassets') opt.carassets = next();
    else if (a === '--check') opt.check = true;
    else if (a === '--compact') opt.level = 'compact';
    else if (a === '--date') {
      opt.date = next();
      if (!DATE.test(opt.date)) throw new BuildError(`--date ${opt.date} is not day/month/year/hour/minute, such as ${buildDate()}`);
    }
    else if (a === '--single-player') opt.singlePlayer = true;
    else throw new BuildError(`unknown option ${a}`);
  }
  const built = build(opt);
  const { html, count, version } = built;
  if (opt.split) {
    if (opt.check) throw new BuildError('--check compares the single file: it does not go with --split');
    const dir = path.join(opt.split, 'assets');
    fs.rmSync(dir, { recursive: true, force: true });
    fs.mkdirSync(dir, { recursive: true });
    for (const { name, bytes } of built.assets) fs.writeFileSync(path.join(dir, name + '.txt'), bytesText(bytes));
    fs.writeFileSync(path.join(opt.split, 'index.html'), html);
    console.log(`${opt.split}: index.html ${(Buffer.byteLength(html) / 1e6).toFixed(2)} MB, ${built.assets.length} assets, version ${version}`);
    return;
  }
  const current = fs.existsSync(opt.out) ? fs.readFileSync(opt.out, 'utf8') : null;
  const rel = path.relative(process.cwd(), opt.out);
  if (opt.check) {
    checkHtml(current, built, rel);
    console.log(`${rel} is up to date (${count} modules, version ${version})`);
    return;
  }
  const same = current !== null && !opt.date && undated(current) === undated(html);     // then the page keeps its date
  if (!same) fs.writeFileSync(opt.out, html);
  console.log(`${rel}: ${count} modules, ${(Buffer.byteLength(html) / 1e6).toFixed(2)} MB, version ${version}, ${SHOWN_DATE.exec(same ? current : html)[0].replace(/<[^>]*>/g, '')}${same ? ' (unchanged)' : ''}`);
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

export { BuildError, build, buildDate, bytesText, textBytes, packedBlocks, unpackHtml, checkHtml };
