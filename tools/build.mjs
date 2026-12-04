#!/usr/bin/env node
// Builds Alpenglow.html from src/: every module reachable from src/main.js, in depth-first dependency order (imports in
// source order), each wrapped as an entry of the __m registry inside src/index.html.
//
//   node tools/build.mjs [--out <file>] [--carassets <file>] [--single-player] [--check]
//
//   --out        output file (default: Alpenglow.html at the repository root)
//   --carassets  use this file as world/carassets.js instead of src/world/carassets.js (another set of car models)
//   --single-player  no Multiplayer on the title menu (a copy that cannot reach a race server: the claude.ai artifact)
//                    and no embedded race server
//   --check      build in memory and exit 1 if the file on disk differs semantically (ignoring raw deflate bytes)
//
// The race server rides along in the same file (unless --single-player): server/standalone.mjs and the server modules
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
import { base64Bytes } from '../src/core/binary.js';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SRC = path.join(ROOT, 'src');
const ENTRY = 'main.js';
const PLACEHOLDER = '<!-- @game -->';
const SERVER_ENTRY = '../server/standalone.mjs';            // (registry ids are relative to src/)
const SERVER_TAG = '<script type=text/plain id=alpenglow-server>';

const IMPORT = /^import \{([^}]*)\} from '([^']+)';$/;
const IMPORT_DEFAULT = /^import (\w+) from '(node:[^']+)';$/;
const EXPORT = /^export \{([^}]*)\};$/;

class BuildError extends Error {}

const names = (list) => list.split(',').map((s) => s.trim()).filter(Boolean);

// The registry id of an import specifier, relative to src/ (server modules: ../server/x.mjs).
function resolve(from, spec) {
  if (!spec.startsWith('./') && !spec.startsWith('../')) throw new BuildError(`${from}: only relative imports are bundled (${spec})`);
  let id = path.posix.normalize(path.posix.join(path.posix.dirname(from), spec));
  if (id.startsWith('../src/')) id = id.slice(7);
  if (id.startsWith('../') && !(from.startsWith('../server/') && id.startsWith('../server/'))) throw new BuildError(`${from}: ${spec} is outside src/`);
  return id;
}

// One ES module -> { deps, imports, exported, code } where code is the body of its registry entry.
function transform(id, text, node = false) {
  const lines = text.split('\n');
  if (lines.at(-1) === '') lines.pop();
  const deps = [], imports = [], locals = new Set();
  let exported = null;
  const declared = new Set();
  for (const line of lines) {
    const d = line.match(/^(?:export\s+)?(?:async\s+)?(?:function|class|const|let|var)\s+(.+)$/);
    if (!d) continue;
    for (const part of d[1].split(',')) {
      const n = part.trim().match(/^([A-Za-z_$][\w$]*)/);
      if (n) declared.add(n[1]);
    }
  }
  const out = lines.map((line, i) => {
    if (line.startsWith('import ')) {
      const d = node && IMPORT_DEFAULT.exec(line);
      if (d) { locals.add(d[1]); return `const ${d[1]} = require('${d[2]}');`; }
      const m = IMPORT.exec(line);
      if (!m) throw new BuildError(`${id}:${i + 1}: unsupported import form`);
      const specs = names(m[1]).map((n) => {
        const [name, local = name] = n.split(/\s+as\s+/);
        return { name, local };
      });
      const bindings = specs.map(({ name, local }) => name === local ? name : `${name}: ${local}`);
      for (const { local } of specs) locals.add(local);
      if (node && m[2].startsWith('node:')) return `const { ${bindings.join(', ')} } = require('${m[2]}');`;
      const dep = resolve(id, m[2]);
      deps.push(dep);
      for (const { name } of specs) imports.push({ dep, name });
      return `const { ${bindings.join(', ')} } = __m["${dep}"];`;
    }
    if (line.startsWith('export ')) {
      const m = EXPORT.exec(line);
      if (!m || i !== lines.length - 1) throw new BuildError(`${id}:${i + 1}: exports must be one \`export { ... };\` line at the end`);
      exported = names(m[1]);
      for (const name of exported) {
        if (!locals.has(name) && !declared.has(name)) throw new BuildError(`${id}:${i + 1}: exported name "${name}" is not declared`);
      }
      return null;
    }
    return line;
  }).filter((line) => line !== null);
  out.push(exported && exported.length ? `return { ${exported.join(', ')} };` : 'return {};');
  return { deps, imports, exported, code: out.join('\n') + '\n' };
}

// Every imported binding must exist in the dependency export list; every .js file in src/ must be reachable.
function validateBuild(modules, own = new Map()) {
  const lookup = (id) => own.get(id) || modules.get(id);
  for (const [id, mod] of [...modules, ...own]) {
    for (const { dep, name } of mod.imports) {
      const target = lookup(dep);
      if (!target) throw new BuildError(`${id}: cannot resolve ${dep}`);
      if (!target.exported?.includes(name)) throw new BuildError(`${id}: imports "${name}" from ${dep}, which does not export it`);
    }
  }
  for (const file of fs.readdirSync(SRC, { recursive: true })) {
    const id = String(file).split(path.sep).join('/');
    if (!id.endsWith('.js')) continue;
    if (!modules.has(id)) throw new BuildError(`src/${id} is not reachable from ${ENTRY}`);
  }
}
function build({ carassets, singlePlayer, level = 6 } = {}) {
  const modules = new Map();
  const order = [];
  const visit = (id, chain) => {
    if (modules.has(id)) {
      if (!order.includes(id)) throw new BuildError(`import cycle: ${[...chain, id].join(' -> ')}`);
      return;
    }
    const file = id === 'world/carassets.js' && carassets ? path.resolve(carassets) : path.join(SRC, id);
    if (!fs.existsSync(file)) throw new BuildError(`${chain.at(-1) ?? 'entry'}: cannot find ${id}`);
    const mod = transform(id, fs.readFileSync(file, 'utf8'));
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
  validateBuild(modules, server?.own);
  // the build's version: a hash of all the code (game and server). Network players must have the same one.
  const hash = createHash('sha256');
  for (const id of order) hash.update(modules.get(id).code);
  for (const id of server?.order || []) hash.update(server.own.get(id).code);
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
  const packed = blocks.map(({ kind, body }) => {
    const bytes = deflateRawSync(Buffer.from(body), { level });
    return `<script type=text/plain data-ag=${kind}>${bytes.toString('base64')}</script>`;
  }).join('\n');
  const prologue = "(() => {\n'use strict';\n" + flags + 'const __m = Object.create(null);';
  const bootstrap = `<script>
(async () => {
  ${base64Bytes}
  const nodes = document.querySelectorAll('script[data-ag]');
  const parts = await Promise.all(Array.from(nodes, node => {
    const bytes = base64Bytes(node.textContent);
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
  return { html, count: order.length, version, blocks };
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
// Alpenglow race server (server/standalone.mjs), run by the command on the Multiplayer › Host a race page.
const __BUILD = '${version}';
const __m = Object.create(null);
{
  const html = require('node:fs').readFileSync(gameFile, 'utf8');
  const blocks = html.matchAll(/<script type=text[/]plain data-ag=shared>([^<]+)<[/]script>/g);
  const inflate = require('node:zlib').inflateRawSync;
  for (const match of blocks) new Function('__m', '"use strict";\\n' + inflate(Buffer.from(match[1], 'base64')).toString('utf8'))(__m);
}
` + order.map((id) => `/* ==== ${id.slice(3)} ==== */\n__m["${id}"] = (() => {\n${own.get(id).code}})();\n`).join('\n');
  if (code.includes('</script')) throw new BuildError('the server code must not contain "</script"');
  return `${SERVER_TAG}\n${code}</script>\n`;
}

const PACKED_BLOCK = /<script type=text\/plain data-ag=([^\s>]+)>([^<]*)<\/script>/g;
const BASE64 = /^[A-Za-z0-9+/]+={0,2}$/;

// Unpack an Alpenglow HTML bundle into its surrounding segments and inflated module blocks.
function unpackHtml(html) {
  const segments = [];
  const blocks = [];
  let cursor = 0;
  for (const match of html.matchAll(PACKED_BLOCK)) {
    const [full, kind, payload] = match;
    if (kind !== 'shared' && kind !== 'client') {
      throw new BuildError(`unexpected packed block kind "${kind}"`);
    }
    if (!payload || payload.length % 4 !== 0 || !BASE64.test(payload)) {
      throw new BuildError(`packed block ${blocks.length} (${kind}) is not valid base64`);
    }
    let body;
    try {
      body = inflateRawSync(Buffer.from(payload, 'base64')).toString('utf8');
    } catch (e) {
      throw new BuildError(`packed block ${blocks.length} (${kind}) failed to inflate: ${e.message}`);
    }
    segments.push(html.slice(cursor, match.index));
    blocks.push({ kind, body });
    cursor = match.index + full.length;
  }
  segments.push(html.slice(cursor));
  return { segments, blocks };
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
    if (a === '--out') opt.out = path.resolve(argv[++i]);
    else if (a === '--carassets') opt.carassets = argv[++i];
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

export { BuildError, build, unpackHtml, checkHtml };
