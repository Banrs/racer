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
//   --check      build in memory and exit 1 if the output differs from the file on disk
//
// The race server rides along in the same file (unless --single-player): server/standalone.mjs and the server modules
// it imports, as an inert <script type=text/plain> block at the end. It does not repeat the game modules it shares
// (the race simulation, tracks, net codec): it takes them from the game's own script in the same file, by position.
// The Multiplayer › Host a race page gives the one-line `node -e` command that reads the file and runs the block.
//
// The build is a text transform, so modules keep to a shape it can rely on (anything else is an error):
//  - imports are single lines at column 0: `import { a, b as c } from './x.js';` (named imports, relative paths;
//    server modules may also import Node's own modules, `import x from 'node:x';` or named),
//  - a module exports with at most one `export { a, b };` line, which is the last line of the file.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SRC = path.join(ROOT, 'src');
const ENTRY = 'main.js';
const PLACEHOLDER = '/* @modules */\n';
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

function build({ carassets, singlePlayer } = {}) {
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
  // the build's version: a hash of all the code (game and server). Network players must have the same one.
  const hash = createHash('sha256');
  for (const id of order) hash.update(modules.get(id).code);
  for (const id of server?.order || []) hash.update(server.own.get(id).code);
  const version = hash.digest('hex').slice(0, 10);
  const flags = `const __BUILD = '${version}';\n` + (singlePlayer ? 'const __SINGLE_PLAYER = true;\n' : '');
  const [before, after] = template.split(PLACEHOLDER);
  // each module's registry entry, and where it sits in the output (the server takes its shared modules from there)
  const at = new Map();
  let pos = before.length + flags.length, body = '';
  for (const id of order) {
    const head = `/* ==== ${id} ==== */\n`, entry = `__m["${id}"] = (() => {\n${modules.get(id).code}})();`;
    at.set(id, [pos + head.length, pos + head.length + entry.length]);
    body += head + entry + '\n\n';
    pos += head.length + entry.length + 2;
  }
  if (body.includes('</script')) throw new BuildError('a module contains "</script", which ends the page\'s script early (write <\\/script)');
  let html = before + flags + body + after;
  if (server) {
    const end = html.lastIndexOf('</body>');
    if (end < 0) throw new BuildError('src/index.html must end with </body>');
    html = html.slice(0, end) + serverBlock(server, order, at, version) + html.slice(end);
  }
  return { html, count: order.length, version };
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

// The embedded race server: its own modules, plus the positions of the game modules it shares.
function serverBlock({ own, order, shared }, gameOrder, at, version) {
  const spans = gameOrder.filter((id) => shared.has(id)).map((id) => at.get(id));
  const code = `'use strict';
// Alpenglow race server (server/standalone.mjs), run by the command on the Multiplayer › Host a race page.
const __BUILD = '${version}';
const __m = Object.create(null);
{
  const html = require('node:fs').readFileSync(gameFile, 'utf8');
  for (const [a, b] of ${JSON.stringify(spans)}) new Function('__m', '"use strict";\\n' + html.slice(a, b))(__m);
}
` + order.map((id) => `/* ==== ${id.slice(3)} ==== */\n__m["${id}"] = (() => {\n${own.get(id).code}})();\n`).join('\n');
  if (code.includes('</script')) throw new BuildError('the server code must not contain "</script"');
  return `${SERVER_TAG}\n${code}</script>\n`;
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
  const { html, count, version } = build(opt);
  const current = fs.existsSync(opt.out) ? fs.readFileSync(opt.out, 'utf8') : null;
  const rel = path.relative(process.cwd(), opt.out);
  if (opt.check) {
    if (current !== html) throw new BuildError(`${rel} is out of date: run node tools/build.mjs`);
    console.log(`${rel} is up to date (${count} modules)`);
    return;
  }
  if (current !== html) fs.writeFileSync(opt.out, html);
  console.log(`${rel}: ${count} modules, ${(Buffer.byteLength(html) / 1e6).toFixed(2)} MB, version ${version}${current === html ? ' (unchanged)' : ''}`);
}

try {
  main(process.argv.slice(2));
} catch (e) {
  if (!(e instanceof BuildError)) throw e;
  console.error('build: ' + e.message);
  process.exit(1);
}
