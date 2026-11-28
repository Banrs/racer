#!/usr/bin/env node
// Builds Alpenglow.html from src/: every module reachable from src/main.js, in depth-first dependency order (imports in
// source order), each wrapped as an entry of the __m registry inside src/index.html.
//
//   node tools/build.mjs [--out <file>] [--carassets <file>] [--single-player] [--check]
//
//   --out        output file (default: Alpenglow.html at the repository root)
//   --carassets  use this file as world/carassets.js (the imported car models, which stay out of this repository)
//   --single-player  no Multiplayer on the title menu (a copy that cannot reach a race server: the claude.ai artifact)
//   --check      build in memory and exit 1 if the output differs from the file on disk
//
// The build is a text transform, so modules keep to a shape it can rely on (anything else is an error):
//  - imports are single lines at column 0: `import { a, b as c } from './x.js';` (named imports, relative paths),
//  - a module exports with at most one `export { a, b };` line, which is the last line of the file.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SRC = path.join(ROOT, 'src');
const ENTRY = 'main.js';
const PLACEHOLDER = '/* @modules */\n';

const IMPORT = /^import \{([^}]*)\} from '([^']+)';$/;
const EXPORT = /^export \{([^}]*)\};$/;

class BuildError extends Error {}

const names = (list) => list.split(',').map((s) => s.trim()).filter(Boolean);

// The registry id of an import specifier, relative to src/.
function resolve(from, spec) {
  if (!spec.startsWith('./') && !spec.startsWith('../')) throw new BuildError(`${from}: only relative imports are bundled (${spec})`);
  const id = path.posix.normalize(path.posix.join(path.posix.dirname(from), spec));
  if (id.startsWith('../')) throw new BuildError(`${from}: ${spec} is outside src/`);
  return id;
}

// One ES module -> { deps, code } where code is the body of its registry entry.
function transform(id, text) {
  const lines = text.split('\n');
  if (lines.at(-1) === '') lines.pop();
  const deps = [];
  let exported = null;
  const out = lines.map((line, i) => {
    if (line.startsWith('import ')) {
      const m = IMPORT.exec(line);
      if (!m) throw new BuildError(`${id}:${i + 1}: unsupported import form`);
      const dep = resolve(id, m[2]);
      deps.push(dep);
      const bindings = names(m[1]).map((n) => n.replace(/^(\S+) as (\S+)$/, '$1: $2'));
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
  const template = fs.readFileSync(path.join(SRC, 'index.html'), 'utf8');
  if (template.split(PLACEHOLDER).length !== 2) throw new BuildError(`src/index.html must contain ${PLACEHOLDER.trim()} once`);
  const body = order.map((id) => `/* ==== ${id} ==== */\n__m["${id}"] = (() => {\n${modules.get(id).code}})();\n\n`).join('');
  const flags = singlePlayer ? 'const __SINGLE_PLAYER = true;\n' : '';
  return { html: template.replace(PLACEHOLDER, () => flags + body), count: order.length };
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
  const { html, count } = build(opt);
  const current = fs.existsSync(opt.out) ? fs.readFileSync(opt.out, 'utf8') : null;
  const rel = path.relative(process.cwd(), opt.out);
  if (opt.check) {
    if (current !== html) throw new BuildError(`${rel} is out of date: run node tools/build.mjs`);
    console.log(`${rel} is up to date (${count} modules)`);
    return;
  }
  if (current !== html) fs.writeFileSync(opt.out, html);
  console.log(`${rel}: ${count} modules, ${(Buffer.byteLength(html) / 1e6).toFixed(2)} MB${current === html ? ' (unchanged)' : ''}`);
}

try {
  main(process.argv.slice(2));
} catch (e) {
  if (!(e instanceof BuildError)) throw e;
  console.error('build: ' + e.message);
  process.exit(1);
}
