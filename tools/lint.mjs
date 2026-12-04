#!/usr/bin/env node
// Dependency-free import hygiene: report bindings imported but never used.
//   node tools/lint.mjs [--check]     --check exits 1 when anything is reported.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DIRS = ['src', 'server', 'tools', 'test'];
const NAMED = /^import\s+\{([^}]*)\}\s+from\s+['"]([^'"]+)['"];?/;
const DEFAULT = /^import\s+([A-Za-z_$][\w$]*)\s+from\s+['"]([^'"]+)['"];?/;

function files(dir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...files(p));
    else if (/\.(?:js|mjs)$/.test(entry.name) && !/(?:ferrari_|spa_|helmetdata|driverbody|panelData)/.test(entry.name)) out.push(p);
  }
  return out;
}

const isCheck = process.argv.includes('--check');
const problems = [];
for (const file of DIRS.flatMap((d) => files(path.join(ROOT, d)))) {
  const text = fs.readFileSync(file, 'utf8');
  const lines = text.split('\n');
  const imports = [];
  for (let i = 0; i < lines.length; i++) {
    const named = NAMED.exec(lines[i]);
    if (named) {
      for (const spec of named[1].split(',')) {
        const [name, local = name] = spec.trim().split(/\s+as\s+/);
        if (name) imports.push({ local, line: i + 1 });
      }
      continue;
    }
    const def = DEFAULT.exec(lines[i]);
    if (def) imports.push({ local: def[1], line: i + 1 });
  }
  if (!imports.length) continue;
  const body = lines.filter((line) => !line.startsWith('import ') && !line.trimStart().startsWith('//')).join('\n')
    .replace(/\/\*[\s\S]*?\*\//g, ' ');
  for (const { local, line } of imports) {
    const uses = body.match(new RegExp('\\b' + local.replace(/[$]/g, '\\$') + '\\b', 'g'));
    if (!uses) problems.push(`${path.relative(ROOT, file)}:${line}  unused import ${local}`);
  }
}

for (const p of problems) console.log(p);
if (problems.length) {
  console.log(`\n${problems.length} unused import(s).`);
  if (isCheck) process.exitCode = 1;
}
