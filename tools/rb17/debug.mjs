#!/usr/bin/env node
// Loads a forebody/sidepod/rear module with its private names exposed, for probing construction curves and trims.
//
//   node tools/rb17/debug.mjs forebody "name1, name2" 'expression using those names'
//
// Example: node tools/rb17/debug.mjs forebody "sdfLamp, deckUpper" "[sdfLamp(-2.11, 0.895), deckUpper(-2.11, 0.895)]"
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const [module, names, expression] = process.argv.slice(2);
const dir = join(ROOT, 'src', 'world', 'cars', 'rb17');
let text = readFileSync(join(dir, `${module}.js`), 'utf8');
text = text.replace(/^export \{[^}]*\};\s*$/m, '');
text += `\nexport { ${names} };\n`;
const out = join(dir, `.debug-${module}.mjs`);
writeFileSync(out, text);
try {
  const m = await import(pathToFileURL(out).href + `?t=${Date.now()}`);
  const fn = new Function(...Object.keys(m), `return (${expression});`);
  const value = fn(...Object.values(m));
  console.log(typeof value === 'string' ? value : JSON.stringify(value, (_k, v) => (typeof v === 'number' ? +v.toFixed(5) : v)));
} finally {
  writeFileSync(out, '');
  (await import('node:fs')).unlinkSync(out);
}
