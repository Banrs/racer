#!/usr/bin/env node
// Loads any src/world/cars/rb17/<module>.js with extra private names exported, for probing construction curves and trims.
//
//   node tools/rb17/debug.mjs forebody "name1, name2" 'expression using those names'
//
// Example: node tools/rb17/debug.mjs package "pkgSp" "pkgSp().frontOpeningRadius.eval(90)"
import { readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const [module, names, expression] = process.argv.slice(2);
if (!module || !names || !expression) {
  console.error('usage: node tools/rb17/debug.mjs <module> "<names>" "<expression>"');
  process.exit(1);
}
const dir = join(ROOT, 'src', 'world', 'cars', 'rb17');
let text = readFileSync(join(dir, `${module}.js`), 'utf8');
text = text.replace(/^export \{[^}]*\};\s*$/m, '');
// (body.js holds the panel nets, read from their asset before anything asks for a panel)
text += `\nexport { ${names}${module === 'body' ? ', loadPanels' : ''} };\n`;
const out = join(dir, `.debug-${module}.mjs`);
try {
  writeFileSync(out, text);
  const m = await import(pathToFileURL(out).href + `?t=${Date.now()}`);
  await (module === 'body' ? m : await import(pathToFileURL(join(dir, 'body.js')).href)).loadPanels();
  const fn = new Function(...Object.keys(m), `return (${expression});`);
  const value = fn(...Object.values(m));
  console.log(typeof value === 'string' ? value : JSON.stringify(value, (_k, v) => (typeof v === 'number' ? +v.toFixed(5) : v)));
} finally {
  rmSync(out, { force: true });
}
