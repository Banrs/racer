#!/usr/bin/env node
// Samples the banks' sections (src/world/cars/rb17/banks.js) where tools/rb17/skin/solve.py needs them: on the grid
// of prior.json and at the points of its rails. Rerun after changing a bank's foot, span or rounding.
//
//   node tools/rb17/skin/banks.mjs
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url)), ROOT = resolve(HERE, '..', '..', '..');
const { BANKS, bankShape } = await import(pathToFileURL(join(ROOT, 'src', 'world', 'cars', 'rb17', 'banks.js')).href);
const prior = JSON.parse(readFileSync(join(HERE, 'prior.json'), 'utf8')), g = prior.grid;
const q = v => +v.toFixed(5);
const out = { banks: {} };
for (const [name, bank] of Object.entries(BANKS)) {
  const grid = [];
  for (let i = 0; i < g.ns; i++) for (let j = 0; j < g.nw; j++) grid.push(q(bankShape(bank, g.s0 + i * g.d, j * g.d)));
  const rails = {};
  for (const r of prior.rails) rails[r.name] = r.pts.map(p => q(bankShape(bank, p[0], p[1])));
  out.banks[name] = { s0: bank.s0, s1: bank.s1, grid, rails };
}
writeFileSync(join(HERE, 'banks.json'), JSON.stringify(out));
console.log(`banks ${Object.keys(BANKS).join(', ')} on ${g.ns} x ${g.nw} cells and ${prior.rails.length} rails -> tools/rb17/skin/banks.json`);
