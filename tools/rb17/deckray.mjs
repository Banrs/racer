#!/usr/bin/env node
// Where rays meet the forebody's upper skin (the uncut surface, deckUpper of forebody.js).
//
//   node tools/rb17/deckray.mjs RAYS.json OUT.json
//
// RAYS.json: { origin: [s, w, h], dirs: [[ds, dw, dh], ...] } in the car frame. OUT.json: [[s, w, h] | null, ...].
// Used by measure.py to lay a line traced in one photograph onto the skin.
import { readFileSync, unlinkSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const dir = join(ROOT, 'src', 'world', 'cars', 'rb17');
const [inPath, outPath] = process.argv.slice(2);
let text = readFileSync(join(dir, 'forebody.js'), 'utf8');
text = text.replace(/^export \{[^}]*\};\s*$/m, '') + '\nexport { deckUpper };\n';
const tmp = join(dir, '.deckray-forebody.mjs');
writeFileSync(tmp, text);
let deckUpper;
try {
  ({ deckUpper } = await import(pathToFileURL(tmp).href + `?t=${Date.now()}`));
} finally {
  unlinkSync(tmp);
}
const { origin, dirs } = JSON.parse(readFileSync(inPath, 'utf8'));
const out = [];
for (const d of dirs) {
  // the stretch of the ray over the forebody
  const at = (t) => [origin[0] + d[0] * t, origin[1] + d[1] * t, origin[2] + d[2] * t];
  const gap = (t) => { const p = at(t); return p[2] - deckUpper(p[0], Math.abs(p[1])); };
  // Enter the box s in [-2.7, -0.8], |w| < 1.1, h < 1.0 and march until the ray goes under the skin.
  let t0 = 0, hit = null;
  const step = 0.004;
  let prev = null;
  for (let t = t0; t < 200; t += (prev === null ? 0.05 : step)) {
    const p = at(t);
    const inside = p[0] > -2.72 && p[0] < -0.8 && Math.abs(p[1]) < 1.1 && p[2] < 1.0 && p[2] > 0.2;
    if (!inside) { if (prev !== null) break; continue; }
    const g = gap(t);
    if (prev !== null && prev.g > 0 && g <= 0) {
      let a = prev.t, b = t;
      for (let k = 0; k < 30; k++) { const m = 0.5 * (a + b); if (gap(m) > 0) a = m; else b = m; }
      hit = at(0.5 * (a + b));
      break;
    }
    prev = { t, g };
  }
  out.push(hit ? hit.map((v) => +v.toFixed(5)) : null);
}
writeFileSync(outPath, JSON.stringify(out));
console.log(`${out.filter(Boolean).length} of ${out.length} rays meet the skin`);
