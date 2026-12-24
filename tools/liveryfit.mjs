// Lays a car's code-drawn livery (src/render/carlivery.js) beside the paint of the model it came from, to fit the regions.
//
//   node tools/liveryfit.mjs <paint.f32> <car id> <out dir>
//
// paint.f32: points of the original's painted surface in the car's frame, nine float32 each: position, normal, colour
// (tools/import_gt3.py --fit). Writes one picture per view, the original above, ours below, and prints the share of the
// painted area whose colour agrees: a point of the original counts as the nearest of the four colours.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { deflateSync, crc32 } from 'node:zlib';
import { join } from 'node:path';
import { liveryInk } from '../src/render/carlivery.js';
import { CAR_FERRARI_296GT3 } from '../src/world/cars/ferrari_296gt3.js';

const [file, id, out] = process.argv.slice(2);
const car = [CAR_FERRARI_296GT3].find((c) => c.id === id);
if (!car) throw new Error(`no car ${id}`);
const raw = readFileSync(file), D = new Float32Array(raw.buffer, raw.byteOffset, raw.length / 4), n = D.length / 9;
const inks = car.livery.colors, shown = inks.map((c) => c.map((v) => v * 255));
const near = (r, g, b) => { let best = 0, d = Infinity; inks.forEach((c, i) => { const e = (c[0] - r) ** 2 + (c[1] - g) ** 2 + (c[2] - b) ** 2; if (e < d) { d = e; best = i; } }); return best; };

function png(w, h, rgb) {
  const rows = Buffer.alloc((w * 3 + 1) * h);
  for (let y = 0; y < h; y++) Buffer.from(rgb.buffer, y * w * 3, w * 3).copy(rows, y * (w * 3 + 1) + 1);
  const chunk = (type, data) => { const b = Buffer.concat([Buffer.from(type), data]), o = Buffer.alloc(b.length + 8); o.writeUInt32BE(data.length, 0); b.copy(o, 4); o.writeUInt32BE(crc32(b), b.length + 4); return o; };
  const head = Buffer.alloc(13); head.writeUInt32BE(w, 0); head.writeUInt32BE(h, 4); head[8] = 8; head[9] = 2;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', head), chunk('IDAT', deflateSync(rows)), chunk('IEND', Buffer.alloc(0))]);
}
// [name, across, up, depth towards the eye, half width, half height, centre across, centre up]
const VIEWS = [
  ['left', (p) => p[2], (p) => p[1], (p) => -p[0], 2.45, 0.68, 0, 0.62], ['right', (p) => -p[2], (p) => p[1], (p) => p[0], 2.45, 0.68, 0, 0.62],
  ['top', (p) => p[2], (p) => p[0], (p) => p[1], 2.45, 1.1, 0, 0], ['front', (p) => -p[0], (p) => p[1], (p) => -p[2], 1.15, 0.65, 0, 0.6], ['back', (p) => p[0], (p) => p[1], (p) => p[2], 1.15, 0.65, 0, 0.6],
];
mkdirSync(out, { recursive: true });
let same = 0; const table = inks.map(() => inks.map(() => 0));
for (let i = 0; i < n; i++) {
  const o = i * 9, a = near(D[o + 6], D[o + 7], D[o + 8]), b = liveryInk(id, D[o], D[o + 1], D[o + 2]);
  table[a][b]++; if (a === b) same++;
}
// (the original's dark points are mostly its painted-in shade, so the painted colours count on their own too)
const lit = table.slice(1).flat().reduce((a, b) => a + b), litSame = table[1][1] + table[2][2] + table[3][3];
console.log(`${(100 * same / n).toFixed(1)} % of ${n} points agree, ${(100 * litSame / lit).toFixed(1)} % of those not dark; original (rows) against ours (columns), %:`);
for (const row of table) console.log(row.map((v) => (100 * v / n).toFixed(1).padStart(6)).join(''));
for (const [name, across, up, depth, hw, hh, ca, cu] of VIEWS) {
  const w = 1500, h = Math.round(w * hh / hw), px = w / (2 * hw), rgb = new Uint8Array(w * h * 2 * 3).fill(120), z = new Float32Array(w * h).fill(-Infinity);
  for (let i = 0; i < n; i++) {
    const o = i * 9, p = [D[o], D[o + 1], D[o + 2]], x = Math.floor((across(p) - ca + hw) * px), y = Math.floor((hh - up(p) + cu) * px), d = depth(p);
    for (let k = 0; k < 4; k++) {
      const X = x + (k & 1), Y = y + (k >> 1);
      if (X < 0 || X >= w || Y < 0 || Y >= h || d <= z[Y * w + X]) continue;
      z[Y * w + X] = d; const q = (Y * w + X) * 3, c = shown[liveryInk(id, ...p)];
      for (let j = 0; j < 3; j++) { rgb[q + j] = D[o + 6 + j] * 255; rgb[w * h * 3 + q + j] = c[j]; }
    }
  }
  // a grid every half metre, on both
  for (let m = -5; m <= 5; m++) for (const half of [0, 1]) {
    const X = Math.round((m * 0.5 - ca + hw) * px), Y = Math.round((hh - m * 0.5 + cu) * px);
    if (X >= 0 && X < w) for (let y = 0; y < h; y += 3) rgb.fill(255, ((half * h + y) * w + X) * 3, ((half * h + y) * w + X) * 3 + 2);
    if (Y >= 0 && Y < h) for (let x = 0; x < w; x += 3) rgb.fill(255, ((half * h + Y) * w + x) * 3, ((half * h + Y) * w + x) * 3 + 2);
  }
  writeFileSync(join(out, `${name}.png`), png(w, h * 2, rgb));
}
