// node tools/pack_spa_profile.mjs sections.f32 [src/assets/spa_profile.bin]
// Input is the little-endian float32 survey in station order, 39 fields per row. The asset holds each row's difference
// from the row before (as uint32 bit patterns), byte-shuffled and deflated: decodeSurvey() in world/track/surveyedroad.js.
import fs from 'node:fs';
import { deflateRawSync } from 'node:zlib';

const [input, output = new URL('../src/assets/spa_profile.bin', import.meta.url)] = process.argv.slice(2);
if (!input) throw new Error('Expected a float32 survey (and optionally the asset path)');
const rows = fs.readFileSync(input), columns = 39;
if (!rows.length || rows.length % (4 * columns)) throw new Error('Incomplete survey profile row');
const n = rows.length / 4, planes = Buffer.alloc(n * 4);
for (let i = 0; i < n; i++) {
  const previous = i < columns ? 0 : rows.readUInt32LE(4 * (i - columns));
  const delta = rows.readUInt32LE(4 * i) - previous;
  for (let lane = 0; lane < 4; lane++) planes[lane * n + i] = delta >>> (8 * lane);
}
fs.writeFileSync(output, deflateRawSync(planes, { level: 9 }));
