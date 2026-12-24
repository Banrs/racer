// What reflections can meet besides the venue (render/rtscene.js): the trees' grid and the cars' own colours.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { lampPatches, treeGrid } from '../src/render/rtscene.js';
import { decodeCarGeometry } from '../src/world/carassets.js';
import { ZONE } from '../src/world/carslot.js';
import { CAR_FERRARI_296GT3 } from '../src/world/cars/ferrari_296gt3.js';

const types = [{ rh: 3, y0: 0, y1: 20, prof: [0.1, 0.4, 1, 0.8, 0.5, 0.1] }, { rh: 5, y0: -0.3, y1: 12, prof: [0.1, 1, 1, 0.8, 0.5, 0.1] }];
const plant = (x, z, type = 0, scale = 1, tint = 0.5) => [x, 7, z, 1.2, scale, type, 3.4, tint];
const read = (u) => { const f = new Float32Array(u.buffer), [typeAt, cellAt, treeAt] = u.slice(4, 7), n = f[3];
  return { f, n, size: f[2], count: u[7], typeAt, treeAt, at: (x, z) => { const w = u[cellAt * 4 + Math.floor((z - f[1]) / f[2]) * n + Math.floor((x - f[0]) / f[2])]; return Array.from({ length: w & 255 }, (_, k) => (treeAt + (w >>> 8) + k) * 4); }, u }; };

test('a tree stands in every cell its crown reaches into, and in no other', () => {
  const g = read(treeGrid({ types, trees: new Float32Array(plant(-1, 30)), origin: [-60, -60], size: 120 }));
  assert.equal(g.n, 10); assert.equal(g.count, 1);
  for (const x of [-3, 1]) { const [o, ...rest] = g.at(x, 30); assert.equal(rest.length, 0); assert.deepEqual([...g.f.slice(o, o + 3)], [-1, 7, 30]); }
  assert.equal(g.at(-20, 30).length, 0); assert.equal(g.at(20, 30).length, 0);
});
test('type, scale and tint come back from the packed word, the outline from the type', () => {
  const g = read(treeGrid({ types, trees: new Float32Array(plant(5, 5, 1, 1.25, 1)), origin: [-60, -60], size: 120 }));
  const bits = g.u[g.at(5, 5)[0] + 3];
  assert.deepEqual([bits & 255, (bits >>> 8 & 255) / 64, bits >>> 16 & 255], [1, 1.25, 255]);
  const t = (g.typeAt + 3) * 4;
  assert.ok(Math.abs(g.f[t] - (5 * 1.03 + 0.05)) < 1e-5 && Math.abs(g.f[t + 1] - 5.85) < 1e-5);
  assert.deepEqual([...g.f.slice(t + 4, t + 10)].map((v) => +v.toFixed(3)), types[1].prof);
});
test('trees at the edge of the land and more than a cell can list do no harm', () => {
  const many = new Float32Array(Array.from({ length: 300 }, () => plant(-59, -59)).flat());
  const g = read(treeGrid({ types, trees: many, origin: [-60, -60], size: 120 }));
  assert.equal(g.at(-59, -59).length, 255); assert.ok(g.at(-59, -59).every((o) => o + 4 <= g.f.length));
});
test("a car's lenses become patches that keep their place, size and candelas", async () => {
  // two rear lenses of 10 x 10 cm that face back, one winding turned by its normal, and a panel that is no lamp
  const quad = (x, zone) => ({ p: [x, 0.7, 2, x + 0.1, 0.7, 2, x + 0.1, 0.8, 2, x, 0.8, 2], z: [zone, zone, zone, zone] });
  const quads = [quad(-0.7, ZONE.TAILLIGHT), quad(0.6, ZONE.TAILLIGHT), quad(0, ZONE.PAINT)];
  const mesh = { positions: quads.flatMap((q) => q.p), zones: quads.flatMap((q) => q.z), normals: Array(12).fill([0, 0, 1]).flat(),
    indices: quads.flatMap((_, k) => (k === 1 ? [0, 2, 1, 0, 3, 2] : [0, 1, 2, 0, 2, 3]).map((i) => i + 4 * k)) };
  const patches = lampPatches(mesh), back = patches.reduce((sum, patch) => sum + patch[6], 0);
  assert.ok(patches.every((patch) => patch[3] === ZONE.TAILLIGHT && patch[6] > 0 && Math.abs(patch[2] - 2) < 1e-9));
  assert.ok(Math.abs(back - 0.02) < 1e-9);
  // (the luminance that a lamp of 1 cd gives, times the area seen from behind: two lamps, 2 cd)
  assert.ok(Math.abs(back * patches[0][7] - 2) < 1e-9);
  assert.equal(lampPatches({ ...mesh, zones: Array(12).fill(ZONE.PAINT) }).length, 0);
  const real = lampPatches((await decodeCarGeometry(CAR_FERRARI_296GT3)).body).filter((patch) => patch[3] === ZONE.TAILLIGHT);
  for (const [x, y, z] of CAR_FERRARI_296GT3.anchors.taillights) assert.ok(real.some((patch) => Math.hypot(patch[0] - x, patch[1] - y, patch[2] - z) < 0.12), 'a patch by each tail lamp');
});
test('lacquer has its own pass and leaves the upscaler its history', () => {
  const ssr = readFileSync(new URL('../src/render/ssr.js', import.meta.url), 'utf8'), light = readFileSync(new URL('../src/render/lighting.js', import.meta.url), 'utf8');
  assert.match(ssr, /fn lacquer\(/); assert.match(ssr, /coatedMat\(mat\)\) \{\s+\/\/ \(lacquer: its own pass\)/);
  assert.match(light, /select\(luma\(dynRefl\), 0\.0, coated\)/);
});
