#!/usr/bin/env node
// Bakes the models: runs the generators of the cars drawn in code, reads the scanned ones (tools/cars/), works out all that is
// the same at every start, and writes one asset per car to src/assets/, which src/world/carassets.js loads. In it are the meshes
// with their coarser levels (render/carlod.js), the plan of the hierarchy that rays walk (render/bvh.js), the sky the car hides
// from the road (render/carshade.js), the cabin and wiper read off its glass, and whatever the generator says of the car.
// The driver's figure (world/people/figure.js) becomes an asset too, which world/people/assets.js loads.
//
//   node tools/bake.mjs [--check | --compact]
// --compact is for release builds. The optional Python encoder uses the same raw DEFLATE format.
//
// Only models whose sources have changed are baked: tools/bake/stamps.json holds a hash of each one's sources (the generator or
// the scan, and every module that it and this tool import) and one of its asset. --check bakes nothing and exits 1 if one is
// stale. npm run build and npm run check do both.
import fs from 'node:fs';
import { execFileSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
import { deflateRawSync } from 'node:zlib';
import { readLevel, readMesh } from '../src/core/mesh.js';
import { packCarBlas } from '../src/render/bvh.js';
import { fitCabin } from './bake/cabin.mjs';
import { BODY } from './bake/driverbody.mjs';
import { writeLevel, writeMesh } from './bake/meshcode.mjs';
import { bakeCarShade } from './bake/shade.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const TOOL = 'tools/bake.mjs', STAMPS = 'tools/bake/stamps.json', CODED = 'src/world/cars/coded.js';
const file = (name) => path.join(ROOT, name), read = (name) => new Uint8Array(fs.readFileSync(file(name)));

// Where each car's definition is and, of a car drawn in code, its generator.
const CARS = {
  ferrari_sf26: ['src/world/cars/ferrari_sf26.js', 'CAR_FERRARI_SF26'],
  ferrari_499p: ['src/world/cars/ferrari_499p.js', 'CAR_FERRARI_499P'],
  ferrari_296gt3: ['src/world/cars/ferrari_296gt3.js', 'CAR_FERRARI_296GT3'],
  redbull_rb17: [CODED, 'RB17_META', 'src/world/cars/rb17.js', 'buildRB17Car', 'src/world/cars/rb17/panelNets.json.br'],
  alpenglow_arete_gt3: [CODED, 'ARETE_META', 'src/world/cars/arete.js', 'buildAreteCar'],
};
// Keep the dependency-free freshness check available before npm ci.
const DRIVER = 'tools/bake/driver.mjs', LODS = 'tools/bake/lods.mjs', SCAN = 'tools/bake/scanned.mjs';
const MODELS = [...Object.keys(CARS), 'driver'];
const assetOf = (id) => `src/assets/${id}.bin`, scanOf = (id) => `tools/cars/${id}.bin`;
const load = async (name, what) => (await import(pathToFileURL(file(name))))[what];

// ---- What is out of date --------------------------------------------------------------------------------------------------

const hash = (parts) => { const h = createHash('sha256'); for (const p of parts) h.update(p); return h.digest('hex').slice(0, 20); };
// A module and everything it imports, directly or not.
function closure(name, found = new Set()) {
  if (found.has(name)) return found;
  found.add(name);
  for (const [, spec] of fs.readFileSync(file(name), 'utf8').matchAll(/^import [^\n]* from '(\.[^']+)';$/gm)) closure(path.posix.join(path.posix.dirname(name), spec), found);
  return found;
}
const simplifier = JSON.parse(fs.readFileSync(file('package-lock.json'), 'utf8')).packages['node_modules/meshoptimizer'].version;
const stampOf = (id) => {
  const [definition, , generator, , data] = CARS[id] ?? [], sources = closure(TOOL);
  const modules = definition ? [definition, generator ?? SCAN, LODS] : [DRIVER];
  for (const name of modules) closure(name, sources);
  if (data) sources.add(data);
  if (!generator) sources.add(definition ? scanOf(id) : BODY);
  return { sources: hash([simplifier, ...[...sources].sort().map(read)]), asset: fs.existsSync(file(assetOf(id))) ? hash([read(assetOf(id))]) : null };
};
function staleModels() {
  const stamps = fs.existsSync(file(STAMPS)) ? JSON.parse(fs.readFileSync(file(STAMPS), 'utf8')) : {};
  return MODELS.filter((id) => { const now = stampOf(id); return now.sources !== stamps[id]?.sources || now.asset !== stamps[id].asset; });
}

// ---- One car --------------------------------------------------------------------------------------------------------------

const MESHES = ['body', 'wheel', 'wheelRear', 'glazing', 'lampCovers'];
// A car drawn in code lies on a grid of 1/16 mm (its wheels, seen closer: 1/64), a scanned one on the grid it came with.
const GRID = { base: [0, 0, 0], octants: 1023, fold: true }, FINE = { body: 14, wheel: 16, wheelRear: 16, glazing: 14, lampCovers: 14 };
const gridOf = (name) => ({ ...GRID, step: Array(3).fill(2 ** -FINE[name]) });
// (a tenth of a micrometre, or of a microradian: the tables of the RB17's wiper have a thousand numbers)
const rounded = (value) => JSON.parse(JSON.stringify(value, (_, v) => (typeof v === 'number' ? +v.toFixed(7) : v)));

// An asset's bytes: the length of its description, that, and the streams.
const packed = (head, streams) => {
  const json = Buffer.from(JSON.stringify(head));
  return deflateRawSync(Buffer.concat([length(json.length), json, ...streams]), { level: 9, memLevel: 9 });
};
const length = (n) => Buffer.from(Uint32Array.of(n).buffer);

async function bakeCar(id) {
  const [definition, name, generator, build] = CARS[id], car = await load(definition, name);
  const buildCarLods = await load(LODS, 'buildCarLods');
  const { model, pictures } = generator ? { model: (await load(generator, build))(), pictures: [] }
    : (await load(SCAN, 'readScanned'))(car, read(scanOf(id)));
  // The wiper, belts and pedals need independent boundaries on every level.
  const { cabin, parts } = fitCabin(model);
  model.body.parts = parts;
  const lods = { body: buildCarLods(model.body), wheel: buildCarLods(model.wheel, true), wheelRear: model.wheelRear && buildCarLods(model.wheelRear, true) };

  const streams = [], meshes = {}, put = ({ head, streams: own }) => { streams.push(...own); return head; };
  const readBack = (reader, { head, streams: own }) => { const all = new Uint8Array(Buffer.concat(own)); let at = 0; return reader(head, (n) => all.subarray(at, at += n)); };
  let seen;                                            // (the body and its medium level as the game will have them: rays are traced against that)
  for (const name of MESHES) {
    const mesh = model[name];
    if (!mesh?.indices.length) continue;
    const written = writeMesh(mesh, mesh.grid ?? model.body.grid ?? gridOf(name)), head = meshes[name] = put(written);
    if (!lods[name]) continue;
    const levels = lods[name].slice(1).map(({ indices }, l) => (indices === lods[name][l].indices ? null : writeLevel(indices, mesh.zones, written.id)));
    if (name === 'body') {
      const full = readBack(readMesh, written);
      seen = levels[0] ? { ...full, indices: readBack(readLevel, levels[0]) } : full;
    }
    head.levels = levels.map((l) => l && put(l));
  }
  const { tree } = packCarBlas({ body: seen }), shade = Uint16Array.from(bakeCarShade(seen, model.dims), (v) => v * 1024);
  streams.push(tree, Uint8Array.from(shade, (v) => v & 255), Uint8Array.from(shade, (v) => v >> 8));

  // what the definition does not say already (its vertices have new numbers: the ranges of the pedals and belts are parts now)
  const own = Object.fromEntries(Object.entries(model).filter(([key]) => !(key in car) && !MESHES.includes(key)));
  if (own.driverRig) { const { belt, pedals, ...rig } = own.driverRig; own.driverRig = { ...rig, pedals: pedals.map(({ first, count, ...pedal }) => pedal) }; }
  const bytes = packed({ model: rounded({ ...own, cabin }), meshes, tree: tree.length, shade: shade.length }, streams);
  return Buffer.concat([length(bytes.length), length(pictures[0]?.length ?? 0), bytes, ...pictures]);
}

// ---- Command line ---------------------------------------------------------------------------------------------------------

async function main(args) {
  const stale = staleModels();
  if (args.includes('--check')) {
    if (stale.length) { console.error(`Baked models are out of date (${stale.join(', ')}): run node tools/bake.mjs`); process.exitCode = 1; }
    return;
  }
  for (const id of stale) {
    const bakeDriver = CARS[id] ? null : await load(DRIVER, 'bakeDriver');
    const bytes = bakeDriver ? packed(...Object.values(bakeDriver())) : await bakeCar(id);
    fs.writeFileSync(file(assetOf(id)), bytes);
    console.log(`${assetOf(id)}: ${bytes.length} bytes`);
  }
  const compact = args.includes('--compact');
  if (compact) execFileSync(process.env.PYTHON || 'python3', [file('tools/reconstruction/deflate.py'), '--models',
    ...MODELS.map(id => file(assetOf(id)))], { stdio: 'inherit' });
  if (stale.length || compact) fs.writeFileSync(file(STAMPS), JSON.stringify(Object.fromEntries(MODELS.map((id) => [id, stampOf(id)])), null, 2) + '\n');
}
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main(process.argv.slice(2));

export { staleModels };
