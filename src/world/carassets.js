// The car models as the game loads them: the definitions in src/world/cars/ and, for each, the asset that tools/bake.mjs
// writes: its meshes and all that would otherwise be worked out from them at every start.
import { assetBytes } from '../core/assets.js';
import { inflateRaw } from '../core/binary.js';
import { readLevel, readMesh, readSlid } from '../core/mesh.js';
import { CAR_FERRARI_SF26 } from './cars/ferrari_sf26.js';
import { CAR_FERRARI_499P } from './cars/ferrari_499p.js';
import { CAR_FERRARI_296GT3 } from './cars/ferrari_296gt3.js';
import { CAR_REDBULL_RB17 } from './cars/redbull_rb17.js';
import { ARETE_META } from './cars/coded.js';

const CAR_CATALOG = [CAR_FERRARI_SF26, CAR_FERRARI_499P, CAR_FERRARI_296GT3, CAR_REDBULL_RB17, ARETE_META];

// An asset: the length of its deflated part and of its livery picture (WebP), then the two and the detail picture. A car
// painted and textured in code alone has neither. The deflated part: the length of the JSON that says what follows, the JSON, and
// the streams it speaks of, in the order in which they are read here.
async function decodeCarGeometry(car, raw) {
  raw ??= await assetBytes(car.asset);
  const data = await inflateRaw(raw.subarray(8, 8 + header(raw)[0]));
  let at = 4 + new DataView(data.buffer, data.byteOffset).getUint32(0, true);
  const take = (n) => data.subarray(at, at += n);
  const { model, meshes, tree, shade } = JSON.parse(new TextDecoder().decode(data.subarray(4, at)));
  for (const [name, { levels, ...head }] of Object.entries(meshes)) {
    const mesh = model[name] = readMesh(head, take);
    // (null: the level is the one before it)
    if (levels) mesh.levels = levels.map((level) => level && (level.slides ? readSlid(level, take, mesh) : readLevel(level, take)));
  }
  model.tree = take(tree).slice();
  const low = take(shade), high = take(shade);
  model.shade = Float32Array.from(low, (v, i) => (v | high[i] << 8) / 1024);
  return { ...car, ...model };
}
const header = (raw) => new Uint32Array(raw.slice(0, 8).buffer);
async function decodeCar(car) {
  const raw = await assetBytes(car.asset), [geometry, livery] = header(raw), at = 8 + geometry;
  const webp = (start, end) => new Blob([raw.subarray(start, end)], { type: 'image/webp' });
  const [model, ...pictures] = await Promise.all([decodeCarGeometry(car, raw), ...(at === raw.length ? [] : [
    createImageBitmap(webp(at, at + livery), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }),
    createImageBitmap(webp(at + livery)),
  ])]);
  if (pictures.length) model.textures = { livery: pictures[0], detail: pictures[1] };
  return model;
}

const loadCarModels = () => Promise.all(CAR_CATALOG.map(decodeCar));

export { CAR_CATALOG, decodeCarGeometry, loadCarModels };
