// The embedded car models (src/world/cars/*.js) and their decoder. tools/import_car.py and tools/import_gt3.py write them.
import { assetBytes } from '../core/assets.js';
import { inflateRaw, readMeshIndices, readDeltaPlanes16 } from '../core/binary.js';
import { ZONE } from './carslot.js';
import { CAR_FERRARI_SF26 } from './cars/ferrari_sf26.js';
import { CAR_FERRARI_499P } from './cars/ferrari_499p.js';
import { CAR_FERRARI_296GT3 } from './cars/ferrari_296gt3.js';
import { RB17_META } from './cars/rb17.js';
import { buildRB17 } from './cars/rb17worker.js';

const embedded = [
  CAR_FERRARI_SF26,
  CAR_FERRARI_499P,
  CAR_FERRARI_296GT3,
];

const CAR_CATALOG = [...embedded.map(({ asset, ...meta }) => meta), RB17_META];

// The imported meshes carry their mirrors' reflective faces as chrome (ZONE.CHROME, as exported). The chrome triangles
// inside these MODEL-frame boxes (each a flat, rearward-facing cluster of its own: 18 to 64 triangles) are those faces
// and the 499P's rear-view screen; they are retagged here (zones only: no vertex moves) and given their optics
// (carslot.js CarModel.mirrorOptics; render/mirrors.js).
//  SF-26: FIA 2026 F1 Technical Regulations, Section C (issue 17, 28 April 2026), Article C14.2: a reflective surface
//   projecting onto a vertical rectangle 200 x 50 mm, with no concave part and no normal radius of curvature under
//   400 mm, whose normals at its inboard and outboard ends, cut by any Z-plane, differ by more than 8 degrees: convex
//   across. Teams do not publish their radii; the faces here turn 9 degrees across their width (the rule's least
//   convexity and a degree of margin: R = 1.3 m on the model's 205 mm face), flat in height (the rule cuts only in
//   Z-planes).
//  296 GT3: the faces of its two door mirrors, flat.
//  499P: FIA/ACO Le Mans Hypercar Technical Regulations 2024 (WMSC 2023.10.19), Article 14.4: two mirrors of more than
//   100 cm2 each (the model's are 104 cm2), nothing on their curvature: flat. Cameras and screens for rear vision are
//   allowed and need a day/night mode; the rear-view screen named in the windscreen article is the one at the top of
//   the 499P's windscreen, 240 x 50 mm in the model: the size of the Gentex GNTX-R 2.0 race display (spec card, 2021:
//   "used on LMP1, LMP2, DPi, GTLM"; active area 237.9 x 46.9 mm, 1600 x 320 pixels, 1500 cd/m2, contrast 500:1, a
//   60 frame/s camera, a dimming input). Its field: about 40 degrees across, Gentex's figure for the picture its
//   Full Display Mirror shows (a 43.4 degree lens). The camera sits on the centre line 2 cm behind the tail at 0.70 m,
//   the middle of the regulation's identification boards (400 to 1000 mm high, 5 m behind the rear axle, where the
//   camera may stand in for the mirrors within 2000 mm of the centre plane): level, its 8.2 degree tall picture spans
//   0.41 to 0.99 m there, 4.1 m behind it (the rear axle is half the 3.1 m wheelbase behind the model origin), the
//   boards' 0.40 to 1.00 m to a centimetre, and the horizon. The tail's rear-most point at that height is 2.46 m
//   behind the model origin (measured on the mesh). Its day/night mode: render/mirrors.js dims it with the light.
const deg = (d) => d * Math.PI / 180;
const MIRROR_GLASS = {
  ferrari_sf26: [
    { box: [[0.47, 0.74, -0.71], [0.70, 0.82, -0.61]], zone: ZONE.MIRROR, turn: [deg(9), 0] },
    { box: [[-0.70, 0.74, -0.71], [-0.47, 0.82, -0.61]], zone: ZONE.MIRROR, turn: [deg(9), 0] },
  ],
  ferrari_296gt3: [
    { box: [[0.98, 0.76, -0.67], [1.19, 0.9, -0.55]], zone: ZONE.MIRROR },
    { box: [[-1.19, 0.76, -0.67], [-0.98, 0.9, -0.55]], zone: ZONE.MIRROR },
  ],
  ferrari_499p: [
    { box: [[0.83, 0.75, -0.87], [1.0, 0.85, -0.78]], zone: ZONE.MIRROR },
    { box: [[-1.0, 0.75, -0.87], [-0.83, 0.85, -0.78]], zone: ZONE.MIRROR },
    { box: [[-0.04, 0.85, -0.71], [0.22, 0.92, -0.64]], zone: ZONE.REARVIEW,
      camera: { pos: [0, 0.70, 2.48], hfov: 40, lcd: [1600, 320], active: [0.2379, 0.0469], nits: 1500, contrast: 500, fps: 60 } },
  ],
};
function markMirrorGlass(model) {
  const spec = MIRROR_GLASS[model.id];
  if (!spec) return model;
  const B = model.body, P = B.positions, Z = B.zones, I = B.indices;
  const inside = (b, v) => P[v * 3] >= b[0][0] && P[v * 3] <= b[1][0] && P[v * 3 + 1] >= b[0][1] && P[v * 3 + 1] <= b[1][1] && P[v * 3 + 2] >= b[0][2] && P[v * 3 + 2] <= b[1][2];
  for (let t = 0; t < I.length; t += 3) {
    if (Z[I[t]] !== ZONE.CHROME) continue;              // (a triangle takes the zone of its first vertex)
    for (const e of spec) {
      if (!inside(e.box, I[t]) || !inside(e.box, I[t + 1]) || !inside(e.box, I[t + 2])) continue;
      Z[I[t]] = Z[I[t + 1]] = Z[I[t + 2]] = e.zone;
      break;
    }
  }
  model.mirrorOptics = spec.map(({ zone, ...optics }) => optics);
  return model;
}
// The SF-26 import sets the shift lamps along an arch, the outer ones 1.2 mm below the middle one. On the car they are in a
// straight row. In the screen's plane, by its half extents: x the lamp's place from the middle, -1 to 1.
const LAMP_ARCH = { ferrari_sf26: { half: 0.9036, drop: 0.0439 } };
function straightenLamps(model) {
  const arch = LAMP_ARCH[model.id];
  if (!arch) return model;
  const { positions: P, zones: Z } = model.body, { centre: c, right, up } = model.anchors.wheelDisplay, u2 = up[1] * up[1] + up[2] * up[2], pitch = arch.half / 7;
  for (let i = 0; i < Z.length; i++) {
    if (Z[i] !== ZONE.SHIFTLED && Z[i] !== ZONE.STATUSLED) continue;
    const x = (P[i * 3] - c[0]) / right[0], y = ((P[i * 3 + 1] - c[1]) * up[1] + (P[i * 3 + 2] - c[2]) * up[2]) / u2;
    if (Math.abs(x) > 1 || y < 1 || y > 1.4 || Math.abs(P[i * 3 + 2] - c[2]) > 0.05) continue;
    const lift = arch.drop * ((Math.round(x / pitch) / 7) ** 2 - 0.5);
    P[i * 3 + 1] += up[1] * lift; P[i * 3 + 2] += up[2] * lift;
  }
  return model;
}

// Clear panes stand apart from the body (carslot.js glazing, lampCovers): they are drawn after it, over what is behind them.
function partGlass(model) {
  if (!model.clearGlass) return model;
  const { zones, indices } = model.body, piles = [[], [], []];
  for (let t = 0; t < indices.length; t += 3) {
    const zone = zones[indices[t]];
    piles[zone === ZONE.GLASS ? 1 : zone === ZONE.LENS ? 2 : 0].push(indices[t], indices[t + 1], indices[t + 2]);
  }
  model.body.indices = Uint32Array.from(piles[0]);
  model.glazing = subMesh(model.body, piles[1]); model.lampCovers = subMesh(model.body, piles[2]);
  return model;
}
function subMesh(mesh, list) {
  const ids = [...new Set(list)], at = new Map(ids.map((id, i) => [id, i]));
  const pick = (a, w) => { const out = new a.constructor(ids.length * w); ids.forEach((id, i) => { for (let k = 0; k < w; k++) out[i * w + k] = a[id * w + k]; }); return out; };
  return { positions: pick(mesh.positions, 3), normals: pick(mesh.normals, 3), zones: pick(mesh.zones, 1), ao: pick(mesh.ao, 1), parts: pick(mesh.parts, 1), indices: Uint32Array.from(list, (id) => at.get(id)) };
}

function decodeGeometry(raw) {
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  let offset = 0;
  const u32 = () => { const value = view.getUint32(offset, true); offset += 4; return value; };
  const f32 = () => { const value = view.getFloat32(offset, true); offset += 4; return value; };
  const bytes = (n) => { const value = raw.subarray(offset, offset + n); offset += n; return value; };
  const unzig = (value) => (value >>> 1) ^ -(value & 1);
  function mesh() {
    const min = [f32(), f32(), f32()];
    const scale = [f32(), f32(), f32()];
    const vertices = u32(), count = u32(), flags = u32();
    const positions = new Float32Array(vertices * 3);
    const normals = new Float32Array(vertices * 3);
    const uvs = (flags & 2) ? new Float32Array(vertices * 2) : undefined;
    for (let axis = 0; axis < 3; axis++) offset = readDeltaPlanes16(raw, offset, vertices, positions, 3, axis, min[axis], scale[axis]);
    const nx = bytes(vertices), ny = bytes(vertices);
    let octX = 0, octY = 0;
    const oct = new Int8Array(vertices * 2);
    for (let i = 0; i < vertices; i++) {
      octX = oct[i * 2] = (octX + unzig(nx[i])) << 24 >> 24;
      octY = oct[i * 2 + 1] = (octY + unzig(ny[i])) << 24 >> 24;
      let x = octX / 127, y = octY / 127;
      const z = 1 - Math.abs(x) - Math.abs(y);
      const correction = Math.max(-z, 0);
      x += x >= 0 ? -correction : correction;
      y += y >= 0 ? -correction : correction;
      const inv = 1 / Math.sqrt(x * x + y * y + z * z);
      normals[i * 3] = x * inv;
      normals[i * 3 + 1] = y * inv;
      normals[i * 3 + 2] = z * inv;
    }
    if (uvs) for (let axis = 0; axis < 2; axis++) offset = readDeltaPlanes16(raw, offset, vertices, uvs, 2, axis, 0, 1 / 65535);
    const zones = bytes(vertices);
    const ao = new Float32Array(vertices).fill(1);
    const parts = (flags & 1) ? bytes(vertices) : undefined;
    const indices = new Uint32Array(count);
    offset = readMeshIndices(raw, offset, indices, flags & 4);
    // Flag 8: the vertices are stored in first-use order, and numbered in the lexicographic order of their quantised
    // rows (position, octahedral normal, UV, zone, part), which the LODs and the windscreen fit depend on.
    if (flags & 8) {
      const P = positions, U = uvs;
      const order = new Uint32Array(vertices).map((_, i) => i).sort((a, b) =>
        P[a * 3] - P[b * 3] || P[a * 3 + 1] - P[b * 3 + 1] || P[a * 3 + 2] - P[b * 3 + 2] || oct[a * 2] - oct[b * 2] ||
        oct[a * 2 + 1] - oct[b * 2 + 1] || (U ? U[a * 2] - U[b * 2] || U[a * 2 + 1] - U[b * 2 + 1] : 0) ||
        zones[a] - zones[b] || parts[a] - parts[b]);
      for (const [array, width] of [[positions, 3], [normals, 3], [uvs, 2], [zones, 1], [parts, 1]]) {
        const stored = array?.slice();
        for (let i = 0; stored && i < vertices * width; i++) array[i] = stored[order[(i / width) | 0] * width + i % width];
      }
      const rank = new Uint32Array(vertices);
      order.forEach((v, i) => { rank[v] = i; });
      for (let i = 0; i < count; i++) indices[i] = rank[indices[i]];
    }
    return { positions, normals, uvs, zones, ao, parts, indices };
  }
  const result = { body: mesh(), wheel: mesh(), wheelRear: mesh() };
  if (offset !== raw.length) throw new Error('Unexpected bytes after car meshes');
  return result;
}

// A car asset: two uint32 lengths, the deflated geometry, the livery WebP and the detail WebP. Returns where the two
// pictures start. A car painted and textured in code alone has neither.
function carSections(raw) {
  const header = new DataView(raw.buffer, raw.byteOffset, raw.byteLength), livery = 8 + header.getUint32(0, true);
  return [livery, livery + header.getUint32(4, true)];
}
// The model without its textures (Node has no image decoder: the tests decode the cars with this).
async function decodeCarGeometry({ asset, ...meta }, raw) {
  raw ??= await assetBytes(asset);
  const model = { ...meta, ...decodeGeometry(await inflateRaw(raw.subarray(8, carSections(raw)[0]))) }, { parts, indices } = model.body;
  // (people.js draws the drivers)
  if (meta.bakedDriver) model.body.indices = indices.filter((_, i) => !meta.bakedDriver.includes(parts[indices[i - i % 3]]));
  return partGlass(straightenLamps(markMirrorGlass(model)));
}
async function decodeCar(car) {
  const raw = await assetBytes(car.asset), [liveryStart, detailStart] = carSections(raw);
  if (liveryStart === raw.length) return decodeCarGeometry(car, raw);
  const webp = (start, end) => new Blob([raw.subarray(start, end)], { type: 'image/webp' });
  const [model, livery, detail] = await Promise.all([
    decodeCarGeometry(car, raw),
    createImageBitmap(webp(liveryStart, detailStart), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }),
    createImageBitmap(webp(detailStart)),
  ]);
  model.textures = { livery, detail };
  return model;
}

let cached;
async function loadCarModels() {
  cached ??= Promise.all([...embedded.map(decodeCar), buildRB17()]).catch(error => {
    cached = undefined;
    throw error;
  });
  return cached;
}
export { CAR_CATALOG, decodeCarGeometry, loadCarModels };
