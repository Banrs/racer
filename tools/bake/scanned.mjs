// The cars that come from models of others: what tools/import_car.py and tools/import_gt3.py wrote to tools/cars/, read and put right.
import { inflateRawSync } from 'node:zlib';
import { readDeltaPlanes16, readMeshIndices } from './streams.mjs';
import { ZONE } from '../../src/world/carslot.js';
import { meshIslands } from './cabin.mjs';
import { fitWings, gtBodywork, prototypeBodywork, lampRims } from './bodywork.mjs';
import { partPanes } from '../../src/world/cars/glass.js';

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
// The 296's import calls its roll cage bare steel and the top of its dash the same laminate as the doors. A cage is painted,
// and a dash under a raked windscreen is flocked or matt black, or the driver would see it in the glass: as lacquer it stood
// there brighter than the road. Zones only, as above: the cage is one welded piece, the dash top what faces up ahead of the
// instrument hood (which keeps its weave).
function paintCabin({ positions: P, zones: Z, indices: I, ...rest }) {
  const root = meshIslands({ zones: Z, indices: I, ...rest }), box = new Map();
  for (let v = 0; v < Z.length; v++) {
    if (Z[v] !== ZONE.MACHINED) continue;
    const r = root(v), b = box.get(r) ?? box.set(r, [9, 9, 9, -9, -9, -9]).get(r);
    for (let k = 0; k < 3; k++) { b[k] = Math.min(b[k], P[v * 3 + k]); b[3 + k] = Math.max(b[3 + k], P[v * 3 + k]); }
  }
  const cages = new Set([...box].filter(([, b]) => b[3] - b[0] > 1.2 && b[4] - b[1] > 0.6 && b[5] - b[2] > 1).map(([r]) => r));
  if (cages.size !== 1) throw new Error(`the 296 has ${cages.size} roll cages`);
  for (let v = 0; v < Z.length; v++) if (Z[v] === ZONE.MACHINED && cages.has(root(v))) Z[v] = ZONE.CAGE;
  for (let t = 0; t < I.length; t += 3) {
    const [a, b, c] = [I[t] * 3, I[t + 1] * 3, I[t + 2] * 3], at = (k) => (P[a + k] + P[b + k] + P[c + k]) / 3;
    if (Z[I[t]] !== ZONE.CARBON || Math.abs(at(0)) > 0.74 || at(1) < 0.58 || at(1) > 0.8 || at(2) < -1.4 || at(2) > -0.95) continue;
    const u = [0, 1, 2].map((k) => P[b + k] - P[a + k]), w = [0, 1, 2].map((k) => P[c + k] - P[a + k]);
    const n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
    if (Math.abs(n[1]) > 0.5 * Math.hypot(...n)) Z[I[t]] = ZONE.FLOCK;        // (a triangle takes the zone of its first vertex)
  }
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
    return { positions, normals, uvs, zones, ao: new Float32Array(vertices).fill(1), parts, indices, grid: { base: min, step: scale, octants: 127 } };
  }
  const result = { body: mesh(), wheel: mesh(), wheelRear: mesh() };
  if (offset !== raw.length) throw new Error('Unexpected bytes after car meshes');
  return result;
}

// The first GT3 import put EXT_Grid in the same material as the moulded trim.
// One point on each intake, outlet and deck screen (mm), clear of the surrounding
// trim by at least 8 mm. Recover whole pieces without changing any topology.
function gtCooling(body) {
  const { positions: p, zones: z } = body;
  // The hot exhausts pass through two unpainted metal collars.
  // Their rims end at 57.5 mm, with the tail panel at least 64 mm away.
  for (let i = 0; i < z.length; i++) if (z[i] === ZONE.PAINT && Math.abs(p[3*i+2] - 2.086) < 0.015 &&
    Math.hypot(Math.abs(p[3*i]) - 0.257, p[3*i+1] - 0.58) < 0.061) z[i] = ZONE.METAL;
  if (z.includes(ZONE.GRILLE)) return;
  const root = meshIslands(body), picked = new Set();
  for (const [x, y, h] of [[-326,223,-2324], [-594,329,1832], [592,329,1833], [-296,538,2087], [333,518,2086],
    [-618,484,-2009], [622,484,-2008], [-44,818,1091], [-418,299,-2254], [422,299,-2253]]) {
    const v = z.findIndex((zone, i) => zone === ZONE.TRIM && Math.abs(p[3*i] * 1000 - x) < 1 &&
      Math.abs(p[3*i+1] * 1000 - y) < 1 && Math.abs(p[3*i+2] * 1000 - h) < 1);
    if (v < 0) throw new Error('Missing 296 GT3 cooling screen');
    picked.add(root(v));
  }
  for (let i = 0; i < z.length; i++) if (picked.has(root(i))) z[i] = ZONE.GRILLE;
}

// The model of a definition (src/world/cars/ferrari_*.js) and its file: two uint32 lengths, the deflated geometry, the
// livery WebP and the detail WebP, which stay as they are. A car painted and textured in code alone has neither. `grids`:
// where each mesh's own grid lies.
function readScanned({ asset, ...meta }, raw) {
  const [geometry, livery] = new Uint32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + 8)), at = 8 + geometry;
  const model = { ...meta, ...decodeGeometry(new Uint8Array(inflateRawSync(raw.subarray(8, at)))) }, { parts, indices } = model.body;
  // (people.js draws the drivers)
  if (meta.bakedDriver) model.body.indices = indices.filter((_, i) => !meta.bakedDriver.includes(parts[indices[i - i % 3]]));
  straightenLamps(markMirrorGlass(model));
  if (model.id === 'ferrari_sf26') fitWings(model.body);
  if (model.id === 'ferrari_499p') prototypeBodywork(model.body);
  if (model.clearGlass) Object.assign(model, partPanes(model.body));
  model.body.lampRims = lampRims(model.body);
  if (model.id === 'ferrari_296gt3') { paintCabin(model.body); gtCooling(model.body); gtBodywork(model.body); }
  return { model, pictures: [raw.subarray(at, at + livery), raw.subarray(at + livery)] };
}

export { readScanned };
