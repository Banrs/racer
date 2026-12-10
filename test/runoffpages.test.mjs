import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CIRCUITS } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { MAX_TEXTURE_2D } from '../src/gpu/device.js';
import { runoffPages, pageRunoff, roadTextureSizes } from '../src/world/track/roadmesh.js';

// The device asks for (at most) MAX_TEXTURE_2D a side: a larger texture is invalid, and with it the road's bind group
// and every frame that draws it (a black screen). The surveyed run-off map has a row per station, so on the long laps
// (Le Mans, the Nordschleife, the 24h layout) its upload copy is paged (roadmesh.js runoffPages).

const mod = (x, m) => ((x % m) + m) % m;
const clamp = (x, a, b) => Math.min(Math.max(x, a), b);

// What the shader reads on the CPU's own (unpaged) map: the bilinear mix of the four cells around (station, cell),
// rows wrapping round the lap. map: (2*row + side)*span + cell texels of 2 channels.
function unpaged(data, count, span, station, side, cell, c) {
  const x = clamp(cell, 0.5, span - 0.5) - 0.5, x0 = Math.floor(x), x1 = Math.min(x0 + 1, span - 1), u = x - x0;
  const r0 = mod(Math.floor(station), count), r1 = (r0 + 1) % count, v = station - Math.floor(station);
  const at = (r, xx) => data[2 * ((2 * r + side) * span + xx) + c], cellOf = (r, xx) => `${data[2 * ((2 * r + side) * span + xx)]},${data[2 * ((2 * r + side) * span + xx) + 1]}`;
  return {
    filtered: (at(r0, x0) * (1 - u) + at(r0, x1) * u) * (1 - v) + (at(r1, x0) * (1 - u) + at(r1, x1) * u) * v,
    texels: [cellOf(r0, x0), cellOf(r0, x1), cellOf(r1, x0), cellOf(r1, x1)], weights: [(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v],
  };
}

// The same read through the paged texture, as the shader does it (roadmesh.js ROAD_WGSL, verge branch): the filtered
// sample of a linear sampler (u repeating, v clamped to the edge) and the four textureLoads of the paint.
function paged(tex, P, station, side, cell, c) {
  const { H, count, span, width, height } = P;
  const page = Math.floor(Math.min(Math.floor(station), count - 1) / H);
  const rowIn = station - page * H, side0 = page * 2 * span + (side === 0 ? 0 : span);
  const cx = clamp(cell, 0.5, span - 0.5) + side0;
  // hardware bilinear filter at uv = (cx, rowIn + .5) / dims
  const tx = cx - 0.5, ty = rowIn, x0 = Math.floor(tx), y0 = Math.floor(ty), u = tx - x0, v = ty - y0;
  const texel = (x, y) => tex[2 * (clamp(y, 0, height - 1) * width + mod(x, width)) + c];
  const filtered = (texel(x0, y0) * (1 - u) + texel(x0 + 1, y0) * u) * (1 - v) + (texel(x0, y0 + 1) * (1 - u) + texel(x0 + 1, y0 + 1) * u) * v;
  // paint: explicit loads, clamped to this side's cells
  const pfx = cx - 0.5, px0 = Math.floor(pfx), pu = pfx - px0, plo = side0, phi = plo + span - 1;
  const pxa = clamp(px0, plo, phi), pxb = clamp(px0 + 1, plo, phi);
  const pya = Math.min(Math.floor(rowIn), H - 1), pyb = pya + 1, pv = rowIn - pya;
  assert.ok(pyb < height && pxb < width, 'paint loads stay inside the texture');
  const load = (x, y) => `${tex[2 * (y * width + x)]},${tex[2 * (y * width + x) + 1]}`;
  return {
    filtered, texels: [load(pxa, pya), load(pxb, pya), load(pxa, pyb), load(pxb, pyb)],
    weights: [(1 - pu) * (1 - pv), pu * (1 - pv), (1 - pu) * pv, pu * pv],
  };
}

// Stations to check: every page boundary (either side of it), the lap's seam, and a spread of others.
function stationsFor(P) {
  const { K, H, count } = P, out = [0, 1e-3, 0.5, count - 1, count - 0.5, count - 1e-3, count];
  for (let p = 1; p < K + 1; p++) for (const d of [-1, -0.5, -1e-3, 0, 1e-3, 0.5, 1]) out.push(p * H + d);
  let seed = 12345;
  for (let k = 0; k < 300; k++) { seed = (seed * 1103515245 + 12345) % 2147483648; out.push(seed / 2147483648 * count); }
  return out.filter((s) => s >= 0 && s <= count);
}

function byCell({ texels, weights }) {
  const m = new Map();
  texels.forEach((t, k) => m.set(t, (m.get(t) ?? 0) + weights[k]));
  return new Map([...m].filter(([, w]) => w > 1e-9));
}
const sameCells = (a, b) => a.size === b.size && [...a].every(([t, w]) => Math.abs((b.get(t) ?? -1) - w) < 1e-9);

function checkEquivalent(name, data, P, step) {
  const tex = pageRunoff(data, P), cells = [-1, 0, 0.25, 0.5, 0.75, 1, 2.3, P.span / 2 + 0.1, P.span - 1, P.span - 0.5, P.span - 0.25, P.span + 3];
  for (const station of stationsFor(P)) for (let side = 0; side < 2; side++) for (const cell of cells) for (let c = 0; c < 2; c++) {
    const a = unpaged(data, P.count, P.span, station, side, cell, c), b = paged(tex, P, station, side, cell, c);
    const where = `${name}: station ${station.toFixed(4)} side ${side} cell ${cell} channel ${c} (e ${(cell * step).toFixed(2)} m)`;
    assert.ok(Math.abs(a.filtered - b.filtered) < 1e-6, `${where}: filtered ${b.filtered} != ${a.filtered}`);
    // the paint's four loads: the same (label, distance) cells with the same weights
    if (c === 0) assert.ok(sameCells(byCell(a), byCell(b)), `${where}: paint cells ${[...byCell(b)]} != ${[...byCell(a)]}`);
  }
}

test('run-off pages: layout and addressing on a synthetic map', () => {
  const span = 3;
  for (const count of [5, 8191, 8192, 16382, 16383, 20786, 25358]) {
    const P = runoffPages(count, span);
    assert.ok(P.width <= MAX_TEXTURE_2D && P.height <= MAX_TEXTURE_2D, `${count} rows: ${P.width} x ${P.height}`);
    assert.ok(P.K * P.H >= count && (P.K - 1) * P.H < count, 'the pages cover the lap, none empty');
    if (count < MAX_TEXTURE_2D) assert.equal(P.K, 1, 'a short lap is one page');
    const data = new Uint8Array(count * 2 * span * 2);
    for (let i = 0; i < data.length; i++) data[i] = (i * 7 + (i >> 5) * 13) & 255;
    checkEquivalent(`synthetic ${count}`, data, P, 0.25);
  }
});

for (const def of CIRCUITS) {
  test(`per-circuit textures fit the device (${def.id})`, async () => {
    await prepareCircuit(def);
    const t = getTrack(def.id), sizes = roadTextureSizes(t), T = def.env.terrain;
    const all = { ...sizes, terrainFar: [T.farRes, T.farRes], terrainNear: [T.nearRes, T.nearRes], forest: [T.forestRes || 1024, T.forestRes || 1024] };
    for (const [k, wh] of Object.entries(all)) {
      if (!wh) continue;
      assert.ok(wh[0] > 0 && wh[1] > 0 && wh[0] <= MAX_TEXTURE_2D && wh[1] <= MAX_TEXTURE_2D, `${def.id} ${k}: ${wh[0]} x ${wh[1]}`);
    }
    const map = t.runoffMap;
    if (!map) return;
    const P = runoffPages(map.count, map.span);
    assert.deepEqual(sizes.runoff, [P.width, P.height]);
    checkEquivalent(`${def.id} run-off`, map.distances, P, map.step);
    if (map.paint) checkEquivalent(`${def.id} paint`, map.paint, P, map.step);
  });
}
